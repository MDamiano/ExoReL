import json
import os

import numpy as np
from emcee import EnsembleSampler, State, __version__ as emcee_version, backends, moves
from emcee.autocorr import integrated_time
from packaging.version import Version

from scipy.special import expit, ndtr, ndtri
from scipy.stats import multivariate_normal, norm

from ._shared import PosteriorSampler, check_settings, checkpoint_settings, worker_loglike, write_if_changed


class _SnookerMove(moves.DESnookerMove):
    """Project walker differences along a unit direction and apply the radial Hastings factor."""

    def get_proposal(self, s, c, random):
        partners = np.stack([group[random.randint(len(group), size=len(s))] for group in c], axis=1)
        for trio in partners:
            random.shuffle(trio)
        anchor, a, b = partners.transpose(1, 0, 2)
        delta = s - anchor
        radius = np.linalg.norm(delta, axis=1)
        direction = np.divide(delta, radius[:, None], out=np.zeros_like(delta), where=radius[:, None] > 0)
        step = self.gammas * np.sum(direction * (a - b), axis=1)
        proposal = s + step[:, None] * direction
        new_radius = np.abs(radius + step)
        valid = (radius > 0) & (new_radius > 0)
        factor = np.full(len(s), -np.inf)
        factor[valid] = (s.shape[1] - 1) * np.log(new_radius[valid] / radius[valid])
        return proposal, factor


def _moves(name, walkers):
    if name == 'stretch':
        return moves.StretchMove()
    if name not in ('de', 'de_snooker'):
        raise ValueError("'emcee_moves' must be 'stretch', 'de' or 'de_snooker'.")
    if walkers < 4:
        raise ValueError("Differential evolution requires at least four walkers.")
    if Version(emcee_version) < Version('3.1.5'):
        raise ImportError("Differential evolution requires emcee>=3.1.5.")
    if name == 'de':
        return moves.DEMove()
    return [(moves.DEMove(), 0.8), (_SnookerMove(), 0.2)]


def _batch_error(series):
    """Estimate the standard error of a time average from contiguous batches."""
    if len(series) < 2:
        return np.nan
    blocks = np.array_split(series, min(16, max(2, int(np.sqrt(len(series))))))
    return np.std([block.mean() for block in blocks], ddof=1) / np.sqrt(len(blocks))


def _diagnostics(sampler, beta, log_l, verbose):
    """Summarize production samples at one inverse temperature."""
    with np.errstate(invalid='ignore', divide='ignore'):
        tau = sampler.get_autocorr_time(tol=0)
        energy = log_l.reshape(sampler.iteration, -1).mean(axis=1)
        energy_tau = integrated_time(energy, tol=0)[0] if np.ptp(energy) else None
    usable = np.isfinite(tau) & (tau > 0)
    reliable = usable.all() and sampler.iteration >= 50 * tau.max()
    if energy_tau is not None:
        reliable = reliable and 0 < energy_tau <= sampler.iteration / 50
    acceptance = sampler.acceptance_fraction.mean()
    if verbose:
        print(f'beta = {beta:.6g}, mean acceptance = {acceptance:.3f}, '
              f'longest parameter autocorrelation time = {tau.max():.1f} steps' +
              ('' if reliable else ' (unreliable, check traces and increase emcee_nsteps)'))
    return dict(beta=float(beta), acceptance=float(acceptance), mean_log_likelihood=float(log_l.mean()),
                mean_log_likelihood_tau=float(energy_tau) if energy_tau is not None and np.isfinite(energy_tau) else None,
                autocorrelation_time=[float(t) if ok else None for t, ok in zip(tau, usable)],
                autocorrelation_reliable=bool(reliable))


def _bridge(sampler, draws, rng, diagnostics):
    """Estimate log evidence with a Gaussian bridge in probit-transformed prior coordinates."""
    chain = sampler.get_chain()
    steps, walkers, ndim = chain.shape
    if steps < 4 or draws < 10:
        print('Too few samples for bridge sampling.')
        return np.nan, np.nan
    cut = steps // 2
    fit = ndtri(chain[:cut].reshape(-1, ndim))
    covariance = np.atleast_2d(np.cov(fit, rowvar=False))
    covariance += 1e-9 * max(1., np.trace(covariance)) * np.eye(ndim)
    proposal = multivariate_normal(fit.mean(axis=0), covariance)
    trial = proposal.rvs(size=draws, random_state=rng).reshape(draws, ndim)
    log_l, _ = sampler.compute_log_prob(ndtr(trial))

    def log_ratio(x, likelihood):
        return likelihood + norm.logpdf(x).sum(axis=1) - proposal.logpdf(x)

    post = log_ratio(ndtri(chain[cut:].reshape(-1, ndim)), sampler.get_log_prob()[cut:].ravel())
    fresh = log_ratio(trial, log_l)
    ln_z = np.median(post)
    for _ in range(500):
        offset = np.log(len(post) / draws) - ln_z
        numerator = expit(fresh + offset)
        denominator = expit(-post - offset)
        if min(numerator.sum(), denominator.sum()) == 0:
            break
        delta = np.log(numerator.sum() / denominator.sum())
        if abs(delta) < 1e-9:
            diagnostics['bridge_overlap'] = float(numerator.mean() + denominator.mean())
            if numerator.sum() < 10:
                break
            independent = numerator.std(ddof=1) / np.sqrt(draws) / numerator.mean()
            correlated = _batch_error(denominator.reshape(-1, walkers).mean(axis=1)) / denominator.mean()
            return ln_z, np.hypot(independent, correlated)
        ln_z += delta
    print('Bridge sampling failed or overlap was too low. Check mixing and increase emcee_evidence_draws.')
    return np.nan, np.nan


class _Checkpoint:
    """Validate MCMC settings and reuse evidence evaluations for a completed chain."""

    def __init__(self, prefix, param):
        name = param['optimizer']
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(f'Install h5py for {name} checkpoints or set {name}_resume=false.') from exc
        self.path = prefix + name + '.h5'
        keys = ['emcee_nwalkers', 'emcee_moves', 'emcee_burnin']
        if name == 'ptmcmc':
            keys.extend(['ptmcmc_ntemps', 'ptmcmc_swap_interval'])
        self.settings = checkpoint_settings(param, emcee_version, keys)
        if os.path.isfile(self.path):
            with h5py.File(self.path, 'r') as f:
                check_settings(self.path, f.attrs.get('settings'), self.settings)
                steps = f['mcmc'].attrs['iteration'] if 'mcmc' in f else f.attrs.get('steps', 0)
                if steps > param['emcee_nsteps']:
                    raise ValueError(f'Checkpoint already contains {steps} production steps. '
                                     f'Increase emcee_nsteps or set {name}_resume=false.')

    def evidence(self, steps, draws, evaluate):
        """Reuse evidence evaluations for the same chain length and draw count."""
        import h5py

        with h5py.File(self.path, 'r') as f:
            if 'evidence' in f.attrs:
                saved_steps, saved_draws, result = json.loads(f.attrs['evidence'])
                if (saved_steps, saved_draws) == (steps, draws):
                    return result
        result = evaluate()
        with h5py.File(self.path, 'r+') as f:
            f.attrs['evidence'] = json.dumps([steps, draws, result])
        return result


class EMCEE(PosteriorSampler):
    """Sample the posterior using stretch or differential evolution proposals."""

    verbose_key = 'emcee_verbose'

    def _sampling_options(self, prefix):
        if not self.param[self.param['optimizer'] + '_resume']:
            return {}
        return dict(checkpoint=_Checkpoint(prefix, self.param))

    def _unit_loglike(self, unit):
        if not np.all((unit > 0) & (unit < 1)):
            return -np.inf
        return super()._unit_loglike(unit)

    def _ensemble(self, n_params, pool, rng, function, backend=None, state=None):
        """Initialize an ensemble with finite likelihoods and its own random state."""
        walkers = self.param['emcee_nwalkers'] or max(32, 2 * n_params)
        if walkers < 2 * n_params:
            raise ValueError("'emcee_nwalkers' must be at least twice the number of fitted parameters.")
        sampler = EnsembleSampler(walkers, n_params, function, pool=pool, backend=backend,
                                  moves=_moves(self.param['emcee_moves'], walkers))
        if sampler.iteration:
            return sampler, sampler.get_last_sample()
        if state is not None:
            return sampler, state
        coords = np.empty((walkers, n_params))
        log_p = np.full(walkers, -np.inf)
        blobs = np.empty(walkers)
        for _ in range(1000):
            invalid = ~np.isfinite(log_p)
            coords[invalid] = rng.random_sample((invalid.sum(), n_params))
            log_p[invalid], raw = sampler.compute_log_prob(coords[invalid])
            if raw is not None:
                blobs[invalid] = raw
            if np.isfinite(log_p).all():
                return sampler, State(coords, log_prob=log_p, blobs=None if raw is None else blobs,
                                      random_state=rng.get_state())
        raise ValueError('Could not initialize all emcee walkers with finite likelihoods. Check prior support.')

    def _sample(self, n_params, pool, workers, checkpoint=None):
        verbose = self.param[self.verbose_key]
        rng = np.random.RandomState(self.param['random_seed'])
        function = worker_loglike if pool else self._unit_loglike
        backend = burn = state = None
        if checkpoint:
            backend = backends.HDFBackend(checkpoint.path)
            burn = backends.HDFBackend(checkpoint.path, name='burnin')
            with backend.open('a') as f:
                f.attrs.setdefault('settings', checkpoint.settings)
        if self.param['emcee_burnin'] and not (backend is not None and backend.initialized and backend.iteration):
            warmup, state = self._ensemble(n_params, pool, rng, function, backend=burn)
            remaining = self.param['emcee_burnin'] - warmup.iteration
            if remaining:
                state = warmup.run_mcmc(state, remaining, store=burn is not None, progress=verbose)
        sampler, state = self._ensemble(n_params, pool, rng, function, backend, state)
        steps = self.param['emcee_nsteps']
        if sampler.iteration < steps:
            sampler.run_mcmc(state, steps - sampler.iteration, progress=verbose)
        log_l = sampler.get_log_prob(flat=True)
        draws = self.param['emcee_evidence_draws']
        self.diagnostics = dict(temperatures=[_diagnostics(sampler, 1., log_l, verbose)], bridge_draws=draws)

        def evaluate():
            rng.set_state(sampler.random_state)
            evidence = _bridge(sampler, draws, rng, self.diagnostics) if draws else (np.nan, np.nan)
            return evidence, self.diagnostics.get('bridge_overlap')

        evidence, overlap = checkpoint.evidence(steps, draws, evaluate) if checkpoint else evaluate()
        if overlap is not None:
            self.diagnostics['bridge_overlap'] = overlap
        return sampler.get_chain(flat=True), np.zeros_like(log_l), log_l, *evidence

    def _write_posterior(self, posterior, prefix):
        verbose = self.param[self.verbose_key]
        if verbose and np.isfinite(posterior[3]):
            print(f"{self.param['optimizer']}: log Z = {posterior[3]:.4f} +- {posterior[4]:.4f}")
        if not verbose and any(not t['autocorrelation_reliable'] for t in self.diagnostics['temperatures']):
            print('Unreliable autocorrelation estimates. Check the MCMC diagnostics and increase emcee_nsteps.')
        write_if_changed(prefix + 'mcmc_diagnostics.json',
                         lambda f: json.dump(self.diagnostics, f, indent=2, allow_nan=False))
        return super()._write_posterior(posterior, prefix, split=None)
