import os
import time
from functools import partial

import numpy as np
from emcee import State
from scipy.integrate import simpson, trapezoid

from ._shared import worker_loglike
from .emcee import EMCEE, _batch_error, _diagnostics


def _tempered(loglike, beta, point):
    """Evaluate a power posterior and retain the untempered log likelihood."""
    value = loglike(point)
    return (beta * value if np.isfinite(value) else -np.inf), value


def _exchange(states, betas, rng, accepted):
    """Exchange randomly paired walkers between adjacent inverse temperatures."""
    walkers = len(states[0].coords)
    for i in rng.permutation(len(betas) - 1):
        cold, hot = states[i], states[i + 1]
        pairs = rng.permutation(walkers)
        ratio = (betas[i] - betas[i + 1]) * (hot.blobs[pairs] - cold.blobs)
        take = np.log(rng.uniform(size=walkers)) < ratio
        other = pairs[take]
        accepted[i] += len(other)
        cold.coords[take], hot.coords[other] = hot.coords[other], cold.coords[take]
        cold.blobs[take], hot.blobs[other] = hot.blobs[other], cold.blobs[take]
        cold.log_prob[take] = betas[i] * cold.blobs[take]
        hot.log_prob[other] = betas[i + 1] * hot.blobs[other]


def _integrate(grid, means, valid, draws):
    """Integrate mean log likelihood over beta and restore the finite prior mass."""
    integrand = 4 * grid**3 * (means - means[:, :1])
    integral = -simpson(integrand, x=grid, axis=1)
    sensitivity = abs(integral.mean() + trapezoid(integrand.mean(axis=0), x=grid))
    if not valid:
        print('No finite prior draws for thermodynamic integration. Increase ptmcmc_prior_draws.')
        return np.nan, np.nan, sensitivity
    series = means[:, 0] + integral
    error = np.hypot(_batch_error(series), np.sqrt((1 - valid / draws) / valid))
    return series.mean() + np.log(valid / draws), error, sensitivity


def _save_ladder(checkpoint, samplers, states, betas, rng, accepted, burnin):
    """Atomically save synchronized walkers after swaps and the production chains."""
    import h5py

    def save_rng(group, state):
        for i, value in enumerate(state):
            group.attrs[f'rng_{i}'] = value

    pending = checkpoint.path + '.pending'
    with h5py.File(pending, 'w') as f:
        f.attrs.update(settings=checkpoint.settings, burnin=burnin, steps=samplers[0].iteration)
        f['betas'] = betas
        f['swaps'] = accepted
        save_rng(f, rng.get_state())
        for i, (sampler, state) in enumerate(zip(samplers, states)):
            group = f.create_group(str(i))
            save_rng(group, state.random_state)
            group['coords'] = state.coords
            group['log_l'] = state.blobs
            if sampler.iteration:
                group['chain'] = sampler.get_chain()
                group['blobs'] = sampler.get_blobs()
                group['accepted'] = sampler.backend.accepted
    os.replace(pending, checkpoint.path)


def _restore_ladder(checkpoint, betas, rng, ensemble):
    """Recover production history, post-swap states and exchange progress."""
    import h5py

    def load_rng(group):
        return tuple(group.attrs[f'rng_{i}'] for i in range(5))

    ensembles = []
    with h5py.File(checkpoint.path, 'r') as f:
        if not np.array_equal(betas, f['betas'][:]):
            raise ValueError('Incompatible PT-MCMC temperature ladder.')
        rng.set_state(load_rng(f))
        for i, beta in enumerate(betas):
            group = f[str(i)]
            log_l = group['log_l'][:]
            state = State(group['coords'][:], log_prob=beta * log_l, blobs=log_l, random_state=load_rng(group))
            sampler, state = ensemble(beta, state)
            if f.attrs['steps']:
                backend = sampler.backend
                backend.chain = group['chain'][:]
                backend.blobs = group['blobs'][:]
                backend.log_prob = beta * backend.blobs
                backend.accepted = group['accepted'][:]
                backend.iteration = int(f.attrs['steps'])
            ensembles.append((sampler, state))
        return ensembles, int(f.attrs['burnin']), f['swaps'][:]


class PTMCMC(EMCEE):
    """Sample a ladder of interacting emcee ensembles and export its cold posterior."""

    verbose_key = 'ptmcmc_verbose'

    def _advance(self, samplers, states, betas, rng, start, steps, store, accepted, checkpoint):
        """Advance each ensemble and exchange walkers at the configured interval."""
        interval = self.param['ptmcmc_swap_interval']
        verbose = self.param[self.verbose_key]
        streams = [s.sample(state, iterations=steps - start, store=store, progress=verbose and i == 0)
                   for i, (s, state) in enumerate(zip(samplers, states))]
        saved = time.monotonic()
        for step, states in enumerate(zip(*streams), start + 1):
            if step % interval == 0:
                _exchange(states, betas, rng, accepted)
            if checkpoint and (step == 1 or step == steps or time.monotonic() - saved >= 60):
                burnin = self.param['emcee_burnin'] if store else step
                _save_ladder(checkpoint, samplers, states, betas, rng, accepted, burnin)
                saved = time.monotonic()
        return states

    def _sample(self, n_params, pool, workers, checkpoint=None):
        rng = np.random.RandomState(self.param['random_seed'])
        grid = np.linspace(1., 0., self.param['ptmcmc_ntemps'])
        betas = grid**4
        loglike = worker_loglike if pool else self._unit_loglike

        def ensemble(beta, state=None):
            seed = np.random.RandomState(rng.randint(2**32)) if state is None else None
            return self._ensemble(n_params, pool, seed, partial(_tempered, loglike, beta), state=state)

        if checkpoint and os.path.isfile(checkpoint.path):
            ensembles, burned, accepted = _restore_ladder(checkpoint, betas, rng, ensemble)
        else:
            ensembles = [ensemble(beta) for beta in betas]
            burned = 0
            accepted = np.zeros(len(betas) - 1, dtype=int)
        samplers, states = zip(*ensembles)
        burnin = self.param['emcee_burnin']
        if burned < burnin:
            states = self._advance(samplers, states, betas, rng, burned, burnin, False, accepted, checkpoint)
        if not samplers[0].iteration:
            accepted.fill(0)
        steps = self.param['emcee_nsteps']
        if samplers[0].iteration < steps:
            self._advance(samplers, states, betas, rng, samplers[0].iteration, steps, True, accepted, checkpoint)
        attempts = (steps // self.param['ptmcmc_swap_interval']) * samplers[0].nwalkers
        rates = (accepted / attempts).tolist() if attempts else [None] * len(accepted)
        if not accepted.all():
            print('Some temperatures exchanged no walkers. Check the ladder and swap interval.')

        draws = self.param['ptmcmc_prior_draws']

        def evaluate():
            prior = rng.random_sample((draws, n_params))
            values = pool.map(loglike, prior) if pool else list(map(loglike, prior))
            return int(np.isfinite(values).sum())

        valid = checkpoint.evidence(steps, draws, evaluate) if checkpoint else evaluate()
        means = np.column_stack([s.get_blobs().mean(axis=1) for s in samplers])
        log_z, error, sensitivity = _integrate(grid, means, valid, draws)
        if sensitivity > error:
            print('Quadrature difference exceeds the sampling error. Check with more temperatures.')
        temperatures = [_diagnostics(s, b, s.get_blobs(), self.param[self.verbose_key]) for s, b in zip(samplers, betas)]
        self.diagnostics = dict(temperatures=temperatures,
                                swap_attempts_per_pair=attempts, swap_acceptance=rates,
                                prior_draws=draws, finite_prior_draws=valid, quadrature_difference=float(sensitivity))
        cold = samplers[0]
        log_l = cold.get_blobs(flat=True)
        return cold.get_chain(flat=True), np.zeros_like(log_l), log_l, log_z, error
