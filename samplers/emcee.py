import numpy as np
from emcee import EnsembleSampler, State, __version__ as emcee_version, moves
from packaging.version import Version

from ._shared import PosteriorSampler, worker_loglike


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


class EMCEE(PosteriorSampler):
    """Sample the posterior using stretch or differential evolution proposals."""

    def _unit_loglike(self, unit):
        if not np.all((unit > 0) & (unit < 1)):
            return -np.inf
        return super()._unit_loglike(unit)

    def _sample(self, n_params, pool, workers):
        walkers = self.param['emcee_nwalkers'] or max(32, 2 * n_params)
        if walkers < 2 * n_params:
            raise ValueError("'emcee_nwalkers' must be at least twice the number of fitted parameters.")
        name = self.param['emcee_moves']
        sampler = EnsembleSampler(walkers, n_params, worker_loglike if pool else self._unit_loglike,
                                  pool=pool, moves=_moves(name, walkers))
        rng = np.random.RandomState(self.param['random_seed'])
        coords = np.empty((walkers, n_params))
        log_l = np.full(walkers, -np.inf)
        for _ in range(1000):
            invalid = ~np.isfinite(log_l)
            coords[invalid] = rng.random_sample((invalid.sum(), n_params))
            log_l[invalid], _ = sampler.compute_log_prob(coords[invalid])
            if np.isfinite(log_l).all():
                break
        else:
            raise ValueError('Could not initialize all emcee walkers with finite likelihoods. Check prior support.')

        state = State(coords, log_prob=log_l, random_state=rng.get_state())
        if self.param['emcee_burnin']:
            state = sampler.run_mcmc(state, self.param['emcee_burnin'])
            sampler.reset()
        sampler.run_mcmc(state, self.param['emcee_nsteps'])
        print(f'emcee: {name}, {walkers} walkers, mean acceptance = {sampler.acceptance_fraction.mean():.3f}')
        with np.errstate(invalid='ignore', divide='ignore'):
            tau = sampler.get_autocorr_time(tol=0)
        if np.all(np.isfinite(tau) & (tau > 0)) and sampler.iteration >= 50 * tau.max():
            print(f'Longest integrated autocorrelation time = {tau.max():.1f} steps')
        else:
            print('Autocorrelation time is unreliable. Check walker traces and increase emcee_nsteps.')
        log_l = sampler.get_log_prob(flat=True)
        return sampler.get_chain(flat=True), np.zeros_like(log_l), log_l, np.nan, np.nan
