import numpy as np
from dynesty import DynamicNestedSampler, NestedSampler, __version__ as dynesty_version
from packaging.version import Version

from ._shared import PosteriorSampler, worker_loglike

if Version(dynesty_version) < Version("3.2.0"):
    raise ImportError(f"ExoReL requires dynesty>=3.2.0 for the revised evidence uncertainty estimate "
                      f"(found {dynesty_version}). Run pip install 'dynesty>=3.2.0'.")


def _identity(unit):
    return unit


class DYNESTY(PosteriorSampler):
    """Estimate the posterior and global evidence with static or dynamic nested sampling."""

    def _unit_loglike(self, unit):
        """Break ties between zero-weight draws when merging dynamic batches."""
        log_l = super()._unit_loglike(unit)
        if self.param['dynesty_dynamic'] and log_l == -np.inf:
            return self.REJECTED_LOGLIKE * (2.0 - unit[0])
        return log_l

    def _sample(self, n_params, pool, workers):
        dynamic = self.param['dynesty_dynamic']
        engine = DynamicNestedSampler if dynamic else NestedSampler
        sampler = engine(
            worker_loglike if pool else self._unit_loglike, _identity, n_params,
            nlive=self.param['nlive_p'], pool=pool, queue_size=workers,
            use_pool={'prior_transform': False},
            rstate=np.random.default_rng(self.param['random_seed']),
        )
        if dynamic:
            sampler.run_nested(dlogz_init=self.param['ev_tolerance'], print_progress=self.param['verbose'])
        else:
            sampler.run_nested(dlogz=self.param['ev_tolerance'], print_progress=self.param['verbose'])
        result = sampler.results
        if dynamic:
            print(f'Dynesty: {len(result.batch_nlive) - 1} additional batches, peak live points = {result.samples_n.max()}')
        log_z, error = result.logz[-1], result.logzerr[-1]
        print(f'Dynesty: log Z = {log_z:.4f} +- {error:.4f}')
        return result.samples, result.logwt, result.logl, log_z, error
