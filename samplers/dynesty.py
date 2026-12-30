import os

import numpy as np
from dynesty import DynamicNestedSampler, NestedSampler, __version__ as dynesty_version
from packaging.version import Version

from ._shared import PosteriorSampler, _set_likelihood, check_settings, checkpoint_settings, worker_loglike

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

    def _sampling_options(self, prefix):
        if not self.param['dynesty_resume']:
            return {}
        path = prefix + 'dynesty.save'
        settings = checkpoint_settings(self.param, dynesty_version, ['dynesty_dynamic', 'nlive_p'])
        if os.path.isfile(path):
            if not os.path.isfile(path + '.json'):
                raise ValueError(f'Missing checkpoint settings for {path}. Use a new output_directory or set dynesty_resume=false.')
            with open(path + '.json') as f:
                check_settings(path, f.read(), settings)
        return dict(checkpoint=path, settings=settings)

    def _sample(self, n_params, pool, workers, checkpoint=None, settings=None):
        if pool is None:
            _set_likelihood(self._unit_loglike)
        try:
            return self._run_nested(n_params, pool, workers, checkpoint, settings)
        finally:
            if pool is None:
                _set_likelihood(None)

    def _run_nested(self, n_params, pool, workers, checkpoint, settings):
        dynamic = self.param['dynesty_dynamic']
        verbose = self.param['dynesty_verbose']
        engine = DynamicNestedSampler if dynamic else NestedSampler
        resume = checkpoint is not None and os.path.isfile(checkpoint)
        if resume:
            sampler = engine.restore(checkpoint, pool=pool)
            check_settings(checkpoint, getattr(sampler, 'exorel_settings', None), settings)
            complete = sampler.internal_state.name == 'RUN_DONE' if dynamic else sampler.added_live
        else:
            sampler = engine(
                worker_loglike, _identity, n_params,
                nlive=self.param['nlive_p'], pool=pool, queue_size=workers,
                use_pool={'prior_transform': False},
                rstate=np.random.default_rng(self.param['random_seed']),
            )
            complete = False
            if checkpoint:
                sampler.exorel_settings = settings
                with open(checkpoint + '.json', 'w') as f:
                    f.write(settings)
        if not complete:
            tolerance = 'dlogz_init' if dynamic else 'dlogz'
            sampler.run_nested(**{tolerance: self.param['ev_tolerance']}, print_progress=verbose,
                               checkpoint_file=checkpoint, resume=resume)
        result = sampler.results
        log_z, error = result.logz[-1], result.logzerr[-1]
        if verbose:
            if dynamic:
                print(f'Dynesty: {len(result.batch_nlive) - 1} additional batches, peak live points = {result.samples_n.max()}')
            print(f'Dynesty: log Z = {log_z:.4f} +- {error:.4f}')
        return result.samples, result.logwt, result.logl, log_z, error
