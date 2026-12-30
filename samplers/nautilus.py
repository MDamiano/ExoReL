import math
import multiprocessing
import os
import time

import numpy as np

from ..__sampler import MPIsize, _checkpoint_settings, _changed_settings, elapsed, retrieval_par_and_npar
from ._shared import PosteriorSampler, _MPILikelihood, separate_modes

try:
    from nautilus import Sampler
except ImportError as exc:
    raise ImportError("optimizer='nautilus' requires the Nautilus sampler: "
                      "pip install nautilus-sampler (and h5py for checkpoints).") from exc


def _unit_cube(x):
    """Identity prior: the physical transform runs inside the likelihood, as with MultiNest."""
    return x


class _CheckpointSampler(Sampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, 'explored', False):
            import h5py
            with h5py.File(self.filepath, 'r') as checkpoint:
                self._last_f_live = checkpoint.attrs['exorel_f_live']

    @property
    def f_live(self):
        fraction = super().f_live
        if fraction is not None:
            self._last_f_live = fraction
        return fraction

    def write(self, filepath, overwrite=False):
        import h5py
        super().write(filepath, overwrite=overwrite)
        with h5py.File(filepath, 'r+') as checkpoint:
            checkpoint.attrs['exorel_settings'] = self.exorel_settings
            if self.explored:
                checkpoint.attrs['exorel_f_live'] = self._last_f_live


def check_checkpoint(filepath, n_dim, n_live, settings=None, f_live=None):
    """Reject incompatible runs before replacing the archived parameter file."""
    if filepath is None or not os.path.isfile(filepath):
        return
    import h5py

    with h5py.File(filepath, 'r') as checkpoint:
        stored = checkpoint['sampler'].attrs
        mismatched = [f'{name}={int(stored[name])} (now {value})'
                      for name, value in (('n_dim', n_dim), ('n_live', n_live))
                      if name in stored and int(stored[name]) != value]
        if 'exorel_settings' not in checkpoint.attrs:
            mismatched.append('missing ExoReL settings (legacy checkpoint)')
        elif settings is not None:
            mismatched.extend(_changed_settings(checkpoint.attrs['exorel_settings'], settings))
        if stored.get('explored') and f_live is not None:
            achieved = checkpoint.attrs.get('exorel_f_live')
            if achieved is None or not np.isfinite(achieved):
                mismatched.append('completed exploration has no recorded nautilus_f_live')
            elif achieved > f_live:
                mismatched.append(f'exploration ended at f_live={achieved:.6g}, '
                                  f'requested nautilus_f_live={f_live:.6g} requires a fresh run')
    if mismatched:
        raise ValueError(f"Incompatible Nautilus checkpoint {filepath} ({', '.join(mismatched)}). "
                         "Delete it only if you no longer need the checkpoint. "
                         "Use a new output_directory to preserve the old run.")


class NAUTILUS(PosteriorSampler):
    _nautilus_loglike = PosteriorSampler._unit_loglike

    def _unit_loglike(self, unit):
        return self._nautilus_loglike(unit)

    def _sampling_options(self, prefix):
        checkpoint = prefix + 'checkpoint.hdf5' if self.param['nautilus_resume'] else None
        settings = None
        if checkpoint:
            settings = _checkpoint_settings(self.param)
            check_checkpoint(checkpoint, retrieval_par_and_npar(self.param)[1], self.param['nlive_p'],
                             settings, f_live=self.param['nautilus_f_live'])
        return dict(checkpoint=checkpoint, settings=settings)

    def _draw(self, n_params, distributed, checkpoint, settings):
        return self._sample(n_params, checkpoint, distributed, settings)

    def _sample(self, n_params, checkpoint, distributed, settings=None):
        if checkpoint and settings is None:
            settings = _checkpoint_settings(self.param)
            check_checkpoint(checkpoint, n_params, self.param['nlive_p'], settings,
                             f_live=self.param['nautilus_f_live'])
        if distributed is None:
            likelihood = self._nautilus_loglike
            options = dict(pool=self.param['n_cpus'])
        else:
            likelihood = distributed
            options = dict(vectorized=True, n_batch=math.ceil(100 / MPIsize) * MPIsize)
        engine = _CheckpointSampler if checkpoint else Sampler
        sampler = engine(
            _unit_cube, likelihood, n_dim=n_params, n_live=self.param['nlive_p'],
            resume=True, filepath=checkpoint, **options,
        )
        sampler.exorel_settings = settings
        time1 = time.time()
        try:
            sampler.run(f_live=self.param['nautilus_f_live'], n_eff=self.param['nautilus_n_eff'],
                        discard_exploration=True, verbose=self.param['nautilus_verbose'])
        finally:
            pool = getattr(getattr(sampler, 'pool_l', None), 'pool', None)
            if pool is not None:
                pool.close()
                pool.join()
        if self.param['nautilus_verbose']:
            elapsed((time.time() - time1) * (10 ** 9))
        return sampler

    def _write_posterior(self, sampler, prefix):
        log_z_err = 1.0 / np.sqrt(sampler.n_eff) if sampler.n_eff > 0 else np.nan
        posterior = (*sampler.posterior(), sampler.log_z, log_z_err)
        output = super()._write_posterior(posterior, prefix, separate_modes, lambda w: np.linalg.norm(w) / w.sum())
        if self.param['nautilus_verbose']:
            print(f'Nautilus: log Z = {sampler.log_z:.2f} +- {log_z_err:.2f}, effective samples = {sampler.n_eff:.0f}, '
                  f'likelihood calls = {sampler.n_like}, modes = {output[2]}')
        return output
