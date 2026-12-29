import io
import math
import multiprocessing
import os
import traceback
import warnings
from contextlib import contextmanager
from types import SimpleNamespace

from scipy.sparse.csgraph import connected_components

from ..__sampler import *
from ..__sampler import BAYESIAN_SAMPLER, MPIrank, MPIsize, _checkpoint_settings, _changed_settings

try:
    from nautilus import Sampler
except ImportError as exc:
    raise ImportError("optimizer='nautilus' requires the Nautilus sampler: "
                      "pip install nautilus-sampler (and h5py for checkpoints).") from exc


def _unit_cube(x):
    """Identity prior: the physical transform runs inside the likelihood, as with MultiNest."""
    return x


class _MPILikelihood:
    """Distribute each vectorized Nautilus batch over the existing MPI ranks."""

    def __init__(self, comm, loglike):
        self.comm = comm
        self.loglike = loglike

    def _evaluate(self, chunk):
        # Every rank must reach gather, even when a prior or likelihood fails.
        try:
            result = np.array([self.loglike(point) for point in chunk], dtype=float)
        except Exception:
            result = traceback.format_exc()
        return self.comm.gather(result, root=0)

    def __call__(self, points):
        """Rank zero evaluates its own chunk and restores the original point order."""
        chunk = self.comm.scatter(np.array_split(points, self.comm.size), root=0)
        results = self._evaluate(chunk)
        for rank, result in enumerate(results):
            if isinstance(result, str):
                raise RuntimeError(f'Nautilus likelihood failed on MPI rank {rank}:\n{result}')
        return np.concatenate(results)

    def serve(self):
        """Worker ranks keep their model tables local between batches."""
        while (chunk := self.comm.scatter(None, root=0)) is not None:
            self._evaluate(chunk)

    def stop(self):
        self.comm.scatter([None] * self.comm.size, root=0)


def separate_modes(unit, weights, max_modes, n_draws=4000, overlap=0.05, seed=42, patience=5):
    """Label weighted unit-cube samples by posterior mode.

    A Gaussian mixture is fitted to equal-weight draws, with its size chosen by
    BIC. Components whose samples cannot be told apart (more than ``overlap`` of
    the smaller one's posterior-weighted responsibility is shared) are merged,
    so a curved or skewed mode described by several Gaussians stays a single
    mode. The search stops ``patience`` sizes past the best BIC, since BIC can
    plateau before falling again. Labels are sorted by decreasing posterior mass.
    """
    from sklearn.mixture import GaussianMixture  # Installed with nautilus-sampler.

    rng = np.random.default_rng(seed)
    p = weights / weights.sum()
    draws = np.unique(unit[rng.choice(len(unit), min(n_draws, len(unit)), p=p)], axis=0)
    center, scale = draws.mean(axis=0), draws.std(axis=0)
    scale[scale == 0] = 1.0
    z = (draws - center) / scale

    best = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # Convergence warnings for unneeded components.
        for k in range(1, max_modes + 1):
            if len(z) < 5 * k * (z.shape[1] + 1):
                break
            gmm = GaussianMixture(k, n_init=3, random_state=seed).fit(z)
            bic = gmm.bic(z)
            if best is None or bic < best[0]:
                best = (bic, gmm)
            elif k > best[1].n_components + patience:
                break
    if best is None or best[1].n_components == 1:
        return np.zeros(len(unit), dtype=int)

    gmm = best[1]
    # Judge overlap with every sample's posterior weight. The unique draws
    # under-represent heavily weighted points, so counting each one once can
    # open a spurious gap where the density actually peaks.
    resp = gmm.predict_proba((unit - center) / scale)
    mass = p @ resp
    shared = np.minimum(resp[:, :, None], resp[:, None, :]).T @ p
    linked = shared > overlap * np.maximum(np.minimum(mass[:, None], mass[None, :]), 1e-300)
    _, group = connected_components(linked, directed=False)
    labels = group[resp.argmax(axis=1)]
    order = np.argsort(-np.bincount(labels, weights=p, minlength=group.max() + 1))
    return np.argsort(order)[labels]


def write_if_changed(path, write):
    """Write ``path`` with ``write(file)``, leaving it untouched if the content is unchanged.

    Resuming a finished checkpoint reproduces the same posterior; keeping the
    file's modification time lets the cached posterior spectra be reused.
    """
    buffer = io.StringIO()
    write(buffer)
    content = buffer.getvalue()
    if os.path.isfile(path):
        with open(path) as existing:
            if existing.read() == content:
                return
    with open(path, 'w') as output:
        output.write(content)


class _CheckpointSampler(Sampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A resumed, explored sampler no longer reports f_live. Restore the
        # recorded value before a full write can recreate the checkpoint.
        if getattr(self, 'explored', False):
            import h5py
            with h5py.File(self.filepath, 'r') as checkpoint:
                self._last_f_live = checkpoint.attrs['exorel_f_live']

    @property
    def f_live(self):
        # Nautilus returns None once exploration ends. Keep its final stopping check.
        fraction = super().f_live
        if fraction is not None:
            self._last_f_live = fraction
        return fraction

    def write(self, filepath, overwrite=False):
        # Nautilus recreates the file on every full write, including during exploration.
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


class NAUTILUS(BAYESIAN_SAMPLER):
    def _nautilus_loglike(self, unit):
        cube = np.array(unit, dtype=float)
        loglike = self._prior_loglike(cube, len(cube), len(cube), clr_ppf=self._ppf)
        return -np.inf if loglike <= self.REJECTED_LOGLIKE else loglike

    def _physical(self, unit):
        cube = np.array(unit, dtype=float)
        self._transform_prior(cube, clr_ppf=self._ppf)
        return cube

    def _parallel_spectra(self, prefix, mds_orig):
        if MPIsize > 1:
            workers = min(MPIsize, int(self.param['n_likelihood_data']))
            if workers < 1:
                raise ValueError("'n_likelihood_data' must be a positive integer.")
            with self._mpi_stage():
                if MPIrank < workers:
                    self.calc_spectra(prefix, mds_orig, rank=MPIrank, size=workers)
            return workers
        workers = min(self.param['n_cpus'], int(self.param['n_likelihood_data']))
        if workers <= 1:
            self.calc_spectra(prefix, mds_orig, rank=0, size=1)
            return 1
        with multiprocessing.Pool(workers) as pool:
            pool.starmap(self.calc_spectra, [(prefix, mds_orig, rank, workers) for rank in range(workers)])
        return workers

    @contextmanager
    def _mpi_stage(self):
        """Report failures to all ranks before any enters the next collective."""
        if MPIsize == 1:
            yield
            return
        try:
            yield
        except Exception as exc:
            MPI.COMM_WORLD.allgather(f'{type(exc).__name__}: {exc}')
            raise
        for rank, error in enumerate(MPI.COMM_WORLD.allgather(None)):
            if error is not None:
                raise RuntimeError(f'Nautilus failed on MPI rank {rank}: {error}')

    def run_retrieval(self):
        if MPIsize == 1 and any(int(os.environ.get(key, 1)) > 1
                                for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE')):
            raise RuntimeError('MPI launch detected but mpi4py sees only one rank. '
                               'Check that mpi4py matches the MPI launcher.')
        is_root = self._is_root()
        prefix = self.param['out_dir'] + self.param['name_p'] + '_'
        checkpoint = prefix + 'checkpoint.hdf5' if self.param['nautilus_resume'] else None
        settings = None
        # Before _prepare_run archives the new parfile next to the old checkpoint.
        with self._mpi_stage():
            if is_root and checkpoint:
                settings = _checkpoint_settings(self.param)
                check_checkpoint(checkpoint, retrieval_par_and_npar(self.param)[1], self.param['nlive_p'],
                                 settings, f_live=self.param['nautilus_f_live'])
        parameters, n_params, self._ppf = self._prepare_run()

        distributed = None
        if MPIsize > 1:
            distributed = _MPILikelihood(MPI.COMM_WORLD, self._nautilus_loglike)
            if is_root:
                print(f'Nautilus: using {MPIsize} MPI ranks for likelihoods (n_cpus ignored).', flush=True)

        results = s = mds_orig = mds = None
        with self._mpi_stage():
            if is_root:
                try:
                    sampler = self._sample(n_params, checkpoint, distributed, settings)
                finally:
                    if distributed is not None:
                        distributed.stop()
                results, s, mds_orig, mds = self._write_posterior(sampler, prefix)
            else:
                distributed.serve()

        mds_orig = self._bcast(mds_orig)
        self.postprocess(prefix, parameters, n_params, results, s, mds_orig, mds,
                         chains=[prefix + '.txt', prefix + 'mode_labels.dat'],
                         spectra=self._parallel_spectra)

    def _sample(self, n_params, checkpoint, distributed, settings=None):
        if checkpoint and settings is None:
            settings = _checkpoint_settings(self.param)
            check_checkpoint(checkpoint, n_params, self.param['nlive_p'], settings,
                             f_live=self.param['nautilus_f_live'])
        if distributed is None:
            likelihood = self._nautilus_loglike
            options = dict(pool=self.param['n_cpus'])
        else:
            # Match Nautilus's default batch rule: a full multiple of the
            # worker count with at least 100 points. No local process pools.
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
            # Nautilus does not shut down the worker pool it creates from an integer.
            pool = getattr(getattr(sampler, 'pool_l', None), 'pool', None)
            if pool is not None:
                pool.close()
                pool.join()
        elapsed((time.time() - time1) * (10 ** 9))
        return sampler

    def _write_posterior(self, sampler, prefix):
        # Store the posterior in MultiNest's chain layout: weight, -2 lnL, parameters.
        points, log_w, log_l = sampler.posterior()
        keep = np.isfinite(log_w) & np.isfinite(log_l)
        points, log_l = points[keep], log_l[keep]
        weights = np.exp(log_w[keep] - np.max(log_w[keep]))
        weights /= weights.sum()
        samples = np.array([self._physical(point) for point in points])
        chain = np.column_stack((weights, -2.0 * log_l, samples))
        write_if_changed(prefix + '.txt', lambda f: np.savetxt(f, chain))

        labels = np.zeros(len(chain), dtype=int)
        if self.param['multimodal']:
            labels = separate_modes(points, weights, self.param['max_modes'])
        mds_orig = labels.max() + 1

        # Nautilus's statistical log Z uncertainty is ~1/sqrt(N_eff); systematic
        # errors are checked by re-running with different live points.
        modes = []
        for index in range(mds_orig):
            member = labels == index
            w = weights[member]
            n_eff = w.sum() ** 2 / np.sum(w ** 2) if mds_orig > 1 else sampler.n_eff
            mean = w @ samples[member] / w.sum()
            modes.append({
                'index': index,
                # Each mode holds a share of the global evidence proportional to its weight.
                'local log-evidence': sampler.log_z + np.log(w.sum()),
                'local log-evidence error': 1.0 / np.sqrt(n_eff) if n_eff > 0 else np.nan,
                'mean': list(mean),
                'sigma': list(np.sqrt(w @ (samples[member] - mean) ** 2 / w.sum())),
                'maximum': list(samples[member][np.argmax(log_l[member])]),  # Maximum likelihood.
            })
        log_z_err = 1.0 / np.sqrt(sampler.n_eff) if sampler.n_eff > 0 else np.nan
        stats = {'global evidence': sampler.log_z, 'global evidence error': log_z_err, 'modes': modes}
        print(f'Nautilus: log Z = {sampler.log_z:.2f} +- {log_z_err:.2f}, effective samples = {sampler.n_eff:.0f}, '
              f'likelihood calls = {sampler.n_like}, modes = {mds_orig}')

        # The posterior spectra derive from the chain and its mode assignment;
        # an unchanged file keeps its timestamp, so cached spectra stay valid.
        write_if_changed(prefix + 'mode_labels.dat', lambda f: np.savetxt(f, labels, fmt='%d'))
        self.remove_stale_solutions(prefix, mds_orig)
        if mds_orig == 1 and os.path.exists(prefix + 'post_separate.dat'):
            os.remove(prefix + 'post_separate.dat')  # Left by an earlier multimodal run.
        if mds_orig > 1:
            # MultiNest's per-mode layout: modes separated by two blank lines.
            def write_modes(separate):
                for index in range(mds_orig):
                    separate.write('\n\n')
                    np.savetxt(separate, chain[labels == index])
            write_if_changed(prefix + 'post_separate.dat', write_modes)
            self.store_nest_solutions(prefix)

        s, mds = stats, mds_orig
        if self.param['filter_multi_solutions'] and mds_orig > 1:
            s, mds = self.filter_modes(copy.deepcopy(stats))
        results = SimpleNamespace(
            get_data=lambda: np.loadtxt(prefix + '.txt', ndmin=2),
            get_stats=lambda: copy.deepcopy(stats),
        )
        return results, s, mds_orig, mds
