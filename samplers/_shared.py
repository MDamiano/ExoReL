import copy
import io
import json
import multiprocessing
import os
import traceback
import warnings
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import connected_components

from .. import __sampler as shared
from ..__sampler import BAYESIAN_SAMPLER, MPIrank, MPIsize


def _set_likelihood(function):
    global _likelihood
    _likelihood = function


def worker_loglike(point):
    """Evaluate a point using the model loaded on this worker."""
    return _likelihood(point)


def checkpoint_settings(param, version, keys):
    """Record model inputs and sampler settings needed to continue a retrieval."""
    settings = json.loads(shared._checkpoint_settings(param))
    settings.update({key: param[key] for key in keys})
    settings['sampler_version'] = version
    return json.dumps(settings, sort_keys=True)


def check_settings(path, saved, settings):
    """Reject incompatible checkpoints before archiving the new parameter file."""
    try:
        changed = shared._changed_settings(saved, settings)
    except (TypeError, ValueError, AttributeError):
        changed = ['missing or invalid settings']
    if changed:
        name = json.loads(settings)['optimizer']
        raise ValueError(f"Incompatible checkpoint {path} ({', '.join(changed)}). "
                         f"Use a new output_directory or set {name}_resume=false to start fresh.")


class _MPILikelihood:
    """Map ordered sampling tasks across the existing MPI ranks."""

    def __init__(self, comm, loglike):
        self.comm = comm
        self.loglike = loglike

    def _evaluate(self, task):
        try:
            function, chunk = task if isinstance(task, tuple) else (self.loglike, task)
            result = list(map(function, chunk))
        except Exception:
            result = traceback.format_exc()
        return self.comm.gather(result, root=0)

    def _dispatch(self, tasks):
        results = self._evaluate(self.comm.scatter(tasks, root=0))
        for rank, result in enumerate(results):
            if isinstance(result, str):
                raise RuntimeError(f'Sampler likelihood failed on MPI rank {rank}:\n{result}')
        return results

    def __call__(self, points):
        return np.concatenate(self._dispatch(np.array_split(points, self.comm.size)))

    def map(self, function, inputs):
        items = list(inputs)
        edges = np.linspace(0, len(items), self.comm.size + 1, dtype=int)
        tasks = [(function, items[a:b]) for a, b in zip(edges, edges[1:])]
        return [item for chunk in self._dispatch(tasks) for item in chunk]

    def serve(self):
        while (task := self.comm.scatter(None, root=0)) is not None:
            self._evaluate(task)

    def stop(self):
        self.comm.scatter([None] * self.comm.size, root=0)


def separate_modes(unit, weights, max_modes, n_draws=4000, overlap=0.05, seed=42, patience=5):
    """Group weighted unit-cube samples by posterior mode."""
    from sklearn.mixture import GaussianMixture

    rng = np.random.default_rng(seed)
    p = weights / weights.sum()
    draws = np.unique(unit[rng.choice(len(unit), min(n_draws, len(unit)), p=p)], axis=0)
    center, scale = draws.mean(axis=0), draws.std(axis=0)
    scale[scale == 0] = 1.0
    z = (draws - center) / scale

    best = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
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
    resp = gmm.predict_proba((unit - center) / scale)
    mass = p @ resp
    common = np.minimum(resp[:, :, None], resp[:, None, :]).T @ p
    linked = common > overlap * np.maximum(np.minimum(mass[:, None], mass[None, :]), 1e-300)
    _, group = connected_components(linked, directed=False)
    labels = group[resp.argmax(axis=1)]
    order = np.argsort(-np.bincount(labels, weights=p, minlength=group.max() + 1))
    return np.argsort(order)[labels]


def write_if_changed(path, write):
    """Write changed posterior products."""
    buffer = io.StringIO()
    write(buffer)
    content = buffer.getvalue()
    if os.path.isfile(path):
        with open(path) as existing:
            if existing.read() == content:
                return
    with open(path, 'w') as output:
        output.write(content)


class PosteriorSampler(BAYESIAN_SAMPLER):
    """Run unit-cube samplers and export their weighted posterior samples."""

    def _unit_loglike(self, unit):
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
            shared.MPI.COMM_WORLD.allgather(f'{type(exc).__name__}: {exc}')
            raise
        for rank, error in enumerate(shared.MPI.COMM_WORLD.allgather(None)):
            if error is not None:
                raise RuntimeError(f'Sampler failed on MPI rank {rank}: {error}')

    def run_retrieval(self):
        if MPIsize == 1 and any(int(os.environ.get(key, 1)) > 1
                                for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE')):
            raise RuntimeError('MPI launch detected but mpi4py sees only one rank. '
                               'Check that mpi4py matches the MPI launcher.')
        is_root = self._is_root()
        prefix = self.param['out_dir'] + self.param['name_p'] + '_'
        with self._mpi_stage():
            options = self._sampling_options(prefix) if is_root else None
        parameters, n_params, self._ppf = self._prepare_run()
        results = s = mds_orig = mds = None
        with self._mpi_stage():
            posterior = self._sample_ranks(n_params, options)
            if is_root:
                results, s, mds_orig, mds = self._write_posterior(posterior, prefix)

        mds_orig = self._bcast(mds_orig)
        self.postprocess(prefix, parameters, n_params, results, s, mds_orig, mds,
                         chains=[prefix + '.txt', prefix + 'mode_labels.dat'],
                         spectra=self._parallel_spectra)

    def _sampling_options(self, prefix):
        return {}

    def _sample_ranks(self, n_params, options):
        if MPIsize == 1:
            return self._draw(n_params, None, **options)
        distributed = _MPILikelihood(shared.MPI.COMM_WORLD, self._unit_loglike)
        _set_likelihood(self._unit_loglike)
        try:
            if self._is_root():
                return self._draw(n_params, distributed, **options)
            distributed.serve()
        finally:
            _set_likelihood(None)
            if self._is_root():
                distributed.stop()

    def _draw(self, n_params, distributed, **options):
        if distributed is not None or self.param['n_cpus'] == 1:
            return self._sample(n_params, distributed, MPIsize, **options)
        workers = self.param['n_cpus']
        with multiprocessing.Pool(workers, initializer=_set_likelihood, initargs=(self._unit_loglike,)) as pool:
            return self._sample(n_params, pool, workers, **options)

    def _write_posterior(self, posterior, prefix, split=separate_modes, mode_error=None):
        points, log_w, log_l, log_z, log_z_err = posterior
        keep = np.isfinite(log_w) & np.isfinite(log_l) & (log_l > self.REJECTED_LOGLIKE)
        if not np.any(keep):
            raise ValueError('Sampler returned no valid posterior samples.')
        points, log_l = points[keep], log_l[keep]
        weights = np.exp(log_w[keep] - np.max(log_w[keep]))
        weights /= weights.sum()
        samples = np.array([self._physical(point) for point in points])
        chain = np.column_stack((weights, -2.0 * log_l, samples))
        write_if_changed(prefix + '.txt', lambda f: np.savetxt(f, chain))

        labels = np.zeros(len(chain), dtype=int)
        if split is not None and np.isfinite(log_z) and self.param['multimodal']:
            labels = split(points, weights, self.param['max_modes'])

        mds_orig = int(labels.max()) + 1
        modes = []
        for index in range(mds_orig):
            member = labels == index
            w = weights[member]
            error = log_z_err
            if mds_orig > 1:
                error = mode_error(w) if mode_error else np.nan
            mean = w @ samples[member] / w.sum()
            modes.append({
                'index': index,
                'local log-evidence': log_z + np.log(w.sum()),
                'local log-evidence error': error,
                'mean': list(mean),
                'sigma': list(np.sqrt(w @ (samples[member] - mean) ** 2 / w.sum())),
                'maximum': list(samples[member][np.argmax(log_l[member])]),
            })
        stats = {'global evidence': log_z, 'global evidence error': log_z_err, 'modes': modes}

        write_if_changed(prefix + 'mode_labels.dat', lambda f: np.savetxt(f, labels, fmt='%d'))
        self.remove_stale_solutions(prefix, mds_orig)
        if mds_orig == 1 and os.path.exists(prefix + 'post_separate.dat'):
            os.remove(prefix + 'post_separate.dat')
        if mds_orig > 1:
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
