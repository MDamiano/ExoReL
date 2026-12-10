import io
import multiprocessing
import os
import warnings
from types import SimpleNamespace

from scipy.sparse.csgraph import connected_components

from ..__sampler import *
from ..__sampler import BAYESIAN_SAMPLER, MPIsize

try:
    from nautilus import Sampler
except ImportError as exc:
    raise ImportError("optimizer='nautilus' requires the Nautilus sampler: "
                      "pip install nautilus-sampler (and h5py for checkpoints).") from exc


def _unit_cube(x):
    """Identity prior: the physical transform runs inside the likelihood, as with MultiNest."""
    return x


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


def check_checkpoint(filepath, n_dim, n_live):
    """Refuse to resume a checkpoint written with a different n_dim or n_live.

    Nautilus stores these settings but does not compare them on resume, so it
    would silently continue the earlier run. Changes to priors, data, or the
    model are not stored and cannot be detected.
    """
    if filepath is None or not os.path.isfile(filepath):
        return
    import h5py

    with h5py.File(filepath, 'r') as checkpoint:
        stored = checkpoint['sampler'].attrs
        mismatched = [f'{name}={int(stored[name])} (now {value})'
                      for name, value in (('n_dim', n_dim), ('n_live', n_live))
                      if name in stored and int(stored[name]) != value]
    if mismatched:
        raise ValueError(f"The Nautilus checkpoint {filepath} was written with "
                         f"{', '.join(mismatched)}. Delete it, use a new output_directory, "
                         "or set nautilus_resume=false to start a new run.")


class NAUTILUS(BAYESIAN_SAMPLER):
    def _nautilus_loglike(self, unit):
        cube = np.array(unit, dtype=float)
        loglike = self._prior_loglike(cube, len(cube), len(cube), clr_ppf=self._ppf)
        return -np.inf if loglike <= -1e99 else loglike  # Rejected samples get zero weight.

    def _physical(self, unit):
        cube = np.array(unit, dtype=float)
        self._transform_prior(cube, clr_ppf=self._ppf)
        return cube

    def _parallel_spectra(self, prefix, mds_orig):
        workers = min(self.param['n_cpus'], int(self.param['n_likelihood_data']))
        if workers <= 1:
            self.calc_spectra(prefix, mds_orig, rank=0, size=1)
            return 1
        with multiprocessing.Pool(workers) as pool:
            pool.starmap(self.calc_spectra, [(prefix, mds_orig, rank, workers) for rank in range(workers)])
        return workers

    def run_retrieval(self):
        if MPIsize > 1:
            raise RuntimeError("Nautilus parallelizes with multiprocessing: run without mpirun "
                               "and set 'n_cpus' instead.")
        prefix = self.param['out_dir'] + self.param['name_p'] + '_'
        checkpoint = prefix + 'checkpoint.hdf5' if self.param['nautilus_resume'] else None
        # Before _prepare_run archives the new parfile next to the old checkpoint.
        check_checkpoint(checkpoint, retrieval_par_and_npar(self.param)[1], self.param['nlive_p'])
        parameters, n_params, self._ppf = self._prepare_run()
        sampler = Sampler(
            _unit_cube, self._nautilus_loglike, n_dim=n_params, n_live=self.param['nlive_p'],
            pool=self.param['n_cpus'], resume=True, filepath=checkpoint,
        )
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
        self.postprocess(prefix, parameters, n_params, results, s, mds_orig, mds,
                         chains=[prefix + '.txt', prefix + 'mode_labels.dat'],
                         spectra=self._parallel_spectra)
