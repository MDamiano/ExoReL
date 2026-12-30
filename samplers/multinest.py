from ..__sampler import *
from ..__sampler import BAYESIAN_SAMPLER, MPIrank, _checkpoint_settings, _changed_settings

# checking for multinest library
try:
    import pymultinest

    multinest_import = True
except:
    multinest_import = False

if not multinest_import:
    raise ImportError ('ERRORS OCCURRED - Check your MultiNest installation.')


class MULTINEST(BAYESIAN_SAMPLER):
    LOG_ZERO = -1e100

    def _prior_loglike(self, cube, ndim, nparams, clr_ppf=None):
        # Save a continuous coordinate before the in-place prior transform.
        unit = cube[0]
        loglike = super()._prior_loglike(cube, ndim, nparams, clr_ppf=clr_ppf)
        if loglike <= self.REJECTED_LOGLIKE:
            # Below LOG_ZERO, MultiNest redraws initial points and loses the
            # invalid prior volume. A constant floor also biases the volume
            # shrinkage because replacements must exceed the lowest live point.
            # Break ties deterministically, with zero weight in double precision.
            return self.REJECTED_LOGLIKE * (2.0 - unit)
        return loglike

    def _prepare_checkpoint(self, prefix):
        """Protect the native MultiNest resume file with the settings that produced it."""
        settings = _checkpoint_settings(self.param, multinest=True)
        checkpoint = prefix + 'resume.dat'
        path = prefix + 'multinest_settings.json'
        if self.param['multinest_resume'] and os.path.isfile(checkpoint):
            try:
                with open(path) as saved:
                    changed = _changed_settings(saved.read(), settings)
                # A fresh run may have stopped before replacing an older checkpoint.
                if os.stat(path).st_mtime_ns > os.stat(checkpoint).st_mtime_ns:
                    changed.append('checkpoint predates settings')
            except (OSError, ValueError, AttributeError):
                changed = ['missing or invalid ExoReL settings']
            if changed:
                raise ValueError(f"Incompatible MultiNest checkpoint {checkpoint} ({', '.join(changed)}). "
                                 "Use a new output_directory or set multinest_resume=false to start fresh.")
            return

        os.makedirs(self.param['out_dir'], exist_ok=True)
        with open(path + '.pending', 'w') as pending:
            pending.write(settings)
        os.replace(path + '.pending', path)

    def run_retrieval(self):
        is_root = self._is_root()
        verbose = self.param['multinest_verbose']
        if verbose and MPIrank == 1:
            from pymultinest.run import lib_mpi
            print('MultiNest library: "' + str(lib_mpi) + '" correctly loaded.')
        prefix = self.param['out_dir'] + self.param['name_p'] + '_'
        # All ranks must stop before _prepare_run archives the parfile or enters MPI.
        error = None
        if is_root:
            try:
                self._prepare_checkpoint(prefix)
            except Exception as exc:
                error = exc
        if MPIsize > 1:
            error = MPI.COMM_WORLD.bcast(error, root=0)
        if error is not None:
            raise error
        parameters, n_params, ppf = self._prepare_run()

        def loglike(cube, ndim, nparams):
            return self._prior_loglike(cube, ndim, nparams, clr_ppf=ppf)

        if is_root and verbose:
            time1 = time.time()

        pymultinest.run(LogLikelihood=loglike,
                        Prior=None,
                        log_zero=self.LOG_ZERO,
                        n_dims=n_params,
                        multimodal=self.param['multimodal'],
                        max_modes=self.param['max_modes'],
                        outputfiles_basename=prefix,
                        importance_nested_sampling=False,
                        evidence_tolerance=self.param['ev_tolerance'],
                        n_live_points=self.param['nlive_p'],
                        resume=self.param['multinest_resume'],
                        verbose=verbose,
                        init_MPI=False)

        if is_root and verbose:
            elapsed((time.time() - time1) * (10 ** 9))

        ### POST-PROCESSING ###
        multinest_results = pymultinest.Analyzer(n_params=len(parameters), outputfiles_basename=prefix, verbose=False)

        s, mds, mds_orig = None, None, None
        if is_root:
            s = multinest_results.get_stats()
            # Non-multimodal MultiNest runs can expose only global statistics.
            mds_orig = max(1, len(s['modes']))
            if self.param['filter_multi_solutions'] and s['modes']:
                s, mds = self.filter_modes(multinest_results.get_stats())
            else:
                mds = mds_orig

            self.remove_stale_solutions(prefix, mds_orig if self.param['multimodal'] else 1)
            if self.param['multimodal'] and mds_orig > 1:
                self.store_nest_solutions(prefix)

        self._barrier()  # wait for everybody to synchronize here
        mds_orig = self._bcast(mds_orig)

        self.postprocess(prefix, parameters, n_params, multinest_results, s, mds_orig, mds)
