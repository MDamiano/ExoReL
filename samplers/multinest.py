from ..__sampler import *
from ..__sampler import BAYESIAN_SAMPLER, MPIrank

# checking for multinest library
try:
    import pymultinest

    multinest_import = True
except:
    multinest_import = False

if multinest_import:
    if MPIrank == 1:
        from pymultinest.run import lib_mpi

        print('MultiNest library: "' + str(lib_mpi) + '" correctly loaded.')
else:
    raise ImportError ('ERRORS OCCURRED - Check your MultiNest installation.')


class MULTINEST(BAYESIAN_SAMPLER):
    def run_retrieval(self):
        is_root = self._is_root()
        parameters, n_params, ppf = self._prepare_run()

        def loglike(cube, ndim, nparams):
            return self._prior_loglike(cube, ndim, nparams, clr_ppf=ppf)

        if is_root:
            time1 = time.time()

        pymultinest.run(LogLikelihood=loglike,
                        Prior=None,
                        log_zero=-1e100,
                        n_dims=n_params,
                        multimodal=self.param['multimodal'],
                        max_modes=self.param['max_modes'],
                        outputfiles_basename=self.param['out_dir'] + self.param['name_p'] + '_',
                        importance_nested_sampling=False,
                        evidence_tolerance=self.param['ev_tolerance'],
                        n_live_points=self.param['nlive_p'],
                        resume=self.param['multinest_resume'],
                        verbose=self.param['multinest_verbose'],
                        init_MPI=False)

        if is_root:  # Plot Nest_spectrum
            time2 = time.time()
            elapsed((time2 - time1) * (10 ** 9))

        prefix = self.param['out_dir'] + self.param['name_p'] + '_'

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
