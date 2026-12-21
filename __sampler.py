import hashlib
import shutil

from .__basics import *
from .__utils import *
from .__utils import (_PRESSURE_LOG10_PA, _C_WAVELENGTH_M,
                      _standard_pressure_grid, _c_wavelength_grid)
from .__forward import (
    apply_forward_evaluation,
    forward,
    prepare_forward_parameters,
)
from .__plotting import *
from .__plotting import _posterior_observation_grid
from .utils.likelihood import gaussian_loglike
from .utils.prior import (Mp_Rp_prior, gaussian_prior, uniform_prior,
                          coupled_thermal_prior, conditional_water_prior,
                          THERMAL_PARAMETERS)
from .utils.thermodynamics import InvalidAtmosphereError
from .utils.warnings_and_errors import InvalidVMRCompositionError
from . import __version__, __fmod_version__, __network_version__

# trying to initiate MPI parallelization
try:
    from mpi4py import MPI

    MPIrank = MPI.COMM_WORLD.Get_rank()
    MPIsize = MPI.COMM_WORLD.Get_size()
    MPIimport = True
except ImportError:
    MPIimport = False
    MPIrank = 0
    MPIsize = 1

if MPIimport:
    if MPIrank == 1:
        print('MPI enabled. Running on ' + str(MPIsize) + ' cores')
else:
    print('MPI disabled')


_CHECKPOINT_GRIDS = {
    'P_standard': (_standard_pressure_grid, {'log10_arange_Pa': list(_PRESSURE_LOG10_PA)}),
    'wl_C_grid': (_c_wavelength_grid, {'logspace_m': list(_C_WAVELENGTH_M)}),
}

# ExoReL 3.2.1 stored only hashes. Reproduced with SVML pow8_ha and macOS
# arm64 respectively, these grids differ by at most one float64 step.
_LEGACY_PRESSURE_GRIDS = (
    ['float64', [1201], '1717e9a292bfa44e4a27ce04a58916802f8966ce6b8b8c7f5e7c11b6d4a995b3'],
    ['float64', [1201], 'f78557c4219eb8edc6b17fc316e8cae77c41994a75cac7455cb323018f2a1d1b'],
)


def _array_signature(value):
    # Preserve every numerical bit, independent of the machine's byte order.
    dtype = str(value.dtype)
    if value.dtype.kind in 'iufc':
        dtype = value.dtype.name
        value = value.astype(value.dtype.newbyteorder('<'), copy=False)
    return [dtype, list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]


def _checkpoint_settings(param, *, multinest=False):
    """Record the prior and likelihood inputs, independent of execution and plotting."""
    ignored = {
        'n_cpus', 'verbose', 'multimodal', 'max_modes', 'filter_multi_solutions',
        'calc_likelihood_data', 'n_likelihood_data', 'corner_selected_params', 'truths',
        'elpd_reference', 'file_output_name', 'output_directory', 'out_dir', 'wkg_dir',
        'parfile_path', 'pkg_dir', 'fitting_parameters', 'model_n_par', 'spec_sample',
        'formatted_labels', '_stellar_source_cache', '_stellar_source_message_emitted', 'nlive_p',
    }
    if multinest:
        ignored.difference_update(('nlive_p', 'multimodal', 'max_modes'))
    settings = {k: v for k, v in param.items()
                if k not in ignored and not k.startswith(('nautilus_', 'plot_', 'multinest_'))}
    # Only built-in grids may differ by roundoff in log10/power across platforms.
    for key, (generate, definition) in _CHECKPOINT_GRIDS.items():
        grid = settings.get(key)
        if isinstance(grid, np.ndarray) and grid.dtype.type is np.float64:
            reference = generate()
            if grid.shape == reference.shape and np.allclose(grid, reference, rtol=1e-14, atol=0):
                settings[key] = definition
    settings['versions'] = [__version__, __fmod_version__, __network_version__]
    settings['parameters'] = retrieval_par_and_npar(param)[0]
    if param['gas_par_space'] in ('clr', 'centered_log_ratio') and param['mod_prior']:
        filename = f"prior_cube_{len(param['fit_molecules'])}gas.dat"
        with open(os.path.join(param['pkg_dir'], 'forward_mod', 'Data', 'prior', filename), 'rb') as f:
            settings['clr_prior'] = hashlib.file_digest(f, 'sha256').hexdigest()
    if param['physics_model'] == 'dataset':
        with open(os.path.join(param['dataset_dir'], 'dataset.csv'), 'rb') as f:
            settings['dataset'] = hashlib.file_digest(f, 'sha256').hexdigest()

    def encode(value):
        if isinstance(value, interp1d):
            return [value.x, value.y]
        if isinstance(value, np.ndarray) and value.ndim:
            return _array_signature(value)
        if isinstance(value, (np.generic, np.ndarray)):
            return value.item()
        raise TypeError(f'Unsupported checkpoint setting of type {type(value).__name__}')

    return json.dumps(settings, default=encode, sort_keys=True)


def _changed_settings(previous, current):
    old, new = json.loads(previous), json.loads(current)
    # Older checkpoints stored only hashes. Never infer equivalence from shape alone.
    for key, (generate, definition) in _CHECKPOINT_GRIDS.items():
        if new.get(key) == definition and isinstance(old.get(key), list):
            if old[key] == _array_signature(generate()):
                old[key] = definition
    if (new.get('P_standard') == {'log10_arange_Pa': [0., 12.01, .01]}
            and old.get('P_standard') in _LEGACY_PRESSURE_GRIDS):
        old['P_standard'] = new['P_standard']
    return [key for key in sorted(old.keys() | new.keys())
            if key not in old or key not in new or old[key] != new[key]]


class BAYESIAN_SAMPLER:
    """Sampler-independent retrieval model, likelihood, and post-processing.

    Subclasses run a specific sampler and pass its results to ``postprocess``.
    """
    rt_tables = None
    network_weights = None
    # Both backends treat values at or below this limit as zero likelihood.
    REJECTED_LOGLIKE = -1e99

    def __init__(self, par):
        self.param = par.copy()
        if par.get('PT_profile_type') == 'parametric':
            self._base_vmr = {key: copy.deepcopy(value) for key, value in par.items()
                              if key.startswith('vmr_')}
        if MPIrank == 0:
            self.param = pre_load_variables(self.param)
            self.rt_tables, self.network_weights = separate_forward_tables(self.param)
            self.param = ranges(self.param)

    def _cube_to_evaluation(self, cube, n_obs=0):
        """Map a physical MultiNest cube to the values consumed by ``forward``."""
        evaluation = {}
        par = 0
        if self.param['fit_p0'] and self.param['gas_par_space'] != 'partial_pressure':
            evaluation['P0'] = 10.0 ** cube[par]
            par += 1

        if self.param['fit_wtr_cld'] and self.param['PT_profile_type'] == 'isothermal':
            evaluation['pH2O'] = 10.0 ** cube[par]
            evaluation['dH2O'] = 10.0 ** cube[par + 1]
            evaluation['crH2O'] = 10.0 ** cube[par + 2]
            par += 3

        if (
            self.param['fit_amm_cld']
            and self.param['PT_profile_type'] == 'isothermal'
        ):
            evaluation['pNH3'] = 10.0 ** cube[par]
            evaluation['dNH3'] = 10.0 ** cube[par + 1]
            evaluation['crNH3'] = 10.0 ** cube[par + 2]
            par += 3

        if self.param['gas_par_space'] in ('centered_log_ratio', 'clr'):
            clr_values = list(
                cube[par: par + len(self.param['fit_molecules'])]
            )
            clr_values.append(-np.sum(np.asarray(clr_values)))
            vmr_values = clr_inv(clr_values)
            for index, mol in enumerate(self.param['fit_molecules']):
                evaluation[mol] = vmr_values[index]
                par += 1
            evaluation[self.param['gas_fill']] = 1.0
            for mol in self.param['fit_molecules']:
                evaluation[self.param['gas_fill']] -= evaluation[mol]
        elif self.param['gas_par_space'] in ('volume_mixing_ratio', 'vmr'):
            fitted_total = 0.0
            for mol in self.param['fit_molecules']:
                evaluation[mol] = 10.0 ** cube[par]
                fitted_total += evaluation[mol]
                par += 1
            evaluation[self.param['gas_fill']] = 1.0 - fitted_total
        elif self.param['gas_par_space'] == 'partial_pressure':
            partial_pressures = 10.0 ** np.asarray(
                cube[par: par + len(self.param['fit_molecules'])]
            )
            evaluation['P0'] = np.sum(partial_pressures)
            for mol in self.param['fit_molecules']:
                evaluation[mol] = (10.0 ** cube[par]) / evaluation['P0']
                par += 1

        if self.param['PT_profile_type'] == 'parametric':
            # Validate decoded gas abundances before radiative transfer.
            gas_param = self.param.copy()
            for molecule in self.param['fit_molecules']:
                gas_param['vmr_' + molecule] = evaluation[molecule]
            if self.param.get('gas_fill') is not None:
                gas_param['vmr_' + self.param['gas_fill']] = evaluation[self.param['gas_fill']]
            validate_vmr_composition(gas_param)

        if self.param['fit_ag']:
            if self.param['surface_albedo_parameters'] == 1:
                evaluation['ag'] = cube[par] + 0.0
                par += 1
            elif self.param['surface_albedo_parameters'] == 3:
                evaluation['ag1'] = cube[par] + 0.0
                evaluation['ag2'] = cube[par + 1] + 0.0
                evaluation['ag_x1'] = cube[par + 2] + 0.0
                par += 3
            elif self.param['surface_albedo_parameters'] == 5:
                evaluation['ag1'] = cube[par] + 0.0
                evaluation['ag2'] = cube[par + 1] + 0.0
                evaluation['ag3'] = cube[par + 2] + 0.0
                evaluation['ag_x1'] = cube[par + 3] + 0.0
                evaluation['ag_x2'] = cube[par + 4] + 0.0
                par += 5

        if self.param['fit_T']:
            if self.param['PT_profile_type'] == 'isothermal':
                evaluation['Tp'] = cube[par] + 0.0
                par += 1
            elif self.param['PT_profile_type'] == 'parametric':
                for name, value in zip(THERMAL_PARAMETERS, cube[par:par + 5]):
                    evaluation[name] = 10.0 ** value if name in ('tau_join', 'gamma') else float(value)
                par += 5

        if self.param['fit_cld_frac']:
            evaluation['cld_frac'] = float(cube[par])
            par += 1

        if self.param['fit_g']:
            evaluation['gp'] = cube[par] + 0.0
            par += 1
        if self.param['fit_Mp']:
            evaluation['Mp'] = cube[par] + 0.0
            par += 1
        if self.param['fit_Rp']:
            evaluation['Rp'] = cube[par] + 0.0
            par += 1

        if self.param['fit_p_size']:
            evaluation['p_size'] = 10.0 ** cube[par]
            par += 1
        if self.param['fit_phi']:
            evaluation['phi'] = cube[par + n_obs] * math.pi / 180.0

        return evaluation

    def _forward_cube(
        self,
        cube,
        phi=None,
        n_obs=0,
        retrieval_mode=True,
        return_native=False,
    ):
        """Evaluate one retrieval cube through the public forward pipeline."""
        evaluation = self._cube_to_evaluation(cube, n_obs=n_obs)
        forward_kwargs = {
            'evaluation': evaluation,
            'rt_tables': self.rt_tables,
            'network_weights': self.network_weights,
            'phi': phi,
            'n_obs': n_obs,
            'retrieval_mode': retrieval_mode,
            'core_number': MPIrank,
            'albedo_calc': self.param['albedo_calc'],
            'fp_over_fs': self.param['fp_over_fs'],
            'canc_metadata': True,
        }
        if return_native:
            forward_kwargs['return_native'] = True

        base_param = self.param
        if self.param['PT_profile_type'] == 'parametric':
            base_param = copy.deepcopy(self.param)
            base_param.update(copy.deepcopy(getattr(self, '_base_vmr', {})))
        if platform.system() == 'Darwin':
            return forward(base_param, **forward_kwargs)
        try:
            return forward(base_param, **forward_kwargs)
        except InvalidVMRCompositionError:
            raise
        except Exception as exc:
            if isinstance(exc, InvalidAtmosphereError) and self.param['PT_profile_type'] == 'parametric':
                raise
            import traceback

            msg = (
                f"\nForward model failed on MPI rank {MPIrank}/{MPIsize}.\n"
                + traceback.format_exc()
            )
            print(msg, file=sys.stderr, flush=True)

            try:
                os.makedirs(self.param['out_dir'], exist_ok=True)
                with open(
                    self.param['out_dir']
                    + f'mpi_rank_{MPIrank}_error.log',
                    'a',
                ) as error_file:
                    error_file.write(msg + '\n')
            except Exception:
                pass

            if MPIimport and MPIsize > 1:
                MPI.COMM_WORLD.Abort(1)

            raise

    def _observation_offset(self, cube, n_obs):
        """Positive correction to the data, never to the physical model."""
        offsets = self.param.get('offset_to_fit', [])
        key = f'spectrum{n_obs}'
        if key not in offsets:
            return 0.0
        start = retrieval_par_and_npar(self.param)[1] - len(offsets)
        return 10.0 ** cube[start + offsets.index(key)]

    def _observations(self):
        if self.param.get('obs_numb') is None:
            return [self.param['spectrum']]
        return [self.param['spectrum'][str(obs)] for obs in range(self.param['obs_numb'])]

    def _loglike(self, cube, ndim=None, nparams=None):
        """Return the retrieval log likelihood for one physical cube."""
        try:
            if self.param['obs_numb'] is None:
                model = self._forward_cube(cube)
                return gaussian_loglike(
                    self.param['spectrum']['Fplanet'],
                    model,
                    self.param['spectrum']['error_p'],
                )

            loglikelihood = 0.0
            for obs in range(self.param['obs_numb']):
                phi = (
                    None
                    if self.param['fit_phi']
                    else self.param['phi' + str(obs)]
                )
                model = self._forward_cube(
                    cube,
                    phi=phi,
                    n_obs=obs,
                )
                observation = self.param['spectrum'][str(obs)]
                data = observation['Fplanet'] + self._observation_offset(cube, obs)
                loglikelihood += gaussian_loglike(
                    data,
                    model,
                    observation['error_p'],
                )
            return loglikelihood
        except InvalidVMRCompositionError:
            return self.REJECTED_LOGLIKE
        except InvalidAtmosphereError:
            if self.param.get('PT_profile_type') == 'parametric':
                return self.REJECTED_LOGLIKE
            raise

    def _prior_loglike(self, cube, ndim, nparams, clr_ppf=None):
        """Transform and evaluate atomically, keeping rejected cubes finite."""
        unit_cube = [cube[index] for index in range(ndim)]
        try:
            self._transform_prior(cube, clr_ppf=clr_ppf)
            valid = all(np.isfinite(cube[index]) for index in range(ndim))
        except (InvalidAtmosphereError, InvalidVMRCompositionError):
            valid = False
        if not valid:
            # Even zero-weight NaNs can poison MultiNest's mode moments.
            for index, value in enumerate(unit_cube):
                cube[index] = value
            return self.REJECTED_LOGLIKE
        loglike = self._loglike(cube, ndim, nparams)
        if not np.isfinite(loglike):
            # A NaN or infinite model must not reach the sampler: reject the
            # sample, and warn once per process so a systematic failure shows.
            if not getattr(self, '_warned_nonfinite_loglike', False):
                self._warned_nonfinite_loglike = True
                values = ', '.join(f'{cube[index]:.6g}' for index in range(ndim))
                print(f'Warning: non-finite log-likelihood ({loglike}) rejected at parameters '
                      f'[{values}]. Further occurrences in this process are rejected silently.',
                      file=sys.stderr, flush=True)
            return self.REJECTED_LOGLIKE
        return loglike

    def _transform_prior(self, cube, clr_ppf=None):
        par = 0
        if self.param['fit_p0'] and self.param['gas_par_space'] != 'partial_pressure':
            cube[par] = uniform_prior(self.param, 'p0', cube[par])  # uniform prior between   3  :  11    -> P0, surface pressure
            par += 1
        if self.param['fit_wtr_cld'] and self.param['PT_profile_type'] == 'isothermal':
            cube[par] = uniform_prior(self.param, 'ptopw', cube[par])  # uniform prior between   0  :  8     -> P H2O cloud top [Pa]
            cube[par + 1] = uniform_prior(self.param, 'dcldw', cube[par + 1])  # uniform prior between   0  :  8.5   -> D H2O cloud [Pa]
            cube[par + 2] = uniform_prior(self.param, 'crh2o', cube[par + 2])  # uniform prior between -12  :  0     -> CR H2O
            par += 3

        if self.param['fit_amm_cld'] and self.param['PT_profile_type'] == 'isothermal':
            cube[par] = uniform_prior(self.param, 'ptopa', cube[par])  # uniform prior between   0  :  8     -> P NH3 cloud top [Pa]
            cube[par + 1] = uniform_prior(self.param, 'dclda', cube[par + 1])  # uniform prior between   0  :  8.5   -> D H2O cloud [Pa]
            cube[par + 2] = uniform_prior(self.param, 'crnh3', cube[par + 2])  # uniform prior between -12  :  0     -> CR NH3
            par += 3

        gas_start = par
        water_unit = None
        if self.param['PT_profile_type'] == 'parametric' and 'H2O' in self.param['fit_molecules']:
            water_unit = float(cube[gas_start + self.param['fit_molecules'].index('H2O')])
        for mol in self.param['fit_molecules']:
            if self.param['gas_par_space'] in ('centered_log_ratio', 'clr'):
                if self.param['mod_prior']:
                    cube[par] = clr_ppf[find_nearest(clr_ppf[:, 0], cube[par]), 1]  # modified prior for clr
                else:
                    cube[par] = uniform_prior(self.param, 'clr' + mol, cube[par])  # uniform clr prior between -25 : 25
            elif self.param['gas_par_space'] in ('volume_mixing_ratio', 'vmr'):
                cube[par] = uniform_prior(self.param, 'vmr' + mol, cube[par])  # uniform vmr prior between -12 : 0
            elif self.param['gas_par_space'] == 'partial_pressure':
                cube[par] = uniform_prior(self.param, 'pp' + mol, cube[par])  # uniform partial pressure prior between -10 : 10
            par += 1

        if self.param['fit_ag']:
            if self.param['surface_albedo_parameters'] == 1:
                cube[par] = uniform_prior(self.param, 'ag', cube[par])  # uniform prior between   0.0  :  0.5     -> Ag, surface albedo
                par += 1
            elif self.param['surface_albedo_parameters'] == 3:
                for surf_alb in [1, 2]:
                    cube[par + (surf_alb - 1)] = uniform_prior(self.param, 'ag' + str(surf_alb), cube[par + (surf_alb - 1)])
                cube[par + surf_alb] = uniform_prior(self.param, 'ag_x1', cube[par + surf_alb])
                par += 3
            elif self.param['surface_albedo_parameters'] == 5:
                for surf_alb in [1, 2, 3]:
                    cube[par + (surf_alb - 1)] = uniform_prior(self.param, 'ag' + str(surf_alb), cube[par + (surf_alb - 1)])
                cube[par + surf_alb] = uniform_prior(self.param, 'ag_x1', cube[par + surf_alb])
                cube[par + surf_alb + 1] = cube[par + surf_alb] + uniform_prior(self.param, 'ag_x2', cube[par + surf_alb + 1])
                par += 5

        if self.param['fit_T']:
            if self.param['PT_profile_type'] == 'isothermal':
                cube[par] = uniform_prior(self.param, 'tp', cube[par])  # uniform prior between   0  :  700   -> Tp, planetary temperature
                par += 1
            elif self.param['PT_profile_type'] == 'parametric':
                thermal_values = coupled_thermal_prior(self.param, [cube[par + j] for j in range(5)])
                for j, value in enumerate(thermal_values):
                    cube[par + j] = value
                par += 5

        if water_unit is not None:
            temperature = thermal_values[0] if self.param['fit_T'] else self.param['T_surface']
            pressure = (10.0 ** cube[0] if self.param['fit_p0']
                        and self.param['gas_par_space'] != 'partial_pressure' else self.param.get('P0'))
            coordinates = {mol: cube[gas_start + index]
                           for index, mol in enumerate(self.param['fit_molecules'])}
            water_index = gas_start + self.param['fit_molecules'].index('H2O')
            cube[water_index] = conditional_water_prior(
                self.param, water_unit, temperature, P0=pressure,
                gas_coordinates=coordinates, clr_ppf=clr_ppf)

        if self.param['fit_cld_frac']:
            cube[par] = uniform_prior(self.param, 'cld_frac', cube[par])  # Linear cloud fraction; default range [0, 1].
            par += 1

        if self.param['fit_g']:
            cube[par] = uniform_prior(self.param, 'gp', cube[par])  # uniform prior between   1.0  :  6   -> g [cm/s2]
            par += 1

        if self.param['fit_Mp'] and self.param['fit_Rp']:
            if self.param['Rp_prior_type'] != 'M_R_prior' and self.param['Mp_prior_type'] != 'M_R_prior':
                cube[par] = Mp_Rp_prior(self.param, 'Mp', cube[par])  # Mass prior - independent or gaussian
                cube[par + 1] = Mp_Rp_prior(self.param, 'Rp', cube[par + 1])  # Radius prior - independent or gaussian
                par += 2
            elif self.param['Rp_prior_type'] == 'M_R_prior' and self.param['Mp_prior_type'] != 'M_R_prior':
                cube[par] = Mp_Rp_prior(self.param, 'Mp', cube[par])  # Mass prior - independent or gaussian
                cube[par + 1] = Mp_Rp_prior(self.param, 'Rp', cube[par + 1], mp_value=cube[par])  # Radius prior - 2D prior
                par += 2
            elif self.param['Rp_prior_type'] != 'M_R_prior' and self.param['Mp_prior_type'] == 'M_R_prior':
                cube[par + 1] = Mp_Rp_prior(self.param, 'Rp', cube[par + 1])  # Radius prior - independent or gaussian
                cube[par] = Mp_Rp_prior(self.param, 'Mp', cube[par], rp_value=cube[par + 1])  # Mass prior - 2D prior
                par += 2
        elif self.param['fit_Mp'] and not self.param['fit_Rp']:
            cube[par] = Mp_Rp_prior(self.param, 'Mp', cube[par])  # Mass prior
            par += 1
        elif self.param['fit_Rp'] and not self.param['fit_Mp']:
            cube[par] = Mp_Rp_prior(self.param, 'Rp', cube[par])  # Radius prior
            par += 1

        if self.param['fit_p_size']:
            cube[par] = uniform_prior(self.param, 'p_size', cube[par])  # Particle size uniform prior
            par += 1

        if self.param['fit_phi']:
            if self.param['obs_numb'] is None:
                if self.param['phi_err'] is None:
                    cube[par] = uniform_prior(self.param, 'phi', cube[par])  # uniform prior between   0  :  180   -> deg
                else:
                    cube[par] = gaussian_prior(self.param, 'phi', cube[par])  # gaussian prior -> phi, phase angle
                par += 1
            else:
                for _ in range(0, self.param['obs_numb']):
                    cube[par] = uniform_prior(self.param, 'phi', cube[par])  # uniform prior between   0  :  180   -> deg
                    par += 1

        for _ in self.param.get('offset_to_fit', []):
            cube[par] = uniform_prior(self.param, 'offset', cube[par])
            par += 1

    def cube_to_param(self, cube, n_obs=0, prepare_atmosphere=True):
        """Decode a cube, optionally preparing the atmospheric column.

        Restore lower-boundary abundances before each evaluation so plotting
        or posterior reconstruction never uses a previously depleted column.
        """
        evaluation = self._cube_to_evaluation(cube, n_obs=n_obs)
        base_param = self.param
        if self.param['PT_profile_type'] == 'parametric':
            base_param = copy.deepcopy(self.param)
            base_param.update(copy.deepcopy(getattr(self, '_base_vmr', {})))
        prepare = prepare_forward_parameters if prepare_atmosphere else apply_forward_evaluation
        self.param = prepare(base_param, evaluation=evaluation, core_number=None)


    def calc_spectra(self, prefix, mds_orig, rank=None, size=None):
        """Evaluate each observed grid, saving models/likelihoods in wavelength order.

        ``rank``/``size`` select this worker's share of the posterior draws;
        they default to the MPI rank and size.
        """
        rank = MPIrank if rank is None else rank
        size = MPIsize if size is None else size
        def sample_from_weighted_distr(x, w, m, rng=None):
            rng = np.random.default_rng() if rng is None else rng
            x = np.asarray(x)
            w = np.asarray(w, dtype=float)
            if m <= 0:
                raise ValueError("'n_likelihood_data' must be a positive integer.")
            if not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise ValueError('Posterior weights must be finite and non-negative.')
            weight_sum = np.sum(w)
            if not np.isfinite(weight_sum) or weight_sum <= 0.0:
                raise ValueError('Posterior weights must have a positive finite sum.')
            p = w / weight_sum
            idx = rng.choice(len(x), size=m, replace=True, p=p)
            return x[idx, :]

        if rank == 0:
            print('\nCalculating the likelihood per data point')

        observations = self._observations()
        input_wavelength = np.concatenate([obs['wl'] for obs in observations])
        order = np.argsort(input_wavelength, kind='stable')
        grid = np.column_stack((
            input_wavelength,
            np.concatenate([np.full(len(obs['wl']), i) for i, obs in enumerate(observations)]),
            np.concatenate([np.arange(len(obs['wl'])) for obs in observations]),
        ))
        header = 'wavelength_micron spectrum_index row_index'
        formats = ['%.18e', '%d', '%d']
        if self.param['spectrum']['bins']:
            grid = np.column_stack((grid, *[
                np.concatenate([obs[key] for obs in observations])
                for key in ('wl_low', 'wl_high')
            ]))
            header += ' wl_low_micron wl_high_micron'
            formats += ['%.18e', '%.18e']
        # Stable sorting retains duplicate wavelengths and overlapping bins.
        grid = grid[order]
        wl_len = len(grid)
        n_samples = int(self.param['n_likelihood_data'])
        if n_samples <= 0:
            raise ValueError("'n_likelihood_data' must be a positive integer.")
        if n_samples < size:
            raise ValueError(
                "'n_likelihood_data' must be at least the number of workers."
            )
        if rank == 0:
            np.savetxt(self.param['out_dir'] + 'posterior_wavelength_grid.dat.pending',
                       grid, fmt=formats, header=header)

        distributions = []

        if mds_orig > 1:
            for i in range(0, mds_orig):
                distributions.append(np.loadtxt(prefix + f'solution{i}.txt'))
        else:
            distributions.append(np.loadtxt(prefix + '.txt'))

        for mds in range(len(distributions)):
            mc_samples = np.atleast_2d(distributions[mds])
            if mc_samples.shape[1] < 3:
                raise ValueError(
                    'Posterior sample files must contain weight, likelihood, '
                    'and at least one fitted parameter.'
                )

            loglike_dir = self.param['out_dir'] + f'loglikelihood_per_datapoint_sol{mds}/'

            os.makedirs(loglike_dir, exist_ok=True)

            sample_par = sample_from_weighted_distr(
                mc_samples[:, 2:],
                mc_samples[:, 0],
                m=n_samples,
                rng=np.random.default_rng(42),
            )

            base_per_rank, extra = divmod(n_samples, size)
            local_n = base_per_rank + (1 if rank < extra else 0)
            start_idx = rank * base_per_rank + min(rank, extra)
            stop_idx = start_idx + local_n

            samples = np.zeros((wl_len, local_n + 1))
            samples[:, 0] = grid[:, 0]
            loglike_data = np.zeros((local_n, wl_len))

            if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                temp_samples = np.full((len(self.param['P_standard']) + 2, local_n + 1), np.nan)
                temp_samples[2:, 0] = self.param['P_standard']

            for i, sample_idx in enumerate(range(start_idx, stop_idx)):
                cube = sample_par[sample_idx, :]
                models, pointwise = [None] * len(observations), [None] * len(observations)
                phases = []
                for obs, observation in enumerate(observations):
                    if self.param['fit_phi']:
                        phi = self._cube_to_evaluation(cube, n_obs=obs)['phi']
                    else:
                        phi = (self.param.get('phi') if self.param.get('obs_numb') is None
                               else self.param['phi' + str(obs)])
                    phases.append(phi)
                groups = {}
                for obs, phi in enumerate(phases):
                    # Preserve per-observation draws in the stochastic mass mode.
                    draw = obs if self.param.get('Mp_prior_type') == 'random_error' else None
                    groups.setdefault((phi, draw), []).append(obs)
                for (phi, _), indices in groups.items():
                    # Keep only one prepared atmosphere alive.
                    native_spectrum = self._forward_cube(
                        cube, phi=phi, n_obs=indices[0], retrieval_mode=False, return_native=True,
                    )
                    for obs in indices:
                        observation = observations[obs]
                        model_wavelength, model = model_finalizzation(
                            *native_spectrum, planet_albedo=self.param['albedo_calc'],
                            fp_over_fs=self.param['fp_over_fs'], n_obs=obs,
                        )
                        if not np.array_equal(model_wavelength, observation['wl']):
                            raise ValueError('Posterior spectrum wavelength grid does not match '
                                             'the input spectrum grid.')
                        models[obs] = model
                        data = observation['Fplanet'] + self._observation_offset(cube, obs)
                        error = observation['error_p']
                        chi = (data - model) / error
                        pointwise[obs] = -np.log(error * np.sqrt(2.0 * math.pi)) - 0.5 * chi * chi
                    del native_spectrum
                samples[:, i + 1] = np.concatenate(models)[order]
                loglike_data[i, :] = np.concatenate(pointwise)[order]

                # Calculate temperature profile
                if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                    evaluation = self._cube_to_evaluation(cube)
                    temp_param = prepare_forward_parameters(
                        self.param, evaluation=evaluation, core_number=None,
                        clear_clouds=True,
                    )
                    # The final boundary is the exact sampled P0, which need
                    # not be a standard-grid point. Save only supported grid
                    # temperatures and record the actual surface separately.
                    pressure = np.asarray(temp_param['P'], dtype=float)
                    temperature = np.asarray(temp_param['T'], dtype=float)
                    standard = np.asarray(self.param['P_standard'], dtype=float)
                    supported = (standard >= pressure[0]) & (standard <= pressure[-1])
                    temp_samples[2 + np.flatnonzero(supported), i + 1] = np.interp(
                        np.log(standard[supported]), np.log(pressure), temperature,
                    )
                    temp_samples[0, i + 1] = pressure[-1]
                    temp_samples[1, i + 1] = temperature[-1]

            np.savetxt(loglike_dir + 'loglike_' + str(rank) + '.dat', loglike_data)
            np.savetxt(loglike_dir + 'samples_' + str(rank) + '.dat', samples)
            np.savetxt(loglike_dir + 'samples_par_' + str(rank) + '.dat', sample_par[start_idx:stop_idx, :])
            if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                np.savetxt(loglike_dir + 'temp_samples_' + str(rank) + '.dat', temp_samples)


    def filter_modes(self, s):
        """Keep the highest-evidence mode and those within the significance threshold."""
        mds = len(s['modes'])
        if mds == 1:
            return s, mds

        max_ev, max_idx = -np.inf, 0
        for i in range(mds):
            if s['modes'][i]['local log-evidence'] > max_ev:
                max_ev = s['modes'][i]['local log-evidence'] + 0.0
                max_idx = i

        filtered_modes = [s['modes'][max_idx]]
        filtered_modes[-1]['index'] = len(filtered_modes) - 1
        for i in range(mds):
            if (
                i != max_idx
                and max_ev - s['modes'][i]['local log-evidence']
                < MULTI_SOLUTION_DELTA_LOG_EVIDENCE_THRESHOLD
            ):
                filtered_modes.append(s['modes'][i])
                filtered_modes[-1]['index'] = len(filtered_modes) - 1

        s['modes'] = filtered_modes

        filtered_count = mds - len(s['modes'])
        if filtered_count > 0:
            print(
                f"\n{filtered_count} modes have been filtered due to low "
                "significance"
            )
        return s, len(s['modes'])


    @staticmethod
    def remove_stale_solutions(prefix, n_modes):
        """Delete ``solution{i}.txt`` chains not written by a run with ``n_modes`` modes.

        Per-mode chains exist only when there are several modes, so a single-mode
        run removes them all and a multimodal run removes indices >= ``n_modes``.
        Readers that prefer the per-mode chain would otherwise report an earlier
        run's statistics. Sampler outputs such as ``post_separate.dat`` are kept.
        """
        directory = os.path.dirname(prefix) or '.'
        stem = os.path.basename(prefix) + 'solution'
        for name in os.listdir(directory):
            index = name[len(stem):-len('.txt')]
            if (name.startswith(stem) and name.endswith('.txt') and index.isdigit()
                    and (n_modes == 1 or int(index) >= n_modes)):
                os.remove(os.path.join(directory, name))

    def store_nest_solutions(self, prefix):
        """Split ``post_separate.dat`` into one ``solution{i}.txt`` chain per mode."""
        modes = []
        modes_weights = []
        modes_loglike = []
        chains = []
        chains_weights = []
        chains_loglike = []

        # separate modes. get individual samples for each mode
        # get parameter values and sample probability (=weight) for each mode
        with open(prefix + 'post_separate.dat') as f:
            lines = f.readlines()
            for idx, line in enumerate(lines):
                if idx > 2:  # skip the first two lines
                    if lines[idx - 1] == '\n' and lines[idx - 2] == '\n':
                        modes.append(chains)
                        modes_weights.append(chains_weights)
                        modes_loglike.append(chains_loglike)
                        chains = []
                        chains_weights = []
                        chains_loglike = []
                chain = [float(x) for x in line.split()[2:]]
                if len(chain) > 0:
                    chains.append(chain)
                    chains_weights.append(float(line.split()[0]))
                    chains_loglike.append(float(line.split()[1]))
            modes.append(chains)
            modes_weights.append(chains_weights)
            modes_loglike.append(chains_loglike)
        modes_array = []
        for mode in modes:
            mode_array = np.zeros((len(mode), len(mode[0])))
            for idx, line in enumerate(mode):
                mode_array[idx, :] = line
            modes_array.append(mode_array)

        for nmode in range(len(modes)):
            fl = np.ones((len(np.asarray(modes_weights[nmode])), len(modes_array[nmode][0, :]) + 2))
            fl[:, 0] = np.asarray(modes_weights[nmode])
            fl[:, 1] = np.asarray(modes_loglike[nmode])
            fl[:, 2:] = modes_array[nmode]
            np.savetxt(prefix + 'solution' + str(nmode) + '.txt', fl)

    @staticmethod
    def _is_root():
        return (not MPIimport) or MPIrank == 0

    @staticmethod
    def _barrier():
        if MPIimport and MPIsize > 1:
            MPI.COMM_WORLD.Barrier()

    @staticmethod
    def _bcast(value):
        if MPIimport and MPIsize > 1:
            return MPI.COMM_WORLD.bcast(value if MPIrank == 0 else None, root=0)
        return value

    def _prepare_run(self):
        """Shared retrieval setup; return fitted parameters, their count, and the CLR prior table."""
        is_root = self._is_root()

        if is_root:
            os.makedirs(self.param['out_dir'], exist_ok=True)
            copy_parfile_to_output(self.param)

            print(f"Running ExoReL – version {__version__}")
            # check if the run is done, in case clean c meta files
            if not os.path.isfile(self.param['out_dir'] + self.param['name_p'] + '_params.json'):
                clean_c_files(self.param['pkg_dir'])
            if self.param['rocky']:
                print('Using ExoReL-R for small planets')
                if self.param['gas_par_space'] in ('clr', 'centered_log_ratio'):
                    print('Using modified priors: ' + str(self.param['mod_prior']))
            else:
                print('Using ExoReL-R for giant gaseous planets')

        parameters, n_params = retrieval_par_and_npar(self.param)
        self.param['fitting_parameters'] = parameters
        ppf = None
        if self.param['gas_par_space'] in ('clr', 'centered_log_ratio') and self.param['mod_prior']:
            ppf = np.loadtxt(self.param['pkg_dir'] + 'forward_mod/Data/prior/prior_cube_' + str(len(self.param['fit_molecules'])) + 'gas.dat')

        if self.param['physics_model'] == 'dataset':
            # Update retrieval ranges to dataset min/max and validate coverage
            if is_root:
                self.param = adjust_ranges_from_dataset(self.param)

        if MPIimport and MPIsize > 1:
            MPI.COMM_WORLD.Barrier()  # wait for everybody to synchronize here
            self.param = MPI.COMM_WORLD.bcast(self.param, root=0)
            self.rt_tables = MPI.COMM_WORLD.bcast(self.rt_tables, root=0)
            if self.param.get('AI_acceleration') or self.param['physics_model'] == 'emulator':
                weights = MPI.COMM_WORLD.bcast(self.network_weights, root=0)
                if not is_root:
                    self.network_weights = weights
                del weights
            MPI.COMM_WORLD.Barrier()  # wait for everybody to synchronize here

        return parameters, n_params, ppf

    def _merge_posterior_files(self, mds_orig, size):
        """Merge the per-worker posterior sample files written by ``calc_spectra``."""
        for idx in range(mds_orig):
            folder = self.param['out_dir'] + f'loglikelihood_per_datapoint_sol{idx}/'
            rank_0 = np.loadtxt(folder + 'loglike_0.dat', ndmin=2)
            rank_0_spec = np.loadtxt(folder + 'samples_0.dat', ndmin=2)
            rank_0_par = np.loadtxt(folder + 'samples_par_0.dat', ndmin=2)
            if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                rank_0_temp = np.loadtxt(folder + 'temp_samples_0.dat', ndmin=2)
            for i in range(1, size):
                rank_n = np.loadtxt(folder + f'loglike_{i}.dat', ndmin=2)
                rank_n_spec = np.loadtxt(folder + f'samples_{i}.dat', ndmin=2)
                rank_n_par = np.loadtxt(folder + f'samples_par_{i}.dat', ndmin=2)
                if not np.array_equal(rank_0_spec[:, 0], rank_n_spec[:, 0]):
                    raise ValueError('Posterior wavelength grids differ between MPI ranks.')
                rank_0 = np.concatenate((rank_0, rank_n), axis=0)
                rank_0_spec = np.concatenate((rank_0_spec, rank_n_spec[:, 1:]), axis=1)
                rank_0_par = np.concatenate((rank_0_par, rank_n_par), axis=0)
                if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                    rank_n_temp = np.loadtxt(folder + f'temp_samples_{i}.dat', ndmin=2)
                    rank_0_temp = np.concatenate((rank_0_temp, rank_n_temp[:, 1:]), axis=1)
            np.savetxt(self.param['out_dir'] + f'loglike_per_datapoint_sol{idx}.dat', rank_0)
            np.savetxt(self.param['out_dir'] + f'random_samples_sol{idx}.dat', rank_0_spec)
            np.savetxt(self.param['out_dir'] + f'parameters_samples_sol{idx}.dat', rank_0_par)
            if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                np.savetxt(self.param['out_dir'] + f'random_temp_samples_sol{idx}.dat', rank_0_temp)
                del rank_0_temp
            shutil.rmtree(folder)

            self.param['spec_sample'] = rank_0_spec + 0.0
            del rank_0, rank_0_spec, rank_0_par

    def _posterior_cache_key(self, chains):
        """The posterior filenames are shared across samplers and output prefixes."""
        digest = hashlib.sha256(_checkpoint_settings(self.param).encode())
        for path in chains:
            with open(path, 'rb') as chain:
                digest.update(hashlib.file_digest(chain, 'sha256').digest())
        return '# posterior_sha256 ' + digest.hexdigest() + '\n'

    def _posterior_cache_matches(self, cache_key, n_modes, n_params):
        """Check the grid and each solution's dimensions without loading large matrices."""
        folder = self.param['out_dir']

        def matches(path, rows, cols, axis=None, skip=0):
            with open(path, 'rb') as stream:
                for i in range(rows):
                    fields = stream.readline().split()
                    if len(fields) != cols:
                        return False
                    if axis is not None and i >= skip and float(fields[0]) != axis[i - skip]:
                        return False
                return not stream.read(1)

        try:
            # MultiNest can rewrite an identical chain on resume, changing its timestamp.
            with open(folder + 'posterior_wavelength_grid.dat') as saved:
                if cache_key not in saved:
                    return False
            grid, _ = _posterior_observation_grid(self, self._observations())
            draws = int(self.param['n_likelihood_data'])
            shapes = {
                'parameters_samples': (draws, n_params),
                'loglike_per_datapoint': (draws, len(grid)),
                'random_samples': (len(grid), draws + 1, grid[:, 0]),
            }
            if self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                pressure = self.param['P_standard']
                # Surface pressure and temperature precede the standard pressure grid.
                shapes['random_temp_samples'] = (len(pressure) + 2, draws + 1, pressure, 2)
            return all(matches(folder + f'{name}_sol{mode}.dat', *shape)
                       for mode in range(n_modes) for name, shape in shapes.items())
        except (OSError, ValueError):
            return False

    def postprocess(self, prefix, parameters, n_params, results, s, mds_orig, mds,
                    chains=None, spectra=None):
        """Posterior products, plots, and summary statistics shared by all samplers.

        ``results`` exposes ``get_data()``/``get_stats()`` (MultiNest's Analyzer
        interface) and ``s`` holds the (possibly filtered) statistics to plot.
        ``chains`` lists the chain files that the posterior products derive from.
        ``spectra(prefix, mds_orig)`` computes the per-worker posterior spectra
        and returns the number of workers; it defaults to MPI ``calc_spectra``.
        """
        is_root = self._is_root()
        if is_root:
            with open(prefix + 'params.json', 'w') as params_file:
                json.dump(parameters, params_file)  # save parameter names
        self.param['model_n_par'] = len(parameters)

        grid_path = self.param['out_dir'] + 'posterior_wavelength_grid.dat'
        pending_grid = grid_path + '.pending'
        samples_current = False
        if is_root and (self.param['calc_likelihood_data'] or os.path.isfile(grid_path)):
            if chains is None:
                chains = [prefix + '.txt'] if mds_orig == 1 else [prefix + 'post_separate.dat']
            cache_key = self._posterior_cache_key(chains)
            samples_current = self._posterior_cache_matches(cache_key, mds_orig, n_params)
        samples_current = self._bcast(samples_current)

        if self.param['calc_likelihood_data'] and not samples_current:
            # Publish the grid only after every mode/rank has been merged.
            if is_root and os.path.exists(grid_path):
                os.remove(grid_path)
            if spectra is None:
                self.calc_spectra(prefix, mds_orig)
                workers = MPIsize
            else:
                workers = spectra(prefix, mds_orig)

            self._barrier()  # wait for everybody to synchronize here

            if is_root:
                self._merge_posterior_files(mds_orig, workers)
                with open(pending_grid, 'a') as grid:
                    grid.write(cache_key)
                os.replace(pending_grid, grid_path)
                samples_current = True
        elif self.param['calc_likelihood_data'] and samples_current:
            if is_root:
                print('\nPosterior sample files and wavelength grid already exist. Skipping likelihood per data point calculation.')

        if is_root:
            for obs, observation in enumerate(self._observations()):
                columns = ['wl', 'Fplanet', 'error_p']
                if self.param['spectrum']['bins']:
                    columns = ['wl_low', 'wl_high'] + columns
                suffix = '' if self.param['obs_numb'] is None else str(obs)
                np.savetxt(self.param['out_dir'] + f'data_spectrum{suffix}.dat',
                           np.column_stack([observation[key] for key in columns]))

            ### PRODUCE PLOTS FROM HERE ###
            # MultiNest can report only global statistics when multimodal=False.
            if not s['modes']:
                mode = {
                    'local log-evidence': s.get('global evidence', np.nan),
                    'local log-evidence error': s.get('global evidence error', np.nan),
                }
                if self.param['plot_models'] or self.param['plot_elpd_stats']:
                    chain = np.atleast_2d(results.get_data())
                    weights, samples = chain[:, 0], chain[:, 2:]
                    mean = np.average(samples, axis=0, weights=weights)
                    mode['maximum'] = samples[np.argmin(chain[:, 1])]  # Minimum -2 ln L.
                    mode['sigma'] = np.sqrt(np.average((samples - mean)**2, axis=0, weights=weights))
                s['modes'] = [mode]

            cube = np.ones((n_params, mds))
            for i in range(0, mds):
                if self.param['plot_models'] or self.param['plot_elpd_stats']:
                    cube[:, i] = list(s['modes'][i]['maximum'])  # Maximum-likelihood sample.
                if self.param['plot_models']:
                    print(f"\nPlotting solution {i + 1} of {mds} with log-evidence: {s['modes'][i]['local log-evidence']:.2f}\n")

                    plot_nest_spec(self, cube[:, i], solutions=i, use_samples=samples_current)
                    plot_chemistry(self.param, solutions=i)
                    if self.param['rocky']:
                        plot_mass_radius(self, cube[:, i], solutions=i, sigma=s['modes'][i]['sigma'])
                    if self.param['surface_albedo_parameters'] > 1:
                        plot_surface_albedo(self.param, solutions=i, sigma=s['modes'][i]['sigma'])

                    if samples_current and self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                        plot_PT_profile(self, cube[:, i], solutions=i)
                        plot_atmosphere(self, cube[:, i], solutions=i)
                    elif self.param['fit_T'] and self.param['PT_profile_type'] == 'parametric':
                        print('\nTo plot P-T profiles, the calculation of the temperatures samples must be enabled (calc_likelihood_data = True).')

                    plot_contribution(self, cube[:, i], solutions=i)

                if self.param['plot_elpd_stats']:
                    if samples_current:
                        elpd_loo_stats(self, parameters, solutions=i, cube=cube[:, i])
                    else:
                        print('\nTo plot elpd statistics, the calculation of the likelihood per data point must be enabled (calc_likelihood_data = True).')

            if self.param['plot_posterior']:
                # Delegate posterior plotting to centralized plotting module
                plot_posteriors(self, prefix, results, parameters, mds_orig)

            summary_stats = s if mds_orig == 1 else results.get_stats()
            write_stats_summary_files(self.param, prefix, summary_stats, len(parameters),
                                      use_samples=samples_current)

        # Keep MPI available for subsequent retrievals in this Python process.
        # mpi4py finalizes it at process exit when it owns initialization.
