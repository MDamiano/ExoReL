from .__basics import *
from .__utils import *
from .__forward import *
from .utils.warnings_and_errors import InvalidVMRCompositionError
from .utils.prior import Mp_Rp_prior, THERMAL_PARAMETERS, conditional_join_temperature, conditional_water_prior
from .utils.thermodynamics import InvalidAtmosphereError, vapor_pressure_limit, coupled_temperature_profile
from . import __version__

# trying to initiate MPI parallelization
try:
    from mpi4py import MPI

    MPIrank = MPI.COMM_WORLD.Get_rank()
    MPIsize = MPI.COMM_WORLD.Get_size()
    MPIimport = True
except ImportError:
    MPIimport = False

if MPIimport:
    if MPIrank == 1:
        print('MPI enabled. Running on ' + str(MPIsize) + ' cores')
else:
    print('CAUTION - MPI disabled. Check mpi4py installation if you want to use MPI. The work will be done on a single core')
    MPIrank = 0
    MPIsize = 1


DATASET_RANGE_ALIASES = {
    "p0": "P0",
    "ptopw": "Pw_top",
    "dcldw": "cldw_depth",
    "crh2o": "CR_H2O",
    "ptopa": "Pa_top",
    "dclda": "clda_depth",
    "crnh3": "CR_NH3",
    "tp": "Tp",
    "ag": "Ag",
    "ag1": "Ag1",
    "ag2": "Ag2",
    "ag3": "Ag3",
    "ag_x1": "Ag_x1",
    "ag_x2": "Ag_x2",
}

PLANET_CLASS_MASS_THRESHOLD_MJ = 0.06


def conditional_mass_prior_enabled(param):
    return param.get('Mp_prior_type') == 'M_R_prior'


def configure_conditional_mass_prior(param):
    """Configure independent radius draws and the existing conditional mass prior."""
    if param.get('Rp_prior_type') not in (None, 'independent'):
        raise ValueError("GEN_DATASET conditional mass requires an independent Rp prior.")
    if param.get('gaseous_planet', False) or not param.get('rocky', True):
        raise ValueError("The iron/water mass-radius prior requires rocky planets.")
    if mixed_planet_class_enabled(param):
        raise ValueError("The iron/water mass-radius prior does not support mixed planet classes.")
    if 'Mp_range' in param:
        raise ValueError("Remove Mp_range when sampling mass conditionally on radius.")
    if param.get('fit_g', False) or 'gp_range' in param or param.get('gp') is not None:
        raise ValueError("Conditional mass requires gp=null and gravity derived from Mp and Rp.")
    radius_bounds = np.asarray(param.get('Rp_range'), dtype=float)
    if (
        radius_bounds.shape != (2,)
        or not np.all(np.isfinite(radius_bounds))
        or not 0.0 < radius_bounds[0] < radius_bounds[1]
    ):
        raise ValueError("Conditional mass requires a positive, increasing Rp_range.")
    # pre_load_variables uses these flags to load radius-to-mass interpolators.
    param['fit_Mp'] = True
    param['fit_Rp'] = True
    param['Rp_prior_type'] = 'independent'
    param['Mp'] = None
    return param


def validate_conditional_radius_range(param):
    """Reject extrapolation beyond either mass-radius table."""
    minimum = max(float(np.min(param[key].x)) for key in ('M-R_Fe', 'M-R_H2O'))
    maximum = min(float(np.max(param[key].x)) for key in ('M-R_Fe', 'M-R_H2O'))
    lower, upper = param['Rp_range']
    if lower < minimum or upper > maximum:
        raise ValueError(
            f"Rp_range must lie within [{minimum}, {maximum}] Jupiter radii "
            "for the iron/water mass-radius prior."
        )


def dataset_column_name(name):
    if name.endswith('_range'):
        name = name[:-6]
    return DATASET_RANGE_ALIASES.get(name, name)


def dataset_random_seed(param):
    seed = param.get('random_seed')
    if seed is None:
        seed = param.get('seed')
    if seed is None:
        return None
    try:
        return int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("'random_seed' must be an integer.") from exc


def mixed_planet_class_enabled(param):
    explicit = param.get('mixed_planet_class')
    if explicit is not None:
        return bool(explicit)

    mp_range = param.get('Mp_range')
    if mp_range is None:
        return False

    lo, hi = sorted([float(mp_range[0]), float(mp_range[1])])
    return lo < PLANET_CLASS_MASS_THRESHOLD_MJ <= hi


def configure_mixed_planet_class(param):
    param['mixed_planet_class'] = True
    param['gaseous_planet'] = False
    param['rocky'] = True
    param['gas_par_space'] = 'vmr'
    param['gas_fill'] = 'H2'
    param['fit_H2'] = False
    if 'fit_molecules' in param:
        param['fit_molecules'] = [
            mol for mol in param['fit_molecules'] if param.get('fit_' + mol, False)
        ]

    has_vmr_bounds = 'vmr_range' in param
    for mol in param.get('supported_molecules', []):
        has_vmr_bounds = has_vmr_bounds or ('vmr' + mol + '_range' in param)
    if not has_vmr_bounds:
        param['vmr_range'] = [-12.0, 0.0]

    if param.get('P0') is None and 'P0_range' not in param and 'p0_range' not in param:
        param['P0'] = 1.0e5

    return param


def vmr_filler_column(param):
    if param.get('gas_par_space') in ('volume_mixing_ratio', 'vmr') and param.get('gas_fill') is not None:
        return str(param['gas_fill']) + '_filler'
    return None


def vmr_filler_values_for_design(X_scaled, param, csv_param_columns):
    if vmr_filler_column(param) is None:
        return None

    sampled_gas_columns = [
        csv_param_columns.index(mol)
        for mol in param['fit_molecules']
        if mol in csv_param_columns and mol != param['gas_fill']
    ]
    if sampled_gas_columns:
        filler_values = 1.0 - np.sum(10.0 ** X_scaled[:, sampled_gas_columns], axis=1)
    else:
        filler_values = np.ones(X_scaled.shape[0])

    filler_values = np.maximum(0.0, filler_values).reshape(-1, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log10(filler_values)


def finite_dataset_row_mask(X_scaled, param, par):
    finite = np.all(np.isfinite(X_scaled), axis=1)
    csv_param_columns = [dataset_column_name(str(p)) for p in par]
    filler_values = vmr_filler_values_for_design(X_scaled, param, csv_param_columns)
    if filler_values is not None:
        finite &= np.all(np.isfinite(filler_values), axis=1)
    return finite


def validate_dataset_thermal_row(param, values):
    """Check the decoded column on the same pressure grid used by forward().

    This runs before a design row is persisted or dispatched to a worker.
    The temperature evaluator only reads scalar composition and thermal inputs.
    """
    atmosphere = param.copy()
    for name in ('T_surface', 'T_join', 'tau_join', 'gamma', 'eta'):
        if name in values:
            atmosphere[name] = 10.0 ** values[name] if name in ('tau_join', 'gamma') else values[name]
    space = param['gas_par_space']
    species = param['fit_molecules']
    if space == 'partial_pressure':
        partials = {mol: 10.0 ** values[mol] for mol in species}
        atmosphere['P0'] = sum(partials.values())
        for mol, partial in partials.items():
            atmosphere['vmr_' + mol] = partial / atmosphere['P0']
    else:
        if 'P0' in values:
            atmosphere['P0'] = 10.0 ** values['P0']
        if space in ('clr', 'centered_log_ratio'):
            atmosphere, _ = clr_to_vmr(atmosphere, values)
        else:
            for mol in species:
                if mol in values:
                    atmosphere['vmr_' + mol] = 10.0 ** values[mol]
            fill = atmosphere.get('gas_fill')
            if fill is not None:
                atmosphere['vmr_' + fill] = 1.0 - sum(float(atmosphere['vmr_' + mol]) for mol in species)
    if param.get('mixed_planet_class', False):
        gaseous = values.get('Mp', param.get('Mp', 0.0)) >= PLANET_CLASS_MASS_THRESHOLD_MJ
        atmosphere['rocky'] = not gaseous
    p0 = float(atmosphere['P0'])
    if not np.isfinite(p0) or p0 <= 1.0:
        raise InvalidAtmosphereError('Parametric surface pressure must exceed the 1 Pa model top.')
    grid = 10.0 ** np.arange(0.0, np.log10(p0) + 0.01, step=0.01)
    atmosphere['P'] = np.r_[grid[grid < p0 * (1.0 - 1e-12)], p0]
    coupled_temperature_profile(atmosphere)


def scale_dataset_design(unit_values, param, par, lower, upper):
    """Scale a design and condition water/join temperature before CSV storage.

    Saved design coordinates are the actual sampled values, so resume does
    not apply these conditional transformations a second time. tau_join and
    gamma coordinates and bounds are log10, as in retrievals.
    """
    scaled = sp.stats.qmc.scale(unit_values, lower, upper)
    if param.get('PT_profile_type') != 'parametric':
        return scaled
    columns = [dataset_column_name(str(name)) for name in par]
    indices = {name: index for index, name in enumerate(columns)}
    space = param['gas_par_space']
    prior_param = param.copy()
    prefix = ('pp' if space == 'partial_pressure' else
              'clr' if space in ('clr', 'centered_log_ratio') else 'vmr')
    if 'H2O' in indices:
        water_index = indices['H2O']
        prior_param[prefix + 'H2O_range'] = [lower[water_index], upper[water_index]]
    if 'T_join' in indices:
        j = indices['T_join']
        prior_param['T_join_range'] = [lower[j], upper[j]]

    for row_index, row in enumerate(scaled):
        values = dict(zip(columns, row))
        try:
            Ts = float(values.get('T_surface', param.get('T_surface')))
            # Validate the temperature even for designs without sampled water.
            es = float(vapor_pressure_limit(Ts))
            if 'T_join' in indices:
                j = indices['T_join']
                row[j] = conditional_join_temperature(prior_param, unit_values[row_index, j], Ts)
            elif float(param['T_join']) > Ts:
                raise InvalidAtmosphereError('Fixed T_join exceeds sampled T_surface.')
            pressure = (10.0 ** values['P0'] if 'P0' in values else param.get('P0'))
            gases = {mol: values[mol] for mol in param['fit_molecules'] if mol in values}
            if 'H2O' in indices:
                j = indices['H2O']
                row[j] = conditional_water_prior(
                    prior_param, unit_values[row_index, j], Ts,
                    P0=pressure, gas_coordinates=gases,
                )
            elif space in ('vmr', 'volume_mixing_ratio'):
                # If water is the filler it has no independent coordinate;
                # retain the original dry-gas prior and reject invalid draws.
                q = (1.0 - sum(10.0 ** v for v in gases.values())
                     if param.get('gas_fill') == 'H2O'
                     else float(param.get('vmr_H2O', 0.0)))
                if q * float(pressure) > es * (1.0 + 1.0e-12):
                    raise InvalidAtmosphereError('Fixed/filler water exceeds saturation.')
            elif space in ('clr', 'centered_log_ratio') and param.get('gas_fill') == 'H2O':
                z = np.asarray(list(gases.values()), dtype=float)
                q = float(clr_inv(np.r_[z, -z.sum()])[-1])
                if q * float(pressure) > es * (1.0 + 1.0e-12):
                    raise InvalidAtmosphereError('Filler water exceeds saturation.')
            validate_dataset_thermal_row(param, dict(zip(columns, row)))
        except InvalidAtmosphereError:
            # Resample unsupported conditioning states rather than clipping
            # the sampled abundance or writing a spectrum from a different row.
            scaled[row_index, :] = np.nan
    return scaled


def replace_nonfinite_dataset_rows(X_scaled, param, par, lower, upper, draw_unit_samples):
    finite = finite_dataset_row_mask(X_scaled, param, par)
    bad_rows = np.flatnonzero(~finite)
    if bad_rows.size == 0:
        return X_scaled, 0

    max_attempts = int(param.get('dataset_resample_max_attempts', 1000))
    if max_attempts < 1:
        raise ValueError("'dataset_resample_max_attempts' must be >= 1.")

    replaced = 0
    attempts = 0
    X_clean = X_scaled.copy()
    while bad_rows.size > 0 and attempts < max_attempts:
        attempts += 1
        X_candidates = scale_dataset_design(draw_unit_samples(int(bad_rows.size)), param, par, lower, upper)
        candidate_finite = finite_dataset_row_mask(X_candidates, param, par)
        good_candidates = X_candidates[candidate_finite]
        if good_candidates.size == 0:
            continue

        n_replace = min(bad_rows.size, good_candidates.shape[0])
        X_clean[bad_rows[:n_replace]] = good_candidates[:n_replace]
        replaced += n_replace
        bad_rows = bad_rows[n_replace:]

    if bad_rows.size > 0:
        raise ValueError(
            "Unable to replace non-finite GEN_DATASET rows after "
            f"{max_attempts} attempts. Check sampled ranges, especially VMR "
            "bounds with gas_fill, because the sampled gases may leave no "
            "finite filler abundance."
        )

    return X_clean, replaced


def dataset_temperature_columns(param, par):
    if not param.get('save_derived_temperatures', False):
        return []
    sampled_columns = {dataset_column_name(str(p)) for p in par}
    return [name for name in ('Tp', 'Tirr') if name not in sampled_columns]


def dataset_thermal_state(param, evaluation, base_temperature):
    """Compute scalar or vector temperatures using the dataset's existing prescription."""
    radius = evaluation.get('Rs', param['Rs'])
    stellar_temperature = evaluation.get('Ts', param['Ts'])
    semi_major_axis = evaluation.get('major-a', param['major-a'])
    luminosity = radius ** 2.0 * (stellar_temperature / 5760.0) ** 4.0
    flux = luminosity / semi_major_axis ** 2.0
    equivalent_a = 1.0 / flux ** 0.5
    irradiation_temperature = 394.109 / equivalent_a ** 0.5
    if param.get('PT_profile_type') == 'parametric':
        temperature = evaluation.get('T_surface', param['T_surface'])
    elif 'Tp' in evaluation:
        temperature = evaluation['Tp']
    elif base_temperature is not None:
        temperature = base_temperature
    else:
        temperature = (
            (radius * const.R_sun.value / (2.0 * semi_major_axis * const.au.value)) ** 0.5
            * (1.0 - 0.3) ** 0.25
            * stellar_temperature
        )
    return equivalent_a, irradiation_temperature, temperature


def dataset_header_columns(par, include_planet_class=False, filler_column=None, derived_columns=()):
    columns = ['index']
    if include_planet_class:
        columns.append('is_gaseous')
    columns.extend([dataset_column_name(str(p)) for p in par])
    if filler_column is not None:
        columns.append(filler_column)
    columns.extend(derived_columns)
    if 'snr' in columns:
        columns.remove('snr')
        columns.append('snr')
    return columns


def save_numpy_atomic(path, array):
    tmp_path = path + '.tmp.' + str(os.getpid())
    try:
        with open(tmp_path, 'wb') as f:
            np.save(f, array, allow_pickle=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)


def save_dataset_json(path, record):
    """Publish a complete sample or metadata file in one rename."""
    tmp_path = path + '.tmp.' + str(os.getpid())
    try:
        with open(tmp_path, 'w') as stream:
            json.dump(record, stream, separators=(',', ':'), ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)


def validate_dataset_settings(param, append=False):
    """Check recorded settings before resuming or appending to an existing design."""
    path = os.path.join(param['out_dir'], 'dataset_meta.json')
    if os.path.isfile(path):
        with open(path) as stream:
            saved = json.load(stream).get('resume_settings', {})
        if append:
            # A new batch may change noise settings, but must share the same atmosphere model.
            keys = ('PT_profile_type', 'gas_par_space', 'gas_fill', 'P0', 'rocky',
                    'molar_heat_capacities', 'H2_He_ratio', *THERMAL_PARAMETERS)
            saved = {key: saved[key] for key in keys if key in saved}
        for key, value in saved.items():
            if param.get(key) != value:
                raise ValueError(f"Keep '{key}' unchanged when resuming or appending to a dataset.")


def load_dataset_resume_design(param):
    """Restore sampled coordinates by column name, without drawing a new design."""
    out_dir = param['out_dir']
    csv_path = os.path.join(out_dir, 'dataset.csv')
    if not os.path.isfile(csv_path):
        raise ValueError('resume_dataset requires an existing dataset.csv.')
    _, par = detect_gen_npar(param)
    if conditional_mass_prior_enabled(param):
        par.append('Mp')
    derived = dataset_temperature_columns(param, par)
    expected = dataset_header_columns(
        par, bool(param.get('mixed_planet_class', False)),
        vmr_filler_column(param), derived,
    )
    with open(csv_path) as stream:
        header = [name.strip() for name in stream.readline().strip().split(',')]
        if header != expected:
            raise ValueError('Resume CSV columns do not match the configured parameters.')
        data = np.loadtxt(stream, delimiter=',', ndmin=2)
    if data.shape[0] == 0 or data.shape[1] != len(header) or not np.all(np.isfinite(data)):
        raise ValueError('Resume CSV must contain complete, finite parameter rows.')
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError('Resume CSV indexes must be consecutive integers starting at zero.')

    validate_dataset_settings(param)

    # Compacted rows are already complete. Memory mapping only reads array headers.
    packed_rows = 0
    packed_shape = None
    spectra_path = os.path.join(out_dir, 'dataset_spectra.npx')
    has_noise = bool(param.get('add_noise') and not param.get('albedo_calc'))
    if os.path.isfile(spectra_path):
        spectra = np.load(spectra_path, mmap_mode='r', allow_pickle=False)
        if spectra.ndim != 2 or spectra.shape[0] > len(data) or spectra.shape[1] == 0:
            raise ValueError('Compacted spectra shape is inconsistent with the resume CSV.')
        packed_shape = spectra.shape
        packed_rows = spectra.shape[0]
        del spectra
        wavelength_path = os.path.join(out_dir, 'wavelength.dat')
        if not os.path.isfile(wavelength_path):
            raise ValueError('Compacted spectra are missing wavelength.dat; compaction is incomplete.')
        wavelength = np.atleast_1d(np.loadtxt(wavelength_path))
        if wavelength.shape != (packed_shape[1],) or not np.all(np.isfinite(wavelength)):
            raise ValueError('Compacted wavelength grid does not match the spectra.')
        if uses_native_dataset_grid(param) and not np.array_equal(wavelength, param['spectrum']['wl']):
            raise ValueError('Compacted wavelength grid differs from the requested native grid.')
    for filename, required in (
        ('dataset_errorbars.npx', has_noise),
        ('dataset_spectra_clear.npx', bool(param.get('save_clear_spectrum', False))),
    ):
        path = os.path.join(out_dir, filename)
        if os.path.isfile(path):
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if not required or array.shape != packed_shape:
                raise ValueError(f'Inconsistent compacted output: {filename}. Check configuration and compaction files.')
            del array
        elif required and packed_rows:
            raise ValueError(f'Missing compacted output: {filename}.')

    # Preserve saved temperature labels too; conditional Mp is already in the CSV.
    par = list(par) + derived
    columns = [header.index(dataset_column_name(str(name))) for name in par]
    return data[packed_rows:, columns], par, packed_rows, len(data)


def dataset_sample_complete(path, index, param):
    """Validate a saved sample before skipping it; malformed files are regenerated."""
    try:
        with open(path) as stream:
            record = json.load(stream)
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return False
    try:
        if record['index'] != index or not isinstance(record['parameters'], dict):
            return False
        data = record['data']
        wavelength = np.asarray(data['wavelength'], dtype=float)
        spectrum = np.asarray(data['spectrum'], dtype=float)
        if (wavelength.ndim != 1 or wavelength.size == 0 or spectrum.shape != wavelength.shape
                or not np.all(np.isfinite(wavelength)) or not np.all(np.isfinite(spectrum))):
            return False
        optional = {
            'errorbars': bool(param.get('add_noise') and not param.get('albedo_calc')),
            'clear_spectrum': bool(param.get('save_clear_spectrum', False)),
        }
        if 'errorbars' not in data:
            return False
        for key in optional:
            if data.get(key) is not None:
                array = np.asarray(data[key], dtype=float)
                if array.shape != wavelength.shape or not np.all(np.isfinite(array)):
                    return False
    except (KeyError, TypeError, ValueError):
        return False
    grid = param.get('spectrum')
    expected_wavelength = grid.get('wl') if isinstance(grid, dict) else None
    if param.get('wl_native', False):
        if not uses_native_dataset_grid(param):
            expected_wavelength = None
    elif expected_wavelength is not None and param.get('min_wl') is not None and param.get('max_wl') is not None:
        low = find_nearest(expected_wavelength, param['min_wl'] - 0.05)
        high = find_nearest(expected_wavelength, param['max_wl'] + 0.05)
        expected_wavelength = expected_wavelength[low:high + 1]
    if expected_wavelength is not None and not np.array_equal(wavelength, expected_wavelength):
        raise ValueError('Saved sample wavelength grid differs from the resume configuration.')
    for key, required in optional.items():
        if (data.get(key) is not None) != required:
            raise ValueError(f"Saved sample '{key}' differs from the resume configuration.")
    return True


def list_dataset_sample_files(out_dir):
    sample_files = []
    for name in os.listdir(out_dir):
        if name.startswith('sample_') and name.endswith('.json'):
            try:
                sample_index = int(name[len('sample_'):-len('.json')])
            except ValueError:
                continue
            sample_files.append((sample_index, os.path.join(out_dir, name)))
    sample_files.sort(key=lambda item: item[0])
    return sample_files


def existing_dataset_has_clear_spectra(out_dir):
    """Return whether existing outputs store clear spectra, or None if there are none.

    Leftover sample files from an interrupted run are checked too, since they
    are compacted together with the next run's samples.
    """
    if os.path.isfile(os.path.join(out_dir, 'dataset_spectra.npx')):
        return os.path.isfile(os.path.join(out_dir, 'dataset_spectra_clear.npx'))
    sample_files = list_dataset_sample_files(out_dir)
    if not sample_files:
        return None
    with open(sample_files[0][1], 'r') as f:
        record = json.load(f)
    return (record.get('data') or {}).get('clear_spectrum') is not None


def compact_dataset_samples(out_dir, ignore_before=0):
    all_sample_files = list_dataset_sample_files(out_dir)
    sample_files = [(index, path) for index, path in all_sample_files if index >= ignore_before]
    if not sample_files:
        # A previous compaction may have completed its writes but not its cleanup.
        for _, path in all_sample_files:
            os.remove(path)
        return None

    spectra = []
    clear_spectra = []
    errorbars = []
    indexes = []
    wavelength = None
    have_errorbars = None
    have_clear_spectra = None
    n_wavelengths = None

    for expected_file_index, path in sample_files:
        with open(path, 'r') as f:
            record = json.load(f)

        record_index = int(record['index'])
        if record_index != expected_file_index:
            raise ValueError(
                f"Sample filename/index mismatch: {os.path.basename(path)} contains index {record_index}."
            )

        data = record.get('data')
        if data is None or 'spectrum' not in data or 'errorbars' not in data:
            raise ValueError(f"Sample file {os.path.basename(path)} does not contain the expected data dictionary.")

        spectrum = np.asarray(data['spectrum'], dtype=float)
        if spectrum.ndim != 1:
            raise ValueError(f"Spectrum in {os.path.basename(path)} must be one-dimensional.")
        if n_wavelengths is None:
            n_wavelengths = spectrum.size
        elif spectrum.size != n_wavelengths:
            raise ValueError(f"Spectrum length mismatch in {os.path.basename(path)}.")
        sample_wavelength = data.get('wavelength')
        if sample_wavelength is not None:
            sample_wavelength = np.asarray(sample_wavelength, dtype=float)
            if sample_wavelength.ndim != 1 or sample_wavelength.size != spectrum.size:
                raise ValueError(f"Wavelength length mismatch in {os.path.basename(path)}.")
            if wavelength is None:
                wavelength = sample_wavelength
            elif not np.array_equal(wavelength, sample_wavelength):
                raise ValueError(f"Wavelength grid mismatch in {os.path.basename(path)}.")

        sample_errorbars = data['errorbars']
        sample_has_errorbars = sample_errorbars is not None
        if have_errorbars is None:
            have_errorbars = sample_has_errorbars
        elif sample_has_errorbars != have_errorbars:
            raise ValueError("Either all compacted samples must have errorbars or none of them should.")

        spectra.append(spectrum)
        clear_spectrum = data.get('clear_spectrum')
        sample_has_clear = clear_spectrum is not None
        if have_clear_spectra is None:
            have_clear_spectra = sample_has_clear
        elif sample_has_clear != have_clear_spectra:
            raise ValueError("Either all compacted samples must have clear spectra or none of them should.")
        if sample_has_clear:
            clear_spectrum = np.asarray(clear_spectrum, dtype=float)
            if clear_spectrum.ndim != 1 or clear_spectrum.size != n_wavelengths:
                raise ValueError(f"Clear spectrum length mismatch in {os.path.basename(path)}.")
            clear_spectra.append(clear_spectrum)
        if sample_has_errorbars:
            err = np.asarray(sample_errorbars, dtype=float)
            if err.ndim != 1 or err.size != n_wavelengths:
                raise ValueError(f"Errorbar length mismatch in {os.path.basename(path)}.")
            errorbars.append(err)
        indexes.append(record_index)

    new_index_start = int(min(indexes))
    new_index_end = int(max(indexes))
    expected_new_indexes = list(range(new_index_start, new_index_start + len(indexes)))
    if indexes != expected_new_indexes:
        raise ValueError(
            "Compacted sample indexes must be contiguous. "
            f"Found {new_index_start} through {new_index_end} across {len(indexes)} files."
        )

    D_new = np.empty((len(indexes), n_wavelengths), dtype=float)
    E_new = np.empty((len(indexes), n_wavelengths), dtype=float) if have_errorbars else None
    C_new = np.empty((len(indexes), n_wavelengths), dtype=float) if have_clear_spectra else None
    for idx, spectrum, err, clear in zip(
        indexes,
        spectra,
        errorbars if have_errorbars else [None] * len(indexes),
        clear_spectra if have_clear_spectra else [None] * len(indexes),
    ):
        row = idx - new_index_start
        D_new[row, :] = spectrum
        if have_errorbars:
            E_new[row, :] = err
        if have_clear_spectra:
            C_new[row, :] = clear

    spectra_path = os.path.join(out_dir, 'dataset_spectra.npx')
    errorbars_path = os.path.join(out_dir, 'dataset_errorbars.npx')
    clear_spectra_path = os.path.join(out_dir, 'dataset_spectra_clear.npx')
    wavelength_path = os.path.join(out_dir, 'wavelength.dat')

    D_existing = None
    E_existing = None
    existing_rows = 0
    if os.path.isfile(spectra_path):
        with open(spectra_path, 'rb') as f:
            D_existing = np.load(f, allow_pickle=False)
        if D_existing.ndim != 2:
            raise ValueError("Existing dataset_spectra.npx must contain a two-dimensional array.")
        if D_existing.shape[1] != n_wavelengths:
            raise ValueError("Existing dataset_spectra.npx wavelength count does not match new samples.")
        existing_rows = int(D_existing.shape[0])

    if new_index_start != existing_rows:
        raise ValueError(
            "New sample indexes do not continue the compacted dataset. "
            f"Expected first new index {existing_rows}, found {new_index_start}."
        )

    if os.path.isfile(wavelength_path):
        existing_wavelength = np.asarray(np.loadtxt(wavelength_path), dtype=float)
        if existing_wavelength.ndim == 0:
            existing_wavelength = existing_wavelength.reshape(1)
        if existing_wavelength.ndim != 1 or existing_wavelength.size != n_wavelengths:
            raise ValueError("Existing wavelength.dat length does not match compacted spectra.")
        if wavelength is not None and not np.array_equal(existing_wavelength, wavelength):
            raise ValueError("Existing wavelength.dat grid does not match new samples.")
        if wavelength is None:
            wavelength = existing_wavelength

    if D_existing is not None:
        if os.path.isfile(errorbars_path):
            with open(errorbars_path, 'rb') as f:
                E_existing = np.load(f, allow_pickle=False)
            if E_existing.ndim != 2 or E_existing.shape != D_existing.shape:
                raise ValueError("Existing dataset_errorbars.npx shape does not match dataset_spectra.npx.")
            if not have_errorbars:
                raise ValueError("Existing compacted dataset has errorbars but new samples do not.")
        elif have_errorbars:
            raise ValueError("New samples have errorbars but existing compacted dataset does not.")

    if D_existing is None:
        D = D_new
    else:
        D = np.concatenate((D_existing, D_new), axis=0)

    C = C_new
    if os.path.isfile(clear_spectra_path):
        if D_existing is None:
            raise ValueError("Existing dataset_spectra_clear.npx found without dataset_spectra.npx.")
        with open(clear_spectra_path, 'rb') as f:
            C_existing = np.load(f, allow_pickle=False)
        if C_existing.shape != D_existing.shape:
            raise ValueError("Existing dataset_spectra_clear.npx shape does not match dataset_spectra.npx.")
        if C is None:
            raise ValueError("Existing compacted dataset has clear spectra but new samples do not.")
        C = np.concatenate((C_existing, C), axis=0)
    elif D_existing is not None and C is not None:
        raise ValueError("New samples have clear spectra but existing compacted dataset does not.")

    if have_errorbars:
        if E_existing is None:
            E = E_new
        else:
            E = np.concatenate((E_existing, E_new), axis=0)
    else:
        E = None

    save_numpy_atomic(spectra_path, D)
    if C is not None:
        save_numpy_atomic(clear_spectra_path, C)

    if wavelength is not None:
        tmp_wavelength_path = wavelength_path + '.tmp.' + str(os.getpid())
        try:
            np.savetxt(tmp_wavelength_path, wavelength)
            os.replace(tmp_wavelength_path, wavelength_path)
        finally:
            if os.path.isfile(tmp_wavelength_path):
                os.remove(tmp_wavelength_path)

    if E is not None:
        save_numpy_atomic(errorbars_path, E)
    elif os.path.isfile(errorbars_path):
        os.remove(errorbars_path)

    for _, path in all_sample_files:
        os.remove(path)

    return {
        'spectra_file': 'dataset_spectra.npx',
        'clear_spectra_file': 'dataset_spectra_clear.npx' if have_clear_spectra else None,
        'errorbars_file': 'dataset_errorbars.npx' if have_errorbars else None,
        'wavelength_file': 'wavelength.dat' if wavelength is not None else None,
        'n_compacted_samples': int(D.shape[0]),
        'n_wavelengths': int(D.shape[1]),
        'index_start': 0,
        'index_end': int(D.shape[0] - 1),
    }


def add_dataset_noise(param, data, sample_index, rank, sampled_values):
    """Attach sample identity and a diagnostic spectrum to noise failures."""
    param.pop('alpha1', None)
    try:
        return add_noise(param, data, noise_model=0)
    except Exception as exc:
        sample_name = f'sample_{sample_index:07d}'
        message = (
            f'{sample_name}: noise generation failed; CSV index={sample_index}, '
            f'MPI rank={rank}, SNR={param.get("snr")}, '
            f'sigma={param.get("alpha1")}; {type(exc).__name__}: {exc}'
        )
        try:
            diagnostic_dir = os.path.join(param['out_dir'], 'diagnostics')
            os.makedirs(diagnostic_dir, exist_ok=True)
            diagnostic_path = os.path.join(
                diagnostic_dir, f'{sample_name}_noise_failure_rank{rank}.json'
            )
            reference_index = int(find_nearest(param['spectrum']['wl'], param.get('l0', 0.75)))
            # Keep runtime scalar settings (including physical VMRs), not large
            # opacity arrays. sampled_values retains the original design coordinates.
            scalar_parameters = {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in param.items()
                if value is None or isinstance(value, (str, bool, int, float, np.generic))
            }
            report = {
                'sample_name': sample_name,
                'index': int(sample_index),
                'mpi_rank': int(rank),
                'error_type': type(exc).__name__,
                'error': str(exc),
                'snr': param.get('snr'),
                'sigma': param.get('alpha1'),
                'reference_wavelength': float(data[reference_index, 0]),
                'reference_model_value': float(data[reference_index, 1]),
                'sampled_values': {key: float(value) for key, value in sampled_values.items()},
                'scalar_parameters': scalar_parameters,
                'data': {
                    'wavelength': np.asarray(data[:, 0], dtype=float).tolist(),
                    'noiseless_spectrum': np.asarray(data[:, 1], dtype=float).tolist(),
                },
            }
            with open(diagnostic_path, 'w') as stream:
                json.dump(report, stream, indent=2, default=lambda value: value.item())
            message += f'; diagnostic={diagnostic_path}'
        except Exception as diagnostic_exc:
            # A full filesystem or serialization failure must not hide the
            # original noise error or the sample identity.
            message += f'; could not save diagnostic: {diagnostic_exc}'
        raise RuntimeError(message) from exc


class GEN_DATASET:
    """Generate datasets from configured parameters, including log thermal inputs."""

    def __init__(self, par):
        self.param = copy.deepcopy(par)
        # Decode fixed optical parameters once on our private copy. Sampled
        # coordinates stay logarithmic until each design row is evaluated.
        if self.param['PT_profile_type'] == 'parametric':
            for name in ('tau_join', 'gamma'):
                if name + '_range' not in self.param:
                    self.param[name] = 10. ** self.param[name]
        # Preserve the configured temperature when the same instance runs again.
        self._base_temperature = copy.deepcopy(self.param.get('Tp'))
        if 'Tirr_range' in self.param:
            raise ValueError("Tirr is derived from the sampled star and orbit; remove Tirr_range.")
        if conditional_mass_prior_enabled(self.param):
            self.param = configure_conditional_mass_prior(self.param)
        if self.param['PT_profile_type'] == 'isothermal' and (
            'Tp_range' in self.param or 'tp_range' in self.param
        ):
            self.param['fit_T'] = True
        if mixed_planet_class_enabled(self.param):
            self.param = configure_mixed_planet_class(self.param)
        self.param = pre_load_variables(self.param)
        self.rt_tables, self.network_weights = separate_forward_tables(self.param)
        if conditional_mass_prior_enabled(self.param):
            validate_conditional_radius_range(self.param)

    def run(self):
        if self.param.get('resume_dataset', False):
            return self._resume()
        conditional_mass = conditional_mass_prior_enabled(self.param)
        if MPIrank == 0:
            print(f"Running ExoReL – version {__version__}")
            npar, par = detect_gen_npar(self.param)
            if conditional_mass:
                # Reserve a seeded random/Sobol coordinate for p(Mp | Rp).
                par.append('Mp')
                npar += 1
            random_seed = dataset_random_seed(self.param)
        
            # Generate unit-hypercube samples X in [0,1)^npar
            if self.param['optimizer'] == 'sobol':
                sampler = sp.stats.qmc.Sobol(d=npar, scramble=True, seed=random_seed)
                # Best practice: draw 2**m points
                X = sampler.random_base2(m=int(np.ceil(np.log2(self.param['n_spectra']))))

                def draw_unit_samples(n):
                    return sampler.random(n)
            
            else:
                if random_seed is None:
                    X = np.random.random((self.param['n_spectra'], npar))

                    def draw_unit_samples(n):
                        return np.random.random((n, npar))
                else:
                    design_rng = np.random.RandomState(random_seed)
                    X = design_rng.random_sample((self.param['n_spectra'], npar))

                    def draw_unit_samples(n):
                        return design_rng.random_sample((n, npar))

            # Scale samples to parameter bounds using ranges in self.param
            lower, upper = [], []
            gps = self.param.get('gas_par_space')
            for key in par:
                if conditional_mass and key == 'Mp':
                    lower.append(0.0)
                    upper.append(1.0)
                    continue
                # If key already encodes a range (e.g., 'p0_range'), use it directly
                if key.endswith('_range') and key in self.param:
                    rng = self.param[key]
                else:
                    # Prefer explicit '<key>_range'
                    rng = self.param.get(key + '_range')
                    if rng is None:
                        # Handle molecule keys based on gas parameter space
                        if gps in ('centered_log_ratio', 'clr'):
                            rng = self.param.get('clr' + key + '_range', self.param.get('clr_range'))
                        elif gps in ('volume_mixing_ratio', 'vmr'):
                            rng = self.param.get('vmr' + key + '_range', self.param.get('vmr_range'))
                        elif gps == 'partial_pressure':
                            rng = self.param.get('pp' + key + '_range', self.param.get('pp_range'))
                if rng is None:
                    raise KeyError(f"Range for parameter '{key}' not found in param.")
                lower.append(rng[0])
                upper.append(rng[1])

            # Structured mapping of X columns to parameter names and bounds
            include_planet_class = bool(self.param.get('mixed_planet_class', False))
            filler_column = vmr_filler_column(self.param)
            csv_columns = [dataset_column_name(str(p)) for p in par]
            lines = [
                f"[{i:02d}] Mp: conditional iron/water mass-radius prior"
                if conditional_mass and name == 'Mp'
                else f"[{i:02d}] {name}: {lo} -> {hi}"
                for i, (name, lo, hi) in enumerate(zip(csv_columns, lower, upper))
            ]
            print(f"Synthesizing {X.shape[0]} spectra using {npar} sampled parameters.")
            if random_seed is not None:
                print(f"Dataset random seed: {random_seed}")
            if include_planet_class:
                print(f"Mixed planet classes enabled: Mp < {PLANET_CLASS_MASS_THRESHOLD_MJ} Mj is rocky, otherwise gaseous.")
            print("Columns mapping (index, parameter, lower, upper):\n" + "\n".join(lines))
            X_scaled = scale_dataset_design(X, self.param, par, lower, upper)
            X_scaled, n_resampled_nonfinite_rows = replace_nonfinite_dataset_rows(
                X_scaled,
                self.param,
                par,
                lower,
                upper,
                draw_unit_samples,
            )
            if n_resampled_nonfinite_rows > 0:
                print(f"Replaced {n_resampled_nonfinite_rows} non-finite dataset design rows.")

            if conditional_mass:
                mass_column = csv_columns.index('Mp')
                radius_column = csv_columns.index('Rp')
                X_scaled[:, mass_column] = Mp_Rp_prior(
                    self.param,
                    'Mp',
                    X_scaled[:, mass_column],
                    rp_value=X_scaled[:, radius_column],
                )
                if (
                    not np.all(np.isfinite(X_scaled[:, mass_column]))
                    or np.any(X_scaled[:, mass_column] <= 0.0)
                ):
                    raise ValueError("The mass-radius prior produced invalid planetary masses.")

            # Build the design matrix header (rank 0 only). Actual CSV write happens later.
            derived_columns = dataset_temperature_columns(self.param, par)
            header = ','.join(dataset_header_columns(par, include_planet_class, filler_column, derived_columns))

        # Synchronize all processes, then broadcast X_scaled from rank 0
        if MPIsize > 1:
            MPI.COMM_WORLD.Barrier()
            X_scaled = MPI.COMM_WORLD.bcast(X_scaled if MPIrank == 0 else None, root=0)
            par = MPI.COMM_WORLD.bcast(par if MPIrank == 0 else None, root=0)

        # Check for existing dataset and prepare appending/indexing strategy
        # - Ensure output folder exists.
        # - If dataset.csv exists, validate column count, determine next index, and append.
        # - Otherwise, create a new dataset.csv with header.
        csv_path = os.path.join(self.param['out_dir'], 'dataset.csv')

        # All ranks must receive validation failures before entering another
        # collective; raising on rank 0 alone leaves the workers waiting.
        append_error = None
        if MPIrank == 0:
            try:
                os.makedirs(self.param['out_dir'], exist_ok=True)

                append_mode = False
                start_index = 0

                # Validate that the existing header matches exactly the expected names
                if os.path.isfile(csv_path):
                    with open(csv_path, 'r') as f:
                        first_line = f.readline().strip()
                    header_cols = [h.strip() for h in first_line.split(',')]
                    expected_cols = dataset_header_columns(
                        par,
                        bool(self.param.get('mixed_planet_class', False)),
                        vmr_filler_column(self.param),
                        derived_columns,
                    )
                    if header_cols != expected_cols:
                        raise ValueError('Existing dataset.csv header does not match expected columns: ' + ','.join(header_cols))
                    validate_dataset_settings(self.param, append=True)

                    # Determine max index to continue numbering
                    try:
                        # Fast path: load first column only
                        existing_idx = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=0)
                        if existing_idx.size == 0:
                            start_index = 0
                        else:
                            # np.loadtxt returns scalar for single row; handle both cases
                            start_index = int(np.max(existing_idx)) + 1
                    except Exception:
                        # Fallback: stream through file
                        max_idx = -1
                        with open(csv_path, 'r') as f:
                            _ = f.readline()  # skip header
                            for line in f:
                                if not line:
                                    continue
                                try:
                                    val = int(line.split(',')[0])
                                    if val > max_idx:
                                        max_idx = val
                                except Exception:
                                    continue
                        start_index = max_idx + 1 if max_idx >= 0 else 0

                    append_mode = True

                    wavelength_path = os.path.join(self.param['out_dir'], 'wavelength.dat')
                    if uses_native_dataset_grid(self.param) and os.path.isfile(wavelength_path):
                        existing_wl = np.atleast_1d(np.loadtxt(wavelength_path))
                        if not np.array_equal(existing_wl, self.param['spectrum']['wl']):
                            raise ValueError('Existing wavelength.dat differs from the requested native grid.')

                had_clear = existing_dataset_has_clear_spectra(self.param['out_dir'])
                if had_clear is not None and had_clear != bool(self.param.get('save_clear_spectrum', False)):
                    raise ValueError("Keep save_clear_spectrum unchanged when appending to a dataset.")
            except Exception as exc:
                append_error = exc

        if MPIsize > 1:
            append_error = MPI.COMM_WORLD.bcast(append_error, root=0)
        if append_error is not None:
            raise append_error

        # Rank 0 writes the validated design and metadata.
        if MPIrank == 0:
            # Write/append the design matrix built from X_scaled
            nrows = X_scaled.shape[0]
            idx = (np.arange(nrows, dtype=np.int64) + start_index).reshape(-1, 1)
            csv_param_columns = [dataset_column_name(str(p)) for p in par]
            filler_column = vmr_filler_column(self.param)
            filler_values = vmr_filler_values_for_design(X_scaled, self.param, csv_param_columns)

            if self.param.get('mixed_planet_class', False):
                csv_values = X_scaled.copy()
                try:
                    mp_idx = csv_param_columns.index('Mp')
                except ValueError as exc:
                    raise ValueError('Mixed rocky/gaseous datasets require Mp to be sampled with Mp_range.') from exc
                is_gaseous_col = (
                    csv_values[:, mp_idx] >= PLANET_CLASS_MASS_THRESHOLD_MJ
                ).astype(np.int64).reshape(-1, 1)
                for surface_col in ['Ag', 'Ag1', 'Ag2', 'Ag3']:
                    if surface_col in csv_param_columns:
                        csv_values[is_gaseous_col[:, 0] == 1, csv_param_columns.index(surface_col)] = 0.0
                data = np.concatenate((idx, is_gaseous_col, csv_values), axis=1)
            else:
                data = np.concatenate((idx, X_scaled), axis=1)
            if filler_values is not None:
                data = np.concatenate((data, filler_values), axis=1)
            if derived_columns:
                evaluations = dict(zip(csv_param_columns, X_scaled.T))
                _, tirr_values, tp_values = dataset_thermal_state(
                    self.param, evaluations, self._base_temperature
                )
                temperatures = {'Tp': tp_values, 'Tirr': tirr_values}
                derived_values = np.column_stack([
                    np.broadcast_to(temperatures[name], (nrows,))
                    for name in derived_columns
                ])
                data = np.concatenate((data, derived_values), axis=1)

            if 'snr' in csv_param_columns:
                # Change storage order only; preserve seeded sampling coordinates.
                snr_column = (
                    1 + int(bool(self.param.get('mixed_planet_class', False)))
                    + csv_param_columns.index('snr')
                )
                if snr_column != data.shape[1] - 1:
                    data = np.concatenate((
                        data[:, :snr_column],
                        data[:, snr_column + 1:],
                        data[:, snr_column:snr_column + 1],
                    ), axis=1)

            if append_mode:
                with open(csv_path, 'ab') as f:
                    np.savetxt(f, data, delimiter=',', comments='', fmt='%.17g')
            else:
                header = ','.join(dataset_header_columns(
                    par,
                    bool(self.param.get('mixed_planet_class', False)),
                    vmr_filler_column(self.param),
                    derived_columns,
                ))
                np.savetxt(csv_path, data, delimiter=',', header=header, comments='', fmt='%.17g')

            # Update sidecar metadata
            resume_keys = (
                'gas_par_space', 'gas_fill', 'PT_profile_type', 'fit_wtr_cld',
                'fit_amm_cld', 'wtr_cld_type', 'add_noise', 'noise_model',
                'gaussian_noise', 'curated_noise', 'save_clear_spectrum',
                'save_derived_temperatures', 'albedo_calc', 'fp_over_fs',
            )
            if uses_native_dataset_grid(self.param):
                resume_keys += ('wave_file', 'wave_range', 'physics_model_code_language', 'opac_data')
            if self.param['PT_profile_type'] == 'parametric':
                resume_keys += ('molar_heat_capacities', 'H2_He_ratio')
                if not self.param.get('mixed_planet_class'):
                    resume_keys += ('rocky',)
                if 'P0' not in csv_param_columns and self.param['gas_par_space'] != 'partial_pressure':
                    resume_keys += ('P0',)
                resume_keys += tuple(key for key in THERMAL_PARAMETERS if key not in csv_param_columns)
            meta = {
                'columns': dataset_header_columns(
                    par,
                    bool(self.param.get('mixed_planet_class', False)),
                    vmr_filler_column(self.param),
                    derived_columns,
                ),
                'derived_columns': (
                    ([filler_column] if filler_column is not None else [])
                    + derived_columns
                ),
                'temperature_units': (
                    {'Tp': 'K', 'Tirr': 'K'}
                    if self.param.get('save_derived_temperatures', False) else {}
                ),
                'resume_settings': {key: self.param.get(key) for key in resume_keys},
                'n_rows': int(start_index + nrows),
                'n_cols': int(data.shape[1] - 1),
                'mixed_planet_class': bool(self.param.get('mixed_planet_class', False)),
                'planet_class_mass_threshold_Mj': PLANET_CLASS_MASS_THRESHOLD_MJ if self.param.get('mixed_planet_class', False) else None,
                'random_seed': dataset_random_seed(self.param),
                'ExoReL_version': str(__version__),
                'Mp_prior_type': self.param.get('Mp_prior_type'),
                'Rp_prior_type': self.param.get('Rp_prior_type'),
                'n_resampled_nonfinite_rows': int(n_resampled_nonfinite_rows) if 'n_resampled_nonfinite_rows' in locals() else 0,
            }
            save_dataset_json(os.path.join(self.param['out_dir'], 'dataset_meta.json'), meta)

        if MPIsize > 1:
            MPI.COMM_WORLD.Barrier()
            # Broadcast starting index to all ranks
            start_index = MPI.COMM_WORLD.bcast(start_index if MPIrank == 0 else None, root=0)
        
        return self._generate_samples(X_scaled, par, start_index)

    def _resume(self):
        result = None
        error = None
        if MPIrank == 0:
            try:
                print('Loading existing dataset design for resume.', flush=True)
                result = load_dataset_resume_design(self.param)
            except Exception as exc:
                error = exc
        if MPIsize > 1:
            error = MPI.COMM_WORLD.bcast(error, root=0)
        if error is not None:
            raise error
        if MPIsize > 1:
            result = MPI.COMM_WORLD.bcast(result, root=0)
        X_scaled, par, start_index, total = result
        if MPIrank == 0:
            print(f'Resuming {total} CSV rows; {start_index} already compacted. '
                  'Checking remaining sample files across MPI ranks.', flush=True)
        return self._generate_samples(X_scaled, par, start_index, resume=True)

    def _generate_samples(self, X_scaled, par, start_index, resume=False):
        # split X_scaled among MPI ranks for parallel processing if MPIsize is > 0.
        # Loop over the subset of X_scaled assigned to each rank, assign the samples
        # to the parameters in the self.param dictionary and generate the spectra.
        # Recompute the ordered parameter list consistently across ranks

        if MPIimport or MPIrank == 0:
            # Determine work partition for this rank
            total = X_scaled.shape[0]
            size = MPIsize if MPIimport else 1
            rank = MPIrank if MPIimport else 0
            start = (total * rank) // size
            end = (total * (rank + 1)) // size

            gps = self.param.get('gas_par_space')

            other_params = ["Rs", "Ms", "Ts", "major-a", "Tp", "Ag", "Ag1", "Ag2", "Ag3", "Ag_x1", "Ag_x2", "phi"]

            copy_phi = copy.deepcopy(self.param['phi'])
            base_class_values = {
                key: copy.deepcopy(self.param.get(key))
                for key in [
                    'P0', 'rocky', 'gaseous_planet', 'fit_p0', 'fit_ag',
                    'Ag', 'Ag1', 'Ag2', 'Ag3', 'Ag_x1', 'Ag_x2',
                    'gas_fill', 'fit_H2',
                ]
            }

            worker_error = None
            try:
                # Tight loop over this rank's chunk
                for i in range(start, end):
                    gidx = int(start_index + i)
                    fname = os.path.join(self.param['out_dir'], f'sample_{gidx:07d}.json')
                    if resume and dataset_sample_complete(fname, gidx, self.param):
                        continue
                    row = X_scaled[i]

                    # Build evaluation dict mapping each parameter to its sampled value.
                    # Dataset files historically used a mix of retrieval aliases
                    # (e.g. ptopw_range) and forward-model names (e.g. Pw_top_range).
                    eval_map = {}
                    for j, name in enumerate(par):
                        if name.endswith('_range'):
                            key = name[:-6]
                        else:
                            # Molecule names and other direct keys
                            key = name
                        key = DATASET_RANGE_ALIASES.get(key, key)
                        eval_map[key] = row[j]

                    if (self.param['fit_p0'] or self.param['PT_profile_type'] == 'parametric') and gps != 'partial_pressure' and 'P0' in eval_map:
                        self.param['P0'] = 10. ** eval_map['P0']

                    if self.param['fit_wtr_cld'] and self.param['PT_profile_type'] == 'isothermal':
                        if all(k in eval_map for k in ['Pw_top', 'cldw_depth', 'CR_H2O']):
                            for j in ['Pw_top', 'cldw_depth', 'CR_H2O']:
                                self.param[j] = 10. ** eval_map[j]
                        elif all(k in self.param for k in ['pH2O', 'dH2O', 'crH2O']):
                            self.param['Pw_top'] = 10. ** self.param['pH2O']
                            self.param['cldw_depth'] = 10. ** self.param['dH2O']
                            self.param['CR_H2O'] = 10. ** self.param['crH2O']
                    if self.param['fit_amm_cld'] and self.param['PT_profile_type'] == 'isothermal':
                        if all(k in eval_map for k in ['Pa_top', 'clda_depth', 'CR_NH3']):
                            for j in ['Pa_top', 'clda_depth', 'CR_NH3']:
                                self.param[j] = 10. ** eval_map[j]
                        elif all(k in self.param for k in ['pNH3', 'dNH3', 'crNH3']):
                            self.param['Pa_top'] = 10. ** self.param['pNH3']
                            self.param['clda_depth'] = 10. ** self.param['dNH3']
                            self.param['CR_NH3'] = 10. ** self.param['crNH3']

                    if gps in ('volume_mixing_ratio', 'vmr') and (self.param.get('gas_fill') is not None):
                        # Ensure filler completes the sum to unity
                        s = 0.0
                        for mol in self.param['fit_molecules']:
                            s += 10. ** eval_map[mol]
                            self.param['vmr_' + mol] = 10. ** eval_map[mol]
                        fill_vmr = 1.0 - s
                        if not np.isfinite(fill_vmr) or fill_vmr <= 0.0:
                            raise InvalidVMRCompositionError(
                                "GEN_DATASET VMR sample is outside the "
                                "composition simplex: fitted gas VMRs must sum "
                                "to less than 1."
                            )
                        self.param['vmr_' + self.param['gas_fill']] = fill_vmr
                    elif gps in ('centered_log_ratio', 'clr'):
                        self.param, _ = clr_to_vmr(self.param, eval_map)
                    elif gps == 'partial_pressure':
                        pp = []
                        for mol in self.param['fit_molecules']:
                            pp.append(10.0 ** eval_map[mol])
                        self.param['P0'] = np.sum(pp)
                        for mol in self.param['fit_molecules']:
                            self.param['vmr_' + mol] = (10.0 ** eval_map[mol]) / self.param['P0']

                    if self.param['PT_profile_type'] == 'parametric':
                        for name in ('T_surface', 'T_join', 'tau_join', 'gamma', 'eta'):
                            if name in eval_map:
                                self.param[name] = (10. ** eval_map[name]
                                                    if name in ('tau_join', 'gamma') else eval_map[name])

                    if 'Rp' in eval_map.keys():
                        self.param['Rp'] = eval_map['Rp'] + 0.0
                    if 'Mp' in eval_map.keys():
                        self.param['Mp'] = eval_map['Mp'] + 0.0
                    if 'gp' in eval_map.keys():
                        if self.param['fit_g']:
                            self.param['gp'] = 10. ** (eval_map['gp'] - 2.0)
                        else:
                            self.param['gp'] = eval_map['gp'] + 0.0
                    else:
                        self.param['gp'] = None

                    if self.param['gp'] is not None and self.param['Mp'] is not None and self.param['Rp'] is None:
                        self.param['Rp'] = (np.sqrt((const.G.value * const.M_jup.value * self.param['Mp']) / self.param['gp'])) / const.R_jup.value
                    elif self.param['gp'] is not None and self.param['Rp'] is not None and self.param['Mp'] is None:
                        self.param['Mp'] = ((self.param['gp'] * ((self.param['Rp'] * const.R_jup.value) ** 2.)) / const.G.value) / const.M_jup.value
                    elif self.param['Mp'] is not None and self.param['Rp'] is not None and self.param['gp'] is None:
                        self.param['gp'] = (const.G.value * const.M_jup.value * self.param['Mp']) / ((const.R_jup.value * self.param['Rp']) ** 2.)
                    elif self.param['Rp'] is not None and self.param['Mp'] is not None and self.param['gp'] is not None:
                        pass

                    for j in other_params:
                        if j in eval_map.keys():
                            self.param[j] = eval_map[j] + 0.0
                    if 'cld_frac' in eval_map:
                        self.param['cld_frac'] = validate_cloud_fraction(
                            eval_map['cld_frac']
                        )
                    if 'snr' in eval_map:
                        self.param['snr'] = eval_map['snr'] + 0.0
                        if self.param['snr'] <= 0.0:
                            raise ValueError("The sampled SNR must be positive. Please check 'snr_range'.")

                    row_is_gaseous = False
                    if self.param.get('mixed_planet_class', False):
                        row_is_gaseous = bool(self.param['Mp'] >= PLANET_CLASS_MASS_THRESHOLD_MJ)
                        self.param['is_gaseous'] = row_is_gaseous
                        self.param['gas_par_space'] = 'vmr'
                        self.param['gas_fill'] = 'H2'
                        self.param['fit_H2'] = False
                        if row_is_gaseous:
                            self.param['rocky'] = False
                            self.param['gaseous_planet'] = True
                            if self.param['PT_profile_type'] == 'parametric':
                                self.param['fit_p0'] = base_class_values['fit_p0']
                                if 'P0' not in eval_map and base_class_values['P0'] is not None:
                                    self.param['P0'] = base_class_values['P0']
                            else:
                                self.param['fit_p0'] = False
                                self.param['P0'] = 10. ** 11.5
                            self.param['fit_ag'] = False
                            self.param['Ag'] = 0.0
                            if self.param['surface_albedo_parameters'] == int(3):
                                self.param['Ag1'] = 0.0
                                self.param['Ag2'] = 0.0
                            elif self.param['surface_albedo_parameters'] == int(5):
                                self.param['Ag1'] = 0.0
                                self.param['Ag2'] = 0.0
                                self.param['Ag3'] = 0.0
                        else:
                            self.param['rocky'] = True
                            self.param['gaseous_planet'] = False
                            self.param['fit_p0'] = base_class_values['fit_p0']
                            self.param['fit_ag'] = base_class_values['fit_ag']
                            if 'P0' not in eval_map and base_class_values['P0'] is not None:
                                self.param['P0'] = base_class_values['P0']
                            for surf_key in ['Ag', 'Ag1', 'Ag2', 'Ag3', 'Ag_x1', 'Ag_x2']:
                                if surf_key not in eval_map and base_class_values[surf_key] is not None:
                                    self.param[surf_key] = base_class_values[surf_key]

                    (
                        self.param['equivalent_a'],
                        self.param['Tirr'],
                        self.param['Tp'],
                    ) = dataset_thermal_state(self.param, eval_map, self._base_temperature)
                    if resume and 'Tirr' in eval_map:
                        self.param['Tirr'] = eval_map['Tirr']

                    if "phi" not in eval_map.keys():
                        self.param['phi'] = math.pi * copy_phi / 180.0
                    else:
                        self.param['phi'] = math.pi * self.param['phi'] / 180.0

                    # Generate spectrum for this sample on this rank
                    save_clear = self.param.get('save_clear_spectrum', False)
                    result = forward(
                        self.param,
                        evaluation=None,
                        retrieval_mode=False,
                        core_number=rank,
                        albedo_calc=self.param['albedo_calc'],
                        fp_over_fs=self.param['fp_over_fs'],
                        canc_metadata=True,
                        return_clear_spectrum=save_clear,
                        rt_tables=self.rt_tables, network_weights=self.network_weights,
                    )
                    if save_clear:
                        wl, model, clear_model = result
                    else:
                        wl, model = result

                    data = np.array([wl, model]).T
                    errorbars = None
                    if self.param['add_noise'] and not self.param['albedo_calc']:
                        if self.param.get('noise_model') != 0:
                            raise ValueError("GEN_DATASET currently supports add_noise only with noise_model=0.")
                        noisy_data = add_dataset_noise(
                            self.param, data, gidx, rank, eval_map
                        )
                        data = noisy_data
                        model = noisy_data[:, 1]
                        errorbars = noisy_data[:, 2]

                    # Save spectrum and sampled parameters to a JSON file for this sample
                    # Build parameters payload: prefix gas keys with 'vmr_'
                    payload_params = {}
                    if self.param.get('save_derived_temperatures', False):
                        payload_params['Tp'] = self.param['Tp']
                        payload_params['Tirr'] = self.param['Tirr']

                    if gps != 'partial_pressure':
                        gas_fill = self.param.get('gas_fill')
                        payload_params['P0'] = self.param['P0'] + 0.0
                        if gas_fill is not None:
                            payload_params['vmr_' + str(gas_fill)] = self.param['vmr_' + str(gas_fill)]
                            payload_params[str(gas_fill) + '_filler'] = self.param['vmr_' + str(gas_fill)]
                    else:
                        gas_fill = None

                    for k, v in eval_map.items():
                        if (k in self.param['fit_molecules']) or (gas_fill is not None and k == gas_fill):
                            payload_params['vmr_' + str(k)] = self.param['vmr_' + str(k)]
                        else:
                            # Keep other sampled parameters as-is (e.g., 'Rp', 'P0', 'ag1', ...)
                            payload_params[str(k)] = self.param[str(k)]
                    if self.param['add_noise']:
                        payload_params['snr'] = self.param['snr'] + 0.0

                    record = {
                        'index': gidx,
                        'wavelength': self.param['wave_file'],
                        'data': {
                            'wavelength': np.asarray(wl, dtype=float).tolist(),
                            'spectrum': np.asarray(model, dtype=float).tolist(),
                            'errorbars': (
                                np.asarray(errorbars, dtype=float).tolist()
                                if errorbars is not None
                                else None
                            ),
                        },
                        'parameters': payload_params,
                    }
                    if save_clear:
                        record['data']['clear_spectrum'] = np.asarray(clear_model, dtype=float).tolist()
                    if self.param.get('mixed_planet_class', False):
                        record['is_gaseous'] = bool(row_is_gaseous)
                        record['planet_class'] = 'gaseous' if row_is_gaseous else 'rocky'

                    # One file per sample to avoid MPI contention
                    save_dataset_json(fname, record)

            except Exception as exc:
                if not resume:
                    raise
                worker_error = f'Rank {rank}: {type(exc).__name__}: {exc}'
            if resume:
                errors = (MPI.COMM_WORLD.allgather(worker_error)
                          if MPIsize > 1 else [worker_error])
                failures = [error for error in errors if error is not None]
                if failures:
                    raise RuntimeError('Dataset resume failed: ' + failures[0])

            if MPIimport:
                MPI.COMM_WORLD.Barrier()

            compact_error = None
            if rank == 0:
                try:
                    compact_kwargs = {'ignore_before': start_index} if resume else {}
                    compact_meta = compact_dataset_samples(self.param['out_dir'], **compact_kwargs)
                    if compact_meta is not None:
                        meta_path = os.path.join(self.param['out_dir'], 'dataset_meta.json')
                        if os.path.isfile(meta_path):
                            with open(meta_path, 'r') as f:
                                meta = json.load(f)
                        else:
                            meta = {}
                        meta.update(compact_meta)
                        save_dataset_json(meta_path, meta)
                except Exception as exc:
                    compact_error = exc
            if MPIsize > 1:
                compact_error = MPI.COMM_WORLD.bcast(compact_error, root=0)
            if compact_error is not None:
                raise compact_error

            # Guard against improper exit
            if MPIimport:
                MPI.COMM_WORLD.Barrier()
