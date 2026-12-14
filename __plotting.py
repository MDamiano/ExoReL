import os
import sys
import copy
import math
import json
import itertools
import contextlib
import functools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from astropy import constants as const
import arviz as az # type: ignore
from scipy.interpolate import interp1d
from scipy.special import ndtri
from scipy.stats import gaussian_kde

from .__utils import (
    MULTI_SOLUTION_DELTA_LOG_EVIDENCE_THRESHOLD,
    find_nearest,
    reso_range,
    model_finalizzation,
    water_cloud_ice_mask,
)

_COMMON_PLOT_STYLE = 'seaborn-v0_8-white'
_COMMON_PLOT_RCPARAMS = {
    'font.size': 15,
    'axes.labelsize': 15,
    'axes.titlesize': 15,
    'legend.fontsize': 15,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
}


def _apply_plot_style():
    try:
        plt.style.use(_COMMON_PLOT_STYLE)
    except Exception:
        pass
    plt.rcParams.update(_COMMON_PLOT_RCPARAMS)


def _isolate_posterior_plot_style(plot_fn):
    """Run posterior plotting with local style, isolated from global rcParams."""
    @functools.wraps(plot_fn)
    def wrapped(*args, **kwargs):
        style_name = 'seaborn-v0_8-white'
        if style_name in plt.style.available:
            style_ctx = plt.style.context(style_name)
        else:
            style_ctx = contextlib.nullcontext()
        with plt.rc_context(rc=plt.rcParamsDefault), style_ctx:
            return plot_fn(*args, **kwargs)
    return wrapped


def _forward_plot_spectrum(mnest, cube, n_obs=0, phi=None):
    """Return the finalized, cloud-fraction-corrected plotting spectrum."""
    return mnest._forward_cube(
        cube,
        phi=phi,
        n_obs=n_obs,
        retrieval_mode=False,
    )


def _fill_spectral_band(ax, observation, lower, upper, **kwargs):
    """Draw independent bins, or separate continuous segments for each spectrum."""
    if observation.get('bins', True) and 'wl_low' in observation and 'wl_high' in observation:
        gap = np.full(len(lower), np.nan)
        x = np.column_stack((observation['wl_low'], observation['wl_high'], gap)).ravel()
        low = np.column_stack((lower, lower, gap)).ravel()
        high = np.column_stack((upper, upper, gap)).ravel()
        ax.fill_between(x, low, high, **kwargs)
    else:
        groups = observation.get('spectrum_index', np.zeros(len(lower), dtype=int))
        for index in np.unique(groups):
            mask = groups == index
            ax.fill_between(np.asarray(observation['wl'])[mask], np.asarray(lower)[mask],
                            np.asarray(upper)[mask], **kwargs)


def _plot_spectrum_residuals(ax, observation, model, model_interval=None, residual_interval=None):
    """Raw data-minus-model residuals with measurement errors and model bounds.

    Model intervals are relative to the best-fit model. Alternatively,
    residual_interval contains quantiles of data + sampled offset - sampled model.
    Both are separate from measurement errors.
    """
    data = np.asarray(observation['Fplanet'], dtype=float)
    uncertainty = np.asarray(observation['error_p'], dtype=float)
    model = np.asarray(model, dtype=float)
    if model.shape != data.shape:
        raise ValueError('Residual model must match the observed spectrum shape.')
    if np.any(~np.isfinite(uncertainty)) or np.any(uncertainty <= 0):
        raise ValueError('Residuals require finite, positive measurement uncertainties.')
    residual = data - model
    extents = [np.abs(residual) + uncertainty]
    if model_interval is not None or residual_interval is not None:
        lower, upper = (np.asarray(residual_interval) if residual_interval is not None
                        else np.asarray(model_interval) - model)
        _fill_spectral_band(ax, observation, lower, upper,
                            color='#404784', alpha=.25, linewidth=0, zorder=0,
                            label='_nolegend_')
        extents.extend([np.abs(lower), np.abs(upper)])
    ax.axhline(0., color='#666666', linestyle='--', linewidth=.9, zorder=1)
    ax.errorbar(
        observation['wl'], residual, yerr=uncertainty,
        linestyle='', elinewidth=.6, ecolor=(.25, .25, .25, .35),
        color='#e24a33', marker='o', markerfacecolor='#e24a33',
        markeredgecolor='none', markersize=2.4, capsize=0., zorder=2,
    )
    ax.set_ylabel('Residuals', fontsize=11)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    ax.yaxis.get_offset_text().set_fontsize(10)
    finite = np.concatenate(extents)
    finite = finite[np.isfinite(finite)]
    limit = 1.15 * np.max(finite) if finite.size else 1.
    ax.set_ylim(-limit, limit)
    ax.tick_params(axis='both', labelsize=11)


def _plot_residual_qq(ax, observation, model):
    """Unbinned standardized residuals against fixed N(0, 1) quantiles."""
    residual = (np.asarray(observation['Fplanet']) - np.asarray(model)) / np.asarray(observation['error_p'])
    observed = np.sort(residual[np.isfinite(residual)])
    if not observed.size:
        raise ValueError('Q-Q plot requires at least one finite residual.')
    theoretical = ndtri((np.arange(observed.size) + .5) / observed.size)
    low = min(theoretical.min(), observed.min())
    high = max(theoretical.max(), observed.max())
    pad = .08 * max(high - low, 1.)
    limits = (low - pad, high + pad)
    ax.plot(limits, limits, color='#666666', linestyle='--', linewidth=.9, zorder=1)
    ax.plot(theoretical, observed, linestyle='', marker='o', markersize=2.4,
            markeredgecolor='none', color='#404784', zorder=2)
    ax.set(xlim=limits, ylim=limits)
    ax.set_aspect('auto')
    ax.set_title('Normal Q–Q', fontsize=12)
    ax.set_xlabel('Standard-normal quantiles', fontsize=10)
    ax.set_ylabel(r'Standardized residuals [$\sigma$]', fontsize=10)
    ax.tick_params(labelsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))


def _plot_residual_distribution(ax, observation, model):
    """Compare an unbinned Scott-bandwidth KDE of standardized residuals to N(0,1)."""
    z = (np.asarray(observation['Fplanet']) - np.asarray(model)) / np.asarray(observation['error_p'])
    z = z[np.isfinite(z)]
    if not z.size:
        raise ValueError('Residual density requires at least one finite residual.')
    kde = gaussian_kde(z, bw_method='scott') if z.size > 1 and np.ptp(z) > 0 else None
    bandwidth = float(np.sqrt(kde.covariance[0, 0])) if kde is not None else 0.
    x = np.linspace(min(-4.5, z.min() - 4 * bandwidth),
                    max(4.5, z.max() + 4 * bandwidth), 600)
    if kde is not None:
        ax.plot(x, kde(x), color='#404784', linewidth=1.5, label='Residuals (KDE)')
    else:
        ax.axvline(z[0], color='#404784', linewidth=1.5, label='Residuals (constant)')
    ax.plot(x, np.exp(-.5 * x**2) / np.sqrt(2 * np.pi),
            color='#666666', linestyle='--', linewidth=1.2, label=r'$N(0,1)$')
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(bottom=0.)
    ax.set_title('Residual distribution', fontsize=12)
    ax.set_xlabel(r'Standardized residuals [$\sigma$]', fontsize=10)
    ax.set_ylabel('Probability density', fontsize=10)
    ax.tick_params(labelsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.legend(frameon=False, fontsize=8, loc='upper right')


def _annotate_spectrum_fit(ax, observations, models, n_parameters):
    """Annotate the joint diagonal-error chi-square with nominal N-p degrees of freedom."""
    chi2 = sum(float(np.sum(((np.asarray(obs['Fplanet']) - np.asarray(model))
                            / np.asarray(obs['error_p'])) ** 2))
               for obs, model in zip(observations, models))
    n_data = sum(np.asarray(obs['Fplanet']).size for obs in observations)
    dof = n_data - n_parameters
    reduced = f'{chi2 / dof:.3f}' if dof > 0 else r'\mathrm{undefined}'
    label = ('Joint fit\n' if len(observations) > 1 else '')
    label += f'$\\chi^2 = {chi2:.2f}$\n$\\chi^2_\\nu = {reduced}$\n$\\nu = {dof}$'
    ax.text(.05, .95, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=10, bbox=dict(facecolor='white', edgecolor='none', alpha=.85),
            zorder=4)


def _plot_wavelength_diagnostics(standardized_ax, observation, model):
    """Show signed standardized residuals at every data wavelength."""
    wavelength = np.asarray(observation['wl'])
    uncertainty = np.asarray(observation['error_p'])
    if np.any(~np.isfinite(uncertainty)) or np.any(uncertainty <= 0):
        raise ValueError('Residuals require finite, positive measurement uncertainties.')
    z = (np.asarray(observation['Fplanet']) - np.asarray(model)) / uncertainty
    standardized_ax.axhspan(-2, 2, color='#404784', alpha=.08, linewidth=0)
    standardized_ax.axhspan(-1, 1, color='#404784', alpha=.16, linewidth=0)
    standardized_ax.axhline(0, color='#666666', linestyle='--', linewidth=.8)
    standardized_ax.vlines(wavelength, 0, z, color='#404784', alpha=.35, linewidth=.6)
    standardized_ax.plot(wavelength, z, linestyle='', marker='o', markersize=2.4,
                         markeredgecolor='none', color='#404784')
    standardized_ax.set_ylabel('Standardized\nresiduals [$\\sigma$]', fontsize=10)
    finite = z[np.isfinite(z)]
    limit = 1.15 * max(2., np.max(np.abs(finite)) if finite.size else 2.)
    standardized_ax.set_ylim(-limit, limit)
    standardized_ax.tick_params(labelsize=10)
    standardized_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))



def _spectrum_diagnostic_axes(n_observations, dpi):
    """Aligned spectrum/residual axes at left; density above Q-Q at right."""
    fig = plt.figure(figsize=(14., 8.6 * n_observations), dpi=dpi, layout='constrained')
    grid = fig.add_gridspec(n_observations, 2, width_ratios=[3.3, 1.55], wspace=.08)
    axes, residual_axes, qq_axes, density_axes = [], [], [], []
    standardized_axes = []
    for obs in range(n_observations):
        left = grid[obs, 0].subgridspec(3, 1, height_ratios=[3.5, 1, 1], hspace=.10)
        right = grid[obs, 1].subgridspec(2, 1, height_ratios=[1, 1.45], hspace=.15)
        main = fig.add_subplot(left[0], sharex=axes[0] if axes else None)
        residual = fig.add_subplot(left[1], sharex=main)
        qq = fig.add_subplot(right[1])
        density = fig.add_subplot(right[0])
        standardized = fig.add_subplot(left[2], sharex=main)
        main.tick_params(labelbottom=False)
        residual.tick_params(labelbottom=False)
        if obs < n_observations - 1:
            standardized.tick_params(labelbottom=False)
        axes.append(main)
        residual_axes.append(residual)
        qq_axes.append(qq)
        density_axes.append(density)
        standardized_axes.append(standardized)
    return fig, axes, residual_axes, qq_axes, density_axes, standardized_axes


def _posterior_observation_grid(mnest, observations):
    """Validate the saved likelihood/model ordering, including overlapping bins."""
    grid = np.column_stack((
        np.concatenate([obs['wl'] for obs in observations]),
        np.concatenate([np.full(len(obs['wl']), i) for i, obs in enumerate(observations)]),
        np.concatenate([np.arange(len(obs['wl'])) for obs in observations]),
    ))
    if mnest.param['spectrum'].get('bins', False):
        grid = np.column_stack((grid, *[
            np.concatenate([obs[key] for obs in observations]) for key in ('wl_low', 'wl_high')
        ]))
    order = np.argsort(grid[:, 0], kind='stable')
    grid = grid[order]
    path = os.path.join(mnest.param['out_dir'], 'posterior_wavelength_grid.dat')
    if len(observations) > 1 or os.path.isfile(path):
        saved = np.loadtxt(path, ndmin=2)
        if not np.array_equal(saved, grid):
            raise ValueError('Posterior wavelength mapping or bin boundaries differ from input observations.')
    return grid, order


def _observation_posterior_samples(mnest, observations, solutions):
    """Restore saved model rows to each input's order, preserving overlapping bins."""
    path = os.path.join(mnest.param['out_dir'], f'random_samples_sol{solutions}.dat')
    if not os.path.isfile(path):
        return None, None
    samples = np.loadtxt(path, ndmin=2)
    if samples.shape[1] < 2 or not np.isfinite(samples).all():
        raise ValueError('Posterior spectra must contain finite wavelengths and model samples.')
    grid, _ = _posterior_observation_grid(mnest, observations)
    if not np.array_equal(grid[:, 0], samples[:, 0]):
        raise ValueError('Posterior wavelength mapping does not match the model samples.')
    models = []
    for index, obs in enumerate(observations):
        rows = np.flatnonzero(grid[:, 1] == index)
        rows = rows[np.argsort(grid[rows, 2], kind='stable')]
        models.append(samples[rows, 1:])
    parameters = None
    if mnest.param.get('offset_to_fit'):
        parameters = np.loadtxt(os.path.join(mnest.param['out_dir'],
                                             f'parameters_samples_sol{solutions}.dat'), ndmin=2)
        if (parameters.shape != (samples.shape[1] - 1, mnest.param['model_n_par'])
                or not np.isfinite(parameters).all()):
            raise ValueError('Posterior offsets and model samples must have matching sample counts.')
    return models, parameters


def _phase_groups(mnest, cube):
    if mnest.param.get('obs_numb') is None:
        return {None: [0]}
    groups = {}
    for obs in range(mnest.param['obs_numb']):
        phi = (mnest._cube_to_evaluation(cube, n_obs=obs)['phi'] if mnest.param['fit_phi']
               else mnest.param['phi' + str(obs)])
        groups.setdefault(phi, []).append(obs)
    return groups


def _emulator_plot_bins(native_wl, lo, hi):
    """Fit complete R≈450 bins within the requested native wavelength range."""
    lo, hi = max(lo, native_wl[0]), min(hi, native_wl[-1])
    if lo >= hi:
        raise ValueError('Plot wavelength range is outside the native emulator grid.')
    count = max(1, int(np.log(hi / lo) / np.log1p(1 / 450)))
    edges = np.geomspace(lo, hi, count + 1)
    return np.column_stack((edges[:-1], edges[1:]))


def _smooth_plot_spectrum(prepared, native_wl, native_albedo):
    """Rebin the native spectrum onto a separate plotting grid."""
    smooth = prepared.copy()
    if prepared.get('physics_model') == 'emulator':
        bins = _emulator_plot_bins(native_wl, prepared['min_wl'], prepared['max_wl'])
    else:
        bins = reso_range(prepared['min_wl'], prepared['max_wl'], res=500, bins=True)
        bins[-1, 1] = prepared['max_wl']
        # Clipping at max_wl can leave the last bin narrower than one native step.
        native = np.asarray(native_wl, dtype=float)
        if len(bins) > 1 and not np.any((native > bins[-1, 0]) & (native < bins[-1, 1])):
            bins = bins[:-1]
    smooth.update(obs_numb=None, wl_native=False, spectrum={
        'wl': bins.mean(axis=1), 'wl_low': bins[:, 0], 'wl_high': bins[:, 1], 'bins': True,
    })
    smooth.pop('starfx', None)  # Flux output needs stellar flux on this new grid.
    return model_finalizzation(smooth, native_wl, native_albedo,
                               planet_albedo=prepared['albedo_calc'], fp_over_fs=prepared['fp_over_fs'])


def _plot_grouped_spectra(mnest, cube, solutions, use_samples):
    observations = mnest._observations()
    posterior, parameters = (_observation_posterior_samples(mnest, observations, solutions)
                             if use_samples else (None, None))
    groups = _phase_groups(mnest, cube)
    result = _spectrum_diagnostic_axes(len(groups), dpi=130)
    fig, axes, residual_axes, qq_axes, density_axes, standardized_axes = result
    all_data, all_models = [], []
    for panel, (phi, indices) in enumerate(groups.items()):
        native = mnest._forward_cube(cube, phi=phi, n_obs=indices[0],
                                    retrieval_mode=False, return_native=True)
        wl, curve = _smooth_plot_spectrum(*native)
        resolution = 450 if mnest.param.get('physics_model') == 'emulator' else 500
        axes[panel].plot(wl, curve, color='#404784', lw=1.2, label=f'Max. likelihood (R={resolution})')
        suffix = '' if len(groups) == 1 else f'_phase{panel}'
        np.savetxt(os.path.join(mnest.param['out_dir'], f'Best_fit{suffix}_sol{solutions}.dat'),
                   np.column_stack((wl, curve)), header=f'wavelength_micron model; phase_deg={np.rad2deg(phi):g}')
        corrected, models, intervals = [], [], []
        for obs in indices:
            original = observations[obs]
            offset = mnest._observation_offset(cube, obs)
            data = dict(original, Fplanet=original['Fplanet'] + offset, bins=mnest.param['spectrum']['bins'])
            _, model = model_finalizzation(*native, planet_albedo=mnest.param['albedo_calc'],
                                           fp_over_fs=mnest.param['fp_over_fs'], n_obs=obs)
            corrected.append(data)
            models.append(model)
            color = plt.get_cmap('tab10')(obs % 10)
            label = os.path.splitext(os.path.basename(mnest.param.get(f'spectrum{obs}', f'spectrum{obs}')))[0]
            label += ' (offset corrected)' if f'spectrum{obs}' in mnest.param.get('offset_to_fit', []) else ''
            axes[panel].errorbar(data['wl'], data['Fplanet'], yerr=data['error_p'],
                                fmt='o', color=color, markersize=4., linewidth=.8, capsize=2., label=label)
            axes[panel].plot(data['wl'], model, linestyle='', marker='D', color='#404784', markersize=3.)
            columns = [data['wl'], model, original['Fplanet'], data['Fplanet'], data['error_p']]
            header = 'wavelength_micron model original_data corrected_data error'
            if mnest.param['spectrum']['bins']:
                columns = [data['wl_low'], data['wl_high']] + columns
                header = 'wl_low_micron wl_high_micron ' + header
            if posterior is not None:
                quantiles = np.quantile(posterior[obs], [.00135, .02275, .16, .5, .84, .97725, .99865], axis=1)
                for level, (lo, hi, alpha) in enumerate(((0, 6, .12), (1, 5, .20), (2, 4, .30))):
                    _fill_spectral_band(axes[panel], data, quantiles[lo], quantiles[hi],
                                        color=color, alpha=alpha, linewidth=0,
                                        label=f'{3-level}σ model' if obs == indices[0] else '_nolegend_')
                draw_offsets = 0. if parameters is None else mnest._observation_offset(parameters.T, obs)
                residuals = original['Fplanet'][:, None] + draw_offsets - posterior[obs]
                interval = np.quantile(residuals, [.16, .84], axis=1)
                intervals.append(interval)
                columns += list(quantiles) + list(interval)
                header += ' model_q00135 model_q02275 model_q16 model_q50 model_q84 model_q97725 model_q99865 residual_q16 residual_q84'
            np.savetxt(os.path.join(mnest.param['out_dir'], f'Best_fit_spectrum{obs}_sol{solutions}.dat'),
                       np.column_stack(columns), header=header)
        combined = {key: np.concatenate([data[key] for data in corrected])
                    for key in ('wl', 'Fplanet', 'error_p')}
        combined['spectrum_index'] = np.concatenate([np.full(len(data['wl']), obs)
                                                      for obs, data in zip(indices, corrected)])
        if mnest.param['spectrum']['bins']:
            combined.update({key: np.concatenate([data[key] for data in corrected])
                             for key in ('wl_low', 'wl_high')})
        combined_model = np.concatenate(models)
        _plot_spectrum_residuals(residual_axes[panel], combined, combined_model,
                                 residual_interval=np.concatenate(intervals, axis=1) if intervals else None)
        _plot_residual_qq(qq_axes[panel], combined, combined_model)
        _plot_residual_distribution(density_axes[panel], combined, combined_model)
        _plot_wavelength_diagnostics(standardized_axes[panel], combined, combined_model)
        axes[panel].legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0., 1.01),
                           title=rf'$\phi = {np.rad2deg(phi):g}^\circ$')
        all_data.extend(corrected)
        all_models.extend(models)
        del native  # Release the prepared atmosphere before the next phase.
    _annotate_spectrum_fit(qq_axes[0], all_data, all_models,
                           int(mnest.param.get('model_n_par', np.size(cube))))
    ylabel = ('Albedo' if mnest.param['albedo_calc'] else
              r'Contrast Ratio (F$_p$/F$_{\star}$)' if mnest.param['fp_over_fs'] else 'Planetary flux [W/m$^2$]')
    for ax in axes:
        ax.set_ylabel(ylabel, fontsize=11)
    standardized_axes[-1].set_xlabel(r'Wavelength [$\mu$m]')
    return result


def plot_nest_spec(mnest, cube, solutions=0, *, use_samples=True):
    """Plot retrieved spectra, confidence bands, residuals, densities and normal Q-Q plots.

    Parameters
    - mnest: MULTINEST instance (provides `param`, `_forward_cube`, and
      `cube_to_param`).
    - cube: parameter cube (array-like)
    - solutions: Optional solution index for filenames
    - use_samples: Allow uncertainty bands from the saved posterior spectra.

    Notes
    - Preserves all original behaviors/outputs while improving visuals and avoiding
      repeated I/O where possible.
    """
    _apply_plot_style()

    def _load_target_bins():
        if mnest.param.get('physics_model') == 'emulator':
            native = mnest.network_weights.wavelength
            lo, hi = native[[0, -1]]
            if not mnest.param['mol_custom_wl']:
                observed = mnest.param['spectrum']['wl']
                lo, hi = min(observed) - 0.05, max(observed) + 0.05
            bins = _emulator_plot_bins(native, lo, hi)
            return bins, bins.mean(axis=1)
        new_wl = reso_range(0.2, 20.0, res=500, bins=True)
        if mnest.param['mol_custom_wl']:
            new_wl_central = np.mean(new_wl, axis=1)
            start = 0
            stop = len(new_wl_central) - 1
        else:
            new_wl_central = np.mean(new_wl, axis=1)
            start = find_nearest(new_wl_central, min(mnest.param['spectrum']['wl']) - 0.05)
            stop = find_nearest(new_wl_central, max(mnest.param['spectrum']['wl']) + 0.05)
        return new_wl[start:stop], new_wl_central[start:stop]

    # Single observation
    if mnest.param['obs_numb'] is None:
        fig, axes, residual_axes, qq_axes, density_axes, standardized_axes = _spectrum_diagnostic_axes(1, dpi=150)
        ax, residual_ax = axes[0], residual_axes[0]
        _, model_native = _forward_plot_spectrum(mnest, cube)
        _plot_residual_qq(qq_axes[0], mnest.param['spectrum'], model_native)
        _plot_residual_distribution(density_axes[0], mnest.param['spectrum'], model_native)
        _plot_wavelength_diagnostics(standardized_axes[0], mnest.param['spectrum'], model_native)
        _annotate_spectrum_fit(
            qq_axes[0], [mnest.param['spectrum']], [model_native],
            int(mnest.param.get('model_n_par', np.size(cube))),
        )
        observed_wavelength = np.asarray(mnest.param['spectrum']['wl']).copy()
        residual_interval = None

        # Data
        ax.errorbar(
            mnest.param['spectrum']['wl'],
            mnest.param['spectrum']['Fplanet'],
            yerr=mnest.param['spectrum']['error_p'],
            linestyle='', linewidth=0.8, color='#222222', marker='o',
            markerfacecolor='#e24a33', markeredgecolor='#222222', markersize=4.5,
            capsize=2.0, label='Data')

        new_wl, new_wl_central = _load_target_bins()

        # Temporarily swap the spectrum grid for plotting a smooth curve.
        if mnest.param['spectrum']['bins']:
            temp_spec = np.array([mnest.param['spectrum']['wl_low'],
                                  mnest.param['spectrum']['wl_high'],
                                  mnest.param['spectrum']['wl']]).T
        else:
            temp_spec = mnest.param['spectrum']['wl'] + 0.0
        mnest.param['spectrum']['wl'] = new_wl_central + 0.0
        mnest.param['spectrum']['wl_low'] = new_wl[:, 0]
        mnest.param['spectrum']['wl_high'] = new_wl[:, 1]

        temp_min, temp_max = mnest.param['min_wl'] + 0.0, mnest.param['max_wl'] + 0.0
        mnest.param['min_wl'] = float(np.min(mnest.param['spectrum']['wl']))
        mnest.param['max_wl'] = float(np.max(mnest.param['spectrum']['wl']))

        if mnest.param.get('physics_model') != 'emulator' and mnest.param['physics_model_code_language'] != 'Python':
            mnest.param['start_c_wl_grid'] = find_nearest(mnest.param['wl_C_grid'], mnest.param['min_wl']) - 35
            mnest.param['stop_c_wl_grid'] = find_nearest(mnest.param['wl_C_grid'], mnest.param['max_wl']) + 35

        # ``forward`` owns the cloudy/clear mixture.
        wl, model = _forward_plot_spectrum(mnest, cube)
        ax.plot(wl, model, color='#404784', linewidth=1.2, label='Best fit')

        best_fit = np.array([wl, model]).T

        # Optional credible intervals from random samples
        rs_path = mnest.param['out_dir'] + f'random_samples_sol{solutions}.dat'
        if use_samples and os.path.isfile(rs_path):
            fl = np.loadtxt(rs_path, ndmin=2)
            if fl.shape[1] < 2:
                raise ValueError(
                    'Posterior spectrum samples must contain a wavelength '
                    'column and at least one spectrum.'
                )
            sample_wavelength = fl[:, 0]
            if (
                not np.all(np.isfinite(sample_wavelength))
                or np.any(np.diff(sample_wavelength) <= 0.0)
            ):
                raise ValueError(
                    'Posterior spectrum wavelengths must be finite and '
                    'strictly increasing.'
                )
            q50 = np.nanquantile(fl[:, 1:], 0.5, axis=1)
            q16, q84 = np.nanquantile(fl[:, 1:], [0.16, 0.84], axis=1)
            q2, q98 = np.nanquantile(fl[:, 1:], [0.0225, 0.9775], axis=1)
            q003, q997 = np.nanquantile(fl[:, 1:], [0.00135, 0.99865], axis=1)

            # Match the upper panel's model-uncertainty widths, evaluated in
            # the original data bins; no division by measurement uncertainty.
            residual_interval = tuple(
                np.maximum(model_native + np.interp(
                    observed_wavelength, sample_wavelength, quantile - q50,
                    left=np.nan, right=np.nan,
                ), 0.)
                for quantile in (q16, q84)
            )

            plot_wavelength = best_fit[:, 0]

            def interval_delta_on_plot_grid(quantile):
                delta = quantile - q50
                if np.array_equal(sample_wavelength, plot_wavelength):
                    return delta
                return np.interp(
                    plot_wavelength,
                    sample_wavelength,
                    delta,
                )

            p16 = best_fit[:, 1] + interval_delta_on_plot_grid(q16)
            p84 = best_fit[:, 1] + interval_delta_on_plot_grid(q84)
            p2 = best_fit[:, 1] + interval_delta_on_plot_grid(q2)
            p98 = best_fit[:, 1] + interval_delta_on_plot_grid(q98)
            p003 = best_fit[:, 1] + interval_delta_on_plot_grid(q003)
            p997 = best_fit[:, 1] + interval_delta_on_plot_grid(q997)

            np.maximum(p16, 0.0, out=p16)
            np.maximum(p84, 0.0, out=p84)
            np.maximum(p2, 0.0, out=p2)
            np.maximum(p98, 0.0, out=p98)
            np.maximum(p003, 0.0, out=p003)
            np.maximum(p997, 0.0, out=p997)

            best_fit = np.column_stack([best_fit, p84, p16, p98, p2, p997, p003])

            ax.fill_between(plot_wavelength, p003, p997, ec=(0, 0, 0, 0), fc=(64/255, 71/255, 132/255, 0.20), label='3σ')
            ax.fill_between(plot_wavelength, p2, p98, ec=(0, 0, 0, 0), fc=(64/255, 71/255, 132/255, 0.35), label='2σ')
            ax.fill_between(plot_wavelength, p16, p84, ec=(0, 0, 0, 0), fc=(64/255, 71/255, 132/255, 0.50), label='1σ')

        # Save best fit table
        np.savetxt(mnest.param['out_dir'] + f'Best_fit_sol{solutions}.dat', best_fit)

        # Restore spectrum grid and bounds
        if mnest.param['spectrum']['bins']:
            mnest.param['spectrum']['wl'] = temp_spec[:, 2]
            mnest.param['spectrum']['wl_low'] = temp_spec[:, 0]
            mnest.param['spectrum']['wl_high'] = temp_spec[:, 1]
        else:
            mnest.param['spectrum']['wl'] = temp_spec + 0.0
        mnest.param['min_wl'] = copy.deepcopy(temp_min)
        mnest.param['max_wl'] = copy.deepcopy(temp_max)
        if mnest.param.get('physics_model') != 'emulator' and mnest.param['physics_model_code_language'] != 'Python':
            mnest.param['start_c_wl_grid'] = find_nearest(mnest.param['wl_C_grid'], mnest.param['min_wl']) - 35
            mnest.param['stop_c_wl_grid'] = find_nearest(mnest.param['wl_C_grid'], mnest.param['max_wl']) + 35

        # Labels and cosmetics
        _plot_spectrum_residuals(
            residual_ax, mnest.param['spectrum'], model_native, residual_interval,
        )
        handles, labels = ax.get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: labels[i] != 'Data')
        ax.legend(
            [handles[i] for i in order], [labels[i] for i in order],
            frameon=False, ncol=len(labels),
            loc='lower left', bbox_to_anchor=(0., 1.08, 1., 0.),
            mode='expand', borderaxespad=0.,
        )
        standardized_axes[0].set_xlabel(r'Wavelength [$\mu$m]')
        if mnest.param['albedo_calc']:
            ax.set_ylabel('Albedo')
        elif mnest.param['fp_over_fs']:
            ax.set_ylabel(r'Contrast Ratio (F$_p$/F$_{\star}$)')
        else:
            ax.set_ylabel('Planetary flux [W/m$^2$]')

    # Numbered observations share a panel when their maximum-likelihood phase angles match.
    else:
        fig, axs, residual_axes, qq_axes, density_axes, standardized_axes = _plot_grouped_spectra(
            mnest, cube, solutions, use_samples,
        )

    # Leave atmospheric profiles prepared for the chemistry and P-T plots that
    # run immediately after the spectrum plot.
    if mnest.param['obs_numb'] is None:
        mnest.cube_to_param(cube)
    else:
        mnest.cube_to_param(cube, n_obs=mnest.param['obs_numb'] - 1)

    # Resolve legend spacing before aligning the distribution and spectrum tops.
    fig.canvas.draw()
    fig.set_layout_engine('none')
    spectrum_axes = axes if mnest.param['obs_numb'] is None else axs
    for spectrum_ax, density_ax in zip(spectrum_axes, density_axes):
        position = density_ax.get_position()
        density_ax.set_position([
            position.x0, position.y0, position.width,
            spectrum_ax.get_position().y1 - position.y0,
        ])

    # Save figure
    plt.savefig(mnest.param['out_dir'] + f'Nest_spectrum_sol{solutions}.pdf')
    plt.close()


def plot_contribution(mnest, cube, solutions=0):
    """Plot RT molecular contributions or emulator abundance sensitivities per phase."""
    _apply_plot_style()
    param = mnest.param
    numbered = param['obs_numb'] is not None
    observations = mnest._observations() if numbered else [param['spectrum']]
    groups = _phase_groups(mnest, cube)
    emulator = param.get('physics_model') == 'emulator'
    directory = 'abundance_sensitivity' if emulator else 'contr_comp'
    out_dir = os.path.join(param['out_dir'], f'{directory}_sol{solutions}')
    os.makedirs(out_dir, exist_ok=True)
    molecules = list(param['fit_molecules'])
    if emulator:
        molecules = [mol for mol in molecules if mol != param['gas_fill']]
    elif param['gas_par_space'] != 'partial_pressure' and param['gas_fill'] is not None:
        molecules.append(param['gas_fill'])
    cloud_species = [mol for mol, enabled in (('H2O', param['fit_wtr_cld']),
                                             ('NH3', param['fit_amm_cld'])) if enabled]
    reference_label = ' + '.join(cloud_species) + ' cloud' if cloud_species else 'Continuum'
    reference_name = '_'.join(cloud_species) + '_cld' if cloud_species else 'continuum'
    if emulator:
        reference_label, reference_name = 'Full retrieved model', 'full_model'
    data_markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h')
    fig, axes = plt.subplots(len(groups), 1, squeeze=False, sharex=True,
                             figsize=(10., 4. * len(groups)), dpi=150)
    try:
        # Keep contribution flags and plotting grids out of the retrieval state.
        mnest.param = dict(param, contribution=True)
        if emulator:
            # Use the nominal mass across curves, including random-error mass priors.
            mnest.param['Mp_err'] = None
        for panel, (phi, indices) in enumerate(groups.items()):
            ax = axes[panel, 0]
            curves = []
            suffix = f'_phase{panel}' if len(groups) > 1 else ''
            header = 'wavelength_micron model'
            if phi is not None:
                header += f'; phase_deg={np.rad2deg(phi):g}'
                ax.set_title(rf'$\phi = {np.rad2deg(phi):g}^\circ$', loc='left')
            for mol in molecules + [None]:
                mnest.param['mol_contr'] = mol
                native = mnest._forward_cube(cube, phi=phi, n_obs=indices[0],
                                            retrieval_mode=False, return_native=True)
                wl, model = _smooth_plot_spectrum(*native)
                del native
                if mol is None:
                    ax.plot(wl, model, color='black', linestyle='--', linewidth=1.7,
                            alpha=.9, label=reference_label)
                    filename = reference_name
                    for mol_wl, mol_model, color in curves:
                        ax.fill_between(mol_wl, np.interp(mol_wl, wl, model), mol_model,
                                        color=color, alpha=.4, linewidth=0.)
                else:
                    label = f'{mol} reduced' if emulator else mol
                    line, = ax.plot(wl, model, linewidth=1.4, label=label)
                    curves.append((wl, model, line.get_color()))
                    filename = f'{mol}_reduced' if emulator else mol
                np.savetxt(os.path.join(out_dir, filename + suffix + '.dat'),
                           np.column_stack((wl, model)), header=header)
            for obs in indices:
                data = observations[obs]
                offset = mnest._observation_offset(cube, obs) if numbered else 0.
                label = (os.path.splitext(os.path.basename(param.get(f'spectrum{obs}', f'spectrum{obs}')))[0]
                         if numbered else 'Data')
                if f'spectrum{obs}' in param.get('offset_to_fit', []):
                    label += ' (offset corrected)'
                ax.errorbar(data['wl'], data['Fplanet'] + offset, yerr=data['error_p'],
                            linestyle='', linewidth=.6, marker=data_markers[obs % len(data_markers)],
                            markersize=4.2, markerfacecolor='white', color='#222222',
                            capsize=1.8, zorder=4, label=label)
            ax.set_ylabel('Albedo' if param['albedo_calc'] else
                          r'Contrast Ratio (F$_p$/F$_{\star}$)' if param['fp_over_fs'] else
                          'Planetary flux [W/m$^2$]')
            ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False,
                      title=r'Gas VMR capped at $10^{-10}$' if emulator else None)
        axes[-1, 0].set_xlabel(r'Wavelength [$\mu$m]')
        fig.tight_layout()
        extended = '_extended' if param['mol_custom_wl'] else ''
        diagnostic = 'abundance_sensitivity' if emulator else 'mol_contribution'
        plt.savefig(os.path.join(param['out_dir'], f'Nest_{diagnostic}{extended}_sol{solutions}.pdf'))
    finally:
        mnest.param = param
        plt.close(fig)

    # Preserve the prepared atmospheric state expected by subsequent plots.
    if numbered:
        mnest.cube_to_param(cube, n_obs=param['obs_numb'] - 1)
    else:
        mnest.cube_to_param(cube)


def _cloud_density_samples(param):
    """Physical density per cloud phase; absent phases contribute zero."""
    pressure = np.asarray(param['P'], dtype=float)
    temperature = np.broadcast_to(np.asarray(param['T'], dtype=float), pressure.shape)
    profiles = {}
    for molecule, enabled, mass in (
        ('H2O', param.get('fit_wtr_cld'), .018),
        ('NH3', param.get('fit_amm_cld'), .017),
    ):
        if not enabled:
            continue
        density = np.zeros(pressure.shape)
        density[:-1] = np.maximum(
            np.asarray(param['condensation_loss_' + molecule])[:-1]
            * mass * pressure[:-1] / const.R.value / temperature[:-1], 0.,
        )
        if molecule == 'H2O':
            ice = (water_cloud_ice_mask(param, temperature)
                   if param['wtr_cld_type'] == 'mixed'
                   else np.full(pressure.shape, param['wtr_cld_type'] == 'ice'))
            profiles['H2O_liquid'] = np.where(~ice, density, 0.)
            profiles['H2O_ice'] = np.where(ice, density, 0.)
        else:
            profiles[molecule] = density
    return profiles


def chemistry_posterior_bands(mnest, solutions=0, *, include_clouds=False):
    """Pointwise median and central 68.27% VMR intervals from posterior atmospheres.

    Use all saved equal-weight parameter samples when available; otherwise
    reproducibly draw 2048 samples from the solution's weighted posterior.
    Reconstruct atmospheres only (no spectra), and restore the best-fit state.
    With include_clouds, also summarize physical density separately per phase;
    absent phases contribute zero rather than being omitted from quantiles.
    At each pressure, quantiles condition on the draw containing that layer;
    never extrapolate below a draw's surface or above its atmospheric grid.
    """
    param = mnest.param
    sample_path = os.path.join(param['out_dir'], f'parameters_samples_sol{solutions}.dat')
    if os.path.isfile(sample_path):
        samples = np.loadtxt(sample_path, ndmin=2)
    else:
        prefix = os.path.join(param['out_dir'], param.get('name_p', '') + '_')
        # Per-mode chains exist only for multimodal runs, which always write
        # solution1.txt; a lone solution0.txt is left over from an earlier run.
        posterior_path = prefix + f'solution{solutions}.txt'
        if solutions == 0 and not os.path.isfile(prefix + 'solution1.txt'):
            posterior_path = prefix + '.txt'
        if not os.path.isfile(posterior_path):
            return None
        posterior = np.loadtxt(posterior_path, ndmin=2)
        weights = posterior[:, 0]
        if (posterior.shape[1] < 3 or np.any(~np.isfinite(posterior))
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError('Invalid posterior samples for chemistry intervals.')
        indices = np.random.default_rng(42).choice(
            len(posterior), 2048, replace=True, p=weights / weights.sum(),
        )
        samples = posterior[indices, 2:]
    if len(samples) < 2 or np.any(~np.isfinite(samples)):
        raise ValueError('Chemistry intervals require at least two finite posterior samples.')

    pressure = np.asarray(param.get('P_standard', param['P']), dtype=float)
    pressure = np.unique(pressure[np.isfinite(pressure) & (pressure > 0)])
    molecules = list(param['fit_molecules'])
    if param.get('gas_fill') is not None:
        molecules.append(param['gas_fill'])
        if not param['rocky']:
            molecules.append('He')
    molecules = list(dict.fromkeys(molecules))
    profiles = {mol: np.full((len(samples), len(pressure)), np.nan) for mol in molecules}
    cloud_profiles = {}
    water_boundaries = np.full((len(samples), 2), np.nan)
    if include_clouds:
        cloud_profiles = {
            phase: np.full((len(samples), len(pressure)), np.nan)
            for phase in _cloud_density_samples(param)
        }
    print(f'Calculating atmospheric 1-sigma intervals from {len(samples)} posterior draws.', flush=True)
    try:
        for index, cube in enumerate(samples):
            # Each draw starts from the same input, not the previous depleted column.
            mnest.param = param
            mnest.cube_to_param(cube)
            atmosphere = mnest.param
            p = np.asarray(atmosphere['P'], dtype=float)
            order = np.argsort(p)
            p = p[order]
            supported = ((pressure >= p[0])
                         & (pressure <= min(p[-1], atmosphere['P0'])))
            for mol in molecules:
                vmr = np.broadcast_to(
                    np.asarray(atmosphere['vmr_' + mol], dtype=float), p.shape,
                )[order]
                # Interpolate VMR in log pressure; retain exact zeros (e.g. ozone masks).
                profiles[mol][index, supported] = np.interp(
                    np.log(pressure[supported]), np.log(p), vmr,
                )
            if include_clouds:
                for phase, density in _cloud_density_samples(atmosphere).items():
                    cloud_profiles[phase][index, supported] = np.interp(
                        np.log(pressure[supported]), np.log(p), density[order],
                    )
                if atmosphere.get('fit_wtr_cld'):
                    # Same top/base convention as the chemistry cloud markers.
                    changes = np.flatnonzero(np.diff(np.asarray(atmosphere['vmr_H2O'])[order]) != 0.)
                    if changes.size:
                        water_boundaries[index] = p[[changes[0], changes[-1]]]
    finally:
        mnest.param = param

    tail = 0.5 * (1.0 - math.erf(1.0 / np.sqrt(2.0)))
    bands = {'pressure': pressure, 'sample_count': len(samples), 'vmr': {}, 'median': {}}
    for mol, values in profiles.items():
        supported = np.sum(np.isfinite(values), axis=0) >= 2
        quantiles = np.full((3, len(pressure)), np.nan)
        quantiles[:, supported] = np.nanquantile(
            values[:, supported], [tail, 0.5, 1 - tail], axis=0,
        )
        bands['vmr'][mol] = quantiles[[0, 2]]
        bands['median'][mol] = quantiles[1]
    if include_clouds:
        bands['cloud_density'] = {}
        bands['cloud_median'] = {}
        valid_boundaries = np.all(np.isfinite(water_boundaries), axis=1)
        bands['cloud_boundaries'] = {
            'H2O': (np.median(water_boundaries[valid_boundaries], axis=0)
                    if np.any(valid_boundaries) else np.array([np.nan, np.nan]))
        }
        for phase, values in cloud_profiles.items():
            supported = np.sum(np.isfinite(values), axis=0) >= 2
            bounds = np.full((3, len(pressure)), np.nan)
            bounds[:, supported] = np.nanquantile(
                values[:, supported], [tail, .5, 1 - tail], axis=0,
            )
            bands['cloud_density'][phase] = bounds[[0, 2]]
            bands['cloud_median'][phase] = bounds[1]
    return bands


def _draw_chemistry_profile(ax, param, *, secondary_axis=True, report=False,
                            molecule_colors=None, credible_bands=None, use_median=False):
    """Draw maximum-likelihood profiles, or pointwise posterior medians with credible bands."""
    # Paul Tol's colour-blind-safe muted palette, retaining the requested H2O
    # blue. Neutral colors remain reserved for surface and cloud boundaries.
    # https://sronpersonalpages.nl/~pault/
    # Assign by species so both figures remain consistent across gas order.
    gas_colors = {
        'H2O': '#2878B5', 'NH3': '#332288', 'CH4': '#DDCC77',
        'H2S': '#44AA99', 'SO2': '#882255', 'CO2': '#CC6677',
        'CO': '#88CCEE', 'O2': '#999933', 'O3': '#AA4499',
        'N2O': '#CC6677', 'N2': '#117733', 'He': '#117733',
        'H2': '#AA4499',
    }
    # The palette has nine colors; distinguish reused colors by line style.
    gas_linestyles = {'N2O': '--', 'He': '--', 'H2': '--'}
    ax.set_prop_cycle(color=list(gas_colors.values()))
    molecule_colors = {**gas_colors, **(molecule_colors or {})}

    def above_surface(pressure, values):
        """Truncate at P0, interpolating an endpoint when it lies between layers."""
        pressure = np.asarray(pressure, dtype=float)
        values = np.broadcast_to(np.asarray(values, dtype=float), pressure.shape)
        order = np.argsort(pressure)
        pressure, values = pressure[order], values[order]
        surface = float(param['P0'])
        keep = pressure <= surface
        clipped_p, clipped_values = pressure[keep], values[keep]
        if clipped_p.size and clipped_p[-1] < surface < pressure[-1]:
            endpoint = np.interp(np.log(surface), np.log(pressure), values)
            clipped_p = np.append(clipped_p, surface)
            clipped_values = np.append(clipped_values, endpoint)
        return clipped_p, clipped_values

    def draw_gas(molecule):
        if use_median and credible_bands is not None:
            abundance = credible_bands['median'][molecule]
            pressure = credible_bands['pressure']
        else:
            abundance = param['vmr_' + molecule]
            pressure = param['P']
        pressure, abundance = above_surface(pressure, abundance)
        line, = ax.loglog(
            abundance, pressure, label=molecule,
            color=molecule_colors.get(molecule),
            linestyle=gas_linestyles.get(molecule, '-'),
            zorder=3,
        )
        if credible_bands is not None and molecule in credible_bands['vmr']:
            lower, upper = credible_bands['vmr'][molecule]
            band_pressure, lower = above_surface(credible_bands['pressure'], lower)
            _, upper = above_surface(credible_bands['pressure'], upper)
            valid = np.isfinite(lower) & np.isfinite(upper) & (upper > 0)
            ax.fill_betweenx(
                band_pressure, np.maximum(lower, 1e-18),
                np.maximum(upper, 1e-18), where=valid,
                color=line.get_color(), alpha=0.14, linewidth=0,
                edgecolor='none', zorder=1, label='_nolegend_',
            )

    for mol in param['fit_molecules']:
        draw_gas(mol)
        if report and mol == 'O3' and param['O3_earth']:
            print(
                str(mol)
                + ' -> Stratosphere: '
                + str(param['vmr_' + mol][np.where(param['vmr_' + mol] > 10.0 ** (-11.0))[0][0]])
                + ', Elsewhere: 0.0'
            )
        elif report:
            print(
                str(mol)
                + ' -> Top: '
                + str(param['vmr_' + mol][0])
                + ', Bottom: '
                + str(param['vmr_' + mol][-1])
            )

    if param['gas_fill'] is not None:
        if not param['rocky']:
            if report:
                print('He' + ' -> Top: ' + str(param['vmr_He'][0]) + ', Bottom: ' + str(param['vmr_He'][-1]))
            draw_gas('He')
        if report:
            print(
                str(param['gas_fill'])
                + ' -> Top: '
                + str(param['vmr_' + param['gas_fill']][0])
                + ', Bottom: '
                + str(param['vmr_' + param['gas_fill']][-1])
            )
        draw_gas(param['gas_fill'])

    ax.set_xlim((1e-18, 1.5))
    ax.set_xlabel('Molecule VMR')
    ax.set_ylabel('Pressure [Pa]')

    def pa_to_bar(y):
        return y / (10.0 ** 5.0)

    def bar_to_pa(y):
        return y * (10.0 ** 5.0)

    if param['fit_wtr_cld']:
        cld_idx = np.where(np.diff(param['vmr_H2O']) != 0.)[0]
        if len(cld_idx) == 0:
            cld_idx = [len(param['P']) - 1]
        cloud_top = param['P'][min(cld_idx)]
        cloud_base = param['P'][max(cld_idx)]
        if use_median and credible_bands is not None:
            cloud_top, cloud_base = credible_bands.get('cloud_boundaries', {}).get(
                'H2O', (cloud_top, cloud_base),
            )

        ax.hlines(
            cloud_base,
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='--',
            alpha=0.5,
            color='black',
            label='H$_2$O cloud',
        )
        ax.hlines(
            cloud_top,
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='--',
            alpha=0.5,
            color='black',
        )
    if param['rocky']:
        ax.hlines(
            param['P0'],
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='-',
            color='black',
            alpha=0.75,
            label='Surface',
        )

    ax.yaxis.set_ticks(10.0 ** np.arange(1.0, 12.1, 1))
    if secondary_axis and sys.version[0] == '3':
        secax_y = ax.secondary_yaxis('right', functions=(pa_to_bar, bar_to_pa))
        secax_y.set_ylabel('Pressure [bar]')

    if param['rocky']:
        ax.set_ylim((1.0, param['P0'] + (0.1 * param['P0'])))
    else:
        bottom = 5 * param['P'][max(cld_idx)] if param['fit_wtr_cld'] else param['P'][-1]
        ax.set_ylim([1.0, bottom])
    ax.set_ylim(sorted(ax.get_ylim(), reverse=True))

    ax.legend(loc='upper left', frameon=False)


def _draw_cloud_density(ax, param, *, secondary_axis=True, credible_bands=None,
                        use_median=False):
    """Draw maximum-likelihood or posterior median cloud densities with optional 1-sigma bands."""
    cloud_profiles = []
    pressure = np.asarray(param['P'], dtype=float)
    temperature = np.broadcast_to(np.asarray(param['T'], dtype=float), pressure.shape)
    for enabled, molecule, molar_mass in (
        (param['fit_wtr_cld'], 'H2O', 0.018),
        (param['fit_amm_cld'], 'NH3', 0.017),
    ):
        if enabled:
            condensation_loss = np.asarray(param['condensation_loss_' + molecule], dtype=float)
            density = np.full(len(pressure), 1.0e-36)
            density[:-1] = np.maximum(
                condensation_loss[:-1] * molar_mass * pressure[:-1]
                / const.R.value / temperature[:-1],
                1.0e-25,
            )
            cloud_profiles.append((molecule, density))

    median_clouds = use_median and credible_bands is not None and 'cloud_median' in credible_bands
    for molecule, density in ([] if median_clouds else cloud_profiles):
        if molecule == 'H2O':
            if param['wtr_cld_type'] == 'mixed':
                ice_mask = water_cloud_ice_mask(param, temperature)
            else:
                ice_mask = np.full(pressure.shape, param['wtr_cld_type'] == 'ice')
            for phase, mask, color in (
                ('liquid', ~ice_mask, '#2878B5'),
                ('ice', ice_mask, '#8054B3'),
            ):
                if np.any(mask):
                    # Mask other phases so separated layers are not joined.
                    ax.loglog(
                        np.where(mask, density, np.nan), pressure,
                        color=color,
                        label=r'H$_2$O (' + phase + ')',
                    )
        else:
            ax.loglog(density, pressure, color='#505A89', linestyle='--', label=molecule)
    if credible_bands is not None:
        colors = {'H2O_liquid': '#2878B5', 'H2O_ice': '#8054B3', 'NH3': '#505A89'}
        band_p = np.asarray(credible_bands['pressure'])
        plot_p = band_p[band_p <= param['P0']]
        if plot_p.size and plot_p[-1] < param['P0'] < band_p[-1]:
            plot_p = np.append(plot_p, param['P0'])
        for phase, bounds in credible_bands.get('cloud_density', {}).items():
            low, high = [np.interp(np.log(plot_p), np.log(band_p), bound)
                         for bound in bounds]
            if median_clouds:
                median = np.interp(np.log(plot_p), np.log(band_p),
                                   credible_bands['cloud_median'][phase])
                label = {'H2O_liquid': r'H$_2$O (liquid)',
                         'H2O_ice': r'H$_2$O (ice)', 'NH3': 'NH3'}[phase]
                ax.loglog(np.maximum(median, 1e-25), plot_p, color=colors[phase],
                          label=label, linestyle='--' if phase == 'NH3' else '-', zorder=3)
            # Zero-density draws belong to the interval; only clip for log display.
            valid = np.isfinite(low) & np.isfinite(high) & (high > 0)
            ax.fill_betweenx(
                plot_p, np.maximum(low, 1e-25), np.maximum(high, 1e-25),
                where=valid, color=colors[phase], alpha=.14,
                linewidth=0, edgecolor='none', zorder=1, label='_nolegend_',
            )
    ax.set_xlim(left=1.0e-15, right=max(ax.get_xlim()[1], 1.0e-14))
    if param['rocky']:
        ax.hlines(
            param['P0'],
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='-',
            color='black',
            alpha=0.75,
            label='Surface',
        )
    ax.set_xlabel(r'Cloud density [kg m$^{-3}$]')
    ax.set_ylabel('Pressure [Pa]')
    if secondary_axis:
        ax.secondary_yaxis('right', functions=(lambda p: p / 1.0e5, lambda p: p * 1.0e5)).set_ylabel('Pressure [bar]')
    ax.set_ylim(sorted(ax.get_ylim(), reverse=True))
    if param['rocky']:
        ax.set_ylim(bottom=param['P0'] + (0.1 * param['P0']))
    ax.legend(frameon=False)


def plot_chemistry(param, solutions=0):
    """Plot maximum-likelihood chemistry without uncertainty bands, plus clouds and molecular mass.

    Parameters
    - param: Parameter dictionary containing atmospheric structure, fitted molecules
      and plotting configuration. Expected keys include (non-exhaustive):
      `fit_molecules`, `P`, `vmr_<mol>`, `rocky`, `P0`, `fit_wtr_cld`, `Pw_top`,
      `cldw_depth`, `gas_fill`, `vmr_He`, `out_dir`, `O3_earth`, `mean_mol_weight`.
    - solutions: Optional integer used to suffix output filenames to distinguish
      between multiple solutions.

    Behavior
    - Creates two figures, plus a cloud-density figure when clouds are enabled:
      1) Volume mixing ratio (VMR) profiles vs pressure for each fitted molecule
         (and optional background gases), with markers for surface and cloud
         boundaries when applicable. Saved as `Nest_chemistry[ (solution N)].pdf`.
      2) Mean molecular mass vs pressure, saved as `Nest_MMM[ (solution N)].pdf`.
      3) Cloud density vs pressure, saved as
         `Nest_cloud_density[ (solution N)].pdf`.
    - Prints top and bottom VMRs (or stratospheric value for O3 when `O3_earth`).
    - Uses Pa on the primary y-axis and adds a secondary axis in bar.
    """
    _apply_plot_style()

    # Chemistry plot
    fig, ax = plt.subplots()

    _draw_chemistry_profile(ax, param, report=True)
    fig.tight_layout()
    fig.savefig(param['out_dir'] + f'Nest_chemistry_sol{solutions}.pdf', bbox_inches='tight')
    plt.close()

    if param['fit_wtr_cld']:
        cld_idx = np.flatnonzero(np.diff(param['vmr_H2O']) != 0.)
        if len(cld_idx) == 0:
            cld_idx = [len(param['P']) - 1]

    def pa_to_bar(y):
        return y / 1.0e5

    def bar_to_pa(y):
        return y * 1.0e5

    # Mean Molecular Mass plot
    fig, ax = plt.subplots()
    ax.semilogy(param['mean_mol_weight'], param['P'], label='Mean Molecular Mass')
    ax.set_xlabel('Mean molecular weight')
    ax.set_ylabel('Pressure [Pa]')

    def _mmm_tick_formatter(x, _pos):
        x_round = round(x)
        if np.isclose(x, x_round, atol=1e-9):
            return f'{int(x_round)}'
        return f'{x:.2f}'.rstrip('0').rstrip('.')

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_mmm_tick_formatter))

    ax.set_xlim((ax.get_xlim()[0], ax.get_xlim()[1]))

    if param['fit_wtr_cld']:
        plt.hlines(
            param['P'][max(cld_idx)],
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='--',
            alpha=0.5,
            color='black',
            label='H$_2$O cloud',
        )
        plt.hlines(
            param['P'][min(cld_idx)],
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='--',
            alpha=0.5,
            color='black',
        )
    if param['rocky']:
        plt.hlines(
            param['P'][int(find_nearest(param['P'], param['P0']))],
            ax.get_xlim()[0],
            ax.get_xlim()[1],
            linestyle='-',
            color='black',
            alpha=0.75,
            label='Surface',
        )

    ax.yaxis.set_ticks(10.0 ** np.arange(1.0, 12.1, 1))
    if sys.version[0] == '3':
        secax_y = ax.secondary_yaxis('right', functions=(pa_to_bar, bar_to_pa))
        secax_y.set_ylabel('Pressure [bar]')

    if param['rocky']:
        ax.set_ylim((1.0, param['P0'] + (0.1 * param['P0'])))
    else:
        bottom = 5 * param['P'][max(cld_idx)]
        ax.set_ylim([1.0, bottom])
    plt.gca().invert_yaxis()

    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(param['out_dir'] + f'Nest_MMM_sol{solutions}.pdf', bbox_inches='tight')
    plt.close()

    # Cloud density plot
    if param['fit_wtr_cld'] or param['fit_amm_cld']:
        fig, ax = plt.subplots()
        _draw_cloud_density(ax, param)
        fig.tight_layout()
        fig.savefig(param['out_dir'] + f'Nest_cloud_density_sol{solutions}.pdf', bbox_inches='tight')
        plt.close(fig)


def _surface_albedo_sigma_slice(param, sigma):
    """Return the surface-albedo sigma values in retrieval order."""
    sigma = np.abs(np.asarray(sigma, dtype=float))

    start = 0
    if param['fit_p0'] and param['gas_par_space'] != 'partial_pressure':
        start += 1
    if param['fit_wtr_cld'] and param['PT_profile_type'] == 'isothermal':
        start += 3
    if param['fit_amm_cld'] and param['PT_profile_type'] == 'isothermal':
        start += 3
    start += len(param['fit_molecules'])

    n_albedo = int(param['surface_albedo_parameters'])
    stop = start + n_albedo
    if sigma.ndim != 1 or sigma.size < stop:
        return None

    return sigma[start:stop]


def _surface_albedo_step_function(wavelength, albedo_values, lambda_values):
    """Evaluate the piecewise-constant surface albedo model on a wavelength grid."""
    step_albedo = np.zeros_like(wavelength, dtype=float)

    x1 = float(lambda_values[0])
    a1 = float(albedo_values[0])
    a2 = float(albedo_values[1])

    step_albedo[wavelength < x1] = a1
    if len(albedo_values) == 2:
        step_albedo[wavelength >= x1] = a2
    else:
        x2 = float(lambda_values[1])
        a3 = float(albedo_values[2])
        step_albedo[(wavelength >= x1) & (wavelength < x2)] = a2
        step_albedo[wavelength >= x2] = a3

    return step_albedo


def _surface_albedo_1sigma_envelope(param, wavelength, sigma):
    """Build a 1σ envelope by exploring all +/- sigma parameter combinations."""
    sigma = _surface_albedo_sigma_slice(param, sigma)
    if sigma is None:
        return None, None

    if param['surface_albedo_parameters'] == int(3):
        base_albedo = np.array([param['Ag1'], param['Ag2']], dtype=float)
        base_lambda = np.array([param['Ag_x1']], dtype=float)
        albedo_sigma = sigma[:2]
        lambda_sigma = sigma[2:]
    elif param['surface_albedo_parameters'] == int(5):
        base_albedo = np.array([param['Ag1'], param['Ag2'], param['Ag3']], dtype=float)
        base_lambda = np.array([param['Ag_x1'], param['Ag_x2']], dtype=float)
        albedo_sigma = sigma[:3]
        lambda_sigma = sigma[3:]
    else:
        return None, None

    curves = []
    low_wl = float(param['min_wl'])
    high_wl = float(param['max_wl'])

    for signs in itertools.product((-1.0, 1.0), repeat=len(sigma)):
        signs = np.asarray(signs, dtype=float)
        test_albedo = np.clip(base_albedo + (signs[:len(base_albedo)] * albedo_sigma), 0.0, 1.0)
        test_lambda = np.clip(base_lambda + (signs[len(base_albedo):] * lambda_sigma), low_wl, high_wl)
        test_lambda = np.maximum.accumulate(test_lambda)
        curves.append(_surface_albedo_step_function(wavelength, test_albedo, test_lambda))

    curves = np.asarray(curves, dtype=float)
    return np.nanmin(curves, axis=0), np.nanmax(curves, axis=0)


def plot_surface_albedo(param, solutions=0, sigma=None):
    """Plot the retrieved piecewise-constant surface albedo function.

    Parameters
    - param: Parameter dictionary containing plotting configuration and the
      albedo step parameters. Expected keys include:
      `surface_albedo_parameters` (int, either 3 or 5), `Ag_x1`, `Ag_x2`
      (optional when 3-parameter), `Ag1`, `Ag2`, `Ag3` (optional when
      3-parameter), `min_wl`, `max_wl`, and `out_dir`.
    - solutions: Optional integer used to suffix the output filename.
    - sigma: Optional full retrieval sigma vector for the active solution. When
      provided, the surface albedo panel uses the corresponding 1σ albedo and
      transition uncertainties for shading.

    Behavior
    - Builds a wavelength array in [`min_wl`, `max_wl`] and renders a step
      function with one transition (`Ag_x1`) for the 3-parameter case, or two
      transitions (`Ag_x1`, `Ag_x2`) for the 5-parameter case.
    - Saves the figure to `Nest_surface_albedo.pdf` (or with a solution suffix).
    """
    _apply_plot_style()

    # Define parameters for the step function
    x1 = param['Ag_x1'] + 0.0
    a1, a2 = param['Ag1'] + 0.0, param['Ag2'] + 0.0
    if param['surface_albedo_parameters'] == int(5):
        x2 = param['Ag_x2'] + 0.0  # wavelength cutoffs in microns
        a3 = param['Ag3'] + 0.0  # albedo values for each region

    surface_sigma = _surface_albedo_sigma_slice(param, sigma)
    if param['surface_albedo_parameters'] == int(3):
        albedo_sigma = [None, None] if surface_sigma is None else list(surface_sigma[:2])
        lambda_sigma = [None] if surface_sigma is None else list(surface_sigma[2:])
    elif param['surface_albedo_parameters'] == int(5):
        albedo_sigma = [None, None, None] if surface_sigma is None else list(surface_sigma[:3])
        lambda_sigma = [None, None] if surface_sigma is None else list(surface_sigma[3:])

    def _adaptive_decimals(err, min_decimals=2, max_decimals=8):
        if err is None:
            return min_decimals
        err = abs(float(err))
        if err == 0.0:
            return min_decimals
        decimals = min_decimals
        while round(err, decimals) == 0.0 and decimals < max_decimals:
            decimals += 1
        return decimals

    def _fmt_pm(value, err, unit=''):
        decimals = _adaptive_decimals(err)
        val_txt = f'{float(value):.{decimals}f}'
        if err is None:
            return val_txt + unit
        return f'{val_txt} ± {float(err):.{decimals}f}{unit}'

    def _vertical_annotate(text, x_pos, y_pos, y_offset, text_x=None):
        if text_x is None:
            text_x = x_pos
        ax.annotate(
            text,
            xy=(x_pos, y_pos),
            xytext=(text_x, y_pos + y_offset),
            ha='center',
            va='bottom' if y_offset >= 0.0 else 'top',
            fontsize=12,
            arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
        )

    # Create data for plotting
    wavelength = np.linspace(param['min_wl'], param['max_wl'], 1000)  # x-axis: wavelength in microns

    # Create the step function
    if param['surface_albedo_parameters'] == int(3):
        step_albedo = _surface_albedo_step_function(wavelength, [a1, a2], [x1])
    elif param['surface_albedo_parameters'] == int(5):
        step_albedo = _surface_albedo_step_function(wavelength, [a1, a2, a3], [x1, x2])

    # Create a high-quality figure
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    # Plot with enhanced styling
    ax.plot(wavelength, step_albedo, linewidth=3, color='#ff7f0e', label='Retrieved surface albedo function')

    # Shade the 1σ retrieval region instead of filling down to y=0.
    shade_low, shade_high = _surface_albedo_1sigma_envelope(param, wavelength, sigma)
    if shade_low is not None and shade_high is not None:
        ax.fill_between(
            wavelength,
            shade_low,
            shade_high,
            alpha=0.25,
            color='#ff7f0e',
            label=r'1$\sigma$ retrieval region',
        )

    # Add vertical lines at transition points
    ax.axvline(x=x1, color='#9467bd', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Transition $\\lambda_1$: {np.round(x1,2)} $\\mu$m')
    if param['surface_albedo_parameters'] == int(5):
        ax.axvline(x=x2, color='#d62728', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Transition $\\lambda_2$: {np.round(x2,2)} $\\mu$m')

    # Enhance the axes and labels
    ax.set_xlabel('Wavelength [$\\mu$m]', fontsize=14, fontweight='bold')
    ax.set_ylabel('Surface Albedo', fontsize=14, fontweight='bold')

    # Set axis limits with a bit of padding
    if param['surface_albedo_parameters'] == int(3):
        ylim_top = np.max([a1, a2]) + 0.1
    elif param['surface_albedo_parameters'] == int(5):
        ylim_top = np.max([a1, a2, a3]) + 0.1
    if shade_high is not None:
        ylim_top = max(ylim_top, float(np.nanmax(shade_high)) + 0.1)
    ax.set_ylim(-0.02, ylim_top)

    # Annotations for step values and transition wavelengths.
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    seg_offset = max(0.04, 0.10 * y_span)
    lambda_text_y = ax.get_ylim()[0] + (0.07 * y_span)
    lambda_target_y = ax.get_ylim()[0] + (0.26 * y_span)
    micron_unit = ' $\\mu$m'

    _vertical_annotate(
        f'a$_1$ = {_fmt_pm(a1, albedo_sigma[0])}',
        (param['min_wl'] + x1) / 2,
        a1,
        seg_offset,
    )
    if param['surface_albedo_parameters'] == int(3):
        _vertical_annotate(
            f'a$_2$ = {_fmt_pm(a2, albedo_sigma[1])}',
            (x1 + param['max_wl']) / 2,
            a2,
            seg_offset,
        )
    elif param['surface_albedo_parameters'] == int(5):
        _vertical_annotate(
            f'a$_2$ = {_fmt_pm(a2, albedo_sigma[1])}',
            (x1 + x2) / 2,
            a2,
            seg_offset,
        )
        _vertical_annotate(
            f'a$_3$ = {_fmt_pm(a3, albedo_sigma[2])}',
            (x2 + param['max_wl']) / 2,
            a3,
            seg_offset,
        )

    _vertical_annotate(
        f'$\\lambda_1$ = {_fmt_pm(x1, lambda_sigma[0], unit=micron_unit)}',
        x1,
        lambda_target_y,
        lambda_text_y - lambda_target_y,
        text_x=x1 - (0.04 * (param['max_wl'] - param['min_wl'])) if param['surface_albedo_parameters'] == int(5) else x1,
    )
    if param['surface_albedo_parameters'] == int(5):
        _vertical_annotate(
            f'$\\lambda_2$ = {_fmt_pm(x2, lambda_sigma[1], unit=micron_unit)}',
            x2,
            lambda_target_y,
            lambda_text_y - lambda_target_y,
            text_x=x2 + (0.04 * (param['max_wl'] - param['min_wl'])),
        )

    # Add a grid for better readability
    ax.grid(True, linestyle='--', alpha=0.3)

    # Format tick labels
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # Customize tick parameters
    ax.tick_params(axis='both', which='major', labelsize=12)

    # Adjust layout
    plt.tight_layout()
    plt.savefig(param['out_dir'] + f'Nest_surface_albedo_sol{solutions}.pdf')
    plt.close()


def plot_PT_profile(mnest, bestfit_cube, solutions=0, *, ax=None,
                    bestfit_color='orange', legend_loc='lower right'):
    """Render P–T bands and contours; return the upper 3-sigma P0 quantile."""
    def _central_quantiles(sigmas):
        sigmas = np.asarray(sigmas, dtype=float)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        span = np.array([math.erf(val * inv_sqrt2) for val in sigmas])
        return 0.5 - 0.5 * span, 0.5 + 0.5 * span

    def _sigma_percentile(sigma):
        return (0.5 + 0.5 * math.erf(float(sigma) / np.sqrt(2.0))) * 100.0

    def _credible_levels(density, masses):
        flat = density.ravel()
        order = np.argsort(flat)[::-1]
        cumulative = np.cumsum(flat[order])
        total = cumulative[-1]
        levels = []
        for mass in masses:
            target = mass * total
            idx = np.searchsorted(cumulative, target, side='left')
            if idx >= len(order):
                idx = len(order) - 1
            levels.append(flat[order[idx]])
        return np.asarray(levels)

    standalone = ax is None
    if standalone:
        _apply_plot_style()

    sample_path = mnest.param['out_dir'] + f'random_temp_samples_sol{solutions}.dat'

    samples = np.loadtxt(sample_path)
    pressure_grid = samples[2:, 0]
    profile_samples = samples[2:, 1:]
    surface_pressures = samples[0, 1:]
    surface_temperatures = samples[1, 1:]

    valid_rows = np.any(np.isfinite(profile_samples), axis=1)
    pressure_grid = pressure_grid[valid_rows]
    profile_samples = profile_samples[valid_rows]

    if pressure_grid.size == 0 or profile_samples.size == 0:
        raise ValueError('Temperature samples are empty; PT profile cannot be generated.')

    sigmas_shading = np.array([3.0, 2.0, 1.0], dtype=float)
    lower, upper = _central_quantiles(sigmas_shading)
    quantile_targets = list(lower) + [0.5] + list(upper[::-1])
    quantiles = np.nanquantile(profile_samples, quantile_targets, axis=1)
    q3_low, q2_low, q1_low, q50, q1_high, q2_high, q3_high = quantiles

    if standalone:
        fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=130)
    color = (64.0 / 255.0, 71.0 / 255.0, 132.0 / 255.0)

    ax.set_yscale('log')
    ax.set_xlabel('Temperature [K]')
    ax.set_ylabel('Pressure [Pa]')

    ax.fill_betweenx(pressure_grid, q3_low, q3_high, color=color, alpha=0.25)
    ax.fill_betweenx(pressure_grid, q2_low, q2_high, color=color, alpha=0.40)
    ax.fill_betweenx(pressure_grid, q1_low, q1_high, color=color, alpha=0.65)

    mnest.cube_to_param(bestfit_cube)
    bestfit_profile = np.asarray(mnest.param['T'])
    bestfit_pressures = np.asarray(mnest.param['P'])
    ax.plot(bestfit_profile, bestfit_pressures, linestyle='--', color=bestfit_color, lw=1.2)
    ax.scatter(bestfit_profile[-1], bestfit_pressures[-1], marker='s', fc=bestfit_color, ec='black', s=30, zorder=6)

    valid_surface_pressures = surface_pressures[
        np.isfinite(surface_pressures) & (surface_pressures > 0.0)
    ]
    surface_pressure_upper = np.percentile(valid_surface_pressures, _sigma_percentile(3.0))
    axis_top_candidates = [pressure_grid[0], bestfit_pressures[0]]
    axis_bottom_candidates = [
        pressure_grid[-1],
        bestfit_pressures[-1],
        surface_pressure_upper,
    ]
    axis_top_candidates = [val for val in axis_top_candidates if np.isfinite(val) and val > 0.0]
    axis_bottom_candidates = [val for val in axis_bottom_candidates if np.isfinite(val) and val > 0.0]

    inset_ax = ax.inset_axes([0.68, 0.64, 0.28, 0.28])
    mask_surface = np.isfinite(surface_temperatures) & np.isfinite(surface_pressures) & (surface_pressures > 0.0)
    temps = surface_temperatures[mask_surface]
    press = surface_pressures[mask_surface]
    sigmas_corner = np.array([0.5, 1.0, 2.0, 3.0], dtype=float)
    credible_masses = 1.0 - np.exp(-0.5 * sigmas_corner ** 2)

    if temps.size > 5 and press.size > 5:
        t_bins = np.linspace(np.nanmin(temps), np.nanmax(temps), 80)
        p_bins = np.logspace(np.log10(np.nanmin(press)), np.log10(np.nanmax(press)), 80)
        hist, t_edges, p_edges = np.histogram2d(temps, press, bins=[t_bins, p_bins])
        density = hist.T
        if density.sum() > 0.0:
            density /= density.sum()
            thresholds = _credible_levels(density, credible_masses)
            thresholds = np.clip(thresholds, np.finfo(float).eps, None)
            thresholds = np.unique(thresholds)
            t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
            p_centers = np.sqrt(p_edges[:-1] * p_edges[1:])
            TT, PP = np.meshgrid(t_centers, p_centers)
            fill_alphas = [0.60, 0.45, 0.30, 0.15]
            dens_max = density.max()
            upper_bound = dens_max * (1.0 + 1e-6)
            for level, alpha in zip(thresholds[::-1], fill_alphas):
                inset_ax.contourf(TT, PP, density, levels=[level, upper_bound], colors=[color], alpha=alpha)
            if thresholds.size > 0:
                inset_ax.contour(TT, PP, density, levels=np.sort(thresholds), colors=[color], linewidths=1.0)

    inset_ax.scatter(bestfit_profile[-1], bestfit_pressures[-1], marker='s', fc=bestfit_color, ec='black', s=30, zorder=7)
    inset_ax.set_xlabel(r'T$_0$ [K]', fontsize=9)
    inset_ax.set_ylabel(r'P$_0$ [Pa]', fontsize=9)
    inset_ax.set_yscale('log')
    inset_ax.invert_yaxis()
    inset_ax.tick_params(axis='both', which='both', labelsize=8)
    inset_ax.margins(x=0.05, y=0.05)

    legend_elements = [
        Line2D([], [], color=bestfit_color, linestyle='--', linewidth=1.2, label='Best fit model'),
        Patch(fc=(color[0], color[1], color[2], 0.65), ec='none', label=r'1$\sigma$'),
        Patch(fc=(color[0], color[1], color[2], 0.40), ec='none', label=r'2$\sigma$'),
        Patch(fc=(color[0], color[1], color[2], 0.25), ec='none', label=r'3$\sigma$'),
    ]
    truth_legend_items = [
        Patch(fc='none', ec='none', label='Truth:'),
        Line2D([], [], linestyle='-', color='black', lw=1.0, label='P-T profile'),
        Line2D([], [], marker='s', linestyle='', color='black', markerfacecolor='white', markeredgecolor='black', ms=5, label='Surface'),
    ]
    truth_legend_added = False

    def _overlay_truth_profile(pressures, temperatures, surface_pressure=None, surface_temperature=None):
        pressures = np.asarray(pressures, dtype=float)
        temperatures = np.asarray(temperatures, dtype=float)
        mask = np.isfinite(pressures) & np.isfinite(temperatures) & (pressures > 0.0)
        if np.count_nonzero(mask) < 2:
            return False
        pressures = pressures[mask]
        temperatures = temperatures[mask]
        order = np.argsort(pressures)
        pressures = pressures[order]
        temperatures = temperatures[order]
        if surface_pressure is None:
            surface_pressure = pressures[-1]
        if surface_temperature is None:
            surface_temperature = temperatures[-1]
        ax.plot(temperatures, pressures, linestyle='-', color='black', lw=1.0)
        ax.scatter(surface_temperature, surface_pressure, marker='s', fc='white', ec='black', s=30, zorder=7)
        inset_ax.scatter(surface_temperature, surface_pressure, marker='s', fc='white', ec='black', s=30, zorder=8)
        axis_top_candidates.append(pressures[0])
        axis_bottom_candidates.append(surface_pressure)
        return True

    param = mnest.param
    if param.get('truths') is not None:
        from .__forward import prepare_forward_parameters

        truths = np.loadtxt(param['truths'], ndmin=1)
        gases = list(param['fit_molecules'])
        if param['gas_fill'] is not None:
            gases.append(param['gas_fill'])
        n_fit = len(bestfit_cube)
        n_posterior = n_fit + 2 - (len(gases) == 1)
        if truths.shape == (n_fit,):
            tmp_param = prepare_forward_parameters(param, evaluation=mnest._cube_to_evaluation(truths))
        elif truths.shape in ((n_posterior,), (n_posterior - 1,)):
            # Posterior order is log(P0), log(VMR) for each gas, albedo, then
            # thermal parameters. Fixed pressure and single-gas VMR are omitted.
            inputs = param.copy()
            values = iter(truths)
            if param['fit_p0'] or param['gas_par_space'] == 'partial_pressure':
                inputs['P0'] = 10.0 ** next(values)
            for gas in gases:
                inputs['vmr_' + gas] = 1.0 if len(gases) == 1 else 10.0 ** next(values)
            albedo_cols = param['surface_albedo_parameters'] if param['fit_ag'] else 0
            ts, tj, log_tau, log_gamma, eta = itertools.islice(values, albedo_cols, albedo_cols + 5)
            inputs.update(T_surface=ts, T_join=tj, tau_join=10.0 ** log_tau,
                          gamma=10.0 ** log_gamma, eta=eta)
            tmp_param = prepare_forward_parameters(inputs)
        else:
            raise ValueError(f"Invalid P-T truth vector in {param['truths']}: expected {n_fit} "
                             f"retrieval values or {n_posterior} posterior values (last optional).")

        truth_profile = tmp_param['T']
        truth_pressure = tmp_param['P']
        truth_surface_pressure = tmp_param['P0']

        plotted = _overlay_truth_profile(
            truth_pressure,
            truth_profile,
            surface_pressure=truth_surface_pressure,
            surface_temperature=truth_profile[-1],
        )
        if plotted and not truth_legend_added:
            legend_elements.extend(truth_legend_items)
            truth_legend_added = True

    axis_top_candidates = [val for val in axis_top_candidates if np.isfinite(val) and val > 0.0]
    axis_bottom_candidates = [val for val in axis_bottom_candidates if np.isfinite(val) and val > 0.0]
    axis_top = min(axis_top_candidates)
    axis_bottom = max(axis_bottom_candidates) * 1.2
    ax.set_ylim(axis_bottom, axis_top)
    ax.autoscale(axis='x', tight=True)
    ax.margins(x=0.05)

    legend = ax.legend(handles=legend_elements, loc=legend_loc, frameon=False)
    if legend is not None:
        legend._legend_box.align = 'left'

    if standalone:
        fig.tight_layout()
        fig.savefig(mnest.param['out_dir'] + f'PT_profile_sol{solutions}.pdf')
        plt.close(fig)
    return surface_pressure_upper


def _place_atmosphere_legends(fig, axes):
    """Wrap each existing legend above its panel, within the panel width."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_height = 0.0
    for ax in axes:
        previous = ax.get_legend()
        handles = previous.legend_handles
        labels = [text.get_text() for text in previous.get_texts()]
        options = dict(
            loc='lower left', bbox_to_anchor=(0, 1.02),
            borderaxespad=0, frameon=False, handlelength=2,
            handletextpad=0.5, columnspacing=1.1, labelspacing=0.35,
        )
        for columns in range(min(4, len(labels)), 0, -1):
            legend = ax.legend(handles, labels, ncols=columns, **options)
            if legend.get_window_extent(renderer).width <= ax.get_window_extent(renderer).width:
                break
        legend = ax.legend(
            handles, labels, ncols=columns,
            **{**options, 'bbox_to_anchor': (0, 1.02, 1, 0), 'mode': 'expand'},
        )
        legend_height = max(legend_height, legend.get_window_extent(renderer).height)
    # Align the panel titles above the tallest wrapped legend.
    for ax in axes:
        ax.set_title(ax.get_title(loc='left'), loc='left',
                     pad=legend_height * 72 / fig.dpi + 18)


def plot_atmosphere(mnest, bestfit_cube, solutions=0, *, chemistry_bands=None):
    """Save a shared-pressure PT, chemistry, and cloud-density publication figure.

    Chemistry curves are pointwise posterior medians within their original
    1-sigma credible bands, truncated at the plotted surface.
    Cloud curves and chemistry cloud-boundary markers use posterior medians.
    PT retains the maximum-likelihood profile. Surface lines mark the
    posterior median P0, with its central 1-sigma interval shaded in all panels.
    Cloud density bands show central 1-sigma posterior intervals per phase,
    including zero-density draws, and stop at the median surface pressure.
    Requires fitted parametric temperatures, enabled clouds, and the same
    posterior temperature samples as ``plot_PT_profile``. Existing standalone
    figures are produced separately by the retrieval plotting workflow.
    The shared lower boundary is the upper 3-sigma posterior P0 quantile.
    """
    param = mnest.param
    if not (
        param.get('fit_T')
        and param.get('PT_profile_type') == 'parametric'
        and (param.get('fit_wtr_cld') or param.get('fit_amm_cld'))
    ):
        return

    with plt.rc_context():
        _apply_plot_style()
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 13,
            'axes.titlesize': 13,
            'legend.fontsize': 10,
            'xtick.labelsize': 11,
            'ytick.labelsize': 11,
            'lines.linewidth': 1.6,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })
        fig, axes = plt.subplots(
            1, 3, sharey=True, figsize=(15, 6.2), layout='constrained',
        )
        try:
            surface_pressure_upper = plot_PT_profile(
                mnest, bestfit_cube, solutions=solutions,
                ax=axes[0], bestfit_color='#E87524',
                legend_loc='lower left',
            )
            pressure_top = axes[0].get_ylim()[1]
            # Display the marginal surface posterior without changing the atmosphere.
            param = mnest.param
            display_param = param.copy()
            if param['rocky']:
                surface_samples = np.loadtxt(
                    os.path.join(param['out_dir'], f'random_temp_samples_sol{solutions}.dat'),
                    max_rows=1,
                )[1:]
                surface_samples = surface_samples[
                    np.isfinite(surface_samples) & (surface_samples > 0)
                ]
                tail = 0.5 * (1.0 - math.erf(1.0 / np.sqrt(2.0)))
                surface_low, surface_median, surface_high = np.quantile(
                    surface_samples, [tail, 0.5, 1.0 - tail],
                )
                display_param['P0'] = surface_median
            if chemistry_bands is None:
                chemistry_bands = chemistry_posterior_bands(
                    mnest, solutions=solutions, include_clouds=True,
                )
            _draw_chemistry_profile(
                axes[1], display_param, secondary_axis=False,
                molecule_colors={'H2O': '#2878B5'},
                credible_bands=chemistry_bands, use_median=True,
            )
            _draw_cloud_density(axes[2], display_param, secondary_axis=True,
                                credible_bands=chemistry_bands, use_median=True)

            for ax, title in zip(axes, (
                '(a) Temperature profile', '(b) Chemistry', '(c) Cloud density',
            )):
                ax.set_title(title, loc='left', pad=12)
                ax.tick_params(axis='both', which='both', direction='in', top=True)
                ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=9))
                ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10)))
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())

            axes[0].set_ylabel('Pressure [Pa]')
            axes[1].set_ylabel('')
            axes[2].set_ylabel('')
            axes[1].set_xlim(left=1e-12)
            axes[1].xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=6))
            axes[2].xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=6))
            if param['rocky']:
                for ax in axes:
                    ax.axhspan(surface_low, surface_high, color='#666666',
                               alpha=0.16, linewidth=0, zorder=0.5,
                               label='_nolegend_')
                axes[0].axhline(
                    surface_median,
                    color='black', linestyle='-', alpha=0.75,
                )
            axes[0].set_ylim(surface_pressure_upper, pressure_top)
            _place_atmosphere_legends(fig, axes)

            fig.savefig(
                param['out_dir'] + f'Nest_atmosphere_sol{solutions}.pdf',
                bbox_inches='tight',
            )
        finally:
            plt.close(fig)


def _mass_radius_sigma(param, sigma):
    """Return the fitted Mp/Rp sigma values from the retrieval vector."""
    sigma = None if sigma is None else np.abs(np.asarray(sigma, dtype=float))

    if sigma is None or sigma.ndim != 1:
        return None, None

    idx = 0
    if param['fit_p0'] and param['gas_par_space'] != 'partial_pressure':
        idx += 1
    if param['fit_wtr_cld'] and param['PT_profile_type'] == 'isothermal':
        idx += 3
    if param['fit_amm_cld'] and param['PT_profile_type'] == 'isothermal':
        idx += 3
    idx += len(param['fit_molecules'])

    if param['fit_ag']:
        idx += int(param['surface_albedo_parameters'])

    if param['fit_T']:
        if param['PT_profile_type'] == 'isothermal':
            idx += 1
        elif param['PT_profile_type'] == 'parametric':
            idx += 5

    if param['fit_cld_frac']:
        idx += 1

    if param['fit_g']:
        idx += 1

    mp_sigma = None
    rp_sigma = None
    if param['fit_Mp']:
        if sigma.size <= idx:
            return None, None
        mp_sigma = float(sigma[idx])
        idx += 1
    if param['fit_Rp']:
        if sigma.size <= idx:
            return mp_sigma, None
        rp_sigma = float(sigma[idx])

    return mp_sigma, rp_sigma


def plot_mass_radius(mnest, cube, solutions=0, sigma=None):
    """Plot the retrieved rocky-planet mass-radius location and fitted uncertainties."""
    if not mnest.param['rocky']:
        return

    _apply_plot_style()
    mnest.cube_to_param(cube)

    M_R_Fe = np.loadtxt(mnest.param['pkg_dir'] + 'forward_mod/Data/Fe_mass_radius_jup.dat')
    M_R_H2O = np.loadtxt(mnest.param['pkg_dir'] + 'forward_mod/Data/H2O_mass_radius_jup.dat')

    mjup_to_mearth = const.M_jup.value / const.M_earth.value
    rjup_to_rearth = const.R_jup.value / const.R_earth.value

    m_fe_earth = M_R_Fe[:, 0] * mjup_to_mearth
    r_fe_earth = M_R_Fe[:, 1] * rjup_to_rearth
    m_h2o_earth = M_R_H2O[:, 0] * mjup_to_mearth
    r_h2o_earth = M_R_H2O[:, 1] * rjup_to_rearth

    planet_mass_earth = mnest.param['Mp'] * mjup_to_mearth
    planet_radius_earth = mnest.param['Rp'] * rjup_to_rearth

    mp_sigma, rp_sigma = _mass_radius_sigma(mnest.param, sigma)
    mass_err_earth = None if (not mnest.param['fit_Mp'] or mp_sigma is None) else mp_sigma * mjup_to_mearth
    radius_err_earth = None if (not mnest.param['fit_Rp'] or rp_sigma is None) else rp_sigma * rjup_to_rearth

    mass_min = max(m_fe_earth.min(), m_h2o_earth.min())
    mass_max = min(m_fe_earth.max(), m_h2o_earth.max())
    mass_grid = np.logspace(np.log10(mass_min), np.log10(mass_max), 512)
    mass_grid = np.clip(mass_grid, mass_min, mass_max)

    r_fe_grid = interp1d(
        m_fe_earth,
        r_fe_earth,
        bounds_error=False,
        fill_value=(r_fe_earth[0], r_fe_earth[-1]),
    )(mass_grid)
    r_h2o_grid = interp1d(
        m_h2o_earth,
        r_h2o_earth,
        bounds_error=False,
        fill_value=(r_h2o_earth[0], r_h2o_earth[-1]),
    )(mass_grid)
    fill_mask = r_h2o_grid > r_fe_grid

    fig, ax = plt.subplots(figsize=(7.0, 5.5), dpi=150)

    # Build a smooth composition gradient from iron-rich (gray) to water-rich (blue).
    n_shades = 64
    color_fe = np.array([0.72, 0.74, 0.78, 0.85])
    color_h2o = np.array([0.57, 0.76, 0.95, 0.88])
    delta_r = r_h2o_grid - r_fe_grid
    for idx in range(n_shades):
        frac_lo = idx / n_shades
        frac_hi = (idx + 1) / n_shades
        y1 = r_fe_grid + (frac_lo * delta_r)
        y2 = r_fe_grid + (frac_hi * delta_r)
        shade = color_fe + ((idx + 0.5) / n_shades) * (color_h2o - color_fe)
        ax.fill_between(
            mass_grid,
            y1,
            y2,
            where=fill_mask,
            interpolate=True,
            color=shade,
            linewidth=0.0,
            zorder=1,
        )

    ax.plot(m_fe_earth, r_fe_earth, color='#111111', linewidth=1.6, zorder=3)
    ax.plot(m_h2o_earth, r_h2o_earth, color='#157eff', linewidth=1.6, zorder=3)
    ax.errorbar(
        planet_mass_earth,
        planet_radius_earth,
        xerr=mass_err_earth,
        yerr=radius_err_earth,
        fmt='o',
        color='#d62728',
        markerfacecolor='#d62728',
        markeredgecolor='#7f1d1d',
        ecolor='#d62728',
        elinewidth=1.4,
        capsize=3.0,
        markersize=3,
        label='Retrieved planet',
        zorder=4,
    )

    ax.set_xscale('log')
    ax.set_xlim(0.05, 120.0)
    ax.set_ylim(0.125, 2.25)
    ax.set_xlabel(r'M$_p$ [M$_\oplus$]')
    ax.set_ylabel(r'R$_p$ [R$_\oplus$]')
    ax.grid(False)

    ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.tick_params(axis='both', which='major', direction='in', length=6, width=1.0, top=True, right=True)
    ax.tick_params(axis='both', which='minor', direction='in', length=3, width=0.8, top=True, right=True)

    h2o_curve_x = 1.9
    fe_curve_x = 38.0
    h2o_curve_y = float(interp1d(mass_grid, r_h2o_grid, bounds_error=False, fill_value='extrapolate')(h2o_curve_x))
    fe_curve_y = float(interp1d(mass_grid, r_fe_grid, bounds_error=False, fill_value='extrapolate')(fe_curve_x))

    ax.annotate(
        '100% H$_2$O',
        xy=(h2o_curve_x, h2o_curve_y),
        xytext=(1.75, 1.95),
        color='#157eff',
        fontsize=12,
        rotation=63,
        ha='left',
        va='center',
        bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88),
    )
    ax.annotate(
        '100% Fe',
        xy=(fe_curve_x, fe_curve_y),
        xytext=(50.0, 1.98),
        color='#111111',
        fontsize=12,
        rotation=48,
        ha='left',
        va='center',
        bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88),
    )
    ax.legend(frameon=False, loc='lower right')

    fig.tight_layout()
    fig.savefig(mnest.param['out_dir'] + f'Nest_mass_radius_sol{solutions}.pdf')
    plt.close(fig)


def elpd_loo_stats(mnest, parameters, solutions=0, cube=None):
    """Joint PSIS-LOO statistics, with wavelength diagnostics grouped by maximum-likelihood phase."""
    print('\n#### EXECUTING CROSS VALIDATION LEAVE-ONE-OUT STATISTICS ####')
    _apply_plot_style()
    param = mnest.param
    numbered = param.get('obs_numb') is not None
    if numbered and cube is None and (param['fit_phi'] or param.get('offset_to_fit')):
        raise ValueError('ELPD plots require the maximum-likelihood parameters for fitted phases and offsets.')
    observations = mnest._observations() if numbered else [param['spectrum']]
    grid, order = _posterior_observation_grid(mnest, observations)
    phases = _phase_groups(mnest, cube)
    wl = grid[:, 0]
    raw_data = np.concatenate([obs['Fplanet'] for obs in observations])[order]
    error = np.concatenate([obs['error_p'] for obs in observations])[order]
    displayed_data = np.concatenate([
        obs['Fplanet'] + (mnest._observation_offset(cube, i) if numbered else 0.)
        for i, obs in enumerate(observations)
    ])[order]
    point_metadata = []
    for i, row in enumerate(grid):
        point = dict(spectrum=f'spectrum{int(row[1])}' if numbered else 'spectrum',
                     row=int(row[2]), wavelength_micron=float(row[0]),
                     data=float(raw_data[i]), error=float(error[i]))
        if grid.shape[1] == 5:
            point.update(wl_low_micron=float(row[3]), wl_high_micron=float(row[4]))
        point_metadata.append(point)

    loglike_samples = np.loadtxt(param['out_dir'] + f'loglike_per_datapoint_sol{solutions}.dat', ndmin=2)
    par_samples = np.loadtxt(param['out_dir'] + f'parameters_samples_sol{solutions}.dat', ndmin=2)
    n_samples, n_points = loglike_samples.shape
    if (n_samples < 2 or n_points != len(grid)
            or par_samples.shape != (n_samples, len(parameters))
            or len(parameters) != param['model_n_par']
            or not np.isfinite(loglike_samples).all() or not np.isfinite(par_samples).all()):
        raise ValueError('ELPD likelihoods, parameter samples, and observation grid must match and be finite.')
    if not np.isfinite(raw_data).all() or not np.isfinite(error).all() or np.any(error <= 0):
        raise ValueError('ELPD observations require finite data and positive finite uncertainties.')
    if n_samples < 10000:
        print(f'WARNING - Only {n_samples} pointwise likelihood draws; ELPD estimates may be unreliable.')
    idata = az.from_dict({
        'posterior': {name: par_samples[None, :, i] for i, name in enumerate(parameters)},
        'observed_data': {'data': raw_data},
        'log_likelihood': {'data': loglike_samples[None, :, :]},
    }, sample_dims=['chain', 'draw'])
    # Equal-weight nested-sampling draws; retain the existing reff=1 convention.
    # Saved likelihoods already include sampled offsets. Do not correct them again.
    loo_result = az.loo(idata, pointwise=True, reff=1.0)
    pareto_k = np.asarray(loo_result.pareto_k)
    pointwise = np.asarray(loo_result.elpd_i)
    bad_mask = ~np.isfinite(pareto_k) | (pareto_k > .7)
    print(f'{np.sum(bad_mask)} points have Pareto k > 0.7 or nonfinite k.')

    def save(fig, filename):
        fig.savefig(param['out_dir'] + f'{filename}_sol{solutions}.pdf')
        plt.close(fig)

    def wavelength_plot(values, filename, color_label=None, flagged=bad_mask):
        fig, axes = plt.subplots(len(phases), 1, squeeze=False, sharex=True, sharey=True,
                                 figsize=(8.2, 4.2 * len(phases)), dpi=150, layout='constrained')
        comparison = filename == 'elpd_loo_comparison'
        limit = max(float(np.max(np.abs(values))), 1e-12)
        norm = plt.Normalize(-limit, limit) if comparison else plt.Normalize(values.min(), values.max())
        for ax, (phi, indices) in zip(axes[:, 0], phases.items()):
            for obs in indices:
                mask = grid[:, 1] == obs
                marker = ('o', 's', '^', 'D', 'v', 'P', 'X')[obs % 7]
                label = (os.path.splitext(os.path.basename(param.get(f'spectrum{obs}', f'spectrum{obs}')))[0]
                         if numbered else 'Data')
                if color_label is None:
                    ax.scatter(wl[mask], values[mask], marker=marker, s=36, label=label,
                               c=np.where(flagged[mask], '#d62728', '#1f77b4'))
                else:
                    if f'spectrum{obs}' in param.get('offset_to_fit', []):
                        label += ' (offset corrected)'
                    ax.errorbar(wl[mask], displayed_data[mask], yerr=error[mask],
                                fmt='none', linewidth=.7, color='#444444', capsize=2., zorder=1)
                    sc = ax.scatter(wl[mask], displayed_data[mask], c=values[mask], norm=norm,
                                    cmap='coolwarm' if comparison else 'viridis', marker=marker,
                                    s=40, edgecolor='white', linewidth=.5, label=label, zorder=2)
                    marked = mask & flagged
                    ax.scatter(wl[marked], displayed_data[marked], marker=marker, s=88,
                               facecolors='none', edgecolors='#d62728', linewidths=1.2, zorder=3)
            if phi is not None:
                ax.set_title(rf'$\phi = {np.rad2deg(phi):g}^\circ$', loc='left')
            if color_label is None:
                ax.axhline(.5, color='#2ca02c', linestyle='--', linewidth=1.)
                ax.axhline(.7, color='#d62728', linestyle='--', linewidth=1., label='k = 0.7')
                ax.set_ylabel('Pareto $k$')
            else:
                ax.set_ylabel('Albedo' if param.get('albedo_calc') else
                              r'Contrast Ratio (F$_p$/F$_{\star}$)' if param.get('fp_over_fs', True)
                              else 'Planetary flux [W/m$^2$]')
            ax.legend(frameon=False, fontsize=9)
        axes[-1, 0].set_xlabel(r'Wavelength [$\mu$m]')
        if color_label is not None:
            fig.colorbar(sc, ax=axes[:, 0].tolist(), pad=.02).set_label(color_label)
            fig.suptitle('Red outlines: Pareto k > 0.7 or nonfinite', fontsize=10)
        save(fig, filename)

    wavelength_plot(pareto_k, 'pareto_k')
    wavelength_plot(pointwise, 'elpd_loo', r'Pointwise elpd$_{\mathrm{loo}}$')
    fig, ax = plt.subplots(figsize=(7.2, 5.), dpi=150, layout='constrained')
    for mask, color, label in ((~bad_mask, '#1f77b4', 'k ≤ 0.7'), (bad_mask, '#d62728', 'k > 0.7')):
        ax.scatter(pareto_k[mask], pointwise[mask], s=36, color=color,
                   edgecolor='white', linewidth=.5, label=label)
    ax.axvline(.7, color='#d62728', linestyle='--', linewidth=1.)
    ax.axvline(.5, color='#2ca02c', linestyle='--', linewidth=1.)
    ax.set_xlabel('Pareto $k$')
    ax.set_ylabel(r'Pointwise elpd$_{\mathrm{loo}}$')
    ax.legend(frameon=False)
    save(fig, 'pareto_k_vs_elpd_loo')

    elpd_stats = dict(pareto_k=pareto_k.tolist(), bad_point_indices=np.flatnonzero(bad_mask).tolist(),
                      total_elpd_loo=float(loo_result.elpd), elpd_loo_se=float(loo_result.se),
                      elpd_loo_pointwise=pointwise.tolist(), point_metadata=point_metadata)
    ref_path = param.get('elpd_reference')
    reference = None
    if ref_path is not None:
        try:
            with open(ref_path) as stream:
                reference = json.load(stream)
            if not isinstance(reference, dict) or reference.get('point_metadata') != point_metadata:
                raise ValueError('observation identities, bins, or raw data differ (or metadata is missing)')
            ref_pointwise = np.asarray(reference['elpd_loo_pointwise'], dtype=float)
            ref_k = np.asarray(reference['pareto_k'], dtype=float)
            if (ref_pointwise.shape != pointwise.shape or ref_k.shape != pareto_k.shape
                    or not np.isfinite(ref_pointwise).all()):
                raise ValueError('invalid pointwise ELPD or Pareto-k arrays')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Warning: skipping ELPD reference comparison: {exc}.')
            reference = None
    if reference is not None:
        delta = pointwise - ref_pointwise
        flagged = bad_mask | ~np.isfinite(ref_k) | (ref_k > .7)
        wavelength_plot(delta, 'elpd_loo_comparison', r'$\Delta$elpd: current − reference', flagged)
        # Compare the same complete dataset; flag unreliable points without dropping them.
        delta_se = float(np.sqrt(n_points * np.var(delta, ddof=0)))
        ratio = float(delta.sum() / delta_se) if delta_se > 0 else np.nan
        elpd_stats['comparison'] = dict(
            convention='current - reference', delta_elpd=float(delta.sum()), delta_elpd_se=delta_se,
            delta_elpd_over_se=ratio if np.isfinite(ratio) else None,
            delta_elpd_pointwise=delta.tolist(), bad_point_indices=np.flatnonzero(flagged).tolist())
        fig, ax = plt.subplots(figsize=(5., 4.2), dpi=150, layout='constrained')
        if np.isfinite(ratio):
            ax.bar(['Current − reference'], [ratio], color='#1f77b4' if ratio >= 0 else '#d62728')
        else:
            ax.text(.5, .5, 'Δelpd/SE undefined (zero SE)', transform=ax.transAxes, ha='center')
            ax.set_xticks([])
        ax.axhline(0., linestyle='--', color='#333333', linewidth=1.)
        ax.set_ylabel(r'$\Delta$elpd/SE')
        ax.set_title('Positive favours current; negative favours reference', fontsize=10)
        if np.any(flagged):
            ax.set_xlabel(f'PSIS reliability warning: {np.sum(flagged)} flagged points')
        save(fig, 'elpd_loo_SE_comparison')
    with open(param['out_dir'] + f'elpd_loo_statistics_sol{solutions}.json', 'w') as stream:
        json.dump(elpd_stats, stream, indent=2)


@_isolate_posterior_plot_style
def plot_posteriors(mnest, prefix, results, parameters, mds_orig):
    """Plot posterior traces and corner plots (single or multi-mode).

    - ``results`` provides ``get_data()`` (weight, -2 lnL, parameters) and
      ``get_stats()`` in the pymultinest Analyzer format, for any sampler.
    - Multimodal runs read the per-mode samples from MultiNest's `post_separate.dat`.
    - Produces the same filenames as before for compatibility:
      `Nest_trace.pdf`, `Nest_posteriors.pdf`, and per-solution files when multimodal.
    - Keeps behavior for gas parameter conversion to VMR when applicable.
    - Improves visuals slightly and avoids redundant I/O.
    """
    import os
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    from numpy import log
    from scipy.stats import gaussian_kde
    from scipy.ndimage import gaussian_filter as norm_kde
    from skbio.stats.composition import clr_inv
    from astropy import constants as const

    def _posteriors_gas_to_vmr(data):
        """Convert gas posteriors to VMR space and append mean molecular mass.

        The conversion is performed in memory so posterior plotting never
        modifies the raw MultiNest chain files.
        """
        a = np.atleast_2d(np.asarray(data, dtype=float))
        if a.shape[1] != len(parameters) + 2:
            raise ValueError('Posterior sample columns do not match the retrieval parameters.')

        b = np.ones((len(a[:, 0]), len(a[0, :]) + 2))

        if mnest.param['fit_p0'] and mnest.param['gas_par_space'] != 'partial_pressure':
            z = 6
        else:
            z = 5

        if not mnest.param['fit_wtr_cld'] or mnest.param['PT_profile_type'] == 'parametric':
            z -= 3
        if mnest.param['fit_amm_cld'] and mnest.param['PT_profile_type'] == 'isothermal':
            z += 3
        if mnest.param['gas_par_space'] == 'partial_pressure':
            b[:, :2] = a[:, :2]
            b[:, 3:z + 1] = a[:, 2:z]
        else:
            b[:, :z] = a[:, :z]

        volume_mixing_ratio = {}
        if mnest.param['gas_par_space'] in ('centered_log_ratio', 'clr'):
            c_l_r = np.array(a[:, z:z + len(mnest.param['fit_molecules'])])
            c_l_r = np.concatenate((c_l_r, np.array([-np.sum(c_l_r, axis=1)]).T), axis=1)
            v_m_r = clr_inv(c_l_r)
            for i, mol in enumerate(mnest.param['fit_molecules']):
                volume_mixing_ratio[mol] = v_m_r[:, i]
            volume_mixing_ratio[mnest.param['gas_fill']] = v_m_r[:, -1]
        elif mnest.param['gas_par_space'] in ('volume_mixing_ratio', 'vmr'):
            volume_mixing_ratio[mnest.param['gas_fill']] = np.ones(len(a[:, 0]))
            for i, mol in enumerate(mnest.param['fit_molecules']):
                vmr_i = 10.0 ** np.array(a[:, z + i])
                volume_mixing_ratio[mol] = vmr_i
                volume_mixing_ratio[mnest.param['gas_fill']] -= vmr_i
        elif mnest.param['gas_par_space'] == 'partial_pressure':
            b[:, 2] = np.sum(10.0 ** np.array(a[:, z:z + len(mnest.param['fit_molecules'])]), axis=1)  # PDF of P0 (surface pressure)
            for i, mol in enumerate(mnest.param['fit_molecules']):
                volume_mixing_ratio[mol] = (10.0 ** np.array(a[:, z + i])) / b[:, 2]
            b[:, 2] = np.log10(b[:, 2])

        mmm = np.zeros(len(a[:, 0]))
        for mol in volume_mixing_ratio.keys():
            mmm += volume_mixing_ratio[mol] * mnest.param['mm'][mol]

        n_fit_molecules = len(mnest.param['fit_molecules'])

        if mnest.param['gas_par_space'] != 'partial_pressure':
            for i, mol in enumerate(mnest.param['fit_molecules']):
                b[:, z + i] = np.log10(volume_mixing_ratio[mol])
            if mnest.param['gas_fill'] is not None:
                b[:, z + n_fit_molecules] = np.log10(volume_mixing_ratio[mnest.param['gas_fill']])
            tail_src_start = z + n_fit_molecules
            tail_dest_start = z + n_fit_molecules + 1
        else:
            for i, mol in enumerate(mnest.param['fit_molecules']):
                b[:, (z + 1) + i] = np.log10(volume_mixing_ratio[mol])
            tail_src_start = z + n_fit_molecules
            tail_dest_start = z + n_fit_molecules + 1

        b[:, tail_dest_start:-1] = a[:, tail_src_start:] + 0.0

        tail_idx = tail_dest_start
        g_col = None
        mp_col = None
        rp_col = None

        if mnest.param['fit_ag']:
            if mnest.param['surface_albedo_parameters'] == int(1):
                tail_idx += 1
            elif mnest.param['surface_albedo_parameters'] == int(3):
                tail_idx += 3
            elif mnest.param['surface_albedo_parameters'] == int(5):
                tail_idx += 5

        if mnest.param['fit_T']:
            if mnest.param['PT_profile_type'] == 'isothermal':
                tail_idx += 1
            elif mnest.param['PT_profile_type'] == 'parametric':
                tail_idx += 5

        if mnest.param['fit_cld_frac']:
            tail_idx += 1

        if mnest.param['fit_g']:
            g_col = tail_idx
            tail_idx += 1
        if mnest.param['fit_Mp']:
            mp_col = tail_idx
            tail_idx += 1
        if mnest.param['fit_Rp']:
            rp_col = tail_idx

        if mnest.param['rocky'] and mp_col is not None:
            b[:, mp_col] *= (const.M_jup.value / const.M_earth.value)
        if mnest.param['rocky'] and rp_col is not None:
            b[:, rp_col] *= (const.R_jup.value / const.R_earth.value)
        if g_col is not None:
            b[:, g_col] = 10. ** (b[:, g_col] - 2.0)

        b[:, -1] = np.array(mmm) + 0.0
        if single_gas:
            b = np.delete(b, z + (mnest.param['gas_par_space'] == 'partial_pressure'), axis=1)
        if b.shape[1] - 2 != len(labels):
            raise ValueError('Posterior sample columns do not match the plot labels.')
        for i, (_, exponent, _) in enumerate(offset_units):
            col = b.shape[1] - 1 - len(offset_units) + i
            b[:, col] = 10.0 ** (b[:, col] + exponent)
        return b

    def _weighted_quantiles(x, qs, w=None):
        x = np.asarray(x)
        qs = np.atleast_1d(qs)
        if w is None:
            return np.percentile(x, list(100.0 * qs))
        w = np.asarray(w)
        sorter = np.argsort(x)
        x, w = x[sorter], w[sorter]
        cw = np.cumsum(w)
        cw /= cw[-1]
        return np.interp(qs, cw, x)

    def _bounds(samples, weights):
        span = 0.999999426697
        lo, hi = [], []
        for i in range(samples.shape[1]):
            # Drop non-finite sample/weight pairs to avoid propagating NaNs into the bounds
            finite = np.isfinite(samples[:, i]) & np.isfinite(weights)
            if not np.any(finite):
                lo.append(0.0)
                hi.append(0.0)
                continue
            col = samples[finite, i]
            w = weights[finite]
            q = [0.5 - 0.5 * span, 0.5 + 0.5 * span]
            if np.sum(w) <= 0:
                v = _weighted_quantiles(col, q, w=None)
            else:
                v = _weighted_quantiles(col, q, w=w)
            lo.append(v[0])
            hi.append(v[1])
        return list(zip(lo, hi))

    def _traceplot(samples, weights, labels, out_path):
        npar = samples.shape[1]
        fig, axes = plt.subplots(npar, 1, figsize=(8, max(2, 1.0 * npar)), dpi=120, sharex=True)
        if npar == 1:
            axes = [axes]
        x = np.arange(samples.shape[0])
        c = (weights - weights.min()) / (weights.max() - weights.min() + 1e-12)
        for i, ax in enumerate(axes):
            ax.scatter(x, samples[:, i], c=c, s=4, cmap='plasma', alpha=0.75)
            ax.set_ylabel(labels[i])
        axes[-1].set_xlabel('Sample index')
        fig.tight_layout()
        plt.savefig(out_path, bbox_inches='tight')
        plt.close(fig)

    def _corner_parameters():
            par = []
            if mnest.param['fit_p0'] and mnest.param['gas_par_space'] != 'partial_pressure':
                par.append("Log(P$_0$ [Pa])")
            elif not mnest.param['fit_p0'] and mnest.param['gas_par_space'] == 'partial_pressure':
                par.append("Log(P$_0$ [Pa]) (derived)")
            if mnest.param['fit_wtr_cld'] and mnest.param['PT_profile_type'] == 'isothermal':
                par.append("Log(P$_{top, H_2O}$ [Pa])")
                par.append("Log(D$_{H_2O}$ [Pa])")
                par.append("Log(CR$_{H_2O}$)")
            if mnest.param['fit_amm_cld'] and mnest.param['PT_profile_type'] == 'isothermal':
                par.append("Log(P$_{top, NH_3}$ [Pa])")
                par.append("Log(D$_{NH_3}$ [Pa])")
                par.append("Log(CR$_{NH_3}$)")
            for mol in ([] if single_gas else mnest.param['fit_molecules']):
                par.append(mnest.param['formatted_labels'][mol])
            if mnest.param['gas_fill'] is not None and not single_gas:
                if mnest.param['rocky']:
                    par.append(mnest.param['formatted_labels'][mnest.param['gas_fill']] + " (derived)")
                else:
                    par.append("Log(H$_2$ + He) (derived)")
            if mnest.param['fit_ag']:
                if mnest.param['surface_albedo_parameters'] == int(1):
                    par.append("$a_{surf}$")
                elif mnest.param['surface_albedo_parameters'] == int(3):
                    par.append("$a_{surf, 1}$")
                    par.append("$a_{surf, 2}$")
                    par.append(r"$\lambda_{surf, 1}$ [$\mu$m]")
                elif mnest.param['surface_albedo_parameters'] == int(5):
                    par.append("$a_{surf, 1}$")
                    par.append("$a_{surf, 2}$")
                    par.append("$a_{surf, 3}$")
                    par.append(r"$\lambda_{surf, 1}$ [$\mu$m]")
                    par.append(r"$\lambda_{surf, 2}$ [$\mu$m]")
            if mnest.param['fit_T']:
                if mnest.param['PT_profile_type'] == 'isothermal':
                    par.append("T$_p$")
                elif mnest.param['PT_profile_type'] == 'parametric':
                    par.extend([r"$T_{\rm surface}$ [K]", r"$T_{\rm join}$ [K]",
                                r"$\log_{10}\tau_{\rm join}$", r"$\log_{10}\gamma$", r"$\eta$"])
            if mnest.param['fit_cld_frac']:
                par.append("Cloud fraction")
            if mnest.param['fit_g']:
                par.append("Log(g [m/s$^2$])")
            if mnest.param['fit_Mp']:
                if mnest.param['rocky']:
                    par.append(r"M$_p$ [M$_\oplus$]")
                else:
                    par.append("M$_p$ [M$_J$]")
            if mnest.param['fit_Rp']:
                if mnest.param['rocky']:
                    par.append(r"R$_p$ [R$_\oplus$]")
                else:
                    par.append("R$_p$ [R$_{Jup}$]")
            if mnest.param['fit_p_size'] and mnest.param['p_size_type'] == 'constant':
                par.append(r"Log(P$_{size}$ [$\mu$m])")
            elif mnest.param['fit_p_size'] and mnest.param['p_size_type'] == 'factor':
                par.append("Log(P$_{size, fctr})$")
            if mnest.param['fit_phi']:
                if mnest.param.get('obs_numb') is None:
                    par.append(r"$\phi$ [deg]")
                else:
                    par.extend(rf"$\phi_{{{obs}}}$ [deg]" for obs in range(mnest.param['obs_numb']))
            par.extend(f'Offset {spec} [{unit}]' for spec, _, unit in offset_units)
            par.append(r"$\mu$ (derived)")
            with open(prefix + '_PostProcess.json', 'w') as postprocess_file:
                json.dump(par, postprocess_file)
            return par

    def _quantile(x, q, weights=None):
            """
            Compute (weighted) quantiles from an input set of samples.
            Parameters
            ----------
            x : `~numpy.ndarray` with shape (nsamps,)
                Input samples.
            q : `~numpy.ndarray` with shape (nquantiles,)
               The list of quantiles to compute from `[0., 1.]`.
            weights : `~numpy.ndarray` with shape (nsamps,), optional
                The associated weight from each sample.
            Returns
            -------
            quantiles : `~numpy.ndarray` with shape (nquantiles,)
                The weighted sample quantiles computed at `q`.
            """

            # Initial check.
            x = np.atleast_1d(x)
            q = np.atleast_1d(q)

            # Quantile check.
            if np.any(q < 0.0) or np.any(q > 1.0):
                raise ValueError("Quantiles must be between 0. and 1.")

            if weights is None:
                # If no weights provided, this simply calls `np.percentile`.
                return np.percentile(x, list(100.0 * q))
            else:
                # If weights are provided, compute the weighted quantiles.
                weights = np.atleast_1d(weights)
                if len(x) != len(weights):
                    raise ValueError("Dimension mismatch: len(weights) != len(x).")
                idx = np.argsort(x)  # sort samples
                sw = weights[idx]  # sort weights
                cdf = np.cumsum(sw)[:-1]  # compute CDF
                cdf /= cdf[-1]  # normalize CDF
                cdf = np.append(0, cdf)  # ensure proper span
                quantiles = np.interp(q, cdf, x[idx]).tolist()
                return quantiles
    
    def _store_nest_solutions():
            NEST_out = {'solutions': {}}
            NEST_stats = results.get_stats()
            NEST_out['NEST_stats'] = NEST_stats
            NEST_out['global_logE'] = (NEST_out['NEST_stats']['global evidence'], NEST_out['NEST_stats']['global evidence error'])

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
                mydict = {'type': 'nest',
                          'local_logE': (NEST_out['NEST_stats']['modes'][nmode]['local log-evidence'], NEST_out['NEST_stats']['modes'][nmode]['local log-evidence error']),
                          'weights': np.asarray(modes_weights[nmode]),
                          'loglike': np.asarray(modes_loglike[nmode]),
                          'tracedata': modes_array[nmode],
                          'fit_params': {}}

                for idx, param_name in enumerate(parameters):
                    trace = modes_array[nmode][:, idx]
                    q_16, q_50, q_84 = _quantile(trace, [0.16, 0.5, 0.84], weights=np.asarray(modes_weights[nmode]))
                    mydict['fit_params'][param_name] = {
                        'value': q_50,
                        'sigma_m': q_50 - q_16,
                        'sigma_p': q_84 - q_50,
                        'max_likelihood': NEST_stats['modes'][nmode]['maximum'][idx],
                        'mean': NEST_stats['modes'][nmode]['mean'][idx],
                        'nest_sigma': NEST_stats['modes'][nmode]['sigma'][idx],
                        'trace': trace,
                    }

                NEST_out['solutions']['solution{}'.format(nmode)] = mydict

            return NEST_out

    def _annotate_1d_stats(ax, data, weights, fmt='{:g} [−{:g}, +{:g}]'):
        q16, q50, q84 = _weighted_quantiles(data, [0.16, 0.5, 0.84], w=weights)
        lo = q50 - q16
        hi = q84 - q50
        txt = fmt.format(np.round(q50, 4), np.round(lo, 4), np.round(hi, 4))
        ax.text(0.5, 1.02, txt, transform=ax.transAxes, ha='center', va='bottom', fontsize=8)

    def _corner(samples, weights, labels, bounds, truths=None, color='#404784', fig=None, multimodal=False):
        # 2D contours use sigma-credible regions at 0.5, 1.0, 2.0, 3.0σ
        # Patch _corner to add stats text and keep speed

        # ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
        if color == '#1f77b4':
            colormap = 'Blues'
        elif color == '#ff7f0e':
            colormap = 'Oranges'
        elif color == '#2ca02c':
            colormap = 'Greens'
        elif color == '#d62728':
            colormap = 'Reds'
        elif color == '#9467bd':
            colormap = 'Purples'
        elif color == '#8c564b':
            colormap = 'YlOrBr'
        elif color == '#e377c2':
            colormap = 'RdPu'
        elif color == '#7f7f7f':
            colormap = 'Greys'
        else:
            colormap = 'Blues'

        npar = samples.shape[1]
        if fig is None:
            fig, axes = plt.subplots(npar, npar, figsize=(2.2 * npar, 2.2 * npar), dpi=130)
        else:
            axes = fig.axes
            axes = np.asarray(axes).reshape(npar, npar)

        for j in range(npar):
            for i in range(npar):
                ax = axes[j, i]
                if j < i:
                    ax.axis('off')
                    continue
                if j == i:
                    lo, hi = bounds[i]
                    mask = (samples[:, i] >= lo) & (samples[:, i] <= hi)
                    grid = np.linspace(lo, hi, 300)
                    try:
                        # Slightly reduce Scott's factor to sharpen the 1D PDF
                        bw = (lambda s: s.scotts_factor() * 0.25)
                        kde = gaussian_kde(samples[mask, i], weights=weights[mask], bw_method=bw)
                        dens = kde(grid)
                        ax.plot(grid, dens, color=color, lw=1.6)
                        qvals = _weighted_quantiles(samples[:, i], [0.16, 0.5, 0.84], w=weights)
                        for q in qvals:
                            ax.axvline(q, color=color, alpha=0.5, ls='--', lw=1.0)
                        ax.set_yticks([])
                    except Exception:
                        ax.hist(samples[:, i], bins=40, weights=weights, color=color, alpha=0.6)
                        ax.set_yticks([])
                    ax.set_xlim(lo, hi)
                    ax.set_xlabel(labels[i])
                    if not multimodal:
                        _annotate_1d_stats(ax, samples[:, i], weights)
                    if truths is not None and truths[i] is not None:
                        try:
                            for t in truths[i]:
                                ax.axvline(t, color='red', lw=1.2)
                        except Exception:
                            ax.axvline(truths[i], color='red', lw=1.2)
                else:
                    xlo, xhi = bounds[i]
                    ylo, yhi = bounds[j]
                    xi = samples[:, i]
                    yi = samples[:, j]
                    m = (xi >= xlo) & (xi <= xhi) & (yi >= ylo) & (yi <= yhi)
                    xi, yi, wi = xi[m], yi[m], weights[m]
                    if len(xi) > 10:
                        xx = np.linspace(xlo, xhi, 120)
                        yy = np.linspace(ylo, yhi, 120)
                        xv, yv = np.meshgrid(xx, yy)
                        try:
                            kde = gaussian_kde(np.vstack([xi, yi]), weights=wi)
                            dens = kde(np.vstack([xv.ravel(), yv.ravel()])).reshape(xv.shape)
                            dens = norm_kde(dens, sigma=1.0)
                            # Compute HPD thresholds corresponding to sigma levels
                            # For a 2D Gaussian, mass within r=sigma is 1 - exp(-sigma^2/2)
                            sigmas = np.array([0.5, 1.0, 2.0, 3.0])
                            probs = 1.0 - np.exp(-0.5 * sigmas * sigmas)
                            flat = dens.ravel()
                            order = np.argsort(flat)[::-1]
                            cdf = np.cumsum(flat[order])
                            cdf /= (cdf[-1] + 1e-300)
                            thr = np.interp(probs, cdf, flat[order])
                            # Draw a light filled background for readability
                            if not multimodal:
                                ax.contourf(xx, yy, dens, levels=12, cmap=colormap, alpha=0.75)
                            # Overlay sigma-level contour lines (HPD)
                            ax.contour(xx, yy, dens, levels=np.sort(thr), colors=[color], linewidths=1.0)
                        except Exception:
                            ax.hist2d(xi, yi, bins=40, weights=wi, cmap=colormap)
                    else:
                        ax.scatter(xi, yi, s=2, color=color, alpha=0.6)
                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(ylo, yhi)
                    if j == npar - 1:
                        ax.set_xlabel(labels[i])
                    if i == 0:
                        ax.set_ylabel(labels[j])
                    if truths is not None:
                        if truths[i] is not None:
                            try:
                                for t in truths[i]:
                                    ax.axvline(t, color='red', lw=0.8)
                            except Exception:
                                ax.axvline(truths[i], color='red', lw=0.8)
                        if truths[j] is not None:
                            try:
                                for t in truths[j]:
                                    ax.axhline(t, color='red', lw=0.8)
                            except Exception:
                                ax.axhline(truths[j], color='red', lw=0.8)
        fig.tight_layout()
        return fig
    
    def _plot_1d_posteriors(sample_sets, weight_sets, labels, bounds, outfile, colors, truths=None, legend_labels=None, max_idx=0):
        """Create grid of 1D posterior PDFs (matching the corner diagonal panels)."""
        from matplotlib.lines import Line2D
        sample_sets = sample_sets if isinstance(sample_sets, (list, tuple)) else [sample_sets]
        weight_sets = weight_sets if isinstance(weight_sets, (list, tuple)) else [weight_sets]
        sample_sets = [np.asarray(s) for s in sample_sets]
        weight_sets = [np.asarray(w) for w in weight_sets]
        npar = sample_sets[0].shape[1]

        def _grid_shape(npars):
            if npars <= 0:
                return 1, 1
            cols = int(np.ceil(np.sqrt(2 * npars)))
            cols = max(cols, 2)
            rows = int(np.ceil(npars / cols))
            while rows * 2 > cols:
                cols = rows * 2
                rows = int(np.ceil(npars / cols))
            return rows, cols

        rows, cols = _grid_shape(npar)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.2), dpi=130)
        axes = np.atleast_1d(axes).reshape(rows, cols)
        flat_axes = axes.ravel()

        for idx, ax in enumerate(flat_axes):
            if idx >= npar:
                ax.axis('off')
                continue
            lo, hi = bounds[idx]
            grid = np.linspace(lo, hi, 320)
            ymax = 0.0
            for j, (samples, weights) in enumerate(zip(sample_sets, weight_sets)):
                color = colors[j % len(colors)]
                vec = samples[:, idx]
                msk = (vec >= lo) & (vec <= hi)
                try:
                    if msk.sum() > 4:
                        kde = gaussian_kde(vec[msk], weights=weights[msk],
                                           bw_method=lambda s: s.scotts_factor() * 0.25)
                        dens = kde(grid)
                        ax.plot(grid, dens, color=color, lw=1.6, alpha=0.9)
                        ymax = max(ymax, float(dens.max()) if dens.size else ymax)
                    else:
                        raise RuntimeError("Too few points for KDE")
                except Exception:
                    hist, edges = np.histogram(vec, bins=40, weights=weights, range=(lo, hi))
                    centers = 0.5 * (edges[1:] + edges[:-1])
                    ax.plot(centers, hist, color=color, lw=1.2, alpha=0.9, drawstyle='steps-mid')
                    ymax = max(ymax, float(hist.max()) if hist.size else ymax)
            if truths is not None and truths[idx] is not None:
                try:
                    iterator = truths[idx]
                    for t in iterator:
                        ax.axvline(t, color='red', lw=1.0, alpha=0.8)
                except Exception:
                    ax.axvline(truths[idx], color='red', lw=1.0, alpha=0.8)
            ax.set_xlim(lo, hi)
            ax.set_xlabel(labels[idx])
            ax.set_yticks([])
            if ymax > 0.0:
                ax.set_ylim(0.0, ymax * 1.05)
            _annotate_1d_stats(ax, sample_sets[max_idx][:, idx], weight_sets[max_idx])

        if legend_labels and len(sample_sets) > 1:
            right = max(0.5, 1 - (0.85 / fig.get_figwidth()))
            fig.tight_layout(rect=[0, 0, right, 1])
            handles = [Line2D([0], [0], color=colors[i % len(colors)], lw=1.6, label=legend_labels[i])
                       for i in range(len(sample_sets))]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, fontsize=8, frameon=True)

        fig.tight_layout()
        fig.savefig(outfile, bbox_inches='tight')
        plt.close(fig)

    def _corner_selected(labels):
        """Return sorted label indices requested for the corner plot, or None."""
        sel_cfg = mnest.param.get('corner_selected_params')
        if not sel_cfg:
            return None

        from collections import defaultdict
        import re

        if isinstance(sel_cfg, str):
            raw_terms = [chunk.strip() for chunk in re.split(r'[;,]', sel_cfg) if chunk.strip()]
        else:
            raw_terms = [str(chunk).strip() for chunk in sel_cfg if str(chunk).strip()]
        if not raw_terms:
            return None

        label_lookup = defaultdict(list)
        for idx, label in enumerate(labels):
            label_lookup[label].append(idx)

        selected = []
        used = set()
        missing = []

        for raw in raw_terms:
            candidates = label_lookup.get(raw, [])
            if not candidates:
                missing.append(raw)
                continue

            chosen = None
            for idx in candidates:
                if idx not in used:
                    chosen = idx
                    break
            if chosen is None and candidates:
                chosen = candidates[0]
            if chosen is not None:
                used.add(chosen)
                selected.append(chosen)

        if missing:
            print(f"corner_selected_params - could not match: {', '.join(missing)}")

        if not selected:
            return None
        return sorted(set(selected))

    print('\nGenerating the Posterior Distribution Functions (PDFs) plot')

    raw_data = np.atleast_2d(results.get_data())
    if raw_data.shape[1] != len(parameters) + 2:
        raise ValueError('Posterior sample columns do not match the retrieval parameters.')
    single_gas = len(mnest.param['fit_molecules']) + (mnest.param['gas_fill'] is not None) == 1
    # Choose one display unit per offset from the full weighted posterior,
    # keeping the same units in every mode and leaving raw chains untouched.
    offsets = mnest.param.get('offset_to_fit', [])
    offset_units = []
    for i, spec in enumerate(offsets):
        median = _weighted_quantiles(10.0 ** raw_data[:, raw_data.shape[1] - len(offsets) + i],
                                     [0.5], w=raw_data[:, 0])[0]
        exponent, unit = min(((6, 'ppm'), (9, 'ppb'), (12, 'ppt')),
                             key=lambda item: abs(np.log10(median) + item[0]))
        offset_units.append((spec, exponent, unit))
    labels = _corner_parameters()

    def _posterior_truths():
        if mnest.param.get('truths') is None:
            return None
        try:
            truths = np.atleast_1d(np.loadtxt(mnest.param['truths'])).tolist()
        except Exception:
            return None
        truths += [None] * (len(labels) - len(truths))
        for i, (_, exponent, _) in enumerate(offset_units):
            col = len(labels) - 1 - len(offset_units) + i
            if truths[col] is not None:
                truths[col] = 10.0 ** (truths[col] + exponent)
        return truths

    # Single-mode
    if mds_orig < 2:
        data = _posteriors_gas_to_vmr(raw_data)
        np.savetxt(prefix + '_PostProcess.txt', data)
        s = results.get_stats()
        order = data[:, 1].argsort()[::-1]
        samples = data[order, 2:]
        weights = data[order, 0]
        loglike = data[order, 1]
        Z = s.get('global evidence', s.get('global_logE', [0]))
        if isinstance(Z, (list, tuple, np.ndarray)):
            Z = Z[0]
        logvol = log(weights) + 0.5 * loglike + Z
        logvol = logvol - logvol.max()

        print("Solution global log-evidence: " + str(Z))

        # Trace
        _traceplot(samples, weights, labels, prefix + 'Nest_trace.png')
        
        bounds = _bounds(samples, weights)
        truths = _posterior_truths()
        selected_idx = _corner_selected(labels)
        corner_labels_all = [labels[i] for i in selected_idx] if selected_idx else labels
        corner_labels = [labels[i] for i in selected_idx] if selected_idx else labels
        if selected_idx:
            corner_samples = samples[:, selected_idx]
            corner_bounds = [bounds[i] for i in selected_idx]
            corner_truths = [truths[i] for i in selected_idx] if truths is not None else None
        else:
            corner_samples = samples
            corner_bounds = bounds
            corner_truths = truths
        fig = _corner(corner_samples, weights, corner_labels, corner_bounds, truths=corner_truths, color='#404784')
        
        if mnest.param.get('corner_selected_params') is None:
            plt.savefig(prefix + 'Nest_posteriors.pdf', bbox_inches='tight')
        else:
            plt.savefig(prefix + 'Nest_selected_posteriors.pdf', bbox_inches='tight')
        plt.close(fig)

        if mnest.param.get('corner_selected_params') is None:
            _plot_1d_posteriors(corner_samples, weights, corner_labels, corner_bounds,
                                prefix + 'Nest_1D_posteriors.pdf', colors=['#404784'],
                                truths=corner_truths)
        else:
            _plot_1d_posteriors(corner_samples, weights, corner_labels, corner_bounds,
                                prefix + 'Nest_selected_1D_posteriors.pdf', colors=['#404784'],
                                truths=corner_truths)

    # Multi-modal
    else:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

        # Load stats.json (as in original) to obtain local evidences
        nest_out = _store_nest_solutions()

        # Pick maximum-evidence mode first
        max_ev, max_idx = -1e99, 0
        for modes in range(0, mds_orig):
            loc = nest_out['solutions']['solution' + str(modes)]['local_logE'][0]
            if loc > max_ev:
                max_ev, max_idx = loc, modes

        result = {}
        to_add = 0
        to_plot = []

        # Convert each solution directly from the raw post_separate data.
        def _read_solution(midx):
            solution = nest_out['solutions']['solution' + str(midx)]
            raw_data = np.column_stack(
                [
                    solution['weights'],
                    solution['loglike'],
                    solution['tracedata'],
                ]
            )
            data = _posteriors_gas_to_vmr(raw_data)
            np.savetxt(
                prefix + 'solution' + str(midx) + '_PostProcess.txt',
                data,
            )
            order = data[:, 1].argsort()[::-1]
            samples = data[order, 2:]
            weights = data[order, 0]
            loglike = data[order, 1]
            Z = nest_out.get('global_logE', [0])[0]
            logvol = log(weights) + 0.5 * loglike + Z
            logvol = logvol - logvol.max()
            return samples, weights, logvol

        # Always include the maximum-evidence solution
        s0, w0, lv0 = _read_solution(max_idx)
        result[str(to_add)] = dict(samples=s0, weights=w0, logvol=lv0)
        to_plot.append(max_idx)
        to_add += 1

        # Add other significant modes
        filter_modes = mnest.param.get('filter_multi_solutions', False)
        for modes in range(0, mds_orig):
            if modes == max_idx:
                continue
            local = nest_out['solutions']['solution' + str(modes)]['local_logE'][0]
            if (
                not filter_modes
                or (max_ev - local)
                < MULTI_SOLUTION_DELTA_LOG_EVIDENCE_THRESHOLD
            ):
                s1, w1, lv1 = _read_solution(modes)
                result[str(to_add)] = dict(samples=s1, weights=w1, logvol=lv1)
                to_plot.append(modes)
                to_add += 1

        selected_idx = _corner_selected(labels)
        corner_labels_all = [labels[i] for i in selected_idx] if selected_idx else labels

        # Individual traces and corner plots
        for k, midx in enumerate(to_plot):
            _traceplot(result[str(k)]['samples'], result[str(k)]['weights'], labels,
                       prefix + ('Nest_trace_sol' + str(midx) + '.png' if len(to_plot) > 1 else 'Nest_trace.png'))

            bnd = _bounds(result[str(k)]['samples'], result[str(k)]['weights'])
            truths = _posterior_truths()
            corner_labels = corner_labels_all
            if selected_idx:
                corner_samples = result[str(k)]['samples'][:, selected_idx]
                corner_bounds = [bnd[i] for i in selected_idx]
                corner_truths = [truths[i] for i in selected_idx] if truths is not None else None
            else:
                corner_samples = result[str(k)]['samples']
                corner_bounds = bnd
                corner_truths = truths
            fig = _corner(corner_samples, result[str(k)]['weights'], corner_labels, corner_bounds,
                          truths=corner_truths, color=colors[k])
            if mnest.param.get('corner_selected_params') is None:
                outp = prefix + ('Nest_posteriors_sol' + str(midx) + '.pdf' if len(to_plot) > 1 else 'Nest_posteriors.pdf')
            else:
                outp = prefix + ('Nest_selected_posteriors_sol' + str(midx) + '.pdf' if len(to_plot) > 1 else 'Nest_selected_posteriors.pdf')
            plt.savefig(outp, bbox_inches='tight')
            plt.close(fig)

        # Combined overlay corner plot
        # Determine union bounds across kept modes
        mins, maxs = None, None
        for k in range(to_add):
            b = _bounds(result[str(k)]['samples'], result[str(k)]['weights'])
            lo = np.array([bb[0] for bb in b])
            hi = np.array([bb[1] for bb in b])
            mins = lo if mins is None else np.minimum(mins, lo)
            maxs = hi if maxs is None else np.maximum(maxs, hi)
        union_bounds = list(zip(mins.tolist(), maxs.tolist()))

        fig = None
        truths = _posterior_truths()
        overlay_labels = corner_labels_all
        if selected_idx:
            overlay_bounds = [union_bounds[i] for i in selected_idx]
            overlay_truths = [truths[i] for i in selected_idx] if truths is not None else None
        else:
            overlay_bounds = union_bounds
            overlay_truths = truths
        for k in range(to_add):
            overlay_samples = result[str(k)]['samples'][:, selected_idx] if selected_idx else result[str(k)]['samples']
            fig = _corner(overlay_samples, result[str(k)]['weights'], overlay_labels,
                          overlay_bounds, truths=overlay_truths, color=colors[k], fig=fig, multimodal=True)

        if mnest.param.get('corner_selected_params') is None:
            plt.savefig(prefix + 'Nest_posteriors.pdf', bbox_inches='tight')
        else:
            plt.savefig(prefix + 'Nest_selected_posteriors.pdf', bbox_inches='tight')
        plt.close()

        sample_sets = [result[str(k)]['samples'] for k in range(to_add)]
        weight_sets = [result[str(k)]['weights'] for k in range(to_add)]
        legend_labels = [f'Solution {to_plot[k] + 1}' for k in range(to_add)] if to_add > 1 else None
        sel_colors = [colors[k % len(colors)] for k in range(to_add)]
        plot_labels = corner_labels_all
        if selected_idx:
            plot_bounds = [union_bounds[i] for i in selected_idx]
            plot_truths = [truths[i] for i in selected_idx] if truths is not None else None
            sample_sets = [s[:, selected_idx] for s in sample_sets]
        else:
            plot_bounds = union_bounds
            plot_truths = truths
        
        if mnest.param.get('corner_selected_params') is None:
            _plot_1d_posteriors(sample_sets, weight_sets, plot_labels, plot_bounds,
                                prefix + 'Nest_1D_posteriors.pdf', colors=sel_colors,
                                truths=plot_truths, legend_labels=legend_labels, max_idx=max_idx)
        else:
            _plot_1d_posteriors(sample_sets, weight_sets, plot_labels, plot_bounds,
                                prefix + 'Nest_selected_1D_posteriors.pdf', colors=sel_colors,
                                truths=plot_truths, legend_labels=legend_labels, max_idx=max_idx)

@_isolate_posterior_plot_style
def plot_multi_posteriors(retrieval_dirs, out_dir, parameters=None, solution_idx=None):
    """Overlay posterior distributions from multiple retrieval folders.

    Parameters
    ----------
    retrieval_dirs : list[str] | tuple[str]
        Folders containing `*_PostProcess.json` and corresponding
        `*_PostProcess.txt` or `*_solution{i}_PostProcess.txt`.
    out_dir : str
        Output folder for `multi_posteriors.pdf` and `multi_posteriors_1D.pdf`.
    parameters : list[str] | None, optional
        Parameter names to plot. If `None`, uses the union of parameters found
        across all retrievals.
    solution_idx : list[int | None] | tuple[int | None] | None, optional
        Per-retrieval solution selector, same length as `retrieval_dirs`.
        `None` selects `*_PostProcess.txt`; an integer `i` selects
        `*_solution{i}_PostProcess.txt`.
    """
    import glob

    if isinstance(retrieval_dirs, str):
        retrieval_dirs = [retrieval_dirs]
    retrieval_dirs = list(retrieval_dirs or [])
    if len(retrieval_dirs) < 1:
        raise ValueError("retrieval_dirs must contain at least one folder.")
    if solution_idx is None:
        solution_idx = [None] * len(retrieval_dirs)
    elif isinstance(solution_idx, (list, tuple)):
        solution_idx = list(solution_idx)
        if len(solution_idx) != len(retrieval_dirs):
            raise ValueError("solution_idx must have the same length as retrieval_dirs.")
    else:
        raise ValueError("solution_idx must be None or a list/tuple matching retrieval_dirs.")

    os.makedirs(out_dir, exist_ok=True)

    def _weighted_quantiles(x, qs, w):
        x = np.asarray(x, dtype=float)
        qs = np.atleast_1d(qs).astype(float)
        w = np.asarray(w, dtype=float)
        idx = np.argsort(x)
        x = x[idx]
        w = w[idx]
        cw = np.cumsum(w)
        if cw[-1] <= 0.0:
            return np.percentile(x, list(100.0 * qs))
        cw /= cw[-1]
        return np.interp(qs, cw, x)

    def _normalize_weights(w):
        w = np.asarray(w, dtype=float)
        w = np.where(np.isfinite(w) & (w >= 0.0), w, 0.0)
        sw = np.sum(w)
        if sw <= 0.0:
            return np.ones_like(w, dtype=float) / max(len(w), 1)
        return w / sw

    def _find_txt_file(prefix, sol_idx):
        base = prefix + '_PostProcess.txt'
        if sol_idx is None:
            return base if os.path.isfile(base) else None
        sol_file = f"{prefix}_solution{int(sol_idx)}_PostProcess.txt"
        if os.path.isfile(sol_file):
            return sol_file
        return None

    retrieval_data = []
    for folder, sol_idx in zip(retrieval_dirs, solution_idx):
        folder = os.path.abspath(os.path.expanduser(folder))
        if not os.path.isdir(folder):
            print(f"Warning: folder not found: {folder}. Skipping.")
            continue

        json_files = sorted(glob.glob(os.path.join(folder, '*_PostProcess.json')))
        if len(json_files) == 0:
            print(f"Warning: no *_PostProcess.json found in {folder}. Skipping.")
            continue
        if len(json_files) > 1:
            print(f"Warning: multiple *_PostProcess.json in {folder}. Using {os.path.basename(json_files[0])}.")
        json_file = json_files[0]
        prefix = json_file[:-len('_PostProcess.json')]
        txt_file = _find_txt_file(prefix, sol_idx)
        if txt_file is None or not os.path.isfile(txt_file):
            print(f"Warning: no compatible *_PostProcess.txt found for prefix {prefix}. Skipping.")
            continue

        try:
            labels_raw = json.load(open(json_file))
            if isinstance(labels_raw, dict):
                labels = [str(k) for k in labels_raw.keys()]
            else:
                labels = [str(x) for x in labels_raw]
            arr = np.atleast_2d(np.loadtxt(txt_file))
        except Exception as exc:
            print(f"Warning: failed to read posterior files in {folder}: {exc}. Skipping.")
            continue

        if arr.shape[1] < 3:
            print(f"Warning: invalid posterior table in {txt_file}. Skipping.")
            continue

        npar = min(len(labels), arr.shape[1] - 2)
        if npar == 0:
            print(f"Warning: no parameters available in {txt_file}. Skipping.")
            continue

        labels = labels[:npar]
        samples = np.asarray(arr[:, 2:2 + npar], dtype=float)
        weights = _normalize_weights(arr[:, 0])

        finite = np.isfinite(weights)
        finite &= np.all(np.isfinite(samples), axis=1)
        if np.sum(finite) < 2:
            print(f"Warning: not enough finite samples in {txt_file}. Skipping.")
            continue
        samples = samples[finite]
        weights = _normalize_weights(weights[finite])

        name = os.path.basename(os.path.normpath(folder)) or folder
        idx_map = {p: i for i, p in enumerate(labels)}
        retrieval_data.append({
            'name': name,
            'labels': labels,
            'idx_map': idx_map,
            'samples': samples,
            'weights': weights,
        })

    if len(retrieval_data) == 0:
        raise RuntimeError("No valid retrieval data found.")

    if parameters is None:
        selected_params = []
        seen = set()
        for data in retrieval_data:
            for p in data['labels']:
                if p not in seen:
                    seen.add(p)
                    selected_params.append(p)
    else:
        selected_params = []
        for p in parameters:
            p = str(p)
            if p and p not in selected_params:
                selected_params.append(p)

    usable_params = []
    for p in selected_params:
        if any(p in d['idx_map'] for d in retrieval_data):
            usable_params.append(p)
        else:
            print(f"Warning: parameter '{p}' not found in any retrieval. Skipping.")
    selected_params = usable_params
    if len(selected_params) == 0:
        raise RuntimeError("No parameters available to plot.")

    bounds = {}
    for p in selected_params:
        lo_all = []
        hi_all = []
        for data in retrieval_data:
            idx = data['idx_map'].get(p, None)
            if idx is None:
                continue
            x = data['samples'][:, idx]
            w = data['weights']
            q0, q1 = _weighted_quantiles(x, [0.001, 0.999], w)
            if np.isfinite(q0) and np.isfinite(q1):
                lo_all.append(float(q0))
                hi_all.append(float(q1))
        if not lo_all:
            bounds[p] = (0.0, 1.0)
        else:
            lo = min(lo_all)
            hi = max(hi_all)
            if not np.isfinite(lo) or not np.isfinite(hi):
                lo, hi = 0.0, 1.0
            if hi <= lo:
                span = abs(lo) if lo != 0.0 else 1.0
                lo, hi = lo - 0.05 * span, hi + 0.05 * span
            else:
                pad = 0.05 * (hi - lo)
                lo, hi = lo - pad, hi + pad
            bounds[p] = (lo, hi)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    handles = [
        Line2D([0], [0], color=colors[i % len(colors)], lw=1.8, label=d['name'])
        for i, d in enumerate(retrieval_data)
    ]

    # Corner-style overlay plot (1D diagonals + 2D lower triangle)
    npar = len(selected_params)
    side = min(max(2.2 * npar, 5.5), 32.0)
    fig, axes = plt.subplots(npar, npar, figsize=(side, side), dpi=130)
    if npar == 1:
        axes = np.array([[axes]])

    probs = np.array([1.0 - np.exp(-0.5 * s * s) for s in (1.0, 2.0)], dtype=float)
    for row, py in enumerate(selected_params):
        for col, px in enumerate(selected_params):
            ax = axes[row, col]
            if row < col:
                ax.axis('off')
                continue

            xlim = bounds[px]
            if row == col:
                any_line = False
                for ridx, data in enumerate(retrieval_data):
                    i = data['idx_map'].get(px, None)
                    if i is None:
                        continue
                    x = data['samples'][:, i]
                    w = data['weights']
                    hist, edges = np.histogram(x, bins=140, range=xlim, weights=w, density=True)
                    centers = 0.5 * (edges[1:] + edges[:-1])
                    ax.plot(centers, hist, color=colors[ridx % len(colors)], lw=1.5, alpha=0.95)
                    any_line = True
                ax.set_xlim(xlim)
                ax.set_yticks([])
                if not any_line:
                    ax.axis('off')
                    continue
                ax.set_xlabel(px)
                continue

            ylim = bounds[py]
            any_contour = False
            for ridx, data in enumerate(retrieval_data):
                ix = data['idx_map'].get(px, None)
                iy = data['idx_map'].get(py, None)
                if ix is None or iy is None:
                    continue
                x = data['samples'][:, ix]
                y = data['samples'][:, iy]
                w = data['weights']
                h, xedges, yedges = np.histogram2d(
                    x, y, bins=80, range=[xlim, ylim], weights=w, density=True
                )
                if not np.any(h > 0.0):
                    continue

                flat = h.ravel()
                order = np.argsort(flat)[::-1]
                cdf = np.cumsum(flat[order])
                if cdf[-1] <= 0.0:
                    continue
                cdf /= cdf[-1]
                levels = np.interp(probs, cdf, flat[order])
                levels = np.sort(np.unique(levels[(levels > 0.0) & np.isfinite(levels)]))
                if levels.size == 0:
                    continue

                xc = 0.5 * (xedges[1:] + xedges[:-1])
                yc = 0.5 * (yedges[1:] + yedges[:-1])
                ax.contour(xc, yc, h.T, levels=levels, colors=[colors[ridx % len(colors)]], linewidths=1.0)
                any_contour = True

            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            if not any_contour:
                ax.axis('off')
                continue
            if row == npar - 1:
                ax.set_xlabel(px)
            if col == 0:
                ax.set_ylabel(py)

    top_pad = 0.95 if npar == 1 else 0.985
    fig.tight_layout(rect=[0, 0, 1, top_pad])
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=min(len(handles), 4), frameon=True)
    fig.savefig(os.path.join(out_dir, 'multi_posteriors.pdf'), bbox_inches='tight')
    plt.close(fig)

    # 1D marginalized overlay plot
    def _grid_shape(n):
        if n <= 1:
            return 1, 1
        cols = int(np.ceil(np.sqrt(2 * n)))
        cols = max(cols, 2)
        rows = int(np.ceil(n / cols))
        while rows * 2 > cols:
            cols = rows * 2
            rows = int(np.ceil(n / cols))
        return rows, cols

    rows, cols = _grid_shape(npar)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.2), dpi=130)
    axes = np.atleast_1d(axes).reshape(rows, cols)
    flat_axes = axes.ravel()

    for i, ax in enumerate(flat_axes):
        if i >= npar:
            ax.axis('off')
            continue
        p = selected_params[i]
        xlim = bounds[p]
        any_line = False
        ymax = 0.0
        for ridx, data in enumerate(retrieval_data):
            ip = data['idx_map'].get(p, None)
            if ip is None:
                continue
            x = data['samples'][:, ip]
            w = data['weights']
            hist, edges = np.histogram(x, bins=160, range=xlim, weights=w, density=True)
            centers = 0.5 * (edges[1:] + edges[:-1])
            ax.plot(centers, hist, color=colors[ridx % len(colors)], lw=1.6, alpha=0.95)
            if hist.size:
                ymax = max(ymax, float(np.max(hist)))
            any_line = True

        if not any_line:
            ax.axis('off')
            continue
        ax.set_xlim(xlim)
        ax.set_xlabel(p)
        ax.set_yticks([])
        if ymax > 0.0 and np.isfinite(ymax):
            ax.set_ylim(0.0, ymax * 1.05)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=min(len(handles), 4), frameon=True)
    fig.savefig(os.path.join(out_dir, 'multi_posteriors_1D.pdf'), bbox_inches='tight')
    plt.close(fig)
