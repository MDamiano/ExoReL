![alt text](https://github.com/MDamiano/ExoReL/blob/main/ExoReL_logo.png?raw=true)

# ExoReL<sup>R</sup>

<a href="https://emac.gsfc.nasa.gov?cid=2601-028"><img src="https://img.shields.io/badge/EMAC-2601--028-blue" alt="EMAC 2601-028"></a>
<a href="https://ascl.net/2602.013"><img src="https://img.shields.io/badge/ascl-2602.013-blue.svg?colorB=262255" alt="ascl:2602.013" /></a>

Includes:
* A routine to generate single reflection and emission spectrum with and without noise and errorbars;
* A routine to generate datasets of reflection/emission spectra using Sobol or random sequencing;
* Retrievals with MultiNest, Nautilus, Dynesty, emcee or parallel-tempered MCMC.

## Authors
* [Mario Damiano](https://mdamiano.github.io/) (Jet Propulsion Laboratory, California Institute of Technology)
* [Renyu Hu](https://renyuplanet.github.io/) (Rutgers, The State University of New Jersey)

## Collaborators
* Armen Tokadjian (Jet Propulsion Laboratory, California Institute of Technology)
* Zachary Burr (ETH Zurich)

## Installation:
Navigate to the desired location for the ExoReL folder. Therefore clone the code via `git`:

`git clone https://github.com/MDamiano/ExoReL.git`

Navigate into the downloaded ExoReL folder. Activate a Python 3.12 or newer environment. Install the Python dependencies:

`pip install -r requirements.txt`

Do not forget to make the folder reachable by python in your `.bash_profile` or `.bashrc` depending on your system

`export PYTHONPATH="$PYTHONPATH:/full/path/of/folder/containing/ExoReL:"`

After installation, upon the first import of the package, ExoReL will automatically download required files. The forward-model download generally takes less than a minute.

It will download the "forward_mod" folder from the following link: [Google Drive](https://drive.google.com/drive/folders/1CQutXQ8Ki59TB9Dndo61sktwS3uOM7qZ?usp=sharing). The required folder will be placed inside the ExoReL folder.

Stellar flux calculations use the PHOENIX grid distributed for `stsynphot`. On
first import, ExoReL downloads this approximately 1.8 GB atlas from the
[STScI reference-atlas archive](https://archive.stsci.edu/hlsp/reference-atlases)
into `ExoReL/stsynphot_data/grid/phoenix` and configures `PYSYN_CDBS`
automatically. The local data directory is ignored by Git. You can also trigger
or retry the one-time setup explicitly with `ExoReL.setup_stsynphot_data()`.

If `PYSYN_CDBS` already points to a complete external atlas, ExoReL reuses it
instead of downloading a duplicate. A complete atlas must contain
`grid/phoenix/catalog.fits` and the PHOENIX model files.

For molecular-opacity grids above resolving power `R=10000`, higher-resolution
BT-Settl spectra can be downloaded manually from the
[SVO Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/index.php). Place
the downloaded ASCII spectra together in a directory and set `stellar_dir` in
the ExoReL JSON parameter file. ExoReL reads the `teff`, `logg`, and `meta`
values from each file header and performs bounded trilinear flux interpolation
in `(teff, logg, meta)` through `synphot`. The directory must contain every
bounding corner model required for the requested stellar parameters; ExoReL
does not silently extrapolate or substitute the nearest model. The source files
and interpolation weights are recorded in `starfx_model`. ExoReL validates the
SVO column units (Angstrom and erg cm⁻² s⁻¹ Angstrom⁻¹), converts SVO optical air
wavelengths to the vacuum frame used by the forward model, and conserves flux
density during that coordinate transformation. If `use_float32` is enabled,
the returned stellar wavelength and flux arrays are stored as `float32`; native
high-resolution files are still parsed at `float64` precision before rebinning.

The Python radiative-transfer solver also evaluates this same selected stellar
model directly on the molecular-opacity grid. Its surface flux density is
converted from W m⁻² µm⁻¹ to W m⁻² nm⁻¹ and diluted to the planet by
`(Rs * R_sun / (major-a * au))²`. The observational `starfx` arrays remain
separate, bin-integrated quantities.

```json
"stellar_dir": "/path/to/downloaded/SVO/stellar_spectra"
```

## Usage

For reflected-light spectra, select the forward calculation with `physics_model` and `AI_acceleration`.

| `physics_model` | `AI_acceleration` | Calculation |
|---|---|---|
| `radiative_transfer` | `false` | Radiative transfer for each required column |
| `radiative_transfer` | `true` | Radiative transfer for the cloudy column and H115 for eligible clear columns |
| `emulator` | Either | H115 predicts clear albedo and C241 applies water-cloud coverage to give disk-averaged albedo |

ExoReL downloads the optional emulator networks (about 820 MB) on the first run with
`"physics_model": "emulator"` or `"AI_acceleration": true`. For a cluster with offline compute
nodes, run `python -c "import ExoReL; ExoReL.setup_emulator_networks()"` once on a connected
login node using the same shared installation. Alternatively, copy the complete
`ExoReL/forward_mod/networks/` directory, including `__network_version__`, from a matching
installation before launching MPI.

Emulator mode loads `NN_clear_10k.npz` and `NN_cloudy_10k.npz` at startup and skips radiative-transfer tables.
C241 uses 11 tokens, one for the cloud, one for the planet and one for each of nine gases.
The emulator supports rocky, isothermal N₂-fill atmospheres with a gray surface and optional mixed water clouds.
For emulator parfiles, `wtr_cld_type` defaults to `mixed`. The native grid has 2,304 wavelengths from
0.200100 to 1.999528 µm. Dataset `wave_file: "native"` selects samples of this network grid within `wave_range`.
The emulator abundance-sensitivity plot compares the full retrieved spectrum with spectra computed
by capping one fitted gas at a volume mixing ratio of 10⁻¹⁰ and assigning the difference to N₂.
Both networks are reevaluated, so the H₂O curve includes the cloud response.

You have to prepare the "retrieval_example.dat" and "forward_example.dat" parameters files before running ExoReL.

You can generate a transmission spectrum by typing in a python instance or script.py file the following lines:

`import ExoReL`

`spec = ExoReL.CREATE_SPECTRUM()`

`spec.run_forward('forward_example.dat')`

You can run a retrieval by typing in a python instance or script.py file the following lines:

`import ExoReL`

`ret = ExoReL.RETRIEVAL()`

`ret.run_retrieval('retrieval_example.json')`

For `"optimizer": "multinest"`, install the MultiNest libraries and `pymultinest` (v2.11).

MultiNest saves `<name>_multinest_settings.json` alongside its native checkpoint.
Resume checks the parameters, priors, observations, model settings, live points and mode
settings before copying the input file. For an incompatible or legacy checkpoint, use a
new `output_directory` to preserve the old run, or set `"multinest_resume": false` to start fresh.

`pymultinest` is MPI compatible, therefore, you can run ExoReL to perform the sampling of the retrieval in parallel (you will need to install `mpi4py`):

`mpirun -np 10 python exorel_retrieval.py`

The Python samplers share ExoReL's priors, likelihood, posterior plots and statistics.
Install the packages for the `optimizer` you select.

| `optimizer` | Install | Sampling settings |
| --- | --- | --- |
| `nautilus` | `pip install nautilus-sampler h5py` | `nlive_p`, `nautilus_f_live`, `nautilus_n_eff` |
| `dynesty` | `pip install "dynesty>=3.2.0" scikit-learn` | `dynesty_dynamic` (default `true`), `nlive_p`, `ev_tolerance` |
| `emcee` | `pip install "emcee>=3.1.5" h5py` | `emcee_moves`, `emcee_nwalkers`, `emcee_burnin`, `emcee_nsteps`, `emcee_evidence_draws` |
| `ptmcmc` | `pip install "emcee>=3.1.5" h5py` | Same walker, move and step settings, plus `ptmcmc_ntemps`, `ptmcmc_swap_interval`, `ptmcmc_prior_draws` |

Set the selected sampler's `multinest_verbose`, `nautilus_verbose`, `dynesty_verbose`,
`emcee_verbose` or `ptmcmc_verbose` to `true` for progress and run summaries.
All five default to `false`. General ExoReL and forward-model messages use the
separate `verbose` setting. MCMC progress bars use `tqdm` and PT-MCMC shows one bar
per phase across all temperatures. Diagnostics are saved even with progress disabled.

Both Dynesty modes require [version 3.2.0](https://github.com/joshspeagle/dynesty/releases/tag/v3.2.0)
or later for the revised evidence uncertainty estimate.
Dynesty uses dynamic sampling by default. Set `"dynesty_dynamic": false` for a fixed
number of live points. In dynamic mode, each batch and the initial run use `nlive_p`
live points, so the combined count can exceed `nlive_p` where batches overlap.
`ev_tolerance` controls the static run or the initial dynamic run. Dynesty uses its
default effective sample size target to decide when to stop adding batches.

Dynesty, emcee and PT-MCMC accept `random_seed`. Dynesty uses the same posterior mode separation as
Nautilus when `multimodal` is enabled. Its evidence error applies to the global estimate.
Use `global_ln_Z` and `global_ln_Z_error` in `stats_summary.json` for model comparisons.

### Resuming Dynesty, emcee and PT-MCMC

The [optimizer examples](examples/optimizers.json) enable checkpointing by default.
Rerun the retrieval in the same `output_directory` to continue from the last saved step.

| Setting | Checkpoint | When saved |
| --- | --- | --- |
| `dynesty_resume` | `<name>_dynesty.save` and its `.json` settings file | At Dynesty's 60-second checkpoints and completion, in static and dynamic mode |
| `emcee_resume` | `<name>_emcee.h5` | Every step, with separate burn-in and production groups |
| `ptmcmc_resume` | `<name>_ptmcmc.h5` | After the first and last steps of each phase and about every 60 seconds, across all temperatures |

ExoReL checks the model, priors, observations, sampler version and sampling settings
before resuming. You can change worker counts, verbosity and plotting options.
Only load trusted Dynesty checkpoints because they use Python pickle.
Set the selected resume key to `false` to skip checkpoint reads and writes for that run.
Existing checkpoints remain available. Use a new output directory to keep both runs.

For both MCMC samplers, `emcee_nsteps` is the total production length per walker.
Increasing it from 3000 to 10000 adds 7000 steps and preserves the original burn-in.
A target below the saved length raises an error. A completed chain reuses its evidence
evaluations unless the draw count or production length changes. Both MCMC samplers
require `h5py` when checkpointing is enabled.

### Ensemble MCMC and evidence

Set `emcee_moves` to select the proposal for each ensemble update in emcee or PT-MCMC.

| Value | Proposal |
| --- | --- |
| `"stretch"` (default) | emcee's stretch move |
| `"de"` | Differential evolution using differences between pairs of walkers |
| `"de_snooker"` | 80% differential evolution and 20% snooker moves |

Both differential evolution options require emcee 3.1.5 or newer and at least four
walkers. ExoReL uses the [upstream snooker calculation](https://github.com/dfm/emcee/blob/main/src/emcee/moves/de_snooker.py)
for the projection and acceptance factor, including on emcee 3.1.6.
All moves require at least twice as many walkers as fitted parameters.
`emcee_nwalkers` defaults to the larger of 32 and twice the fitted dimension.
Each walker runs `emcee_burnin` discarded steps (500) followed by `emcee_nsteps`
retained steps (2000).

Both samplers export one equally weighted posterior. Rows in
`<name>_.txt` are ordered by step, then walker, with columns for weight, −2 ln L and
physical parameters. Keep repeated states. PT-MCMC exports only the cold ensemble (β = 1).

**emcee** uses [bridge sampling](https://arxiv.org/abs/1703.05984). It fits a Gaussian
to the first half of the retained chain in probit-transformed prior coordinates and
uses the second half with `emcee_evidence_draws` additional proposal evaluations
(2048 by default). Set this to 0 to skip evidence calculation. Disabled or failed
estimates, including insufficient overlap, yield `null` evidence fields.

**PT-MCMC** runs `emcee_nwalkers` walkers per temperature. The fixed ladder has
`ptmcmc_ntemps` inverse temperatures (default 17, minimum 3) with β = t⁴ for t
evenly spaced from 1 to 0. Each neighboring pair attempts exchanges every
`ptmcmc_swap_interval` steps (default 1). Likelihood evaluations within each
ensemble use the shared pool. Budget roughly one emcee run per temperature.

Thermodynamic integration averages ln L at each β and applies Simpson's rule in t.
The hottest ensemble samples the prior conditional on finite likelihood. ExoReL
adds the log of the finite fraction from `ptmcmc_prior_draws` independent prior
evaluations (4096 by default) to include rejected prior volume. Increase this count
if few draws are valid. Zero valid draws yield `null` evidence.

Check `<name>_mcmc_diagnostics.json` for acceptance, autocorrelation times and
chain length checks at each β. PT-MCMC also reports adjacent swap acceptance in
cold-to-hot order and the absolute difference between Simpson and trapezoidal
estimates. The reported `global_ln_Z_error` estimates Monte Carlo uncertainty from
time batches and independent draws. It excludes temperature discretization bias
and missed modes. Check independent seeds and repeat PT-MCMC with more temperatures
before using small evidence differences for model selection.

### Parallel execution

For all Python samplers, guard the retrieval call with `if __name__ == "__main__":`.

* **Local multiprocessing** — Run `python exorel_retrieval.py` and set `n_cpus` to the number of
  local processes for sampling and posterior spectra. The default is 12.
* **MPI across nodes** — Use `mpi4py` built for the cluster's MPI installation and launch
  `mpirun -np 512 python -u -m mpi4py exorel_retrieval.py`. All ranks must call the retrieval
  and share the output directory. With multiple ranks, ExoReL uses the MPI communicator size
  and ignores `n_cpus`. Rank zero coordinates sampling and writes the chains.
  All ranks, including rank zero, evaluate likelihoods and split the posterior spectra.
  Set up ExoReL's data files before launching the job so the ranks can reuse the same installation.

For Nautilus, `nautilus_f_live`, `nautilus_n_eff`, and `nautilus_resume` control the
stopping criteria and checkpointing. Nautilus verifies the fitted parameters, prior settings, observation data,
model settings and `nlive_p` before resuming. Worker counts, `nautilus_n_eff` and plotting options
can change. While exploration is in progress, you can also change `nautilus_f_live`.
After exploration ends, resume requires the recorded live fraction to be at or below
the requested threshold. A stricter target that was not reached, or a completed checkpoint
without a recorded fraction, requires a fresh run. Use a new
`output_directory` to preserve previous results. Setting `nautilus_resume=false` disables checkpoint
reading and writing.

The reported log-evidence uncertainty is Nautilus's statistical estimate, 1/√N_eff; check for
systematic errors by re-running with a different `nlive_p`. With `multimodal` enabled, separate posterior modes are
identified after sampling and reported as individual solutions, with local evidences, as for MultiNest.

You can generate a dataset of spectra (see `examples/gen_par.json`) with:

`import ExoReL`

`ds = ExoReL.CREATE_DATASET()`

`ds.run_forward('gen_par.json')`

To save spectra on the Python radiative-transfer model's native opacity grid, set
`"wave_file": "native"` and `"wave_range": [0.2, 2.0]` in the dataset JSON.
The range is required and is expressed in microns. Every native sample within
the inclusive limits is saved to `wavelength.dat`, and the spectra bypass final binning.

Dataset generation also runs in parallel with `mpirun`. At the end of each run, the output directory contains:
* `dataset.csv`: the sampled parameters, one row per spectrum;
* `dataset_spectra.npx`: the spectra, as a NumPy array of shape `(n_spectra, n_wavelengths)`. Noise is included when `add_noise` is enabled;
* `dataset_errorbars.npx`: the errorbars, only when `add_noise` is enabled;
* `dataset_spectra_clear.npx`: the noiseless cloud-free spectra, with the same shape and row order as `dataset_spectra.npx`, only when `save_clear_spectrum` is `true`;
* `wavelength.dat`: the shared wavelength grid;
* `dataset_meta.json`: the names of the files above and the dataset size.

The `.npx` files are standard NumPy files and can be read with `np.load`. Running again with the same output directory appends new spectra to the existing files. Keep `save_clear_spectrum` unchanged when appending, otherwise ExoReL stops before generating any spectra. When `save_clear_spectrum` is enabled and `cld_frac` is 1, each spectrum needs an extra cloud-free radiative-transfer run.

```json
"save_clear_spectrum": true
```

To resume an interrupted dataset, set `"resume_dataset": true` in the original
JSON and rerun the same script against the same output directory. Resume reads
`dataset.csv` without adding or resampling rows, keeps valid saved spectra, and
regenerates missing, truncated, or invalid sample files. The MPI rank count may
change. `n_spectra` and the design seed do not select new rows during resume;
the existing CSV defines the work. A fully generated dataset is a no-op.

Keep the original physical settings, gas parameter space, wavelength grid, and
noise/clear-spectrum settings. Resume validates the CSV schema and saved output
structure; older datasets do not record every fixed setting, so matching headers
alone cannot establish configuration equivalence. New noise realizations for
regenerated samples need not match an uninterrupted run. Resume requires a complete
CSV and mutually consistent compacted arrays if compaction had already started.
Do not run a second writer against the same output directory while resuming.
Set `"resume_dataset": false` (the default) to append a new batch instead.

Set `"save_derived_temperatures": true` to include `Tp` and `Tirr` in
`dataset.csv`, in kelvin. These labels do not add sampled parameters. An
already-sampled `Tp` column is retained without duplication. With `"Tp": null`
and no `Tp_range`, `Tp` is the derived equilibrium temperature used by the
isothermal model; otherwise it is the configured or sampled scalar temperature.
The metadata records the additional columns and temperature units. Keep this
setting unchanged when appending to an existing dataset. The existing filler
abundance column (for example, `N2_filler`, stored as log10 VMR) is also marked
as derived in the metadata.

When sampled, `snr` is always the final `dataset.csv` column, after the filler
and derived temperature columns. This output ordering does not change the
sampling sequence. Appending requires an existing CSV with the same column order.

### Temperature-dependent water-cloud phase

Set `"wtr_cld_type": "mixed"` to select water-cloud optical properties from
temperature in either radiative-transfer backend. The existing phase convention
uses ice below 273.15 K and liquid at or above 273.15 K.

For isothermal profiles, the choice uses `Tp`. During dataset generation,
omitting `Tp_range` and setting `"Tp": null` derives this temperature from the
sampled star and orbital distance, assuming a Bond albedo of 0.3. Keep
`"fit_T": true` to retain temperature-dependent opacity tables. Both ice and
liquid cloud tables are preloaded so successive samples can change phase.
For nonisothermal profiles, phase is selected separately for each layer.
Explicit `"liquid"` and `"ice"` settings remain available for isothermal runs.
This is a temperature-threshold prescription, not a full cloud phase-equilibrium
model.

## Plotting the results
Both samplers calculate χ² from the current maximum log likelihood and observation errors.
WAIC, ELPD and posterior spectrum bands require samples that match the current chain and
retrieval settings. Set `"calc_likelihood_data": true` to regenerate missing or older
unverified samples. Otherwise WAIC is `null` when matching samples are unavailable.

The plotting of the retrieval results can be automatic when chosen in the input parameter file and will produce the following graphs:
* Chemistry of the atmosphere versus the atmospheric pressure;
* Mean molecular mass versus the atmospheric pressure;
* The input spectral data and the best fit model calculated by the Bayesian sampling;
* The spectral contribution plot;
* The traces of the fitted free parameters;
* The posterior distribution corner plot;
* Expected log-pointwise probability (elpd) statistics abd leave-one-out (loo) analysis.

In case `pymultinest` finds multiple solutions, ExoReL will automatically plot the aforementioned graphs for each of the solutions.

## Code usage in literature

* Hu 2019, [Information in the Reflected-light Spectra of Widely Separated Giant Exoplanets](https://iopscience.iop.org/article/10.3847/1538-4357/ab58c7), ApJ, 887, 166.
* Damiano & Hu 2020, [ExoReL<sup>R</sup>: A Bayesian Inverse Retrieval Framework for Exoplanetary Reflected Light Spectra](https://iopscience.iop.org/article/10.3847/1538-3881/ab79a5), AJ, 159, 175.
* Damiano et al. 2020, [Multi-orbital-phase and Multiband Characterization of Exoplanetary Atmospheres with Reflected Light Spectra](https://iopscience.iop.org/article/10.3847/1538-3881/abb76a), AJ, 160, 206.
* Damiano & Hu 2021, [Reflected Spectroscopy of Small Exoplanets I: Determining the Atmospheric Composition of Sub-Neptunes Planets](https://iopscience.iop.org/article/10.3847/1538-3881/ac224d), AJ, 162, 200.
* Damiano & Hu 2022, [Reflected Spectroscopy of Small Exoplanets II: Characterization of Terrestrial Exoplanets](https://iopscience.iop.org/article/10.3847/1538-3881/ac6b97), AJ, 163, 299.
* Damiano et al. 2023, [Reflected Spectroscopy of Small Exoplanets III: probing the UV band to measure biosignature gasses](https://iopscience.iop.org/article/10.3847/1538-3881/acefd3), AJ, 166, 157.
* Tokadjian et al. 2024, [The Detectability of CH<sub>4</sub>/CO<sub>2</sub>/CO and N<sub>2</sub>O Biosignatures Through Reflection Spectroscopy of Terrestrial Exoplanets](https://iopscience.iop.org/article/10.3847/1538-3881/ad88eb), AJ, 168, 292.
* Damiano et al. 2025, [Effects of planetary mass uncertainties on the interpretation of the reflectance spectra of Earth-like exoplanets](https://iopscience.iop.org/article/10.3847/1538-3881/ada610), AJ, 169, 97.
* Burr et al. 2026, [Retrieving the Red Edge on Earth-like Planets with Heterogeneous Clouds and Surfaces](https://iopscience.iop.org/article/10.3847/1538-4357/ae563d), ApJ, 1001, 222.
* Burri et al. 2026, [Distinguishing N<sub>2</sub>-dominated from O<sub>2</sub>-dominated Atmospheres on Terrestrial Exoplanets with Reflected-light Spectroscopy](https://iopscience.iop.org/article/10.3847/1538-3881/aeb938), AJ, 172, 325.

## Acknowledgement
The research was carried out at the Jet Propulsion Laboratory, California Institute of Technology, under a contract with the National Aeronautics and Space Administration (80NM0018D0004).
The High Performance Computing resources used in this investigation were provided by funding from the JPL Information and Technology Solutions Directorate.

## License
Copyright © 2026, by the California Institute of Technology. ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the Office of Technology Transfer at the California Institute of Technology.

This software may be subject to U.S. export control laws. By accepting this software, the user agrees to comply with all applicable U.S. export laws and regulations. User has the responsibility to obtain export licenses, or other export authority as may be required before exporting such information to foreign countries or providing access to foreign persons.

Licensed under the Apache License, Version 2.0 (the "Licence");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## How to cite ExoReL
Please refer to the CITATION file. It contains the specific citations to reference the ExoReL framework in your publication.

## BUGS!!!
For any issues and bugs please send an e-mail at [mario.damiano@jpl.nasa.gov](mario.damiano@jpl.nasa.gov), or submit an issue through the GitHub system.
