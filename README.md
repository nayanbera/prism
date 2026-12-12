# PRISM

**Partial scattering Resolution via Intensity Spectral Modulation**

A PyQt6 desktop application for analysing anomalous small-angle X-ray scattering (ASAXS) data. PRISM decomposes a stack of I(q, E) curves — measured at multiple energies near an absorption edge — into partial structure factors, then Fourier-transforms them to partial pair-distance distribution functions (PDDFs).

---

## Features

| Tab | Function |
|-----|----------|
| **1 · Data** | Load multi-energy `.dat` / HDF5 files (one dataset per frame for `entry/frames_1d` files), choose the datasets by **selecting table rows**, interpolate to a common q grid, compute f′(E) / f″(E) via xraydb; fluorescence background; beam-damage, energy-vs-time and next-energy tools (see below) |
| **2 · Anomalous factors** | Inspect the anomalous dispersion correction per element; optionally replace the tabulated f′/f″ with values estimated from a measured μ(E) edge scan by Kramers–Kronig (see below) |
| **3 · q-space decomp** | Least-squares decomposition of I(q, E) → partial intensities I_AA, I_AB, I_BB; optional constraints: ≥ 0, Cauchy-Schwarz inequality, or **IMA** (Isotropic Monodisperse Approximation: fits amplitudes so that I_AB² = I_AA·I_BB holds exactly; valid for identical spherical monodisperse particles, `--ima` on the CLI); the **Compare variants** sub-tab overlays C-S inequality, C-S equality (IMA), IMA outside minima and a relaxed IMA with a smooth ρ(q) ≤ 1 (plus the unconstrained fit) with their reduced χ², and the Export tab saves any ticked combination |
| **4 · IFT** | Morozov-regularised indirect Fourier transform → p(r) PDDFs; chi² tuning, p(D_max)=0 boundary condition, optional background fit |
| **5 · Export** | Save all results (partials, PDDFs, metadata) to file |
| **6 · Sim/Fit** | Generate synthetic ASAXS datasets from a multi-shell sphere model; supports N=1–3 elements, lognormal polydispersity, Poissonian noise |
| **7 · f′/f″ calculation** | Independent of the SAXS data: f′/f″ from a measured absorption edge (Kramers–Kronig), with a database of saved calculations |
| **8 · XRF (MCA)** | Dante MCA spectra (one `.h5` per energy) → ROI counts vs energy. Drag ROIs on the summed spectrum; counts × ICR/OCR ÷ live time, optional ÷ monitor, optional side-band background. Energy comes from the HDF5 field(s) you name (default `Mono_Energy`; `NaN` counts as missing), else the scan record `runs/<uid>.jsonl` (`xtal_ene`, events matched to files by order), else a manual start/step; the source in use is always shown and written to the CSV. *Use as XRF in Data tab* feeds the fluorescence background |
| **9 · CLI console** | The `prism-cli` commands typed inside the GUI, with history, completion and `$FILES` / `$ELEM1..3` tokens |

**Choosing the datasets.** Click rows in the Data table (Ctrl/Shift for several); only the
selected rows enter the analyses. With nothing selected, all rows are used. *Select all* /
*Clear selection* are next to the table. Files that hold many frames (HDF5
`entry/frames_1d`, with `I`, `sigma`, `q_grids`, `raw_energy_kev`, optional `timestamp`) load one row per frame.

**Calibration metadata.** On import each curve gets `CF` and `Thickness`: read from the text
header (`# CF = 1.2`, `# Thickness = 0.1`) or from HDF5 datasets/attributes of those names
(a scalar, or one value per frame). If absent, both are set to 1. Before any plotting or
processing, `I` and `sigma` are multiplied by `CF / Thickness`. Values that are missing,
zero or non-numeric count as 1. Both are editable columns in the Data table (double-click);
the *Set CF* / *Set Thickness* boxes under the table set one value for all selected rows (all
rows if none are selected). They are saved in file lists.

**Data-quality and design tools (Data tab buttons):** *Check beam damage…* (frames at one energy
statistically equivalent?), *Energy vs time…* (real energy dependence versus time evolution; joint
drift fit), *Suggest next energy…* (offline experiment design); sections below. A step-by-step protocol for
running an experiment with them by hand is in
[`docs/ASAXS_manual_workflow.docx`](docs/ASAXS_manual_workflow.docx).

**Fluorescence background (Data tab).** *Method* selects how the energy-dependent
fluorescence offset is estimated before *Subtract*:

| Method | How |
|---|---|
| **High-q plateau** (original) | mean I in the chosen q window at each energy minus that at the energy farthest from the edge(s) |
| **XRF data** | load the XRF ROI counts (optionally ÷ I0) recorded at each SAXS energy; plateau(E) = κ·s(E) + c is fitted once over all energies |
| **Absorption f″/E** | same model with s(E) = f″(E)/E of Element 1–3 (tabulated, or the measured edge from tab 7 when that element's source is *calculated*) |

For the last two, the background removed from dataset k is κ·(s(E_k) − s_ref), with the
reference at the lowest energy below the edge. *Fit plot…* shows the plateau levels
against the fitted model; check it (and the residual warning) before subtracting. Assumes
the plateau has no other energy dependence in the q window (SAXS signal that changes with
energy there is absorbed into κ) and ignores self-absorption.

---

## f′/f″ from a measured edge (Kramers–Kronig)

Tab 7 estimates f′ and f″ near an absorption edge from a transmission or
fluorescence scan (reference foil or the sample itself), instead of relying on
tabulated Chantler values — useful because the edge position, white line and f′
minimum shift with chemical state. It works on its own (no SAXS data needed) and
is also reached from the Data tab: each element row there has a source selector,
**f′/f″: tabulated** or **calculated (KK)**. Choosing *calculated* opens tab 7 for
that element's edge, where you either load an absorption scan or load an earlier
calculation from the database, then press **Use for decomposition** (you are
returned to the Data tab). Leaving tab 7 without using a result keeps the
tabulated values.

**Database.** *Save current calculation…* stores the scan and all settings as a
JSON file in `~/.prism/fprime_db/` (override with `PRISM_DB_DIR`). Entries are
listed per edge; double-click to restore one (it is recomputed, so it stays
editable). Copy the folder to share calculations between machines.

1. **Load** a text file with energy and I0/I (transmission), If/I0 (fluorescence) or μ(E).
2. Set the **normalisation windows** (pre-edge and far post-edge, relative to the
   edge): the signal is scaled to the tabulated f″ there, with an offset (and
   optional slope) as background. The "Normalisation check" plot shows the fit.
3. f′ follows from the Kramers–Kronig transform of the measured f″. The tabulated
   f′ is used only for the smooth contribution of everything outside the scan;
   within ±50 eV ("Edge zone") of the edge it is **not** used, because the
   Chantler f′ and f″ tables are inconsistent there by ~0.5–1.5 e.
4. **Use for decomposition** substitutes the result for that element in all later
   tabs (set the source back to *tabulated* in the Data tab, or press **Use
   tabulated instead**, to undo it). **Export** writes a table of
   E, f′, f″ (KK and tabulated). The choice is not stored in saved file lists.

Scan range: ≥ 200 eV below and ≥ 500 eV above the edge, steps ≤ 1–2 eV within ±30 eV
of the edge. The panel warns when the range or sampling is inadequate.

Limitations: the energy axis must be calibrated (use a simultaneously measured
foil; "Suggest (foil)" only works for a foil). Fluorescence data are used as
measured — **self-absorption is not corrected**, so correct concentrated or thick
samples first, or use transmission. Accuracy near the edge is of order 0.1–0.3 e
(tested on synthetic Au L₃, Ru K and Ag K edges); noise, normalisation and
calibration errors in real data add to this.

---

## Installation

```bash
git clone https://github.com/nayanbera/prism.git
cd prism
pip install -e .
```

**Requirements:** Python ≥ 3.11, PyQt6, pyqtgraph, numpy, scipy, xraydb

HDF5 (reading `.h5` data, NXcanSAS export): `pip install -e ".[hdf]"` (needs `h5py`); tests: `pip install -e ".[test]"` then `pytest` (Bluesky plan tests need `".[beamline]"`, otherwise skipped)

---

## Usage

```bash
prism
```

Or from the repo root:

```bash
python -m prism
```

---

## Test data

`test_data/` contains synthetic Au-SiO₂ core-shell nanoparticle datasets at 20 energies near the Au L₃ edge (11.919 keV), in both monodisperse and polydisperse (lognormal σ = 20%) variants. Ground-truth partial structure factors are provided for validation.

---

## Physics background

ASAXS exploits the energy dependence of the atomic scattering factor f(E) = f₀ + f′(E) + if″(E) near an absorption edge. Measuring I(q) at N energies with different f′ values yields a linear system whose solution gives the N(N+1)/2 partial structure factors. PRISM solves this system by weighted least squares and transforms the partials to real-space PDDFs via a regularised indirect Fourier transform.

---

## License

MIT


---

## Collecting the edge scan (Bluesky plan)

`beamline/edge_scan_plan.py` is a Bluesky plan for EasyBluesky / bluesky-queueserver
that measures the scan tab 7 needs. Give it an **element** and an **edge**
(`"Au"`/`"L3"`, `"Ru"`/`"K"`, `"Ag"`/`"K"`); it picks the energies itself (edge
from xraydb; ≥ 250 eV below to 600 eV above, 5 eV steps, 1 eV within ±30 eV of the
edge, about 230 points) and reads the scaler channels (I0, I_trans, …) and the XRF
detector in one event at each energy. Paste `edge_scan` and its helpers into
`custom_plans.py` (or copy the file next to it) on the RE-manager machine, and make
sure `xraydb` is installed there. Parameters include the exposure time, ranges and
steps, `energy_unit` (`keV` default), monochromator limits, optional shutter and
undulator, and `dry_run=True` to print the energy list and time estimate without
moving anything. The energy motor returns to its start position afterwards.

Export the energy, I0, I_trans and the XRF ROI counts to a text file and load it in
tab 7 (transmission: ln(I0/I); fluorescence: If/I0).


---

## Beam-damage / time-evolution check

Repeated frames at the **same energy** must agree within counting noise; a systematic change with
exposure (radiation damage, aggregation, bubbles, sample loss, beam drift) would be read as energy
dependence by the decomposition.  **Data tab → Check beam damage…** (also `prism-cli damage FILES`,
`prism.api.check_stability`) tests every energy group (within 2 eV) that has at least 3 frames:

* **Order:** acquisition time stamps if every frame has one (HDF5 `entry/frames_1d/timestamp`,
  text-file header `# timestamp = <epoch s or ISO-8601>`), otherwise the **frame number** (order in
  the file / natural order of the file names).  The report says which was used.
* χ² of every frame against the first frames (reduced, with p-values), the intensity ratio in a
  low/mid/high-q band with a weighted linear trend (slope in σ, total drift %), a Spearman test of χ²
  vs time, and block-vs-block comparisons.
* **Model-free correlation** (independent of the error bars): the frame–frame correlation matrix
  C(t₁,t₂) of the error-normalised deviations from the mean of the other frames, a q–frame map, and
  the mean neighbour correlation tested against shuffled frame orders (permutation p-value).
* σ is rescaled so the first frames have χ²_red = 1 (reported; switch off in the dialog or with
  `--no-rescale`), because reduced-data error bars are often too small.
* Verdict per energy: *stable*, *evolving* (with the onset frame), *scatter > errors*, or too few
  frames.  **Select unaffected frames** selects, in the data table, every frame not flagged.

Limits: the frame number is not a dose (equal exposure per frame is assumed without time stamps);
it needs repeats at one energy (e.g. repeat the first/last energy or interleave a reference energy).

## Energy dependence versus time evolution (beam damage) in an energy scan

**Data tab → Energy vs time…** (also `prism-cli energy-time FILES [--element "Au L3"]`,
`prism.api.check_energy_time`, `prism.api.split_half_decompose`).  Needs several frames per energy.
In a monotonic scan (all frames at E1, then E2, …) "later" means "higher energy", so no test can
*prove* that time plays no role; what it can do:

* **Energy effect:** frame scatter within an energy sets the noise (σ is rescaled to it); the mean
  curves at the different energies are compared with the reference energy (χ² between energies, band
  ratios I(E)/I(ref) in a low/mid/high q band).
* **Joint fit (energy curves + drift):** every frame is modelled as `I_k(q) = F_e(q)·[1 + d·τ_k]` with
  one free curve F_e per energy and a drift d (fractional change over the whole scan, one value per q
  band).  All frames enter, including repeats of an energy at different times, so d (with its error
  and a likelihood-ratio p-value) comes out well determined for back-and-forth or multi-pass scans and
  poorly for a single monotonic pass.  The report gives the **identifiability** of the design (fraction
  of the time variance not explained by the energy: ~0 monotonic, 1 fully decoupled).  The drift-free
  curves are in `result['joint']['F']`.  This fit supplies the bound below when it is available.
* **Bound on a time artefact:** the drift (joint fit; otherwise the rate *within* each energy, pooled)
  is extrapolated over the whole scan duration: a constant-rate artefact cannot exceed
  `(|slope| + 1.96 err) × T_scan` (95 %).  The dialog compares it with the largest energy-dependent
  change per band and reports the fraction of the energy effect a time artefact could explain.
  Assumes the damage rate does not change with energy (absorbed dose rises above the edge).
* **Early/late halves:** the frames at every energy are split in two halves (same energies at two
  different times).  The halves must reproduce the energy profile; χ²(late − early) per energy, the
  pooled shift per band and the correlation of the two profiles are reported.  **Early vs late
  decomposition…** decomposes the two halves separately with the Data tab's elements and compares the
  partial intensities (χ²_red of the difference, regression slope late vs early).
* **Revisited energies:** if an energy is measured again later (e.g. the first one at the end), the
  first and last run are compared and tested for equivalence within a margin you set.  This is the
  only part that can show that nothing changed during the scan; add such a repeat (or a reverse pass,
  or an interleaved order) to the scan if you need a conclusive answer.

Verdicts: *time evolution present*, *no significant energy dependence*, *energy dependence (time
artefact excluded within ±margin)* (needs a revisited energy), *… negligible / bounded to ≤ X %*, or
*… not excluded*.

## Which energy next? (offline experiment design)

**Data tab → Suggest next energy…** (also `prism-cli suggest-energy [FILES] --element "Au L3"`,
`prism.api.suggest_energy`).  Each frame at energy E adds the row `[1, 2f′, f′² + f″²]` to the linear
problem `I(q,E) = a(E)·X(q)`; with the frames so far the covariance of the partials at every q is
`(Σ a aᵀ/σ²)⁻¹`.  For every candidate energy the expected noise of a new frame (counting statistics,
`σ² = c(q)·I_model/exposure`, `c` measured from your frames, `I_model` from the present decomposition) is
added and the **relative error of the resonant partials (I_RM, I_RR, …)** is recomputed; the best
candidate gives the largest reduction per unit cost (`exposure × (1 + dose_boost·f″/f″max)`).  The dialog
shows the predicted error against energy (with your target, the edge and the measured energies), the
f′/f″ curves with the suggested energy, and **how many frames** at that energy would reach the target.

* **Starting energies** (no data): `--initial N` gives a well-conditioned set (D-optimal, both sides of the edge).
* **Fewer distinct energies than partials:** the partials are not determined yet, so energies are ranked by
  the conditioning of the design (log det) and the dialog says so.
* **Damage aware:** frames flagged by the equivalence check are left out, and the damage / time-evolution
  checks add advice (drop the later frames, fresh spot, lower exposure, re-measure a pre-edge reference).
* Candidates within ±`exclude_eV` of the edge are skipped (default 2 eV); limits, step, target, exposure and
  criterion (`variance` of the partials or `logdet`) are settable.  Run it between batches and decide.

Limits: greedy (one energy at a time); the partials used for the noise prediction come from the data so
far, so the first suggestions are the least reliable; f′/f″ of the candidates are taken as exact (their
uncertainty on the edge is not propagated); multi-element designs use the unified design matrix, an
approximation of the per-edge fit used by the decomposition.

## Python API and command line (no GUI)

Everything above is scriptable without Qt: `prism.api` (Python) and `prism-cli`
(shell, installed with the package; also `python -m prism.cli`).

```python
import glob
import prism.api as px

ds  = px.load_datasets(sorted(glob.glob('data/*keV.dat')))        # energy from header/filename
kk  = px.kk_from_file('Au_foil.dat', 'Au', 'L3', signal='transmission')   # optional measured edge
ds2, info = px.subtract_fluorescence(ds, ['Au L3'], method='plateau', q_range=(0.1, 0.145))
        # method: 'plateau' | 'xrf' (xrf={'energy_keV','signal','i0'}) | 'absorption'
res = px.decompose(ds2, [{'element': 'Au', 'edge': 'L3', 'kk': kk}],
                   q_range=(0.003, 0.145), n_points=300)
px.save_result('run1.npz', res)          # .npz or .json;  px.load_result() reads it back
table = px.partials_table(res)           # equal-length columns -> pandas.DataFrame(table)
pr = px.run_ift(res, dmax=100.0)         # p(r) of I_MM, I_RM, I_RR
```

`res` holds `q`, `energies_keV`, `names`, `partials[n, NQ]`, `errors`, `fp`/`fpp`,
`condition`, the input `intensity`/`sigma`, and per-q `chi2_red_q` (single element).
For machine learning use a fixed `q_range` and `n_points` so every run shares one
q grid and the partials stack into a `(N_runs, n_q)` array. Also available:
`fp_fpp`, `kk_from_arrays`, `kk_from_db` / `kk_db_entries` (the saved calculations of
tab 7), `common_grid`, `save_kk_table`.

```
prism-cli edge-info Au L3
prism-cli fpfpp Au L3 --emin 11.8 --emax 12.0 --out table.dat
prism-cli kk scan.dat --element Au --edge L3 --signal transmission --out kk.dat
prism-cli db list
prism-cli fluor data/*keV.dat --element "Au L3" --method plateau --qrange 0.1,0.145 --out-dir sub/
prism-cli decompose data/*keV.dat --element "Au L3" --kk scan.dat:Au:L3:transmission \
          --subtract plateau --qrange 0.003,0.145 --n-points 300 --out run1.npz
prism-cli ift run1.npz --dmax 100 --out run1_ift.npz
```

The same commands can be typed in the GUI: tab **9 · CLI console** runs them in a
separate process (the GUI stays responsive; **Stop** cancels). It has ↑/↓ history, Tab
completion, `cd`/`ls`/`pwd`/`help`, wildcard expansion, and the tokens `$FILES` (the
datasets loaded in the Data tab) and `$ELEM1`–`$ELEM3` (e.g. `Au L3`), so
`decompose $FILES --element "$ELEM1" --out run1.npz` works on what you have loaded.

Each command prints a JSON summary on stdout and exits non-zero with a message on
stderr on failure. Not yet exposed: difference-mode decomposition, the Sim/Fit model
(training-data generation) and the Bluesky plan (`beamline/edge_scan_plan.py`).
