"""Is a resonant (anomalous) signal detectable in a set of energy-dependent 1D curves?

Works on reduced data in the folder layout written by the c51 ASWAXS reduction::

    <root>/ASWAXS format/<sample>/energy_NNN_<sample>_final.dat   (+ air/ empty/ solvent/)
    <root>/<name>_analysis.h5                                     (GC factors, roles, solvent fits)
    <root>/<detector>/group_summary.csv                           (monitor values, dropped frames)

Method (model independent where possible):
  1. put every energy on a common log-q grid and remove the per-energy scale (monitor response,
     drift) using a q band where no resonant signal is expected;
  2. what is left, D(q, E) = I(q,E)/I_ref(q) - 1, is a shape change; a resonant signal must be
     proportional to f'(E) of the resonant element, so regress D on f'(E) for every q and test
     the pooled statistic against a permutation null (energies shuffled);
  3. SVD of the whitened D matrix: more significant components than noise = energy dependence;
  4. compare the measured slope with the one predicted from a sample model, estimate the
     reproducibility floor from repeated energies, and turn the numbers into findings.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# electrons per gram x 1e-? : electron density rho_e [e/A^3] = density[g/cc] * (Z/A) * N_A * 1e-24
_N_A = 6.02214076e23
CORE_PRESETS = {                       # name -> (density g/cc, electrons per gram mol/g)
    'Silica (SiO2)':       (2.0, 30 / 60.08),
    'Polystyrene':         (1.05, 56 / 104.15),
    'Gold':                (19.3, 79 / 196.97),
    'Custom (e/Å³ below)': (1.0, 0.5),
}
WATER_RHO_E = 0.334                    # e/A^3
MIN_FLOOR = 0.002                      # assumed systematic floor (relative) when none is measured


# ───────────────────────────── reading the folder ─────────────────────────────
@dataclass
class SampleSet:
    name: str
    path: str
    E: np.ndarray                       # keV, acquisition order
    CF: np.ndarray                      # GC calibration factor from the header (nan if absent)
    thickness: np.ndarray
    q: list = field(default_factory=list)
    I: list = field(default_factory=list)
    sigma: list = field(default_factory=list)
    files: list = field(default_factory=list)       # path of every energy file


@dataclass
class FolderData:
    root: str
    samples: dict
    analysis: dict = field(default_factory=dict)     # optional extras from the analysis h5 / csv
    notes: list = field(default_factory=list)


_HDR = re.compile(r'#\s*(Energy|CF|Thickness)\s*=\s*([-+0-9.eE]+)')


def _read_dat(path: Path):
    meta = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith('#'):
                break
            m = _HDR.match(line)
            if m:
                meta[m.group(1)] = float(m.group(2))
    a = np.loadtxt(path, comments='#', ndmin=2)
    q, I, s = a[:, 0], a[:, 1], (a[:, 2] if a.shape[1] > 2 else np.zeros(len(a)))
    ok = np.isfinite(q) & np.isfinite(I) & np.isfinite(s) & (q > 0)
    return meta, q[ok], I[ok], s[ok]


def find_root(path: str | Path) -> Path | None:
    """Folder that contains 'ASWAXS format' (the given one, a child or a parent)."""
    p = Path(path)
    if not p.is_dir():
        return None
    for cand in (p, p.parent, p.parent.parent, *[c for c in p.iterdir() if c.is_dir()][:50]):
        if (cand / 'ASWAXS format').is_dir():
            return cand
    return p if list(p.glob('*/energy_*_final.dat')) else None


def load_folder(path: str | Path) -> FolderData:
    root = find_root(path)
    if root is None:
        raise ValueError('No "ASWAXS format" folder (with energy_NNN_*_final.dat files) found in '
                         f'{path} or its neighbours.')
    base = root / 'ASWAXS format' if (root / 'ASWAXS format').is_dir() else root
    samples, notes = {}, []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(d.glob('energy_*_final.dat'))
        if not files:
            continue
        S = SampleSet(d.name, str(d), np.array([]), np.array([]), np.array([]))
        E, CF, TH = [], [], []
        for f in files:
            try:
                meta, q, I, s = _read_dat(f)
            except Exception as e:                              # unreadable file: skip, tell the user
                notes.append(f'{f.name}: {e}')
                continue
            if 'Energy' not in meta:
                notes.append(f'{f.name}: no #Energy header, skipped')
                continue
            E.append(meta['Energy']); CF.append(meta.get('CF', np.nan)); TH.append(meta.get('Thickness', np.nan))
            S.q.append(q); S.I.append(I); S.sigma.append(s); S.files.append(str(f))
        S.E, S.CF, S.thickness = np.array(E), np.array(CF), np.array(TH)
        if len(E) >= 3:
            samples[d.name] = S
    if not samples:
        raise ValueError(f'{base} has no sample folder with at least 3 energy files.')
    fd = FolderData(str(root), samples, notes=notes)
    fd.analysis = _read_extras(root, notes)
    return fd


def _read_extras(root: Path, notes: list) -> dict:
    """Optional: GC factors, group roles and solvent fits from the analysis h5; monitors and
    dropped frames from the per-detector group summaries.  Anything missing is just left out."""
    out: dict = {}
    for h5 in sorted(root.glob('*_analysis.h5')):
        try:
            import h5py
            with h5py.File(h5, 'r') as f:
                nf = f.get('entry/process_03_glassy_carbon_normalization/normalization_factors')
                if nf is not None:
                    out['gc_E'] = nf['energy'][:]
                    out['gc_CF'] = nf['xanos_calibration_factor'][:]
                roles = f.get('entry/task/sample_roles')
                if roles is not None:
                    out['roles'] = {k: int(roles[k][()]) for k in ('gc_group', 'air_group', 'empty_group')
                                    if k in roles}
                cal = f.get('entry/task/calibration')
                if cal is not None:
                    out['monitor_offsets'] = {k: float(cal[k][()]) for k in cal
                                              if k.endswith('monitor_offset')}
                alpha = {}
                outs = f.get('entry/asaxs_outputs')
                if outs is not None:
                    for n in outs:
                        m = outs[n].get('metadata/solvent_scale_per_energy')
                        if m is not None:
                            d = json.loads(m[()].decode() if isinstance(m[()], bytes) else m[()])
                            alpha[n] = np.array([d[k][0] for k in sorted(d, key=int)])
                out['solvent_alpha'] = alpha
            break
        except Exception as e:
            notes.append(f'{h5.name}: {e}')
    for det in ('Pil300K', 'Eig1M'):
        f = root / det / 'group_summary.csv'
        if f.exists():
            try:
                with open(f) as fh:
                    rows = list(csv.DictReader(fh))
                out.setdefault('groups', {})[det] = [
                    dict(energy=int(r['energy_index']), group=int(r['group_index']),
                         E=float(r['energy_kev']), mon=float(r['avg_monitor_value']),
                         kept=int(r['kept_count']), dropped=int(r['dropped_count']),
                         frames=int(r['frame_count'])) for r in rows]
            except Exception as e:
                notes.append(f'{f}: {e}')
    return out


# ───────────────────────────── binning and normalisation ─────────────────────────────
def binned_curves(S: SampleSet, q_lo: float, q_hi: float, nbins: int = 40):
    """All energies on one log-q grid.  Returns qb, Ib, sb (nE x nb); bins missing anywhere dropped.

    Each bin value is a straight-line fit of log I against log q inside the bin, evaluated at the bin
    centre.  A plain mean would depend on where the points of each energy happen to fall in a bin
    (the q grid differs slightly between energies) and fake an energy dependence where I(q) is steep."""
    qg = np.geomspace(q_lo, q_hi, nbins)
    edges = np.r_[qg[0] / 1.07, np.sqrt(qg[1:] * qg[:-1]), qg[-1] * 1.07]
    nE = len(S.E)
    Ib = np.full((nE, nbins), np.nan)
    sb = np.full((nE, nbins), np.nan)
    for k in range(nE):
        q, I, s = S.q[k], S.I[k], S.sigma[k]
        idx = np.digitize(q, edges) - 1
        for i in range(nbins):
            m = (idx == i) & (I > 0) & (s > 0)
            if m.sum() < 3:
                continue
            x, y = np.log(q[m]), np.log(I[m])
            w = 1.0 / np.maximum(s[m] / I[m], 1e-6) ** 2
            xbar = (w * x).sum() / w.sum()
            ybar = (w * y).sum() / w.sum()
            sxx = (w * (x - xbar) ** 2).sum()
            b = (w * (x - xbar) * (y - ybar)).sum() / sxx if sxx > 0 else 0.0
            xc = np.log(qg[i])
            Ib[k, i] = np.exp(ybar + b * (xc - xbar))
            var = 1.0 / w.sum() + ((xc - xbar) ** 2 / sxx if sxx > 0 else 0.0)
            sb[k, i] = Ib[k, i] * np.sqrt(var)
    good = np.all(np.isfinite(Ib) & np.isfinite(sb) & (sb > 0), axis=0)
    return qg[good], Ib[:, good], sb[:, good]


def match_scales(qb, Ib, sb, band: tuple[float, float]):
    """Divide each energy by its own overall scale: the median, over the q bins of `band`, of the
    ratio to the median curve.  Deliberately not inverse-variance weighted: the statistical errors
    are tiny, so weighting would let one low-q bin (where systematics live) set the scale.
    Returns In, sn, scale (nE)."""
    m = (qb >= band[0]) & (qb <= band[1])
    if m.sum() < 2:
        raise ValueError(f'Normalisation band {band[0]:g}-{band[1]:g} Å⁻¹ holds fewer than 2 q bins.')
    ref = np.median(Ib[:, m], axis=0)
    scale = np.median(Ib[:, m] / ref, axis=1)
    scale = scale / np.median(scale)
    return Ib / scale[:, None], sb / scale[:, None], scale


# ───────────────────────────── the statistical test ─────────────────────────────
def f_prime(Z: int, E_keV, dE_eV: float = 0.0) -> np.ndarray:
    """f' at the measured energies; dE_eV = measured − tabulated edge, so f' is taken at E − dE."""
    from ..anomalous_tab import _fp_fpp
    E = np.atleast_1d(np.asarray(E_keV, float)) - dE_eV / 1000.0
    return _fp_fpp(int(Z), E)[0]


@dataclass
class TestResult:
    qb: np.ndarray
    D: np.ndarray               # nE x nq  shape change  I/Iref - 1
    sD: np.ndarray              # same shape, statistical error (floor added in `w`)
    a: np.ndarray               # slope dD/df' per q
    sa: np.ndarray
    significance: np.ndarray    # a/sa
    T: float                    # pooled statistic  sum (a/sa)^2
    p_value: float
    n_perm: int
    a_band: float               # weighted mean slope in the effect band
    sa_band: float
    delta_fp: float             # f'max - f'min of the scan
    effect: float               # a_band * delta_fp  (relative intensity change over the scan)
    sd_effect: float            # width of the permutation null of `effect` (includes correlated systematics)
    sd_effect_stat: float       # same from the per-bin errors alone (independent bins)
    frac_explained: float       # share of the energy-dependent shape variance explained by f'
    sv: np.ndarray              # singular values of the whitened matrix
    sv_null95: np.ndarray
    n_components: int           # singular values above the null 95th percentile
    ref: np.ndarray             # reference curve
    floor: float
    fp: np.ndarray


def resonance_test(qb, In, sn, fp, floor: float = 0.0, band=(0.01, 0.07), n_perm: int = 4000,
                   seed: int = 1) -> TestResult:
    rng = np.random.default_rng(seed)
    nE, nq = In.shape
    wref = 1.0 / sn ** 2
    ref = (wref * In).sum(0) / wref.sum(0)
    D = In / ref - 1.0
    sD = np.sqrt((sn / ref) ** 2)                       # statistical
    floor_eff = max(float(floor), MIN_FLOOR)        # statistical errors alone are unrealistically small
    W = 1.0 / (sD ** 2 + floor_eff ** 2)
    x = np.asarray(fp, float)

    def stats(X):
        Sw = W.sum(0)[:, None]
        Swx = W.T @ X
        Swxx = W.T @ X ** 2
        SwD = (W * D).sum(0)[:, None]
        SwxD = (W * D).T @ X
        num = SwxD - Swx * SwD / Sw
        den = Swxx - Swx ** 2 / Sw
        return num, den

    num, den = stats(x[:, None])
    a = (num / den)[:, 0]
    sa = 1.0 / np.sqrt(den[:, 0])
    T = float(np.sum(num[:, 0] ** 2 / den[:, 0]))
    P = np.stack([rng.permutation(x) for _ in range(n_perm)], axis=1)
    nump, denp = stats(P)
    Tp = np.sum(nump ** 2 / denp, axis=0)
    p = float((1 + np.sum(Tp >= T)) / (n_perm + 1))

    m = (qb >= band[0]) & (qb <= band[1])
    if m.sum() == 0:
        m = np.ones_like(qb, bool)
    wa = 1.0 / sa[m] ** 2
    a_band = float((wa * a[m]).sum() / wa.sum())
    sa_band = float(1.0 / np.sqrt(wa.sum()))
    dfp = float(x.max() - x.min())
    # spread of the same band-averaged slope when energies are shuffled: the honest error bar,
    # because neighbouring q bins share their systematics (the independent-bin error is too small)
    ap = nump / denp
    a_band_perm = (wa[:, None] * ap[m]).sum(0) / wa.sum()
    sd_null = float(np.std(a_band_perm))
    tot_var = float(np.sum(W * (D - (W * D).sum(0) / W.sum(0)) ** 2))
    frac = float(np.sum(num[:, 0] ** 2 / den[:, 0]) / tot_var) if tot_var > 0 else 0.0

    # SVD of the whitened, per-q-centred matrix vs. a Gaussian null with the same centring
    Z = (D - (W * D).sum(0) / W.sum(0)) * np.sqrt(W)
    sv = np.linalg.svd(Z, compute_uv=False)
    nul = np.empty((200, len(sv)))
    for i in range(200):
        G = rng.standard_normal((nE, nq))
        G -= G.mean(0)
        nul[i] = np.linalg.svd(G, compute_uv=False)
    null95 = np.percentile(nul, 95, axis=0)
    k = max(1, nE - 1)                                   # centring removes one component
    ncomp = int(np.sum(sv[:k] > null95[:k]))
    return TestResult(qb, D, sD, a, sa, a / sa, T, p, n_perm, a_band, sa_band, dfp,
                      a_band * dfp, sd_null * dfp, sa_band * dfp, frac, sv, null95, ncomp, ref, floor, x)


def reproducibility_floor(E, In, sn, tol_eV: float = 2.0, band=(0.005, 0.1), qb=None):
    """Shape-only difference between repeated energies (|dE| < tol).  Returns (floor, n_pairs):
    floor = rms systematic relative error of one curve, with the statistical part removed;
    (None, 0) when no energy was repeated."""
    E = np.asarray(E)
    pairs = [(i, j) for i in range(len(E)) for j in range(i + 1, len(E))
             if abs(E[i] - E[j]) * 1000 < tol_eV]
    if not pairs:
        return None, 0
    m = np.ones(In.shape[1], bool) if qb is None else (qb >= band[0]) & (qb <= band[1])
    tot, stat = [], []
    for i, j in pairs:
        r = In[i, m] / In[j, m]
        r = r / np.median(r) - 1.0
        tot.append(np.mean(r ** 2))
        stat.append(np.mean((sn[i, m] / In[i, m]) ** 2 + (sn[j, m] / In[j, m]) ** 2))
    excess = max(0.0, float(np.mean(tot) - np.mean(stat))) / 2.0
    return float(np.sqrt(excess)), len(pairs)


# ───────────────────────────── sample model / prediction ─────────────────────────────
@dataclass
class SampleModel:
    core_density: float = 2.0         # g/cc
    core_e_per_g: float = 30 / 60.08  # mol electrons per gram
    diameter_nm: float = 100.0
    wt_percent: float = 1.0           # particles, g per 100 g
    resonant_uM: float = 100.0        # resonant atoms
    solvent_rho_e: float = WATER_RHO_E
    custom_rho_e: float | None = None  # overrides the core electron density

    @property
    def core_rho_e(self) -> float:
        if self.custom_rho_e is not None:
            return self.custom_rho_e
        return self.core_density * self.core_e_per_g * _N_A * 1e-24

    def n_res_per_particle(self) -> float:
        V_cc = 4 / 3 * np.pi * (self.diameter_nm * 1e-7 / 2) ** 3
        mass_conc = self.wt_percent * 10.0                      # g/L
        n_particles = mass_conc / (self.core_density * V_cc)    # per L
        return self.resonant_uM * 1e-6 * _N_A / n_particles

    def particle_volume_A3(self) -> float:
        return 4 / 3 * np.pi * (self.diameter_nm * 10 / 2) ** 3


def predicted_slope(model: SampleModel, Z: int) -> tuple[float, float]:
    """d ln I / d f'  at low q (resonant atoms in phase with the core) and the core amplitude.
    I ~ (A0 + N f')^2, A0 = (rho_core - rho_solvent) V + N Z.  Returns (slope, A0/N)."""
    N = model.n_res_per_particle()
    A0 = (model.core_rho_e - model.solvent_rho_e) * model.particle_volume_A3() + N * Z
    if abs(A0) < 1e-9:
        return float('inf'), 0.0
    return 2.0 * N / A0, A0 / N


# ───────────────────────────── energy sampling advice ─────────────────────────────
def suggest_energies(Z: int, edge_keV: float, n: int = 8, ref_below_eV: float = 300.0,
                     above_eV: float = 30.0, dE_eV: float = 0.0) -> np.ndarray:
    """Energies (keV) giving evenly spaced f' between the far-below reference and the white line,
    plus one point above the edge.  Dense near the edge automatically because f' changes fastest there.
    ``edge_keV`` is the edge on the measured energy scale (tabulated + offset); ``dE_eV`` the offset."""
    Eg = edge_keV + np.linspace(-ref_below_eV, above_eV, 1500) / 1000.0
    fp = f_prime(Z, Eg, dE_eV)
    below = Eg <= edge_keV + 0.0005
    i_min = int(np.argmin(np.where(below, fp, np.inf)))     # most negative f' (white line)
    seg_E, seg_f = Eg[:i_min + 1], fp[:i_min + 1]
    targets = np.linspace(seg_f[0], seg_f[-1], n - 1)
    E_pick = [float(seg_E[int(np.argmin(np.abs(seg_f - t)))]) for t in targets]
    E_pick.append(float(edge_keV + above_eV / 1000.0))
    return np.unique(np.round(E_pick, 4))


# ───────────────────────────── findings ─────────────────────────────
@dataclass
class Finding:
    level: str          # 'bad' | 'warn' | 'ok' | 'info'
    title: str
    detail: str
    advice: str = ''


def diagnose(S: SampleSet, res: TestResult, Z: int, edge_keV: float, floor, n_pairs: int,
             scale: np.ndarray, model: SampleModel | None, extras: dict, band,
             band_norm=(0.01, 0.04)) -> tuple[str, list[Finding]]:
    F: list[Finding] = []
    E = S.E
    fp = res.fp
    detectable = res.p_value < 0.01 and abs(res.effect) > 2.0 * res.sd_effect

    # 1. the headline numbers
    F.append(Finding(
        'ok' if detectable else 'bad',
        'Resonant signal ' + ('detected' if detectable else 'NOT detected'),
        f'Over this scan (Δf\' = {res.delta_fp:.1f} e) the intensity at q = {band[0]:g}-{band[1]:g} Å⁻¹ '
        f'changes by {res.effect * 100:+.2f} % relative to the f\'-independent curve, with a noise '
        f'(shuffled-energy) width of ±{res.sd_effect * 100:.2f} % ({abs(res.effect) / max(res.sd_effect, 1e-12):.1f} σ; '
        f'independent-bin error alone would be ±{res.sd_effect_stat * 100:.2f} %).  Pooled permutation p-value of '
        f'f\'-correlated shape change over all q: {res.p_value:.4f} (n = {res.n_perm}).  '
        f'Only {res.frac_explained * 100:.0f} % of the energy-dependent shape variance follows f\'; '
        f'{res.n_components} SVD component(s) rise above the noise model.',
        'Detected: fit it with the decomposition tab.' if detectable else
        ('The shape does change with energy, but not with f\' (drift or normalisation, not resonance).'
         if res.n_components >= 2 and res.frac_explained < 0.3 else '')))

    # 2. energy coverage
    d_edge = np.abs(E - edge_keV) * 1000
    n10, n30 = int((d_edge < 10).sum()), int((d_edge < 30).sum())
    span = float(fp.max() - fp.min())
    srt = np.sort(fp)
    gap = float(np.max(np.diff(srt))) if len(srt) > 1 else span
    if span < 5 or n30 < 3:
        F.append(Finding('bad', 'Too little f′ contrast sampled',
                         f'f′ spans only {span:.1f} e; {n30} energies within 30 eV of the edge '
                         f'({n10} within 10 eV).', 'Add energies where |f′| is largest: ' +
                         ', '.join(f'{e:.4f}' for e in suggest_energies(Z, edge_keV)) + ' keV.'))
    elif gap > 0.4 * span:
        F.append(Finding('warn', 'Gap in f′ coverage', f'Largest f′ gap is {gap:.1f} e of {span:.1f} e.',
                         'Fill the gap, e.g. ' + ', '.join(f'{e:.4f}' for e in suggest_energies(Z, edge_keV)) + ' keV.'))
    else:
        F.append(Finding('ok', 'f′ coverage', f'f′ spans {span:.1f} e with {n30} energies within 30 eV of the edge.'))

    # 3. floor / statistics
    med_stat = float(np.nanmedian(res.sD[:, (res.qb >= band[0]) & (res.qb <= band[1])]))
    if floor is None:
        F.append(Finding('warn', 'No repeated energy: systematic floor unknown',
                         f'Statistical error per q-bin is {med_stat * 100:.2f} %, but no energy was measured '
                         'twice, so reproducibility (drift, normalisation) cannot be separated from noise.',
                         'Repeat at least one energy 2-3 times, not back to back (e.g. start, middle, end of the scan).'))
    else:
        lvl = 'warn' if floor > 2 * med_stat else 'ok'
        F.append(Finding(lvl, 'Reproducibility floor',
                         f'{n_pairs} repeated pair(s): systematic shape error {floor * 100:.2f} % per curve '
                         f'vs statistical {med_stat * 100:.2f} % per q-bin.',
                         ('Systematics dominate: longer exposures will not help.  Use a non-resonant internal '
                          'reference, repeat energies and average, and fix drifts (monitor, sample position).')
                         if lvl == 'warn' else 'Statistics dominate: longer exposure or more repeats help.'))

    # 4. expected signal
    if model is not None:
        slope, a0n = predicted_slope(model, Z)
        pred = slope * res.delta_fp
        sig = res.sd_effect
        ratio = abs(pred) / sig if sig > 0 else np.inf
        lvl = 'ok' if ratio > 3 else ('warn' if ratio > 1 else 'bad')
        txt = (f'Model: {model.n_res_per_particle():.0f} resonant atoms per {model.diameter_nm:g} nm particle, '
               f'core contrast {model.core_rho_e - model.solvent_rho_e:+.3f} e/Å³.  Predicted relative intensity '
               f'change over the scan at low q: {pred * 100:+.2f} %, against a measurement error of '
               f'{sig * 100:.2f} % (predicted/error = {ratio:.1f}).')
        adv = ''
        if ratio <= 3:
            adv = ('The expected effect is too small for this precision.  Options: raise the resonant '
                   'concentration or loading per particle; lower the core contrast (a lighter core such as '
                   'polystyrene, or add glycerol/sucrose to the solvent to partly match it); work at q where the '
                   'resonant shell dominates (near form-factor minima); then, if statistics-limited, count longer.')
        F.append(Finding(lvl, 'Expected signal vs sensitivity', txt, adv))
        if np.isfinite(pred) and abs(pred) > 0 and res.sd_effect > 0:
            meas = res.effect
            if abs(meas - pred) > 3 * res.sd_effect and abs(res.effect) > 2 * res.sd_effect:
                F.append(Finding('warn', 'Measured effect differs from the model',
                                 f'Measured {meas * 100:+.2f} % vs predicted {pred * 100:+.2f} %.',
                                 'Check the sample model (loading, contrast), the resonant edge and whether the '
                                 'resonant atoms are really bound to the particles.'))
        # exposure advice when stat-limited and prediction is a few % of error
        if ratio < 3 and np.isfinite(ratio) and ratio > 0 and (floor is None or floor < med_stat):
            f = (3.0 / ratio) ** 2
            F.append(Finding('info', 'Exposure needed (statistics only)',
                             f'To reach predicted/error = 3 with the current systematics-free noise the counts '
                             f'must grow by ×{f:.0f}.',
                             'Increase frames per energy by that factor, or concentrate the sample.'))

    # 5. normalisation
    cf = S.CF[np.isfinite(S.CF)]
    if len(cf) == len(E):
        mis = float(np.std(np.log(scale * cf)))            # scale*CF is flat if GC and sample agree
        F.append(Finding('warn' if mis > 0.03 else 'ok', 'Sample scale vs GC factor',
                         f'CF varies by {100 * (cf.max() / cf.min() - 1):.0f} % across the scan; the sample\'s own '
                         f'per-energy scale (q band {band_norm[0]:g}-{band_norm[1]:g}) times CF scatters by '
                         f'{100 * mis:.1f} % rms (0 = GC and sample agree).  The test above removes this scale.',
                         'The GC (or the monitor) normalisation and the sample disagree by more than the signal '
                         'you look for: measure air and GC at every energy, check monitor dark counts, and add a '
                         'non-resonant reference sample.' if mis > 0.03 else ''))
    # 6. monitors / frames
    grp = extras.get('groups', {})
    if grp:
        d = sum(r['dropped'] for rows in grp.values() for r in rows)
        t = sum(r['frames'] for rows in grp.values() for r in rows)
        if t and d / t > 0.03:
            F.append(Finding('warn', 'Many frames rejected', f'{d} of {t} frames ({100 * d / t:.1f} %) were dropped.',
                             'Check beam stability and the rejection threshold.'))
    offs = extras.get('monitor_offsets')
    if offs and all(v == 0.0 for v in offs.values()):
        F.append(Finding('info', 'Monitor offsets are zero in the reduction',
                         'Both detector monitor offsets are 0; if the monitor has a dark current this biases low-'
                         'transmission groups, especially at the lowest monitor counts.',
                         'Measure the monitor dark (shutter closed) and enter it in the reduction.'))
    al = extras.get('solvent_alpha', {}).get(S.name)
    if al is not None and len(al) > 2 and np.std(al) / np.mean(al) > 0.03:
        F.append(Finding('warn', 'Solvent subtraction factor varies with energy',
                         f'Fitted solvent scale ranges {al.min():.2f}-{al.max():.2f} '
                         f'({100 * np.std(al) / np.mean(al):.1f} % scatter).',
                         'Fix the solvent scale to one value for all energies, or use a q range where the solvent is '
                         'negligible.'))
    verdict = ('A resonant signal is detectable in these data.' if detectable else
               'No detectable resonant signal.  See the findings below for the likely reasons and what to recollect.')
    return verdict, F


# ───────────────────────────── cross-sample check ─────────────────────────────
def cross_sample_check(fd: FolderData, Z: int, q_range, norm_band, sel_name: str, n_perm: int = 500,
                       dE_eV: float = 0.0):
    """Run the test on every sample.  Where the selected sample shows a strong f'-correlated shape
    change (|a/σ| > 5), compare the slope in all samples: the same slope at different resonant loadings
    (or in a sample without resonant atoms) means the change is instrumental, not resonant.
    Returns a Finding or None."""
    slopes, sigs, qref = {}, {}, None
    for name, S in fd.samples.items():
        try:
            qb, Ib, sb = binned_curves(S, q_range[0] * 0.99, q_range[1] * 1.01, 40)
            m = (qb >= q_range[0]) & (qb <= q_range[1])
            qb, Ib, sb = qb[m], Ib[:, m], sb[:, m]
            In, sn, _ = match_scales(qb, Ib, sb, norm_band)
            fl, _ = reproducibility_floor(S.E, In, sn, qb=qb)
            r = resonance_test(qb, In, sn, f_prime(Z, S.E, dE_eV), floor=fl or 0.0, n_perm=n_perm)
        except Exception:
            continue
        slopes[name], sigs[name] = r.a, r.significance
        if name == sel_name:
            qref = qb
    if sel_name not in slopes or len(slopes) < 3:
        return None
    sel = sigs[sel_name]
    hot = [i for i in range(len(sel)) if abs(sel[i]) > 5 and all(len(v) == len(sel) for v in sigs.values())]
    if not hot:
        return None
    i = max(hot, key=lambda k: abs(sel[k]))
    vals = np.array([slopes[n][i] for n in slopes if len(slopes[n]) == len(sel)])
    spread = float(np.std(vals) / abs(np.mean(vals))) if np.mean(vals) != 0 else np.inf
    txt = (f'The strongest f\'-correlated change is at q = {qref[i]:.4f} Å⁻¹ ({sel[i]:+.0f} σ).  Its slope in the '
           f'{len(vals)} samples is {", ".join(f"{100 * v:+.2f}" for v in vals)} %/e.')
    if spread < 0.25:
        return Finding('warn', 'Same f′-correlated change in all samples → instrumental',
                       txt + '  A resonant signal must scale with the amount of resonant atoms; this one does not.',
                       'Probably beam position / beamstop shadow / parasitic scattering that moves with energy. '
                       'Exclude these q bins, and record the direct-beam position at every energy.')
    return Finding('info', 'Strongest change differs between samples', txt +
                   '  The slopes differ between samples: compare them with the resonant loading of each.')


# ───────────────────────────── corrected data for the Data tab ─────────────────────────────
SCALE_MODES = {
    'match': 'Match in the scale band (removes the energy dependence)',
    'cf':    'GC factor CF only (as exported)',
    'none':  'No scale correction',
}


def corrected_datasets(S: SampleSet, scale: np.ndarray | None, mode: str = 'match') -> list[dict]:
    """Full curves of one sample as Data-tab datasets, I -> I * CF_E / thickness.

    mode 'match': CF_E = C / scale_E, i.e. every energy is divided by its own scale found in the
                  signal-free band, and put on an absolute scale by C = median(CF * scale)
                  (C = 1 when the files carry no CF);
    mode 'cf'   : CF_E from the file headers (the GC normalisation alone);
    mode 'none' : CF_E = 1.
    The dataset keeps CF and Thickness, so the Data tab can still edit them or reload from a saved list."""
    n = len(S.E)
    th = np.where(np.isfinite(S.thickness) & (S.thickness > 0), S.thickness, 1.0)
    cf = np.where(np.isfinite(S.CF) & (S.CF > 0), S.CF, np.nan)
    if mode == 'match':
        if scale is None:
            raise ValueError('scale factors are needed for mode "match"')
        C = float(np.nanmedian(cf * scale)) if np.isfinite(cf).any() else 1.0
        cfe = C / np.asarray(scale, float)
    elif mode == 'cf':
        cfe = np.where(np.isfinite(cf), cf, 1.0)
    else:
        cfe = np.ones(n)
    out = []
    for k in range(n):
        f = cfe[k] / th[k]
        q, I, sg = S.q[k], S.I[k] * f, S.sigma[k] * f
        m = (q > 0) & (I > 0) & (sg > 0)
        out.append(dict(q=q[m], I=I[m], sigma=sg[m], energy=float(S.E[k]),
                        path=S.files[k] if k < len(S.files) else S.path, time=None,
                        CF=float(cfe[k]), Thickness=float(th[k]), meta_found=['CF', 'Thickness']))
    return out
