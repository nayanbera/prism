"""Programmatic API of PRISM — no Qt, no GUI.  Everything the GUI does, scriptable.

    import prism.api as px

    ds   = px.load_datasets(sorted(glob('data/*keV.dat')))
    kk   = px.kk_from_file('Au_foil.dat', 'Au', 'L3', signal='transmission')   # optional
    ds2, info = px.subtract_fluorescence(ds, ['Au L3'], method='plateau', q_range=(0.1, 0.145))
    res  = px.decompose(ds2, [{'element': 'Au', 'edge': 'L3', 'kk': kk}], q_range=(0.003, 0.145))
    px.save_result('run1.npz', res)
    tab  = px.partials_table(res)        # dict of equal-length columns -> pandas.DataFrame(tab)

Conventions: energies in keV (datasets) — the KK/f'/f'' routines take eV internally;
``elements`` are ``'Au L3'`` / ``'Au:L3'`` strings, ``(Z, 'L3')`` tuples or dicts
``{'element': 'Au', 'edge': 'L3', 'kk': KKResult | None}``.  Datasets are the dicts of
``prism.core.io`` (keys q, I, sigma, energy [keV], path).  All results are plain
numpy arrays / dicts, so they stack directly into ML pipelines (use a fixed
``q_range`` and ``n_points`` so every run shares one q grid).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np

from .core import decompose as _dec
from .core import fluor as _fluor
from .core import ift as _ift
from .core import io as _io
from .core import kk as _kk
from .core import kkdb as _kkdb
from .core import design as _design
from .core import edep as _edep
from .core import stability as _stab

KKResult = _kk.KKResult
_SIGNALS = ('transmission', 'fluorescence', 'mu')
_BASELINES = ('scale', 'offset', 'linear')


# ── elements and f'/f'' ───────────────────────────────────────────────────────

def resolve_element(spec) -> dict:
    """Normalise an element spec to {symbol, Z, shell, edge_keV, kk}."""
    import xraydb
    kkres = None
    if isinstance(spec, dict):
        kkres = spec.get('kk')
        if 'Z' in spec:
            Z, shell = int(spec['Z']), spec['shell']
        else:
            Z, shell = int(xraydb.atomic_number(spec['element'])), spec['edge']
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        Z, shell = spec
        Z = int(xraydb.atomic_number(Z)) if isinstance(Z, str) else int(Z)
    elif isinstance(spec, str):
        parts = spec.replace(':', ' ').replace('-', ' ').split()
        if len(parts) != 2:
            raise ValueError(f"cannot parse element spec {spec!r}; use e.g. 'Au L3'")
        Z, shell = int(xraydb.atomic_number(parts[0].capitalize())), parts[1]
    else:
        raise TypeError(f'unsupported element spec: {spec!r}')
    shell = shell.strip().upper()
    edge = _kk.edge_energy_eV(Z, shell)
    if edge <= 0:
        raise ValueError(f'no {shell} edge for Z={Z}')
    if kkres is not None and (kkres.Z != Z or kkres.shell != shell):
        raise ValueError(f'KK result is for Z={kkres.Z} {kkres.shell}, not {Z} {shell}')
    return dict(symbol=xraydb.atomic_symbol(Z), Z=Z, shell=shell, edge_keV=edge / 1000.0, kk=kkres)


def edge_energy_keV(element: str, edge: str) -> float:
    return resolve_element((element, edge))['edge_keV']


def fp_fpp(spec, energies_keV) -> tuple[np.ndarray, np.ndarray]:
    """(f', f'') of an element at the given energies: KK result if the spec has one, else tabulated."""
    el = resolve_element(spec)
    E = np.atleast_1d(np.asarray(energies_keV, dtype=float))
    if el['kk'] is not None:
        return el['kk'].evaluate(E * 1000.0)
    return _kk.tabulated(el['Z'], E * 1000.0)


# ── data ──────────────────────────────────────────────────────────────────────

def load_datasets(paths, energies=None) -> list[dict]:
    """Load I(q) files (text or NXcanSAS); energy from header/filename unless given (keV)."""
    paths = [str(p) for p in paths]
    if energies is not None and len(energies) != len(paths):
        raise ValueError('energies must match paths')
    out = []
    for i, p in enumerate(paths):
        for ds in _io.load_many(p, None if energies is None else float(energies[i])):
            if ds['energy'] is None:
                raise ValueError(f'{Path(p).name}: no energy found in header/filename; pass energies=')
            out.append(ds)
    return sorted(out, key=lambda d: d['energy'])


def common_grid(datasets, q_min=None, q_max=None, n_points=None):
    """(q, I[NE, NQ], sigma[NE, NQ]) on a common q grid, energy-sorted."""
    ds = sorted((d for d in datasets if d.get('energy') is not None), key=lambda d: d['energy'])
    return _io.interpolate_to_common_q(ds, q_min, q_max, n_points)


# ── Kramers-Kronig f'/f'' from a measured edge ────────────────────────────────

def kk_from_arrays(E, signal_a, signal_b=None, element: str = '', edge: str = '', *,
                   signal: str = 'transmission', energy_units: str = 'eV', dE_eV: float = 0.0,
                   baseline: str = 'offset', pre_win=None, post_win=None, taper_eV: float = 15.0,
                   smooth_pts: int = 1, edge_zone_eV: float = 50.0, source: str = '') -> KKResult:
    """KK estimate from arrays.  transmission: a=I0, b=I;  fluorescence: a=If, b=I0;  mu: a=mu."""
    if signal not in _SIGNALS:
        raise ValueError(f'signal must be one of {_SIGNALS}')
    el = resolve_element((element, edge))
    E = np.asarray(E, dtype=float) * (1000.0 if energy_units == 'keV' else 1.0)
    a = np.asarray(signal_a, dtype=float)
    if signal == 'transmission':
        mu = _kk.mu_from_transmission(a, signal_b)
    elif signal == 'fluorescence':
        mu = _kk.mu_from_fluorescence(a, signal_b)
    else:
        mu = a
    return _kk.estimate(E, mu, el['Z'], el['shell'], dE_eV=dE_eV, pre_win=pre_win, post_win=post_win,
                        baseline=baseline, taper_eV=taper_eV, smooth_pts=smooth_pts,
                        edge_zone_eV=edge_zone_eV, source=source)


def kk_from_file(path, element: str, edge: str, *, signal: str = 'transmission',
                 columns=(0, 1, 2), energy_units: str = 'auto', **kw) -> KKResult:
    """KK estimate from a text file.  ``columns`` = (energy, a[, b]) zero-based; extra kwargs
    as in kk_from_arrays (dE_eV, baseline, pre_win, post_win, taper_eV, smooth_pts, edge_zone_eV)."""
    data, _names = _kk.read_columns(str(path))
    ie, ia = columns[0], columns[1]
    ib = columns[2] if len(columns) > 2 else None
    if energy_units == 'auto':
        energy_units = 'keV' if np.nanmedian(data[:, ie]) < 200 else 'eV'
    b = None if ib is None else data[:, ib]
    return kk_from_arrays(data[:, ie], data[:, ia], b, element, edge, signal=signal,
                          energy_units=energy_units, source=os.path.basename(str(path)), **kw)


def kk_from_state(state: dict) -> KKResult:
    """Recompute a KK result from a saved f'/f'' database state (same as the GUI tab)."""
    d = np.asarray(state['data'], dtype=float)
    sig = _SIGNALS[int(state['signal'])]
    E = d[:, int(state['col_e'])] * (1000.0 if int(state['units']) == 1 else 1.0)
    a = d[:, int(state['col_a'])]
    if sig == 'transmission':
        mu = _kk.mu_from_transmission(a, d[:, int(state['col_b'])])
    elif sig == 'fluorescence':
        mu = _kk.mu_from_fluorescence(a, d[:, int(state['col_b'])])
    else:
        mu = a
    return _kk.estimate(E, mu, int(state['Z']), state['shell'], dE_eV=state['dE'],
                        pre_win=tuple(state['pre']), post_win=tuple(state['post']),
                        baseline=_BASELINES[int(state['baseline'])], taper_eV=state['taper'],
                        smooth_pts=int(state['smooth']), edge_zone_eV=state['zone'],
                        source=state.get('path', ''))


def kk_db_entries(directory: str | None = None) -> list[dict]:
    """Saved f'/f'' calculations (newest first): name, Z, shell, saved, summary, path."""
    return _kkdb.list_entries(directory)


def kk_from_db(name_or_path: str, element: str | None = None, edge: str | None = None,
               directory: str | None = None) -> KKResult:
    """Load a saved calculation by file path or by entry name (newest match; optionally
    restricted to an element/edge)."""
    if os.path.isfile(str(name_or_path)):
        return kk_from_state(_kkdb.load(str(name_or_path))['state'])
    want = None if element is None else resolve_element((element, edge))
    for e in _kkdb.list_entries(directory):
        if e['name'] == name_or_path and (want is None or (e['Z'], e['shell']) == (want['Z'], want['shell'])):
            return kk_from_state(_kkdb.load(e['path'])['state'])
    raise KeyError(f'no saved f\'/f\'\' calculation named {name_or_path!r}')


def save_kk_table(path, result: KKResult, n: int = 600) -> None:
    """Write E(eV), f', f'' (KK) and the tabulated values over the usable scan range."""
    E = np.linspace(result.nodes_eV[0], result.nodes_eV[-1], n)
    fp, fpp = result.evaluate(E)
    fp_t, fpp_t = _kk.tabulated(result.Z, E)
    np.savetxt(path, np.column_stack([E, fp, fpp, fp_t, fpp_t]), fmt='%.6f',
               header="E_eV fprime_KK fdoubleprime_KK fprime_table fdoubleprime_table")


# ── fluorescence background ───────────────────────────────────────────────────

def subtract_fluorescence(datasets, elements, *, method: str = 'plateau', q_range=(0.1, 0.145),
                          xrf: dict | None = None, element_index: int = 0):
    """Return (new_datasets, info) with the energy-dependent fluorescence offset removed.

    method 'plateau'    : plateau(E) − plateau(base energy)                      [original]
           'xrf'        : κ·s(E) + c model, s from ``xrf`` = {'energy_keV','signal'[,'i0']}
           'absorption' : same model with s = f''(E)/E of elements[element_index]
    Inputs are not modified; copies carry 'I_raw' and 'fluor_shift'.
    """
    specs = [resolve_element(e) for e in elements]
    ds = [copy.deepcopy(d) for d in datasets]
    E = np.array([d['energy'] if d['energy'] is not None else np.nan for d in ds])
    qlo, qhi = sorted(q_range)
    be = _fluor.plateau_levels([d['q'] for d in ds], [d.get('I_raw', d['I']) for d in ds], qlo, qhi)
    edges = [s['edge_keV'] for s in specs]
    info = dict(method=method, q_range=[qlo, qhi], plateau=be.tolist())
    if method == 'plateau':
        shift, base = _fluor.plateau_shift(E, be, edges)
        info['reference_index'] = base
    elif method in ('xrf', 'absorption'):
        if method == 'xrf':
            if not xrf:
                raise ValueError("method='xrf' needs xrf={'energy_keV': ..., 'signal': ...[, 'i0': ...]}")
            s = _fluor.shape_from_xrf(E, xrf['energy_keV'], xrf['signal'], xrf.get('i0'), tol_keV=0.0005)
        else:
            sp = specs[element_index]
            ok = np.isfinite(E)
            fpp = np.full(len(E), np.nan)
            fpp[ok] = fp_fpp(sp if sp['kk'] is not None else (sp['Z'], sp['shell']), E[ok])[1]
            s = _fluor.shape_from_fpp(E, fpp)
        ref = _fluor.choose_reference(E, s, edges)
        fit = _fluor.fit_shape(be, s, ref)
        shift = fit['shift']
        info.update(reference_index=ref, kappa=fit['kappa'], c=fit['c'], rms=fit['rms'],
                    swing=fit['swing'], warnings=fit['warnings'], shape=s.tolist())
    else:
        raise ValueError("method must be 'plateau', 'xrf' or 'absorption'")
    for d, sh in zip(ds, shift):
        if np.isfinite(sh):
            d.setdefault('I_raw', d['I'].copy())
            d['I'] = d['I_raw'] - sh
            d['fluor_shift'] = float(sh)
    info['shift'] = shift.tolist()
    return ds, info


# ── beam damage / time evolution ──────────────────────────────────────────────

def check_stability(datasets, *, energy_tol_keV: float = 0.002, n_bins: int = 40, q_range=None,
                    rescale_sigma: bool = True, n_ref=None, n_blocks=None, p_flag: float = 1e-3,
                    z_trend: float = 3.0) -> dict:
    """Are repeated frames at the same energy statistically equivalent (no beam damage)?

    Frames are ordered by their ``time`` (s or ISO string) when all have one, else by
    frame number / file-name order.  Returns ``{'groups': [...]}``; see
    ``prism.core.stability`` for the statistics.  ``stability_summary`` gives a JSON-able
    table.
    """
    return _stab.check(datasets, energy_tol_keV=energy_tol_keV, n_bins=n_bins, q_range=q_range,
                       rescale_sigma=rescale_sigma, n_ref=n_ref, n_blocks=n_blocks,
                       p_flag=p_flag, z_trend=z_trend)


def stability_summary(result: dict) -> list[dict]:
    return _stab.summary(result)


def check_energy_time(datasets, *, energy_tol_keV: float = 0.002, n_bins: int = 40, q_range=None,
                      rescale_sigma: bool = True, margin: float = 0.01, ref_energy=None) -> dict:
    """Energy dependence versus time evolution in an energy scan (several frames per energy).

    Tests the energy effect against the frame scatter, bounds what a time artefact could
    contribute from the within-energy drift, compares early and late halves of the frames at
    every energy, and checks revisited energies for equivalence (see ``prism.core.edep``).
    """
    return _edep.analyze(datasets, energy_tol_keV=energy_tol_keV, n_bins=n_bins, q_range=q_range,
                         rescale_sigma=rescale_sigma, margin=margin, ref_energy=ref_energy)


def energy_time_summary(result: dict) -> dict:
    return _edep.summary(result)


def split_half_decompose(datasets, elements, *, energy_tol_keV: float = 0.002, q_range=None,
                         n_points=None, rescale_sigma: bool = True, **decompose_kw) -> dict:
    """Decompose the EARLY and the LATE half of the frames at every energy separately.

    Same energies, two different times: if the partial intensities agree, the energy
    dependence is reproducible and not a time artefact.  Returns
    ``{'early': result, 'late': result, 'compare': {...}}``; ``compare`` has, per partial,
    the reduced chi^2 of (early - late) over q, the weighted regression slope late = k*early
    (``mean_ratio``, ~1 if they agree) and z(q).  Needs at least 3 energies with at least 2 frames each.
    """
    ds = [d for d in datasets if d.get('energy') is not None]
    E = np.array([d['energy'] for d in ds], float)
    qmin, qmax = (None, None) if q_range is None else q_range
    q, I, sg = _io.interpolate_to_common_q(ds, qmin, qmax, n_points)
    scale = _edep.sigma_scale(ds, energy_tol_keV=energy_tol_keV) if rescale_sigma else 1.0
    sg = sg * scale
    early, late = [], []
    for g in _stab.group_by_energy(E, energy_tol_keV):
        if len(g) < 2:
            continue
        idx, _, _ = _stab.order_group(ds, g)
        h = len(idx) // 2
        for sel, out, tag in ((idx[:h], early, 'early'), (idx[len(idx) - h:], late, 'late')):
            w = 1.0 / np.maximum(sg[sel], 1e-30) ** 2
            out.append(dict(q=q, I=(w * I[sel]).sum(0) / w.sum(0), sigma=1.0 / np.sqrt(w.sum(0)),
                            energy=float(np.mean(E[sel])), path=tag))
    if len(early) < 3:
        raise ValueError('need at least 3 energies with at least 2 frames each')
    kw = dict(decompose_kw)
    ra = decompose(early, elements, **kw)
    rb = decompose(late, elements, **kw)
    d = ra['partials'] - rb['partials']
    var = ra['errors'] ** 2 + rb['errors'] ** 2
    z = d / np.sqrt(np.maximum(var, 1e-300))
    w = 1.0 / np.maximum(var, 1e-300)
    return dict(early=ra, late=rb, sigma_scale=scale, compare=dict(
        names=ra['names'], chi2_red=np.mean(z ** 2, axis=1),
        mean_ratio=np.array([np.sum(a * b / v) / np.sum(a * a / v) if np.sum(a * a / v) > 0 else np.nan
                             for a, b, v in zip(ra['partials'], rb['partials'], var)]),
        z=z, q=ra['q']))


# ── experiment design ────────────────────────────────────────────────────────

def suggest_energy(datasets, elements, *, e_min=None, e_max=None, step_eV: float = 5.0,
                   exclude_eV: float = 2.0, targets=0.10, frac_ok: float = 0.8,
                   exposure: float = 1.0, dose_boost: float = 0.0, criterion: str = 'variance',
                   q_range=None, n_q: int = 60, initial=None, top: int = 10) -> dict:
    """Which energy to measure next for an unambiguous decomposition (offline design).

    ``datasets``: frames measured so far (may be empty).  ``elements``: as for ``decompose``.
    Candidate energies span [e_min, e_max] keV (default: lowest edge - 300 eV .. highest edge
    + 700 eV) in ``step_eV`` steps, skipping +-``exclude_eV`` around the edges.  Returns the
    ranked candidates, the predicted relative errors of the resonant partials, how many
    frames would be needed, whether ``targets`` (relative error) are met, and damage advice
    (frames flagged by the equivalence check are left out).  ``initial=N`` instead returns N
    well-conditioned starting energies (no data needed).  See ``prism.core.design``.
    """
    specs = [resolve_element(e) for e in elements]
    if not specs:
        raise ValueError('give at least one element')
    edges = [sp['edge_keV'] for sp in specs]
    e_min = min(edges) - 0.3 if e_min is None else e_min
    e_max = max(edges) + 0.7 if e_max is None else e_max

    def fpfpp(E):
        return [fp_fpp(sp if sp['kk'] is not None else (sp['Z'], sp['shell']), E) for sp in specs]

    def fpp(E):
        return fpfpp(E)[0][1]

    if initial:
        return dict(initial_keV=_design.initial_energies(
            fpfpp, int(initial), n_elements=len(specs), e_min=e_min, e_max=e_max, step_eV=step_eV,
            edges_keV=edges, exclude_eV=exclude_eV))
    r = _design.suggest(list(datasets), fpfpp, n_elements=len(specs), e_min=e_min, e_max=e_max,
                        step_eV=step_eV, edges_keV=edges, exclude_eV=exclude_eV, targets=targets,
                        frac_ok=frac_ok, q_range=q_range, n_q=n_q, exposure=exposure,
                        dose_boost=dose_boost, fpp_fn=fpp, criterion=criterion, top=top)
    r['edges_keV'] = edges
    r['elements'] = [dict(symbol=sp['symbol'], Z=sp['Z'], shell=sp['shell'], edge_keV=sp['edge_keV'])
                     for sp in specs]
    r['fpfpp_fn'] = fpfpp
    return r


def suggest_summary(r: dict) -> dict:
    """JSON-friendly part of a ``suggest_energy`` result."""
    if 'initial_keV' in r:
        return dict(initial_keV=r['initial_keV'])
    cur = r['current']
    return dict(
        best_energy_keV=r['best']['energy_keV'], frames_needed=r['frames_needed'], mode=r['mode'],
        criterion=r['criterion'], n_frames_used=r['n_frames'], dropped_frames=r['dropped'],
        targets_met=None if cur is None else cur['met'],
        current_relative_error=None if cur is None else dict(zip(
            cur['names'], [float(x) for x in cur['rel_err_median']])),
        ranked=r['ranked'], messages=r['messages'], advice=r['advice'],
        measured_energies_keV=None if r['measured_keV'] is None else [float(x) for x in r['measured_keV']])


# ── decomposition and IFT ─────────────────────────────────────────────────────

def decompose(datasets, elements, *, q_range=None, n_points=None, method: str = 'WLS',
              nonneg: bool = True, enforce_cs: bool = False, ima: bool = False, beta=None) -> dict:
    """Partial intensities I_MM, I_RiM, I_RiRi (and I_RiRj for several elements) per q.

    Same numerics as tab 3.  One element -> direct per-q fit; several -> global fit with
    per-edge offsets and cross terms (``beta``: optional cross-edge normalisation, element 0 = 1).
    ima=True: Isotropic Monodisperse Approximation, partials forced to I_ij = F_i·F_j so that
    I_RiM² = I_MM·I_RiRi holds exactly (overrides nonneg / enforce_cs).
    Returns dict with q, energies_keV, names, partials[n, NQ], errors[n, NQ], fp/fpp[n_elem, NE],
    condition, intensity/sigma[NE, NQ], chi2_red_q (single element only) and element metadata.
    """
    specs = [resolve_element(e) for e in elements]
    if not specs:
        raise ValueError('give at least one element')
    ds = sorted((d for d in datasets if d.get('energy') is not None), key=lambda d: d['energy'])
    if len(ds) < 3:
        raise ValueError('need at least 3 energies')
    qmin, qmax = (None, None) if q_range is None else q_range
    q, I, sig = _io.interpolate_to_common_q(ds, qmin, qmax, n_points)
    E = np.array([d['energy'] for d in ds])
    fpfpp = [fp_fpp(s if s['kk'] is not None else (s['Z'], s['shell']), E) for s in specs]
    n = len(specs)
    beta_arr = None if beta is None else np.asarray(beta, dtype=float)
    if n > 1:
        groups = _dec.compute_edge_groups_by_energy(
            [{'Z': s['Z'], 'shell': s['shell']} for s in specs], E)
        mr = _dec.decompose_multi_per_edge(q, I, sig, fpfpp, groups, beta=beta_arr, include_cross=True,
                                           method=method, nonneg=nonneg, enforce_cs=enforce_cs, ima=ima)
        chi2 = None
    else:
        mr = _dec.decompose_multi(q, I, sig, fpfpp, method=method, nonneg=nonneg, enforce_cs=enforce_cs, ima=ima)
        model = _dec.build_A_multi(fpfpp) @ mr['partials']
        chi2 = np.sum(((I - model) / np.maximum(sig, 1e-30)) ** 2, axis=0) / max(len(E) - 3, 1)
    return dict(
        q=q, energies_keV=E, names=list(mr['names']), partials=mr['partials'], errors=mr['errors'],
        fp=np.array([f[0] for f in fpfpp]), fpp=np.array([f[1] for f in fpfpp]),
        condition=float(_dec.condition_number_multi(fpfpp, include_cross=n > 1)),
        intensity=I, sigma=sig, chi2_red_q=chi2,
        elements=[dict(symbol=s['symbol'], Z=s['Z'], shell=s['shell'], edge_keV=s['edge_keV'],
                       fpfpp='kk' if s['kk'] is not None else 'tabulated') for s in specs],
        settings=dict(method=method, nonneg=nonneg, enforce_cs=enforce_cs, ima=ima, q_range=[float(q[0]), float(q[-1])],
                      n_points=int(len(q)), beta=None if beta_arr is None else beta_arr.tolist()))


def run_ift(result: dict, dmax: float, *, n_r: int = 200, fit_bg: bool = False) -> dict:
    """p(r) of I_MM, I_R1M and I_R1R1 of a single- or first-element decomposition result."""
    names, P, S = result['names'], result['partials'], result['errors']
    ix = [names.index(k) for k in ('I_MM', 'I_R1M', 'I_R1R1')]
    out = _ift.ift_all(result['q'], P[ix[0]], P[ix[1]], P[ix[2]], dmax, Nr_MM=n_r,
                       sigma_MM=S[ix[0]], sigma_RM=S[ix[1]], sigma_RR=S[ix[2]],
                       fit_bg_MM=fit_bg, fit_bg_RM=fit_bg, fit_bg_RR=fit_bg)
    out['dmax'] = float(dmax)
    return out


# ── tables and files ──────────────────────────────────────────────────────────

def partials_table(result: dict) -> dict:
    """Columns q, <name>, s_<name> ... of equal length (feed to pandas.DataFrame)."""
    t = {'q': np.asarray(result['q'])}
    for i, n in enumerate(result['names']):
        t[n] = result['partials'][i]
        t['s_' + n] = result['errors'][i]
    return t


def _meta_json(res: dict) -> str:
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray) and v is not None}
    return json.dumps(meta, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))


def save_result(path, result: dict) -> None:
    """``.npz``: every array under its key plus ``_meta`` (JSON of the rest);  ``.json``: all as lists."""
    path = str(path)
    if path.endswith('.json'):
        with open(path, 'w') as fh:
            json.dump(result, fh, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
        return
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, _meta=np.array(_meta_json(result)), **arrays)


def load_result(path) -> dict:
    path = str(path)
    if path.endswith('.json'):
        with open(path) as fh:
            res = json.load(fh)
        return {k: (np.asarray(v) if isinstance(v, list) and v and not isinstance(v[0], (dict, str)) else v)
                for k, v in res.items()}
    z = np.load(path, allow_pickle=False)
    res = json.loads(str(z['_meta']))
    for k in z.files:
        if k != '_meta':
            res[k] = z[k]
    res.setdefault('chi2_red_q', None)
    return res
