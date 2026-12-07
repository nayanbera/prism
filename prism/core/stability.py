"""Beam-damage / time-evolution check from repeated SAXS frames at the same energy.

Frames taken at one energy must be statistically identical apart from counting
noise.  A systematic change with exposure (radiation damage, aggregation, bubbles,
sample loss, beam drift) is an artefact that would be read as energy dependence in
the ASAXS decomposition.

For every group of frames at the same energy (within ``energy_tol_keV``):

  1. Frames are ordered by acquisition TIME if every frame has one, otherwise by
     FRAME NUMBER (order in the file / natural order of the file names).
  2. All curves are rebinned onto common log-spaced q bins (inverse-variance
     weighted), which also decorrelates neighbouring detector bins.
  3. Frame vs reference (the mean of the first few frames; leave-one-out for the
     reference frames themselves):  reduced chi^2 and its p-value; ratio to the
     reference in a low / mid / high q band.
  4. Trend: weighted linear fit of every band ratio against time (the slope error is
     inflated if the points scatter more than their error bars), and a Spearman test
     of chi^2 against time.
  5. Block comparison: block means vs the previous block and vs the first block.
  6. Model-free correlation (does not depend on the error bars):
        delta(q, t) = I(q, t) / <I>_others(q) - 1
     * C(t1, t2): cosine similarity of the error-normalised deviations z(., t1), z(., t2).  Noise gives ~1 on
       the diagonal and ~0 elsewhere; a drift or damage gives block/ramp structure.
     * the mean lag-1 C, tested against shuffled frame orders (permutation p-value);
     * the lag-1 autocorrelation of delta(q, .) in every q bin.
     * z(q, t) = (I - <I>_others) / sigma, for a q-t map.

Limits: the chi^2 test is only as good as the error bars (``rescale_sigma``, on by
by default, scales sigma so the early frames have chi^2_red = 1 and reports the factor); the frame number is not a dose (equal exposure per frame
is assumed when there are no time stamps).
"""

from __future__ import annotations

import os
import re

import numpy as np
from scipy import stats


# ── time / ordering ───────────────────────────────────────────────────────────

def parse_time(v) -> float | None:
    """Seconds (epoch or any monotonic float) from a number or an ISO-8601 string."""
    if v is None:
        return None
    if isinstance(v, bytes):
        v = v.decode(errors='replace')
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            pass
        from datetime import datetime
        try:
            return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
        except ValueError:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def order_group(datasets, idx):
    """Indices of one group in acquisition order -> (ordered idx, t, axis label)."""
    times = [parse_time(datasets[i].get('time')) for i in idx]
    if all(t is not None for t in times):
        o = np.argsort(times, kind='stable')
        t = np.asarray(times, float)[o]
        return [idx[k] for k in o], t - t[0], 'time (s)'
    key = [(_natural(os.path.basename(str(datasets[i].get('path', '')))),
            datasets[i].get('frame') or 0) for i in idx]
    o = sorted(range(len(idx)), key=lambda k: key[k])
    return [idx[k] for k in o], np.arange(len(idx), dtype=float), 'frame number'


def group_by_energy(energies, tol_keV: float = 0.002):
    """Groups of indices whose energies are within ``tol_keV`` of their neighbour."""
    E = np.asarray(energies, float)
    ok = [i for i in np.argsort(E, kind='stable') if np.isfinite(E[i])]
    groups, cur = [], []
    for i in ok:
        if cur and E[i] - E[cur[-1]] > tol_keV:
            groups.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        groups.append(cur)
    return groups


# ── binning ───────────────────────────────────────────────────────────────────

def rebin(datasets, idx, n_bins: int = 40, q_range=None):
    """Common log-spaced bins; returns (q, I[n,B], S[n,B]) keeping bins valid in all frames."""
    qlo = max(datasets[i]['q'].min() for i in idx)
    qhi = min(datasets[i]['q'].max() for i in idx)
    if q_range is not None:
        qlo, qhi = max(qlo, q_range[0]), min(qhi, q_range[1])
    if not qhi > qlo > 0:
        raise ValueError('frames have no common positive q range')
    edges = np.geomspace(qlo, qhi, n_bins + 1)
    I = np.full((len(idx), n_bins), np.nan)
    S = np.full_like(I, np.nan)
    qc = np.full(n_bins, np.nan)
    for r, i in enumerate(idx):
        d = datasets[i]
        q, y, s = d['q'], d['I'], np.maximum(d['sigma'], 1e-300)
        b = np.clip(np.searchsorted(edges, q, side='right') - 1, 0, n_bins - 1)
        inb = (q >= edges[0]) & (q <= edges[-1])
        w = 1.0 / s ** 2
        sw = np.bincount(b[inb], w[inb], n_bins)
        swy = np.bincount(b[inb], (w * y)[inb], n_bins)
        swq = np.bincount(b[inb], (w * q)[inb], n_bins)
        good = sw > 0
        I[r, good] = swy[good] / sw[good]
        S[r, good] = 1.0 / np.sqrt(sw[good])
        if r == 0:
            qc[good] = swq[good] / sw[good]
    keep = np.all(np.isfinite(I) & (I > 0) & np.isfinite(S), axis=0)
    if keep.sum() < 6:
        raise ValueError('fewer than 6 usable q bins in common')
    return qc[keep], I[:, keep], S[:, keep]


def _wmean(I, S, axis=0):
    w = 1.0 / S ** 2
    sw = w.sum(axis=axis)
    return (w * I).sum(axis=axis) / sw, 1.0 / np.sqrt(sw)


def _band_edges(B):
    return [0, B // 3, 2 * B // 3, B]


def _wfit_slope(t, y, e):
    """Weighted slope, its error (inflated if the scatter exceeds the errors), z."""
    w = 1.0 / e ** 2
    tm = np.sum(w * t) / np.sum(w)
    sxx = np.sum(w * (t - tm) ** 2)
    if sxx <= 0:
        return 0.0, np.inf, 0.0
    slope = np.sum(w * (t - tm) * (y - np.sum(w * y) / np.sum(w))) / sxx
    icpt = np.sum(w * y) / np.sum(w) - slope * tm
    dof = max(len(t) - 2, 1)
    chi = np.sum(w * (y - icpt - slope * t) ** 2) / dof
    err = np.sqrt(1.0 / sxx) * np.sqrt(max(chi, 1.0))
    return float(slope), float(err), float(slope / err)


def _chi2(d, var):
    c = float(np.mean(d ** 2 / var))
    return c, float(stats.chi2.sf(c * len(d), len(d)))


# ── analysis of one group ─────────────────────────────────────────────────────

def analyze_group(q, I, S, t, *, n_ref=None, n_blocks=None, p_flag=1e-3, z_trend=3.0,
                  rescale_sigma=True, n_perm=2000, seed=0):
    """Statistics for time-ordered binned frames I[n,B], S[n,B] at times t[n]."""
    n, B = I.shape
    out = dict(n=n, n_bins=B, q=q, t=t)
    if n < 3:
        out.update(status='too few frames', messages=[f'{n} frame(s): need at least 3'],
                   verdict='n/a')
        return out
    S = S.copy()
    nref = int(n_ref) if n_ref else max(1, min(3, n // 4))
    ref = list(range(nref))

    def chi2_all(S_):
        chi, pv = np.full(n, np.nan), np.full(n, np.nan)
        for k in range(n):
            rs = [j for j in ref if j != k]
            if not rs:
                continue
            Ir, Sr = _wmean(I[rs], S_[rs])
            chi[k], pv[k] = _chi2(I[k] - Ir, S_[k] ** 2 + Sr ** 2)
        return chi, pv

    chi, pv = chi2_all(S)
    scale = 1.0
    msgs = []
    if rescale_sigma:
        base = chi[: max(nref + 1, n // 3)]
        med = float(np.nanmedian(base)) if np.isfinite(base).any() else 1.0
        if med > 1.0:
            scale = float(np.sqrt(med))
            S *= scale
            chi, pv = chi2_all(S)
    med_all = float(np.nanmedian(chi))
    if scale > 1.5:
        msgs.append(f'error bars are underestimated: the scatter between frames is x{scale:.1f} '
                    'larger than sigma (tests use the rescaled sigma)')
    if med_all > 2.0 and not rescale_sigma:
        msgs.append(f'median chi2_red = {med_all:.2f}: the error bars look underestimated '
                    '(or the frames really differ); rely on the trend and correlation tests, '
                    'or use rescale_sigma')

    Iref, Sref = _wmean(I[ref], S[ref])
    edges = _band_edges(B)
    ratio = np.zeros((n, 3))
    ratio_err = np.zeros((n, 3))
    for b in range(3):
        sl = slice(edges[b], edges[b + 1])
        r = I[:, sl] / Iref[sl]
        er = r * np.sqrt((S[:, sl] / I[:, sl]) ** 2 + (Sref[sl] / Iref[sl]) ** 2)
        w = 1.0 / er ** 2
        ratio[:, b] = (w * r).sum(1) / w.sum(1)
        ratio_err[:, b] = 1.0 / np.sqrt(w.sum(1))
    slopes = np.zeros(3)
    slope_err = np.zeros(3)
    slope_z = np.zeros(3)
    for b in range(3):
        slopes[b], slope_err[b], slope_z[b] = _wfit_slope(t, ratio[:, b], ratio_err[:, b])
    span = float(t[-1] - t[0])
    drift = slopes * span                                  # fractional change over the series
    ok = np.isfinite(chi)
    rho, p_rho = (stats.spearmanr(t[ok], chi[ok]) if ok.sum() >= 4 else (np.nan, np.nan))

    flagged = np.isfinite(pv) & (pv < p_flag)
    onset = None
    for k in range(n - 2):
        if flagged[k] and flagged[k + 1] and flagged[k + 2]:
            onset = k
            break

    # blocks
    nb = int(n_blocks) if n_blocks else min(6, n // 3)
    blocks = []
    if nb >= 2:
        parts = np.array_split(np.arange(n), nb)
        bm = [_wmean(I[p], S[p]) for p in parts]
        for j in range(1, nb):
            c_prev, p_prev = _chi2(bm[j][0] - bm[j - 1][0], bm[j][1] ** 2 + bm[j - 1][1] ** 2)
            c_0, p_0 = _chi2(bm[j][0] - bm[0][0], bm[j][1] ** 2 + bm[0][1] ** 2)
            blocks.append(dict(block=j, frames=(int(parts[j][0]), int(parts[j][-1])),
                               chi2_vs_prev=c_prev, p_vs_prev=p_prev,
                               chi2_vs_first=c_0, p_vs_first=p_0))

    # model-free correlation: delta vs the mean of the other frames
    wts = 1.0 / S ** 2
    sumw, sumwi = wts.sum(0), (wts * I).sum(0)
    M_others = (sumwi - wts * I) / (sumw - wts)
    S_others = 1.0 / np.sqrt(sumw - wts)
    delta = I / M_others - 1.0
    zmap = (I - M_others) / np.sqrt(S ** 2 + S_others ** 2)
    nrm = np.linalg.norm(zmap, axis=1)             # precision-weighted (error-normalised) deviations
    nrm[nrm == 0] = 1.0
    C = (zmap @ zmap.T) / np.outer(nrm, nrm)
    lag1 = np.array([C[k, k + 1] for k in range(n - 1)])
    mean_lag1 = float(lag1.mean())
    # permutation null: shuffle the frame order (keeps the shared structure of delta)
    rng = np.random.default_rng(seed)
    null = np.empty(int(n_perm))
    ar = np.arange(n - 1)
    for m in range(len(null)):
        pm = rng.permutation(n)
        null[m] = C[pm[ar], pm[ar + 1]].mean()
    p_lag1 = float((1 + np.sum(null >= mean_lag1)) / (1 + len(null)))
    noise_lag1 = float(null.mean() + 3 * null.std())
    dc = delta - delta.mean(0)
    den = np.sum(dc ** 2, axis=0)
    acf1_q = np.where(den > 0, np.sum(dc[:-1] * dc[1:], axis=0) / np.where(den > 0, den, 1), 0.0)

    messages = list(msgs)
    # isolated single-bin outliers (detector edge / masking glitches), not time evolution
    big = np.abs(zmap) > 6
    isol = [k for k in range(n) if 1 <= big[k].sum() <= 2]
    if isol:
        qs = sorted({round(float(q[j]), 3) for k in isol for j in np.flatnonzero(big[k])})
        messages.append(f'isolated outlier bin(s) in frame position(s) {isol[:8]}'
                        f'{" ..." if len(isol) > 8 else ""} at q = {qs[:4]}: a one-bin glitch '
                        '(detector edge / mask), not time evolution')
    names = ['low-q', 'mid-q', 'high-q']
    drifting = [b for b in range(3) if abs(slope_z[b]) > z_trend]
    for b in drifting:
        messages.append(f'{names[b]} intensity drifts by {drift[b]:+.2%} over the series '
                        f'({slope_z[b]:+.1f} sigma)')
    if np.isfinite(p_rho) and p_rho < 1e-3 and rho > 0:
        messages.append(f'chi2 vs the reference grows with time (Spearman rho = {rho:.2f})')
    correlated = n >= 8 and p_lag1 < 0.005
    if correlated:
        messages.append(f'consecutive frames are more alike than random order '
                        f'(mean lag-1 C = {mean_lag1:.3f}, permutation p = {p_lag1:.3g}): '
                        'systematic evolution')
    if onset is not None:
        messages.append(f'frames depart from the reference from position {onset} on')
    systematic = bool(drifting) or (np.isfinite(p_rho) and p_rho < 1e-3 and rho > 0) \
        or correlated
    if systematic:
        verdict = 'evolving'
    elif flagged.mean() > 0.2:
        verdict = 'scatter > errors'
    else:
        verdict = 'stable'
    if onset is not None and verdict != 'evolving':
        verdict = 'evolving'
    good = ~flagged
    if onset is not None:
        good[onset:] = False
    out.update(chi2_red=chi, p=pv, flagged=flagged, n_ref=nref, onset=onset, good=good,
               ratio=ratio, ratio_err=ratio_err, slope=slopes, slope_err=slope_err,
               slope_z=slope_z, drift=drift, spearman_rho=float(rho), spearman_p=float(p_rho),
               blocks=blocks, C=C, lag1=lag1, mean_lag1=mean_lag1, noise_lag1=noise_lag1, p_lag1=p_lag1,
               acf1_q=acf1_q, zmap=zmap, sigma_scale=scale, median_chi2=med_all,
               band_names=names, isolated=isol, messages=messages, verdict=verdict, status='ok')
    return out


# ── whole data set ────────────────────────────────────────────────────────────

def check(datasets, *, energy_tol_keV: float = 0.002, n_bins: int = 40, q_range=None,
          min_frames: int = 3, **kw) -> dict:
    """Run the check for every energy group.  ``datasets`` need q, I, sigma, energy
    (keV); optional ``time`` (s or ISO string), ``frame``, ``path``.

    Returns ``{'groups': [...]}``; every group has ``energy``, ``indices`` (into
    ``datasets``, time-ordered), ``axis``, ``t`` and the statistics of
    :func:`analyze_group`.
    """
    E = [d.get('energy') if d.get('energy') is not None else np.nan for d in datasets]
    groups = []
    for g in group_by_energy(E, energy_tol_keV):
        if len(g) < min_frames:
            groups.append(dict(energy=float(np.mean([E[i] for i in g])), indices=g, n=len(g),
                               status='too few frames', verdict='n/a',
                               messages=[f'{len(g)} frame(s) at this energy: need at least '
                                         f'{min_frames} to test equivalence'],
                               axis='-', t=np.arange(len(g), dtype=float)))
            continue
        idx, t, axis = order_group(datasets, g)
        res = dict(energy=float(np.mean([E[i] for i in idx])), indices=idx, axis=axis)
        try:
            q, I, S = rebin(datasets, idx, n_bins, q_range)
            res.update(analyze_group(q, I, S, t, **kw))
        except ValueError as ex:
            res.update(n=len(idx), t=t, status='error', verdict='n/a', messages=[str(ex)])
        groups.append(res)
    return dict(groups=groups, energy_tol_keV=energy_tol_keV, n_bins=n_bins)


def summary(result: dict) -> list[dict]:
    """JSON-friendly one-row-per-energy summary."""
    rows = []
    for g in result['groups']:
        rows.append(dict(
            energy_keV=g['energy'], n_frames=g.get('n', len(g['indices'])), axis=g['axis'],
            verdict=g['verdict'], messages=g['messages'],
            median_chi2_red=g.get('median_chi2'), onset=g.get('onset'),
            n_flagged=int(np.sum(g['flagged'])) if 'flagged' in g else None,
            drift_fraction=None if 'drift' not in g else
            dict(zip(g['band_names'], [float(x) for x in g['drift']])),
            drift_sigma=None if 'slope_z' not in g else
            dict(zip(g['band_names'], [float(x) for x in g['slope_z']])),
            mean_lag1_correlation=g.get('mean_lag1'), lag1_permutation_p=g.get('p_lag1'),
            sigma_scale=g.get('sigma_scale'),
            good_frames=None if 'good' not in g else
            [int(i) for i, ok in zip(g['indices'], g['good']) if ok],
            bad_frames=None if 'good' not in g else
            [int(i) for i, ok in zip(g['indices'], g['good']) if not ok]))
    return rows
