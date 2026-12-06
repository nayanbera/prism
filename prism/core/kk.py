"""
Kramers-Kronig estimation of f'(E) and f''(E) from a measured absorption edge.

Workflow
--------
1. Turn the measurement into a signal proportional to mu(E)
   (transmission ln(I0/I), fluorescence yield If/I0, or mu(E) directly).
2. f''(E) is proportional to E·mu(E).  The absolute scale (thickness, density,
   detector gain) is unknown, so E·mu is fitted to the tabulated Chantler f''
   in two energy windows well away from the edge (pre-edge and far post-edge),
   together with a smooth background (offset or offset + slope).
3. Inside the measured window f'' is the normalised measurement; it is blended
   back into the tabulated f'' over ``taper_eV`` at each end of the window, so
   the Kramers-Kronig integral

       f'(E) = P(E) + (2/pi) P∫_window e·f''(e) / (E² - e²) de
             = P(E) + (1/pi) [ H(E) + H(-E) ],      H(x) = P∫ f''(e)/(x - e) de

   needs no extrapolation (it is evaluated analytically for piecewise-linear
   f'': no quadrature error, no singularity handling).

   P(E) is the contribution of everything outside the window.  It is smooth,
   and is obtained from the table as  D(E) = f'_tab(E) - KK_window[f''_tab](E).

Why P(E) is interpolated across the edge
----------------------------------------
The Chantler f' and f'' tables are *not* mutually Kramers-Kronig consistent at
the few-eV scale: f'' has a near-vertical step at the edge, but the tabulated
f' has no matching cusp, so D(E) shows a local bump of ~0.5–1.5 electrons within
a few eV of the edge (Au L3, Ru K, Ag K).  Using f'_tab there would carry that
error into the result.  Instead, D(E) is sampled only outside an exclusion zone
around the edge (``edge_zone_eV``), fitted with a low-order polynomial, and that
polynomial is blended in across the zone.  The near-edge shape of f' then comes
from the measured f'' alone.

Everything outside the measured window comes from the tables, so the result is
only as good as the normalisation windows and the energy calibration.  See
``coverage_warnings`` for the scan-range checks.

All energies in this module are in eV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import xraydb
    _HAS_XRAYDB = True
except ImportError:                                   # pragma: no cover
    _HAS_XRAYDB = False

_TINY = 1e-9          # eV; keeps log|x - node| finite when x sits on a node
_ZONE_BLEND_EV = 25.0         # width of the smooth hand-over at the zone boundary
_ZONE_FIT_SPAN_EV = 400.0     # D(E) is fitted over this range outside the zone
_ZONE_MIN_SPAN_EV = 100.0     # minimum data beyond the zone on each side
_ZONE_POLY_DEG = 3


# ── Tabulated values ──────────────────────────────────────────────────────────

def tabulated(Z: int, E_eV) -> tuple[np.ndarray, np.ndarray]:
    """Chantler f' and f'' (electrons) at energies E_eV.  f'' is returned >= 0."""
    if not _HAS_XRAYDB:
        raise RuntimeError('xraydb not installed — run: pip install xraydb')
    E = np.atleast_1d(np.asarray(E_eV, dtype=float))
    f1 = np.asarray(xraydb.f1_chantler(Z, E), dtype=float)
    f2 = np.abs(np.asarray(xraydb.f2_chantler(Z, E), dtype=float))
    return np.atleast_1d(f1), np.atleast_1d(f2)


def edge_energy_eV(Z: int, shell: str) -> float:
    """Tabulated absorption-edge energy in eV (0.0 if unavailable)."""
    if not _HAS_XRAYDB:
        return 0.0
    try:
        return float(xraydb.xray_edge(Z, shell).energy)
    except Exception:
        return 0.0


# ── Hilbert transform of piecewise-linear data ────────────────────────────────

def hilbert_pv(x, nodes, g, chunk: int = 256) -> np.ndarray:
    """P∫ g(e)/(x - e) de  for g piecewise-linear through (nodes, g), zero outside.

    Exact (no quadrature).  ``nodes`` must be strictly increasing.  For one
    linear segment g = alpha + s·e on [a, b]:

        ∫ g/(x - e) de = (alpha + s·x)·(ln|x-a| - ln|x-b|) - s·(b - a)

    When x lies on a node the two adjacent logarithms cancel (g is continuous),
    so the principal value is recovered by clamping |x - node| to a tiny value.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    n = np.asarray(nodes, dtype=float)
    g = np.asarray(g, dtype=float)
    if n.ndim != 1 or len(n) < 2 or len(n) != len(g):
        raise ValueError('nodes and g must be 1-D arrays of equal length >= 2')
    h = np.diff(n)
    if np.any(h <= 0):
        raise ValueError('nodes must be strictly increasing')
    s = np.diff(g) / h
    alpha = g[:-1] - s * n[:-1]
    out = np.empty_like(x)
    for lo in range(0, len(x), chunk):
        xs = x[lo:lo + chunk, None]
        lg = np.log(np.maximum(np.abs(xs - n[None, :]), _TINY))
        seg = (alpha + s * xs) * (lg[:, :-1] - lg[:, 1:]) - s * h
        out[lo:lo + chunk] = seg.sum(axis=1)
    return out


def kk_fp(E_eV, nodes_eV, fpp) -> np.ndarray:
    """(1/π)[H(E)+H(-E)]: f' (electrons) from a piecewise-linear f'' on the nodes."""
    E = np.atleast_1d(np.asarray(E_eV, dtype=float))
    return (hilbert_pv(E, nodes_eV, fpp) + hilbert_pv(-E, nodes_eV, fpp)) / np.pi


def _zone_weight(E, edge_eV: float, zone_eV: float) -> np.ndarray:
    """0 inside |E - edge| < zone, 1 beyond zone + blend, smooth cosine in between."""
    d = np.abs(np.asarray(E, dtype=float) - edge_eV)
    t = np.clip((d - zone_eV) / _ZONE_BLEND_EV, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class KKResult:
    """Output of :func:`estimate`.  Call :meth:`evaluate` for f', f'' at any energy."""
    Z: int
    shell: str
    edge_eV: float
    nodes_eV: np.ndarray          # (shifted) measured energies, strictly increasing
    fpp_meas: np.ndarray          # normalised measured f'' at nodes (untapered)
    fpp_tab: np.ndarray           # tabulated f'' at the nodes
    delta: np.ndarray             # tapered (f''_meas - f''_tab) at nodes
    scale: float
    offset: float
    slope: float
    rms_pre: float                # rms(f''_meas - f''_tab) in the pre-edge window, e
    rms_post: float
    n_pre: int
    n_post: int
    dE_eV: float                  # energy shift applied to the measurement
    taper_eV: float
    baseline: str
    edge_zone_eV: float = 50.0
    zone_poly: np.ndarray | None = None   # polyfit of D(E) vs (E-edge)/1000; None = off
    windows: dict = field(default_factory=dict)       # {'pre': (lo, hi), 'post': (lo, hi)} rel. to edge, eV
    warnings: list = field(default_factory=list)      # [(level, text)]
    source: str = ''

    @property
    def fpp_eff(self) -> np.ndarray:
        """f'' on the nodes as used in the KK integral (measured, faded to table at the ends)."""
        return self.fpp_tab + self.delta

    @property
    def usable_range_eV(self) -> tuple[float, float]:
        """Energy range where f', f'' are trustworthy (measured window minus the taper)."""
        return (float(self.nodes_eV[0] + self.taper_eV),
                float(self.nodes_eV[-1] - self.taper_eV))

    def evaluate(self, E_eV) -> tuple[np.ndarray, np.ndarray]:
        """(f', f'') at E_eV.  Far outside the measured window both equal the tables."""
        E = np.atleast_1d(np.asarray(E_eV, dtype=float))
        f1t, f2t = tabulated(self.Z, E)
        inside = (E >= self.nodes_eV[0]) & (E <= self.nodes_eV[-1])
        fpp = np.where(inside, np.interp(E, self.nodes_eV, self.fpp_eff), f2t)
        fpp = np.maximum(fpp, 0.0)
        # base: table f' plus the Kramers-Kronig image of the f'' change
        fp = f1t + kk_fp(E, self.nodes_eV, self.delta)
        # edge zone: replace the table's inconsistent f' by the smooth polynomial
        # P(E) = poly(E), i.e. add (1-s)·(poly - D) with D = f'_tab - KK[f''_tab]
        if self.zone_poly is not None:
            s = _zone_weight(E, self.edge_eV, self.edge_zone_eV)
            z = s < 1.0
            if z.any():
                D = f1t[z] - kk_fp(E[z], self.nodes_eV, self.fpp_tab)
                poly = np.polyval(self.zone_poly, (E[z] - self.edge_eV) / 1000.0)
                fp[z] += (1.0 - s[z]) * (poly - D)
        return fp, fpp


# ── Input handling ────────────────────────────────────────────────────────────

def read_columns(path: str) -> tuple[np.ndarray, list[str]]:
    """Read a whitespace/comma-separated numeric text file.

    Returns (data[n_rows, n_cols], column_names).  Lines that are not fully
    numeric are treated as header/comment; the last such line before the data
    (if it has as many tokens as there are columns) provides the names.
    """
    rows: list[list[float]] = []
    last_header: list[str] = []
    ncol = None
    with open(path, 'r', errors='replace') as fh:
        for line in fh:
            toks = line.replace(',', ' ').replace(';', ' ').split()
            if toks and toks[0] == '#':
                toks = toks[1:]
            elif toks and toks[0].startswith('#'):
                toks[0] = toks[0].lstrip('#')
                toks = [t for t in toks if t]
            if not toks:
                continue
            try:
                vals = [float(t) for t in toks]
            except ValueError:
                if not rows:
                    last_header = toks
                continue
            if ncol is None:
                ncol = len(vals)
            if len(vals) == ncol:
                rows.append(vals)
    if not rows:
        raise ValueError('no numeric data found')
    data = np.array(rows, dtype=float)
    if len(last_header) == data.shape[1]:
        names = last_header
    else:
        names = [f'col {i + 1}' for i in range(data.shape[1])]
    return data, names


def mu_from_transmission(i0, i_trans) -> np.ndarray:
    """mu·t = ln(I0/I); non-positive counts give NaN."""
    i0 = np.asarray(i0, dtype=float)
    it = np.asarray(i_trans, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        mu = np.log(i0 / it)
    mu[(i0 <= 0) | (it <= 0)] = np.nan
    return mu


def mu_from_fluorescence(i_f, i0) -> np.ndarray:
    """Fluorescence yield If/I0 (proportional to mu for a dilute, thin sample)."""
    i_f = np.asarray(i_f, dtype=float)
    i0 = np.asarray(i0, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        mu = i_f / i0
    mu[i0 <= 0] = np.nan
    return mu


def _clean(E_eV, mu) -> tuple[np.ndarray, np.ndarray]:
    """Sort by energy, drop non-finite points, average duplicate energies."""
    E = np.asarray(E_eV, dtype=float)
    m = np.asarray(mu, dtype=float)
    ok = np.isfinite(E) & np.isfinite(m)
    E, m = E[ok], m[ok]
    if len(E) < 10:
        raise ValueError('need at least 10 valid (E, mu) points')
    order = np.argsort(E, kind='stable')
    E, m = E[order], m[order]
    uE, inv = np.unique(E, return_inverse=True)
    if len(uE) < len(E):
        m = np.bincount(inv, weights=m) / np.bincount(inv)
        E = uE
    return E, m


# ── Edge position / calibration helpers ───────────────────────────────────────

def edge_inflection(E_eV, y, edge_eV: float, half_width: float = 60.0,
                    sigma_eV: float = 1.0) -> float:
    """Energy of the steepest rise of y(E) within edge ± half_width (NaN if none)."""
    from scipy.ndimage import gaussian_filter1d
    E = np.asarray(E_eV, dtype=float)
    y = np.asarray(y, dtype=float)
    lo, hi = max(edge_eV - half_width, E.min()), min(edge_eV + half_width, E.max())
    if lo > edge_eV - 5 or hi < edge_eV + 5:      # scan must bracket the edge
        return float('nan')
    step = 0.25
    grid = np.arange(lo, hi + step / 2, step)
    yi = gaussian_filter1d(np.interp(grid, E, y), max(sigma_eV / step, 0.5))
    d = np.gradient(yi, grid)
    return float(grid[int(np.argmax(d))])


def suggest_energy_shift(E_eV, mu, Z: int, shell: str, max_shift: float = 50.0) -> float:
    """Shift (eV) that moves the measured edge inflection onto the tabulated edge.

    Only meaningful for a reference foil (same chemical state as the tabulated
    atom).  For a sample with a chemical shift, do NOT use this to 'correct'
    the shift — calibrate the monochromator with a foil instead.
    Returns NaN if the edge cannot be located.
    """
    E, m = _clean(E_eV, mu)
    edge = edge_energy_eV(Z, shell)
    if edge <= 0:
        return float('nan')
    e0 = edge_inflection(E, E * m, edge, half_width=max_shift)
    if not np.isfinite(e0):
        return float('nan')
    shift = edge - e0
    return float(shift) if abs(shift) < max_shift else float('nan')


# ── Scan-range checks ─────────────────────────────────────────────────────────

# Recommended: >= 200 eV below and >= 500 eV above the edge; hard minimum
# 50 / 200 eV below which the truncated integral / window fits are unreliable.
_PRE_WARN, _PRE_BAD = 150.0, 50.0
_POST_WARN, _POST_BAD = 500.0, 200.0


def coverage_warnings(E_eV, edge_eV: float) -> list[tuple[str, str]]:
    """Scan-range and sampling checks.  Levels: 'error' (unreliable) or 'warn'."""
    E = np.sort(np.asarray(E_eV, dtype=float))
    out: list[tuple[str, str]] = []
    pre, post = edge_eV - E[0], E[-1] - edge_eV
    if pre < _PRE_BAD:
        out.append(('error', f'Only {max(pre, 0):.0f} eV of pre-edge data '
                             f'(need ≥ {_PRE_WARN:.0f}, ideally 200).'))
    elif pre < _PRE_WARN:
        out.append(('warn', f'Pre-edge range is {pre:.0f} eV (recommended ≥ 200 eV).'))
    if post < _POST_BAD:
        out.append(('error', f'Only {max(post, 0):.0f} eV above the edge '
                             f'(need ≥ {_POST_WARN:.0f}).'))
    elif post < _POST_WARN:
        out.append(('warn', f'Post-edge range is {post:.0f} eV (recommended ≥ 500 eV; '
                            'EXAFS wiggles still feed into f\').'))
    near = E[(E >= edge_eV - 30) & (E <= edge_eV + 30)]
    if len(near) < 8:
        out.append(('warn', f'Only {len(near)} points within ±30 eV of the edge — '
                            'the edge shape (and f\' minimum) is poorly resolved.'))
    elif np.max(np.diff(near)) > 2.0:
        out.append(('warn', f'Step near the edge up to {np.max(np.diff(near)):.1f} eV '
                            '(use ≤ 1–2 eV, finer than the core-hole width).'))
    return out


def default_windows(E_eV, edge_eV: float) -> dict:
    """Pre/post normalisation windows (eV relative to the edge) from the scan range."""
    E = np.asarray(E_eV, dtype=float)
    pre_span = max(edge_eV - E.min(), 0.0)
    post_span = max(E.max() - edge_eV, 0.0)
    pre = (-pre_span, -max(0.35 * pre_span, 30.0))
    post = (0.5 * post_span, post_span)
    return {'pre': (round(pre[0], 1), round(pre[1], 1)),
            'post': (round(post[0], 1), round(post[1], 1))}


# ── Main entry point ──────────────────────────────────────────────────────────

def _fit_zone_poly(E, f1_tab_fn, fpp_tab_nodes, edge, zone_eV):
    """Polynomial fit of D(E) = f'_tab - KK[f''_tab] outside the edge zone.

    Returns the polyfit coefficients, or None if the scan has too little data on
    both sides of the zone (the caller then skips the zone correction).
    """
    w2 = zone_eV + _ZONE_BLEND_EV
    # need >= 100 eV of data beyond the zone on BOTH sides, otherwise the
    # polynomial would extrapolate into the zone instead of interpolating
    if edge - w2 - E[0] < _ZONE_MIN_SPAN_EV or E[-1] - (edge + w2) < _ZONE_MIN_SPAN_EV:
        return None
    lo = np.linspace(edge - w2 - _ZONE_FIT_SPAN_EV, edge - w2, 60)
    hi = np.linspace(edge + w2, edge + w2 + _ZONE_FIT_SPAN_EV, 60)
    lo = lo[(lo >= E[0]) & (lo <= E[-1])]
    hi = hi[(hi >= E[0]) & (hi <= E[-1])]
    Es = np.concatenate([lo, hi])
    D = f1_tab_fn(Es) - kk_fp(Es, E, fpp_tab_nodes)
    return np.polyfit((Es - edge) / 1000.0, D, _ZONE_POLY_DEG)


def estimate(E_eV, mu, Z: int, shell: str, *,
             dE_eV: float = 0.0,
             pre_win: tuple[float, float] | None = None,
             post_win: tuple[float, float] | None = None,
             baseline: str = 'offset',
             taper_eV: float = 15.0,
             smooth_pts: int = 1,
             edge_zone_eV: float = 50.0,
             source: str = '') -> KKResult:
    """Estimate f'(E) and f''(E) near an edge from a measured mu(E).

    Parameters
    ----------
    E_eV, mu   : measured energy (eV) and a signal proportional to mu(E).
    Z, shell   : element and edge (e.g. 79, 'L3'); sets the tabulated reference.
    dE_eV      : added to the measured energies (monochromator calibration).
    pre_win, post_win : normalisation windows (lo, hi) in eV *relative to the
                 edge* (pre-edge negative).  Default: from the scan range.
    baseline   : 'scale' (E·mu = a·f''), 'offset' (+ b) or 'linear' (+ b + c·E).
    taper_eV   : f'' is faded back to the table over this width at each end of
                 the measured window (the faded region is not trustworthy).
    smooth_pts : Savitzky-Golay window (odd, ≥ 5) applied to mu before use;
                 1 disables smoothing.
    edge_zone_eV : half-width of the zone around the edge where the table's f'
                 is not used (see module docstring); 0 disables the correction.
    """
    if baseline not in ('scale', 'offset', 'linear'):
        raise ValueError(f'unknown baseline {baseline!r}')
    edge = edge_energy_eV(Z, shell)
    if edge <= 0:
        raise ValueError(f'no tabulated {shell} edge for Z={Z}')

    E, m = _clean(np.asarray(E_eV, dtype=float) + dE_eV, mu)
    if smooth_pts >= 5:
        from scipy.signal import savgol_filter
        w = int(smooth_pts) | 1
        if w >= len(m):
            raise ValueError('smoothing window longer than the data')
        m = savgol_filter(m, w, 2)

    warns = coverage_warnings(E, edge)
    defaults = default_windows(E, edge)
    pre_win = tuple(pre_win) if pre_win is not None else defaults['pre']
    post_win = tuple(post_win) if post_win is not None else defaults['post']

    _, f2_tab = tabulated(Z, E)
    y = E * m                                           # ∝ f''
    x = (E - edge) / 1000.0
    pre_m = (E >= edge + min(pre_win)) & (E <= edge + max(pre_win))
    post_m = (E >= edge + min(post_win)) & (E <= edge + max(post_win))
    fit_m = pre_m | post_m

    cols = [f2_tab]
    if baseline in ('offset', 'linear'):
        cols.append(np.ones_like(E))
    if baseline == 'linear':
        cols.append(x)
    ncoef = len(cols)
    if fit_m.sum() < ncoef + 3:
        raise ValueError(
            f'only {int(fit_m.sum())} points inside the normalisation windows '
            f'(need ≥ {ncoef + 3}); widen the windows or collect more data')
    if baseline != 'scale' and not (pre_m.sum() >= 2 and post_m.sum() >= 2):
        raise ValueError(
            "'offset'/'linear' baselines need data in BOTH the pre- and post-edge "
            "windows; use 'scale' or adjust the windows")
    M = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(M[fit_m], y[fit_m], rcond=None)
    a = float(coef[0])
    b = float(coef[1]) if ncoef > 1 else 0.0
    c = float(coef[2]) if ncoef > 2 else 0.0
    if not np.isfinite(a) or a <= 0:
        raise ValueError(
            "normalisation gave a non-positive scale — check the signal type "
            "(absorption must RISE at the edge) and the energy windows")

    fpp_meas = (y - b - c * x) / a
    resid = fpp_meas - f2_tab
    rms_pre = float(np.sqrt(np.mean(resid[pre_m] ** 2))) if pre_m.any() else float('nan')
    rms_post = float(np.sqrt(np.mean(resid[post_m] ** 2))) if post_m.any() else float('nan')

    # Fade the difference to zero at both ends of the measured window.
    d_end = np.minimum(E - E[0], E[-1] - E)
    if taper_eV > 0:
        t = np.clip(d_end / taper_eV, 0.0, 1.0)
        wgt = 0.5 * (1.0 - np.cos(np.pi * t))
    else:
        wgt = np.ones_like(E)
        wgt[0] = wgt[-1] = 0.0
    delta = resid * wgt

    if post_m.any() and rms_post > 0.1 * float(np.median(f2_tab[post_m])):
        warns.append(('warn', 'Large mismatch to tabulated f\'\' in the post-edge '
                              'window — check scale/background, or the edge/shell choice.'))

    zone_poly = None
    if edge_zone_eV > 0:
        zone_poly = _fit_zone_poly(
            E, lambda e: tabulated(Z, e)[0], f2_tab, edge, edge_zone_eV)
        if zone_poly is None:
            warns.append(('warn', 'Too little data on both sides of the edge to '
                                  'correct the table f\' inconsistency near the edge; '
                                  'f\' within ~±30 eV of the edge may be off by ~1 e.'))

    return KKResult(
        Z=Z, shell=shell, edge_eV=edge, nodes_eV=E, fpp_meas=fpp_meas,
        fpp_tab=f2_tab, delta=delta, scale=a, offset=b, slope=c,
        rms_pre=rms_pre, rms_post=rms_post,
        n_pre=int(pre_m.sum()), n_post=int(post_m.sum()),
        dE_eV=float(dE_eV), taper_eV=float(taper_eV), baseline=baseline,
        edge_zone_eV=float(edge_zone_eV), zone_poly=zone_poly,
        windows={'pre': pre_win, 'post': post_win},
        warnings=warns, source=source)
