"""Classical SAXS analysis of one curve: Guinier, Porod, Kratky, invariant.

All fits are weighted by the supplied σ (propagated to ln I for Guinier / Porod-slope)
and the parameter errors are scaled by √χ²_red when χ²_red > 1."""

from __future__ import annotations
import numpy as np


def _clean(q, I, sigma):
    q = np.asarray(q, float); I = np.asarray(I, float)
    s = np.asarray(sigma, float) if sigma is not None else np.zeros_like(I)
    ok = np.isfinite(q) & np.isfinite(I) & (q > 0) & (I > 0)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    if np.all(np.isnan(s[ok])):                      # no usable σ: equal relative weights
        s = 0.05 * I
    else:
        s = np.where(np.isnan(s), np.nanmedian(s[ok] / I[ok]) * I, s)
    return q[ok], I[ok], s[ok]


def _linfit(x, y, sy):
    """Weighted straight line y = a + b·x → (a, b, σa, σb, χ²_red, residual/σ)."""
    w = 1.0 / np.maximum(sy, 1e-300)
    A = np.column_stack([np.ones_like(x), x]) * w[:, None]
    sol, *_ = np.linalg.lstsq(A, y * w, rcond=None)
    res = (y - (sol[0] + sol[1] * x)) * w
    dof = max(len(x) - 2, 1)
    chi2 = float(res @ res) / dof
    try:
        cov = np.linalg.inv(A.T @ A) * max(1.0, chi2)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    e = np.sqrt(np.maximum(np.diag(cov), 0))
    return sol[0], sol[1], e[0], e[1], chi2, res


def guinier_fit(q, I, sigma, qmin, qmax):
    """ln I = ln I0 − Rg² q²/3 over qmin ≤ q ≤ qmax.  Returns dict (ok False if invalid)."""
    q, I, s = _clean(q, I, sigma)
    m = (q >= qmin) & (q <= qmax)
    out = dict(ok=False, n=int(m.sum()), qmin=qmin, qmax=qmax, Rg=np.nan, dRg=np.nan,
               I0=np.nan, dI0=np.nan, qmaxRg=np.nan, chi2=np.nan, q=q[m], res=np.array([]))
    if m.sum() < 3:
        out['why'] = 'fewer than 3 points in the q range'
        return out
    x = q[m] ** 2
    a, b, ea, eb, chi2, res = _linfit(x, np.log(I[m]), s[m] / I[m])
    out.update(I0=float(np.exp(a)), dI0=float(np.exp(a) * ea), chi2=chi2, res=res,
               slope=float(b))
    if not b < 0:
        out['why'] = 'slope is not negative (no Guinier region in this range)'
        return out
    Rg = float(np.sqrt(-3 * b))
    out.update(ok=True, Rg=Rg, dRg=float(0.5 * Rg * eb / abs(b)), qmaxRg=float(q[m].max() * Rg),
               qminRg=float(q[m].min() * Rg))
    return out


def auto_guinier(q, I, sigma, qmin=0.0, qrg_max=1.3, min_points=6, qmax_cap=np.inf):
    """Iterate the range: upper limit q_max = qrg_max / Rg (self-consistent)."""
    qq, II, ss = _clean(q, I, sigma)
    sel = qq >= qmin
    qs = qq[sel]
    if len(qs) < min_points:
        return guinier_fit(q, I, sigma, qmin, qmax_cap)
    qmax = qs[min(len(qs) - 1, max(min_points * 2, 10) - 1)]
    last = None
    for _ in range(25):
        r = guinier_fit(q, I, sigma, qmin, qmax)
        if not r['ok']:
            # no decay yet: widen a bit
            k = int(np.searchsorted(qs, qmax)) + 5
            if k >= len(qs):
                return r
            qmax = qs[k]; continue
        new = min(qrg_max / r['Rg'], qmax_cap)
        k = int(np.searchsorted(qs, new, side='right'))
        k = max(k, min_points)
        new = qs[min(k, len(qs)) - 1]
        if last is not None and np.isclose(new, last):
            return r
        last, qmax = qmax, new
    return guinier_fit(q, I, sigma, qmin, qmax)


def porod_fit(q, I, sigma, qmin, qmax):
    """Power law I ∝ q^-P (log-log fit) and Porod constant K = <I q⁴> over the range."""
    q, I, s = _clean(q, I, sigma)
    m = (q >= qmin) & (q <= qmax)
    out = dict(ok=False, n=int(m.sum()), P=np.nan, dP=np.nan, K=np.nan, dK=np.nan, qmin=qmin, qmax=qmax)
    if m.sum() < 3:
        return out
    a, b, ea, eb, chi2, res = _linfit(np.log(q[m]), np.log(I[m]), s[m] / I[m])
    k = I[m] * q[m] ** 4
    out.update(ok=True, P=float(-b), dP=float(eb), K=float(k.mean()),
               dK=float(k.std(ddof=1) / np.sqrt(len(k))) if len(k) > 1 else np.nan, chi2=chi2)
    return out


def invariant(q, I, sigma, guin: dict | None, por: dict | None):
    """Q = ∫q²I dq: measured range (trapezoid) + Guinier extrapolation below + Porod tail above.
    Returns dict(Q, Q_low, Q_meas, Q_high, Vp, SV)."""
    q, I, _ = _clean(q, I, sigma)
    out = dict(Q=np.nan, Q_low=np.nan, Q_meas=np.nan, Q_high=np.nan, Vp=np.nan, SV=np.nan)
    if len(q) < 3:
        return out
    Qm = float(np.trapezoid(q ** 2 * I, q))
    out['Q_meas'] = Qm
    if not (guin and guin.get('ok')):
        return out
    qq = np.linspace(0, q[0], 400)
    Ql = float(np.trapezoid(qq ** 2 * guin['I0'] * np.exp(-(qq * guin['Rg']) ** 2 / 3), qq))
    Qh = float(por['K'] / q[-1]) if por and por.get('ok') and por['K'] > 0 else 0.0
    Q = Qm + Ql + Qh
    out.update(Q_low=Ql, Q_high=Qh, Q=Q)
    if Q > 0:
        out['Vp'] = float(2 * np.pi ** 2 * guin['I0'] / Q)
        if por and por.get('ok') and por['K'] > 0:
            out['SV'] = float(np.pi * por['K'] / Q)
    return out


def kratky(q, I, sigma, guin: dict | None = None, dimensionless=False):
    """(x, y): q, q²I   or   q·Rg, (q·Rg)² I/I0 when dimensionless and a Guinier fit exists."""
    q, I, _ = _clean(q, I, sigma)
    if dimensionless:
        if not (guin and guin.get('ok')):
            return np.array([]), np.array([])
        x = q * guin['Rg']
        return x, x ** 2 * I / guin['I0']
    return q, q ** 2 * I


def kratky_peak(x, y):
    if len(x) < 5:
        return np.nan, np.nan
    sm = np.convolve(y, np.ones(5) / 5, mode='same')
    k = int(np.argmax(sm[2:-2])) + 2
    return float(x[k]), float(sm[k])
