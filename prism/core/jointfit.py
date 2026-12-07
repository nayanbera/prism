"""Joint fit of the energy dependence and a time drift.

Every frame k (energy e(k), normalised time tau_k, binned intensity I_k(q), error S_k(q)):

    I_k(q) = F_e(q) * [ 1 + d(q) * tau_k ]

F_e(q): one free curve per energy (the energy dependence); d(q): the fractional change over
the whole scan (tau runs over 1 from the first to the last frame), constant in each of a few
q bands.  For a given d the F_e follow in closed form (weighted mean), so only d is searched
(variable projection).  Uses ALL frames, including those at the same energy taken at
different times (repeats, passes) -- the more the energy and the time are decoupled, the better d is
determined.

Reported: d per band with errors (inflated if the fit residuals exceed the error bars),
p-value of the drift term (likelihood ratio against d = 0), the drift-free energy curves F_e,
and the *identifiability* of the design: the fraction of the time variance that is not
explained by the energy (1: fully decoupled, ~0: energy and time are the same variable).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from . import stability as st


def _fit_arrays(I, S, tau, eg, Phi, rescale=True):
    N, B = I.shape
    m = Phi.shape[1]
    w = 1.0 / S ** 2
    groups = [np.asarray(g) for g in eg]

    def curves(d):
        D = Phi @ d
        a = 1.0 + tau[:, None] * D[None, :]
        F = np.empty((len(groups), B))
        SF = np.empty_like(F)
        for gi, r in enumerate(groups):
            den = np.sum(w[r] * a[r] ** 2, axis=0)
            F[gi] = np.sum(w[r] * a[r] * I[r], axis=0) / den
            SF[gi] = 1.0 / np.sqrt(den)
        return F, SF, a

    def resid(d):
        F, _, a = curves(d)
        out = np.empty_like(I)
        for gi, r in enumerate(groups):
            out[r] = (I[r] - F[gi][None, :] * a[r]) / S[r]
        return out.ravel()

    n_free = len(groups) * B + m
    dof = N * B - n_free
    if dof <= 0:
        raise ValueError('not enough frames: need more frames than energies '
                         '(replicates at some energies)')
    sol = least_squares(resid, np.zeros(m), method='lm', xtol=1e-12, ftol=1e-12)
    J = sol.jac
    JTJ = J.T @ J
    if not np.all(np.isfinite(JTJ)) or np.linalg.cond(JTJ) > 1e12:
        raise ValueError('the drift cannot be determined from this design '
                         '(energy and time are indistinguishable)')
    cov = np.linalg.inv(JTJ)
    chi2 = float(np.sum(sol.fun ** 2))
    chi2_red = chi2 / dof
    scale = float(np.sqrt(max(chi2_red, 1.0))) if rescale else 1.0
    chi2_0 = float(np.sum(resid(np.zeros(m)) ** 2))
    dchi2 = max(chi2_0 - chi2, 0.0) / scale ** 2
    p = float(stats.chi2.sf(dchi2, m))
    d = sol.x
    err = np.sqrt(np.diag(cov)) * scale
    F, SF, _ = curves(d)
    return dict(d=d, err=err, p=p, dchi2=dchi2, chi2_red=chi2_red, scale=scale, dof=int(dof),
                F=F, SF=SF * scale, cond=float(np.linalg.cond(JTJ)))


def identifiability(tau, eg) -> float:
    """Fraction of the time variance not explained by the energy (0 confounded .. 1 decoupled)."""
    tot = np.sum((tau - tau.mean()) ** 2)
    if tot <= 0:
        return 0.0
    within = sum(np.sum((tau[g] - tau[g].mean()) ** 2) for g in eg)
    return float(within / tot)


def band_basis(B: int, n_bands: int = 3) -> np.ndarray:
    Phi = np.zeros((B, n_bands))
    for k, idx in enumerate(np.array_split(np.arange(B), n_bands)):
        Phi[idx, k] = 1.0
    return Phi


def fit(q, I, S, E, t, *, energy_tol_keV: float = 0.002, n_bands: int = 3, rescale: bool = True,
        z_trend: float = 3.0) -> dict:
    """Joint fit on binned frames (rows in any order; ``t`` any monotonic time/dose proxy)."""
    E = np.asarray(E, float)
    t = np.asarray(t, float)
    if np.ptp(t) <= 0:
        raise ValueError('all frames have the same time')
    tau = (t - t.mean()) / np.ptp(t)
    eg = [sorted(g) for g in st.group_by_energy(E, energy_tol_keV)]
    if len(eg) < 2:
        raise ValueError('need at least 2 energies')
    Phi = band_basis(I.shape[1], n_bands)
    r = _fit_arrays(I, S, tau, eg, Phi, rescale)
    en = np.array([E[g].mean() for g in eg])
    names = ['low-q', 'mid-q', 'high-q'] if n_bands == 3 else [f'band {k + 1}' for k in range(n_bands)]
    ident = identifiability(tau, eg)
    msgs = []
    if ident < 0.05:
        msgs.append(f'design identifiability is only {ident:.1%}: energy and time are almost the '
                    'same variable; the drift error bars are large')
    return dict(q=q, bands=names, d=r['d'], err=r['err'], z=r['d'] / r['err'], p=r['p'],
                dchi2=r['dchi2'], chi2_red=r['chi2_red'], sigma_scale=r['scale'], dof=r['dof'],
                F=r['F'], F_err=r['SF'], energies=en, groups=eg, tau=tau, t=t,
                identifiability=ident, bound=np.abs(r['d']) + 1.96 * r['err'], Phi=Phi,
                condition=r['cond'], drift_significant=bool(r['p'] < 1e-3 or np.any(np.abs(r['d'] / r['err']) > z_trend)),
                messages=msgs)


def corrected_curves(I, tau, fitres):
    """Frames divided by the fitted drift factor 1 + d(q) tau (binned arrays)."""
    return I / (1.0 + tau[:, None] * (fitres['Phi'] @ fitres['d'])[None, :])
