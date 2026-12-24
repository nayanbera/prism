"""Fluorescence background of the SAXS data from a measured energy dependence.

Fluorescence from the resonant element is isotropic, so on the SAXS detector it
is (nearly) a constant offset in q.  Its energy dependence follows the element's
absorption above the edge, so it can be taken from

  * an XRF measurement recorded with the SAXS frames (ROI counts, optionally / I0), or
  * the absorption of the element, f''(E)/E (measured in the f'/f'' tab or tabulated).

With a shape s(E) known, the level of the high-q plateau at each energy is modelled as

    plateau(E_k) = kappa * s(E_k) + c          (c: energy-independent remainder)

kappa and c are fitted ONCE over all energies; the background removed from
dataset k is kappa * (s(E_k) - s_ref), s_ref being the shape at a reference energy
below the edge, where the element cannot fluoresce.  This replaces one noisy
constant per energy by a single global scale.

Limits: the plateau is assumed energy-independent apart from the fluorescence
(any SAXS contribution that changes with energy in the window is absorbed into
kappa -- check the fit residuals), and self-absorption is ignored.
"""

from __future__ import annotations

import numpy as np


def plateau_levels(q_list, I_list, qmin: float, qmax: float):
    """Mean intensity in [qmin, qmax] for every dataset (NaN if no points)."""
    out = np.full(len(q_list), np.nan)
    for k, (q, I) in enumerate(zip(q_list, I_list)):
        m = (np.asarray(q) >= qmin) & (np.asarray(q) <= qmax)
        if m.any():
            out[k] = float(np.mean(np.asarray(I)[m]))
    return out


def plateau_shift(E_keV, plateau, edges_keV, active=None):
    """Original method: shift_k = plateau_k - plateau(base).

    The base is the active dataset (with a plateau value) whose energy is farthest
    from the nearest edge, assumed free of resonant fluorescence.
    Returns ``(shift, base_index)``.
    """
    E = np.asarray(E_keV, dtype=float)
    be = np.asarray(plateau, dtype=float)
    act = np.ones(E.shape, bool) if active is None else np.asarray(active, bool)
    cand = np.flatnonzero(act & np.isfinite(be) & np.isfinite(E))
    edges = [e for e in edges_keV if e and e > 0]
    if cand.size == 0:
        raise ValueError('no active dataset has data in the q window')
    if not edges:
        raise ValueError('no edge energy given')
    dist = np.array([min(abs(E[k] - e) for e in edges) for k in cand])
    base = int(cand[np.argmax(dist)])
    return be - be[base], base


def shape_from_xrf(E_data_keV, E_file_keV, signal, i0=None, tol_keV: float = 0.0):
    """XRF shape s_k at the dataset energies (NaN outside the file's energy range).

    ``signal`` (ROI counts) is divided by ``i0`` if given; the file may be in any
    order and is linearly interpolated.
    """
    E_file = np.asarray(E_file_keV, dtype=float)
    y = np.asarray(signal, dtype=float)
    if i0 is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            y = y / np.asarray(i0, dtype=float)
    ok = np.isfinite(E_file) & np.isfinite(y)
    E_file, y = E_file[ok], y[ok]
    if E_file.size < 3:
        raise ValueError('need at least 3 valid XRF points')
    o = np.argsort(E_file)
    E_file, y = E_file[o], y[o]
    Ed = np.asarray(E_data_keV, dtype=float)
    s = np.interp(Ed, E_file, y)
    outside = (Ed < E_file[0] - tol_keV) | (Ed > E_file[-1] + tol_keV)
    s[outside | ~np.isfinite(Ed)] = np.nan
    return s


def shape_from_fpp(E_keV, fpp):
    """Absorption shape f''(E)/E at the dataset energies (flux-normalised yield)."""
    E = np.asarray(E_keV, dtype=float)
    return np.asarray(fpp, dtype=float) / E


def choose_reference(E_keV, s, edges_keV) -> int:
    """Dataset used as the zero-fluorescence reference.

    The lowest-energy dataset below the lowest edge (the element cannot fluoresce
    there); if there is none, the dataset with the smallest shape value.
    """
    E = np.asarray(E_keV, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s) & np.isfinite(E)
    if not ok.any():
        raise ValueError('no dataset has a valid shape value')
    idx = np.flatnonzero(ok)
    edges = [e for e in edges_keV if e and e > 0]
    if edges:
        below = idx[E[idx] < min(edges) - 0.005]          # > 5 eV below the edge
        if below.size:
            return int(below[np.argmin(E[below])])
    return int(idx[np.argmin(s[idx])])


def fit_shape(plateau, s, ref: int, offset: bool = True) -> dict:
    """Fit plateau = kappa*s + c over all datasets and derive the shifts.

    Returns dict(kappa, c, shift[k], resid[k], rms, swing, n, warnings).
    ``shift`` is NaN where plateau or s is missing; subtract it from dataset k.
    """
    be = np.asarray(plateau, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(be) & np.isfinite(s)
    n = int(ok.sum())
    if n < 3:
        raise ValueError(f'need at least 3 datasets with plateau and shape values (have {n})')
    if np.ptp(s[ok]) <= 1e-12 * max(1.0, np.abs(s[ok]).max()):
        raise ValueError('the shape does not vary with energy: nothing to fit')
    A = np.column_stack([s[ok], np.ones(n)]) if offset else s[ok][:, None]
    coef, *_ = np.linalg.lstsq(A, be[ok], rcond=None)
    kappa = float(coef[0])
    c = float(coef[1]) if offset else 0.0
    model = np.full_like(be, np.nan)
    model[ok] = kappa * s[ok] + c
    resid = be - model
    rms = float(np.sqrt(np.mean(resid[ok] ** 2)))
    swing = float(kappa * np.ptp(s[ok]))
    warns = []
    if kappa <= 0:
        warns.append('kappa <= 0: the plateau does not rise with the fluorescence shape '
                     '(wrong shape, wrong q window, or no visible fluorescence).')
    if swing > 0 and rms > 0.25 * abs(swing):
        warns.append(f'plateau residual rms ({rms:.3g}) is {rms / abs(swing):.0%} of the fitted '
                     f'fluorescence swing ({swing:.3g}): the model explains the energy dependence '
                     'poorly (SAXS signal changing in the window, or wrong shape).')
    if not np.isfinite(s[ref]):
        raise ValueError('reference dataset has no shape value')
    shift = kappa * (s - s[ref])
    shift[~np.isfinite(s)] = np.nan
    return dict(kappa=kappa, c=c, shift=shift, resid=resid, model=model, rms=rms, swing=swing,
                n=n, ref=int(ref), warnings=warns)


def estimate_edge_offset(E_keV, plateau, Z: int, edge_keV: float, search_eV: float = 60.0,
                         step_eV: float = 0.25, active=None) -> dict:
    """Edge-energy offset from the high-q (fluorescence) plateau versus energy.

    The plateau is modelled as  a + b·(E − E_edge) + c·f″_tab(E − dE):  a straight background plus
    the element's tabulated absorption shape (f″, which carries the edge jump) shifted by dE.
    For every trial dE (−search … +search) a, b, c follow from linear least squares; the best dE
    minimises the residual.  dE > 0 means the edge sits ABOVE the tabulated value in the
    measured energy scale (so f′ must be evaluated at E − dE).

    Returns dict(dE_eV, err_eV, rms, n_used, n_near, c, trial_eV, sse, model, E, warnings).
    """
    import xraydb
    E = np.asarray(E_keV, float)
    P = np.asarray(plateau, float)
    ok = np.isfinite(E) & np.isfinite(P)
    if active is not None:
        ok &= np.asarray(active, bool)
    if ok.sum() < 6:
        raise ValueError('need at least 6 energies with a plateau value')
    Ek, Pk = E[ok], P[ok]
    o = np.argsort(Ek)
    Ek, Pk = Ek[o], Pk[o]
    s = search_eV / 1000.0
    grid = np.arange(Ek.min() - s - 0.01, Ek.max() + s + 0.01, 0.00025)
    f2 = np.asarray(xraydb.f2_chantler(int(Z), grid * 1000.0), float)
    trial = np.arange(-search_eV, search_eV + 1e-9, step_eV)
    sse = np.full(len(trial), np.inf)
    coef = []
    for i, d in enumerate(trial):
        g = np.interp(Ek - d / 1000.0, grid, f2)
        M = np.column_stack([np.ones_like(Ek), Ek - edge_keV, g])
        x, *_ = np.linalg.lstsq(M, Pk, rcond=None)
        r = Pk - M @ x
        sse[i] = float(r @ r)
        coef.append(x)
    j = int(np.argmin(sse))
    n_par = 4
    dof = max(len(Ek) - n_par, 1)
    sig2 = max(sse[j] / dof, 1e-300)
    inside = trial[sse <= sse[j] + sig2]               # Δχ² = 1
    err = max((inside.max() - inside.min()) / 2, step_eV / 2)
    dE = float(trial[j])
    g = np.interp(Ek - dE / 1000.0, grid, f2)
    model = coef[j][0] + coef[j][1] * (Ek - edge_keV) + coef[j][2] * g
    near = np.abs(Ek - (edge_keV + dE / 1000.0)) <= 0.020
    warnings = []
    if near.sum() < 3:
        warnings.append(f'only {int(near.sum())} energies within ±20 eV of the edge — the offset is '
                        'poorly constrained; add points across the edge')
    if abs(dE) >= search_eV - 2 * step_eV:
        warnings.append('best offset is at the edge of the search window — no real minimum')
    if coef[j][2] <= 0:
        warnings.append('fitted edge step is not positive — there is no usable fluorescence step '
                        'in this q window')
    jump = abs(coef[j][2]) * (f2.max() - f2.min())
    if sig2 ** 0.5 > 0.3 * max(jump, 1e-300):
        warnings.append('the edge step is small compared with the scatter of the plateau')
    if err > 5:
        warnings.append(f'uncertainty ±{err:.1f} eV is large')
    return dict(dE_eV=dE, err_eV=float(err), rms=float(np.sqrt(sse[j] / len(Ek))),
                n_used=int(len(Ek)), n_near=int(near.sum()), c=float(coef[j][2]),
                trial_eV=trial, sse=sse, model=model, E=Ek, plateau=Pk, warnings=warnings,
                edge_keV=float(edge_keV))
