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
