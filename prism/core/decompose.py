"""
q-space ASAXS decomposition.

Direct mode  — solves A·[I_MM, I_RM, I_RR]^T = I(q, E) at each q.
Difference mode — subtracts a reference energy to cancel I_MM, solving
                  A_diff·[I_RM, I_RR]^T = ΔI(q, E) at each q.

Both use unconstrained WLS (lstsq).  Non-negativity is NOT enforced
in q-space — doing so causes a spurious dip in I_RR at form-factor
minima where I_tot → 0 for all energies simultaneously.

Error propagation: Cov(x) = (A^T W A)^{-1}  for the unconstrained WLS.

Multi-element support (N=1..3):
  partial_names_multi, build_A_multi, condition_number_multi, decompose_multi
"""

import numpy as np
from numpy.linalg import lstsq, inv
from scipy.optimize import lsq_linear, minimize, least_squares


# Optional progress hook: the GUI sets a callable that is called once per solved q point.
_progress_cb = None


def set_progress_callback(cb) -> None:
    """cb() is called after every q point of the heavy per-q loops (None disables)."""
    global _progress_cb
    _progress_cb = cb


def _tick() -> None:
    if _progress_cb is not None:
        _progress_cb()


def build_A(fp: np.ndarray, fpp: np.ndarray) -> np.ndarray:
    """(N_E × 3) design matrix: columns [1, 2f', f'²+f''²]."""
    return np.column_stack([np.ones(len(fp)), 2.0 * fp, fp**2 + fpp**2])


def condition_number(fp: np.ndarray, fpp: np.ndarray) -> float:
    return float(np.linalg.cond(build_A(fp, fpp)))


def cauchy_schwarz_ratio(
    I_MM: np.ndarray, I_RM: np.ndarray, I_RR: np.ndarray
) -> np.ndarray:
    """CS(q) = I_RM² / (|I_MM|·|I_RR|).  Values > 1 violate the physical constraint."""
    denom = np.abs(I_MM) * np.abs(I_RR)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = I_RM**2 / denom
    # I_MM·I_RR = 0 with I_RM ≠ 0 is a violation (e.g. I_RR clamped to 0)
    return np.where(denom > 0, ratio, np.where(I_RM**2 > 0, np.inf, 0.0))


def enforce_cauchy_schwarz(
    I_MM: np.ndarray, I_RM: np.ndarray, I_RR: np.ndarray
) -> np.ndarray:
    """Boost I_RR to I_RM²/|I_MM| where the C-S inequality is violated.

    Rearranges I_RM² ≤ I_MM·I_RR → I_RR ≥ I_RM²/|I_MM|.
    Adjusting I_RR (the weakest signal) upward is more physical than clamping
    I_RM — the WLS systematically underestimates I_RR due to its low SNR.
    Returns the corrected I_RR array.
    """
    I_RR_out = I_RR.copy()
    violated = cauchy_schwarz_ratio(I_MM, I_RM, I_RR) > 1.0
    if violated.any():
        denom = np.abs(I_MM[violated])
        I_RR_out[violated] = np.where(
            denom > 0, I_RM[violated]**2 / denom, I_RR_out[violated])
    return I_RR_out


def _wls_with_errors(A: np.ndarray, b: np.ndarray, w: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """WLS solve + propagated 1σ errors on the solution."""
    Aw = A * w[:, None]
    bw = b * w
    sol, *_ = lstsq(Aw, bw, rcond=None)
    # Cov(sol) = (A^T W A)^{-1}  where W = diag(w²)
    AtWA = Aw.T @ Aw
    try:
        cov_diag = np.diag(inv(AtWA))
        errs = np.sqrt(np.maximum(cov_diag, 0.0))
    except np.linalg.LinAlgError:
        errs = np.full(len(sol), np.nan)
    return sol, errs


def _ols_with_errors(A: np.ndarray, b: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """OLS solve + residual-based 1σ errors.

    Cov(x) = σ² (AᵀA)⁻¹  where σ² = ‖Ax - b‖² / (N - k)
    and k = number of parameters.  This is the standard unbiased OLS
    variance estimate — no measurement σ is used.
    """
    sol, residuals, rank, _ = lstsq(A, b, rcond=None)
    N, k = A.shape
    dof = N - k
    if dof > 0 and len(residuals) > 0:
        sigma2 = float(residuals[0]) / dof
    else:
        # lstsq returns empty residuals when rank < k; fall back to direct calc
        sigma2 = float(np.sum((A @ sol - b) ** 2)) / max(dof, 1)
    AtA = A.T @ A
    try:
        cov_diag = np.diag(inv(AtA)) * sigma2
        errs = np.sqrt(np.maximum(cov_diag, 0.0))
    except np.linalg.LinAlgError:
        errs = np.full(len(sol), np.nan)
    return sol, errs


def _cs_feasible(x: np.ndarray, cs: list, rtol: float = 1e-9) -> bool:
    return all(x[m] * x[r] - x[k] ** 2 >= -rtol * (abs(x[m] * x[r]) + x[k] ** 2)
               for m, k, r in cs)


def _make_cs_feasible(x: np.ndarray, cs: list) -> np.ndarray:
    """Raise I_RR (the weakest term) to I_RM²/I_MM; if I_MM = 0 set I_RM = 0."""
    x = x.copy()
    for m, k, r in cs:
        if x[m] > 0:
            x[r] = max(x[r], x[k] ** 2 / x[m])
        else:
            x[k] = 0.0
    return x


def _constrained_solution(Aw: np.ndarray, bw: np.ndarray, x_u: np.ndarray,
                          errs: np.ndarray, lo: np.ndarray, cs: list
                          ) -> np.ndarray:
    """Minimise ‖Aw·x − bw‖² subject to x ≥ lo and, for each (mm, rm, rr) in
    cs, the Cauchy-Schwarz inequality x[rm]² ≤ x[mm]·x[rr] (a convex cone).

    Starts from the unconstrained solution x_u and only does work where it
    violates a constraint.  errs (1σ of the unconstrained fit) set the
    parameter scales for the SLSQP step.
    """
    x = x_u
    if np.any(x < lo):
        x = lsq_linear(Aw, bw, bounds=(lo, np.inf), method='bvls',
                       tol=1e-12).x
    if not cs or _cs_feasible(x, cs):
        return x

    n = len(x)
    scale = np.where(np.isfinite(errs) & (errs > 0), errs,
                     np.maximum(np.abs(x), 1e-30))
    As = Aw * scale
    start = x.copy()
    for m, k, r in cs:                       # feasible interior-ish start
        start[m] = max(start[m], 1e-3 * scale[m])
    start = _make_cs_feasible(start, cs)

    cons = []
    for m, k, r in cs:
        ratio = scale[k] ** 2 / (scale[m] * scale[r])
        def g(y, m=m, k=k, r=r, ratio=ratio):
            return y[m] * y[r] - ratio * y[k] ** 2
        def gj(y, m=m, k=k, r=r, ratio=ratio):
            J = np.zeros(n)
            J[m], J[r], J[k] = y[r], y[m], -2.0 * ratio * y[k]
            return J
        cons.append({'type': 'ineq', 'fun': g, 'jac': gj})

    res = minimize(
        lambda y: 0.5 * np.sum((As @ y - bw) ** 2),
        start / scale, jac=lambda y: As.T @ (As @ y - bw),
        bounds=[(l / sc if np.isfinite(l) else None, None)
                for l, sc in zip(lo, scale)],
        constraints=cons, method='SLSQP',
        options={'maxiter': 200, 'ftol': 1e-14})
    out = _make_cs_feasible(res.x * scale, cs)   # remove round-off violations
    out = np.maximum(out, lo)
    if not _cs_feasible(out, cs):                # solver failed: safe fallback
        out = _make_cs_feasible(np.maximum(x, lo), cs)
    return out


def _solve(A: np.ndarray, b: np.ndarray, w: np.ndarray, method: str,
           lb: np.ndarray | None = None, cs: list | None = None
           ) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to WLS or OLS solver, optionally constrained.

    lb : per-column lower bounds (None = unconstrained).
    cs : list of (i_MM, i_RM, i_RR) column triples to enforce
         I_RM² ≤ I_MM·I_RR on.
    Returned errors are always those of the unconstrained fit.
    """
    if method == 'OLS':
        sol, errs = _ols_with_errors(A, b)
        w_eff = np.ones(len(b))
    else:
        sol, errs = _wls_with_errors(A, b, w)
        w_eff = w
    if lb is None and not cs:
        return sol, errs
    lo = np.full(A.shape[1], -np.inf) if lb is None else np.asarray(lb, float)
    sol = _constrained_solution(A * w_eff[:, None], b * w_eff, sol, errs, lo,
                                cs or [])
    return sol, errs


def solve_partials(A: np.ndarray, b: np.ndarray, sigma: np.ndarray,
                   method: str = 'WLS', nonneg: bool = True,
                   enforce_cs: bool = False, ima: bool = False
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Single-q solve for the 3-column [I_MM, I_RM, I_RR] model (public helper).
    ima=True forces I_RM² = I_MM·I_RR (see decompose_multi)."""
    if ima:
        w = 1.0 / np.maximum(sigma, 1e-30)
        x_u, _ = (_ols_with_errors(A, b) if method == 'OLS' else _wls_with_errors(A, b, w))
        st = _ima_starts({'MM': x_u[0], 'RM': [x_u[1]], 'RR': [x_u[2]]}, None, 1, [])
        _, _, parts, errs, _ = _ima_solve(
            A, b, np.ones_like(w) if method == 'OLS' else w,
            [(0, 0), (0, 1), (1, 1)], 2, st, ols=(method == 'OLS'))
        return parts, errs
    lb = [0.0, -np.inf, 0.0] if (nonneg or enforce_cs) else None
    cs = [(0, 1, 2)] if enforce_cs else None
    return _solve(A, b, 1.0 / np.maximum(sigma, 1e-30), method, lb, cs)


# ── Isotropic Monodisperse Approximation (IMA) ────────────────────────────────
#
# For identical, spherically symmetric, monodisperse particles every partial is
# a product of real amplitudes, I_ij(q) = F_i(q)·F_j(q), so the Cauchy-Schwarz
# inequality becomes an equality (the partials have rank 1):
#       I_RiM² = I_MM·I_RiRi   and   I_RiRj = F_Ri·F_Rj.
# The fit is therefore done for the amplitudes F_M ≥ 0, F_R1..F_RN (signed)
# instead of the partials.  This is non-linear but has only N+1 unknowns per q.

def _ima_pairs(names: list) -> list:
    """(a, b) amplitude indices of every partial; index 0 = M, i = R_i."""
    out = []
    for nm in names:
        body = nm[2:]                       # strip 'I_'
        if body == 'MM':
            out.append((0, 0))
        elif body.endswith('M'):
            out.append((0, int(body[1:-1])))
        else:
            i, j = body[1:].split('R')
            out.append((int(i), int(j)))
    return out


def _ima_partials(F: np.ndarray, pairs: list) -> np.ndarray:
    return np.array([F[a] * F[b] for a, b in pairs])


def _ima_solve(A: np.ndarray, b: np.ndarray, w: np.ndarray, pairs: list,
               n_F: int, starts: list, offs: np.ndarray | None = None,
               ols: bool = False, c: np.ndarray | None = None) -> tuple:
    """Weighted LSQ for  b ≈ A·p(F) + offs·δ,  p_k = F_a·F_b,  F_0 ≥ 0.

    offs : (N_E, n_off) optional linear nuisance columns (per-edge offsets).
    c : optional per-partial factors, p_k = c_k·F_a·F_b (relaxed IMA uses c = √ρ for the
        off-diagonal partials, so that I_RM² = ρ·I_MM·I_RR).
    starts : list of initial (F, δ) pairs; the lowest-cost result is kept.
    Returns (F, δ, partials, 1σ errors of the partials, cost).
    """
    n_off = 0 if offs is None else offs.shape[1]
    Aw, bw = A * w[:, None], b * w
    Ow = None if offs is None else offs * w[:, None]
    pa = np.array([a for a, _ in pairs]); pb = np.array([bb for _, bb in pairs])
    cc = np.ones(len(pairs)) if c is None else np.asarray(c, float)

    def dp_dF(F):
        D = np.zeros((len(pairs), n_F))
        for k, (a, bb) in enumerate(pairs):
            if a == bb:
                D[k, a] = 2.0 * F[a]
            else:
                D[k, a], D[k, bb] = F[bb], F[a]
        return D * cc[:, None]

    def split(y):
        return y[:n_F], y[n_F:]

    def resid(y):
        F, d = split(y)
        r = Aw @ (cc * F[pa] * F[pb]) - bw
        return r if Ow is None else r + Ow @ d

    def jac(y):
        F, _ = split(y)
        J = Aw @ dp_dF(F)
        return J if Ow is None else np.hstack([J, Ow])

    lo = np.full(n_F + n_off, -np.inf); lo[0] = 0.0
    best = None
    for F0, d0 in starts:
        y0 = np.concatenate([F0, d0 if n_off else []]).astype(float)
        y0[0] = max(y0[0], 0.0)
        try:
            res = least_squares(resid, y0, jac=jac, bounds=(lo, np.inf),
                                method='trf', x_scale='jac', xtol=1e-12,
                                ftol=1e-12, gtol=1e-12, max_nfev=200)
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        raise RuntimeError('IMA fit failed')
    F, d = split(best.x)
    parts = cc * _ima_partials(F, pairs)
    J = jac(best.x)
    dof = max(len(b) - (n_F + n_off), 1)
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((J.shape[1],) * 2, np.nan)
    if ols:
        cov = cov * (2.0 * best.cost / dof)
    D = dp_dF(F)
    var = np.einsum('ij,jk,ik->i', D, cov[:n_F, :n_F], D)
    return F, d, parts, np.sqrt(np.maximum(var, 0.0)), best.cost


def _ima_starts(x_u: dict, prev_F, n_elem: int, d0) -> list:
    """Starting amplitudes from an unconstrained solution plus the previous q's result.
    x_u: {'MM': I_MM, 'RM': [I_RiM], 'RR': [I_RiRi]} (scalars)."""
    mm = max(float(x_u['MM']), 1e-12 * (1.0 + abs(float(x_u['MM']))))
    fm = np.sqrt(mm)
    rm = np.asarray(x_u['RM'], float); rr = np.maximum(np.asarray(x_u['RR'], float), 0.0)
    sgn = np.where(rm >= 0, 1.0, -1.0)
    A_ = np.concatenate([[fm], sgn * np.sqrt(rr)])
    B_ = np.concatenate([[fm], rm / fm])
    starts = [(A_, d0), (B_, d0)]
    for i in range(n_elem):
        S = A_.copy(); S[1 + i] *= -1.0
        starts.append((S, d0))
    if prev_F is not None:
        starts.insert(0, (np.asarray(prev_F, float), d0))
    return starts


# ── Relaxed variants of the IMA ───────────────────────────────────────────────

def minima_mask(q: np.ndarray, curves: list, window_dex: float = 0.2,
                frac: float = 0.3) -> np.ndarray:
    """True at q inside a form-factor minimum of any curve in `curves`.

    A point is "in a minimum" when the (3-point median smoothed) curve is below
    frac × the smaller of the highest values within ±window_dex (in log10 q) on its left
    and on its right, i.e. both neighbouring sides are clearly higher.  Monotonic decay
    (Guinier, Porod) is never flagged.
    """
    from scipy.ndimage import median_filter
    lq = np.log10(q)
    mask = np.zeros(len(q), bool)
    for y in curves:
        y = median_filter(np.maximum(np.asarray(y, float), 0.0), size=3, mode='nearest')
        for i in range(len(q)):
            left = y[(lq >= lq[i] - window_dex) & (lq <= lq[i])].max()
            right = y[(lq >= lq[i]) & (lq <= lq[i] + window_dex)].max()
            if y[i] < frac * min(left, right):
                mask[i] = True
    return mask


def smooth_cs_ratio(q, I_MM, I_RM, I_RR, s_MM, s_RR, window_dex: float = 0.15,
                    snr_min: float = 3.0) -> np.ndarray:
    """Smooth estimate ρ(q) ∈ [0, 1] of I_RM²/(I_MM·I_RR) from an unconstrained fit.

    The raw ratio is only used where I_MM and I_RR are both ≥ snr_min·σ; it is clipped to
    [0, 1] and replaced by the median of the (up to 7) nearest reliable points within
    ±window_dex (log10 q).  Where there is no reliable point in the window, ρ = 1 (exact IMA).
    """
    q = np.asarray(q, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = I_RM ** 2 / (I_MM * I_RR)
    good = (np.isfinite(r) & (I_MM > snr_min * s_MM) & (I_RR > snr_min * s_RR)
            & (I_MM > 0) & (I_RR > 0))
    r = np.clip(np.where(good, r, np.nan), 0.0, 1.0)
    lq = np.log10(q)
    rho = np.ones(len(q))
    for i in range(len(q)):
        dist = np.where(good, np.abs(lq - lq[i]), np.inf)
        near = np.argsort(dist)[:7]
        near = near[dist[near] <= window_dex]
        if near.size:
            rho[i] = float(np.median(r[near]))
    return np.clip(rho, 0.0, 1.0)


def combine_by_mask(res_in: dict, res_out: dict, mask: np.ndarray) -> dict:
    """Multi-element result: partials/errors of res_in where mask is True, else res_out."""
    out = dict(res_out)
    out['partials'] = np.where(mask[None, :], res_in['partials'], res_out['partials'])
    out['errors'] = np.where(mask[None, :], res_in['errors'], res_out['errors'])
    return out


# ── Direct decomposition ──────────────────────────────────────────────────────

def decompose(
    q: np.ndarray,
    I_matrix: np.ndarray,
    sigma_matrix: np.ndarray,
    fp: np.ndarray,
    fpp: np.ndarray,
    method: str = 'WLS',
    nonneg: bool = True,
    enforce_cs: bool = False,
    ima: bool = False,
) -> tuple[np.ndarray, ...]:
    """
    Decompose energy-resolved SAXS into partial structure factors.

    ima        : Isotropic Monodisperse Approximation — force I_RM² = I_MM·I_RR
                 (fit amplitudes F_M ≥ 0, F_R); overrides nonneg / enforce_cs

    method     : 'WLS' (default) or 'OLS'
    nonneg     : constrain I_MM ≥ 0 and I_RR ≥ 0 (physical: |F|² terms)
    enforce_cs : also constrain I_RM² ≤ I_MM·I_RR (implies the above)

    Returns
    -------
    I_MM, I_RM, I_RR, σ_MM, σ_RM, σ_RR  — each (NQ,)
    """
    A  = build_A(fp, fpp)
    NQ = len(q)
    lb = [0.0, -np.inf, 0.0] if (nonneg or enforce_cs) else None
    cs = [(0, 1, 2)] if enforce_cs else None
    parts = np.zeros((3, NQ))
    errs  = np.zeros((3, NQ))
    for j in range(NQ):
        sig = np.maximum(sigma_matrix[:, j], 1e-30)
        if ima:
            parts[:, j], errs[:, j] = solve_partials(A, I_matrix[:, j], sig, method, ima=True)
            _tick()
            continue
        sol, e = _solve(A, I_matrix[:, j], 1.0 / sig, method, lb, cs)
        parts[:, j] = sol
        errs[:, j]  = e
        _tick()
    return parts[0], parts[1], parts[2], errs[0], errs[1], errs[2]


# ── Difference decomposition ──────────────────────────────────────────────────

def build_A_diff(
    fp: np.ndarray,
    fpp: np.ndarray,
    ref_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the 2-column difference design matrix.

    Subtracting reference energy E_ref cancels I_MM:
        ΔI(q, E_i) = I(q,E_i) - I(q,E_ref)
                   = 2[f'_i - f'_ref]·I_RM  +  [(f'²+f''²)_i - (f'²+f''²)_ref]·I_RR

    Returns
    -------
    A_diff : (N_E-1, 2)   rows in same order as rows_mask
    rows_mask : bool array — True for rows kept (all except ref_idx)
    """
    mask   = np.ones(len(fp), dtype=bool)
    mask[ref_idx] = False
    fp_d   = fp[mask]  - fp[ref_idx]
    f2_d   = (fp[mask]**2 + fpp[mask]**2) - (fp[ref_idx]**2 + fpp[ref_idx]**2)
    A_diff = np.column_stack([2.0 * fp_d, f2_d])
    return A_diff, mask


def decompose_difference(
    q: np.ndarray,
    I_matrix: np.ndarray,
    sigma_matrix: np.ndarray,
    fp: np.ndarray,
    fpp: np.ndarray,
    ref_idx: int = 0,
    method: str = 'WLS',
    nonneg: bool = True,
) -> tuple[np.ndarray, ...]:
    """
    Difference ASAXS decomposition — recovers I_RM and I_RR only.

    I_MM (energy-independent) cancels on subtraction; this mode is more
    robust because it removes systematic background and reduces κ.

    method : 'WLS' (default) or 'OLS'
    nonneg : constrain I_RR ≥ 0 (I_RM is signed; there is no I_MM here)

    Returns
    -------
    I_RM, I_RR, σ_RM, σ_RR  — each (NQ,)
    """
    A_diff, mask = build_A_diff(fp, fpp, ref_idx)
    NQ = len(q)
    parts = np.zeros((2, NQ))
    errs  = np.zeros((2, NQ))

    I_ref   = I_matrix[ref_idx]
    sig_ref = sigma_matrix[ref_idx]

    for j in range(NQ):
        dI  = I_matrix[mask, j] - I_ref[j]
        # Combined σ for subtracted data: sqrt(σ_i² + σ_ref²)
        sig = np.sqrt(sigma_matrix[mask, j]**2 + sig_ref[j]**2)
        sig = np.maximum(sig, 1e-30)
        sol, e = _solve(A_diff, dI, 1.0 / sig, method,
                        [-np.inf, 0.0] if nonneg else None)
        parts[:, j] = sol
        errs[:, j]  = e
        _tick()

    return parts[0], parts[1], errs[0], errs[1]


# ── Stuhrmann analysis ────────────────────────────────────────────────────────

def stuhrmann_analysis(
    q: np.ndarray,
    I_matrix: np.ndarray,
    sigma_matrix: np.ndarray,
    fp: np.ndarray,
    fpp: np.ndarray,
) -> dict:
    """
    Stuhrmann plot: I(q≈0, E) = I_MM(0) + 2f'·I_RM(0) + (f'²+f''²)·I_RR(0).

    Fits a quadratic in f':  I(0,E) = a·f'² + b·f' + c
    so:  I_RR(0) = a,  I_RM(0) = b/2,  I_MM(0) = c - a·f''²_avg

    Returns dict with keys: fp2, I0, I0_sigma, a, b, c, fit_I0,
                             I_MM_0, I_RM_0, I_RR_0, kappa
    """
    I0    = I_matrix[:, 0]
    sig0  = sigma_matrix[:, 0]
    fp2   = fp**2
    f2tot = fp**2 + fpp**2

    # Quadratic fit in f' (equivalent to linear in [1, f', f'²+f''²])
    A = build_A(fp, fpp)
    w = 1.0 / np.maximum(sig0, 1e-30)
    sol, errs = _wls_with_errors(A, I0, w)
    I_MM_0, I_RM_0, I_RR_0 = sol

    kappa = condition_number(fp, fpp)

    # Smooth fit curve over f' range.
    # Sort by fp before interpolating: fp is non-monotonic when energies cross
    # the absorption edge, and np.interp requires increasing xp.
    _sort   = np.argsort(fp)
    fp_fit  = np.linspace(fp.min(), fp.max(), 200)
    fpp_fit = np.interp(fp_fit, fp[_sort], fpp[_sort])
    I0_fit  = I_MM_0 + 2 * fp_fit * I_RM_0 + (fp_fit**2 + fpp_fit**2) * I_RR_0

    return dict(
        fp=fp, fp2=fp2, I0=I0, I0_sigma=sig0,
        fp_fit=fp_fit, I0_fit=I0_fit,
        I_MM_0=I_MM_0, I_RM_0=I_RM_0, I_RR_0=I_RR_0,
        sigma_MM_0=errs[0], sigma_RM_0=errs[1], sigma_RR_0=errs[2],
        kappa=kappa,
    )


# ── Multi-element decomposition ───────────────────────────────────────────────

def partial_names_multi(n_elem: int, include_cross: bool = False) -> list:
    """Ordered list of partial structure factor names for N elements.
    Order: I_MM, I_R1M,..,I_RNM, I_R1R1,..,I_RNRN[, I_R1R2,..,I_R(N-1)RN]

    include_cross: include cross-terms I_RiRj (i≠j).  Default False because
    for the typical ASAXS experiment where each element's edge is scanned
    separately, f'_j is approximately constant at element-i's edge energies,
    making the I_RiRj column proportional to the I_RiM column → near-singular
    design matrix and unreliable estimates.  Set True only when energies are
    chosen so that both f'_i and f'_j vary simultaneously.
    """
    names = ['I_MM']
    for i in range(n_elem):
        names.append(f'I_R{i+1}M')
    for i in range(n_elem):
        names.append(f'I_R{i+1}R{i+1}')
    if include_cross:
        for i in range(n_elem):
            for j in range(i+1, n_elem):
                names.append(f'I_R{i+1}R{j+1}')
    return names


def build_A_multi(elements: list, include_cross: bool = False) -> np.ndarray:
    """Build (N_E, n_cols) design matrix for N resonant elements.
    elements: list of (fp, fpp) array pairs.
    Column order matches partial_names_multi(include_cross=include_cross).
    """
    N_E = len(elements[0][0])
    cols = [np.ones(N_E)]
    for fp, fpp in elements:
        cols.append(2.0 * fp)
    for fp, fpp in elements:
        cols.append(fp**2 + fpp**2)
    if include_cross:
        for i in range(len(elements)):
            for j in range(i+1, len(elements)):
                fp_i, fpp_i = elements[i]
                fp_j, fpp_j = elements[j]
                cols.append(2.0 * (fp_i*fp_j + fpp_i*fpp_j))
    return np.column_stack(cols)


def condition_number_multi(elements: list, include_cross: bool = False) -> float:
    return float(np.linalg.cond(build_A_multi(elements, include_cross=include_cross)))


def _multi_constraints(names: list, n_elem: int, nonneg: bool,
                       enforce_cs: bool) -> tuple[list | None, list | None]:
    """Column lower bounds and C-S triples for a partial_names_multi layout."""
    if not (nonneg or enforce_cs):
        return None, None
    lb = np.full(len(names), -np.inf)
    lb[names.index('I_MM')] = 0.0
    for i in range(n_elem):
        lb[names.index(f'I_R{i+1}R{i+1}')] = 0.0
    cs = None
    if enforce_cs:
        cs = [(names.index('I_MM'), names.index(f'I_R{i+1}M'),
               names.index(f'I_R{i+1}R{i+1}')) for i in range(n_elem)]
    return lb, cs


def _ima_per_edge(A_ext, I_use, sig_use, names, N_elem, unique_groups, edge_groups,
                  N_groups, method, parts, errs, C_local, RM_idx, RR_idx, MM_idx,
                  rho=None) -> None:
    """IMA fit for the per-edge extended matrix.  parts[:, q] already holds the
    unconstrained solution (used for starting values)."""
    A_phys = A_ext[:, N_groups:]
    # A_phys columns are RiM, RiRi, RiRj in the same order as `names` after I_MM
    A = np.column_stack([np.ones(A_phys.shape[0]), A_phys])
    pairs = _ima_pairs(names)
    # offsets of every group except the first (gauge: δ_first = 0)
    offs = np.column_stack([(edge_groups == g).astype(float) for g in unique_groups[1:]])
    ols = method == 'OLS'
    rm = [RM_idx[i] for i in range(N_elem)]; rr = [RR_idx[i] for i in range(N_elem)]
    prev, prev_d = None, None
    for qi in range(I_use.shape[1]):
        sig = np.maximum(sig_use[:, qi], 1e-30)
        w = 1.0 / sig
        d0 = np.zeros(offs.shape[1]) if prev_d is None else prev_d
        if prev_d is None:
            c0 = C_local[:, qi]
            base = c0[int(unique_groups[0])] if 0 <= int(unique_groups[0]) < N_elem else 0.0
            d0 = np.array([(c0[int(g)] - base) if 0 <= int(g) < N_elem and np.isfinite(c0[int(g)])
                           and np.isfinite(base) else 0.0 for g in unique_groups[1:]])
        st = _ima_starts({'MM': parts[MM_idx, qi], 'RM': parts[rm, qi], 'RR': parts[rr, qi]},
                         prev, N_elem, d0)
        F, d, p, e, _ = _ima_solve(A, I_use[:, qi], np.ones_like(w) if ols else w,
                                   pairs, N_elem + 1, st, offs=offs, ols=ols,
                                   c=_ima_coeffs(pairs, None if rho is None else rho[qi]))
        parts[:, qi], errs[:, qi], prev, prev_d = p, e, F, d
        c = np.full(N_elem, np.nan)
        level = F[0] ** 2
        for k, g in enumerate(unique_groups):
            gi = int(g)
            if 0 <= gi < N_elem:
                c[gi] = level + (0.0 if k == 0 else d[k - 1])
        C_local[:, qi] = c
        _tick()


def decompose_multi_per_edge(
    q: np.ndarray,
    I_matrix: np.ndarray,
    sigma_matrix: np.ndarray,
    elements: list,
    edge_groups: np.ndarray,
    beta: np.ndarray | None = None,
    include_cross: bool = True,
    method: str = 'WLS',
    nonneg: bool = True,
    enforce_cs: bool = False,
    ima: bool = False,
    rho: np.ndarray | None = None,
) -> dict:
    """Global WLS with per-edge offset columns for N-element ASAXS.

    Builds an extended design matrix:

        A_ext = [1_{g0}, 1_{g1}, ...,               ← per-edge indicator offsets
                 2f'_1, 2f'_2, ...,                  ← I_RiM physical columns
                 f'_1²+f''_1², f'_2²+f''_2², ...,   ← I_RiRi physical columns
                 2(f'_1·f'_2+f''_1·f''_2), ...]      ← I_RiRj cross-terms (if include_cross)

    The indicator columns absorb cross-edge absolute-scale mismatch without
    restricting the physical parameters to a single edge's data.  All physical
    parameters are fitted jointly across every edge.

    include_cross=True (default): include cross-terms I_RiRj (i<j).  These are
    NOT collinear in this matrix because the cross-term column varies with f'_i
    at edge-i energies and with f'_j at edge-j energies — distinct patterns that
    the per-edge indicator columns cannot replicate.  Omitting cross-terms when
    they are physically present biases I_RiRi and I_RjRj (the unmodelled signal
    is absorbed into the diagonal partials).

    I_MM is estimated as the average of the per-edge intercepts after
    subtracting each edge's mean contribution from the other elements.

    nonneg: I_RiRi ≥ 0 inside the solve; I_MM (derived afterwards) is clipped
            at 0.
    ima: Isotropic Monodisperse Approximation (see decompose_multi).  The amplitudes
            F_M ≥ 0, F_Ri are fitted jointly with additive offsets δ_g of the edge
            groups other than the first (δ = 0 there, so I_MM = F_M² is the level of
            the first group).  C_local[g] = F_M² + δ_g.  Overrides nonneg / enforce_cs.
    enforce_cs: because I_MM is not a column of the extended fit, I_RiM² ≤
            I_MM·I_RiRi is applied afterwards by raising I_RiRi to
            I_RiM²/I_MM where violated (not a joint constrained fit); where
            I_MM is clipped to 0, I_RiM is set to 0.
    """
    N_elem = len(elements)
    NQ     = len(q)
    NE     = I_matrix.shape[0]
    names  = partial_names_multi(N_elem, include_cross=include_cross)
    n_cols = len(names)
    parts  = np.zeros((n_cols, NQ))
    errs   = np.zeros((n_cols, NQ))

    if beta is not None and len(beta) > 1:
        scale   = beta[edge_groups]
        I_use   = I_matrix    / scale[:, None]
        sig_use = sigma_matrix / scale[:, None]
    else:
        I_use   = I_matrix
        sig_use = sigma_matrix

    RM_idx  = {i: names.index(f'I_R{i+1}M')      for i in range(N_elem)}
    RR_idx  = {i: names.index(f'I_R{i+1}R{i+1}') for i in range(N_elem)}
    MM_idx  = names.index('I_MM')
    # Cross-term indices (only if include_cross)
    cross_pairs = [(i, j) for i in range(N_elem) for j in range(i+1, N_elem)] \
                  if include_cross else []
    RC_idx  = {(i, j): names.index(f'I_R{i+1}R{j+1}') for i, j in cross_pairs}

    unique_groups = np.unique(edge_groups)
    N_groups      = len(unique_groups)

    if N_groups <= 1:
        # Single group: fall back to standard 3-param fit (no cross-term for 1 element)
        fp0, fpp0 = elements[0]
        A = build_A(fp0, fpp0)
        if ima:
            p3 = np.zeros((3, NQ)); e3 = np.zeros((3, NQ))
            _ima_direct(A, I_use, sig_use, ['I_MM', 'I_R1M', 'I_R1R1'], 1, method, p3, e3, rho=rho)
            for src, idx in enumerate((MM_idx, RM_idx[0], RR_idx[0])):
                parts[idx], errs[idx] = p3[src], e3[src]
            return {'names': names, 'partials': parts, 'errors': errs,
                    'C_local': parts[[MM_idx], :]}
        lb1 = [0.0, -np.inf, 0.0] if (nonneg or enforce_cs) else None
        cs1 = [(0, 1, 2)] if enforce_cs else None
        for j in range(NQ):
            sig = np.maximum(sig_use[:, j], 1e-30)
            sol, e = _solve(A, I_use[:, j], 1.0 / sig, method, lb1, cs1)
            parts[MM_idx,    j] = sol[0]; errs[MM_idx,    j] = e[0]
            parts[RM_idx[0], j] = sol[1]; errs[RM_idx[0], j] = e[1]
            parts[RR_idx[0], j] = sol[2]; errs[RR_idx[0], j] = e[2]
            _tick()
        C_local = parts[[MM_idx], :]
        return {'names': names, 'partials': parts, 'errors': errs, 'C_local': C_local}

    # Extended design matrix:
    #   cols 0 .. N_groups-1              : indicator 1_{g_k}
    #   cols N_groups .. N_groups+N-1     : 2·f'_i
    #   cols N_groups+N .. N_groups+2N-1  : f'_i²+f''_i²
    #   cols N_groups+2N ..               : cross-terms 2(f'_i·f'_j+f''_i·f''_j)
    n_ext = N_groups + 2 * N_elem + len(cross_pairs)
    A_ext = np.zeros((NE, n_ext))
    for k, g in enumerate(unique_groups):
        A_ext[edge_groups == g, k] = 1.0
    for i, (fp_i, fpp_i) in enumerate(elements):
        A_ext[:, N_groups + i]          = 2.0 * fp_i
        A_ext[:, N_groups + N_elem + i] = fp_i**2 + fpp_i**2
    for c, (i, j) in enumerate(cross_pairs):
        fp_i, fpp_i = elements[i]
        fp_j, fpp_j = elements[j]
        A_ext[:, N_groups + 2*N_elem + c] = 2.0 * (fp_i*fp_j + fpp_i*fpp_j)

    lb_ext = None
    if nonneg or enforce_cs:
        lb_ext = np.full(n_ext, -np.inf)
        lb_ext[N_groups + N_elem: N_groups + 2 * N_elem] = 0.0   # I_RiRi ≥ 0

    C_local    = np.full((N_elem, NQ), np.nan)
    # Physical part of WLS solution for each q (used to recover I_MM)
    phys_sols  = np.zeros((n_ext - N_groups, NQ))

    for qi in range(NQ):
        sig = np.maximum(sig_use[:, qi], 1e-30)
        sol, e = _solve(A_ext, I_use[:, qi], 1.0 / sig, method, lb_ext)
        phys_sols[:, qi] = sol[N_groups:]
        for k, g in enumerate(unique_groups):
            gi = int(g)
            if 0 <= gi < N_elem:
                C_local[gi, qi] = sol[k]
        for i in range(N_elem):
            parts[RM_idx[i], qi]  = sol[N_groups + i]
            errs[RM_idx[i],  qi]  = e[N_groups + i]
            parts[RR_idx[i], qi]  = sol[N_groups + N_elem + i]
            errs[RR_idx[i],  qi]  = e[N_groups + N_elem + i]
        for c, (i, j) in enumerate(cross_pairs):
            parts[RC_idx[(i, j)], qi] = sol[N_groups + 2*N_elem + c]
            errs[RC_idx[(i, j)],  qi] = e[N_groups + 2*N_elem + c]
        _tick()

    # I_MM: weighted mean of (data − physical column contributions) over ALL energies.
    # Using the per-edge indicator mean would absorb cross-term means into C_local[i],
    # requiring corrections that introduce approximation error (~0.6% bias at low q).
    # The direct weighted-mean approach is equivalent to M4 (single constant) for I_MM
    # while keeping per-edge offsets for the physical parameters.
    A_phys = A_ext[:, N_groups:]  # physical columns only
    for qi in range(NQ):
        sig     = np.maximum(sig_use[:, qi], 1e-30)
        w2      = (1.0 / sig) ** 2
        residual = I_use[:, qi] - A_phys @ phys_sols[:, qi]
        total_w2 = float(np.sum(w2))
        parts[MM_idx, qi] = float(np.sum(w2 * residual) / total_w2)
        errs[MM_idx, qi]  = float(1.0 / np.sqrt(total_w2))

    if ima:
        _ima_per_edge(A_ext, I_use, sig_use, names, N_elem, unique_groups, edge_groups,
                      N_groups, method, parts, errs, C_local, RM_idx, RR_idx, MM_idx, rho=rho)
        return {'names': names, 'partials': parts, 'errors': errs, 'C_local': C_local}

    if nonneg or enforce_cs:
        np.maximum(parts[MM_idx], 0.0, out=parts[MM_idx])
    if enforce_cs:
        for i in range(N_elem):
            for qi in range(NQ):
                mm = parts[MM_idx, qi]
                if mm > 0:
                    parts[RR_idx[i], qi] = max(parts[RR_idx[i], qi],
                                               parts[RM_idx[i], qi] ** 2 / mm)
                else:                       # I_MM clipped to 0 → I_RiM must be 0
                    parts[RM_idx[i], qi] = 0.0

    return {'names': names, 'partials': parts, 'errors': errs, 'C_local': C_local}


def _ima_coeffs(pairs: list, rho_q) -> np.ndarray | None:
    """√ρ on the off-diagonal partials, 1 on the diagonal ones (None if ρ is not given)."""
    if rho_q is None:
        return None
    return np.array([1.0 if a == b else np.sqrt(float(np.clip(rho_q, 0.0, 1.0)))
                     for a, b in pairs])


def _ima_direct(A, I_use, sig_use, names, n_elem, method, parts, errs, rho=None) -> None:
    """IMA fit at every q for a plain (no offset columns) design matrix; fills parts/errs.
    rho : optional (NQ,) ratio ρ(q) ≤ 1 → relaxed IMA, I_RiM² = ρ·I_MM·I_RiRi."""
    pairs = _ima_pairs(names)
    mm, rm, rr = (names.index('I_MM'),
                  [names.index(f'I_R{i+1}M') for i in range(n_elem)],
                  [names.index(f'I_R{i+1}R{i+1}') for i in range(n_elem)])
    ols = method == 'OLS'
    prev = None
    for j in range(I_use.shape[1]):
        sig = np.maximum(sig_use[:, j], 1e-30)
        w = 1.0 / sig
        x_u, _ = _ols_with_errors(A, I_use[:, j]) if ols else _wls_with_errors(A, I_use[:, j], w)
        st = _ima_starts({'MM': x_u[mm], 'RM': x_u[rm], 'RR': x_u[rr]}, prev, n_elem, [])
        F, _, p, e, _ = _ima_solve(A, I_use[:, j], np.ones_like(w) if ols else w,
                                   pairs, n_elem + 1, st, ols=ols,
                                   c=_ima_coeffs(pairs, None if rho is None else rho[j]))
        parts[:, j], errs[:, j], prev = p, e, F
        _tick()


def decompose_multi(
    q: np.ndarray,
    I_matrix: np.ndarray,
    sigma_matrix: np.ndarray,
    elements: list,
    beta: np.ndarray | None = None,
    edge_groups: np.ndarray | None = None,
    include_cross: bool = False,
    method: str = 'WLS',
    nonneg: bool = True,
    enforce_cs: bool = False,
    ima: bool = False,
    rho: np.ndarray | None = None,
) -> dict:
    """Multi-element direct decomposition.
    elements: list of (fp, fpp) pairs.
    beta: optional (N_elem,) normalization vector — element 0 is reference (1.0),
          each element-i dataset is divided by beta[i] before solving.
    edge_groups: optional (N_E,) int array assigning each energy to an element index.
    include_cross: include cross-terms I_RiRj in the model (see partial_names_multi).
    method: 'WLS' (default) or 'OLS'
    nonneg: constrain I_MM ≥ 0 and every I_RiRi ≥ 0 (cross-terms stay signed)
    enforce_cs: also constrain I_RiM² ≤ I_MM·I_RiRi for every element
    ima: Isotropic Monodisperse Approximation — every partial is a product of real
         amplitudes, I_ij = F_i·F_j (F_M ≥ 0), so I_RiM² = I_MM·I_RiRi holds as an
         equality (and I_RiRj = F_Ri·F_Rj).  Overrides nonneg / enforce_cs.
    rho: optional (NQ,) ratio ρ(q) ∈ [0, 1] (with ima=True): relaxed IMA, off-diagonal
         partials scaled by √ρ so that I_RiM² = ρ·I_MM·I_RiRi (ρ = 1 is the exact IMA).
    Returns dict with keys:
      'names'    : list of partial names (length n_cols)
      'partials' : ndarray (n_cols, NQ) — best-fit values
      'errors'   : ndarray (n_cols, NQ) — 1σ propagated errors
    """
    A     = build_A_multi(elements, include_cross=include_cross)
    names = partial_names_multi(len(elements), include_cross=include_cross)
    NQ    = len(q)
    n_cols = A.shape[1]
    parts = np.zeros((n_cols, NQ))
    errs  = np.zeros((n_cols, NQ))

    I_use   = I_matrix
    sig_use = sigma_matrix
    if beta is not None and edge_groups is not None and len(beta) > 1:
        scale   = beta[edge_groups]           # (N_E,)
        I_use   = I_matrix    / scale[:, None]
        sig_use = sigma_matrix / scale[:, None]

    lb, cs = _multi_constraints(names, len(elements), nonneg, enforce_cs)
    if ima:
        _ima_direct(A, I_use, sig_use, names, len(elements), method, parts, errs, rho=rho)
        return {'names': names, 'partials': parts, 'errors': errs}
    for j in range(NQ):
        sig = np.maximum(sig_use[:, j], 1e-30)
        sol, e = _solve(A, I_use[:, j], 1.0 / sig, method, lb, cs)
        parts[:, j] = sol
        errs[:, j]  = e
        _tick()
    return {'names': names, 'partials': parts, 'errors': errs}


# ── Cross-edge normalization ───────────────────────────────────────────────────

def compute_edge_groups(elements: list) -> np.ndarray:
    """Assign each energy to the element with the highest f'' at that energy.

    At an absorption edge f'' peaks sharply, so the element with the largest
    f'' at energy E_i is the one whose edge dataset that measurement belongs to.

    elements: list of (fp, fpp) array pairs (same format as build_A_multi).
    Returns int array of shape (N_E,) with values in {0, ..., N_elem-1}.

    NOTE: this can fail when tabulated (Cromer-Mann) f'' values are used,
    because the white-line enhancement is absent and one element's f'' may
    dominate all energies.  Prefer compute_edge_groups_by_energy() when
    element Z/shell and measurement energies are available.
    """
    if len(elements) <= 1:
        return np.zeros(len(elements[0][1]), dtype=int)
    fpp_stack = np.column_stack([fpp for _, fpp in elements])  # (N_E, N_elem)
    return np.argmax(fpp_stack, axis=1).astype(int)


def compute_edge_groups_by_energy(
    elem_meta: list,
    energies_keV: np.ndarray,
) -> np.ndarray:
    """Assign each measurement energy to the nearest element edge.

    This is more reliable than compute_edge_groups() when using tabulated
    (Cromer-Mann) f'' values that lack the true white-line enhancement.

    elem_meta : list of dicts with keys 'Z' (int) and 'shell' (str, e.g. 'K', 'L3') and,
                optionally, 'dE_eV' — the measured-minus-tabulated edge offset, added to the edge.
    energies_keV : (N_E,) array of measurement energies in keV.
    Returns int array of shape (N_E,) with values in {0, ..., N_elem-1}.
    """
    try:
        import xraydb
    except ImportError:
        # Fall back to equal assignment
        N_E = len(energies_keV)
        return np.zeros(N_E, dtype=int)

    edge_eV = []
    for m in elem_meta:
        Z = m.get('Z', 0)
        shell = m.get('shell', '')
        try:
            e = float(xraydb.xray_edge(Z, shell).energy) + float(m.get('dE_eV', 0.0))   # eV
        except Exception:
            e = float('inf')
        edge_eV.append(e)

    energies_eV = np.asarray(energies_keV) * 1000.0
    # distance of each energy to each element's edge (absolute difference in eV)
    dists = np.column_stack([np.abs(energies_eV - e) for e in edge_eV])
    return np.argmin(dists, axis=1).astype(int)


def estimate_normalization_lowq(
    q: np.ndarray,
    I_matrix: np.ndarray,
    edge_groups: np.ndarray,
    q_frac: float = 0.05,
) -> np.ndarray:
    """Estimate relative edge-group normalizations from the low-q intensity ratio.

    At low q, I(q,E) ≈ I_MM(q) for all energies because the anomalous
    contributions 2f'·I_RM and (f'²+f''²)·I_RR are small compared to I_MM.
    The ratio of median intensities across edge groups therefore estimates the
    relative normalization: β_i = <I(q_low, E∈group_i)> / <I(q_low, E∈group_0)>.

    Assumptions:
      - Data are in absolute units with absorption/transmission corrections applied.
      - Anomalous contrast is small (I_RM ≲ 5% of I_MM at low q).
        For large anomalous contrast, the estimate will be biased.
      - The lowest `q_frac` fraction of the q-range is in the Guinier/near-Guinier
        regime where I(q) is nearly energy-independent.

    q_frac : fraction of q range to use (default 5%, i.e. bottom 5% of q values).
    Returns beta array of shape (N_elem,) with beta[0] = 1.0 (group 0 is reference).
    beta[i] > 1 means group i has higher absolute intensity than the reference.
    Divide group i's data by beta[i] to bring it to the reference scale.
    """
    N_elem = int(edge_groups.max()) + 1 if len(edge_groups) > 0 else 1
    if N_elem <= 1:
        return np.ones(1)

    # Check that every group has at least one energy point
    present = set(int(g) for g in edge_groups)
    if len(present) < N_elem:
        missing = [i for i in range(N_elem) if i not in present]
        raise ValueError(
            f'Edge groups {missing} have no energy points assigned')

    n_lq = max(3, int(len(q) * q_frac))
    sort_idx = np.argsort(q)
    I_lq = I_matrix[:, sort_idx[:n_lq]]   # (N_E, n_lq)

    group_medians = np.ones(N_elem)
    for g in range(N_elem):
        mask = edge_groups == g
        if mask.any():
            val = float(np.median(I_lq[mask, :]))
            group_medians[g] = val if np.isfinite(val) and val > 0 else 1.0

    beta = group_medians / group_medians[0]
    return np.where(np.isfinite(beta) & (beta > 0), beta, 1.0)
