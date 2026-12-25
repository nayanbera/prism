"""Statistical sufficiency of an energy-dependent data set for the resonant terms.

Per q the intensities follow a linear model in the partials,
    I(q, E_i) = I_MM + 2 f'_i I_RM + (f'_i² + f''_i²) I_RR          (direct)
    ΔI_i      =        2 Δf'_i I_RM + Δ(f'²+f''²)_i I_RR             (difference),
fitted here by unconstrained (weighted) least squares, the standard in which
parameter covariances and F-tests are exact for Gaussian noise.  Reported:

  · σ and signal-to-noise |x|/σ of every partial (σ also rescaled by √χ²_red when χ²_red>1)
  · variance-inflation factor of I_RR (how much worse than if I_MM, I_RM were known)
  · F-test p-values: is I_RR needed?  are I_RM and I_RR (any resonant term) needed?
  · χ²_red per q and the global χ² p-value (does the model describe the data?)
  · conditioning of the energy design (column-normalised condition number, effective rank)
Only random noise is covered.  Systematic errors (edge offset, monitor drift, wrong f')
are not in σ; ``offset_sensitivity`` shows how much I_RR moves for a shifted f′/f″.
"""

from __future__ import annotations
import numpy as np
from scipy import stats


def design(fp, fpp, diff=False, ref_idx=0):
    """(A, rows_mask, names).  Difference mode drops the reference row."""
    fp = np.asarray(fp, float); fpp = np.asarray(fpp, float)
    if not diff:
        A = np.column_stack([np.ones(len(fp)), 2 * fp, fp ** 2 + fpp ** 2])
        return A, np.ones(len(fp), bool), ['I_MM', 'I_RM', 'I_RR']
    mask = np.ones(len(fp), bool); mask[ref_idx] = False
    f2 = fp ** 2 + fpp ** 2
    A = np.column_stack([2 * (fp[mask] - fp[ref_idx]), f2[mask] - f2[ref_idx]])
    return A, mask, ['I_RM', 'I_RR']


def _wls(A, b, sig):
    w = 1.0 / sig
    Aw, bw = A * w[:, None], b * w
    x, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
    r = bw - Aw @ x
    try:
        cov = np.linalg.inv(Aw.T @ Aw)
    except np.linalg.LinAlgError:
        cov = np.full((A.shape[1],) * 2, np.nan)
    return x, cov, float(r @ r)


def _chi2(A, b, sig):
    if A.shape[1] == 0:
        return float(np.sum((b / sig) ** 2))
    return _wls(A, b, sig)[2]


def conditioning(A):
    """Column-normalised condition number and effective rank (singular values > 1 % of max)."""
    An = A / np.maximum(np.linalg.norm(A, axis=0), 1e-300)
    s = np.linalg.svd(An, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf
    return cond, int(np.sum(s > 0.01 * s[0]))


def data_sufficiency(q, I, sigma, fp, fpp, diff=False, ref_idx=0, method='WLS',
                     snr_target=3.0, p_level=0.01):
    """Per-q statistics.  I, sigma: (N_E, N_q)."""
    q = np.asarray(q, float)
    I = np.asarray(I, float); sigma = np.maximum(np.asarray(sigma, float), 1e-30)
    A, mask, names = design(fp, fpp, diff, ref_idx)
    NQ, p = len(q), A.shape[1]
    ires = names.index('I_RR')
    out = dict(q=q, names=names, snr={n: np.full(NQ, np.nan) for n in names},
               sigma={n: np.full(NQ, np.nan) for n in names},
               value={n: np.full(NQ, np.nan) for n in names},
               vif_RR=np.full(NQ, np.nan), p_RR=np.full(NQ, np.nan),
               p_resonant=np.full(NQ, np.nan), chi2_red=np.full(NQ, np.nan),
               dof=0, diff=diff, snr_target=snr_target, p_level=p_level)
    n_rows = int(mask.sum())
    dof = n_rows - p
    out['dof'] = dof
    for j in range(NQ):
        b = I[mask, j]
        sg = sigma[mask, j]
        if diff:                                   # reference noise enters every row
            b = b - I[ref_idx, j]
            sg = np.sqrt(sg ** 2 + sigma[ref_idx, j] ** 2)
        if method == 'OLS':
            sg = np.full_like(sg, np.median(sg))
        x, cov, chi2 = _wls(A, b, sg)
        scale = np.sqrt(max(1.0, chi2 / dof)) if dof > 0 else 1.0
        err = np.sqrt(np.maximum(np.diag(cov), 0)) * scale
        for k, n in enumerate(names):
            out['value'][n][j] = x[k]; out['sigma'][n][j] = err[k]
            out['snr'][n][j] = abs(x[k]) / err[k] if err[k] > 0 else np.nan
        # variance inflation of I_RR: cov_RR vs 1/(a_RR·a_RR) when the others are known
        w = 1.0 / sg
        own = 1.0 / np.sum((A[:, ires] * w) ** 2)
        out['vif_RR'][j] = cov[ires, ires] / own if own > 0 else np.nan
        if dof > 0:
            out['chi2_red'][j] = chi2 / dof
            f = lambda c0, df: (stats.f.sf(((c0 - chi2) / df) / (chi2 / dof), df, dof)
                                if chi2 > 0 else 0.0)
            keep = [k for k in range(p) if k != ires]
            out['p_RR'][j] = f(_chi2(A[:, keep], b, sg), 1)
            if not diff:
                out['p_resonant'][j] = f(_chi2(A[:, [0]], b, sg), 2)
            else:
                out['p_resonant'][j] = f(_chi2(A[:, []], b, sg), 2)
    ok = (out['snr']['I_RR'] >= snr_target) & (out['p_RR'] < p_level)
    marg = (out['snr']['I_RR'] >= 1.0) & ~ok
    out['verdict'] = np.where(ok, 2, np.where(marg, 1, 0))     # 2 determined, 1 marginal, 0 not
    cond, rank = conditioning(A)
    out['cond'], out['rank'] = cond, rank
    out['n_energies'] = int(len(fp))
    out['fp_span'] = float(np.ptp(fp))
    out['f2_span'] = float(np.ptp(np.asarray(fp) ** 2 + np.asarray(fpp) ** 2))
    if dof > 0:
        tot = np.nansum(out['chi2_red']) * dof
        out['chi2_global_p'] = float(stats.chi2.sf(tot, dof * np.isfinite(out['chi2_red']).sum()))
        out['chi2_red_global'] = float(np.nanmean(out['chi2_red']))
    else:
        out['chi2_global_p'] = np.nan; out['chi2_red_global'] = np.nan
    return out


def offset_sensitivity(q, I, sigma, fp_fpp_fn, dE_eV, delta_eV=2.0, diff=False, ref_idx=0):
    """|I_RR(offset+δ) − I_RR(offset)| / σ_RR (largest of ±δ) per q.  fp_fpp_fn(dE) → (fp, fpp)."""
    base = data_sufficiency(q, I, sigma, *fp_fpp_fn(dE_eV), diff=diff, ref_idx=ref_idx)
    worst = np.zeros(len(q))
    for s in (-delta_eV, delta_eV):
        alt = data_sufficiency(q, I, sigma, *fp_fpp_fn(dE_eV + s), diff=diff, ref_idx=ref_idx)
        worst = np.fmax(worst, np.abs(alt['value']['I_RR'] - base['value']['I_RR'])
                        / base['sigma']['I_RR'])
    return worst
