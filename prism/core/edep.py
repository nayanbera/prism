"""Energy dependence versus time evolution (beam damage) in an energy scan.

In a monotonic scan (all frames at E1, then E2, ...) "later" means "higher energy", so an
energy effect and a time artefact can look alike and no test can *prove* their absence from
that data alone.  What can be done with several frames per energy:

  A. Energy effect.  Frame scatter within an energy sets the noise (sigma is rescaled to
     the observed scatter).  Mean curves at the different energies are compared with the
     reference energy (default: lowest): chi^2 between energies and the band ratios
     R_e,b = <I_e / I_ref> in a low / mid / high q band.

  B. Drift bound.  The within-energy drift rate (slope of the band ratio against time at
     fixed energy, pooled over the energies) is free of any energy effect.  Extrapolated to
     the whole scan duration it bounds the change a constant-rate time artefact can produce:
         D_b = (|slope_b| + 1.96 * err_b) * T_scan.
     Compared with the observed energy-dependent amplitude A_b = max_e |R_e,b - 1|.
     (Assumes a rate that does not depend on energy; absorbed dose changes at the edge.)

  C. Early/late halves.  The frames at each energy are split into a first and a second half:
     the same energies measured at two different times.  If the energy dependence is real
     the two halves reproduce it; a time artefact makes late differ from early.  Reported:
     chi^2 of late - early per energy, the pooled shift of the band ratios, and the
     reproducibility (correlation, slope) of the energy profiles of the two halves.

  D. Revisited energies.  If an energy is measured in separate runs (e.g. the first energy
     again at the end of the scan), first and last run are compared with an equivalence test
     (the 90 % interval of the change must lie inside +-margin).  This is the only part that
     can show that nothing changed over the scan.

``analyze`` returns all arrays (for plots) and a verdict with messages.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from . import jointfit as jf
from . import stability as st


def _prepare(datasets, energy_tol_keV, n_bins, q_range):
    idx_all = [i for i, d in enumerate(datasets)
               if d.get('energy') is not None and np.isfinite(d['energy'])]
    if len(idx_all) < 3:
        raise ValueError('need at least 3 frames with an energy')
    order, t, axis = st.order_group(datasets, idx_all)
    q, I, S = st.rebin(datasets, order, n_bins, q_range)
    row_of = {i: r for r, i in enumerate(order)}
    E = np.array([datasets[i]['energy'] for i in order], float)
    groups = []
    for g in st.group_by_energy(E, energy_tol_keV):          # indices are rows (acquisition order)
        rows = sorted(g)                                      # rows are already time-ordered
        run = [rows[0]]
        for a, b in zip(rows[:-1], rows[1:]):
            if b == a + 1:
                run.append(b)
            else:                                             # other energies in between: a new run
                groups.append(run)
                run = [b]
        groups.append(run)
    groups.sort(key=lambda r: (round(float(np.mean(E[r])), 6), r[0]))
    # groups are contiguous runs; later runs of an already measured energy are replicates
    return dict(order=order, row_of=row_of, t=t, axis=axis, q=q, I=I, S=S, E=E, groups=groups)


def _within_scale(I, S, groups):
    tot, dof = 0.0, 0
    for r in groups:
        if len(r) < 2:
            continue
        m, _ = st._wmean(I[r], S[r])
        tot += float(np.sum(((I[r] - m) / S[r]) ** 2))
        dof += (len(r) - 1) * I.shape[1]
    if dof == 0:
        return 1.0, None
    return float(np.sqrt(max(tot / dof, 1.0))), tot / dof


def sigma_scale(datasets, *, energy_tol_keV=0.002, n_bins=40, q_range=None) -> float:
    """Factor by which sigma must be multiplied to match the frame scatter within energies."""
    p = _prepare(datasets, energy_tol_keV, n_bins, q_range)
    return _within_scale(p['I'], p['S'], p['groups'])[0]


def _bands(B):
    return st._band_edges(B)


def _ratio_bands(a, sa, b, sb):
    """Band-averaged a/b with errors for binned curves a, b (length B)."""
    ed = _bands(len(a))
    out, err = np.zeros(3), np.zeros(3)
    for k in range(3):
        sl = slice(ed[k], ed[k + 1])
        r = a[sl] / b[sl]
        er = r * np.sqrt((sa[sl] / a[sl]) ** 2 + (sb[sl] / b[sl]) ** 2)
        w = 1.0 / er ** 2
        out[k] = (w * r).sum() / w.sum()
        err[k] = 1.0 / np.sqrt(w.sum())
    return out, err


def analyze(datasets, *, energy_tol_keV: float = 0.002, n_bins: int = 40, q_range=None,
            rescale_sigma: bool = True, margin: float = 0.01, ref_energy=None,
            z_trend: float = 3.0, p_flag: float = 1e-3) -> dict:
    P = _prepare(datasets, energy_tol_keV, n_bins, q_range)
    q, I, S, E, t, groups = P['q'], P['I'], P['S'].copy(), P['E'], P['t'], P['groups']
    B = I.shape[1]
    if len(groups) < 2:
        raise ValueError('need at least 2 different energies')
    scale, chi_within = _within_scale(I, S, groups)
    if not rescale_sigma:
        scale = 1.0
    S = S * scale
    names = ['low-q', 'mid-q', 'high-q']
    msgs = []
    if scale > 1.5:
        msgs.append(f'error bars are underestimated: frame scatter within an energy is x{scale:.1f} '
                    'larger than sigma (rescaled)')
    if chi_within is None:
        msgs.append('no energy has 2 or more frames: scatter, drift and early/late tests are unavailable')

    ng = len(groups)
    en = np.array([E[r].mean() for r in groups])
    tm = np.array([t[r].mean() for r in groups])
    nfr = np.array([len(r) for r in groups])
    M = [st._wmean(I[r], S[r]) for r in groups]
    ref = int(np.argmin(np.abs(en - ref_energy))) if ref_energy is not None else 0
    primary = np.ones(ng, bool)                       # first run of every energy
    for e in range(ng):
        if np.any(np.abs(en[:e] - en[e]) <= energy_tol_keV):
            primary[e] = False

    # ── A. energy effect ─────────────────────────────────────────────────────
    chi_e = np.full(ng, np.nan)
    p_e = np.full(ng, np.nan)
    R = np.ones((ng, 3))
    Rerr = np.zeros((ng, 3))
    for e in range(ng):
        R[e], Rerr[e] = _ratio_bands(M[e][0], M[e][1], M[ref][0], M[ref][1]) if e != ref else (R[e], Rerr[e])
        if e == ref or not primary[e]:
            continue
        chi_e[e], p_e[e] = st._chi2(M[e][0] - M[ref][0], M[e][1] ** 2 + M[ref][1] ** 2)
    ok = np.isfinite(chi_e)
    chi_between = float(np.sum(chi_e[ok]) * B)
    dof_b = int(ok.sum() * B)
    p_between = float(stats.chi2.sf(chi_between, dof_b))
    amp = np.max(np.abs(R[ok] - 1.0), axis=0)                  # A_b
    amp_sig = np.array([np.max(np.abs(R[ok, k] - 1.0) / Rerr[ok, k]) for k in range(3)])

    # ── B. within-energy drift and its bound ─────────────────────────────────
    T_scan = float(t.max() - t.min())
    s_e, se_e = np.full((ng, 3), np.nan), np.full((ng, 3), np.nan)
    ed = _bands(B)
    for e, r in enumerate(groups):
        if len(r) < 3:
            continue
        for k in range(3):
            sl = slice(ed[k], ed[k + 1])
            rr = I[r][:, sl] / M[e][0][sl]
            er = rr * np.sqrt((S[r][:, sl] / I[r][:, sl]) ** 2 + (M[e][1][sl] / M[e][0][sl]) ** 2)
            w = 1.0 / er ** 2
            y, ey = (w * rr).sum(1) / w.sum(1), 1.0 / np.sqrt(w.sum(1))
            s_e[e, k], se_e[e, k], _ = st._wfit_slope(t[r], y, ey)
    have = np.isfinite(s_e[:, 0])
    pooled = pooled_err = bound = drift_total = pooled_z = None
    if have.sum() >= 1:
        pooled, pooled_err = np.zeros(3), np.zeros(3)
        for k in range(3):
            w = 1.0 / se_e[have, k] ** 2
            pooled[k] = np.sum(w * s_e[have, k]) / w.sum()
            err = 1.0 / np.sqrt(w.sum())
            if have.sum() > 1:
                het = np.sum(w * (s_e[have, k] - pooled[k]) ** 2) / (have.sum() - 1)
                err *= np.sqrt(max(het, 1.0))
            pooled_err[k] = err
        pooled_z = pooled / pooled_err
        drift_total = pooled * T_scan
        bound = (np.abs(pooled) + 1.96 * pooled_err) * T_scan
    joint = None
    try:
        joint = jf.fit(q, I, S, E, t, energy_tol_keV=energy_tol_keV,
                       rescale=rescale_sigma, z_trend=z_trend)
    except ValueError as ex:
        msgs.append(f'joint fit unavailable: {ex}')
    if joint is not None:
        tau_e = np.array([joint['tau'][[r for r in rows]].mean() for rows in groups])
        pooled, pooled_err, pooled_z = joint['d'] / T_scan, joint['err'] / T_scan, joint['z']
        drift_total, bound = joint['d'], joint['bound']
        predicted = (tau_e - tau_e[ref])[:, None] * joint['d'][None, :]
    else:
        predicted = None if pooled is None else (tm - tm[ref])[:, None] * pooled[None, :]

    # ── C. early / late halves ───────────────────────────────────────────────
    early_i = [i for i, r in enumerate(groups) if len(r) >= 2]
    EL = {}
    for e in early_i:
        r = groups[e]
        h = len(r) // 2
        a, b = r[:h], r[len(r) - h:]
        Ma, Sa = st._wmean(I[a], S[a])
        Mb, Sb = st._wmean(I[b], S[b])
        EL[e] = dict(E=(Ma, Sa), L=(Mb, Sb), dt=float(t[b].mean() - t[a].mean()))
    chi_el = np.full(ng, np.nan)
    p_el = np.full(ng, np.nan)
    shift = np.full((ng, 3), np.nan)
    shift_err = np.full((ng, 3), np.nan)
    for e, d in EL.items():
        chi_el[e], p_el[e] = st._chi2(d['L'][0] - d['E'][0], d['L'][1] ** 2 + d['E'][1] ** 2)
        rr, er = _ratio_bands(d['L'][0], d['L'][1], d['E'][0], d['E'][1])
        shift[e], shift_err[e] = rr - 1.0, er
    ok_el = np.isfinite(chi_el)
    chi_el_total = p_el_total = None
    shift_pool = shift_pool_err = shift_pool_z = None
    if ok_el.any():
        chi_el_total = float(np.nansum(chi_el[ok_el]) * B)
        p_el_total = float(stats.chi2.sf(chi_el_total, int(ok_el.sum() * B)))
        shift_pool, shift_pool_err = np.zeros(3), np.zeros(3)
        for k in range(3):
            w = 1.0 / shift_err[ok_el, k] ** 2
            shift_pool[k] = np.sum(w * shift[ok_el, k]) / w.sum()
            shift_pool_err[k] = 1.0 / np.sqrt(w.sum())
        shift_pool_z = shift_pool / shift_pool_err
    # reproducibility of the energy profile in the two halves
    Rea = Rla = None
    repro_r = np.full(3, np.nan)
    repro_slope = np.full(3, np.nan)
    if ref in EL:
        both = [e for e in EL if e != ref]
        Rea = np.ones((ng, 3)); Rla = np.ones((ng, 3))
        for e in both:
            Rea[e], _ = _ratio_bands(EL[e]['E'][0], EL[e]['E'][1], EL[ref]['E'][0], EL[ref]['E'][1])
            Rla[e], _ = _ratio_bands(EL[e]['L'][0], EL[e]['L'][1], EL[ref]['L'][0], EL[ref]['L'][1])
        if len(both) >= 3:
            for k in range(3):
                x, y = Rea[both, k] - 1, Rla[both, k] - 1
                if np.ptp(x) > 0 and np.ptp(y) > 0:
                    repro_r[k] = float(np.corrcoef(x, y)[0, 1])
                    repro_slope[k] = float(np.sum(x * y) / np.sum(x * x))

    # ── D. revisited energies ────────────────────────────────────────────────
    repeats = []
    for e in range(ng):
        firsts = [f for f in range(e) if abs(en[f] - en[e]) <= energy_tol_keV and primary[f]]
        if primary[e] or not firsts:
            continue
        f = firsts[0]
        later = [g for g in range(ng) if abs(en[g] - en[e]) <= energy_tol_keV and not primary[g]]
        if e != later[-1]:
            continue                                     # compare first run with the LAST run
        rr, er = _ratio_bands(M[e][0], M[e][1], M[f][0], M[f][1])
        chi, pv = st._chi2(M[e][0] - M[f][0], M[e][1] ** 2 + M[f][1] ** 2)
        equiv = bool(np.all(np.abs(rr - 1) + 1.645 * er < margin))
        repeats.append(dict(energy=float(en[f]), n_first=int(nfr[f]), n_last=int(nfr[e]),
                            dt=float(tm[e] - tm[f]), ratio=rr, err=er, chi2_red=chi, p=pv,
                            equivalent=equiv, margin=margin))

    # ── design and verdict ───────────────────────────────────────────────────
    rho = float(stats.spearmanr(E, t)[0]) if np.ptp(E) > 0 and np.ptp(t) > 0 else float('nan')
    confounded = bool(np.isfinite(rho) and abs(rho) > 0.9 and not repeats)
    if confounded:
        msgs.append(f'energy and acquisition order are almost perfectly correlated (Spearman '
                    f'rho = {rho:+.2f}) and no energy is revisited: a time artefact cannot be '
                    'excluded by any test, only bounded (B, C below)')
    energy_sig = p_between < p_flag
    msgs.append(f'energy dependence: chi2_red between energies = {chi_between / dof_b:.2f} '
                f'(p = {p_between:.2g}); largest change vs {en[ref]:.4f} keV: ' +
                ', '.join(f'{n} {a:.2%}' for n, a in zip(names, amp)))
    time_evidence = False
    if joint is not None:
        msgs.append(f"joint fit of energy curves + drift: " +
                    ', '.join(f'{n} {d:+.2%} ± {e:.2%}' for n, d, e in
                              zip(names, joint['d'], joint['err'])) +
                    f" over the scan (p = {joint['p']:.2g}); design identifiability "
                    f"{joint['identifiability']:.0%}")
        msgs.extend(joint['messages'])
        if joint['p'] < p_flag:
            time_evidence = True
    if pooled is not None:
        for k in range(3):
            if abs(pooled_z[k]) > z_trend:
                time_evidence = True
                msgs.append(f'{names[k]} drifts: {drift_total[k]:+.2%} over the scan '
                            f'({pooled_z[k]:+.1f} sigma)')
        msgs.append('time-artefact bound over the whole scan (95 %): ' +
                    ', '.join(f'{n} <= {b:.2%}' for n, b in zip(names, bound)))
    if p_el_total is not None and p_el_total < p_flag:
        time_evidence = True
        msgs.append(f'late halves differ from early halves (chi2 p = {p_el_total:.2g})')
    if shift_pool_z is not None:
        for k in range(3):
            if abs(shift_pool_z[k]) > z_trend:
                time_evidence = True
                msgs.append(f'{names[k]}: late is {shift_pool[k]:+.2%} vs early ({shift_pool_z[k]:+.1f} sigma)')
    for rp in repeats:
        msgs.append(f"energy {rp['energy']:.4f} keV revisited after {rp['dt']:.0f} {P['axis'].split()[0]}: "
                    + ('equivalent' if rp['equivalent'] else
                       ('DIFFERS from the first run' if rp['p'] < p_flag else 'not shown equivalent')
                       + f" (p = {rp['p']:.2g})")
                    + f" within +-{margin:.2%} (chi2_red {rp['chi2_red']:.2f})")
        if rp['p'] < p_flag:
            time_evidence = True
    sig_b = amp_sig > 3.0                                   # bands that show an energy effect
    frac = None
    if pooled is not None and sig_b.any():
        frac = float(np.max(bound[sig_b] / np.maximum(amp[sig_b], 1e-12)))
        msgs.append(f'a constant-rate time artefact could explain at most {frac:.0%} of the '
                    'energy-dependent change (95 % bound)')
    rep_ok = bool(repeats) and all(r['equivalent'] for r in repeats)
    if time_evidence:
        verdict = 'time evolution present'
    elif not energy_sig:
        verdict = 'no significant energy dependence'
    elif rep_ok:
        verdict = f'energy dependence (time artefact excluded within +-{margin:.1%})'
    elif frac is not None and frac <= 0.1:
        verdict = 'energy dependence (time artefact negligible, <= 10 %)'
    elif frac is not None and frac <= 0.35:
        verdict = f'energy dependence (time artefact bounded to <= {frac:.0%})'
    else:
        verdict = 'energy dependence, time artefact not excluded'
    return dict(
        axis=P['axis'], q=q, bands=names, energies=en, n_frames=nfr, t_mean=tm, t=t, E_frames=E,
        T_scan=T_scan, ref=ref, sigma_scale=scale, within_chi2=chi_within,
        chi2_e=chi_e, p_e=p_e, chi2_between_red=chi_between / dof_b, p_between=p_between,
        primary=primary, R=R, R_err=Rerr, amp=amp, amp_sigma=amp_sig,
        slope_e=s_e, slope_err_e=se_e, slope=pooled, slope_err=pooled_err, slope_z=pooled_z,
        drift_total=drift_total, bound=bound, predicted=predicted,
        chi2_el=chi_el, p_el=p_el, chi2_el_total_p=p_el_total, shift=shift, shift_err=shift_err,
        shift_pool=shift_pool, shift_pool_err=shift_pool_err, shift_pool_z=shift_pool_z,
        R_early=Rea, R_late=Rla, repro_r=repro_r, repro_slope=repro_slope,
        el_dt={int(e): d['dt'] for e, d in EL.items()},
        artefact_fraction=frac, joint=joint, repeats=repeats, spearman_E_t=rho, confounded=confounded,
        messages=msgs, verdict=verdict, groups=[[P['order'][r] for r in rows] for rows in groups])


def summary(res: dict) -> dict:
    def f(x):
        return None if x is None else np.asarray(x, float).tolist()
    return dict(
        verdict=res['verdict'], axis=res['axis'], messages=res['messages'],
        confounded=res['confounded'], spearman_energy_time=res['spearman_E_t'],
        sigma_scale=res['sigma_scale'], energies_keV=f(res['energies']),
        frames_per_energy=f(res['n_frames']), chi2_red_between=res['chi2_between_red'],
        p_between=res['p_between'], bands=res['bands'],
        energy_amplitude=dict(zip(res['bands'], f(res['amp']))),
        drift_over_scan=None if res['drift_total'] is None else dict(zip(res['bands'], f(res['drift_total']))),
        time_artefact_bound_95=None if res['bound'] is None else dict(zip(res['bands'], f(res['bound']))),
        joint_drift=None if res['joint'] is None else dict(
            over_scan=dict(zip(res['bands'], f(res['joint']['d']))),
            error=dict(zip(res['bands'], f(res['joint']['err']))), p=res['joint']['p'],
            identifiability=res['joint']['identifiability']),
        artefact_fraction=res['artefact_fraction'], early_late_p=res['chi2_el_total_p'],
        early_late_shift=None if res['shift_pool'] is None else dict(zip(res['bands'], f(res['shift_pool']))),
        profile_reproducibility_r=dict(zip(res['bands'], f(res['repro_r']))),
        revisited=[dict(energy_keV=r['energy'], dt=r['dt'], equivalent=r['equivalent'],
                        ratio=f(r['ratio']), p=r['p']) for r in res['repeats']])
