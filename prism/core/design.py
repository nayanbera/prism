"""Which energy to measure next for an unambiguous ASAXS decomposition (offline design).

Each frame at energy E adds a row  a(E) = [1, 2 f'(E), f'(E)^2 + f''(E)^2]  (single element;
several elements: the columns of ``build_A_multi``) to the linear problem  I(q, E) = a(E) . X(q).
With the frames measured so far, the information matrix at every q is

        M(q) = sum_k  a_k a_k^T / sigma_k(q)^2 ,       cov(X(q)) = M(q)^-1 .

For every candidate energy E_c the row a_c and the expected noise sigma_c(q) of a new frame
are added to M and the covariance is recomputed.  The noise follows counting statistics,
sigma^2 = c(q) * I_model / exposure, with c(q) taken from the measured frames and I_model(q)
predicted from the present decomposition.  The best candidate is the one with the largest
reduction of the objective per unit cost:

  criterion 'variance': mean over q of the summed *relative* variances of the resonant
                        partials, cov_jj / x_j^2  (j = I_RM, I_RR, ...)
  criterion 'logdet'  : mean over q of -log det M (D-optimality)

With fewer distinct energies than partials (or a rank-deficient system) the partials are not
known yet; the *geometry* mode then maximises log det M with the noise taken from the frames
(or equal noise without frames).

Damage awareness: frames flagged by the equivalence check (core.stability) are left out of
the information, and ``advice`` turns the damage / time-evolution checks into actions.

Limits: greedy (one energy at a time); the noise model is Poisson-like; f'/f'' of the candidates
are taken as exact (their uncertainty near the edge is not propagated).
"""

from __future__ import annotations

import numpy as np

from . import decompose as _dec
from . import edep as _edep
from . import io as _io
from . import stability as _stab


def _rows(fpfpp_fn, E_keV, n_el, cross):
    fpfpp = fpfpp_fn(np.asarray(E_keV, float))
    return _dec.build_A_multi(fpfpp, include_cross=cross)


def candidate_grid(e_min, e_max, step_eV=5.0, edges_keV=(), exclude_eV=0.0):
    """Candidate energies (keV); points within ``exclude_eV`` of an edge are dropped."""
    n = int(np.floor((e_max - e_min) * 1000.0 / step_eV + 1e-9))
    E = e_min + step_eV / 1000.0 * np.arange(n + 1)
    if exclude_eV > 0:
        for e0 in edges_keV:
            E = E[np.abs(E - e0) * 1000.0 > exclude_eV]
    if E.size == 0:
        raise ValueError('no candidate energies left (check the limits / exclusion window)')
    return E


def _ridged(M):
    P = M.shape[-1]
    tr = np.trace(M, axis1=-2, axis2=-1)[..., None, None] / P
    return M + (1e-10 * tr + 1e-18) * np.eye(P)


def _batch_inv(M):
    return np.linalg.inv(_ridged(M))


def _logdet(M):
    return np.linalg.slogdet(_ridged(M))[1]


def advice(frames, *, energy_tol_keV=0.002, min_frames_for_reference=20):
    """Actions from the damage / time-evolution checks -> (list of messages, bad frame indices)."""
    msgs, bad = [], set()
    try:
        chk = _stab.check(frames, energy_tol_keV=energy_tol_keV)
    except Exception as ex:                              # pragma: no cover
        return [f'damage check unavailable: {ex}'], bad
    for g in chk['groups']:
        if g.get('status') != 'ok':
            continue
        bad.update(int(i) for i, ok in zip(g['indices'], g['good']) if not ok)
        if g['verdict'] == 'evolving':
            on = g['onset']
            msgs.append(
                f"{g['energy']:.4f} keV: the frames change with exposure"
                + (f" from frame position {on} on" if on is not None else '')
                + ': drop the later frames (done for the suggestion), move to a fresh sample spot '
                  'or lower the exposure / attenuate the beam')
    try:
        res = _edep.analyze(frames, energy_tol_keV=energy_tol_keV)
        j = res['joint']
        if j is not None and j['p'] < 1e-3:
            msgs.append('joint fit finds a drift over the scan: ' +
                        ', '.join(f'{n} {d:+.2%}' for n, d in zip(j['bands'], j['d'])) +
                        ' -- re-measure a reference (pre-edge) energy and consider a fresh spot')
        elif len(frames) >= min_frames_for_reference and not res['repeats'] and res['confounded']:
            msgs.append('energy and time are confounded and no energy has been revisited: '
                        'measure the lowest (pre-edge) energy again to bound beam damage')
    except ValueError:
        pass
    return msgs, bad


def suggest(frames, fpfpp_fn, *, n_elements=1, include_cross=None, e_min, e_max,
            step_eV=5.0, edges_keV=(), exclude_eV=0.0, targets=0.10, frac_ok=0.8,
            q_range=None, n_q=60, exposure=1.0, dose_boost=0.0, fpp_fn=None,
            criterion='variance', drop_flagged=True, max_frames_needed=30, top=10) -> dict:
    """Rank candidate energies by the expected gain for the decomposition.

    ``frames``: measured datasets (q, I, sigma, energy [keV]); may be empty.
    ``fpfpp_fn(E_keV)`` -> list of (f', f'') per element for an energy array.
    ``targets``: relative error wanted on the resonant partials (float or per-partial list).
    ``dose_boost``: extra cost factor, cost = exposure * (1 + dose_boost * f''/f''_max)
    (above the edge more dose is absorbed); ``fpp_fn(E)`` -> f'' of the first element.
    """
    cross = (n_elements > 1) if include_cross is None else include_cross
    names = _dec.partial_names_multi(n_elements, include_cross=cross)
    P = len(names)
    res_idx = list(range(1, P))                                  # resonant partials
    cand = candidate_grid(e_min, e_max, step_eV, edges_keV, exclude_eV)
    A_c = _rows(fpfpp_fn, cand, n_elements, cross)
    msgs = []

    frames = [d for d in frames if d.get('energy') is not None]
    advice_msgs, bad = ([], set())
    if frames:
        advice_msgs, bad = advice(frames)
    used = [d for i, d in enumerate(frames) if not (drop_flagged and i in bad)]
    if drop_flagged and bad:
        msgs.append(f'{len(bad)} frame(s) flagged by the damage check are left out')
    qg = I = S = Eobs = A_o = None
    if used:
        used = sorted(used, key=lambda d: d['energy'])
        qmin, qmax = (None, None) if q_range is None else q_range
        qg, I, S = _io.interpolate_to_common_q(used, qmin, qmax, n_q)
        S = np.maximum(S, 1e-30)
        Eobs = np.array([d['energy'] for d in used])
        A_o = _rows(fpfpp_fn, Eobs, n_elements, cross)
    NQ = len(qg) if qg is not None else 1

    # information matrix of the data so far
    M = np.zeros((NQ, P, P))
    if used:
        W = 1.0 / S ** 2                                          # (N, NQ)
        M = np.einsum('kp,kr,kq->qpr', A_o, A_o, W)
    distinct = 0 if Eobs is None else len({round(float(e), 4) for e in Eobs})
    mode = 'geometry'
    X = None
    if used and distinct >= P and np.linalg.matrix_rank(A_o) >= P:
        Minv = _batch_inv(M)
        X = np.einsum('qpr,kr,kq,kq->qp', Minv, A_o, W, I)        # (NQ, P) weighted least squares
        mode = 'partials'
    elif used:
        msgs.append(f'only {distinct} distinct energies (need {P}): ranking by the conditioning of '
                    'the design, not by predicted errors of the partials')
    else:
        msgs.append('no data yet: ranking the energies by the conditioning of the design (unit noise)')
    if criterion == 'logdet':
        mode_obj = 'logdet'
    else:
        mode_obj = 'variance' if mode == 'partials' else 'logdet'

    # noise model and per-q scale of the partials
    if mode == 'partials':
        c_q = np.median(S ** 2 / np.maximum(I, 1e-30 * np.max(I)), axis=0)       # sigma^2 = c I
        floor = 0.02 * np.max(np.abs(X), axis=0)
        den = np.maximum(np.abs(X), floor[None, :])                               # (NQ, P)
        Imax = np.max(I)
    elif used:
        sig_ref = np.median(S, axis=0)
    else:
        sig_ref = np.ones(NQ)

    tg = np.broadcast_to(np.asarray(targets, float), (len(res_idx),)).copy()

    def cov_rel(Mq):
        C = _batch_inv(Mq)
        var = np.einsum('qjj->qj', C)[:, res_idx]
        return np.sqrt(np.maximum(var, 0.0)) / den[:, res_idx]               # relative errors (NQ, Pr)

    def objective(Mq):
        if mode_obj == 'variance':
            return float(np.mean(np.sum(cov_rel(Mq) ** 2, axis=1)))
        return float(-np.mean(_logdet(Mq)))

    if mode == 'geometry':                       # comparable columns for the conditioning measure
        cn = np.linalg.norm(A_c, axis=0)
        A_c = A_c / cn
        if used:
            A_o = A_o / cn
            M = np.einsum('kp,kr,kq->qpr', A_o, A_o, 1.0 / S ** 2)
    obj_now = objective(M)
    ncand = len(cand)
    obj_c = np.zeros(ncand)
    rel_med = np.full((ncand, len(res_idx)), np.nan)
    for ic in range(ncand):
        a = A_c[ic]
        if mode == 'partials':
            Im = np.maximum(X @ a, 1e-3 * Imax)
            sig2 = c_q * Im / exposure
        else:
            sig2 = sig_ref ** 2 / exposure
        Mc = M + np.einsum('p,r,q->qpr', a, a, 1.0 / sig2)
        obj_c[ic] = objective(Mc)
        if mode == 'partials':
            rel_med[ic] = np.median(cov_rel(Mc), axis=0)
    improve = obj_now - obj_c
    cost = exposure * (1.0 + (0.0 if fpp_fn is None else dose_boost * np.asarray(fpp_fn(cand), float)
                              / max(float(np.max(fpp_fn(cand))), 1e-12)))
    score = improve / cost
    order = np.argsort(-score)

    # state of the measured data
    current = None
    if mode == 'partials':
        rel_now = cov_rel(M)                                                  # (NQ, Pr)
        frac = np.mean(rel_now <= tg[None, :], axis=0)
        current = dict(names=[names[j] for j in res_idx], rel_err_median=np.median(rel_now, axis=0),
                       fraction_meeting_target=frac, met=bool(np.all(frac >= frac_ok)),
                       rel_err=rel_now, q=qg)
        if current['met']:
            msgs.append('targets are already met: ' + ', '.join(
                f"{n} {m:.1%}" for n, m in zip(current['names'], current['rel_err_median'])))

    # frames needed at the best energy
    best = int(order[0])
    frames_needed = None
    if mode == 'partials' and not (current and current['met']):
        a = A_c[best]
        Im = np.maximum(X @ a, 1e-3 * Imax)
        w1 = np.einsum('p,r,q->qpr', a, a, 1.0 / (c_q * Im / exposure))
        for n in range(1, max_frames_needed + 1):
            rel = cov_rel(M + n * w1)
            if np.all(np.mean(rel <= tg[None, :], axis=0) >= frac_ok):
                frames_needed = n
                break
        if frames_needed is None:
            msgs.append(f'more than {max_frames_needed} frames at the best single energy would be '
                        'needed to reach the targets: use several energies')
    ranked = [dict(energy_keV=float(cand[i]), score=float(score[i]), improvement=float(improve[i]),
                   rel_err_median=None if mode != 'partials' else rel_med[i].tolist())
              for i in order[:top]]
    sing = None
    if used:
        sv = np.linalg.svd(A_o / np.linalg.norm(A_o, axis=0), compute_uv=False)
        sing = float(sv[0] / max(sv[-1], 1e-300))
    return dict(mode=mode, criterion=mode_obj, names=names, resonant=[names[j] for j in res_idx],
                candidates=cand, objective=obj_c, objective_now=obj_now, improvement=improve,
                score=score, rel_err_median=rel_med if mode == 'partials' else None,
                ranked=ranked, best=ranked[0], frames_needed=frames_needed, current=current,
                measured_keV=None if Eobs is None else Eobs, targets=tg, frac_ok=frac_ok,
                condition_now=sing, advice=advice_msgs, messages=msgs + advice_msgs,
                n_frames=len(used), dropped=sorted(bad) if drop_flagged else [])


def initial_energies(fpfpp_fn, n, *, n_elements=1, e_min, e_max, step_eV=5.0, edges_keV=(),
                     exclude_eV=0.0, include_cross=None) -> list:
    """Greedy D-optimal starting set of ``n`` energies (no data yet, unit noise)."""
    cross = (n_elements > 1) if include_cross is None else include_cross
    P = len(_dec.partial_names_multi(n_elements, include_cross=cross))
    cand = candidate_grid(e_min, e_max, step_eV, edges_keV, exclude_eV)
    A = _rows(fpfpp_fn, cand, n_elements, cross)
    A = A / np.linalg.norm(A, axis=0)                          # column scaling: comparable partials
    chosen = []
    M = 1e-9 * np.eye(P)
    for _ in range(n):
        gain = [np.linalg.slogdet(M + np.outer(a, a))[1] for a in A]
        k = int(np.argmax(gain))
        chosen.append(float(cand[k]))
        M = M + np.outer(A[k], A[k])
    return chosen
