"""Isotropic Monodisperse Approximation: partials forced to rank 1 (I_RM² = I_MM·I_RR)."""
import numpy as np
import pytest

from prism.core import decompose as dec


def _energies():
    fp = np.array([-3.0, -4.5, -5.5, -6.5, -7.5, -8.5, -9.0, -8.0])
    fpp = np.array([0.5, 0.6, 0.8, 1.0, 2.0, 3.5, 4.0, 0.7])
    return fp, fpp


def _amps(q):
    FM = 5.0 * np.exp(-(q * 30) ** 2 / 10) + 0.3
    FR = 3.0 * np.sinc(q * 8 / np.pi) * np.exp(-q * 5) - 0.2
    return FM, FR


def test_single_element_recovers_amplitudes_and_equality():
    q = np.linspace(0.02, 0.4, 40)
    fp, fpp = _energies()
    FM, FR = _amps(q)
    I = dec.build_A(fp, fpp) @ np.vstack([FM**2, FM * FR, FR**2])
    sig = np.full_like(I, 1e-4) + 1e-4 * I
    rng = np.random.default_rng(1)
    I = I + rng.normal(size=I.shape) * sig
    MM, RM, RR, sMM, sRM, sRR = dec.decompose(q, I, sig, fp, fpp, ima=True)
    assert np.allclose(RM**2, MM * RR, rtol=1e-9, atol=1e-12)
    assert np.all(MM >= 0) and np.all(RR >= 0)
    assert np.allclose(MM, FM**2, rtol=0.1, atol=0.05)
    assert np.allclose(RM, FM * FR, rtol=0.1, atol=0.1)    # sign of F_R is recovered
    assert np.all(np.isfinite(sMM)) and np.all(np.isfinite(sRM)) and np.all(np.isfinite(sRR))


def test_equality_forced_where_unconstrained_fit_violates_it():
    """Polydisperse-like data (rank-2 partials): IMA still returns exact equality."""
    q = np.linspace(0.02, 0.4, 30)
    fp, fpp = _energies()
    FM, FR = _amps(q)
    # average of two different particles -> I_RM² < I_MM·I_RR strictly
    P = (np.vstack([FM**2, FM * FR, FR**2]) + np.vstack([(1.3 * FM)**2, 1.3 * FM * 0.7 * FR,
                                                         (0.7 * FR)**2])) / 2
    I = dec.build_A(fp, fpp) @ P
    sig = 1e-3 * I.max(axis=0)[None, :] + np.zeros_like(I)
    free = dec.decompose(q, I, sig, fp, fpp, nonneg=False)
    assert np.any(dec.cauchy_schwarz_ratio(free[0], free[1], free[2]) < 0.999)
    MM, RM, RR, *_ = dec.decompose(q, I, sig, fp, fpp, ima=True)
    assert np.allclose(RM**2, MM * RR, rtol=1e-9, atol=1e-12)


def test_multi_two_elements_cross_term_is_product():
    q = np.linspace(0.02, 0.3, 20)
    fp1, fpp1 = _energies()
    fp2 = np.array([-1.0, -1.1, -1.2, -1.0, -1.5, -2.5, -3.5, -5.0])
    fpp2 = np.array([0.4, 0.4, 0.4, 0.5, 0.6, 0.9, 1.5, 3.0])
    els = [(fp1, fpp1), (fp2, fpp2)]
    FM, F1 = _amps(q)
    F2 = 2.0 * np.cos(q * 20) * np.exp(-q * 6)
    F = [FM, F1, F2]
    names = dec.partial_names_multi(2, include_cross=True)
    pairs = dec._ima_pairs(names)
    P = np.array([F[a] * F[b] for a, b in pairs])
    A = dec.build_A_multi(els, include_cross=True)
    I = A @ P
    sig = 1e-4 * I.max(axis=0)[None, :] + np.zeros_like(I)
    r = dec.decompose_multi(q, I, sig, els, include_cross=True, ima=True)
    p = dict(zip(r['names'], r['partials']))
    assert np.allclose(p['I_R1M']**2, p['I_MM'] * p['I_R1R1'], rtol=1e-6, atol=1e-9)
    assert np.allclose(p['I_R2M']**2, p['I_MM'] * p['I_R2R2'], rtol=1e-6, atol=1e-9)
    assert np.allclose(p['I_R1R2']**2, p['I_R1R1'] * p['I_R2R2'], rtol=1e-6, atol=1e-9)
    assert np.allclose(r['partials'], P, rtol=1e-3, atol=1e-3)


def test_per_edge_single_group_matches_direct():
    q = np.linspace(0.02, 0.4, 15)
    fp, fpp = _energies()
    FM, FR = _amps(q)
    I = dec.build_A(fp, fpp) @ np.vstack([FM**2, FM * FR, FR**2])
    sig = 1e-3 * I.max(axis=0)[None, :] + np.zeros_like(I)
    a = dec.decompose_multi(q, I, sig, [(fp, fpp)], ima=True)
    b = dec.decompose_multi_per_edge(q, I, sig, [(fp, fpp)], np.zeros(len(fp), int), ima=True)
    assert np.allclose(a['partials'], b['partials'])


def test_per_edge_two_groups_with_offset():
    q = np.linspace(0.02, 0.3, 12)
    fp1, fpp1 = _energies()
    fp2 = np.array([-1.0, -1.1, -1.2, -1.0, -1.5, -2.5, -3.5, -5.0])
    fpp2 = np.array([0.4, 0.4, 0.4, 0.5, 0.6, 0.9, 1.5, 3.0])
    els = [(fp1, fpp1), (fp2, fpp2)]
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    FM, F1 = _amps(q)
    F2 = 2.0 * np.cos(q * 20) * np.exp(-q * 6)
    F = [FM, F1, F2]
    names = dec.partial_names_multi(2, include_cross=True)
    P = np.array([F[a] * F[b] for a, b in dec._ima_pairs(names)])
    I = dec.build_A_multi(els, include_cross=True) @ P
    I[groups == 1] += 0.05          # additive mismatch of the second edge dataset
    sig = 1e-4 * I.max(axis=0)[None, :] + np.zeros_like(I)
    r = dec.decompose_multi_per_edge(q, I, sig, els, groups, ima=True)
    p = dict(zip(r['names'], r['partials']))
    assert np.allclose(p['I_R1M']**2, p['I_MM'] * p['I_R1R1'], rtol=1e-6, atol=1e-9)
    assert np.allclose(p['I_R1R2']**2, p['I_R1R1'] * p['I_R2R2'], rtol=1e-6, atol=1e-9)
    assert np.allclose(p['I_R1R1'], F1**2, rtol=0.05, atol=0.02)


# ── relaxed variants ──────────────────────────────────────────────────────────

def test_minima_mask_flags_minima_not_monotonic_decay():
    q = np.logspace(-2, 0, 120)
    x = q * 30
    sphere = (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2          # minima at tan x = x
    assert not dec.minima_mask(q, [np.exp(-(q * 20) ** 2 / 3)]).any()   # Guinier
    assert not dec.minima_mask(q, [q ** -4.0]).any()                    # Porod
    m = dec.minima_mask(q, [sphere + 1e-9], window_dex=0.2, frac=0.3)
    assert m.any() and not m[q < 0.05].any()


def test_smooth_ratio_one_for_rank1_and_below_one_otherwise():
    q = np.linspace(0.02, 0.4, 40)
    one = np.ones_like(q); s = 1e-3 * one
    MM, RR = 4.0 * one, 2.0 * one
    assert np.allclose(dec.smooth_cs_ratio(q, MM, np.sqrt(MM * RR), RR, s, s), 1.0)
    assert np.allclose(dec.smooth_cs_ratio(q, MM, 0.5 * np.sqrt(MM * RR), RR, s, s), 0.25)
    # unreliable points (below SNR) -> falls back to 1
    assert np.allclose(dec.smooth_cs_ratio(q, 1e-6 * one, 0 * one, 1e-6 * one, s, s), 1.0)


def test_relaxed_ima_follows_rho():
    q = np.linspace(0.02, 0.4, 25)
    fp, fpp = _energies()
    FM, FR = _amps(q)
    rho = np.linspace(1.0, 0.4, len(q))
    P = np.vstack([FM**2, np.sqrt(rho) * FM * FR, FR**2])           # rank-2 with known ρ(q)
    I = dec.build_A(fp, fpp) @ P
    sig = 1e-4 * I.max(axis=0)[None, :] + np.zeros_like(I)
    r = dec.decompose_multi(q, I, sig, [(fp, fpp)], ima=True, rho=rho)
    MM, RM, RR = r['partials']
    assert np.allclose(RM**2, rho * MM * RR, rtol=1e-8, atol=1e-12)
    assert np.allclose(r['partials'], P, rtol=2e-3, atol=2e-3)
    exact = dec.decompose_multi(q, I, sig, [(fp, fpp)], ima=True)['partials']
    assert not np.allclose(exact, P, rtol=2e-3, atol=2e-3)         # exact IMA is biased here


def test_combine_by_mask():
    a = {'partials': np.ones((3, 4)), 'errors': np.ones((3, 4)), 'names': ['x']}
    b = {'partials': np.zeros((3, 4)), 'errors': np.zeros((3, 4)), 'names': ['x']}
    c = dec.combine_by_mask(a, b, np.array([True, False, True, False]))
    assert c['partials'][0].tolist() == [1, 0, 1, 0]
