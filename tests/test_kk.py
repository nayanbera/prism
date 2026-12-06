"""Tests for the Kramers-Kronig f'/f'' estimation (prism.core.kk).

Edges exercised are the ones planned for beamtime: Au L3, Ru K, Ag K.

Two kinds of 'truth' are used:

* a *synthetic, exactly Kramers-Kronig-consistent* table pair (sums of Lorentzian
  lines, f' known analytically) — this checks the whole pipeline (normalisation,
  taper, edge-zone handling, node discretisation) to numerical accuracy;
* the real Chantler tables (xraydb), whose f' and f'' are NOT mutually consistent
  within a few eV of the edge — there we can only check normalisation recovery,
  far-field agreement, and invariance to the scan layout.
"""

import numpy as np
import pytest

from prism.core import kk

EDGES = [(79, 'L3'), (44, 'K'), (47, 'K')]          # Au L3, Ru K, Ag K


def _scan(edge, pre=400.0, post=1200.0, fine=0.5):
    """Typical XAS energy grid: coarse far from the edge, fine near it."""
    return np.unique(np.concatenate([
        np.arange(edge - pre, edge - 40, 4.0),
        np.arange(edge - 40, edge + 40, fine),
        np.arange(edge + 40, edge + post, 3.0)]))


# ── Synthetic, exactly consistent tables ──────────────────────────────────────

def _lines(edge, shift=0.0):
    """(centre, HWHM, amplitude) of the synthetic lines; the first two are 'the edge'."""
    return [(edge + shift,        4.0,  50.0),     # sharp white line
            (edge + 40.0 + shift, 80.0, 400.0),    # broad post-edge hump
            (edge + 600.0,        90.0, 800.0),    # EXAFS-like feature, inside window
            (edge + 3500.0,       300.0, 9000.0)]  # outside the scan: smooth background


def _f2_f1(E, lines):
    """Lorentzian f'' = Σ A·Γ/((E-e)²+Γ²) and its exact Kramers-Kronig partner f'."""
    E = np.asarray(E, dtype=float)
    f2 = np.zeros_like(E)
    f1 = np.zeros_like(E)
    for e, g, a in lines:
        f2 += a * g / ((E - e) ** 2 + g ** 2)
        f1 += a * ((E - e) / ((E - e) ** 2 + g ** 2) - (E + e) / ((E + e) ** 2 + g ** 2))
    return f1, f2


@pytest.mark.parametrize('Z,shell', EDGES)
@pytest.mark.parametrize('shift', [0.0, 3.0, -4.0])
def test_pipeline_accuracy_on_consistent_tables(monkeypatch, Z, shell, shift):
    edge = kk.edge_energy_eV(Z, shell)
    table_lines = _lines(edge)
    monkeypatch.setattr(
        kk, 'tabulated',
        lambda Z_, E_: _f2_f1(np.atleast_1d(E_), table_lines))
    E = _scan(edge)
    _, f2_meas = _f2_f1(E, _lines(edge, shift))      # 'sample': edge lines displaced
    mu = (2.5e-3 * f2_meas) / E                      # unknown scale, no background
    res = kk.estimate(E, mu, Z, shell, baseline='scale')
    assert res.scale == pytest.approx(2.5e-3, rel=1e-3)

    Etest = np.linspace(edge - 150, edge + 500, 261)
    fp, fpp = res.evaluate(Etest)
    fp_true, fpp_true = _f2_f1(Etest, _lines(edge, shift))
    assert np.max(np.abs(fpp - fpp_true)) < 2e-3 * fpp_true.max()
    # f' at the sharp white line is the sensitive quantity; ~0.1 % of the line height
    assert np.max(np.abs(fp - fp_true)) < 0.02 * np.max(np.abs(fp_true))


@pytest.mark.parametrize('Z,shell', EDGES)
def test_offset_and_linear_baseline_recovered(monkeypatch, Z, shell):
    edge = kk.edge_energy_eV(Z, shell)
    lines = _lines(edge)
    monkeypatch.setattr(kk, 'tabulated', lambda Z_, E_: _f2_f1(np.atleast_1d(E_), lines))
    E = _scan(edge)
    _, f2 = _f2_f1(E, lines)
    x = (E - edge) / 1000.0
    mu = (2.5e-3 * f2 + 0.02 + 0.05 * x) / E
    for base, tol_slope in (('offset', None), ('linear', 5e-2)):
        res = kk.estimate(E, mu if base == 'linear' else (2.5e-3 * f2 + 0.02) / E,
                          Z, shell, baseline=base)
        assert res.scale == pytest.approx(2.5e-3, rel=2e-2)
        assert res.offset == pytest.approx(0.02, rel=0.3, abs=2e-3)
        if tol_slope:
            assert res.slope == pytest.approx(0.05, rel=tol_slope, abs=2e-3)
        Etest = np.linspace(edge - 150, edge + 500, 131)
        fp, _ = res.evaluate(Etest)
        fp_true, _ = _f2_f1(Etest, lines)
        assert np.max(np.abs(fp - fp_true)) < 0.05 * np.max(np.abs(fp_true))


# ── Hilbert transform kernel ──────────────────────────────────────────────────

def test_hilbert_lorentzian():
    """P∫ L(e)/(x-e) de = π (x-e0)/((x-e0)²+Γ²) for L = Γ/((e-e0)²+Γ²)."""
    e0, gam = 0.0, 2.0
    nodes = np.linspace(-4000, 4000, 160001)          # 0.05 spacing
    g = gam / ((nodes - e0) ** 2 + gam ** 2)
    x = np.array([-30.0, -5.0, -1.0, 0.7, 3.0, 12.0, 80.0])
    got = kk.hilbert_pv(x, nodes, g)
    want = np.pi * (x - e0) / ((x - e0) ** 2 + gam ** 2)
    assert np.allclose(got, want, atol=2e-3)


def test_hilbert_on_node_is_finite_and_continuous():
    nodes = np.linspace(0, 100, 101)
    g = np.sin(nodes / 15.0) * np.exp(-((nodes - 50) / 30) ** 2)
    on = kk.hilbert_pv(nodes[40:45], nodes, g)
    off = kk.hilbert_pv(nodes[40:45] + 1e-6, nodes, g)
    assert np.all(np.isfinite(on))
    assert np.allclose(on, off, atol=1e-4)


def test_kk_sign_dip_below_resonance():
    """A positive f'' bump above E gives a negative f' contribution at E (and vice versa)."""
    nodes = np.linspace(9000, 11000, 2001)
    g = np.exp(-((nodes - 10000) / 5.0) ** 2)
    d = kk.kk_fp(np.array([9950.0, 10050.0]), nodes, g)
    assert d[0] < 0 < d[1]


# ── Real tables (xraydb) ──────────────────────────────────────────────────────

def _broadened_measurement(Z, E, shift=0.0, sigma=2.5, scale=3.7e-3, offset=0.02):
    """E·mu = scale·(G * f''_tab)(E - shift) + offset, i.e. a lifetime-broadened,
    shifted version of the tabulated edge with an unknown scale/background."""
    from scipy.ndimage import gaussian_filter1d
    step = 0.1
    edge_lo, edge_hi = E.min() - 500, E.max() + 500
    G = np.arange(edge_lo, edge_hi, step)
    _, f2 = kk.tabulated(Z, G)
    f2b = gaussian_filter1d(f2, sigma / step, mode='nearest')
    return (scale * np.interp(E - shift, G, f2b) + offset) / E


@pytest.mark.parametrize('Z,shell', EDGES)
def test_real_tables_normalisation_and_far_field(Z, shell):
    edge = kk.edge_energy_eV(Z, shell)
    E = _scan(edge)
    res = kk.estimate(E, _broadened_measurement(Z, E, shift=3.0), Z, shell)
    assert res.scale == pytest.approx(3.7e-3, rel=2e-2)
    assert res.offset == pytest.approx(0.02, rel=0.3, abs=2e-3)
    assert not [w for w in res.warnings if w[0] == 'error']
    # far from the edge the answer must be the table (a 3 eV shift hardly matters there)
    Efar = np.concatenate([np.linspace(edge - 350, edge - 100, 30),
                           np.linspace(edge + 120, edge + 1000, 60)])
    fp, fpp = res.evaluate(Efar)
    fp_t, fpp_t = kk.tabulated(Z, Efar)
    assert np.max(np.abs(fpp - fpp_t)) < 0.02 * fpp_t.max()
    assert np.max(np.abs(fp - fp_t)) < 0.15


@pytest.mark.parametrize('Z,shell', EDGES)
def test_zone_correction_is_local(Z, shell):
    """The edge-zone handling must not change f' away from the edge."""
    edge = kk.edge_energy_eV(Z, shell)
    E = _scan(edge)
    mu = _broadened_measurement(Z, E, shift=2.0)
    on = kk.estimate(E, mu, Z, shell, edge_zone_eV=50.0)
    off = kk.estimate(E, mu, Z, shell, edge_zone_eV=0.0)
    assert on.zone_poly is not None and off.zone_poly is None
    Efar = np.concatenate([np.linspace(edge - 300, edge - 90, 40),
                           np.linspace(edge + 90, edge + 800, 80)])
    assert np.max(np.abs(on.evaluate(Efar)[0] - off.evaluate(Efar)[0])) < 0.05
    # and it must actually act inside the zone (the table inconsistency is ~0.5–1.5 e)
    Ein = np.linspace(edge - 30, edge + 30, 61)
    assert np.max(np.abs(on.evaluate(Ein)[0] - off.evaluate(Ein)[0])) > 0.2


@pytest.mark.parametrize('Z,shell', EDGES)
def test_invariant_to_scan_layout(Z, shell):
    """Same underlying edge, different step sizes/ranges -> same f' near the edge."""
    edge = kk.edge_energy_eV(Z, shell)
    Ea = _scan(edge, pre=400, post=1200, fine=0.5)
    Eb = _scan(edge, pre=300, post=900, fine=1.0)
    ra = kk.estimate(Ea, _broadened_measurement(Z, Ea, shift=2.0), Z, shell)
    rb = kk.estimate(Eb, _broadened_measurement(Z, Eb, shift=2.0), Z, shell)
    Etest = np.linspace(edge - 100, edge + 300, 161)
    # Au L3 is the least forgiving (its L2 edge sits 1.8 keV above): ~0.15 e between
    # a 300/900 eV and a 400/1200 eV scan; the K edges agree to ~0.03 e.
    assert np.max(np.abs(ra.evaluate(Etest)[0] - rb.evaluate(Etest)[0])) < 0.25


def test_outside_window_is_tabulated():
    Z, shell = 79, 'L3'
    edge = kk.edge_energy_eV(Z, shell)
    E = _scan(edge, pre=300, post=600)
    res = kk.estimate(E, _broadened_measurement(Z, E, shift=2.0), Z, shell)
    Eout = np.array([edge - 2000.0, edge - 5000.0, edge + 5000.0])
    fp, fpp = res.evaluate(Eout)
    fp_t, fpp_t = kk.tabulated(Z, Eout)
    assert np.allclose(fpp, fpp_t)
    assert np.allclose(fp, fp_t, atol=0.1)      # only the far KK tail of the local change


def test_noise_effect_on_fprime_is_small():
    Z, shell = 79, 'L3'
    edge = kk.edge_energy_eV(Z, shell)
    rng = np.random.default_rng(0)
    E = _scan(edge)
    mu = _broadened_measurement(Z, E, shift=0.0)
    mu_noisy = mu * (1 + 0.005 * rng.standard_normal(len(E)))
    clean = kk.estimate(E, mu, Z, shell)
    noisy = kk.estimate(E, mu_noisy, Z, shell, smooth_pts=5)
    Etest = np.linspace(edge - 100, edge + 300, 81)
    d = noisy.evaluate(Etest)[0] - clean.evaluate(Etest)[0]
    assert np.max(np.abs(d)) < 0.6          # 0.5 % noise -> well below 1 e


# ── Calibration / coverage / input helpers ────────────────────────────────────

@pytest.mark.parametrize('Z,shell', EDGES)
def test_suggest_energy_shift(Z, shell):
    edge = kk.edge_energy_eV(Z, shell)
    E = _scan(edge)
    true_shift = 2.5            # measured scale is 2.5 eV too high -> need -2.5
    # The Chantler f'' ramp is centred a few eV above the Elam edge energy, whereas a
    # real foil's inflection sits AT the tabulated edge energy.  Build a foil whose
    # inflection is exactly at the edge.
    from scipy.ndimage import gaussian_filter1d
    sigma = 2.5                  # must match _broadened_measurement's default
    G = np.arange(edge - 200, edge + 200, 0.05)
    _, g2 = kk.tabulated(Z, G)
    g2b = gaussian_filter1d(g2, sigma / 0.05, mode='nearest')
    infl_offset = G[np.argmax(np.gradient(g2b, G))] - edge
    mu = _broadened_measurement(Z, E, shift=-infl_offset, sigma=sigma)
    got = kk.suggest_energy_shift(E + true_shift, mu, Z, shell)
    assert got == pytest.approx(-true_shift, abs=0.8)


def test_coverage_warnings():
    edge = kk.edge_energy_eV(47, 'K')
    narrow = np.arange(edge - 40, edge + 60, 0.5)
    levels = [w[0] for w in kk.coverage_warnings(narrow, edge)]
    assert levels.count('error') == 2                  # pre and post both inadequate
    good = _scan(edge, pre=400, post=1200)
    assert kk.coverage_warnings(good, edge) == []
    coarse = np.arange(edge - 400, edge + 1200, 5.0)
    assert any('edge' in w[1] for w in kk.coverage_warnings(coarse, edge))


def test_short_scan_warns_about_zone_correction():
    Z, shell = 47, 'K'
    edge = kk.edge_energy_eV(Z, shell)
    E = np.arange(edge - 120, edge + 300, 1.0)
    res = kk.estimate(E, _broadened_measurement(Z, E), Z, shell, baseline='scale')
    assert res.zone_poly is None
    assert any('inconsistency' in w[1] for w in res.warnings)


def test_bad_signal_rejected():
    """A signal that falls through the edge must not silently produce a result."""
    Z, shell = 44, 'K'
    edge = kk.edge_energy_eV(Z, shell)
    E = _scan(edge)
    mu = 1.0 / _broadened_measurement(Z, E)            # inverted
    with pytest.raises(ValueError):
        kk.estimate(E, mu, Z, shell)


def test_missing_windows_rejected():
    Z, shell = 47, 'K'
    edge = kk.edge_energy_eV(Z, shell)
    E = np.arange(edge - 60, edge + 900, 1.0)           # only 60 eV pre-edge
    mu = _broadened_measurement(Z, E)
    with pytest.raises(ValueError):
        kk.estimate(E, mu, Z, shell, pre_win=(-400, -200))


def test_transmission_and_fluorescence_helpers():
    i0 = np.array([1000.0, 1000.0, 0.0, 1000.0])
    it = np.array([500.0, 250.0, 100.0, 0.0])
    mu = kk.mu_from_transmission(i0, it)
    assert mu[0] == pytest.approx(np.log(2)) and mu[1] == pytest.approx(np.log(4))
    assert np.isnan(mu[2]) and np.isnan(mu[3])
    assert np.allclose(kk.mu_from_fluorescence([2, 4], [1, 2]), [2, 2])


def test_read_columns(tmp_path):
    p = tmp_path / 'scan.dat'
    p.write_text('# beamline 9-ID\n# energy  i0  it  if\n'
                 '11800.0 1000 800 12\n11801.0 1001 790 13\n11802.0 1002 780 14\n')
    data, names = kk.read_columns(str(p))
    assert data.shape == (3, 4)
    assert names == ['energy', 'i0', 'it', 'if']
    p2 = tmp_path / 'plain.csv'
    p2.write_text('1,2\n3,4\n')
    data2, names2 = kk.read_columns(str(p2))
    assert data2.shape == (2, 2) and names2 == ['col 1', 'col 2']
