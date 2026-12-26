import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np, pytest
from PyQt6.QtWidgets import QApplication
from prism.core.saxs_analysis import (auto_guinier, guinier_fit, porod_fit, invariant,
                                      kratky, kratky_peak)


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _sphere(R=25.0, I0=200.0, noise=0.01, seed=0, bg=0.0):
    q = np.linspace(0.008, 0.6, 600)
    x = q * R
    F = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    I = I0 * F ** 2 + bg
    s = noise * I + 1e-6
    return q, I + np.random.default_rng(seed).normal(size=q.size) * s, s, R


def test_guinier_recovers_sphere_rg():
    q, I, s, R = _sphere()
    g = auto_guinier(q, I, s, 0.0, 1.3)
    assert g['ok'] and g['Rg'] == pytest.approx(np.sqrt(3 / 5) * R, rel=0.02)
    assert g['I0'] == pytest.approx(200.0, rel=0.03)
    assert g['qmaxRg'] <= 1.35
    m = guinier_fit(q, I, s, 0.0, 0.05)
    assert m['ok'] and m['Rg'] == pytest.approx(g['Rg'], rel=0.05)


def test_guinier_without_decay_is_invalid():
    q = np.linspace(0.01, 0.1, 40)
    g = guinier_fit(q, 1 + 5 * q, 0.01 * np.ones_like(q), 0, 0.1)        # rising: no Guinier region
    assert not g['ok'] and 'why' in g


def test_porod_exponent_constant_and_invariant():
    q = np.linspace(0.01, 1.0, 800)
    I = 2e-5 / q ** 4 + 0 * q
    p = porod_fit(q, I, 0.01 * I, 0.3, 1.0)
    assert p['P'] == pytest.approx(4.0, abs=0.01) and p['K'] == pytest.approx(2e-5, rel=1e-3)
    q2, I2, s2, R = _sphere(noise=0.001)
    g = auto_guinier(q2, I2, s2, 0.0, 1.3)
    p2 = porod_fit(q2, I2, s2, 0.35, 0.6)
    inv = invariant(q2, I2, s2, g, p2)
    # homogeneous sphere: Vp = 4/3 π R³  (Q is dominated by the measured range)
    assert inv['Vp'] == pytest.approx(4 / 3 * np.pi * R ** 3, rel=0.25)


def test_kratky_dimensionless_peak_near_sqrt3():
    q, I, s, R = _sphere(noise=0.001)
    g = auto_guinier(q, I, s, 0.0, 1.3)
    x, y = kratky(q, I, s, g, dimensionless=True)
    xp, yp = kratky_peak(x[x < 4], y[x < 4])
    assert 1.5 < xp < 2.1 and yp == pytest.approx(1.1, abs=0.15)


def test_tab_runs_on_datasets(qapp):
    from prism.saxs_analysis_tab import SaxsAnalysisTab
    t = SaxsAnalysisTab()
    ds, cols = [], []
    for k, R in enumerate((20, 25, 30)):
        q, I, s, _ = _sphere(R=R, seed=k)
        ds.append(dict(q=q, I=I, sigma=s, energy=25.0 + 0.1 * k, path=f'f{k}.dat'))
        cols.append((255 - 60 * k, 100, 60 * k))
    t.set_datasets(ds, cols)
    t.show(); t._refresh()
    assert t._table.rowCount() == 3
    rgs = [float(t._table.item(k, 2).text()) for k in range(3)]
    assert rgs[0] < rgs[1] < rgs[2]
    t._chk_auto.setChecked(False); t._chk_kdim.setChecked(True); t._chk_plog.setChecked(True)
