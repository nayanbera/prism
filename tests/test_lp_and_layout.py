"""LP bounds honour the selected conditions; q marker on partials + Stuhrmann side by side."""
import os
import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication
from prism.decomposition_tab import DecompositionTab


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _tab(n=8, nq=30):
    q = np.logspace(-2, -0.7, nq)
    fp = -np.linspace(1, 9, n); fpp = np.full(n, 4.0)
    FM, FR = 10 * np.exp(-q * 8), 3 * np.exp(-q * 6)
    I = np.array([(FM + f * FR) ** 2 + (d * FR) ** 2 for f, d in zip(fp, fpp)])
    rng = np.random.default_rng(1)
    sig = 0.01 * I
    I = I + sig * rng.normal(size=I.shape)
    t = DecompositionTab()
    t.set_data(q, I, sig, energies=list(np.linspace(7, 7.5, n)))
    t.set_elements([dict(Z=0, label='R', fp=fp, fpp=fpp)])
    return t, FR ** 2


def _bounds(t):
    t._run_lp_bounds()
    b = t._lp_bounds
    return b['lo'][0], b['hi'][0]


def test_bounds_follow_options(qapp):
    t, rr = _tab()
    lo, hi = _bounds(t)                       # default: direct, ≥0
    assert np.isfinite(hi).all() and (hi >= lo - 1e-12).all()
    t._chk_nonneg.setChecked(False)
    lo2, hi2 = _bounds(t)
    assert (lo2 <= lo + 1e-9).all()           # dropping ≥0 can only widen
    t._chk_nonneg.setChecked(True)
    t._chk_cs_enforce.setChecked(True)
    lo3, hi3 = _bounds(t)
    f = np.isfinite(lo3)
    assert f.sum() > 10 and (lo3[f] >= lo[f] - 1e-9).all()           # C-S floor can only raise the lower bound
    assert 'C-S floor' in t._lbl_status.text()


def test_bounds_ima_contain_truth(qapp):
    t, rr = _tab()
    t._chk_ima.setChecked(True)
    lo, hi = _bounds(t)
    ok = np.isfinite(lo) & np.isfinite(hi)
    assert ok.all()
    rr = rr[:len(lo)]
    assert ((lo <= rr * 1.05) & (hi >= rr * 0.95)).mean() > 0.9
    assert 'IMA' in t._lbl_status.text()


def test_bounds_difference_mode(qapp):
    t, rr = _tab()
    t._chk_diff.setChecked(True)
    lo, hi = _bounds(t)
    assert np.isfinite(hi).all()
    assert 'difference' in t._lbl_status.text()


def test_q_marker_on_all_panels(qapp):
    t, _ = _tab()
    t._sl_q.setValue(10)
    qv = t._q[10]
    assert abs(t._st_vline.value() - np.log10(qv)) < 1e-9
    assert abs(t._iq_vline.value() - np.log10(qv)) < 1e-9
    assert abs(t._cs_vline.value() - np.log10(qv)) < 1e-9
    t._chk_logq.setChecked(False)
    assert abs(t._iq_vline.value() - qv) < 1e-9
