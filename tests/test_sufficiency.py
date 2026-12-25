import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np, pytest
from PyQt6.QtWidgets import QApplication
from prism.core.sufficiency import data_sufficiency, conditioning, design


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _synth(noise=0.01, f_range=True, seed=3, NE=12):
    rng = np.random.default_rng(seed)
    q = np.linspace(0.01, 0.5, 30); E = np.linspace(0, 1, NE)
    if f_range:
        fp = -3 - 4 * np.exp(-((E - .5) / .12) ** 2)
        fpp = 0.6 + 2.5 / (1 + np.exp(-(E - .5) / .02))
    else:
        fp = -3 - 0.001 * E; fpp = 0.6 + 0 * E
    MM = 1e3 * np.exp(-q * 8) + 1
    A = np.column_stack([np.ones(NE), 2 * fp, fp ** 2 + fpp ** 2])
    I = A @ np.vstack([MM, .4 * MM, .3 * MM])
    sig = noise * I + 1e-3
    return q, I + rng.normal(size=I.shape) * sig, sig, fp, fpp


def test_good_scan_is_determined_and_chi2_ok():
    r = data_sufficiency(*_synth())
    assert (r['verdict'] == 2).all()
    assert 0.5 < r['chi2_red_global'] < 1.6 and r['chi2_global_p'] > 0.001
    assert np.nanmedian(r['snr']['I_RR']) > 20


def test_energies_far_from_edge_are_not_sufficient():
    r = data_sufficiency(*_synth(f_range=False))
    assert r['cond'] > 1e3
    assert (r['verdict'] == 2).mean() < 0.2


def test_noisier_data_lowers_snr_and_wrong_sigma_flags_chi2():
    q, I, s, fp, fpp = _synth(0.01)
    lo = data_sufficiency(q, I, s, fp, fpp)
    hi = data_sufficiency(q, I, s * 5, fp, fpp)       # claimed σ too large → χ²_red ≪ 1
    assert hi['chi2_red_global'] < 0.2
    q2, I2, s2, *_ = _synth(0.2)
    assert np.nanmedian(data_sufficiency(q2, I2, s2, fp, fpp)['snr']['I_RR']) < \
        np.nanmedian(lo['snr']['I_RR'])


def test_difference_mode_and_panel(qapp):
    q, I, s, fp, fpp = _synth()
    r = data_sufficiency(q, I, s, fp, fpp, diff=True, ref_idx=0)
    assert r['names'] == ['I_RM', 'I_RR'] and np.isfinite(r['snr']['I_RR']).all()
    from prism.sufficiency_panel import SufficiencyPanel
    ctx = dict(q=q, I=I, sigma=s, fp=fp, fpp=fpp, diff=False, ref_idx=0, method='WLS',
               Z=0, dE_eV=0.0, energies=None, signature='x')
    p = SufficiencyPanel(lambda: ctx)
    p.evaluate()
    assert "BOTTOM LINE" in p._txt.toPlainText() and p.text_at(0.2).startswith('I_RR')


def test_tab_integration(qapp):
    from prism.decomposition_tab import DecompositionTab
    t = DecompositionTab()
    q, I, s, fp, fpp = _synth()
    t.set_data(q, I, s, energies=list(np.linspace(25.4, 25.6, 12)))
    t.set_elements([{'Z': 47, 'fp': fp, 'fpp': fpp, 'label': 'Ag', 'dE_eV': 0.0}])
    t._suff_panel.evaluate()
    assert t._suff_panel.result is not None
    assert t._suff_panel.result['sens'] is not None
