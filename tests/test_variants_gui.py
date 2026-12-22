"""Compare-variants tab and multi-choice partial export (offscreen Qt)."""
import os
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
from PyQt6.QtWidgets import QApplication, QFileDialog

from prism.decomposition_tab import DecompositionTab, VARIANTS
from prism.export_tab import ExportTab

app = QApplication.instance() or QApplication([])


def _loaded_tab():
    t = DecompositionTab()
    q = np.linspace(0.02, 0.4, 30)
    fp = np.array([-3.0, -4.5, -5.5, -6.5, -7.5, -8.5, -9.0, -8.0])
    fpp = np.array([0.5, 0.6, 0.8, 1.0, 2.0, 3.5, 4.0, 0.7])
    FM = 5 * np.exp(-(q * 30) ** 2 / 10) + 0.3
    FR = 3 * np.sinc(q * 8 / np.pi) * np.exp(-q * 5) - 0.2
    from prism.core.decompose import build_A
    I = build_A(fp, fpp) @ np.vstack([FM**2, FM * FR, FR**2])
    sig = 1e-3 * I.max(axis=0)[None, :] + np.zeros_like(I)
    t._q, t._I_matrix, t._sig, t._fp, t._fpp = q, I, sig, fp, fpp
    t._energies = list(np.linspace(9.5, 9.7, 8))
    t._spin_qmin.setValue(0.02); t._spin_qmax.setValue(0.4)
    return t


def test_compare_and_export_multiple_variants(tmp_path, monkeypatch):
    t = _loaded_tab()
    got = {}
    t.variants_done.connect(lambda v: got.update(v))
    for cb in t._chk_variant.values():
        cb.setChecked(True)
    t._run_compare()
    assert set(got) == set(VARIANTS)
    ima = got['C-S equality (IMA)']
    ineq = got['C-S inequality']
    assert np.all(ineq['I_RM']**2 <= ineq['I_MM'] * ineq['I_RR'] * (1 + 1e-6) + 1e-12)
    rel = got['Relaxed IMA ρ(q)']
    assert np.all(rel['I_RM']**2 <= rel['I_MM'] * rel['I_RR'] * (1 + 1e-6) + 1e-12)
    assert np.allclose(ima['I_RM']**2, ima['I_MM'] * ima['I_RR'], rtol=1e-8, atol=1e-12)
    assert all(v['chi2_red'] is not None for v in got.values())

    e = ExportTab()
    e.set_variants(got)
    assert len(e._variant_checks) == len(VARIANTS) + 1
    for n, cb in e._variant_checks.items():
        cb.setChecked(n in ('C-S equality (IMA)', 'Unconstrained'))
    out = tmp_path / 'sample_Iq.txt'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(out), ''))
    e._save_iq()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ['sample_Iq_C-S-equality-IMA.txt', 'sample_Iq_Unconstrained.txt']
    txt = (tmp_path / 'sample_Iq_C-S-equality-IMA.txt').read_text()
    assert '# Variant: C-S equality (IMA)' in txt
    data = np.loadtxt(tmp_path / 'sample_Iq_C-S-equality-IMA.txt')
    assert np.allclose(data[:, 3]**2, data[:, 1] * data[:, 5], rtol=1e-6, atol=1e-12)


def test_main_run_still_works_and_single_choice_keeps_filename(tmp_path, monkeypatch):
    t = _loaded_tab()
    t._chk_ima.setChecked(True)
    t._run()
    r = t.get_result()
    assert r is not None and np.allclose(r['I_RM']**2, r['I_MM'] * r['I_RR'], rtol=1e-8, atol=1e-12)
    e = ExportTab()
    e.set_decomposition(r)
    out = tmp_path / 'one.txt'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(out), ''))
    e._save_iq()
    assert [p.name for p in tmp_path.iterdir()] == ['one.txt']


def test_mismatched_elements_do_not_raise():
    """f'/f'' for 1 energy while the loaded matrix has 8 (selection changed): no exception."""
    t = _loaded_tab()
    one = np.array([-5.0])
    t.set_elements([{'fp': one, 'fpp': one, 'Z': 30, 'label': 'Zn'}])   # used to IndexError
    t._run(); t._run_compare()
    assert 'Mismatch' in t._lbl_status.text()
    assert 'different numbers of energies' in t._lbl_cmp.text()


def test_decomposition_progress_bar_counts_every_q_point():
    t = _loaded_tab()
    from prism.core import decompose as dc
    totals, ticks = [], []
    orig_start, orig_tick = t._progress_start, t._progress_tick
    t._progress_start = lambda total: (totals.append(total), orig_start(total))
    t._progress_tick = lambda: (ticks.append(1), orig_tick())      # looked up again when the run starts
    t._run()
    assert totals == [30] and len(ticks) == 30                      # 30 q points, one pass
    assert t._prog.value() == 100
    assert 'finished in' in t._lbl_eta.text()
    assert t._btn_run.isEnabled() and dc._progress_cb is None and t.last_run_seconds >= 0


def test_progress_bar_resets_after_error(monkeypatch):
    t = _loaded_tab()
    from prism.core import decompose as dc
    monkeypatch.setattr(t, '_direct_partials', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom')))
    t._run()
    assert 'Error: boom' in t._lbl_status.text()
    assert t._btn_run.isEnabled() and dc._progress_cb is None and 'stopped' in t._lbl_eta.text()
