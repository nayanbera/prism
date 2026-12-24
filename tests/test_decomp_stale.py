"""Saved/compared decompositions must never silently come from different data."""
import os
import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication, QMessageBox
from prism.decomposition_tab import DecompositionTab
from prism.export_tab import ExportTab


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _data(seed, n=5, nq=40):
    rng = np.random.default_rng(seed)
    q = np.linspace(0.01, 0.3, nq)
    E = np.linspace(7.0, 7.5, n)
    fp = -np.linspace(1, 8, n)
    fpp = np.full(n, 4.0)
    I = np.array([(1 + 0.1 * f) * np.exp(-q * 20) + 0.01 for f in fp]) * (1 + 0.001 * rng.normal(size=(n, nq)))
    return q, I, 0.01 * I, list(E), fp, fpp


def _tab(seed=0):
    t = DecompositionTab()
    q, I, s, E, fp, fpp = _data(seed)
    t.set_data(q, I, s, energies=E, sources=[f'/d/f{i}.dat' for i in range(5)])
    t.set_elements([dict(Z=0, label='R', fp=fp, fpp=fpp)])
    return t


def test_result_goes_stale_when_data_changes(qapp):
    t, got = _tab(0), []
    t.result_stale.connect(got.append)
    t._run()
    assert t.get_result()['source']['files'][0] == '/d/f0.dat'
    assert got[-1] == ''
    q, I, s, E, fp, fpp = _data(1)
    t.set_data(q, I, s, energies=E)
    assert got[-1] != '' and 'PREVIOUS' in t._lbl_status.text()
    t._run()
    assert got[-1] == ''


def test_export_asks_before_saving_stale(qapp, monkeypatch, tmp_path):
    t, ex = _tab(0), ExportTab()
    t.result_stale.connect(ex.set_stale)
    t.decomposition_done.connect(lambda *a: ex.set_decomposition(t.get_result()))
    t._run()
    q, I, s, E, fp, fpp = _data(1)
    t.set_data(q, I, s, energies=E)
    asked = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: asked.append(1) or QMessageBox.StandardButton.No)
    ex._save_iq()
    assert asked


def test_clear_data_and_failed_run_drop_old_results(qapp):
    t = _tab(0)
    t._run()
    t.clear_data()
    t._run()
    assert t.get_result() is None
