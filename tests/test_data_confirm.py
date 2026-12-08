"""Data tab asks before removing / clearing datasets."""
import os
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
from PyQt6.QtWidgets import QApplication, QMessageBox

from prism.data_tab import DataTab

app = QApplication.instance() or QApplication([])


def _tab(n=4):
    dt = DataTab()
    q = np.linspace(0.01, 0.3, 30)
    for k in range(n):
        dt._datasets.append(dict(q=q, I=np.exp(-q * 10) + 0.001 * k, sigma=0.01 * np.ones_like(q),
                                 energy=11.0 + 0.01 * k, path=f'f{k}.dat', active=True,
                                 CF=1.0, Thickness=1.0))
    dt._sort_and_emit()
    return dt


def _answer(monkeypatch, button):
    asked = []
    def fake(parent, title, text, *a, **k):
        asked.append(title)
        return button
    monkeypatch.setattr(QMessageBox, 'question', fake)
    return asked


def test_clear_all_asks_and_respects_no(monkeypatch):
    dt = _tab()
    asked = _answer(monkeypatch, QMessageBox.StandardButton.No)
    dt._btn_clear.click()
    assert asked == ['Clear all data?'] and len(dt._datasets) == 4


def test_clear_all_yes(monkeypatch):
    dt = _tab()
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    dt._btn_clear.click()
    assert len(dt._datasets) == 0 and dt._table.rowCount() == 0


def test_remove_selected_asks_and_respects_no(monkeypatch):
    dt = _tab()
    dt._table.selectRow(1)
    asked = _answer(monkeypatch, QMessageBox.StandardButton.No)
    dt._btn_remove.click()
    assert asked == ['Remove selected data?'] and len(dt._datasets) == 4


def test_remove_selected_yes(monkeypatch):
    dt = _tab()
    dt._table.selectRow(1)
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    dt._btn_remove.click()
    assert len(dt._datasets) == 3


def test_clear_with_empty_list_does_not_ask(monkeypatch):
    dt = _tab(0)
    asked = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    dt._btn_clear.click()
    assert asked == []
