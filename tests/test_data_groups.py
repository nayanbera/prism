"""Files imported together form a set that stays together and can be selected/removed."""
import os
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
from PyQt6.QtWidgets import QApplication, QMessageBox

from prism.data_tab import DataTab

app = QApplication.instance() or QApplication([])


def _tab():
    dt = DataTab()
    q = np.linspace(0.01, 0.3, 30)
    # set 1: 11.00, 11.02 ; set 2: 11.01, 11.03  (interleaved in energy)
    for g, e in [(1, 11.00), (2, 11.01), (1, 11.02), (2, 11.03)]:
        dt._datasets.append(dict(q=q, I=np.exp(-q * 10), sigma=0.01 * np.ones_like(q),
                                 energy=e, path=f'/data/set{g}/f{e}.dat', active=True,
                                 CF=1.0, Thickness=1.0, group=g))
    dt._sort_and_emit()
    return dt


def test_sets_not_interleaved_and_tooltip():
    dt = _tab()
    assert [d['group'] for d in dt._datasets] == [1, 1, 2, 2]
    assert dt._table.item(0, dt._COL_FILE).toolTip() == '/data/set1/f11.0.dat'


def test_select_set_and_remove(monkeypatch):
    dt = _tab()
    monkeypatch.setattr(QMessageBox, 'question',
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    dt._table.selectRow(2)
    dt._btn_sel_group.click()
    assert dt._selected_rows() == {2, 3}
    dt._btn_remove.click()
    assert [d['group'] for d in dt._datasets] == [1, 1]


def test_slice_log_mode_plots_log10_values():
    dt = _tab()
    dt._chk_slice_logy.setChecked(True)
    dt._sl_q.setValue(5)
    pt = dt._slice_items[0][0]
    y = float(pt.getData()[1][0])
    I = float(np.interp(dt._q_grid()[5], dt._datasets[0]['q'], dt._datasets[0]['I']))
    assert y == pytest.approx(np.log10(I))
    dt._chk_slice_logy.setChecked(False)
    assert float(dt._slice_items[0][0].getData()[1][0]) == pytest.approx(I)


def test_element_edge_calculate_is_manual():
    dt = _tab()
    assert dt._elem_Z[0] == 0 and len(dt._elem_fp[0]) == 0     # nothing automatic
    cb = dt._elem_combo[0]
    cb.setCurrentIndex(next(i for i in range(cb.count()) if cb.itemText(i).startswith('Au (')))
    assert dt._elem_Z[0] == 79 and dt._elem_shell[0] == 'L3'
    assert dt._edge_combo[0].count() > 3 and len(dt._elem_fp[0]) == 0
    dt._edge_combo[0].setCurrentIndex(dt._edge_combo[0].findData('L2'))
    assert dt._elem_shell[0] == 'L2' and len(dt._elem_fp[0]) == 0
    dt._btn_calc[0].click()
    assert len(dt._elem_fp[0]) == 4
    dt._table.selectRow(0)                                       # follows the selection
    assert len(dt._elem_fp[0]) == 1


def test_color_button_matches_plot_and_can_change_it(monkeypatch):
    from PyQt6.QtGui import QColor
    from PyQt6.QtWidgets import QColorDialog
    dt = _tab()
    for row in range(4):
        btn = dt._table.cellWidget(row, dt._COL_COLOR)
        cur = dt._curves[row].opts['pen'].color()
        assert btn._rgb == (cur.red(), cur.green(), cur.blue())
    monkeypatch.setattr(QColorDialog, 'getColor', lambda *a, **k: QColor(10, 20, 30))
    dt._table.cellWidget(2, dt._COL_COLOR).click()
    cur = dt._curves[2].opts['pen'].color()
    assert (cur.red(), cur.green(), cur.blue()) == (10, 20, 30)
    assert dt._table.cellWidget(2, dt._COL_COLOR)._rgb == (10, 20, 30)
    brushes = {tuple(getattr(it.opts['brush'].color(), n)() for n in ('red', 'green', 'blue'))
               for it in dt._slice_items[0] if type(it).__name__ == 'ScatterPlotItem'}
    assert (10, 20, 30) in brushes or not dt._slice_items[0]
    dt._table.selectRow(0)                      # colours survive a rebuild
    assert dt._datasets[2]['color'] == (10, 20, 30)


def test_only_selected_curves_are_visible():
    dt = _tab()
    assert all(c.isVisible() for c in dt._curves)
    dt._table.selectRow(1)
    assert [c.isVisible() for c in dt._curves] == [False, True, False, False]
    dt._table.clearSelection()
    assert all(c.isVisible() for c in dt._curves)


def test_match_scale_per_set_and_undo():
    dt = DataTab()
    q = np.linspace(0.005, 0.3, 200)
    base = np.exp(-q * 10) + 0.05
    for g, scales in ((1, [1.0, 0.7, 1.3]), (2, [10.0, 7.0, 13.0])):
        for k, s in enumerate(scales):
            dt._datasets.append(dict(q=q, I=base * s, sigma=0.01 * base * s, energy=11.0 + 0.01 * k,
                                     path=f'g{g}_{k}.dat', active=True, CF=1.0, Thickness=1.0, group=g))
    dt._sort_and_emit()
    dt._btn_norm.click()
    lv = [dt._band_mean(d, 0.01, 0.04) for d in dt._datasets]
    assert np.allclose(lv[:3], lv[0]) and np.allclose(lv[3:], lv[3])
    assert lv[3] / lv[0] == pytest.approx(10.0, rel=1e-6)       # sets are not matched to each other
    dt._btn_norm_undo.click()
    assert [d['CF'] for d in dt._datasets] == [1.0] * 6
