"""f'/f'' panel: separate element and edge choosers, filtered to the data range."""
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
pytest.importorskip('xraydb')
from PyQt6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _scan(lo_keV, hi_keV, n=40):
    E = np.linspace(lo_keV, hi_keV, n)
    return np.column_stack([E, np.ones(n)]), ['Energy (keV)', 'mu']


def _elements(p):
    return [p._combo_elem.itemData(i) for i in range(p._combo_elem.count())]


def test_only_edges_inside_data_range_are_offered(app):
    from prism.core import kk
    from prism.kk_panel import KKPanel
    p = KKPanel()
    assert p._combo_elem.count() > 50                          # every element before data
    data, names = _scan(11.7, 12.1)                            # contains Au L3 (11.919 keV)
    p.load_array(data, names, 'x')
    zs = _elements(p)
    assert 79 in zs and 47 not in zs                           # Au in, Ag (K 25.5 keV) out
    for Z in zs:                                               # every offered edge really is in range
        p._combo_elem.setCurrentIndex(zs.index(Z))
        for i in range(p._combo_edge.count()):
            assert 11700 <= kk.edge_energy_eV(Z, p._combo_edge.itemData(i)) <= 12100
    p._combo_elem.setCurrentIndex(zs.index(79))
    assert p.selected_edge() == (79, 'L3')


def test_untick_shows_everything_and_select_edge_forces_inclusion(app):
    from prism.kk_panel import KKPanel
    p = KKPanel()
    p.load_array(*_scan(11.7, 12.1), 'x')
    n = p._combo_elem.count()
    p._chk_range.setChecked(False)
    assert p._combo_elem.count() > n
    p._chk_range.setChecked(True)
    p.select_edge(47, 'K')                                     # outside the range, requested explicitly
    assert p.selected_edge() == (47, 'K')


def test_no_edge_in_range_gives_hint_and_scan_still_plotted(app):
    from prism.fprime_tab import FPrimeTab
    t = FPrimeTab()
    p = t.panel
    p.load_array(*_scan(8.45, 8.50), 'tiny')                   # no K/L edge between 8.45 and 8.50 keV
    assert p._combo_elem.count() == 0 and p._elem() is None
    assert 'No K or L edge' in p._lbl_info.text()
    assert p.measured() is not None
    assert len(t._pw_mu.listDataItems()) == 1                  # measured data shown regardless
    p._chk_range.setChecked(False)
    assert p._combo_elem.count() > 50


def test_state_roundtrip_still_works(app):
    from prism.kk_panel import KKPanel
    a = KKPanel()
    a.select_edge(79, 'L3')
    a.load_array(*_scan(11.7, 12.1), 'x')
    st = a.get_state()
    b = KKPanel()
    b.set_state(st)
    assert b.selected_edge() == (79, 'L3')


def test_range_limits_data_used(app):
    from prism.fprime_tab import FPrimeTab
    t = FPrimeTab()
    p = t.panel
    E = np.linspace(11.0, 13.0, 201)                           # keV, contains Au L3 (11.919)
    mu = 1.0 + 4.0 / (1.0 + np.exp(-(E - 11.919) / 0.002)) * np.exp(-(E - 11.919) / 1.0)
    p.load_array(np.column_stack([E, mu]), ['E', 'mu'], 'x')
    assert p.range_keV() == (11.0, 13.0)
    assert len(p._energy_mu(masked=True)[0]) == 201
    p.select_edge(79, 'L3')
    p.set_range(11.5, 12.5)
    assert len(p._energy_mu(masked=True)[0]) == 101
    p._compute()
    assert 'data used: 101 of 201' in p._lbl_info.text()
    lo, hi = p.current_result().nodes_eV[0], p.current_result().nodes_eV[-1]
    assert lo >= 11500 - 1 and hi <= 12500 + 1                 # the calculation saw only the range
    # the element list follows the range: an edge outside it disappears
    p.set_range(12.2, 12.9)
    assert 79 not in _elements(p)
    p._btn_full.click()
    assert p.range_keV() == (11.0, 13.0) and 79 in _elements(p)
    # plot: band + greyed excluded points
    p.set_range(11.5, 12.5)
    p._compute()
    assert len(t._pw_mu.listDataItems()) == 2
    assert any(type(i).__name__ == 'LinearRegionItem' for i in t._pw_mu.getPlotItem().items)
    # state keeps the range
    st = p.get_state()
    from prism.kk_panel import KKPanel
    q = KKPanel()
    q.set_state(st)
    assert q.range_keV() == (11.5, 12.5)


def test_dragging_the_band_sets_the_range(app):
    from prism.fprime_tab import FPrimeTab
    t = FPrimeTab()
    p = t.panel
    E = np.linspace(11.0, 13.0, 201)
    p.load_array(np.column_stack([E, np.ones_like(E)]), ['E', 'mu'], 'x')
    p._compute()
    reg = next(i for i in t._pw_mu.getPlotItem().items if type(i).__name__ == 'LinearRegionItem')
    reg.setRegion((11.4, 12.6))
    reg.sigRegionChangeFinished.emit(reg)
    assert p.range_keV() == (11.4, 12.6)


def test_requested_edge_survives_range_filter_and_wrong_edge_is_questioned(app, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from prism.fprime_tab import FPrimeTab
    t = FPrimeTab()
    t.request(0, 79, 'L3', 'Au')                               # Data tab wants Au L3 (11.919 keV)
    E = np.linspace(8.45, 9.3, 120)                            # scan far from it (Yb L3 / Cu K region)
    t.panel.load_array(np.column_stack([E, np.ones_like(E)]), ['E', 'mu'], 'x')
    assert t.panel.selected_edge() == (79, 'L3')               # not swapped for another element
    zs = _elements(t.panel)
    assert 29 in zs and 79 in zs                               # in-range elements plus the requested one
    t.panel.select_edge(29, 'K')                               # user picks another edge, then applies
    asked = []
    monkeypatch.setattr(QMessageBox, 'question',
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No))
    got = []
    t.apply_requested.connect(lambda slot, res: got.append(slot))
    t.panel._compute()
    t._use()
    assert asked and 'Different edge' in str(asked[0]) or 'Au' in str(asked[0])
    assert got == []
    t.clear_request()
    assert t.panel._pinned is None
