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
