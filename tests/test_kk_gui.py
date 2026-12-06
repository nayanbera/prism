"""f'/f'' tab, database and Data-tab 'Calculated' source (headless Qt)."""
import glob
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
from PyQt6.QtWidgets import QApplication  # noqa: E402

from prism.core import kk, kkdb  # noqa: E402
from prism.core.io import load_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, 'test_data', 'kk', 'Au_L3_transmission.dat')


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    monkeypatch.setenv('PRISM_DB_DIR', str(tmp_path / 'db'))
    from prism.main_window import MainWindow
    w = MainWindow()
    dt = w._data_tab
    files = sorted(glob.glob(os.path.join(ROOT, 'test_data', 'au_sio2', 'Au_SiO2_*keV.dat')))
    if not files:
        pytest.skip('no test SAXS data')
    for p in files:
        ds = load_file(p)
        ds['active'] = True
        dt._datasets.append(ds)
    dt._sort_and_emit()
    cb = dt._elem_combo[0]
    cb.setCurrentIndex(next(i for i in range(cb.count())
                            if cb.itemText(i).startswith('Au') and 'L3' in cb.itemText(i)))
    return w


def _load_sim(panel):
    data, names = kk.read_columns(SIM)
    panel.load_array(data, names, 'Au_L3_transmission.dat')
    assert panel.current_result() is not None


def test_db_roundtrip(tmp_path):
    st = {'Z': 79, 'shell': 'L3', 'element': 'Au', 'data': np.arange(6.).reshape(3, 2)}
    p = kkdb.save('foil 1', st, {'x': 1}, str(tmp_path))
    p2 = kkdb.save('foil 1', st, None, str(tmp_path))      # same name/second: no overwrite
    assert p != p2
    (tmp_path / 'junk.json').write_text('{"a": 1}')            # foreign file ignored
    ents = kkdb.list_entries(str(tmp_path))
    assert len(ents) == 2 and ents[0]['Z'] == 79
    doc = kkdb.load(p)
    assert np.allclose(doc['state']['data'], st['data'])
    kkdb.delete(p)
    assert len(kkdb.list_entries(str(tmp_path))) == 1


def test_panel_state_roundtrip(app):
    from prism.kk_panel import KKPanel
    a = KKPanel()
    a.select_edge(79, 'L3')
    _load_sim(a)
    a._spin_dE.setValue(1.5); a._spin_taper.setValue(20)
    a._compute()
    st = a.get_state()
    b = KKPanel()
    b.set_state(st)
    ra, rb = a.current_result(), b.current_result()
    E = np.linspace(ra.edge_eV - 100, ra.edge_eV + 300, 50)
    assert np.allclose(ra.evaluate(E)[0], rb.evaluate(E)[0])
    assert b.selected_edge() == (79, 'L3')


def test_select_edge_non_default_and_custom(app):
    from prism.kk_panel import KKPanel
    p = KKPanel()
    p.select_edge(47, 'K')
    assert p.selected_edge() == (47, 'K') and 'Ag' in p._combo_elem.currentText()
    p.select_edge(92, 'L3')                                # not a preset -> added
    assert p.selected_edge() == (92, 'L3')
    p.select_edge(44, 'K')
    assert p.selected_edge() == (44, 'K')


def test_calculated_source_flow(win, app):
    dt, tab = win._data_tab, win._fp_tab
    assert dt.active_elements[0]['Z'] == 79
    fp_tab = dt._elem_fp[0].copy()

    # choose "calculated" -> f'/f'' tab opens for this slot/edge
    dt._elem_src[0].setCurrentIndex(1)
    assert win._tabs.currentWidget() is tab
    assert tab._target['slot'] == 0 and tab.panel.selected_edge() == (79, 'L3')
    assert not tab._btn_use.isEnabled()                    # nothing calculated yet
    assert np.allclose(dt._elem_fp[0], fp_tab)             # tabulated still in use

    _load_sim(tab.panel)
    assert tab._btn_use.isEnabled()
    path = tab.save_current('sim foil')                    # goes into the database
    assert path and os.path.exists(path)
    tab._use()
    assert win._tabs.currentWidget() is dt                 # returned to the Data tab
    assert dt._elem_override[0] is not None
    assert dt._elem_src[0].currentIndex() == 1
    assert not np.allclose(dt._elem_fp[0], fp_tab)
    assert np.allclose(win._decomp_tab._elements[0]['fp'], dt._elem_fp[0])

    # back to tabulated
    dt._elem_src[0].setCurrentIndex(0)
    assert dt._elem_override[0] is None and np.allclose(dt._elem_fp[0], fp_tab)

    # a saved calculation can be reused later without the scan file
    dt._elem_src[0].setCurrentIndex(1)
    tab.panel.set_state(kkdb.load(path)['state'])
    assert tab.panel.current_result() is not None
    assert tab._list.count() == 1                          # listed for this edge
    tab._list.setCurrentRow(0)
    tab._load_entry()
    tab._use()
    assert dt._elem_override[0] is not None


def test_leaving_tab_without_applying(win, app):
    dt = win._data_tab
    dt._elem_src[0].setCurrentIndex(1)
    assert win._tabs.currentWidget() is win._fp_tab
    win._tabs.setCurrentWidget(dt)
    assert dt._elem_src[0].currentIndex() == 0 and win._fp_tab._target is None


def test_source_cleared_when_edge_changes(win, app):
    dt, tab = win._data_tab, win._fp_tab
    dt._elem_src[0].setCurrentIndex(1)
    _load_sim(tab.panel)
    tab._use()
    assert dt._elem_override[0] is not None
    dt._elem_shell[0] = 'L2'
    dt._compute_fp_fpp(0)
    assert dt._elem_override[0] is None and dt._elem_src[0].currentIndex() == 0


def test_keV_energy_file(app, tmp_path):
    """A scan recorded in keV gives the same result as the eV file."""
    from prism.kk_panel import KKPanel
    data, names = kk.read_columns(SIM)
    ev = KKPanel(); ev.select_edge(79, 'L3'); ev.load_array(data, names, 'ev')
    kev_data = data.copy(); kev_data[:, 0] /= 1000.0
    kv = KKPanel(); kv.select_edge(79, 'L3'); kv.load_array(kev_data, names, 'kev')
    assert kv._combo_units.currentText() == 'keV' and ev._combo_units.currentText() == 'eV'
    E = np.linspace(11800, 12300, 40)
    assert np.allclose(ev.current_result().evaluate(E)[0], kv.current_result().evaluate(E)[0], atol=1e-6)
    # manual override of the units is respected (wrong units -> no valid estimate)
    kv._combo_units.setCurrentText('eV'); kv._compute()
    assert kv.current_result() is None
    kv._combo_units.setCurrentText('keV'); kv._compute()
    assert kv.current_result() is not None
