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


def _inject_fluorescence(dt, shape, kappa):
    """Add kappa*shape_k (flat in q) to every dataset; returns the added levels."""
    B = kappa * shape
    for ds, b in zip(dt._datasets, B):
        ds['I'] = ds['I'] + b
        ds.pop('I_raw', None); ds.pop('I_sub', None)
    return B


def test_fluorescence_methods(win, app, tmp_path):
    from prism.core import fluor
    dt = win._data_tab
    n = len(dt._datasets)
    E = np.array([d['energy'] for d in dt._datasets])
    from prism.anomalous_tab import _fp_fpp
    _, fpp = _fp_fpp(79, E)
    shape = fpp / E
    above = E > 11.919
    # strong fluorescence (swing >> SAXS change in the window) so the fit is well conditioned
    I0 = np.array([d['I'][(d['q'] >= dt._fl_qmin.value()) & (d['q'] <= dt._fl_qmax.value())].mean()
                   for d in dt._datasets])
    kappa = 20 * np.ptp(I0) / np.ptp(shape)
    B = _inject_fluorescence(dt, shape, kappa)

    # method 2: absorption shape (tabulated f'' of element 1)
    dt._fl_method.setCurrentIndex(2)
    assert dt._fluor_estimate()
    fit = dt._fluor['fit']
    assert abs(fit['kappa'] - kappa) < 0.1 * kappa
    ref = fit['ref']
    true_shift = B - B[ref]
    assert np.allclose(dt._fluor['shift'], true_shift, atol=0.15 * np.ptp(B))
    dt._fluor_subtract()
    assert all('I_sub' in d for d in dt._datasets)
    assert dt._btn_fl_fit.isEnabled()

    # method 1: XRF file with the same shape (own unit scale, normalised by I0)
    np.savetxt(tmp_path / 'xrf.dat', np.column_stack([E * 1000, shape * 2.0e5, np.full(n, 2.0e5)]))
    dt._xrf = None
    dt._fl_method.setCurrentIndex(1)
    assert not dt._fluor_estimate() and 'Load an XRF' in dt._lbl_fl.text()   # not loaded yet
    data, _ = kk.read_columns(str(tmp_path / 'xrf.dat'))
    dt._xrf = dict(E=data[:, 0] / 1000, y=data[:, 1], i0=data[:, 2], label='xrf.dat')
    assert dt._fluor_estimate()
    assert abs(dt._fluor['fit']['kappa'] - kappa) < 0.1 * kappa

    # method 0 still works and is the default behaviour
    dt._fl_method.setCurrentIndex(0)
    assert dt._fluor_estimate() and dt._fluor['fit'] is None
    assert np.allclose(dt._fluor['shift'], dt._fluor['be'] - dt._fluor['bb'], equal_nan=True)


def test_api_matches_gui(win, app):
    """The headless API and the GUI give the same numbers."""
    import prism.api as px
    dt, panel = win._data_tab, win._fp_tab.panel
    # fluorescence plateau method
    assert dt._fluor_estimate()
    _, info = px.subtract_fluorescence(dt._datasets, ['As K'], method='plateau', q_range=(dt._fl_qmin.value(), dt._fl_qmax.value()))
    assert np.allclose(np.nan_to_num(dt._fluor['shift']), np.nan_to_num(np.array(info['shift'])))
    # KK from file vs the panel
    panel.select_edge(79, 'L3')
    _load_sim(panel)
    ref = px.kk_from_file(SIM, 'Au', 'L3')
    E = np.linspace(11800, 12300, 30)
    assert np.allclose(panel.current_result().evaluate(E)[0], ref.evaluate(E)[0])
    assert np.allclose(px.kk_from_state(panel.get_state()).evaluate(E)[0], ref.evaluate(E)[0])


def _wait_finished(tab, app, timeout_ms=60000):
    from PyQt6.QtCore import QEventLoop, QTimer
    codes = []
    loop = QEventLoop()
    tab.command_finished.connect(lambda c: (codes.append(c), loop.quit()))
    QTimer.singleShot(timeout_ms, loop.quit)
    return codes, loop


def test_console_tab(win, app, tmp_path):
    c = win._console_tab
    # built-ins and tokens
    c.run(f'cd {tmp_path}')
    assert c._cwd == str(tmp_path)
    (tmp_path / 'a.dat').write_text('1'); (tmp_path / 'b.dat').write_text('2')
    c.run('ls'); assert 'a.dat' in c.text() and 'b.dat' in c.text()
    toks = win._console_tokens()
    assert len(toks['FILES']) == 20 and ' ' in toks['ELEM1']          # e.g. 'As K'
    assert c._split('decompose $FILES --element "$ELEM1"')[1:21] == toks['FILES']
    assert c._split('x *.dat')[1:] == [str(tmp_path / 'a.dat'), str(tmp_path / 'b.dat')]
    assert c._split('decompose --element "$ELEM1" --x=$ELEM1')[2:] == [toks['ELEM1'], '--x=' + toks['ELEM1']]
    c.run('frobnicate'); assert 'unknown command' in c.text()

    # a real command in a subprocess
    codes, loop = _wait_finished(c, app)
    c.run('prism-cli edge-info Au L3')
    loop.exec()
    assert codes == [0]
    out = c.text()
    assert '"energy_keV": 11.919' in out
    # failing command -> exit code reported in red
    codes, loop = _wait_finished(c, app)
    c.run('decompose nothere.dat --element "Au L3" --out o.npz')
    loop.exec()
    assert codes == [1] and '[exit 1]' in c.text() and 'error' in c.text()
    # output file lands in the console's working folder
    codes, loop = _wait_finished(c, app)
    c.run('fpfpp Au L3 --emin 11.8 --emax 12 --n 5 --out t.dat')
    loop.exec()
    assert codes == [0] and (tmp_path / 't.dat').exists()
    # completion
    c._edit.setText('dec'); c._complete(); assert c._edit.text().startswith('decompose')
    c._edit.setText('ls t.'); c._complete(); assert c._edit.text().startswith('ls t.dat')
    # busy guard + stop
    codes, loop = _wait_finished(c, app)
    c.run('kk ' + SIM + ' --element Au --edge L3')
    c.run('edge-info Au L3')
    assert 'still running' in c.text()
    loop.exec()


def test_row_selection_chooses_datasets(win):
    dt = win._data_tab
    n = len(dt._datasets)
    assert n >= 5 and dt._table.columnCount() == 7
    assert len(dt.energies()) == n                      # nothing selected -> all used
    dt._table.selectRow(1)
    sm, md = dt._table.selectionModel(), dt._table.model()
    for r in (3, 4):
        sm.select(md.index(r, 0), sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
    assert len(dt.energies()) == 3
    assert dt.energies() == [dt._datasets[r]['energy'] for r in (1, 3, 4)]
    dt._table.clearSelection()
    assert len(dt.energies()) == n
    dt._table.selectRow(0)
    dt._table.selectRow(2)
    dt._remove_selected()
    assert len(dt._datasets) == n - 1 and len(dt.energies()) == n - 1


def test_cf_thickness_columns_and_set_selected(win):
    dt = win._data_tab
    I0 = [d['I'].copy() for d in dt._datasets]
    assert dt._table.item(0, dt._COL_CF).text() == '1'
    dt._table.item(0, dt._COL_CF).setText('2')                  # edit one row
    np.testing.assert_allclose(dt._datasets[0]['I'], I0[0] * 2)
    dt._table.item(0, dt._COL_THICK).setText('abc')             # invalid: unchanged
    assert dt._datasets[0]['Thickness'] == 1.0
    dt._table.selectRow(1)
    sm, md = dt._table.selectionModel(), dt._table.model()
    sm.select(md.index(2, 0), sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
    dt._spin_th.setValue(0.5)
    dt._btn_set_th.click()                                      # selected rows only
    for r in (1, 2):
        np.testing.assert_allclose(dt._datasets[r]['I'], I0[r] * 2)
        assert dt._table.item(r, dt._COL_THICK).text() == '0.5'
    np.testing.assert_allclose(dt._datasets[3]['I'], I0[3])
    dt._table.clearSelection()
    dt._spin_cf.setValue(3.0)
    dt._btn_set_cf.click()                                      # none selected -> all
    np.testing.assert_allclose(dt._datasets[3]['I'], I0[3] * 3)
    np.testing.assert_allclose(dt._datasets[1]['I'], I0[1] * 6)
