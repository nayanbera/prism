"""XRF (MCA) tab, headless Qt."""
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt6')
pytest.importorskip('h5py')
from PyQt6.QtCore import QSettings, Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from test_xrf_mca import _record, _scan  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(app, tmp_path):
    from prism.xrf_tab import XRFTab
    return XRFTab(settings=QSettings(str(tmp_path / 'xrf.ini'), QSettings.Format.IniFormat))


def test_load_fallback_roi_monitor_csv(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))                                    # record found automatically
    r = tab.result()
    assert set(r['sources']) == {'scan record: xtal_ene'}
    assert 'scan record: xtal_ene (4/4)' in tab._lbl_status.text()
    assert len(tab._rois) == 1                                 # auto ROI on the strongest peak
    tab._rois[0].update(lo=10, hi=13)
    tab._sync_table()
    tab._refresh()
    y = tab.result()['series']['ROI 1'][0]
    assert np.allclose(y, [40, 80, 120, 160])                  # ICR/OCR=2, live=2 s
    # monitor from the scan record: i0 = 1000*n
    tab._cmb_mon.setCurrentIndex(tab._cmb_mon.findText('scan record: i0'))
    assert np.allclose(tab.result()['series']['ROI 1'][0], y / (1000.0 * np.arange(1, 5)))
    tab._cmb_mon.setCurrentIndex(0)
    # editing the table moves the ROI
    tab._table.item(0, 2).setText('11')
    assert np.allclose(tab.result()['series']['ROI 1'][0], [20, 40, 60, 80])
    csv = tmp_path / 'o.csv'
    tab.write_csv(str(csv))
    txt = csv.read_text()
    assert '# energy source: scan record: xtal_ene (4/4)' in txt and 'ROI 1_sigma' in txt


def test_user_field_name_persists_and_overrides(tab, tmp_path, app):
    import h5py
    d = _scan(tmp_path)
    for p in sorted(d.glob('*.h5')):
        with h5py.File(p, 'a') as f:
            f['entry/instrument/NDAttributes/E_mono_eV'] = np.array([9000.0])
    tab.load_folder(str(d))
    assert set(tab.result()['sources']) == {'missing'}
    assert 'no value' in tab._lbl_status.text()
    tab._ed_h5key.setText('E_mono_eV')
    tab._cmb_unit.setCurrentIndex(1)                           # eV
    tab._ed_h5key.editingFinished.emit()
    assert set(tab.result()['sources']) == {'HDF5: E_mono_eV'} and np.allclose(tab.result()['E'], 9.0)
    from prism.xrf_tab import XRFTab
    t2 = XRFTab(settings=tab._qs)                              # remembered in a new session
    assert t2._ed_h5key.text() == 'E_mono_eV' and t2._cmb_unit.currentIndex() == 1


def test_send_to_data_tab(app, tmp_path, monkeypatch):
    monkeypatch.setenv('PRISM_DB_DIR', str(tmp_path / 'db'))
    from prism.main_window import MainWindow
    w = MainWindow()
    w._xrf_tab._qs = QSettings(str(tmp_path / 'x.ini'), QSettings.Format.IniFormat)
    d = _scan(tmp_path)
    _record(tmp_path)
    w._xrf_tab.load_folder(str(d))
    w._xrf_tab._btn_send.click()
    dt = w._data_tab
    assert dt._fl_method.currentIndex() == 1 and len(dt._xrf['E']) == 4
    assert 'scan record' in dt._xrf['label'] and w._tabs.currentWidget() is dt


def test_single_element_stuhrmann_shows_every_energy(app, tmp_path, monkeypatch):
    import glob
    monkeypatch.setenv('PRISM_DB_DIR', str(tmp_path / 'db'))
    from prism.core.io import load_file
    from prism.main_window import MainWindow
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(root, 'test_data', 'au_sio2', 'Au_SiO2_*keV.dat')))
    if not files:
        pytest.skip('no test SAXS data')
    win = MainWindow()                          # keep the window alive (Qt deletes children with it)
    dt = win._data_tab
    for p in files:
        ds = load_file(p)
        ds['active'] = True
        dt._datasets.append(ds)
    dt._sort_and_emit()
    cb = dt._elem_combo[0]
    cb.setCurrentIndex(next(i for i in range(cb.count())
                            if cb.itemText(i).startswith('Au') and 'L3' in cb.itemText(i)))
    dt._update_stuhr_slice(0.1)
    n = sum(1 for it in dt._slice_items[0] if type(it).__name__ == 'ScatterPlotItem')
    assert n == len(files)                      # was len(files) - 1 (max-f' point dropped)


def test_log_scales_and_roi_region_roundtrip(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    tab._rois[0].update(lo=10, hi=13)
    tab._sync_table()
    tab._refresh()
    assert tab._pw_spec.plotItem.ctrl.logYCheck.isChecked()         # spectrum: log y by default
    tab._chk_sx.setChecked(True)
    tab._chk_ry.setChecked(True)
    assert tab._pw_spec.plotItem.ctrl.logXCheck.isChecked()
    assert tab._pw_roi.plotItem.ctrl.logYCheck.isChecked()
    a, b = tab._regions[0].getRegion()
    assert np.allclose([a, b], np.log10([10, 13]))                  # drawn in log10 view coordinates
    tab._on_region_moved(0)
    assert (tab._rois[0]['lo'], tab._rois[0]['hi']) == (10, 13)     # and converted back unchanged
    tab._chk_sx.setChecked(False)
    assert np.allclose(tab._regions[0].getRegion(), [10, 13])


def test_file_list_selects_spectrum_and_shows_name(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    n = len(tab._points)
    assert tab._lst_files.count() == n + 1                     # sum row + one per file
    assert 'sum' in tab._lst_files.item(0).text().lower()
    assert tab._pw_spec.plotItem.titleLabel.text.startswith('Sum of all')
    tab._lst_files.setCurrentRow(2)                            # choose the 2nd file
    assert tab._sp_pt.value() == 2
    name = tab._points[1].path.split('/')[-1]
    assert name in tab._lst_files.item(2).text()
    assert name in tab._pw_spec.plotItem.titleLabel.text
    assert 'keV' in tab._pw_spec.plotItem.titleLabel.text
    tab._sp_pt.setValue(3)                                     # spinbox drives the list too
    assert tab._lst_files.currentRow() == 3


def test_spectrum_axis_uses_hdf5_calibration(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    assert tab._calib()[2].startswith('none')                  # synthetic files have no calibration
    for p in tab._points:
        p.meta['XRF_MCA_CalSlope'] = 4.86
        p.meta['XRF_MCA_CalOffset'] = -540.0
    tab._refresh()
    g, o, why = tab._calib()
    assert g == pytest.approx(0.00486) and o == pytest.approx(-0.54) and why.startswith('HDF5')
    assert 'HDF5: XRF_MCA_CalSlope' in tab._lbl_status.text()
    assert tab._pw_spec.getAxis('bottom').labelText == 'Energy (keV)'
    tab._cmb_calunit.setCurrentIndex(1)                        # keV/ch
    assert tab._calib()[0] == pytest.approx(4.86)
    tab._sp_gain.setValue(0.01)                                # manual override wins
    assert tab._calib()[2].startswith('manual')
    tab._sp_gain.setValue(0.0)
    tab._ed_calslope.setText('nope')                           # unknown field -> channels
    assert tab._calib()[2].startswith('none')


def test_remove_and_restore_files(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    n = len(tab._points)
    E0 = tab.result()['E'].copy()
    assert tab._lst_files.verticalScrollBarPolicy().name == 'ScrollBarAlwaysOn'
    tab._lst_files.item(2).setSelected(True)                   # second file
    gone = tab._points[1].number
    tab._remove_selected()
    assert len(tab._points) == n - 1 and gone not in [p.number for p in tab._points]
    assert tab._lst_files.count() == n                         # sum row + n-1 files
    assert len(tab.result()['E']) == n - 1
    assert np.allclose(tab.result()['E'], np.delete(E0, 1))    # energies stay with their files
    assert str(gone) in tab._lbl_removed.text()
    tab._restore_removed()
    assert len(tab._points) == n and np.allclose(tab.result()['E'], E0)
    assert tab._lbl_removed.text() == ''
    tab._lst_files.item(0).setSelected(True)                   # the sum row is not removable
    tab._remove_selected()
    assert len(tab._points) == n


def test_roi_table_edit_in_channels_or_keV(tab, tmp_path):
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    tab._rois[0].update(lo=10, hi=13)
    tab._sync_table()
    assert tab._table.item(0, 3).text() == '—'                 # no calibration yet
    assert not tab._table.item(0, 3).flags() & Qt.ItemFlag.ItemIsEditable
    for p in tab._points:
        p.meta['XRF_MCA_CalSlope'] = 10.0                      # 10 eV/channel
        p.meta['XRF_MCA_CalOffset'] = 0.0
    tab._refresh()
    assert tab._table.item(0, 3).text() == '0.1000' and tab._table.item(0, 4).text() == '0.1300'
    tab._table.item(0, 2).setText('40')                        # high edge entered in channels
    assert tab._rois[0]['hi'] == 40 and tab._table.item(0, 4).text() == '0.4000'
    tab._table.item(0, 3).setText('0.2')                       # low edge entered in keV
    assert tab._rois[0]['lo'] == 20 and tab._table.item(0, 1).text() == '20'
    tab._table.item(0, 4).setText('0.1')                       # high below low -> swapped
    assert (tab._rois[0]['lo'], tab._rois[0]['hi']) == (10, 20)


def test_panels_resizable_and_remembered(app, tmp_path):
    from PyQt6.QtWidgets import QSplitter
    from prism.xrf_tab import XRFTab
    ini = str(tmp_path / 's.ini')
    t = XRFTab(settings=QSettings(ini, QSettings.Format.IniFormat))
    t.resize(1600, 900)
    t.show()
    assert isinstance(t._split, QSplitter) and isinstance(t._plots_split, QSplitter)
    t._split.setSizes([600, 1000])
    t._plots_split.setSizes([200, 600])
    t._split.splitterMoved.emit(600, 1)
    t._plots_split.splitterMoved.emit(200, 1)
    assert t._split.sizes()[0] > 500 and t._plots_split.sizes()[1] > t._plots_split.sizes()[0]
    t2 = XRFTab(settings=QSettings(ini, QSettings.Format.IniFormat))
    t2.resize(1600, 900)
    t2.show()
    assert t2._split.sizes()[0] > 500


def test_send_to_fprime_tab(app, tmp_path, monkeypatch):
    monkeypatch.setenv('PRISM_DB_DIR', str(tmp_path / 'db'))
    from prism.main_window import MainWindow
    w = MainWindow()
    w._xrf_tab._qs = QSettings(str(tmp_path / 'x.ini'), QSettings.Format.IniFormat)
    d = _scan(tmp_path)
    _record(tmp_path)
    w._xrf_tab.load_folder(str(d))
    w._xrf_tab._btn_fp.click()
    pn = w._fp_tab.panel
    assert w._tabs.currentWidget() is w._fp_tab
    assert pn._data.shape == (4, 2)
    E, _ = pn._energy_mu()                                     # panel works in eV
    assert np.allclose(E, w._xrf_tab.result()['E'] * 1000) and np.all(np.diff(E) > 0)
    assert pn._combo_units.currentText() == 'keV'
    assert 'scan record' in pn._path


def test_roi_plot_derivatives(tab, tmp_path):
    from prism.core import xrf_mca as X
    d = _scan(tmp_path)
    _record(tmp_path)
    tab.load_folder(str(d))
    tab._rois[0].update(lo=10, hi=13)
    tab._sync_table()
    tab._refresh()
    E = tab.result()['E']
    y = tab.result()['series']['ROI 1'][0]
    item = lambda: tab._pw_roi.listDataItems()[0].getData()
    assert np.allclose(item()[1], y)                           # default: the signal itself
    tab._sp_dsmooth.setValue(1)
    tab._cmb_deriv.setCurrentIndex(1)
    xs, ys = item()
    ex, ed = X.derivative(E, y, 1)
    assert np.allclose(xs, ex) and np.allclose(ys, ed)
    assert not tab._chk_ry.isEnabled() and tab._sp_dsmooth.isEnabled()
    assert 'd(' in tab._pw_roi.getAxis('left').labelText
    tab._cmb_deriv.setCurrentIndex(2)
    assert np.allclose(item()[1], X.derivative(E, y, 2)[1])
    tab._cmb_deriv.setCurrentIndex(0)
    assert tab._chk_ry.isEnabled() and np.allclose(item()[1], y)


def test_smoothing_shown_against_unsmoothed_data(tab):
    from prism.core import xrf_mca as X
    rng = np.random.default_rng(0)
    E = np.linspace(8.0, 9.0, 80)
    y = 1 + np.tanh((E - 8.5) / 0.05) + rng.normal(0, 0.05, E.size)
    tab._points = [object()]                                   # only so the plot is not skipped
    tab._result = dict(E=E, series={'ROI 1': (y, np.ones_like(y))})
    tab._norm_text = 'counts'
    items = lambda: tab._pw_roi.listDataItems()
    tab._draw_roi_plot()
    assert len(items()) == 1 and np.allclose(items()[0].getData()[1], y)       # no smoothing: data only
    tab._sp_dsmooth.setValue(9)
    assert len(items()) == 2                                   # grey raw + smoothed curve
    assert np.allclose(items()[0].getData()[1], y)             # raw behind
    ys = items()[1].getData()[1]
    assert np.allclose(ys, X.smoothed(E, y, 9)[1]) and np.std(np.diff(ys)) < np.std(np.diff(y))
    tab._chk_raw.setChecked(False)
    assert len(items()) == 1 and np.allclose(items()[0].getData()[1], ys)
    tab._chk_raw.setChecked(True)
    tab._cmb_deriv.setCurrentIndex(1)                          # user chose 9: not overridden by the mode
    assert tab._sp_dsmooth.value() == 9 and len(items()) == 2
    raw_d = items()[0].getData()[1]
    assert np.std(raw_d) > np.std(items()[1].getData()[1])     # unsmoothed derivative is much noisier


def test_derivative_mode_suggests_smoothing_until_user_sets_it(tab):
    tab._cmb_deriv.setCurrentIndex(1)
    assert tab._sp_dsmooth.value() == 5
    tab._cmb_deriv.setCurrentIndex(0)
    assert tab._sp_dsmooth.value() == 1
