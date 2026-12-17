"""Comparing several saved absorption data sets (XRF-tab CSV exports and plain text files)."""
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


def _loaded_tab(tab, tmp_path, sub='s1'):
    d = _scan(tmp_path / sub)
    _record(tmp_path / sub)
    tab.load_folder(str(d))
    tab._rois[0].update(lo=10, hi=13)
    tab._sync_table()
    tab._refresh()
    return d


def test_read_xrf_csv_roundtrip_gives_one_curve_per_roi(tab, tmp_path):
    from prism.core.absorption_io import read_absorption
    _loaded_tab(tab, tmp_path)
    tab._add_roi('Peak B', 20, 24)
    csv_path = str(tmp_path / 'out.csv')
    tab.write_csv(csv_path)
    cs = read_absorption(csv_path)
    assert [c['name'].split(' ', 1)[1] for c in cs] == ['ROI 1', 'Peak B']
    r = tab.result()
    for c, key in zip(cs, ('ROI 1', 'Peak B')):
        assert np.allclose(c['E'], r['E']) and np.allclose(c['y'], r['series'][key][0], rtol=1e-6)
        assert c['sigma'] is not None and 'XRF CSV' in c['note']
    assert cs[0]['name'].startswith('samp')                    # sample = folder above 'dante'


def test_read_plain_text_keV_and_eV_and_errors(tmp_path):
    from prism.core.absorption_io import read_absorption
    E = np.linspace(8.9, 9.0, 30)
    a = tmp_path / 'a.dat'
    np.savetxt(a, np.column_stack([E, E ** 2]), header='E mu')
    b = tmp_path / 'b.dat'
    np.savetxt(b, np.column_stack([E * 1000, E ** 2, E]))
    ca, cb = read_absorption(str(a))[0], read_absorption(str(b))[0]
    assert np.allclose(ca['E'], E) and np.allclose(cb['E'], E) and 'other columns ignored' in cb['note']
    bad = tmp_path / 'bad.dat'
    bad.write_text('1\n2\n3\n')
    with pytest.raises(ValueError):
        read_absorption(str(bad))


def test_compare_current_and_saved_curves(app, tab, tmp_path):
    from prism.core import xrf_mca as X
    from prism.xrf_compare import XRFCompareDialog
    _loaded_tab(tab, tmp_path, 's1')
    csv1 = str(tmp_path / 'one.csv')
    tab.write_csv(csv1)
    dlg = tab.open_compare()
    assert dlg is tab.open_compare()                           # one window, reused
    assert dlg.add_current('now') is not None
    dlg.add_file(csv1)
    txt = tmp_path / 't.dat'
    E = tab.result()['E']
    np.savetxt(txt, np.column_stack([E, 2 * tab.result()['series']['ROI 1'][0]]))
    dlg.add_file(str(txt))
    assert len(dlg.curves()) == 3
    assert len(dlg._pw.listDataItems()) == 3
    # snapshot is independent of the tab
    tab._rois[0].update(lo=20, hi=24)
    tab._sync_table()
    tab._refresh()
    assert np.allclose(dlg.curves()[0]['y'], np.array([40, 80, 120, 160.]))
    # scale and shift act on the selected curve only
    dlg._list.setCurrentRow(2)
    dlg._spin_scale.setValue(0.5)
    dlg._spin_dE.setValue(10.0)
    Ex, yx = dlg.prepared(dlg.curves()[2])
    assert np.allclose(yx, dlg.curves()[2]['y'] * 0.5) and np.allclose(Ex, dlg.curves()[2]['E'] + 0.01)
    # normalisation
    dlg._cmb_norm.setCurrentIndex(2)
    assert np.isclose(dlg.prepared(dlg.curves()[0])[1].min(), 0) and np.isclose(dlg.prepared(dlg.curves()[0])[1].max(), 1)
    dlg._cmb_norm.setCurrentIndex(0)
    # derivative mode suggests smoothing; unsmoothed overlay adds a trace
    dlg._cmb_mode.setCurrentIndex(1)
    assert dlg._sp_smooth.value() == 5 and not dlg._chk_ly.isEnabled()
    n = len(dlg._pw.listDataItems())
    dlg._chk_raw.setChecked(True)
    assert len(dlg._pw.listDataItems()) == 2 * n
    # hide, remove, clear
    dlg._list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert not dlg.curves()[0]['visible']
    dlg._list.setCurrentRow(0)
    dlg._remove()
    assert len(dlg.curves()) == 2 and dlg._list.count() == 2
    dlg._clear()
    assert dlg.curves() == [] and dlg._pw.listDataItems() == []


def test_no_current_roi_gives_none(app):
    from prism.xrf_compare import XRFCompareDialog
    assert XRFCompareDialog(get_current=lambda: None).add_current() is None
