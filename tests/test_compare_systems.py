"""Reading partial files and comparing several systems in one window."""
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _result(scale=1.0, n=50):
    q = np.logspace(-2.5, -0.5, n)
    d = dict(q=q, I_MM=scale * q ** -2, I_RM=scale * 0.1 * q ** -1.5, I_RR=-scale * 1e-3 * q ** -1,
             s_MM=0.01 * scale * q ** -2, s_RM=0.01 * q ** -1.5, s_RR=1e-5 * q ** -1)
    return d


def _save(tmp_path, name, d, sample='S', variant='Current result (as run in tab 3)'):
    from prism.export_tab import ExportTab
    hdr = (f'# ASAXS partial I(q)\n# Sample: {sample}\n# Created: now\n')
    p = tmp_path / name
    ExportTab._write_iq(p, d, hdr, variant)
    return str(p)


def test_read_export_format_roundtrip(app, tmp_path):
    from prism.core.partials_io import read_partials
    d = _result()
    p = _save(tmp_path, 'a.txt', d, sample='CdSe')
    r = read_partials(p)
    assert r['name'] == 'CdSe' and r['has_sigma']
    for k in ('q', 'I_MM', 'I_RM', 'I_RR', 's_MM', 's_RM', 's_RR'):
        assert np.allclose(r[k], d[k], rtol=1e-6)
    p2 = _save(tmp_path, 'b.txt', d, sample='CdSe', variant='free f"')
    assert read_partials(p2)['name'] == 'CdSe [free f"]'


def test_read_reference_format_and_errors(tmp_path):
    from prism.core.partials_io import read_partials
    ref = os.path.join(ROOT, 'test_data', 'au_sio2', 'ground_truth_partials.dat')
    if os.path.exists(ref):
        r = read_partials(ref)
        assert not r['has_sigma'] and r['name'] == 'ground_truth_partials' and len(r['q']) > 10
        assert np.all(np.diff(r['q']) > 0)
    bad = tmp_path / 'bad.txt'
    bad.write_text('1 2 3\n4 5 6\n')
    with pytest.raises(ValueError, match='at least 4 columns'):
        read_partials(str(bad))
    odd = tmp_path / 'odd.txt'
    odd.write_text('# whatever\n' + '\n'.join(' '.join(['1'] * 6) for _ in range(3)) + '\n')
    with pytest.raises(ValueError, match='cannot identify'):
        read_partials(str(odd))


def test_compare_current_unsaved_plus_files(app, tmp_path):
    from prism.compare_systems import CompareSystemsDialog
    cur = _result(1.0)
    dlg = CompareSystemsDialog(get_current=lambda: cur)
    assert dlg.add_current('just run') is not None
    dlg.add_file(_save(tmp_path, 'a.txt', _result(2.0), sample='A'))
    dlg.add_file(_save(tmp_path, 'b.txt', _result(3.0), sample='B'))
    names = [s['name'] for s in dlg.systems()]
    assert names == ['just run', 'A', 'B']
    assert len({s['color'] for s in dlg.systems()}) == 3
    for key in ('I_MM', 'I_RM', 'I_RR'):
        assert len([i for i in dlg._pw[key].listDataItems()]) >= 3    # one curve per system (+ dashed negatives)
    # snapshot: a later run does not alter it
    cur['I_MM'] = cur['I_MM'] * 100
    assert np.allclose(dlg.systems()[0]['I_MM'], _result(1.0)['I_MM'])
    # negative I_RR is shown dashed (extra curve) in log mode but not in linear mode
    n_log = len(dlg._pw['I_RR'].listDataItems())
    dlg._chk_ly.setChecked(False)
    assert len(dlg._pw['I_RR'].listDataItems()) == 3 < n_log
    dlg._chk_ly.setChecked(True)
    # hide a system, scale one, remove one
    dlg._list.item(1).setCheckState(__import__('PyQt6.QtCore', fromlist=['Qt']).Qt.CheckState.Unchecked)
    assert not dlg.systems()[1]['visible']
    dlg._list.setCurrentRow(2)
    dlg._spin_scale.setValue(10.0)
    assert dlg.systems()[2]['scale'] == 10.0
    dlg._list.setCurrentRow(0)
    dlg._remove()
    assert [s['name'] for s in dlg.systems()] == ['A', 'B'] and dlg._list.count() == 2
    dlg._clear()
    assert dlg.systems() == [] and dlg._pw['I_MM'].listDataItems() == []
    # hiding a partial hides its plot
    dlg._chk_part['I_RM'].setChecked(False)
    assert dlg._pw['I_RM'].isHidden() or not dlg._pw['I_RM'].isVisibleTo(dlg)


def test_no_current_decomposition_gives_none(app):
    from prism.compare_systems import CompareSystemsDialog
    assert CompareSystemsDialog(get_current=lambda: None).add_current() is None


def test_tab3_button_opens_dialog_with_its_result(app):
    from prism.decomposition_tab import DecompositionTab
    t = DecompositionTab()
    t._result = dict(_result(), cs_ratio=np.zeros(50), diff_mode=False)
    dlg = t.open_compare()
    assert dlg.add_current('x') is not None
    assert t.open_compare() is dlg                             # same window reused, systems kept
    assert len(dlg.systems()) == 1
