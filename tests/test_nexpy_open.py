import os
import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication
from prism.core import nexpy_launcher as NL
from prism.data_tab import DataTab


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_is_hdf():
    assert NL.is_hdf('/a/b.h5') and NL.is_hdf('x.NXS') and not NL.is_hdf('x.dat')


def test_launch_command(tmp_path, monkeypatch):
    f = tmp_path / 'a.h5'; f.write_bytes(b'x')
    calls = []
    monkeypatch.setattr(NL.subprocess, 'Popen', lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(NL, 'find_nexpy', lambda: '/bin/nexpy')
    monkeypatch.setattr(NL, 'inbox_dir', lambda: tmp_path / 'inbox')
    assert NL.open_in_nexpy(f) and len(calls) == 1 and str(f.resolve()) in calls[0]
    assert not NL.open_in_nexpy(tmp_path / 'missing.h5')
    assert not NL.open_in_nexpy(tmp_path / 'x.dat')


def test_data_tab_double_click(qapp, tmp_path, monkeypatch):
    f = tmp_path / 'a.h5'; f.write_bytes(b'x')
    t = DataTab()
    q = np.linspace(0.01, 0.2, 20)
    t.add_datasets([dict(q=q, I=q * 0 + 1, sigma=q * 0 + .1, energy=7.1, path=str(f), active=True)])
    got = []
    import prism.data_tab as D
    monkeypatch.setattr(D, 'open_in_nexpy', lambda p, parent=None: got.append(p))
    t._on_cell_double_clicked(0, t._COL_FILE)
    t._on_cell_double_clicked(0, t._COL_ENERGY)      # editable cell: no launch
    assert got == [str(f)]


def test_second_file_goes_to_running_window(tmp_path, monkeypatch):
    box = tmp_path / 'inbox'; box.mkdir()
    (box / 'alive').write_text('1')                   # heartbeat → a NeXpy of ours is running
    f = tmp_path / 'b.h5'; f.write_bytes(b'x')
    calls = []
    monkeypatch.setattr(NL, 'inbox_dir', lambda: box)
    monkeypatch.setattr(NL, 'find_nexpy', lambda: '/bin/nexpy')
    monkeypatch.setattr(NL.subprocess, 'Popen', lambda cmd, **k: calls.append(cmd))
    assert NL.open_in_nexpy(f)
    assert calls == []                                # no new process
    reqs = list(box.glob('*.req'))
    assert len(reqs) == 1 and reqs[0].read_text().strip() == str(f.resolve())
