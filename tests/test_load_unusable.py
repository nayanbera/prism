"""A file whose intensities are all <= 0 must be rejected cleanly, not crash the Data tab."""
import os
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def _write(path, E, I):
    q = np.linspace(0.02, 0.3, 20)
    with open(path, 'w') as f:
        f.write(f'#Energy={E}\n#columns=q I err\n')
        for a, b in zip(q, I):
            f.write(f'{a} {b} 1e-6\n')


def test_all_negative_file_raises_clear_error(tmp_path):
    from prism.core.io import load_many
    p = tmp_path / 'neg.dat'
    _write(p, 26.6, -np.ones(20) * 1e-5)
    with pytest.raises(ValueError, match='no usable points'):
        load_many(str(p))


def test_data_tab_skips_bad_file_and_loads_rest(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
    app = QApplication.instance() or QApplication([])
    from prism.data_tab import DataTab
    paths = []
    for i in range(5):
        p = tmp_path / f'e{i}.dat'
        _write(p, 26.2 + 0.1 * i, (-1.0 if i == 2 else 1.0) * np.ones(20) * 1e-3)
        paths.append(str(p))
    warned = []
    monkeypatch.setattr(QFileDialog, 'getOpenFileNames', staticmethod(lambda *a, **k: (paths, '')))
    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(lambda *a, **k: warned.append(a[2])))
    t = DataTab()
    t._add_files()
    assert t._table.rowCount() == 4
    assert len(warned) == 1 and 'e2.dat' in warned[0]
