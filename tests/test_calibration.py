"""CF / Thickness metadata: read at import, default 1, I and sigma scaled by CF/Thickness."""
import numpy as np
import pytest

from prism.core import io


def _txt(tmp_path, header):
    p = tmp_path / 's_11000eV.dat'
    p.write_text(header + '0.01 10 1\n0.02 8 1\n0.03 6 1\n')
    return p


def test_text_defaults_to_unity(tmp_path):
    d = io.load_txt(_txt(tmp_path, '# Energy = 11.0\n'))
    assert d['CF'] == 1.0 and d['Thickness'] == 1.0
    np.testing.assert_allclose(d['I'], [10, 8, 6])


def test_text_header_scaling(tmp_path):
    d = io.load_txt(_txt(tmp_path, '# Energy = 11.0\n# CF = 2.0\n# Thickness = 0.5\n'))
    assert (d['CF'], d['Thickness']) == (2.0, 0.5)
    np.testing.assert_allclose(d['I'], [40, 32, 24])
    np.testing.assert_allclose(d['sigma'], [4, 4, 4])


def test_bad_values_fall_back_to_one(tmp_path):
    d = io.load_txt(_txt(tmp_path, '# CF = 0\n# Thickness = abc\n'))
    assert d['CF'] == 1.0 and d['Thickness'] == 1.0


def test_frames_h5_per_frame_and_scalar(tmp_path):
    h5py = pytest.importorskip('h5py')
    p = tmp_path / 'x_frames_1d.h5'
    with h5py.File(p, 'w') as f:
        g = f.create_group('entry/frames_1d')
        g['I'] = np.ones((2, 3)); g['sigma'] = np.full((2, 3), 0.1)
        g['q_grids'] = np.array([[0.01, 0.02, 0.03]]); g['q_index'] = [0, 0]
        g['raw_energy_kev'] = [11.0, 11.0]
        g['CF'] = [2.0, 4.0]
        f['entry'].attrs['Thickness'] = 0.5
    a, b = io.load_frames_1d(p)
    assert (a['CF'], b['CF'], a['Thickness']) == (2.0, 4.0, 0.5)
    np.testing.assert_allclose(a['I'], 4.0)
    np.testing.assert_allclose(b['I'], 8.0)
    np.testing.assert_allclose(b['sigma'], 0.8)
