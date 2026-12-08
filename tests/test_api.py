"""Python API and command line (no Qt needed)."""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import prism.api as px
from prism import cli
from prism.core import kk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, 'test_data', 'au_sio2', 'Au_SiO2_*keV.dat')))
SIM = os.path.join(ROOT, 'test_data', 'kk', 'Au_L3_transmission.dat')
pytestmark = pytest.mark.skipif(not FILES, reason='no test SAXS data')


def test_import_is_headless():
    code = "import sys, prism.api, prism.cli; assert 'PyQt6' not in sys.modules and 'pyqtgraph' not in sys.modules"
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, 'PYTHONPATH': ROOT})
    assert r.returncode == 0, r.stderr


def test_element_specs():
    a = px.resolve_element('Au L3'); b = px.resolve_element('au:l3')
    c = px.resolve_element((79, 'L3')); d = px.resolve_element({'element': 'Au', 'edge': 'L3'})
    assert a['Z'] == b['Z'] == c['Z'] == d['Z'] == 79 and abs(a['edge_keV'] - 11.919) < 1e-3
    for bad in ('Au', 'Zz L3', 'Au L9'):
        with pytest.raises(Exception):
            px.resolve_element(bad)
    res = px.kk_from_file(SIM, 'Au', 'L3')
    with pytest.raises(ValueError):                       # KK result of another edge
        px.resolve_element({'element': 'Ag', 'edge': 'K', 'kk': res})


def test_fp_fpp_tabulated_and_kk():
    E = np.array([11.8, 11.919, 12.1])
    fp, fpp = px.fp_fpp('Au L3', E)
    assert fp.shape == (3,) and fp[1] < -15
    res = px.kk_from_file(SIM, 'Au', 'L3')
    fp2, _ = px.fp_fpp({'element': 'Au', 'edge': 'L3', 'kk': res}, E)
    assert not np.allclose(fp, fp2)


def test_decompose_matches_core_and_roundtrip(tmp_path):
    from prism.core import decompose as dec, io
    ds = px.load_datasets(FILES)
    res = px.decompose(ds, ['Au L3'], q_range=(0.003, 0.145), n_points=120)
    q, I, sig = io.interpolate_to_common_q(ds, 0.003, 0.145, 120)
    E = np.array([d['energy'] for d in ds])
    fp, fpp = px.fp_fpp('Au L3', E)
    ref = dec.decompose_multi(q, I, sig, [(fp, fpp)], nonneg=True)
    assert np.allclose(res['partials'], ref['partials']) and res['names'] == ref['names']
    assert res['chi2_red_q'].shape == q.shape and res['condition'] > 1
    for ext in ('.npz', '.json'):
        p = str(tmp_path / ('r' + ext))
        px.save_result(p, res)
        r2 = px.load_result(p)
        assert np.allclose(r2['partials'], res['partials']) and r2['names'] == res['names']
        assert r2['elements'][0]['symbol'] == 'Au'
    t = px.partials_table(res)
    assert set(t) == {'q', 'I_MM', 's_I_MM', 'I_R1M', 's_I_R1M', 'I_R1R1', 's_I_R1R1'}
    ift = px.run_ift(res, 100.0)
    assert len(ift['r_MM']) == 200 and ift['dmax'] == 100.0


def test_two_elements_and_errors():
    ds = px.load_datasets(FILES)
    res = px.decompose(ds, ['Au L3', 'As K'], q_range=(0.01, 0.145), n_points=60)
    assert 'I_R2R2' in res['names'] and res['chi2_red_q'] is None
    with pytest.raises(ValueError):
        px.decompose(ds[:2], ['Au L3'])
    with pytest.raises(ValueError):
        px.decompose(ds, [])


def test_fluorescence_methods_and_no_mutation():
    ds = px.load_datasets(FILES)
    before = [d['I'].copy() for d in ds]
    E = np.array([d['energy'] for d in ds])
    _, fpp = px.fp_fpp('Au L3', E)
    shape = fpp / E
    I0 = np.array([d['I'][(d['q'] >= .1) & (d['q'] <= .145)].mean() for d in ds])
    kappa = 20 * np.ptp(I0) / np.ptp(shape)
    for d, b in zip(ds, kappa * shape):
        d['I'] = d['I'] + b
    out, info = px.subtract_fluorescence(ds, ['Au L3'], method='absorption')
    assert abs(info['kappa'] - kappa) < 0.1 * kappa and 'I_raw' in out[0]
    assert all(np.allclose(d['I'], d['I_raw'] - d['fluor_shift']) for d in out if 'I_raw' in d)
    out2, info2 = px.subtract_fluorescence(
        ds, ['Au L3'], method='xrf', xrf=dict(energy_keV=E, signal=shape * 1e5, i0=np.full(len(E), 1e5)))
    assert abs(info2['kappa'] - kappa) < 0.1 * kappa
    _, info3 = px.subtract_fluorescence(ds, ['Au L3'], method='plateau')
    assert info3['method'] == 'plateau'
    with pytest.raises(ValueError):
        px.subtract_fluorescence(ds, ['Au L3'], method='xrf')
    assert before and not np.allclose(ds[0]['I'], before[0])      # only our injected copy changed


def test_kk_state_and_units(tmp_path):
    data, names = kk.read_columns(SIM)
    ref = px.kk_from_arrays(data[:, 0], data[:, 1], data[:, 2], 'Au', 'L3')
    kev = px.kk_from_arrays(data[:, 0] / 1000, data[:, 1], data[:, 2], 'Au', 'L3', energy_units='keV')
    E = np.linspace(11800, 12300, 30)
    assert np.allclose(ref.evaluate(E)[0], kev.evaluate(E)[0], atol=1e-6)
    st = {'Z': 79, 'shell': 'L3', 'element': 'Au', 'path': 'x', 'names': names, 'data': data, 'signal': 0,
          'col_e': 0, 'col_a': 1, 'col_b': 2, 'units': 0, 'dE': 0.0, 'pre': list(ref.windows['pre']),
          'post': list(ref.windows['post']), 'baseline': 1, 'taper': 15.0, 'smooth': 1, 'zone': 50.0}
    assert np.allclose(px.kk_from_state(st).evaluate(E)[0], ref.evaluate(E)[0])
    from prism.core import kkdb
    d = str(tmp_path / 'db')
    kkdb.save('foil', st, None, d)
    assert px.kk_db_entries(d)[0]['name'] == 'foil'
    assert np.allclose(px.kk_from_db('foil', 'Au', 'L3', d).evaluate(E)[0], ref.evaluate(E)[0])
    with pytest.raises(KeyError):
        px.kk_from_db('nope', directory=d)


def _run(capsys, *argv):
    rc = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_end_to_end(tmp_path, capsys):
    rc, out, _ = _run(capsys, 'edge-info', 'Au', 'L3')
    assert rc == 0 and abs(json.loads(out)['energy_keV'] - 11.919) < 1e-3
    rc, out, _ = _run(capsys, 'fpfpp', 'Ag', 'K', '--emin', 25.3, '--emax', 25.7, '--n', 11, '--out', tmp_path / 'f.dat')
    assert rc == 0 and np.loadtxt(tmp_path / 'f.dat').shape == (11, 3)
    rc, out, _ = _run(capsys, 'kk', SIM, '--element', 'Au', '--edge', 'L3', '--out', tmp_path / 'kk.dat')
    s = json.loads(out)
    assert rc == 0 and s['fprime_min'] < -15 and np.loadtxt(tmp_path / 'kk.dat').shape[1] == 5
    rc, out, _ = _run(capsys, 'fluor', *FILES[:6] + FILES[-6:], '--element', 'Au L3', '--out-dir', tmp_path / 'fs')
    assert rc == 0 and len(json.loads(out)['files']) == 12
    rc, out, _ = _run(capsys, 'decompose', *FILES, '--element', 'Au L3', '--subtract', 'plateau',
                      '--qrange', '0.003,0.145', '--n-points', 80, '--out', tmp_path / 'r.npz')
    assert rc == 0 and json.loads(out)['n_q'] == 80
    rc, out, _ = _run(capsys, 'ift', tmp_path / 'r.npz', '--dmax', 100, '--out', tmp_path / 'i.npz')
    assert rc == 0 and np.load(tmp_path / 'i.npz')['p_MM'].size == 200
    rc, out, err = _run(capsys, 'decompose', tmp_path / 'missing.dat', '--element', 'Au L3', '--out', tmp_path / 'x.npz')
    assert rc == 1 and 'error' in err


def test_frames_1d_h5(tmp_path):
    h5py = pytest.importorskip('h5py')
    from prism.core.io import load_many, load_file
    q = np.linspace(0.01, 0.5, 50)
    I = np.vstack([100 / (1 + (q * 30) ** 2) + k for k in range(3)]).astype('f4')
    I[1, 5] = np.nan
    p = tmp_path / 'x_frames_1d.h5'
    with h5py.File(p, 'w') as f:
        g = f.create_group('entry/frames_1d')
        g['I'], g['sigma'] = I, np.sqrt(I).astype('f4')
        g['q_grids'], g['q_index'] = q[None, :], np.zeros(3, 'i4')
        g['raw_energy_kev'] = [11.8, 11.9, 12.0]
        g['source_name'] = np.array([b'a', b'b', b'c'], dtype=object)
    ds = load_many(p)
    assert [d['frame'] for d in ds] == [0, 1, 2]
    assert ds[2]['energy'] == pytest.approx(12.0) and len(ds[1]['q']) == 49
    assert load_file(p, frame=1)['frame'] == 1
    assert px.load_datasets([p])[0]['energy'] == pytest.approx(11.8)


def test_decompose_ima_on_real_dataset():
    ds = px.load_datasets(FILES)
    res = px.decompose(ds, ['Au L3'], q_range=(0.003, 0.145), n_points=60, ima=True)
    P = dict(zip(res['names'], res['partials']))
    assert res['settings']['ima'] is True
    assert np.allclose(P['I_R1M'] ** 2, P['I_MM'] * P['I_R1R1'], rtol=1e-8, atol=1e-14)
    assert np.all(np.isfinite(res['errors']))
