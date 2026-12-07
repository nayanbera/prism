import json
import os
import subprocess
import sys

import numpy as np
import pytest

import prism.api as px
from prism.core import stability as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = np.geomspace(0.01, 0.5, 300)
BASE = 1e3 / (1 + (Q * 40) ** 2) + 1


def frames(n, drift=0.0, seed=1, energy=11.9, times=False, damage_from=None, sig_scale=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        f = drift * k / n
        if damage_from is not None and k >= damage_from:
            f = 0.08
        I = BASE * (1 + f * (Q < 0.05))
        s = np.sqrt(I) * 0.5
        d = dict(q=Q, I=I + rng.normal(0, s * sig_scale), sigma=s, energy=energy,
                 path=f'run_{k:03d}.dat')
        if times:
            d['time'] = 1.7e9 + 30.0 * k
        out.append(d)
    return out


def test_stable_and_drift():
    g = st.check(frames(40))['groups'][0]
    assert g['verdict'] == 'stable' and abs(g['slope_z']).max() < 3 and 0.5 < g['median_chi2'] < 1.5
    g = st.check(frames(40, drift=0.05))['groups'][0]
    assert g['verdict'] == 'evolving'
    assert g['slope_z'][0] > 10 and g['drift'][0] == pytest.approx(0.05 * 39 / 40, rel=0.3)
    assert g['spearman_rho'] > 0.5 and g['p_lag1'] < 0.01


def test_sudden_damage_onset():
    g = st.check(frames(40, damage_from=25))['groups'][0]
    assert g['verdict'] == 'evolving' and g['onset'] is not None and 22 <= g['onset'] <= 27
    assert g['good'][:20].all() and not g['good'][30:].any()


def test_underestimated_sigma_is_rescaled_not_flagged():
    g = st.check(frames(40, sig_scale=4.0))['groups'][0]
    assert g['verdict'] == 'stable' and g['sigma_scale'] == pytest.approx(4.0, rel=0.25)
    assert any('underestimated' in m for m in g['messages'])
    g = st.check(frames(40, sig_scale=4.0), rescale_sigma=False)['groups'][0]
    assert g['median_chi2'] > 5


def test_ordering_time_vs_frame_number():
    ds = frames(30, drift=0.05, times=True)
    shuffled = ds[::-1]                                   # reversed input order
    g = st.check(shuffled)['groups'][0]
    assert g['axis'] == 'time (s)' and g['verdict'] == 'evolving' and g['slope_z'][0] > 10
    assert g['t'][-1] == pytest.approx(29 * 30.0)
    # without times the file-name numbering (natural order) is used, even if loaded reversed
    ds2 = [{k: v for k, v in d.items() if k != 'time'} for d in ds][::-1]
    g2 = st.check(ds2)['groups'][0]
    assert g2['axis'] == 'frame number' and g2['slope_z'][0] > 10
    # time stamps may be ISO strings
    iso = [dict(d, time='2026-12-04T22:%02d:00Z' % (k % 60)) for k, d in enumerate(frames(10))]
    assert st.check(iso)['groups'][0]['axis'] == 'time (s)'


def test_groups_and_too_few():
    ds = frames(10, energy=11.9) + frames(2, energy=12.0) + frames(10, energy=11.95)
    r = st.check(ds)
    es = [round(g['energy'], 3) for g in r['groups']]
    assert es == [11.9, 11.95, 12.0]
    assert r['groups'][2]['status'] == 'too few frames'
    rows = px.stability_summary(r)
    json.dumps(rows, default=float)
    assert rows[0]['verdict'] == 'stable' and rows[2]['verdict'] == 'n/a'


def test_two_levels_random_order_not_evolving():
    """Two intensity states randomly interleaved: no time evolution."""
    rng = np.random.default_rng(5)
    ds = frames(60, seed=3)
    for d in ds:
        d['I'] = d['I'] * (1 + 0.006 * rng.choice([-1, 1]))
    assert st.check(ds)['groups'][0]['verdict'] != 'evolving'


def test_time_from_files(tmp_path):
    h5py = pytest.importorskip('h5py')
    from prism.core.io import load_file, load_many
    p = tmp_path / 'a_11.9keV.dat'
    np.savetxt(p, np.column_stack([Q, BASE, np.sqrt(BASE)]), header='timestamp = 1733400000.5')
    assert load_file(p)['time'] == pytest.approx(1733400000.5)
    p2 = tmp_path / 'b_11.9keV.dat'
    np.savetxt(p2, np.column_stack([Q, BASE, np.sqrt(BASE)]), header='time: 2026-12-04T22:53:23Z')
    assert load_file(p2)['time'] > 1.7e9
    p3 = tmp_path / 'c_11.9keV.dat'
    np.savetxt(p3, np.column_stack([Q, BASE, np.sqrt(BASE)]))
    assert load_file(p3)['time'] is None
    h = tmp_path / 'f_frames_1d.h5'
    with h5py.File(h, 'w') as f:
        g = f.create_group('entry/frames_1d')
        g['I'] = np.tile(BASE, (3, 1)).astype('f4'); g['sigma'] = np.sqrt(np.tile(BASE, (3, 1))).astype('f4')
        g['q_grids'] = Q[None, :]; g['q_index'] = np.zeros(3, 'i4')
        g['raw_energy_kev'] = [11.9] * 3
        g['timestamp'] = [10.0, 20.0, 30.0]
    assert [d['time'] for d in load_many(h)] == [10.0, 20.0, 30.0]


def test_cli_damage(tmp_path):
    ds = frames(12, drift=0.1)
    files = []
    for k, d in enumerate(ds):
        p = tmp_path / f'run_{k:03d}_11.9keV.dat'
        np.savetxt(p, np.column_stack([d['q'], d['I'], d['sigma']]))
        files.append(str(p))
    out = tmp_path / 'rep.json'
    r = subprocess.run([sys.executable, '-m', 'prism.cli', 'damage', *files, '--out', str(out)],
                       capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert rep['groups'][0]['n_frames'] == 12 and rep['groups'][0]['verdict'] == 'evolving'
    assert json.load(open(out))['groups'][0]['files']


def test_dialog_and_selection(tmp_path, monkeypatch):
    pytest.importorskip('PyQt6')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from prism.data_tab import DataTab
    from prism.stability_dialog import StabilityDialog
    dt = DataTab()
    for d in frames(20, damage_from=12):
        d['active'] = True
        dt._datasets.append(d)
    dt._sort_and_emit()
    dlg = StabilityDialog(dt._datasets, None)
    assert dlg._table.rowCount() == 1 and dlg._table.item(0, 3).text() == 'evolving'
    got = []
    dlg._select_cb = got.append
    dlg._select_good()
    assert got and max(got[0]) < 14 and len(got[0]) >= 10


def test_isolated_bin_glitch_reported():
    ds = frames(30)
    ds[17]['I'] = ds[17]['I'].copy()
    ds[17]['I'][-6:] *= 0.05                          # the highest-q bin is bad in one frame
    g = st.check(ds, n_bins=40)['groups'][0]
    assert 17 in g['isolated'] and any('one-bin glitch' in m for m in g['messages'])
    assert g['verdict'] != 'evolving' or g['slope_z'].max() > 3 or g['p_lag1'] < 0.005
