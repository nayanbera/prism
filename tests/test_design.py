import json
import os
import subprocess
import sys

import numpy as np
import pytest

import prism.api as px
from prism.core import kk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDGE = 11.919
Q = np.geomspace(0.01, 0.3, 80)
MM = 1e3 / (1 + (Q * 30) ** 2) + 5
RM = 0.02 * MM
RR = 0.001 * np.exp(-(Q * 40) ** 2) * MM


def frame(E, rng, noise=0.05, drift=0.0, k=0):
    fp, fpp = kk.tabulated(79, np.array([E * 1000.0]))
    I = MM + 2 * fp[0] * RM + (fp[0] ** 2 + fpp[0] ** 2) * RR
    I = I * (1 + drift * k)
    s = np.sqrt(np.maximum(I, 1e-3)) * noise
    return dict(q=Q, I=I + rng.normal(0, s), sigma=s, energy=float(E), path=f'f_{k:03d}_{E:.3f}keV.dat')


def frames(Es, n=3, seed=1, **kw):
    rng = np.random.default_rng(seed)
    return [frame(E, rng, k=i * n + j, **kw) for i, E in enumerate(Es) for j in range(n)]


def test_initial_energies_span_both_sides_of_the_edge():
    e = px.suggest_energy([], ['Au L3'], initial=4)['initial_keV']
    assert len(e) == 4 and min(e) < EDGE - 0.1 and max(e) > EDGE + 0.1
    assert len(set(np.round(e, 3))) == 4


def test_preedge_only_data_asks_for_above_edge():
    r = px.suggest_energy(frames([11.75, 11.85, 11.905]), ['Au L3'], e_min=11.7, e_max=12.4,
                          step_eV=10, targets=0.2)
    assert r['mode'] == 'partials' and r['best']['energy_keV'] > EDGE
    assert r['current']['rel_err_median'].min() > 0.3 and not r['current']['met']
    after = np.array(r['ranked'][0]['rel_err_median'])
    assert np.all(after < 0.5 * r['current']['rel_err_median'])      # one frame there helps a lot
    assert isinstance(r['frames_needed'], int) and r['frames_needed'] >= 1
    json.dumps(px.suggest_summary(r), default=float)


def test_few_energies_use_geometry_mode():
    r = px.suggest_energy(frames([11.75], n=4), ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10)
    assert r['mode'] == 'geometry' and r['best']['energy_keV'] != 11.75
    assert any('distinct energies' in m for m in r['messages'])
    r = px.suggest_energy([], ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10)
    assert r['mode'] == 'geometry' and any('no data' in m for m in r['messages'])


def test_targets_met_with_enough_data():
    Es = [11.70, 11.80, 11.90, 11.935, 11.95, 12.0, 12.2, 12.5]
    r = px.suggest_energy(frames(Es, n=6, noise=0.01), ['Au L3'], e_min=11.7, e_max=12.6,
                          step_eV=20, targets=0.5)
    assert r['current']['met'] and r['frames_needed'] is None
    assert any('targets are already met' in m for m in r['messages'])


def test_damaged_frames_are_left_out_with_advice():
    rng = np.random.default_rng(4)
    fr = frames([11.75, 11.85, 11.905])
    damaged = [frame(11.935, rng, drift=0.03, k=k) for k in range(20)]       # ever-changing frames
    r = px.suggest_energy(fr + damaged, ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10)
    assert r['dropped'] and any('fresh sample spot' in m for m in r['advice'])
    r2 = px.suggest_energy(fr + damaged, ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10)
    assert r2['n_frames'] < len(fr) + len(damaged)


def test_exclusion_window_and_dose_boost():
    r = px.suggest_energy(frames([11.75, 11.85, 11.905]), ['Au L3'], e_min=11.7, e_max=12.4,
                          step_eV=5, exclude_eV=30)
    assert np.all(np.abs(r['candidates'] - EDGE) * 1000 > 30)
    a = px.suggest_energy(frames([11.75, 11.85, 11.905]), ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10)
    b = px.suggest_energy(frames([11.75, 11.85, 11.905]), ['Au L3'], e_min=11.7, e_max=12.4, step_eV=10,
                          dose_boost=5.0)
    assert b['score'].max() < a['score'].max()                          # above-edge frames cost more


def test_cli_suggest_energy(tmp_path):
    files = []
    for d in frames([11.75, 11.85, 11.905]):
        p = tmp_path / os.path.basename(d['path'])
        np.savetxt(p, np.column_stack([d['q'], d['I'], d['sigma']]))
        files.append(str(p))
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, '-m', 'prism.cli', 'suggest-energy', *files, '--element', 'Au L3',
                        '--emin', '11.7', '--emax', '12.4', '--target', '0.2'],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out['best_energy_keV'] > EDGE and out['mode'] == 'partials' and out['targets_met'] is False
    r = subprocess.run([sys.executable, '-m', 'prism.cli', 'suggest-energy', '--element', 'Ru K', '--initial', '3'],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    assert len(json.loads(r.stdout)['initial_keV']) == 3


def test_dialog():
    pytest.importorskip('PyQt6')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from prism.design_dialog import DesignDialog
    d = DesignDialog(frames([11.75, 11.85, 11.905]), [{'Z': 79, 'shell': 'L3'}])
    assert d._head.text().startswith('Next energy') and app is not None
    d2 = DesignDialog([], [{'Z': 79, 'shell': 'L3'}])
    assert d2._head.text().startswith('Next energy')
