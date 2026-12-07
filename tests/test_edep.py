import json
import os
import subprocess
import sys

import numpy as np
import pytest

import prism.api as px
from prism.core import edep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = np.geomspace(0.01, 0.5, 300)
BASE = 1e3 / (1 + (Q * 40) ** 2) + 1


def scan(nE=10, nf=10, amp=0.05, drift=0.0, seed=2, revisit=False, sig_scale=1.0):
    """Monotonic scan: nf frames per energy; energy effect (low q step) + optional drift."""
    rng = np.random.default_rng(seed)
    Es = list(np.linspace(11.8, 11.95, nE)) + ([11.8] if revisit else [])
    out, k = [], 0
    for E in Es:
        a = amp / (1 + np.exp(-(E - 11.9) / 0.015))
        for _ in range(nf):
            I = BASE * (1 + a * (Q < 0.08)) * (1 + drift * k / (len(Es) * nf) * (Q < 0.08))
            s = np.sqrt(I) * 0.3
            out.append(dict(q=Q, I=I + rng.normal(0, s * sig_scale), sigma=s, energy=float(E),
                            path=f'f_{k:04d}.dat'))
            k += 1
    return out


def test_noise_only_has_no_energy_dependence():
    r = edep.analyze(scan(amp=0.0))
    assert r['verdict'] == 'no significant energy dependence'


def test_energy_effect_without_drift():
    r = edep.analyze(scan())
    assert r['verdict'].startswith('energy dependence') and 'time evolution' not in r['verdict']
    assert r['p_between'] < 1e-6 and r['confounded'] and r['amp'][0] == pytest.approx(0.05, abs=0.01)
    assert r['bound'][0] < 0.5 * r['amp'][0]                       # drift bound is below the effect
    assert r['chi2_el_total_p'] > 1e-3
    assert r['repro_r'][0] > 0.9                                   # early and late halves agree


def test_drift_is_detected():
    r = edep.analyze(scan(drift=0.05))
    assert r['verdict'] == 'time evolution present' and r['slope_z'][0] > 5


def test_revisited_energy():
    r = edep.analyze(scan(revisit=True), margin=0.03)
    assert r['repeats'] and r['repeats'][0]['equivalent'] and not r['confounded']
    assert 'excluded' in r['verdict']
    r = edep.analyze(scan(revisit=True, drift=0.06))
    assert r['verdict'] == 'time evolution present' and not r['repeats'][0]['equivalent']
    assert any('DIFFERS' in m for m in r['messages'])


def test_scatter_rescale_and_summary():
    r = edep.analyze(scan(sig_scale=3.0))
    assert r['sigma_scale'] == pytest.approx(3.0, rel=0.2) and r['verdict'].startswith('energy')
    json.dumps(px.energy_time_summary(r), default=float)
    with pytest.raises(ValueError):
        edep.analyze(scan(nE=1))


def test_split_half_decompose_agrees():
    sp = px.split_half_decompose(scan(), ['Au L3'])
    c = sp['compare']
    assert list(c['names'])[0] == 'I_MM' and np.all(c['chi2_red'] < 2.5)
    assert abs(c['mean_ratio'][0] - 1) < 0.1 and sp['sigma_scale'] == pytest.approx(1.0, abs=0.2)


def test_cli_energy_time(tmp_path):
    files = []
    for k, d in enumerate(scan(nE=6, nf=6)):
        p = tmp_path / f'run_{k:03d}_{d["energy"]:.3f}keV.dat'
        np.savetxt(p, np.column_stack([d['q'], d['I'], d['sigma']]))
        files.append(str(p))
    r = subprocess.run([sys.executable, '-m', 'prism.cli', 'energy-time', *files, '--element', 'Au L3'],
                       capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out['verdict'].startswith('energy dependence') and out['split_half']['partials'][0] == 'I_MM'


def test_dialog(tmp_path):
    pytest.importorskip('PyQt6')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from prism.edep_dialog import EnergyTimeDialog
    d = EnergyTimeDialog(scan(revisit=True, drift=0.05), lambda: [])
    assert d._verdict.text().startswith('Verdict: time evolution')
    d2 = EnergyTimeDialog(scan(nE=1), None)
    assert d2._verdict.text() == 'Cannot run' and app is not None
