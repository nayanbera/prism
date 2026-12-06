"""Edge-scan Bluesky plan: energy grid + a full run on simulated devices."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'beamline'))
pytest.importorskip('bluesky')
pytest.importorskip('ophyd')
import edge_scan_plan as esp  # noqa: E402
from prism.core import kk  # noqa: E402

EDGES = [('Au', 'L3', 79, 11919.0), ('Ru', 'K', 44, 22117.0), ('Ag', 'K', 47, 25514.0)]


@pytest.mark.parametrize('el,edge,Z,E0', EDGES)
def test_grid_meets_prism_requirements(el, edge, Z, E0):
    E, e0, notes = esp.edge_energy_grid(el, edge)
    assert abs(e0 - E0) < 1.0 and not notes
    assert np.all(np.diff(E) > 0)
    assert E[0] <= e0 - 250 + 1e-6 and E[-1] >= e0 + 600 - 1e-6
    assert np.any(np.isclose(E, e0))
    near = (E >= e0 - 30) & (E <= e0 + 30)
    assert np.diff(E[near]).max() <= 1.0 + 1e-6               # fine steps at the edge
    assert np.diff(E).max() <= 5.0 + 1e-6
    assert 150 < len(E) < 400
    assert kk.coverage_warnings(E, e0) == []                  # PRISM is happy with this scan


def test_grid_options_and_limits():
    E, e0, notes = esp.edge_energy_grid('Ag', 'K', emax_eV=25514 + 300)
    assert E.max() <= 25814 and any('monochromator' in n for n in notes) and any('post-edge' in n for n in notes)
    E2, _, _ = esp.edge_energy_grid('Au', 'L3', edge_energy_eV_override=11925.0)
    assert np.isclose(E2[np.argmin(abs(E2 - 11925.0))], 11925.0)
    with pytest.raises(ValueError):
        esp.edge_energy_grid('Xx', 'K')
    with pytest.raises(ValueError):
        esp.edge_energy_grid('Au', 'L3', edge_step=0)


def _sim():
    from ophyd.sim import SynAxis, SynSignal
    from bluesky import RunEngine
    mono = SynAxis(name='mono', labels={'motors'}); mono.set(11.0).wait()   # keV
    i0 = SynSignal(func=lambda: 1.0e6, name='i0')
    it = SynSignal(func=lambda: 3.0e5, name='it')
    xrf = SynSignal(func=lambda: 123.0, name='xrf_roi')
    return RunEngine({}), mono, i0, it, xrf


def test_plan_runs_and_records(tmp_path):
    RE, mono, i0, it, xrf = _sim()
    docs = []
    RE.subscribe(lambda n, d: docs.append((n, d)))
    RE(esp.edge_scan('Au', 'L3', mono, [i0, it], [xrf], exposure_time=0.0))
    start = next(d for n, d in docs if n == 'start')
    events = [d for n, d in docs if n == 'event']
    E_eV = np.array(start['energy_list_eV'])
    assert start['element'] == 'Au' and start['plan_name'] == 'edge_scan'
    assert len(events) == len(E_eV)
    got = np.array([e['data']['mono'] for e in events]) * 1000.0     # keV -> eV
    assert np.allclose(got, E_eV, atol=1e-6)
    assert all({'i0', 'it', 'xrf_roi', 'mono'} <= set(e['data']) for e in events)
    assert abs(mono.position - 11.0) < 1e-9                          # returned to start


def test_plan_eV_unit_offset_and_dry_run(capsys):
    RE, mono, i0, it, xrf = _sim()
    mono.set(11000.0).wait()
    RE(esp.edge_scan('Au', 'L3', mono, [i0], energy_unit='eV', energy_offset_eV=2.0, exposure_time=0.0))
    assert abs(mono.position - 11000.0) < 1e-9
    docs = []
    RE.subscribe(lambda n, d: docs.append((n, d)))
    RE(esp.edge_scan('Ru', 'K', mono, [i0], energy_unit='eV', energy_offset_eV=2.0,
                     exposure_time=0.0, dry_run=True))
    assert not docs and 'dry run' in capsys.readouterr().out       # nothing executed


def test_plan_requires_detectors_and_enough_points():
    RE, mono, i0, it, xrf = _sim()
    with pytest.raises(Exception):
        RE(esp.edge_scan('Au', 'L3', mono, [], exposure_time=0.0))
    with pytest.raises(Exception):
        RE(esp.edge_scan('Au', 'L3', mono, [i0], emin_keV=11.917, emax_keV=11.9205, exposure_time=0.0))
