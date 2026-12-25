import os
import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import xraydb
from PyQt6.QtWidgets import QApplication
from prism.core import fluor as F
from prism.data_tab import DataTab


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


EDGE = xraydb.xray_edge('Tb', 'L3').energy / 1000.0


def _plateau(E, dE_eV, noise=0.0, seed=0):
    f2 = xraydb.f2_chantler(65, (E - dE_eV / 1000.0) * 1000.0)
    rng = np.random.default_rng(seed)
    return 5.0 + 20 * (E - EDGE) + 0.8 * f2 + noise * rng.normal(size=len(E))


@pytest.mark.parametrize('dE', [-12.0, 0.0, 9.5, 25.0])
def test_recovers_offset(dE):
    E = np.concatenate([np.linspace(EDGE - 0.1, EDGE - 0.03, 5), np.linspace(EDGE - 0.03, EDGE + 0.06, 18),
                        np.linspace(EDGE + 0.06, EDGE + 0.15, 4)])
    r = F.estimate_edge_offset(E, _plateau(E, dE, 0.02), 65, EDGE)
    assert abs(r['dE_eV'] - dE) <= max(2 * r['err_eV'], 1.0)
    assert not [w for w in r['warnings'] if 'few' in w or 'only' in w]


def test_warns_with_sparse_edge():
    E = np.array([EDGE - 0.2, EDGE - 0.15, EDGE - 0.1, EDGE + 0.1, EDGE + 0.15, EDGE + 0.2])
    r = F.estimate_edge_offset(E, _plateau(E, 5.0, 0.02), 65, EDGE)
    assert any('only' in w for w in r['warnings'])


def test_offset_spin_shifts_fprime(qapp):
    t = DataTab()
    E = np.linspace(EDGE - 0.05, EDGE + 0.05, 6)
    q = np.linspace(0.01, 0.2, 20)
    t.add_datasets([dict(q=q, I=q * 0 + 1, sigma=q * 0 + .1, energy=float(e), path=f'/x/{k}.dat',
                         active=True) for k, e in enumerate(E)])
    t.set_element(0, 65, 'L3')
    fp0 = t._elem_fp[0].copy()
    t._elem_dE[0].setValue(10.0)                  # recomputes automatically
    ref = np.array([xraydb.f1_chantler(65, (e - 0.010) * 1000.0) for e in E])
    assert not np.allclose(fp0, t._elem_fp[0])
    assert np.allclose(t._elem_fp[0], ref, atol=0.05)
    assert t.active_elements[0]['dE_eV'] == 10.0


def test_button_fills_editable_offset(qapp, monkeypatch):
    import prism.data_tab as D
    shown = []
    monkeypatch.setattr(D.EdgeOffsetDialog, 'exec', lambda self: shown.append(self))
    t = DataTab()
    E = np.linspace(EDGE - 0.08, EDGE + 0.1, 24)
    q = np.linspace(0.01, 0.2, 40)
    P = _plateau(E, 7.0, 0.02)
    t.add_datasets([dict(q=q, I=q * 0 + p, sigma=q * 0 + .1, energy=float(e), path=f'/x/{k}.dat',
                         active=True) for k, (e, p) in enumerate(zip(E, P))])
    t.set_element(0, 65, 'L3')
    t._fl_qmin.setValue(0.1); t._fl_qmax.setValue(0.19)
    t._btn_fl_edge.click()
    assert shown and abs(t._elem_dE[0].value() - 7.0) < 2.0
    t._elem_dE[0].setValue(3.0)                      # user override sticks
    assert t._elem_dE[0].value() == 3.0


def test_edge_groups_and_resonance_use_offset(qapp):
    from prism.core.decompose import compute_edge_groups_by_energy
    meta0 = [dict(Z=65, shell='L3'), dict(Z=64, shell='L3')]       # Tb L3 7.514, Gd L3 7.243
    E = np.array([7.39])
    g0 = compute_edge_groups_by_energy(meta0, E)
    meta1 = [dict(Z=65, shell='L3', dE_eV=100.0), dict(Z=64, shell='L3')]
    g1 = compute_edge_groups_by_energy(meta1, E)
    assert g0[0] == 0 and g1[0] == 1                                # moving Tb's edge up by 100 eV flips it
    from prism.core import resonance_check as rc
    assert np.allclose(rc.f_prime(65, EDGE + 0.010, 10.0), rc.f_prime(65, EDGE))
    s0 = rc.suggest_energies(65, EDGE)
    s1 = rc.suggest_energies(65, EDGE + 0.010, dE_eV=10.0)
    assert np.allclose(s1 - 0.010, s0, atol=0.0006)
