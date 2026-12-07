import numpy as np
import pytest

from prism.core import edep
from prism.core import jointfit as jf

Q = np.geomspace(0.01, 0.5, 300)
BASE = 1e3 / (1 + (Q * 40) ** 2) + 1


def design(kind, nE=10, nf=6, drift=0.04, amp=0.05, seed=3):
    rng = np.random.default_rng(seed)
    Es = np.linspace(11.8, 11.95, nE)
    if kind == 'monotonic':
        seq = [e for e in Es for _ in range(nf)]
    elif kind == 'palindrome':
        seq = [e for e in Es for _ in range(nf // 2)] + [e for e in Es[::-1] for _ in range(nf // 2)]
    else:                                                  # alternating passes, one frame per visit
        seq = [e for p in range(nf) for e in (Es if p % 2 == 0 else Es[::-1])]
    N = len(seq)
    out = []
    for k, E in enumerate(seq):
        a = amp / (1 + np.exp(-(E - 11.9) / 0.015))
        F = BASE * (1 + a * (Q < 0.08))
        s = np.sqrt(F) * 0.3
        out.append(dict(q=Q, I=F * (1 + drift * (k / (N - 1) - 0.5) * (Q < 0.08)) + rng.normal(0, s),
                        sigma=s, energy=float(E), path=f'f_{k:04d}.dat'))
    return out


def test_recovers_known_drift_in_decoupled_designs():
    for kind in ('palindrome', 'passes'):
        r = edep.analyze(design(kind))['joint']
        assert r['identifiability'] > 0.9
        assert r['d'][0] == pytest.approx(0.04, abs=4 * r['err'][0]) and r['err'][0] < 0.01
        assert r['p'] < 1e-6
        r0 = edep.analyze(design(kind, drift=0.0))['joint']
        assert r0['p'] > 1e-3 and np.all(np.abs(r0['z']) < 4)


def test_monotonic_design_is_not_identifiable():
    r = edep.analyze(design('monotonic'))['joint']
    assert r['identifiability'] < 0.05
    assert r['err'][0] > 0.005 and 'identifiability' in ' '.join(r['messages'])
    # the energy step itself is not mistaken for a drift
    r0 = edep.analyze(design('monotonic', drift=0.0))
    assert 'time evolution' not in r0['verdict']


def test_verdicts_follow_design():
    v = edep.analyze(design('palindrome', drift=0.04))
    assert v['verdict'] == 'time evolution present'
    v = edep.analyze(design('passes', drift=0.0))
    assert v['verdict'].startswith('energy dependence') and 'time evolution' not in v['verdict']
    assert v['artefact_fraction'] is not None and v['artefact_fraction'] < 0.1
    assert 'negligible' in v['verdict']


def test_drift_free_energy_curves():
    res = edep.analyze(design('passes', drift=0.04, amp=0.05))
    j = res['joint']
    ref = 0
    prof = j['F'][:, :j['F'].shape[1] // 3] / j['F'][ref, :j['F'].shape[1] // 3]
    assert prof[-1].mean() == pytest.approx(1.05, abs=0.01)       # true energy step, drift removed


def test_needs_replicates():
    ds = design('monotonic', nE=6, nf=1)
    r = edep.analyze(ds)
    assert r['joint'] is None and any('joint fit unavailable' in m for m in r['messages'])
