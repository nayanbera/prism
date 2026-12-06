"""Fluorescence background from XRF / absorption shapes."""
import numpy as np
import pytest

from prism.core import fluor


def _synthetic(kappa=40.0, c=5.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    E = np.linspace(11.80, 12.10, 16)                       # keV, edge at 11.919
    s = np.where(E < 11.919, 0.02, 1.0 - 0.3 * (E - 11.919) / 0.18)   # xrf-like shape with a jump
    be = kappa * s + c + noise * rng.standard_normal(E.size)
    return E, s, be


def test_recovers_kappa_and_shift():
    E, s, be = _synthetic()
    ref = fluor.choose_reference(E, s, [11.919])
    assert ref == 0                                       # lowest energy, below the edge
    f = fluor.fit_shape(be, s, ref)
    assert np.isclose(f['kappa'], 40.0) and np.isclose(f['c'], 5.0) and f['warnings'] == []
    # removing the shift leaves a flat plateau
    assert np.allclose(be - f['shift'], (be - f['shift'])[0])


def test_noise_and_reference_without_below_edge_data():
    E, s, be = _synthetic(noise=0.5, seed=3)
    f = fluor.fit_shape(be, s, 0)
    assert abs(f['kappa'] - 40) < 3
    ref = fluor.choose_reference(E[E > 11.95], s[E > 11.95], [11.919])   # none below the edge
    assert ref == int(np.argmin(s[E > 11.95]))


def test_warnings_and_errors():
    E, s, be = _synthetic()
    assert any('kappa' in w for w in fluor.fit_shape(-be, s, 0)['warnings'])
    rng = np.random.default_rng(1)
    bad = fluor.fit_shape(rng.normal(0, 1, E.size) + 0.01 * s, s, 0)
    assert bad['warnings']                                 # noise only: some warning fires
    with pytest.raises(ValueError):
        fluor.fit_shape(be, np.ones_like(s), 0)             # shape does not vary
    with pytest.raises(ValueError):
        fluor.fit_shape(be[:2], s[:2], 0)                   # too few points
    nanbe = be.copy(); nanbe[3] = np.nan
    f = fluor.fit_shape(nanbe, s, 0)
    assert np.isfinite(f['shift'][3])                       # shift defined where the shape is known


def test_shape_from_xrf_interpolation_and_range():
    Ef = np.array([12.0, 11.8, 11.9, 12.1])                 # unsorted file
    y = np.array([4.0, 1.0, 2.0, 5.0]); i0 = np.array([2.0, 1.0, 1.0, 1.0])
    s = fluor.shape_from_xrf([11.85, 12.05, 11.7, 12.2], Ef, y, i0)
    assert np.allclose(s[:2], [1.5, 3.5]) and np.isnan(s[2:]).all()
    with pytest.raises(ValueError):
        fluor.shape_from_xrf([12.0], [12.0, 12.1], [1, 2])


def test_plateau_levels():
    q = [np.linspace(0.05, 0.2, 4), np.linspace(0.3, 0.4, 3)]
    I = [np.array([1., 2., 3., 4.]), np.array([5., 5., 5.])]
    out = fluor.plateau_levels(q, I, 0.1, 0.2)
    assert np.isclose(out[0], 3.0) and np.isnan(out[1])
