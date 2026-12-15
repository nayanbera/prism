"""XRF MCA reader, energy provenance (HDF5 -> scan record -> manual) and ROI integration."""
import json
import os

import numpy as np
import pytest

h5py = pytest.importorskip('h5py')
from prism.core import xrf_mca as X  # noqa: E402

REAL = ('/Users/mrinalkb/Mounts/c51-data/ASWAXS/ames_pan_sun/ESAF-304851_2026-12-11/'
        'Mo132_WAXS/sample4_xrf_scan2/dante')


def _write(path, spec, icr=200.0, ocr=100.0, live=2.0, extra=None):
    with h5py.File(path, 'w') as f:
        f['entry/data/data'] = np.asarray(spec, dtype=np.uint16)[None, :]
        g = f.create_group('entry/instrument/NDAttributes')
        for k, v in dict(ICR_0=icr, OCR_0=ocr, LiveTime_0=live, **(extra or {})).items():
            g[k] = np.array([v])


def _scan(tmp, n=4, h5_energy=False):
    d = tmp / 'exp' / 'samp' / 'dante'
    d.mkdir(parents=True)
    for i in range(1, n + 1):
        spec = np.zeros(64)
        spec[10:14] = 10 * i          # ROI peak
        spec[30:34] = 1               # elsewhere
        _write(d / f'samp_S_0007_{i:04d}.h5', spec,
               extra={'Mono_Energy': 9.0 + 0.01 * i} if h5_energy else None)
    return d


def _record(tmp, n=4, nfiles_offset=0):
    runs = tmp / 'exp' / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    lines = [['start', {'uid': 'u1', 'scan_id': 7, 'sample_name': 'samp'}],
             ['descriptor', {'uid': 'dp', 'name': 'primary'}],
             ['descriptor', {'uid': 'db', 'name': 'baseline'}],
             ['event_page', {'descriptor': 'db', 'seq_num': [1], 'data': {'xtal_ene': [1.0]}}]]
    for i in range(1, n + 1):
        lines.append(['event_page', {'descriptor': 'dp', 'seq_num': [i], 'data': {
            'xtal_ene': [9.0 + 0.01 * i + 0.0003], 'dante_filenumber': [i + nfiles_offset],
            'i0': [1000.0 * i], 'dante_filename': ['x']}}])
    (runs / 'u1.jsonl').write_text('\n'.join(json.dumps(x) for x in lines))
    return runs / 'u1.jsonl'


def test_energy_from_scan_record_fallback(tmp_path):
    d = _scan(tmp_path)
    rec_path = _record(tmp_path)
    assert X.find_scan_record(d) == str(rec_path)
    pts = [X.read_point(p) for p in X.list_files(d)]
    rec = X.read_scan_record(rec_path)
    E, src = X.resolve_values(pts, h5_keys=['Mono_Energy'], record=rec, record_key='xtal_ene')
    assert np.allclose(E, [9.0103, 9.0203, 9.0303, 9.0403])
    assert set(src) == {'scan record: xtal_ene'}
    line, warn = X.summarize_sources(src)
    assert 'scan record: xtal_ene (4/4)' in line and warn == []


def test_hdf5_wins_and_disagreement_is_counted(tmp_path):
    d = _scan(tmp_path, h5_energy=True)
    rec = X.read_scan_record(_record(tmp_path))
    pts = [X.read_point(p) for p in X.list_files(d)]
    E, src = X.resolve_values(pts, h5_keys=['Mono_Energy'], record=rec, record_key='xtal_ene')
    assert set(src) == {'HDF5: Mono_Energy'} and np.allclose(E, [9.01, 9.02, 9.03, 9.04])
    assert X.disagreement(pts, ['Mono_Energy'], rec, 'xtal_ene', 'keV', tol_keV=0.0001) == 4
    assert X.disagreement(pts, ['Mono_Energy'], rec, 'xtal_ene', 'keV', tol_keV=0.001) == 0


def test_user_field_names_units_and_partial_record(tmp_path):
    d = _scan(tmp_path)
    for p in X.list_files(d):                      # a different experiment's field name, in eV
        with h5py.File(p, 'a') as f:
            f['entry/instrument/NDAttributes/MyEnergy'] = np.array([9000.0 + file_number(p)])
    pts = [X.read_point(p) for p in X.list_files(d)]
    E, src = X.resolve_values(pts, h5_keys=['Nope', 'MyEnergy'], record=None, record_key='',
                              unit='auto')
    assert np.allclose(E, [9.001, 9.002, 9.003, 9.004]) and set(src) == {'HDF5: MyEnergy'}
    # record only covers files 1..2 -> the rest is missing, and reported
    rec = X.read_scan_record(_record(tmp_path, n=2))
    E, src = X.resolve_values(pts, h5_keys=[], record=rec, record_key='xtal_ene')
    assert src.count('missing') == 2 and np.isnan(E[2:]).all()
    _, warn = X.summarize_sources(src)
    assert any('2 of 4' in w for w in warn)
    # manual fallback fills the gaps and is labelled
    E, src = X.resolve_values(pts, h5_keys=[], record=rec, record_key='xtal_ene',
                              manual=np.array([1, 2, 3.5, 4.5]))
    assert src[2:] == ['manual', 'manual'] and E[3] == 4.5


def file_number(p):
    return X.file_number(p)


def test_roi_deadtime_livetime_monitor_and_background(tmp_path):
    d = _scan(tmp_path)
    pts = [X.read_point(p) for p in X.list_files(d)]
    roi = {'peak': (10, 13)}
    raw = X.roi_series(pts, roi, deadtime=False, per_live_time=False)['peak'][0]
    assert np.allclose(raw, [40, 80, 120, 160])
    dt = X.roi_series(pts, roi, per_live_time=False)['peak'][0]          # ICR/OCR = 2
    assert np.allclose(dt, 2 * raw)
    full = X.roi_series(pts, roi)['peak'][0]                              # / live 2 s
    assert np.allclose(full, raw)
    mon = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    n = X.roi_series(pts, roi, monitor=mon)['peak'][0]
    assert np.allclose(n, raw / mon)
    # flat background of 0 around the peak -> unchanged; background level 3/ch -> removed
    pts2 = [X.MCAPoint('x', 1, np.r_[np.full(10, 3.0), np.full(4, 13.0), np.full(10, 3.0)], pts[0].meta)]
    y, s = X.roi_series(pts2, roi, deadtime=False, per_live_time=False, bg_width=5)['peak']
    assert np.isclose(y[0], 40.0) and s[0] > np.sqrt(52)


def test_record_keyed_by_event_not_by_stale_filenumber(tmp_path):
    p = _record(tmp_path)
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    lines[-2][1]['data']['dante_filenumber'] = [lines[-1][1]['data']['dante_filenumber'][0]]  # event 3 says 4
    p.write_text('\n'.join(json.dumps(x) for x in lines))
    rec = X.read_scan_record(p)
    assert sorted(rec) == [1, 2, 3, 4] and X.filenumber_mismatches(rec) == [3]
    assert np.isclose(rec[3]['xtal_ene'], 9.0303)


def test_manual_missing_monitor_gives_nan(tmp_path):
    d = _scan(tmp_path)
    pts = [X.read_point(p) for p in X.list_files(d)]
    y = X.roi_series(pts, {'a': (10, 13)}, monitor=np.array([1, 0, np.nan, 2.0]))['a'][0]
    assert np.isfinite(y[0]) and np.isnan(y[1]) and np.isnan(y[2])


@pytest.mark.skipif(not os.path.isdir(REAL), reason='beamline mount not available')
def test_real_scan_record_matches_files():
    rec_path = X.find_scan_record(REAL)
    assert rec_path and rec_path.endswith('9e285a73-e2e1-405d-b5b2-20d0c3a3fa28.jsonl')
    rec = X.read_scan_record(rec_path)
    files = X.list_files(REAL)
    assert len(rec) == len(files) == 221
    assert X.filenumber_mismatches(rec) == [127]       # stale dante_filenumber in the record
    pts = [X.read_point(p) for p in files[:3]]
    E, src = X.resolve_values(pts, h5_keys=['Mono_Energy'], record=rec, record_key='xtal_ene')
    assert np.isclose(E[0], 8.744092) and set(src) == {'scan record: xtal_ene'}


def test_derivative_uneven_grid_and_cleanup():
    from prism.core import xrf_mca as X
    E = np.unique(np.concatenate([np.linspace(8.0, 8.9, 40), np.linspace(8.9, 9.1, 80)]))   # fine near edge
    y = np.sin(3 * E)
    E1, d1 = X.derivative(E, y, 1)
    E2, d2 = X.derivative(E, y, 2)
    assert np.allclose(d1[2:-2], 3 * np.cos(3 * E1[2:-2]), atol=0.02)
    assert np.allclose(d2[3:-3], -9 * np.sin(3 * E2[3:-3]), atol=0.2)
    # unsorted input with NaNs and a duplicated energy
    Ex = np.array([3.0, 1.0, np.nan, 2.0, 2.0, 4.0, 5.0])
    yx = np.array([9.0, 1.0, 5.0, 4.0, 4.0, 16.0, 25.0])
    Eo, do = X.derivative(Ex, yx, 1)
    assert list(Eo) == [1.0, 2.0, 3.0, 4.0, 5.0] and np.allclose(do[1:-1], [4.0, 6.0, 8.0])
    # smoothing reduces noise in the second derivative
    rng = np.random.default_rng(1)
    En = np.linspace(0, 10, 300)
    yn = En ** 2 / 2 + rng.normal(0, 0.01, En.size)
    raw = X.derivative(En, yn, 2)[1]
    sm = X.derivative(En, yn, 2, smooth=21)[1]
    assert np.std(sm - 1.0) < 0.1 * np.std(raw - 1.0)
    assert X.derivative([1.0, 2.0], [1.0, 2.0], 2)[0].size == 0                 # too few points
