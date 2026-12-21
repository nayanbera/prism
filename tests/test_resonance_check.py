"""Resonance-detectability analysis: reading a folder, detection of an injected signal, no false alarm."""
import numpy as np
import pytest

from prism.core import resonance_check as rc

Z, EDGE = 65, 7.514
ENERGIES = [7.214, 7.422, 7.485, 7.505, 7.5135, 7.5135, 7.506, 7.490, 7.446, 7.314]


def _write(root, name, amp, noise=0.003, drift=0.0, seed=0):
    """amp = relative intensity change per unit f' (I ~ 1 + amp*(f'-f'ref))."""
    rng = np.random.default_rng(seed)
    d = root / 'ASWAXS format' / name
    d.mkdir(parents=True, exist_ok=True)
    q = np.geomspace(0.003, 0.5, 300)
    base = 1.0 / (1 + (q * 400) ** 4) + 0.02
    fp = rc.f_prime(Z, ENERGIES)
    for k, (E, f) in enumerate(zip(ENERGIES, fp)):
        scale = 1.0 + 0.3 * (E - 7.2) + drift * rng.standard_normal()     # per-energy scale (monitor etc.)
        shape = 1.0 + amp * (f - fp.max()) * np.exp(-((q - 0.065) / 0.02) ** 2)   # resonant bump at q~0.065
        I = base * scale * shape * (1 + noise * rng.standard_normal(q.size))
        s = noise * I
        with open(d / f'energy_{k + 1:03d}_{name}_final.dat', 'w') as fh:
            fh.write(f'#Energy={E:.9f}\n#CF={1000 * scale:.4f}\n#Thickness=0.15\n#columns=q I err\n')
            for row in zip(q, I, s):
                fh.write('%.8e %.8e %.8e\n' % row)


def _run(root, name='S', band=(0.01, 0.07)):
    fd = rc.load_folder(root)
    S = fd.samples[name]
    qb, Ib, sb = rc.binned_curves(S, 0.004, 0.5, 40)
    m = (qb >= 0.008) & (qb <= 0.1)
    qb, Ib, sb = qb[m], Ib[:, m], sb[:, m]
    In, sn, sc = rc.match_scales(qb, Ib, sb, (0.01, 0.04))
    fp = rc.f_prime(Z, S.E)
    fl, npairs = rc.reproducibility_floor(S.E, In, sn, qb=qb)
    res = rc.resonance_test(qb, In, sn, fp, floor=fl or 0.0, band=band, n_perm=1500)
    return fd, S, res, fl, npairs, sc


def test_reads_folder_and_finds_root_from_child(tmp_path):
    _write(tmp_path, 'S', 0.0)
    fd = rc.load_folder(tmp_path / 'ASWAXS format' / 'S')           # a child folder still resolves
    assert list(fd.samples) == ['S'] and len(fd.samples['S'].E) == 10
    assert fd.samples['S'].CF[0] > 0
    with pytest.raises(ValueError):
        rc.load_folder(tmp_path / 'nowhere_useful')


def test_injected_signal_is_detected(tmp_path):
    _write(tmp_path, 'S', amp=0.004)                 # 0.4 %/e  -> ~4 % over the scan
    _, S, res, fl, npairs, _ = _run(tmp_path, band=(0.055, 0.075))
    assert res.p_value < 0.01
    assert res.effect == pytest.approx(0.004 * res.delta_fp, rel=0.35)      # band chosen below
    assert abs(res.effect) > 2 * res.sd_effect
    assert npairs == 2                                 # 7.5135 twice and 7.505/7.506 within 2 eV


def test_no_signal_is_not_a_false_alarm(tmp_path):
    p = []
    for seed in range(6):
        d = tmp_path / str(seed)
        _write(d, 'S', amp=0.0, drift=0.002, seed=seed)
        p.append(_run(d)[2].p_value)
    assert np.mean(np.array(p) < 0.01) <= 1 / 6        # at most one chance hit among six
    assert np.median(p) > 0.1


def test_scale_errors_do_not_fake_a_signal(tmp_path):
    _write(tmp_path, 'S', amp=0.0, drift=0.1, seed=3)  # 10 % random per-energy scale errors
    _, _, res, *_ = _run(tmp_path)
    assert res.p_value > 0.01 and abs(res.effect) < 3 * res.sd_effect + 0.01


def test_suggested_energies_cover_f_prime_range():
    E = rc.suggest_energies(Z, EDGE, n=8)
    fp = rc.f_prime(Z, E)
    assert len(E) >= 6 and E.min() < EDGE - 0.2 and E.max() > EDGE
    assert fp.min() < rc.f_prime(Z, [7.2])[0] - 5       # reaches the white line


def test_prediction_silica_vs_polystyrene():
    si = rc.SampleModel()
    ps = rc.SampleModel(core_density=1.05, core_e_per_g=56 / 104.15)
    s_si, _ = rc.predicted_slope(si, Z)
    s_ps, _ = rc.predicted_slope(ps, Z)
    assert 0 < s_si < 1e-3
    assert s_ps > 10 * s_si                            # nearly index-matched core -> much larger effect
    assert si.n_res_per_particle() == pytest.approx(6300, rel=0.2)


def test_diagnose_flags_missing_repeat_and_small_signal(tmp_path):
    _write(tmp_path, 'S', amp=0.0)
    fd, S, res, fl, npairs, sc = _run(tmp_path)
    verdict, F = rc.diagnose(S, res, Z, EDGE, None, 0, sc, rc.SampleModel(), fd.analysis, (0.01, 0.07))
    titles = ' | '.join(f.title for f in F)
    assert 'NOT detected' in titles and 'No repeated energy' in titles and 'Expected signal' in titles
    assert verdict.startswith('No detectable')


def test_resonance_tab_end_to_end(tmp_path, monkeypatch):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    from prism.resonance_tab import ResonanceTab
    _write(tmp_path, 'S', amp=0.004)
    t = ResonanceTab()
    assert t.load(str(tmp_path))
    warned = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: warned.append(a[1]))
    t._btn_run.click()                                   # no element chosen yet
    assert warned and not hasattr(t, 'last')
    t._cmb_elem.setCurrentIndex(next(i for i in range(t._cmb_elem.count()) if t._cmb_elem.itemText(i).startswith('Tb (')))
    assert t._cmb_edge.currentText().startswith('L3')
    t._e_lo.setValue(0.055); t._e_hi.setValue(0.075)
    t._btn_run.click()
    assert t.last['res'].p_value < 0.01
    assert 'detected' in t._report.toPlainText().lower()
    assert all(pw.listDataItems() or pw.items for pw in t._plots.values())
    # main window carries the tab
    from prism.main_window import MainWindow
    w = MainWindow()
    assert any('Resonance check' in w._tabs.tabText(i) for i in range(w._tabs.count()))


def test_cross_sample_flags_instrumental_change(tmp_path):
    # the same low-q, f'-correlated change in samples with different "loading" -> instrumental
    for k, name in enumerate(('A', 'B', 'C')):
        d = tmp_path / 'ASWAXS format' / name
        d.mkdir(parents=True)
        rng = np.random.default_rng(k)
        q = np.geomspace(0.003, 0.5, 300)
        fp = rc.f_prime(Z, ENERGIES)
        for i, (E, f) in enumerate(zip(ENERGIES, fp)):
            I = (1 / (1 + (q * 400) ** 4) + 0.02) * (1 + 0.003 * (f - fp.max()) * (q < 0.0092)) \
                * (1 + 0.002 * rng.standard_normal(q.size)) * (1 + 0.1 * (E - 7.2))
            with open(d / f'energy_{i + 1:03d}_{name}_final.dat', 'w') as fh:
                fh.write(f'#Energy={E:.9f}\n')
                for r in zip(q, I, 0.002 * I):
                    fh.write('%.8e %.8e %.8e\n' % r)
    fd = rc.load_folder(tmp_path)
    f = rc.cross_sample_check(fd, Z, (0.008, 0.1), (0.01, 0.04), 'A', n_perm=200)
    assert f is not None and 'instrumental' in f.title


def test_binning_does_not_fake_energy_dependence_from_shifted_q_grids():
    """A steep curve sampled on a q grid that shifts with energy must bin to the same values."""
    rng = np.random.default_rng(0)
    S = rc.SampleSet('S', '', np.linspace(7.2, 7.5, 6), np.full(6, np.nan), np.full(6, np.nan))
    for k in range(6):
        q = np.arange(0.002, 0.3, 0.000125) + 0.00006 * k          # grid offset changes per energy
        I = 1e-6 * q ** -4 * (1 + 0.001 * rng.standard_normal(q.size))
        S.q.append(q); S.I.append(I); S.sigma.append(0.001 * I)
    qb, Ib, sb = rc.binned_curves(S, 0.0079, 0.1, 40)
    rel = Ib / Ib.mean(0) - 1
    assert np.abs(rel).max() < 0.01


def test_corrected_curves_go_to_data_tab_flat_in_energy(tmp_path):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from prism.main_window import MainWindow
    _write(tmp_path, 'S', amp=0.0, drift=0.0)              # per-energy scale 1+0.3*(E-7.2) built in
    w = MainWindow()
    t = w._res_tab
    assert t.load(str(tmp_path))
    dt = w._data_tab
    # without correction the level changes ~9 % over the scan
    t._cmb_mode.setCurrentIndex(t._cmb_mode.findData('none'))
    t._btn_send.click()
    raw = [dt._band_mean(d, 0.01, 0.04) for d in dt._datasets]
    assert max(raw) / min(raw) > 1.05
    dt._clear()
    t._cmb_mode.setCurrentIndex(t._cmb_mode.findData('match'))
    t._btn_send.click()
    lv = np.array([dt._band_mean(d, 0.01, 0.04) for d in dt._datasets])
    assert len(lv) == 10 and np.ptp(lv) / lv.mean() < 0.01          # flat after matching
    assert all(d['group'] == dt._datasets[0]['group'] for d in dt._datasets)
    assert w._tabs.currentWidget() is dt
    # CF is stored so the Data tab can edit it consistently
    d0 = dt._datasets[0]
    assert d0['CF'] > 0 and d0['Thickness'] == 0.15
    t2 = np.interp(0.02, d0['q'], d0['I'])
    from prism.core.io import set_calibration
    assert set_calibration(d0, cf=d0['CF'] * 2)
    assert np.interp(0.02, d0['q'], d0['I']) == pytest.approx(2 * t2)
