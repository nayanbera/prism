"""Resonance check tab — import a reduced-data folder and decide whether a resonant signal is
detectable; if not, say why and what to recollect (see core/resonance_check.py for the method)."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from .core import resonance_check as rc
from .data_tab import _energy_color

_LEVEL_COLOR = {'bad': '#d9534f', 'warn': '#e0a030', 'ok': '#4caf50', 'info': '#6aa0d8'}
_LEVEL_TAG = {'bad': 'PROBLEM', 'warn': 'CAUTION', 'ok': 'OK', 'info': 'NOTE'}


def _spin(lo, hi, val, dec=4, step=0.005):
    s = QDoubleSpinBox()
    s.setDecimals(dec)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(val)
    return s


class ResonanceTab(QWidget):
    send_data = pyqtSignal(list, str)        # corrected datasets, description

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fd: rc.FolderData | None = None
        self._last_html = ''
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)

        r1 = QHBoxLayout()
        self._btn_import = QPushButton('Import folder…')
        self._btn_import.setToolTip('Choose a reduced-data folder: it must contain "ASWAXS format" with\n'
                                    'energy_NNN_*_final.dat files per sample.  The analysis HDF5 and the\n'
                                    'detector group_summary.csv files next to it are used when present.')
        self._lbl_folder = QLabel('No folder imported')
        self._cmb_sample = QComboBox()
        self._cmb_sample.setMinimumWidth(220)
        self._cmb_elem = QComboBox()
        self._cmb_elem.addItem('(select element)')
        try:
            import xraydb
            for Z in range(10, 93):
                self._cmb_elem.addItem(f'{xraydb.atomic_symbol(Z)} ({Z})')
        except ImportError:
            pass
        self._cmb_edge = QComboBox()
        self._cmb_edge.setMinimumWidth(150)
        self._cmb_elem.currentIndexChanged.connect(self._fill_edges)
        self._spin_dE = QDoubleSpinBox()
        self._spin_dE.setRange(-500.0, 500.0); self._spin_dE.setDecimals(2)
        self._spin_dE.setSingleStep(0.5); self._spin_dE.setSuffix(' eV'); self._spin_dE.setFixedWidth(95)
        self._spin_dE.setToolTip('Edge offset = measured − tabulated edge.  f′ is taken at E − offset, and\n'
                                 'the edge lines / suggested energies move with it.  Filled from the Data\n'
                                 'tab when you choose the element; edit freely.')
        self._btn_dE = QPushButton('From Data tab')
        self._btn_dE.setToolTip('Copy the offset of this element from the Data tab.')
        self._btn_dE.clicked.connect(self._offset_from_data_tab)
        self.offset_provider = None          # callable(Z) -> eV or None, set by the main window
        for w in (self._btn_import, self._lbl_folder, QLabel('Sample:'), self._cmb_sample,
                  QLabel('Resonant element:'), self._cmb_elem, self._cmb_edge,
                  QLabel('Offset:'), self._spin_dE, self._btn_dE):
            r1.addWidget(w)
        r1.addStretch()
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self._q_lo, self._q_hi = _spin(1e-4, 10, 0.008), _spin(1e-4, 10, 0.1)
        self._n_lo, self._n_hi = _spin(1e-4, 10, 0.01), _spin(1e-4, 10, 0.04)
        self._e_lo, self._e_hi = _spin(1e-4, 10, 0.01), _spin(1e-4, 10, 0.07)
        self._n_lo.setToolTip('Per-energy scale (monitor response, drift) is removed using this band.\n'
                              'It must be free of resonant signal, otherwise the signal is removed too.')
        self._e_lo.setToolTip('Where the resonant change is summed up and compared with the prediction.')
        for lab, a, b in (('Analyse q:', self._q_lo, self._q_hi), ('Scale-matching band:', self._n_lo, self._n_hi),
                          ('Effect band:', self._e_lo, self._e_hi)):
            r2.addWidget(QLabel(lab)); r2.addWidget(a); r2.addWidget(QLabel('–')); r2.addWidget(b)
            r2.addSpacing(14)
        r2.addWidget(QLabel('Å⁻¹'))
        r2.addStretch()
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        self._chk_model = QCheckBox('Use sample model:')
        self._chk_model.setChecked(True)
        self._cmb_core = QComboBox()
        self._cmb_core.addItems(list(rc.CORE_PRESETS))
        self._diam = _spin(1, 5000, 100, 1, 10)
        self._wt = _spin(0.001, 100, 1.0, 3, 0.1)
        self._conc = _spin(0.001, 1e6, 100, 2, 10)
        self._solv = _spin(0.2, 1.0, rc.WATER_RHO_E, 4, 0.005)
        self._cust = _spin(0.01, 5.0, 0.4, 4, 0.01)
        self._cust.setToolTip('Core electron density in e/Å³, used when the core is "Custom".')
        for w in (self._chk_model, self._cmb_core, QLabel('⌀ nm'), self._diam, QLabel('particles wt %'),
                  self._wt, QLabel('resonant atoms µM'), self._conc, QLabel('solvent e/Å³'), self._solv,
                  QLabel('custom core e/Å³'), self._cust):
            r3.addWidget(w)
        r3.addStretch()
        lay.addLayout(r3)

        r4 = QHBoxLayout()
        self._btn_run = QPushButton('Analyse')
        self._btn_run.setEnabled(False)
        self._btn_save = QPushButton('Save report…')
        self._btn_save.setEnabled(False)
        self._cmb_mode = QComboBox()
        for k, v in rc.SCALE_MODES.items():
            self._cmb_mode.addItem(v, k)
        self._cmb_mode.setToolTip('How the per-energy scale is corrected in the curves sent to the Data tab.\n'
                                  'Match: divide every energy by the scale found in the scale-matching band,\n'
                                  'then put the set on an absolute scale with the median GC factor.')
        self._btn_send = QPushButton('Send corrected data to Data tab')
        self._btn_send.setEnabled(False)
        self._btn_send.setToolTip('Adds the full curves of the selected sample, scale-corrected, as one new set\n'
                                  'in the Data tab, ready for the f′/f″ and q-space decomposition steps.')
        self._lbl_status = QLabel()
        for w in (self._btn_run, self._btn_save, QLabel('Scale correction:'), self._cmb_mode, self._btn_send,
                  self._lbl_status):
            r4.addWidget(w)
        r4.addStretch()
        lay.addLayout(r4)

        split = QSplitter(Qt.Orientation.Vertical)
        self._tabs = QTabWidget()
        self._plots: dict[str, pg.PlotWidget] = {}
        self._tabs.addTab(self._page([
            ('shape', 'Shape change  I(q,E)/I_ref − 1  (scale removed)', 'q (Å⁻¹)', 'relative change'),
            ('sig', 'Slope significance  a(q)/σ  (change per unit f′)', 'q (Å⁻¹)', 'a / σ'),
            ('vsfp', 'Band-averaged change vs f′(E)', "f′ (e)", 'relative change'),
            ('svd', 'SVD of the whitened shape matrix vs noise', 'component', 'singular value')]),
            'Is there a signal?')
        self._tabs.addTab(self._page([
            ('curves', 'I(q,E) after per-energy scale matching', 'q (Å⁻¹)', 'I (a.u.)'),
            ('scale', 'Per-energy scale  (÷ median)', 'energy (keV)', 'relative'),
            ('fp', "f′(E) of the resonant element, measured and suggested energies", 'energy (keV)', "f′ (e)"),
            ('err', 'Statistical error per q-bin and reproducibility floor', 'q (Å⁻¹)', 'relative error')]),
            'Data quality')
        split.addWidget(self._tabs)
        self._report = QTextBrowser()
        self._report.setOpenExternalLinks(False)
        split.addWidget(self._report)
        split.setSizes([480, 320])
        lay.addWidget(split, 1)

        self._btn_import.clicked.connect(self._import)
        self._btn_run.clicked.connect(self._analyse)
        self._btn_save.clicked.connect(self._save)
        self._btn_send.clicked.connect(self._send)
        self._show_help()

    def _page(self, specs):
        w = QWidget()
        g = QGridLayout(w)
        for i, (key, title, xl, yl) in enumerate(specs):
            pw = pg.PlotWidget(title=title)
            pw.setLabel('bottom', xl)
            pw.setLabel('left', yl)
            pw.showGrid(x=True, y=True, alpha=0.25)
            self._plots[key] = pw
            g.addWidget(pw, i // 2, i % 2)
        return w

    def _show_help(self):
        self._report.setHtml(
            '<h3>Resonance check</h3><p>1. <b>Import folder…</b> (the reduced-data folder that holds '
            '<i>ASWAXS format</i>).<br>2. Choose the sample, the resonant element and its edge, and optionally '
            'describe the sample (core material, size, loading).<br>3. <b>Analyse</b>: the tab tests whether the '
            "shape of I(q) changes with energy in proportion to f′ of that element, shows how reproducible the "
            'data are, and lists likely reasons and next steps if no signal is found.</p>'
            '<p>The scale-matching band must be free of resonant signal: the overall scale of every energy is '
            'matched there, so a signal inside it is removed.</p>')

    # ── actions ───────────────────────────────────────────────────────────────
    def _fill_edges(self):
        self._cmb_edge.clear()
        t = self._cmb_elem.currentText()
        if '(' not in t or t.startswith('('):
            return
        Z = int(t.rsplit('(', 1)[1].rstrip(')'))
        from .anomalous_tab import _SHELLS, _edge_energy_keV
        want = 'L3' if Z > 50 else 'K'
        for sh in _SHELLS:
            e = _edge_energy_keV(Z, sh)
            if e > 0:
                self._cmb_edge.addItem(f'{sh}   [{e:.4f} keV]', (sh, e))
        k = self._cmb_edge.findText(want, Qt.MatchFlag.MatchStartsWith)
        self._cmb_edge.setCurrentIndex(max(0, k))
        self._offset_from_data_tab()

    def _import(self):
        d = QFileDialog.getExistingDirectory(self, 'Choose the reduced-data folder')
        if d:
            self.load(d)

    def load(self, path: str) -> bool:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._fd = rc.load_folder(path)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, 'Import failed', str(e))
            return False
        QApplication.restoreOverrideCursor()
        self._cmb_sample.clear()
        for n, S in self._fd.samples.items():
            self._cmb_sample.addItem(f'{n}   ({len(S.E)} energies)', n)
        self._lbl_folder.setText(Path(self._fd.root).name)
        self._lbl_folder.setToolTip(self._fd.root)
        self._btn_run.setEnabled(True)
        self._btn_send.setEnabled(True)
        ex = self._fd.analysis
        have = [k for k, v in (('GC factors', 'gc_CF' in ex), ('group summaries', 'groups' in ex),
                               ('solvent fits', bool(ex.get('solvent_alpha')))) if v]
        self._lbl_status.setText(f'{len(self._fd.samples)} samples loaded'
                                 + (f'; also read: {", ".join(have)}' if have else '')
                                 + (f'; {len(self._fd.notes)} warnings' if self._fd.notes else ''))
        return True

    def _model(self):
        if not self._chk_model.isChecked():
            return None
        name = self._cmb_core.currentText()
        dens, epg = rc.CORE_PRESETS[name]
        m = rc.SampleModel(core_density=dens, core_e_per_g=epg, diameter_nm=self._diam.value(),
                           wt_percent=self._wt.value(), resonant_uM=self._conc.value(),
                           solvent_rho_e=self._solv.value())
        if name.startswith('Custom'):
            m.custom_rho_e = self._cust.value()
        return m

    def _current_Z(self):
        t = self._cmb_elem.currentText()
        return int(t.rsplit('(', 1)[1].rstrip(')')) if '(' in t and not t.startswith('(') else 0

    def _offset_from_data_tab(self):
        Z = self._current_Z()
        v = self.offset_provider(Z) if (self.offset_provider and Z) else None
        if v is not None:
            self._spin_dE.setValue(float(v))

    def _analyse(self):
        if self._fd is None:
            return
        t = self._cmb_elem.currentText()
        if '(' not in t or t.startswith('(') or self._cmb_edge.currentData() is None:
            QMessageBox.information(self, 'Choose the resonant element',
                                    'Select the resonant element and its absorption edge first.')
            return
        Z = int(t.rsplit('(', 1)[1].rstrip(')'))
        shell, edge = self._cmb_edge.currentData()
        dE = self._spin_dE.value()
        self._cur_dE = dE
        edge = edge + dE / 1000.0                  # edge on the measured energy scale
        S = self._fd.samples[self._cmb_sample.currentData()]
        band, nband = (self._e_lo.value(), self._e_hi.value()), (self._n_lo.value(), self._n_hi.value())
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            qb, Ib, sb = rc.binned_curves(S, min(self._q_lo.value(), nband[0], band[0]) * 0.999,
                                          max(self._q_hi.value(), nband[1], band[1]) * 1.001, 40)
            m = (qb >= self._q_lo.value()) & (qb <= self._q_hi.value())
            if m.sum() < 6:
                raise ValueError('Fewer than 6 usable q bins in the analysis range.')
            qb, Ib, sb = qb[m], Ib[:, m], sb[:, m]
            In, sn, scale = rc.match_scales(qb, Ib, sb, nband)
            fp = rc.f_prime(Z, S.E, dE)
            floor, npairs = rc.reproducibility_floor(S.E, In, sn, qb=qb)
            res = rc.resonance_test(qb, In, sn, fp, floor=floor or 0.0, band=band)
            model = self._model()
            verdict, findings = rc.diagnose(S, res, Z, edge, floor, npairs, scale, model,
                                            self._fd.analysis, band, nband)
            xs = rc.cross_sample_check(self._fd, Z, (self._q_lo.value(), self._q_hi.value()), nband, S.name, dE_eV=dE)
            if xs is not None:
                findings.insert(1, xs)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, 'Analysis failed', str(e))
            return
        QApplication.restoreOverrideCursor()
        self._draw(S, qb, Ib, sb, In, sn, scale, res, floor, Z, edge, model, band)
        self._write_report(S, verdict, findings, res, Z, shell, edge, floor)
        self._btn_save.setEnabled(True)
        self._lbl_status.setText(verdict)
        self.last = dict(res=res, findings=findings, verdict=verdict, floor=floor, scale=scale)

    # ── plots ─────────────────────────────────────────────────────────────────
    def _colors(self, E):
        rank = np.argsort(np.argsort(E))
        n = max(len(E) - 1, 1)
        return [pg.mkColor(*_energy_color(r / n)) for r in rank]

    def _draw(self, S, qb, Ib, sb, In, sn, scale, res, floor, Z, edge, model, band):
        P = self._plots
        for pw in P.values():
            pw.clear()
        E = S.E
        cols = self._colors(E)
        nE = len(E)

        # curves after scale matching
        P['curves'].setLogMode(True, True)
        for k in range(nE):
            P['curves'].plot(qb, In[k], pen=pg.mkPen(cols[k], width=1.5))
        # shape change
        for k in range(nE):
            P['shape'].plot(qb, res.D[k], pen=pg.mkPen(cols[k], width=1.5))
        P['shape'].setLogMode(True, False)
        P['shape'].addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('#888', style=Qt.PenStyle.DashLine)))
        for q in band:
            P['shape'].addItem(pg.InfiniteLine(pos=np.log10(q), angle=90,
                                               pen=pg.mkPen('#aaa', style=Qt.PenStyle.DotLine)))
        # significance of slope
        P['sig'].setLogMode(True, False)
        P['sig'].plot(qb, res.significance, pen=pg.mkPen('#4fc3f7', width=2), symbol='o', symbolSize=5,
                      symbolBrush='#4fc3f7')
        for v in (-3, -2, 2, 3):
            P['sig'].addItem(pg.InfiniteLine(pos=v, angle=0, pen=pg.mkPen('#e57373' if abs(v) == 3 else '#888',
                                                                          style=Qt.PenStyle.DashLine)))
        # band-averaged change vs f'
        m = (qb >= band[0]) & (qb <= band[1])
        w = 1.0 / res.sD[:, m] ** 2
        Db = (w * res.D[:, m]).sum(1) / w.sum(1)
        sDb = np.sqrt(np.maximum(1.0 / w.sum(1), 0)) + (floor or 0.0) / np.sqrt(m.sum())
        pw = P['vsfp']
        pw.addItem(pg.ErrorBarItem(x=res.fp, y=Db, height=2 * sDb, beam=0.15, pen=pg.mkPen('#bbb')))
        for k in range(nE):
            pw.addItem(pg.ScatterPlotItem(x=[res.fp[k]], y=[Db[k]], size=10, pen=pg.mkPen(cols[k]),
                                          brush=pg.mkBrush(cols[k])))
        xs = np.array([res.fp.min(), res.fp.max()])
        c0 = float(np.mean(Db - res.a_band * (res.fp - res.fp.mean())))
        pw.plot(xs, c0 + res.a_band * (xs - res.fp.mean()), pen=pg.mkPen('#ffd54f', width=2))
        if model is not None:
            sl, _ = rc.predicted_slope(model, Z)
            if np.isfinite(sl):
                pw.plot(xs, c0 + sl * (xs - res.fp.mean()), pen=pg.mkPen('#81c784', width=2,
                                                                       style=Qt.PenStyle.DashLine))
        # SVD
        k = np.arange(1, len(res.sv) + 1)
        P['svd'].setLogMode(False, True)
        P['svd'].plot(k, res.sv, pen=None, symbol='o', symbolSize=9, symbolBrush='#4fc3f7')
        P['svd'].plot(k, res.sv_null95, pen=pg.mkPen('#e57373', width=2, style=Qt.PenStyle.DashLine))
        # scale
        P['scale'].plot(E, scale, pen=None, symbol='o', symbolSize=9, symbolBrush='#4fc3f7', name='sample scale')
        cf = S.CF
        if np.all(np.isfinite(cf)):
            P['scale'].plot(E, 1.0 / (cf / np.median(cf)), pen=None, symbol='t', symbolSize=9,
                            symbolBrush='#ffb74d', name='1/CF (GC)')
            P['scale'].addLegend()
        P['scale'].addItem(pg.InfiniteLine(pos=edge, angle=90, pen=pg.mkPen('#e57373', style=Qt.PenStyle.DashLine)))
        # f'(E)
        Eg = np.linspace(min(E.min(), edge - 0.35), max(E.max(), edge + 0.08), 500)
        P['fp'].plot(Eg, rc.f_prime(Z, Eg, getattr(self, '_cur_dE', 0.0)), pen=pg.mkPen('#888', width=2))
        for k in range(nE):
            P['fp'].addItem(pg.ScatterPlotItem(x=[E[k]], y=[res.fp[k]], size=10, pen=pg.mkPen(cols[k]),
                                               brush=pg.mkBrush(cols[k])))
        sug = rc.suggest_energies(Z, edge, dE_eV=getattr(self, '_cur_dE', 0.0))
        P['fp'].plot(sug, rc.f_prime(Z, sug, getattr(self, '_cur_dE', 0.0)), pen=None, symbol='d', symbolSize=11, symbolBrush=None,
                     symbolPen=pg.mkPen('#81c784', width=2))
        P['fp'].addItem(pg.InfiniteLine(pos=edge, angle=90, pen=pg.mkPen('#e57373', style=Qt.PenStyle.DashLine)))
        # errors
        P['err'].setLogMode(True, True)
        P['err'].plot(qb, np.nanmedian(res.sD, axis=0), pen=pg.mkPen('#4fc3f7', width=2))
        if floor:
            P['err'].addItem(pg.InfiniteLine(pos=np.log10(floor), angle=0,
                                             pen=pg.mkPen('#e57373', width=2, style=Qt.PenStyle.DashLine)))
        if model is not None:
            sl, _ = rc.predicted_slope(model, Z)
            if np.isfinite(sl):
                P['err'].addItem(pg.InfiniteLine(pos=np.log10(max(abs(sl) * res.delta_fp, 1e-9)), angle=0,
                                                 pen=pg.mkPen('#81c784', width=2, style=Qt.PenStyle.DashLine)))

    # ── report ────────────────────────────────────────────────────────────────
    def _write_report(self, S, verdict, findings, res, Z, shell, edge, floor):
        lvl = 'ok' if verdict.startswith('A resonant') else 'bad'
        rows = [f'<h3 style="color:{_LEVEL_COLOR[lvl]}">{html.escape(verdict)}</h3>',
                f'<p><b>{html.escape(S.name)}</b>: {len(S.E)} energies {S.E.min():.4f}–{S.E.max():.4f} keV, '
                f'resonant edge {shell} at {edge:.4f} keV (Z = {Z}).</p>']
        for f in findings:
            c = _LEVEL_COLOR[f.level]
            rows.append(f'<p><b style="color:{c}">[{_LEVEL_TAG[f.level]}] {html.escape(f.title)}</b><br>'
                        f'{html.escape(f.detail)}'
                        + (f'<br><i>Next step:</i> {html.escape(f.advice)}' if f.advice else '') + '</p>')
        sug = rc.suggest_energies(Z, edge, dE_eV=getattr(self, '_cur_dE', 0.0))
        rows.append('<p><b>Suggested energies for a new scan</b> (even steps in f′ from 300 eV below the edge to '
                    'the white line, plus one point above the edge; repeat the reference and one near-edge energy '
                    'in different parts of the scan): ' + ', '.join(f'{e:.4f}' for e in sug) + ' keV.</p>')
        self._last_html = '<html><body>' + ''.join(rows) + '</body></html>'
        self._report.setHtml(self._last_html)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save report', 'resonance_check.html', 'HTML (*.html)')
        if path:
            Path(path).write_text(self._last_html)
            self._lbl_status.setText(f'Saved {Path(path).name}')

    def _scales(self, S):
        nband = (self._n_lo.value(), self._n_hi.value())
        qb, Ib, sb = rc.binned_curves(S, nband[0] * 0.99, nband[1] * 1.01, 30)
        return rc.match_scales(qb, Ib, sb, nband)[2]

    def _send(self):
        """Corrected full curves of the selected sample -> Data tab (one new set)."""
        if self._fd is None:
            return
        S = self._fd.samples[self._cmb_sample.currentData()]
        mode = self._cmb_mode.currentData()
        try:
            scale = self._scales(S) if mode == 'match' else None
            ds = rc.corrected_datasets(S, scale, mode)
        except Exception as e:
            QMessageBox.warning(self, 'Cannot prepare the data', str(e))
            return
        txt = f'{S.name}: {len(ds)} curves, {rc.SCALE_MODES[mode].split(" (")[0].lower()}'
        if scale is not None:
            txt += f' (energy scales removed: {scale.min():.3f}–{scale.max():.3f} of the median)'
        self.send_data.emit(ds, txt)
        self._lbl_status.setText('Sent: ' + txt)
