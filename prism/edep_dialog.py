"""Dialog: energy dependence versus time evolution in an energy scan (core/edep.py)."""

from __future__ import annotations

import html

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QMessageBox,
                             QPushButton, QSpinBox, QVBoxLayout)

from .core import edep

_BAND = ['#1E88E5', '#43A047', '#E53935']


class EnergyTimeDialog(QDialog):
    """``datasets``: frames (q, I, sigma, energy, optional time/frame/path).
    ``elements_fn()`` -> list of element specs for the early/late decomposition (or [])."""

    def __init__(self, datasets, elements_fn=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Energy dependence vs time evolution')
        self.resize(1150, 800)
        self._ds, self._elements_fn, self._res = datasets, elements_fn, None
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('q bins'))
        self._bins = QSpinBox(); self._bins.setRange(8, 200); self._bins.setValue(40)
        top.addWidget(self._bins)
        self._rescale = QCheckBox('Rescale σ to the frame scatter')
        self._rescale.setChecked(True)
        top.addWidget(self._rescale)
        top.addWidget(QLabel('Equivalence margin (revisited energy)'))
        self._margin = QDoubleSpinBox(); self._margin.setRange(0.1, 20); self._margin.setValue(1.0)
        self._margin.setSuffix(' %'); self._margin.setDecimals(1)
        top.addWidget(self._margin)
        b = QPushButton('Run'); b.clicked.connect(self.run)
        top.addWidget(b)
        self._btn_split = QPushButton('Early vs late decomposition…')
        self._btn_split.setToolTip('Decompose the first and the second half of the frames at every\n'
                                   'energy separately (uses the elements of the Data tab) and compare\n'
                                   'the partial intensities.')
        self._btn_split.clicked.connect(self._split)
        top.addWidget(self._btn_split)
        top.addStretch()
        lay.addLayout(top)

        self._verdict = QLabel('')
        self._verdict.setStyleSheet('font-size: 15px; font-weight: bold;')
        lay.addWidget(self._verdict)
        self._msgs = QLabel('')
        self._msgs.setWordWrap(True)
        self._msgs.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self._msgs)

        self._gl = pg.GraphicsLayoutWidget()
        self._p1 = self._gl.addPlot(row=0, col=0, title='Energy-dependent change  I(E)/I(ref)  per q band')
        self._p2 = self._gl.addPlot(row=0, col=1, title='Late − early at each energy (χ²_red)')
        self._p3 = self._gl.addPlot(row=1, col=0, title='Design: photon energy vs acquisition order')
        self._p4 = self._gl.addPlot(row=1, col=1, title='Energy effect vs bound on a time artefact')
        lay.addWidget(self._gl, 1)
        row = QHBoxLayout()
        row.addStretch()
        bc = QPushButton('Close'); bc.clicked.connect(self.accept)
        row.addWidget(bc)
        lay.addLayout(row)
        self.run()

    def run(self):
        try:
            self._res = edep.analyze(self._ds, n_bins=self._bins.value(),
                                     rescale_sigma=self._rescale.isChecked(),
                                     margin=self._margin.value() / 100.0)
        except ValueError as ex:
            self._res = None
            self._verdict.setText('Cannot run')
            self._msgs.setText(str(ex))
            return
        self._show()

    def _show(self):
        r = self._res
        v = r['verdict']
        col = ('#c62828' if v.startswith('time evolution') else
               '#2e7d32' if ('excluded' in v and 'not' not in v) or 'negligible' in v else
               '#e68a00')
        self._verdict.setText(f'Verdict: {v}')
        self._verdict.setStyleSheet(f'font-size: 15px; font-weight: bold; color: {col};')
        self._msgs.setText('<br>'.join('• ' + html.escape(m) for m in r['messages']))
        for p in (self._p1, self._p2, self._p3, self._p4):
            p.clear()
        E, ax = r['energies'], r['axis']
        # 1: band ratios vs energy (early/late if available, else all frames)
        self._p1.setLabel('bottom', 'E (keV)'); self._p1.setLabel('left', 'I(E) / I(ref)')
        self._p1.addLegend(offset=(5, 5))
        for k in range(3):
            self._p1.plot(E, r['R'][:, k], pen=pg.mkPen(_BAND[k], width=2), symbol='o', symbolSize=7,
                          symbolBrush=_BAND[k], symbolPen=None, name=r['bands'][k])
            self._p1.addItem(pg.ErrorBarItem(x=E, y=r['R'][:, k], height=2 * r['R_err'][:, k],
                                             pen=pg.mkPen(_BAND[k])))
            if r['R_early'] is not None:
                self._p1.plot(E, r['R_early'][:, k], pen=None, symbol='t', symbolSize=8,
                              symbolBrush=None, symbolPen=pg.mkPen(_BAND[k], width=1.2))
                self._p1.plot(E, r['R_late'][:, k], pen=None, symbol='t1', symbolSize=8,
                              symbolBrush=None, symbolPen=pg.mkPen(_BAND[k], width=1.2))
            if r['predicted'] is not None:
                self._p1.plot(E, 1.0 + r['predicted'][:, k],
                              pen=pg.mkPen(_BAND[k], width=1, style=Qt.PenStyle.DashLine))
        self._p1.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen('#888', style=Qt.PenStyle.DotLine)),
                         ignoreBounds=True)
        self._p1.enableAutoRange()
        # 2: late-early chi2 per energy
        self._p2.setLabel('bottom', 'E (keV)'); self._p2.setLabel('left', 'χ²_red (late − early)')
        c = r['chi2_el']
        okc = np.isfinite(c)
        if okc.any():
            self._p2.plot(E[okc], c[okc], pen=pg.mkPen('#888', width=1), symbol='o', symbolSize=7,
                          symbolBrush='#1E88E5', symbolPen=None)
            bad = okc & (r['p_el'] < 1e-3)
            if bad.any():
                self._p2.plot(E[bad], c[bad], pen=None, symbol='o', symbolSize=9,
                              symbolBrush='#E53935', symbolPen=None)
        self._p2.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen('#43A047', style=Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
        self._p2.enableAutoRange()
        # 3: design
        self._p3.setLabel('bottom', ax); self._p3.setLabel('left', 'E (keV)')
        self._p3.plot(r['t'], r['E_frames'], pen=None, symbol='o', symbolSize=4,
                      symbolBrush='#1E88E5', symbolPen=None)
        ident = '' if r['joint'] is None else f", identifiability {r['joint']['identifiability']:.0%}"
        self._p3.setTitle(f"Design: photon energy vs acquisition order  (Spearman ρ = {r['spearman_E_t']:+.2f}"
                          + ident + (', confounded)' if r['confounded'] else ')'))
        # 4: bars: energy amplitude vs time-artefact bound (percent)
        self._p4.setLabel('left', 'intensity change (%)')
        self._p4.getAxis('left').enableAutoSIPrefix(False)
        self._p4.getAxis('bottom').setTicks([[(i, n) for i, n in enumerate(r['bands'])]])
        x = np.arange(3)
        self._p4.addItem(pg.BarGraphItem(x=x - 0.18, height=100 * r['amp'], width=0.32, brush='#1E88E5'))
        if r['bound'] is not None:
            self._p4.addItem(pg.BarGraphItem(x=x + 0.18, height=100 * r['bound'], width=0.32,
                                             brush='#E53935'))
        self._p4.setTitle('Blue: largest energy-dependent change · red: 95 % bound on a time artefact')
        self._p4.enableAutoRange()

    def _split(self):
        specs = self._elements_fn() if self._elements_fn else []
        if not specs:
            QMessageBox.information(self, 'Early vs late decomposition',
                                    'Select an element (with a computed f′/f″) in the Data tab first.')
            return
        from . import api
        try:
            sp = api.split_half_decompose(self._ds, specs,
                                          rescale_sigma=self._rescale.isChecked())
        except Exception as ex:
            QMessageBox.warning(self, 'Early vs late decomposition', str(ex))
            return
        _SplitDialog(sp, self).exec()


class _SplitDialog(QDialog):
    def __init__(self, sp, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Partial intensities: early vs late frames')
        self.resize(900, 600)
        lay = QVBoxLayout(self)
        c = sp['compare']
        pw = pg.PlotWidget(title='Partial intensities  (solid: early half, dashed: late half)')
        pw.setLogMode(x=True, y=True)
        pw.setLabel('bottom', 'q (Å⁻¹)'); pw.setLabel('left', 'I(q)')
        pw.addLegend(offset=(5, 5))
        for j, name in enumerate(c['names']):
            col = _BAND[j % 3]
            ea, la = sp['early'], sp['late']
            pa, pb = ea['partials'][j], la['partials'][j]
            ma, mb = pa > 0, pb > 0
            pw.plot(ea['q'][ma], pa[ma], pen=pg.mkPen(col, width=2), name=name)
            pw.plot(la['q'][mb], pb[mb], pen=pg.mkPen(col, width=2, style=Qt.PenStyle.DashLine))
        lay.addWidget(pw, 1)
        zp = pg.PlotWidget(title='z = (early − late)/σ per partial')
        zp.setLabel('bottom', 'q (Å⁻¹)'); zp.setLogMode(x=True, y=False)
        for j, name in enumerate(c['names']):
            zp.plot(c['q'], c['z'][j], pen=pg.mkPen(_BAND[j % 3], width=1.2))
        zp.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('#888')), ignoreBounds=True)
        lay.addWidget(zp, 1)
        txt = '   '.join(f"{n}: χ²_red = {x:.2f}, slope late vs early = {m:.3f}"
                         for n, x, m in zip(c['names'], c['chi2_red'], c['mean_ratio']))
        lab = QLabel(txt + f"   (σ × {sp['sigma_scale']:.2f})\n"
                     'χ²_red ≈ 1 and slope ≈ 1: the partial intensities are reproduced by '
                     'independent halves of the data (no sign of a time artefact).')
        lab.setWordWrap(True)
        lay.addWidget(lab)
        b = QPushButton('Close'); b.clicked.connect(self.accept)
        lay.addWidget(b)
