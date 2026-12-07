"""Dialog: which energy to measure next (offline design, see core/design.py)."""

from __future__ import annotations

import html

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
                             QVBoxLayout)

from . import api

_COL = ['#1E88E5', '#E53935', '#43A047', '#FB8C00', '#8E24AA']


class DesignDialog(QDialog):
    """``datasets``: frames measured so far (may be empty); ``elements``: specs as for api.decompose."""

    def __init__(self, datasets, elements, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Suggest the next energy')
        self.resize(1100, 760)
        self._ds, self._els, self._res = datasets, elements, None
        specs = [api.resolve_element(e) for e in elements]
        edges = [s['edge_keV'] for s in specs]
        lay = QVBoxLayout(self)

        def spin(lo, hi, val, dec=1, suffix=''):
            w = QDoubleSpinBox()
            w.setRange(lo, hi); w.setDecimals(dec); w.setValue(val); w.setSuffix(suffix)
            return w

        row = QHBoxLayout()
        self._target = spin(0.1, 200, 10, 1, ' %')
        self._target.setToolTip('Wanted relative error of the resonant partials (I_RM, I_RR, …)')
        self._emin = spin(1, 100, min(edges) - 0.3, 3, ' keV')
        self._emax = spin(1, 100, max(edges) + 0.7, 3, ' keV')
        self._step = spin(0.5, 200, 5, 1, ' eV')
        self._excl = spin(0, 100, 2, 1, ' eV')
        self._excl.setToolTip('Skip candidates this close to an absorption edge (f′/f″ change\n'
                              'steeply there and the energy calibration matters most)')
        self._expo = spin(0.01, 1000, 1, 2)
        self._expo.setToolTip('Relative exposure of the next frame (noise ∝ 1/√exposure)')
        self._dose = spin(0, 20, 0, 1)
        self._dose.setToolTip('Extra cost above the edge: cost = exposure × (1 + boost × f″/f″max)')
        self._crit = QComboBox(); self._crit.addItems(['variance', 'logdet'])
        for lab, w in (('Target error', self._target), ('E min', self._emin), ('E max', self._emax),
                       ('Step', self._step), ('Skip ±', self._excl), ('Exposure', self._expo),
                       ('Dose boost', self._dose), ('Criterion', self._crit)):
            row.addWidget(QLabel(lab)); row.addWidget(w)
        b = QPushButton('Run'); b.clicked.connect(self.run)
        row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)

        self._head = QLabel('')
        self._head.setStyleSheet('font-size: 15px; font-weight: bold;')
        self._head.setWordWrap(True)
        lay.addWidget(self._head)
        self._msgs = QLabel('')
        self._msgs.setWordWrap(True)
        self._msgs.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self._msgs)

        self._gl = pg.GraphicsLayoutWidget()
        self._p1 = self._gl.addPlot(row=0, col=0)
        self._p2 = self._gl.addPlot(row=1, col=0, title="f′ and f″ with the measured energies")
        lay.addWidget(self._gl, 1)
        r = QHBoxLayout(); r.addStretch()
        bc = QPushButton('Close'); bc.clicked.connect(self.accept)
        r.addWidget(bc)
        lay.addLayout(r)
        self.run()

    def run(self):
        try:
            self._res = api.suggest_energy(
                self._ds, self._els, e_min=self._emin.value(), e_max=self._emax.value(),
                step_eV=self._step.value(), exclude_eV=self._excl.value(),
                targets=self._target.value() / 100.0, exposure=self._expo.value(),
                dose_boost=self._dose.value(), criterion=self._crit.currentText())
        except Exception as ex:
            self._res = None
            self._head.setText('Cannot run')
            self._msgs.setText(html.escape(str(ex)))
            return
        self._show()

    def _show(self):
        r = self._res
        best = r['best']
        cur = r['current']
        head = f"Next energy: {best['energy_keV']:.4f} keV"
        if r['frames_needed']:
            head += f"  ({r['frames_needed']} frame{'s' if r['frames_needed'] > 1 else ''} to reach the target)"
        col = '#2e7d32'
        if cur is not None and cur['met']:
            head = 'Targets met: ' + ', '.join(f"{n} {m:.1%}" for n, m in zip(cur['names'], cur['rel_err_median'])) \
                   + f"  (best additional energy: {best['energy_keV']:.4f} keV)"
        elif r['mode'] == 'geometry':
            col = '#e68a00'
        self._head.setText(head)
        self._head.setStyleSheet(f'font-size: 15px; font-weight: bold; color: {col};')
        lines = list(r['messages'])
        if cur is not None:
            lines.insert(0, 'current relative error (median over q): ' + ', '.join(
                f"{n} {m:.1%} ({f:.0%} of q within target)"
                for n, m, f in zip(cur['names'], cur['rel_err_median'], cur['fraction_meeting_target'])))
        lines.append('top candidates: ' + ', '.join(f"{c['energy_keV']:.3f}" for c in r['ranked'][:6]) + ' keV')
        self._msgs.setText('<br>'.join('• ' + html.escape(m) for m in lines))
        E = r['candidates']
        self._p1.clear()
        self._p1.addLegend(offset=(5, 5))
        self._p1.setLabel('bottom', 'candidate energy (keV)')
        if r['rel_err_median'] is not None:
            self._p1.setLogMode(y=True)
            self._p1.setLabel('left', 'predicted relative error (median over q)')
            self._p1.setTitle('Predicted error of the partials after one more frame at E')
            for j, n in enumerate(r['resonant']):
                self._p1.plot(E, np.maximum(r['rel_err_median'][:, j], 1e-6), pen=pg.mkPen(_COL[j % 5], width=2),
                              name=n)
            tgt = float(np.mean(r['targets']))
            self._p1.addItem(pg.InfiniteLine(pos=np.log10(tgt), angle=0, pen=pg.mkPen(
                '#43A047', style=Qt.PenStyle.DashLine)), ignoreBounds=True)
        else:
            self._p1.setLogMode(y=False)
            self._p1.setLabel('left', 'improvement of the design (log det)')
            self._p1.setTitle('Gain in conditioning of the design (partials not determined yet)')
            self._p1.plot(E, r['improvement'], pen=pg.mkPen(_COL[0], width=2))
        for e0 in r['edges_keV']:
            self._p1.addItem(pg.InfiniteLine(pos=e0, angle=90, pen=pg.mkPen('#888', style=Qt.PenStyle.DotLine)),
                             ignoreBounds=True)
        for em in (r['measured_keV'] if r['measured_keV'] is not None else []):
            self._p1.addItem(pg.InfiniteLine(pos=float(em), angle=90, pen=pg.mkPen('#BBBBBB', width=1)),
                             ignoreBounds=True)
        self._p1.addItem(pg.InfiniteLine(pos=best['energy_keV'], angle=90, pen=pg.mkPen(
            '#FB8C00', width=2)), ignoreBounds=True)
        self._p1.enableAutoRange()
        # f', f''
        self._p2.clear()
        self._p2.addLegend(offset=(5, 5))
        Eg = np.linspace(E.min(), E.max(), 500)
        fp, fpp = r['fpfpp_fn'](Eg)[0]
        self._p2.plot(Eg, fp, pen=pg.mkPen(_COL[0], width=2), name="f′")
        self._p2.plot(Eg, fpp, pen=pg.mkPen(_COL[1], width=2), name="f″")
        self._p2.setLabel('bottom', 'E (keV)'); self._p2.setLabel('left', 'f′, f″ (e)')
        if r['measured_keV'] is not None:
            fpm = r['fpfpp_fn'](np.asarray(r['measured_keV'], float))[0][0]
            self._p2.plot(np.asarray(r['measured_keV'], float), fpm, pen=None, symbol='o', symbolSize=8,
                          symbolBrush='#555555', symbolPen=None, name='measured')
        fb = r['fpfpp_fn'](np.array([best['energy_keV']]))[0][0]
        self._p2.plot([best['energy_keV']], fb, pen=None, symbol='star', symbolSize=16,
                      symbolBrush='#FB8C00', symbolPen=None, name='suggested')
        self._p2.enableAutoRange()
