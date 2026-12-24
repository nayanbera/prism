"""Small dialogs for the fluorescence-background methods (Data tab)."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
                             QVBoxLayout)


class XRFColumnsDialog(QDialog):
    """Choose the energy, XRF-counts and (optional) I0 columns of an XRF file."""

    def __init__(self, names, energy_median: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle('XRF file columns')
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.c_e, self.c_y, self.c_i0, self.c_u = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for i, n in enumerate(names):
            for c in (self.c_e, self.c_y, self.c_i0):
                c.addItem(f'{i + 1}: {n}', i)
        self.c_i0.insertItem(0, '(none — use counts as they are)', None)
        self.c_i0.setCurrentIndex(0)
        if len(names) > 1:
            self.c_y.setCurrentIndex(1)
        self.c_u.addItems(['keV', 'eV'])
        self.c_u.setCurrentText('keV' if energy_median < 200 else 'eV')
        form.addRow('Energy column', self.c_e)
        form.addRow('Energy units', self.c_u)
        form.addRow('XRF counts (ROI) column', self.c_y)
        form.addRow('Divide by I0 column', self.c_i0)
        lay.addLayout(form)
        lay.addWidget(QLabel('Use the ROI of the resonant element\'s fluorescence line.\n'
                             'Dividing by I0 removes flux changes between energies.'))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self):
        """(energy column, signal column, i0 column or None, energy scale to keV)."""
        return (self.c_e.currentData(), self.c_y.currentData(), self.c_i0.currentData(),
                1.0 if self.c_u.currentText() == 'keV' else 1e-3)


class FluorFitDialog(QDialog):
    """Plateau level per energy vs the fitted  kappa * s(E) + c  model."""

    def __init__(self, E_keV, plateau, fit, label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Fluorescence model check')
        self.resize(640, 420)
        lay = QVBoxLayout(self)
        pw = pg.PlotWidget(title='High-q plateau vs fluorescence model')
        pw.setLabel('bottom', 'E (keV)')
        pw.setLabel('left', 'mean I in the q window')
        pw.addLegend(offset=(10, 10))
        E = np.asarray(E_keV, dtype=float)
        be = np.asarray(plateau, dtype=float)
        mod = np.asarray(fit['model'], dtype=float)
        ok = np.isfinite(E) & np.isfinite(be)
        o = np.argsort(E[ok])
        pw.plot(E[ok][o], be[ok][o], pen=None, symbol='o', symbolSize=7,
                symbolBrush='#FFA726', symbolPen=None, name='measured plateau')
        okm = np.isfinite(E) & np.isfinite(mod)
        om = np.argsort(E[okm])
        pw.plot(E[okm][om], mod[okm][om], pen=pg.mkPen('#EF5350', width=2),
                name='κ·s(E) + c')
        lay.addWidget(pw, 1)
        info = QLabel(f"{label}\nκ = {fit['kappa']:.4g},  c = {fit['c']:.4g},  "
                      f"rms residual = {fit['rms']:.3g},  fluorescence swing = {fit['swing']:.3g}")
        info.setWordWrap(True)
        lay.addWidget(info)
        for w in fit['warnings']:
            t = QLabel('⚠ ' + w)
            t.setWordWrap(True)
            t.setStyleSheet('color: #e68a00;')
            lay.addWidget(t)


class EdgeOffsetDialog(QDialog):
    """Fluorescence plateau vs energy with the fitted edge, and the residual versus offset."""

    def __init__(self, res: dict, label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Edge offset from the fluorescence plateau')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self.resize(820, 620)
        lay = QVBoxLayout(self)
        pw = pg.PlotWidget(title='High-q plateau vs energy')
        pw.setLabel('bottom', 'E (keV)')
        pw.setLabel('left', 'mean I in the q window')
        pw.addLegend(offset=(10, 10))
        pw.plot(res['E'], res['plateau'], pen=None, symbol='o', symbolSize=8,
                symbolBrush='#FFA726', symbolPen=None, name='measured plateau')
        pw.plot(res['E'], res['model'], pen=pg.mkPen('#EF5350', width=2),
                name='background + shifted f″ step')
        e0 = res['edge_keV']
        pw.addItem(pg.InfiniteLine(pos=e0, angle=90, pen=pg.mkPen('#9e9e9e', style=Qt.PenStyle.DashLine),
                                   label='tabulated', labelOpts=dict(position=0.9, color='#9e9e9e')))
        pw.addItem(pg.InfiniteLine(pos=e0 + res['dE_eV'] / 1000.0, angle=90,
                                   pen=pg.mkPen('#66bb6a', width=2),
                                   label='fitted', labelOpts=dict(position=0.75, color='#66bb6a')))
        lay.addWidget(pw, 2)
        p2 = pg.PlotWidget(title='Residual sum of squares vs trial offset')
        p2.setLabel('bottom', 'offset (eV)')
        p2.setLabel('left', 'SSE')
        p2.plot(res['trial_eV'], res['sse'], pen=pg.mkPen('#42A5F5', width=2))
        p2.addItem(pg.InfiniteLine(pos=res['dE_eV'], angle=90, pen=pg.mkPen('#66bb6a', width=2)))
        lay.addWidget(p2, 1)
        info = QLabel(f"{label}\nOffset = {res['dE_eV']:+.2f} ± {res['err_eV']:.2f} eV "
                      f"(measured edge − tabulated {e0:.4f} keV);  {res['n_used']} energies, "
                      f"{res['n_near']} within ±20 eV of the edge;  rms = {res['rms']:.3g}")
        info.setWordWrap(True)
        lay.addWidget(info)
        for w in res['warnings']:
            t = QLabel('⚠ ' + w)
            t.setWordWrap(True)
            t.setStyleSheet('color: #e57373;')
            lay.addWidget(t)
