"""Dialog for the beam-damage / time-evolution check (see core/stability.py)."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel,
                             QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .core import stability as st

_VERDICT_COLOR = {'stable': '#2e7d32', 'evolving': '#c62828', 'scatter > errors': '#e68a00',
                  'n/a': '#757575'}
_BAND_COL = ['#1E88E5', '#43A047', '#E53935']


def _diverging():
    return pg.ColorMap([0.0, 0.5, 1.0], [(33, 102, 172), (247, 247, 247), (178, 24, 43)])


class StabilityDialog(QDialog):
    """``datasets``: list of dicts (q, I, sigma, energy, optional time/frame/path).
    ``select_cb(indices)`` is called with positions in ``datasets`` of the frames to keep."""

    def __init__(self, datasets, select_cb=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Beam damage / time evolution check')
        self.resize(1100, 760)
        self._ds, self._select_cb, self._res = datasets, select_cb, None
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('q bins'))
        self._bins = QSpinBox(); self._bins.setRange(8, 200); self._bins.setValue(40)
        top.addWidget(self._bins)
        self._rescale = QCheckBox('Rescale σ (early frames → χ² = 1)')
        self._rescale.setChecked(True)
        self._rescale.setToolTip('Error bars of reduced data are often too small; this scales σ\n'
                                 'by the factor needed for the first frames to be consistent.')
        top.addWidget(self._rescale)
        b = QPushButton('Run check'); b.clicked.connect(self.run)
        top.addWidget(b)
        top.addStretch()
        lay.addLayout(top)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(['Energy (keV)', 'Frames', 'Ordered by', 'Verdict',
                                               'σ scale', 'Findings'])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setMaximumHeight(170)
        self._table.itemSelectionChanged.connect(self._show_group)
        lay.addWidget(self._table)

        self._gl = pg.GraphicsLayoutWidget()
        self._p_chi = self._gl.addPlot(row=0, col=0, title='χ² vs reference')
        self._p_rat = self._gl.addPlot(row=0, col=1, title='Intensity ratio to reference (q bands)')
        self._p_C = self._gl.addPlot(row=1, col=0, title='Frame–frame correlation C(t₁,t₂)')
        self._p_z = self._gl.addPlot(row=1, col=1, title='(I − ⟨I⟩others)/σ  (q vs frame)')
        lay.addWidget(self._gl, 1)
        self._img_C, self._img_z = pg.ImageItem(), pg.ImageItem()
        for p_, img, lab, vals in ((self._p_C, self._img_C, 'C  (+1 alike, −1 opposite)', (-1, 1)),
                                   (self._p_z, self._img_z,
                                    'z = (I − ⟨I⟩others)/σ  (clipped ±5)', (-5, 5))):
            p_.addItem(img)
            img.setColorMap(_diverging())
            cb = pg.ColorBarItem(values=vals, colorMap=_diverging(), interactive=False, label=lab)
            cb.setImageItem(img, insert_in=p_)
            img.setLevels(vals)

        self._lbl = QLabel('')
        self._lbl.setWordWrap(True)
        lay.addWidget(self._lbl)
        row = QHBoxLayout()
        self._btn_good = QPushButton('Select unaffected frames')
        self._btn_good.setToolTip('Select in the data table every frame that is not flagged at any\n'
                                  'energy (flagged frames and frames after the onset are dropped).')
        self._btn_good.clicked.connect(self._select_good)
        self._btn_good.setEnabled(False)
        bc = QPushButton('Close'); bc.clicked.connect(self.accept)
        row.addWidget(self._btn_good)
        row.addStretch()
        row.addWidget(bc)
        lay.addLayout(row)
        self.run()

    # ── compute ───────────────────────────────────────────────────────────────
    def run(self):
        self._res = st.check(self._ds, n_bins=self._bins.value(),
                             rescale_sigma=self._rescale.isChecked())
        groups = self._res['groups']
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        for g in groups:
            r = self._table.rowCount()
            self._table.insertRow(r)
            vals = [f"{g['energy']:.4f}", str(g.get('n', len(g['indices']))), g['axis'],
                    g['verdict'], f"{g.get('sigma_scale', float('nan')):.2f}" if 'sigma_scale' in g
                    else '-', '; '.join(g['messages']) or ('no sign of evolution'
                                                            if g['verdict'] == 'stable' else '')]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c == 3:
                    it.setForeground(pg.mkColor(_VERDICT_COLOR.get(g['verdict'], '#000')))
                    f = it.font(); f.setBold(True); it.setFont(f)
                self._table.setItem(r, c, it)
        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.blockSignals(False)
        testable = [i for i, g in enumerate(groups) if g.get('status') == 'ok']
        if groups:
            self._table.selectRow(testable[0] if testable else 0)
        else:
            self._show_group()

    def _group(self):
        rows = self._table.selectionModel().selectedRows()
        if not rows or self._res is None:
            return None
        return self._res['groups'][rows[0].row()]

    # ── plots ─────────────────────────────────────────────────────────────────
    def _show_group(self):
        for p in (self._p_chi, self._p_rat):
            p.clear()
        for img in (self._img_C, self._img_z):
            img.clear()
        g = self._group()
        self._btn_good.setEnabled(bool(g and g.get('status') == 'ok' and self._select_cb))
        if g is None or g.get('status') != 'ok':
            self._lbl.setText(' '.join(g['messages']) if g else 'No data.')
            return
        t, n = g['t'], g['n']
        ax = g['axis']
        # chi2
        self._p_chi.setLabel('bottom', ax); self._p_chi.setLabel('left', 'χ²_red')
        chi, fl = g['chi2_red'], g['flagged']
        self._p_chi.plot(t, chi, pen=pg.mkPen('#888', width=1), symbol='o', symbolSize=6,
                         symbolBrush='#1E88E5', symbolPen=None)
        if fl.any():
            self._p_chi.plot(t[fl], chi[fl], pen=None, symbol='o', symbolSize=8,
                             symbolBrush='#E53935', symbolPen=None)
        self._p_chi.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen(
            '#43A047', style=Qt.PenStyle.DashLine)), ignoreBounds=True)
        if g['onset'] is not None:
            self._p_chi.addItem(pg.InfiniteLine(pos=t[g['onset']], angle=90, pen=pg.mkPen(
                '#E53935', style=Qt.PenStyle.DotLine)), ignoreBounds=True)
        self._p_chi.enableAutoRange()
        # ratios
        self._p_rat.setLabel('bottom', ax); self._p_rat.setLabel('left', 'I / I_ref')
        self._p_rat.addLegend(offset=(5, 5))
        for b in range(3):
            self._p_rat.plot(t, g['ratio'][:, b], pen=pg.mkPen(_BAND_COL[b], width=1.5),
                             symbol='o', symbolSize=5, symbolBrush=_BAND_COL[b], symbolPen=None,
                             name=f"{g['band_names'][b]}  ({g['slope_z'][b]:+.1f}σ)")
        self._p_rat.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen(
            '#888', style=Qt.PenStyle.DashLine)), ignoreBounds=True)
        self._p_rat.enableAutoRange()
        # C matrix
        self._img_C.setImage(g['C'].T, autoLevels=False)
        self._img_C.setLevels((-1, 1))
        span = max(t[-1] - t[0], 1.0) + (1.0 if ax == 'frame number' else 0.0)
        off = t[0] - (0.5 if ax == 'frame number' else 0.0)
        self._img_C.setRect(off, off, span, span)
        self._p_C.setLabel('bottom', ax + ' t₁'); self._p_C.setLabel('left', ax + ' t₂')
        self._p_C.autoRange()
        # z map
        z = g['zmap']
        self._img_z.setImage(z, autoLevels=False)      # axis 0 = frame (x), axis 1 = q bin (y)
        self._img_z.setLevels((-5, 5))
        self._img_z.setRect(0, 0, n, len(g['q']))
        self._p_z.setLabel('bottom', 'frame position'); self._p_z.setLabel('left', 'q bin (low → high)')
        self._p_z.autoRange()
        self._lbl.setText(
            f"E = {g['energy']:.4f} keV · {n} frames ordered by {ax} · reference: first "
            f"{g['n_ref']} · median χ²_red {g['median_chi2']:.2f} (σ × {g['sigma_scale']:.2f}) · "
            f"lag-1 C = {g['mean_lag1']:.3f} (permutation p = {g['p_lag1']:.3g}) · "
            f"{int(fl.sum())} flagged.  "
            + ('  '.join(g['messages']) if g['messages'] else 'No evidence of time evolution.'))

    def _select_good(self):
        """Keep every frame except those flagged at ANY energy (untestable groups are kept whole)."""
        if not self._res or not self._select_cb:
            return
        keep = []
        for g in self._res['groups']:
            if g.get('status') == 'ok':
                keep += [int(i) for i, ok in zip(g['indices'], g['good']) if ok]
            else:
                keep += [int(i) for i in g['indices']]
        self._select_cb(sorted(keep))
