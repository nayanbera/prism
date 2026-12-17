"""Compare several absorption (ROI vs energy) data sets in one window.

Curves come from the ROI currently chosen in the XRF tab (saved or not) and from saved files
(XRF-tab CSV exports or plain energy/signal text files).  Each curve has a colour, visibility,
scale factor and energy shift; the display can be normalised and differentiated.
"""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from .core import xrf_mca as X
from .core.absorption_io import read_absorption
from .core.crosshair import add_crosshair

_PALETTE = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2',
            '#17becf', '#7f7f7f', '#bcbd22']


class XRFCompareDialog(QDialog):
    def __init__(self, get_current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Compare absorption data')
        self.resize(1150, 650)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self._get_current = get_current      # callable -> {'E' (keV), 'y', 'label'} or None
        self._curves: list[dict] = []
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QHBoxLayout(self)
        left = QVBoxLayout()
        self._btn_cur = QPushButton('Add current ROI')
        self._btn_cur.setToolTip('Snapshot of the ROI chosen in the XRF tab (no need to save it '
                                 'first). Changing the XRF tab later does not alter the snapshot.')
        self._btn_cur.clicked.connect(self._add_current_clicked)
        self._btn_files = QPushButton('Load saved data…')
        self._btn_files.setToolTip('CSV files exported from the XRF tab (one curve per ROI) or '
                                   'text files with energy (keV or eV) in column 1 and the signal '
                                   'in column 2.')
        self._btn_files.clicked.connect(self._load_files_clicked)
        left.addWidget(self._btn_cur)
        left.addWidget(self._btn_files)
        self._list = QListWidget()
        self._list.setMinimumWidth(260)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.currentRowChanged.connect(self._on_select)
        self._list.itemDoubleClicked.connect(lambda it: self._list.editItem(it))
        self._list.setToolTip('Tick to show; double-click to rename.')
        left.addWidget(self._list, 1)
        f = QFormLayout()
        self._spin_scale = QDoubleSpinBox()
        self._spin_scale.setDecimals(6)
        self._spin_scale.setRange(1e-12, 1e12)
        self._spin_scale.setValue(1.0)
        self._spin_scale.valueChanged.connect(self._on_curve_param)
        self._spin_dE = QDoubleSpinBox()
        self._spin_dE.setDecimals(2)
        self._spin_dE.setRange(-1000.0, 1000.0)
        self._spin_dE.setSuffix(' eV')
        self._spin_dE.setToolTip('Shift the energy axis of the selected curve (calibration offset '
                                 'between measurements).')
        self._spin_dE.valueChanged.connect(self._on_curve_param)
        f.addRow('scale ×', self._spin_scale)
        f.addRow('energy shift', self._spin_dE)
        left.addLayout(f)
        self._lbl_info = QLabel('')
        self._lbl_info.setWordWrap(True)
        self._lbl_info.setStyleSheet('font-size: 11px; color: #666666;')
        left.addWidget(self._lbl_info)
        row = QHBoxLayout()
        b = QPushButton('Remove')
        b.clicked.connect(self._remove)
        c = QPushButton('Clear all')
        c.clicked.connect(self._clear)
        row.addWidget(b)
        row.addWidget(c)
        left.addLayout(row)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(340)

        right = QVBoxLayout()
        opts = QHBoxLayout()
        self._cmb_norm = QComboBox()
        self._cmb_norm.addItems(['no normalisation', 'maximum = 1', 'minimum = 0, maximum = 1'])
        self._cmb_norm.setToolTip('Applied to each curve after scale, before smoothing/derivative.')
        self._cmb_mode = QComboBox()
        self._cmb_mode.addItems(['absorbance (signal)', '1st derivative  d/dE',
                                 '2nd derivative  d²/dE²'])
        self._sp_smooth = QSpinBox()
        self._sp_smooth.setRange(1, 101)
        self._sp_smooth.setValue(1)
        self._sp_smooth.setPrefix('smooth ')
        self._sp_smooth.setSuffix(' pts')
        self._sp_smooth.setToolTip('Savitzky–Golay window (quadratic); 1 = none. Derivatives are '
                                   'taken after smoothing.')
        self._chk_raw = QCheckBox('show unsmoothed')
        self._chk_raw.setChecked(False)
        self._chk_lx, self._chk_ly = QCheckBox('log x'), QCheckBox('log y')
        for w in (self._cmb_norm, self._cmb_mode):
            opts.addWidget(w)
            w.currentIndexChanged.connect(self._on_mode)
        opts.addWidget(self._sp_smooth)
        opts.addWidget(self._chk_raw)
        opts.addStretch(1)
        opts.addWidget(self._chk_lx)
        opts.addWidget(self._chk_ly)
        for w in (self._sp_smooth,):
            w.valueChanged.connect(self._draw)
        for w in (self._chk_raw, self._chk_lx, self._chk_ly):
            w.toggled.connect(self._draw)
        right.addLayout(opts)
        self._pw = pg.PlotWidget()
        self._pw.setLabel('bottom', 'Energy (keV)')
        self._pw.showGrid(x=True, y=True, alpha=0.2)
        self._pw.addLegend(offset=(10, 10))
        self._coord = QLabel('')
        self._coord.setStyleSheet('font-size: 11px; color: #666666;')
        self._ch = add_crosshair(self._pw, label=self._coord)
        right.addWidget(self._pw, 1)
        right.addWidget(self._coord)
        outer.addWidget(lw)
        outer.addLayout(right, 1)

    # ── adding curves ─────────────────────────────────────────────────────────
    def add_curve(self, name: str, E, y, source: str = '', note: str = '') -> dict:
        c = dict(name=name, E=np.asarray(E, float), y=np.asarray(y, float), source=source,
                 note=note, scale=1.0, dE=0.0, visible=True,
                 color=_PALETTE[len(self._curves) % len(_PALETTE)])
        self._curves.append(c)
        it = QListWidgetItem(name)
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
        it.setCheckState(Qt.CheckState.Checked)
        pm = QPixmap(14, 14)
        pm.fill(QColor(c['color']))
        it.setIcon(QIcon(pm))
        self._list.blockSignals(True)
        self._list.addItem(it)
        self._list.blockSignals(False)
        self._list.setCurrentRow(self._list.count() - 1)
        self._draw()
        return c

    def add_current(self, name: str | None = None) -> dict | None:
        r = self._get_current() if self._get_current else None
        if not r:
            return None
        name = name or r.get('label') or f'current ({time.strftime("%H:%M:%S")})'
        return self.add_curve(name, r['E'], r['y'], source='XRF tab (not saved)',
                              note='snapshot of the XRF tab')

    def add_file(self, path: str) -> list[dict]:
        return [self.add_curve(c['name'], c['E'], c['y'], c['source'], c['note'])
                for c in read_absorption(path)]

    def _add_current_clicked(self):
        r = self._get_current() if self._get_current else None
        if not r:
            QMessageBox.information(self, 'Compare absorption data',
                                    'Open a folder in the XRF tab and define an ROI first.')
            return
        default = r.get('label') or 'current ROI'
        default = default.split(';')[0].replace('MCA ', '', 1).strip(' (') or 'current ROI'
        name, ok = QInputDialog.getText(self, 'Name this curve', 'Name:', text=default)
        if ok:
            self.add_current(name.strip() or default)

    def _load_files_clicked(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Load saved absorption data', '',
            'Data (*.csv *.txt *.dat *.xmu *.nor);;All files (*)')
        bad = []
        for p in paths:
            try:
                self.add_file(p)
            except Exception as ex:
                bad.append(f'{p.split("/")[-1]}: {ex}')
        if bad:
            QMessageBox.warning(self, 'Load error', '\n'.join(bad))

    # ── list handling ─────────────────────────────────────────────────────────
    def _on_item_changed(self, it):
        i = self._list.row(it)
        if 0 <= i < len(self._curves):
            self._curves[i]['visible'] = it.checkState() == Qt.CheckState.Checked
            self._curves[i]['name'] = it.text()
            self._draw()

    def _on_select(self, i):
        if 0 <= i < len(self._curves):
            c = self._curves[i]
            for w, v in ((self._spin_scale, c['scale']), (self._spin_dE, c['dE'])):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self._lbl_info.setText(f"{c['source'] or '—'}\n{len(c['E'])} points, "
                                   f"{c['E'].min():.4f}–{c['E'].max():.4f} keV\n{c['note']}")
        else:
            self._lbl_info.setText('')

    def _on_curve_param(self, *_):
        i = self._list.currentRow()
        if 0 <= i < len(self._curves):
            self._curves[i]['scale'] = self._spin_scale.value()
            self._curves[i]['dE'] = self._spin_dE.value()
            self._draw()

    def _remove(self):
        i = self._list.currentRow()
        if 0 <= i < len(self._curves):
            del self._curves[i]
            self._list.blockSignals(True)
            self._list.takeItem(i)
            self._list.blockSignals(False)
            self._draw()

    def _clear(self):
        self._curves.clear()
        self._list.blockSignals(True)
        self._list.clear()
        self._list.blockSignals(False)
        self._draw()

    # ── plotting ──────────────────────────────────────────────────────────────
    def _on_mode(self, *_):
        d = self._cmb_mode.currentIndex() > 0
        if d and self._sp_smooth.value() == 1:                   # derivatives need smoothing
            self._sp_smooth.blockSignals(True)
            self._sp_smooth.setValue(5)
            self._sp_smooth.blockSignals(False)
        self._draw()

    def prepared(self, c: dict, smooth: int | None = None):
        """(E keV, display values) of curve ``c`` after shift, scale, normalisation, smoothing and
        differentiation, as currently selected."""
        E = c['E'] + c['dE'] / 1000.0
        y = c['y'] * c['scale']
        norm = self._cmb_norm.currentIndex()
        fin = y[np.isfinite(y)]
        if norm and fin.size:
            lo, hi = (float(fin.min()), float(fin.max())) if norm == 2 else (0.0, float(fin.max()))
            if hi > lo:
                y = (y - lo) / (hi - lo)
        order = self._cmb_mode.currentIndex()
        sm = self._sp_smooth.value() if smooth is None else smooth
        if order == 0:
            return X.smoothed(E, y, sm)
        return X.derivative(E, y, order, sm)

    def _draw(self, *_):
        pw = self._pw
        pw.clear()
        if pw.plotItem.legend is not None:
            pw.plotItem.legend.clear()
        order = self._cmb_mode.currentIndex()
        sm = self._sp_smooth.value()
        self._chk_ly.setEnabled(order == 0)
        self._chk_raw.setEnabled(sm >= 5)
        for c in self._curves:
            if not c['visible']:
                continue
            if sm >= 5 and self._chk_raw.isChecked():
                xr, yr = self.prepared(c, smooth=1)
                if len(xr):
                    pw.plot(xr, yr, pen=pg.mkPen(QColor(c['color']).lighter(170), width=1))
            xs, ys = self.prepared(c)
            if len(xs):
                pw.plot(xs, ys, pen=pg.mkPen(c['color'], width=1.8),
                        symbol='o' if sm < 5 else None, symbolSize=3,
                        symbolBrush=c['color'], symbolPen=None, name=c['name'])
        pw.setLabel('left', ('absorbance (signal)', 'd(signal)/dE  (per keV)',
                             'd²(signal)/dE²  (per keV²)')[order])
        pw.setLogMode(x=self._chk_lx.isChecked(), y=self._chk_ly.isChecked() and order == 0)

    def curves(self) -> list[dict]:
        return self._curves
