"""Compare q-decomposed partials of several systems in one window.

Systems come from the decomposition just run (even if it has not been saved) and from
saved partial files; each has a colour, a visibility tick and an optional scale factor.
"""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from .core.crosshair import add_crosshair
from .core.partials_io import read_partials

_PALETTE = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2',
            '#17becf', '#7f7f7f', '#bcbd22']
_PARTIALS = (('I_MM', 'I_MM  (cm⁻¹)'), ('I_RM', 'I_RM  (cm⁻¹)'), ('I_RR', 'I_RR  (cm⁻¹)'))


class CompareSystemsDialog(QDialog):
    def __init__(self, get_current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Compare q-decomposed systems')
        self.resize(1250, 640)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self._get_current = get_current          # callable -> result dict of the tab-3 run, or None
        self._systems: list[dict] = []
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QHBoxLayout(self)
        left = QVBoxLayout()
        self._btn_cur = QPushButton('Add current decomposition')
        self._btn_cur.setToolTip('Snapshot of the decomposition just run in tab 3 (it does not '
                                 'have to be saved). Later runs do not change the snapshot.')
        self._btn_cur.clicked.connect(self._add_current_clicked)
        self._btn_files = QPushButton('Load partial files…')
        self._btn_files.setToolTip('Files saved by the Export tab (q, I_MM, σ, I_RM, σ, I_RR, σ) '
                                   'or reference files (q, I_MM, I_RM, I_RR).')
        self._btn_files.clicked.connect(self._load_files_clicked)
        left.addWidget(self._btn_cur)
        left.addWidget(self._btn_files)
        self._list = QListWidget()
        self._list.setMinimumWidth(260)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.currentRowChanged.connect(self._on_select)
        self._list.setToolTip('Tick to show; double-click to rename.')
        self._list.itemDoubleClicked.connect(lambda it: self._list.editItem(it))
        left.addWidget(self._list, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel('scale ×'))
        self._spin_scale = QDoubleSpinBox()
        self._spin_scale.setDecimals(6)
        self._spin_scale.setRange(1e-9, 1e9)
        self._spin_scale.setValue(1.0)
        self._spin_scale.setToolTip('Multiply the selected system (e.g. to normalise concentrations).')
        self._spin_scale.valueChanged.connect(self._on_scale)
        row.addWidget(self._spin_scale, 1)
        left.addLayout(row)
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
        self._chk_lx, self._chk_ly = QCheckBox('log q'), QCheckBox('log I')
        self._chk_lx.setChecked(True)
        self._chk_ly.setChecked(True)
        self._chk_ly.setToolTip('Negative values are drawn as |I| with a dashed line.')
        self._chk_part = {}
        opts.addWidget(self._chk_lx)
        opts.addWidget(self._chk_ly)
        opts.addSpacing(20)
        opts.addWidget(QLabel('show:'))
        for key, _ in _PARTIALS:
            cb = QCheckBox(key)
            cb.setChecked(True)
            cb.toggled.connect(self._show_partials)
            self._chk_part[key] = cb
            opts.addWidget(cb)
        opts.addStretch(1)
        right.addLayout(opts)
        self._split = QSplitter(Qt.Orientation.Horizontal)
        self._pw = {}
        self._coord = QLabel('')
        self._coord.setStyleSheet('font-size: 11px; color: #666666;')
        self._ch = []
        first = None
        for key, label in _PARTIALS:
            pw = pg.PlotWidget(title=key)
            pw.setLabel('bottom', 'q (Å⁻¹)')
            pw.setLabel('left', label)
            pw.showGrid(x=True, y=True, alpha=0.2)
            pw.addLegend(offset=(5, 5))
            if first is None:
                first = pw
            else:
                pw.setXLink(first)
            self._ch.append(add_crosshair(pw, label=self._coord))
            self._pw[key] = pw
            self._split.addWidget(pw)
        right.addWidget(self._split, 1)
        right.addWidget(self._coord)
        outer.addWidget(lw)
        outer.addLayout(right, 1)
        for cb in (self._chk_lx, self._chk_ly):
            cb.toggled.connect(self._draw)

    # ── adding systems ────────────────────────────────────────────────────────
    def add_system(self, name: str, d: dict, source: str = '') -> dict:
        s = {k: np.array(d[k], dtype=float) for k in
             ('q', 'I_MM', 'I_RM', 'I_RR', 's_MM', 's_RM', 's_RR')}
        s.update(name=name, source=source or d.get('source', ''), scale=1.0, visible=True,
                 color=_PALETTE[len(self._systems) % len(_PALETTE)],
                 has_sigma=bool(d.get('has_sigma', True)))
        self._systems.append(s)
        it = QListWidgetItem(self._label(s))
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
        it.setCheckState(Qt.CheckState.Checked)
        it.setIcon(self._swatch(s['color']))
        self._list.blockSignals(True)
        self._list.addItem(it)
        self._list.blockSignals(False)
        self._list.setCurrentRow(self._list.count() - 1)
        self._draw()
        return s

    def add_current(self, name: str | None = None) -> dict | None:
        r = self._get_current() if self._get_current else None
        if not r:
            return None
        name = name or f'current decomposition ({time.strftime("%H:%M:%S")})'
        dup = self._duplicate_of(r)
        if dup:
            QMessageBox.warning(
                self, 'Same data as an existing system',
                f'The current decomposition is identical to "{dup}" already in the list, so '
                'it would draw exactly on top of it. Run the decomposition again with the '
                'data/options you want to compare (check the status line in tab 3), then add it.')
            return None
        d = {k: r.get(k, np.zeros_like(r['q'])) for k in
             ('q', 'I_MM', 'I_RM', 'I_RR', 's_MM', 's_RM', 's_RR')}
        src = r.get('source') or {}
        files = src.get('files') or []
        desc = f"tab 3 run {src.get('run_at', '?')}, {len(src.get('energies') or [])} energies"
        if files:
            desc += '\n' + '\n'.join(files[:3]) + (f'\n… +{len(files) - 3} more' if len(files) > 3 else '')
        return self.add_system(name, d, source=desc)

    def _duplicate_of(self, r: dict) -> str | None:
        for s in self._systems:
            if (len(s['q']) == len(r['q']) and np.array_equal(s['I_MM'], r['I_MM'])
                    and np.array_equal(s['I_RR'], r['I_RR'])):
                return s['name']
        return None

    def add_file(self, path: str) -> dict:
        d = read_partials(path)
        return self.add_system(d['name'], d, source=path)

    def _add_current_clicked(self):
        if not (self._get_current and self._get_current()):
            QMessageBox.information(self, 'Compare systems',
                                    'Run a decomposition in tab 3 first.')
            return
        default = f'current decomposition ({time.strftime("%H:%M:%S")})'
        name, ok = QInputDialog.getText(self, 'Name this system', 'Name:', text=default)
        if ok:
            self.add_current(name.strip() or default)

    def _load_files_clicked(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Load q-decomposed partial files', '',
            'Partials (*.txt *.dat *.csv);;All files (*)')
        bad = []
        for p in paths:
            try:
                self.add_file(p)
            except Exception as ex:
                bad.append(f'{p.split("/")[-1]}: {ex}')
        if bad:
            QMessageBox.warning(self, 'Load error', '\n'.join(bad))

    # ── list handling ─────────────────────────────────────────────────────────
    @staticmethod
    def _swatch(color: str) -> QIcon:
        pm = QPixmap(14, 14)
        pm.fill(QColor(color))
        return QIcon(pm)

    @staticmethod
    def _label(s: dict) -> str:
        return s['name']

    def _on_item_changed(self, it):
        i = self._list.row(it)
        if 0 <= i < len(self._systems):
            s = self._systems[i]
            s['visible'] = it.checkState() == Qt.CheckState.Checked
            if it.text() != s['name']:
                s['name'] = it.text()
            self._draw()

    def _on_select(self, i):
        if 0 <= i < len(self._systems):
            s = self._systems[i]
            self._spin_scale.blockSignals(True)
            self._spin_scale.setValue(s['scale'])
            self._spin_scale.blockSignals(False)
            q = s['q']
            self._lbl_info.setText(
                f"{s['source'] or '—'}\n{len(q)} points, q = {q.min():.4g}–{q.max():.4g} Å⁻¹"
                + ('' if s['has_sigma'] else '\n(no σ in this file)'))
        else:
            self._lbl_info.setText('')

    def _on_scale(self, v):
        i = self._list.currentRow()
        if 0 <= i < len(self._systems):
            self._systems[i]['scale'] = float(v)
            self._draw()

    def _remove(self):
        i = self._list.currentRow()
        if 0 <= i < len(self._systems):
            del self._systems[i]
            self._list.blockSignals(True)
            self._list.takeItem(i)
            self._list.blockSignals(False)
            self._draw()

    def _clear(self):
        self._systems.clear()
        self._list.blockSignals(True)
        self._list.clear()
        self._list.blockSignals(False)
        self._draw()

    # ── plotting ──────────────────────────────────────────────────────────────
    def _show_partials(self, *_):
        for key, cb in self._chk_part.items():
            self._pw[key].setVisible(cb.isChecked())

    def _draw(self, *_):
        logx, logy = self._chk_lx.isChecked(), self._chk_ly.isChecked()
        for key, pw in self._pw.items():
            pw.clear()
            if pw.plotItem.legend is not None:
                pw.plotItem.legend.clear()
            for s in self._systems:
                if not s['visible']:
                    continue
                I = s[key] * s['scale']
                q = s['q']
                pen = pg.mkPen(s['color'], width=1.8)
                if logy:
                    pos = np.where(I > 0, I, np.nan)
                    neg = np.where(I < 0, -I, np.nan)
                    pw.plot(q, pos, pen=pen, name=s['name'], connect='finite')
                    if np.isfinite(neg).any():
                        pw.plot(q, neg, connect='finite',
                                pen=pg.mkPen(s['color'], width=1.3, style=Qt.PenStyle.DashLine))
                else:
                    pw.plot(q, I, pen=pen, name=s['name'])
            pw.setLogMode(x=logx, y=logy)
        self._show_partials()

    def systems(self) -> list[dict]:
        return self._systems
