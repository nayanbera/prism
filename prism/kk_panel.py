"""Controls for the f'/f'' tab: f'/f'' from a measured absorption edge.

Independent of any SAXS data.  Load a mu(E) scan (transmission or fluorescence)
of a reference foil or of the sample, normalise it to the tabulated f'' away from
the edge, and obtain f' by Kramers-Kronig (see ``core/kk.py`` for the method and
its limits).  ``get_state``/``set_state`` snapshot every input so a calculation
can be stored in (and restored from) the database ``core/kkdb.py``.
"""

from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from .core import kk

_SIGNALS = [
    ('Transmission  ln(I0 / I)', 'trans'),
    ('Fluorescence  If / I0',    'fluo'),
    ('μ(E) or absorbance (as is)', 'mu'),
]
# (label of column A, label of column B) per signal type
_COL_LABELS = {
    'trans': ('I0 column', 'I (transmitted) column'),
    'fluo':  ('If (fluorescence) column', 'I0 column'),
    'mu':    ('μ(E) column', '—'),
}


def _spin(lo, hi, val, step, dec=1, suffix=' eV'):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    return w


_PRESET_EDGES = [
    {'Z': 79, 'shell': 'L3', 'label': 'Au'},
    {'Z': 44, 'shell': 'K',  'label': 'Ru'},
    {'Z': 47, 'shell': 'K',  'label': 'Ag'},
    {'Z': 78, 'shell': 'L3', 'label': 'Pt'},
    {'Z': 34, 'shell': 'K',  'label': 'Se'},
    {'Z': 35, 'shell': 'K',  'label': 'Br'},
    {'Z': 38, 'shell': 'K',  'label': 'Sr'},
    {'Z': 30, 'shell': 'K',  'label': 'Zn'},
    {'Z': 29, 'shell': 'K',  'label': 'Cu'},
    {'Z': 26, 'shell': 'K',  'label': 'Fe'},
]


class KKPanel(QWidget):
    result_changed = pyqtSignal(object)          # KKResult or None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._elements: list[dict] = [dict(p) for p in _PRESET_EDGES]
        self._data: np.ndarray | None = None
        self._names: list[str] = []
        self._path = ''
        self._result: kk.KKResult | None = None
        self._plot_items: list = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._compute)
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        box = QGroupBox("f′/f″ from measured μ(E)  (Kramers–Kronig)")
        box.setToolTip(
            "Estimate f' and f'' near an absorption edge from a measured\n"
            "transmission or fluorescence scan.  Recommended scan range:\n"
            "≥ 200 eV below and ≥ 500 eV above the edge, ≤ 1–2 eV steps\n"
            "within ±30 eV of the edge.")
        bl = QVBoxLayout(box)

        form = QFormLayout()
        self._combo_elem = QComboBox()
        self._combo_elem.currentIndexChanged.connect(self._on_elem_changed)
        form.addRow('Element / edge', self._combo_elem)

        row = QHBoxLayout()
        self._btn_load = QPushButton('Load μ(E) file…')
        self._btn_load.clicked.connect(self._load_file)
        self._lbl_file = QLabel('(no file)')
        self._lbl_file.setStyleSheet('color: #888888; font-size: 11px;')
        row.addWidget(self._btn_load)
        row.addWidget(self._lbl_file, 1)
        form.addRow(row)

        self._combo_sig = QComboBox()
        for lbl, _ in _SIGNALS:
            self._combo_sig.addItem(lbl)
        self._combo_sig.currentIndexChanged.connect(self._on_signal_changed)
        form.addRow('Signal', self._combo_sig)
        self._combo_e = QComboBox()
        self._combo_a = QComboBox()
        self._combo_b = QComboBox()
        self._lbl_a = QLabel('')
        self._lbl_b = QLabel('')
        form.addRow('Energy column', self._combo_e)
        form.addRow(self._lbl_a, self._combo_a)
        form.addRow(self._lbl_b, self._combo_b)
        self._combo_units = QComboBox()
        self._combo_units.addItems(['eV', 'keV'])
        form.addRow('Energy units', self._combo_units)
        for c in (self._combo_e, self._combo_a, self._combo_b, self._combo_units):
            c.currentIndexChanged.connect(self._schedule)

        shift_row = QHBoxLayout()
        self._spin_dE = _spin(-200.0, 200.0, 0.0, 0.1, 2)
        self._spin_dE.setToolTip(
            'Added to the measured energies (monochromator calibration).\n'
            'Use a simultaneously measured reference foil to determine it.')
        self._btn_suggest = QPushButton('Suggest (foil)')
        self._btn_suggest.setToolTip(
            'Shift that puts the steepest rise of this scan on the tabulated edge\n'
            'energy.  Only valid for a REFERENCE FOIL — for a sample with a\n'
            'chemical shift it would remove the shift you want to keep.')
        self._btn_suggest.clicked.connect(self._suggest_shift)
        shift_row.addWidget(self._spin_dE, 1)
        shift_row.addWidget(self._btn_suggest)
        form.addRow('Energy shift ΔE', shift_row)

        # normalisation windows (relative to the edge)
        self._pre_lo  = _spin(-5000, 0, -400, 10)
        self._pre_hi  = _spin(-5000, 0, -100, 10)
        self._post_lo = _spin(0, 8000, 600, 10)
        self._post_hi = _spin(0, 8000, 1200, 10)
        for w in (self._pre_lo, self._pre_hi, self._post_lo, self._post_hi):
            w.valueChanged.connect(self._schedule)
        prow = QHBoxLayout(); prow.addWidget(self._pre_lo); prow.addWidget(QLabel('to')); prow.addWidget(self._pre_hi)
        qrow = QHBoxLayout(); qrow.addWidget(self._post_lo); qrow.addWidget(QLabel('to')); qrow.addWidget(self._post_hi)
        form.addRow('Pre-edge window', prow)
        form.addRow('Post-edge window', qrow)
        self._btn_auto = QPushButton('Auto windows')
        self._btn_auto.setToolTip(
            'Windows (relative to the edge) used to scale the data to the tabulated f\'\'.\n'
            'Choose regions that are smooth and far from the edge/EXAFS.')
        self._btn_auto.clicked.connect(self._auto_windows_clicked)
        form.addRow('', self._btn_auto)

        self._combo_base = QComboBox()
        self._combo_base.addItems(['scale only', 'scale + offset', 'scale + offset + slope'])
        self._combo_base.setCurrentIndex(1)
        self._combo_base.setToolTip('Background model for E·μ: a·f″ + b + c·E')
        self._combo_base.currentIndexChanged.connect(self._schedule)
        form.addRow('Background', self._combo_base)
        self._spin_taper = _spin(0, 200, 15, 5, 0)
        self._spin_taper.setToolTip('Width over which the measured f″ is faded back to the\n'
                                    'table at each end of the scan (not trustworthy there).')
        self._spin_smooth = QSpinBox()
        self._spin_smooth.setRange(1, 99)
        self._spin_smooth.setSingleStep(2)
        self._spin_smooth.setValue(1)
        self._spin_smooth.setToolTip('Savitzky–Golay window (points, odd ≥ 5) applied to μ.\n'
                                     '1 = off.  Keep it well below the edge width.')
        self._spin_zone = _spin(0, 300, 50, 10, 0)
        self._spin_zone.setToolTip(
            "Half-width of the zone around the edge where the tabulated f' is NOT used\n"
            "(the Chantler f' and f'' are inconsistent there by ~0.5–1.5 e).\n"
            "0 = use the table's f' everywhere.")
        for w in (self._spin_taper, self._spin_smooth, self._spin_zone):
            w.valueChanged.connect(self._schedule)
        form.addRow('Taper', self._spin_taper)
        form.addRow('Smoothing', self._spin_smooth)
        form.addRow('Edge zone', self._spin_zone)
        bl.addLayout(form)

        self._btn_export = QPushButton('Export f′/f″ table…')
        self._btn_export.clicked.connect(self._export)
        bl.addWidget(self._btn_export)

        # results / warnings first (most important), then the diagnostic plot
        self._lbl_info = QLabel('')
        self._lbl_info.setWordWrap(True)
        self._lbl_info.setTextFormat(pg.QtCore.Qt.TextFormat.RichText)
        self._lbl_info.setStyleSheet('font-size: 11px;')
        bl.addWidget(self._lbl_info)

        # diagnostic plot: normalised measurement vs tabulated f''
        self._pw = pg.PlotWidget(title="Normalisation check  (f″, e)")
        self._pw.setLabel('bottom', 'E − E_edge (eV)')
        self._pw.setLabel('left', "f''")
        self._pw.addLegend(offset=(5, 5))
        self._pw.setMinimumHeight(190)
        bl.addWidget(self._pw)

        lay.addWidget(box)
        lay.addStretch(1)
        self._on_signal_changed()
        self._populate_elements()
        self._update_buttons()

    # ── public API ────────────────────────────────────────────────────────────
    def _populate_elements(self, select=None):
        self._combo_elem.blockSignals(True)
        self._combo_elem.clear()
        for e in self._elements:
            edge = kk.edge_energy_eV(e['Z'], e['shell'])
            self._combo_elem.addItem(
                f"{e['label']} — {e['shell']} ({edge / 1000:.4f} keV)")
        if select is not None:
            i = next((k for k, e in enumerate(self._elements)
                      if (e['Z'], e['shell']) == tuple(select)), -1)
            if i >= 0:
                self._combo_elem.setCurrentIndex(i)
        self._combo_elem.blockSignals(False)

    def select_edge(self, Z: int, shell: str):
        """Select an edge (adding it to the list if it is not a preset)."""
        if not any(e['Z'] == Z and e['shell'] == shell for e in self._elements):
            try:
                import xraydb
                sym = xraydb.atomic_symbol(Z)
            except Exception:
                sym = f'Z{Z}'
            self._elements.append({'Z': Z, 'shell': shell, 'label': sym})
        self._populate_elements(select=(Z, shell))
        self._on_elem_changed()

    def selected_edge(self) -> tuple[int, str] | None:
        e = self._elem()
        return (e['Z'], e['shell']) if e else None

    # ── state snapshot (for the database) ─────────────────────────────────────
    def get_state(self) -> dict | None:
        e = self._elem()
        if self._data is None or e is None:
            return None
        return {
            'Z': e['Z'], 'shell': e['shell'], 'element': e['label'],
            'path': self._path, 'names': list(self._names), 'data': self._data,
            'signal': self._combo_sig.currentIndex(),
            'col_e': self._combo_e.currentIndex(), 'col_a': self._combo_a.currentIndex(),
            'col_b': self._combo_b.currentIndex(), 'units': self._combo_units.currentIndex(),
            'dE': self._spin_dE.value(),
            'pre': [self._pre_lo.value(), self._pre_hi.value()],
            'post': [self._post_lo.value(), self._post_hi.value()],
            'baseline': self._combo_base.currentIndex(), 'taper': self._spin_taper.value(),
            'smooth': self._spin_smooth.value(), 'zone': self._spin_zone.value(),
        }

    def set_state(self, st: dict):
        """Restore a snapshot from get_state() and recompute."""
        self._timer.stop()
        self.select_edge(int(st['Z']), st['shell'])
        self._timer.stop()
        data = np.asarray(st['data'], dtype=float)
        self._data, self._names, self._path = data, list(st['names']), st.get('path', '')
        self._lbl_file.setText(f"{self._path}  ({data.shape[0]} pts)")
        for combo, key in ((self._combo_e, 'col_e'), (self._combo_a, 'col_a'),
                           (self._combo_b, 'col_b')):
            self._fill_cols(combo, st[key])
        widgets = [(self._combo_sig, st['signal']), (self._combo_units, st['units']),
                   (self._combo_base, st['baseline'])]
        spins = [(self._spin_dE, st['dE']), (self._pre_lo, st['pre'][0]),
                 (self._pre_hi, st['pre'][1]), (self._post_lo, st['post'][0]),
                 (self._post_hi, st['post'][1]), (self._spin_taper, st['taper']),
                 (self._spin_smooth, st['smooth']), (self._spin_zone, st['zone'])]
        for w, v in widgets:
            w.blockSignals(True); w.setCurrentIndex(int(v)); w.blockSignals(False)
        for w, v in spins:
            w.blockSignals(True); w.setValue(v); w.blockSignals(False)
        self._on_signal_changed()
        self._timer.stop()
        self._update_buttons()
        self._compute()

    def current_result(self):
        return self._result

    # ── helpers ───────────────────────────────────────────────────────────────
    def _elem(self) -> dict | None:
        i = self._combo_elem.currentIndex()
        return self._elements[i] if 0 <= i < len(self._elements) else None

    def _sig_key(self) -> str:
        return _SIGNALS[self._combo_sig.currentIndex()][1]

    def _fill_cols(self, combo, default):
        combo.blockSignals(True)
        combo.clear()
        for i, n in enumerate(self._names):
            combo.addItem(f'{i + 1}: {n}', i)
        if 0 <= default < combo.count():
            combo.setCurrentIndex(default)
        combo.blockSignals(False)

    def _on_signal_changed(self, *_):
        a, b = _COL_LABELS[self._sig_key()]
        self._lbl_a.setText(a)
        self._lbl_b.setText(b)
        self._combo_b.setEnabled(self._sig_key() != 'mu')
        self._schedule()

    def _on_elem_changed(self, *_):
        self._auto_windows()
        self._schedule()

    def _schedule(self, *_):
        if self._data is not None:
            self._timer.start()

    def _update_buttons(self):
        self._btn_export.setEnabled(self._result is not None)
        self._btn_suggest.setEnabled(self._data is not None and self._elem() is not None)

    def _energy_mu(self) -> tuple[np.ndarray, np.ndarray]:
        d = self._data
        ie, ia, ib = (self._combo_e.currentData(), self._combo_a.currentData(),
                      self._combo_b.currentData())
        if None in (ie, ia) or (self._sig_key() != 'mu' and ib is None):
            raise ValueError('choose the data columns')
        E = d[:, ie].astype(float)
        if self._combo_units.currentText() == 'keV':
            E = E * 1000.0
        key = self._sig_key()
        if key == 'trans':
            mu = kk.mu_from_transmission(d[:, ia], d[:, ib])
        elif key == 'fluo':
            mu = kk.mu_from_fluorescence(d[:, ia], d[:, ib])
        else:
            mu = d[:, ia].astype(float)
        return E, mu

    # ── actions ───────────────────────────────────────────────────────────────
    def _load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load μ(E) scan', '', 'Text data (*.dat *.txt *.csv *.xmu *.nor);;All files (*)')
        if not path:
            return
        try:
            data, names = kk.read_columns(path)
        except Exception as e:
            QMessageBox.warning(self, 'Load error', f'{os.path.basename(path)}:\n{e}')
            return
        if data.shape[1] < 2:
            QMessageBox.warning(self, 'Load error', 'Need at least 2 columns (energy, signal).')
            return
        self.load_array(data, names, os.path.basename(path))

    def load_array(self, data: np.ndarray, names: list[str], label: str = ''):
        """Install scan data (also used by tests / scripts)."""
        self._data, self._names, self._path = data, names, label
        self._lbl_file.setText(f'{label}  ({data.shape[0]} pts)')
        ncol = data.shape[1]
        self._fill_cols(self._combo_e, 0)
        self._fill_cols(self._combo_a, 1)
        self._fill_cols(self._combo_b, 2 if ncol > 2 else 1)
        if ncol == 2:
            self._combo_sig.setCurrentIndex(2)            # μ as is
        # guess energy units from the magnitude
        self._combo_units.blockSignals(True)
        self._combo_units.setCurrentText('keV' if np.nanmedian(data[:, 0]) < 200 else 'eV')
        self._combo_units.blockSignals(False)
        self._auto_windows()
        self._update_buttons()
        self._compute()

    def _auto_windows_clicked(self):
        self._auto_windows()
        self._schedule()

    def _auto_windows(self):
        e = self._elem()
        if self._data is None or e is None:
            return
        try:
            E, mu = self._energy_mu()
        except Exception:
            return
        edge = kk.edge_energy_eV(e['Z'], e.get('shell', ''))
        ok = np.isfinite(E)
        if edge <= 0 or not ok.any():
            return
        w = kk.default_windows(E[ok] + self._spin_dE.value(), edge)
        for spin, val in ((self._pre_lo, w['pre'][0]), (self._pre_hi, w['pre'][1]),
                          (self._post_lo, w['post'][0]), (self._post_hi, w['post'][1])):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

    def _suggest_shift(self):
        e = self._elem()
        if e is None or self._data is None:
            return
        try:
            E, mu = self._energy_mu()
            shift = kk.suggest_energy_shift(E, mu, e['Z'], e.get('shell', ''))
        except Exception as ex:
            self._lbl_info.setText(f'<span style="color:#e57373">Cannot suggest a shift: {ex}</span>')
            return
        if not np.isfinite(shift):
            self._lbl_info.setText(
                '<span style="color:#ffb74d">Could not locate the edge within ±50 eV of the '
                'tabulated energy — enter ΔE by hand.</span>')
            return
        self._spin_dE.setValue(round(shift, 2))      # triggers recompute
        self._lbl_info.setText(
            f'Suggested ΔE = {shift:+.2f} eV (steepest rise → tabulated edge). '
            'Only valid for a reference foil.')

    def _compute(self):
        e = self._elem()
        self._result = None
        if self._data is None or e is None:
            self._finish_compute(None, 'Load a μ(E) file to begin.')
            return
        try:
            E, mu = self._energy_mu()
            base = ('scale', 'offset', 'linear')[self._combo_base.currentIndex()]
            res = kk.estimate(
                E, mu, e['Z'], e.get('shell', ''),
                dE_eV=self._spin_dE.value(),
                pre_win=(self._pre_lo.value(), self._pre_hi.value()),
                post_win=(self._post_lo.value(), self._post_hi.value()),
                baseline=base,
                taper_eV=self._spin_taper.value(),
                smooth_pts=self._spin_smooth.value(),
                edge_zone_eV=self._spin_zone.value(),
                source=self._path)
        except Exception as ex:
            self._finish_compute(None, str(ex))
            return
        self._result = res
        self._finish_compute(res, '')

    def _finish_compute(self, res, error: str):
        self._update_plot(res)
        self._update_buttons()
        if res is None:
            self._lbl_info.setText(
                f'<span style="color:#e57373">{error}</span>' if error and self._data is not None
                else error)
            self.result_changed.emit(None)
            return
        # f' extremum near the edge, for a quick sanity check
        Ed = np.linspace(res.edge_eV - 40, res.edge_eV + 60, 400)
        fp, fpp = res.evaluate(Ed)
        i = int(np.argmin(fp))
        lo, hi = res.usable_range_eV
        lines = [
            f"scale a = {res.scale:.4g},  offset = {res.offset:.4g}"
            + (f",  slope = {res.slope:.4g}" if res.baseline == 'linear' else ''),
            f"window misfit (rms): pre {res.rms_pre:.3f} e ({res.n_pre} pts),  "
            f"post {res.rms_post:.3f} e ({res.n_post} pts)",
            f"f′ minimum: {fp[i]:.2f} e at {Ed[i] / 1000:.4f} keV "
            f"({Ed[i] - res.edge_eV:+.1f} eV from tabulated edge)",
            f"usable range: {lo / 1000:.4f}–{hi / 1000:.4f} keV",
        ]
        html = '<br>'.join(lines)
        for level, text in res.warnings:
            col = '#e57373' if level == 'error' else '#ffb74d'
            html += f'<br><span style="color:{col}">⚠ {text}</span>'
        self._lbl_info.setText(html)
        self.result_changed.emit(res)

    def _update_plot(self, res):
        for it in self._plot_items:
            self._pw.removeItem(it)
        self._plot_items.clear()
        try:
            self._pw.getPlotItem().legend.clear()
        except Exception:
            pass
        if res is None:
            return
        x = res.nodes_eV - res.edge_eV
        c1 = self._pw.plot(x, res.fpp_tab, pen=pg.mkPen('#42A5F5', width=1.5),
                           name='tabulated')
        c2 = self._pw.plot(x, res.fpp_meas, pen=None, symbol='o', symbolSize=3,
                           symbolBrush='#FFA726', symbolPen=None, name='measured (scaled)')
        self._plot_items += [c1, c2]
        for (lo, hi), col in ((res.windows['pre'], (102, 187, 106, 50)),
                              (res.windows['post'], (102, 187, 106, 50))):
            r = pg.LinearRegionItem(values=(min(lo, hi), max(lo, hi)), movable=False,
                                    brush=pg.mkBrush(*col))
            r.setZValue(-10)
            self._pw.addItem(r)
            self._plot_items.append(r)
        self._pw.enableAutoRange()

    def _export(self):
        res = self._result
        if res is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export f'/f'' table", 'fprime_fdoubleprime_KK.dat', 'Text (*.dat *.txt)')
        if not path:
            return
        E = res.nodes_eV
        fp, fpp = res.evaluate(E)
        fp_t, fpp_t = kk.tabulated(res.Z, E)
        hdr = (f"Kramers-Kronig f'/f'' from measured mu(E)\n"
               f"source: {res.source}\n"
               f"Z={res.Z} shell={res.shell} tabulated_edge_eV={res.edge_eV:.2f} dE_eV={res.dE_eV:.3f}\n"
               f"baseline={res.baseline} scale={res.scale:.6g} offset={res.offset:.6g} "
               f"slope={res.slope:.6g}\n"
               f"windows_rel_edge_eV pre={res.windows['pre']} post={res.windows['post']} "
               f"taper_eV={res.taper_eV} edge_zone_eV={res.edge_zone_eV}\n"
               f"usable_range_eV={res.usable_range_eV[0]:.1f}..{res.usable_range_eV[1]:.1f}\n"
               "E_eV  fp_KK  fpp_KK  fp_tab  fpp_tab")
        try:
            np.savetxt(path, np.column_stack([E, fp, fpp, fp_t, fpp_t]), header=hdr,
                       fmt='%.4f %.5f %.5f %.5f %.5f')
        except OSError as ex:
            QMessageBox.warning(self, 'Export error', str(ex))
