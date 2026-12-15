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
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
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


class KKPanel(QWidget):
    result_changed = pyqtSignal(object)          # KKResult or None
    range_changed = pyqtSignal()                 # the energy range used for the calculation changed

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pinned: tuple[int, str] | None = None   # edge requested by the Data tab: always offered
        self._edges: list[dict] | None = None        # every tabulated K/L edge (built on first use)
        self._data: np.ndarray | None = None
        self._names: list[str] = []
        self._path = ''
        self._result: kk.KKResult | None = None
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
        self._combo_elem = QComboBox()                 # element (symbol, Z)
        self._combo_elem.currentIndexChanged.connect(self._on_element_picked)
        self._combo_edge = QComboBox()                 # edge of that element
        self._combo_edge.currentIndexChanged.connect(self._on_elem_changed)
        form.addRow('Element', self._combo_elem)
        form.addRow('Edge', self._combo_edge)
        self._chk_range = QCheckBox('only edges inside the data range')
        self._chk_range.setChecked(True)
        self._chk_range.setToolTip('List only the elements/edges whose tabulated edge energy lies '
                                   'within the energy range of the loaded scan.\nUntick to choose '
                                   'any element.')
        self._chk_range.toggled.connect(lambda *_: self._on_range_toggled())
        form.addRow('', self._chk_range)

        row = QHBoxLayout()
        self._btn_load = QPushButton('Load μ(E) file…')
        self._btn_load.clicked.connect(self._load_file)
        self._lbl_file = QLabel('(no file)')
        self._lbl_file.setStyleSheet('color: #888888; font-size: 11px;')
        row.addWidget(self._btn_load)
        row.addWidget(self._lbl_file, 1)
        form.addRow(row)

        rr = QHBoxLayout()
        self._rng_lo = _spin(0.0, 500.0, 0.0, 0.01, 4, ' keV')
        self._rng_hi = _spin(0.0, 500.0, 0.0, 0.01, 4, ' keV')
        for w in (self._rng_lo, self._rng_hi):
            w.setToolTip('Only data inside this energy range (after the ΔE shift) are used for the '
                         'calculation. You can also drag the shaded band in the "measured scan" plot.')
            w.valueChanged.connect(self._on_range_changed)
        self._btn_full = QPushButton('Full')
        self._btn_full.setToolTip('Use the whole scan.')
        self._btn_full.clicked.connect(self._reset_range)
        rr.addWidget(self._rng_lo, 1)
        rr.addWidget(QLabel('to'))
        rr.addWidget(self._rng_hi, 1)
        rr.addWidget(self._btn_full)
        form.addRow('Use data from', rr)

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
        self._combo_units.setToolTip('Units of the energy column IN THE FILE (guessed: values < 200 → keV).\n'
                                     'The plots always show keV; ΔE, windows and taper are always in eV.')
        form.addRow('File energy units', self._combo_units)
        for c in (self._combo_a, self._combo_b):
            c.currentIndexChanged.connect(self._schedule)
        self._combo_e.currentIndexChanged.connect(self._on_energy_col_changed)
        self._combo_units.currentIndexChanged.connect(self._on_units_changed)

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

        # results / warnings (the plots live in the tab: normalisation windows are shaded there)
        self._lbl_info = QLabel('')
        self._lbl_info.setWordWrap(True)
        self._lbl_info.setTextFormat(pg.QtCore.Qt.TextFormat.RichText)
        self._lbl_info.setStyleSheet('font-size: 11px;')
        bl.addWidget(self._lbl_info)

        lay.addWidget(box)
        lay.addStretch(1)
        self._on_signal_changed()
        self._populate_elements(select=(79, 'L3'))
        self._update_buttons()

    # ── public API ────────────────────────────────────────────────────────────
    def _all_edges(self) -> list[dict]:
        """K, L1, L2, L3 edges of every element (Z = 3..98) with 1-100 keV energies."""
        if self._edges is None:
            self._edges = []
            try:
                import xraydb
                for Z in range(3, 99):
                    sym = xraydb.atomic_symbol(Z)
                    ed = xraydb.xray_edges(Z)
                    for sh in ('K', 'L1', 'L2', 'L3'):
                        if sh in ed and 1000.0 <= ed[sh].energy <= 100000.0:
                            self._edges.append({'Z': Z, 'label': sym, 'shell': sh,
                                                'E': float(ed[sh].energy)})
            except Exception:
                pass
        return self._edges

    def _data_range_eV(self) -> tuple[float, float] | None:
        if self._data is None:
            return None
        try:
            E, _ = self._energy_mu(masked=True)
        except Exception:
            return None
        E = E[np.isfinite(E)] + self._spin_dE.value()
        return (float(E.min()), float(E.max())) if E.size else None

    def pin_edge(self, Z: int, shell: str):
        """Always offer this edge (the one the Data tab asked for), even outside the data range."""
        self._pinned = (int(Z), shell)

    def unpin_edge(self):
        self._pinned = None

    def _candidate_edges(self, keep=None) -> list[dict]:
        """Edges to offer: those inside the data range (if requested and data are loaded);
        ``keep`` = (Z, shell) is always included."""
        rng = self._data_range_eV() if self._chk_range.isChecked() else None
        out = []
        for e in self._all_edges():
            if (rng is None or rng[0] <= e['E'] <= rng[1]
                    or (e['Z'], e['shell']) in (keep, self._pinned)):
                out.append(e)
        return out

    def _populate_elements(self, select=None):
        """Rebuild the element and edge lists, keeping the current choice if it is still offered
        (or ``select`` = (Z, shell))."""
        cur = select or self.selected_edge()
        cand = self._candidate_edges(keep=tuple(select) if select else None)
        zs = []
        for e in cand:
            if e['Z'] not in zs:
                zs.append(e['Z'])
        self._cand = cand
        self._combo_elem.blockSignals(True)
        self._combo_elem.clear()
        for Z in zs:
            sym = next(e['label'] for e in cand if e['Z'] == Z)
            self._combo_elem.addItem(f'{sym}  (Z={Z})', Z)
        if cur is not None and cur[0] in zs:
            self._combo_elem.setCurrentIndex(zs.index(cur[0]))
        self._combo_elem.blockSignals(False)
        self._fill_edges(cur[1] if cur is not None else None)

    def _fill_edges(self, prefer_shell=None):
        Z = self._combo_elem.currentData()
        es = [e for e in getattr(self, '_cand', []) if e['Z'] == Z]
        self._combo_edge.blockSignals(True)
        self._combo_edge.clear()
        for e in es:
            self._combo_edge.addItem(f"{e['shell']} — {e['E'] / 1000:.4f} keV", e['shell'])
        shells = [e['shell'] for e in es]
        if prefer_shell in shells:
            self._combo_edge.setCurrentIndex(shells.index(prefer_shell))
        elif 'K' in shells:
            self._combo_edge.setCurrentIndex(shells.index('K'))
        elif 'L3' in shells:
            self._combo_edge.setCurrentIndex(shells.index('L3'))
        self._combo_edge.blockSignals(False)

    def _on_element_picked(self, *_):
        self._fill_edges(None)
        self._on_elem_changed()

    def _on_range_toggled(self):
        self._populate_elements()
        self._on_elem_changed()
        self._update_range_hint()

    def _update_range_hint(self):
        if self._data is None:
            return
        rng = self._data_range_eV()
        if self._chk_range.isChecked() and rng and self._combo_elem.count() == 0:
            self._lbl_info.setText(
                f'<span style="color:#ffb74d">No K or L edge lies inside the data range '
                f'{rng[0] / 1000:.4f}–{rng[1] / 1000:.4f} keV. Untick "only edges inside the data '
                f'range" to choose an element anyway.</span>')

    def select_edge(self, Z: int, shell: str):
        """Select an edge (the element list is widened to include it if necessary)."""
        self._populate_elements(select=(Z, shell))
        i = self._combo_elem.findData(Z)
        if i >= 0:
            self._combo_elem.blockSignals(True)
            self._combo_elem.setCurrentIndex(i)
            self._combo_elem.blockSignals(False)
            self._fill_edges(shell)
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
            'range': list(self.range_keV()),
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
        self._update_file_label()
        self._timer.stop()
        for w, v in zip((self._rng_lo, self._rng_hi), st.get('range', (0.0, 0.0))):
            w.blockSignals(True); w.setValue(float(v)); w.blockSignals(False)
        if st.get('range') is None:
            self._reset_range()
        self._timer.stop()
        self._update_buttons()
        self._compute()

    def measured(self):
        """(E_eV with the ΔE shift applied, μ) of the loaded scan, or None."""
        if self._data is None:
            return None
        try:
            E, mu = self._energy_mu()
        except Exception:
            return None
        m = np.isfinite(E) & np.isfinite(mu)
        o = np.argsort(E[m])
        return E[m][o] + self._spin_dE.value(), mu[m][o]

    def current_result(self):
        return self._result

    # ── helpers ───────────────────────────────────────────────────────────────
    def _elem(self) -> dict | None:
        Z, sh = self._combo_elem.currentData(), self._combo_edge.currentData()
        if Z is None or sh is None:
            return None
        e = next((x for x in getattr(self, '_cand', []) if x['Z'] == Z and x['shell'] == sh), None)
        return {'Z': int(Z), 'shell': sh, 'label': e['label'] if e else f'Z{Z}'}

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

    # ── data range ────────────────────────────────────────────────────────────
    def range_keV(self) -> tuple[float, float]:
        return self._rng_lo.value(), self._rng_hi.value()

    def _range_mask(self, E: np.ndarray) -> np.ndarray:
        lo, hi = self.range_keV()
        Es = (E + self._spin_dE.value()) / 1000.0
        if hi <= lo:                                   # not initialised -> everything
            return np.isfinite(Es)
        return np.isfinite(Es) & (Es >= lo - 1e-9) & (Es <= hi + 1e-9)

    def set_range(self, lo_keV: float, hi_keV: float):
        """Use only data between lo and hi (keV, shifted energy axis)."""
        for w, v in ((self._rng_lo, min(lo_keV, hi_keV)), (self._rng_hi, max(lo_keV, hi_keV))):
            w.blockSignals(True)
            w.setValue(round(float(v), 4))
            w.blockSignals(False)
        self._on_range_changed()

    def _reset_range(self, *_):
        """Range := the whole scan."""
        if self._data is None:
            return
        try:
            E, _ = self._energy_mu()
        except Exception:
            return
        E = (E[np.isfinite(E)] + self._spin_dE.value()) / 1000.0
        if E.size:
            lo, hi = np.floor(E.min() * 1e4) / 1e4, np.ceil(E.max() * 1e4) / 1e4
            self.set_range(lo, hi)

    def _reset_range_quiet(self):
        """Whole scan, without recomputing (the caller does that)."""
        self._rng_lo.blockSignals(True); self._rng_hi.blockSignals(True)
        self._rng_lo.setValue(0.0); self._rng_hi.setValue(0.0)
        self._rng_lo.blockSignals(False); self._rng_hi.blockSignals(False)
        try:
            E, _ = self._energy_mu()
        except Exception:
            return
        E = (E[np.isfinite(E)] + self._spin_dE.value()) / 1000.0
        if E.size:
            for w, v in ((self._rng_lo, np.floor(E.min() * 1e4) / 1e4),
                         (self._rng_hi, np.ceil(E.max() * 1e4) / 1e4)):
                w.blockSignals(True); w.setValue(float(v)); w.blockSignals(False)

    def _on_range_changed(self, *_):
        self._populate_elements()
        self._auto_windows()
        self._on_elem_changed()
        self.range_changed.emit()

    def _energy_mu(self, masked: bool = False) -> tuple[np.ndarray, np.ndarray]:
        E, mu = self._energy_mu_all()
        if masked:
            m = self._range_mask(E)
            return E[m], mu[m]
        return E, mu

    def _energy_mu_all(self) -> tuple[np.ndarray, np.ndarray]:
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
        self._guess_units()
        self._update_file_label()
        self._reset_range_quiet()
        self._populate_elements()                       # edges inside the new data range
        self._auto_windows()
        self._update_buttons()
        self._compute()
        self._update_range_hint()

    def _guess_units(self):
        """Energy values below 200 are taken to be keV (beamline files often are)."""
        if self._data is None:
            return
        ie = self._combo_e.currentData()
        col = self._data[:, ie if ie is not None else 0]
        self._combo_units.blockSignals(True)
        self._combo_units.setCurrentText('keV' if np.nanmedian(col) < 200 else 'eV')
        self._combo_units.blockSignals(False)

    def _on_energy_col_changed(self, *_):
        self._guess_units()
        self._update_file_label()
        self._reset_range_quiet()
        self._populate_elements()
        self._auto_windows()
        self._schedule()

    def _update_file_label(self):
        if self._data is None:
            return
        try:
            E, _ = self._energy_mu()
            E = E[np.isfinite(E)]
            rng = f'{E.min():.1f}–{E.max():.1f} eV  ({E.min() / 1000:.4f}–{E.max() / 1000:.4f} keV)'
        except Exception:
            rng = ''
        self._lbl_file.setText(f'{self._path}  ({self._data.shape[0]} pts)\n{rng}')

    def _on_units_changed(self, *_):
        self._update_file_label()
        self._reset_range_quiet()
        self._populate_elements()
        self._auto_windows()
        self._schedule()

    def _auto_windows_clicked(self):
        self._auto_windows()
        self._schedule()

    def _auto_windows(self):
        e = self._elem()
        if self._data is None or e is None:
            return
        try:
            E, mu = self._energy_mu(masked=True)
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
            E, mu = self._energy_mu(masked=True)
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
            self._finish_compute(None, 'Load a μ(E) file to begin.' if self._data is None
                                 else 'Choose an element and edge.')
            return
        try:
            E, mu = self._energy_mu(masked=True)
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
        nused = int(self._range_mask(self._energy_mu_all()[0]).sum())
        lines = [
            f"data used: {nused} of {self._data.shape[0]} points "
            f"({self._rng_lo.value():.4f}–{self._rng_hi.value():.4f} keV)",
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
