"""f'/f'' calculation tab — independent of any SAXS data.

Estimate f' and f'' from a measured absorption edge (Kramers-Kronig), keep the
calculations in a small database, and hand a result to an element slot of the
Data tab.  The Data tab opens this tab when an element's f'/f'' source is set to
"Calculated"; ``request()`` then records which slot is waiting.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from .core import kk, kkdb
from .core.crosshair import add_crosshair
from .kk_panel import KKPanel


class FPrimeTab(QWidget):
    apply_requested  = pyqtSignal(int, object)   # Data-tab element slot, KKResult
    revert_requested = pyqtSignal(int)           # element slot -> tabulated
    done             = pyqtSignal()              # user wants to go back to the Data tab

    def __init__(self, parent=None, db_directory: str | None = None):
        super().__init__(parent)
        self._db_dir = db_directory               # None -> kkdb.db_dir()
        self._target: dict | None = None          # {'slot', 'Z', 'shell', 'label'}
        self._items: list = []
        self._build_ui()
        self.refresh_db()
        self._on_result(None)
        self._update_target_bar()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QHBoxLayout(self)

        # left: database
        db = QGroupBox('Saved calculations')
        dl = QVBoxLayout(db)
        self._chk_filter = QCheckBox('Only the selected edge')
        self._chk_filter.setChecked(True)
        self._chk_filter.toggled.connect(self.refresh_db)
        dl.addWidget(self._chk_filter)
        self._list = QListWidget()
        self._list.itemDoubleClicked.connect(lambda *_: self._load_entry())
        self._list.itemSelectionChanged.connect(self._update_buttons)
        dl.addWidget(self._list, 1)
        self._lbl_entry = QLabel('')
        self._lbl_entry.setWordWrap(True)
        self._lbl_entry.setStyleSheet('font-size: 11px; color: #666666;')
        dl.addWidget(self._lbl_entry)
        row = QHBoxLayout()
        self._btn_load = QPushButton('Load')
        self._btn_load.setToolTip('Restore the scan and all settings of the selected entry '
                                  '(double-click does the same).')
        self._btn_load.clicked.connect(self._load_entry)
        self._btn_del = QPushButton('Delete')
        self._btn_del.clicked.connect(self._delete_entry)
        row.addWidget(self._btn_load)
        row.addWidget(self._btn_del)
        dl.addLayout(row)
        self._btn_save = QPushButton('Save current calculation…')
        self._btn_save.clicked.connect(self._save_entry)
        dl.addWidget(self._btn_save)
        self._lbl_dir = QLabel('')
        self._lbl_dir.setWordWrap(True)
        self._lbl_dir.setStyleSheet('font-size: 10px; color: #888888;')
        dl.addWidget(self._lbl_dir)
        db.setFixedWidth(270)
        outer.addWidget(db)

        # middle: target bar + plots
        mid = QVBoxLayout()
        bar = QHBoxLayout()
        self._lbl_target = QLabel()
        self._lbl_target.setTextFormat(Qt.TextFormat.RichText)
        self._lbl_target.setWordWrap(True)
        bar.addWidget(self._lbl_target, 1)
        self._btn_use = QPushButton('Use for decomposition')
        self._btn_use.clicked.connect(self._use)
        self._btn_revert = QPushButton('Use tabulated instead')
        self._btn_revert.clicked.connect(self._revert)
        bar.addWidget(self._btn_use)
        bar.addWidget(self._btn_revert)
        mid.addLayout(bar)

        plots = QHBoxLayout()
        self._pw_mu = pg.PlotWidget(title='measured scan  (as loaded)')
        self._pw_mu.setLabel('bottom', 'E (keV)')
        self._pw_mu.setLabel('left', 'signal')
        self._pw_mu.showGrid(x=True, y=True, alpha=0.2)
        plots.addWidget(self._pw_mu)
        self._pw_fp = pg.PlotWidget(title="f'(E)  (e)")
        self._pw_fpp = pg.PlotWidget(title="f''(E)  (e)")
        for pw, yl in ((self._pw_fp, "f' (e)"), (self._pw_fpp, "f'' (e)")):
            pw.setLabel('bottom', 'E (keV)')
            pw.setLabel('left', yl)
            pw.addLegend(offset=(10, 10))
            plots.addWidget(pw)
        mid.addLayout(plots, 1)
        self._coord = QLabel()
        self._coord.setStyleSheet('font-family: monospace; color: #555555;')
        mid.addWidget(self._coord)
        note = QLabel('Green bands: normalisation windows, where the measured f″ is scaled to the table.')
        note.setStyleSheet('font-size: 10px; color: #888888;')
        mid.addWidget(note)
        self._ch = [add_crosshair(self._pw_mu, x_fmt='.4f', y_fmt='.4g', label=self._coord),
                    add_crosshair(self._pw_fp, x_fmt='.4f', y_fmt='.3f', label=self._coord),
                    add_crosshair(self._pw_fpp, x_fmt='.4f', y_fmt='.3f', label=self._coord)]
        outer.addLayout(mid, 1)

        # right: calculation controls
        self.panel = KKPanel()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(450)
        scroll.setWidget(self.panel)
        outer.addWidget(scroll)
        self.panel.result_changed.connect(self._on_result)
        self.panel._combo_elem.currentIndexChanged.connect(lambda *_: self.refresh_db())
        self.panel._combo_edge.currentIndexChanged.connect(lambda *_: self.refresh_db())

    # ── Data-tab interface ────────────────────────────────────────────────────
    def request(self, slot: int, Z: int, shell: str, label: str = ''):
        """The Data tab wants f'/f'' for element ``slot`` (edge Z/shell)."""
        self._target = {'slot': slot, 'Z': Z, 'shell': shell, 'label': label or f'Element {slot + 1}'}
        self.panel.pin_edge(Z, shell)
        self.panel.select_edge(Z, shell)
        self.refresh_db()
        self._update_target_bar()
        self._update_buttons()

    def clear_request(self):
        self.panel.unpin_edge()
        self._target = None
        self._update_target_bar()
        self._update_buttons()

    # ── plots ─────────────────────────────────────────────────────────────────
    def _on_result(self, res):
        for pw, it in self._items:
            pw.removeItem(it)
        self._items.clear()
        for pw in (self._pw_fp, self._pw_fpp):
            try:
                pw.getPlotItem().legend.clear()
            except Exception:
                pass
        if res is not None:
            try:
                lo, hi = res.nodes_eV[0], res.nodes_eV[-1]
                E = np.unique(np.concatenate([np.linspace(lo, hi, 500),
                                              np.linspace(res.edge_eV - 60, res.edge_eV + 60, 400)]))
                E = E[(E >= lo) & (E <= hi)]
                fp, fpp = res.evaluate(E)
                fp_t, fpp_t = kk.tabulated(res.Z, E)
                blue = pg.mkPen('#42A5F5', width=1.5)
                red = pg.mkPen('#EF5350', width=2)
                for pw, tab, cal in ((self._pw_fp, fp_t, fp), (self._pw_fpp, fpp_t, fpp)):
                    self._items.append((pw, pw.plot(E / 1000, tab, pen=blue, name='tabulated')))
                    self._items.append((pw, pw.plot(E / 1000, cal, pen=red, name='calculated (KK)')))
                dots = self._pw_fpp.plot(res.nodes_eV / 1000, res.fpp_meas, pen=None, symbol='o',
                                              symbolSize=3, symbolBrush='#FFA726', symbolPen=None,
                                              name='measured (scaled)')
                self._items.append((self._pw_fpp, dots))
                vl = pg.InfiniteLine(res.edge_eV / 1000, angle=90,
                                     pen=pg.mkPen('#888888', style=Qt.PenStyle.DashLine))
                vl2 = pg.InfiniteLine(res.edge_eV / 1000, angle=90,
                                      pen=pg.mkPen('#888888', style=Qt.PenStyle.DashLine))
                self._pw_fp.addItem(vl); self._pw_fpp.addItem(vl2)
                self._items += [(self._pw_fp, vl), (self._pw_fpp, vl2)]
                # normalisation windows (where the scan is scaled to the table)
                for pw in (self._pw_fp, self._pw_fpp):
                    for lo_w, hi_w in (res.windows['pre'], res.windows['post']):
                        r = pg.LinearRegionItem(
                            values=((res.edge_eV + min(lo_w, hi_w)) / 1000,
                                    (res.edge_eV + max(lo_w, hi_w)) / 1000),
                            movable=False, brush=pg.mkBrush(102, 187, 106, 45))
                        r.setZValue(-10)
                        pw.addItem(r)
                        self._items.append((pw, r))
            except Exception:
                pass
        self._draw_measured()
        self._pw_fp.enableAutoRange()
        self._pw_fpp.enableAutoRange()
        self._update_buttons()

    def _draw_measured(self):
        """The loaded scan itself (always shown, also when no calculation is possible), with the
        selected edge marked."""
        pw = self._pw_mu
        pw.clear()
        m = self.panel.measured()
        if m is None:
            return
        E, mu = m
        lo, hi = self.panel.range_keV()
        used = (E / 1000 >= lo - 1e-9) & (E / 1000 <= hi + 1e-9) if hi > lo else np.ones(len(E), bool)
        if (~used).any():                                   # excluded points, greyed
            pw.plot(E[~used] / 1000, mu[~used], pen=None, symbol='o', symbolSize=3,
                    symbolBrush='#999999', symbolPen=None)
        pw.plot(E[used] / 1000, mu[used], pen=pg.mkPen('#FFA726', width=1.5), symbol='o',
                symbolSize=3, symbolBrush='#FFA726', symbolPen=None)
        if hi > lo:
            reg = pg.LinearRegionItem(values=(lo, hi), brush=pg.mkBrush(66, 165, 245, 40))
            reg.setToolTip('Energy range used for the calculation: drag the edges or the band.')
            reg.sigRegionChangeFinished.connect(
                lambda r=reg: self.panel.set_range(*r.getRegion()))
            reg.setZValue(-5)
            pw.addItem(reg)
        e = self.panel._elem()
        if e is not None:
            ed = kk.edge_energy_eV(e['Z'], e['shell'])
            if ed > 0:
                pw.addItem(pg.InfiniteLine(ed / 1000, angle=90, label=f"{e['label']} {e['shell']}",
                                           labelOpts={'position': 0.92, 'color': '#888888'},
                                           pen=pg.mkPen('#888888', style=Qt.PenStyle.DashLine)))
        pw.enableAutoRange()

    # ── target bar / buttons ──────────────────────────────────────────────────
    def _update_target_bar(self):
        t = self._target
        if t is None:
            self._lbl_target.setText(
                '<span style="color:#888888">Standalone mode — to use a result in the '
                'analysis, set an element\'s f′/f″ source to <b>Calculated</b> in the Data tab.</span>')
        else:
            edge = kk.edge_energy_eV(t['Z'], t['shell'])
            self._lbl_target.setText(
                f"Requested by the Data tab for <b>{t['label']}</b> — {t['shell']} edge "
                f"({edge / 1000:.4f} keV). Load a scan or a saved calculation, then use it.")

    def _update_buttons(self):
        t, res = self._target, self.panel.current_result()
        match = t is not None and self.panel.selected_edge() == (t['Z'], t['shell'])
        self._btn_use.setEnabled(bool(match and res is not None))
        self._btn_use.setToolTip('' if t else 'Open this tab from the Data tab (source: Calculated).')
        self._btn_revert.setEnabled(t is not None)
        self._btn_save.setEnabled(res is not None)
        sel = self._list.currentItem() is not None
        self._btn_load.setEnabled(sel)
        self._btn_del.setEnabled(sel)

    def _use(self):
        t, res = self._target, self.panel.current_result()
        if t is None or res is None:
            return
        if (res.Z, res.shell) != (t['Z'], t['shell']):
            ans = QMessageBox.question(
                self, 'Different edge',
                f"The Data tab asked for {t['label']} ({t['shell']} edge), but this calculation is "
                f"for Z={res.Z} {res.shell}. Use it for {t['label']} anyway?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        errors = [x for lvl, x in res.warnings if lvl == 'error']
        if errors:
            ans = QMessageBox.question(
                self, 'Scan range is inadequate',
                'The estimate has unresolved problems:\n\n• ' + '\n• '.join(errors) +
                '\n\nUse it anyway?')
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.apply_requested.emit(t['slot'], res)
        self.panel.unpin_edge()
        self._target = None
        self._update_target_bar()
        self._update_buttons()
        self.done.emit()

    def _revert(self):
        t = self._target
        if t is None:
            return
        self.revert_requested.emit(t['slot'])
        self.panel.unpin_edge()
        self._target = None
        self._update_target_bar()
        self._update_buttons()
        self.done.emit()

    # ── database ──────────────────────────────────────────────────────────────
    def refresh_db(self, *_):
        sel_edge = self.panel.selected_edge() if hasattr(self, 'panel') else None
        self._list.clear()
        try:
            entries = kkdb.list_entries(self._db_dir)
            self._lbl_dir.setText(f'Database: {self._db_dir or kkdb.db_dir()}')
        except Exception as ex:
            entries = []
            self._lbl_dir.setText(f'Database unavailable: {ex}')
        for e in entries:
            if self._chk_filter.isChecked() and sel_edge is not None \
                    and (e['Z'], e['shell']) != sel_edge:
                continue
            it = QListWidgetItem(f"{e['element'] or 'Z%d' % e['Z']} {e['shell']} — {e['name']}\n"
                                 f"    {e['saved'].replace('T', ' ')}")
            it.setData(Qt.ItemDataRole.UserRole, e)
            self._list.addItem(it)
        if self._list.count() == 0:
            self._lbl_entry.setText('No saved calculations for this edge yet.')
        else:
            self._lbl_entry.setText(f'{self._list.count()} saved.  Double-click to load.')
        self._update_buttons()

    def _selected_entry(self) -> dict | None:
        it = self._list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _save_entry(self):
        st = self.panel.get_state()
        res = self.panel.current_result()
        if st is None or res is None:
            return
        default = (st.get('path') or '').rsplit('.', 1)[0]
        name, ok = QInputDialog.getText(self, 'Save calculation', 'Name:', text=default)
        if not ok or not name.strip():
            return
        lo, hi = res.usable_range_eV
        summary = {'edge_eV': res.edge_eV, 'dE_eV': res.dE_eV, 'rms_pre': res.rms_pre,
                   'rms_post': res.rms_post, 'usable_eV': [lo, hi], 'source': res.source,
                   'n_points': int(len(res.nodes_eV)),
                   'warnings': [t for _, t in res.warnings]}
        try:
            kkdb.save(name.strip(), st, summary, self._db_dir)
        except Exception as ex:
            QMessageBox.warning(self, 'Save error', str(ex))
            return
        self.refresh_db()

    def save_current(self, name: str) -> str | None:
        """Non-interactive save (scripts/tests)."""
        st, res = self.panel.get_state(), self.panel.current_result()
        if st is None or res is None:
            return None
        path = kkdb.save(name, st, {'edge_eV': res.edge_eV}, self._db_dir)
        self.refresh_db()
        return path

    def _load_entry(self):
        e = self._selected_entry()
        if e is None:
            return
        self.load_entry(e['path'])

    def load_entry(self, path: str):
        try:
            doc = kkdb.load(path)
            self.panel.set_state(doc['state'])
        except Exception as ex:
            QMessageBox.warning(self, 'Load error', f'{path}\n{ex}')
            return
        s = doc.get('summary', {})
        if s:
            self._lbl_entry.setText(
                f"Loaded '{doc['name']}' — misfit pre {s.get('rms_pre', float('nan')):.3f} / "
                f"post {s.get('rms_post', float('nan')):.3f} e, ΔE {s.get('dE_eV', 0):+.2f} eV")
        self._update_buttons()

    def _delete_entry(self):
        e = self._selected_entry()
        if e is None:
            return
        if QMessageBox.question(self, 'Delete', f"Delete saved calculation '{e['name']}'?") \
                != QMessageBox.StandardButton.Yes:
            return
        try:
            kkdb.delete(e['path'])
        except Exception as ex:
            QMessageBox.warning(self, 'Delete error', str(ex))
        self.refresh_db()
