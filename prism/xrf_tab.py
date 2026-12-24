"""XRF MCA tab — ROI fluorescence versus energy from per-energy Dante HDF5 spectra.

Energy (and an optional monitor) come from the HDF5 metadata when present, else
from the beamline scan record, else from a manual list; the source in use is
always shown.  Field names are user-settable and remembered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QSettings, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .core import xrf_mca as X
from .core.crosshair import add_crosshair

_COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']


class XRFTab(QWidget):
    send_xrf = pyqtSignal(dict)          # {'E', 'y', 'i0', 'label'} -> Data tab fluorescence
    send_fprime = pyqtSignal(dict)       # same payload -> f'/f'' calculation tab (as mu(E))

    def __init__(self, parent=None, settings: QSettings | None = None):
        super().__init__(parent)
        self._qs = settings or QSettings('prism', 'xrf_tab')
        self._folder = ''
        self._points: list[X.MCAPoint] = []      # files in use (after removals)
        self._all_points: list[X.MCAPoint] = []  # everything read from the folder
        self._removed: set[int] = set()          # file numbers excluded by the user
        self._record: dict | None = None
        self._record_path = ''
        self._rois: list[dict] = []          # {'name','lo','hi'} in channels
        self._regions: list[pg.LinearRegionItem] = []
        self._result: dict | None = None
        self._updating = False
        self._build_ui()
        self._load_settings()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        panel = QWidget()
        pl = QVBoxLayout(panel)

        # data
        g = QGroupBox('Data')
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        self._btn_folder = QPushButton('Open folder…')
        self._btn_folder.setToolTip('Folder with one Dante .h5 file per energy point.')
        self._btn_folder.clicked.connect(self._choose_folder)
        row.addWidget(self._btn_folder)
        self._lbl_folder = QLabel('no data loaded')
        self._lbl_folder.setStyleSheet('font-size: 11px; color: #666666;')
        self._lbl_folder.setWordWrap(True)
        row.addWidget(self._lbl_folder, 1)
        gl.addLayout(row)
        self._lst_files = QListWidget()
        self._lst_files.setMinimumHeight(150)
        self._lst_files.setMaximumHeight(320)
        self._lst_files.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._lst_files.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._lst_files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._lst_files.setStyleSheet('font-size: 11px;')
        self._lst_files.itemDoubleClicked.connect(self._open_file_in_nexpy)
        self._lst_files.setToolTip('Double-click a file to open it in NeXpy.\nChoose the file whose spectrum is shown (first row = sum of '
                                   'all files). You can also click a point in the ROI plot.')
        gl.addWidget(self._lst_files)
        rr = QHBoxLayout()
        self._btn_rm = QPushButton('Remove selected')
        self._btn_rm.setToolTip('Exclude the selected files (Ctrl/Shift-click for several, or Delete) '
                                'from the ROI series, CSV and send-to-Data. Nothing is deleted on disk.')
        self._btn_rm.clicked.connect(self._remove_selected)
        self._btn_restore = QPushButton('Restore all')
        self._btn_restore.clicked.connect(self._restore_removed)
        self._lbl_removed = QLabel('')
        self._lbl_removed.setStyleSheet('font-size: 11px; color: #b36b00;')
        rr.addWidget(self._btn_rm)
        rr.addWidget(self._btn_restore)
        rr.addWidget(self._lbl_removed, 1)
        gl.addLayout(rr)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self._lst_files,
                  activated=self._remove_selected,
                  context=Qt.ShortcutContext.WidgetShortcut)
        pl.addWidget(g)

        # energy source
        g = QGroupBox('Energy source (first available wins)')
        f = QFormLayout(g)
        self._ed_h5key = QLineEdit('Mono_Energy')
        self._ed_h5key.setToolTip('1. HDF5 field(s) under entry/instrument/NDAttributes; '
                                  'comma-separated, tried in order. Change it if your experiment '
                                  'uses another name.')
        f.addRow('1 · HDF5 field(s):', self._ed_h5key)
        self._cmb_unit = QComboBox()
        self._cmb_unit.addItems(['keV', 'eV', 'auto (>100 = eV)'])
        f.addRow('   unit:', self._cmb_unit)
        self._ed_reckey = QLineEdit('xtal_ene')
        self._ed_reckey.setToolTip('2. Key in the primary events of the scan record (runs/<uid>.jsonl).')
        f.addRow('2 · Scan-record key:', self._ed_reckey)
        rr = QHBoxLayout()
        self._lbl_rec = QLabel('none')
        self._lbl_rec.setStyleSheet('font-size: 11px; color: #666666;')
        self._lbl_rec.setWordWrap(True)
        self._btn_rec = QPushButton('Browse…')
        self._btn_rec.setToolTip('Choose the scan record by hand (found automatically if possible).')
        self._btn_rec.clicked.connect(self._choose_record)
        rr.addWidget(self._lbl_rec, 1)
        rr.addWidget(self._btn_rec)
        f.addRow('   record file:', rr)
        self._chk_manual = QCheckBox('Use start / stop / step where missing')
        f.addRow('3 · Manual:', self._chk_manual)
        mr = QHBoxLayout()
        self._sp_e0, self._sp_e1, self._sp_de = (self._dsp(0, 100, 4, 8.0), self._dsp(0, 100, 4, 9.0),
                                                 self._dsp(0, 10, 5, 0.005))
        for w in (self._sp_e0, self._sp_e1, self._sp_de):
            mr.addWidget(w)
        f.addRow('   keV:', mr)
        pl.addWidget(g)

        # normalisation
        g = QGroupBox('Normalisation')
        f = QFormLayout(g)
        self._chk_dt = QCheckBox('Dead time: × ICR / OCR')
        self._chk_dt.setChecked(True)
        self._chk_lt = QCheckBox('÷ live time')
        self._chk_lt.setChecked(True)
        f.addRow(self._chk_dt)
        f.addRow(self._chk_lt)
        self._cmb_mon = QComboBox()
        self._cmb_mon.addItem('none')
        self._cmb_mon.setToolTip('Optional extra normalisation: divide by this value at each point '
                                 '(e.g. a beam monitor / I0 from the metadata or the scan record).')
        f.addRow('÷ monitor:', self._cmb_mon)
        self._ed_icr = QLineEdit('ICR_0')
        self._ed_ocr = QLineEdit('OCR_0')
        self._ed_live = QLineEdit('LiveTime_0')
        f.addRow('ICR / OCR / live fields:', self._row(self._ed_icr, self._ed_ocr, self._ed_live))
        self._sp_bg = QSpinBox()
        self._sp_bg.setRange(0, 500)
        self._sp_bg.setToolTip('Channels on each side of an ROI used to estimate a flat background '
                               'that is subtracted (0 = none).')
        f.addRow('Side-band bg (channels):', self._sp_bg)
        pl.addWidget(g)

        # calibration + display
        g = QGroupBox('Spectrum axis')
        f = QFormLayout(g)
        self._sp_gain = self._dsp(0, 1, 5, 0.0)
        self._sp_gain.setToolTip('Manual override, keV per channel. 0 = use the calibration stored in '
                                 'the HDF5 files (below); if there is none, show channel numbers.')
        self._sp_off = self._dsp(-10, 10, 5, 0.0)
        f.addRow('manual gain (keV/ch) / offset (keV):', self._row(self._sp_gain, self._sp_off))
        self._ed_calslope = QLineEdit('XRF_MCA_CalSlope')
        self._ed_calslope.setToolTip('HDF5 field (NDAttributes) with the gain; used when the manual gain is 0.')
        self._ed_caloff = QLineEdit('XRF_MCA_CalOffset')
        self._ed_caloff.setToolTip('HDF5 field (NDAttributes) with the offset; used when the manual gain is 0.')
        self._cmb_calunit = QComboBox()
        self._cmb_calunit.addItems(['eV / channel', 'keV / channel'])
        f.addRow('file gain / offset fields:', self._row(self._ed_calslope, self._ed_caloff))
        f.addRow('   unit of those fields:', self._cmb_calunit)
        self._sp_pt = QSpinBox()
        self._sp_pt.setRange(0, 0)
        self._sp_pt.setSpecialValueText('sum of all')
        self._sp_pt.setToolTip('Show the spectrum of a single point instead of the sum.')
        f.addRow('Spectrum of point:', self._sp_pt)
        pl.addWidget(g)

        # ROIs
        g = QGroupBox('ROIs (drag on the spectrum, or edit channels / keV)')
        gl = QVBoxLayout(g)
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(['Name', 'Low ch', 'High ch', 'Low keV', 'High keV'])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setMaximumHeight(150)
        self._table.itemChanged.connect(self._on_table_edited)
        gl.addWidget(self._table)
        rr = QHBoxLayout()
        b = QPushButton('Add ROI')
        b.clicked.connect(lambda: self._add_roi())
        self._btn_del = QPushButton('Remove selected')
        self._btn_del.clicked.connect(self._remove_roi)
        rr.addWidget(b)
        rr.addWidget(self._btn_del)
        gl.addLayout(rr)
        pl.addWidget(g)

        # output
        g = QGroupBox('Output')
        gl = QVBoxLayout(g)
        rr = QHBoxLayout()
        self._cmb_send = QComboBox()
        self._btn_send = QPushButton('Use as XRF in Data tab')
        self._btn_send.setToolTip('Send this ROI (vs energy) to tab 1 as the XRF data for the '
                                  'fluorescence background (method “XRF data”).')
        self._btn_send.clicked.connect(self._send)
        rr.addWidget(self._cmb_send, 1)
        rr.addWidget(self._btn_send)
        gl.addLayout(rr)
        self._btn_fp = QPushButton("Use as absorption scan in f′/f″ tab")
        self._btn_fp.setToolTip('Send the chosen ROI vs energy (fluorescence-yield μ(E)) to tab 7, '
                                'where the Kramers–Kronig f′/f″ is calculated.')
        self._btn_fp.clicked.connect(self._send_fprime)
        gl.addWidget(self._btn_fp)
        self._btn_cmp = QPushButton('Compare absorption data…')
        self._btn_cmp.setToolTip('Overlay the ROI chosen here (saved or not) with other saved '
                                 'absorption data (CSV exports of this tab, or energy/signal text files).')
        self._btn_cmp.clicked.connect(self.open_compare)
        gl.addWidget(self._btn_cmp)
        self._btn_csv = QPushButton('Export table (CSV)…')
        self._btn_csv.clicked.connect(self._export)
        gl.addWidget(self._btn_csv)
        pl.addWidget(g)
        pl.addStretch(1)

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(panel)
        sc.setMinimumWidth(260)

        # right: status + plots
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        self._lbl_status = QLabel('Open a folder of Dante .h5 files.')
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setTextFormat(Qt.TextFormat.RichText)
        right.addWidget(self._lbl_status)
        self._pw_spec = pg.PlotWidget()
        self._pw_spec.setLabel('left', 'counts')
        self._pw_spec.showGrid(x=True, y=True, alpha=0.2)
        self._pw_roi = pg.PlotWidget()
        self._pw_roi.setLabel('bottom', 'Energy (keV)')
        self._pw_roi.showGrid(x=True, y=True, alpha=0.2)
        self._pw_roi.scene().sigMouseClicked.connect(self._on_roi_click)
        self._pw_roi.addLegend(offset=(10, 10))
        self._coord = QLabel('')
        self._coord.setStyleSheet('font-size: 11px; color: #666666;')
        self._ch = [add_crosshair(self._pw_spec, label=self._coord),
                    add_crosshair(self._pw_roi, label=self._coord)]
        self._chk_sx, self._chk_sy = QCheckBox('log x'), QCheckBox('log y')
        self._chk_rx, self._chk_ry = QCheckBox('log x'), QCheckBox('log y')
        self._chk_sy.setChecked(True)                      # spectra: log counts by default
        self._plots_split = QSplitter(Qt.Orientation.Vertical)     # drag the handle between plots
        self._cmb_deriv = QComboBox()
        self._cmb_deriv.addItems(['absorbance (ROI signal)', '1st derivative  d/dE',
                                  '2nd derivative  d²/dE²'])
        self._cmb_deriv.setToolTip('What the lower plot shows. Derivatives are taken of the ROI '
                                   'signal on the energy axis (uneven steps are handled).')
        self._sp_dsmooth = QSpinBox()
        self._sp_dsmooth.setRange(1, 101)
        self._sp_dsmooth.setValue(1)
        self._auto_smooth = True                           # value chosen by the mode, not the user
        self._sp_dsmooth.setPrefix('smooth ')
        self._sp_dsmooth.setSuffix(' pts')
        self._sp_dsmooth.setToolTip('Savitzky–Golay smoothing (window in points, quadratic); '
                                    '1 = none. The unsmoothed data stay visible in grey for '
                                    'comparison. For the signal it is only a display aid; for a '
                                    'derivative it is applied before differentiating.')
        self._chk_raw = QCheckBox('show unsmoothed')
        self._chk_raw.setChecked(True)
        self._chk_raw.setToolTip('Keep the unsmoothed data in the plot (grey) next to the '
                                 'smoothed curve, to judge the smoothing.')
        for row, pw in ((self._scale_row('Spectrum', self._chk_sx, self._chk_sy), self._pw_spec),
                        (self._scale_row('ROI vs energy', self._chk_rx, self._chk_ry,
                                         self._cmb_deriv, self._sp_dsmooth, self._chk_raw), self._pw_roi)):
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.addLayout(row)
            bl.addWidget(pw, 1)
            self._plots_split.addWidget(box)
        self._plots_split.setChildrenCollapsible(False)
        self._plots_split.setStretchFactor(0, 1)
        self._plots_split.setStretchFactor(1, 1)
        right.addWidget(self._plots_split, 1)
        right.addWidget(self._coord)

        self._split = QSplitter(Qt.Orientation.Horizontal)        # drag the handle to resize the left panel
        self._split.addWidget(sc)
        self._split.addWidget(right_w)
        self._split.setChildrenCollapsible(False)
        self._split.setStretchFactor(0, 0)
        self._split.setStretchFactor(1, 1)
        self._split.setSizes([420, 1000])
        self._split.splitterMoved.connect(lambda *_: self._save_settings())
        self._plots_split.splitterMoved.connect(lambda *_: self._save_settings())
        outer.addWidget(self._split)

        # recompute triggers
        for w in (self._ed_h5key, self._ed_reckey, self._ed_icr, self._ed_ocr, self._ed_live):
            w.editingFinished.connect(self._refresh)
        for w in (self._cmb_unit, self._cmb_mon):
            w.currentIndexChanged.connect(self._refresh)
        for w in (self._chk_manual, self._chk_dt, self._chk_lt):
            w.toggled.connect(self._refresh)
        for w in (self._sp_e0, self._sp_e1, self._sp_de, self._sp_bg):
            w.valueChanged.connect(self._refresh)
        for w in (self._sp_gain, self._sp_off, self._sp_pt):
            w.valueChanged.connect(self._draw_spectrum)
        for w in (self._ed_calslope, self._ed_caloff):
            w.editingFinished.connect(self._refresh)
        self._cmb_calunit.currentIndexChanged.connect(self._refresh)
        self._sp_pt.valueChanged.connect(self._sync_list)
        self._sp_pt.valueChanged.connect(self._draw_roi_plot)
        self._lst_files.currentRowChanged.connect(self._sp_pt.setValue)
        for w in (self._chk_sx, self._chk_sy):
            w.toggled.connect(self._draw_spectrum)
        for w in (self._chk_rx, self._chk_ry):
            w.toggled.connect(self._draw_roi_plot)
        self._cmb_deriv.currentIndexChanged.connect(self._on_deriv_mode)
        self._sp_dsmooth.valueChanged.connect(self._on_smooth_edited)
        self._chk_raw.toggled.connect(self._draw_roi_plot)
        self._set_enabled()

    @staticmethod
    def _scale_row(title, cx, cy, *extra):
        h = QHBoxLayout()
        h.addWidget(QLabel(f'<b>{title}</b>'))
        h.addStretch(1)
        for w in extra:
            h.addWidget(w)
        h.addWidget(cx)
        h.addWidget(cy)
        return h

    @staticmethod
    def _dsp(lo, hi, dec, val):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(dec)
        w.setValue(val)
        return w

    @staticmethod
    def _row(*ws):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in ws:
            h.addWidget(x)
        return w

    # ── settings ──────────────────────────────────────────────────────────────
    _SETTING_WIDGETS = ('h5key', 'reckey', 'icr', 'ocr', 'live', 'calslope', 'caloff')

    def _load_settings(self):
        for k in self._SETTING_WIDGETS:
            v = self._qs.value(k)
            if v:
                getattr(self, f'_ed_{k}').setText(str(v))
        u = self._qs.value('unit')
        if u is not None:
            self._cmb_unit.setCurrentIndex(int(u))
        for key, sp in (('split_h', self._split), ('split_v', self._plots_split)):
            try:
                sz = [int(x) for x in self._qs.value(key)]
                if len(sz) == 2 and all(x > 0 for x in sz):
                    sp.setSizes(sz)
            except (TypeError, ValueError):
                pass
        cu = self._qs.value('calunit')
        if cu is not None:
            self._cmb_calunit.setCurrentIndex(int(cu))
        for k in ('sx', 'sy', 'rx', 'ry'):
            v = self._qs.value(f'log_{k}')
            if v is not None:
                getattr(self, f'_chk_{k}').setChecked(bool(int(v)))

    def _save_settings(self):
        for k in self._SETTING_WIDGETS:
            self._qs.setValue(k, getattr(self, f'_ed_{k}').text())
        self._qs.setValue('unit', self._cmb_unit.currentIndex())
        self._qs.setValue('calunit', self._cmb_calunit.currentIndex())
        self._qs.setValue('split_h', self._split.sizes())
        self._qs.setValue('split_v', self._plots_split.sizes())
        for k in ('sx', 'sy', 'rx', 'ry'):
            self._qs.setValue(f'log_{k}', int(getattr(self, f'_chk_{k}').isChecked()))

    # ── loading ───────────────────────────────────────────────────────────────
    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, 'Folder of Dante .h5 files', self._folder)
        if d:
            try:
                self.load_folder(d)
            except Exception as ex:
                QMessageBox.warning(self, 'XRF load error', str(ex))

    def load_folder(self, folder: str, record: str | None = None):
        files = X.list_files(folder)
        if not files:
            raise ValueError(f'no numbered .h5 files in {folder}')
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pts = []
            for i, p in enumerate(files):
                pts.append(X.read_point(p))
                if i % 20 == 0:
                    self._lbl_folder.setText(f'reading {i + 1}/{len(files)}…')
                    QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
        self._folder, self._all_points, self._points = str(folder), pts, list(pts)
        self._removed = set()
        self._record, self._record_path = None, ''
        rec = record or X.find_scan_record(folder)
        if rec:
            self._set_record(rec)
        else:
            self._lbl_rec.setText('none found (use Browse…)')
        self._lbl_folder.setText(f'{folder}\n{len(pts)} files, {len(pts[0].spectrum)} channels')
        self._sp_pt.setRange(0, len(pts))
        self._lbl_removed.setText('')
        self._set_enabled()
        self._fill_monitor_combo()
        if not self._rois:
            self._autoroi()
        self._refresh()

    def _choose_record(self):
        p, _ = QFileDialog.getOpenFileName(self, 'Scan record', self._folder,
                                           'Scan record (*.jsonl);;All files (*)')
        if p:
            try:
                self._set_record(p)
                self._fill_monitor_combo()
                self._refresh()
            except Exception as ex:
                QMessageBox.warning(self, 'Scan record error', str(ex))

    def _set_record(self, path: str):
        self._record = X.read_scan_record(path)
        self._record_path = path
        self._lbl_rec.setText(f'{path.split("/")[-1]}  ({len(self._record)} events)')

    def _fill_monitor_combo(self):
        cur = self._cmb_mon.currentText()
        self._cmb_mon.blockSignals(True)
        self._cmb_mon.clear()
        self._cmb_mon.addItem('none')
        self._cmb_mon.addItems(X.available_keys(self._points, self._record))
        i = self._cmb_mon.findText(cur)
        self._cmb_mon.setCurrentIndex(max(i, 0))
        self._cmb_mon.blockSignals(False)

    def _set_enabled(self):
        on = bool(self._points)
        for w in (self._btn_send, self._btn_fp, self._btn_csv, self._btn_rm):
            w.setEnabled(on)
        self._btn_restore.setEnabled(bool(self._removed))

    # ── ROIs ──────────────────────────────────────────────────────────────────
    def _calib(self):
        """(gain keV/ch, offset keV, description): manual override, else the HDF5 calibration
        of the first file, else plain channel numbers (1, 0)."""
        g = self._sp_gain.value()
        if g > 0:
            return g, self._sp_off.value(), f'manual: {g:.5g} keV/ch, offset {self._sp_off.value():.5g} keV'
        if self._points:
            m = self._points[0].meta
            ks, ko = self._ed_calslope.text().strip(), self._ed_caloff.text().strip()
            sl, of = m.get(ks), m.get(ko, 0.0)
            if sl is not None and np.isfinite(sl) and sl > 0 and np.isfinite(of):
                k = 1.0 if self._cmb_calunit.currentIndex() == 1 else 1e-3
                return (sl * k, of * k,
                        f'HDF5: {ks} = {sl:.6g}, {ko} = {of:.6g} '
                        f'({"keV" if k == 1.0 else "eV"}/ch)')
        return 1.0, 0.0, 'none (channel numbers)'

    def _gain(self):
        g, o, _ = self._calib()
        return g, o

    def _autoroi(self):
        """Start with one ROI on the strongest peak of the summed spectrum."""
        s = self._sum_spectrum()
        sm = np.convolve(s, np.ones(5) / 5, mode='same')
        c = int(np.argmax(sm[20:])) + 20
        self._add_roi('ROI 1', max(0, c - 8), min(len(s) - 1, c + 8), refresh=False)

    def _add_roi(self, name=None, lo=None, hi=None, refresh=True):
        n = len(self._rois)
        if lo is None:
            lo = 100 * (n + 1)
            hi = lo + 20
        self._rois.append({'name': name or f'ROI {n + 1}', 'lo': int(lo), 'hi': int(hi)})
        self._sync_table()
        self._draw_spectrum()
        if refresh:
            self._refresh()

    def _remove_roi(self):
        r = self._table.currentRow()
        if 0 <= r < len(self._rois):
            del self._rois[r]
            self._sync_table()
            self._draw_spectrum()
            self._refresh()

    def _sync_table(self):
        self._updating = True
        self._table.setRowCount(len(self._rois))
        g, o, _ = self._calib()
        cal = g != 1.0 or o != 0.0                # keV columns only make sense when calibrated
        for i, r in enumerate(self._rois):
            vals = (r['name'], r['lo'], r['hi'],
                    f"{r['lo'] * g + o:.4f}" if cal else '—',
                    f"{r['hi'] * g + o:.4f}" if cal else '—')
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if j >= 3 and not cal:
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    it.setToolTip('No energy calibration: set it under "Spectrum axis".')
                self._table.setItem(i, j, it)
        self._updating = False

    def _on_table_edited(self, it):
        if self._updating:
            return
        g, o, _ = self._calib()
        i, c = it.row(), it.column()
        if i < len(self._rois):
            r = self._rois[i]
            try:
                if c == 0:
                    r['name'] = it.text() or r['name']
                elif c in (1, 2):
                    r['lo' if c == 1 else 'hi'] = int(float(it.text()))
                elif c in (3, 4):                         # keV -> nearest channel
                    r['lo' if c == 3 else 'hi'] = int(round((float(it.text()) - o) / g))
            except ValueError:
                pass
        for r in self._rois:                              # keep lo <= hi, within the spectrum
            if r['lo'] > r['hi']:
                r['lo'], r['hi'] = r['hi'], r['lo']
        self._sync_table()                                # both units follow the edit
        self._draw_spectrum()
        self._refresh()

    def _on_region_moved(self, i):
        if self._updating or i >= len(self._rois):
            return
        g, o = self._gain()
        a, b = self._regions[i].getRegion()
        if self._chk_sx.isChecked():                   # view coordinates are log10(x)
            a, b = 10.0 ** a, 10.0 ** b
        self._rois[i]['lo'] = int(round((a - o) / g))
        self._rois[i]['hi'] = int(round((b - o) / g))
        self._sync_table()

    # ── computation ───────────────────────────────────────────────────────────
    def _h5_keys(self):
        return [k.strip() for k in self._ed_h5key.text().split(',') if k.strip()]

    def _unit(self):
        return ('keV', 'eV', 'auto')[self._cmb_unit.currentIndex()]

    def _sum_spectrum(self):
        return np.sum([p.spectrum for p in self._points], axis=0)

    def _monitor(self):
        txt = self._cmb_mon.currentText()
        if txt == 'none' or not self._points:
            return None, ''
        src, key = txt.split(': ', 1)
        h5 = [key] if src == 'HDF5' else []
        rk = key if src == 'scan record' else ''
        vals, used = X.resolve_values(self._points, h5_keys=h5, record=self._record, record_key=rk,
                                      convert=False)
        return vals, txt

    def _manual(self):
        if not self._chk_manual.isChecked():
            return None
        d = self._sp_de.value()
        return self._sp_e0.value() + d * np.arange(len(self._points))

    def _refresh(self, *_):
        if not self._points:
            return
        self._save_settings()
        pts = self._points
        E, src = X.resolve_values(pts, h5_keys=self._h5_keys(), record=self._record,
                                  record_key=self._ed_reckey.text().strip(), unit=self._unit(),
                                  manual=self._manual())
        line, warns = X.summarize_sources(src)
        if self._record and X.disagreement(pts, self._h5_keys(), self._record,
                                           self._ed_reckey.text().strip(), self._unit()):
            warns.append('HDF5 and scan-record energies differ by > 1 eV at some points '
                         '(HDF5 value used)')
        if self._record:
            bad = X.filenumber_mismatches(self._record)
            if bad:
                warns.append(f'scan record: dante_filenumber ≠ event number at event(s) '
                             f'{", ".join(map(str, bad[:5]))}{"…" if len(bad) > 5 else ""}; '
                             f'events are matched to files by event order')
        mon, mon_label = self._monitor()
        rois = {r['name']: (r['lo'], r['hi']) for r in self._rois}
        series = X.roi_series(pts, rois, icr_key=self._ed_icr.text().strip(),
                              ocr_key=self._ed_ocr.text().strip(),
                              live_key=self._ed_live.text().strip(),
                              deadtime=self._chk_dt.isChecked(), per_live_time=self._chk_lt.isChecked(),
                              monitor=mon, bg_width=self._sp_bg.value()) if rois else {}
        self._result = dict(E=E, sources=src, series=series, monitor=mon_label,
                            source_line=line, warnings=warns)
        norm = ['counts']
        if self._chk_dt.isChecked():
            norm.append('× ICR/OCR')
        if self._chk_lt.isChecked():
            norm.append('÷ live time')
        if mon_label:
            norm.append(f'÷ {mon_label}')
        self._norm_text = ' '.join(norm)
        txt = (f'<b>Energy source:</b> {line} &nbsp;|&nbsp; <b>y:</b> {self._norm_text}'
               f'<br><b>Spectrum axis:</b> {self._calib()[2]}')
        if warns:
            txt += '<br><span style="color:#b36b00">⚠ ' + '<br>⚠ '.join(warns) + '</span>'
        self._lbl_status.setText(txt)
        cur = self._cmb_send.currentText()
        self._cmb_send.clear()
        self._cmb_send.addItems(list(series))
        i = self._cmb_send.findText(cur)
        self._cmb_send.setCurrentIndex(max(i, 0))
        self._fill_file_list(E)
        self._sync_table()                                # keV columns follow the calibration
        self._draw_spectrum()
        self._draw_roi_plot()

    # ── file selection ────────────────────────────────────────────────────────
    def _fill_file_list(self, E):
        cur = self._sp_pt.value()
        self._lst_files.blockSignals(True)
        self._lst_files.clear()
        self._lst_files.addItem('Σ  sum of all files')
        for p, e in zip(self._points, E):
            es = f'{e:.4f} keV' if np.isfinite(e) else 'no energy'
            self._lst_files.addItem(f'{p.number:>4}   {es}   {Path(p.path).name}')
        self._lst_files.setCurrentRow(min(cur, len(self._points)))
        self._lst_files.blockSignals(False)

    def _open_file_in_nexpy(self, item):
        from .core.nexpy_launcher import open_in_nexpy
        k = self._lst_files.row(item) - 1               # row 0 is the Σ entry
        if 0 <= k < len(self._points):
            open_in_nexpy(self._points[k].path, self)

    def _sync_list(self, k):
        if self._lst_files.currentRow() != k:
            self._lst_files.blockSignals(True)
            self._lst_files.setCurrentRow(k)
            self._lst_files.blockSignals(False)

    def _remove_selected(self):
        rows = {i.row() for i in self._lst_files.selectedIndexes() if i.row() > 0}   # row 0 = sum
        if not rows or not self._points:
            return
        gone = {self._points[r - 1].number for r in rows}
        if len(gone) >= len(self._points):
            QMessageBox.information(self, 'Remove files', 'At least one file must remain.')
            return
        self._removed |= gone
        self._apply_removed()

    def _restore_removed(self):
        if self._removed:
            self._removed = set()
            self._apply_removed()

    def _apply_removed(self):
        k = self._sp_pt.value()
        keep = self._points[k - 1].number if 0 < k <= len(self._points) else None
        self._points = [p for p in self._all_points if p.number not in self._removed]
        nums = [p.number for p in self._points]
        self._sp_pt.blockSignals(True)
        self._sp_pt.setRange(0, len(self._points))
        self._sp_pt.setValue(nums.index(keep) + 1 if keep in nums else 0)
        self._sp_pt.blockSignals(False)
        n = len(self._removed)
        self._lbl_removed.setText(f'{n} removed: ' + ', '.join(map(str, sorted(self._removed)[:8]))
                                  + ('…' if n > 8 else '') if n else '')
        self._btn_restore.setEnabled(bool(n))
        self._refresh()

    def _on_roi_click(self, ev):
        """Click in the ROI plot -> show the spectrum of the nearest point."""
        if not self._result or ev.button() != Qt.MouseButton.LeftButton:
            return
        vb = self._pw_roi.plotItem.vb
        pos = ev.scenePos()
        if not vb.sceneBoundingRect().contains(pos):
            return
        x = vb.mapSceneToView(pos).x()
        if self._chk_rx.isChecked():
            x = 10 ** x
        E = self._result['E']
        ok = np.where(np.isfinite(E))[0]
        if ok.size:
            self._sp_pt.setValue(int(ok[np.argmin(np.abs(E[ok] - x))]) + 1)

    # ── plots ─────────────────────────────────────────────────────────────────
    def _draw_spectrum(self, *_):
        pw = self._pw_spec
        for r in self._regions:
            pw.removeItem(r)
        self._regions = []
        for it in list(pw.listDataItems()):
            pw.removeItem(it)
        if not self._points:
            return
        k = self._sp_pt.value()
        s = self._sum_spectrum() if k == 0 else self._points[k - 1].spectrum
        if k == 0:
            pw.setTitle(f'Sum of all {len(self._points)} files')
        else:
            p = self._points[k - 1]
            e = self._result['E'][k - 1] if self._result else np.nan
            src = self._result['sources'][k - 1] if self._result else ''
            es = f'{e:.4f} keV ({src})' if np.isfinite(e) else 'energy unknown'
            pw.setTitle(f'{Path(p.path).name}  —  file {p.number}, {es}')
        g, o = self._gain()
        x = np.arange(len(s)) * g + o
        pw.setLabel('bottom', 'Energy (keV)' if self._calib()[0] != 1.0 or self._calib()[1] != 0.0 else 'channel')
        logx = self._chk_sx.isChecked()
        pw.setLogMode(x=logx, y=self._chk_sy.isChecked())
        keep = x > 0 if logx else np.ones(len(x), dtype=bool)      # log x cannot show x <= 0
        pw.plot(x[keep], np.maximum(s, 0.5)[keep], pen=pg.mkPen('#333333', width=1))

        def view(v):                                   # data x -> view x (log10 under log x)
            return float(np.log10(max(v, 1e-6))) if logx else float(v)

        for i, r in enumerate(self._rois):
            reg = pg.LinearRegionItem(values=(view(r['lo'] * g + o), view(r['hi'] * g + o)),
                                      brush=pg.mkBrush(_COLORS[i % 6] + '40'),
                                      pen=pg.mkPen(_COLORS[i % 6]))
            reg.sigRegionChangeFinished.connect(lambda _=None, i=i: (self._on_region_moved(i), self._refresh()))
            pw.addItem(reg)
            self._regions.append(reg)

    def _on_deriv_mode(self, *_):
        """Derivatives are unusable unsmoothed: suggest 5 points, and drop that suggestion again
        for the plain signal -- unless the user has chosen a value themselves."""
        if self._auto_smooth:
            self._sp_dsmooth.blockSignals(True)
            self._sp_dsmooth.setValue(5 if self._cmb_deriv.currentIndex() > 0 else 1)
            self._sp_dsmooth.blockSignals(False)
        self._draw_roi_plot()

    def _on_smooth_edited(self, *_):
        self._auto_smooth = False
        self._draw_roi_plot()

    def _draw_roi_plot(self):
        pw = self._pw_roi
        pw.clear()
        if pw.plotItem.legend is not None:
            pw.plotItem.legend.clear()
        if not self._result:
            return
        E = self._result['E']
        ok = np.isfinite(E)
        order = self._cmb_deriv.currentIndex()
        self._chk_ry.setEnabled(order == 0)               # derivatives change sign: linear y only
        sm = self._sp_dsmooth.value()
        smoothing = sm >= 5
        self._chk_raw.setEnabled(smoothing)
        for i, (name, (y, s)) in enumerate(self._result['series'].items()):
            m = ok & np.isfinite(y)
            if not m.any():
                continue

            def curve(smooth):
                if order == 0:
                    return X.smoothed(E[m], y[m], smooth)
                return X.derivative(E[m], y[m], order, smooth)

            if smoothing and self._chk_raw.isChecked():   # unsmoothed data behind the smoothed curve
                xr, yr = curve(1)
                if len(xr):
                    pw.plot(xr, yr, pen=pg.mkPen('#bbbbbb', width=1), symbol='o', symbolSize=3,
                            symbolBrush='#bbbbbb', symbolPen=None)
            xs, ys = curve(sm)
            if len(xs):
                pw.plot(xs, ys, pen=pg.mkPen(_COLORS[i % 6], width=2 if smoothing else 1.5),
                        symbol=None if smoothing else 'o', symbolSize=4,
                        symbolBrush=_COLORS[i % 6], name=name)
        pw.setLabel('left', self._norm_text if order == 0 else
                    f'{("d", "d²")[order - 1]}({self._norm_text}) / {("dE", "dE²")[order - 1]}  '
                    f'(per {"keV" if order == 1 else "keV²"})')
        pw.setLogMode(x=self._chk_rx.isChecked(), y=self._chk_ry.isChecked() and order == 0)
        k = self._sp_pt.value()
        if k and np.isfinite(E[k - 1]):
            x = np.log10(E[k - 1]) if self._chk_rx.isChecked() and E[k - 1] > 0 else E[k - 1]
            pw.addItem(pg.InfiniteLine(pos=float(x), angle=90,
                                       pen=pg.mkPen('#555555', style=Qt.PenStyle.DashLine)))

    # ── output ────────────────────────────────────────────────────────────────
    def result(self) -> dict | None:
        """{'E', 'sources', 'series': {name: (y, sigma)}, ...} of the current settings."""
        return self._result

    def _payload(self):
        """{'E','y','i0','label'} of the chosen ROI (finite points, sorted by energy) or None."""
        name = self._cmb_send.currentText()
        if not self._result or name not in self._result['series']:
            return None
        E = self._result['E']
        y, _ = self._result['series'][name]
        m = np.isfinite(E) & np.isfinite(y)
        if m.sum() < 3:
            QMessageBox.warning(self, 'XRF', 'Fewer than 3 valid points with an energy.')
            return None
        o = np.argsort(E[m])
        return dict(E=E[m][o], y=y[m][o], i0=None,
                    label=f'MCA {name} ({self._folder.split("/")[-2] if "/" in self._folder else ""}; '
                          f'E: {self._result["source_line"]})')

    def open_compare(self):
        """Open (or raise) the window that compares absorption data of several samples."""
        from .xrf_compare import XRFCompareDialog
        if getattr(self, '_compare', None) is None:
            self._compare = XRFCompareDialog(get_current=self._payload_quiet, parent=self)
        self._compare.show()
        self._compare.raise_()
        self._compare.activateWindow()
        return self._compare

    def _payload_quiet(self):
        """Like _payload but without a warning box (used by the compare window)."""
        if not self._result or self._cmb_send.currentText() not in self._result['series']:
            return None
        E = self._result['E']
        y, _ = self._result['series'][self._cmb_send.currentText()]
        if (np.isfinite(E) & np.isfinite(y)).sum() < 3:
            return None
        return self._payload()

    def _send(self):
        pl = self._payload()
        if pl:
            self.send_xrf.emit(pl)

    def _send_fprime(self):
        pl = self._payload()
        if pl:
            self.send_fprime.emit(pl)

    def _export(self):
        if not self._result:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export ROI table', 'xrf_rois.csv',
                                              'CSV (*.csv)')
        if path:
            self.write_csv(path)

    def write_csv(self, path: str):
        r = self._result
        pts = self._points
        cols = ['file', 'energy_keV', 'energy_source', 'ICR_over_OCR', 'live_time']
        data = [[p.number for p in pts], r['E'], r['sources'],
                [X.deadtime_factor(p.meta, self._ed_icr.text().strip(), self._ed_ocr.text().strip())
                 for p in pts],
                [p.meta.get(self._ed_live.text().strip(), np.nan) for p in pts]]
        for name, (y, s) in r['series'].items():
            cols += [f'{name}', f'{name}_sigma']
            data += [y, s]
        with open(path, 'w') as fh:
            fh.write(f'# folder: {self._folder}\n# scan record: {self._record_path or "none"}\n')
            fh.write(f'# energy source: {r["source_line"]}\n# y: {self._norm_text}\n')
            for ro in self._rois:
                fh.write(f'# ROI {ro["name"]}: channels {ro["lo"]}-{ro["hi"]}\n')
            for w in r['warnings']:
                fh.write(f'# warning: {w}\n')
            fh.write(','.join(cols) + '\n')
            for i in range(len(pts)):
                fh.write(','.join(str(d[i]) if isinstance(d[i], str) else f'{d[i]:.8g}'
                                  for d in data) + '\n')
