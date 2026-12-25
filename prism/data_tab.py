"""Data loading tab — add I(q,E) files, assign energies, preview plots."""

from pathlib import Path
import functools
import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QFileDialog, QAbstractItemView,
    QLabel, QDoubleSpinBox, QMessageBox, QSplitter, QCheckBox, QSlider,
    QComboBox, QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
import pyqtgraph as pg

from .core.io import load_file, load_many, interpolate_to_common_q, set_calibration
from .core.crosshair import add_crosshair
from .core.nexpy_launcher import is_hdf, open_in_nexpy
from .core import fluor as _fluor_core
from .core import kk as _kk
from .fluor_dialogs import XRFColumnsDialog, FluorFitDialog, EdgeOffsetDialog



def _energy_color(t: float) -> tuple[int, int, int]:
    """Blue (t=0) → cyan → green → yellow → red (t=1)."""
    stops = [(0.0, (0, 0, 255)), (0.33, (0, 200, 255)),
             (0.5, (0, 220, 0)), (0.67, (255, 220, 0)), (1.0, (255, 0, 0))]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]; t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(int(c0[k] + f * (c1[k] - c0[k])) for k in range(3))
    return (255, 0, 0)


@functools.lru_cache(maxsize=None)
def _cached_edge_energy(Z: int, shell: str) -> float:
    """Edge energy lookup is a database query; the element scan makes ~750 of them
    per call, so remember the results."""
    from .anomalous_tab import _edge_energy_keV
    return _edge_energy_keV(Z, shell)


class DataTab(QWidget):
    datasets_changed = pyqtSignal(list)   # active datasets sorted by E
    fp_fpp_ready     = pyqtSignal(list)   # list of {'Z','label','fp','fpp'} dicts
    kk_requested     = pyqtSignal(int, int, str)   # element slot, Z, shell -> open f'/f'' tab

    # Column indices (rows are selected to choose what is analysed)
    _COL_COLOR  = 0        # colour button: curve / slice-point colour of the dataset
    _COL_GROUP  = 1
    _COL_ENERGY = 2
    _COL_CF     = 3
    _COL_THICK  = 4
    _COL_QRANGE = 5
    _COL_NPTS   = 6
    _COL_SNR    = 7
    _COL_FILE   = 8
    COLS = ['Color', 'Set', 'Energy (keV)', 'CF', 'Thickness', 'q range (Å⁻¹)', 'N pts', 'σ/I', 'File']

    def __init__(self, parent=None):
        super().__init__(parent)
        self._datasets: list[dict]  = []
        self._curves:   list        = []
        self._next_group = 1     # id of the next import batch ('Set' column)
        # Per-element state (3 slots)
        self._elem_Z:     list[int]        = [0, 0, 0]
        self._elem_shell: list[str]        = ['', '', '']
        self._elem_fp:    list             = [np.array([]), np.array([]), np.array([])]
        self._elem_fpp:   list             = [np.array([]), np.array([]), np.array([])]
        # Kramers-Kronig f'/f'' from a measured edge (core.kk.KKResult) replacing the
        # tabulated values for that element slot; None = use tabulated.
        self._elem_override: list          = [None, None, None]
        self._elem_chk:   list             = []   # filled in _build_ui
        self._elem_combo: list             = []
        self._elem_src:   list             = []   # 'Tabulated' / 'Calculated (KK)' per slot
        self._elem_lbl_edge:   list        = []
        self._elem_lbl_status: list        = []
        self._edge_combo:  list            = []   # edge (shell) combo per slot
        self._btn_calc:    list            = []   # 'Calculate f′/f″' per slot
        self._elem_dE:     list            = []   # edge offset (eV) spin box per slot
        # Fluorescence background estimate (None until Estimate is pressed)
        self._fluor: dict | None           = None
        self._fluor_lines: list            = []   # (InfiniteLine, value)
        self._fluor_q_touched              = False
        self._xrf: dict | None             = None   # loaded XRF table (method 2)
        # Stuhrmann slice panels
        self._slice_panels: list           = []   # pg.PlotWidget per active elem
        self._slice_items:  list           = []   # list of lists of items
        self._stuhr_right_split            = None
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        from .flowlayout import FlowLayout
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(3)

        # Toolbar
        btn_row = FlowLayout()
        self._btn_add       = QPushButton('Add files…')
        self._btn_remove    = QPushButton('Remove selected')
        self._btn_clear     = QPushButton('Clear all')
        self._btn_sel_all   = QPushButton('Select all')
        self._btn_sel_all.setToolTip('Select every row (Ctrl/Shift-click selects several).')
        self._btn_sel_group = QPushButton('Select set')
        self._btn_sel_group.setToolTip('Extend the selection to every row of the same import set\n'
                                       '(files added together form one set), e.g. to remove it.')
        self._btn_desel_all = QPushButton('Clear selection')
        self._btn_desel_all.setToolTip('Unselect all rows.  With no rows selected, ALL datasets '
                                       'are analysed.')
        self._btn_damage = QPushButton('Check beam damage…')
        self._btn_damage.setToolTip('Test whether repeated frames at the same energy are\n'
                                    'statistically equivalent (no time evolution / radiation damage).\n'
                                    'Uses the selected rows (all rows if none selected).')
        self._btn_edep = QPushButton('Energy vs time…')
        self._btn_edep.setToolTip('Statistics to separate real energy dependence from time evolution\n'
                                  '(beam damage) in an energy scan with several frames per energy.')
        self._btn_design = QPushButton('Suggest next energy…')
        self._btn_design.setToolTip('Which energy to measure next for an unambiguous decomposition,\n'
                                    'from the frames loaded so far (offline experiment design).')
        self._btn_save_list = QPushButton('Save list…')
        self._btn_save_list.setToolTip(
            'Save the current file list (paths, energies, element selections)\n'
            'to a JSON file so the session can be restored in one click.')
        self._btn_load_list = QPushButton('Load list…')
        self._btn_load_list.setToolTip(
            'Load a previously saved file list — reloads all data files\n'
            'and restores element selections and q-grid settings.')
        self._lbl_status = QLabel()
        for w in (self._btn_add, self._btn_remove, self._btn_clear,
                  self._btn_sel_all, self._btn_sel_group, self._btn_desel_all, self._btn_damage, self._btn_edep, self._btn_design,
                  self._btn_save_list, self._btn_load_list, self._lbl_status):
            btn_row.addWidget(w)
        btn_row.addStretch()
        lay.addLayout(btn_row)

        cal_row = FlowLayout()
        cal_row.addWidget(QLabel('Set for selected rows (all if none):'))
        self._spin_cf = QDoubleSpinBox(); self._spin_th = QDoubleSpinBox()
        for sp in (self._spin_cf, self._spin_th):
            sp.setDecimals(6); sp.setRange(1e-9, 1e12); sp.setValue(1.0)
            sp.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        self._btn_set_cf = QPushButton('Set CF')
        self._btn_set_th = QPushButton('Set Thickness')
        self._btn_set_cf.setToolTip('I and σ are multiplied by CF / Thickness.')
        self._btn_set_th.setToolTip('I and σ are multiplied by CF / Thickness.')
        self._btn_set_cf.clicked.connect(lambda: self._set_cal_selected(cf=self._spin_cf.value()))
        self._btn_set_th.clicked.connect(lambda: self._set_cal_selected(th=self._spin_th.value()))
        for w in (QLabel('CF'), self._spin_cf, self._btn_set_cf,
                  QLabel('Thickness'), self._spin_th, self._btn_set_th):
            cal_row.addWidget(w)
        lay.addLayout(cal_row)

        norm_row = cal_row
        norm_row.addWidget(QLabel('   '))
        norm_row.addWidget(QLabel('Match scale in q range (per set):'))
        self._norm_lo = QDoubleSpinBox(); self._norm_hi = QDoubleSpinBox()
        for sp, v in ((self._norm_lo, 0.01), (self._norm_hi, 0.04)):
            sp.setDecimals(4); sp.setRange(1e-4, 10.0); sp.setSingleStep(0.005); sp.setValue(v)
        self._btn_norm = QPushButton('Match scale')
        self._btn_norm.setToolTip(
            'Multiply the CF of each selected row (all rows if none selected) so that its mean\n'
            'intensity in this q range equals the median of its set.  Removes per-energy scale\n'
            "errors (monitor response, drift) when no anomalous signal is expected in the range.\n"
            'Rows of different sets (samples) are not matched to each other.')
        self._btn_norm_undo = QPushButton('Undo match')
        self._btn_norm_undo.setToolTip('Restore the CF values from before Match scale.')
        for w in (self._norm_lo, QLabel('to'), self._norm_hi, QLabel('Å⁻¹'),
                  self._btn_norm, self._btn_norm_undo):
            norm_row.addWidget(w)

        # ── Resonant element rows (up to 3 elements) ─────────────────────────
        elem_grid = QVBoxLayout()
        elem_grid.setSpacing(2)
        for i in range(3):
            grp = QHBoxLayout()
            grp.setSpacing(4)
            grp.addWidget(QLabel(f'Element {i+1}:'))
            chk = QCheckBox()
            if i == 0:
                chk.setChecked(True)
                chk.setEnabled(False)
            else:
                chk.setChecked(False)
            self._elem_chk.append(chk)
            grp.addWidget(chk)

            combo = QComboBox()
            combo.addItem('(select element)')
            for lbl in self._element_labels():
                combo.addItem(lbl)
            combo.setMinimumWidth(110)
            combo.setToolTip('1. Choose the resonant element.')
            if i != 0:
                combo.setEnabled(False)
            self._elem_combo.append(combo)
            grp.addWidget(combo)

            ecombo = QComboBox()
            ecombo.setMinimumWidth(130)
            ecombo.setToolTip('2. Choose the absorption edge.')
            ecombo.setEnabled(False)
            self._edge_combo.append(ecombo)
            grp.addWidget(ecombo)

            bcalc = QPushButton("Calculate f′/f″")
            bcalc.setToolTip("3. Compute f′ and f″ of this element at the energies of the\n"
                             "selected datasets (nothing is calculated until you press this).")
            bcalc.setEnabled(False)
            self._btn_calc.append(bcalc)
            grp.addWidget(bcalc)

            src = QComboBox()
            src.addItems(['f′/f″: tabulated', 'f′/f″: calculated (KK)'])
            src.setToolTip("Tabulated: Chantler tables.\nCalculated: opens the f′/f″ tab, where\n"
                           "you load an absorption scan or a saved calculation.")
            if i != 0:
                src.setEnabled(False)
            self._elem_src.append(src)
            grp.addWidget(src)
            src.currentIndexChanged.connect(
                lambda idx, ei=i: self._on_source_changed(idx, ei))

            lbl_edge = QLabel('—')
            self._elem_lbl_edge.append(lbl_edge)
            grp.addWidget(QLabel('Edge:'))
            grp.addWidget(lbl_edge)
            dsp = QDoubleSpinBox()
            dsp.setRange(-500.0, 500.0); dsp.setDecimals(2); dsp.setSingleStep(0.5)
            dsp.setSuffix(' eV'); dsp.setFixedWidth(95)
            dsp.setToolTip('Edge offset = measured edge − tabulated edge.  f′/f″ are evaluated at\n'
                           'E − offset.  Fill it with "Edge offset from plateau" (fluorescence\n'
                           'section) or type your own value (e.g. from a foil calibration).\n'
                           'Ignored for f′/f″ obtained by KK (those carry their own energy shift).')
            dsp.valueChanged.connect(lambda _v, ei=i: self._on_offset_changed(ei))
            self._elem_dE.append(dsp)
            grp.addWidget(QLabel('Offset:'))
            grp.addWidget(dsp)

            lbl_st = QLabel()
            lbl_st.setStyleSheet('font-size: 11px;')
            lbl_st.setSizePolicy(QSizePolicy.Policy.Ignored,
                                  QSizePolicy.Policy.Preferred)
            self._elem_lbl_status.append(lbl_st)
            grp.addWidget(lbl_st, 1)          # stretch: an Ignored-policy label gets no width otherwise
            elem_grid.addLayout(grp)

            # Wire signals — capture i in default arg
            combo.currentIndexChanged.connect(
                lambda idx, ei=i: self._on_element_chosen(idx, ei))
            ecombo.currentIndexChanged.connect(
                lambda idx, ei=i: self._on_edge_chosen(idx, ei))
            bcalc.clicked.connect(lambda _=False, ei=i: self._compute_fp_fpp(ei))
            chk.toggled.connect(
                lambda checked, ei=i: self._on_elem_chk_toggled(checked, ei))

        lay.addLayout(elem_grid)

        # Splitter: table on left, plot on right
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Left panel: table + q-range controls ──────────────────────────────
        left = QWidget()
        left.setMaximumWidth(600)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(3)

        self._table = QTableWidget(0, len(self.COLS))
        self._table.setHorizontalHeaderLabels(self.COLS)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(self._COL_COLOR,  QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_GROUP,  QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_ENERGY, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_CF,     QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_THICK,  QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_QRANGE, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_NPTS,   QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_SNR,    QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self._COL_FILE,   QHeaderView.ResizeMode.Interactive)
        hdr.setDefaultSectionSize(160)   # initial File column width
        self._table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        left_lay.addWidget(self._table)

        qrow = FlowLayout()
        qrow.addWidget(QLabel('Common q range:'))
        self._q_min = QDoubleSpinBox(); self._q_min.setDecimals(5)
        self._q_min.setRange(0, 10); self._q_min.setValue(0.005)
        self._q_max = QDoubleSpinBox(); self._q_max.setDecimals(4)
        self._q_max.setRange(0, 10); self._q_max.setValue(0.35)
        self._n_pts = QDoubleSpinBox(); self._n_pts.setDecimals(0)
        self._n_pts.setRange(10, 5000); self._n_pts.setValue(300)
        for lbl, sp in [('q_min', self._q_min), ('q_max', self._q_max),
                         ('N pts', self._n_pts)]:
            qrow.addWidget(QLabel(lbl)); qrow.addWidget(sp)
        qrow.addStretch()
        left_lay.addLayout(qrow)

        frow = FlowLayout()
        frow.addWidget(QLabel('Fluorescence bg q range:'))
        self._fl_qmin = QDoubleSpinBox(); self._fl_qmin.setDecimals(5)
        self._fl_qmin.setRange(0, 10); self._fl_qmin.setValue(0.1)
        self._fl_qmax = QDoubleSpinBox(); self._fl_qmax.setDecimals(5)
        self._fl_qmax.setRange(0, 10); self._fl_qmax.setValue(0.145)
        for lbl, sp in [('from', self._fl_qmin), ('to', self._fl_qmax)]:
            frow.addWidget(QLabel(lbl)); frow.addWidget(sp)
        frow.addStretch()
        left_lay.addLayout(frow)

        fmeth = FlowLayout()
        fmeth.addWidget(QLabel('Method:'))
        self._fl_method = QComboBox()
        self._fl_method.addItems(['High-q plateau', 'XRF data', 'Absorption f″/E'])
        self._fl_method.setToolTip(
            'High-q plateau: constant per energy = plateau(E) - plateau(base energy).\n'
            'XRF data / Absorption: the plateau is modelled as kappa*s(E) + c with the\n'
            'energy dependence s(E) from an XRF measurement or from the element\'s f″;\n'
            'kappa is fitted once for all energies (less noise, no assumption that the\n'
            'far-from-edge energy has zero fluorescence). See "Fit plot".')
        fmeth.addWidget(self._fl_method)
        self._btn_xrf = QPushButton('Load XRF…')
        self._btn_xrf.setToolTip('Text file with energy, XRF ROI counts and optionally I0.')
        self._lbl_xrf = QLabel('')
        self._lbl_xrf.setStyleSheet('font-size: 11px; color: #888888;')
        self._fl_elem = QComboBox()
        self._fl_elem.addItems(['Element 1', 'Element 2', 'Element 3'])
        self._btn_fl_fit = QPushButton('Fit plot…')
        self._btn_fl_fit.setEnabled(False)
        for w in (self._btn_xrf, self._lbl_xrf, self._fl_elem, self._btn_fl_fit):
            fmeth.addWidget(w)
        left_lay.addLayout(fmeth)

        frow2 = FlowLayout()
        self._btn_fl_est = QPushButton('Estimate')
        self._btn_fl_est.setToolTip(
            'bb = mean I in the q range at the energy farthest from the edge(s).\n'
            'be = mean I in the same q range at every energy.\n'
            'Shown as dashed horizontal lines (bb in white).')
        self._btn_fl_edge = QPushButton('Edge offset…')
        self._btn_fl_edge.setToolTip(
            'Fit the high-q plateau vs energy (background + the element\'s f″ step) and put the\n'
            'fitted edge offset (measured − tabulated edge) into the Offset box of the element\n'
            'chosen in the list on the left.  You can edit the value afterwards.')
        self._btn_fl_edge.clicked.connect(self._estimate_edge_offset)
        self._btn_fl_sub = QPushButton('Subtract')
        self._btn_fl_sub.setToolTip(
            'Subtract (be − bb) from every dataset; the corrected data replace\n'
            'the plotted data and are used by all later tabs. Always computed\n'
            'from the original data, so pressing it again does not double-subtract.')
        self._chk_fl_use = QCheckBox('Use subtracted')
        self._chk_fl_use.setChecked(True)
        self._chk_fl_use.setEnabled(False)
        self._chk_fl_use.setToolTip(
            'Untick to switch every dataset back to the original data (without\n'
            'fluorescence subtraction) for plots and later tabs; tick to switch\n'
            'back. Enabled once Subtract has been applied. Re-run the analysis\n'
            'tabs after toggling.')
        self._lbl_fl = QLabel()
        self._lbl_fl.setWordWrap(True)
        frow2.addWidget(self._btn_fl_est)
        frow2.addWidget(self._btn_fl_edge)
        frow2.addWidget(self._btn_fl_sub)
        frow2.addWidget(self._chk_fl_use)
        left_lay.addLayout(frow2)
        left_lay.addWidget(self._lbl_fl)

        splitter.addWidget(left)
        splitter.setStretchFactor(0, 0)   # left panel: don't stretch

        # ── Right panel: waterfall (left) + Stuhrmann slice (right) ──────────
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)

        plot_ctrl = QHBoxLayout()
        self._chk_logx = QCheckBox('Log q')
        self._chk_logx.setChecked(True)
        self._chk_logy = QCheckBox('Log I')
        self._chk_logy.setChecked(True)
        self._chk_logx.toggled.connect(self._update_log)
        self._chk_logy.toggled.connect(self._update_log)
        self._chk_slice_logy = QCheckBox('Log I (slice)')
        self._chk_slice_logy.setChecked(True)
        self._chk_slice_logy.toggled.connect(self._on_slice_logy_toggled)
        plot_ctrl.addWidget(self._chk_logx)
        plot_ctrl.addWidget(self._chk_logy)
        plot_ctrl.addWidget(QLabel('   '))
        plot_ctrl.addWidget(self._chk_slice_logy)
        plot_ctrl.addStretch()
        right_lay.addLayout(plot_ctrl)

        inner_split = QSplitter(Qt.Orientation.Horizontal)

        # Left: I(q,E) waterfall with vertical q-selection line
        self._pw = pg.PlotWidget(title='I(q, E) — all loaded datasets')
        self._pw.setLabel('bottom', 'q (Å⁻¹)')
        self._pw.setLabel('left', 'I(q) (cm⁻¹)')
        self._pw.setLogMode(x=True, y=True)
        self._st_vline = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen('#ffffff', width=1.5,
                         style=Qt.PenStyle.DashLine))
        self._pw.addItem(self._st_vline)
        inner_split.addWidget(self._pw)

        # Right: vertical splitter containing N element slice panels
        self._stuhr_right_split = QSplitter(Qt.Orientation.Vertical)
        inner_split.addWidget(self._stuhr_right_split)
        inner_split.setSizes([580, 420])

        right_lay.addWidget(inner_split, 1)

        # Q slider
        sl_row = QHBoxLayout()
        sl_row.addWidget(QLabel('q  ='))
        self._sl_q = QSlider(Qt.Orientation.Horizontal)
        self._sl_q.setMinimum(0)
        self._sl_q.setMaximum(0)
        self._sl_q.setValue(0)
        self._sl_q.setEnabled(False)
        self._sl_q.valueChanged.connect(self._on_q_slider)
        sl_row.addWidget(self._sl_q, 1)
        from PyQt6.QtWidgets import QLineEdit
        self._ed_q = QLineEdit()
        self._ed_q.setFixedWidth(80)
        self._ed_q.setToolTip('Type a q value (Å⁻¹) and press Enter: the slider jumps to the nearest q point.')
        self._ed_q.editingFinished.connect(self._on_q_edited)
        sl_row.addWidget(self._ed_q)
        for txt, d, tip in (('▼', -1, 'Previous (lower) q point  [← key]'),
                            ('▲', +1, 'Next (higher) q point  [→ key]')):
            b = QPushButton(txt)
            b.setFixedWidth(26); b.setAutoRepeat(True); b.setAutoRepeatInterval(60)
            b.setToolTip(tip); b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, dd=d: self._step_q(dd))
            sl_row.addWidget(b)
        self._sl_q.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._sl_q.setToolTip('Drag, or use ← → (PageUp/PageDown: bigger steps) when the slider or a plot has focus.')
        self._lbl_q_val = QLabel('—')
        self._lbl_q_val.setFixedWidth(130)
        sl_row.addWidget(self._lbl_q_val)
        right_lay.addLayout(sl_row)

        self._coord_lbl = QLabel()
        self._coord_lbl.setStyleSheet('font-family: monospace; color: #aaaaaa;')
        self._coord_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                      QSizePolicy.Policy.Preferred)
        right_lay.addWidget(self._coord_lbl)

        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)   # right panel: absorbs all extra space
        splitter.setSizes([420, 580])

        lay.addWidget(splitter, 1)

        self._ch = [add_crosshair(self._pw, label=self._coord_lbl)]
        self._slice_crosshairs: list = []   # extended in _rebuild_slice_panels

        # ── Signal connections ────────────────────────────────────────────────
        self._btn_add.clicked.connect(self._add_files)
        self._btn_remove.clicked.connect(self._remove_selected)
        self._btn_clear.clicked.connect(self._clear_clicked)
        self._btn_sel_all.clicked.connect(self._table.selectAll)
        self._btn_sel_group.clicked.connect(self._select_group)
        self._btn_norm.clicked.connect(self._match_scale)
        self._btn_norm_undo.clicked.connect(self._undo_match_scale)
        self._btn_desel_all.clicked.connect(self._table.clearSelection)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._btn_damage.clicked.connect(self._check_damage)
        self._btn_edep.clicked.connect(self._check_energy_time)
        self._btn_design.clicked.connect(self._suggest_energy)
        self._btn_save_list.clicked.connect(self._save_filelist)
        self._btn_load_list.clicked.connect(self._load_filelist)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._table_menu)
        self._table.currentItemChanged.connect(
            lambda cur, _: self._on_row_changed(cur.row() if cur else -1))
        self._btn_fl_est.clicked.connect(self._fluor_estimate)
        self._fl_method.currentIndexChanged.connect(self._on_fluor_method_changed)
        self._fl_elem.currentIndexChanged.connect(lambda *_: self._clear_fluor())
        self._btn_xrf.clicked.connect(self._load_xrf)
        self._btn_fl_fit.clicked.connect(self._show_fluor_fit)
        self._on_fluor_method_changed()
        self._btn_fl_sub.clicked.connect(self._fluor_subtract)
        self._chk_fl_use.toggled.connect(self._fluor_use_toggled)
        self._fl_qmin.valueChanged.connect(self._on_fluor_q_changed)
        self._fl_qmax.valueChanged.connect(self._on_fluor_q_changed)
        self._q_min.valueChanged.connect(self._update_slider_range)
        self._q_max.valueChanged.connect(self._update_slider_range)
        self._n_pts.valueChanged.connect(self._update_slider_range)

        # Create initial single slice panel
        self._rebuild_slice_panels(1)

    # ── Slots ─────────────────────────────────────────────────────────────────
    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Open SAXS data files', '',
            'Data files (*.dat *.txt *.chi *.h5 *.hdf5 *.nxs);;All files (*)')
        n0 = len(self._datasets)
        for p in paths:
            try:
                for ds in load_many(p):
                    ds['active'] = True      # derived from the row selection
                    ds['group'] = self._next_group
                    self._datasets.append(ds)
            except Exception as e:
                QMessageBox.warning(self, 'Load error', f'{Path(p).name}: {e}')
        if len(self._datasets) > n0:         # files added together form one set
            self._next_group += 1
        self._sort_and_emit()

    def _select_group(self):
        """Extend the row selection to every row of the sets already touched."""
        sel = self._selected_rows()
        if not sel:
            QMessageBox.information(self, 'Nothing selected',
                                    'Select a row first; its whole set will be selected.')
            return
        groups = {self._datasets[r].get('group') for r in sel}
        sm, md = self._table.selectionModel(), self._table.model()
        self._table.blockSignals(True)       # one update at the end, not one per row
        for r, d in enumerate(self._datasets):
            if d.get('group') in groups:
                sm.select(md.index(r, 0),
                          sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
        self._table.blockSignals(False)
        self._on_selection_changed()

    def add_datasets(self, datasets: list[dict]) -> int:
        """Add ready-made datasets (e.g. from the Resonance check tab) as one new set."""
        n = 0
        for ds in datasets:
            ds = dict(ds)
            ds['active'] = True
            ds['group'] = self._next_group
            self._datasets.append(ds)
            n += 1
        if n:
            self._next_group += 1
            self._sort_and_emit()
        return n

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self._table.selectedIndexes()},
                      reverse=True)
        if not rows:
            QMessageBox.information(
                self, 'Nothing selected',
                'Click a row in the table to select it (Ctrl/Shift-click for '
                'several), then press Remove selected.')
            return
        n = len(rows)
        if not self._confirm(
                'Remove selected data?',
                f'Remove {n} selected dataset{"s" if n != 1 else ""} from the list?\n'
                '(The files on disk are not touched.)'):
            return
        self._table.blockSignals(True)
        for r in rows:
            self._table.removeRow(r)
            curve = self._curves.pop(r)
            self._pw.removeItem(curve)
            self._datasets.pop(r)
        self._table.blockSignals(False)
        self._table.clearSelection()
        self._sort_and_emit()

    def _check_damage(self):
        from .stability_dialog import StabilityDialog
        rows = [r for r, d in enumerate(self._datasets) if d.get('active', True)]
        if len(rows) < 3:
            QMessageBox.information(self, 'Beam damage check',
                                    'Load (or select) at least 3 frames taken at the same energy.')
            return

        def select(idx):                      # positions in `rows` -> table selection
            sm, md = self._table.selectionModel(), self._table.model()
            self._table.clearSelection()
            self._table.blockSignals(True)
            for i in idx:
                sm.select(md.index(rows[i], 0),
                          sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
            self._table.blockSignals(False)
            self._on_selection_changed()

        StabilityDialog([self._datasets[r] for r in rows], select, self).exec()

    def _check_energy_time(self):
        from .edep_dialog import EnergyTimeDialog
        ds = [d for d in self._datasets if d.get('active', True) and d.get('energy') is not None]
        if len(ds) < 6 or len({round(d['energy'], 4) for d in ds}) < 2:
            QMessageBox.information(self, 'Energy vs time',
                                    'Needs at least 2 energies and several frames (load the frames '
                                    'of all energies; select rows to restrict).')
            return

        def elements():
            out = []
            for e in self.active_elements:
                spec = {'Z': e['Z'], 'shell': e['shell']}
                ov = self._elem_override[e['index']]
                if ov is not None:
                    spec['kk'] = ov
                out.append(spec)
            return out

        EnergyTimeDialog(ds, elements, self).exec()

    def _element_specs(self) -> list:
        out = []
        for e in self.active_elements:
            spec = {'Z': e['Z'], 'shell': e['shell']}
            ov = self._elem_override[e['index']]
            if ov is not None:
                spec['kk'] = ov
            out.append(spec)
        return out

    def _suggest_energy(self):
        from .design_dialog import DesignDialog
        specs = self._element_specs()
        if not specs:
            QMessageBox.information(self, 'Suggest next energy',
                                    'Choose the resonant element and edge first (element selector above).')
            return
        ds = [d for d in self._datasets if d.get('active', True) and d.get('energy') is not None]
        DesignDialog(ds, specs, self).exec()

    def _selected_rows(self) -> set[int]:
        return {i.row() for i in self._table.selectionModel().selectedRows()}

    def _apply_selection(self):
        """Selected rows are analysed; with nothing selected every row is."""
        sel = self._selected_rows()
        for r, ds in enumerate(self._datasets):
            on = (not sel) or r in sel
            ds['active'] = on
            if r < len(self._curves):
                self._curves[r].setVisible(on)      # only the selected data are drawn
        n = len(self._datasets)
        n_on = sum(1 for d in self._datasets if d.get('active', True))
        self._lbl_status.setText(f'{n} datasets loaded, {n_on} used'
                                 + ('' if sel else ' (none selected: all used)'))

    def _on_selection_changed(self):
        if self._table.signalsBlocked():
            return
        self._apply_selection()
        self._emit_active()

    def _confirm(self, title: str, text: str) -> bool:
        """Yes/No question, default No."""
        return QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _clear_clicked(self):
        """'Clear all' button: ask first (the list-loading code calls _clear directly,
        after its own question)."""
        n = len(self._datasets)
        if n == 0:
            return
        if self._confirm('Clear all data?',
                         f'Remove all {n} loaded dataset{"s" if n != 1 else ""}?\n'
                         '(The files on disk are not touched.)'):
            self._clear()

    def _clear(self):
        self._table.setRowCount(0)
        for c in self._curves:
            self._pw.removeItem(c)
        self._curves.clear()
        self._datasets.clear()
        self._sort_and_emit()

    def _refresh_row(self, k: int):
        """Redraw curve and σ/I of row k after its intensities changed."""
        ds = self._datasets[k]
        m = ds['I'] > 0
        self._curves[k].setData(ds['q'][m], ds['I'][m])
        self._table.item(k, self._COL_SNR).setText(
            f"{float(np.median(ds['sigma'] / np.maximum(ds['I'], 1e-30))):.3f}")

    def _set_cal_selected(self, cf=None, th=None):
        sel = sorted(self._selected_rows()) or list(range(len(self._datasets)))
        self._table.blockSignals(True)
        for k in sel:
            ds = self._datasets[k]
            if set_calibration(ds, cf, th):
                self._table.item(k, self._COL_CF).setText(f"{ds['CF']:g}")
                self._table.item(k, self._COL_THICK).setText(f"{ds['Thickness']:g}")
                self._refresh_row(k)
        self._table.blockSignals(False)
        if sel:
            self._emit_active()

    def _band_mean(self, ds: dict, lo: float, hi: float) -> float:
        q = ds['q']
        if q.min() > lo or q.max() < hi:
            return float('nan')
        g = np.linspace(lo, hi, 60)
        return float(np.mean(np.interp(g, q, ds['I'])))

    def _match_scale(self):
        """Per set: scale each selected dataset (via CF) to the set's median level in [lo, hi]."""
        lo, hi = sorted((self._norm_lo.value(), self._norm_hi.value()))
        if hi - lo < 1e-4 or not self._datasets:
            return
        sel = sorted(self._selected_rows()) or list(range(len(self._datasets)))
        by_set: dict = {}
        for k in sel:
            by_set.setdefault(self._datasets[k].get('group'), []).append(k)
        skipped, done = 0, 0
        self._table.blockSignals(True)
        for rows in by_set.values():
            m = {k: self._band_mean(self._datasets[k], lo, hi) for k in rows}
            ok = {k: v for k, v in m.items() if np.isfinite(v) and v > 0}
            skipped += len(rows) - len(ok)
            if len(ok) < 2:
                continue
            target = float(np.median(list(ok.values())))
            for k, v in ok.items():
                ds = self._datasets[k]
                ds.setdefault('CF_before_match', ds['CF'])
                if set_calibration(ds, cf=ds['CF'] * target / v):
                    self._table.item(k, self._COL_CF).setText(f"{ds['CF']:g}")
                    self._refresh_row(k)
                    done += 1
        self._table.blockSignals(False)
        self._lbl_status.setText(f'Scale matched in {lo:g}–{hi:g} Å⁻¹: {done} datasets'
                                 + (f' ({skipped} skipped: q range not covered)' if skipped else ''))
        self._emit_active()

    def _undo_match_scale(self):
        sel = sorted(self._selected_rows()) or list(range(len(self._datasets)))
        self._table.blockSignals(True)
        for k in sel:
            ds = self._datasets[k]
            cf0 = ds.pop('CF_before_match', None)
            if cf0 is not None and set_calibration(ds, cf=cf0):
                self._table.item(k, self._COL_CF).setText(f"{ds['CF']:g}")
                self._refresh_row(k)
        self._table.blockSignals(False)
        self._emit_active()

    def _on_item_changed(self, item: QTableWidgetItem):
        row = item.row()
        if row >= len(self._datasets):
            return
        col = item.column()

        if col in (self._COL_CF, self._COL_THICK):
            ds = self._datasets[row]
            try:
                v = float(item.text())
            except ValueError:
                v = float('nan')
            kw = {'cf': v} if col == self._COL_CF else {'thickness': v}
            if set_calibration(ds, **kw):
                item.setBackground(QColor('white'))
                self._table.blockSignals(True)
                item.setText(f"{ds['CF' if col == self._COL_CF else 'Thickness']:g}")
                self._refresh_row(row)
                self._table.blockSignals(False)
                self._emit_active()
            else:
                item.setBackground(QColor('#ffcccc'))
            return

        if col == self._COL_ENERGY:
            try:
                e = float(item.text())
                self._datasets[row]['energy'] = e
                item.setBackground(QColor('white'))
                self._recolor_curves()
                self._emit_active()
            except ValueError:
                item.setBackground(QColor('#ffcccc'))

    def _on_cell_double_clicked(self, row: int, col: int):
        """Double-click a non-editable cell of an HDF5/NeXus-sourced row → open it in NeXpy."""
        if col in (self._COL_ENERGY, self._COL_CF, self._COL_THICK) or not (
                0 <= row < len(self._datasets)):
            return                                   # those cells are edited in place
        path = self._datasets[row].get('path')
        if is_hdf(path):
            open_in_nexpy(path, self)

    def _table_menu(self, pos):
        from PyQt6.QtWidgets import QMenu
        r = self._table.rowAt(pos.y())
        if not (0 <= r < len(self._datasets)):
            return
        path = self._datasets[r].get('path')
        m = QMenu(self)
        a = m.addAction('Open file in NeXpy')
        a.setEnabled(is_hdf(path))
        if not is_hdf(path):
            a.setToolTip('Only HDF5 / NeXus files can be opened in NeXpy')
        if m.exec(self._table.viewport().mapToGlobal(pos)) is a:
            open_in_nexpy(path, self)

    def _on_row_changed(self, row: int):
        """Highlight the selected dataset's curve."""
        for i, c in enumerate(self._curves):
            if i == row:
                c.setPen(pg.mkPen(c.opts['pen'].color(), width=3))
            else:
                c.setPen(pg.mkPen(c.opts['pen'].color(), width=1.5))

    def _update_log(self):
        self._pw.setLogMode(x=self._chk_logx.isChecked(),
                            y=self._chk_logy.isChecked())
        self._update_st_vline()
        self._place_fluor_lines()

    # ── Fluorescence background ───────────────────────────────────────────────
    def _on_fluor_q_changed(self):
        self._fluor_q_touched = True
        self._clear_fluor()

    def _clear_fluor(self):
        for line, _ in self._fluor_lines:
            self._pw.removeItem(line)
        self._fluor_lines.clear()
        self._fluor = None
        if hasattr(self, '_btn_fl_fit'):
            self._btn_fl_fit.setEnabled(False)
        self._lbl_fl.setText('')

    def _place_fluor_lines(self):
        """(Re)position dashed lines for the current log-y setting."""
        logy = self._chk_logy.isChecked()
        for line, val in self._fluor_lines:
            ok = bool(val > 0 or not logy)
            line.setVisible(ok)
            if ok:
                line.setPos(np.log10(val) if logy else val)

    # ── fluorescence from XRF / absorption data ───────────────────────────────
    def _on_fluor_method_changed(self, *_):
        m = self._fl_method.currentIndex()
        self._btn_xrf.setVisible(m == 1)
        self._lbl_xrf.setVisible(m == 1)
        self._fl_elem.setVisible(m == 2)
        self._btn_fl_fit.setVisible(m != 0)
        self._clear_fluor()

    def _load_xrf(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load XRF data', '', 'Text data (*.dat *.txt *.csv);;All files (*)')
        if not path:
            return
        try:
            data, names = _kk.read_columns(path)
            if data.shape[1] < 2:
                raise ValueError('need at least 2 columns (energy, XRF counts)')
            dlg = XRFColumnsDialog(names, float(np.nanmedian(data[:, 0])), self)
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            ie, iy, i0, to_keV = dlg.values()
            E = data[:, ie] * to_keV
            self._xrf = dict(E=E, y=data[:, iy], i0=None if i0 is None else data[:, i0],
                             label=Path(path).name)
            self._lbl_xrf.setText(f'{Path(path).name}  ({len(E)} pts, '
                                  f'{np.nanmin(E):.4f}–{np.nanmax(E):.4f} keV)')
            self._clear_fluor()
        except Exception as ex:
            QMessageBox.warning(self, 'XRF load error', f'{Path(path).name}:\n{ex}')

    def set_xrf(self, xrf: dict):
        """Use XRF data (keys E [keV], y, i0 or None, label) from another tab; selects method 'XRF data'."""
        E = np.asarray(xrf['E'], dtype=float)
        self._xrf = dict(E=E, y=np.asarray(xrf['y'], dtype=float), i0=xrf.get('i0'),
                         label=xrf.get('label', ''))
        self._lbl_xrf.setText(f'{self._xrf["label"]}  ({len(E)} pts, '
                              f'{np.nanmin(E):.4f}–{np.nanmax(E):.4f} keV)')
        self._fl_method.setCurrentIndex(1)
        self._clear_fluor()

    def _fluor_shape(self, method: int) -> np.ndarray:
        """s(E_k) at every dataset energy for method 1 (XRF) or 2 (absorption)."""
        E = np.array([d['energy'] if d['energy'] is not None else np.nan
                      for d in self._datasets], dtype=float)
        if method == 1:
            if self._xrf is None:
                raise ValueError('Load an XRF file first.')
            return _fluor_core.shape_from_xrf(E, self._xrf['E'], self._xrf['y'],
                                              self._xrf['i0'], tol_keV=0.0005)
        slot = self._fl_elem.currentIndex()
        Z = self._elem_Z[slot]
        if Z == 0:
            raise ValueError(f'Element {slot + 1} is not selected.')
        ok = np.isfinite(E)
        fpp = np.full(len(E), np.nan)
        ov = self._elem_override[slot]
        if ov is not None:
            fpp[ok] = ov.evaluate(E[ok] * 1000.0)[1]
        else:
            from .anomalous_tab import _fp_fpp
            fpp[ok] = _fp_fpp(Z, E[ok] - self._elem_dE[slot].value() / 1000.0)[1]
        return _fluor_core.shape_from_fpp(E, fpp)

    def _show_fluor_fit(self):
        f = self._fluor
        if not f or f.get('fit') is None:
            return
        E = np.array([d['energy'] if d['energy'] is not None else np.nan
                      for d in self._datasets], dtype=float)
        lab = ('XRF data: ' + (self._xrf or {}).get('label', '') if f['method'] == 1
               else f"Absorption f″/E of element {self._fl_elem.currentIndex() + 1}")
        FluorFitDialog(E, f['be'], f['fit'], lab, self).exec()

    def _fluor_estimate(self) -> bool:
        """Compute bb (farthest-from-edge energy) and be for every energy."""
        from .anomalous_tab import _edge_energy_keV
        self._clear_fluor()

        edges = [_edge_energy_keV(self._elem_Z[i], self._elem_shell[i])
                 for i in range(3)
                 if self._elem_Z[i] and (i == 0 or self._elem_chk[i].isChecked())]
        edges = [e for e in edges if e > 0]
        if not edges:
            self._lbl_fl.setText('Select a resonant element first.')
            return False
        q_lo, q_hi = sorted((self._fl_qmin.value(), self._fl_qmax.value()))

        n = len(self._datasets)
        be = np.full(n, np.nan)
        for k, ds in enumerate(self._datasets):
            if ds['energy'] is None:
                continue
            I = ds.get('I_raw', ds['I'])
            m = (ds['q'] >= q_lo) & (ds['q'] <= q_hi)
            if m.any():
                be[k] = float(np.mean(I[m]))

        # Base: active dataset whose energy is farthest from the nearest edge
        cand = [k for k, d in enumerate(self._datasets)
                if d.get('active', True) and not np.isnan(be[k])]
        if not cand:
            self._lbl_fl.setText(
                f'No active dataset has data in q = {q_lo:g}–{q_hi:g} Å⁻¹.')
            return False
        dist = lambda k: min(abs(self._datasets[k]['energy'] - e) for e in edges)
        base = max(cand, key=dist)
        bb = be[base]
        shift = be - bb
        fit = shape = None
        method = self._fl_method.currentIndex()
        if method != 0:
            try:
                shape = self._fluor_shape(method)
                E_all = np.array([d['energy'] if d['energy'] is not None else np.nan
                                  for d in self._datasets], dtype=float)
                act = np.array([d.get('active', True) for d in self._datasets])
                ref = _fluor_core.choose_reference(np.where(act, E_all, np.nan), shape, edges)
                fit = _fluor_core.fit_shape(np.where(act, be, np.nan), shape, ref)
            except Exception as ex:
                self._lbl_fl.setText(f'<span style="color:#e57373">{ex}</span>')
                return False
            base, bb, shift = fit['ref'], be[fit['ref']], fit['shift']

        self._fluor = dict(base=base, bb=bb, be=be, q_range=(q_lo, q_hi), shift=shift,
                           fit=fit, shape=shape, method=method)
        pen_w = pg.mkPen('#ffffff', width=2, style=Qt.PenStyle.DashLine)
        for k in range(n):
            if np.isnan(be[k]):
                continue
            if k == base:
                pen, val = pen_w, bb
            else:
                c = self._curves[k].opts['pen'].color()
                pen, val = pg.mkPen(c, width=1, style=Qt.PenStyle.DashLine), be[k]
            line = pg.InfiniteLine(angle=0, movable=False, pen=pen)
            self._pw.addItem(line)
            self._fluor_lines.append((line, val))
        self._place_fluor_lines()

        missing = int(np.isnan(be).sum())
        sh = shift[np.isfinite(shift)]
        txt = (f"bb = {bb:.4g} at {self._datasets[base]['energy']:.4f} keV (reference); "
               f"shift: {sh.min():.3g} … {sh.max():.3g}")
        if fit is not None:
            txt += (f"\nκ = {fit['kappa']:.4g}, c = {fit['c']:.4g}, rms residual "
                    f"{fit['rms']:.3g} (swing {fit['swing']:.3g})")
            for w in fit['warnings']:
                txt += f'\n⚠ {w}'
        if missing:
            txt += f'  ({missing} dataset(s) skipped: no data in q range)'
        self._lbl_fl.setText(txt)
        self._btn_fl_fit.setEnabled(fit is not None)
        return True

    def _fluor_subtract(self):
        """Replace I with I_raw − (be − bb) for every dataset (idempotent)."""
        if not self._datasets:
            return
        if self._fluor is None and not self._fluor_estimate():
            return
        f = self._fluor
        shift = f['shift']
        for k, ds in enumerate(self._datasets):
            if np.isnan(shift[k]):
                continue
            ds.setdefault('I_raw', ds['I'].copy())
            ds['I_sub'] = ds['I_raw'] - shift[k]
            ds['fluor_shift'] = float(shift[k])
        self._chk_fl_use.blockSignals(True)
        self._chk_fl_use.setChecked(True)
        self._chk_fl_use.blockSignals(False)
        self._chk_fl_use.setEnabled(True)
        n_neg = self._apply_fluor_choice()
        self._lbl_fl.setText(
            self._lbl_fl.text() + '\nSubtracted.'
            + (f' {n_neg} point(s) ≤ 0 are hidden on the log plot.' if n_neg else ''))

    def _fluor_use_toggled(self, use_sub: bool):
        self._apply_fluor_choice()
        self._lbl_fl.setText('Using subtracted data.' if use_sub
                             else 'Using ORIGINAL data (no fluorescence subtraction).')

    def _apply_fluor_choice(self) -> int:
        """Point every dataset's I at I_sub or I_raw per the checkbox, refresh
        plot/table and notify later tabs. Returns the number of I ≤ 0 points."""
        use_sub = self._chk_fl_use.isChecked()
        n_neg = 0
        self._table.blockSignals(True)
        for k, ds in enumerate(self._datasets):
            if 'I_sub' not in ds:
                continue
            ds['I'] = ds['I_sub'] if use_sub else ds['I_raw']
            n_neg += int(np.sum(ds['I'] <= 0))
            m = ds['I'] > 0
            self._curves[k].setData(ds['q'][m], ds['I'][m])
            snr = float(np.median(ds['sigma'] / np.maximum(ds['I'], 1e-30)))
            self._table.item(k, self._COL_SNR).setText(f'{snr:.3f}')
        self._table.blockSignals(False)
        self._emit_active()
        return n_neg

    # ── Stuhrmann slice ───────────────────────────────────────────────────────
    def _q_grid(self) -> np.ndarray | None:
        active = [d for d in self._datasets if d.get('active', True)]
        if not active:
            return None
        return np.linspace(self._q_min.value(), self._q_max.value(),
                           int(self._n_pts.value()))

    def _update_slider_range(self):
        q = self._q_grid()
        if q is None or len(q) == 0:
            self._sl_q.setEnabled(False)
            return
        self._sl_q.setEnabled(True)
        prev_max = self._sl_q.maximum()
        self._sl_q.blockSignals(True)
        self._sl_q.setMaximum(len(q) - 1)
        if prev_max == 0:
            self._sl_q.setValue(len(q) // 10)
        self._sl_q.blockSignals(False)
        self._on_q_slider(self._sl_q.value())

    def _update_st_vline(self):
        q = self._q_grid()
        if q is None or len(q) == 0:
            return
        idx   = max(0, min(self._sl_q.value(), len(q) - 1))
        q_val = q[idx]
        if self._chk_logx.isChecked():
            self._st_vline.setPos(np.log10(q_val))
        else:
            self._st_vline.setPos(q_val)

    def _step_q(self, d: int):
        if self._sl_q.isEnabled():
            self._sl_q.setValue(self._sl_q.value() + d)

    def keyPressEvent(self, ev):
        # ← / → anywhere in the tab that does not use the keys itself (plots, buttons …)
        if ev.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not ev.modifiers():
            self._step_q(-1 if ev.key() == Qt.Key.Key_Left else 1)
            ev.accept()
            return
        super().keyPressEvent(ev)

    def _on_q_edited(self):
        q = self._q_grid()
        if q is None or len(q) == 0:
            return
        try:
            v = float(self._ed_q.text().replace(',', '.'))
        except ValueError:
            self._on_q_slider(self._sl_q.value()); return
        idx = int(np.argmin(np.abs(np.asarray(q) - v)))
        if idx == self._sl_q.value():
            self._ed_q.setText(f'{q[idx]:.5g}')
        else:
            self._sl_q.setValue(idx)
        self._ed_q.setText(f'{q[idx]:.5g}')

    def _on_q_slider(self, idx: int):
        q = self._q_grid()
        if q is None or len(q) == 0:
            return
        idx   = max(0, min(idx, len(q) - 1))
        q_val = q[idx]
        self._lbl_q_val.setText(f'Å⁻¹  [{idx + 1}/{len(q)}]')
        if not self._ed_q.hasFocus():
            self._ed_q.setText(f'{q_val:.5g}')
        self._update_st_vline()
        self._update_stuhr_slice(q_val)

    # ── Resonant element ──────────────────────────────────────────────────────
    def _on_elem_chk_toggled(self, checked: bool, elem_idx: int):
        """Enable/disable the combo for secondary elements."""
        self._elem_combo[elem_idx].setEnabled(checked)
        self._edge_combo[elem_idx].setEnabled(checked and self._elem_Z[elem_idx] > 0)
        self._btn_calc[elem_idx].setEnabled(checked and self._elem_Z[elem_idx] > 0)
        self._elem_src[elem_idx].setEnabled(checked)
        if not checked:
            self._elem_Z[elem_idx] = 0
            self._elem_combo[elem_idx].blockSignals(True)
            self._elem_combo[elem_idx].setCurrentIndex(0)
            self._elem_combo[elem_idx].blockSignals(False)
            self._fill_edge_combo(elem_idx, 0)
            self._elem_shell[elem_idx] = ''
            self._elem_override[elem_idx] = None
            self._set_source_combo(elem_idx, False)
            self._elem_fp[elem_idx] = np.array([])
            self._elem_fpp[elem_idx] = np.array([])
            self._elem_lbl_edge[elem_idx].setText('—')
            self._elem_lbl_status[elem_idx].setText('')
            self._rebuild_slice_panels(self._n_active_elems())
            self._emit_fp_fpp()
        else:
            pass            # the user chooses element/edge and presses Calculate

    def _n_active_elems(self) -> int:
        """Number of enabled element rows that have fp computed."""
        return max(1, sum(
            1 for i in range(3)
            if (i == 0 or self._elem_chk[i].isChecked())
            and len(self._elem_fp[i]) > 0
        ))

    @staticmethod
    def _element_labels() -> list[str]:
        try:
            import xraydb
        except ImportError:
            return []
        return [f'{xraydb.atomic_symbol(Z)} ({Z})' for Z in range(10, 93)]

    def _edges_of(self, Z: int) -> list[tuple[str, float]]:
        """[(shell, keV)] of the absorption edges of element Z that exist."""
        from .anomalous_tab import _SHELLS
        out = []
        for sh in _SHELLS:
            e = _cached_edge_energy(Z, sh)
            if e > 0:
                out.append((sh, e))
        return out

    def _fill_edge_combo(self, elem_idx: int, Z: int, shell: str = ''):
        ec = self._edge_combo[elem_idx]
        ec.blockSignals(True)
        ec.clear()
        edges = self._edges_of(Z) if Z else []
        for sh, e in edges:
            ec.addItem(f'{sh}   [{e:.4f} keV]', sh)
        if edges:
            want = shell or ('L3' if Z > 50 else 'K')
            k = next((j for j, (sh, _) in enumerate(edges) if sh == want), 0)
            ec.setCurrentIndex(k)
        ec.blockSignals(False)
        ok = bool(edges) and self._elem_combo[elem_idx].isEnabled()
        ec.setEnabled(ok)
        self._btn_calc[elem_idx].setEnabled(ok)
        return ec.currentData() if edges else ''

    def _invalidate_fp(self, elem_idx: int, note: str = ''):
        """Element/edge changed: drop the old f'/f'' until Calculate is pressed."""
        self._elem_override[elem_idx] = None
        self._set_source_combo(elem_idx, False)
        self._elem_fp[elem_idx] = np.array([])
        self._elem_fpp[elem_idx] = np.array([])
        self._elem_lbl_status[elem_idx].setText(note)
        self._elem_lbl_status[elem_idx].setStyleSheet('color: #ffb74d; font-size: 11px;')
        self._rebuild_slice_panels(self._n_active_elems())
        self._emit_fp_fpp()
        q = self._q_grid()
        if q is not None:
            self._update_stuhr_slice(q[max(0, min(self._sl_q.value(), len(q) - 1))])

    def set_element(self, elem_idx: int, Z: int, shell: str = '', calculate: bool = True):
        """Choose element Z (and edge) for slot elem_idx, optionally calculating f'/f''."""
        combo = self._elem_combo[elem_idx]
        k = next((j for j in range(1, combo.count())
                  if combo.itemText(j).endswith(f'({Z})')), 0)
        combo.blockSignals(True)
        combo.setCurrentIndex(k)
        combo.blockSignals(False)
        if k == 0:
            self._on_element_chosen(0, elem_idx)
            return
        self._elem_Z[elem_idx] = Z
        self._elem_shell[elem_idx] = self._fill_edge_combo(elem_idx, Z, shell)
        self._update_edge_label(elem_idx)
        if calculate:
            self._compute_fp_fpp(elem_idx)
        else:
            self._invalidate_fp(elem_idx, "press 'Calculate f′/f″'")

    def _on_element_chosen(self, idx: int, elem_idx: int):
        if idx == 0:
            self._elem_Z[elem_idx] = 0
            self._elem_shell[elem_idx] = ''
            self._fill_edge_combo(elem_idx, 0)
            self._elem_lbl_edge[elem_idx].setText('—')
            self._invalidate_fp(elem_idx, '')
            return
        Z = int(self._elem_combo[elem_idx].currentText().rsplit('(', 1)[1].rstrip(')'))
        self.set_element(elem_idx, Z, calculate=False)

    def _on_edge_chosen(self, idx: int, elem_idx: int):
        if idx < 0 or self._elem_Z[elem_idx] == 0:
            return
        self._elem_shell[elem_idx] = self._edge_combo[elem_idx].currentData() or ''
        self._update_edge_label(elem_idx)
        self._invalidate_fp(elem_idx, "press 'Calculate f′/f″'")

    def _update_edge_label(self, elem_idx: int):
        from .anomalous_tab import _edge_energy_keV
        e = _edge_energy_keV(self._elem_Z[elem_idx], self._elem_shell[elem_idx])
        self._elem_lbl_edge[elem_idx].setText(f'{e:.4f} keV' if e else '—')

    def _compute_fp_fpp(self, elem_idx: int):
        from .anomalous_tab import _fp_fpp
        from .core.decompose import condition_number
        Z = self._elem_Z[elem_idx]
        if Z == 0:
            return
        active = [d for d in self._datasets
                  if d.get('active', True) and d['energy'] is not None]
        if not active:
            return
        energies = np.array([d['energy'] for d in active])
        ov = self._elem_override[elem_idx]
        if ov is not None and (ov.Z != Z or ov.shell != self._elem_shell[elem_idx]):
            ov = self._elem_override[elem_idx] = None     # element/edge changed — stale
            self._set_source_combo(elem_idx, False)
        try:
            if ov is not None:
                fp, fpp = ov.evaluate(energies * 1000.0)        # keV -> eV
            else:
                fp, fpp = _fp_fpp(Z, energies - self._elem_dE[elem_idx].value() / 1000.0)
        except Exception as e:
            self._elem_lbl_status[elem_idx].setText(f'Error: {e}')
            self._elem_lbl_status[elem_idx].setStyleSheet(
                'color: #e57373; font-size: 11px;')
            return
        self._elem_fp[elem_idx]  = fp
        self._elem_fpp[elem_idx] = fpp
        kappa = condition_number(fp, fpp)
        src = "f' from KK (measured edge)" if ov is not None else "f' ready"
        dE = self._elem_dE[elem_idx].value()
        if ov is None and dE:
            src += f' (edge offset {dE:+.2f} eV)'
        self._elem_lbl_status[elem_idx].setText(f"{src}  |  κ = {kappa:.1f}")
        self._elem_lbl_status[elem_idx].setStyleSheet(
            'color: #81c784; font-size: 11px;')
        self._rebuild_slice_panels(self._n_active_elems())
        self._emit_fp_fpp()
        q = self._q_grid()
        if q is not None:
            self._update_stuhr_slice(
                q[max(0, min(self._sl_q.value(), len(q)-1))])

    def edge_offset_for_Z(self, Z: int):
        """Edge offset (eV) of the element slot holding element Z, or None."""
        for i in range(3):
            if self._elem_Z[i] == Z and (i == 0 or self._elem_chk[i].isChecked()):
                return self._elem_dE[i].value()
        return None

    def _on_offset_changed(self, elem_idx: int):
        """Offset edited (or filled by the estimate): recompute f′/f″ if they were calculated."""
        if self._elem_Z[elem_idx] and len(self._elem_fp[elem_idx]) > 0 \
                and self._elem_override[elem_idx] is None:
            self._compute_fp_fpp(elem_idx)

    def _estimate_edge_offset(self):
        from .anomalous_tab import _edge_energy_keV
        slot = self._fl_elem.currentIndex()
        Z, shell = self._elem_Z[slot], self._elem_shell[slot]
        if not Z:
            self._lbl_fl.setText(f'Element {slot + 1} is not selected.')
            return
        edge = _edge_energy_keV(Z, shell)
        q_lo, q_hi = sorted((self._fl_qmin.value(), self._fl_qmax.value()))
        n = len(self._datasets)
        E = np.full(n, np.nan); be = np.full(n, np.nan)
        act = np.array([d.get('active', True) for d in self._datasets], bool) if n else np.zeros(0, bool)
        for k, ds in enumerate(self._datasets):
            if ds['energy'] is None:
                continue
            E[k] = ds['energy']
            m = (ds['q'] >= q_lo) & (ds['q'] <= q_hi)
            if m.any():
                be[k] = float(np.mean(ds.get('I_raw', ds['I'])[m]))
        try:
            res = _fluor_core.estimate_edge_offset(E, be, Z, edge, active=act)
        except Exception as ex:
            self._lbl_fl.setText(f'<span style="color:#e57373">Edge offset: {ex}</span>')
            return
        self._last_edge_fit = res
        self._elem_dE[slot].setValue(round(res['dE_eV'], 2))     # recomputes f′/f″ if needed
        txt = (f"Edge offset element {slot + 1}: {res['dE_eV']:+.2f} ± {res['err_eV']:.2f} eV "
               f"({res['n_near']} energies within ±20 eV of the edge)")
        for w in res['warnings']:
            txt += f'\n⚠ {w}'
        self._lbl_fl.setText(txt)
        import xraydb
        EdgeOffsetDialog(res, f'{xraydb.atomic_symbol(Z)} {shell}, q = {q_lo:g}–{q_hi:g} Å⁻¹',
                         self).exec()

    def set_fp_fpp_override(self, elem_idx: int, result):
        """Use a Kramers-Kronig result (core.kk.KKResult) for element slot elem_idx.

        result=None restores the tabulated (Chantler) values.
        """
        if not (0 <= elem_idx < 3):
            return
        self._elem_override[elem_idx] = result
        self._set_source_combo(elem_idx, result is not None)
        self._compute_fp_fpp(elem_idx)

    def _set_source_combo(self, elem_idx: int, calculated: bool):
        c = self._elem_src[elem_idx]
        c.blockSignals(True)
        c.setCurrentIndex(1 if calculated else 0)
        c.blockSignals(False)

    def _on_source_changed(self, idx: int, elem_idx: int):
        if idx == 0:                                   # tabulated
            if self._elem_override[elem_idx] is not None:
                self.set_fp_fpp_override(elem_idx, None)
            return
        Z, shell = self._elem_Z[elem_idx], self._elem_shell[elem_idx]
        if Z == 0:
            self._set_source_combo(elem_idx, False)
            self._elem_lbl_status[elem_idx].setText('Select an element first.')
            self._elem_lbl_status[elem_idx].setStyleSheet('color: #ffb74d; font-size: 11px;')
            return
        self.kk_requested.emit(elem_idx, Z, shell)
        # stays tabulated until a calculation is applied; fall back if the user returns without one
        if self._elem_override[elem_idx] is None:
            self._elem_lbl_status[elem_idx].setText(
                "waiting for f′/f″ calculation (tabulated values in use)")
            self._elem_lbl_status[elem_idx].setStyleSheet('color: #ffb74d; font-size: 11px;')

    def calc_cancelled(self, elem_idx: int):
        """The f'/f'' tab was left without applying: show the true source."""
        if 0 <= elem_idx < 3 and self._elem_override[elem_idx] is None:
            self._set_source_combo(elem_idx, False)
            self._compute_fp_fpp(elem_idx)

    def _compute_all_fp_fpp(self):
        for i in range(3):
            if i == 0 or self._elem_chk[i].isChecked():
                self._compute_fp_fpp(i)

    def _emit_fp_fpp(self):
        """Collect active elements and emit fp_fpp_ready."""
        elems = self.active_elements
        if elems:
            self.fp_fpp_ready.emit(elems)

    @property
    def current_Z(self) -> int:
        """Backward compat — returns primary element Z."""
        return self._elem_Z[0]

    @property
    def active_elements(self) -> list:
        """List of dicts {'Z','label','fp','fpp'} for active elements with computed fp."""
        result = []
        for i in range(3):
            if i != 0 and not self._elem_chk[i].isChecked():
                continue
            if len(self._elem_fp[i]) == 0:
                continue
            try:
                import xraydb
                sym = xraydb.atomic_symbol(self._elem_Z[i])
            except Exception:
                sym = f'Z{self._elem_Z[i]}'
            result.append({
                'index': i,                       # element slot (0-2)
                'kk':    self._elem_override[i] is not None,
                'Z':     self._elem_Z[i],
                'shell': self._elem_shell[i],
                'label': f'{sym} (elem {i+1})',
                'fp':    self._elem_fp[i],
                'fpp':   self._elem_fpp[i],
                'dE_eV': 0.0 if self._elem_override[i] is not None else self._elem_dE[i].value(),
            })
        return result

    @property
    def active_colors(self) -> list:
        """Plot colour of each active dataset, in the order of active_energies."""
        n = len(self._datasets)
        return [self._ds_color(d, i, n) for i, d in enumerate(self._datasets)
                if d.get('active', True) and d['energy'] is not None]

    @property
    def active_energies(self) -> np.ndarray:
        return np.array([d['energy'] for d in self._datasets
                         if d.get('active', True) and d['energy'] is not None])

    # ── Slice panels ──────────────────────────────────────────────────────────
    def _on_slice_logy_toggled(self, v: bool):
        for pw in self._slice_panels:
            pw.setLogMode(x=False, y=v)
        self._on_q_slider(self._sl_q.value())      # items must be re-created in log units

    def _rebuild_slice_panels(self, n: int):
        """Rebuild n PlotWidget panels in the right vertical splitter."""
        # Remove all existing panels
        for pw in self._slice_panels:
            self._stuhr_right_split.widget(
                self._stuhr_right_split.indexOf(pw)
            ) if self._stuhr_right_split.indexOf(pw) >= 0 else None
        # Simpler: remove children from splitter
        while self._stuhr_right_split.count() > 0:
            w = self._stuhr_right_split.widget(0)
            w.setParent(None)
        self._slice_panels.clear()
        self._slice_items.clear()
        self._slice_crosshairs.clear()

        n = max(1, n)
        for i in range(n):
            pw = pg.PlotWidget(
                title=f"Element {i+1} — I vs f'₁" if n > 1
                      else "Stuhrmann: I(q, E) vs f'(E)  at selected q")
            pw.setLabel('bottom', "f'  (e)" if len(self._elem_fp[i]) > 0
                        else 'Energy (keV)')
            pw.setLabel('left', 'I(q, E)  (cm⁻¹)')
            pw.setLogMode(x=False, y=self._chk_slice_logy.isChecked())
            self._stuhr_right_split.addWidget(pw)
            self._slice_panels.append(pw)
            self._slice_items.append([])
            ch = add_crosshair(pw, label=self._coord_lbl)
            self._slice_crosshairs.append(ch)

        if n > 1:
            sz = 300 // n
            self._stuhr_right_split.setSizes([sz] * n)

    def _update_stuhr_slice(self, q_val: float):
        """Plot I(q_val, E) vs f'_i(E) in each panel."""
        if not self._slice_panels:
            self._rebuild_slice_panels(1)

        active = [d for d in self._datasets
                  if d.get('active', True) and d['energy'] is not None]
        if not active:
            return

        # Determine which elements have data for panels
        panel_elems: list[tuple[int, np.ndarray]] = []  # (elem_idx, fp_arr)
        for i in range(3):
            if i != 0 and not self._elem_chk[i].isChecked():
                continue
            fp_i = self._elem_fp[i]
            if len(fp_i) == len(active):
                panel_elems.append((i, fp_i))
            elif i == 0:
                # Fallback to energy axis for primary if fp not ready
                panel_elems.append((i, None))

        n = max(1, len(panel_elems))
        if n != len(self._slice_panels):
            self._rebuild_slice_panels(n)

        total = len(self._datasets)
        pos = {id(d): j for j, d in enumerate(self._datasets)}   # colour = table row, as in the plot
        logy = self._chk_slice_logy.isChecked()
        for panel_idx, (elem_i, fp_arr) in enumerate(panel_elems):
            pw = self._slice_panels[panel_idx]
            # Clear old items
            for item in self._slice_items[panel_idx]:
                pw.removeItem(item)
            self._slice_items[panel_idx].clear()

            if fp_arr is not None:
                x_vals = fp_arr
                pw.setLabel('bottom', f"f'  (e) — elem {elem_i+1}")
                title_suffix = f"f'₁(E)" if n <= 1 else f"f'_{elem_i+1}(E)"
                pw.setTitle(f"Element {elem_i+1} — I vs {title_suffix}  at q")
                # With several elements keep only energies with anomalous contrast for this
                # element: energies of another element's edge have f'_i near its maximum.
                if n > 1:
                    fp_max = float(np.max(fp_arr))
                    fp_range = float(np.max(fp_arr) - np.min(fp_arr))
                    threshold = max(0.5, 0.05 * fp_range)
                    near_edge_mask = fp_arr < (fp_max - threshold)
                else:
                    # single element: every energy belongs here, including the far-from-edge
                    # reference (largest f'), which the filter above would always drop
                    near_edge_mask = np.ones(len(fp_arr), dtype=bool)
            else:
                x_vals = np.array([d['energy'] for d in active])
                pw.setLabel('bottom', "Energy (keV)   —   choose element/edge and press "
                                      "'Calculate f′/f″' to plot against f′")
                pw.setTitle('I(q, E)  vs  energy  at selected q')
                near_edge_mask = np.ones(len(x_vals), dtype=bool)

            for k, (ds, x) in enumerate(zip(active, x_vals)):
                if not near_edge_mask[k]:
                    continue
                I_at_q   = float(np.interp(q_val, ds['q'], ds['I']))
                sig_at_q = float(np.interp(q_val, ds['q'], ds['sigma']))
                if I_at_q <= 0:
                    continue
                col = pg.mkColor(*self._ds_color(ds, pos[id(ds)], total))
                # pyqtgraph log mode does not transform scatter/error-bar items: give them
                # log10 values, which the log axis labels as 10^value
                y_plot = np.log10(I_at_q) if logy else I_at_q
                pt = pg.ScatterPlotItem(x=[x], y=[y_plot], size=10,
                                        pen=pg.mkPen(col), brush=pg.mkBrush(col))
                pw.addItem(pt)
                self._slice_items[panel_idx].append(pt)
                if sig_at_q > 0:
                    if logy:
                        top = np.log10((I_at_q + sig_at_q) / I_at_q)
                        bot = (np.log10(I_at_q / (I_at_q - sig_at_q))
                               if sig_at_q < 0.99 * I_at_q else y_plot - np.log10(I_at_q * 0.01))
                    else:
                        top = bot = sig_at_q
                    ei = pg.ErrorBarItem(
                        x=np.array([x]), y=np.array([y_plot]),
                        top=np.array([top]), bottom=np.array([bot]),
                        pen=pg.mkPen(col, width=1.0))
                    pw.addItem(ei)
                    self._slice_items[panel_idx].append(ei)
            pw.setLogMode(x=False, y=logy)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _row_color(self, idx: int, total: int) -> tuple[int, int, int]:
        t = idx / max(total - 1, 1)
        return _energy_color(t)

    def _append_row(self, ds: dict, idx: int, total: int):
        r = self._table.rowCount()
        self._table.insertRow(r)

        # Info columns
        e_str  = f"{ds['energy']:.4f}" if ds['energy'] is not None else '?'
        qrange = f"{ds['q'].min():.4f}–{ds['q'].max():.4f}"
        snr    = float(np.median(ds['sigma'] / np.maximum(ds['I'], 1e-30)))

        for col, val in enumerate(['', f"{ds.get('group', 0)}", e_str, f"{ds.get('CF', 1.0):g}", f"{ds.get('Thickness', 1.0):g}",
                                    qrange, str(len(ds['q'])), f'{snr:.3f}',
                                    Path(ds['path']).name + (f"  [frame {ds['frame']}]" if ds.get('frame') is not None else '')],
                                   start=self._COL_COLOR):
            it = QTableWidgetItem(val)
            it.setToolTip(str(ds['path']) +
                          (f"\nframe {ds['frame']}" if ds.get('frame') is not None else '') +
                          ('\n(double-click or right-click → open in NeXpy)'
                           if is_hdf(ds['path']) else ''))
            if col not in (self._COL_ENERGY, self._COL_CF, self._COL_THICK):
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(r, col, it)

        if ds['energy'] is None:
            self._table.item(r, self._COL_ENERGY).setBackground(QColor('#ffe066'))

        # Plot curve
        rgb = self._ds_color(ds, idx, total)
        btn = QPushButton()
        btn.setFixedSize(34, 20)
        btn.setToolTip('Colour of this dataset in the plots - click to change it')
        btn.clicked.connect(lambda _=False, d=ds: self._pick_color(d))
        self._table.setCellWidget(r, self._COL_COLOR, btn)
        self._style_color_button(btn, rgb)
        col_obj = pg.mkColor(*rgb)
        mask = ds['I'] > 0
        c = self._pw.plot(
            ds['q'][mask], ds['I'][mask],
            pen=pg.mkPen(col_obj, width=1.5),
            name=e_str,
        )
        self._curves.append(c)

    def _ds_color(self, ds: dict, idx: int, total: int) -> tuple[int, int, int]:
        """User-chosen colour of a dataset, else the energy-ordered default."""
        c = ds.get('color')
        return tuple(int(v) for v in c) if c else self._row_color(idx, total)

    @staticmethod
    def _style_color_button(btn: QPushButton, rgb):
        btn._rgb = tuple(rgb)
        btn.setStyleSheet(f'QPushButton {{ background-color: rgb{tuple(rgb)}; '
                          'border: 1px solid #888; border-radius: 3px; }')

    def _pick_color(self, ds: dict):
        from PyQt6.QtWidgets import QColorDialog
        k = next((j for j, d in enumerate(self._datasets) if d is ds), None)
        if k is None:
            return
        cur = self._ds_color(ds, k, len(self._datasets))
        c = QColorDialog.getColor(QColor(*cur), self, 'Plot colour of this dataset')
        if not c.isValid():
            return
        ds['color'] = (c.red(), c.green(), c.blue())
        self._recolor_curves()
        q = self._q_grid()
        if q is not None:
            self._update_stuhr_slice(q[max(0, min(self._sl_q.value(), len(q) - 1))])

    def _recolor_curves(self):
        """Recolor all curves after an energy edit changes sort order."""
        total = len(self._curves)
        for i, (ds, c) in enumerate(zip(self._datasets, self._curves)):
            rgb = self._ds_color(ds, i, total)
            c.setPen(pg.mkPen(pg.mkColor(*rgb), width=1.5))
            btn = self._table.cellWidget(i, self._COL_COLOR)
            if btn is not None:
                self._style_color_button(btn, rgb)

    def _save_filelist(self):
        import json
        if not self._datasets:
            QMessageBox.information(self, 'Nothing to save', 'No files are loaded.')
            return
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save file list', '',
            'ASAXS file list (*.json);;All files (*)')
        if not path:
            return
        if not path.endswith('.json'):
            path += '.json'
        data = {
            'asaxs_filelist_version': 1,
            'files': [
                {
                    'path': str(ds['path']),
                    'energy': ds.get('energy'),
                    'frame': ds.get('frame'),
                    'CF': ds.get('CF', 1.0),
                    'Thickness': ds.get('Thickness', 1.0),
                    'active': bool(ds.get('active', True)),
                    'group': ds.get('group', 0),
                    'color': ds.get('color'),
                }
                for ds in self._datasets
            ],
            'elements': [
                {
                    'Z': self._elem_Z[i],
                    'shell': self._elem_shell[i],
                    'edge_offset_eV': self._elem_dE[i].value(),
                    'enabled': bool(i == 0 or self._elem_chk[i].isChecked()),
                }
                for i in range(3)
            ],
            'q_min': self._q_min.value(),
            'q_max': self._q_max.value(),
            'n_pts': int(self._n_pts.value()),
        }
        try:
            Path(path).write_text(json.dumps(data, indent=2))
            self._lbl_status.setText(
                f'Saved: {Path(path).name}  ({len(self._datasets)} files)')
        except Exception as e:
            QMessageBox.warning(self, 'Save error', str(e))

    def _load_filelist(self):
        import json
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load file list', '',
            'ASAXS file list (*.json);;All files (*)')
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text())
        except Exception as e:
            QMessageBox.warning(self, 'Load error',
                                f'Cannot read {Path(path).name}:\n{e}')
            return
        if data.get('asaxs_filelist_version', 0) < 1:
            QMessageBox.warning(self, 'Load error', 'Unrecognised file list format.')
            return

        if self._datasets:
            reply = QMessageBox.question(
                self, 'Clear existing data?',
                'Clear the current file list before loading?',
                QMessageBox.StandardButton.Yes |
                QMessageBox.StandardButton.No |
                QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Cancel:
                return
            if reply == QMessageBox.StandardButton.Yes:
                self._clear()

        # Elements of the saved session are applied after the data are loaded.
        restore = []
        for i, elem_info in enumerate(data.get('elements', [])):
            if i >= 3:
                break
            Z       = int(elem_info.get('Z', 0))
            shell   = str(elem_info.get('shell', ''))
            enabled = bool(elem_info.get('enabled', i == 0))
            if i > 0:
                self._elem_chk[i].blockSignals(True)
                self._elem_chk[i].setChecked(enabled and Z > 0)
                self._elem_combo[i].setEnabled(enabled and Z > 0)
                self._elem_src[i].setEnabled(enabled and Z > 0)
                self._elem_chk[i].blockSignals(False)
            self._elem_dE[i].blockSignals(True)
            self._elem_dE[i].setValue(float(elem_info.get('edge_offset_eV', 0.0)))
            self._elem_dE[i].blockSignals(False)
            if Z > 0:
                restore.append((i, Z, shell))

        # Restore q-grid settings (blockSignals to avoid early recomputation)
        for sp, key in [(self._q_min, 'q_min'), (self._q_max, 'q_max'),
                        (self._n_pts, 'n_pts')]:
            if key in data:
                sp.blockSignals(True)
                sp.setValue(data[key])
                sp.blockSignals(False)

        # Load each file
        errors = []
        base = self._next_group
        top = 0
        for entry in data.get('files', []):
            p = entry.get('path', '')
            try:
                ds = load_file(p, frame=entry.get('frame'))
                ds['energy'] = entry.get('energy')
                set_calibration(ds, entry.get('CF'), entry.get('Thickness'))
                ds['active'] = bool(entry.get('active', True))
                g = int(entry.get('group', 0))
                ds['group'] = base + g
                if entry.get('color'):
                    ds['color'] = tuple(entry['color'])
                top = max(top, g)
                self._datasets.append(ds)
            except Exception as e:
                errors.append(f'{Path(p).name}: {e}')

        self._next_group = base + top + 1
        self._sort_and_emit()
        for i, Z, shell in restore:          # a saved session: restore its elements
            self.set_element(i, Z, shell, calculate=True)

        if errors:
            QMessageBox.warning(
                self, f'{len(errors)} file(s) failed to load',
                '\n'.join(errors[:15]) +
                (f'\n… and {len(errors)-15} more' if len(errors) > 15 else ''))
        else:
            n = len(data.get('files', []))
            self._lbl_status.setText(
                f'Loaded: {Path(path).name}  ({n} files)')

    def _sort_and_emit(self):
        # Sort by energy
        # Sets stay together (in import order); energy order within each set
        self._datasets.sort(key=lambda d: (d.get('group', 0), d['energy'] or 0))

        # Rebuild table and curves from scratch
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        for c in self._curves:
            self._pw.removeItem(c)
        self._curves.clear()
        self._clear_fluor()
        self._chk_fl_use.setEnabled(any('I_sub' in d for d in self._datasets))

        total = len(self._datasets)
        for i, ds in enumerate(self._datasets):
            self._append_row(ds, i, total)

        # restore the selection from the 'active' flags (all active = nothing selected)
        if not all(d.get('active', True) for d in self._datasets):
            sm = self._table.selectionModel()
            for r, d in enumerate(self._datasets):
                if d.get('active', True):
                    sm.select(self._table.model().index(r, 0),
                              sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
        self._table.blockSignals(False)
        self._apply_selection()

        # Auto-set q range from active datasets
        active = [d for d in self._datasets if d.get('active', True)]
        if active:
            q_lo = max(d['q'].min() for d in active)
            q_hi = min(d['q'].max() for d in active)
            for sp in (self._q_min, self._q_max, self._n_pts):
                sp.blockSignals(True)
            self._q_min.setValue(q_lo)
            self._q_max.setValue(q_hi)
            for sp in (self._q_min, self._q_max, self._n_pts):
                sp.blockSignals(False)
            if not self._fluor_q_touched:
                self._fl_qmin.blockSignals(True); self._fl_qmax.blockSignals(True)
                self._fl_qmin.setValue(q_lo + 0.8 * (q_hi - q_lo))
                self._fl_qmax.setValue(q_hi)
                self._fl_qmin.blockSignals(False); self._fl_qmax.blockSignals(False)

        self._emit_active()

    def _emit_active(self):
        active = [d for d in self._datasets if d.get('active', True)]
        self.datasets_changed.emit(active)
        self._update_slider_range()
        # f'/f'' already calculated must follow the energies now in use (cached lookups)
        for i in range(3):
            if len(self._elem_fp[i]) > 0 and self._elem_Z[i]:
                self._compute_fp_fpp(i)

    # ── Public API ────────────────────────────────────────────────────────────
    def get_common_grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        active = [d for d in self._datasets if d.get('active', True)]
        if len(active) < 3:
            return None
        return interpolate_to_common_q(
            active,
            q_min=self._q_min.value(),
            q_max=self._q_max.value(),
            n_points=int(self._n_pts.value()),
        )

    def energies(self) -> list[float]:
        return [d['energy'] for d in self._datasets if d.get('active', True)]
