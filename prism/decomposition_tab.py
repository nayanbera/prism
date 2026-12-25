"""
q-space decomposition tab.

Direct mode   — WLS at each q → I_MM, I_RM, I_RR + propagated σ
Difference mode — subtract reference energy E_ref → I_RM, I_RR only
                  (I_MM cancels; more robust, lower κ)
"""

import re
import numpy as np
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QPushButton,
    QLabel, QCheckBox, QSplitter, QComboBox, QTabWidget, QFileDialog,
    QSizePolicy, QGridLayout, QDoubleSpinBox, QProgressBar, QApplication,
)
from PyQt6.QtCore import Qt, pyqtSignal, QEventLoop
import pyqtgraph as pg

from .core.crosshair import add_crosshair
from .core.decompose import set_progress_callback
from .core.decompose import (
    decompose, decompose_difference, stuhrmann_analysis, condition_number,
    cauchy_schwarz_ratio, solve_partials,
    decompose_multi, decompose_multi_per_edge, build_A_multi, condition_number_multi,
    compute_edge_groups, compute_edge_groups_by_energy, estimate_normalization_lowq,
)

# Variants shown side by side in the "Compare variants" tab (and offered by the export tab)
VARIANTS = ['C-S inequality', 'C-S equality (IMA)', 'IMA outside minima',
            'Relaxed IMA ρ(q)', 'Unconstrained']
_VARIANT_COLORS = {'C-S inequality': '#2196F3', 'C-S equality (IMA)': '#E91E63',
                   'IMA outside minima': '#4CAF50', 'Relaxed IMA ρ(q)': '#FF9800',
                   'Unconstrained': '#9e9e9e'}
_VARIANT_WIDTH = {'C-S inequality': 1.5, 'C-S equality (IMA)': 4.5, 'IMA outside minima': 3.0,
                  'Relaxed IMA ρ(q)': 1.5, 'Unconstrained': 1.0}
_VARIANT_TIPS = {
    'C-S inequality': 'Non-negative fit constrained to I_RM² ≤ I_MM·I_RR.',
    'C-S equality (IMA)': 'Isotropic Monodisperse Approximation: I_RM² = I_MM·I_RR at every q.',
    'IMA outside minima': 'IMA (equality) away from form-factor minima; C-S inequality fit\n'
                          'inside the minima, where the equality is not expected to hold.',
    'Relaxed IMA ρ(q)': 'I_RM² = ρ(q)·I_MM·I_RR with a smooth ρ(q) ≤ 1 estimated from the\n'
                        'unconstrained fit (running median in log q), then used in the fit.',
    'Unconstrained': 'Plain (weighted) least squares, no constraint — the reference.',
}

_COLORS = {'I_MM': '#2196F3', 'I_RM': '#4CAF50', 'I_RR': '#F44336'}


from .flowlayout import FlowLayout


class DecompositionTab(QWidget):
    decomposition_done = pyqtSignal(
        np.ndarray,   # q
        np.ndarray,   # I_MM
        np.ndarray,   # I_RM
        np.ndarray,   # I_RR
        np.ndarray,   # σ_MM
        np.ndarray,   # σ_RM
        np.ndarray,   # σ_RR
    )
    variants_done = pyqtSignal(object)   # {variant name: result dict} for the export tab
    result_stale = pyqtSignal(str)       # '' = results match the loaded data; else why they do not
    reference_loaded = pyqtSignal(
        np.ndarray,   # q
        np.ndarray,   # I_MM
        np.ndarray,   # I_RM
        np.ndarray,   # I_RR
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._q: np.ndarray | None        = None   # full grid from DataTab
        self._I_matrix: np.ndarray | None = None
        self._sig: np.ndarray | None      = None
        self._fp: np.ndarray | None       = None   # backward compat — elem 0
        self._fpp: np.ndarray | None      = None   # backward compat — elem 0
        self._elements: list[dict]        = []     # multi-element list
        self._energies: list[float]       = []
        self._result: dict | None         = None
        self._variants: dict              = {}
        self._sources: list[str]          = []     # file paths behind the loaded I(q, E)
        self._stale_reason                = ''
        # Stuhrmann multi-element panel state
        self._stuhr_panels:         list  = []
        self._stuhr_vb_resid:       list  = []
        self._stuhr_pts_resid:      list  = []
        self._stuhr_lbls:           list  = []
        self._stuhr_items_by_panel: list  = []   # list[list] — items per panel
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(3)

        # ── Top controls ──────────────────────────────────────────────────────
        top = FlowLayout()

        self._btn_run = QPushButton('Run decomposition')
        self._btn_run.clicked.connect(self._run)
        top.addWidget(self._btn_run)

        top.addWidget(QLabel('q range:'))
        from PyQt6.QtWidgets import QDoubleSpinBox as _DSB2
        self._spin_qmin = _DSB2(); self._spin_qmin.setDecimals(5)
        self._spin_qmin.setRange(0, 10); self._spin_qmin.setValue(0.0)
        self._spin_qmin.setFixedWidth(80)
        self._spin_qmax = _DSB2(); self._spin_qmax.setDecimals(4)
        self._spin_qmax.setRange(0, 10); self._spin_qmax.setValue(1.0)
        self._spin_qmax.setFixedWidth(75)
        top.addWidget(self._spin_qmin)
        top.addWidget(QLabel('–'))
        top.addWidget(self._spin_qmax)
        top.addWidget(QLabel('Å⁻¹'))

        self._chk_diff = QCheckBox('Difference mode (subtract reference E)')
        top.addWidget(self._chk_diff)

        top.addWidget(QLabel('Ref energy:'))
        self._combo_ref = QComboBox()
        self._combo_ref.setMinimumWidth(160)
        top.addWidget(self._combo_ref)

        top.addWidget(QLabel('Method:'))
        self._combo_method = QComboBox()
        self._combo_method.addItems(['WLS', 'OLS'])
        self._combo_method.setToolTip(
            'WLS — Weighted Least Squares: each energy weighted by 1/σ².\n'
            'OLS — Ordinary Least Squares: all energies treated equally.\n'
            'WLS is recommended when σ values are reliable.')
        self._combo_method.setFixedWidth(60)
        top.addWidget(self._combo_method)

        self._chk_log = QCheckBox('Log I')
        self._chk_log.setChecked(True)
        self._chk_log.toggled.connect(self._update_log)
        top.addWidget(self._chk_log)
        self._chk_logq = QCheckBox('Log q')
        self._chk_logq.setChecked(True)
        self._chk_logq.setToolTip('Log or linear q axis for the partial I(q) and C-S plots.')
        self._chk_logq.toggled.connect(self._update_log)
        top.addWidget(self._chk_logq)

        self._chk_errbar = QCheckBox('Error bars')
        self._chk_errbar.setChecked(True)
        self._chk_errbar.toggled.connect(self._refresh_errorbars)
        top.addWidget(self._chk_errbar)

        self._chk_nonneg = QCheckBox('I_MM, I_RR ≥ 0')
        self._chk_nonneg.setChecked(True)
        self._chk_nonneg.setToolTip(
            'Constrain the fit so I_MM(q) ≥ 0 and I_RR(q) ≥ 0 (they are |F|²\n'
            'terms and cannot be negative).  Applies to direct and difference\n'
            'mode (difference mode has no I_MM).  I_RM and cross-terms stay\n'
            'signed.  Error bars are those of the unconstrained fit.\n'
            'Re-run decomposition to apply.')
        top.addWidget(self._chk_nonneg)

        self._chk_cs_enforce = QCheckBox('Enforce C-S')
        self._chk_cs_enforce.setToolTip(
            'Constrain the fit so the Cauchy-Schwarz inequality\n'
            'I_RM² ≤ I_MM·I_RR holds at every q (direct mode only; implies\n'
            'I_MM, I_RR ≥ 0).  For multi-edge fits the inequality is applied\n'
            'after the fit by raising I_RiRi.  Re-run decomposition to apply.')
        top.addWidget(self._chk_cs_enforce)

        self._chk_ima = QCheckBox('IMA')
        self._chk_ima.setToolTip(
            'Isotropic Monodisperse Approximation: assume identical, spherically\n'
            'symmetric, monodisperse particles, so every partial is a product of\n'
            'real amplitudes, I_ij = F_i·F_j.  The Cauchy-Schwarz relation then\n'
            'holds as an EQUALITY, I_RM² = I_MM·I_RR (and I_RiRj = F_Ri·F_Rj).\n'
            'Fits F_M ≥ 0 and the signed F_R per q (non-linear) instead of the\n'
            'partials; overrides the ≥ 0 and Enforce C-S options.  Direct mode\n'
            'only.  Not valid for polydisperse or anisotropic samples.\n'
            'Re-run decomposition to apply.')
        top.addWidget(self._chk_ima)

        self._btn_lp = QPushButton('I_RR bounds (LP)')
        self._btn_lp.setToolTip(
            'Compute the upper and lower bounds on I_RR at each q by solving\n'
            'a linear program: largest/smallest I_RR consistent with all\n'
            'measured intensities within 1σ.  Direct mode only.')
        self._btn_lp.clicked.connect(self._run_lp_bounds)
        top.addWidget(self._btn_lp)

        self._chk_norm_opt = QCheckBox('Normalize cross-edge')
        self._chk_norm_opt.setToolTip(
            'Show cross-edge normalization controls (second row).\n'
            'Set β₂ / β₃ to correct for different absolute scales between edge\n'
            'measurements.  I_edge_i(q,E) is divided by βᵢ before the WLS solve.\n'
            'Direct mode, multi-element only.')
        top.addWidget(self._chk_norm_opt)

        self._chk_norm_opt.toggled.connect(self._on_norm_opt_toggled)

        top.addStretch()
        self._btn_ref = QPushButton('Load reference partials…')
        self._btn_ref.clicked.connect(self._load_reference)
        top.addWidget(self._btn_ref)
        self._btn_cmp = QPushButton('Compare systems…')
        self._btn_cmp.setToolTip('Plot the partials of several systems together: the decomposition '
                                 'just run (saved or not) and any number of saved partial files.')
        self._btn_cmp.clicked.connect(self.open_compare)
        top.addWidget(self._btn_cmp)
        self._chk_show_ref = QCheckBox('Show ref')
        self._chk_show_ref.setChecked(True)
        self._chk_show_ref.toggled.connect(self._toggle_ref_visibility)
        top.addWidget(self._chk_show_ref)
        self._lbl_status = QLabel('Load data and compute f\'/f\'\' first')
        self._lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored,
                                       QSizePolicy.Policy.Preferred)
        top.addWidget(self._lbl_status)
        lay.addLayout(top)

        # progress of the decomposition: bar + elapsed / remaining time
        prog = QHBoxLayout()
        self._prog = QProgressBar()
        self._prog.setRange(0, 100)
        self._prog.setFixedWidth(320)
        self._prog.setTextVisible(True)
        self._prog.setFormat('%p %')
        self._lbl_eta = QLabel('')
        prog.addWidget(self._prog)
        prog.addWidget(self._lbl_eta)
        prog.addStretch()
        lay.addLayout(prog)
        self._prog.setVisible(False)
        self._prog_total, self._prog_done = 1, 0
        self._prog_t0 = self._prog_last = 0.0

        # ── Cross-edge normalisation row (hidden until checkbox is ticked) ──────
        from PyQt6.QtWidgets import QDoubleSpinBox as _BSPIN, QFrame
        self._beta_row = QWidget()
        beta_lay = QHBoxLayout(self._beta_row)
        beta_lay.setContentsMargins(6, 2, 6, 2)

        beta_lay.addWidget(QLabel('Cross-edge β:'))

        beta_lay.addWidget(QLabel('β₂ ='))
        self._beta_spin_2 = _BSPIN()
        self._beta_spin_2.setDecimals(4)
        self._beta_spin_2.setRange(0.01, 100.0)
        self._beta_spin_2.setValue(1.0)
        self._beta_spin_2.setFixedWidth(80)
        self._beta_spin_2.setToolTip(
            'Normalization for element 2.  I₂(q,E) is divided by this value\n'
            'before the WLS solve.  1.0 = no change.')
        beta_lay.addWidget(self._beta_spin_2)

        self._beta_lbl_3 = QLabel('β₃ =')
        self._beta_spin_3 = _BSPIN()
        self._beta_spin_3.setDecimals(4)
        self._beta_spin_3.setRange(0.01, 100.0)
        self._beta_spin_3.setValue(1.0)
        self._beta_spin_3.setFixedWidth(80)
        self._beta_spin_3.setToolTip(
            'Normalization for element 3.  I₃(q,E) is divided by this value\n'
            'before the WLS solve.  1.0 = no change.')
        self._beta_lbl_3.setVisible(False)
        self._beta_spin_3.setVisible(False)
        beta_lay.addWidget(self._beta_lbl_3)
        beta_lay.addWidget(self._beta_spin_3)

        self._btn_est_beta = QPushButton('Estimate from low-q')
        self._btn_est_beta.setToolTip(
            'Fill β values from the low-q intensity ratio (assumes I(q_low) ≈ I_MM).\n'
            'UNRELIABLE when |2·f\'·I_RM| is comparable to I_MM at low q.\n'
            'Use as a starting point and verify via the Stuhrmann panels.')
        self._btn_est_beta.clicked.connect(self._estimate_beta_clicked)
        beta_lay.addWidget(self._btn_est_beta)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        beta_lay.addWidget(sep)

        self._beta_hint = QLabel(
            'Set β₂ from monitor count ratio or absolute flux calibration.  '
            '1.0 = no correction.')
        self._beta_hint.setStyleSheet('color: #888888; font-size: 11px;')
        beta_lay.addWidget(self._beta_hint)
        beta_lay.addStretch()

        self._beta_row.setVisible(False)
        lay.addWidget(self._beta_row)

        # ── Tab: I(q) plot / Stuhrmann ────────────────────────────────────────
        inner = QTabWidget()

        # Partial I(q) plot
        self._pw_iq = pg.PlotWidget(title='Partial structure factors I(q)')
        self._pw_iq.setLabel('bottom', 'q (Å⁻¹)')
        self._pw_iq.setLabel('left', 'I(q) (cm⁻¹)')
        _iq_legend = self._pw_iq.addLegend()
        self._pw_iq.setLogMode(x=True, y=True)
        # Use PlotCurveItem (not PlotDataItem) so we can apply log10 manually
        # and use connect='finite' reliably — PlotDataItem does not forward
        # connect='finite' to its inner PlotCurveItem in all PyQtGraph versions.
        self._curves_iq:     dict[str, pg.PlotCurveItem]   = {}
        self._curves_iq_neg: dict[str, pg.PlotCurveItem]   = {}
        self._neg_markers:   dict[str, pg.ScatterPlotItem] = {}
        self._err_items:     dict[str, pg.ErrorBarItem]    = {}
        for name, col in _COLORS.items():
            c = pg.PlotCurveItem(pen=pg.mkPen(col, width=2))
            self._pw_iq.addItem(c)
            _iq_legend.addItem(c, name)
            self._curves_iq[name] = c
            c_neg = pg.PlotCurveItem(
                pen=pg.mkPen(col, width=1.5,
                             style=pg.QtCore.Qt.PenStyle.DashLine))
            self._pw_iq.addItem(c_neg)
            self._curves_iq_neg[name] = c_neg
            # Inverted triangles at negative data points (conventional log-plot sign marker)
            m = pg.ScatterPlotItem(pen=pg.mkPen(None), brush=pg.mkBrush(col),
                                   symbol='t1', size=7)
            self._pw_iq.addItem(m)
            self._neg_markers[name] = m
            ei = pg.ErrorBarItem(x=np.array([]), y=np.array([]),
                                 top=np.array([]), bottom=np.array([]),
                                 pen=pg.mkPen(col, width=0.8))
            self._pw_iq.addItem(ei)
            self._err_items[name] = ei
        self._raw_curves: list = []
        # Dashed reference overlay — populated dynamically by _load_reference()
        self._ref_iq_curves: dict[str, pg.PlotDataItem] = {}

        # LP bounds band for I_RR (shown after clicking "I_RR bounds (LP)")
        _lp_pen = pg.mkPen('#ff4444', width=1,
                           style=pg.QtCore.Qt.PenStyle.DotLine)
        self._curve_lp_lo = self._pw_iq.plot([], [], pen=_lp_pen)
        self._curve_lp_hi = self._pw_iq.plot([], [], pen=_lp_pen,
                                              name='I_RR LP bounds')
        self._fill_lp = pg.FillBetweenItem(
            self._curve_lp_lo, self._curve_lp_hi,
            brush=pg.mkBrush(255, 68, 68, 45))
        self._pw_iq.addItem(self._fill_lp)

        # Cauchy-Schwarz diagnostic plot (below I(q))
        self._pw_cs = pg.PlotWidget(
            title='Cauchy-Schwarz ratio  CS(q) = I_RM² / (I_MM · I_RR)')
        self._pw_cs.setLabel('bottom', 'q (Å⁻¹)')
        self._pw_cs.setLabel('left', 'CS(q)')
        self._pw_cs.setLogMode(x=True, y=False)
        self._pw_cs.addItem(pg.InfiniteLine(
            pos=1.0, angle=0,
            pen=pg.mkPen('#ef5350', width=1.5,
                         style=pg.QtCore.Qt.PenStyle.DashLine)))
        self._curve_cs = self._pw_cs.plot(
            [], [], pen=pg.mkPen((180, 180, 180, 120), width=1.0))
        self._pts_cs_ok  = pg.ScatterPlotItem(
            pen=None, brush=pg.mkBrush('#66bb6a'), size=5)
        self._pts_cs_vio = pg.ScatterPlotItem(
            pen=None, brush=pg.mkBrush('#ef5350'), size=5)
        self._pw_cs.addItem(self._pts_cs_ok)
        self._pw_cs.addItem(self._pts_cs_vio)

        iq_split = QSplitter(Qt.Orientation.Vertical)
        iq_split.addWidget(self._pw_iq)
        iq_split.addWidget(self._pw_cs)
        iq_split.setSizes([340, 130])
        # vertical q markers (driven by the q slider of the Partials · Stuhrmann tab)
        _vpen = pg.mkPen('#ffffff', width=1.5, style=pg.QtCore.Qt.PenStyle.DashLine)
        self._iq_vline = pg.InfiniteLine(angle=90, movable=False, pen=_vpen)
        self._cs_vline = pg.InfiniteLine(angle=90, movable=False, pen=_vpen)
        self._pw_iq.addItem(self._iq_vline)
        self._pw_cs.addItem(self._cs_vline)

        # ── Compare variants: all constraint options side by side ─────────────
        cw = QWidget()
        clay = QVBoxLayout(cw)
        crow = FlowLayout()
        self._btn_compare = QPushButton('Compute / update comparison')
        self._btn_compare.setToolTip(
            'Run the decomposition once for every ticked variant (same method,\n'
            'q range, normalisation and elements as the main run) and overlay the\n'
            'results.  The ticked variants are also offered in the Export tab.')
        self._btn_compare.clicked.connect(self._run_compare)
        crow.addWidget(self._btn_compare)
        self._chk_variant = {}
        for name in VARIANTS:
            cb = QCheckBox(name)
            cb.setChecked(name != 'Unconstrained')
            cb.setToolTip(_VARIANT_TIPS[name])
            cb.setStyleSheet(f'color: {_VARIANT_COLORS[name]}; font-weight: bold;')
            cb.toggled.connect(self._update_compare_plots)
            crow.addWidget(cb)
            self._chk_variant[name] = cb
        self._spin_min_frac = QDoubleSpinBox()
        self._spin_min_frac.setRange(0.01, 0.9); self._spin_min_frac.setSingleStep(0.05)
        self._spin_min_frac.setValue(0.30)
        self._spin_min_frac.setToolTip(
            'A q is "in a minimum" when the I_MM or I_RR curve is below this fraction of the\n'
            'highest values on both sides within the window.  Used by "IMA outside minima".')
        self._spin_win = QDoubleSpinBox()
        self._spin_win.setRange(0.03, 1.0); self._spin_win.setSingleStep(0.05)
        self._spin_win.setValue(0.20); self._spin_win.setDecimals(2)
        self._spin_win.setToolTip(
            'Window half-width in decades of q: neighbourhood for minimum detection and the\n'
            'running median that smooths ρ(q).')
        crow.addWidget(QLabel('min. fraction')); crow.addWidget(self._spin_min_frac)
        crow.addWidget(QLabel('window (dex)')); crow.addWidget(self._spin_win)
        self._chk_cmp_logi = QCheckBox('Log I'); self._chk_cmp_logi.setChecked(True)
        self._chk_cmp_logq = QCheckBox('Log q'); self._chk_cmp_logq.setChecked(True)
        for cb in (self._chk_cmp_logi, self._chk_cmp_logq):
            cb.toggled.connect(self._update_compare_plots)
            crow.addWidget(cb)
        crow.addStretch()
        clay.addLayout(crow)
        self._lbl_cmp = QLabel('Tick the variants and press "Compute / update comparison"')
        clay.addWidget(self._lbl_cmp)

        grid = QGridLayout()
        self._cmp_plots = {}
        for k, (key, title) in enumerate([
                ('I_MM', 'I_MM'), ('I_RM', 'I_RM  (dashed = negative)'),
                ('I_RR', 'I_RR'), ('CS', 'Cauchy-Schwarz  I_RM² / (I_MM·I_RR)')]):
            pw = pg.PlotWidget(title=title)
            pw.setLabel('bottom', 'q (Å⁻¹)')
            pw.addLegend(offset=(5, 5))
            self._cmp_plots[key] = pw
            grid.addWidget(pw, k // 2, k % 2)
        self._cmp_plots['CS'].addItem(pg.InfiniteLine(
            pos=1.0, angle=0, pen=pg.mkPen('#ef5350', width=1.2,
                                           style=pg.QtCore.Qt.PenStyle.DashLine)))
        clay.addLayout(grid, 1)
        inner.addTab(cw, 'Compare variants')


        # Stuhrmann tab — embedded waterfall (left) + Stuhrmann (right) + q slider
        stw = QWidget()
        slay = QVBoxLayout(stw)

        st_ctrl = QHBoxLayout()
        self._chk_stuhr_log = QCheckBox('Log I (Stuhrmann)')
        self._chk_stuhr_log.toggled.connect(self._on_stuhr_log_toggled)
        self._chk_st_logi = QCheckBox('Log I (waterfall)')
        self._chk_st_logi.setChecked(True)
        self._chk_st_logi.toggled.connect(self._update_stuhr_waterfall)
        self._chk_st_logq = QCheckBox('Log q')
        self._chk_st_logq.setChecked(True)
        self._chk_st_logq.toggled.connect(self._on_st_logq_toggled)
        self._chk_st_showwf = QCheckBox('Show I(q,E) panel')
        self._chk_st_showwf.setChecked(True)
        self._chk_st_showwf.toggled.connect(lambda v: self._pw_st_wf.setVisible(v))
        for w in (self._chk_stuhr_log, self._chk_st_logi, self._chk_st_logq,
                  self._chk_st_showwf):
            st_ctrl.addWidget(w)
        st_ctrl.addStretch()
        slay.addLayout(st_ctrl)

        st_split = QSplitter(Qt.Orientation.Horizontal)

        # Left: embedded waterfall with vertical q-selection line
        self._pw_st_wf = pg.PlotWidget(title='I(q, E)  —  select q with slider')
        self._pw_st_wf.setLabel('bottom', 'q (Å⁻¹)')
        self._pw_st_wf.setLabel('left', 'I(q)  (cm⁻¹)')
        self._pw_st_wf.setLogMode(x=True, y=True)
        self._st_wf_curves: list[pg.PlotDataItem] = []
        self._st_vline = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen('#ffffff', width=1.5,
                         style=pg.QtCore.Qt.PenStyle.DashLine))
        self._pw_st_wf.addItem(self._st_vline)
        st_split.addWidget(self._pw_st_wf)

        # Middle: the decomposed partials (and C-S check) — same q marker as the others
        st_split.addWidget(iq_split)

        # Right: vertical splitter of per-element Stuhrmann panels
        self._stuhr_right_split = QSplitter(Qt.Orientation.Vertical)
        st_split.addWidget(self._stuhr_right_split)
        for _w in (self._pw_st_wf, iq_split, self._stuhr_right_split):
            _w.setMinimumSize(120, 120)      # let the window shrink; the splitter rebalances
        st_split.setSizes([360, 420, 360])
        slay.addWidget(st_split, 1)

        # Q slider
        from PyQt6.QtWidgets import QSlider
        sl_row = QHBoxLayout()
        sl_row.addWidget(QLabel('q  ='))
        self._sl_q = QSlider(Qt.Orientation.Horizontal)
        self._sl_q.setMinimum(0)
        self._sl_q.setMaximum(0)
        self._sl_q.setValue(0)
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
        self._lbl_suff = QLabel('')
        self._lbl_suff.setStyleSheet('font-size: 11px; color: #888888;')
        self._lbl_suff.setToolTip('Result of "Data sufficiency" for I_RR at this q.')
        self._lbl_suff.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sl_row.addWidget(self._lbl_suff, 1)
        slay.addLayout(sl_row)

        from .sufficiency_panel import SufficiencyPanel
        self._suff_panel = SufficiencyPanel(self._sufficiency_context)
        inner.addTab(self._suff_panel, 'Data sufficiency')

        self._stuhr_items: list = []
        self._stuhr_panel_crosshairs: list = []
        inner.insertTab(0, stw, 'Partials · Stuhrmann')
        inner.setCurrentIndex(0)

        self._coord_lbl = QLabel()
        self._coord_lbl.setStyleSheet('font-family: monospace; color: #555555;')
        self._coord_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                      QSizePolicy.Policy.Preferred)
        self._ch = [add_crosshair(self._pw_iq,   label=self._coord_lbl),
                    add_crosshair(self._pw_cs,   label=self._coord_lbl),
                    add_crosshair(self._pw_st_wf, label=self._coord_lbl)]
        lay.addWidget(inner)
        lay.addWidget(self._coord_lbl)

        # Build initial single Stuhrmann panel
        self._rebuild_stuhr_panels(1)

    def _on_stuhr_log_toggled(self, v: bool):
        for pw in self._stuhr_panels:
            pw.setLogMode(x=False, y=v)

    def _rebuild_stuhr_panels(self, n: int):
        """Rebuild N Stuhrmann panels in the right vertical splitter."""
        while self._stuhr_right_split.count() > 0:
            w = self._stuhr_right_split.widget(0)
            w.setParent(None)
        self._stuhr_panels.clear()
        self._stuhr_vb_resid.clear()
        self._stuhr_pts_resid.clear()
        self._stuhr_lbls.clear()
        self._stuhr_panel_crosshairs.clear()
        self._stuhr_items_by_panel.clear()
        self._stuhr_items.clear()   # legacy flat list — keep for compat

        n = max(1, n)
        for i in range(n):
            title = (f"Stuhrmann elem {i+1}: I_marginal vs f'_{i+1}"
                     if n > 1
                     else "Stuhrmann: I vs f'  at selected q")
            pw = pg.PlotWidget(title=title)
            pw.setLabel('bottom', "f'  (e)")
            pw.setLabel('left', 'I  (cm⁻¹)')
            pw.addLegend(offset=(10, 10))

            # Secondary ViewBox for residuals
            vb = pg.ViewBox()
            pw.scene().addItem(vb)
            pw.showAxis('right')
            pw.getAxis('right').setLabel('Weighted residual  (σ)', color='#ffd54f')
            pw.getAxis('right').linkToView(vb)
            vb.setXLink(pw.getViewBox())

            def _make_sync(pw_ref, vb_ref):
                def _sync():
                    vb_ref.setGeometry(pw_ref.getViewBox().sceneBoundingRect())
                    vb_ref.linkedViewChanged(pw_ref.getViewBox(), vb_ref.XAxis)
                return _sync
            pw.getViewBox().sigResized.connect(_make_sync(pw, vb))

            vb.addItem(pg.InfiniteLine(
                pos=0, angle=0,
                pen=pg.mkPen('#555555', width=1.0,
                             style=pg.QtCore.Qt.PenStyle.DashLine)))
            pts = pg.ScatterPlotItem(
                pen=pg.mkPen('#ffd54f', width=0.5),
                brush=pg.mkBrush('#ffd54f80'), size=7, symbol='d')
            vb.addItem(pts)

            lbl = QLabel()

            # Wrap in QWidget with label
            w = QWidget()
            wl = QVBoxLayout(w)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.addWidget(pw)
            wl.addWidget(lbl)

            self._stuhr_right_split.addWidget(w)
            self._stuhr_panels.append(pw)
            self._stuhr_vb_resid.append(vb)
            self._stuhr_pts_resid.append(pts)
            self._stuhr_lbls.append(lbl)
            self._stuhr_items_by_panel.append([])
            ch = add_crosshair(pw, label=self._coord_lbl)
            self._stuhr_panel_crosshairs.append(ch)

        if n > 1:
            self._stuhr_right_split.setSizes([400] * n)

    # Color scheme for reference partial curves
    _REF_COLORS = {
        'I_MM':   '#42A5F5',                         # blue 400
        'I_R1M':  '#66BB6A', 'I_R2M': '#26C6DA', 'I_R3M': '#FFCA28',   # green, cyan, amber
        'I_RM':   '#66BB6A',                         # legacy single-element alias
        'I_R1R1': '#EF5350', 'I_R2R2': '#AB47BC', 'I_R3R3': '#FF7043', # red, purple, deep-orange
        'I_RR':   '#EF5350',                         # legacy alias
        'I_R1R2': '#FF9800', 'I_R1R3': '#26A69A', 'I_R2R3': '#EC407A', # orange, teal, pink
    }

    def _load_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load reference partials', '',
            'Data files (*.dat *.txt);;All files (*)')
        if not path:
            return
        try:
            # Parse column names from header line "# q(1/A)  I_MM(cm-1)  ..."
            col_names = []
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line.startswith('#'):
                        break
                    # Look for the header row that has q(1/A) and partial names
                    if 'q(' in line or ('I_MM' in line and 'I_R' in line):
                        parts = line.lstrip('#').split()
                        col_names = [p.split('(')[0] for p in parts]
            data = np.loadtxt(path, comments='#')
            if data.ndim == 1:
                data = data.reshape(1, -1)
            q_ref = data[:, 0]

            # Fall back to positional names if header parse failed
            if len(col_names) != data.shape[1]:
                from .core.decompose import partial_names_multi
                n_partials = data.shape[1] - 1
                # Guess n_elem: (n+1)(n+2)/2 = n_partials
                for n_try in range(1, 4):
                    if (n_try + 1) * (n_try + 2) // 2 == n_partials:
                        col_names = ['q'] + partial_names_multi(n_try)
                        break
                else:
                    col_names = ['q'] + [f'col_{i}' for i in range(1, data.shape[1])]

            # Remove old reference curves from plot
            for curve in self._ref_iq_curves.values():
                self._pw_iq.removeItem(curve)
            self._ref_iq_curves.clear()

            # Create one dashed curve per partial column
            for ci, name in enumerate(col_names[1:], start=1):
                arr = np.abs(data[:, ci]) if 'RM' in name else data[:, ci]
                col = self._REF_COLORS.get(name, '#888888')
                curve = self._pw_iq.plot(
                    q_ref, arr, name=f'{name} ref',
                    pen=pg.mkPen(col, width=1.5,
                                 style=pg.QtCore.Qt.PenStyle.DashLine))
                self._ref_iq_curves[name] = curve

            self._toggle_ref_visibility(self._chk_show_ref.isChecked())

            # Emit backward-compat signal with first-element partials
            names = col_names[1:]
            def _col(n): return data[:, col_names.index(n)] if n in col_names else np.zeros_like(q_ref)
            I_MM = _col('I_MM')
            I_RM = _col('I_R1M') if 'I_R1M' in col_names else _col('I_RM')
            I_RR = _col('I_R1R1') if 'I_R1R1' in col_names else _col('I_RR')
            self.reference_loaded.emit(q_ref, I_MM, I_RM, I_RR)
            self._lbl_status.setText(
                f'Reference: {Path(path).name}  ({len(names)} partials)')
        except Exception as e:
            self._lbl_status.setText(f'Reference load error: {e}')

    def _toggle_ref_visibility(self, visible: bool):
        for curve in self._ref_iq_curves.values():
            curve.setVisible(visible)

    def _sufficiency_signature(self):
        return self._data_signature()

    def _sufficiency_context(self):
        """Inputs of the Data-sufficiency statistics (same q range / mode / method as Run)."""
        if self._q is None or self._I_matrix is None or self._fp is None:
            return 'Load ≥ 3 curves and calculate f′/f″ first.'
        if not self._energies_consistent():
            return "f'/f'' and the data have different numbers of energies — reselect the rows."
        qm = (self._q >= self._spin_qmin.value()) & (self._q <= self._spin_qmax.value())
        if qm.sum() < 3:
            return 'q range too narrow.'
        el = (self._elements or [{}])[0]
        return dict(q=self._q[qm], I=self._I_matrix[:, qm], sigma=self._sig[:, qm],
                    fp=self._fp, fpp=self._fpp, diff=self._chk_diff.isChecked(),
                    ref_idx=self._combo_ref.currentIndex(),
                    method=self._combo_method.currentText(),
                    Z=int(el.get('Z', 0) or 0), dE_eV=float(el.get('dE_eV', 0.0)),
                    energies=np.array(self._energies) if self._energies else None,
                    signature=self._data_signature())

    def _lp_conditions(self) -> dict:
        diff = self._chk_diff.isChecked()
        cs = self._chk_cs_enforce.isChecked() and not diff
        return dict(diff=diff, method=self._combo_method.currentText(),
                    nonneg=self._chk_nonneg.isChecked() or cs,
                    cs=cs, ima=self._chk_ima.isChecked() and not diff)

    def _run_lp_bounds(self):
        """Bounds on I_RiRi(q) for the conditions currently selected in the top row.

        Every q: the largest / smallest I_RR whose model reproduces all measured intensities
        within k·σ (k adaptive, ≥ 1).  The same model, q range and options as Run:
          · difference mode  → ΔI model (I_RM, I_RR), I_RR ≥ 0 if the box is ticked
          · direct mode      → I_MM, I_RM, I_RR (multi-element: per-edge offsets, β, cross terms)
          · I_MM, I_RR ≥ 0   → non-negativity bounds        · Enforce C-S → I_RR ≥ I_RM²/I_MM
          · IMA              → I_RM² = I_MM·I_RR (non-linear; scanned on a grid, one element)
          · WLS / OLS        → per-energy σ, or one common σ per q (median) for OLS
        """
        from scipy.optimize import linprog
        from .core.decompose import (build_A, build_A_multi, build_A_diff,
                                     partial_names_multi)
        if self._q is None or self._I_matrix is None or self._fp is None:
            self._lbl_status.setText('LP bounds: load ≥ 3 curves and f′/f″ first')
            return
        if not self._energies_consistent():
            self._lbl_status.setText("LP bounds: f'/f'' and the data have different numbers of "
                                     'energies — reselect the rows in the Data tab')
            return
        cond = self._lp_conditions()
        diff, method, nonneg, use_cs, ima = (cond[k] for k in ('diff', 'method', 'nonneg', 'cs', 'ima'))
        qmask = (self._q >= self._spin_qmin.value()) & (self._q <= self._spin_qmax.value())
        q, I_mat, sig_mat = self._q[qmask], self._I_matrix[:, qmask], self._sig[:, qmask]
        NQ = len(q)
        if NQ < 3:
            self._lbl_status.setText('q range too narrow — no data points')
            return
        r = self._result if (self._result is not None and len(self._result['q']) == NQ
                             and np.allclose(self._result['q'], q)) else None

        elems = self._elements if self._elements else [{'fp': self._fp, 'fpp': self._fpp}]
        n_elems = len(elems)
        pairs = [(np.asarray(e['fp'], float), np.asarray(e['fpp'], float)) for e in elems]
        fp0, fpp0 = pairs[0]

        # ── model: design matrix A, data rows, indices of the I_RR columns ───────────────
        out_elems = 1                      # elements whose I_RR band is computed
        mm_idx, rm_idxs, rr_idxs, off_idx = None, [], [], []
        mr = r.get('multi') if r else None
        if diff:
            ref = self._combo_ref.currentIndex()
            A, rows = build_A_diff(fp0, fpp0, ref)
            rm_idxs, rr_idxs = [0], [1]
            I_use = I_mat[rows] - I_mat[ref]
            S_use = np.sqrt(sig_mat[rows] ** 2 + sig_mat[ref] ** 2)
            mode_txt = 'difference'
        else:
            groups = None
            if n_elems > 1:
                groups = (r.get('edge_groups_all') if r else None)
                if groups is None:
                    groups = self._edge_groups(pairs, n_elems)
            beta = r.get('beta') if r else None
            I_use, S_use = I_mat, sig_mat
            if n_elems > 1 and beta is not None and groups is not None and len(beta) > 1:
                sc = np.asarray(beta)[groups]
                I_use, S_use = I_mat / sc[:, None], sig_mat / sc[:, None]
            ug = np.unique(groups) if groups is not None else []
            if n_elems > 1 and len(ug) > 1:
                if ima:
                    self._lbl_status.setText('LP bounds: IMA bounds are available for a single '
                                             'resonant element / single edge only')
                    return
                n_g = len(ug)
                names = partial_names_multi(n_elems, True)
                phys = build_A_multi(pairs, include_cross=True)[:, 1:]    # drop the I_MM column
                ind = np.zeros((len(fp0), n_g))
                for k, g in enumerate(ug):
                    ind[groups == g, k] = 1.0
                A = np.hstack([ind, phys])
                off_idx = list(range(n_g))
                rm_idxs = [n_g + i for i in range(n_elems)]
                rr_idxs = [n_g + n_elems + i for i in range(n_elems)]
                out_elems = n_elems
                mode_txt = f'direct, {n_elems} elements, {n_g} edge offsets'
            else:
                A = build_A(fp0, fpp0)
                mm_idx, rm_idxs, rr_idxs = 0, [1], [2]
                mode_txt = 'direct' + (', element 1 only' if n_elems > 1 else '')
        n_cols = A.shape[1]
        NE = A.shape[0]
        base_bounds = [(None, None)] * n_cols
        if nonneg:
            if mm_idx is not None:
                base_bounds[mm_idx] = (0, None)
            for k in off_idx:
                base_bounds[k] = (0, None)
            for k in rr_idxs:
                base_bounds[k] = (0, None)

        all_lo = [np.full(NQ, np.nan) for _ in range(out_elems)]
        all_hi = [np.full(NQ, np.nan) for _ in range(out_elems)]
        self._progress_start(NQ)
        self._lbl_status.setText('Running LP bounds…')
        try:
            for j in range(NQ):
                I_meas = I_use[:, j]
                sigma = np.maximum(S_use[:, j], 1e-30)
                if method == 'OLS':
                    sigma = np.full(NE, max(float(np.median(sigma)), 1e-30))
                w = 1.0 / sigma
                if ima:
                    lo, hi = self._ima_rr_bounds(I_meas, sigma, fp0, fpp0)
                    all_lo[0][j], all_hi[0][j] = lo, hi
                    self._progress_tick()
                    continue
                sol, *_ = np.linalg.lstsq(A * w[:, None], I_meas * w, rcond=None)
                k_j = max(1.0, np.abs((A @ sol - I_meas) / sigma).max()) * 1.05
                A_ub = np.vstack([A, -A])
                b_ub = np.concatenate([I_meas + k_j * sigma, -(I_meas - k_j * sigma)])
                for ei, rr_idx in enumerate(rr_idxs[:out_elems]):
                    var_bounds = list(base_bounds)
                    if use_cs:
                        if mr is not None and not diff:
                            RM_w = float(mr['partials'][mr['names'].index(f'I_R{ei + 1}M'), j])
                            MM_w = float(mr['partials'][mr['names'].index('I_MM'), j])
                        elif mm_idx is not None:
                            RM_w, MM_w = float(sol[rm_idxs[ei]]), float(sol[mm_idx])
                        else:
                            RM_w, MM_w = float(sol[rm_idxs[ei]]), float(np.mean(sol[off_idx]))
                        var_bounds[rr_idx] = (max(0.0, RM_w ** 2 / max(abs(MM_w), 1e-30)), None)
                    c_lo = [0.0] * n_cols; c_lo[rr_idx] = 1.0
                    c_hi = [0.0] * n_cols; c_hi[rr_idx] = -1.0
                    res_lo = linprog(c_lo, A_ub=A_ub, b_ub=b_ub, bounds=var_bounds, method='highs')
                    res_hi = linprog(c_hi, A_ub=A_ub, b_ub=b_ub, bounds=var_bounds, method='highs')
                    if res_lo.status == 0:
                        all_lo[ei][j] = res_lo.fun
                    if res_hi.status == 0:
                        all_hi[ei][j] = -res_hi.fun
                self._progress_tick()
        except Exception as e:
            self._progress_end(ok=False)
            self._lbl_status.setText(f'LP bounds error: {e}')
            return
        self._progress_end()

        for item in getattr(self, '_extra_lp_items', []):
            try:
                self._pw_iq.removeItem(item)
            except Exception:
                pass
        self._extra_lp_items = []
        lp_colors = ['#ff4444', '#FF9800', '#9C27B0']
        lo_f = lambda a: np.maximum(a, 1e-12) if self._chk_log.isChecked() else a
        valid0 = np.isfinite(all_lo[0]) & np.isfinite(all_hi[0]) & (all_hi[0] > 0)
        self._curve_lp_lo.setData(q[valid0], lo_f(all_lo[0][valid0]))
        self._curve_lp_hi.setData(q[valid0], all_hi[0][valid0])
        for ei in range(1, out_elems):
            col = lp_colors[ei % len(lp_colors)]
            pen = pg.mkPen(col, width=1, style=pg.QtCore.Qt.PenStyle.DotLine)
            v = np.isfinite(all_lo[ei]) & np.isfinite(all_hi[ei]) & (all_hi[ei] > 0)
            c_lo = self._pw_iq.plot(q[v], lo_f(all_lo[ei][v]), pen=pen)
            c_hi = self._pw_iq.plot(q[v], all_hi[ei][v], pen=pen,
                                    name=f'I_R{ei + 1}R{ei + 1} LP bounds')
            fill = pg.FillBetweenItem(c_lo, c_hi, brush=pg.mkBrush(
                *pg.mkColor(col).getRgb()[:3], 45))
            self._pw_iq.addItem(fill)
            self._extra_lp_items.extend([c_lo, c_hi, fill])
        self._lp_bounds = dict(q=q, lo=all_lo, hi=all_hi, conditions=cond)
        n_ok = sum(int((np.isfinite(all_lo[i]) & np.isfinite(all_hi[i])).sum())
                   for i in range(out_elems))
        flags = [f'{method}', mode_txt]
        if nonneg:
            flags.append('I_MM, I_RR ≥ 0')
        if use_cs:
            flags.append('C-S floor')
        if ima:
            flags.append('IMA')
        self._lbl_status.setText(f'I_RR bounds done [{", ".join(flags)}] — {n_ok} feasible '
                                 f'q-points of {NQ * out_elems}')

    @staticmethod
    def _ima_rr_bounds(I, sigma, fp, fpp):
        """Range of I_RR = F_R² under I(E) = (F_M + f'·F_R)² + f''²·F_R², F_M ≥ 0, F_R signed,
        for all (F_M, F_R) reproducing the data within k·σ (k adaptive, ≥ 1).  Grid search with
        two refinements around the feasible region."""
        fpp_min = max(float(np.min(np.abs(fpp))), 0.1)
        top = float(np.max(I + 3 * sigma))
        if not np.isfinite(top) or top <= 0:
            return np.nan, np.nan
        b_hi = np.sqrt(top) / fpp_min
        a_hi = np.sqrt(top) + float(np.max(np.abs(fp))) * b_hi
        a_rng, b_rng = (0.0, a_hi), (-b_hi, b_hi)
        f2 = fp ** 2 + fpp ** 2
        k = None
        for it in range(3):
            a = np.linspace(a_rng[0], a_rng[1], 120)
            b = np.linspace(b_rng[0], b_rng[1], 240)
            A_, B_ = np.meshgrid(a, b, indexing='ij')
            M = np.zeros(A_.shape)
            for i in range(len(I)):
                m = np.abs(A_ ** 2 + 2 * fp[i] * A_ * B_ + f2[i] * B_ ** 2 - I[i]) / sigma[i]
                np.maximum(M, m, out=M)
            if k is None:
                k = max(1.0, float(M.min())) * 1.05
            ok = M <= k
            if not ok.any():
                return np.nan, np.nan
            ia, ib = np.where(ok)
            da, db = a[1] - a[0], b[1] - b[0]
            if it == 2:
                bb = b[ib]
                lo = 0.0 if (bb.min() <= 0 <= bb.max()) else float(np.min(bb ** 2))
                return lo, float(np.max(bb ** 2))
            a_rng = (max(0.0, a[ia].min() - da), a[ia].max() + da)
            b_rng = (b[ib].min() - db, b[ib].max() + db)

    def _edge_groups(self, pairs, n_elems):
        """Energy → edge-group assignment (same rule as the decomposition run)."""
        energies = np.array(self._energies) if self._energies else None
        if energies is not None and len(energies) == len(pairs[0][0]):
            meta = [{'Z': e.get('Z', 0), 'shell': e.get('shell', ''),
                              'dE_eV': e.get('dE_eV', 0.0)} for e in self._elements]
            return compute_edge_groups_by_energy(meta, energies)
        return compute_edge_groups(pairs)

    # ── Cross-edge normalization helpers ──────────────────────────────────────
    def _on_norm_opt_toggled(self, checked: bool):
        n_elems = len(self._elements) if self._elements else 1
        self._beta_row.setVisible(checked)
        self._beta_lbl_3.setVisible(n_elems >= 3)
        self._beta_spin_3.setVisible(n_elems >= 3)

    def _estimate_beta_clicked(self):
        if self._q is None or self._I_matrix is None or not self._elements:
            return
        n_elems = len(self._elements)
        if n_elems <= 1:
            return
        elems = [(e['fp'], e['fpp']) for e in self._elements]
        qmask = ((self._q >= self._spin_qmin.value()) &
                 (self._q <= self._spin_qmax.value()))
        q_m = self._q[qmask]
        I_m = self._I_matrix[:, qmask]
        # Assign energies by proximity to each element's edge energy.
        # compute_edge_groups (argmax fpp) is unreliable with tabulated f''
        # because the white-line enhancement is absent.
        energies_keV = np.array(self._energies) if self._energies else None
        if energies_keV is not None and len(energies_keV) == len(elems[0][0]):
            elem_meta = [{'Z': e.get('Z', 0), 'shell': e.get('shell', ''),
                              'dE_eV': e.get('dE_eV', 0.0)}
                         for e in self._elements]
            edge_groups = compute_edge_groups_by_energy(elem_meta, energies_keV)
        else:
            edge_groups = compute_edge_groups(elems)
        try:
            beta = estimate_normalization_lowq(q_m, I_m, edge_groups)
        except Exception as exc:
            self._beta_hint.setText(f'Estimate failed: {exc}')
            self._beta_hint.setStyleSheet('color: #ff6666; font-size: 11px;')
            return
        if n_elems >= 2:
            self._beta_spin_2.setValue(float(beta[1]))
        if n_elems >= 3:
            self._beta_spin_3.setValue(float(beta[2]))
        parts = ', '.join(f'β{i+1}={b:.4f}' for i, b in enumerate(beta))
        self._beta_hint.setText(f'Estimated: {parts}  — click Run decomposition to apply')
        self._beta_hint.setStyleSheet('color: #aed581; font-size: 11px;')

    # ── Slots ─────────────────────────────────────────────────────────────────
    # ── progress ──────────────────────────────────────────────────────────────
    def _progress_start(self, total: int):
        import time
        self._prog_total, self._prog_done = max(int(total), 1), 0
        self._prog_t0 = self._prog_last = time.perf_counter()
        self._prog.setValue(0)
        self._prog.setFormat('%p %')
        self._prog.setVisible(True)
        self._lbl_eta.setText('starting…')
        self._btn_run.setEnabled(False)
        set_progress_callback(self._progress_tick)
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def _progress_tick(self):
        import time
        self._prog_done += 1
        now = time.perf_counter()
        if now - self._prog_last < 0.04 and self._prog_done < self._prog_total:
            return                                   # repaint at most ~25 times a second
        self._prog_last = now
        frac = min(self._prog_done / self._prog_total, 1.0)
        el = now - self._prog_t0
        self._prog.setValue(int(100 * frac))
        left = el * (1 - frac) / frac if frac > 0 else 0.0
        self._lbl_eta.setText(f'elapsed {el:.1f} s  ·  about {left:.1f} s left')
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def _progress_end(self, ok: bool = True):
        import time
        set_progress_callback(None)
        el = time.perf_counter() - self._prog_t0
        if ok:
            self._prog.setValue(100)
        self._lbl_eta.setText(f'finished in {el:.1f} s' if ok else f'stopped after {el:.1f} s')
        self._btn_run.setEnabled(True)
        self.last_run_seconds = el

    def _passes(self, n_elems: int, diff_mode: bool, ima: bool) -> int:
        """Number of times the per-q loop runs (for the expected total of the progress bar)."""
        if diff_mode or n_elems <= 1:
            return 1
        return 2 if ima else 1          # multi-element per-edge fit, plus the IMA pass

    def _run(self):
        if self._q is None or self._fp is None:
            self._invalidate_results('missing data')
            self._lbl_status.setText('Missing data or f\'/f\'\' (select ≥ 3 curves and calculate f′/f″)')
            return
        if len(self._fp) != self._I_matrix.shape[0]:
            self._invalidate_results('f′ / data mismatch')
            self._lbl_status.setText(
                f'Mismatch: {len(self._fp)} f\' values vs '
                f'{self._I_matrix.shape[0]} datasets')
            return
        n_elems = len(self._elements) if self._elements else 1
        if n_elems == 1:
            self._lbl_status.setText(
                'Running with 1 resonant element — '
                'compute f\'/f\'\' for all elements in the Data tab first for multi-element decomp')

        if not self._energies_consistent():
            self._invalidate_results('f′ / data mismatch')
            self._lbl_status.setText(
                "f'/f'' and the loaded datasets have different numbers of energies — "
                'reselect the rows in the Data tab (at least 3) and try again')
            return
        diff_mode = self._chk_diff.isChecked()
        ref_idx   = self._combo_ref.currentIndex()
        method    = self._combo_method.currentText()
        nonneg    = self._chk_nonneg.isChecked()
        enforce_cs = self._chk_cs_enforce.isChecked() and not diff_mode
        ima       = self._chk_ima.isChecked() and not diff_mode

        # Apply q range mask
        qmask = ((self._q >= self._spin_qmin.value()) &
                 (self._q <= self._spin_qmax.value()))
        q   = self._q[qmask]
        I   = self._I_matrix[:, qmask]
        sig = self._sig[:, qmask]

        if len(q) < 3:
            self._lbl_status.setText('q range too narrow — no data points')
            return

        self._lbl_status.setText('Running…')
        self._progress_start(len(q) * self._passes(n_elems, diff_mode, ima))
        try:
            if diff_mode:
                I_RM, I_RR, s_RM, s_RR = decompose_difference(
                    q, I, sig, self._fp, self._fpp, ref_idx, method=method,
                    nonneg=nonneg)
                I_MM = np.zeros_like(I_RM)
                s_MM = np.zeros_like(I_RM)
                # Multi-element result (diff mode — use element 0 only)
                multi_result = None
                beta_opt     = None
                edge_groups  = None
                edge_groups_all = None
            else:
                d = self._direct_partials(q, I, sig, n_elems, method, nonneg, enforce_cs, ima)
                I_MM, I_RM, I_RR = d['I_MM'], d['I_RM'], d['I_RR']
                s_MM, s_RM, s_RR = d['s_MM'], d['s_RM'], d['s_RR']
                multi_result, beta_opt = d['multi'], d['beta']
                edge_groups, edge_groups_all = d['edge_groups'], d['edge_groups_all']
        except Exception as e:
            self._progress_end(ok=False)
            self._invalidate_results('run failed')
            self._lbl_status.setText(f'Error: {e}')
            return
        self._progress_end()

        # Cauchy-Schwarz diagnostic (direct mode only).  Enforcement, if requested,
        # already happened inside the constrained solve.
        n_viol = 0
        if not diff_mode:
            cs_ratio = cauchy_schwarz_ratio(I_MM, I_RM, I_RR)
            n_viol = int((cs_ratio > 1.0 + 1e-6).sum())
        else:
            cs_ratio = np.zeros_like(I_RM)

        self._result = dict(
            q=q,
            I_MM=I_MM, I_RM=I_RM, I_RR=I_RR,
            s_MM=s_MM, s_RM=s_RM, s_RR=s_RR,
            cs_ratio=cs_ratio,
            diff_mode=diff_mode,
            I_raw=I,      # masked intensity
            sig_raw=sig,  # masked sigma — needed for LP bounds
            multi=multi_result,   # full multi-element result (None in diff mode)
            beta=beta_opt,        # normalization factors (None if not optimized)
            edge_groups=edge_groups,
            edge_groups_all=edge_groups_all if n_elems > 1 else None,
            source=self._source_info(
                dict(mode='difference' if diff_mode else 'direct', method=method,
                     nonneg=nonneg, cs_enforce=enforce_cs, ima=ima, n_elements=n_elems,
                     q_range=(float(q[0]), float(q[-1])))),
        )
        self._stale_reason = ''
        self.result_stale.emit('')

        self._update_iq_plot()
        self._update_stuhrmann()
        self.decomposition_done.emit(
            self._q, I_MM, I_RM, I_RR, s_MM, s_RM, s_RR)
        mode = 'difference' if diff_mode else 'direct'
        kappa_str = f'κ = {condition_number(self._fp, self._fpp):.1f}'
        if diff_mode:
            cs_str = ''
        elif ima:
            cs_str = '  |  IMA: I_RM² = I_MM·I_RR forced'
        elif n_viol == 0:
            cs_str = '  |  C-S: OK'
        elif self._chk_cs_enforce.isChecked():
            cs_str = f'  |  C-S: enforced ({n_viol} residual violations)'
        else:
            cs_str = f'  |  C-S: {n_viol}/{len(q)} violated'
        n_elems = len(self._elements) if self._elements else 1
        if beta_opt is not None:
            beta_str = '  |  β=[' + ', '.join(f'{b:.4f}' for b in beta_opt) + ']'
        else:
            beta_str = ''
        self._lbl_status.setText(
            f'Done [{mode}, {n_elems} elem] — {self._I_matrix.shape[0]} energies, '
            f'{len(q)} q-points  |  {kappa_str}{cs_str}{beta_str}')

    def _direct_partials(self, q, I, sig, n_elems, method, nonneg, enforce_cs, ima,
                         rho=None) -> dict:
        """Direct-mode decomposition with the given constraint flags (element-0 partials
        plus the full multi-element result)."""
        # Always use decompose_multi for consistency
        elems = [(e['fp'], e['fpp']) for e in self._elements] \
                if self._elements else [(self._fp, self._fpp)]

        # Build edge groups for N>1 (per-edge decomp + beta normalization)
        edge_groups_all = None
        if n_elems > 1:
            energies_keV = np.array(self._energies) if self._energies else None
            if (energies_keV is not None
                    and len(energies_keV) == len(elems[0][0])):
                elem_meta = [{'Z': e.get('Z', 0), 'shell': e.get('shell', ''),
                              'dE_eV': e.get('dE_eV', 0.0)}
                             for e in self._elements]
                edge_groups_all = compute_edge_groups_by_energy(
                    elem_meta, energies_keV)
            else:
                edge_groups_all = compute_edge_groups(elems)

        # Optional cross-edge normalization (manual β from spin boxes)
        beta_opt    = None
        edge_groups = None   # stored in result; only set when beta active
        if n_elems > 1 and self._chk_norm_opt.isChecked():
            beta_vals = [1.0]
            if n_elems >= 2:
                beta_vals.append(self._beta_spin_2.value())
            if n_elems >= 3:
                beta_vals.append(self._beta_spin_3.value())
            while len(beta_vals) < n_elems:
                beta_vals.append(1.0)
            beta_opt = np.array(beta_vals[:n_elems])
            if np.allclose(beta_opt, 1.0, atol=1e-6):
                beta_opt = None
            else:
                edge_groups = edge_groups_all  # activate display scaling

        # Global WLS with per-edge offsets + cross-terms for N>1.
        # Per-edge offsets handle cross-edge absolute scale mismatch;
        # include_cross=True eliminates the systematic bias in I_RiRi
        # caused by unmodelled cross-terms bleeding into diagonal partials.
        if n_elems > 1 and edge_groups_all is not None:
            mr = decompose_multi_per_edge(q, I, sig, elems,
                                          edge_groups_all, beta=beta_opt,
                                          include_cross=(n_elems > 1),
                                          method=method,
                                          nonneg=nonneg,
                                          enforce_cs=enforce_cs, ima=ima, rho=rho)
        else:
            mr = decompose_multi(q, I, sig, elems,
                                 beta=beta_opt, edge_groups=edge_groups,
                                 method=method, nonneg=nonneg,
                                 enforce_cs=enforce_cs, ima=ima, rho=rho)
        # Extract element-0 partials for backward compat
        names = mr['names']
        parts = mr['partials']
        errs  = mr['errors']
        I_MM = parts[names.index('I_MM')]
        I_RM = parts[names.index('I_R1M')]
        I_RR = parts[names.index('I_R1R1')]
        s_MM = errs[names.index('I_MM')]
        s_RM = errs[names.index('I_R1M')]
        s_RR = errs[names.index('I_R1R1')]
        multi_result = mr
        return dict(I_MM=I_MM, I_RM=I_RM, I_RR=I_RR, s_MM=s_MM, s_RM=s_RM, s_RR=s_RR,
                    multi=multi_result, beta=beta_opt, edge_groups=edge_groups,
                    edge_groups_all=edge_groups_all)

    def _update_iq_plot(self):
        r = self._result
        q = r['q']

        # Raw waterfall (gray) — use masked intensity so range matches partials
        for c in self._raw_curves:
            self._pw_iq.removeItem(c)
        self._raw_curves.clear()
        for row in r['I_raw']:
            c = self._pw_iq.plot(q, row,
                pen=pg.mkPen((160, 160, 160, 60), width=0.8))
            self._raw_curves.append(c)

        # PlotCurveItem does not auto-apply log transform — we do it manually
        # so connect='finite' reliably creates gaps at nan (sign crossings).
        log_y = self._chk_log.isChecked()
        xq = self._xq(q)

        # Always plot the 3 base partials (elem 0) with standard colors.
        # Log y: positive values solid; negative values drawn as |value|, dashed,
        # with inverted-triangle markers.  Linear y: signed values as they are.
        for name, key_I in [('I_MM', 'I_MM'), ('I_RM', 'I_RM'), ('I_RR', 'I_RR')]:
            Iq = r[key_I]
            if log_y:
                pos, neg = Iq > 0, Iq < 0
                self._curves_iq[name].setData(
                    xq, np.where(pos, np.log10(np.where(pos, Iq, 1.0)), np.nan),
                    connect='finite')
                self._curves_iq_neg[name].setData(
                    xq, np.where(neg, np.log10(np.where(neg, -Iq, 1.0)), np.nan),
                    connect='finite')
                self._neg_markers[name].setData(
                    x=xq[neg], y=np.log10(-Iq[neg]))
            else:
                self._curves_iq[name].setData(xq, Iq)
                self._curves_iq_neg[name].setData([], [])
                self._neg_markers[name].setData([], [])

        # Additional curves + error bars for N>1 elements (remove old ones first)
        for c in getattr(self, '_extra_iq_curves', []):
            self._pw_iq.removeItem(c)
        self._extra_iq_curves = []
        for _, _, ei in getattr(self, '_extra_err_meta', []):
            self._pw_iq.removeItem(ei)
        self._extra_err_meta = []   # list of (name, mr_idx, ErrorBarItem)

        mr = r.get('multi')
        if mr is not None and len(mr['names']) > 3:
            extra_colors = ['#FF9800', '#9C27B0', '#009688', '#F44336', '#2196F3']
            ec_idx = 0
            for name in mr['names']:
                if name in ('I_MM', 'I_R1M', 'I_R1R1'):
                    continue  # already shown
                idx = mr['names'].index(name)
                Iq = mr['partials'][idx]
                col = extra_colors[ec_idx % len(extra_colors)]
                ec_idx += 1
                if log_y:
                    pos, neg = Iq > 0, Iq < 0
                    y_pos = np.where(pos, np.log10(np.where(pos, Iq, 1.0)), np.nan)
                    y_neg = np.where(neg, np.log10(np.where(neg, -Iq, 1.0)), np.nan)
                else:
                    y_pos, y_neg = Iq, np.full_like(Iq, np.nan)
                c_pos = pg.PlotCurveItem(
                    xq, y_pos,
                    name=name, pen=pg.mkPen(col, width=2), connect='finite')
                self._pw_iq.addItem(c_pos)
                self._extra_iq_curves.append(c_pos)
                if log_y and neg.any():
                    c_neg = pg.PlotCurveItem(
                        xq, y_neg, connect='finite',
                        pen=pg.mkPen(col, width=1.5,
                                     style=pg.QtCore.Qt.PenStyle.DashLine))
                    self._pw_iq.addItem(c_neg)
                    self._extra_iq_curves.append(c_neg)
                ei = pg.ErrorBarItem(x=np.array([]), y=np.array([]),
                                     top=np.array([]), bottom=np.array([]),
                                     pen=pg.mkPen(col, width=0.8))
                self._pw_iq.addItem(ei)
                self._extra_err_meta.append((name, idx, ei))

        self._refresh_errorbars()
        self._update_cs_plot()

    def _update_cs_plot(self):
        """Refresh the Cauchy-Schwarz diagnostic panel."""
        if self._result is None:
            return
        q  = self._result['q']
        cs = self._result.get('cs_ratio')
        if cs is None or self._result.get('diff_mode', False):
            self._curve_cs.setData([], [])
            self._pts_cs_ok.setData([], [])
            self._pts_cs_vio.setData([], [])
            return
        ok  = cs <= 1.0
        vio = ~ok
        xq  = self._xq(q)           # ScatterPlotItem lives in ViewBox coords
        cs  = np.minimum(cs, 2.0)   # keep infinite / huge violations on-screen
        self._curve_cs.setData(q, cs)
        self._pts_cs_ok.setData( x=xq[ok],  y=cs[ok])
        self._pts_cs_vio.setData(x=xq[vio], y=cs[vio])

    def _refresh_errorbars(self):
        if self._result is None:
            return
        r    = self._result
        q    = r['q']
        show = self._chk_errbar.isChecked()
        log  = self._chk_log.isChecked()
        xq   = self._xq(q)
        # CS floor for I_RR: lower bar never goes below I_RM²/|I_MM|
        if not r.get('diff_mode', False):
            cs_floor = r['I_RM']**2 / np.maximum(np.abs(r['I_MM']), 1e-30)
        else:
            cs_floor = None

        for name, key_I, key_s in [
            ('I_MM', 'I_MM', 's_MM'),
            ('I_RM', 'I_RM', 's_RM'),
            ('I_RR', 'I_RR', 's_RR'),
        ]:
            raw_Iq = r[key_I]
            Iq  = np.maximum(np.abs(raw_Iq), 1e-40)
            si  = r[key_s]

            # For I_RR clip the bottom bar at the CS floor so it never extends
            # into the physically forbidden region below I_RM²/|I_MM|.
            if name == 'I_RR' and cs_floor is not None:
                bot = np.minimum(si, np.maximum(Iq - cs_floor, 0.0))
            else:
                bot = si

            if show:
                if log:
                    # ErrorBarItem is a raw ViewBox item — needs log10 coords.
                    # Bars are drawn around |value| (negative points are shown as
                    # dashed |value|); require |I| > bot so log10(|I| - bot) is finite.
                    ok_log = (bot > 0) & (Iq > bot)
                    lIq = np.log10(Iq[ok_log])
                    top    = np.log10(Iq[ok_log] + si[ok_log]) - lIq
                    bottom = lIq - np.log10(Iq[ok_log] - bot[ok_log])
                    self._err_items[name].setData(
                        x=xq[ok_log], y=lIq, top=top, bottom=bottom)
                else:
                    ok = si > 0
                    self._err_items[name].setData(
                        x=xq[ok], y=raw_Iq[ok], top=si[ok], bottom=si[ok])
            else:
                self._err_items[name].setData(
                    x=np.array([]), y=np.array([]),
                    top=np.array([]), bottom=np.array([]))

        # Extra components for N>1 elements
        mr = r.get('multi')
        empty = np.array([])
        I_MM_g = mr['partials'][mr['names'].index('I_MM')] if mr is not None else None
        for comp_name, mr_idx, ei in getattr(self, '_extra_err_meta', []):
            if not show or mr is None:
                ei.setData(x=empty, y=empty, top=empty, bottom=empty)
                continue
            raw_Iq = mr['partials'][mr_idx]
            si     = mr['errors'][mr_idx]
            Iq     = np.maximum(np.abs(raw_Iq), 1e-40)

            # CS floor for I_RiRi components: bottom bar ≥ I_RiM² / |I_MM|
            rr_match = re.fullmatch(r'I_R(\d+)R\1', comp_name)
            if rr_match and I_MM_g is not None:
                i_str    = rr_match.group(1)
                rm_name  = f'I_R{i_str}M'
                if rm_name in mr['names']:
                    I_RiM_g  = mr['partials'][mr['names'].index(rm_name)]
                    cs_floor = I_RiM_g**2 / np.maximum(np.abs(I_MM_g), 1e-30)
                    bot = np.minimum(si, np.maximum(Iq - cs_floor, 0.0))
                else:
                    bot = si
            else:
                bot = si

            ok = (bot > 0) if log else (si > 0)
            if not ok.any():
                ei.setData(x=empty, y=empty, top=empty, bottom=empty)
                continue
            if log:
                # Also require Iq > bot so log10(Iq - bot) is finite.
                # Points where the lower bound reaches ≤ 0 are simply not drawn.
                ok_log = ok & (Iq > bot)
                if not ok_log.any():
                    ei.setData(x=empty, y=empty, top=empty, bottom=empty)
                    continue
                lq_ok  = xq[ok_log]
                lIq_ok = np.log10(Iq[ok_log])
                top    = np.log10(Iq[ok_log] + si[ok_log]) - lIq_ok
                bottom = lIq_ok - np.log10(Iq[ok_log] - bot[ok_log])
                ei.setData(x=lq_ok, y=lIq_ok, top=top, bottom=bottom)
            else:
                ei.setData(x=xq[ok], y=raw_Iq[ok], top=si[ok], bottom=si[ok])

    def _xq(self, q: np.ndarray) -> np.ndarray:
        """x coordinates for raw ViewBox items: log10(q) in log-q mode, else q."""
        return np.log10(q) if self._chk_logq.isChecked() else np.asarray(q)

    def _update_log(self, _=None):
        self._pw_iq.setLogMode(x=self._chk_logq.isChecked(),
                               y=self._chk_log.isChecked())
        self._pw_cs.setLogMode(x=self._chk_logq.isChecked(), y=False)
        self._update_st_vline()
        if self._result is not None:
            self._update_iq_plot()   # PlotCurveItems need manual re-render on log toggle
        else:
            self._refresh_errorbars()


    def _update_stuhrmann(self):
        """Called when data/fp/fpp arrive; rebuilds embedded waterfall + redraws Stuhrmann."""
        if self._q is None or self._fp is None or self._I_matrix is None:
            return
        self._update_stuhr_waterfall()
        NQ = len(self._q)
        self._sl_q.blockSignals(True)
        self._sl_q.setMaximum(NQ - 1)
        default_idx = NQ // 10
        self._sl_q.setValue(default_idx)
        self._sl_q.blockSignals(False)
        self._on_q_slider(default_idx)

    def _update_stuhr_waterfall(self):
        """Rebuild the embedded waterfall (inside the Stuhrmann tab)."""
        if self._q is None or self._I_matrix is None:
            return
        for c in self._st_wf_curves:
            self._pw_st_wf.removeItem(c)
        self._st_wf_curves.clear()

        log_y = self._chk_st_logi.isChecked()
        log_q = self._chk_st_logq.isChecked()
        self._pw_st_wf.setLogMode(x=log_q, y=log_y)

        N_E      = self._I_matrix.shape[0]
        energies = self._energies if self._energies else list(range(N_E))
        E_arr    = np.array([e if e is not None else i
                             for i, e in enumerate(energies)], dtype=float)
        E_min, E_max = E_arr.min(), E_arr.max()
        E_span = E_max - E_min if E_max > E_min else 1.0

        def _ecol(t):
            stops = [(0.0, (0, 0, 255)), (0.33, (0, 200, 255)),
                     (0.5, (0, 220, 0)), (0.67, (255, 220, 0)), (1.0, (255, 0, 0))]
            for i in range(len(stops) - 1):
                t0, c0 = stops[i]; t1, c1 = stops[i + 1]
                if t0 <= t <= t1:
                    f = (t - t0) / (t1 - t0)
                    return pg.QtGui.QColor(*(int(c0[k] + f * (c1[k] - c0[k])) for k in range(3)))
            return pg.QtGui.QColor(255, 0, 0)

        for k in range(N_E):
            t    = (E_arr[k] - E_min) / E_span
            col  = _ecol(t)
            Iq   = self._I_matrix[k]
            mask = Iq > 0
            if not mask.any():
                continue
            c = self._pw_st_wf.plot(
                self._q[mask], Iq[mask],
                pen=pg.mkPen(col, width=1.2))
            self._st_wf_curves.append(c)

        self._update_st_vline()

    def _on_st_logq_toggled(self, log_q: bool):
        self._pw_st_wf.setLogMode(x=log_q, y=self._chk_st_logi.isChecked())
        self._update_stuhr_waterfall()

    def _update_st_vline(self):
        """Position the vertical dashed line at the currently selected q."""
        if self._q is None or len(self._q) == 0:
            return
        idx   = max(0, min(self._sl_q.value(), len(self._q) - 1))
        q_val = self._q[idx]
        # InfiniteLine lives in ViewBox coordinates; log mode transforms data→log10
        if self._chk_st_logq.isChecked():
            self._st_vline.setPos(np.log10(q_val))
        else:
            self._st_vline.setPos(q_val)
        # same q on the decomposed-partials plots (their log-q setting is independent)
        lg = self._chk_logq.isChecked()
        pos = np.log10(q_val) if lg else q_val
        self._iq_vline.setPos(pos)
        self._cs_vline.setPos(pos)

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
        q = self._q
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
        if self._q is None or len(self._q) == 0:
            return
        idx   = max(0, min(idx, len(self._q) - 1))
        q_val = self._q[idx]
        self._lbl_suff.setText(self._suff_panel.text_at(q_val))
        self._lbl_q_val.setText(f'Å⁻¹  [{idx + 1}/{len(self._q)}]')
        if not self._ed_q.hasFocus():
            self._ed_q.setText(f'{q_val:.5g}')
        self._update_st_vline()
        self._plot_stuhrmann_at(idx)

    def _plot_stuhrmann_at(self, idx: int):
        """Plot I vs f'_i(E) for each active element in its own panel."""
        if self._q is None or self._fp is None or self._I_matrix is None:
            return
        if idx < 0 or idx >= len(self._q):
            return
        if not self._energies_consistent():
            return          # f'/f'' and the intensity matrix are momentarily out of step

        from .core.decompose import build_A
        from numpy.linalg import lstsq

        q_j   = self._q[idx]
        Iq_j  = self._I_matrix[:, idx].copy()
        sig_j = self._sig[:, idx].copy()

        # If a cross-edge β correction was applied to the decomposition, apply
        # the same scaling here so the marginal intensities are consistent with
        # the global partials extracted from the β-corrected data.
        r_beta = self._result
        if r_beta is not None:
            beta_v = r_beta.get('beta')
            eg_v   = r_beta.get('edge_groups')
            if beta_v is not None and eg_v is not None:
                scale  = beta_v[eg_v]      # (N_E,)
                Iq_j   = Iq_j  / scale
                sig_j  = sig_j / scale

        # Determine active elements to plot
        elems = self._elements if self._elements else \
                [{'fp': self._fp, 'fpp': self._fpp, 'Z': 0, 'label': 'R1'}]
        n_elems = len(elems)

        # Rebuild panels if count changed
        if len(self._stuhr_panels) != n_elems:
            self._rebuild_stuhr_panels(n_elems)

        # Global decomp result lookup
        r    = self._result
        ri   = None
        if r is not None:
            ri = int(np.argmin(np.abs(r['q'] - q_j)))

        col_data = pg.mkColor('#4fc3f7')
        col_fit  = pg.mkColor('#ff8a65')

        for panel_i, elem in enumerate(elems):
            pw  = self._stuhr_panels[panel_i]
            vb  = self._stuhr_vb_resid[panel_i]
            pts_resid = self._stuhr_pts_resid[panel_i]
            lbl = self._stuhr_lbls[panel_i]

            # Clear panel — use per-panel list so multi-panel works correctly
            for item in list(self._stuhr_items_by_panel[panel_i]):
                try:
                    pw.removeItem(item)
                except Exception:
                    pass
            self._stuhr_items_by_panel[panel_i].clear()
            try:
                pw.getPlotItem().legend.clear()
            except Exception:
                pass
            pts_resid.setData([], [])

            fp  = elem['fp']
            fpp = elem['fpp']

            if len(fp) == 0:
                continue

            # Near-edge mask: keep only energies belonging to this element's edge.
            # For N>1 use the edge-group assignment so each panel shows only its
            # own edge energies (the fp-threshold alone also selects off-edge
            # energies from the other element's scan where f'_i is ~constant).
            eg_all = r.get('edge_groups_all') if r is not None else None
            if n_elems > 1 and eg_all is not None:
                mask = (eg_all == panel_i)
                if mask.sum() < 3:
                    mask = np.ones(len(fp), dtype=bool)   # fallback: show all
            elif n_elems == 1:
                mask = np.ones(len(fp), dtype=bool)       # single element: show every energy
            else:
                fp_max   = float(np.max(fp))
                fp_range = float(np.max(fp) - np.min(fp))
                threshold = max(0.5, 0.05 * fp_range)
                mask = fp < (fp_max - threshold)
                if mask.sum() < 3:
                    mask = np.ones(len(fp), dtype=bool)   # fallback: show all

            fp_m   = fp[mask]
            fpp_m  = fpp[mask]
            Iq_m   = Iq_j[mask]
            sig_m  = sig_j[mask]

            # Compute marginal intensity for this element (on masked subset)
            if n_elems == 1 or r is None:
                I_marginal = Iq_m
            else:
                names   = r['multi']['names']
                parts_q = r['multi']['partials'][:, ri]
                I_MM_g  = parts_q[names.index('I_MM')]
                I_marginal = Iq_m.copy() - I_MM_g
                for j, other in enumerate(elems):
                    if j == panel_i:
                        continue
                    fp_j  = other['fp'][mask]
                    fpp_j = other['fpp'][mask]
                    nm_RjM  = f'I_R{j+1}M'
                    nm_RjRj = f'I_R{j+1}R{j+1}'
                    I_RjM  = parts_q[names.index(nm_RjM)]  if nm_RjM  in names else 0.0
                    I_RjRj = parts_q[names.index(nm_RjRj)] if nm_RjRj in names else 0.0
                    I_marginal -= 2.0 * fp_j * I_RjM + (fp_j**2 + fpp_j**2) * I_RjRj
                    # cross-term I_RiRj intentionally kept in I_marginal so the
                    # decomp fit curve (which includes it) matches the data

            # Local WLS solve on near-edge energies only
            A_loc = build_A(fp_m, fpp_m)
            w     = 1.0 / np.maximum(sig_m, 1e-30)
            Aw = A_loc * w[:, None]
            sol, _e = solve_partials(
                A_loc, I_marginal, 1.0 / w, 'WLS',
                nonneg=self._chk_nonneg.isChecked(),
                enforce_cs=self._chk_cs_enforce.isChecked(),
                ima=self._chk_ima.isChecked())
            I_MM_j, I_RM_j, I_RR_j = sol
            try:
                loc_err = np.sqrt(np.maximum(np.diag(np.linalg.inv(Aw.T @ Aw)), 0))
            except np.linalg.LinAlgError:
                loc_err = np.full(3, np.nan)

            fp_dense  = np.linspace(fp_m.min() - 0.5, fp_m.max() + 0.5, 300)
            _sort     = np.argsort(fp_m)
            fpp_dense = np.interp(fp_dense, fp_m[_sort], fpp_m[_sort])
            I_fit     = (I_MM_j + 2*fp_dense*I_RM_j
                         + (fp_dense**2 + fpp_dense**2)*I_RR_j)

            new_items = []

            scatter = pg.ScatterPlotItem(
                x=fp_m, y=I_marginal, size=9,
                pen=pg.mkPen(col_data), brush=pg.mkBrush(col_data),
                name='data')
            pw.addItem(scatter)
            new_items.append(scatter)

            ei = pg.ErrorBarItem(x=fp_m, y=I_marginal, top=sig_m, bottom=sig_m,
                                 pen=pg.mkPen(col_data, width=1.0))
            pw.addItem(ei)
            new_items.append(ei)

            fit_c = pg.PlotDataItem(fp_dense, I_fit,
                                    pen=pg.mkPen(col_fit, width=2.0),
                                    name='local fit')
            pw.addItem(fit_c)
            new_items.append(fit_c)

            # Extract global decomp fit parameters before residuals (needed for
            # N>1 where we show global-model residuals, not local-fit residuals).
            I_MM_g = I_RiM_g = I_RiRi_g = None
            if r is not None and ri is not None:
                nm_RiM  = f'I_R{panel_i+1}M'
                nm_RiRi = f'I_R{panel_i+1}R{panel_i+1}'
                names_g  = r['multi']['names'] if r.get('multi') else ['I_MM', 'I_R1M', 'I_R1R1']
                parts_ri = r['multi']['partials'][:, ri] if r.get('multi') \
                           else np.array([r['I_MM'][ri], r['I_RM'][ri], r['I_RR'][ri]])
                I_MM_g   = parts_ri[names_g.index('I_MM')]
                I_RiM_g  = parts_ri[names_g.index(nm_RiM)]  if nm_RiM  in names_g else r['I_RM'][ri]
                I_RiRi_g = parts_ri[names_g.index(nm_RiRi)] if nm_RiRi in names_g else r['I_RR'][ri]

            # For N>1: find WLS-optimal intercept for the global slopes against
            # the marginal data.  Using I_MM_j (from local 3-param fit) would
            # mix local and global parameters and cause a systematic offset when
            # the local and global slopes differ.
            const_g = None
            if n_elems > 1 and I_RiM_g is not None:
                curve_g  = 2*fp_m*I_RiM_g + (fp_m**2 + fpp_m**2)*I_RiRi_g
                w2       = (1.0 / np.maximum(sig_m, 1e-30))**2
                const_g  = float(np.sum(w2 * (I_marginal - curve_g)) / np.sum(w2))

            # Weighted residuals.  For N=1 use local-fit model; for N>1 use
            # the global decomp fit with its optimally anchored intercept.
            if n_elems > 1 and const_g is not None:
                I_model_pts = (const_g + 2*fp_m*I_RiM_g
                               + (fp_m**2 + fpp_m**2)*I_RiRi_g)
            else:
                I_model_pts = (I_MM_j + 2*fp_m*I_RM_j
                               + (fp_m**2 + fpp_m**2)*I_RR_j)
            resid_w = (I_marginal - I_model_pts) / np.maximum(sig_m, 1e-30)
            pts_resid.setData(x=fp_m, y=resid_w)

            # Global decomp fit overlay
            if I_RiM_g is not None:
                if n_elems == 1:
                    I_comp = (I_MM_g + 2*fp_dense*I_RiM_g
                              + (fp_dense**2 + fpp_dense**2)*I_RiRi_g)
                else:
                    I_comp = (const_g + 2*fp_dense*I_RiM_g
                              + (fp_dense**2 + fpp_dense**2)*I_RiRi_g)
                comp_c = pg.PlotDataItem(
                    fp_dense, I_comp,
                    pen=pg.mkPen('#aed581', width=1.5,
                                 style=pg.QtCore.Qt.PenStyle.DashLine),
                    name='decomp. fit')
                pw.addItem(comp_c)
                new_items.append(comp_c)

            self._stuhr_items_by_panel[panel_i] = new_items
            txt = (f'q = {q_j:.4f} Å⁻¹  elem {panel_i+1}  |  local fit '
                   f'({int(mask.sum())}/{len(mask)} energies):  '
                   f'I_MM = {I_MM_j:.4g}±{loc_err[0]:.2g}   '
                   f'I_RM = {I_RM_j:.4g}±{loc_err[1]:.2g}   '
                   f'I_RR = {I_RR_j:.4g}±{loc_err[2]:.2g}  cm⁻¹')
            if I_RiM_g is not None and n_elems == 1:
                txt += (f'\nglobal decomposition (all {len(mask)} energies):  '
                        f"I_MM = {I_MM_g:.4g}±{r['s_MM'][ri]:.2g}   "
                        f"I_RM = {I_RiM_g:.4g}±{r['s_RM'][ri]:.2g}   "
                        f"I_RR = {I_RiRi_g:.4g}±{r['s_RR'][ri]:.2g}")
            lbl.setText(txt)

    # ── Public API ────────────────────────────────────────────────────────────
    def _data_signature(self) -> str:
        """Fingerprint of everything a decomposition is computed from (I(q,E), σ, energies, f′/f″)."""
        import hashlib
        if self._I_matrix is None:
            return ''
        h = hashlib.sha1()
        for a in (self._q, self._I_matrix, self._sig, np.asarray(self._energies, float)):
            h.update(np.ascontiguousarray(a, dtype=float).tobytes())
        for e in (self._elements or []):
            h.update(np.ascontiguousarray(e['fp'], dtype=float).tobytes())
            h.update(np.ascontiguousarray(e['fpp'], dtype=float).tobytes())
        return h.hexdigest()

    def _check_stale(self):
        """Tell the user (and the Export tab) when the stored results no longer match the data."""
        sp = getattr(self, '_suff_panel', None)
        if sp is not None and sp.result is not None:
            sig = self._data_signature()
            if sp.result.get('signature') not in (None, sig):
                sp.result = None
                sp._txt.setPlainText('Data changed — press "Evaluate data sufficiency" again.')
                self._lbl_suff.setText('')
        have = bool(self._result) or bool(self._variants)
        if not have:
            return
        sigs = [r.get('source', {}).get('signature') for r in
                ([self._result] if self._result else []) + list(self._variants.values())]
        now = self._data_signature()
        reason = '' if all(x == now for x in sigs) else (
            'the selected data / f′,f″ changed after this decomposition was run')
        if reason != self._stale_reason:
            self._stale_reason = reason
            self.result_stale.emit(reason)
            if reason:
                self._lbl_status.setText(
                    '⚠ Data changed since the last run — the results shown (and anything you '
                    'save from them) belong to the PREVIOUS data. Click Run decomposition again.')

    def _invalidate_results(self, why: str):
        """A run could not be made: drop old results so they can't be saved under the new data."""
        if self._result is not None or self._variants:
            self._result = None
            self._variants = {}
            self.result_stale.emit('cleared: ' + why)
            self.variants_done.emit({})
        self._stale_reason = ''

    def clear_data(self):
        """Fewer than 3 curves selected: forget the I(q,E) matrix so Run cannot use old data."""
        self._q = self._I_matrix = self._sig = None
        self._sources = []
        if self._result is not None or self._variants:
            self._stale_reason = 'the selected data / f′,f″ changed after this decomposition was run'
            self.result_stale.emit(self._stale_reason)
            self._lbl_status.setText('⚠ Fewer than 3 curves selected — previous results belong '
                                     'to the old data. Select ≥ 3 curves and run again.')

    def set_data(self, q: np.ndarray, I_matrix: np.ndarray,
                 sig_matrix: np.ndarray, energies: list[float] | None = None,
                 sources: list[str] | None = None):
        self._sources  = list(sources or [])
        self._q        = q
        self._I_matrix = I_matrix
        self._sig      = sig_matrix
        if energies:
            self._energies = energies
            self._combo_ref.clear()
            for e in energies:
                self._combo_ref.addItem(f'{e:.4f} keV')
        # Auto-set q range spinboxes to full data extent
        for sp in (self._spin_qmin, self._spin_qmax):
            sp.blockSignals(True)
        self._spin_qmin.setValue(float(q[0]))
        self._spin_qmax.setValue(float(q[-1]))
        for sp in (self._spin_qmin, self._spin_qmax):
            sp.blockSignals(False)
        self._update_stuhr_waterfall()
        self._check_stale()

    def set_elements(self, elements: list):
        """Set multi-element list. Each item: {'Z','label','fp','fpp'}."""
        self._elements = elements
        if elements:
            self._fp  = elements[0]['fp']
            self._fpp = elements[0]['fpp']
        n = max(1, len(elements))
        self._rebuild_stuhr_panels(n)
        # Refresh β₃ visibility based on actual element count
        self._beta_lbl_3.setVisible(n >= 3)
        self._beta_spin_3.setVisible(n >= 3)
        self._update_stuhrmann()
        self._check_stale()

    def set_fp_fpp(self, fp: np.ndarray, fpp: np.ndarray):
        """Backward-compat shim — wraps into single-element list."""
        self.set_elements([{'fp': fp, 'fpp': fpp, 'Z': 0, 'label': 'R1'}])

    def _energies_consistent(self) -> bool:
        """True when every element's f'/f'' has one value per energy of the loaded I(q, E).
        They can differ for a moment (or longer) when the Data-tab selection changes: the
        elements follow the selected rows, the intensity matrix only updates with >= 3 curves."""
        if self._I_matrix is None:
            return False
        n = self._I_matrix.shape[0]
        elems = self._elements or ([{'fp': self._fp}] if self._fp is not None else [])
        return bool(elems) and all(len(e['fp']) == n for e in elems)

    # ── Compare variants ──────────────────────────────────────────────────────
    def _variant_chi2(self, d: dict, q, I, sig, ima: bool):
        """Reduced χ² of the single-element 3-column model, else None."""
        if len(self._elements or [1]) != 1 or self._fp is None:
            return None
        A = build_A_multi([(self._fp, self._fpp)])
        P = np.vstack([d['I_MM'], d['I_RM'], d['I_RR']])
        chi = np.sum(((I - A @ P) / np.maximum(sig, 1e-30)) ** 2)
        dof = max(I.shape[0] - (2 if ima else 3), 1) * I.shape[1]
        return float(chi / dof)

    def _run_compare(self):
        if self._I_matrix is None or self._fp is None:
            self._lbl_cmp.setText('Load data and compute f\'/f\'\' first'); return
        if not self._energies_consistent():
            self._lbl_cmp.setText("f'/f'' and the loaded datasets have different numbers of "
                                  'energies — reselect the rows in the Data tab'); return
        if self._chk_diff.isChecked():
            self._lbl_cmp.setText('Comparison is only available in direct mode'); return
        chosen = [n for n, cb in self._chk_variant.items() if cb.isChecked()]
        if not chosen:
            self._lbl_cmp.setText('Tick at least one variant'); return
        from .core.decompose import minima_mask, smooth_cs_ratio, combine_by_mask
        method = self._combo_method.currentText()
        qmask = ((self._q >= self._spin_qmin.value()) & (self._q <= self._spin_qmax.value()))
        q, I, sig = self._q[qmask], self._I_matrix[:, qmask], self._sig[:, qmask]
        if len(q) < 3:
            self._lbl_cmp.setText('q range too narrow — no data points'); return
        n_elems = len(self._elements) if self._elements else 1
        frac, win = self._spin_min_frac.value(), self._spin_win.value()
        self._lbl_cmp.setText('Running…')
        run = lambda **f: self._direct_partials(q, I, sig, n_elems, method,
                                                f.get('nonneg', False), f.get('cs', False),
                                                f.get('ima', False), f.get('rho'))
        notes = {}
        try:
            raw = {}
            # base fits (computed on demand, shared between variants)
            need = set(chosen)
            if 'Relaxed IMA ρ(q)' in need:
                need.add('Unconstrained')
            if 'IMA outside minima' in need:
                need |= {'C-S inequality', 'C-S equality (IMA)'}
            if 'Unconstrained' in need:
                raw['Unconstrained'] = run()
            if 'C-S inequality' in need:
                raw['C-S inequality'] = run(nonneg=True, cs=True)
            if 'C-S equality (IMA)' in need:
                raw['C-S equality (IMA)'] = run(ima=True)
            if 'IMA outside minima' in need:
                base = raw['C-S inequality']
                m = minima_mask(q, [base['I_MM'], base['I_RR']], win, frac)
                comb = combine_by_mask(raw['C-S equality (IMA)']['multi'], base['multi'], ~m)
                d = dict(raw['C-S equality (IMA)'])
                names = comb['names']
                d.update(multi=comb,
                         I_MM=comb['partials'][names.index('I_MM')],
                         I_RM=comb['partials'][names.index('I_R1M')],
                         I_RR=comb['partials'][names.index('I_R1R1')],
                         s_MM=comb['errors'][names.index('I_MM')],
                         s_RM=comb['errors'][names.index('I_R1M')],
                         s_RR=comb['errors'][names.index('I_R1R1')])
                raw['IMA outside minima'] = d
                notes['IMA outside minima'] = f'{int(m.sum())}/{len(q)} q-points treated as minima'
            if 'Relaxed IMA ρ(q)' in need:
                u = raw['Unconstrained']
                rho = smooth_cs_ratio(q, u['I_MM'], u['I_RM'], u['I_RR'],
                                      u['s_MM'], u['s_RR'], win)
                raw['Relaxed IMA ρ(q)'] = run(ima=True, rho=rho)
                raw['Relaxed IMA ρ(q)']['rho'] = rho
                notes['Relaxed IMA ρ(q)'] = f'median ρ = {np.median(rho):.2f}'
        except Exception as e:
            self._lbl_cmp.setText(f'Error: {e}'); return
        self._variants = {}
        chi_txt = []
        for name in VARIANTS:
            if name not in chosen:
                continue
            d = raw[name]
            res = dict(q=q, diff_mode=False, variant=name, I_raw=I, sig_raw=sig, **d,
                       source=self._source_info(dict(mode='direct', variant=name, method=method,
                                                     n_elements=n_elems,
                                                     q_range=(float(q[0]), float(q[-1])))))
            res['cs_ratio'] = cauchy_schwarz_ratio(d['I_MM'], d['I_RM'], d['I_RR'])
            res['chi2_red'] = self._variant_chi2(d, q, I, sig, name != 'Unconstrained'
                                                 and name != 'C-S inequality')
            self._variants[name] = res
            c = 'n/a' if res['chi2_red'] is None else f"{res['chi2_red']:.3g}"
            chi_txt.append(f'{name}: {c}' + (f' ({notes[name]})' if name in notes else ''))
        self._lbl_cmp.setText('Reduced χ² — ' + '   |   '.join(chi_txt)
                              + ('' if n_elems == 1 else '   (χ² only for 1 element)'))
        self._update_compare_plots()
        self.variants_done.emit(dict(self._variants))

    def _update_compare_plots(self, _=None):
        logi = self._chk_cmp_logi.isChecked()
        logq = self._chk_cmp_logq.isChecked()
        dash = pg.QtCore.Qt.PenStyle.DashLine
        for key, pw in self._cmp_plots.items():
            pw.clear()
            if key == 'CS':
                pw.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen(
                    '#ef5350', width=1.2, style=dash)))
            pw.setLogMode(x=logq, y=(logi and key != 'CS'))
            if pw.plotItem.legend is not None:
                pw.plotItem.legend.clear()
        for name, res in self._variants.items():
            if not self._chk_variant[name].isChecked():
                continue
            col = _VARIANT_COLORS[name]
            wd = _VARIANT_WIDTH[name]
            q = res['q']
            for key in ('I_MM', 'I_RM', 'I_RR'):
                y = res[key]
                pw = self._cmp_plots[key]
                if logi:
                    pos, neg = y > 0, y < 0
                    pw.plot(q, np.where(pos, y, np.nan), pen=pg.mkPen(col, width=wd),
                            name=name, connect='finite')
                    if neg.any():
                        pw.plot(q, np.where(neg, -y, np.nan),
                                pen=pg.mkPen(col, width=1.5, style=dash), connect='finite')
                else:
                    pw.plot(q, y, pen=pg.mkPen(col, width=wd), name=name)
            cs = np.minimum(np.nan_to_num(res['cs_ratio'], posinf=2.0), 2.0)
            self._cmp_plots['CS'].plot(q, cs, pen=pg.mkPen(col, width=wd), name=name)

    def _source_info(self, options: dict) -> dict:
        import time
        return dict(signature=self._data_signature(), files=list(self._sources),
                    energies=[float(e) for e in self._energies], options=options,
                    run_at=time.strftime('%Y-%m-%d %H:%M:%S'))

    def get_result(self) -> dict | None:
        return self._result

    def open_compare(self):
        """Open (or raise) the window comparing partials of several systems."""
        from .compare_systems import CompareSystemsDialog
        if getattr(self, '_compare', None) is None:
            self._compare = CompareSystemsDialog(get_current=self.get_result, parent=self)
        self._compare.show()
        self._compare.raise_()
        self._compare.activateWindow()
        return self._compare
