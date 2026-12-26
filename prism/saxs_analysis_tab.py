"""Guinier / Porod / Kratky analysis of every selected data set."""

import csv
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QDoubleSpinBox, QSpinBox,
                             QCheckBox, QComboBox, QTabWidget, QTableWidget, QTableWidgetItem,
                             QSplitter, QPushButton, QFileDialog, QAbstractItemView, QHeaderView)

from .flowlayout import FlowLayout
from .core.saxs_analysis import (auto_guinier, guinier_fit, porod_fit, invariant, kratky,
                                 kratky_peak, _clean)

COLS = ['', 'E (keV)', 'Rg (Å)', '±', 'I(0)', '±', 'q range (Å⁻¹)', 'q·Rg max', 'N',
        'Porod P', '±', 'Porod K', 'Q (inv.)', 'Vp (Å³)', 'S/V (Å⁻¹)', 'Kratky peak q']


def _dsb(lo, hi, v, dec=4, step=None, w=None):
    s = QDoubleSpinBox(); s.setDecimals(dec); s.setRange(lo, hi); s.setValue(v)
    if step: s.setSingleStep(step)
    if w: s.setFixedWidth(w)
    return s


class SaxsAnalysisTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._ds, self._cols = [], []
        self._res = []
        self._dirty = False
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4); lay.setSpacing(3)
        row = FlowLayout()
        self._chk_auto = QCheckBox('Guinier: automatic range')
        self._chk_auto.setChecked(True)
        self._chk_auto.setToolTip('Per dataset, iterate the upper q limit so that q_max·Rg ≤ the limit.')
        self._qrg = _dsb(0.5, 3.0, 1.3, 2, 0.1, 62)
        self._qrg.setToolTip('Guinier validity limit on q_max·Rg (1.3 for globular particles, ~0.8 for elongated).')
        self._g_lo = _dsb(0, 10, 0.0, 4, 0.001, 80)
        self._g_hi = _dsb(0, 10, 0.05, 4, 0.001, 80)
        self._g_lo.setToolTip('Guinier q_min (also the lower limit in automatic mode).')
        self._g_hi.setToolTip('Guinier q_max (manual mode only).')
        self._p_lo = _dsb(0, 10, 0.3, 4, 0.01, 80)
        self._p_hi = _dsb(0, 10, 1.0, 4, 0.01, 80)
        self._chk_kdim = QCheckBox('Kratky: dimensionless (qRg)² I/I(0) vs qRg')
        self._chk_kdim.setToolTip('Needs a Guinier fit; a compact globular particle peaks at (√3, 1.1).')
        self._btn_defaults = QPushButton('Ranges from data')
        self._btn_defaults.setToolTip('Set the Guinier / Porod ranges from the q range of the data.')
        self._btn_csv = QPushButton('Export table…')
        for w in (self._chk_auto, QLabel('q_max·Rg ≤'), self._qrg, QLabel('Guinier q:'), self._g_lo,
                  QLabel('–'), self._g_hi, QLabel('   Porod q:'), self._p_lo, QLabel('–'), self._p_hi,
                  self._chk_kdim, self._btn_defaults, self._btn_csv):
            row.addWidget(w)
        lay.addLayout(row)
        self._lbl = QLabel('Select data sets in the Data tab.')
        self._lbl.setStyleSheet('font-size: 11px; color: #888888;')
        lay.addWidget(self._lbl)

        tabs = QTabWidget()
        lay.addWidget(tabs, 1)
        self._tabs = tabs

        # Guinier: ln I vs q²  + normalised residuals
        gw = QWidget(); gl = QVBoxLayout(gw); gl.setContentsMargins(0, 0, 0, 0)
        gs = QSplitter(Qt.Orientation.Vertical)
        self._pw_g = pg.PlotWidget(title='Guinier:  ln I vs q²  (fit range drawn in white)')
        self._pw_g.setLabel('bottom', 'q² (Å⁻²)'); self._pw_g.setLabel('left', 'ln I')
        self._pw_gr = pg.PlotWidget(title='fit residuals / σ')
        self._pw_gr.setLabel('bottom', 'q² (Å⁻²)')
        self._pw_gr.setXLink(self._pw_g)
        gs.addWidget(self._pw_g); gs.addWidget(self._pw_gr); gs.setSizes([520, 160])
        gl.addWidget(gs)
        tabs.addTab(gw, 'Guinier')

        # Porod: I q⁴ vs q  (plateau = Porod constant), optional log-log
        pw = QWidget(); pl = QVBoxLayout(pw); pl.setContentsMargins(0, 0, 0, 0)
        prow = FlowLayout()
        self._chk_plog = QCheckBox('log–log I vs q (slope = −P)')
        prow.addWidget(self._chk_plog)
        pl.addLayout(prow)
        self._pw_p = pg.PlotWidget(title='Porod:  I·q⁴ vs q  (plateau = Porod constant)')
        pl.addWidget(self._pw_p, 1)
        tabs.addTab(pw, 'Porod')

        # Kratky
        kw = QWidget(); kl = QVBoxLayout(kw); kl.setContentsMargins(0, 0, 0, 0)
        self._pw_k = pg.PlotWidget(title='Kratky:  q²·I vs q')
        kl.addWidget(self._pw_k)
        tabs.addTab(kw, 'Kratky')

        # Summary: table + trends with energy
        sw = QSplitter(Qt.Orientation.Vertical)
        self._table = QTableWidget(0, len(COLS))
        self._table.setHorizontalHeaderLabels(COLS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        sw.addWidget(self._table)
        tr = QSplitter(Qt.Orientation.Horizontal)
        self._pw_rg = pg.PlotWidget(title='Rg vs energy'); self._pw_rg.setLabel('bottom', 'E (keV)')
        self._pw_i0 = pg.PlotWidget(title='I(0) vs energy'); self._pw_i0.setLabel('bottom', 'E (keV)')
        self._pw_pp = pg.PlotWidget(title='Porod exponent vs energy'); self._pw_pp.setLabel('bottom', 'E (keV)')
        for w in (self._pw_rg, self._pw_i0, self._pw_pp):
            tr.addWidget(w)
        sw.addWidget(tr); sw.setSizes([300, 260])
        tabs.addTab(sw, 'Summary table')

        for w in (self._pw_g, self._pw_gr, self._pw_p, self._pw_k, self._pw_rg, self._pw_i0, self._pw_pp):
            w.getAxis('bottom').enableAutoSIPrefix(False)
        for w in (self._chk_auto, self._chk_kdim, self._chk_plog):
            w.toggled.connect(self._refresh)
        for w in (self._qrg, self._g_lo, self._g_hi, self._p_lo, self._p_hi):
            w.editingFinished.connect(self._refresh)
        self._btn_defaults.clicked.connect(lambda: (self._ranges_from_data(), self._refresh()))
        self._btn_csv.clicked.connect(self._export)
        self._chk_auto.toggled.connect(lambda v: self._g_hi.setEnabled(not v))
        self._g_hi.setEnabled(False)

    # ------------------------------------------------------------------ data
    def set_datasets(self, datasets: list, colors: list):
        first = not self._ds
        self._ds = [d for d in datasets if d.get('q') is not None and len(d['q']) > 3]
        self._cols = [c for d, c in zip(datasets, colors)
                      if d.get('q') is not None and len(d['q']) > 3]
        if first and self._ds:
            self._ranges_from_data()
        self._dirty = True
        if self.isVisible():
            self._refresh()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._dirty:
            self._refresh()

    def _ranges_from_data(self):
        if not self._ds:
            return
        lo = max(min(float(np.min(d['q'])) for d in self._ds), 1e-4)
        hi = max(float(np.max(d['q'])) for d in self._ds)
        self._g_lo.setValue(lo)
        self._g_hi.setValue(min(hi, lo * 8))
        a = np.log10(lo); b = np.log10(hi)
        self._p_lo.setValue(10 ** (a + 0.7 * (b - a))); self._p_hi.setValue(hi)

    # ------------------------------------------------------------------ analysis
    def _analyse(self, d):
        q, I, s = d['q'], d['I'], d.get('sigma')
        if self._chk_auto.isChecked():
            g = auto_guinier(q, I, s, self._g_lo.value(), self._qrg.value())
        else:
            g = guinier_fit(q, I, s, self._g_lo.value(), self._g_hi.value())
        p = porod_fit(q, I, s, self._p_lo.value(), self._p_hi.value())
        inv = invariant(q, I, s, g, p)
        kx, ky = kratky(q, I, s, g, dimensionless=False)
        kq, kh = kratky_peak(kx, ky)
        return dict(g=g, p=p, inv=inv, kpeak=kq)

    def _refresh(self, *_):
        self._dirty = False
        self._res = [self._analyse(d) for d in self._ds]
        self._plot_guinier(); self._plot_porod(); self._plot_kratky(); self._fill_table()
        nok = sum(r['g']['ok'] for r in self._res)
        self._lbl.setText(f'{len(self._ds)} data sets; valid Guinier fits: {nok}.' if self._ds else
                          'Select data sets in the Data tab.')

    @staticmethod
    def _pen(c, w=1.3):
        return pg.mkPen(*c, width=w)

    def _plot_guinier(self):
        self._pw_g.clear(); self._pw_gr.clear()
        xmax = 0.0
        for d, c, r in zip(self._ds, self._cols, self._res):
            g = r['g']
            q, I, _ = _clean(d['q'], d['I'], d.get('sigma'))
            lim = (g['qmax'] if np.isfinite(g['qmax']) else q.max()) * 1.6
            if g['ok']:
                lim = max(lim, 1.6 * g['qmax'])
            m = q <= lim
            xmax = max(xmax, lim ** 2)
            self._pw_g.plot(q[m] ** 2, np.log(I[m]), pen=None, symbol='o', symbolSize=3,
                            symbolBrush=pg.mkBrush(*c), symbolPen=None)
            if g['ok']:
                x = np.linspace(q[q >= g['qmin']].min() ** 2, (g['q'].max()) ** 2, 20)
                self._pw_g.plot(x, np.log(g['I0']) - g['Rg'] ** 2 * x / 3,
                                pen=pg.mkPen('#ffffff', width=1.6))
                self._pw_gr.plot(g['q'] ** 2, g['res'], pen=None, symbol='o', symbolSize=4,
                                 symbolBrush=pg.mkBrush(*c), symbolPen=None)
        self._pw_gr.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('#888888')))
        if xmax > 0:
            self._pw_g.setXRange(0, xmax, padding=0.02)
        self._pw_g.enableAutoRange(axis='y')

    def _plot_porod(self):
        pw = self._pw_p; pw.clear()
        loglog = self._chk_plog.isChecked()
        pw.setLogMode(x=loglog, y=loglog)
        pw.setTitle('Porod:  I vs q  (log–log; fit range = thick, slope −P)' if loglog else
                    'Porod:  I·q⁴ vs q  (plateau = Porod constant K)')
        pw.setLabel('bottom', 'q (Å⁻¹)'); pw.setLabel('left', 'I (cm⁻¹)' if loglog else 'I·q⁴')
        for d, c, r in zip(self._ds, self._cols, self._res):
            q, I, _ = _clean(d['q'], d['I'], d.get('sigma'))
            y = I if loglog else I * q ** 4
            pw.plot(q, y, pen=self._pen(c, 1.0))
            p = r['p']
            if p['ok']:
                m = (q >= p['qmin']) & (q <= p['qmax'])
                pw.plot(q[m], y[m], pen=self._pen(c, 3.5))
                if not loglog:
                    pw.plot(q[m], np.full(m.sum(), p['K']), pen=pg.mkPen('#ffffff', width=1.2,
                            style=Qt.PenStyle.DashLine))

    def _plot_kratky(self):
        pw = self._pw_k; pw.clear()
        dim = self._chk_kdim.isChecked()
        pw.setTitle('Kratky:  (qRg)²·I/I(0) vs qRg   (globular particle peaks at (1.73, 1.10))' if dim
                    else 'Kratky:  q²·I vs q')
        pw.setLabel('bottom', 'q·Rg' if dim else 'q (Å⁻¹)')
        pw.setLabel('left', '(qRg)² I/I(0)' if dim else 'q²·I')
        for d, c, r in zip(self._ds, self._cols, self._res):
            x, y = kratky(d['q'], d['I'], d.get('sigma'), r['g'], dimensionless=dim)
            if len(x):
                pw.plot(x, y, pen=self._pen(c))
        if dim:
            pw.addItem(pg.InfiniteLine(pos=np.sqrt(3), angle=90,
                                       pen=pg.mkPen('#888888', style=Qt.PenStyle.DashLine)))
            pw.addItem(pg.InfiniteLine(pos=1.104, angle=0,
                                       pen=pg.mkPen('#888888', style=Qt.PenStyle.DashLine)))
            pw.setXRange(0, 8, padding=0)

    def _fill_table(self):
        t = self._table; t.setRowCount(len(self._ds))
        E, rg, drg, i0, di0, pp, dpp, cc = [], [], [], [], [], [], [], []

        def f(v, fmt='.4g'):
            return '—' if v is None or not np.isfinite(v) else format(v, fmt)
        for k, (d, c, r) in enumerate(zip(self._ds, self._cols, self._res)):
            g, p, inv = r['g'], r['p'], r['inv']
            e = d.get('energy')
            vals = ['', f(e, '.4f') if e is not None else '—', f(g['Rg'], '.2f'), f(g['dRg'], '.2f'),
                    f(g['I0']), f(g['dI0']),
                    f'{g["qmin"]:.4g}–{g["qmax"]:.4g}' if g['ok'] else g.get('why', '—'),
                    f(g['qmaxRg'], '.2f'), str(g['n']), f(p['P'], '.3f'), f(p['dP'], '.3f'),
                    f(p['K']), f(inv['Q']), f(inv['Vp']), f(inv['SV']), f(r['kpeak'])]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v); t.setItem(k, j, it)
            t.item(k, 0).setBackground(QColor(*c))
            if g['ok'] and g['qmaxRg'] > 1.5:
                t.item(k, 7).setForeground(QColor('#e65100'))
                t.item(k, 7).setToolTip('q_max·Rg > 1.5: Guinier approximation questionable')
            if e is not None and g['ok']:
                E.append(e); rg.append(g['Rg']); drg.append(g['dRg']); i0.append(g['I0'])
                di0.append(g['dI0']); cc.append(c)
                pp.append(p['P'] if p['ok'] else np.nan); dpp.append(p['dP'] if p['ok'] else np.nan)
        for pw, y, dy in ((self._pw_rg, rg, drg), (self._pw_i0, i0, di0), (self._pw_pp, pp, dpp)):
            pw.clear()
            if not E:
                continue
            x = np.array(E); yy = np.array(y, float); ee = np.nan_to_num(np.array(dy, float))
            ok = np.isfinite(yy)
            if ok.any():
                pw.addItem(pg.ErrorBarItem(x=x[ok], y=yy[ok], height=2 * ee[ok], beam=0.002,
                                           pen=pg.mkPen('#aaaaaa')))
                pw.addItem(pg.ScatterPlotItem(x=x[ok], y=yy[ok], size=8, pen=None,
                                              brush=[pg.mkBrush(*c) for c, o in zip(cc, ok) if o]))
        self._pw_rg.setLabel('left', 'Rg (Å)'); self._pw_i0.setLabel('left', 'I(0)')
        self._pw_pp.setLabel('left', 'P')

    def _export(self):
        if not self._res:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export analysis table', 'saxs_analysis.csv',
                                              'CSV (*.csv)')
        if not path:
            return
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['file'] + COLS[1:])
            for k, d in enumerate(self._ds):
                w.writerow([d.get('path', '')] + [self._table.item(k, j).text()
                                                  for j in range(1, len(COLS))])
