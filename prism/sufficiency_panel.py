"""'Data sufficiency' tab: can this energy-dependent data set determine the resonant terms?"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                             QDoubleSpinBox, QTextEdit, QSplitter)

from .core.sufficiency import data_sufficiency, offset_sensitivity
from .flowlayout import FlowLayout

_COL = {'I_MM': '#42a5f5', 'I_RM': '#66bb6a', 'I_RR': '#ef5350'}
_VERDICT = {2: 'determined', 1: 'marginal', 0: 'not determined'}


class SufficiencyPanel(QWidget):
    def __init__(self, context_provider, parent=None):
        """context_provider() -> dict(q, I, sigma, fp, fpp, diff, ref_idx, method, Z, dE_eV,
        energies) restricted to the chosen q range, or None / a str with the reason."""
        super().__init__(parent)
        self._ctx_fn = context_provider
        self.result = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4); lay.setSpacing(3)
        row = FlowLayout()
        self._btn = QPushButton('Evaluate data sufficiency')
        self._btn.setToolTip(
            'Statistics of the loaded energy scan for the resonant terms: σ and SNR of every\n'
            'partial, F-test significance, χ² of the model, conditioning of the f′/f″ design\n'
            'and the sensitivity of I_RR to the edge offset.  Uses the q range, method (WLS/OLS)\n'
            'and difference/direct mode chosen in the top row; element 1 only.\n'
            'Unconstrained least squares (constraints would break the error model).')
        self._btn.clicked.connect(self.evaluate)
        self._snr = QDoubleSpinBox(); self._snr.setRange(1, 20); self._snr.setValue(3.0)
        self._snr.setDecimals(1); self._snr.setToolTip('I_RR counts as determined when |I_RR|/σ exceeds this …')
        self._p = QDoubleSpinBox(); self._p.setDecimals(4); self._p.setRange(1e-6, 0.5)
        self._p.setValue(0.01); self._p.setToolTip('… and the F-test p-value of dropping I_RR is below this.')
        self._dE = QDoubleSpinBox(); self._dE.setRange(0.1, 50); self._dE.setValue(2.0)
        self._dE.setSuffix(' eV'); self._dE.setToolTip('Edge-offset shift used for the systematic-error check.')
        for w in (self._btn, QLabel('SNR ≥'), self._snr, QLabel('p <'), self._p,
                  QLabel('offset check ±'), self._dE):
            row.addWidget(w)
        lay.addLayout(row)

        split = QSplitter(Qt.Orientation.Horizontal)
        self._txt = QTextEdit(); self._txt.setReadOnly(True)
        self._txt.setMinimumWidth(120)
        self._txt.setPlainText('Press "Evaluate data sufficiency".')
        split.addWidget(self._txt)
        plots = QSplitter(Qt.Orientation.Vertical)
        self._pw_snr = pg.PlotWidget(title='|partial| / σ  (signal-to-noise)')
        self._pw_p = pg.PlotWidget(title='F-test p-value: is the term needed?')
        self._pw_chi = pg.PlotWidget(title='χ²_red per q  (model adequacy)  ·  I_RR shift per offset error / σ')
        for pw in (self._pw_snr, self._pw_p, self._pw_chi):
            pw.setLogMode(x=True, y=True); pw.setMinimumHeight(90)
            pw.getAxis('bottom').enableAutoSIPrefix(False)
            pw.addLegend(offset=(5, 5)); plots.addWidget(pw)
        self._pw_chi.setLabel('bottom', 'q (Å⁻¹)')
        split.addWidget(plots)
        split.setSizes([330, 760])
        lay.addWidget(split, 1)

    # ------------------------------------------------------------------ run
    def evaluate(self):
        ctx = self._ctx_fn()
        if not isinstance(ctx, dict):
            self._txt.setPlainText(ctx or 'Load ≥ 3 curves and calculate f′/f″ first.')
            return
        r = data_sufficiency(ctx['q'], ctx['I'], ctx['sigma'], ctx['fp'], ctx['fpp'],
                             diff=ctx['diff'], ref_idx=ctx['ref_idx'], method=ctx['method'],
                             snr_target=self._snr.value(), p_level=self._p.value())
        sens = None
        if ctx.get('Z', 0) > 0 and ctx.get('energies') is not None:
            from .anomalous_tab import _fp_fpp
            E = np.asarray(ctx['energies'], float)
            sens = offset_sensitivity(
                ctx['q'], ctx['I'], ctx['sigma'],
                lambda dE: _fp_fpp(ctx['Z'], E - dE / 1000.0), ctx.get('dE_eV', 0.0),
                self._dE.value(), diff=ctx['diff'], ref_idx=ctx['ref_idx'])
        r['sens'] = sens
        r['signature'] = ctx.get('signature')
        self.result = r
        self._plot(r)
        self._txt.setPlainText(self._summary(r, ctx))

    # ------------------------------------------------------------------ text
    def _summary(self, r, ctx):
        v = r['verdict']; n = len(v)
        frac = [(v == k).mean() * 100 for k in (2, 1, 0)]
        dof = r['dof']
        lines = ['DATA SUFFICIENCY — element 1' + (' (difference mode)' if r['diff'] else ''),
                 f"{r['n_energies']} energies, {n} q points, {r['names'][-1]} = resonant term",
                 '',
                 f"Verdict for I_RR (SNR ≥ {r['snr_target']:g} and p < {r['p_level']:g}):",
                 f"  determined      {frac[0]:5.1f} % of q points",
                 f"  marginal (1–{r['snr_target']:g}σ) {frac[1]:5.1f} %",
                 f"  not determined  {frac[2]:5.1f} %"]
        det = r['q'][v == 2]
        if len(det):
            lines.append(f"  determined q range: {det.min():.4g} – {det.max():.4g} Å⁻¹")
        lines += ['', 'Design (f′, f″ of the energies):',
                  f"  condition number {r['cond']:.3g}  (column-normalised)",
                  f"  effective rank {r['rank']} of {len(r['names'])}; degrees of freedom {dof}",
                  f"  f′ span {r['fp_span']:.2f} e;  f′²+f″² span {r['f2_span']:.2f} e²",
                  f"  I_RR variance inflation (median) {np.nanmedian(r['vif_RR']):.3g}×"]
        if r['cond'] > 1e3 or r['rank'] < len(r['names']):
            lines.append('  ⚠ the energies do not separate the terms (near-singular design):'
                         ' measure closer to the edge.')
        if dof < 1:
            lines.append('  ⚠ no degrees of freedom — χ² and F-tests are undefined; add energies.')
        else:
            lines += ['', 'Model adequacy:',
                      f"  mean χ²_red {r['chi2_red_global']:.3g};  global χ² p-value {r['chi2_global_p']:.3g}"]
            if r['chi2_red_global'] > 1.5:
                lines.append('  ⚠ χ²_red > 1.5: errors are underestimated or the three-term model fails '
                             '(drift, wrong f′, damage, offset). σ above were scaled by √χ²_red per q.')
            elif r['chi2_red_global'] < 0.5:
                lines.append('  ℹ χ²_red < 0.5: the given σ are probably overestimated.')
            lines += ['', 'Significance:',
                      f"  I_RR needed (p<{r['p_level']:g}): {(r['p_RR'] < r['p_level']).mean() * 100:.0f} % of q",
                      f"  any resonant term needed: {(r['p_resonant'] < r['p_level']).mean() * 100:.0f} % of q"]
        for nme in r['names']:
            s = r['snr'][nme]
            lines.append(f"  median SNR {nme}: {np.nanmedian(s):.3g}")
        if r.get('sens') is not None:
            s = r['sens']
            lines += ['', f"Systematics: offset error ±{self._dE.value():g} eV moves I_RR by "
                      f"{np.nanmedian(s):.2g}σ (median), {np.nanmax(s):.2g}σ (max).",
                      '  > 1σ means the edge-offset uncertainty, not noise, limits I_RR.']
        lines += ['', 'Note: covers random noise only (not systematic errors in f′/f″,',
                  'monitor drift or sample change).']
        return '\n'.join(lines)

    # ------------------------------------------------------------------ plots
    def _plot(self, r):
        q = r['q']; good = q > 0
        for pw in (self._pw_snr, self._pw_p, self._pw_chi):
            pw.clear()
            try: pw.getPlotItem().legend.clear()
            except Exception: pass
        qg = q[good]; lq = np.log10(qg)       # lq: region/line positions (log-axis units)

        def pos(y):
            y = np.asarray(y, float)[good]
            return np.where(np.isfinite(y) & (y > 0), y, np.nan)
        for n in r['names']:
            self._pw_snr.plot(qg, pos(r['snr'][n]),
                              pen=pg.mkPen(_COL[n], width=2), name=n)
        for y, nm, c in ((r['p_RR'], 'drop I_RR', _COL['I_RR']),
                         (r['p_resonant'], 'drop I_RM and I_RR', '#ffb300')):
            self._pw_p.plot(qg, np.maximum(pos(y), 1e-300),
                            pen=pg.mkPen(c, width=2), name=nm)
        self._pw_chi.plot(qg, pos(r['chi2_red']), pen=pg.mkPen('#ab47bc', width=2),
                          name='χ²_red')
        if r.get('sens') is not None:
            self._pw_chi.plot(qg, np.maximum(pos(r['sens']), 1e-12),
                              pen=pg.mkPen('#26c6da', width=2, style=Qt.PenStyle.DashLine),
                              name='offset shift / σ_RR')
        dash = Qt.PenStyle.DashLine
        self._pw_snr.addItem(pg.InfiniteLine(pos=np.log10(r['snr_target']), angle=0,
                                             pen=pg.mkPen('#ffffff', style=dash)))
        self._pw_p.addItem(pg.InfiniteLine(pos=np.log10(r['p_level']), angle=0,
                                           pen=pg.mkPen('#ffffff', style=dash)))
        self._pw_chi.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('#ffffff', style=dash)))
        # shade q ranges where I_RR is determined
        v = (r['verdict'] == 2)[good]
        i = 0
        while i < len(v):
            if v[i]:
                j = i
                while j + 1 < len(v) and v[j + 1]:
                    j += 1
                reg = pg.LinearRegionItem((lq[i], lq[j]), movable=False,
                                          brush=pg.mkBrush(102, 187, 106, 40))
                reg.setZValue(-10)
                for l in reg.lines: l.setPen(pg.mkPen(None))
                self._pw_snr.addItem(reg)
                i = j + 1
            else:
                i += 1
        for pw in (self._pw_snr, self._pw_p, self._pw_chi):
            pw.enableAutoRange()

    # ------------------------------------------------------------------ slider hook
    def text_at(self, q_val):
        r = self.result
        if r is None:
            return ''
        j = int(np.argmin(np.abs(r['q'] - q_val)))
        if abs(np.log10(max(r['q'][j], 1e-12)) - np.log10(max(q_val, 1e-12))) > 0.2:
            return ''
        return (f"I_RR @q: SNR {r['snr']['I_RR'][j]:.2g}, p {r['p_RR'][j]:.1g} → "
                f"{_VERDICT[int(r['verdict'][j])]}")
