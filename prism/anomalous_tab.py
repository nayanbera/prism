"""Anomalous scattering factors tab — f'/f'' plots (element selection lives in Data tab)."""

import functools
import numpy as np
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
import pyqtgraph as pg

try:
    import xraydb
    _HAS_XRAYDB = True
except ImportError:
    _HAS_XRAYDB = False

from .core.crosshair import add_crosshair

_SHELLS = ['K', 'L1', 'L2', 'L3', 'M1', 'M2', 'M3', 'M4', 'M5']

_COMMON = {
    'Au (79) — L edges': 79, 'Pt (78) — L edges': 78,
    'Se (34) — K edge':  34, 'Br (35) — K edge':  35,
    'Sr (38) — K edge':  38, 'Ge (32) — K edge':  32,
    'Fe (26) — K edge':  26, 'Zn (30) — K edge':  30,
    'Cu (29) — K edge':  29, 'Ni (28) — K edge':  28,
}


def _fp_fpp(Z: int, energies_keV: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not _HAS_XRAYDB:
        raise RuntimeError('xraydb not installed — run: pip install xraydb')
    e_eV = np.asarray(energies_keV, dtype=float) * 1000.0
    pairs = [_f1_f2_one(int(Z), float(e)) for e in e_eV]
    fp  = np.array([a for a, _ in pairs], dtype=float)
    fpp = np.array([b for _, b in pairs], dtype=float)
    return fp, fpp


@functools.lru_cache(maxsize=None)
def _f1_f2_one(Z: int, e_eV: float) -> tuple[float, float]:
    """Each xraydb call decompresses its table (~1 ms); the same energies are asked
    for again at every selection change, so remember them."""
    return float(xraydb.f1_chantler(Z, e_eV)), float(abs(xraydb.f2_chantler(Z, e_eV)))


def _edge_energy_keV(Z: int, shell: str) -> float:
    if not _HAS_XRAYDB:
        return 0.0
    try:
        return float(xraydb.xray_edge(Z, shell).energy) / 1000.0
    except Exception:
        return 0.0


# Per-element color scheme: (dense_curve_color, scatter_color)
_ELEM_COLORS = [
    ('#42A5F5', '#42A5F5'),   # Element 1: bright blue
    ('#FFA726', '#FFA726'),   # Element 2: orange
    ('#66BB6A', '#66BB6A'),   # Element 3: green
]


class AnomalousTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Per-element curve/scatter items — rebuilt in display()
        self._elem_curves_fp:  list = []
        self._elem_pts_fp:     list = []
        self._elem_curves_fpp: list = []
        self._elem_pts_fpp:    list = []
        self._edge_vlines_fp:  list = []
        self._edge_vlines_fpp: list = []
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        plots = QHBoxLayout()

        self._pw_fp = pg.PlotWidget(title="f'(E)  (e)")
        self._pw_fp.setLabel('bottom', 'E (keV)')
        self._pw_fp.setLabel('left', "f' (e)")
        self._pw_fp.addLegend(offset=(10, 10))
        plots.addWidget(self._pw_fp)

        self._pw_fpp = pg.PlotWidget(title="f''(E)  (e)")
        self._pw_fpp.setLabel('bottom', 'E (keV)')
        self._pw_fpp.setLabel('left', "f'' (e)")
        self._pw_fpp.addLegend(offset=(10, 10))
        plots.addWidget(self._pw_fpp)

        lay.addLayout(plots)

        self._coord_lbl = QLabel()
        self._coord_lbl.setStyleSheet('font-family: monospace; color: #555555;')
        lay.addWidget(self._coord_lbl)

        self._ch = [add_crosshair(self._pw_fp,  x_fmt='.4f', y_fmt='.3f',
                                  label=self._coord_lbl),
                    add_crosshair(self._pw_fpp, x_fmt='.4f', y_fmt='.3f',
                                  label=self._coord_lbl)]

    def _clear_elem_items(self):
        for c in self._elem_curves_fp:
            self._pw_fp.removeItem(c)
        for p in self._elem_pts_fp:
            self._pw_fp.removeItem(p)
        for c in self._elem_curves_fpp:
            self._pw_fpp.removeItem(c)
        for p in self._elem_pts_fpp:
            self._pw_fpp.removeItem(p)
        for v in self._edge_vlines_fp:
            self._pw_fp.removeItem(v)
        for v in self._edge_vlines_fpp:
            self._pw_fpp.removeItem(v)
        self._elem_curves_fp.clear()
        self._elem_pts_fp.clear()
        self._elem_curves_fpp.clear()
        self._elem_pts_fpp.clear()
        self._edge_vlines_fp.clear()
        self._edge_vlines_fpp.clear()

    # ── Public API ────────────────────────────────────────────────────────────
    def set_point_colors(self, colors):
        """Colour the measured-energy points like the datasets (one rgb per energy)."""
        if not colors:
            return
        for lst in (self._elem_pts_fp, self._elem_pts_fpp):
            for sp in lst:
                n = len(sp.data['x'])
                if n == len(colors):
                    sp.setBrush([pg.mkBrush(*c) for c in colors])
                    sp.setPen([pg.mkPen('#000000', width=0.8)] * n)

    def display(self, energies: np.ndarray, elements, colors=None):
        """Update plots with pre-computed f'/f'' values.

        elements: list of {'Z': int, 'fp': array, 'fpp': array, 'label': str}
        For backward compat, a single-element call can pass a list with one dict.
        """
        # Legacy call signature: display(energies, Z, fp, fpp)
        if isinstance(elements, int):
            Z   = elements
            fp  = energies  # positional arg shuffle — handled below via *args
            # This branch is never reached from new callers; old callers use new
            # signature via main_window so this is a safety net only.
            return
        if len(energies) == 0 or not elements:
            return

        self._clear_elem_items()

        # Clear legends by removing and re-adding them
        try:
            self._pw_fp.getPlotItem().legend.clear()
        except Exception:
            pass
        try:
            self._pw_fpp.getPlotItem().legend.clear()
        except Exception:
            pass

        # Adaptive dense grid: coarse over full range + fine grid near each element's edge
        e_coarse = np.linspace(float(energies.min()) - 0.2,
                               float(energies.max()) + 0.2, 400)
        e_fine_parts = [e_coarse]
        for elem in elements:
            Z_e = elem.get('Z', 0)
            if Z_e > 0:
                shell = 'L3' if Z_e > 50 else 'K'
                e_edge = _edge_energy_keV(Z_e, shell)
                if e_edge:
                    e_fine_parts.append(np.linspace(e_edge - 0.15, e_edge + 0.15, 400))
        e_dense = np.unique(np.concatenate(e_fine_parts))

        for i, elem in enumerate(elements):
            Z   = elem.get('Z', 0)
            fp  = elem['fp']
            fpp = elem['fpp']
            lbl = elem.get('label', f'Elem {i+1}')
            if not lbl:
                lbl = f'Elem {i+1}'

            dense_col, pts_col = _ELEM_COLORS[min(i, len(_ELEM_COLORS)-1)]

            # Dense curve
            try:
                fp_d, fpp_d = _fp_fpp(Z, e_dense - elem.get('dE_eV', 0.0) / 1000.0)
                c_fp  = self._pw_fp.plot(e_dense,  fp_d,
                                         pen=pg.mkPen(dense_col, width=1.5),
                                         name=lbl)
                c_fpp = self._pw_fpp.plot(e_dense, fpp_d,
                                          pen=pg.mkPen(dense_col, width=1.5),
                                          name=lbl)
            except Exception:
                c_fp  = self._pw_fp.plot(energies, fp,
                                         pen=pg.mkPen(dense_col, width=1.5),
                                         name=lbl)
                c_fpp = self._pw_fpp.plot(energies, fpp,
                                          pen=pg.mkPen(dense_col, width=1.5),
                                          name=lbl)
            self._elem_curves_fp.append(c_fp)
            self._elem_curves_fpp.append(c_fpp)

            # Scatter points at measured energies
            p_fp  = pg.ScatterPlotItem(pen=None,
                                       brush=pg.mkBrush(pts_col), size=8)
            p_fpp = pg.ScatterPlotItem(pen=None,
                                       brush=pg.mkBrush(pts_col), size=8)
            p_fp.setData(x=energies, y=fp)
            p_fpp.setData(x=energies, y=fpp)
            self._pw_fp.addItem(p_fp)
            self._pw_fpp.addItem(p_fpp)
            self._elem_pts_fp.append(p_fp)
            self._elem_pts_fpp.append(p_fpp)

            # Per-element edge vline in the element's color
            if Z > 0:
                shell = 'L3' if Z > 50 else 'K'
                e_edge = _edge_energy_keV(Z, shell)
                if e_edge:
                    vl_fp = pg.InfiniteLine(
                        angle=90,
                        pen=pg.mkPen(dense_col, width=1.2,
                                     style=pg.QtCore.Qt.PenStyle.DashLine))
                    vl_fpp = pg.InfiniteLine(
                        angle=90,
                        pen=pg.mkPen(dense_col, width=1.2,
                                     style=pg.QtCore.Qt.PenStyle.DashLine))
                    vl_fp.setValue(e_edge)
                    vl_fpp.setValue(e_edge)
                    self._pw_fp.addItem(vl_fp)
                    self._pw_fpp.addItem(vl_fpp)
                    self._edge_vlines_fp.append(vl_fp)
                    self._edge_vlines_fpp.append(vl_fpp)

        self.set_point_colors(colors)
        self._pw_fp.enableAutoRange()
        self._pw_fpp.enableAutoRange()
