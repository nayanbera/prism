"""Main window — wires all tabs together."""

from PyQt6.QtWidgets import QMainWindow, QTabWidget, QStatusBar
import numpy as np

from .data_tab import DataTab
from .anomalous_tab import AnomalousTab
from .decomposition_tab import DecompositionTab
from .ift_tab import IFTTab
from .export_tab import ExportTab
from .sim_data_tab import SimDataTab
from .fprime_tab import FPrimeTab
from .console_tab import ConsoleTab
from .xrf_tab import XRFTab
from .resonance_tab import ResonanceTab
from .saxs_analysis_tab import SaxsAnalysisTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ASAXS Decomposer')
        # open at a size that fits the screen (never wider/taller than the available area)
        from PyQt6.QtGui import QGuiApplication
        scr = QGuiApplication.primaryScreen()
        if scr is not None:
            a = scr.availableGeometry()
            self.resize(min(1400, int(a.width() * 0.92)), min(850, int(a.height() * 0.9)))
            self.move(a.x() + (a.width() - self.width()) // 2,
                      a.y() + (a.height() - self.height()) // 2)
        else:
            self.resize(1400, 850)

        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        self._data_tab    = DataTab()
        self._anom_tab    = AnomalousTab()
        self._decomp_tab  = DecompositionTab()
        self._ift_tab     = IFTTab()
        self._export_tab  = ExportTab()
        self._sim_tab     = SimDataTab()
        self._fp_tab      = FPrimeTab()
        self._xrf_tab     = XRFTab()
        self._console_tab = ConsoleTab()
        self._res_tab     = ResonanceTab()
        self._saxs_tab    = SaxsAnalysisTab()
        self._active_ds   = []

        tabs.addTab(self._data_tab,   '1 · Data')
        tabs.addTab(self._anom_tab,   '2 · Anomalous factors')
        tabs.addTab(self._decomp_tab, '3 · q-space decomp')
        tabs.addTab(self._ift_tab,    '4 · IFT (q-first)')
        tabs.addTab(self._export_tab, '5 · Export')
        tabs.addTab(self._sim_tab,    '6 · Sim/Fit')
        tabs.addTab(self._fp_tab,     "7 · f′/f″ calculation")
        tabs.addTab(self._xrf_tab,    '8 · XRF (MCA)')
        tabs.addTab(self._console_tab, '9 · CLI console')
        tabs.addTab(self._res_tab,    '10 · Resonance check')
        tabs.addTab(self._saxs_tab,   '11 · Guinier/Porod/Kratky')
        self._console_tab.set_token_provider(self._console_tokens)
        self._tabs = tabs

        self._status = QStatusBar()
        self.setStatusBar(self._status)

        # ── Signal wiring ─────────────────────────────────────────────────────
        self._data_tab.datasets_changed.connect(self._on_datasets_changed)
        self._data_tab.fp_fpp_ready.connect(self._on_fp_fpp)
        self._data_tab.kk_requested.connect(self._on_kk_requested)
        self._fp_tab.apply_requested.connect(self._on_kk_apply)
        self._fp_tab.revert_requested.connect(self._on_kk_revert)
        self._fp_tab.done.connect(lambda: self._tabs.setCurrentWidget(self._data_tab))
        self._xrf_tab.send_xrf.connect(self._on_xrf_from_mca)
        self._xrf_tab.send_fprime.connect(self._on_xrf_to_fprime)
        self._res_tab.send_data.connect(self._on_res_to_data)
        self._res_tab.offset_provider = self._data_tab.edge_offset_for_Z
        tabs.currentChanged.connect(self._on_tab_changed)
        self._decomp_tab.decomposition_done.connect(self._on_decomposition_done)
        self._decomp_tab.variants_done.connect(self._export_tab.set_variants)
        self._decomp_tab.result_stale.connect(self._export_tab.set_stale)
        self._ift_tab.ift_done.connect(self._on_ift_done)

    # ── Slots ─────────────────────────────────────────────────────────────────
    def _on_datasets_changed(self, datasets: list):
        energies = [d['energy'] for d in datasets]
        self._active_ds = datasets
        self._push_saxs()
        self._sim_tab.set_datasets(datasets)

        if len(datasets) >= 3:
            result = self._data_tab.get_common_grid()
            if result is not None:
                q, I_mat, sig_mat = result
                self._decomp_tab.set_data(q, I_mat, sig_mat, energies=energies,
                                          sources=[d.get('path', '') for d in datasets])
                self._status.showMessage(
                    f'{len(datasets)} datasets — q: {q[0]:.4f}–{q[-1]:.4f} Å⁻¹ '
                    f'({len(q)} pts)', 5000)
                return
        self._decomp_tab.clear_data()

    def _push_saxs(self):
        """Selected data sets (and their plot colours) to the Guinier/Porod/Kratky tab."""
        dt = self._data_tab
        allds = dt._datasets
        cols = []
        for d in self._active_ds:
            i = next((k for k, x in enumerate(allds) if x is d), 0)
            cols.append(dt._ds_color(d, i, len(allds)))
        self._saxs_tab.set_datasets(self._active_ds, cols)

    def _on_fp_fpp(self, elements: list):
        """Receive list of {'Z','label','fp','fpp'} dicts from DataTab."""
        self._decomp_tab.set_elements(elements)
        # the dense f'/f'' curves are slow to compute: draw them only when tab 2 is
        # showing (otherwise at the moment it is opened), not on every row selection
        self._anom_pending = elements
        if self._tabs.currentWidget() is self._anom_tab:
            self._draw_anom()
            # dataset colours may have been changed in the Data tab since
            self._anom_tab.set_point_colors(self._data_tab.active_colors)
        self._status.showMessage("f'/f'' ready — run decomposition in tab 3", 4000)

    def _console_tokens(self) -> dict:
        """$FILES and $ELEM1..3 for the CLI console, from the Data tab."""
        dt = self._data_tab
        toks = {'FILES': [d['path'] for d in dt._datasets
                          if d.get('active', True) and d.get('path')]}
        for i in range(3):
            if dt._elem_Z[i]:
                try:
                    import xraydb
                    toks[f'ELEM{i + 1}'] = f"{xraydb.atomic_symbol(dt._elem_Z[i])} {dt._elem_shell[i]}"
                except Exception:
                    pass
        return toks

    def _on_res_to_data(self, datasets: list, text: str):
        n = self._data_tab.add_datasets(datasets)
        self._tabs.setCurrentWidget(self._data_tab)
        self._status.showMessage(f'Resonance check: {n} corrected curves added to the Data tab ({text})', 8000)

    def _on_kk_requested(self, slot: int, Z: int, shell: str):
        label = f'Element {slot + 1}'
        self._fp_tab.request(slot, Z, shell, label)
        self._tabs.setCurrentWidget(self._fp_tab)

    def _on_xrf_from_mca(self, xrf: dict):
        self._data_tab.set_xrf(xrf)
        self._tabs.setCurrentWidget(self._data_tab)
        self._status.showMessage('XRF from MCA ROI set as the fluorescence shape (Data tab)', 5000)

    def _on_xrf_to_fprime(self, xrf: dict):
        data = np.column_stack([xrf['E'], xrf['y']])           # keV, fluorescence yield ~ mu(E)
        self._fp_tab.panel.load_array(data, ['Energy (keV)', 'MCA ROI'], xrf['label'])
        self._tabs.setCurrentWidget(self._fp_tab)
        self._status.showMessage('XRF ROI loaded as the absorption scan in the f′/f″ tab; choose '
                                 'the element/edge there', 6000)

    def _draw_anom(self):
        elements = getattr(self, '_anom_pending', None)
        if elements is not None:
            self._anom_pending = None
            self._anom_tab.display(self._data_tab.active_energies, elements,
                                   colors=self._data_tab.active_colors)

    def _on_tab_changed(self, _idx: int):
        if self._tabs.currentWidget() is self._saxs_tab:
            self._push_saxs()          # colours may have changed in the Data tab
        if self._tabs.currentWidget() is self._anom_tab:
            self._draw_anom()
        # left the f'/f'' tab without applying: tell the Data tab what is really in use
        t = self._fp_tab._target
        if t is not None and self._tabs.currentWidget() is not self._fp_tab:
            self._fp_tab.clear_request()
            self._data_tab.calc_cancelled(t['slot'])

    def _on_kk_apply(self, elem_idx: int, result):
        """Use a Kramers-Kronig f'/f'' (measured edge) for one element slot."""
        self._data_tab.set_fp_fpp_override(elem_idx, result)
        self._status.showMessage(
            "f'/f'' from calculation applied — re-run decomposition in tab 3", 6000)

    def _on_kk_revert(self, elem_idx: int):
        self._data_tab.set_fp_fpp_override(elem_idx, None)
        self._status.showMessage("f'/f'' reverted to tabulated values", 4000)

    def _on_decomposition_done(self, q, I_MM, I_RM, I_RR, s_MM, s_RM, s_RR):
        self._ift_tab.set_partials(q, I_MM, I_RM, I_RR, s_MM, s_RM, s_RR)
        self._sim_tab.set_partials(q, I_MM, I_RM, I_RR, s_MM, s_RM, s_RR)
        result = self._decomp_tab.get_result()
        if result:
            self._export_tab.set_decomposition(result)
        self._status.showMessage('Decomposition done — go to tab 4 to run IFT', 5000)

    def _on_ift_done(self, result: dict):
        self._export_tab.set_ift(result)
        self._status.showMessage('IFT complete — go to tab 5 to export', 4000)
