"""Energy scan across an absorption edge for easy-bluesky / bluesky-queueserver.

Ask for an element and an edge (e.g. ``"Au"``, ``"L3"``) and the plan builds the
energy list itself, then at every energy reads the point detectors (scaler
channels: I0, I_trans, I_ref, ...) together with the XRF (fluorescence) detector
in ONE event, so the scan can be analysed as transmission (ln I0/I) and/or
fluorescence (If/I0).  The resulting scan is what PRISM's "f'/f'' calculation"
tab needs for a Kramers-Kronig estimate of f' and f''.

The file is self-contained (numpy + xraydb + bluesky only): paste the plan into
``custom_plans.py`` or put the file next to it on the RE-manager machine.
``xraydb`` must be installed in the RE-manager environment (``pip install xraydb``),
or pass ``edge_energy_eV`` yourself.

Default energy grid (relative to the edge E0; all steps in eV):

    -250 ... -40   5 eV      pre-edge: background + normalisation window
     -40 ... -30   2 eV
     -30 ... +30   1 eV      edge region (PRISM wants <= 1-2 eV here)
     +30 ... +60   2 eV
     +60 ... +600  5 eV      post-edge: normalisation window

i.e. >= 200 eV below and >= 500 eV above the edge, the minimum PRISM asks for.
Use ``dry_run=True`` to print the grid and the time estimate without moving anything.
"""

from typing import Optional

import numpy as np
import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp


# ---------------------------------------------------------------------------
# Pure helpers (no hardware; unit-tested)
# ---------------------------------------------------------------------------

def edge_energy_eV(element: str, edge: str) -> float:
    """Tabulated (Elam) edge energy in eV, e.g. ("Au", "L3") -> 11919."""
    try:
        import xraydb
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("xraydb is not installed in this environment "
                           "(pip install xraydb), or pass edge_energy_eV explicitly") from exc
    try:
        return float(xraydb.xray_edge(element.strip().capitalize(), edge.strip().upper()).energy)
    except Exception as exc:
        raise ValueError(f"unknown element/edge: {element!r} {edge!r}") from exc


def _seg(lo: float, hi: float, step: float) -> np.ndarray:
    """lo, lo+step, ... <= hi, always including hi (the last step may be shorter)."""
    n = int(np.floor((hi - lo) / step + 1e-9))
    pts = lo + step * np.arange(n + 1)
    if pts[-1] < hi - 1e-9:
        pts = np.append(pts, hi)
    return pts


def edge_energy_grid(
    element: str,
    edge: str,
    *,
    pre_range: float = 250.0,
    post_range: float = 600.0,
    pre_step: float = 5.0,
    edge_step: float = 1.0,
    near_edge: float = 30.0,
    post_step: float = 5.0,
    emin_eV: float = 0.0,
    emax_eV: float = 1.0e9,
    edge_energy_eV_override: Optional[float] = None,
):
    """Energy points (eV) for an edge scan.

    Returns ``(energies_eV, E0_eV, notes)``.  ``energies_eV`` are the true photon
    energies; ``energy_offset_eV`` (mono calibration) is applied by the plan when
    moving, not here.  Points outside [emin_eV, emax_eV] (monochromator limits)
    are dropped and a note is added.
    """
    if min(pre_step, edge_step, post_step) <= 0:
        raise ValueError("steps must be positive")
    if pre_range < 50 or post_range < 100 or near_edge <= 0:
        raise ValueError("pre_range >= 50 eV, post_range >= 100 eV and near_edge > 0 are required")
    E0 = (float(edge_energy_eV_override) if edge_energy_eV_override
          else edge_energy_eV(element, edge))
    ne = float(near_edge)
    trans = min(10.0, max(pre_range - ne, 0.0))        # coarse->fine transition region
    parts = [
        _seg(-pre_range, -(ne + trans), pre_step) if pre_range > ne + trans else np.array([]),
        _seg(-(ne + trans), -ne, 2.0 * edge_step) if trans > 0 else np.array([]),
        _seg(-ne, ne, edge_step),
        _seg(ne, ne + 30.0, 2.0 * edge_step),
        _seg(ne + 30.0, post_range, post_step) if post_range > ne + 30.0 else np.array([]),
    ]
    rel = np.unique(np.round(np.concatenate(parts), 6))
    E = E0 + rel
    notes = []
    keep = (E >= emin_eV) & (E <= emax_eV)
    if not keep.all():
        notes.append(f"{int((~keep).sum())} point(s) outside the monochromator range "
                     f"[{emin_eV:.0f}, {emax_eV:.0f}] eV were dropped")
    E = E[keep]
    if E.size:
        if E.min() > E0 - 200:
            notes.append(f"pre-edge range is only {E0 - E.min():.0f} eV (PRISM wants >= 200 eV)")
        if E.max() < E0 + 500:
            notes.append(f"post-edge range is only {E.max() - E0:.0f} eV (PRISM wants >= 500 eV)")
    return E, E0, notes


def _resolve(dev):
    """Optional device given as None / "None" / "" / device-name string / object."""
    if dev is None:
        return None
    if isinstance(dev, str):
        if dev.strip().lower() in ("", "none", "null"):
            return None
        return globals().get(dev)
    return dev


def _set_exposure(det, seconds: float):
    """Exposure/count time for scaler, MCA/XRF or area-detector objects."""
    if hasattr(det, "cam") and hasattr(det.cam, "acquire_time"):
        yield from bps.mv(det.cam.acquire_time, seconds)
        if hasattr(det.cam, "acquire_period"):
            yield from bps.mv(det.cam.acquire_period, seconds + 0.01)
    elif hasattr(det, "preset_time"):
        yield from bps.mv(det.preset_time, seconds)
    elif hasattr(det, "count_time"):
        yield from bps.mv(det.count_time, seconds)
    elif hasattr(det, "preset_real"):
        yield from bps.mv(det.preset_real, seconds)
    else:
        print(f"Detector {getattr(det, 'name', det)} has no recognised exposure-time attribute")


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def edge_scan(
    element: str,
    edge: str,
    energy_motor,
    point_detectors,
    xrf_detectors=None,
    exposure_time: float = 1.0,
    pre_range: float = 250.0,
    post_range: float = 600.0,
    pre_step: float = 5.0,
    edge_step: float = 1.0,
    post_step: float = 5.0,
    near_edge: float = 30.0,
    energy_unit: str = "keV",
    energy_offset_eV: float = 0.0,
    emin_keV: float = 0.0,
    emax_keV: float = 1000.0,
    settle_time: float = 0.0,
    shutter=None,
    undulator=None,
    edge_energy_eV: Optional[float] = None,
    dry_run: bool = False,
    md: dict = None,
):
    """Absorption-edge scan with scalers (point detectors) and an XRF detector.

    The energy points are chosen automatically from ``element`` and ``edge``.

    Parameters
    ----------
    element : str
        Element symbol, e.g. "Au", "Ru", "Ag".
    edge : str
        Absorption edge: "K", "L1", "L2", "L3", ...
    energy_motor :
        Monochromator energy motor.
    point_detectors :
        Scaler channels / ion chambers to read at every point (I0, I_trans, I_ref, ...).
    xrf_detectors :
        XRF (fluorescence) detector(s), read in the same event.  Optional.
    exposure_time : float
        Counting time per point (s), applied to all detectors.
    pre_range, post_range : float
        Scan extent below / above the edge in eV (defaults 250 / 600; PRISM needs >= 200 / 500).
    pre_step, edge_step, post_step : float
        Step sizes in eV: pre-edge, within +-near_edge of the edge, post-edge.
    near_edge : float
        Half-width (eV) of the fine-step region around the edge.
    energy_unit : str
        Unit of the energy motor: "keV" (default) or "eV".
    energy_offset_eV : float
        Monochromator calibration: the motor is moved to (E + offset).  Normally 0 --
        use PRISM's energy shift (dE) on a reference foil instead and keep this 0.
    emin_keV, emax_keV : float
        Monochromator limits; points outside are dropped (a warning is printed).
    settle_time : float
        Wait after each energy move (s).  The first move gets 10x.
    shutter : Device, optional
        Fast shutter (0 = open, 1 = closed, as in the other EasyBluesky plans).
    undulator : Device, optional
        Undulator/gap motor moved in tandem with the monochromator (same unit).
    edge_energy_eV : float, optional
        Override the tabulated edge energy (eV), e.g. the measured foil edge.
    dry_run : bool
        Only print the energy list and time estimate; move nothing.
    md : dict, optional
        Additional metadata (experiment fields auto-injected by EasyBluesky).
    """
    md = dict(md or {})
    shutter, undulator = _resolve(shutter), _resolve(undulator)
    point_detectors = list(point_detectors or [])
    xrf_detectors = list(xrf_detectors or [])
    if energy_unit not in ("keV", "eV"):
        raise ValueError("energy_unit must be 'keV' or 'eV'")
    scale = 1.0e-3 if energy_unit == "keV" else 1.0

    energies, E0, notes = edge_energy_grid(
        element, edge, pre_range=pre_range, post_range=post_range, pre_step=pre_step,
        edge_step=edge_step, post_step=post_step, near_edge=near_edge, emin_eV=emin_keV * 1e3, emax_eV=emax_keV * 1e3,
        edge_energy_eV_override=edge_energy_eV)
    n = len(energies)
    est_min = n * (exposure_time + settle_time + 0.5) / 60.0       # ~0.5 s motor/overhead
    print(f"{element} {edge} edge at {E0:.1f} eV: {n} points, "
          f"{energies[0]:.1f}-{energies[-1]:.1f} eV, about {est_min:.1f} min")
    for note in notes:
        print(f"  WARNING: {note}")
    if dry_run:
        print("  dry run: energies (eV) =", np.round(energies, 2).tolist())
        return
    if n < 8:
        raise ValueError("fewer than 8 energy points left after applying the monochromator limits")
    if not point_detectors and not xrf_detectors:
        raise ValueError("give at least one detector")

    detectors = point_detectors + xrf_detectors
    md.update({
        "plan_name": "edge_scan", "scan_type": "edge_scan",
        "element": element, "edge": edge, "edge_energy_eV": E0,
        "energy_list_eV": [float(e) for e in energies],
        "energy_unit": energy_unit, "energy_offset_eV": float(energy_offset_eV),
        "exposure_time": float(exposure_time),
        "point_detectors": [getattr(d, "name", str(d)) for d in point_detectors],
        "xrf_detectors": [getattr(d, "name", str(d)) for d in xrf_detectors],
    })
    name = getattr(energy_motor, "name", None)
    if name:
        md.setdefault("hints", {"dimensions": [([name], "primary")]})

    initial = {}

    def _body():
        for det in detectors:
            yield from _set_exposure(det, exposure_time)
        initial["E"] = yield from bps.rd(energy_motor)
        if undulator is not None:
            initial["U"] = yield from bps.rd(undulator)
        for i, E in enumerate(energies):
            yield from bps.checkpoint()
            target = (E + energy_offset_eV) * scale
            yield from bps.mv(energy_motor, target)
            if undulator is not None:
                yield from bps.mv(undulator, target)
            if settle_time > 0:
                yield from bps.sleep(10 * settle_time if i == 0 else settle_time)
            if shutter is not None:
                yield from bps.mv(shutter, 0)
                yield from bps.sleep(0.3)
            yield from bps.trigger_and_read(detectors + [energy_motor])
            if shutter is not None:
                yield from bps.mv(shutter, 1)

    def _cleanup():
        if shutter is not None:
            yield from bps.mv(shutter, 1)
        if "E" in initial:
            yield from bps.mv(energy_motor, initial["E"])
        if undulator is not None and "U" in initial:
            yield from bps.mv(undulator, initial["U"])

    run = bpp.run_wrapper(_body(), md=md)
    staged = bpp.stage_wrapper(run, detectors)
    yield from bpp.finalize_wrapper(staged, _cleanup())
