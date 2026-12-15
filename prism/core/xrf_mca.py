"""XRF MCA (Dante) data: read per-energy HDF5 spectra, find the energy, integrate ROIs.

One HDF5 file per energy point (``entry/data/data`` = MCA spectrum, count-rate
attributes under ``entry/instrument/NDAttributes``).  The energy and any monitor
come from, in order of preference:

1. the HDF5 metadata  (``NDAttributes/<name>``; names are user-settable),
2. the beamline *scan record*  (``runs/<uid>.jsonl``: the ``primary`` events, matched
   to files by ``dante_filenumber``),
3. a manual energy list / start-stop-step.

Every value carries its source so the GUI can tell the user where it came from.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_H5_ENERGY_KEYS = ('Mono_Energy',)
DEFAULT_RECORD_ENERGY_KEY = 'xtal_ene'
ND_ATTR_GROUP = 'entry/instrument/NDAttributes'
SPECTRUM_PATH = 'entry/data/data'

_NUM_RE = re.compile(r'_(\d+)\.h5$', re.IGNORECASE)
_SCAN_RE = re.compile(r'_S_(\d+)_\d+\.h5$', re.IGNORECASE)


# ── HDF5 ────────────────────────────────────────────────────────────────────
@dataclass
class MCAPoint:
    path: str
    number: int                      # file number (…_0007.h5 -> 7)
    spectrum: np.ndarray
    meta: dict = field(default_factory=dict)   # numeric scalar NDAttributes


def file_number(path) -> int | None:
    m = _NUM_RE.search(str(path))
    return int(m.group(1)) if m else None


def scan_number(path) -> int | None:
    m = _SCAN_RE.search(str(path))
    return int(m.group(1)) if m else None


def list_files(folder) -> list[str]:
    """``*.h5`` files of a folder sorted by their trailing file number."""
    fs = [str(p) for p in Path(folder).glob('*.h5') if file_number(p) is not None]
    return sorted(fs, key=lambda p: file_number(p))


def read_point(path) -> MCAPoint:
    import h5py
    with h5py.File(path, 'r') as f:
        if SPECTRUM_PATH not in f:
            raise ValueError(f'{Path(path).name}: no {SPECTRUM_PATH}')
        raw = np.asarray(f[SPECTRUM_PATH][...], dtype=float)
        spec = raw.reshape(-1, raw.shape[-1]).sum(axis=0)     # (1, N) or (frames, N) -> (N,)
        meta = {}
        if ND_ATTR_GROUP in f:
            for k, d in f[ND_ATTR_GROUP].items():
                if getattr(d, 'dtype', None) is None or d.dtype.kind not in 'fiu':
                    continue
                if d.size == 1:
                    meta[k] = float(np.ravel(d[()])[0])
    return MCAPoint(str(path), file_number(path) or 0, spec, meta)


# ── scan record (runs/<uid>.jsonl) ──────────────────────────────────────────
def _first_start(jsonl) -> dict | None:
    with open(jsonl) as fh:
        line = fh.readline()
    try:
        kind, doc = json.loads(line)
    except Exception:
        return None
    return doc if kind == 'start' else None


def find_scan_record(folder) -> str | None:
    """Locate ``runs/<uid>.jsonl`` for a Dante folder ``…/<sample>/dante`` named
    ``<sample>_S_<scan>_<n>.h5``: look for a ``runs`` directory in the parents and
    match the start document's ``sample_name`` and ``scan_id``."""
    folder = Path(folder)
    files = list_files(folder)
    if not files:
        return None
    scan = scan_number(files[0])
    sample = folder.name if folder.name.lower() != 'dante' else folder.parent.name
    for parent in [folder, *folder.parents][:6]:
        runs = parent / 'runs'
        if not runs.is_dir():
            continue
        for j in runs.glob('*.jsonl'):
            st = _first_start(j)
            if st and st.get('scan_id') == scan and st.get('sample_name') == sample:
                return str(j)
    return None


def read_scan_record(jsonl) -> dict[int, dict]:
    """{event sequence number: {key: scalar}} from the primary events of a run file.

    The sequence number is used as the file number (event N wrote file N).  The
    record's own ``dante_filenumber`` is kept in each row and can be audited with
    :func:`filenumber_mismatches`: in a real scan it was stale at one event (127
    reported 128), so it is not trusted as the key."""
    prim = None
    rows = {}
    with open(jsonl) as fh:
        for line in fh:
            try:
                kind, doc = json.loads(line)
            except Exception:
                continue
            if kind == 'descriptor' and doc.get('name') == 'primary':
                prim = doc['uid']
            elif kind == 'event_page' and prim is not None and doc.get('descriptor') == prim:
                data = doc['data']
                for i in range(len(doc['seq_num'])):
                    row = {}
                    for k, v in data.items():
                        x = v[i]
                        if isinstance(x, (int, float)) and not isinstance(x, bool):
                            row[k] = float(x)
                    rows[int(doc['seq_num'][i])] = row
    return rows


def filenumber_mismatches(record: dict[int, dict]) -> list[int]:
    """Events whose recorded ``dante_filenumber`` differs from the event number."""
    return [n for n, r in sorted(record.items())
            if 'dante_filenumber' in r and int(r['dante_filenumber']) != n]


# ── energy / monitor with provenance ────────────────────────────────────────
def to_keV(x: float, unit: str) -> float:
    if unit == 'eV':
        return x / 1000.0
    if unit == 'auto':
        return x / 1000.0 if x > 100.0 else x
    return x


def resolve_values(points, *, h5_keys, record: dict | None, record_key: str,
                   unit: str = 'keV', manual: np.ndarray | None = None,
                   convert: bool = True):
    """Value (energy or monitor) for each point, with provenance.

    ``h5_keys``  names tried in order in each file's NDAttributes (may be empty);
    ``record``   {filenumber: row} from :func:`read_scan_record` or None;
    ``manual``   fallback array, one value per point, in the same order.
    Returns (values, sources): sources[i] is ``'HDF5: <key>'``, ``'scan record: <key>'``,
    ``'manual'`` or ``'missing'``.
    """
    vals, src = [], []
    for i, p in enumerate(points):
        v, s = np.nan, 'missing'
        for k in h5_keys:
            if k and k in p.meta and np.isfinite(p.meta[k]):
                v, s = p.meta[k], f'HDF5: {k}'
                break
        if s == 'missing' and record and record_key:
            row = record.get(p.number)
            if row is not None and record_key in row:
                v, s = row[record_key], f'scan record: {record_key}'
        if s == 'missing' and manual is not None and i < len(manual) and np.isfinite(manual[i]):
            v, s = float(manual[i]), 'manual'
        if convert and np.isfinite(v):
            v = to_keV(v, unit)
        vals.append(v)
        src.append(s)
    return np.array(vals, dtype=float), src


def summarize_sources(src: list[str]) -> tuple[str, list[str]]:
    """(one-line description, warnings) for a per-point source list."""
    n = len(src)
    counts: dict[str, int] = {}
    for s in src:
        counts[s] = counts.get(s, 0) + 1
    parts = [f'{s} ({c}/{n})' for s, c in counts.items() if s != 'missing']
    warn = []
    if counts.get('missing'):
        warn.append(f'{counts["missing"]} of {n} points have no value and are skipped')
    if len([s for s in counts if s != 'missing']) > 1:
        warn.append('values come from more than one source')
    return (', '.join(parts) or 'none'), warn


def disagreement(points, h5_keys, record, record_key, unit, tol_keV=0.001) -> int:
    """Number of points where HDF5 and scan record both give an energy that differ."""
    if not record:
        return 0
    n = 0
    for p in points:
        h = next((p.meta[k] for k in h5_keys if k in p.meta), None)
        r = record.get(p.number, {}).get(record_key)
        if h is not None and r is not None and abs(to_keV(h, unit) - to_keV(r, unit)) > tol_keV:
            n += 1
    return n


# ── ROI integration ─────────────────────────────────────────────────────────
def deadtime_factor(meta: dict, icr_key='ICR_0', ocr_key='OCR_0') -> float:
    """ICR/OCR (>= 1); 1 if either rate is missing or non-positive."""
    icr, ocr = meta.get(icr_key), meta.get(ocr_key)
    if icr and ocr and icr > 0 and ocr > 0:
        return float(icr / ocr)
    return 1.0


def integrate_roi(spectrum, lo: int, hi: int) -> tuple[float, float]:
    """(counts, Poisson sigma) in channels lo..hi inclusive."""
    n = len(spectrum)
    lo, hi = max(0, int(lo)), min(n - 1, int(hi))
    if hi < lo:
        raise ValueError('ROI upper channel is below the lower one')
    c = float(np.sum(spectrum[lo:hi + 1]))
    return c, float(np.sqrt(max(c, 0.0)))


def roi_series(points, rois, *, icr_key='ICR_0', ocr_key='OCR_0',
               live_key='LiveTime_0', deadtime=True, per_live_time=True,
               monitor: np.ndarray | None = None, bg_width: int = 0):
    """ROI counts for every point.

    ``rois``  {name: (lo, hi)} channels.  ``bg_width`` > 0 subtracts a flat
    background taken from that many channels on each side of the ROI (scaled to its
    width); the error is propagated.
    Each result is  counts · (ICR/OCR) / live_time / monitor  (each step optional).
    Returns {name: (y, sigma)} (arrays).
    """
    out = {}
    for name, (lo, hi) in rois.items():
        y = np.empty(len(points))
        s = np.empty(len(points))
        for i, p in enumerate(points):
            c = integrate_roi(p.spectrum, lo, hi)[0]
            var = max(c, 0.0)
            if bg_width > 0:
                width = min(len(p.spectrum) - 1, int(hi)) - max(0, int(lo)) + 1
                a = integrate_roi(p.spectrum, max(0, lo - bg_width), lo - 1)[0] if lo > 0 else 0.0
                b = integrate_roi(p.spectrum, hi + 1, hi + bg_width)[0]
                nb = min(bg_width, lo) + min(bg_width, len(p.spectrum) - 1 - hi)
                if nb > 0:
                    bg = (a + b) / nb * width
                    c -= bg
                    var += (a + b) * (width / nb) ** 2
            f = 1.0
            if deadtime:
                f *= deadtime_factor(p.meta, icr_key, ocr_key)
            if per_live_time:
                lt = p.meta.get(live_key)
                f /= lt if lt and lt > 0 else np.nan
            if monitor is not None:
                m = monitor[i]
                f /= m if np.isfinite(m) and m != 0 else np.nan
            y[i], s[i] = c * f, np.sqrt(var) * f
        out[name] = (y, s)
    return out


def available_keys(points, record: dict | None) -> list[str]:
    """Numeric keys usable as a monitor/energy, labelled with their source."""
    keys = []
    if points:
        keys += [f'HDF5: {k}' for k in sorted(points[0].meta)]
    if record:
        keys += [f'scan record: {k}' for k in sorted(next(iter(record.values())))]
    return keys


def smoothed(E, y, smooth: int = 1):
    """(E, y) cleaned for differentiation/smoothing: non-finite points dropped, sorted by energy,
    equal energies averaged; ``smooth`` >= 5 then applies a quadratic Savitzky-Golay filter with
    that many points (forced odd).  ``smooth`` < 5 returns the cleaned data unchanged."""
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(E) & np.isfinite(y)
    E, y = E[m], y[m]
    o = np.argsort(E, kind='stable')
    E, y = E[o], y[o]
    if E.size:
        u, inv = np.unique(E, return_inverse=True)
        y = np.bincount(inv, weights=y) / np.bincount(inv)
        E = u
    w = int(smooth) | 1
    if smooth >= 5 and w < E.size:
        from scipy.signal import savgol_filter
        y = savgol_filter(y, w, 2)
    return E, y


def derivative(E, y, order: int = 1, smooth: int = 1):
    """d^order y / dE^order of a scan on a possibly uneven energy grid.

    Data are cleaned and optionally smoothed as in :func:`smoothed`; the derivatives are then
    central differences on the actual energy spacing (``np.gradient``), so uneven steps are
    handled.  Returns (E_unique_sorted, derivative) -- units of y per unit of E**order; fewer
    than ``order + 2`` points give empty arrays.
    """
    E, d = smoothed(E, y, smooth)
    if E.size < order + 2:
        return np.array([]), np.array([])
    for _ in range(order):
        d = np.gradient(d, E)
    return E, d
