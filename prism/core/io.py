"""
File I/O for ASAXS datasets.

Supported formats
-----------------
- 3-column txt/dat  (q, I, σI) — energy parsed from header or filename
- NXcanSAS / NeXus HDF5        — reads Q, I, Idev; energy from metadata
"""

import re
import numpy as np
from pathlib import Path


def _parse_energy_from_header(lines: list[str]) -> float | None:
    """Scan comment lines for patterns like '#Energy=10.9' or '# E = 11.5 keV'.

    A line whose key is exactly 'Energy' (or 'E') wins over keys that merely
    contain the word, such as '#Det_Energy=10000.0' or '#Det_Th1_Energy=6000'.
    """
    comments = []
    for line in lines:
        if not line.startswith('#'):
            break
        comments.append(line)
    for line in comments:
        m = re.match(r'#\s*(?:Energy|E)\s*(?:\(\s*keV\s*\))?\s*[=:]\s*([0-9.]+)',
                     line, re.IGNORECASE)
        if m:
            return float(m.group(1))
    for line in comments:
        m = re.search(r'(?<![A-Za-z0-9])[Ee]nergy\s*=\s*([0-9.]+)', line)
        if m:
            return float(m.group(1))
    return None


def _parse_energy_from_filename(path: Path) -> float | None:
    """Try to extract energy from filename, e.g. 'sample_11500eV.dat' or '11.5keV'."""
    name = path.stem
    m = re.search(r'(\d+\.?\d*)\s*[kK][eE][vV]', name)
    if m:
        return float(m.group(1))
    m = re.search(r'(\d{4,5})\s*[eE][vV]', name)
    if m:
        return float(m.group(1)) / 1000.0
    return None


_META_KEYS = ('CF', 'Thickness')


def _num(v):
    """First finite positive number in v (scalar/array/bytes/str), else None."""
    try:
        if isinstance(v, bytes):
            v = v.decode()
        a = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    except (ValueError, TypeError):
        return None
    return float(a[0]) if a.size and np.isfinite(a[0]) and a[0] > 0 else None


def _parse_meta_from_header(lines) -> dict:
    """'# CF = 1.2' / '# Thickness: 0.1' in the comment header."""
    out = {}
    for line in lines:
        if not line.lstrip().startswith('#'):
            if line.strip():
                break  # first data row: header is over
            continue
        m = re.match(r'\s*#\s*(CF|Thickness)\s*[=:]\s*(\S+)', line, re.IGNORECASE)
        if m:
            key = 'CF' if m.group(1).lower() == 'cf' else 'Thickness'
            v = _num(m.group(2))
            if v is not None:
                out[key] = v
    return out


def _find_meta_h5(f, n_frames: int | None = None) -> dict:
    """CF / Thickness from HDF5 datasets or attributes (any group, any case).
    Returns scalars, or per-frame arrays (length n_frames) when stored that way."""
    found = {}

    def take(key, v):
        if key in found:
            return
        a = np.atleast_1d(np.asarray(v)).ravel() if not isinstance(v, (bytes, str)) else None
        if a is not None and n_frames and a.size == n_frames and n_frames > 1:
            try:
                arr = a.astype(float)
            except (ValueError, TypeError):
                return
            if np.all(np.isfinite(arr) & (arr > 0)):
                found[key] = arr
            return
        x = _num(v)
        if x is not None:
            found[key] = x

    def visit(name, obj):
        base = name.rsplit('/', 1)[-1].lower()
        for k in _META_KEYS:
            if base == k.lower() and hasattr(obj, 'shape'):
                take(k, obj[()])
        for ak, av in obj.attrs.items():
            for k in _META_KEYS:
                if ak.lower() == k.lower():
                    take(k, av)

    for ak, av in f.attrs.items():
        for k in _META_KEYS:
            if ak.lower() == k.lower():
                take(k, av)
    f.visititems(visit)
    return found


def set_calibration(ds: dict, cf: float | None = None, thickness: float | None = None) -> bool:
    """Change CF / Thickness of an already-scaled dataset (rescales I, sigma and, if present,
    the fluorescence copies I_raw / I_sub by the ratio new/old).  False if a value is invalid."""
    cf = ds['CF'] if cf is None else cf
    th = ds['Thickness'] if thickness is None else thickness
    if not (np.isfinite(cf) and np.isfinite(th) and cf > 0 and th > 0):
        return False
    r = (cf / th) / (ds['CF'] / ds['Thickness'])
    for k in ('I', 'sigma', 'I_raw', 'I_sub'):
        if k in ds:
            ds[k] = ds[k] * r
    ds['CF'], ds['Thickness'] = float(cf), float(th)
    return True


def apply_calibration(ds: dict, meta: dict | None = None) -> dict:
    """Ensure ds['CF'] and ds['Thickness'] exist (default 1.0) and put the curve on
    absolute scale:  I -> I * CF / Thickness,  sigma -> sigma * CF / Thickness."""
    meta = meta or {}
    cf = _num(meta.get('CF')) or 1.0
    th = _num(meta.get('Thickness')) or 1.0
    f = cf / th
    ds['CF'], ds['Thickness'] = cf, th
    ds['I'] = ds['I'] * f
    ds['sigma'] = ds['sigma'] * f
    ds['meta_found'] = [k for k in _META_KEYS if k in meta]
    return ds


_TIME_KEYS = ('timestamp', 'time_stamp', 'acq_time', 'epoch', 'time')


def _parse_time_from_header(lines) -> float | None:
    """'# timestamp = 1733400000.5' or '# time: 2026-12-04T22:53:23Z' in the header."""
    from .stability import parse_time
    for line in lines:
        if not line.lstrip().startswith('#'):
            if line.strip():
                break  # first data row: header is over
            continue
        m = re.match(r'\s*#\s*(timestamp|time_stamp|acq_time|epoch|time)\s*[=:]\s*(\S+)', line,
                     re.IGNORECASE)
        if m:
            t = parse_time(m.group(2))
            if t is not None:
                return t
    return None


def _require_points(mask, I, name):
    """Raise a clear error when no point survives the q>0, I>0, sigma>0 filter."""
    if mask.any():
        return
    I = np.asarray(I, dtype=float)
    fin = I[np.isfinite(I)]
    why = (f'all {fin.size} intensities are <= 0 (range {fin.min():.3g} to {fin.max():.3g}; '
           'log-scale analysis needs positive I)') if fin.size else 'no finite intensities'
    raise ValueError(f'{name}: no usable points - {why}')


def load_txt(path: str | Path, energy: float | None = None) -> dict:
    """
    Load a 3-column (q, I, σI) text file.

    Returns dict: {q, I, sigma, energy, path}
    Energy is taken from the `energy` argument, or parsed from header/filename.
    """
    path = Path(path)
    with open(path) as f:
        lines = f.readlines()

    if energy is None:
        energy = _parse_energy_from_header(lines) or _parse_energy_from_filename(path)

    data = np.loadtxt(path, comments='#')
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{path.name}: expected ≥2 columns, got {data.shape}")

    q  = data[:, 0]
    I  = data[:, 1]
    si = data[:, 2] if data.shape[1] >= 3 else np.sqrt(np.abs(I))

    # Trim non-positive q or I
    mask = (q > 0) & (I > 0) & (si > 0)
    _require_points(mask, I, path.name)
    return apply_calibration(
        dict(q=q[mask], I=I[mask], sigma=si[mask],
             energy=energy, path=str(path), time=_parse_time_from_header(lines)),
        _parse_meta_from_header(lines))


def load_nxcansas(path: str | Path, energy: float | None = None) -> dict:
    """Load Q, I, Idev from a NXcanSAS / generic NeXus HDF5 file."""
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py is required for HDF5 support: pip install h5py")

    path = Path(path)
    with h5py.File(path, 'r') as f:
        if _is_frames_1d(f):
            return load_frames_1d(path, energy)[0]
        def _find(f, name):
            results = []
            f.visititems(lambda k, v: results.append(k)
                         if isinstance(v, h5py.Dataset) and k.endswith(name) else None)
            return results

        q_key  = next(iter(_find(f, 'Q')),  None) or next(iter(_find(f, 'q')),  None)
        I_key  = next(iter(_find(f, 'I')),  None) or next(iter(_find(f, 'intensity')), None)
        si_key = next(iter(_find(f, 'Idev')), None) or next(iter(_find(f, 'dI')), None)

        if q_key is None or I_key is None:
            raise ValueError(f"Cannot locate Q/I datasets in {path.name}")

        q  = f[q_key][()]
        I  = f[I_key][()]
        si = f[si_key][()] if si_key else np.sqrt(np.abs(I))

        if energy is None:
            for key in ('entry/instrument/monochromator/energy',
                        'entry/sample/beam/incident_energy',
                        'energy', 'Energy'):
                if key in f:
                    energy = float(f[key][()])
                    break
        meta = _find_meta_h5(f)

    mask = (q > 0) & (I > 0) & (si > 0)
    _require_points(mask, I, path.name)
    return apply_calibration(dict(q=q[mask], I=I[mask], sigma=si[mask],
                                  energy=energy, path=str(path)), meta)


def _is_frames_1d(f) -> bool:
    g = f.get('entry/frames_1d')
    return g is not None and all(k in g for k in ('I', 'q_grids', 'raw_energy_kev'))


def load_frames_1d(path: str | Path, energy: float | None = None,
                   frame: int | None = None) -> list[dict]:
    """Load the per-frame 1-D curves of an online-reduction file (entry/frames_1d).

    One dataset per frame: q from ``q_grids[q_index]``, I and sigma, energy from
    ``raw_energy_kev`` (keV) unless ``energy`` is given.  ``frame`` selects one frame.
    """
    import h5py
    from .stability import parse_time
    path = Path(path)
    out = []
    with h5py.File(path, 'r') as f:
        g = f['entry/frames_1d']
        I, E = g['I'][()], g['raw_energy_kev'][()]
        sg = g['sigma'][()] if 'sigma' in g else np.sqrt(np.abs(I))
        qg = g['q_grids'][()]
        qi = g['q_index'][()] if 'q_index' in g else np.zeros(len(I), int)
        tkey = next((k for k in ('timestamp', 'timestamps', 'time', 'acq_time', 'epoch')
                     if k in g and len(g[k]) == len(I)), None)
        times = [parse_time(v) for v in g[tkey][()]] if tkey else [None] * len(I)
        names = ([n.decode() if isinstance(n, bytes) else str(n) for n in g['source_name'][()]]
                 if 'source_name' in g else [''] * len(I))
        meta = _find_meta_h5(f, len(I))
        for k in ([frame] if frame is not None else range(len(I))):
            q = qg[int(qi[k])]
            m = (q > 0) & (I[k] > 0) & (sg[k] > 0) & np.isfinite(I[k]) & np.isfinite(sg[k])
            mk = {kk: (v[k] if isinstance(v, np.ndarray) else v) for kk, v in meta.items()}
            out.append(apply_calibration(
                dict(q=q[m].astype(float), I=I[k][m].astype(float),
                     sigma=sg[k][m].astype(float),
                     energy=float(E[k]) if energy is None else energy,
                     path=str(path), frame=int(k), label=names[k], time=times[k]), mk))
    return out


def load_many(path: str | Path, energy: float | None = None) -> list[dict]:
    """Load every curve in a file: one for text/NXcanSAS, one per frame for frames_1d files."""
    path = Path(path)
    if path.suffix.lower() in ('.h5', '.hdf5', '.nxs', '.nx'):
        try:
            import h5py
            with h5py.File(path, 'r') as f:
                if _is_frames_1d(f):
                    return load_frames_1d(path, energy)
        except ImportError:
            raise ImportError("h5py is required for HDF5 support: pip install h5py")
    return [load_file(path, energy)]


def load_file(path: str | Path, energy: float | None = None, frame: int | None = None) -> dict:
    """Auto-detect format and load (``frame`` picks one frame of a frames_1d file)."""
    path = Path(path)
    if path.suffix.lower() in ('.h5', '.hdf5', '.nxs', '.nx'):
        if frame is not None:
            return load_frames_1d(path, energy, frame)[0]
        return load_nxcansas(path, energy)
    return load_txt(path, energy)


def interpolate_to_common_q(
    datasets: list[dict],
    q_min: float | None = None,
    q_max: float | None = None,
    n_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate all datasets to a common q-grid.

    Returns
    -------
    q_common   : (NQ,)
    I_matrix   : (N_E, NQ)
    sig_matrix : (N_E, NQ)
    """
    data_q_min = max(d['q'].min() for d in datasets)
    data_q_max = min(d['q'].max() for d in datasets)
    q_min = max(q_min if q_min else data_q_min, data_q_min)
    q_max = min(q_max if q_max else data_q_max, data_q_max)
    n_points = n_points or min(len(d['q']) for d in datasets)
    q_common = np.linspace(q_min, q_max, n_points)

    I_mat  = np.zeros((len(datasets), n_points))
    si_mat = np.zeros_like(I_mat)
    for k, ds in enumerate(datasets):
        I_mat[k]  = np.interp(q_common, ds['q'], ds['I'])
        si_mat[k] = np.interp(q_common, ds['q'], ds['sigma'])

    return q_common, I_mat, si_mat
