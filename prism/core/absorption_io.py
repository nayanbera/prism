"""Read saved absorption (ROI vs energy) data for comparison.

* the CSV written by the XRF tab (``# folder: ...`` header, ``file,energy_keV,...,<ROI>,<ROI>_sigma``)
  gives one curve per ROI;
* any other numeric text file (energy in column 1, signal in column 2; energy in keV or eV) gives
  one curve.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

_META = {'file', 'energy_keV', 'energy_source', 'ICR_over_OCR', 'live_time'}


def _sample_from_folder(folder: str) -> str:
    parts = [p for p in folder.replace('\\', '/').split('/') if p]
    if parts and parts[-1].lower() == 'dante' and len(parts) > 1:
        return parts[-2]
    return parts[-1] if parts else ''


def _read_xrf_csv(path: Path):
    comments, header, rows = [], None, []
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if line.startswith('#'):
                comments.append(line[1:].strip())
                continue
            if header is None:
                header = next(csv.reader([line]))
            elif line.strip():
                rows.append(next(csv.reader([line])))
    if not header or 'energy_keV' not in header:
        return None
    folder = next((c.split(':', 1)[1].strip() for c in comments if c.startswith('folder:')), '')
    esrc = next((c.split(':', 1)[1].strip() for c in comments if c.startswith('energy source:')), '')
    sample = _sample_from_folder(folder) or path.stem
    col = {n: i for i, n in enumerate(header)}

    def num(name):
        out = np.full(len(rows), np.nan)
        for k, r in enumerate(rows):
            try:
                out[k] = float(r[col[name]])
            except (ValueError, IndexError):
                pass
        return out

    E = num('energy_keV')
    curves = []
    for n in header:
        if n in _META or n.endswith('_sigma'):
            continue
        y = num(n)
        sig = num(n + '_sigma') if (n + '_sigma') in col else None
        curves.append(dict(name=f'{sample} {n}', E=E, y=y, sigma=sig, source=str(path),
                           note=f'XRF CSV; energy: {esrc}' if esrc else 'XRF CSV'))
    return curves


def read_absorption(path) -> list[dict]:
    """List of {'name','E' (keV),'y','sigma' or None,'source','note'}; finite points sorted by energy.

    Raises ValueError when nothing usable is found."""
    path = Path(path)
    curves = _read_xrf_csv(path)
    if curves is None:
        from .kk import read_columns
        data, names = read_columns(str(path))
        if data.shape[1] < 2:
            raise ValueError(f'{path.name}: need at least 2 columns (energy, signal)')
        E = data[:, 0].astype(float)
        unit = 'eV' if np.nanmedian(E) > 200 else 'keV'
        if unit == 'eV':
            E = E / 1000.0
        curves = [dict(name=path.stem, E=E, y=data[:, 1].astype(float), sigma=None,
                       source=str(path),
                       note=f'columns "{names[0] if names else 1}" (energy, {unit}) and '
                            f'"{names[1] if len(names) > 1 else 2}" (signal)'
                            + ('; other columns ignored' if data.shape[1] > 2 else ''))]
    out = []
    for c in curves:
        m = np.isfinite(c['E']) & np.isfinite(c['y'])
        if m.sum() < 2:
            continue
        o = np.argsort(c['E'][m], kind='stable')
        c['E'] = c['E'][m][o]
        c['y'] = c['y'][m][o]
        if c['sigma'] is not None:
            c['sigma'] = c['sigma'][m][o]
        out.append(c)
    if not out:
        raise ValueError(f'{path.name}: no usable (energy, signal) points')
    return out
