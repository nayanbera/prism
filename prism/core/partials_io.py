"""Read q-decomposed partial files (as written by the Export tab or the reference format).

Export tab:   ``q  I_MM σ_MM  I_RM σ_RM  I_RR σ_RR``   (7 columns, ``# Columns:`` header)
Reference:    ``q  I_MM  I_RM  I_RR``                    (4 columns, ``# q(1/A) I_MM(cm-1) ...``)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_BASE = ('I_MM', 'I_RM', 'I_RR')


def _strip(tok: str) -> str:
    return re.split(r'[\[(]', tok)[0].strip()


def _canon(name: str) -> str:
    n = name.replace('σ', 's').replace('sigma', 's')
    return {'I_R1M': 'I_RM', 'I_R1R1': 'I_RR'}.get(n, n)


def read_partials(path) -> dict:
    """{'name', 'q', 'I_MM','I_RM','I_RR', 's_MM','s_RM','s_RR', 'source', 'has_sigma'} of a file.

    ``name`` is "<Sample> [variant]" from the header when present, else the file stem.
    Rows with non-finite q are dropped and the data sorted by q.  Raises ValueError for a
    layout that cannot be recognised.
    """
    path = Path(path)
    header = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.lstrip().startswith('#'):
                break
            header.append(line.strip().lstrip('#').strip())
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] < 4:
        raise ValueError(f'{path.name}: need at least 4 columns (q, I_MM, I_RM, I_RR), got {data.shape[1]}')

    names = None
    for h in header:
        if h.lower().startswith('columns:'):
            names = [_canon(_strip(t)) for t in h.split(':', 1)[1].split()]
            break
        toks = h.split()
        if toks and ('I_MM' in h) and ('I_R' in h) and len(toks) >= 4:
            names = [_canon(_strip(t)) for t in toks]
            break
    if names is not None:
        # header may list a trailing unit word such as "[cm⁻¹]"; keep only as many as columns
        names = [n for n in names if n][:data.shape[1]]
    if names is None or len(names) != data.shape[1] or 'I_MM' not in names:
        if data.shape[1] == 7:
            names = ['q', 'I_MM', 's_MM', 'I_RM', 's_RM', 'I_RR', 's_RR']
        elif data.shape[1] == 4:
            names = ['q', 'I_MM', 'I_RM', 'I_RR']
        else:
            raise ValueError(f'{path.name}: cannot identify the columns of this partials file '
                             f'({data.shape[1]} columns, no usable "# Columns:" header)')
    col = {n: i for i, n in enumerate(names)}
    for need in ('I_MM', 'I_RM', 'I_RR'):
        if need not in col:
            raise ValueError(f'{path.name}: no {need} column')
    q = data[:, 0]
    out = {'q': q}
    for k in _BASE:
        out[k] = data[:, col[k]]
        sk = 's_' + k[2:]
        out[sk] = data[:, col[sk]] if sk in col else np.zeros_like(q)
    out['has_sigma'] = any(('s_' + k[2:]) in col for k in _BASE)
    m = np.isfinite(q)
    o = np.argsort(q[m], kind='stable')
    for k in list(out):
        if isinstance(out[k], np.ndarray):
            out[k] = out[k][m][o]

    sample = variant = ''
    for h in header:
        if h.lower().startswith('sample:'):
            sample = h.split(':', 1)[1].strip()
        elif h.lower().startswith('variant:'):
            variant = h.split(':', 1)[1].strip()
    if sample and variant and not variant.lower().startswith('current'):
        name = f'{sample} [{variant}]'
    else:
        name = sample or path.stem
    out.update(name=name or path.stem, source=str(path))
    return out
