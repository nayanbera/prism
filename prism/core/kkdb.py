"""Small on-disk database of saved f'/f'' (Kramers-Kronig) calculations.

Each entry is one JSON file holding the *inputs* of a calculation (the raw scan,
column choices and all settings) plus a short summary.  Loading an entry restores
the f'/f'' tab exactly as it was and recomputes the result, so entries stay
editable and reproducible.

Location: ``$PRISM_DB_DIR`` if set, else ``~/.prism/fprime_db``.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime

import numpy as np

VERSION = 1


def db_dir() -> str:
    d = os.environ.get('PRISM_DB_DIR') or os.path.join(os.path.expanduser('~'), '.prism', 'fprime_db')
    os.makedirs(d, exist_ok=True)
    return d


def _slug(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', s).strip('_') or 'entry'


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def save(name: str, state: dict, summary: dict | None = None, directory: str | None = None) -> str:
    """Write an entry; returns its path.  ``state`` is KKPanel.get_state()."""
    d = directory or db_dir()
    os.makedirs(d, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    base = f"{_slug(state.get('element', 'X'))}_{_slug(state.get('shell', ''))}_{_slug(name)}_{stamp}"
    path = os.path.join(d, base + '.json')
    n = 1
    while os.path.exists(path):                 # two saves in the same second
        path = os.path.join(d, f'{base}-{n}.json')
        n += 1
    doc = {'version': VERSION, 'name': name, 'saved': datetime.now().isoformat(timespec='seconds'),
           'Z': int(state['Z']), 'shell': state['shell'], 'summary': summary or {}, 'state': state}
    with open(path, 'w') as fh:
        json.dump(doc, fh, default=_jsonable)
    return path


def load(path: str) -> dict:
    """Return the full document; ``doc['state']`` goes to KKPanel.set_state()."""
    with open(path) as fh:
        doc = json.load(fh)
    if 'state' not in doc or 'Z' not in doc:
        raise ValueError('not a PRISM f\'/f\'\' database entry')
    return doc


def list_entries(directory: str | None = None) -> list[dict]:
    """Metadata of all entries (newest first): name, Z, shell, saved, summary, path."""
    d = directory or db_dir()
    out = []
    for fn in os.listdir(d):
        if not fn.endswith('.json'):
            continue
        p = os.path.join(d, fn)
        try:
            with open(p) as fh:
                doc = json.load(fh)
            out.append({'name': doc['name'], 'Z': int(doc['Z']), 'shell': doc['shell'],
                        'saved': doc.get('saved', ''), 'summary': doc.get('summary', {}),
                        'element': doc.get('state', {}).get('element', ''), 'path': p})
        except Exception:
            continue                            # ignore foreign / corrupt files
    out.sort(key=lambda e: e['saved'], reverse=True)
    return out


def delete(path: str) -> None:
    os.remove(path)
