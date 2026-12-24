"""Open HDF5 / NeXus files in NeXpy (separate process, so Prism never blocks)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HDF_SUFFIXES = ('.h5', '.hdf5', '.hdf', '.nxs', '.nx', '.nx5')


def is_hdf(path) -> bool:
    return bool(path) and str(path).lower().endswith(HDF_SUFFIXES)


def find_nexpy() -> str | None:
    """nexpy executable: the one next to this Python, else on PATH, else other conda envs."""
    cand = Path(sys.executable).parent / 'nexpy'
    if cand.exists():
        return str(cand)
    w = shutil.which('nexpy')
    if w:
        return w
    for root in (Path(sys.prefix).parent, Path.home() / 'opt/anaconda3/envs',
                 Path.home() / 'anaconda3/envs', Path.home() / 'miniconda3/envs'):
        for p in sorted(root.glob('*/bin/nexpy')):
            return str(p)
    return None


def open_in_nexpy(path, parent=None) -> bool:
    """Start NeXpy on ``path``.  Shows a message box (when a parent is given) on failure."""
    from PyQt6.QtWidgets import QMessageBox
    p = Path(str(path))

    def fail(msg):
        if parent is not None:
            QMessageBox.warning(parent, 'Open in NeXpy', msg)
        return False

    if not is_hdf(p):
        return fail(f'{p.name} is not an HDF5/NeXus file.')
    if not p.exists():
        return fail(f'File not found:\n{p}\n(is the data share mounted?)')
    exe = find_nexpy()
    if exe is None:
        return fail('NeXpy is not installed.  Install it with:  pip install nexpy')
    try:
        subprocess.Popen([exe, str(p)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True,
                         env={k: v for k, v in os.environ.items() if not k.startswith('QT_QPA')})
    except Exception as e:
        return fail(f'Could not start NeXpy: {e}')
    return True
