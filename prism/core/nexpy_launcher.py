"""Open HDF5 / NeXus files in NeXpy (separate process, so Prism never blocks)."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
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


def inbox_dir() -> Path:
    """Spool folder shared with the NeXpy that Prism started (one per user)."""
    return Path(tempfile.gettempdir()) / f'prism_nexpy_inbox_{os.getuid() if hasattr(os, "getuid") else 0}'


def running_nexpy(max_age: float = 3.0) -> bool:
    """True while a NeXpy started by Prism is alive (its heartbeat file is fresh)."""
    try:
        return time.time() - (inbox_dir() / 'alive').stat().st_mtime < max_age
    except OSError:
        return False


def open_in_nexpy(path, parent=None) -> bool:
    """Show ``path`` in NeXpy — in the NeXpy window Prism already started if there is one
    (all files then share one window and tree), else in a new one.  Shows a message box (when a parent is given) on failure."""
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
    if running_nexpy():
        try:
            box = inbox_dir()
            tmp = box / f'{uuid.uuid4().hex}.tmp'
            tmp.write_text(str(p.resolve()) + '\n')
            tmp.rename(tmp.with_suffix('.req'))        # appear atomically
            return True
        except OSError:
            pass                                       # fall through: start a fresh one
    try:
        py = Path(exe).parent / 'python'
        cmd = ([str(py), str(Path(__file__).with_name('nexpy_server.py')), str(inbox_dir()),
                str(p.resolve())] if py.exists() else [exe, str(p)])
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True,
                         env={k: v for k, v in os.environ.items() if not k.startswith('QT_QPA')})
    except Exception as e:
        return fail(f'Could not start NeXpy: {e}')
    return True
