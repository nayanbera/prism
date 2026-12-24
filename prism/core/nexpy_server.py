"""NeXpy that keeps listening for more files — started by Prism, never imports Prism.

    python nexpy_server.py <inbox-dir> [file ...]

Runs the normal NeXpy GUI and, every 300 ms, (1) touches <inbox>/alive and (2) loads every file
named in the ``*.req`` files dropped into <inbox> by Prism, so that all double-clicked files end
up in ONE NeXpy window.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def main():
    inbox = Path(sys.argv[1])
    inbox.mkdir(parents=True, exist_ok=True)
    files = [str(Path(f).resolve()) for f in sys.argv[2:]]
    from nexpy.gui.consoleapp import NXConsoleApp
    from qtpy import QtCore

    app = NXConsoleApp()
    app.initialize(SimpleNamespace(filenames=files, restore=False, faulthandler=False))
    alive = inbox / 'alive'

    def poll():
        try:
            alive.write_text(str(time.time()))
            reqs = sorted(inbox.glob('*.req'))
            for r in reqs:
                try:
                    paths = [l.strip() for l in r.read_text().splitlines() if l.strip()]
                    r.unlink()
                except OSError:
                    continue
                for p in paths:
                    try:
                        app.window.load_file(p)
                        with open(inbox / 'loaded.log', 'a') as lg:
                            lg.write(p + '\n')
                    except Exception:
                        pass
            if reqs:
                app.window.show()
                app.window.raise_()
                app.window.activateWindow()
        except Exception:
            pass

    timer = QtCore.QTimer()
    timer.timeout.connect(poll)
    timer.start(300)
    app._prism_timer = timer
    poll()
    for f in files:
        with open(inbox / 'loaded.log', 'a') as lg:
            lg.write(f + '\n')
    try:
        app.start()
    finally:
        try:
            alive.unlink()
        except OSError:
            pass


if __name__ == '__main__':
    main()
