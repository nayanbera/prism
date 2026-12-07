"""CLI console inside the GUI: type the same commands as ``prism-cli``.

Commands run in a separate process (``python -m prism.cli ...``), so the GUI stays
responsive and a running command can be stopped.  A few shell-like built-ins are
handled here:  help, clear, cd, pwd, ls, history, stop.  Wildcards are expanded and
``$FILES`` / ``$ELEM1..3`` are replaced by what is loaded in the Data tab.
"""

from __future__ import annotations

import glob
import html
import os
import shlex
import sys

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QTextCursor
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QPushButton, QTextEdit,
                             QVBoxLayout, QWidget)

_COMMANDS = ['edge-info', 'fpfpp', 'kk', 'db', 'fluor', 'damage', 'energy-time', 'suggest-energy', 'decompose', 'ift']
_BUILTINS = ['help', 'clear', 'cd', 'pwd', 'ls', 'history', 'stop']
_HIST_FILE = os.path.join(os.path.expanduser('~'), '.prism', 'console_history')
_HIST_MAX = 200


class _HistoryLine(QLineEdit):
    """Line edit with ↑/↓ history and Tab completion."""
    complete_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.history: list[str] = []
        self._pos = 0

    def push(self, text: str):
        if text and (not self.history or self.history[-1] != text):
            self.history.append(text)
        self._pos = len(self.history)

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Up and self.history:
            self._pos = max(0, self._pos - 1)
            self.setText(self.history[self._pos])
        elif k == Qt.Key.Key_Down and self.history:
            self._pos = min(len(self.history), self._pos + 1)
            self.setText(self.history[self._pos] if self._pos < len(self.history) else '')
        elif k == Qt.Key.Key_Tab:
            self.complete_requested.emit()
        else:
            super().keyPressEvent(e)

    def focusNextPrevChild(self, nxt):          # keep Tab for completion
        return False


class ConsoleTab(QWidget):
    command_finished = pyqtSignal(int)          # exit code (for scripts/tests)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cwd = os.getcwd()
        self._proc: QProcess | None = None
        self._tokens = lambda: {}
        self._build_ui()
        self._load_history()
        self._banner()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        self._out = QTextEdit()
        self._out.setReadOnly(True)
        f = QFont('Menlo' if sys.platform == 'darwin' else 'monospace')
        f.setStyleHint(QFont.StyleHint.Monospace)
        self._out.setFont(f)
        self._out.setStyleSheet('background: #111418; color: #d7dae0;')
        lay.addWidget(self._out, 1)
        row = QHBoxLayout()
        self._lbl_cwd = QLabel()
        self._lbl_cwd.setStyleSheet('font-family: monospace; color: #666666;')
        self._edit = _HistoryLine()
        self._edit.setFont(f)
        self._edit.setPlaceholderText("prism-cli command, e.g.  kk scan.dat --element Au --edge L3   "
                                      "(type help)")
        self._edit.returnPressed.connect(self._on_enter)
        self._edit.complete_requested.connect(self._complete)
        self._btn_stop = QPushButton('Stop')
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self.stop)
        self._btn_clear = QPushButton('Clear')
        self._btn_clear.clicked.connect(self._out.clear)
        row.addWidget(self._lbl_cwd)
        row.addWidget(self._edit, 1)
        row.addWidget(self._btn_stop)
        row.addWidget(self._btn_clear)
        lay.addLayout(row)
        self._update_cwd()

    def _update_cwd(self):
        self._lbl_cwd.setText(self._cwd.replace(os.path.expanduser('~'), '~') + ' ❯')

    def set_token_provider(self, fn):
        """fn() -> {'FILES': [paths], 'ELEM1': 'Au L3', ...}; used for $-substitution."""
        self._tokens = fn

    # ── output ────────────────────────────────────────────────────────────────
    def _write(self, text: str, color: str | None = None):
        esc = html.escape(text).replace('\n', '<br>').replace(' ', '&nbsp;')
        self._out.moveCursor(QTextCursor.MoveOperation.End)
        self._out.insertHtml(f'<span style="color:{color}">{esc}</span>' if color else esc)
        self._out.moveCursor(QTextCursor.MoveOperation.End)

    def _line(self, text: str, color: str | None = None):
        self._write(text + '\n', color)

    def text(self) -> str:
        return self._out.toPlainText()

    def _banner(self):
        self._line('PRISM console — same commands as `prism-cli`. Type "help" for the list; '
                   '↑/↓ history, Tab completes.', '#7a8190')

    # ── history ───────────────────────────────────────────────────────────────
    def _load_history(self):
        try:
            with open(_HIST_FILE) as fh:
                for ln in fh.read().splitlines()[-_HIST_MAX:]:
                    self._edit.push(ln)
        except OSError:
            pass

    def _save_history(self):
        try:
            os.makedirs(os.path.dirname(_HIST_FILE), exist_ok=True)
            with open(_HIST_FILE, 'w') as fh:
                fh.write('\n'.join(self._edit.history[-_HIST_MAX:]) + '\n')
        except OSError:
            pass

    # ── input handling ────────────────────────────────────────────────────────
    def _on_enter(self):
        text = self._edit.text().strip()
        self._edit.clear()
        if text:
            self.run(text)

    def _expand(self, tok: str) -> list[str]:
        """$KEY -> list items (when the whole token is $KEY and the value is a list),
        else the value is substituted textually inside the token (no extra quoting)."""
        toks = self._tokens() or {}
        for key in sorted(toks, key=len, reverse=True):
            val = toks[key]
            if tok == '$' + key and isinstance(val, (list, tuple)):
                return [str(v) for v in val]
            if '$' + key in tok:
                tok = tok.replace('$' + key, ' '.join(map(str, val)) if isinstance(val, (list, tuple)) else str(val))
        return [tok]

    def _split(self, text: str) -> list[str]:
        out = []
        for raw in shlex.split(text):
            for tok in self._expand(raw):
                tok = os.path.expanduser(tok)
                if any(c in tok for c in '*?['):
                    hits = sorted(glob.glob(tok if os.path.isabs(tok) else os.path.join(self._cwd, tok)))
                    if hits:
                        out.extend(hits)
                        continue
                out.append(tok)
        return out

    def run(self, text: str):
        """Run one command line (as if typed)."""
        if self._proc is not None:
            self._line('A command is still running — press Stop first.', '#e5a050')
            return
        self._edit.push(text)
        self._save_history()
        self._line(f'❯ {text}', '#7fb0e8')
        try:
            argv = self._split(text)
        except ValueError as ex:
            self._line(f'parse error: {ex}', '#e57373')
            return
        if not argv:
            return
        if argv[0] in ('prism-cli', 'prism'):
            argv = argv[1:]
            if not argv:
                return self._help()
        name, rest = argv[0], argv[1:]
        if name in _BUILTINS:
            return self._builtin(name, rest)
        if name not in _COMMANDS and name not in ('-h', '--help'):
            self._line(f'unknown command {name!r} — type help', '#e57373')
            return
        self._start(argv)

    # ── built-ins ─────────────────────────────────────────────────────────────
    def _help(self):
        from . import cli
        self._line(cli.__doc__.strip('\n'))
        self._line('\nConsole built-ins: ' + ', '.join(_BUILTINS) +
                   '\nTokens: $FILES (loaded datasets), $ELEM1 $ELEM2 $ELEM3 (e.g. "Au L3"). '
                   'Wildcards (*.dat) are expanded in the current folder.\n'
                   'Per-command help:  decompose --help')

    def _builtin(self, name, rest):
        if name == 'help':
            self._help()
        elif name == 'clear':
            self._out.clear()
        elif name == 'pwd':
            self._line(self._cwd)
        elif name == 'history':
            for i, h in enumerate(self._edit.history[-50:], 1):
                self._line(f'{i:3d}  {h}')
        elif name == 'stop':
            self.stop()
        elif name == 'cd':
            target = os.path.expanduser(rest[0]) if rest else os.path.expanduser('~')
            target = target if os.path.isabs(target) else os.path.join(self._cwd, target)
            target = os.path.normpath(target)
            if os.path.isdir(target):
                self._cwd = target
                self._update_cwd()
                self._line(self._cwd)
            else:
                self._line(f'cd: no such folder: {target}', '#e57373')
        elif name == 'ls':
            path = os.path.join(self._cwd, os.path.expanduser(rest[0])) if rest else self._cwd
            try:
                items = sorted(os.listdir(path))
            except OSError as ex:
                return self._line(f'ls: {ex}', '#e57373')
            self._line('  '.join(i + ('/' if os.path.isdir(os.path.join(path, i)) else '') for i in items))

    # ── subprocess ────────────────────────────────────────────────────────────
    def _start(self, argv: list[str]):
        proc = QProcess(self)
        proc.setWorkingDirectory(self._cwd)
        env = QProcessEnvironment.systemEnvironment()
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env.insert('PYTHONPATH', pkg_root + os.pathsep + env.value('PYTHONPATH', ''))
        env.insert('PYTHONUNBUFFERED', '1')
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(
            lambda: self._write(bytes(proc.readAllStandardOutput()).decode(errors='replace')))
        proc.readyReadStandardError.connect(
            lambda: self._write(bytes(proc.readAllStandardError()).decode(errors='replace'), '#e57373'))
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(lambda err: self._on_error(proc, err))
        self._proc = proc
        self._btn_stop.setEnabled(True)
        proc.start(sys.executable, ['-m', 'prism.cli'] + argv)

    def _on_error(self, proc, err):
        if err == QProcess.ProcessError.FailedToStart:
            self._line(f'could not start Python: {proc.errorString()}', '#e57373')
            self._on_finished(127, QProcess.ExitStatus.CrashExit)

    def _on_finished(self, code, status):
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.deleteLater()
        self._btn_stop.setEnabled(False)
        crashed = status == QProcess.ExitStatus.CrashExit
        if crashed and code != 127:
            self._line('[stopped]', '#e5a050')
        elif code != 0:
            self._line(f'[exit {code}]', '#e57373')
        self.command_finished.emit(int(code))

    def stop(self):
        if self._proc is not None:
            self._proc.kill()

    # ── completion ────────────────────────────────────────────────────────────
    def _complete(self):
        text = self._edit.text()
        head, sep, word = text.rpartition(' ')
        if not sep:                               # first word: commands
            cands = [c for c in _COMMANDS + _BUILTINS if c.startswith(word)]
        elif word.startswith('$'):
            cands = ['$' + k for k in (self._tokens() or {}) if ('$' + k).startswith(word)]
        else:
            base = os.path.expanduser(word)
            pat = (base if os.path.isabs(base) else os.path.join(self._cwd, base)) + '*'
            cands = []
            for h in sorted(glob.glob(pat)):
                rel = h if os.path.isabs(base) else os.path.relpath(h, self._cwd)
                cands.append(rel + ('/' if os.path.isdir(h) else ''))
        if not cands:
            return
        common = os.path.commonprefix(cands)
        if len(cands) == 1 or len(common) > len(word):
            self._edit.setText((head + sep if sep else '') + (common if len(cands) > 1 else cands[0]
                                                               + ('' if cands[0].endswith('/') else ' ')))
        else:
            self._line('  '.join(cands), '#7a8190')
