import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np, pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_decomp_q_edit_moves_slider(qapp):
    from prism.decomposition_tab import DecompositionTab
    t = DecompositionTab()
    q = np.linspace(0.01, 0.5, 50)
    t._q = q
    t._sl_q.setMaximum(49)
    t._ed_q.setText('0.2')
    t._on_q_edited()
    assert t._sl_q.value() == int(np.argmin(abs(q - 0.2)))
    t._ed_q.setText('junk')
    t._on_q_edited()
    assert float(t._ed_q.text()) == pytest.approx(q[t._sl_q.value()], rel=1e-3)


def test_step_buttons_and_arrow_keys(qapp):
    from PyQt6.QtCore import Qt, QEvent
    from PyQt6.QtGui import QKeyEvent
    from prism.decomposition_tab import DecompositionTab
    t = DecompositionTab()
    t._q = np.linspace(0.01, 0.5, 50)
    t._sl_q.setMaximum(49); t._sl_q.setValue(10)
    t._step_q(+1); assert t._sl_q.value() == 11
    t._step_q(-1); t._step_q(-1); assert t._sl_q.value() == 9
    t.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert t._sl_q.value() == 10
    t.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    assert t._sl_q.value() == 9
