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
