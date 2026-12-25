import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_window_minimum_width_fits_a_laptop_screen(qapp):
    from prism.main_window import MainWindow
    w = MainWindow()
    assert w.minimumSizeHint().width() <= 1300
    scr = qapp.primaryScreen().availableGeometry()
    assert w.width() <= scr.width() and w.height() <= scr.height()
