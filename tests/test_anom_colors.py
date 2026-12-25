import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np, pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_points_take_dataset_colours(qapp):
    from prism.anomalous_tab import AnomalousTab
    t = AnomalousTab()
    E = np.array([25.4, 25.5, 25.6])
    el = [{'Z': 47, 'fp': -np.array([5., 6., 4.]), 'fpp': np.array([1., 2., 3.]), 'label': 'Ag'}]
    cols = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    t.display(E, el, colors=cols)
    sp = t._elem_pts_fp[0]
    assert [sp.points()[i].brush().color().getRgb()[:3] for i in range(3)] == cols
