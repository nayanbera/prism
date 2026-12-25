"""A layout that wraps its widgets onto several lines when the window is narrow
(so long control rows never force the window wider than the screen)."""

from PyQt6.QtCore import Qt, QRect, QSize, QPoint
from PyQt6.QtWidgets import QLayout, QSizePolicy


class FlowLayout(QLayout):
    def __init__(self, parent=None, margin=0, hspacing=6, vspacing=3):
        super().__init__(parent)
        self._items = []
        self._h, self._v = hspacing, vspacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):
        self._items.append(item)

    def addStretch(self, *_):          # API compatibility with box layouts: no-op
        pass

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect, test):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        lines, cur, x = [], [], r.x()
        for it in self._items:
            if it.widget() is not None and it.widget().isHidden():
                continue
            w = it.sizeHint().width()
            if cur and x + w > r.right() + 1:
                lines.append(cur); cur = []; x = r.x()
            cur.append(it); x += w + self._h
        if cur:
            lines.append(cur)
        y = r.y()
        for line in lines:
            lh = max(it.sizeHint().height() for it in line)
            x = r.x()
            if not test:
                for it in line:
                    h = it.sizeHint().height()
                    w = min(it.sizeHint().width(), r.width())
                    it.setGeometry(QRect(QPoint(x, y + (lh - h) // 2), QSize(w, h)))
                    x += w + self._h
            y += lh + self._v
        return (y - self._v if lines else y) - rect.y() + m.bottom()
