"""Per-slider LFO: the `~` button (green while its LFO runs) and its settings popup.

The popup edits the LFO spec of ONE field of a layer (see core.layer.apply_auto_lfo)
in the units of the slider it belongs to. It knows nothing about the main window: it
reports edits through `changed`, on/off through `toggled` and the "apply to all"
request through `apply_to_all`.
"""
import math

from PySide6.QtCore import Qt, Signal, QPointF, QSize
from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap, QPolygonF, QColor, QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFrame, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from config.defaults import AUTO_BEAT_DIVISIONS

SHAPES = [("sine", "Sinus"), ("tri", "Triangle"), ("saw", "Rampe (tours) : min → max puis reboucle"),
          ("square", "Carré"), ("random", "Aléatoire : une valeur par cycle")]

_ON_STYLE = ("QPushButton { background-color: #2e6b46; color: #d9ffe6;"
             " border: 1px solid #4fae78; border-radius: 3px; font-weight: bold; }")


def _shape_points(shape: str) -> list[tuple[float, float]]:
    """Outline of a waveform in a unit box, y up."""
    if shape == "sine":
        return [(i / 32, 0.5 + 0.5 * math.sin(2 * math.pi * i / 32)) for i in range(33)]
    if shape == "tri":
        return [(0, 0.5), (0.25, 1), (0.75, 0), (1, 0.5)]
    if shape == "saw":
        return [(0, 0), (0.5, 1), (0.5, 0), (1, 1), (1, 0)]
    if shape == "square":
        return [(0, 0), (0, 1), (0.5, 1), (0.5, 0), (1, 0), (1, 1)]
    levels = [0.35, 0.95, 0.1, 0.65]
    pts = []
    for i, v in enumerate(levels):
        pts += [(i / 4, v), ((i + 1) / 4, v)]
    return pts


def shape_icon(shape: str, color: QColor, w: int = 28, h: int = 16) -> QIcon:
    dpr = 2.0
    pm = QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(color, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(2 + x * (w - 4), h - 2 - y * (h - 4))
                              for x, y in _shape_points(shape)]))
    p.end()
    return QIcon(pm)


class LfoButton(QPushButton):
    """`~`: left click opens the settings, right click switches the LFO on / off."""
    open_requested = Signal()
    toggle_requested = Signal()

    def __init__(self):
        super().__init__("~")
        self.setFixedWidth(26)
        self.setToolTip("LFO : clic = réglages, clic droit = marche / arrêt")
        self.clicked.connect(self.open_requested)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self.toggle_requested.emit()
            return
        super().mousePressEvent(ev)

    def set_active(self, on: bool):
        self.setStyleSheet(_ON_STYLE if on else "")


class LfoPopup(QFrame):
    changed = Signal()
    toggled = Signal(bool)
    apply_to_all = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent, Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        self._spec: dict | None = None
        self._lo = self._hi = self._flo = self._fhi = 0.0
        self._busy = False

        v = QVBoxLayout(self)
        self._chk_on = QCheckBox()
        f = self._chk_on.font()
        f.setBold(True)
        self._chk_on.setFont(f)
        self._chk_on.toggled.connect(self._on_toggled)
        v.addWidget(self._chk_on)

        self._body = QWidget()
        form = QFormLayout(self._body)
        form.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self._body)

        shapes = QWidget()
        h = QHBoxLayout(shapes)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self._shapes = QButtonGroup(self)
        color = self.palette().buttonText().color()
        for i, (key, tip) in enumerate(SHAPES):
            b = QToolButton()
            b.setCheckable(True)
            b.setIcon(shape_icon(key, color))
            b.setIconSize(QSize(28, 16))
            b.setToolTip(tip)
            self._shapes.addButton(b, i)
            h.addWidget(b)
        h.addStretch(1)
        self._shapes.idClicked.connect(self._edited)
        form.addRow("Forme", shapes)

        self._min = self._row(form, "Min")
        self._max = self._row(form, "Max")
        self._max[0].setToolTip("Min plus grand que Max = LFO inversé")
        self._speed = self._row(form, "Vitesse (×0.01)", 1, 300)
        self._sync = QCheckBox("Calé sur le tempo")
        self._sync.setToolTip("Un cycle = N temps de l'horloge (fichier, Link ou BPM),\n"
                              "démarre sur le temps 1")
        self._sync.toggled.connect(self._edited)
        form.addRow("", self._sync)
        self._beats = QComboBox()
        for label, beats in AUTO_BEAT_DIVISIONS:
            self._beats.addItem(label, beats)
        self._beats.currentIndexChanged.connect(self._edited)
        form.addRow("Cycle", self._beats)
        self._period = QLabel()
        form.addRow("", self._period)
        self._pause = self._row(form, "Pause (×0.01)", 0, 100)
        self._pause[0].setToolTip("Reste plus longtemps aux extrêmes (sinus et triangle)")

        self._all = QPushButton("Appliquer à tous les LFO du calque")
        self._all.setToolTip("Copie forme, vitesse, tempo et pause sur les autres LFO actifs\n"
                             "(chacun garde son min / max)")
        self._all.clicked.connect(self.apply_to_all)
        v.addWidget(self._all)

    def _row(self, form, label, lo=0, hi=1):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        sl, sb = QSlider(Qt.Horizontal), QSpinBox()
        sl.setMinimumWidth(150)
        sb.setButtonSymbols(QSpinBox.NoButtons)
        sb.setFixedWidth(58)
        for x in (sl, sb):
            x.setRange(lo, hi)
        sl.valueChanged.connect(sb.setValue)
        sb.valueChanged.connect(sl.setValue)
        sl.valueChanged.connect(self._edited)
        h.addWidget(sl)
        h.addWidget(sb)
        form.addRow(label, w)
        return sl, sb

    # ── slider units ↔ field units ──
    def _to_ui(self, v: float) -> int:
        return round(self._lo + (v - self._flo) / (self._fhi - self._flo) * (self._hi - self._lo))

    def _to_field(self, v: int) -> float:
        return self._flo + (v - self._lo) / (self._hi - self._lo) * (self._fhi - self._flo)

    def load(self, title: str, spec: dict, on: bool, slider_range, field_range):
        """Show `spec` (edited in place)."""
        self._busy = True
        self._spec = spec
        self._lo, self._hi = slider_range
        self._flo, self._fhi = field_range
        self._chk_on.setText(f"LFO — {title}")
        self._chk_on.setChecked(on)
        for (sl, sb), key in ((self._min, "min"), (self._max, "max")):
            for x in (sl, sb):
                x.setRange(self._lo, self._hi)
            sl.setValue(self._to_ui(spec[key]))
        self._shapes.button([k for k, _ in SHAPES].index(spec["shape"])).setChecked(True)
        self._speed[0].setValue(round(spec["speed"] * 100))
        self._pause[0].setValue(round(spec["pause"] * 100))
        self._sync.setChecked(spec["sync"])
        i = self._beats.findData(spec["beats"])
        self._beats.setCurrentIndex(i if i >= 0 else 3)
        self._busy = False
        self._refresh()

    def show_beside(self, w: QWidget):
        """To the right of `w`, kept inside its screen."""
        self.adjustSize()
        pos = w.mapToGlobal(w.rect().topRight())
        screen = QGuiApplication.screenAt(pos) or w.screen()
        area = screen.availableGeometry()
        x = min(pos.x() + 6, area.right() - self.width())
        y = min(pos.y(), area.bottom() - self.height())
        self.move(max(area.left(), x), max(area.top(), y))
        self.show()

    def _refresh(self):
        on, s = self._chk_on.isChecked(), self._spec
        self._body.setEnabled(on)
        self._all.setEnabled(on)
        self._speed[0].parentWidget().setEnabled(not s["sync"])
        self._beats.setEnabled(s["sync"])
        self._pause[0].parentWidget().setEnabled(s["shape"] in ("sine", "tri"))
        self._period.setText("" if s["sync"] else
                             f"≈ {math.pi / max(s['speed'], 1e-3):.1f} s par cycle")

    def _on_toggled(self, on: bool):
        if self._busy or self._spec is None:
            return
        self._refresh()
        self.toggled.emit(on)

    def _edited(self, *_):
        if self._busy or self._spec is None:
            return
        s = self._spec
        # Untouched bounds keep their exact stored value (no rounding to slider steps).
        for (sl, _sb), key in ((self._min, "min"), (self._max, "max")):
            if sl.value() != self._to_ui(s[key]):
                s[key] = self._to_field(sl.value())
        if self._speed[0].value() != round(s["speed"] * 100):
            s["speed"] = self._speed[0].value() / 100
        if self._pause[0].value() != round(s["pause"] * 100):
            s["pause"] = self._pause[0].value() / 100
        s["shape"] = SHAPES[self._shapes.checkedId()][0]
        s["sync"] = self._sync.isChecked()
        s["beats"] = float(self._beats.currentData())
        self._refresh()
        self.changed.emit()
