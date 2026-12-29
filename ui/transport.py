"""Transport bar under the preview: buttons, time, clickable waveform, volume."""
import time

import numpy as np
from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QToolButton, QLabel, QSlider, QToolTip,
)

_ENVELOPE_BINS = 1600


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def envelope(mono: np.ndarray, bins: int = _ENVELOPE_BINS) -> np.ndarray:
    """Peak amplitude per bin, normalised to 0..1 (no full-size abs() copy)."""
    n = len(mono) // bins
    if n == 0:
        return np.zeros(bins, dtype=np.float32)
    r = mono[:n * bins].reshape(bins, n)
    peak = np.maximum(r.max(axis=1), -r.min(axis=1))
    top = float(peak.max()) or 1.0
    return (peak / top).astype(np.float32)


class WaveformSeekBar(QWidget):
    """Whole-track waveform: click or drag anywhere to move the playhead."""
    seek_requested = Signal(float)          # seconds

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(36)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self._env: np.ndarray | None = None
        self._duration = 0.0
        self._pos = 0.0
        self._hover_x: int | None = None
        self._dragging = False
        self._last_seek = 0.0
        self._sections: list[tuple[float, float]] = []   # (start s, bpm)
        self._cache: QPixmap | None = None                # waveform, drawn once
        self._cache_key = None

    def set_sections(self, sections):
        """Tempo sections from the analysis: marker + BPM drawn on the waveform."""
        self._sections = list(sections)
        self.update()

    @property
    def dragging(self) -> bool:
        return self._dragging

    def set_audio(self, mono: np.ndarray | None, duration: float):
        self._env = envelope(mono) if mono is not None else None
        self._sections = []
        self._duration = duration
        self._pos = 0.0
        self.update()

    def set_position(self, sec: float):
        if not self._dragging:
            self._pos = sec
            self.update()

    def _sec_at(self, x: float) -> float:
        w = max(1, self.width())
        return min(max(x / w, 0.0), 1.0) * self._duration

    # ── mouse ────────────────────────────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._env is not None and self.isEnabled():
            self._dragging = True
            self._pos = self._sec_at(e.position().x())
            self.seek_requested.emit(self._pos)
            self.update()

    def mouseMoveEvent(self, e):
        x = e.position().x()
        self._hover_x = int(x)
        if self._env is not None:
            QToolTip.showText(e.globalPosition().toPoint(), fmt_time(self._sec_at(x)), self)
        if self._dragging:
            if not (e.buttons() & Qt.LeftButton):          # release was lost
                self.mouseReleaseEvent(e)
                return
            self._pos = self._sec_at(x)
            now = time.perf_counter()
            if now - self._last_seek >= 0.08:              # don't stutter while scrubbing
                self._last_seek = now
                self.seek_requested.emit(self._pos)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._dragging:
            self._dragging = False
            self.seek_requested.emit(self._sec_at(e.position().x()))

    def leaveEvent(self, e):
        self._hover_x = None
        self.update()

    # ── paint ────────────────────────────────────────────────────
    def _bars_pixmap(self, color: QColor) -> QPixmap:
        w, h = self.width(), self.height()
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        mid = h / 2
        n = len(self._env)
        cols = max(1, w // 2)               # one 1-px bar every 2 px
        idx = (np.arange(cols) * n / cols).astype(int)
        for i, a in enumerate(self._env[idx]):
            half = max(1.0, a * (mid - 2))
            p.fillRect(QRectF(i * 2, mid - half, 1.5, half * 2), color)
        p.end()
        return pm

    def paintEvent(self, e):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(24, 24, 28))
        if self._env is None or self._duration <= 0:
            p.setPen(QColor(110, 110, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "Aucun fichier audio")
            return
        # Bars drawn once per size / file (played + rest versions), then only
        # blitted: the position moves 20×/s during playback.
        key = (w, h, self.devicePixelRatioF(), id(self._env))
        if key != self._cache_key:
            self._cache = (self._bars_pixmap(QColor(90, 200, 255)),
                           self._bars_pixmap(QColor(85, 85, 100)))
            self._cache_key = key
        played_x = self._pos / self._duration * w
        played_pm, rest_pm = self._cache
        dpr = self.devicePixelRatioF()
        px = int(played_x * dpr)
        p.drawPixmap(QRectF(0, 0, played_x, h), played_pm, QRectF(0, 0, px, h * dpr))
        p.drawPixmap(QRectF(played_x, 0, w - played_x, h), rest_pm,
                     QRectF(px, 0, w * dpr - px, h * dpr))
        if self._sections:
            f = p.font()
            f.setPointSizeF(max(6.0, f.pointSizeF() * 0.8))
            p.setFont(f)
            for i, (start, bpm) in enumerate(self._sections):
                x = int(start / self._duration * w)
                if i:
                    p.setPen(QPen(QColor(255, 190, 80, 160), 1, Qt.DashLine))
                    p.drawLine(x, 0, x, h)
                p.setPen(QColor(255, 190, 80, 200))
                p.drawText(x + 3, 11, f"{bpm:.1f}")
        if self._hover_x is not None:
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            p.drawLine(self._hover_x, 0, self._hover_x, h)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(int(played_x), 0, int(played_x), h)


class TransportBar(QWidget):
    play_pause = Signal()
    stop = Signal()
    skip = Signal(float)                    # relative seconds
    seek = Signal(float)                    # absolute seconds
    volume_changed = Signal(float)          # 0..1
    mute_toggled = Signal(bool)
    open_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        def btn(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.setMinimumSize(30, 30)
            b.setFocusPolicy(Qt.NoFocus)    # Space must reach the shortcut, not the button
            b.clicked.connect(slot)
            row.addWidget(b)
            return b

        self._b_open = btn("📂", "Ouvrir un fichier audio (Ctrl+O)", self.open_requested.emit)
        self._lbl_file = QLabel("")
        self._lbl_file.setMaximumWidth(180)
        self._lbl_file.setStyleSheet("color: #aaa;")
        row.addWidget(self._lbl_file)
        self._b_start = btn("⏮", "Retour au début (Début)", lambda: self.seek.emit(0.0))
        self._b_back = btn("⏪", "−10 s (Ctrl+←)", lambda: self.skip.emit(-10.0))
        self._b_play = btn("▶", "Lecture / pause (Espace)", self.play_pause.emit)
        f = self._b_play.font()
        f.setPointSizeF(f.pointSizeF() * 1.4)
        self._b_play.setFont(f)
        self._b_fwd = btn("⏩", "+10 s (Ctrl+→)", lambda: self.skip.emit(10.0))
        self._b_stop = btn("⏹", "Stop : pause et retour au début", self.stop.emit)

        self._lbl_time = QLabel("0:00 / 0:00")
        self._lbl_time.setMinimumWidth(110)
        self._lbl_time.setAlignment(Qt.AlignCenter)
        row.addWidget(self._lbl_time)

        self.wave = WaveformSeekBar()
        self.wave.seek_requested.connect(self.seek.emit)
        row.addWidget(self.wave, 1)

        self._b_mute = QToolButton()
        self._b_mute.setText("🔊")
        self._b_mute.setToolTip("Couper le son (M)")
        self._b_mute.setCheckable(True)
        self._b_mute.setAutoRaise(True)
        self._b_mute.setFocusPolicy(Qt.NoFocus)
        self._b_mute.toggled.connect(self._on_mute)
        row.addWidget(self._b_mute)
        self._vol = QSlider(Qt.Horizontal)
        self._vol.setRange(0, 100)
        self._vol.setValue(100)
        self._vol.setFixedWidth(90)
        self._vol.setFocusPolicy(Qt.NoFocus)
        self._vol.setToolTip("Volume")
        self._vol.valueChanged.connect(lambda v: self.volume_changed.emit(v / 100.0))
        row.addWidget(self._vol)

        self._duration = 0.0
        self.set_enabled_audio(False)

    def _on_mute(self, on: bool):
        self._b_mute.setText("🔇" if on else "🔊")
        self.mute_toggled.emit(on)

    def toggle_mute(self):
        self._b_mute.toggle()

    def set_enabled_audio(self, on: bool):
        for w in (self._b_start, self._b_back, self._b_play, self._b_fwd,
                  self._b_stop, self.wave):
            w.setEnabled(on)

    def set_audio(self, mono, duration: float, name: str = ""):
        self._duration = duration
        elided = self._lbl_file.fontMetrics().elidedText(name, Qt.ElideMiddle, 180)
        self._lbl_file.setText(elided)
        self._lbl_file.setToolTip(name)
        self.wave.set_audio(mono, duration)
        self.set_position(0.0)

    def set_playing(self, playing: bool):
        self._b_play.setText("⏸" if playing else "▶")

    def set_position(self, sec: float):
        self.wave.set_position(sec)
        txt = f"{fmt_time(sec)} / {fmt_time(self._duration)}"
        if txt != self._lbl_time.text():
            self._lbl_time.setText(txt)
