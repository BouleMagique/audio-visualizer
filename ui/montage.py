"""Montage editor: presets as clips on the track's waveform, like a video editor.

- Ctrl+wheel zooms around the mouse, wheel scrolls, − / + / Tout buttons.
- Drag a preset from the library (or a .json from the file manager) onto the
  waveform; drag a clip to move it, grab its edges to resize it.
- Snapping (magnet) to the detected beats / bars, clip edges and the playhead;
  hold Shift to place freely.
- Click on the ruler or an empty spot to move the playhead. Del / right click to
  delete; double-click a clip to preview its preset.
"""
from __future__ import annotations

import math
import time
import zlib
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QLineF, QMimeData, QSettings
from PySide6.QtGui import QColor, QPainter, QPen, QDrag, QFontMetrics, QPixmap
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QPushButton,
    QLabel, QScrollBar, QCheckBox, QMenu, QFileDialog, QApplication, QAbstractItemView,
    QToolButton,
)

from core.montage import Montage, Clip, MIN_CLIP_S
from ui.transport import fmt_time

PRESET_MIME = "application/x-av-preset"
_ENV_RATE = 200            # waveform bins per second (fine enough for a deep zoom)
_RULER_H = 28              # two rows: time on top, bar numbers below
_EDGE_PX = 7               # grab zone of a clip edge
_SNAP_PX = 9
_QUANTUM = 4


def clip_color(name: str, alpha: int = 255) -> QColor:
    hue = zlib.crc32(name.encode()) % 360
    c = QColor.fromHsv(hue, 150, 220)
    c.setAlpha(alpha)
    return c


def _fine_envelope(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    step = max(1, int(sr / _ENV_RATE))
    n = len(mono) // step
    if n == 0:
        z = np.zeros(1, dtype=np.float32)
        return z, z
    r = mono[:n * step].reshape(n, step)
    mx, mn = r.max(axis=1), r.min(axis=1)
    top = float(max(mx.max(), -mn.min())) or 1.0
    return (mn / top).astype(np.float32), (mx / top).astype(np.float32)


class MontageView(QWidget):
    seek_requested = Signal(float)
    edited = Signal()
    clip_activated = Signal(object)          # Clip (double-click: preview it)
    view_changed = Signal()

    def __init__(self, montage: Montage, parent=None):
        super().__init__(parent)
        self.montage = montage
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.magnet = True
        self.preset_ok = lambda path: True    # set by the window (validates the json)
        self._mn = self._mx = None
        self._env_rate = float(_ENV_RATE)     # real bins per second (see set_audio)
        self.duration = 0.0
        self._tempo = None
        self.playhead = 0.0
        self.view_start = 0.0
        self.pps = 50.0                       # pixels per second
        self.selected: Clip | None = None
        self._drag = None                     # (mode, clip, grab offset s, moved?)
        self._ghost: tuple[float, float, str] | None = None
        self._hover_t: float | None = None
        self._last_scrub = 0.0
        self._cache: QPixmap | None = None    # everything but playhead / hover / ghost
        self._cache_key = None

    # ── data ─────────────────────────────────────────────────────
    def set_audio(self, mono, sr, duration):
        if mono is None:
            self._mn = self._mx = None
        else:
            self._mn, self._mx = _fine_envelope(mono, sr)
            # Bins hold a whole number of samples: at 44.1 kHz that is 220, not 220.5,
            # so the real rate is 200.45/s. Using 200 made the waveform drift (8 s/h).
            self._env_rate = sr / max(1, int(sr / _ENV_RATE))
        self.duration = duration
        self._tempo = None
        self.playhead = 0.0
        self.selected = None
        self.fit()

    def set_tempo_map(self, tempo_map):
        self._tempo = tempo_map
        self.update()

    def set_playhead(self, t: float, follow: bool = False):
        self.playhead = t
        if follow and self._drag is None and self.duration > 0:
            span = self.width() / self.pps
            if t > self.view_start + span * 0.92 or t < self.view_start:
                self.set_view_start(t - span * 0.1)
        self.update()

    # ── view ─────────────────────────────────────────────────────
    @property
    def min_pps(self) -> float:
        return self.width() / max(self.duration, 1e-3)

    def fit(self):
        self.pps = self.min_pps if self.duration > 0 else 50.0
        self.view_start = 0.0
        self.view_changed.emit()
        self.update()

    def set_view_start(self, s: float):
        span = self.width() / self.pps
        self.view_start = min(max(0.0, s), max(0.0, self.duration - span))
        self.view_changed.emit()
        self.update()

    def zoom(self, factor: float, anchor_x: float | None = None):
        if self.duration <= 0:
            return
        if anchor_x is None:
            anchor_x = self.width() / 2
        t = self.t_at(anchor_x)
        self.pps = min(max(self.pps * factor, self.min_pps), 4000.0)
        self.set_view_start(t - anchor_x / self.pps)

    def resizeEvent(self, e):
        if self.pps < self.min_pps or abs(self.pps - e.oldSize().width() / max(self.duration, 1e-3)) < 1e-6:
            self.pps = self.min_pps                     # stay "fit" when it was fit
        self.set_view_start(self.view_start)

    def t_at(self, x: float) -> float:
        return self.view_start + x / self.pps

    def x_at(self, t: float) -> float:
        return (t - self.view_start) * self.pps

    # ── beat grid ────────────────────────────────────────────────
    def _beats_in(self, t0: float, t1: float):
        """[(time, beat number)] of the detected beats in [t0, t1]."""
        tm = self._tempo
        if tm is None:
            return []
        out = []
        secs = tm.sections
        for i, s in enumerate(secs):
            a = max(t0, s.start)
            b = min(t1, secs[i + 1].start if i + 1 < len(secs) else t1)
            if b <= a:
                continue
            n0, n1 = math.ceil(s.beat_at(a)), math.floor(s.beat_at(b))
            if n1 - n0 > 20000:
                continue
            for n in range(n0, n1 + 1):
                out.append((s.anchor_t + (n - s.anchor_beat) * 60.0 / s.bpm, n))
        return out

    def _beat_px(self, t: float) -> float:
        bpm = self._tempo.bpm_at(t) if self._tempo else 120.0
        return 60.0 / bpm * self.pps

    # ── snapping ─────────────────────────────────────────────────
    def snap(self, t: float, ignore: Clip | None = None) -> float:
        if not self.magnet or QApplication.keyboardModifiers() & Qt.ShiftModifier:
            return t
        thr = _SNAP_PX / self.pps
        cands = [0.0, self.duration, self.playhead]
        for c in self.montage.clips:
            if c is not ignore:
                cands += [c.start, c.end]
        if self._tempo is not None:
            bars_only = self._beat_px(t) < _SNAP_PX * 1.5
            for bt, n in self._beats_in(t - thr * 4, t + thr * 4):
                if not bars_only or n % _QUANTUM == 0:
                    cands.append(bt)
        best = min(cands, key=lambda c: abs(c - t))
        return best if abs(best - t) <= thr else t

    # ── hit test ─────────────────────────────────────────────────
    def _hit(self, x: float, y: float):
        if y < _RULER_H:
            return ("ruler", None)
        for c in reversed(self.montage.clips):
            x0, x1 = self.x_at(c.start), self.x_at(c.end)
            if x0 - 2 <= x <= x1 + 2:
                if x1 - x0 > 2 * _EDGE_PX + 4:
                    if abs(x - x0) <= _EDGE_PX:
                        return ("left", c)
                    if abs(x - x1) <= _EDGE_PX:
                        return ("right", c)
                elif x >= x1 - 3:
                    return ("right", c)
                return ("move", c)
        return ("empty", None)

    # ── mouse ────────────────────────────────────────────────────
    def mousePressEvent(self, e):
        if self.duration <= 0:
            return
        x, y = e.position().x(), e.position().y()
        kind, clip = self._hit(x, y)
        if e.button() == Qt.RightButton:
            if clip is not None:
                self.selected = clip
                self.update()
                self._context_menu(clip, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        t = self.t_at(x)
        if kind in ("ruler", "empty"):
            self.selected = None
            self._drag = ("seek", None, 0.0, False)
            self.seek_requested.emit(min(max(t, 0.0), self.duration))
        else:
            self.selected = clip
            self._drag = (kind, clip, t - clip.start, False)
        self.update()

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        t = self.t_at(x)
        self._hover_t = t
        if self._drag is None:
            kind, _ = self._hit(x, y)
            self.setCursor({"left": Qt.SizeHorCursor, "right": Qt.SizeHorCursor,
                            "move": Qt.OpenHandCursor}.get(kind, Qt.IBeamCursor))
            self.update()
            return
        if not (e.buttons() & Qt.LeftButton):           # release was lost: end the drag
            self.mouseReleaseEvent(e)
            return
        mode, clip, off, _ = self._drag
        if mode == "seek":
            self._scrub(t)
            return
        lo, hi = self.montage.neighbours(clip)
        hi = min(hi, self.duration)
        if mode == "move":
            self.setCursor(Qt.ClosedHandCursor)
            length = clip.length
            raw = t - off
            s1 = self.snap(raw, clip)
            s2 = self.snap(raw + length, clip) - length
            start = s1 if abs(s1 - raw) <= abs(s2 - raw) else s2
            start = min(max(start, lo), hi - length)
            clip.start, clip.end = start, start + length
        elif mode == "left":
            clip.start = min(max(self.snap(t, clip), lo), clip.end - MIN_CLIP_S)
        elif mode == "right":
            clip.end = max(min(self.snap(t, clip), hi), clip.start + MIN_CLIP_S)
        self._drag = (mode, clip, off, True)
        self.update()

    def _scrub(self, t: float, final: bool = False):
        """Playhead follows the mouse at once; the sound is moved at most every
        80 ms while dragging (one seek per pixel made it stutter), and exactly on
        release."""
        t = min(max(t, 0.0), self.duration)
        self.playhead = t
        now = time.perf_counter()
        if final or now - self._last_scrub >= 0.08:
            self._last_scrub = now
            self.seek_requested.emit(t)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            mode, clip, _, moved = self._drag
            self._drag = None
            if mode == "seek":
                self._scrub(self.t_at(e.position().x()), final=True)
            if moved:
                self.montage.sort()
                self.edited.emit()
        self.update()

    def mouseDoubleClickEvent(self, e):
        kind, clip = self._hit(e.position().x(), e.position().y())
        if clip is not None:
            self.seek_requested.emit(clip.start)
            self.clip_activated.emit(clip)

    def leaveEvent(self, e):
        self._hover_t = None
        self.update()

    def wheelEvent(self, e):
        d = e.angleDelta()
        if e.modifiers() & Qt.ControlModifier:
            self.zoom(1.25 ** (d.y() / 120.0), e.position().x())
        else:
            step = d.x() if abs(d.x()) > abs(d.y()) else d.y()
            self.set_view_start(self.view_start - step / 120.0 * 80.0 / self.pps)
        e.accept()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected is not None:
            self.delete_clip(self.selected)
            return
        super().keyPressEvent(e)

    # ── clip actions ─────────────────────────────────────────────
    def delete_clip(self, clip: Clip):
        if clip in self.montage.clips:
            self.montage.clips.remove(clip)
            if self.selected is clip:
                self.selected = None
            self.edited.emit()
            self.update()

    def duplicate_clip(self, clip: Clip):
        _, hi = self.montage.neighbours(clip)
        hi = min(hi, self.duration)
        if hi - clip.end < MIN_CLIP_S:
            return
        new = Clip(clip.preset, clip.end, min(clip.end + clip.length, hi))
        self.montage.clips.append(new)
        self.montage.sort()
        self.selected = new
        self.edited.emit()
        self.update()

    def _context_menu(self, clip: Clip, pos):
        m = QMenu(self)
        a_prev = m.addAction("Prévisualiser")
        a_dup = m.addAction("Dupliquer à la suite")
        a_rep = m.addAction("Remplacer le preset…")
        m.addSeparator()
        a_del = m.addAction("Supprimer")
        act = m.exec(pos)
        if act is a_prev:
            self.clip_activated.emit(clip)
        elif act is a_dup:
            self.duplicate_clip(clip)
        elif act is a_rep:
            path, _ = QFileDialog.getOpenFileName(self, "Preset", "", "Preset JSON (*.json)")
            if path and self.preset_ok(path):
                clip.preset = path
                self.edited.emit()
                self.update()
        elif act is a_del:
            self.delete_clip(clip)

    # ── drag & drop of presets ───────────────────────────────────
    @staticmethod
    def _drop_path(md: QMimeData) -> str | None:
        if md.hasFormat(PRESET_MIME):
            return bytes(md.data(PRESET_MIME)).decode()
        for u in md.urls():
            if u.isLocalFile() and u.toLocalFile().lower().endswith(".json"):
                return u.toLocalFile()
        return None

    def default_length(self, t: float) -> float:
        if self._tempo is not None:
            return 8 * _QUANTUM * 60.0 / self._tempo.bpm_at(t)      # 8 bars
        return 16.0

    def _ghost_at(self, x: float, path: str):
        t = self.snap(self.t_at(x))
        lo, hi = self.montage.free_span(t)
        hi = min(hi, self.duration)
        if hi - t < MIN_CLIP_S or self.duration <= 0:
            return None
        return (t, min(t + self.default_length(t), hi), path)

    def dragEnterEvent(self, e):
        if self._drop_path(e.mimeData()) and self.duration > 0:
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        path = self._drop_path(e.mimeData())
        self._ghost = self._ghost_at(e.position().x(), path) if path else None
        if self._ghost:
            e.acceptProposedAction()
        else:
            e.ignore()
        self.update()

    def dragLeaveEvent(self, e):
        self._ghost = None
        self.update()

    def dropEvent(self, e):
        path = self._drop_path(e.mimeData())
        g = self._ghost_at(e.position().x(), path) if path else None
        self._ghost = None
        if g and self.preset_ok(path):
            clip = Clip(path, g[0], g[1])
            self.montage.clips.append(clip)
            self.montage.sort()
            self.selected = clip
            e.acceptProposedAction()
            self.edited.emit()
        self.update()

    # ── paint ────────────────────────────────────────────────────
    def _static_key(self):
        return (self.width(), self.height(), self.devicePixelRatioF(), self.view_start,
                self.pps, id(self._tempo), id(self._mx), id(self.selected), self.duration,
                tuple((id(c), c.start, c.end, c.preset) for c in self.montage.clips))

    def paintEvent(self, e):
        # The waveform + grid + clips only change on edit / zoom / scroll: they are
        # drawn once into a pixmap, and playback only repaints the playhead on top.
        key = self._static_key()
        if self._cache is None or key != self._cache_key:
            dpr = self.devicePixelRatioF()
            pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            pm.setDevicePixelRatio(dpr)
            sp = QPainter(pm)
            self._paint_static(sp)
            sp.end()
            self._cache, self._cache_key = pm, key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self.duration <= 0 or self._mn is None:
            return
        w, h = self.width(), self.height()
        top, bot = _RULER_H, h
        play_x = self.x_at(self.playhead)
        if play_x > 0:                                    # played part: light tint
            p.fillRect(QRectF(0, top, min(play_x, w), bot - top), QColor(90, 200, 255, 28))
        if self._ghost:
            gs, ge, path = self._ghost
            r = QRectF(self.x_at(gs), top + 1, self.x_at(ge) - self.x_at(gs), bot - top - 2)
            p.setPen(QPen(QColor(255, 255, 255), 1, Qt.DashLine))
            p.setBrush(clip_color(Path(path).stem, 70))
            p.drawRoundedRect(r, 3, 3)
        if self._hover_t is not None and self._drag is None:
            hx = self.x_at(self._hover_t)
            p.setPen(QColor(255, 255, 255, 50))
            p.drawLine(QLineF(hx, 0, hx, h))
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(QLineF(play_x, 0, play_x, h))
        p.setBrush(QColor(255, 255, 255))
        p.setPen(Qt.NoPen)
        p.drawPolygon([QPointF(play_x - 5, 0), QPointF(play_x + 5, 0), QPointF(play_x, 7)])

    def _paint_static(self, p: QPainter):
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(20, 20, 24))
        p.fillRect(0, 0, w, _RULER_H, QColor(34, 34, 40))
        if self.duration <= 0 or self._mn is None:
            p.setPen(QColor(110, 110, 120))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Ouvre un son (📂) puis glisse des presets ici")
            return
        t0, t1 = self.view_start, self.t_at(w)
        top, bot = _RULER_H, h
        mid = (top + bot) / 2
        amp = (bot - top) / 2 - 3
        small = p.font()
        small.setPointSizeF(max(6.5, small.pointSizeF() * 0.8))
        p.setFont(small)

        # beat / bar grid + bar numbers
        if self._tempo is not None:
            beat_px = self._beat_px((t0 + t1) / 2)
            bar_px = beat_px * _QUANTUM
            label_every = 1
            while bar_px * label_every < 42:
                label_every *= 2
            for bt, n in self._beats_in(t0, t1):
                x = self.x_at(bt)
                is_bar = n % _QUANTUM == 0
                if is_bar and bar_px >= 5:
                    p.setPen(QColor(255, 255, 255, 38 if (n // _QUANTUM) % label_every else 70))
                    p.drawLine(QLineF(x, top, x, bot))
                    if (n // _QUANTUM) % label_every == 0:
                        p.setPen(QColor(255, 190, 80, 190))
                        p.drawText(QPointF(x + 2, _RULER_H - 3), str(n // _QUANTUM + 1))
                elif not is_bar and beat_px >= 9:
                    p.setPen(QColor(255, 255, 255, 16))
                    p.drawLine(QLineF(x, top, x, bot))
        # time labels
        steps = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200]
        step = next((s for s in steps if s * self.pps >= 80), 1800)
        p.setPen(QColor(150, 150, 160))
        tt = math.floor(t0 / step) * step
        while tt <= t1:
            x = self.x_at(tt)
            p.drawLine(QLineF(x, 0, x, 13))
            lab = fmt_time(tt) if step >= 1 else f"{fmt_time(tt)}.{int(round(tt * 10)) % 10}"
            p.drawText(QPointF(x + 3, 11), lab)
            tt += step

        # waveform: min/max per pixel column
        xs = np.arange(w + 1)
        idx = np.clip(((t0 + xs / self.pps) * self._env_rate).astype(np.int64), 0, len(self._mx) - 1)
        starts = idx[:-1]
        mx = np.maximum.reduceat(self._mx[:idx[-1] + 1], starts)
        mn = np.minimum.reduceat(self._mn[:idx[-1] + 1], starts)
        mx[np.diff(idx) <= 0] = self._mx[starts[np.diff(idx) <= 0]]
        mn[np.diff(idx) <= 0] = self._mn[starts[np.diff(idx) <= 0]]
        valid = (t0 + xs[:-1] / self.pps) <= self.duration
        lines = [QLineF(x, mid - mx[x] * amp, x, mid - mn[x] * amp + 1)
                 for x in np.nonzero(valid)[0]]
        p.setPen(QColor(120, 150, 175))
        p.drawLines(lines)

        # clips
        fm = QFontMetrics(p.font())
        for c in self.montage.clips:
            x0, x1 = self.x_at(c.start), self.x_at(c.end)
            if x1 < 0 or x0 > w:
                continue
            r = QRectF(x0, top + 1, max(2.0, x1 - x0), bot - top - 2)
            p.setPen(Qt.NoPen)
            p.setBrush(clip_color(c.name, 95))
            p.drawRoundedRect(r, 3, 3)
            sel = c is self.selected
            p.setPen(QPen(QColor(255, 255, 255) if sel else clip_color(c.name), 2 if sel else 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, 3, 3)
            p.fillRect(QRectF(x0, top + 1, max(2.0, x1 - x0), 14), clip_color(c.name, 200))
            if x1 - x0 > 20:
                p.setPen(QColor(15, 15, 20))
                txt = fm.elidedText(c.name, Qt.ElideRight, int(x1 - x0) - 6)
                p.drawText(QPointF(max(x0, 0) + 3, top + 12), txt)
            if sel and x1 - x0 > 2 * _EDGE_PX + 4:        # edge handles
                p.fillRect(QRectF(x0, mid - 10, 3, 20), QColor(255, 255, 255, 200))
                p.fillRect(QRectF(x1 - 3, mid - 10, 3, 20), QColor(255, 255, 255, 200))


class PresetLibrary(QListWidget):
    """Presets ready to be dragged onto the montage (remembered between sessions)."""
    preview_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setToolTip("Glisse un preset sur la forme d'onde · double-clic : prévisualiser")
        self.itemDoubleClicked.connect(
            lambda it: self.preview_requested.emit(it.data(Qt.UserRole)))
        for p in QSettings().value("montage/library", [], type=list) or []:
            if Path(p).exists():
                self._add_item(p)

    def _add_item(self, path: str):
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == path:
                return
        it = QListWidgetItem(Path(path).stem)
        it.setData(Qt.UserRole, path)
        it.setToolTip(path)
        it.setForeground(clip_color(Path(path).stem))
        self.addItem(it)

    def add_paths(self, paths):
        for p in paths:
            self._add_item(p)
        self._save()

    def remove_selected(self):
        for it in self.selectedItems():
            self.takeItem(self.row(it))
        self._save()

    def _save(self):
        QSettings().setValue("montage/library",
                             [self.item(i).data(Qt.UserRole) for i in range(self.count())])

    def startDrag(self, actions):
        it = self.currentItem()
        if it is None:
            return
        md = QMimeData()
        md.setData(PRESET_MIME, it.data(Qt.UserRole).encode())
        drag = QDrag(self)
        drag.setMimeData(md)
        drag.exec(Qt.CopyAction)


class MontagePanel(QWidget):
    """Library on the left, toolbar + waveform montage + scrollbar on the right."""

    def __init__(self, montage: Montage, parent=None):
        super().__init__(parent)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        left = QVBoxLayout()
        left.setSpacing(3)
        left.addWidget(QLabel("Presets"))
        self.library = PresetLibrary()
        self.library.setMaximumWidth(190)
        left.addWidget(self.library, 1)
        lb = QHBoxLayout()
        self.btn_add = QPushButton("+ Ajouter…")
        self.btn_remove = QPushButton("−")
        self.btn_remove.setFixedWidth(28)
        self.btn_remove.setToolTip("Retirer de la bibliothèque")
        self.btn_remove.clicked.connect(self.library.remove_selected)
        lb.addWidget(self.btn_add, 1)
        lb.addWidget(self.btn_remove)
        left.addLayout(lb)
        root.addLayout(left)

        right = QVBoxLayout()
        right.setSpacing(3)
        bar = QHBoxLayout()

        def tb(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            bar.addWidget(b)
            return b

        self.view = MontageView(montage)
        tb("−", "Dézoomer (Ctrl+molette)", lambda: self.view.zoom(1 / 1.5))
        tb("+", "Zoomer (Ctrl+molette)", lambda: self.view.zoom(1.5))
        tb("Tout", "Voir tout le morceau", self.view.fit)
        self.chk_magnet = QCheckBox("Magnétisme")
        self.chk_magnet.setChecked(True)
        self.chk_magnet.setFocusPolicy(Qt.NoFocus)
        self.chk_magnet.setToolTip("Coller aux temps / mesures détectés, aux bords des blocs\n"
                                   "et à la tête de lecture (Maj : placement libre)")
        self.chk_magnet.toggled.connect(lambda on: setattr(self.view, "magnet", on))
        bar.addWidget(self.chk_magnet)
        self.chk_follow = QCheckBox("Suivre la lecture")
        self.chk_follow.setChecked(True)
        self.chk_follow.setFocusPolicy(Qt.NoFocus)
        bar.addWidget(self.chk_follow)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet("color: #999;")
        bar.addWidget(self.lbl, 1)
        self.btn_clear = QPushButton("Vider")
        self.btn_open = QPushButton("Ouvrir…")
        self.btn_save = QPushButton("Sauver…")
        for b in (self.btn_clear, self.btn_open, self.btn_save):
            b.setFocusPolicy(Qt.NoFocus)
            bar.addWidget(b)
        right.addLayout(bar)
        right.addWidget(self.view, 1)
        self.scroll = QScrollBar(Qt.Horizontal)
        self.scroll.valueChanged.connect(self._on_scroll)
        right.addWidget(self.scroll)
        root.addLayout(right, 1)
        self.view.view_changed.connect(self._sync_scroll)
        self._syncing = False

    def _sync_scroll(self):
        v = self.view
        span = v.width() / v.pps
        self._syncing = True
        self.scroll.setRange(0, max(0, int((v.duration - span) * 100)))
        self.scroll.setPageStep(max(1, int(span * 100)))
        self.scroll.setValue(int(v.view_start * 100))
        self._syncing = False

    def _on_scroll(self, val: int):
        if not self._syncing:
            self.view.set_view_start(val / 100.0)
