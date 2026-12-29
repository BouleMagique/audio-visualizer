"""Preset timeline strip (under the preview).

Blocks = (preset, length in beats — shown in bars when whole), drawn with a width proportional to their length.
  * clic            : select           * glisser   : reorder
  * double-clic     : jump to it on the next bar
  * clic droit      : length (temps / mesures / autre) / duplicate / delete / jump      * Suppr : delete
The widget only edits the Sequence and draws the playhead; the transport logic
(beat clock, applying presets) lives in the main window.
"""
from __future__ import annotations

import time as _time

from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics
from PySide6.QtWidgets import QWidget, QMenu, QSizePolicy, QInputDialog

from core.beat_clock import QUANTUM
from core.sequence import Sequence, Position, BAR_CHOICES, BEAT_CHOICES

_MIN_BEAT_PX = 3
_PAD = 4
_DRAG_PX = 6


class TimelineStrip(QWidget):
    changed = Signal()              # the sequence was edited
    jump_requested = Signal(int)    # go to block i on the next bar

    def __init__(self, seq: Sequence, parent=None):
        super().__init__(parent)
        self.seq = seq
        self.selected: int | None = None
        self._pos: Position | None = None
        self._pending: int | None = None
        self._last_paint = 0.0
        self._press_x: float | None = None
        self._drag_from: int | None = None
        self._drop_at: int | None = None
        self.setMinimumHeight(54)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(True)

    # ── Geometry ────────────────────────────────────────────────
    def _beat_px(self) -> float:
        total = max(self.seq.total_beats, 1)
        return max(_MIN_BEAT_PX, (self.width() - 2 * _PAD) / total)

    def _rects(self) -> list[QRectF]:
        px, x = self._beat_px(), float(_PAD)
        out = []
        for b in self.seq.blocks:
            w = b.beats * px
            out.append(QRectF(x, _PAD, w - 2, self.height() - 2 * _PAD))
            x += w
        return out

    def _index_at(self, x: float) -> int | None:
        for i, r in enumerate(self._rects()):
            if r.left() <= x <= r.right() + 2:
                return i
        return None

    def _insert_index(self, x: float) -> int:
        for i, r in enumerate(self._rects()):
            if x < r.center().x():
                return i
        return len(self.seq.blocks)

    # ── State from the main window ──────────────────────────────
    def set_position(self, pos: Position | None, pending: int | None) -> None:
        # Called every 5 ms by the sequence timer, and `frac` changes on every call:
        # repainting each time cost ~150 repaints/s, and every widget repaint makes Qt
        # recompose the whole window, GL preview included (big FPS drops on laptops).
        # Repaint when the block / beat / pending jump changes, else ≤ 30 times/s.
        key = lambda q: None if q is None else (q.index, q.beat, q.ended)
        if pos is None and self._pos is None and pending == self._pending:
            return
        now = _time.perf_counter()
        changed = key(pos) != key(self._pos) or pending != self._pending
        self._pos, self._pending = pos, pending
        if changed or now - self._last_paint >= 1 / 30:
            self._last_paint = now
            self.update()

    # ── Painting ────────────────────────────────────────────────
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(24, 24, 30))
        if not self.seq.blocks:
            p.setPen(QColor(140, 140, 150))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Timeline vide — « + Preset… » pour ajouter un bloc")
            return
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        fm = QFontMetrics(f)
        cur = self._pos.index if self._pos else None
        for i, (b, r) in enumerate(zip(self.seq.blocks, self._rects())):
            hue = (i * 47) % 360
            base = QColor.fromHsv(hue, 130 if i == cur else 90, 120 if i == cur else 80)
            p.setPen(Qt.NoPen)
            p.setBrush(base)
            p.drawRoundedRect(r, 4, 4)
            if i == cur and self._pos is not None:          # progress inside the block
                done = QRectF(r.left(), r.top(), r.width() * self._pos.block_progress(b.beats),
                              r.height())
                p.setBrush(QColor(255, 255, 255, 40))
                p.drawRoundedRect(done, 4, 4)
                x = done.right()
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            if i == self._pending:
                p.setPen(QPen(QColor(255, 220, 90), 2, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 4, 4)
            if i == self.selected:
                p.setPen(QPen(QColor(120, 190, 255), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 4, 4)
            p.setPen(QColor(235, 235, 240))
            text_r = r.adjusted(5, 2, -4, -2)
            name = fm.elidedText(b.name, Qt.ElideRight, int(text_r.width()))
            p.drawText(text_r, Qt.AlignLeft | Qt.AlignTop, name)
            p.setPen(QColor(200, 200, 210))
            p.drawText(text_r, Qt.AlignLeft | Qt.AlignBottom,
                       fm.elidedText(b.length_label, Qt.ElideRight, int(text_r.width())))
        if self._drop_at is not None:                       # reorder insertion marker
            rects = self._rects()
            x = (rects[self._drop_at].left() - 1 if self._drop_at < len(rects)
                 else rects[-1].right() + 1)
            p.setPen(QPen(QColor(255, 220, 90), 3))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))

    # ── Mouse / keyboard ────────────────────────────────────────
    def mousePressEvent(self, ev):
        i = self._index_at(ev.position().x())
        self.selected = i
        if ev.button() == Qt.LeftButton and i is not None:
            self._press_x, self._drag_from = ev.position().x(), i
        self.update()

    def mouseMoveEvent(self, ev):
        if self._drag_from is None or self._press_x is None:
            return
        if abs(ev.position().x() - self._press_x) > _DRAG_PX:
            self._drop_at = self._insert_index(ev.position().x())
            self.update()

    def mouseReleaseEvent(self, ev):
        src, dst = self._drag_from, self._drop_at
        self._drag_from = self._drop_at = self._press_x = None
        if src is not None and dst is not None and dst not in (src, src + 1):
            blk = self.seq.blocks.pop(src)
            dst = dst - 1 if dst > src else dst
            self.seq.blocks.insert(dst, blk)
            self.selected = dst
            self.changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, ev):
        i = self._index_at(ev.position().x())
        if i is not None:
            self.jump_requested.emit(i)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected is not None:
            self.remove(self.selected)
        else:
            super().keyPressEvent(ev)

    def contextMenuEvent(self, ev):
        i = self._index_at(ev.pos().x())
        if i is None:
            return
        self.selected = i
        self.update()
        b = self.seq.blocks[i]
        m = QMenu(self)
        q = int(QUANTUM)
        dur = m.addMenu(f"Durée ({b.length_label})")
        by_bar = dur.addMenu("En mesures")
        for n in BAR_CHOICES:
            a = by_bar.addAction(f"{n} mesure{'s' if n > 1 else ''}")
            a.setCheckable(True)
            a.setChecked(n * q == b.beats)
            a.triggered.connect(lambda _=False, n=n: self.set_beats(i, n * q))
        by_beat = dur.addMenu("En temps")
        for n in BEAT_CHOICES:
            a = by_beat.addAction(f"{n} temps")
            a.setCheckable(True)
            a.setChecked(n == b.beats)
            a.triggered.connect(lambda _=False, n=n: self.set_beats(i, n))
        dur.addAction("Autre (en temps)…", lambda: self._ask_beats(i))
        m.addAction("Sauter ici (prochaine mesure)", lambda: self.jump_requested.emit(i))
        m.addAction("Dupliquer", lambda: self.duplicate(i))
        m.addSeparator()
        m.addAction("Supprimer", lambda: self.remove(i))
        m.exec(ev.globalPos())

    # ── Edits ───────────────────────────────────────────────────
    def _ask_beats(self, i: int) -> None:
        n, ok = QInputDialog.getInt(self, "Durée du bloc", "Nombre de temps (4 = 1 mesure) :",
                                    self.seq.blocks[i].beats, 1, 1024)
        if ok:
            self.set_beats(i, n)

    def set_beats(self, i: int, n: int) -> None:
        self.seq.blocks[i].beats = max(1, int(n))
        self.changed.emit()
        self.update()

    def duplicate(self, i: int) -> None:
        from core.sequence import Block
        b = self.seq.blocks[i]
        self.seq.blocks.insert(i + 1, Block(b.preset, b.beats))
        self.selected = i + 1
        self.changed.emit()
        self.update()

    def remove(self, i: int) -> None:
        del self.seq.blocks[i]
        if self.selected is not None and self.selected >= len(self.seq.blocks):
            self.selected = len(self.seq.blocks) - 1 if self.seq.blocks else None
        self.changed.emit()
        self.update()
