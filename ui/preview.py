import time as _time
from collections import deque
import numpy as np
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtCore import QTimer, Qt, Signal
import moderngl

from render.renderer import Renderer
from config.defaults import NUM_BARS, fit_rect
from core.layer import LayerManager
from core.beat_clock import CLOCK


class PreviewWidget(QOpenGLWidget):
    """OpenGL preview driven by a LayerManager composition.

    The MainWindow owns the LayerManager and sets it via set_layer_manager().
    Dragging moves the currently selected layer.
    """

    layer_moved = Signal()   # emitted after a drag so the UI can refresh

    def __init__(self, parent=None):
        super().__init__(parent)
        self._renderer: Renderer | None = None
        self._lm: LayerManager | None = None
        self._bars = np.zeros(NUM_BARS, dtype=np.float32)
        self._pulse = 0.0
        self._bg_image_path: str | None = None
        self._center_image_path: str | None = None
        self._start_time = _time.perf_counter()
        # Live mode: called at paint time → (bars, pulse) from the newest audio
        self._audio_provider = None

        self._aspect: float | None = None       # canvas format, None = whole widget
        self._dragging = False
        self._drag_origin = None        # (mouse_x, mouse_y, layer_x, layer_y)
        self._show_selection = True
        self._pending_release: list[int] = []   # layer ids to free on next paint

        self._target_fps = 60
        self._frame_times: deque[float] = deque(maxlen=240)
        self.render_ms = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)   # coarse timers drift ±5 %
        self._timer.timeout.connect(self.update)
        self._timer.start(self._interval_ms())
        self._paused = False

    # ── Public API ───────────────────────────────────────────────
    def set_layer_manager(self, lm: LayerManager):
        self._lm = lm

    def _canvas_rect(self) -> tuple[int, int, int, int]:
        return fit_rect(max(self.width(), 1), max(self.height(), 1), self._aspect)

    def set_aspect(self, aspect: float | None):
        self._aspect = aspect
        if self._renderer:
            self.makeCurrent()
            self._renderer.resize(*self._canvas_rect()[2:])
            self.doneCurrent()
        self.update()

    def set_paused(self, paused: bool):
        """Stop rendering (e.g. while the output window runs): both views are drawn on
        the GUI thread, so a skipped preview frame is a frame the output can't miss."""
        self._paused = paused
        if paused:
            self._timer.stop()
        else:
            self._timer.start(self._interval_ms())
        self.update()

    def _interval_ms(self) -> int:
        return max(1, int(1000 / self._target_fps))     # floor: never below the target

    def set_target_fps(self, fps: int):
        """Preview frame rate target (60 / 120 / 144). The screen's refresh rate is
        still the ceiling of what is actually displayed."""
        self._target_fps = max(10, int(fps))
        if not self._paused:
            self._timer.start(self._interval_ms())

    @property
    def fps(self) -> float:
        ft = self._frame_times
        if len(ft) < 2 or _time.perf_counter() - ft[-1] > 0.5:
            return 0.0
        n = min(len(ft), int(self._target_fps) + 1)          # ~ last second
        span = ft[-1] - ft[-n]
        return (n - 1) / span if span > 0 else 0.0

    def set_audio_provider(self, provider):
        """provider() -> (bars, pulse), polled every frame; None = file playback feed."""
        self._audio_provider = provider

    def update_audio_data(self, bars: np.ndarray, pulse: float):
        self._bars = bars
        self._pulse = pulse
        if not self._paused:
            self.update()

    # ── GL lifecycle ─────────────────────────────────────────────
    def initializeGL(self):
        self._ctx = moderngl.create_context()
        self._renderer = Renderer(*self._canvas_rect()[2:], ctx=self._ctx)
        if self._bg_image_path:
            self._renderer.load_background(self._bg_image_path)
        if self._center_image_path:
            self._renderer.load_center_image(self._center_image_path)

    def resizeGL(self, w: int, h: int):
        if not hasattr(self, "_ctx") or self._ctx is None:
            return
        if self._renderer:
            self._renderer.resize(*self._canvas_rect()[2:])

    def paintGL(self):
        if not self._renderer or not self._lm:
            return
        if self._paused:
            qt_fbo = self._ctx.detect_framebuffer(self.defaultFramebufferObject())
            qt_fbo.clear(0.06, 0.06, 0.08, 1.0)
            return
        # Free states for removed layers now that the GL context is current
        while self._pending_release:
            self._renderer.release_layer_state(self._pending_release.pop())
        t0 = _time.perf_counter()
        t = t0 - self._start_time
        if self._audio_provider is not None:
            self._bars, self._pulse = self._audio_provider()
        self._renderer.render_composition(self._lm, self._bars, self._pulse, time=t,
                                          beat=CLOCK.now()[1])

        sel = self._lm.selected()
        if sel is not None and self._show_selection:
            self._renderer.draw_selection_outline(sel)

        qt_fbo = self._ctx.detect_framebuffer(self.defaultFramebufferObject())
        r = self.devicePixelRatio()             # the widget's FBO is in device pixels
        size = (max(1, int(self.width() * r)), max(1, int(self.height() * r)))
        self._renderer.present(qt_fbo, size, fit_rect(*size, self._aspect))
        self.render_ms = (_time.perf_counter() - t0) * 1000
        self._frame_times.append(t0)

    # ── Image loading (global bg + center) ───────────────────────
    def preload_images(self, items):
        """Decode + upload preset images ahead of time [(path, 'RGB'|'RGBA')]."""
        if not self._renderer:
            return
        self.makeCurrent()
        for path, mode in items:
            try:
                self._renderer.preload_image(path, mode)
            except Exception:
                pass
        self.doneCurrent()

    def load_background(self, path: str):
        self._bg_image_path = path
        if self._renderer:
            # GL objects belong to this widget's context — with a second GL window
            # open, whatever context happens to be current may be the other one.
            self.makeCurrent()
            self._renderer.load_background(path)
            self.doneCurrent()
        self.update()

    def clear_background(self):
        self._bg_image_path = None
        if self._renderer:
            self.makeCurrent()
            self._renderer.clear_background()
            self.doneCurrent()
        self.update()

    def load_center_image(self, path: str):
        self._center_image_path = path
        if self._renderer:
            self.makeCurrent()
            self._renderer.load_center_image(path)
            self.doneCurrent()
        self.update()

    def clear_center_image(self):
        self._center_image_path = None
        if self._renderer:
            self.makeCurrent()
            self._renderer.clear_center_image()
            self.doneCurrent()
        self.update()

    def release_layer_state(self, layer_id: int):
        self._pending_release.append(layer_id)

    # ── Mouse drag → move selected layer ─────────────────────────
    def mousePressEvent(self, event):
        if not self._lm or self._lm.selected() is None:
            return
        if event.button() == Qt.LeftButton:
            layer = self._lm.selected()
            self._dragging = True
            self._drag_origin = (event.position().x(), event.position().y(),
                                 layer.x, layer.y)

    def mouseMoveEvent(self, event):
        if not self._dragging or not self._lm:
            return
        layer = self._lm.selected()
        if layer is None:
            return
        mx0, my0, lx0, ly0 = self._drag_origin
        dx = event.position().x() - mx0
        dy = event.position().y() - my0
        # Pixel delta → NDC of the canvas (y inverted)
        _, _, cw, ch = self._canvas_rect()
        layer.x = lx0 + 2.0 * dx / cw
        layer.y = ly0 - 2.0 * dy / ch
        self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging:
            self._dragging = False
            self.layer_moved.emit()
