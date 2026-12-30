import math
import random
import re
import moderngl
import numpy as np
from collections import deque
from pathlib import Path
from PIL import Image
from render.images import open_image
from config.defaults import (
    CIRCLE_RADIUS_RATIO, BAR_WIDTH, PALETTES, SENSITIVITY,
    FREQ_MIN, FREQ_MAX, CORE_WHITE, CORE_CUSTOM, HIST_DT, HIST_ROWS,
)
from config.beat_modes import BEAT_MODES, SRC_KICK, SRC_NONE
from core.react import AudioReact, BeatPhase
from core.voyage import Voyage, load_paths
from core.layer import Layer, BGLayer, LayerManager, BLEND_ADDITIVE, apply_auto_lfo
from render.modes import HaloSineMode, FlatSineMode
from core.fft import SPEC_FREQS


SHADER_DIR = Path(__file__).parent / "shaders"
_DEFAULT_PALETTE = list(PALETTES.values())[0]

_BASS_HIST_N  = 64    # history frames
_BASS_HIST_W  = 256   # history width (modes 5/7 read the low third of the bars)
_BARS_MAX     = 512   # u_bars_tex width = max bars per layer
_HIST_LEVELS  = 512   # u_hist columns: bars, then band levels, then spline values
_HIST_SPLINE  = 520
_HIST_W       = 776
_BASS2_DECAY  = 0.93  # EMA decay for Halo Bass 2 (bidirectional smooth)
_SPLINE_MAX   = 256   # max control points for modes 6/9 (UI caps halo_n_points at 256)


def _load_shader(name: str) -> str:
    """Shader source, `#include "file"` lines expanded."""
    text = (SHADER_DIR / name).read_text(encoding="utf-8")
    return re.sub(r'^#include "(.+)"$', lambda m: _load_shader(m[1]), text, flags=re.M)


def _band_gain_curve(freqs: np.ndarray, layer: Layer) -> np.ndarray:
    """Effect gain at each frequency: low / mid / high gains joined by short fades."""
    def step(limit):
        if layer.band_fade <= 0.0:
            return (freqs >= limit).astype(np.float32)
        x = np.log2(np.maximum(freqs, 1.0) / limit) / (2 * layer.band_fade) + 0.5
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    lo = max(float(layer.band_lo_hz), 1.0)
    hi = max(float(layer.band_hi_hz), lo)
    g = layer.band_gain_low + (layer.band_gain_mid - layer.band_gain_low) * step(lo)
    return (g + (layer.band_gain_high - g) * step(hi)).astype(np.float32)


class DelayHistory:
    """The last ~2 s of what a layer draws from, resampled on a fixed time grid: a
    delay is the same at any frame rate, in the preview and in the export."""

    def __init__(self, ctx: moderngl.Context):
        self.tex = ctx.texture((_HIST_W, HIST_ROWS), 1, dtype="f4")
        self.key = None             # layout of the rows (bar / point count)
        self.head = 0               # grid index of the newest row
        self.t = 0.0                # position (rows) and values of the last push
        self.row = np.zeros(_HIST_W, dtype="f4")

    def push(self, time: float, row: np.ndarray, key) -> None:
        t = time / HIST_DT
        if key != self.key or t < self.t:                # new layout, or clock reset
            self.key, self.head = key, math.floor(t)
            self.tex.write(np.tile(row, (HIST_ROWS, 1)).tobytes())
        else:
            head = math.floor(t)
            for g in range(max(self.head + 1, head - HIST_ROWS + 1), head + 1):
                k = (g - self.t) / max(t - self.t, 1e-9)
                self.tex.write((self.row + (row - self.row) * k).astype("f4").tobytes(),
                               viewport=(0, g % HIST_ROWS, _HIST_W, 1))
            self.head = head
        self.t, self.row = t, row


class LayerState:
    """Per-layer mutable render state: audio history, spline analysis, FBO.

    History textures are canvas-size-independent (256×64) so they survive a
    canvas resize; only the layer FBO is recreated.
    """

    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        self.prev_bass: float = 0.0
        self.kick_accum: float = 0.0
        self.kick_bass_buf: deque | None = None
        self.kick_cooldown: int = 0
        self.kick_bg_ema: float = 0.0

        # Mode 10 shockwaves: ring buffer of spawn times (seconds) + adaptive
        # bass-onset detector (independent of the Tunnel kick settings, so it
        # fires reliably on sustained techno).
        self.shock_times = np.full(8, -100.0, dtype="f4")
        self.shock_ptr: int = 0
        self.shock_avg: float = 0.0       # slow-tracking background pulse level
        self.shock_armed: bool = True     # hysteresis gate — one wave per kick
        self.shock_cooldown: int = 0

        # Alien Eye v2 (mode 14): CPU saccade (gaze) + blink state machines.
        self.eye_seeded = False
        self.eye_last_t = 0.0
        self.eye_gx = 0.0
        self.eye_gy = 0.0
        self.eye_tx = 0.0
        self.eye_ty = 0.0
        self.eye_next_saccade = 0.0
        self.eye_blink_amt = 0.0
        self.eye_blink_state = 0     # 0 idle, 1 closing, 2 opening
        self.eye_blink_clock = 0.0
        self.eye_next_blink = 0.0
        self.eye_double_queued = False

        self.delay: DelayHistory | None = None      # created on first use

        # Tempo-driven modes (17+)
        self.react = AudioReact()
        self.phase = BeatPhase()
        self.voyage = Voyage()

        self.bass_smooth2 = np.zeros(_BASS_HIST_W, dtype=np.float32)
        self.bass_history  = np.zeros((_BASS_HIST_N, _BASS_HIST_W), dtype=np.float32)
        self.bass_history2 = np.zeros((_BASS_HIST_N, _BASS_HIST_W), dtype=np.float32)

        self.bass_hist_tex = ctx.texture(
            (_BASS_HIST_W, _BASS_HIST_N), 1, self.bass_history.tobytes(), dtype='f4')
        self.bass_hist_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bass_hist_tex.repeat_x = False
        self.bass_hist_tex.repeat_y = False

        self.bass_hist2_tex = ctx.texture(
            (_BASS_HIST_W, _BASS_HIST_N), 1, self.bass_history2.tobytes(), dtype='f4')
        self.bass_hist2_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bass_hist2_tex.repeat_x = False
        self.bass_hist2_tex.repeat_y = False

        self.halo_sine = HaloSineMode()
        # Halo Peaks (mode 16) state
        self.pk_curve: np.ndarray | None = None
        self.pk_tracks: list = []
        self.pk_gpeak: float = -60.0
        self.pk_t: float = 0.0
        self.flat_sine = FlatSineMode()
        # Spline control values for modes 6/9 (u_spline_tex), read with texelFetch
        self.spline = np.zeros(_SPLINE_MAX, dtype='f4')
        self.spline_tex = ctx.texture((_SPLINE_MAX, 1), 1, dtype='f4')

        self.fbo: moderngl.Framebuffer | None = None
        self.resize(width, height)

    def resize(self, width: int, height: int) -> None:
        if self.fbo:
            if self.fbo.size == (width, height):
                return
            self.fbo.color_attachments[0].release()
            self.fbo.release()
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture((width, height), 4)])   # RGBA: layer alpha

    def release(self) -> None:
        if self.delay:
            self.delay.tex.release()
        self.bass_hist_tex.release()
        self.bass_hist2_tex.release()
        self.spline_tex.release()
        if self.fbo:
            self.fbo.color_attachments[0].release()
            self.fbo.release()
            self.fbo = None


class Renderer:
    def __init__(self, width: int, height: int, ctx: moderngl.Context = None):
        self.width = width
        self.height = height
        self._bg_texture: moderngl.Texture | None = None
        self._tex_cache: dict = {}                  # (path, mode) -> (texture, aspect)
        self._bg_img_aspect: float = 1.0
        self._center_aspect: float = 1.0
        self._center_texture: moderngl.Texture | None = None

        if ctx is None:
            self.ctx = moderngl.create_standalone_context()
            self._owns_ctx = True
        else:
            self.ctx = ctx
            self._owns_ctx = False

        self._states: dict[int, LayerState] = {}

        self._build_programs()
        self._build_quad()
        self._bars_tex = self.ctx.texture((_BARS_MAX, 1), 1, dtype="f4")
        self.fbo: moderngl.Framebuffer | None = None
        self.resize(width, height)

    # ── Setup ────────────────────────────────────────────────────
    def _build_programs(self):
        self.prog = self.ctx.program(
            vertex_shader=_load_shader("radial.vert"),
            fragment_shader=_load_shader("radial.frag"),
        )
        self.beat_progs = {
            mode: self.ctx.program(vertex_shader=_load_shader("radial.vert"),
                                   fragment_shader=_load_shader(m.shader))
            for mode, m in BEAT_MODES.items()}
        paths = load_paths()
        self.path_tex = self.ctx.texture((paths.shape[1], paths.shape[0]), 2, paths.tobytes(), dtype="f4")
        self.path_tex.repeat_x = True
        self.path_tex.repeat_y = False
        self.voyage_paths = paths
        self.composite_prog = self.ctx.program(
            vertex_shader=_load_shader("composite.vert"),
            fragment_shader=_load_shader("composite.frag"),
        )
        self.bg_prog = self.ctx.program(
            vertex_shader=_load_shader("radial.vert"),
            fragment_shader=_load_shader("bg.frag"),
        )
        self.present_prog = self.ctx.program(
            vertex_shader=_load_shader("radial.vert").replace("v_uv0", "v_uv"),
            fragment_shader=(
                "#version 330 core\n"
                "in vec2 v_uv;\n"
                "out vec4 fragColor;\n"
                "uniform sampler2D u_tex;\n"
                "void main() { fragColor = vec4(texture(u_tex, v_uv).rgb, 1.0); }\n"
            ),
        )
        self.line_prog = self.ctx.program(
            vertex_shader=_load_shader("composite.vert"),
            fragment_shader=(
                "#version 330 core\n"
                "out vec4 fragColor;\n"
                "uniform vec3 u_color;\n"
                "void main() { fragColor = vec4(u_color, 1.0); }\n"
            ),
        )

    def _build_quad(self):
        vertices = np.array([
            -1.0, -1.0,
             1.0, -1.0,
            -1.0,  1.0,
             1.0,  1.0,
        ], dtype="f4")
        self.vbo = self.ctx.buffer(vertices)
        self.vao           = self.ctx.simple_vertex_array(self.prog, self.vbo, "in_position")
        self.beat_vaos = {mode: self.ctx.simple_vertex_array(p, self.vbo, "in_position")
                          for mode, p in self.beat_progs.items()}
        self.composite_vao = self.ctx.simple_vertex_array(self.composite_prog, self.vbo, "in_position")
        self.bg_vao        = self.ctx.simple_vertex_array(self.bg_prog, self.vbo, "in_position")

        self.present_vao   = self.ctx.simple_vertex_array(self.present_prog, self.vbo, "in_position")

        # Line-loop quad (CCW order) for the selection outline
        line_verts = np.array([
            -1.0, -1.0,  1.0, -1.0,  1.0, 1.0,  -1.0, 1.0,
        ], dtype="f4")
        self.line_vbo = self.ctx.buffer(line_verts)
        self.line_vao = self.ctx.simple_vertex_array(self.line_prog, self.line_vbo, "in_position")

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        if self.fbo:
            self.fbo.color_attachments[0].release()
            self.fbo.release()
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture((width, height), 3)])
        for st in self._states.values():
            st.resize(width, height)

    def _state_for(self, layer_id: int) -> LayerState:
        st = self._states.get(layer_id)
        if st is None:
            st = LayerState(self.ctx, self.width, self.height)
            self._states[layer_id] = st
        return st

    def release_layer_state(self, layer_id: int) -> None:
        st = self._states.pop(layer_id, None)
        if st:
            st.release()

    # ── Image management (global bg + center) ────────────────────
    _TEX_CACHE_MAX = 8

    def _image_texture(self, path: str, mode: str):
        """(texture, aspect) for an image file, kept in a small cache: a timeline that
        alternates presets must not re-decode + re-upload a PNG on every downbeat."""
        key = (path, mode)
        hit = self._tex_cache.pop(key, None)
        if hit is None:
            img = open_image(path, mode).transpose(Image.FLIP_TOP_BOTTOM)
            tex = self.ctx.texture(img.size, len(mode), img.tobytes())
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            hit = (tex, img.size[0] / max(img.size[1], 1))
        self._tex_cache[key] = hit                  # most recent last
        while len(self._tex_cache) > self._TEX_CACHE_MAX:
            old_key = next(iter(self._tex_cache))
            old = self._tex_cache.pop(old_key)
            old_tex = old[0]
            if old_tex is not self._bg_texture and old_tex is not self._center_texture:
                old_tex.release()
            else:                                   # in use: keep it, evict later
                self._tex_cache[old_key] = old
                break
        return hit

    def preload_image(self, path: str, mode: str) -> None:
        """Warm the cache without changing what is displayed."""
        if (path, mode) not in self._tex_cache and len(self._tex_cache) < self._TEX_CACHE_MAX:
            self._image_texture(path, mode)

    def load_background(self, path: str) -> None:
        self._bg_texture, self._bg_img_aspect = self._image_texture(path, "RGB")

    def clear_background(self) -> None:
        self._bg_texture = None                     # stays cached

    def load_center_image(self, path: str) -> None:
        self._center_texture, self._center_aspect = self._image_texture(path, "RGBA")

    def clear_center_image(self) -> None:
        self._center_texture = None

    # ── Composition pipeline ─────────────────────────────────────
    def render_composition(self, lm: LayerManager, bars: np.ndarray, pulse: float,
                           time: float = 0.0, beat: float | None = None) -> None:
        """`beat` = position in the music (beats, from core.beat_clock) used by
        tempo-synced LFOs. None → synced LFOs fall back to their free speed."""
        self._beat = beat
        self.fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._render_bg(lm.bg, pulse, time)
        for layer in lm.active_layers():
            st = self._state_for(layer.id)
            self._render_layer(st, layer, bars, pulse, time)
            self._composite(st, layer)

    def _render_bg(self, bg: BGLayer, pulse: float, time: float) -> None:
        apply_auto_lfo(bg, time, self._beat)
        if not bg.visible:
            return                              # the canvas is already black
        self.fbo.use()
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        has_img = 1 if (bg.image_path and self._bg_texture) else 0
        if has_img:
            self._bg_texture.use(location=0)
            self.bg_prog["u_tex"].value = 0
        self.bg_prog["u_has_image"].value     = has_img
        self.bg_prog["u_opacity"].value       = float(bg.opacity)
        self.bg_prog["u_img_aspect"].value    = float(self._bg_img_aspect)
        self.bg_prog["u_canvas_aspect"].value = float(self.width / self.height)
        zoom = 1.0 + (pulse * bg.zoom_intensity * 0.10 if bg.zoom_reactive else 0.0)
        self.bg_prog["u_zoom"].value = float(zoom)
        self.bg_prog["u_fit"].value = int(bg.fit)
        self.bg_prog["u_offset"].value = (float(bg.x), float(bg.y))
        self.bg_prog["u_scale"].value = float(bg.scale)
        self.bg_prog["u_hue"].value = float(bg.hue)
        self.bg_vao.render(moderngl.TRIANGLE_STRIP)

    def _composite(self, st: LayerState, layer: Layer) -> None:
        self.fbo.use()
        self.ctx.enable(moderngl.BLEND)
        # Layer textures are premultiplied (rendered over black) with a coverage
        # alpha (1 everywhere except modes that emit one, e.g. Halo Peaks).
        if layer.blend_mode == BLEND_ADDITIVE:
            self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        else:
            self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        st.fbo.color_attachments[0].use(location=0)
        self.composite_prog["u_tex"].value     = 0
        self.composite_prog["u_offset"].value  = (float(layer.x), float(layer.y))
        self.composite_prog["u_scale"].value   = float(layer.scale)
        self.composite_prog["u_opacity"].value = float(layer.opacity)
        self.composite_vao.render(moderngl.TRIANGLE_STRIP)

    # ── Single-layer viz render (into st.fbo, on black) ──────────
    def _render_layer(self, st: LayerState, layer: Layer,
                      bars: np.ndarray, pulse: float, time: float) -> None:
        # Auto-LFO: sweep flagged fields for this frame (drives preview AND export).
        apply_auto_lfo(layer, time, getattr(self, "_beat", None))

        spec_db = getattr(bars, "spec_db", None)
        freqs = getattr(bars, "bar_freqs", None)
        if freqs is None:                   # plain array: assume the default log scale
            freqs = np.geomspace(FREQ_MIN, FREQ_MAX, len(bars))

        # Mute: the layer keeps running (time, LFO, live shockwaves) but hears
        # silence → no bars, no pulse, no kicks.
        if layer.muted:
            bars = np.zeros_like(bars)
            pulse = 0.0
            spec_db = None

        if layer.mode in BEAT_MODES:
            self._render_beat_mode(st, layer, spec_db, pulse, time)
            return
        st.resize(self.width, self.height)      # a beat mode may have left it smaller

        palette = layer.palette if layer.palette else _DEFAULT_PALETTE
        viz_type = layer.mode

        # Resample shared FFT bars to this layer's bar count
        if layer.num_bars != len(bars) and len(bars) > 1:
            xs = np.linspace(0, len(bars) - 1, layer.num_bars)
            lbars = np.interp(xs, np.arange(len(bars)), bars).astype(np.float32)
            freqs = np.exp(np.interp(xs, np.arange(len(bars)), np.log(freqs)))
        else:
            lbars = bars

        # Per-band effect gains, by the real FREQUENCY of each bar (whatever share of
        # the bars the bass split gives to each band) — reaches EVERY mode. Never
        # touches the played-back audio (separate sounddevice path).
        raw_bars = lbars
        gl_, gm_, gh_ = layer.band_gain_low, layer.band_gain_mid, layer.band_gain_high
        if gl_ != 1.0 or gm_ != 1.0 or gh_ != 1.0:
            lbars = np.asarray(lbars) * _band_gain_curve(freqs, layer)
            if spec_db is not None:         # Halo Peaks reads the fine dB spectrum
                spec_db = spec_db + 20.0 * np.log10(
                    np.maximum(_band_gain_curve(SPEC_FREQS, layer), 1e-10))

        st.fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        # one full-screen pass, written as-is (rgb + coverage alpha)
        self.ctx.disable(moderngl.BLEND)
        # Layer transparency: Halo Sine / Peaks emit their exact shape coverage
        # (so dark silhouettes work), every other mode uses black = transparent.
        if not layer.transparent:
            self.prog["u_out_alpha"].value = 0
        else:
            self.prog["u_out_alpha"].value = 1 if viz_type in (6, 16) else 2

        bar_data = np.zeros(_BARS_MAX, dtype="f4")
        n = min(len(lbars), _BARS_MAX)
        bar_data[:n] = lbars[:n]
        nh = min(n, _BASS_HIST_W)

        # Visual layers never draw the bg image; render on pure black for clean additive
        self.prog["u_has_bg"].value = 0
        self.prog["u_force_black_bg"].value = 1
        self.prog["u_bg_pulse_enabled"].value = 0
        self.prog["u_bg_pulse_intensity"].value = 0.0

        if self._center_texture:
            self._center_texture.use(location=1)
            self.prog["u_center_texture"].value = 1
            self.prog["u_has_center"].value = 1
            self.prog["u_ctr_aspect"].value = float(self._center_aspect)
            self.prog["u_ctr_fit"].value = int(layer.center_fit)
            self.prog["u_ctr_offset"].value = (float(layer.center_x), float(layer.center_y))
            self.prog["u_ctr_zoom"].value = float(layer.center_zoom)
        else:
            self.prog["u_has_center"].value = 0

        for i, rgb in enumerate(palette):
            self.prog[f"u_pal{i}"].value = tuple(rgb)

        self.prog["u_num_bars"].value = int(layer.num_bars)
        self._bars_tex.write(bar_data.tobytes())
        self._bars_tex.use(location=5)
        self.prog["u_bars_tex"].value = 5
        self.prog["u_pulse"].value = float(pulse)
        self.prog["u_pulse_intensity"].value = float(layer.pulse_intensity)
        self.prog["u_max_bar_height"].value = float(layer.max_bar_height)
        self.prog["u_circle_radius"].value = float(CIRCLE_RADIUS_RATIO)
        self.prog["u_bar_width"].value = float(BAR_WIDTH)
        self.prog["u_aspect"].value = float(self.width / self.height)
        self.prog["u_sensitivity"].value = float(layer.sensitivity)
        # Halo Peaks reuses the Halo Sine drawing (only the curve differs)
        self.prog["u_viz_type"].value = 6 if viz_type == 16 else int(viz_type)
        self.prog["u_rotation"].value = float(layer.rotation)
        self.prog["u_symmetry"].value = int(layer.symmetry)
        self.prog["u_polar"].value = float(layer.polar)
        self.prog["u_polar_reps"].value = int(layer.polar_reps)
        self.prog["u_polar_log"].value = int(layer.polar_log)
        self.prog["u_polar_kick"].value = float(layer.polar_kick)
        self.prog["u_polar_angle"].value = float(layer.polar_rot)
        self.prog["u_mirror"].value = int(layer.mirror)
        self.prog["u_pal_mode"].value = int(layer.pal_mode)
        self.prog["u_halo_r_base"].value = float(layer.halo_r_base)
        # Flat Sine only for now: the other modes are drawn for the visible frame.
        self.prog["u_view_zoom"].value = (max(float(layer.view_zoom), 0.05)
                                          if viz_type == 9 else 1.0)
        self.prog["u_core_color"].value = (tuple(layer.core_color)
                                           if layer.core_mode == CORE_CUSTOM else (1.0, 1.0, 1.0))
        self.prog["u_core_mix"].value = (float(layer.core_mix)
                                         if layer.core_mode in (CORE_WHITE, CORE_CUSTOM) else 0.0)
        self.prog["u_flash_enabled"].value = int(layer.flash)
        self.prog["u_flash_intensity"].value = float(layer.flash_intensity)

        # Nuclear Shockwave (mode 10) params
        self.prog["u_nuke_speed"].value = float(layer.nuke_speed)
        self.prog["u_nuke_life"].value = float(layer.nuke_life)
        self.prog["u_nuke_width"].value = float(layer.nuke_width)
        self.prog["u_nuke_flash"].value = float(layer.nuke_flash)
        self.prog["u_nuke_bg"].value = float(layer.nuke_bg)

        # Void Pull (mode 11) params
        self.prog["u_void_speed"].value = float(layer.void_speed)
        self.prog["u_void_pull"].value = float(layer.void_pull)
        self.prog["u_void_rays"].value = float(layer.void_rays)
        self.prog["u_void_arms"].value = int(layer.void_arms)

        # Psytrance modes (12-15) params
        self.prog["u_psy_speed"].value = float(layer.psy_speed)
        self.prog["u_psy_sat"].value = float(layer.psy_sat)
        self.prog["u_hue"].value = float(layer.hue)
        self.prog["u_myc_growth"].value = float(layer.myc_growth)
        self.prog["u_myc_density"].value = float(layer.myc_density)
        self.prog["u_myc_warp"].value = float(layer.myc_warp)
        self.prog["u_myc_branch"].value = float(layer.myc_branch)
        self.prog["u_myc_spore"].value = float(layer.myc_spore)
        self.prog["u_jul_zoom"].value = float(layer.jul_zoom)
        self.prog["u_jul_breathe"].value = float(layer.jul_breathe)
        self.prog["u_jul_glow"].value = float(layer.jul_glow)
        self.prog["u_jul_rotate"].value = float(layer.jul_rotate)
        self.prog["u_jul_morph"].value = float(layer.jul_morph)
        self.prog["u_jul_invert"].value = int(layer.jul_invert)
        # Alien Eye v2: advance the CPU saccade + blink state (only for mode 14).
        gx, gy, blink_amt = (self._update_eye(st, layer, time)
                             if viz_type == 14 else (0.0, 0.0, 0.0))
        self.prog["u_eye_pupil"].value = float(layer.eye_pupil)
        self.prog["u_eye_iris"].value = float(layer.eye_iris)
        self.prog["u_eye_crypts"].value = float(layer.eye_crypts)
        self.prog["u_eye_undul"].value = float(layer.eye_undul)
        self.prog["u_eye_warp"].value = float(layer.eye_warp)
        self.prog["u_eye_slit"].value = float(layer.eye_slit)
        self.prog["u_eye_dilate"].value = float(layer.eye_dilate)
        self.prog["u_eye_gaze"].value = (float(gx), float(gy))
        self.prog["u_eye_blink_amt"].value = float(blink_amt)
        self.prog["u_eye_fx_veins"].value = int(layer.eye_fx_veins)
        self.prog["u_eye_fx_noise"].value = int(layer.eye_fx_noise)
        self.prog["u_eye_fx_eyes"].value = int(layer.eye_fx_eyes)
        self.prog["u_eye_fx_holo"].value = int(layer.eye_fx_holo)
        self.prog["u_swp_scale"].value = float(layer.swp_scale)
        self.prog["u_swp_mutate"].value = float(layer.swp_mutate)
        self.prog["u_swp_turing"].value = float(layer.swp_turing)
        self.prog["u_swp_glow"].value = float(layer.swp_glow)
        self.prog["u_swp_flow"].value = float(layer.swp_flow)

        # Lissajous / Halo animation uniforms
        bar_slice = lbars[:n]
        total_energy = float(bar_slice.sum()) + 1e-6
        centroid = float(np.sum(bar_slice * np.arange(n)) / total_energy) / max(n, 1)
        lissa_energy = float(np.clip(bar_slice.mean() * layer.sensitivity * 1.5 + 0.15, 0.1, 0.85))
        self.prog["u_time"].value = float(time)
        self.prog["u_lissa_a"].value = 1.0 + centroid * 2.0
        self.prog["u_lissa_b"].value = 1.0 + (1.0 - centroid) * 2.0
        self.prog["u_lissa_energy"].value = lissa_energy

        # Bass waterfall history (mode 5)
        st.bass_history = np.roll(st.bass_history, 1, axis=0)
        st.bass_history[0, :nh] = lbars[:nh]
        st.bass_hist_tex.write(st.bass_history.tobytes())
        st.bass_hist_tex.use(location=2)
        self.prog["u_bass_history"].value = 2

        # Bass history 2 (mode 7) — bidirectional EMA
        st.bass_smooth2[:nh] = (st.bass_smooth2[:nh] * _BASS2_DECAY
                                + lbars[:nh] * (1.0 - _BASS2_DECAY))
        st.bass_history2 = np.roll(st.bass_history2, 1, axis=0)
        st.bass_history2[0, :nh] = st.bass_smooth2[:nh]
        st.bass_hist2_tex.write(st.bass_history2.tobytes())
        st.bass_hist2_tex.use(location=3)
        self.prog["u_bass_history2"].value = 3

        # Audio band decomposition + kick detection (Tunnel Arcade)
        self._update_kick(st, layer, lbars, time, pulse, raw_bars, freqs)

        # Spline modes: CPU analysis → control values, drawn by the shader
        if viz_type in (6, 9):
            self._update_spline(st, layer, lbars)
        elif viz_type == 16:
            self._update_peaks(st, layer, spec_db, time)
        self._update_delay(st, layer, bar_data, time)

        self.vao.render(moderngl.TRIANGLE_STRIP)

    def _render_beat_mode(self, st: LayerState, layer: Layer, spec_db, pulse: float,
                          time: float) -> None:
        """Modes 17+: their own shader, moved by the tempo and by the sound sources
        chosen for each effect (config.beat_modes)."""
        mode = BEAT_MODES[layer.mode]
        prog = self.beat_progs[layer.mode]
        beat = getattr(self, "_beat", None)
        if beat is None:
            beat = time * 2.0                   # no clock: 120 BPM
        phase = st.phase.update(time, beat, float(layer.beat_speed))
        levels = st.react.update(
            time, spec_db, beat, layer.band_lo_hz, layer.band_hi_hz,
            (layer.band_gain_low, layer.band_gain_mid, layer.band_gain_high),
            layer.react_release / 1000.0)
        levels[SRC_NONE] = 0.0

        def put(name, value):
            if name in prog:                    # the compiler drops unused uniforms
                prog[name].value = value

        # Heavy pictures are drawn smaller; compositing stretches the texture back.
        scale = next((getattr(layer, p.field) for p in mode.params if p.field.endswith("_res")), 1.0)
        st.resize(max(16, round(self.width * scale)), max(16, round(self.height * scale)))

        for p in mode.params:
            put("u_" + p.field, getattr(layer, p.field))
        for r in mode.reacts:
            put("u_" + r.field, float(levels[getattr(layer, r.field + "_src")]
                                      * getattr(layer, r.field + "_amt") * layer.sensitivity))
        own = layer.palette_name == "Défaut" or not layer.palette
        put("u_pal", [tuple(c) for c in (mode.palette if own else layer.palette)])
        put("u_own_pal", int(own))
        if "u_path" in prog:                    # Voyage fractal: the camera
            v = st.voyage
            v.update(phase, layer.voy_speed, layer.voy_morph_speed)
            put("u_m", v.constants(layer.voy_morph + float(
                levels[layer.voy_r_morph_src] * layer.voy_r_morph_amt * layer.sensitivity)))
            cam = v.camera(self.voyage_paths[layer.voy_world], layer.voy_speed, layer.voy_jolt, layer.voy_look)
            for name, value in zip(("u_ro", "u_right", "u_up", "u_front"), cam):
                put(name, tuple(value))
            self.path_tex.use(location=7)
            put("u_path", 7)
        put("u_beat", float(phase % 64.0))
        put("u_time", float(time))
        put("u_kick_accum", float(min(levels[SRC_KICK], 1.0)))
        put("u_aspect", float(self.width / self.height))
        put("u_res_y", float(st.fbo.size[1]))
        put("u_rotation", float(layer.rotation))
        put("u_hue", float(layer.hue))
        put("u_symmetry", int(layer.symmetry))
        put("u_polar", float(layer.polar))
        put("u_polar_reps", int(layer.polar_reps))
        put("u_polar_log", int(layer.polar_log))
        put("u_polar_kick", float(layer.polar_kick))
        put("u_polar_angle", float(layer.polar_rot))
        put("u_transparent", int(layer.transparent))
        put("u_flash", float(np.clip(pulse * layer.pulse_intensity * layer.flash_intensity, 0.0, 0.92))
            if layer.flash else 0.0)

        st.fbo.use()
        self.ctx.disable(moderngl.BLEND)
        self.beat_vaos[layer.mode].render(moderngl.TRIANGLE_STRIP)

    def _update_delay(self, st: LayerState, layer: Layer, bar_data: np.ndarray,
                      time: float) -> None:
        # Halo Bass 1 / 2 are already a picture of the past: no delay there.
        on = layer.mode not in (5, 7) and bool(layer.delay_ms or layer.delay_radial_ms)
        self.prog["u_delay_on"].value = int(on)
        self.prog["u_hist"].value = 6
        if not on:
            return
        if st.delay is None:
            st.delay = DelayHistory(self.ctx)
        row = np.zeros(_HIST_W, dtype="f4")
        row[:_BARS_MAX] = bar_data
        row[_HIST_LEVELS:_HIST_LEVELS + 5] = [
            self.prog[u].value for u in ("u_bass", "u_mid", "u_high", "u_kick", "u_kick_accum")]
        points = 0
        if layer.mode in (6, 9, 16):
            points = self.prog["u_spline_n"].value
            row[_HIST_SPLINE:] = st.spline
        st.delay.push(time, row, (layer.mode, layer.num_bars, points))
        st.delay.tex.use(location=6)
        self.prog["u_delay_mode"].value = int(layer.delay_mode)
        self.prog["u_delay"].value = float(layer.delay_ms) / 1000.0 / HIST_DT
        self.prog["u_delay_radial"].value = float(layer.delay_radial_ms) / 1000.0 / HIST_DT
        self.prog["u_hist_now"].value = float(st.delay.t % HIST_ROWS)
        self.prog["u_hist_age"].value = float(st.delay.t - st.delay.head)

    def _update_eye(self, st: LayerState, layer: Layer, time: float) -> tuple:
        """Advance Alien Eye v2 saccade (gaze) + blink state machines.

        A real eye fixates then jumps: the gaze target changes at random hold
        intervals and the current gaze eases toward it fast. Blink is a short
        closing→opening state machine fired at random intervals (sometimes double).
        Returns (gaze_x, gaze_y, blink_amount).
        """
        if not st.eye_seeded:
            st.eye_seeded = True
            st.eye_last_t = time
            st.eye_next_saccade = time
            st.eye_next_blink = time + 1.5
            return st.eye_gx, st.eye_gy, st.eye_blink_amt

        dt = time - st.eye_last_t
        st.eye_last_t = time
        if dt < 0.0:
            dt = 0.0
        elif dt > 0.05:
            dt = 0.05

        # ── Saccade ──
        scan_spd = max(layer.eye_scan_speed, 0.1)
        if time > st.eye_next_saccade:
            a = random.random() * 6.28318
            rad = random.random() * layer.eye_scan_amp
            st.eye_tx = math.cos(a) * rad
            st.eye_ty = math.sin(a) * rad * 0.7      # less vertical amplitude
            st.eye_next_saccade = time + (0.3 + random.random() * 0.8) / scan_spd
        k = 1.0 - 0.001 ** (dt * scan_spd * 6.0)
        st.eye_gx += (st.eye_tx - st.eye_gx) * k
        st.eye_gy += (st.eye_ty - st.eye_gy) * k

        # ── Blink ── (0 open, 1 shut) — short snap; ~1 in 8 is a double blink
        blink = layer.eye_blink
        CLOSE_DUR, OPEN_DUR = 0.06, 0.09
        if blink <= 0.0:
            st.eye_blink_amt = 0.0
        elif st.eye_blink_state == 0:               # idle
            if time > st.eye_next_blink:
                st.eye_blink_state = 1
                st.eye_blink_clock = 0.0
                st.eye_double_queued = random.random() < 0.12
        elif st.eye_blink_state == 1:               # closing
            st.eye_blink_clock += dt
            st.eye_blink_amt = min(1.0, st.eye_blink_clock / CLOSE_DUR)
            if st.eye_blink_clock >= CLOSE_DUR:
                st.eye_blink_state = 2
                st.eye_blink_clock = 0.0
        elif st.eye_blink_state == 2:               # opening
            st.eye_blink_clock += dt
            st.eye_blink_amt = max(0.0, 1.0 - st.eye_blink_clock / OPEN_DUR)
            if st.eye_blink_clock >= OPEN_DUR:
                st.eye_blink_amt = 0.0
                if st.eye_double_queued:
                    st.eye_double_queued = False
                    st.eye_blink_state = 1
                    st.eye_blink_clock = 0.0
                else:
                    st.eye_blink_state = 0
                    st.eye_next_blink = time + (1.5 + random.random() * 3.5) / max(blink, 0.1)

        return st.eye_gx, st.eye_gy, st.eye_blink_amt

    def _update_kick(self, st: LayerState, layer: Layer, bars: np.ndarray,
                     time: float, pulse: float,
                     raw: np.ndarray, freqs: np.ndarray) -> None:
        n_used = min(len(bars), layer.num_bars)
        bar_sl = bars[:n_used] if n_used > 0 else np.zeros(1, dtype="f4")
        # Same band limits (Hz) as the gains: a band whose gain is 0 is really silent.
        fr, raw = freqs[:n_used], np.asarray(raw)[:n_used]
        n_bass = max(1, int(np.searchsorted(fr, layer.band_lo_hz)))
        n_mid  = max(n_bass + 1, int(np.searchsorted(fr, layer.band_hi_hz)))

        def level(sl, gain):
            return float(sl.mean()) * gain if len(sl) else 0.0
        bass_v = level(raw[:n_bass], layer.band_gain_low)
        mid_v  = level(raw[n_bass:n_mid], layer.band_gain_mid)
        high_v = level(raw[n_mid:], layer.band_gain_high)

        i_lo = max(0, int(n_used * layer.tunnel_kick_freq_lo / 100.0))
        i_hi = max(i_lo + 1, int(n_used * layer.tunnel_kick_freq_hi / 100.0))
        band = bar_sl[i_lo:i_hi] if i_hi <= n_used else bar_sl[i_lo:]
        band_energy = float(band.max()) if len(band) > 0 else 0.0

        sens = layer.tunnel_kick_sensitivity
        thr  = layer.tunnel_kick_threshold
        mode = layer.tunnel_kick_mode

        if mode == 1:
            if st.kick_bass_buf is None:
                st.kick_bass_buf = deque(maxlen=90)
            st.kick_bass_buf.append(bass_v)
            if st.kick_cooldown > 0:
                st.kick_cooldown -= 1
            rolling_max = max(st.kick_bass_buf) if st.kick_bass_buf else 1e-6
            if bass_v >= rolling_max * 0.75 and st.kick_cooldown == 0 and rolling_max > 1e-4:
                kick_n = float(np.clip(bass_v / max(rolling_max, 1e-6) * sens, 0.0, 1.0))
                st.kick_cooldown = 15
            else:
                kick_n = 0.0
        elif mode == 2:
            bg_alpha = 0.03
            st.kick_bg_ema = st.kick_bg_ema * (1.0 - bg_alpha) + band_energy * bg_alpha
            if st.kick_cooldown > 0:
                st.kick_cooldown -= 1
            ratio = band_energy / max(st.kick_bg_ema, 1e-5)
            if ratio >= thr and st.kick_cooldown == 0:
                kick_n = float(np.clip((ratio / max(thr, 1e-3) - 1.0) * sens, 0.0, 1.0))
                st.kick_cooldown = layer.tunnel_kick_cooldown
            else:
                kick_n = 0.0
        elif mode == 3:
            if st.kick_cooldown > 0:
                st.kick_cooldown -= 1
            if band_energy >= thr and st.kick_cooldown == 0:
                kick_n = float(np.clip(band_energy * sens, 0.0, 1.0))
                st.kick_cooldown = layer.tunnel_kick_cooldown
            else:
                kick_n = 0.0
        else:
            kick_n = float(np.clip((bass_v - st.prev_bass * 1.3) * 4.0 * sens, 0.0, 1.0))

        st.prev_bass = bass_v
        st.kick_accum = max(kick_n, st.kick_accum * 0.88)

        # Mode 10: spawn exactly one shockwave per kick. Adaptive onset on the
        # FFT pulse (sub-bass envelope) with hysteresis: the detector arms when
        # pulse falls back near its slow-tracking average, then fires once when it
        # rises a margin above that average. The slow-release pulse tail can't
        # re-trigger because the gate stays disarmed until pulse drops again.
        st.shock_avg = st.shock_avg * 0.96 + pulse * 0.04
        margin = layer.nuke_kick_threshold        # margin above background level
        hi = st.shock_avg + margin
        lo = st.shock_avg + margin * 0.4
        if st.shock_cooldown > 0:
            st.shock_cooldown -= 1
        if not st.shock_armed and pulse < lo:
            st.shock_armed = True
        if st.shock_armed and pulse > hi and pulse > 0.05 and st.shock_cooldown == 0:
            st.shock_times[st.shock_ptr] = float(time)
            st.shock_ptr = (st.shock_ptr + 1) % len(st.shock_times)
            st.shock_armed = False
            st.shock_cooldown = 6                  # safety floor (~0.1 s)

        self.prog["u_bass"].value = bass_v
        self.prog["u_mid"].value = mid_v
        self.prog["u_high"].value = high_v
        self.prog["u_kick"].value = kick_n
        self.prog["u_kick_accum"].value = float(st.kick_accum)
        self.prog["u_shock_times"].value = tuple(st.shock_times.tolist())
        self.prog["u_tunnel_sides"].value = int(layer.tunnel_sides)
        self.prog["u_tunnel_rings"].value = int(layer.tunnel_rings)
        self.prog["u_tunnel_speed"].value = float(layer.tunnel_speed)
        self.prog["u_tunnel_kick_zoom"].value = float(layer.tunnel_kick_zoom)
        self.prog["u_tunnel_chroma"].value = float(layer.tunnel_chroma)
        self.prog["u_tunnel_bass_speed"].value = float(layer.tunnel_bass_speed)

    def _update_peaks(self, st: LayerState, layer: Layer, spec_db, time: float) -> None:
        """Halo Peaks: isolated Gaussian bumps on a round halo, one per dominant peak.

        Peaks are TRACKED across frames instead of re-picked from scratch: each
        candidate is matched to the nearest existing bump, whose position then
        glides toward it (short time constant) → bumps stay whole and slide along
        the rim instead of popping in/out at slightly different spots. Hysteresis
        on the cut-off (on/off thresholds) and a threshold that follows the song's
        slow peak (not each frame's max) stop flicker without adding trail.
        """
        dt = time - st.pk_t
        dt = 1.0 / 60.0 if (dt < 0.0 or dt > 0.25) else dt
        st.pk_t = time
        fmin, fmax = sorted((float(layer.peak_freq_min), float(layer.peak_freq_max)))
        sel = (SPEC_FREQS >= fmin) & (SPEC_FREQS <= max(fmax, fmin * 1.5))
        npts = int(sel.sum())
        if st.pk_curve is None or len(st.pk_curve) != npts:
            st.pk_curve = np.zeros(npts, np.float32)
            st.pk_tracks = []
        pos = np.linspace(0.0, 1.0, npts)
        w = max(float(layer.peak_width), 1e-3)
        tracks = st.pk_tracks

        cands = []
        merge = float(layer.peak_merge) * w              # fusion distance
        cut = max(float(layer.peak_cut_db), 1.0)
        if spec_db is not None and npts > 4:
            # spectral tilt: spec_db carries +3 dB/oct; re-tilt to the layer's choice
            db = spec_db[sel] + (float(layer.peak_tilt) - 3.0) * np.log2(SPEC_FREQS[sel] / 1000.0)
            # light smoothing along frequency for detection → one maximum per hump
            k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2); k /= k.sum()
            dbs = np.convolve(np.pad(db, 6, mode="edge"), k, mode="valid")
            # threshold follows the song's slow peak (fast up, 3 dB/s down)
            st.pk_gpeak = max(float(dbs.max()), st.pk_gpeak - 3.0 * dt)
            thr_on = max(st.pk_gpeak - cut, -75.0)
            thr_off = thr_on - 4.0                      # hysteresis
            lm = np.where((dbs[1:-1] > dbs[:-2]) & (dbs[1:-1] >= dbs[2:])
                          & (dbs[1:-1] > thr_off))[0] + 1
            lm = lm[np.argsort(dbs[lm])[::-1]]
            # Clustering: peaks within `merge` of a stronger one join its group →
            # the group becomes ONE normal-width bump at its energy centre (weighted
            # toward the loudest member) and takes a single slot. As the energy
            # shifts inside the group, that centre moves → the bump SWEEPS
            # smoothly instead of 3 bumps bouncing side by side.
            groups = []                                   # [lead_p, [(p, h)], strong]
            for i in lm:
                p = pos[i]
                h = max(0.0, (dbs[i] - thr_off) / (cut + 4.0)) ** 1.3 * layer.sensitivity
                g = next((g for g in groups if abs(p - g[0]) < merge), None)
                if g is None:
                    groups.append([p, [(p, h)], dbs[i] > thr_on])
                else:
                    g[1].append((p, h))
            for _, mem, strong in groups:
                ps = np.array([m[0] for m in mem]); hs = np.array([m[1] for m in mem])
                wt = hs ** 2 + 1e-9
                c = float((ps * wt).sum() / wt.sum())
                cands.append((c, float(hs.max()), strong, w))

        # match candidates (strongest first) to the nearest unmatched track
        max_jump = max(0.08, 3.0 * w)
        used = set()
        challenged = set()
        # bumps above the current max (slider lowered) are dropped
        del tracks[max(1, int(layer.peak_max)):]
        for p, h, strong, cw in cands:
            best, bd = None, max_jump
            for ti, t in enumerate(tracks):
                if ti not in used and abs(t["pos"] - p) < bd:
                    best, bd = ti, abs(t["pos"] - p)
            if best is not None:
                used.add(best)
                tracks[best]["tpos"], tracks[best]["tamp"] = p, h
                tracks[best]["twid"] = cw
                continue
            if not strong:
                continue
            if len(tracks) < max(1, int(layer.peak_max)):
                tracks.append({"pos": p, "tpos": p, "amp": 0.0, "tamp": h, "chal": 0.0,
                               "wid": cw, "twid": cw})
                used.add(len(tracks) - 1)
                continue
            # Slots full: never spawn a 2nd bump — the weakest free bump MOVES here,
            # but only if the challenger clearly dominates for `peak_hold` seconds
            # (or the bump has already faded). Kills the flicker between rival freqs.
            free = [ti for ti in range(len(tracks)) if ti not in used]
            if not free:
                continue
            ti = min(free, key=lambda j: tracks[j]["tamp"] if j not in challenged else 1e9)
            if ti in challenged:
                continue
            t = tracks[ti]
            challenged.add(ti)
            if h > t["tamp"] * 1.25 or t["amp"] < 0.05:
                t["chal"] = t.get("chal", 0.0) + dt
                if t["chal"] >= float(layer.peak_hold) or t["amp"] < 0.05:
                    if abs(t["pos"] - p) > max_jump:      # far move: teleport, re-rise
                        t["pos"] = p
                        t["amp"] = min(t["amp"], 0.0)
                    t["tpos"], t["tamp"], t["chal"] = p, h, 0.0
                    t["twid"] = cw
                    used.add(ti)
        for ti, t in enumerate(tracks):
            if ti not in challenged:
                t["chal"] = 0.0
            if ti not in used:
                t["tamp"] = 0.0

        if dt > 0.0:
            kp = 1.0 - np.exp(-dt / max(float(layer.peak_glide), 1e-3))
            up = 1.0 - np.exp(-dt / 0.015)
            down = 1.0 - np.exp(-dt / max(float(layer.peak_release), 0.01))
            kw = 1.0 - np.exp(-dt / 0.08)
            for t in tracks:
                t.setdefault("wid", w); t.setdefault("twid", w)
                t["pos"] += (t["tpos"] - t["pos"]) * kp
                t["amp"] += (t["tamp"] - t["amp"]) * (up if t["tamp"] > t["amp"] else down)
                t["wid"] += (t["twid"] - t["wid"]) * kw
            st.pk_tracks = tracks = [t for t in tracks if t["amp"] > 0.004 or t["tamp"] > 0.0]
        # Track fusion: two bumps that drift within `merge` become one wave.
        merged = True
        while merged and len(tracks) > 1:
            merged = False
            tracks.sort(key=lambda t: t["pos"])
            for i in range(len(tracks) - 1):
                a, b = tracks[i], tracks[i + 1]
                if abs(b["pos"] - a["pos"]) < merge:
                    wa, wb = a["amp"] + 1e-6, b["amp"] + 1e-6
                    c = (a["pos"] * wa + b["pos"] * wb) / (wa + wb)
                    keep = a if a["amp"] >= b["amp"] else b
                    # survivor keeps its own position and glides to the centre
                    keep["tpos"] = c
                    keep["amp"] = max(a["amp"], b["amp"])
                    keep["tamp"] = max(a["tamp"], b["tamp"])
                    tracks.remove(b if keep is a else a)
                    merged = True
                    break
        st.pk_tracks = tracks

        curve = np.zeros(npts, np.float32)
        for t in tracks:
            tw = max(t.get("wid", w), 1e-3)
            curve = np.maximum(curve, t["amp"] * np.exp(-0.5 * ((pos - t["pos"]) / tw) ** 2))
        st.pk_curve = curve

        n = _SPLINE_MAX
        src = np.arange(npts)
        if layer.peak_mirror:
            half = np.interp(np.linspace(0, npts - 1, n // 2), src, st.pk_curve)
            deform = np.concatenate([half, half[::-1]])
        else:
            deform = np.interp(np.linspace(0, npts - 1, n), src, st.pk_curve)
        data = deform.astype("f4")
        st.spline = data
        st.spline_tex.write(data.tobytes())
        st.spline_tex.use(location=4)
        self.prog["u_spline_tex"].value = 4
        self.prog["u_spline_n"].value = n
        self.prog["u_sine_amp"].value = float(layer.halo_amplitude)
        self.prog["u_sine_gap"].value = float(layer.halo_spline_gap)
        self.prog["u_sine_glow"].value = int(layer.halo_glow_layers)
        self.prog["u_sine_fill"].value = float(layer.halo_fill_opacity)
        self.prog["u_sine_mean"].value = float(deform.mean())
        self.prog["u_center_pixel"].value = int(layer.halo_pixel_size)
        self.prog["u_res_y"].value = float(self.height)

    def _update_spline(self, st: LayerState, layer: Layer, bars: np.ndarray) -> None:
        n = max(2, min(int(layer.halo_n_points), _SPLINE_MAX))
        mode = st.halo_sine if layer.mode == 6 else st.flat_sine
        deform = mode.compute(bars, n_points=n,
                              smoothing_decay=layer.halo_smoothing_decay,
                              sensitivity=layer.sensitivity)
        data = np.zeros(_SPLINE_MAX, dtype="f4")
        data[:n] = deform
        st.spline = data
        st.spline_tex.write(data.tobytes())
        st.spline_tex.use(location=4)
        self.prog["u_spline_tex"].value = 4
        self.prog["u_spline_n"].value = n
        self.prog["u_sine_amp"].value = float(layer.halo_amplitude)
        self.prog["u_sine_gap"].value = float(layer.halo_spline_gap)
        self.prog["u_sine_glow"].value = int(layer.halo_glow_layers)
        self.prog["u_sine_fill"].value = float(layer.halo_fill_opacity)
        self.prog["u_sine_mean"].value = float(deform.mean())
        self.prog["u_center_pixel"].value = int(layer.halo_pixel_size)
        self.prog["u_res_y"].value = float(self.height)

    def draw_selection_outline(self, layer: Layer) -> None:
        """Preview-only: draw a highlight box around the selected layer."""
        self.fbo.use()
        self.ctx.disable(moderngl.BLEND)
        self.line_prog["u_offset"].value = (float(layer.x), float(layer.y))
        self.line_prog["u_scale"].value = float(layer.scale)
        self.line_prog["u_color"].value = (0.0, 0.9, 1.0)
        self.line_vao.render(moderngl.LINE_LOOP)

    # ── Output ───────────────────────────────────────────────────
    def present(self, dst: moderngl.Framebuffer, size: tuple[int, int],
                rect: tuple[int, int, int, int]) -> None:
        """Show the composition in `rect` (x, y, w, h) of a window framebuffer of
        `size` pixels, black bars around it."""
        if rect == (0, 0, *size) and (self.width, self.height) == size:
            self.ctx.copy_framebuffer(dst=dst, src=self.fbo)
            return
        dst.use()
        self.ctx.viewport = (0, 0, *size)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.viewport = rect
        self.ctx.disable(moderngl.BLEND)
        self.fbo.color_attachments[0].use(location=0)
        self.present_prog["u_tex"].value = 0
        self.present_vao.render(moderngl.TRIANGLE_STRIP)

    def read_frame(self) -> bytes:
        raw = self.fbo.read(components=3)
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        return np.ascontiguousarray(pixels[::-1]).tobytes()

    def release(self):
        for st in self._states.values():
            st.release()
        self._states.clear()
        for tex, _ in self._tex_cache.values():
            tex.release()
        self._tex_cache.clear()
        self._bg_texture = self._center_texture = None
        self._bars_tex.release()
        self.vao.release()
        self.present_vao.release()
        self.present_prog.release()
        self.composite_vao.release()
        self.bg_vao.release()
        self.line_vao.release()
        self.vbo.release()
        self.line_vbo.release()
        if self.fbo:
            self.fbo.color_attachments[0].release()
            self.fbo.release()
        for x in (*self.beat_vaos.values(), *self.beat_progs.values(), self.path_tex):
            x.release()
        self.prog.release()
        self.composite_prog.release()
        self.bg_prog.release()
        self.line_prog.release()
        if self._owns_ctx:
            self.ctx.release()
