"""Layer composition model for the audio visualizer.

A composition is a stack of layers rendered bottom→top:
  - one BGLayer (background image / colour + reactive zoom, locked at the bottom)
  - up to MAX_VISUAL_LAYERS visual layers, each an independent instance of a viz mode

Layer objects are pure configuration + identity. The per-layer mutable render
state (audio history, PIL mode instances, FBO) lives renderer-side, keyed by
Layer.id — see render/renderer.py:LayerState.
"""
import copy
import math
import random
import zlib
from dataclasses import dataclass, field, fields, make_dataclass
from itertools import count

from config.beat_modes import layer_fields
from config.defaults import (
    NUM_BARS, MAX_BAR_HEIGHT, PULSE_INTENSITY, SENSITIVITY, PALETTES,
    HALO_SINE_R_BASE, HALO_SINE_AMPLITUDE, HALO_SINE_N_POINTS,
    HALO_SINE_GLOW_LAYERS, HALO_SINE_SMOOTHING_DECAY, HALO_SINE_FILL_OPACITY,
    HALO_SINE_SPLINE_GAP, HALO_SINE_PIXEL_SIZE,
    PEAK_CUT_DB, PEAK_MAX, PEAK_WIDTH, PEAK_RELEASE, PEAK_FREQ_MIN, PEAK_FREQ_MAX, PEAK_MIRROR,
    PEAK_GLIDE, PEAK_TILT, PEAK_HOLD, PEAK_MERGE,
    TUNNEL_SIDES, TUNNEL_RINGS, TUNNEL_SPEED, TUNNEL_KICK_ZOOM, TUNNEL_CHROMA,
    TUNNEL_KICK_SENSITIVITY, TUNNEL_BASS_SPEED, TUNNEL_KICK_MODE,
    TUNNEL_KICK_FREQ_LO, TUNNEL_KICK_FREQ_HI,
    TUNNEL_KICK_THRESHOLD, TUNNEL_KICK_COOLDOWN,
    NUKE_KICK_THRESHOLD, NUKE_SPEED, NUKE_LIFE, NUKE_WIDTH, NUKE_FLASH, NUKE_BG,
    VOID_SPEED, VOID_PULL, VOID_RAYS, VOID_ARMS,
    SYMMETRY, POLAR, POLAR_REPS, POLAR_LOG, POLAR_KICK, POLAR_ROT, BAND_GAIN_LOW, BAND_GAIN_MID, BAND_GAIN_HIGH, HUE,
    BAND_LO_HZ, BAND_HI_HZ, BAND_FADE, BAND_LO_HZ_LEGACY, BAND_HI_HZ_LEGACY,
    FIT_COVER, FIT_STRETCH, DELAY_BRANCH,
    AUTO_SPEED, AUTO_AMOUNT, CORE_MIX, CORE_WHITE, VIEW_ZOOM,
    PSY_SPEED, PSY_SAT,
    MYC_GROWTH, MYC_DENSITY, MYC_WARP, MYC_BRANCH, MYC_SPORE,
    JUL_ZOOM, JUL_BREATHE, JUL_GLOW, JUL_ROTATE, JUL_MORPH, JUL_INVERT,
    EYE_PUPIL, EYE_IRIS, EYE_CRYPTS, EYE_UNDUL, EYE_WARP, EYE_SLIT,
    EYE_SCAN_SPEED, EYE_SCAN_AMP, EYE_DILATE, EYE_BLINK,
    EYE_FX_VEINS, EYE_FX_NOISE, EYE_FX_EYES, EYE_FX_HOLO,
    SWP_SCALE, SWP_MUTATE, SWP_TURING, SWP_GLOW, SWP_FLOW,
    FLASH_INTENSITY, BG_PULSE_INTENSITY, VIZ_TYPES, DEFAULT_VIZ_TYPE,
)

MAX_VISUAL_LAYERS = 6
BG_ID = 0                  # LayerManager.selected_id when the background is selected
BLEND_ADDITIVE = "additive"
BLEND_NORMAL   = "normal"

_id_counter = count(1)


def _default_palette() -> list:
    return [list(c) for c in list(PALETTES.values())[0]]


def migrate_layer_dict(d: dict) -> dict:
    """Bring the raw fields of a saved layer up to date (returns a new dict), so
    presets from older versions keep the look they were made with."""
    d = dict(d)
    # Band gains used to cut the bars by position, not by frequency.
    if "band_lo_hz" not in d:
        d["band_fade"] = 0.0
    d.setdefault("band_lo_hz", BAND_LO_HZ_LEGACY)
    d.setdefault("band_hi_hz", BAND_HI_HZ_LEGACY)
    # The centre image used to be stretched onto the circle.
    d.setdefault("center_fit", FIT_STRETCH)
    # One set of LFO settings used to be shared by the whole layer: hand every active
    # LFO its own copy, with the amplitude turned into min / max.
    if "lfo" not in d and d.get("auto"):
        wrap = bool(d.get("auto_wrap", False))
        amount = float(d.get("auto_amount", AUTO_AMOUNT))
        lfo = d["lfo"] = {}
        for name, (lo, hi, phase) in d["auto"].items():
            name = "hue" if name == "psy_hue" else name       # renamed field
            mid, half = (hi + lo) * 0.5, (hi - lo) * 0.5 * amount
            lfo[name] = {
                "on": True, "phase": phase,
                "min": lo if wrap else mid - half, "max": hi if wrap else mid + half,
                "shape": "saw" if wrap else "sine",
                "speed": float(d.get("auto_speed", AUTO_SPEED)),
                "pause": float(d.get("auto_pause", 0.0)),
                "sync": bool(d.get("auto_sync", False)),
                "beats": float(d.get("auto_beats", 4.0)),
            }
    return d


def new_lfo(lo: float, hi: float) -> dict:
    """LFO settings of one field. `min`/`max` are in field units; min > max = inverted.
    By default the sweep covers the middle half of the slider's range."""
    q = (hi - lo) * (1.0 - AUTO_AMOUNT) * 0.5
    return {"on": True, "min": lo + q, "max": hi - q, "phase": random.random() * 2.0 * math.pi,
            "shape": "sine", "speed": AUTO_SPEED, "pause": 0.0, "sync": False, "beats": 4.0}


def apply_auto_lfo(layer, t: float, beat: float | None = None) -> None:
    """Evaluate the layer's LFOs (one per field) at time t and write them onto its fields.

    Called once per frame by the renderer, so the sweep drives BOTH the live preview
    and the frame-by-frame export identically (the UI is not involved).
    `shape`: sine / tri (back and forth), saw ("tours": min→max then loops, seamless
    for cyclic fields such as rotation / hue), square, random (one value per cycle,
    the same at every playback). `pause` makes sine / tri dwell at the extremes.
    `sync` = one cycle lasts `beats` beats of the beat clock (file, Link or internal
    BPM) and starts on the bar (no random phase); else `speed` sets the pace.
    """
    for name, s in layer.lfo.items():
        if not s["on"] or not hasattr(layer, name):
            continue
        lo, hi = s["min"], s["max"]
        if s["sync"] and beat is not None:
            ang = 2.0 * math.pi * beat / max(s["beats"], 1e-3)
        else:
            ang = t * s["speed"] * 2.0 + s["phase"]
        cyc = ang / (2.0 * math.pi)
        shape = s["shape"]
        is_int = isinstance(getattr(layer, name), int)
        if shape == "saw":
            v = lo + (cyc % 1.0) * (hi - lo)
            setattr(layer, name, int(v) if is_int else v)
            continue
        if shape == "random":
            u = zlib.crc32(f"{name}:{math.floor(cyc)}".encode()) / 0xFFFFFFFF
            v = lo + u * (hi - lo)
        else:
            w = math.sin(ang)
            if shape == "square":
                w = 1.0 if cyc % 1.0 < 0.5 else -1.0
            elif shape == "tri":
                w = math.asin(max(-1.0, min(1.0, w))) * 2.0 / math.pi
            if s["pause"] > 0.001 and shape != "square":
                g = s["pause"] * 6.0
                w = math.tanh(w * g) / math.tanh(g)
            v = (hi + lo) * 0.5 + w * (hi - lo) * 0.5
        setattr(layer, name, int(round(v)) if is_int else v)


# Settings of the tempo-driven modes (17+), one field per slider of config.beat_modes
BeatFields = make_dataclass("BeatFields", layer_fields())


@dataclass
class Layer(BeatFields):
    """A single visual layer — an instance of a viz mode with its own transform."""
    mode: int = DEFAULT_VIZ_TYPE        # viz_type
    name: str = "Layer"

    # ── Composition / transform ──
    x: float = 0.0                      # NDC offset, 0 = centre
    y: float = 0.0
    scale: float = 1.0                  # 0.1 → 2.0
    opacity: float = 1.0               # 0.0 → 1.0
    blend_mode: str = BLEND_ADDITIVE
    transparent: bool = True           # Normal blend: show what's beneath (off = opaque)
    visible: bool = True
    muted: bool = False                # keeps animating but ignores the audio
    solo: bool = False

    # ── Generic viz params ──
    num_bars: int = NUM_BARS
    max_bar_height: float = MAX_BAR_HEIGHT
    pulse_intensity: float = PULSE_INTENSITY
    sensitivity: float = SENSITIVITY
    rotation: float = 0.0              # radians
    hue: float = HUE                   # global hue shift 0-1, all modes
    symmetry: int = SYMMETRY           # kaleidoscope sectors (1 = off), all modes
    polar: float = POLAR               # polar warp amount 0-1, all modes
    polar_reps: int = POLAR_REPS       # angular repetitions for polar warp
    polar_log: bool = POLAR_LOG        # log-polar tunnel
    polar_kick: float = POLAR_KICK     # log-polar kick zoom amount (0 = off)
    polar_rot: float = POLAR_ROT       # polar rotation angle, turns (0..1)
    band_gain_low: float = BAND_GAIN_LOW    # effect-only gains, per frequency band
    band_gain_mid: float = BAND_GAIN_MID
    band_gain_high: float = BAND_GAIN_HIGH
    band_lo_hz: int = BAND_LO_HZ            # low | mid limit
    band_hi_hz: int = BAND_HI_HZ            # mid | high limit
    band_fade: float = BAND_FADE            # fade between bands, octaves (old presets: 0)
    # Delay of the sound across the picture (ms, negative = reversed)
    delay_mode: int = DELAY_BRANCH
    delay_ms: float = 0.0              # from one symmetry branch to the next
    delay_radial_ms: float = 0.0       # from the centre to the top / bottom edge
    # LFOs: {field_name: settings} (see new_lfo), evaluated per frame by
    # apply_auto_lfo() in the renderer — so they drive both preview AND export.
    lfo: dict = field(default_factory=dict)
    pal_mode: int = 0                  # 0 = amplitude, 1 = fréquence
    mirror: bool = False
    flash: bool = False
    flash_intensity: float = FLASH_INTENSITY
    palette: list = field(default_factory=_default_palette)
    palette_name: str = "Défaut"   # built-in presets removed; "Défaut" + 2 custom

    # ── Halo Sine / Flat Sine ──
    halo_r_base: float = HALO_SINE_R_BASE
    halo_amplitude: float = HALO_SINE_AMPLITUDE
    halo_n_points: int = HALO_SINE_N_POINTS
    halo_glow_layers: int = HALO_SINE_GLOW_LAYERS
    halo_smoothing_decay: float = HALO_SINE_SMOOTHING_DECAY
    halo_fill_opacity: float = HALO_SINE_FILL_OPACITY
    halo_spline_gap: float = HALO_SINE_SPLINE_GAP
    halo_pixel_size: int = HALO_SINE_PIXEL_SIZE
    core_mode: int = CORE_WHITE        # stroke core: white / glow colour / custom
    core_mix: float = CORE_MIX         # core colour strength 0-1
    core_color: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # Framing of the centre image inside the circle (1 = circle radius)
    center_fit: int = FIT_COVER
    center_x: float = 0.0
    center_y: float = 0.0
    center_zoom: float = 1.0
    view_zoom: float = VIEW_ZOOM       # Flat Sine: zoom of the whole figure

    # ── Halo Peaks (mode 16) ──
    peak_cut_db: float = PEAK_CUT_DB
    peak_max: int = PEAK_MAX
    peak_width: float = PEAK_WIDTH
    peak_release: float = PEAK_RELEASE
    peak_freq_min: int = PEAK_FREQ_MIN
    peak_freq_max: int = PEAK_FREQ_MAX
    peak_mirror: bool = PEAK_MIRROR
    peak_glide: float = PEAK_GLIDE
    peak_tilt: float = PEAK_TILT
    peak_hold: float = PEAK_HOLD
    peak_merge: float = PEAK_MERGE

    # ── Tunnel Arcade ──
    tunnel_sides: int = TUNNEL_SIDES
    tunnel_rings: int = TUNNEL_RINGS
    tunnel_speed: float = TUNNEL_SPEED
    tunnel_kick_zoom: float = TUNNEL_KICK_ZOOM
    tunnel_chroma: float = TUNNEL_CHROMA
    tunnel_kick_sensitivity: float = TUNNEL_KICK_SENSITIVITY
    tunnel_bass_speed: float = TUNNEL_BASS_SPEED
    tunnel_kick_mode: int = TUNNEL_KICK_MODE
    tunnel_kick_freq_lo: int = TUNNEL_KICK_FREQ_LO
    tunnel_kick_freq_hi: int = TUNNEL_KICK_FREQ_HI
    tunnel_kick_threshold: float = TUNNEL_KICK_THRESHOLD / 100.0
    tunnel_kick_cooldown: int = TUNNEL_KICK_COOLDOWN

    # ── Nuclear Shockwave (mode 10) ──
    nuke_kick_threshold: float = NUKE_KICK_THRESHOLD / 1000.0
    nuke_speed: float = NUKE_SPEED
    nuke_life: float = NUKE_LIFE
    nuke_width: float = NUKE_WIDTH
    nuke_flash: float = NUKE_FLASH
    nuke_bg: float = NUKE_BG

    # ── Void Pull (mode 11) ──
    void_speed: float = VOID_SPEED
    void_pull: float = VOID_PULL
    void_rays: float = VOID_RAYS
    void_arms: int = VOID_ARMS

    # ── Psytrance modes (12-15) — shared "psy global" params ──
    psy_speed: float = PSY_SPEED
    psy_sat: float = PSY_SAT

    # ── Mycelium (mode 12) ──
    myc_growth: float = MYC_GROWTH
    myc_density: float = MYC_DENSITY
    myc_warp: float = MYC_WARP
    myc_branch: float = MYC_BRANCH
    myc_spore: float = MYC_SPORE

    # ── Julia Morph (mode 13) ──
    jul_zoom: float = JUL_ZOOM
    jul_breathe: float = JUL_BREATHE
    jul_glow: float = JUL_GLOW
    jul_rotate: float = JUL_ROTATE
    jul_morph: float = JUL_MORPH
    jul_invert: int = JUL_INVERT

    # ── Alien Eye v2 (mode 14) ──
    eye_pupil: float = EYE_PUPIL
    eye_iris: float = EYE_IRIS
    eye_crypts: int = EYE_CRYPTS
    eye_undul: float = EYE_UNDUL
    eye_warp: float = EYE_WARP
    eye_slit: float = EYE_SLIT
    eye_scan_speed: float = EYE_SCAN_SPEED
    eye_scan_amp: float = EYE_SCAN_AMP
    eye_dilate: float = EYE_DILATE
    eye_blink: float = EYE_BLINK
    eye_fx_veins: int = EYE_FX_VEINS
    eye_fx_noise: int = EYE_FX_NOISE
    eye_fx_eyes: int = EYE_FX_EYES
    eye_fx_holo: int = EYE_FX_HOLO

    # ── Swamp (mode 15) ──
    swp_scale: float = SWP_SCALE
    swp_mutate: float = SWP_MUTATE
    swp_turing: float = SWP_TURING
    swp_glow: float = SWP_GLOW
    swp_flow: float = SWP_FLOW

    id: int = field(default_factory=lambda: next(_id_counter))

    def mode_name(self) -> str:
        for name, idx in VIZ_TYPES.items():
            if idx == self.mode:
                return name
        return f"Mode {self.mode}"


@dataclass
class BGLayer:
    """Background layer — image or solid black, with bass-reactive zoom.

    Locked at the bottom of the stack, blend mode forced to normal. Selected in the
    UI like a layer, through its reserved id (BG_ID).
    """
    image_path: str | None = None
    visible: bool = True
    fit: int = FIT_COVER
    x: float = 0.0                      # NDC offset, same units as Layer.x / y
    y: float = 0.0
    scale: float = 1.0
    hue: float = 0.0                    # 0-1 = full turn
    lfo: dict = field(default_factory=dict)   # same as Layer.lfo
    opacity: float = 1.0
    zoom_reactive: bool = False
    zoom_intensity: float = BG_PULSE_INTENSITY
    id: int = BG_ID   # reserved id

    def settings(self) -> dict:
        """Everything a preset stores besides the image itself."""
        return {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)
                if f.name not in ("id", "image_path")}


class LayerManager:
    """Holds the BG layer + ordered visual layer stack and selection state."""

    def __init__(self):
        self.bg = BGLayer()
        self.layers: list[Layer] = []
        self._selected_id: int | None = None

    # ── Stack management ──
    def add_layer(self, mode: int = DEFAULT_VIZ_TYPE) -> Layer | None:
        if len(self.layers) >= MAX_VISUAL_LAYERS:
            return None
        layer = Layer(mode=mode)
        layer.name = layer.mode_name()
        self.layers.append(layer)
        self._selected_id = layer.id
        return layer

    def remove_layer(self, layer_id: int) -> None:
        self.layers = [l for l in self.layers if l.id != layer_id]
        if self._selected_id == layer_id:
            self._selected_id = self.layers[-1].id if self.layers else None

    def move_layer(self, from_idx: int, to_idx: int) -> None:
        if not (0 <= from_idx < len(self.layers)):
            return
        to_idx = max(0, min(to_idx, len(self.layers) - 1))
        layer = self.layers.pop(from_idx)
        self.layers.insert(to_idx, layer)

    def get(self, layer_id: int) -> Layer | None:
        for l in self.layers:
            if l.id == layer_id:
                return l
        return None

    def index_of(self, layer_id: int) -> int:
        for i, l in enumerate(self.layers):
            if l.id == layer_id:
                return i
        return -1

    # ── Selection ──
    @property
    def selected_id(self) -> int | None:
        return self._selected_id

    @selected_id.setter
    def selected_id(self, value: int | None) -> None:
        self._selected_id = value

    def selected(self) -> Layer | None:
        return self.get(self._selected_id) if self._selected_id is not None else None

    @property
    def bg_selected(self) -> bool:
        return self._selected_id == BG_ID

    def movable(self):
        """What dragging in the preview moves: the selected layer, or the background."""
        if self.bg_selected:
            return self.bg if self.bg.image_path else None
        return self.selected()

    # ── Render order ──
    def active_layers(self) -> list[Layer]:
        """Layers to render, bottom→top, honouring solo and visibility."""
        soloed = [l for l in self.layers if l.solo]
        pool = soloed if soloed else self.layers
        return [l for l in pool if l.visible]
