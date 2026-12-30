NUM_BARS = 128
MAX_BAR_HEIGHT = 1.0
SMOOTHING_DECAY = 0.85
PULSE_INTENSITY = 1.0
SENSITIVITY = 1.0
FFT_SIZE = 8192
FREQ_MIN = 20
FREQ_MAX = 16000
FPS = 60
EXPORT_RESOLUTION = "1080p"

RESOLUTIONS = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "4K": (3840, 2160),
}

# Canvas format (preview, output window, export). None = follow the window; the
# export then uses the 16:9 sizes above. 4:3 keeps the height of each resolution.
FORMATS = {
    "Auto (écran)": None,
    "16:9": 16 / 9,
    "4:3": 4 / 3,
}


def export_size(resolution: str, aspect: float | None = None) -> tuple[int, int]:
    w, h = RESOLUTIONS[resolution]
    return (w, h) if aspect is None else (2 * round(h * aspect / 2), h)


def fit_rect(w: int, h: int, aspect: float | None) -> tuple[int, int, int, int]:
    """Largest centred (x, y, w, h) of that aspect in a w×h window (None = all of it)."""
    if aspect is None:
        return 0, 0, w, h
    fw, fh = min(w, max(1, round(h * aspect))), min(h, max(1, round(w / aspect)))
    return (w - fw) // 2, (h - fh) // 2, fw, fh

# Each palette: list of 5 RGB tuples (float 0-1), from low to high amplitude
PALETTES = {
    "Violet / Magenta": [
        (0.322, 0.000, 1.000),
        (0.627, 0.125, 0.941),
        (1.000, 0.000, 0.800),
        (1.000, 0.400, 1.000),
        (1.000, 1.000, 1.000),
    ],
    "Feu": [
        (0.500, 0.000, 0.000),
        (1.000, 0.150, 0.000),
        (1.000, 0.550, 0.000),
        (1.000, 0.900, 0.100),
        (1.000, 1.000, 1.000),
    ],
    "Océan": [
        (0.000, 0.050, 0.500),
        (0.000, 0.350, 0.900),
        (0.000, 0.750, 1.000),
        (0.300, 1.000, 1.000),
        (1.000, 1.000, 1.000),
    ],
    "Néon vert": [
        (0.000, 0.150, 0.000),
        (0.000, 0.550, 0.100),
        (0.050, 1.000, 0.150),
        (0.500, 1.000, 0.500),
        (1.000, 1.000, 1.000),
    ],
    "Monochrome": [
        (0.080, 0.080, 0.080),
        (0.280, 0.280, 0.280),
        (0.550, 0.550, 0.550),
        (0.820, 0.820, 0.820),
        (1.000, 1.000, 1.000),
    ],
}

VIZ_TYPES = {
    "Radial": 0,
    "Miroir": 1,
    "Linéaire": 2,
    "Oscilloscope": 3,
    "Halo": 4,
    "Halo Bass": 5,
    "Halo Sine": 6,
    "Halo Bass 2": 7,
    "Tunnel Arcade": 8,
    "Sine Plat": 9,
    "Nuclear Shockwave": 10,
    "Void Pull": 11,
    "Mycelium": 12,
    "Julia Morph": 13,
    "Alien Eye": 14,
    "Swamp": 15,
    "Halo Peaks": 16,
    "Encre liquide": 17,        # 17+ : config/beat_modes.py
    "Fractale 3D": 18,
    "Voyage fractal": 19,
}

# Modes proposés dans le sélecteur, dans l'ordre d'affichage.
# Les modes absents de cette liste restent implémentés (VIZ_TYPES, renderer)
# mais ne sont plus sélectionnables depuis l'UI.
VIZ_TYPES_VISIBLE = (
    "Halo Sine",
    "Halo Peaks",
    "Halo",
    "Radial",
    "Linéaire",
    "Sine Plat",
    "Miroir",
    "Tunnel Arcade",
    "Mycelium",
    "Julia Morph",
    "Alien Eye",
    "Swamp",
    "Encre liquide",
    "Fractale 3D",
    "Voyage fractal",
)

DEFAULT_VIZ_TYPE = VIZ_TYPES[VIZ_TYPES_VISIBLE[0]]

# Halo Sine mode defaults
HALO_SINE_R_BASE          = 0.35   # base radius as fraction of H
HALO_SINE_AMPLITUDE       = 0.18   # max radial displacement as fraction of H
HALO_SINE_N_POINTS        = 128    # spline control points
HALO_SINE_GLOW_LAYERS     = 3      # PIL glow passes
HALO_SINE_WAVE_SPEED      = 1.5    # traveling wave speed in rad/s
HALO_SINE_SMOOTHING_DECAY = 0.80   # per-point EMA decay (fast attack, slow release)
HALO_SINE_FILL_OPACITY    = 0.0    # interior fill opacity (0 = no fill)
HALO_SINE_SPLINE_GAP      = 1.4    # spline base radius as multiple of center circle radius
HALO_SINE_PIXEL_SIZE      = 1      # center image pixelation block size (1 = off)

# Halo Peaks (mode 16): round halo where only the dominant spectral peaks raise
# isolated bumps (a gliding bass = one wave travelling along the rim).
PEAK_CUT_DB    = 14.0   # cut-off: keep only what is within N dB of the loudest
PEAK_MAX       = 5      # max simultaneous bumps
PEAK_WIDTH     = 0.022  # bump half-width, fraction of the frequency span
PEAK_RELEASE   = 0.15   # s, how long a bump takes to fall back
PEAK_FREQ_MIN  = 30     # Hz
PEAK_FREQ_MAX  = 12000  # Hz
PEAK_GLIDE     = 0.04   # s, how fast a bump slides to its new frequency
PEAK_HOLD      = 0.08   # s a rival freq must dominate before the bump moves to it
PEAK_MERGE     = 5.0    # bumps closer than N × width fuse into one wave
PEAK_TILT      = 0.0    # dB/oct weighting (negative = favour bass, positive = treble)
PEAK_MIRROR    = True   # bass on top, mirrored left/right (like Halo Sine)

# Tunnel Arcade mode defaults
TUNNEL_SIDES      = 8     # polygon sides (4 / 6 / 8 / 12)
TUNNEL_RINGS      = 4     # visible ring lines
TUNNEL_SPEED            = 0.3   # base advance speed
TUNNEL_KICK_ZOOM        = 1.0   # kick zoom intensity multiplier
TUNNEL_CHROMA           = 1.0   # chromatic aberration strength multiplier
TUNNEL_KICK_SENSITIVITY = 2.0   # multiplier on raw kick value before clamping
TUNNEL_BASS_SPEED       = 2.5   # bass reactivity on tunnel advance speed
TUNNEL_KICK_MODE        = 0     # 0=delta 1=adaptive 2=kick spectral 3=freq seuil
TUNNEL_KICK_FREQ_LO     = 0     # band lower bound as % of num_bars
TUNNEL_KICK_FREQ_HI     = 12    # band upper bound as % of num_bars (~sub-bass)
TUNNEL_KICK_THRESHOLD   = 250   # ×0.01 → mode 2: ratio×BG (2.5×), mode 3: abs (0-1)
TUNNEL_KICK_COOLDOWN    = 20    # refractory period in frames

# Nuclear Shockwave mode defaults (mode 10)
NUKE_KICK_THRESHOLD = 30     # ×0.001 → pulse margin above adaptive avg to fire a wave
NUKE_SPEED          = 0.95   # shockwave expansion speed
NUKE_LIFE           = 2.2    # shockwave lifetime (seconds)
NUKE_WIDTH          = 1.0    # ring thickness multiplier
NUKE_FLASH          = 0.6    # whiteout intensity on impact
NUKE_BG             = 1.0    # nebula / starfield background brightness

# Void Pull mode defaults (mode 11)
VOID_SPEED = 0.10   # constant rotation speed (slow, hypnotic)
VOID_PULL  = 0.60   # gravity contraction strength on kick/bass (driven by pulse)
VOID_RAYS  = 2.8    # high-frequency light-ray intensity
VOID_ARMS  = 3      # spiral arm count

# ── Global effect-reactivity controls (all reactive modes) ──
# Kaleidoscope symmetry: folds the coordinate plane into N mirror sectors before
# the mode renders. 1 = off, 2..12 = mandala. Applies to every mode.
SYMMETRY = 1
# Polar warp: re-reads each mode in (angle, radius) → straight shapes fold into
# circles. 0 = off .. 1 = full warp. REPS = copies around the circle. LOG = tunnel.
POLAR = 0.0
POLAR_REPS = 1
POLAR_LOG = False
# Log-polar only: how much kicks push the tunnel inward (the "zoom" on kick).
# 0 = no kick zoom, 1 = original strength, 2 = double.
POLAR_KICK = 1.0
# Polar rotation angle in turns (0..1 = 0..360°). Animate it with the auto-LFO
# ("tours" mode = continuous spin).
POLAR_ROT = 0.0
# Core of the sine strokes (modes 6/9/16): how much of the core colour is mixed into
# the brightest pass. Colour = white, the glow colour itself, or a custom one.
CORE_MIX = 0.65
CORE_WHITE, CORE_GLOW, CORE_CUSTOM = 0, 1, 2
# View zoom (mode 9): applied BEFORE symmetry / polar, so zooming out brings the
# off-screen parts of the figure into the frame. 1 = off.
VIEW_ZOOM = 1.0
# Delay: parts of the picture show the sound a little later than others, up to
# HIST_ROWS * HIST_DT seconds. Negative = the other way round.
HIST_DT = 1.0 / 120.0
HIST_ROWS = 256
DELAY_BRANCH, DELAY_SPIRAL, DELAY_PINGPONG = 0, 1, 2
DELAY_LABELS = ["Par branche", "Continu (spirale)", "Aller-retour"]
# Per-band gains on the energy FED TO THE EFFECT ONLY (u_bass/u_mid/u_high).
# These NEVER touch the played-back audio — only the reactivity computation.
BAND_GAIN_LOW  = 1.0
BAND_GAIN_MID  = 1.0
BAND_GAIN_HIGH = 1.0
# Limits between the three bands, in Hz (low | mid | high).
BAND_LO_HZ = 200
BAND_HI_HZ = 2000
BAND_FADE = 1.0 / 6.0   # half-width of the fade between two bands, octaves (0 = hard cut)
# Presets saved before these limits existed cut the bars by POSITION (30 % / 70 %):
# these are the matching frequencies with the default bass split (60 % / 300 Hz).
BAND_LO_HZ_LEGACY = 76
BAND_HI_HZ_LEGACY = 795
# Global hue shift 0-1 (full turn) — post hue-rotation on the final colour, all modes.
HUE = 0.0

# ── Psytrance modes (12-15) — ported from psytrance_visualizer_enhanced.html ──
# Shared "psy global" params, applied to all four psytrance modes.
PSY_SPEED = 1.0   # global animation speed multiplier (proto `spd`)
PSY_SAT   = 1.0   # global saturation post (proto `sat`)
# Auto-LFO (proto `~` toggles): sinusoidal auto-sweep of flagged sliders.
AUTO_SPEED  = 0.3   # LFO speed
AUTO_AMOUNT = 0.5   # LFO amplitude as fraction of each slider's half-range
# Tempo-synced LFO: (label, cycle length in beats). 4 beats = 1 bar.
AUTO_BEAT_DIVISIONS = [
    ("1/2 temps", 0.5), ("1 temps", 1.0), ("2 temps", 2.0), ("1 mesure", 4.0),
    ("2 mesures", 8.0), ("4 mesures", 16.0), ("8 mesures", 32.0), ("16 mesures", 64.0),
]

# Mycelium (mode 12) — organic filament network
MYC_GROWTH  = 1.0   # overall growth intensity / brightness
MYC_DENSITY = 2.5   # filament density (base noise frequency)
MYC_WARP    = 0.6   # domain-warp strength (filament tortuousness)
MYC_BRANCH  = 0.06  # filament line thickness
MYC_SPORE   = 1.0   # luminous spores popping on kick

# Julia Morph (mode 13) — morphing Julia fractal / mandala
JUL_ZOOM     = 1.5   # base zoom level
JUL_BREATHE  = 0.13  # zoom breathing speed (proto `iterInf`)
JUL_GLOW     = 2.0   # edge halo intensity (proto `edgeGlow`)
JUL_ROTATE   = 0.05  # global rotation speed
JUL_MORPH    = 0.12  # constant-c morph amplitude (proto `cShift`)
JUL_INVERT   = 0     # invert palette (0/1)

# Alien Eye v2 (mode 14) — realistic almond eye, saccade scan, undulating crypts
EYE_PUPIL      = 0.14  # resting pupil radius
EYE_IRIS       = 0.40  # iris radius
EYE_CRYPTS     = 40    # crypt (radial fibre) density
EYE_UNDUL      = 1.0   # crypt undulation amplitude
EYE_WARP       = 1.0   # bass domain-warp strength on the iris
EYE_SLIT       = 0.0   # pupil shape: 0 = round, 1 = vertical reptilian slit
EYE_SCAN_SPEED = 1.0   # saccade speed (CPU gaze state machine)
EYE_SCAN_AMP   = 0.5   # saccade amplitude (0 = eye fixed on centre)
EYE_DILATE     = 1.0   # pupil dilation strength on kick
EYE_BLINK      = 1.0   # blink frequency (CPU blink state machine)
EYE_FX_VEINS   = 0     # sclera FX toggle: reactive neon veins
EYE_FX_NOISE   = 0     # sclera FX toggle: undulating fractal noise
EYE_FX_EYES    = 0     # sclera FX toggle: repeated small eyes / sacred motifs
EYE_FX_HOLO    = 0     # sclera FX toggle: pulsing holographic cloud

# Swamp (mode 15) — reaction-diffusion / Turing patterns
SWP_SCALE  = 4.0   # pattern scale
SWP_MUTATE = 1.0   # mutation speed
SWP_TURING = 0.4   # Turing threshold (blob finesse)
SWP_GLOW   = 1.0   # contour network glow (proto `cellGlow`)
SWP_FLOW   = 0.05  # global flow speed

# How an image fills its frame (background: the canvas; centre: the circle's square).
FIT_COVER, FIT_CONTAIN, FIT_STRETCH, FIT_TILE = 0, 1, 2, 3
FIT_LABELS = ["Remplir (rogne)", "Ajuster (image entière)", "Étirer", "Mosaïque"]

BG_PULSE_INTENSITY = 0.5   # BG zoom depth on kick (0-1)
FLASH_INTENSITY    = 0.5   # white flash opacity on kick (0-1)

BG_COLOR = (0.039, 0.039, 0.059, 1.0)
CIRCLE_RADIUS_RATIO = 0.18
BAR_WIDTH = 0.6

# Two-region log scale (mode FFT)
FREQ_BASS_SPLIT    = 0.60   # 60 % of bars → 20–FREQ_BASS_SPLIT_HZ
FREQ_BASS_SPLIT_HZ = 300.0  # Hz crossover

# CQT mode
CQT_BINS_PER_OCTAVE = 24    # 2 bins per semitone; Q ≈ 34.5
