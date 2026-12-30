"""Sound levels for the tempo-driven modes.

The bars are in dB and barely move on a loud track, which is fine for drawing a
spectrum but not for making a picture react. Here each band is measured in amplitude
and placed between its own recent quiet and loud points: 0 = quiet, 1 = as loud as the
last few seconds. Times are in seconds: same result at any frame rate.
"""
import math

import numpy as np

from config.beat_modes import SOURCES, SRC_HIGH, SRC_KICK, SRC_LOW, SRC_MID, SRC_TEMPO, SRC_VOLUME
from core.fft import SPEC_FREQS

_KICK_HZ = (35.0, 120.0)
_MEMORY = 4.0                   # s, how fast the quiet / loud points are forgotten
_FLOOR = 10.0 ** (-55.0 / 20.0)  # below that a band is silent, not "quiet"


class AudioReact:
    def __init__(self):
        self.t: float | None = None
        self.lo = np.zeros(5)
        self.hi = np.zeros(5)
        self.slow = 0.0         # kick band, a little late
        self.rise_max = 0.0
        self.armed = True
        self.env = np.zeros(len(SOURCES))

    def update(self, t: float, spec_db, beat: float, lo_hz: float, hi_hz: float,
               gains, release: float) -> np.ndarray:
        """Level 0-1 (times the band gain) of every entry of SOURCES."""
        first = self.t is None
        dt = 0.0 if first else t - self.t
        if not 0.0 <= dt <= 0.5:
            dt = 1.0 / 60.0
        self.t = t
        now = np.zeros(len(SOURCES))
        if spec_db is not None:
            f = SPEC_FREQS
            p = 10.0 ** (np.asarray(spec_db) / 10.0)

            def amp(a, b):
                sel = (f >= a) & (f < b)
                return math.sqrt(float(p[sel].mean())) if sel.any() else 0.0
            x = np.array([amp(*_KICK_HZ), amp(0.0, lo_hz), amp(lo_hz, hi_hz), amp(hi_hz, 1e9),
                          amp(0.0, 1e9)])
            if first:
                self.lo, self.hi, self.slow = x.copy(), x.copy(), x[0]
            k = 1.0 - math.exp(-dt / _MEMORY)
            self.hi = np.maximum(x, self.hi + (x - self.hi) * k)
            self.lo = np.minimum(x, self.lo + (x - self.lo) * k)
            span = np.maximum(self.hi - self.lo, np.maximum(0.3 * self.hi, _FLOOR))
            lv = np.clip((x - self.lo) / span, 0.0, 1.0)
            now[SRC_LOW], now[SRC_MID], now[SRC_HIGH] = lv[1:4] * gains
            now[SRC_VOLUME] = lv[4]
            # Kick = the low end jumping up, compared with the recent jumps
            self.slow += (x[0] - self.slow) * (1.0 - math.exp(-dt / 0.05))
            rise = x[0] - self.slow
            self.rise_max = max(rise, self.rise_max * math.exp(-dt / _MEMORY), 0.12 * self.hi[0], _FLOOR)
            if self.armed and rise > 0.5 * self.rise_max:
                now[SRC_KICK] = gains[0]
                self.armed = False
            elif rise < 0.15 * self.rise_max:
                self.armed = True
        self.env = np.maximum(now, self.env * math.exp(-dt / max(release, 1e-3)))
        out = self.env.copy()
        out[SRC_TEMPO] = math.exp(-5.0 * (beat % 1.0))
        return out


class BeatPhase:
    """Beat counter of the animation at N times the tempo. Changing the speed keeps the
    animation on the bar and slides over the remaining gap instead of jumping."""

    def __init__(self):
        self.speed: float | None = None
        self.offset = 0.0
        self.slip = 0.0
        self.beat = 0.0
        self.t = 0.0

    def update(self, t: float, beat: float, speed: float) -> float:
        dt = min(max(t - self.t, 0.0), 0.5)
        if self.speed is not None and speed != self.speed:
            was = self.beat * self.speed + self.offset + self.slip
            self.offset = 4.0 * round((was - self.beat * speed) / 4.0)
            self.slip = was - self.beat * speed - self.offset
        self.slip *= math.exp(-dt / 0.35)
        self.speed, self.beat, self.t = speed, beat, t
        return beat * speed + self.offset + self.slip
