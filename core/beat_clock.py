"""Beat clock — where we are in the music (BPM + beat position), for tempo-synced effects.

Two sources, Link being strictly OPTIONAL:
  * internal  : manual BPM (spin box / tap tempo), free-running on the wall clock.
  * Ableton Link : follows the tempo and bar phase of the session (Traktor, HeavyM…)
    over the local network. Needs the `LinkPython-extern` package (`import link`);
    when it is missing, or Link is off, or nobody else is in the session, the
    internal clock keeps everything running — no visual ever depends on Link.

The AV only LISTENS: it never pushes a tempo change into the session.

Export (offline, frame by frame) never uses the wall clock or Link: the beat is
derived from the track time and the manual BPM, so renders are reproducible.
"""
from __future__ import annotations

import time

try:                                    # optional dependency
    import link as _link                # LinkPython-extern
    LINK_AVAILABLE = True
except Exception:                       # ImportError, or a broken native lib
    _link = None
    LINK_AVAILABLE = False

QUANTUM = 4.0                           # beats per bar (4/4)
BPM_MIN, BPM_MAX = 40.0, 240.0


class BeatClock:
    def __init__(self, bpm: float = 128.0):
        self._bpm = float(bpm)
        # Internal clock: beat = anchor_beat + (now - anchor_t) * bpm / 60.
        # Re-anchored on every tempo change so the beat never jumps.
        self._anchor_t = time.perf_counter()
        self._anchor_beat = 0.0
        self._taps: list[float] = []
        self._link = None

    # ── Manual tempo ────────────────────────────────────────────
    @property
    def manual_bpm(self) -> float:
        return self._bpm

    def set_bpm(self, bpm: float) -> None:
        bpm = min(max(float(bpm), BPM_MIN), BPM_MAX)
        now = time.perf_counter()
        self._anchor_beat = self._internal_beat(now)
        self._anchor_t = now
        self._bpm = bpm

    def tap(self) -> float | None:
        """Tap tempo. Returns the new BPM once 2+ taps are close enough, else None.
        The tap also realigns the internal beat: a tap lands on a beat."""
        now = time.perf_counter()
        if self._taps and now - self._taps[-1] > 2.0:
            self._taps.clear()                  # long pause → new tap series
        self._taps.append(now)
        self._taps = self._taps[-8:]
        if len(self._taps) < 2:
            return None
        span = self._taps[-1] - self._taps[0]
        bpm = 60.0 * (len(self._taps) - 1) / span
        self.set_bpm(bpm)
        self._anchor_beat = round(self._anchor_beat)  # snap the phase to the tap
        return self._bpm

    def resync(self) -> None:
        """Restart the internal bar at beat 1 now (manual phase alignment)."""
        self._anchor_t = time.perf_counter()
        self._anchor_beat = 0.0

    # ── Link ────────────────────────────────────────────────────
    @property
    def link_enabled(self) -> bool:
        return self._link is not None and self._link.enabled

    def set_link_enabled(self, on: bool) -> bool:
        """Join / leave the Link session. Returns the actual state."""
        if not LINK_AVAILABLE:
            return False
        if on:
            if self._link is None:
                self._link = _link.Link(self._bpm)
            self._link.enabled = True
        elif self._link is not None:
            self._link.enabled = False
        return self.link_enabled

    @property
    def link_peers(self) -> int:
        return self._link.numPeers() if self.link_enabled else 0

    def _link_session(self):
        """(bpm, beat) from Link, only when another app shares the session."""
        if not self.link_enabled or self._link.numPeers() == 0:
            return None
        s = self._link.captureAppSessionState()
        now = self._link.clock().micros()
        return s.tempo(), s.beatAtTime(now, QUANTUM)

    # ── Reading the clock ───────────────────────────────────────
    def _internal_beat(self, now: float) -> float:
        return self._anchor_beat + (now - self._anchor_t) * self._bpm / 60.0

    def now(self) -> tuple[float, float, str]:
        """Live reading: (bpm, beat, source) with source 'link' or 'interne'."""
        sess = self._link_session()
        if sess is not None:
            return sess[0], sess[1], "link"
        return self._bpm, self._internal_beat(time.perf_counter()), "interne"

    def beat_for_time(self, t: float) -> float:
        """Offline reading for export: beat from the track time and the manual BPM."""
        return t * self._bpm / 60.0

    def close(self) -> None:
        if self._link is not None:
            self._link.enabled = False
            self._link = None


# Single clock shared by the preview, the output window and the UI.
CLOCK = BeatClock()
