"""Beat clock — where we are in the music (BPM + beat position), for tempo-synced effects.

Three sources, by priority (Link being strictly OPTIONAL):
  * file      : tempo map of the loaded track (core.tempo, analysed at load), read
    at the playhead — beats follow the music across pause and seek.
  * internal  : manual BPM (spin box / tap tempo), free-running on the wall clock.
  * Ableton Link : follows the tempo and bar phase of the session (Traktor, HeavyM…)
    over the local network. Needs the `LinkPython-extern` package (`import link`);
    when it is missing, or Link is off, or nobody else is in the session, the
    internal clock keeps everything running — no visual ever depends on Link.

The AV only LISTENS: it never pushes a tempo change into the session.

Export (offline, frame by frame) never uses the wall clock or Link: the beat is
derived from the track time and the tempo map (or the manual BPM), so renders are
reproducible.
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
        # File source: tempo map of the loaded track + a function giving the playhead
        # (seconds). Leads the clock when enabled: beats follow the music, also
        # across pause and seek.
        self._file_map = None
        self._file_pos = None
        self._file_offset = 0.0         # whole beats, moved by resync() to set the "1"
        self.file_enabled = True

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
        """Restart the internal bar at beat 1 now (manual phase alignment).
        Following a file: the nearest detected beat becomes the "1" of the bar."""
        f = self._file_session()
        if f is not None:
            self._file_offset -= round(f[1]) % QUANTUM
            return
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

    # ── File ────────────────────────────────────────────────────
    def set_file(self, tempo_map, position_fn) -> None:
        self._file_map, self._file_pos, self._file_offset = tempo_map, position_fn, 0.0

    def clear_file(self) -> None:
        self._file_map = self._file_pos = None
        self._file_offset = 0.0

    @property
    def file_map(self):
        return self._file_map

    def _file_session(self):
        if not self.file_enabled or self._file_map is None or self._file_pos is None:
            return None
        t = self._file_pos()
        return self._file_map.bpm_at(t), self._file_map.beat_at(t) + self._file_offset

    # ── Reading the clock ───────────────────────────────────────
    def _internal_beat(self, now: float) -> float:
        return self._anchor_beat + (now - self._anchor_t) * self._bpm / 60.0

    def now(self) -> tuple[float, float, str]:
        """Live reading: (bpm, beat, source) with source 'fichier', 'link' or 'interne'."""
        f = self._file_session()
        if f is not None:
            return f[0], f[1], "fichier"
        sess = self._link_session()
        if sess is not None:
            return sess[0], sess[1], "link"
        return self._bpm, self._internal_beat(time.perf_counter()), "interne"

    def beat_for_time(self, t: float) -> float:
        """Offline reading for export: the file's tempo map when followed, else the
        track time and the manual BPM."""
        if self.file_enabled and self._file_map is not None:
            return self._file_map.beat_at(t) + self._file_offset
        return t * self._bpm / 60.0

    def close(self) -> None:
        if self._link is not None:
            self._link.enabled = False
            self._link = None


# Single clock shared by the preview, the output window and the UI.
CLOCK = BeatClock()
