"""Tempo map of an audio file, computed once when the file is loaded.

Never one global BPM: the track is cut into ~20 s windows (hop 10 s), each gets its
own tempo, and neighbouring windows with the same tempo are merged into sections.
Every section is phase-aligned on the detected beats, and beat numbers run on
continuously from one section to the next, so beat(t) is a smooth function of the
track time: the preview reads it at the playhead, the export at the frame time.

Pure numpy, no librosa. ~1-3 s per hour of audio.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

_TARGET_SR = 11025
_FRAME = 512
_ENV_FPS = 200.0
_WIN_S, _HOP_S = 20.0, 10.0
_BPM_LO, _BPM_HI = 80.0, 200.0
_PRIOR_BPM = 140.0            # mild preference against octave errors (electronic music)
_FRAME_CENTER = 0.75 * _FRAME / _TARGET_SR   # s: flux peaks when the kick nears the frame end
_MIN_SECTION_WIN = 4           # windows (hop 10 s) → sections last ≥ ~40 s
_SAME_TEMPO = 1.0             # BPM: windows closer than this belong to one section


@dataclass
class Section:
    start: float               # seconds (first section starts at 0)
    bpm: float
    anchor_t: float            # time of a detected beat inside the section
    anchor_beat: float         # its (integer) beat number

    def beat_at(self, t: float) -> float:
        return self.anchor_beat + (t - self.anchor_t) * self.bpm / 60.0


class TempoMap:
    def __init__(self, sections: list[Section]):
        self.sections = sections
        self._starts = [s.start for s in sections]

    def _section(self, t: float) -> Section:
        i = max(0, bisect.bisect_right(self._starts, t) - 1)
        return self.sections[i]

    def bpm_at(self, t: float) -> float:
        return self._section(t).bpm

    def beat_at(self, t: float) -> float:
        return self._section(t).beat_at(t)

    def summary(self) -> str:
        bpms = sorted({round(s.bpm, 1) for s in self.sections})
        if len(bpms) == 1:
            return f"{bpms[0]:.1f} BPM"
        return f"{bpms[0]:.1f}–{bpms[-1]:.1f} BPM · {len(self.sections)} sections"


# ── analysis ─────────────────────────────────────────────────────
def _local_mean_removed(env: np.ndarray, fps: float) -> np.ndarray:
    w = max(1, int(fps))
    env = env - np.convolve(env, np.ones(w) / w, mode="same")
    return np.maximum(env, 0.0)


def onset_envelope(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Spectral-flux onset strength at ~200 frames/s.

    Returns (full-band env, low-band env, fps). The full band finds the tempo (hats
    and snares help); the low band (< ~150 Hz, kicks) puts the beats on the kicks
    and not on the off-beat hats."""
    factor = max(1, int(round(sr / _TARGET_SR)))
    n = len(mono) // factor * factor
    x = mono[:n].reshape(-1, factor).mean(axis=1).astype(np.float32)  # crude decimation
    sr2 = sr / factor
    hop = max(1, int(round(sr2 / _ENV_FPS)))
    fps = sr2 / hop
    n_frames = max(0, (len(x) - _FRAME) // hop + 1)
    if n_frames < 2:
        z = np.zeros(0, dtype=np.float32)
        return z, z, fps
    win = np.hanning(_FRAME).astype(np.float32)
    env = np.empty(n_frames, dtype=np.float32)
    low = np.empty(n_frames, dtype=np.float32)
    lo_bin = max(2, int(round(150.0 * _FRAME / sr2)) + 1)
    prev = None
    chunk = 8192
    for a in range(0, n_frames, chunk):
        b = min(n_frames, a + chunk)
        idx = (np.arange(a, b) * hop)[:, None] + np.arange(_FRAME)[None, :]
        spec = np.log1p(100.0 * np.abs(np.fft.rfft(x[idx] * win, axis=1)))
        if prev is None:
            prev = spec[:1]
        d = np.diff(np.vstack([prev, spec]), axis=0)
        d = np.maximum(d, 0.0)
        env[a:b] = d.sum(axis=1)
        low[a:b] = d[:, 1:lo_bin].sum(axis=1)
        prev = spec[-1:]
    return _local_mean_removed(env, fps), _local_mean_removed(low, fps), fps


def _window_tempo(seg: np.ndarray, fps: float) -> tuple[float, float]:
    """(bpm, confidence) of one window, by autocorrelation + harmonic comb."""
    seg = seg - seg.mean()
    if not np.any(seg):
        return 0.0, 0.0
    n = len(seg)
    f = np.fft.rfft(seg, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    lag_lo = int(fps * 60.0 / _BPM_HI)
    lag_hi = min(int(fps * 60.0 / _BPM_LO) + 1, n // 4)
    lags = np.arange(lag_lo, lag_hi)
    score = np.zeros(len(lags))
    for k, w in ((1, 1.0), (2, 0.5), (4, 0.25)):     # beat, 2 beats, bar
        li = lags * k
        ok = li < n
        score[ok] += w * ac[li[ok]]
    bpms = 60.0 * fps / lags
    score *= np.exp(-0.5 * (np.log2(bpms / _PRIOR_BPM) / 1.0) ** 2)
    i = int(np.argmax(score))
    lag = float(lags[i])
    if 0 < i < len(lags) - 1:                           # sub-frame peak (parabola)
        y0, y1, y2 = ac[lags[i] - 1], ac[lags[i]], ac[lags[i] + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den
    return 60.0 * fps / lag, float(score[i])


def _refine_bpm(env: np.ndarray, fps: float, a: int, b: int, bpm: float) -> tuple[float, float]:
    """Fine BPM + phase over a whole section: maximise onset energy on the beat grid."""
    seg = np.convolve(env[a:b], [0.25, 0.5, 0.25], mode="same")
    best = (-1.0, bpm, 0.0)

    def search(cands):
        nonlocal best
        for cand in cands:
            period = 60.0 * fps / cand
            nb = int((len(seg) - 1 - period) / period)
            if nb < 4:
                continue
            ks = np.arange(nb) * period
            for ph in np.arange(0.0, period, 1.0):
                v = float(seg[(ks + ph).astype(int)].sum())
                if v > best[0]:
                    best = (v, cand, ph)

    search(np.arange(bpm - 0.6, bpm + 0.6001, 0.02))       # coarse
    c = best[1]
    search(np.arange(c - 0.03, c + 0.0301, 0.002))         # fine: long sections drift otherwise
    _, cand, ph = best
    return float(cand), (a + ph) / fps


def _grid_fit(env: np.ndarray, fps: float, sec: Section, f0: int, f1: int) -> np.ndarray:
    """Per-frame onset energy weighted by closeness to sec's beat grid, frames f0..f1."""
    t = (np.arange(f0, f1) + _FRAME_CENTER * fps) / fps
    ph = (sec.beat_at(t) + 0.5) % 1.0 - 0.5
    return env[f0:f1] * np.exp(-0.5 * (ph / 0.06) ** 2)


def analyze(mono: np.ndarray, sr: int) -> TempoMap | None:
    env, low, fps = onset_envelope(mono, sr)
    if len(env) < fps * 8:
        return None
    # Phase/beat placement uses the kicks when there are any, else everything.
    place = low if low.sum() > 0.05 * env.sum() else env
    win, hop = int(_WIN_S * fps), int(_HOP_S * fps)
    starts = list(range(0, max(1, len(env) - win + 1), hop)) or [0]
    est = [_window_tempo(env[s:s + win], fps) for s in starts]
    bpms = np.array([e[0] for e in est])
    conf = np.array([e[1] for e in est])
    good = conf > 0.05
    if not good.any():
        return None
    # Quiet/beatless windows (intro, break) take the tempo of their neighbours.
    idx = np.arange(len(bpms))
    bpms = np.interp(idx, idx[good], bpms[good])
    if len(bpms) >= 3:                                   # median-3 smoothing
        padded = np.concatenate([bpms[:1], bpms, bpms[-1:]])
        bpms = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)

    # Group consecutive windows with the same tempo.
    groups: list[list[int]] = [[0]]
    for i in range(1, len(bpms)):
        ref = float(np.median(bpms[groups[-1]]))
        if abs(bpms[i] - ref) < _SAME_TEMPO:
            groups[-1].append(i)
        else:
            groups.append([i])

    # A real tempo change in a mix lasts: groups shorter than _MIN_SECTION_WIN windows
    # (a break, a 2/3 or 1/2 misread) are folded into their neighbour.
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for gi, g in enumerate(groups):
            if len(g) < _MIN_SECTION_WIN:
                j = gi - 1 if gi > 0 else gi + 1
                tgt = groups[j]
                groups[j] = sorted(tgt + g)
                del groups[gi]
                changed = True
                break
    # Merging may have put two same-tempo groups side by side.
    merged = [groups[0]]
    for g in groups[1:]:
        if abs(np.median(bpms[g]) - np.median(bpms[merged[-1]])) < _SAME_TEMPO:
            merged[-1] = merged[-1] + g
        else:
            merged.append(g)
    groups = merged
    bpms_in = bpms
    for g in groups:                     # windows inside a group share its tempo
        bpms_in[g] = np.median([b for b in bpms[g]])

    # Tempo + phase of each group, measured on its own core (overlaps excluded).
    secs: list[Section] = []
    for gi, g in enumerate(groups):
        a = starts[g[0]] + (win if gi else 0)
        a = min(a, starts[g[-1]])
        b = starts[g[-1]] + win if gi < len(groups) - 1 else len(env)
        b = min(max(b, a + 4 * hop), len(env))
        bpm, ph_t = _refine_bpm(place, fps, a, b, float(np.median(bpms[g])))
        secs.append(Section(0.0, round(bpm, 3), ph_t + _FRAME_CENTER, 0.0))

    # Boundaries: in the zone where both tempos are plausible, cut where the old grid
    # stops fitting the kicks and the new one starts.
    for i in range(1, len(secs)):
        g = groups[i]
        z0 = max(0, starts[g[0]] - hop)
        z1 = min(len(env), starts[g[0]] + win + hop)
        fa = np.cumsum(_grid_fit(place, fps, secs[i - 1], z0, z1))
        fb = np.cumsum(_grid_fit(place, fps, secs[i], z0, z1)[::-1])[::-1]
        k = int(np.argmax(fa + np.append(fb[1:], 0.0)))
        secs[i].start = max((z0 + k + 1) / fps, secs[i - 1].start)

    # Beat numbers run on across sections; the first detected beat sits on a bar line.
    s0 = secs[0]
    s0.anchor_beat = 0.0
    first = s0.beat_at(0.0)
    s0.anchor_beat = -np.floor(first / 4.0) * 4.0 if first < 0 else 0.0
    for i in range(1, len(secs)):
        prev, cur = secs[i - 1], secs[i]
        cur.anchor_beat = float(round(prev.beat_at(cur.anchor_t)))
        # Keep beat(t) continuous at the boundary: the new grid is continued
        # from the previous one's beat count at the cut.
        cur.anchor_beat = float(round(prev.beat_at(cur.start) - (cur.start - cur.anchor_t)
                                      * cur.bpm / 60.0))
    return TempoMap(secs)
