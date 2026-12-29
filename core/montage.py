"""Montage — presets placed on the track's own timeline, like clips in a video editor.

Pure logic (no Qt). Each clip covers [start, end) in seconds of the audio file; clips
never overlap, gaps are allowed (the last applied preset just stays on screen).
Positions are stored in seconds so they never move when the tempo analysis changes;
snapping to beats / bars is the editor's job (ui.montage).
"""
from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path

MIN_CLIP_S = 0.05


@dataclass(eq=False)        # identity matters: the editor follows a clip across edits
class Clip:
    preset: str             # path of the preset .json
    start: float
    end: float

    @property
    def name(self) -> str:
        return Path(self.preset).stem

    @property
    def length(self) -> float:
        return self.end - self.start


class Montage:
    VERSION = 1

    def __init__(self, clips: list[Clip] | None = None):
        self.clips: list[Clip] = sorted(clips or [], key=lambda c: c.start)

    def sort(self) -> None:
        self.clips.sort(key=lambda c: c.start)

    def clip_at(self, t: float) -> int | None:
        """Index of the clip covering t, or None (gap / before the first / after the last)."""
        starts = [c.start for c in self.clips]
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and t < self.clips[i].end:
            return i
        return None

    def free_span(self, t: float, ignore: Clip | None = None) -> tuple[float, float]:
        """Largest gap around t, between neighbouring clips (ignoring `ignore`)."""
        lo, hi = 0.0, float("inf")
        for c in self.clips:
            if c is ignore:
                continue
            if c.end <= t:
                lo = max(lo, c.end)
            elif c.start >= t:
                hi = min(hi, c.start)
            else:                               # t is inside c
                return t, t
        return lo, hi

    def neighbours(self, clip: Clip) -> tuple[float, float]:
        """(end of the previous clip, start of the next one) around `clip`."""
        lo, hi = 0.0, float("inf")
        for c in self.clips:
            if c is clip:
                continue
            if c.end <= clip.start + 1e-9:
                lo = max(lo, c.end)
            elif c.start >= clip.end - 1e-9:
                hi = min(hi, c.start)
        return lo, hi

    # ── File ────────────────────────────────────────────────────
    def to_dict(self, audio_path: str | None = None) -> dict:
        return {"version": self.VERSION, "audio": audio_path,
                "clips": [{"preset": c.preset, "start": round(c.start, 4),
                           "end": round(c.end, 4)} for c in self.clips]}

    def save(self, path: str, audio_path: str | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(audio_path), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Montage":
        with open(path) as f:
            data = json.load(f)
        clips = []
        for cd in data.get("clips", []):
            p = cd.get("preset")
            if not p:
                continue
            if not Path(p).exists():        # portable: same name next to the montage
                cand = Path(path).parent / Path(p).name
                if cand.exists():
                    p = str(cand)
            s, e = float(cd.get("start", 0)), float(cd.get("end", 0))
            if e - s >= MIN_CLIP_S:
                clips.append(Clip(p, s, e))
        return cls(clips)
