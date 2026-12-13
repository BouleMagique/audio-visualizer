"""Preset timeline — a sequence of (preset, length in beats) blocks played on the beat clock.

Pure logic (no Qt/GL): the player maps a beat position (core.beat_clock: Link or the
internal BPM live, track time × manual BPM at export) to "which block, which beat".
Blocks last a whole number of beats (4 = 1 bar), so every cut lands on a beat;
Play / Next / jumps take effect on the next bar line (beat 1).
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path

from core.beat_clock import QUANTUM

BAR_CHOICES = (1, 2, 4, 8, 16, 32, 64)        # menu « en mesures »
BEAT_CHOICES = (1, 2, 3, 4, 6, 8, 12, 16)      # menu « en temps »
DEFAULT_BEATS = 32                             # 8 mesures
LATE_TOLERANCE = 0.25   # pressing Play/Next up to ¼ beat after the "1" still takes this bar


@dataclass(eq=False)        # identity matters: the player follows a block across edits
class Block:
    preset: str             # path of the preset .json
    beats: int = DEFAULT_BEATS

    @property
    def name(self) -> str:
        return Path(self.preset).stem

    @property
    def length_label(self) -> str:
        return fmt_beats(self.beats)


def fmt_beats(n: int) -> str:
    """32 → '8 m', 6 → '6 t' (whole bars shown in bars)."""
    q = int(QUANTUM)
    return f"{n // q} m" if n % q == 0 else f"{n} t"


class Sequence:
    VERSION = 2             # v1 stored "bars", v2 "beats"

    def __init__(self, blocks: list[Block] | None = None, loop: bool = True):
        self.blocks: list[Block] = blocks or []
        self.loop = loop

    @property
    def total_beats(self) -> int:
        return sum(b.beats for b in self.blocks)

    def starts(self) -> list[int]:
        """Beat offset at which each block starts."""
        out, acc = [], 0
        for b in self.blocks:
            out.append(acc)
            acc += b.beats
        return out

    # ── File ────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        data = {"version": self.VERSION, "loop": self.loop,
                "blocks": [{"preset": b.preset, "beats": b.beats} for b in self.blocks]}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Sequence":
        with open(path) as f:
            data = json.load(f)
        blocks = []
        for bd in data.get("blocks", []):
            p = bd.get("preset")
            if not p:
                continue
            if not Path(p).exists():        # portable: same name next to the sequence
                cand = Path(path).parent / Path(p).name
                if cand.exists():
                    p = str(cand)
            if "beats" in bd:
                beats = int(bd["beats"])
            else:                           # v1 file: lengths in bars
                beats = int(bd.get("bars", 8)) * int(QUANTUM)
            blocks.append(Block(p, max(1, beats)))
        return cls(blocks, bool(data.get("loop", True)))


@dataclass
class Position:
    index: int              # block being played
    beat: int               # beat inside that block (0-based)
    frac: float             # progress inside the current beat 0..1
    ended: bool = False     # non-looping sequence ran past its end (holds the last block)

    def block_progress(self, beats: int) -> float:
        return min(1.0, (self.beat + self.frac) / max(beats, 1))


def _beat_to_take(beat: float) -> int:
    """Beat (absolute, on a bar line) where an action requested at `beat` takes
    effect: the next "1", or the current one if less than LATE_TOLERANCE beats past it."""
    q = int(QUANTUM)
    bar = math.floor(beat / q)
    return (bar if beat - bar * q < LATE_TOLERANCE else bar + 1) * q


class SequencePlayer:
    def __init__(self, seq: Sequence):
        self.seq = seq
        self.playing = False
        self._anchor_beat = 0       # absolute beat where block _anchor_idx starts
        self._anchor_idx = 0
        self._pending: tuple[int, int] | None = None   # (beat, index) scheduled jump

    # ── Transport ───────────────────────────────────────────────
    def start(self, beat: float, index: int = 0) -> int:
        """Arm playback: block `index` starts on the next bar. Returns that beat."""
        b = _beat_to_take(beat)
        self._anchor_beat, self._anchor_idx = b, index
        self._pending = None
        self.playing = True
        return b

    def start_at_beat(self, beat: int = 0, index: int = 0) -> None:
        """Export: the sequence starts exactly at `beat` (0 = start of the track)."""
        self._anchor_beat, self._anchor_idx, self._pending = beat, index, None
        self.playing = True

    def stop(self) -> None:
        self.playing = False
        self._pending = None

    def jump(self, beat: float, index: int) -> None:
        """Go to block `index` on the next bar."""
        if not self.seq.blocks:
            return
        index %= len(self.seq.blocks)
        if not self.playing:
            self.start(beat, index)
        else:
            self._pending = (_beat_to_take(beat), index)

    def next(self, beat: float) -> None:
        pos = self.position(beat)
        if pos is not None:
            self.jump(beat, pos.index + 1)

    @property
    def pending_index(self) -> int | None:
        return self._pending[1] if self._pending else None

    def reanchor(self, beat: float, block: Block | None, beat_in_block: int) -> None:
        """After the sequence was edited (reorder / add / delete / resize), keep the
        block that was playing at the same spot instead of jumping elsewhere."""
        if not self.playing or block is None:
            return
        if block in self.seq.blocks:
            idx = self.seq.blocks.index(block)
            beat_in_block = min(beat_in_block, block.beats - 1)
        else:                                   # the playing block was deleted
            idx, beat_in_block = 0, 0
        self._anchor_idx = idx
        self._anchor_beat = math.floor(beat) - beat_in_block
        if self._pending and self._pending[1] >= len(self.seq.blocks):
            self._pending = None

    # ── Where are we? ───────────────────────────────────────────
    def position(self, beat: float) -> Position | None:
        """Block / beat at `beat`. None if stopped, empty, or armed but not started yet."""
        blocks = self.seq.blocks
        if not self.playing or not blocks:
            return None
        b = math.floor(beat)
        frac = beat - b
        if self._pending and b >= self._pending[0]:
            self._anchor_beat, self._anchor_idx = self._pending
            self._pending = None
        if b < self._anchor_beat:
            return None                         # armed: waiting for the next "1"
        starts = self.seq.starts()
        total = self.seq.total_beats
        idx0 = min(self._anchor_idx, len(blocks) - 1)
        p = starts[idx0] + (b - self._anchor_beat)
        if p >= total:
            if not self.seq.loop:
                last = len(blocks) - 1
                return Position(last, blocks[last].beats - 1, 1.0, ended=True)
            p %= total
        i = bisect.bisect_right(starts, p) - 1
        return Position(i, p - starts[i], frac)
