"""Preset timeline — a sequence of (preset, length in bars) blocks played on the beat clock.

Pure logic (no Qt/GL): the player maps a beat position (core.beat_clock: Link or the
internal BPM live, track time × manual BPM at export) to "which block, which bar".
Every change happens on a bar line (beat 1), so cuts land on the musical grid.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path

from core.beat_clock import QUANTUM

BAR_CHOICES = (1, 2, 4, 8, 16, 32, 64)
LATE_TOLERANCE = 0.25   # pressing Play/Next up to ¼ beat after the "1" still takes this bar


@dataclass(eq=False)        # identity matters: the player follows a block across edits
class Block:
    preset: str             # path of the preset .json
    bars: int = 8

    @property
    def name(self) -> str:
        return Path(self.preset).stem


class Sequence:
    VERSION = 1

    def __init__(self, blocks: list[Block] | None = None, loop: bool = True):
        self.blocks: list[Block] = blocks or []
        self.loop = loop

    @property
    def total_bars(self) -> int:
        return sum(b.bars for b in self.blocks)

    def starts(self) -> list[int]:
        """Bar offset at which each block starts."""
        out, acc = [], 0
        for b in self.blocks:
            out.append(acc)
            acc += b.bars
        return out

    # ── File ────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        data = {"version": self.VERSION, "loop": self.loop,
                "blocks": [{"preset": b.preset, "bars": b.bars} for b in self.blocks]}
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
            blocks.append(Block(p, max(1, int(bd.get("bars", 8)))))
        return cls(blocks, bool(data.get("loop", True)))


@dataclass
class Position:
    index: int              # block being played
    bar: int                # bar inside that block (0-based)
    frac: float             # progress inside the current bar 0..1
    ended: bool = False     # non-looping sequence ran past its end (holds the last block)

    def block_progress(self, bars: int) -> float:
        return min(1.0, (self.bar + self.frac) / max(bars, 1))


def _bar_to_take(beat: float) -> int:
    """Bar on which an action requested at `beat` takes effect: the next "1",
    or the current one if we are less than LATE_TOLERANCE beats past it."""
    bar = math.floor(beat / QUANTUM)
    return bar if beat - bar * QUANTUM < LATE_TOLERANCE else bar + 1


class SequencePlayer:
    def __init__(self, seq: Sequence):
        self.seq = seq
        self.playing = False
        self._anchor_bar = 0        # absolute bar (beat // 4) where _anchor_idx starts
        self._anchor_idx = 0
        self._pending: tuple[int, int] | None = None   # (bar, index) scheduled jump

    # ── Transport ───────────────────────────────────────────────
    def start(self, beat: float, index: int = 0) -> int:
        """Arm playback: block `index` starts on the next bar. Returns that bar."""
        bar = _bar_to_take(beat)
        self._anchor_bar, self._anchor_idx = bar, index
        self._pending = None
        self.playing = True
        return bar

    def start_at_bar(self, bar: int = 0, index: int = 0) -> None:
        """Export: the sequence starts exactly at `bar` (0 = start of the track)."""
        self._anchor_bar, self._anchor_idx, self._pending = bar, index, None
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
            self._pending = (_bar_to_take(beat), index)

    def next(self, beat: float) -> None:
        pos = self.position(beat)
        if pos is not None:
            self.jump(beat, pos.index + 1)

    @property
    def pending_index(self) -> int | None:
        return self._pending[1] if self._pending else None

    def reanchor(self, beat: float, block: Block | None, bar_in_block: int) -> None:
        """After the sequence was edited (reorder / add / delete / resize), keep the
        block that was playing at the same spot instead of jumping elsewhere."""
        if not self.playing or block is None:
            return
        if block in self.seq.blocks:
            idx = self.seq.blocks.index(block)
            bar_in_block = min(bar_in_block, block.bars - 1)
        else:                                   # the playing block was deleted
            idx, bar_in_block = 0, 0
        self._anchor_idx = idx
        self._anchor_bar = math.floor(beat / QUANTUM) - bar_in_block
        if self._pending and self._pending[1] >= len(self.seq.blocks):
            self._pending = None

    # ── Where are we? ───────────────────────────────────────────
    def position(self, beat: float) -> Position | None:
        """Block / bar at `beat`. None if stopped, empty, or armed but not started yet."""
        blocks = self.seq.blocks
        if not self.playing or not blocks:
            return None
        q = beat / QUANTUM
        bar = math.floor(q)
        frac = q - bar
        if self._pending and bar >= self._pending[0]:
            self._anchor_bar, self._anchor_idx = self._pending
            self._pending = None
        if bar < self._anchor_bar:
            return None                         # armed: waiting for the next "1"
        starts = self.seq.starts()
        total = self.seq.total_bars
        idx0 = min(self._anchor_idx, len(blocks) - 1)
        p = starts[idx0] + (bar - self._anchor_bar)
        if p >= total:
            if not self.seq.loop:
                last = len(blocks) - 1
                return Position(last, blocks[last].bars - 1, 1.0, ended=True)
            p %= total
        i = bisect.bisect_right(starts, p) - 1
        return Position(i, p - starts[i], frac)
