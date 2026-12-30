"""Undo / redo history of whole-state snapshots (no Qt here).

The UI polls its state instead of recording every control: anything that changes a
layer (sliders, LFO popup, dragging, colours, presets…) is caught without a hook.
A snapshot is any object with `key` (what counts as a change) — the rest of it, such
as the selection or the value an LFO gives a field, comes along but makes no step.
"""
from __future__ import annotations


class History:
    LIMIT = 100

    def __init__(self, state):
        self.current = state
        self._auto = False      # current state = preset put there by the sequence, untouched
        self._pending = None    # changed state seen at the last poll
        self._undo: list = []
        self._redo: list = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _push(self, state):
        self._undo.append(self.current)
        del self._undo[:-self.LIMIT]
        self._redo.clear()
        self.current, self._auto = state, False

    def poll(self, state, busy: bool) -> None:
        """Called a few times per second. One step per gesture: a change is recorded
        once it holds still and no mouse button is down (`busy`)."""
        if state.key == self.current.key:
            self.current = state            # follow the selection
            self._pending = None
        elif busy or self._pending is None or state.key != self._pending.key:
            self._pending = state
        else:
            self.commit(state)

    def commit(self, state) -> None:
        """Record `state` now if it differs from the current one."""
        self._pending = None
        if state.key != self.current.key:
            self._push(state)
        else:
            self.current = state

    def replace_auto(self, state) -> None:
        """The sequence / montage just put a preset in place. Its own changes are not
        steps, but a look made by hand before that stays reachable."""
        self._pending = None
        if not self._auto:
            self._push(state)
        self._redo.clear()
        self.current, self._auto = state, True

    def rebase(self, state) -> None:
        """Take `state` as the current one without recording a step."""
        self._pending = None
        self.current = state

    def step(self, back: bool):
        """→ the state to restore, or None. Commit first."""
        src, dst = (self._undo, self._redo) if back else (self._redo, self._undo)
        if not src:
            return None
        dst.append(self.current)
        self.current, self._auto = src.pop(), False
        return self.current
