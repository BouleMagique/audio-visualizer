"""Preset files (JSON) — parsing shared by the UI, the preset timeline and the export.

A preset = the layer stack + the global background / centre images. Parsing is kept
free of Qt/GL so it can be cached ahead of time (the timeline preloads every preset
of a sequence so a change on the downbeat costs no disk I/O).
"""
from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from core.layer import BGLayer, Layer, migrate_layer_dict


@dataclass
class PresetData:
    path: str
    layer_dicts: list[dict]                 # raw layer fields (fresh Layers built on demand)
    bg: dict = field(default_factory=dict)  # BGLayer.settings(), missing keys = defaults
    bg_path: str | None = None              # resolved background image (or None)
    center_path: str | None = None          # resolved centre image (or None)
    freq: dict | None = None                # bar ↔ frequency layout (None: older preset)

    @property
    def name(self) -> str:
        return Path(self.path).stem

    def make_layers(self) -> list[Layer]:
        """New Layer objects every call: the LFO writes into layer fields, so and
        the UI edits the nested LFO dicts, so two uses must never share anything."""
        return [Layer(**copy.deepcopy(d)) for d in self.layer_dicts]

    def apply_bg(self, bg: BGLayer) -> None:
        """Background settings (not the image). Copied: the LFO dicts get edited."""
        for k, v in copy.deepcopy(self.bg).items():
            setattr(bg, k, v)


def _read_freq(raw) -> dict | None:
    """Validated {use_cqt, bass_split, bass_split_hz, bins_per_octave} (FFTProcessor args)."""
    try:
        return {"use_cqt": bool(raw["use_cqt"]), "bass_split": float(raw["bass_split"]),
                "bass_split_hz": float(raw["bass_split_hz"]),
                "bins_per_octave": int(raw["bins_per_octave"])}
    except (KeyError, TypeError, ValueError):
        return None


def _resolve(p, preset_path: str) -> str | None:
    # absolute path as saved → else same file name next to the preset (portable
    # presets) → else drop it (avoids a missing file at export)
    if not p:
        return None
    if Path(p).exists():
        return str(p)
    cand = Path(preset_path).parent / Path(p).name
    return str(cand) if cand.exists() else None


def load_preset(path: str) -> PresetData:
    """Read + validate a preset file. Raises ValueError if it holds no usable layer."""
    with open(path) as f:
        data = json.load(f)
    # Only keep keys that still exist on Layer, so older presets load gracefully.
    valid = {f.name for f in dataclasses.fields(Layer)}
    dicts = []
    for ld in data.get("layers", []):
        ld = migrate_layer_dict(ld)
        clean = {k: v for k, v in ld.items() if k in valid and k != "id"}
        try:
            Layer(**clean)                  # validate once
        except Exception:
            continue
        dicts.append(clean)
    if not dicts:
        raise ValueError("Preset vide ou invalide.")
    bg = data.get("bg", {}) or {}
    return PresetData(
        path=str(path),
        layer_dicts=dicts,
        bg={k: bg.get(k, v) for k, v in BGLayer().settings().items()},
        bg_path=_resolve(bg.get("image_path"), path),
        center_path=_resolve(data.get("center_image_path"), path),
        freq=_read_freq(data.get("freq")),
    )
