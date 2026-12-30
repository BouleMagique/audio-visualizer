"""Tempo-driven modes (17+): they draw, follow the beat and the sound, and every
setting reaches the picture. `--planche file` also writes a contact sheet."""
import dataclasses
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import moderngl
import numpy as np

from config.beat_modes import BEAT_MODES, SRC_KICK, SRC_LOW, SRC_NONE, SRC_TEMPO, params
from core.fft import SPEC_FREQS, SpecBars
from core.layer import Layer, LayerManager
from core.react import AudioReact, BeatPhase
from render.renderer import Renderer

W, H, BPM = 480, 270, 150


def bars(beat: float) -> np.ndarray:
    """A kick on every beat over a steady background."""
    k = np.exp(-6.0 * (beat % 1.0))
    db = -30.0 + np.where(SPEC_FREQS < 120, 24.0 * k - 6.0, 4.0 * np.sin(beat * 9.0))
    b = np.full(256, 0.5, np.float32).view(SpecBars)
    b.spec_db = db
    b.bar_freqs = np.geomspace(20, 16000, 256)
    return b


def renderer(w=W, h=H) -> Renderer:
    return Renderer(w, h, moderngl.create_standalone_context(backend="egl", device_index=int(os.environ.get("GPU", 0))))


def draw(r, mode, beat=5.3, frames=20, **settings) -> np.ndarray:
    lm = LayerManager()
    layer = lm.add_layer(mode)
    for k, v in settings.items():
        assert hasattr(layer, k), k
        setattr(layer, k, v)
    for i in range(frames):
        b = beat - (frames - 1 - i) / 60 * BPM / 60
        r.render_composition(lm, bars(b), 0.5, time=10 + i / 60, beat=b)
    px = np.frombuffer(r.read_frame(), np.uint8).reshape(r.height, r.width, 3).astype(int)
    r.release_layer_state(layer.id)
    return px


def test_react():
    a, hits, prev = AudioReact(), 0, 0.0
    low = []
    for i in range(600):
        b = i / 60 * BPM / 60
        lv = a.update(i / 60, bars(b).spec_db, b, 200, 2000, (1, 1, 1), 0.11)
        hits += lv[SRC_KICK] > prev + 0.3
        prev = lv[SRC_KICK]
        low.append(lv[SRC_LOW])
    assert 23 <= hits <= 25, f"{hits} kicks for 25 beats"
    assert np.ptp(low[120:]) > 0.6
    for i in range(300):
        lv = a.update(10 + i / 60, None, 0.0, 200, 2000, (1, 1, 1), 0.11)
    assert lv[SRC_KICK:].max() < 0.01, "silence must be still"


def test_phase():
    p = BeatPhase()
    assert p.update(0, 7.0, 1.0) == 7.0
    last = p.update(0.01, 7.01, 1.0)
    assert abs(p.update(0.02, 7.02, 4.0) - last) < 0.2, "no jump when the speed changes"
    end = p.update(9.0, 30.0, 4.0)
    for i in range(20):
        end = p.update(9.0 + i / 2, 30.0, 4.0)
    assert abs(end / 4 - round(end / 4)) < 1e-3, "back on the bar"


def test_modes():
    r = renderer()
    for mode, m in BEAT_MODES.items():
        ref = draw(r, mode)
        assert (ref.max(axis=2) > 40).mean() > 0.2, f"{m.name}: almost black"
        assert np.abs(draw(r, mode) - ref).max() <= 1, f"{m.name}: not repeatable"
        for p in params(m):
            v = getattr(Layer(), p.field)
            hi, lo = p.hi / p.div, p.lo / p.div
            v2 = hi if hi - v > v - lo else lo
            extra = {}
            if p.field.endswith("_amt"):
                extra[p.field[:-4] + "_src"] = SRC_TEMPO
                v2 = 3.0
            v2 = int(v2) if p.div == 1 else v2
            d = np.abs(draw(r, mode, **{p.field: v2}, **extra) - ref).mean()
            assert d > 0.15, f"{m.name}: « {p.label} » does nothing ({d:.3f})"
        for common in (dict(symmetry=6), dict(polar=1.0), dict(hue=0.4), dict(rotation=1.0),
                       dict(palette_name="Perso. Amplitude")):
            assert np.abs(draw(r, mode, **common) - ref).mean() > 1.0, (m.name, common)
        off = {x.field + "_src": SRC_NONE for x in m.reacts}
        kick = {x.field + "_src": SRC_KICK for x in m.reacts}
        amt = {x.field + "_amt": 1.0 for x in m.reacts}
        assert np.abs(draw(r, mode, 5.05, **kick, **amt) - draw(r, mode, 5.05, **off)).mean() > 0.5
    # back to an ordinary mode on the same layer: full-size texture again
    lm = LayerManager(); l = lm.add_layer(17)
    r.render_composition(lm, bars(0), 0.5, time=0, beat=0)
    l.mode = 0
    r.render_composition(lm, bars(0), 0.5, time=0, beat=0)
    assert r._state_for(l.id).fbo.size == (W, H)
    r.release()


def cost(size=(1920, 1080)):
    r = renderer(*size)
    for mode, m in BEAT_MODES.items():
        res = next(p.field for p in m.params if p.field.endswith("_res"))
        for scale in (1.0, getattr(Layer(), res)):
            lm = LayerManager(); l = lm.add_layer(mode); setattr(l, res, scale)
            q, ms = r.ctx.query(time=True), []
            for i in range(24):
                with q:
                    r.render_composition(lm, bars(i * 1.37), 0.5, time=i, beat=i * 1.37)
                ms.append(q.elapsed / 1e6)
            print(f"{m.name:16} {scale:4.0%}  median {np.median(ms[3:]):5.1f} ms  max {max(ms[3:]):5.1f} ms")
    r.release()


if __name__ == "__main__":
    t = time.time(); renderer().release(); print(f"renderer init {time.time() - t:.2f} s")
    test_react(); test_phase(); test_modes()
    print("OK")
    cost()
    if "--planche" in sys.argv:
        from PIL import Image
        r = renderer(960, 540)
        sheet = Image.new("RGB", (1920, 540 * len(BEAT_MODES)))
        for row, mode in enumerate(BEAT_MODES):
            for c, beat in enumerate((2.5, 13.1)):
                sheet.paste(Image.fromarray(draw(r, mode, beat).astype(np.uint8)), (960 * c, 540 * row))
        sheet.save(sys.argv[-1])
