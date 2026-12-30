"""Camera of the "Voyage fractal" mode.

The path of each world was searched ahead (tools/bake_voyage.py) through the widest
gaps, for every value of the morph up to 100. It loops with space, every LOOP units.
"""
import math
from pathlib import Path

import numpy as np

LOOP = 40.0
SPEED = 0.62                    # units per beat at speed 1
_FILE = Path(__file__).parent.parent / "render" / "shaders" / "voyage_path.npy"


def load_paths() -> np.ndarray:
    """(world, step, xy), float32; world 0 = the travel through all five."""
    return np.load(_FILE).astype("f4")


class Voyage:
    """Where the camera is, and where the morph is. Both add up from frame to frame, so
    changing a speed (LFO included) never makes the picture jump."""

    def __init__(self):
        self.beat: float | None = None
        self.z = 0.0
        self.morph = 0.0

    def update(self, beat: float, speed: float, morph_speed: float) -> None:
        step = 0.0 if self.beat is None else beat - self.beat
        if self.beat is None or abs(step) > 2.0:    # start or seek: same place every time
            self.z, self.morph = beat * SPEED * speed, beat * morph_speed
        else:
            self.z += step * SPEED * speed
            self.morph += step * morph_speed
        self.beat = beat

    def constants(self, amount: float) -> tuple:
        """What "Morph C" adds to the constants of the formulas."""
        a = self.morph * math.tau / 16.0
        return tuple(amount * s for s in (math.sin(a), math.sin(a * 0.73 + 2.0), math.sin(a * 0.57 + 4.0)))

    def camera(self, path: np.ndarray, speed: float, jolt: float, look: float) -> tuple:
        """Position, right, up, front."""
        def at(z, soft=0.0):
            if soft:                                # mean of a stretch: a calmer line
                return sum(at(z + soft * o) for o in (-1.0, -0.5, 0.0, 0.5, 1.0)) / 5.0
            u = z / LOOP * len(path)
            i, f = math.floor(u), u - math.floor(u)
            a, b, c, d = (path[(i + o) % len(path)].astype(float) for o in (-1, 0, 1, 2))
            return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))

        fr = self.beat % 1.0
        ease = (1.0 - math.exp(-4.0 * fr)) / (1.0 - math.exp(-4.0))
        z = self.z + SPEED * speed * 0.55 * jolt * (ease - fr)
        ro = np.append(at(z), z)
        front = np.append(at(z + 0.55, 0.3), z + 0.55) - ro
        front /= np.linalg.norm(front)
        t = z * math.tau / LOOP * 2.0
        front += 0.30 * look * np.array([math.sin(t * 2.0), 0.7 * math.sin(t * 3.0 + 1.0), 0.0])
        front /= np.linalg.norm(front)
        roll = look * (0.45 * math.sin(t) + 0.8 * float(at(z + 0.9, 0.3)[0] - at(z, 0.3)[0]))
        right = np.cross((math.sin(roll), math.cos(roll), 0.0), front)
        right /= np.linalg.norm(right)
        ro[2] %= LOOP
        return ro, right, np.cross(front, right), front
