"""Search the camera path of each world of "Voyage fractal" and write voyage_path.npy.
To run again only when render/shaders/voyage_worlds.glsl changes.

Slices of space are probed on the GPU, with the morph at rest and pushed in several
directions; then dynamic programming keeps the path that stays the furthest from walls."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import moderngl
import numpy as np
from scipy.ndimage import gaussian_filter1d

from core.voyage import _FILE, LOOP, Voyage

G, EXT, NZ, OUT = 72, 1.7, 1144, 572        # grid, half width, slices per loop, points kept
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def bake(ctx, prog, vao, fbo, world):
    prog["u_voy_world"].value = world
    v, dist = Voyage(), np.full((NZ, G, G), 9.0, "f4")
    for m in [None] + list(np.arange(10) * 7.3):
        v.beat, v.morph = 0.0, m or 0.0
        prog["u_m"].value = v.constants(0.0 if m is None else 1.0)
        for i in range(NZ):
            prog["u_z"].value = i * LOOP / NZ
            vao.render(moderngl.TRIANGLE_STRIP)
            d = np.frombuffer(fbo.read(components=1, dtype="f4"), "f4").reshape(G, G)
            np.minimum(dist[i], d, out=dist[i])
    yy, xx = (np.mgrid[0:G, 0:G] + 0.5) / G * 2 - 1
    z = (np.arange(NZ) / NZ * 2 * np.pi)[:, None, None]
    cost = 1 / (np.clip(dist, 0, 0.30) + 0.025) ** 1.6 + 200 * np.maximum(np.hypot(xx, yy) - 0.8, 0)
    # a target that wanders, so that the camera changes corridor
    cost = cost + (0 if world == 2 else 12) * np.hypot(xx - 0.62 * np.sin(8 * z), yy - 0.55 * np.sin(5 * z + 1.1))
    n = 3 * NZ                              # three laps: the middle one closes on itself
    acc, back = cost[0].copy(), np.zeros((n, G, G), "i1")
    for i in range(1, n):
        o = np.full((9, G, G), 1e18)
        for k, (dy, dx) in enumerate(SHIFTS):
            o[k, max(dy, 0):G + min(dy, 0), max(dx, 0):G + min(dx, 0)] = \
                acc[max(-dy, 0):G + min(-dy, 0), max(-dx, 0):G + min(-dx, 0)] + 1.6 * np.hypot(dy, dx)
        back[i] = o.argmin(0)
        acc = o.min(0) + cost[i % NZ]
    y, x = np.unravel_index(acc.argmin(), acc.shape)
    path = np.zeros((n, 2))
    for i in range(n - 1, -1, -1):
        path[i] = x, y
        dy, dx = SHIFTS[back[i, y, x]]
        y, x = y - dy, x - dx
    gap = np.abs(path[NZ] - path[2 * NZ]).max()
    lap = gaussian_filter1d(((path[NZ:2 * NZ] + 0.5) / G * 2 - 1) * EXT, 5, axis=0, mode="wrap")
    g = np.clip(((lap / EXT + 1) / 2 * G).astype(int), 0, G - 1)
    clear = dist[np.arange(NZ), g[:, 1], g[:, 0]]
    print(f"world {world}: worst clearance {clear.min():.3f}, median {np.median(clear):.3f}, "
          f"blocked {(clear < 0.03).mean():.1%}, moves {np.ptp(lap, 0).round(2)}, closes within {gap:.0f} cell", flush=True)
    return lap[::NZ // OUT]


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(__file__), "..", "render", "shaders", "voyage_worlds.glsl")
    ctx = moderngl.create_standalone_context(backend="egl", device_index=int(os.environ.get("GPU", 1)))
    prog = ctx.program(
        vertex_shader="#version 330 core\nin vec2 p; void main() { gl_Position = vec4(p, 0, 1); }",
        fragment_shader="#version 330 core\nconst float TAU = 6.2831853;\n"
        "mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }\n" + open(here).read()
        + "\nuniform float u_z; out float f;\nvoid main() { g_trap = vec4(9.0);"
        f" f = worlds(vec3((gl_FragCoord.xy / {G}.0 * 2.0 - 1.0) * {EXT}, u_z)); }}")
    vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4")), "2f", "p")])
    fbo = ctx.framebuffer([ctx.texture((G, G), 1, dtype="f4")])
    fbo.use()
    if len(sys.argv) > 1:                   # one world, to a file of its own
        np.save(sys.argv[2], bake(ctx, prog, vao, fbo, int(sys.argv[1])).astype("f2"))
    else:
        np.save(_FILE, np.stack([bake(ctx, prog, vao, fbo, w) for w in range(6)]).astype("f2"))
        print(_FILE, _FILE.stat().st_size, "bytes")
