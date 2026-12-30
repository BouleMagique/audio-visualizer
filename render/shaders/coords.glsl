// Shared by radial.frag and the beat_*.frag modes. The including file declares
// u_aspect, u_time, u_kick_accum and the u_polar* uniforms.

// ── Kaleidoscope fold (global symmetry) ───────────────────────────
// Folds a 0..1 uv into `sym` mirror sectors around the centre. Aspect-corrected
// so sectors stay circular. sym < 2 → passthrough.
vec2 kaleido(vec2 uv, int sym) {
    if (sym < 2) return uv;
    vec2 c = (uv - 0.5) * vec2(u_aspect, 1.0);
    float r = length(c);
    float a = atan(c.y, c.x);
    float seg = 6.28318530718 / float(sym);
    a = mod(a, seg);
    a = abs(a - seg * 0.5);
    c = vec2(cos(a), sin(a)) * r;
    return c / vec2(u_aspect, 1.0) + 0.5;
}

// ── Polar warp (global) ───────────────────────────────────────────
// Reads the mode's uv plane in (angle, radius) instead of (x, y): straight things
// wrap into circles. Both axes are triangle-mirrored so there is no seam at 0/360°
// and no hard edge outward. Log mode: radius → log(r), scrolling over time + kicks
// → endless Droste-like tunnel. u_polar morphs between identity and the warp.
float triWave(float t) { return 1.0 - abs(mod(t, 2.0) - 1.0); }
vec2 polarWarp(vec2 uv) {
    if (u_polar <= 0.0) return uv;
    vec2 c = (uv - 0.5) * vec2(u_aspect, 1.0);
    float r = length(c);
    float a = fract(atan(c.y, c.x) / 6.28318530718 + 0.5 + u_polar_angle); // 0..1
    float x = triWave(a * 2.0 * float(max(u_polar_reps, 1)));
    float rr = (u_polar_log == 1)
        ? (log(r + 1e-4) * 0.8 - u_time * 0.25 - u_kick_accum * 0.6 * u_polar_kick)
        : r * 2.0;
    vec2 p = vec2(x, triWave(rr));
    return mix(uv, p, u_polar);
}

// Hue rotation around the grey axis (Rodrigues) — for RGB-authored modes that
// have no explicit HSV hue term (e.g. Mycelium). h in [0,1] = full turn.
vec3 hueShiftRGB(vec3 col, float h) {
    if (h == 0.0) return col;
    const vec3 k = vec3(0.57735026919);
    float c = cos(h * 6.28318530718);
    float s = sin(h * 6.28318530718);
    return col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c);
}
