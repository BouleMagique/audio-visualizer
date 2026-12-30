#version 330 core
// Frame shared by the tempo-driven modes: each beat_*.frag defines render(p), p being
// the position on screen (y from -1 to 1), after symmetry and polar warp.
in vec2 v_uv0;
out vec4 fragColor;

uniform float u_aspect, u_time, u_kick_accum, u_rotation, u_hue, u_flash;
uniform int   u_symmetry, u_polar_reps, u_polar_log, u_transparent;
uniform float u_polar, u_polar_kick, u_polar_angle;
uniform float u_res_y;          // height of the layer texture, pixels
uniform float u_beat;           // beats, wrapped at 64: every motion below loops in 64
uniform vec3  u_pal[5];

const float PI = 3.14159265, TAU = 6.2831853;

#include "coords.glsl"

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float h2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x),
               mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y);
}
vec3 pal(float t) {
    t = clamp(t, 0.0, 1.0) * 4.0;
    int i = min(int(t), 3);
    return mix(u_pal[i], u_pal[i + 1], t - float(i));
}
vec3 palLoop(float t) { return pal(abs(fract(t) * 2.0 - 1.0)); }     // there and back
// One step per beat: leaves at once, overshoots a little, settles.
float snap(float b) {
    float f = fract(b);
    return floor(b) + 1.0 - exp(-f * 9.0) * cos(f * 11.0) * (1.0 - smoothstep(0.75, 1.0, f));
}

vec3 render(vec2 p);

void main() {
    vec2 s  = (v_uv0 * 2.0 - 1.0) * vec2(u_aspect, 1.0);
    vec2 uv = polarWarp(kaleido(v_uv0, u_symmetry));
    vec3 c = max(render(rot(u_rotation) * ((uv * 2.0 - 1.0) * vec2(u_aspect, 1.0))), 0.0);
    c *= max(1.0 - 0.22 * dot(s * 0.55, s * 0.55), 0.0);
    c = pow(1.0 - exp(-c * 1.35), vec3(1.0 / 1.5));
    c = clamp(hueShiftRGB(c, u_hue), 0.0, 1.0);
    c = mix(c, vec3(1.0), u_flash);
    // drawn over black: the brightest channel is the coverage (see radial.frag)
    fragColor = vec4(c, u_transparent == 1 ? max(c.r, max(c.g, c.b)) : 1.0);
}
