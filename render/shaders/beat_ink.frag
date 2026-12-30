#include "beat_common.glsl"
// Swirls of ink: the current turns at every bar.
uniform float u_ink_scale, u_ink_warp, u_ink_relief, u_ink_gloss, u_ink_veins, u_ink_lines;
uniform float u_ink_r_push, u_ink_r_light, u_ink_r_veins, u_ink_r_gloss;

vec2 drift(float b) {
    int m = int(mod(floor(b / 4.0), 4.0));
    float f = fract(b / 4.0);
    f += 0.045 * sin(f * TAU * 4.0 - PI * 0.5) + 0.045;
    vec2 a[4] = vec2[4](vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 1));
    vec2 d[4] = vec2[4](vec2(1, 0), vec2(0, 1), vec2(-1, 0), vec2(0, -1));
    return a[m] + d[m] * f;
}
float fb3(vec2 p) {
    float a = 0.55, s = 0.0;
    for (int i = 0; i < 3; i++) { s += a * noise(p); p = rot(0.6) * p * 2.03 + 17.0; a *= 0.42; }
    return s;
}
float field(vec2 p, vec2 D, vec2 S, out vec2 q, out vec2 r) {
    q = vec2(fb3(p + D), fb3(p + vec2(5.2, 1.3) - D.yx));
    r = vec2(fb3(p + 2.9 * u_ink_warp * q + vec2(1.7, 9.2) + S),
             fb3(p + 2.9 * u_ink_warp * q + vec2(8.3, 2.8) - D * 0.6));
    return fb3(p + (2.7 * u_ink_warp + 0.25 * u_ink_r_push) * r);
}
vec3 render(vec2 p) {
    p *= u_ink_scale * max(1.05 - 0.05 * u_ink_r_push, 0.1);
    vec2 D = drift(u_beat) * 1.1, S = 0.35 * vec2(cos(u_beat * TAU / 32.0), sin(u_beat * TAU / 32.0));
    vec2 q, r, a, b;
    float e = 0.004, f = field(p, D, S, q, r);
    float fx = field(p + vec2(e, 0), D, S, a, b), fy = field(p + vec2(0, e), D, S, a, b);
    vec3 n = normalize(vec3((f - fx) / e, (f - fy) / e, 2.4 / u_ink_relief));
    float L = u_beat * TAU / 16.0;
    vec3 l = normalize(vec3(cos(L), sin(L), 0.9));
    float dif = max(dot(n, l), 0.0);
    float sp = pow(max(dot(n, normalize(l + vec3(0, 0, 1))), 0.0), 40.0);
    float t = smoothstep(0.22, 0.78, f) * 0.75 + 0.55 * (length(q) - 0.62) + 0.04;
    vec3 col = pal(t) * (0.18 + 1.1 * dif);
    col += pal(0.85) * smoothstep(0.02, 0.0, abs(r.x - 0.5)) * (0.18 * u_ink_veins + 1.3 * u_ink_r_veins) * dif;
    float edge = smoothstep(0.02, 0.0, abs(fract(f * 7.0 - u_beat * 0.25) - 0.5) * 0.14);
    col += pal(t + 0.3) * edge * 0.16 * u_ink_lines;
    col += vec3(1.0, 0.85, 0.8) * sp * (0.35 * u_ink_gloss + 1.3 * u_ink_r_gloss);
    return col * (0.9 + 0.9 * u_ink_r_light * smoothstep(0.45, 0.7, f)) * 1.25;
}
