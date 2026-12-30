#include "beat_common.glsl"
// Endless lattice of spheres that changes shape over 8 bars while the camera goes through.
uniform float u_fra_shape, u_fra_morph, u_fra_fov, u_fra_roll, u_fra_jolt, u_fra_fog, u_fra_gain;
uniform int   u_fra_detail;
uniform float u_fra_r_spasm, u_fra_r_wave, u_fra_r_ember, u_fra_r_haze;

const int STEPS = 150;
float g_s;                      // sphere-inversion size: sets the shape

float DE(vec3 p) {
    float sc = 1.0;
    for (int i = 0; i < u_fra_detail; i++) {
        p = -1.0 + 2.0 * fract(0.5 * p + 0.5);
        float k = g_s / dot(p, p);
        p *= k; sc *= k;
    }
    return 0.25 * abs(p.y) / sc;
}
vec4 trap(vec3 p) {             // closest approach of the orbit: colours + shading
    vec4 o = vec4(1e3);
    for (int i = 0; i < u_fra_detail; i++) {
        p = -1.0 + 2.0 * fract(0.5 * p + 0.5);
        float r2 = dot(p, p);
        o = min(o, vec4(abs(p), r2));
        p *= g_s / r2;
    }
    return o;
}
vec3 render(vec2 p) {
    float ph = u_beat * TAU / 32.0, go = ph + 0.045 * u_fra_jolt * (snap(u_beat) - u_beat);
    g_s = max(u_fra_shape + u_fra_morph * (0.17 * sin(ph) + 0.035 * sin(ph * 4.0)) - 0.028 * u_fra_r_spasm, 0.9);
    vec3 ro = vec3(2.8 * cos(go + 0.1), 0.42 + 0.28 * cos(go * 2.0), 2.8 * sin(go + 0.5));
    vec3 ta = vec3(1.2 * cos(go + 1.3), 0.40 + 0.1 * cos(go), 1.2 * sin(go + 2.1));
    float roll = 0.35 * u_fra_roll * sin(ph * 2.0);
    vec3 F = normalize(ta - ro), R = normalize(cross(vec3(sin(roll), cos(roll), 0), F)), U = cross(F, R);
    vec3 rd = normalize(F * u_fra_fov + R * p.x + U * p.y);
    float px = 0.9 / (u_res_y * u_fra_fov);        // about half a pixel, per unit of distance
    float t = 0.01, hit = 0.0, g = 0.0;
    int st = 0;
    for (int i = 0; i < STEPS; i++) {
        float d = DE(ro + rd * t);
        st = i;
        g += exp(-d * 60.0) * 0.5 / float(STEPS);
        if (d < px * t + 0.0002) { hit = 1.0; break; }
        t += d;
        if (t > 14.0) break;
    }
    vec3 col = vec3(0.0);
    if (hit > 0.5) {
        vec3 q = ro + rd * t;
        float e = px * 1.3 * t + 0.0002;
        vec4 o = trap(q);
        vec2 k = vec2(1, -1);
        vec3 n = normalize(k.xyy * DE(q + k.xyy * e) + k.yyx * DE(q + k.yyx * e)
                         + k.yxy * DE(q + k.yxy * e) + k.xxx * DE(q + k.xxx * e));
        float ao = pow(clamp(o.w * 2.0, 0.0, 1.0), 1.2) * pow(1.0 - float(st) / float(STEPS), 1.2);
        vec3 l = normalize(vec3(0.55, 0.7, -0.4) - rd * 0.6);
        float dif = max(dot(n, l), 0.0), fr = pow(1.0 - max(dot(n, -rd), 0.0), 4.0);
        float sp = pow(max(dot(reflect(rd, n), l), 0.0), 24.0);
        vec3 base = mix(palLoop(clamp(o.y * 1.2, 0.0, 1.0) * 0.5 + ph / TAU), palLoop(o.z * 0.6 + 0.45),
                        clamp(pow(o.w, 0.8), 0.0, 1.0) * 0.6);
        col = (base * (0.12 + 1.15 * dif) + base * fr * 0.67 + vec3(1.0, 0.9, 0.8) * sp * 0.4) * ao * u_fra_gain;
        float band = exp(-abs(fract(t * 0.45 - u_beat * 0.5) - 0.5) * 22.0);
        col += palLoop(0.8 + t * 0.05) * band * ao * (0.35 + 1.8 * u_fra_r_wave);
        col += palLoop(0.9) * exp(-o.w * 26.0) * (0.28 + 1.3 * u_fra_r_ember);
    }
    return mix(palLoop(0.05) * 0.10, col, exp(-u_fra_fog * t) * hit) + palLoop(0.55) * g * (0.3 + 0.9 * u_fra_r_haze);
}
