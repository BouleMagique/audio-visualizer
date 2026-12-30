#include "beat_common.glsl"
#include "voyage_worlds.glsl"
// Flight through endless fractal worlds. The camera comes from core/voyage.py.
uniform sampler2D u_path;       // camera path, one row per u_voy_world
uniform vec3  u_ro, u_right, u_up, u_front;
uniform int   u_own_pal;
uniform float u_voy_fov, u_voy_fog, u_voy_gain;
uniform float u_voy_r_wave, u_voy_r_halo, u_voy_r_spark;

float map(vec3 p) {
    vec2 c = textureLod(u_path, vec2(p.z / LOOP, (float(u_voy_world) + 0.5) / 6.0), 0.0).xy;
    float a = worlds(p), b = 0.055 - length(p.xy - c);      // never a wall on the camera
    float h = max(0.05 - abs(a - b), 0.0);
    return max(a, b) + h * h * 5.0;
}
const vec3 A_[5] = vec3[5](vec3(1.0, .62, .34), vec3(.72, .74, .80), vec3(.35, .85, .80), vec3(.98, .74, .42), vec3(.95, .50, .62));
const vec3 B_[5] = vec3[5](vec3(.80, .12, .12), vec3(.26, .30, .42), vec3(.05, .20, .50), vec3(.34, .10, .46), vec3(.14, .28, .72));
const vec3 F_[5] = vec3[5](vec3(.075, .014, .030), vec3(.022, .018, .030), vec3(.004, .030, .050), vec3(.036, .012, .062), vec3(.010, .014, .052));
const vec3 P_[5] = vec3[5](vec3(1.0, .66, .30), vec3(1.0, .36, .10), vec3(.45, 1.0, .80), vec3(.92, .35, 1.0), vec3(.40, .70, 1.0));

vec3 render(vec2 u) {
    vec3 rd = normalize(u.x * u_right + u.y * u_up + u_voy_fov * u_front);
    float dith = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float t = 0.01 + 0.01 * dith, px = 1.1 / u_res_y, gl = 0.0;
    bool hit = false;
    int i = 0;
    for (; i < 150; i++) {
        g_trap = vec4(9.0);
        float d = map(u_ro + rd * t);
        if (d < px * t) { hit = true; break; }
        gl += exp(-d * 28.0) * min(d, 0.05);
        t += d * 0.92;
        if (t > 5.5) break;
    }
    vec4 tr = g_trap;
    vec3 p = u_ro + rd * t, A, B, F, P;
    int a, b; float k;
    around(p.z, a, b, k);
    if (u_own_pal == 1) {
        A = mix(A_[a], A_[b], k); B = mix(B_[a], B_[b], k); F = mix(F_[a], F_[b], k); P = mix(P_[a], P_[b], k);
    } else {                    // the layer's palette, shifted from one world to the next
        float h = (float(a) + k) * 0.2;
        A = palLoop(h + 0.35); B = palLoop(h + 0.1); F = palLoop(h) * 0.05; P = palLoop(h + 0.5);
    }
    vec3 sky = F * (1.0 + 1.1 * u_voy_r_halo) + P * 0.05 * pow(max(dot(rd, u_front), 0.0), 6.0), col = sky;
    if (hit) {
        float e = max(px * t * 1.2, 0.0004);
        vec3 n = vec3(0.0);
        for (int j = 0; j < 4; j++) {
            vec3 s = vec3(j == 0 || j == 3 ? 1.0 : -1.0, j >= 2 ? 1.0 : -1.0, j == 1 || j == 3 ? 1.0 : -1.0);
            n += s * map(p + s * e);
        }
        n = length(n) > 0.0 ? normalize(n) : -rd;
        if (dot(n, rd) > 0.0) n = -n;
        float oc = 0.0;
        for (int j = 1; j <= 4; j++) {
            float h = 0.012 * float(j * j);
            oc += (h - map(p + n * h)) / h * 0.5 / float(j);
        }
        float ao = clamp(1.0 - oc * 0.62, 0.0, 1.0);
        ao *= ao * (1.0 - 0.45 * float(i) / 150.0);
        vec3 alb = mix(B, A, smoothstep(0.05, 0.75, tr.w));
        alb = mix(alb, P * 0.8, smoothstep(0.10, 0.0, min(tr.x, tr.z)) * 0.35);
        vec3 L = normalize(u_ro + u_up * 0.12 + u_right * 0.10 - p);
        float at = 1.0 / (1.0 + t * t * 2.2), am = 0.5 + 0.5 * dot(n, normalize(vec3(0.4, 0.7, 0.5)));
        float sp = pow(max(dot(reflect(rd, n), L), 0.0), 24.0), fr = pow(1.0 - max(dot(n, -rd), 0.0), 4.0);
        col = alb * (max(dot(n, L), 0.0) * at * 2.1 + am * 0.20) * ao + P * sp * at * 0.45 * ao + (F * 3.0 + P * 0.10) * fr * ao;
        // a wave of light leaves the camera and dies away with the sound that raised it
        float lv = pow(clamp(u_voy_r_wave, 0.0, 1.0), 0.38), w = t - 4.2 * (1.0 - lv);
        col += P * alb * exp(-w * w * 26.0) * 2.6 * lv * max(u_voy_r_wave, 1.0) * (0.3 + 0.7 * ao);
        col += P * pow(max(1.0 - tr.y * 3.0, 0.0), 6.0) * (0.05 + 0.45 * u_voy_r_spark) * ao;
        col = mix(sky, col, exp(-(t * t * 0.13 + t * 0.04) * u_voy_fog));
    }
    col = max(col + P * (gl / (1.0 + 0.9 * gl)) * (0.030 + 0.17 * u_voy_r_halo), 0.0) * u_voy_gain;
    col = clamp(col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 0.995);
    return -log(1.0 - pow(col, vec3(1.5 / 2.2))) / 1.35;    // undoes the shared tone curve
}
