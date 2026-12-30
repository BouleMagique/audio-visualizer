// The five worlds of "Voyage fractal", as distance fields. Space loops every 40 units
// along z, so the camera path is computed once (tools/bake_voyage.py) for each world.
// u_m moves the constants of every formula ("Morph C"): 0 = the plain shapes.
uniform vec3 u_m;
uniform int  u_voy_world;       // 0 = travel through all of them, 1-5 = stay in one

const float LOOP = 40.0, ZONE = 4.0;
vec4 g_trap;                    // closest approach of the orbit: colours

float wave(float z, float n, float ph) { return sin(z * TAU * n / LOOP + ph); }
// Mirror tiling: makes any shape endless, without a seam
vec3 tri(vec3 p, vec3 c) { return abs(mod(p - c, 4.0 * c) - 2.0 * c) - c; }

float apollon(vec3 p) {
    float s = 1.0, k0 = 1.15 + 0.07 * wave(p.z, 4.0, 0.0) + 0.15 * u_m.x;
    for (int i = 0; i < 9; i++) {
        p = -1.0 + 2.0 * fract(0.5 * p + 0.5);
        float r = dot(p, p);
        g_trap = min(g_trap, vec4(abs(p), r));
        float k = k0 / r;
        p *= k; s *= k;
        p.xz *= rot(0.10 * u_m.y);
    }
    return 0.25 * abs(p.y) / s;
}
float menger(vec3 p) {
    float z = p.z;
    p.xy += vec2(0.60 * wave(z, 6.0, 0.0), 0.42 * wave(z, 4.0, 1.0));     // winding corridors
    p *= 1.6;
    p.xy *= rot(0.16 * wave(z, 3.0, 0.0));
    float d = -1e9, s = 1.0;
    for (int i = 0; i < 5; i++) {
        vec3 a = mod(p * s, 2.0) - 1.0;
        s *= 3.0;
        vec3 r = abs(1.0 - 3.0 * abs(a));
        d = max(d, (min(max(r.x, r.y), min(max(r.y, r.z), max(r.z, r.x))) - 1.0) / s);
        g_trap = min(g_trap, vec4(r * 0.6, dot(a, a)));
        p.xy *= rot(0.10 * wave(z, 5.0, float(i)) + 0.38 * u_m.x);
        p += (0.06 * wave(z, 3.0, 0.0) + vec3(0.5, 0.35, 0.0) * u_m.yzx) / s;
    }
    return d * 0.40;
}
float slab(vec3 p) {
    p = abs(p) - vec3(0.62, 0.34, 0.30);
    return length(max(p, 0.0)) + min(max(p.x, max(p.y, p.z)), 0.0);
}
float corail(vec3 p) {
    float z = p.z, s = 1.0;
    vec3 m = u_m / (1.0 + 0.45 * abs(u_m));
    float core = 9.0;               // coarse blocks: the reef never falls to dust
    p = tri(p, vec3(0.95, 0.95, 1.0));
    p.xy *= rot(0.5 * wave(z, 3.0, 0.0));
    float a = 0.22 + 0.16 * wave(z, 3.0, 0.0) + (m.x > 0.0 ? 0.22 : 0.55) * m.x, b = -0.30 + 0.14 * wave(z, 2.0, 2.0) + (m.y > 0.0 ? 0.50 : 0.12) * m.y;
    for (int i = 0; i < 9; i++) {
        p = abs(p);
        if (p.x < p.y) p.xy = p.yx;
        if (p.x < p.z) p.xz = p.zx;
        if (p.y < p.z) p.yz = p.zy;
        g_trap = min(g_trap, vec4(abs(p - 0.4), dot(p, p)));
        p.xy *= rot(a);
        p.yz *= rot(b);
        p = p * 1.86 - vec3(0.757, 0.264 + 0.20 * m.z, 0.106);
        s *= 1.86;
        if (i == 2 || i == 4) core = min(core, (slab(p) + 0.04) / s);
    }
    return min(core, slab(p) / s) * 0.85;
}
float boite(vec3 p) {
    p = tri(p, vec3(1.05, 1.05, 1.25)) * 2.6;
    vec3 c = p + 0.55 * u_m;
    float dr = 1.0, S = -1.62 + 0.10 * sin(p.z * 0.4) + 0.30 * u_m.x;
    for (int i = 0; i < 10; i++) {
        p = clamp(p, -1.0, 1.0) * 2.0 - p;
        float r = dot(p, p), k = clamp(1.0 / max(r, 0.22), 1.0, 4.5);
        g_trap = min(g_trap, vec4(abs(p), r));
        p = p * k * S + c;
        dr = dr * k * abs(S) + 1.0;
    }
    return (length(p) - 1.2) / abs(dr) / 2.6 / (1.0 + 0.5 * abs(u_m.x));
}
float bulbes(vec3 p) {
    float cell = floor((p.z + 1.25) / 2.5) * TAU / 16.0;
    p = tri(p, vec3(1.12, 1.12, 1.25));
    p.xz *= rot(2.0 * cell);
    vec3 c = p + 0.30 * u_m;
    float dr = 1.0, r = 0.0, n = 7.0 + 1.6 * sin(3.0 * cell) + 2.2 * u_m.z;
    for (int i = 0; i < 7; i++) {
        r = length(p);
        if (r > 2.0) break;
        g_trap = min(g_trap, vec4(abs(p), r * r));
        float th = acos(clamp(p.z / max(r, 1e-6), -1.0, 1.0)) * n + 1.2 * u_m.x, ph = atan(p.y, p.x) * n;
        dr = pow(r, n - 1.0) * n * dr + 1.0;
        p = pow(r, n) * vec3(sin(th) * cos(ph), sin(ph) * sin(th), cos(th)) + c;
    }
    return 0.5 * log(max(r, 1.0001)) * r / dr;
}
// Worlds around a point: a, then b, mixed by k
void around(float z, out int a, out int b, out float k) {
    if (u_voy_world > 0) { a = b = min(u_voy_world, 5) - 1; k = 0.0; return; }
    float c = mod(z, LOOP) / ZONE;
    a = int(c) % 5; b = (a + 1) % 5;
    k = smoothstep(0.62, 1.0, fract(c));
}
float worlds(vec3 p) {
    int a, b; float k, d0 = 0.0;
    around(p.z, a, b, k);
    for (int j = 0; j < 2; j++) {
        int w = j == 0 ? a : b;
        float d = w == 0 ? apollon(p) : w == 1 ? menger(p) : w == 2 ? corail(p) : w == 3 ? boite(p) : bulbes(p);
        if (j == 1) return mix(d0, d, k) * 0.75;
        if (k <= 0.0) return d;
        d0 = d;
    }
    return d0;
}
