#version 330 core

in vec2 v_uv0;
out vec4 fragColor;

uniform int   u_symmetry;   // kaleidoscope sectors (1 = off), all modes
uniform float u_hue;        // global hue shift 0-1 (post rotation, all modes)
uniform int   u_out_alpha;  // 0 = opaque, 1 = shape coverage (Halo Sine/Peaks), 2 = black = transparent
uniform float u_polar;      // polar warp amount 0-1 (0 = off), all modes
uniform int   u_polar_reps; // angular repetitions of the source around the circle
uniform int   u_polar_log;  // 1 = log-polar (infinite tunnel, scrolls inward)
uniform float u_polar_kick; // log-polar: kick zoom amount (0 = no zoom on kick)
uniform float u_polar_angle;// polar rotation angle in turns (0..1)

uniform int   u_num_bars;
uniform sampler2D u_bars_tex;   // R32F 512×1, bar values (texelFetch)
uniform float u_pulse;
uniform float u_pulse_intensity;
uniform float u_max_bar_height;
uniform float u_circle_radius;
uniform float u_bar_width;
uniform float u_aspect;
uniform sampler2D u_bg_texture;
uniform int   u_has_bg;
uniform vec3  u_pal0;
uniform vec3  u_pal1;
uniform vec3  u_pal2;
uniform vec3  u_pal3;
uniform vec3  u_pal4;
uniform float u_sensitivity;
uniform int   u_viz_type;     // 0=radial  1=miroir  2=linéaire  3=oscillo  4=halo  5=halo-bass
uniform float u_time;         // seconds, for animation
uniform float u_lissa_a;      // Lissajous X frequency
uniform float u_lissa_b;      // Lissajous Y frequency
uniform float u_lissa_energy; // Lissajous amplitude [0..1]
uniform float u_rotation;     // radians — applied to radial/halo modes
uniform sampler2D u_center_texture;
uniform int   u_ctr_fit;      // centre image: 0 cover, 1 contain, 2 stretch, 3 tile
uniform float u_ctr_aspect;   // centre image width / height
uniform vec2  u_ctr_offset;   // centre image offset (1 = circle radius)
uniform float u_ctr_zoom;
uniform int   u_has_center;   // 1 = display center image inside halo circle
uniform sampler2D u_bass_history;  // float R32F, 256×64: col=freq, row=time (0=newest)
uniform sampler2D u_bass_history2; // float R32F, EMA-smoothed (decay 0.93) — mode 7
uniform float u_halo_r_base;       // mode 6: center image radius in aspect-corrected space
uniform int   u_pal_mode;          // 0 = amplitude, 1 = fréquence
uniform int   u_bg_pulse_enabled;  // 1 = zoom BG on bass hits
uniform float u_bg_pulse_intensity;
uniform int   u_flash_enabled;     // 1 = white flash on bass hits
uniform float u_flash_intensity;
uniform int   u_mirror;           // 1 = each half covers the full spectrum
uniform int   u_force_black_bg;   // 1 = render on pure black (for additive layer compositing)
uniform float u_bass;             // mean energy, first 30 % of bars
uniform float u_mid;              // mean energy, 30–70 %
uniform float u_high;             // mean energy, 70–100 %
uniform float u_kick;             // instantaneous kick spike [0..1]
uniform float u_kick_accum;       // accumulated kick with decay [0..1]
uniform float u_shock_times[8];   // mode 10: spawn time (s) of each live shockwave
uniform float u_nuke_speed;       // mode 10: shockwave expansion speed
uniform float u_nuke_life;        // mode 10: shockwave lifetime (s)
uniform float u_nuke_width;       // mode 10: ring thickness multiplier
uniform float u_nuke_flash;       // mode 10: whiteout intensity on impact
uniform float u_nuke_bg;          // mode 10: nebula/starfield brightness
uniform float u_void_speed;       // mode 11: constant rotation speed
uniform float u_void_pull;        // mode 11: contraction strength on kick/bass
uniform float u_void_rays;        // mode 11: high-frequency ray intensity
uniform int   u_void_arms;        // mode 11: spiral arm count
uniform float u_psy_speed;        // modes 12-15: global animation speed (proto `spd`)
uniform float u_psy_sat;          // modes 12-15: global saturation post (proto `sat`)
uniform float u_myc_growth;       // mode 12: growth intensity
uniform float u_myc_density;      // mode 12: filament density
uniform float u_myc_warp;         // mode 12: domain-warp strength
uniform float u_myc_branch;       // mode 12: filament thickness
uniform float u_myc_spore;        // mode 12: spore amount on kick
uniform float u_jul_zoom;         // mode 13: base zoom
uniform float u_jul_breathe;      // mode 13: zoom breathing speed
uniform float u_jul_glow;         // mode 13: edge halo intensity
uniform float u_jul_rotate;       // mode 13: rotation speed
uniform float u_jul_morph;        // mode 13: constant-c morph amplitude
uniform int   u_jul_invert;       // mode 13: invert palette (0/1)
uniform float u_eye_pupil;        // mode 14: resting pupil radius
uniform float u_eye_iris;         // mode 14: iris radius
uniform float u_eye_crypts;       // mode 14: crypt (radial fibre) density
uniform float u_eye_undul;        // mode 14: crypt undulation amplitude
uniform float u_eye_warp;         // mode 14: bass domain-warp strength
uniform float u_eye_slit;         // mode 14: pupil shape (0 round → 1 slit)
uniform float u_eye_dilate;       // mode 14: pupil dilation on kick
uniform vec2  u_eye_gaze;         // mode 14: gaze position (CPU saccade)
uniform float u_eye_blink_amt;    // mode 14: blink amount 0..1 (CPU)
uniform int   u_eye_fx_veins;     // mode 14: sclera FX toggles
uniform int   u_eye_fx_noise;
uniform int   u_eye_fx_eyes;
uniform int   u_eye_fx_holo;
uniform float u_swp_scale;        // mode 15: pattern scale
uniform float u_swp_mutate;       // mode 15: mutation speed
uniform float u_swp_turing;       // mode 15: Turing threshold
uniform float u_swp_glow;         // mode 15: contour network glow
uniform float u_swp_flow;         // mode 15: global flow speed
uniform int   u_tunnel_sides;     // polygon sides (4 / 6 / 8 / 12)
uniform int   u_tunnel_rings;     // ring-line count
uniform float u_tunnel_speed;     // base advance speed
uniform float u_tunnel_kick_zoom; // zoom intensity on kick
uniform float u_tunnel_chroma;    // chromatic aberration strength
uniform float u_tunnel_bass_speed; // bass reactivity on speed
uniform sampler2D u_spline_tex;   // modes 6/9: R32F 256×1, per-point deformation (1 = amplitude max)
uniform int   u_spline_n;         // modes 6/9: control point count
uniform float u_sine_amp;         // modes 6/9: max displacement, fraction of height
uniform float u_sine_gap;         // mode 6: spline base radius / center circle radius
uniform int   u_sine_glow;        // modes 6/9: glow passes (1-8)
uniform float u_sine_fill;        // modes 6/9: interior fill opacity
uniform vec3  u_core_color;       // modes 6/9: colour of the stroke core
uniform float u_core_mix;         // modes 6/9: core colour strength (0 = glow colour)
uniform float u_view_zoom;        // mode 9: view zoom, before symmetry / polar (1 = off)
uniform float u_sine_mean;        // modes 6/9: mean deformation → amplitude palette colour
uniform int   u_center_pixel;     // mode 6: center image pixelation block (px, 1 = off)
uniform float u_res_y;            // canvas height in pixels

const float PI = 3.14159265;

// ── Delay: per-pixel look back into the recent past ──────────────
// u_hist: one row per HIST_DT, used as a ring. Columns: 0-511 bars, 512-516 band
// levels (bass, mid, high, kick, kick_accum), 520-775 spline control values.
uniform sampler2D u_hist;
uniform int   u_delay_on;
uniform int   u_delay_mode;     // 0 per branch, 1 continuous spiral, 2 back and forth
uniform float u_delay;          // rows, from one symmetry branch to the next
uniform float u_delay_radial;   // rows, per half canvas height
uniform float u_hist_now;       // current position in the ring (rows)
uniform float u_hist_age;       // rows since the newest stored one
float g_back = 0.0;             // this pixel's delay, in rows (0 = now)
// Band levels as heard by this pixel (= the uniforms without delay)
float d_bass, d_mid, d_high, d_kick, d_kick_accum;

float hist_at(int col) {
    float n = float(textureSize(u_hist, 0).y);
    float x = u_hist_now - clamp(g_back, u_hist_age, n - 2.0);
    float i = floor(x);
    int   r0 = int(mod(i, n)), r1 = int(mod(i + 1.0, n));
    return mix(texelFetch(u_hist, ivec2(col, r0), 0).r,
               texelFetch(u_hist, ivec2(col, r1), 0).r, x - i);
}

// c = position around the centre, aspect-corrected (before the symmetry fold)
void setup_delay(vec2 c) {
    d_bass = u_bass; d_mid = u_mid; d_high = u_high;
    d_kick = u_kick; d_kick_accum = u_kick_accum;
    if (u_delay_on == 0) return;
    float turn = fract(atan(c.y, c.x) / 6.28318530718);       // 0..1 around the centre
    float n = float(max(u_symmetry, 1));
    if (u_symmetry < 2 && u_mirror == 1 && (u_viz_type == 0 || u_viz_type == 4)) {
        n = 2.0;                                              // mirror = two branches
        turn = fract(turn - u_rotation / 6.28318530718);
    }
    float k = (u_delay_mode == 1) ? turn * n : min(floor(turn * n), n - 1.0);
    float last = (u_delay_mode == 1) ? n : n - 1.0;
    if (u_delay_mode == 2) { last = floor(n * 0.5); k = min(k, n - k); }
    float r = length(c) * 2.0;
    g_back = (u_delay >= 0.0 ? k : last - k) * abs(u_delay)
           + (u_delay_radial >= 0.0 ? r : max(1.0 - r, 0.0)) * abs(u_delay_radial);
    if (g_back <= 0.0) return;
    d_bass = hist_at(512); d_mid = hist_at(513); d_high = hist_at(514);
    d_kick = hist_at(515); d_kick_accum = hist_at(516);
}

float bar_at(int i) {
    return g_back > 0.0 ? hist_at(i) : texelFetch(u_bars_tex, ivec2(i, 0), 0).r;
}

// ── Centre image framing ─────────────────────────────────────────
// uv: 0..1 over the circle's bounding square → 0..1 over the image.
vec2 center_uv(vec2 uv) {
    if (u_ctr_fit == 2 && u_ctr_zoom == 1.0 && u_ctr_offset == vec2(0.0)) return uv;
    vec2 q = (uv - 0.5 - u_ctr_offset * 0.5) / max(u_ctr_zoom, 0.01);
    if (u_ctr_fit == 0) {
        if (u_ctr_aspect > 1.0) q.x /= u_ctr_aspect; else q.y *= u_ctr_aspect;
    } else if (u_ctr_fit != 2) {
        if (u_ctr_aspect > 1.0) q.y *= u_ctr_aspect; else q.x /= u_ctr_aspect;
    }
    return q + 0.5;
}
// smooth_uv = the same position before pixelation (for clean mipmap selection)
vec4 center_image(vec2 uv, vec2 smooth_uv) {
    vec2 t = center_uv(uv);
    if (u_ctr_fit == 3) {
        vec2 s = center_uv(smooth_uv);
        return textureGrad(u_center_texture, t, dFdx(s), dFdy(s));
    }
    return texture(u_center_texture, clamp(t, 0.0, 1.0));
}
// 1 on the image, 0 outside it (1-pixel edge)
float center_cov(vec2 uv) {
    if (u_ctr_fit == 3) return 1.0;
    vec2 t = center_uv(uv);
    vec2 e = (0.5 - abs(t - 0.5)) / max(fwidth(t), vec2(1e-6)) + 1.0;
    return clamp(min(e.x, e.y), 0.0, 1.0);
}

// ── HSV → RGB ────────────────────────────────────────────────────
vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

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

// ── Value noise (smooth, organic) ─────────────────────────────────
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// ── Psytrance modes (12-15): signed gradient noise + fbm + sat post ──
// Ported verbatim from psytrance_visualizer_enhanced.html (proto hash2/noise/fbm).
// Kept separate from vnoise() above: these modes were authored against this exact
// signed-noise fbm and its look depends on it.
vec2 phash2(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5) * 2.0 - 1.0;
}
float pnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(dot(phash2(i),              f),
                   dot(phash2(i + vec2(1, 0)), f - vec2(1, 0)), f.x),
               mix(dot(phash2(i + vec2(0, 1)), f - vec2(0, 1)),
                   dot(phash2(i + vec2(1, 1)), f - vec2(1, 1)), f.x), f.y);
}
float pfbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 6; i++) { v += a * pnoise(p); p = p * 2.0 + vec2(3.1, 1.7); a *= 0.5; }
    return v;
}
// Global saturation post (proto postProcess): desaturate toward luminance.
vec3 psySat(vec3 c, float s) {
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    return mix(vec3(l), c, s);
}

// ── Tunnel Arcade helpers ─────────────────────────────────────────
vec3 pal(float t);   // defined below

float polyInradius(vec2 p, float n) {
    float k  = 2.0 * PI / n;
    float a  = atan(p.y, p.x);
    float af = floor(a / k + 0.5) * k;
    return dot(p, vec2(cos(af), sin(af)));
}

vec3 tunnelColor(vec2 uv) {
    float n   = float(u_tunnel_sides);
    float k   = 2.0 * PI / n;
    float d   = polyInradius(uv, n);
    if (d < 0.002) return vec3(0.0);

    float z     = 1.0 / d;
    float speed = u_tunnel_speed + d_bass * u_tunnel_bass_speed;

    float rt   = fract(z * float(u_tunnel_rings) - u_time * speed);
    float ring = smoothstep(0.06, 0.0, min(rt, 1.0 - rt));

    float a     = atan(uv.y, uv.x);
    float af2   = mod(a + k * 0.5, k);
    float ef    = af2 / k;
    float ew    = 0.022 + d_mid * 0.04;
    float edge  = smoothstep(ew, 0.0, min(ef, 1.0 - ef));

    float intersect = ring * edge * 2.5;

    // Layer palette, fixed gradient from the centre to the edges: the colour never
    // changes with time or sound (use the hue slider / an LFO for that).
    vec3 bcol  = pal(d);

    float fog    = clamp(z * 0.35, 0.0, 1.0);
    float bright = (ring * 0.7 + edge * 0.8 + intersect) * fog;
    return bcol * bright;
}

// ── palette ──────────────────────────────────────────────────────
vec3 pal(float t) {
    t = clamp(t, 0.0, 1.0);
    if (t < 0.25) return mix(u_pal0, u_pal1, t * 4.0);
    if (t < 0.50) return mix(u_pal1, u_pal2, (t - 0.25) * 4.0);
    if (t < 0.75) return mix(u_pal2, u_pal3, (t - 0.50) * 4.0);
    return mix(u_pal3, u_pal4, (t - 0.75) * 4.0);
}

// Sélectionne la palette par amplitude ou par fréquence selon u_pal_mode
vec3 col(float amp_t, float freq_t) {
    return pal(u_pal_mode == 1 ? freq_t : amp_t);
}

// ── Catmull-Rom (scalar) ─────────────────────────────────────────
float catmull_rom(float p0, float p1, float p2, float p3, float t) {
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * t
        + (2.0*p0 - 5.0*p1 + 4.0*p2 - p3) * t * t
        + (-p0 + 3.0*p1 - 3.0*p2 + p3)    * t * t * t
    );
}

// ── Spline modes (6 Halo Sine / 9 Flat Sine) ────────────────────
float spline_pt(int i, bool closed) {
    int n = u_spline_n;
    i = closed ? ((i % n) + n) % n : clamp(i, 0, n - 1);
    return g_back > 0.0 ? hist_at(520 + i) : texelFetch(u_spline_tex, ivec2(i, 0), 0).r;
}

// Catmull-Rom through the control points at fractional index s → (value, d/ds).
// Open splines clamp the phantom end points, closed ones wrap.
vec2 spline_eval(float s, bool closed) {
    float fi = floor(s);
    int   i  = int(fi);
    float t  = s - fi;
    float p0 = spline_pt(i - 1, closed), p1 = spline_pt(i, closed);
    float p2 = spline_pt(i + 1, closed), p3 = spline_pt(i + 2, closed);
    float dv = 0.5 * ((-p0 + p2)
                      + 2.0 * (2.0*p0 - 5.0*p1 + 4.0*p2 - p3) * t
                      + 3.0 * (-p0 + 3.0*p1 - 3.0*p2 + p3) * t * t);
    return vec2(catmull_rom(p0, p1, p2, p3, t), dv);
}

// Glow stroke stack: widest / dimmest pass first, narrowest / whitest last. Each
// pass overwrites what is under it (no blending inside the overlay), as the PIL
// renderer this replaces did. d_px = distance to the curve in pixels.
// px_k = stroke width factor (1 = nominal, follows the view zoom).
vec4 sine_strokes(vec4 ov, float d_px, vec3 c, float px_k) {
    int g = clamp(u_sine_glow, 1, 8);
    for (int p = 8; p >= 1; p--) {
        if (p > g) continue;
        float frac = 1.0 - float(p - 1) / float(max(g - 1, 1));
        float cov  = clamp(float(p) * 1.5 * px_k + 0.5 - d_px, 0.0, 1.0);   // width = 3p px
        ov = mix(ov, vec4(mix(c, u_core_color, frac * u_core_mix), (40.0 + frac * 215.0) / 255.0), cov);
    }
    return ov;
}

// Coverage of the pixel band [lo, hi] (pixels) at distance d.
float band_px(float d, float lo, float hi) {
    return clamp(d - lo + 0.5, 0.0, 1.0) * clamp(hi - d + 0.5, 0.0, 1.0);
}

// ── helpers for flat viz types ───────────────────────────────────
bool in_bar_slot(float uv_x) {
    float frac = fract(uv_x * float(u_num_bars));
    float half_gap = (1.0 - u_bar_width) * 0.5;
    return frac > half_gap && frac < (1.0 - half_gap);
}

// Anti-aliased version of in_bar_slot: horizontal coverage of the bar slot at
// uv_x, with a 1-pixel ramp (pw_x = fwidth(uv_x), computed by the caller).
float bar_slot_cov(float uv_x, float pw_x) {
    float n = float(u_num_bars);
    float frac = fract(uv_x * n);
    float half_gap = (1.0 - u_bar_width) * 0.5;
    float q = min(frac - half_gap, (1.0 - half_gap) - frac) / n;   // signed, uv units
    return clamp(q / max(pw_x, 1e-6) + 0.5, 0.0, 1.0);
}

int bar_index_x(float uv_x) {
    return clamp(int(uv_x * float(u_num_bars)), 0, u_num_bars - 1);
}

// ────────────────────────────────────────────────────────────────
void main() {
    float out_a = 1.0;
    vec2 uv_z = (u_view_zoom == 1.0) ? v_uv0 : (v_uv0 - 0.5) / u_view_zoom + 0.5;
    setup_delay((uv_z - 0.5) * vec2(u_aspect, 1.0));
    vec2 v_uv = polarWarp(kaleido(uv_z, u_symmetry));
    vec2 bg_uv = v_uv;
    if (u_bg_pulse_enabled == 1 && u_has_bg == 1) {
        float zoom = 1.0 + u_pulse * u_pulse_intensity * u_bg_pulse_intensity * 0.10;
        bg_uv = (v_uv - 0.5) / zoom + 0.5;
    }
    vec3 bg = (u_has_bg == 1) ? texture(u_bg_texture, bg_uv).rgb
                               : vec3(0.039, 0.039, 0.059);
    if (u_force_black_bg == 1) bg = vec3(0.0);
    vec3 color = bg;

    // ── Radial ──────────────────────────────────────────────────
    if (u_viz_type == 0) {
        vec2 uv = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float dist  = length(uv);
        float angle = atan(uv.y, uv.x) - u_rotation;
        float t_raw = fract(angle / (2.0 * PI) + 0.5);
        float t_ang = (u_mirror == 1) ? (1.0 - abs(t_raw * 2.0 - 1.0)) : t_raw;

        float pulse_r = u_circle_radius * (1.0 + 0.12 * u_pulse * u_pulse_intensity);

        float glow = smoothstep(pulse_r * 1.6, 0.0, dist) * 0.45;
        color = bg + glow * u_pal0;

        int   bar_idx = int(t_ang * float(u_num_bars)) % u_num_bars;
        float bar_val = clamp(bar_at(bar_idx) * u_sensitivity, 0.0, 1.0);
        float bar_len = bar_val * 0.55 * u_max_bar_height;
        float freq_t0 = t_ang;

        float seg_w  = (u_mirror == 1) ? (PI / float(u_num_bars)) : (2.0 * PI / float(u_num_bars));
        float half_w = seg_w * u_bar_width * 0.5;
        float bar_ang;
        if (u_mirror == 1) {
            float t_bar_raw = (t_raw < 0.5)
                ? (float(bar_idx) + 0.5) / float(u_num_bars) * 0.5
                : 1.0 - (float(bar_idx) + 0.5) / float(u_num_bars) * 0.5;
            bar_ang = (t_bar_raw - 0.5) * 2.0 * PI;
        } else {
            bar_ang = (float(bar_idx) + 0.5) / float(u_num_bars) * 2.0 * PI - PI;
        }
        float ang_diff = abs(mod(angle - bar_ang + PI, 2.0 * PI) - PI);

        // Anti-aliasing: every edge becomes a 1-pixel coverage ramp instead of a
        // yes/no test. Pixel footprint from fwidth(uv) (continuous, so it stays
        // right after Polaire / Symétrie warps). Computed outside any branch.
        float pw = max(length(fwidth(uv)) * 0.7071, 1e-5);
        float cap_r = half_w * (pulse_r + bar_len);
        // cap tip follows the rotation (was drawn at the unrotated angle)
        vec2  tip   = vec2(cos(bar_ang + u_rotation), sin(bar_ang + u_rotation)) * (pulse_r + bar_len);
        float c_ang = clamp((half_w - ang_diff) * dist / pw + 0.5, 0.0, 1.0);
        float c_in  = clamp((dist - pulse_r) / pw + 0.5, 0.0, 1.0);
        float c_rad = clamp((pulse_r + bar_len - dist) / pw + 0.5, 0.0, 1.0);
        float c_cap = clamp((cap_r - length(uv - tip)) / pw + 0.5, 0.0, 1.0);
        float c_bar = c_ang * c_in * max(c_rad, c_cap);
        float rel   = clamp((dist - pulse_r) / max(bar_len, 0.001), 0.0, 1.0);
        color = mix(color, col(bar_val, freq_t0) * mix(1.0, 0.7, rel), c_bar);

        float c_core = clamp((pulse_r - dist) / pw + 0.5, 0.0, 1.0);
        color = mix(color, mix(bg * 0.6, color, 0.3), c_core);

        float sw = pulse_r * 0.04;
        float sd = dist - (pulse_r - sw);
        if (sd >= 0.0 && sd <= sw * 2.0) {
            float st = sd / (sw * 2.0);
            float sa = smoothstep(0.0, 0.4, 1.0 - abs(st * 2.0 - 1.0));
            color = mix(color, col(bar_val, freq_t0), sa * 0.95);
        }

    // ── Miroir ──────────────────────────────────────────────────
    } else if (u_viz_type == 1) {
        int   bar_idx = bar_index_x(v_uv.x);
        float bar_val = clamp(bar_at(bar_idx) * u_sensitivity, 0.0, 1.0);
        float bar_len = bar_val * u_max_bar_height;
        float y_dist  = abs(v_uv.y - 0.5) * 2.0;
        float freq_t1 = float(bar_idx) / float(max(u_num_bars - 1, 1));

        float pwx = fwidth(v_uv.x), pwy = max(fwidth(v_uv.y), 1e-6);
        float c_x = bar_slot_cov(v_uv.x, pwx);
        float c_y = clamp((bar_len - y_dist) / (2.0 * pwy) + 0.5, 0.0, 1.0);
        float rel = clamp(y_dist / max(bar_len, 0.001), 0.0, 1.0);
        color = mix(color, col(bar_val, freq_t1) * mix(1.0, 0.65, rel), c_x * c_y);

        float c_line = clamp((0.002 - abs(v_uv.y - 0.5)) / pwy + 0.5, 0.0, 1.0);
        color = mix(color, mix(color, u_pal2, 0.6), c_line);

    // ── Linéaire ────────────────────────────────────────────────
    } else if (u_viz_type == 2) {
        int   bar_idx = bar_index_x(v_uv.x);
        float bar_val = clamp(bar_at(bar_idx) * u_sensitivity, 0.0, 1.0);
        float bar_len = bar_val * u_max_bar_height;
        float freq_t2 = float(bar_idx) / float(max(u_num_bars - 1, 1));

        float pwx = fwidth(v_uv.x), pwy = max(fwidth(v_uv.y), 1e-6);
        float c_x = bar_slot_cov(v_uv.x, pwx);
        float c_y = clamp((bar_len - v_uv.y) / pwy + 0.5, 0.0, 1.0);
        float rel = clamp(v_uv.y / max(bar_len, 0.001), 0.0, 1.0);
        color = mix(color, col(bar_val, freq_t2) * mix(1.0, 0.55, rel), c_x * c_y);

    // ── Oscilloscope / Lissajous ─────────────────────────────────
    } else if (u_viz_type == 3) {
        vec2 uv_c = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);

        float min_dist = 10.0;
        float phase    = u_time * 0.5;

        // 128-sample SDF — each sample perturbed by its frequency bar
        for (int k = 0; k < 128; k++) {
            float t   = float(k) / 128.0 * 2.0 * PI;
            int bidx  = int(float(k) / 128.0 * float(u_num_bars)) % u_num_bars;
            float mod = 1.0 + clamp(bar_at(bidx) * u_sensitivity, 0.0, 1.0) * 0.35;

            float cx = u_lissa_energy * mod * sin(u_lissa_a * t + phase);
            float cy = u_lissa_energy          * sin(u_lissa_b * t);
            min_dist = min(min_dist, length(uv_c - vec2(cx, cy)));
        }

        float line_w = 0.008;
        float core   = exp(-(min_dist / line_w) * (min_dist / line_w));
        float glow   = exp(-min_dist / (line_w * 6.0)) * 0.4;

        // Tint the core with palette driven by energy, whiten the brightest part
        vec3 lissa_col = pal(clamp(u_lissa_energy * 1.2, 0.0, 1.0));
        color = bg + (core + glow) * mix(lissa_col, vec3(1.0), core * 0.85);

        // Faint background radial glow centered on the figure
        float center_d = length(uv_c);
        color += smoothstep(u_lissa_energy * 1.8, 0.0, center_d) * 0.07 * u_pal0;

    // ── Halo Waveform ────────────────────────────────────────────
    } else if (u_viz_type == 4) {
        vec2  uv_c = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float dist  = length(uv_c);
        float angle     = atan(uv_c.y, uv_c.x) - u_rotation;
        float theta_raw = fract(angle / (2.0 * PI) + 0.5);
        float theta     = (u_mirror == 1) ? (1.0 - abs(theta_raw * 2.0 - 1.0)) : theta_raw;

        // Catmull-Rom interpolated bar value
        float bar_f = theta * float(u_num_bars);
        int   i1    = int(bar_f) % u_num_bars;
        int   i0    = (i1 - 1 + u_num_bars) % u_num_bars;
        int   i2    = (i1 + 1) % u_num_bars;
        int   i3    = (i1 + 2) % u_num_bars;
        float t_cr  = fract(bar_f);

        float p0 = clamp(bar_at(i0) * u_sensitivity, 0.0, 1.0);
        float p1 = clamp(bar_at(i1) * u_sensitivity, 0.0, 1.0);
        float p2 = clamp(bar_at(i2) * u_sensitivity, 0.0, 1.0);
        float p3 = clamp(bar_at(i3) * u_sensitivity, 0.0, 1.0);
        float r_fft = clamp(catmull_rom(p0, p1, p2, p3, t_cr), 0.0, 1.0);

        // Pulsing base radius + FFT displacement
        float base_r  = u_circle_radius * (1.0 + 0.08 * u_pulse * u_pulse_intensity);
        float r_curve = base_r + r_fft * 0.45 * u_max_bar_height;

        float d      = abs(dist - r_curve);
        float line_w = 0.006;

        // Layered glow: tight bright core + wide soft halo
        float core = exp(-(d / line_w) * (d / line_w));
        float halo = exp(-d / (line_w * 5.0)) * 0.32;

        // Soft semi-transparent fill inside the bubble
        float fill   = smoothstep(r_curve, r_curve - 0.08, dist) * 0.07;
        // Darken the interior
        float in_bub = step(dist, r_curve);

        color = mix(bg, bg * 0.22, in_bub * 0.65);
        color += fill * u_pal0;

        // Faint central glow (echoes radial mode)
        color += smoothstep(base_r * 1.4, 0.0, dist) * 0.18 * u_pal0;

        // Line: white core, palette-tinted outer glow
        vec3 halo_col = mix(col(r_fft, theta), vec3(1.0), core * 0.9);
        color += (core + halo) * halo_col;

        // Center image (inside the base circle, smooth fade near edge)
        if (u_has_center == 1) {
            vec2  uv_ctr = uv_c / base_r * 0.5 + 0.5;
            float mask   = smoothstep(base_r, base_r * 0.72, dist);
            vec4  img    = center_image(uv_ctr, uv_ctr);
            color = mix(color, img.rgb, mask * center_cov(uv_ctr));
        }

    // ── Halo Bass — waterfall polaire (N courbes Catmull-Rom) ───────
    } else if (u_viz_type == 5) {
        vec2  uv_c = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float dist  = length(uv_c);
        float angle = atan(uv_c.y, uv_c.x) - u_rotation;
        float angle_w = mod(angle + PI, 2.0 * PI) - PI;
        float theta_m = abs(angle_w) / PI;   // [0,1] axe fréq, miroir haut/bas

        float base_r = u_circle_radius * (1.0 + 0.10 * u_pulse * u_pulse_intensity);
        float span   = 0.55 * u_max_bar_height;
        float max_r  = base_r + span;

        // Fond sombre à l'intérieur de la couronne
        color = mix(bg, bg * 0.10, smoothstep(max_r, max_r - 0.02, dist)
                                  * smoothstep(base_r * 0.6, base_r, dist));

        // Nombre de barres basses utilisées par la spline
        int bass_n = max(u_num_bars / 3, 12);
        // UV texture : x = fréq, y = temps (0=récent, 1=ancien)
        float freq_uv  = theta_m * float(bass_n) / 256.0;
        float step_uv  = 1.0 / 256.0;   // un bin de distance dans la texture

        // Accumulation des N_RINGS courbes Catmull-Rom
        const int N_RINGS = 12;
        for (int k = 0; k < N_RINGS; k++) {
            float age_t   = float(k) / float(N_RINGS - 1);  // 0=récent, 1=ancien
            float age_w   = pow(1.0 - age_t, 0.55);          // facteur d'éclat

            // Rayon de base de cette courbe (espace régulier dans la couronne)
            float r_base  = base_r + age_t * span * 0.88;

            // Catmull-Rom en fréq depuis la texture historique (4 échantillons)
            float p0 = texture(u_bass_history, vec2(max(freq_uv - step_uv,        0.0), age_t)).r;
            float p1 = texture(u_bass_history, vec2(freq_uv,                            age_t)).r;
            float p2 = texture(u_bass_history, vec2(min(freq_uv + step_uv,        1.0), age_t)).r;
            float p3 = texture(u_bass_history, vec2(min(freq_uv + 2.0 * step_uv,  1.0), age_t)).r;
            float t_cr = fract(freq_uv * 256.0);
            float val  = clamp(catmull_rom(p0, p1, p2, p3, t_cr) * u_sensitivity, 0.0, 1.0);

            // Déplacement radial de la courbe (amplitude = 10 % de la couronne)
            float r_curve = r_base + val * span * 0.10;

            float d      = abs(dist - r_curve);
            float line_w = 0.0045;
            float core   = exp(-(d / line_w) * (d / line_w)) * age_w;
            float glow   = exp(-d / (line_w * 6.0)) * 0.28 * age_w;

            vec3 c = mix(col(val, theta_m), vec3(1.0), core * 0.85);
            color += (core + glow) * c;
        }

        // Anneau "maintenant" brillant à base_r
        float now_w = base_r * 0.012;
        color += u_pal1 * smoothstep(now_w * 2.0, 0.0, abs(dist - base_r)) * 0.55;

        // Lueur centrale douce
        color += smoothstep(base_r * 1.5, 0.0, dist) * 0.20 * u_pal0;

        // Image centre
        if (u_has_center == 1) {
            vec2  uv_ctr = uv_c / base_r * 0.5 + 0.5;
            float mask   = smoothstep(base_r, base_r * 0.72, dist);
            vec4  img    = center_image(uv_ctr, uv_ctr);
            color = mix(color, img.rgb, mask * center_cov(uv_ctr));
        }

    // ── Halo Bass 2 — soft neon waterfall, EMA-smoothed data ───────────────
    } else if (u_viz_type == 7) {
        vec2  uv_c  = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float dist  = length(uv_c);
        float angle = atan(uv_c.y, uv_c.x) - u_rotation;
        float theta_m = abs(mod(angle + PI, 2.0 * PI) - PI) / PI;

        float base_r = u_circle_radius * (1.0 + 0.10 * u_pulse * u_pulse_intensity);
        float span   = 0.55 * u_max_bar_height;
        float max_r  = base_r + span;

        color = mix(bg, bg * 0.04,
                    smoothstep(max_r, max_r - 0.02, dist) *
                    smoothstep(base_r * 0.6, base_r, dist));

        int   bass_n  = max(u_num_bars / 3, 12);
        float freq_uv = theta_m * float(bass_n) / 256.0;
        float step_uv = 1.0 / 256.0;

        // 24 anneaux — texture LINEAR interpole les lignes intermediaires
        const int N2 = 24;
        for (int k = 0; k < N2; k++) {
            float age_t  = float(k) / float(N2 - 1);
            float age_w  = pow(1.0 - age_t, 0.30);
            float r_base_k = base_r + age_t * span * 0.88;

            // Catmull-Rom depuis les donnees EMA (texture unit 3)
            float p0 = texture(u_bass_history2, vec2(max(freq_uv - step_uv,      0.0), age_t)).r;
            float p1 = texture(u_bass_history2, vec2(freq_uv,                          age_t)).r;
            float p2 = texture(u_bass_history2, vec2(min(freq_uv + step_uv,      1.0), age_t)).r;
            float p3 = texture(u_bass_history2, vec2(min(freq_uv + 2.0*step_uv,  1.0), age_t)).r;
            float t_cr = fract(freq_uv * 256.0);
            float val  = clamp(catmull_rom(p0, p1, p2, p3, t_cr) * u_sensitivity, 0.0, 1.0);

            float r_curve = r_base_k + val * span * 0.10;
            float d       = abs(dist - r_curve);

            // Noyau Gaussien large (sigma 5x > mode 5) — look tube neon diffus
            // chevauchement ~40% entre anneaux adjacents
            float sigma = 0.022;
            float gauss = exp(-(d * d) / (sigma * sigma)) * age_w;
            float halo  = exp(-d / (sigma * 4.0)) * 0.50 * age_w;

            // Accumulation additive (equivalent GL_ONE, GL_ONE au niveau fragment)
            vec3 c = mix(col(val, theta_m), vec3(1.0), gauss * 0.70);
            color += (gauss + halo) * c * 0.80;
        }

        float now_w = base_r * 0.014;
        color += u_pal1 * smoothstep(now_w * 2.5, 0.0, abs(dist - base_r)) * 0.75;
        color += smoothstep(base_r * 1.6, 0.0, dist) * 0.22 * u_pal0;

        if (u_has_center == 1) {
            vec2  uv_ctr = uv_c / base_r * 0.5 + 0.5;
            float mask   = smoothstep(base_r, base_r * 0.72, dist);
            vec4  img    = center_image(uv_ctr, uv_ctr);
            color = mix(color, img.rgb, mask * center_cov(uv_ctr));
        }

    // ── Tunnel Arcade — wireframe polygon tunnel, fragment-shader only ──
    } else if (u_viz_type == 8) {
        vec2 uv = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);

        float kick  = d_kick_accum * u_tunnel_kick_zoom;
        uv = uv / (1.0 + kick * 4.5);
        uv.x += kick * 0.035 * sin(u_time * 29.3);

        float chroma = kick * u_tunnel_chroma * 0.014;
        vec3 tr = tunnelColor(uv + vec2(chroma, 0.0));
        vec3 tg = tunnelColor(uv);
        vec3 tb = tunnelColor(uv - vec2(chroma, 0.0));
        color = vec3(tr.r, tg.g, tb.b) + bg * 0.12;

        color += vec3(1.0) * clamp(d_kick * 0.30, 0.0, 0.28);

        color *= 0.92 + 0.08 * sin(v_uv.y * 900.0 * PI);

        // Center image clipped to the tunnel polygon shape
        if (u_has_center == 1) {
            float cr   = u_halo_r_base * (1.0 + 0.08 * u_pulse * u_pulse_intensity);
            float pd   = polyInradius(uv, float(u_tunnel_sides));
            vec2  uctr = uv / cr * 0.5 + 0.5;
            float mask = smoothstep(cr, cr * 0.82, pd);
            vec4 s = center_image(uctr, uctr);
            color  = mix(color, s.rgb, s.a * mask * center_cov(uctr));
        }

    // ── Sine Plat — horizontal spline mirrored top/bottom ──
    } else if (u_viz_type == 9) {
        // Rotation around the centre (aspect-corrected so the line stays straight).
        // The full spectrum is stretched over the screen's extent along the
        // rotated direction (width at 0°, height at 90°, diagonal in between).
        vec2 rq = (v_uv - 0.5) * vec2(u_aspect, 1.0);
        float rc = cos(u_rotation), rs = sin(u_rotation);
        rq = mat2(rc, rs, -rs, rc) * rq;
        float span = min(u_aspect / max(abs(rc), 1e-3), 1.0 / max(abs(rs), 1e-3));
        vec2 v_uv = vec2(rq.x / span, rq.y) + 0.5;
        float n    = float(u_spline_n);
        float ry   = u_res_y * u_view_zoom;          // screen px per unit of height
        float w_px = ry * span;
        float s    = clamp(v_uv.x, 0.0, 1.0) * (n - 1.0);
        vec2  dv   = spline_eval(s, false) * (u_sine_amp * ry);        // px, px / index
        float slope = dv.y * (n - 1.0) / w_px;                          // px / px
        // Zoomed out, the ends of the line come into view: close the curve there
        // instead of stretching its last value forever (off at zoom >= 1).
        float past = max(abs(rq.x) - 0.5 * span, 0.0);
        float k_end = clamp((1.0 - u_view_zoom) * 10.0, 0.0, 1.0);
        dv.x *= mix(1.0, 1.0 - smoothstep(0.0, 0.15, past), k_end);
        float dy   = abs(v_uv.y - 0.5) * ry;
        float d_px = abs(dy - dv.x) / sqrt(1.0 + slope * slope);

        vec3 c = (u_pal_mode == 1) ? pal(s / max(n - 1.0, 1.0))
                                   : pal(clamp(u_sine_mean, 0.0, 1.0));
        vec4 ov = vec4(c, u_sine_fill) * clamp(dv.x - dy + 0.5, 0.0, 1.0)
                  * step(0.0001, u_sine_fill);
        ov = sine_strokes(ov, d_px, c, u_view_zoom);
        ov.a *= mix(1.0, 1.0 - smoothstep(0.10, 0.20, past), k_end);
        color = mix(color, ov.rgb, ov.a);

    // ── Halo Sine — closed spline around the center circle, ring + center image ──
    } else if (u_viz_type == 6) {
        vec2  uv_c = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float dist = length(uv_c);
        float px   = 2.0 / u_res_y;                  // one pixel in uv_c units
        float n    = float(u_spline_n);

        // Control point 0 at the top, then clockwise on screen, offset by rotation
        float a = atan(uv_c.y, uv_c.x);
        float s = mod((0.5 * PI - u_rotation - a) / (2.0 * PI) * n, n);
        vec2  rv = spline_eval(s, true) * (u_sine_amp * 2.0);
        float r_curve = u_halo_r_base * u_sine_gap + rv.x;
        // dr/dθ over r; floored so the term stays finite near the center
        float slope   = rv.y * n / (2.0 * PI) / max(dist, 0.5 * r_curve);
        float d_px    = abs(dist - r_curve) / sqrt(1.0 + slope * slope) / px;

        float freq_t = 1.0 - abs(2.0 * s / max(n - 1.0, 1.0) - 1.0);
        vec3  c = (u_pal_mode == 1) ? pal(clamp(freq_t, 0.0, 1.0))
                                    : pal(clamp(u_sine_mean, 0.0, 1.0));

        // Interior fill, punched out at the center circle (unpulsed radius)
        float in_fill = clamp((r_curve - dist) / px + 0.5, 0.0, 1.0)
                      * clamp((dist - u_halo_r_base) / px + 0.5, 0.0, 1.0);
        vec4 ov = vec4(c, u_sine_fill) * in_fill * step(0.0001, u_sine_fill);
        ov = sine_strokes(ov, d_px, c, 1.0);
        color = mix(color, ov.rgb, ov.a);
        float cov6 = ov.a;

        // Center image (pulsing), optionally pixelated
        float r_c = u_halo_r_base * (1.0 + 0.10 * u_pulse * u_pulse_intensity);
        if (u_has_center == 1) {
            vec2 uvt = uv_c / r_c * 0.5 + 0.5;
            vec2 uv_smooth = uvt;
            if (u_center_pixel > 1) {
                float blk = float(u_center_pixel) * px / (2.0 * r_c);
                uvt = (floor(uvt / blk) + 0.5) * blk;
            }
            float mask = clamp((r_c - dist) / px + 0.5, 0.0, 1.0) * center_cov(uv_smooth);
            color = mix(color, center_image(uvt, uv_smooth).rgb, mask);
            cov6 = max(cov6, mask);
        }

        // Ring glow around the center circle. Elements overwrite each other in draw
        // order; the resulting alpha lands cubed on colour / squared on the
        // background, matching the look of the former PIL patch composite.
        float rr  = max(4.0, r_c / px);
        float dpx = dist / px;
        float e1  = max(1.0, floor(rr / 35.0));
        float rw  = max(2.0, floor(rr / 20.0));
        vec4  ring = vec4(0.0);
        ring = mix(ring, vec4(u_pal0, 20.0 / 255.0), band_px(dpx, -1.0, rr * 1.5));
        ring = mix(ring, vec4(u_pal0, 12.0 / 255.0), band_px(dpx, -1.0, rr));
        for (int i = 7; i >= 1; i--) {
            ring = mix(ring, vec4(u_pal0, float(i) * 5.0 / 255.0),
                       band_px(dpx, rr - 1.0, rr + float(i) * e1));
        }
        ring = mix(ring, vec4(u_pal1, 200.0 / 255.0), band_px(dpx, rr - rw, rr));
        ring = mix(ring, vec4(vec3(1.0), 85.0 / 255.0), band_px(dpx, rr - rw * 0.5, rr));
        color = color * (1.0 - ring.a * ring.a) + ring.rgb * ring.a * ring.a * ring.a;
        cov6 = 1.0 - (1.0 - cov6) * (1.0 - ring.a * ring.a);
        if (u_out_alpha == 1) out_a = cov6;

    // ── Nuclear Shockwave — deep space + white shockwaves fired on each kick ──
    } else if (u_viz_type == 10) {
        vec2  uvc10  = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float r10    = length(uvc10);

        // Organic animated nebula: two scrolling octaves of value noise
        float neb    = vnoise(uvc10 * 3.0 + vec2(u_time * 0.05, u_time * 0.03)) * 0.65
                     + vnoise(uvc10 * 6.5 - vec2(u_time * 0.07, u_time * 0.04)) * 0.35;
        // Background breathes with the bass between kicks
        float breathe = 0.55 + d_bass * 1.2 + d_kick_accum * 0.5;
        color = mix(u_pal0, u_pal1, neb) * (0.04 + neb * 0.10) * breathe * u_nuke_bg;
        color += u_pal0 * 0.05 * smoothstep(1.3, 0.0, r10) * breathe * u_nuke_bg;

        // Static starfield with slow twinkle
        float sh10  = hash21(floor(v_uv * 320.0));
        float star  = smoothstep(0.994, 1.0, sh10);
        float tw    = 0.55 + 0.45 * sin(u_time * 2.5 + sh10 * 90.0);
        color += star * tw * vec3(0.85, 0.92, 1.0) * u_nuke_bg;

        // Live shockwaves — each ripple expands from center and fades with age
        float youngest = 1000.0;
        for (int i10 = 0; i10 < 8; i10++) {
            float age = u_time - u_shock_times[i10];
            if (age < 0.0 || age > u_nuke_life) continue;
            youngest     = min(youngest, age);
            float fade   = 1.0 - clamp(age / u_nuke_life, 0.0, 1.0);
            fade         = fade * fade;
            float radius = age * u_nuke_speed;                  // expansion speed
            float thick  = (0.012 + age * 0.025) * u_nuke_width; // softens as it travels
            float ring   = (1.0 - smoothstep(0.0, thick, abs(r10 - radius))) * fade;
            // trailing echo ring — the "ripples in water" feel
            float echo   = (1.0 - smoothstep(0.0, thick, abs(r10 - radius * 0.74)))
                           * fade * 0.45;
            vec3  wcol   = mix(u_pal2, vec3(1.0), 0.7);
            color += (ring * 1.6 + echo) * wcol;
        }

        // Whiteout flash on impact — brief, decays over the first ~0.12s
        float wo10 = clamp(1.0 - youngest / 0.12, 0.0, 1.0) * u_nuke_flash;
        color = mix(color, vec3(1.0), wo10);

    // ── Void Pull — black-hole spiral, space sucked inward, gravity on kick ──
    } else if (u_viz_type == 11) {
        vec2  uvc11  = (v_uv * 2.0 - 1.0) * vec2(u_aspect, 1.0);
        float r11    = length(uvc11);
        float ang11  = atan(uvc11.y, uvc11.x);

        // Gravity contraction: only the kick/bass distorts space (pulse = sub-bass
        // envelope with fast attack / slow release → snaps in then eases back).
        float pull   = clamp(u_pulse * u_void_pull, 0.0, 0.7);
        float r_w    = r11 * (1.0 - pull);

        // Constant, slow rotation — independent of audio
        float spd11  = u_void_speed;
        float arms   = float(u_void_arms);

        // Rotating spiral (slow, hypnotic)
        float spv    = fract(r_w * 5.0 + ang11 / (2.0 * PI) * arms - u_time * spd11);
        float spiral = smoothstep(0.09, 0.0, min(spv, 1.0 - spv));

        // Concentric rings scrolling inward (toward the void)
        float rnv    = fract(r_w * 7.0 + u_time * spd11 * 0.6);
        float rings  = smoothstep(0.06, 0.0, min(rnv, 1.0 - rnv));

        // Absolute void at the center + outer falloff
        float vmask  = smoothstep(0.0, 0.22, r11);
        float outer  = smoothstep(1.45, 0.15, r11);

        // Near-black background
        color = u_pal0 * 0.02;

        vec3 armCol = mix(u_pal1, u_pal2, clamp(r11, 0.0, 1.0));
        color += spiral * armCol * 0.55 * vmask * outer;
        color += rings * u_pal2 * 0.22 * vmask * outer;

        // High-frequency light rays beaming out from the center
        float rayPat = pow(0.5 + 0.5 * sin(ang11 * 14.0 - u_time * 0.6), 6.0);
        float rays   = rayPat * d_high * u_void_rays * smoothstep(1.2, 0.0, r11) * vmask;
        color += rays * mix(u_pal3, vec3(1.0), 0.5);

        // Center flares during the gravity contraction (kick feedback)
        color += pull * smoothstep(0.55, 0.0, r11) * u_pal2 * 0.5 * vmask;

    // ── Mycelium — organic filament network, domain-warped fbm iso-contours ──
    } else if (u_viz_type == 12) {
        vec2  uv  = (v_uv - 0.5) * vec2(u_aspect, 1.0) * 3.0;
        float r   = length(uv);
        float ang = atan(uv.y, uv.x);
        float sp  = u_time * u_psy_speed;

        // Domain warp: turns uniform noise into tortuous organic filaments.
        vec2 warp = vec2(pfbm(uv * 1.2 + sp * 0.2), pfbm(uv * 1.2 - sp * 0.15 + 5.0));
        vec2 puv  = uv + warp * (u_myc_warp + d_bass * 0.5)
                  + vec2(cos(ang * 6.0 + u_time), sin(ang * 6.0)) * 0.1;

        float fil    = pfbm(puv * u_myc_density + sp * 0.1);
        float lines  = abs(fract(fil * 6.0 + d_kick_accum * 0.5) - 0.5);
        float branch = 1.0 - smoothstep(0.0, u_myc_branch + d_bass * 0.04, lines);
        float grow   = smoothstep(2.5, 0.0, r) * (0.4 + u_myc_growth * 0.4 + d_kick_accum * 0.4);

        vec3 earth = mix(vec3(0.05, 0.12, 0.04), vec3(0.4, 0.5, 0.15), fil * 0.5 + 0.5);
        earth      = mix(earth, vec3(0.7, 0.6, 0.35), branch * d_high);
        vec3 col   = earth * branch * grow * (1.0 + d_kick * 1.5);

        // Spores: green points that pop only on kick.
        // pnoise peaks around ±0.66 (0.97 was never reached → spores invisible);
        // kick_accum (decaying) instead of the 1-frame kick so they stay visible.
        float spore = step(0.45, pnoise(uv * 8.0 + u_time)) * d_kick_accum * u_myc_spore;
        col += vec3(0.6, 0.9, 0.4) * spore;

        col += vec3(0.02, 0.04, 0.02) * (pfbm(uv * 0.5 + u_time * 0.05) * 0.5 + 0.5);
        col *= 1.0 - smoothstep(1.5, 3.0, r);   // vignette
        col = hueShiftRGB(col, u_hue);      // Teinte (Mycelium is RGB-authored)
        color = pow(max(psySat(col, u_psy_sat), vec3(0.0)), vec3(0.7));

    // ── Julia Morph — morphing Julia fractal, optional kaleidoscope mandala ──
    } else if (u_viz_type == 13) {
        vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);

        float zoom = u_jul_zoom + sin(u_time * u_psy_speed * u_jul_breathe) * 0.5 - d_kick_accum * 0.3;
        float rot  = u_time * u_psy_speed * u_jul_rotate + d_bass * 0.3;
        float cs   = cos(rot), sn = sin(rot);
        uv = mat2(cs, -sn, sn, cs) * uv * zoom;

        // Animated constant c: this is what makes the fractal morph continuously.
        vec2 c = vec2(-0.75 + sin(u_time * u_psy_speed * 0.13) * u_jul_morph + d_bass * 0.05,
                       0.12 + cos(u_time * u_psy_speed * 0.11) * u_jul_morph + d_mid * 0.04);

        vec2 z = uv; float iter = 0.0; const float MAXI = 64.0; bool esc = false;
        for (float i = 0.0; i < 64.0; i++) {
            z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
            if (dot(z, z) > 256.0) { iter = i; esc = true; break; }
            iter = i;
        }
        // Smooth (continuous) escape count → no colour banding between iterations.
        if (esc) iter = max(iter + 1.0 - log2(0.5 * log2(dot(z, z))), 0.0);
        float m = clamp(iter / MAXI, 0.0, 1.0);

        float hue    = fract(m * 2.0 + u_time * 0.05 + d_bass * 0.2 + u_hue);
        float bright = (u_jul_invert >= 1) ? pow(m, 1.5) : pow(1.0 - m, 1.5);
        vec3  col    = hsv2rgb(vec3(hue, 0.7 + d_high * 0.3, bright));

        float edge = smoothstep(0.4, 0.5, m) * smoothstep(0.6, 0.5, m);
        col += hsv2rgb(vec3(hue + 0.3, 1.0, 1.0)) * edge * d_high * u_jul_glow;

        col *= 1.0 + d_kick * 1.5;   // flash on kick
        color = pow(max(psySat(col, u_psy_sat), vec3(0.0)), vec3(0.6));

    // ── Alien Eye v2 — realistic almond eye, saccade scan, undulating crypts ──
    } else if (u_viz_type == 14) {
        vec2  uv = (v_uv - 0.5) * vec2(u_aspect, 1.0) * 2.0;
        float et = u_time * u_psy_speed;

        // 1. ALMOND silhouette: two parabolas → the eye exists where |y| < curve(x).
        float ax = 1.15, h = 0.55;
        float xn = uv.x / ax;
        float lidCurve = h * (1.0 - xn * xn);
        // Upper eyelid rolls down the almond curve as the eye blinks (0 open, 1 shut).
        float blinkAmt = clamp(u_eye_blink_amt, 0.0, 1.0);
        float lidY  = mix(lidCurve, -lidCurve * 0.85, blinkAmt);
        float upper = lidY;
        float lower = -lidCurve;
        float inEye = smoothstep(0.0, 0.02, upper - uv.y)
                    * smoothstep(0.0, 0.02, uv.y - lower)
                    * step(abs(xn), 1.0);

        // 2. SCLERA: off-white, shaded toward the corners (pink commissures).
        vec3 sclera = vec3(0.92, 0.90, 0.88);
        float corner = smoothstep(0.4, 1.0, abs(xn));
        sclera = mix(sclera, vec3(0.85, 0.55, 0.55), corner * 0.35);
        sclera *= 0.8 + 0.2 * smoothstep(0.6, 0.0, length(uv - vec2(0.0, 0.1)));

        // 2b. SCLERA FX (toggleable; masked to the sclera by irisMask below).
        if (u_eye_fx_veins == 1) {
            float vn = pfbm(uv * 3.5 + et * 0.1);
            float lines = 1.0 - smoothstep(0.0, 0.05, abs(fract(vn * 5.0) - 0.5));
            vec3 veinCol = hsv2rgb(vec3(fract(0.55 + u_hue + et * 0.05), 0.9, 1.0));
            sclera += veinCol * lines * (0.15 + d_bass * 0.8) * smoothstep(0.15, 0.6, abs(xn));
        }
        if (u_eye_fx_noise == 1) {
            float n = pfbm(uv * 2.5 + vec2(et * 0.15, -et * 0.1));
            n = pfbm(uv * 2.5 + n * 1.5);
            vec3 nCol = hsv2rgb(vec3(fract(n * 0.4 + u_hue + et * 0.03), 0.6, 1.0));
            sclera = mix(sclera, sclera * 0.6 + nCol * 0.5, 0.35 * (0.4 + d_mid * 0.6));
        }
        if (u_eye_fx_eyes == 1) {
            vec2 gg = fract(uv * 4.0) - 0.5;
            float rr2 = length(gg);
            float ring = smoothstep(0.32, 0.28, rr2) * smoothstep(0.18, 0.22, rr2);
            float pup2 = smoothstep(0.10, 0.06, rr2);
            float motif = ring + pup2;
            motif *= 0.5 + 0.5 * sin(et * 3.0 + dot(floor(uv * 4.0), vec2(1.7, 2.3)));
            vec3 mCol = hsv2rgb(vec3(fract(0.75 + u_hue), 0.8, 1.0));
            sclera += mCol * motif * (0.2 + d_high * 0.7);
        }
        if (u_eye_fx_holo == 1) {
            float cloud = pfbm(uv * 1.8 + et * 0.08);
            float ihue = fract(cloud + uv.x * 0.3 + uv.y * 0.2 + et * 0.06 + u_hue);
            vec3 holo = hsv2rgb(vec3(ihue, 0.7, 1.0));
            float pulse = 0.3 + 0.7 * (0.5 + 0.5 * sin(et * 2.0)) + d_kick * 0.5;
            sclera = mix(sclera, sclera * 0.5 + holo * 0.7, 0.4 * cloud * pulse);
        }

        // Gaze (CPU saccade) offsets the iris within the almond.
        vec2 gazePos = u_eye_gaze * vec2(0.5, 0.32);
        vec2 e = uv - gazePos;
        float rd = length(e);

        // 3. IRIS: bass domain-warp on the crypt coordinates + undulating radial fibres.
        float irisR = u_eye_iris + d_bass * 0.02;
        vec2 warpUV = e + vec2(pfbm(e * 3.0 + et * 0.3), pfbm(e * 3.0 - et * 0.25 + 5.0))
                        * (u_eye_warp * (0.15 * d_bass + 0.05));
        float rdW  = length(warpUV);
        float angW = atan(warpUV.y, warpUV.x);
        float radial = pfbm(vec2(angW * u_eye_crypts * 0.15, rdW * 6.0 - et * 0.6));
        float crypt  = abs(fract(radial * 4.0 + angW / 6.2831 * u_eye_crypts
                       + sin(rdW * 10.0 - et * 2.0) * u_eye_undul * 0.5) - 0.5);
        float cryptLines = 1.0 - smoothstep(0.0, 0.12, crypt);
        float hue = fract(0.58 + pfbm(e * 2.0) * 0.08 + u_hue);
        vec3 irisBase   = hsv2rgb(vec3(hue, 0.75, 0.5));
        vec3 irisBright = hsv2rgb(vec3(hue + 0.05, 0.6, 1.0));
        vec3 iris = mix(irisBase, irisBright, cryptLines * (0.5 + d_high * 0.6));
        iris *= 0.5 + 0.5 * smoothstep(u_eye_pupil, irisR * 0.8, rd);   // dark toward centre
        float limbus = smoothstep(irisR, irisR - 0.05, rd);            // dark limbal ring
        iris *= mix(0.3, 1.0, limbus);
        iris *= 1.0 + d_kick * 1.2;                                     // glint on kick
        float irisMask = smoothstep(irisR, irisR - 0.01, rd);

        // 4. PUPIL (round ↔ vertical slit via u_eye_slit), dilates on kick/bass.
        float pupilR = u_eye_pupil + d_kick_accum * 0.08 * u_eye_dilate + d_bass * 0.02;
        float slitW = pupilR * 0.35, slitH = pupilR * 2.2;
        float slitD = length(vec2(e.x / max(slitW, 1e-3), e.y / max(slitH, 1e-3))) * pupilR;
        float pupilD = mix(rd, slitD, u_eye_slit);
        float pupilMask = smoothstep(pupilR, pupilR - 0.008, pupilD);
        vec3 pupilCol = vec3(0.02, 0.0, 0.02);

        vec3 eyeCol = sclera;
        eyeCol = mix(eyeCol, iris, irisMask);
        eyeCol = mix(eyeCol, pupilCol, pupilMask);

        // 5. CATCHLIGHT (specular reflections) — gives the eye life.
        vec2 hl = gazePos + vec2(-0.12, 0.14);
        eyeCol += vec3(1.0) * smoothstep(0.06, 0.0, length(uv - hl)) * 0.9;
        eyeCol += vec3(1.0) * smoothstep(0.03, 0.0, length(uv - gazePos - vec2(0.08, -0.06))) * 0.4;

        vec3 col = eyeCol * inEye;
        float rim = smoothstep(0.0, 0.03, upper - uv.y) * smoothstep(0.03, 0.0, upper - uv.y)
                  + smoothstep(0.0, 0.03, uv.y - lower) * smoothstep(0.03, 0.0, uv.y - lower);
        col *= 1.0 - rim * 0.6;   // dark eyelash line
        col = psySat(col, u_psy_sat);
        color = pow(max(col, vec3(0.0)), vec3(0.72));

    // ── Swamp — reaction-diffusion / Turing patterns, recursive domain warp ──
    } else if (u_viz_type == 15) {
        vec2  uv = (v_uv - 0.5) * vec2(u_aspect, 1.0) * u_swp_scale;
        float sp = u_time * u_psy_speed;

        // Recursive domain warp (imitates reaction-diffusion): uv→q→rr→pattern.
        vec2 q  = vec2(pfbm(uv + sp * u_swp_flow),
                       pfbm(uv + vec2(5.2, 1.3) - sp * u_swp_flow * 0.8));
        vec2 rr = vec2(pfbm(uv + q * 2.0 + vec2(1.7, 9.2) + u_time * 0.1 * u_swp_mutate),
                       pfbm(uv + q * 2.0 + vec2(8.3, 2.8)));
        float pattern = pfbm(uv + rr * (2.0 + d_bass * 1.5));

        float turing  = smoothstep(u_swp_turing - 0.05, u_swp_turing, pattern)
                      * smoothstep(u_swp_turing + 0.3, u_swp_turing + 0.25, pattern);
        float turing2 = smoothstep(0.5, 0.52, fract(pattern * 3.0 + d_kick_accum));

        float hue   = 0.28 + pattern * 0.15 + d_bass * 0.05 + u_hue;
        vec3  base  = hsv2rgb(vec3(hue, 0.6 + d_mid * 0.3, 0.3 + pattern * 0.5));
        vec3  spots = hsv2rgb(vec3(hue - 0.1, 0.8, 0.7)) * turing;
        vec3  col   = mix(base, spots, turing) * (0.5 + d_bass * 0.5);

        col += hsv2rgb(vec3(hue + 0.2, 0.9, 1.0)) * turing2 * (0.3 + d_high * 0.5 + d_kick * 0.6) * u_swp_glow;

        col *= 1.0 + d_kick * 0.9;   // global pulse on kick
        float rvig = length(uv) * 0.25;
        col *= 1.0 - smoothstep(0.7, 1.4, rvig);   // vignette
        color = pow(max(psySat(col, u_psy_sat), vec3(0.0)), vec3(0.7));
    }

    // Global hue shift (all modes). Psy modes (12-15) already fold their hue into
    // their palettes internally, so only rotate the others here to avoid doubling.
    if (u_viz_type < 12) color = hueShiftRGB(color, u_hue);

    if (u_flash_enabled == 1) {
        float f = clamp(u_pulse * u_pulse_intensity * u_flash_intensity, 0.0, 0.92);
        color = mix(color, vec3(1.0), f);
    }

    // Transparent layer for every other mode: content is drawn over black, so
    // the brightest channel is its coverage (premultiplied: rgb <= a). Black →
    // fully transparent, glows → partially, solid colour → opaque.
    if (u_out_alpha == 2) out_a = clamp(max(color.r, max(color.g, color.b)), 0.0, 1.0);
    fragColor = vec4(color, out_a);
}
