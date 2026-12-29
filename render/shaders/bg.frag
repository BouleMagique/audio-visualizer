#version 330 core

in vec2 v_uv0;
out vec4 fragColor;
#define v_uv v_uv0

uniform sampler2D u_tex;
uniform int   u_has_image;
uniform float u_opacity;
uniform float u_img_aspect;     // image width / height
uniform float u_canvas_aspect;  // canvas width / height
uniform float u_zoom;           // 1.0 + reactive zoom
uniform int   u_fit;            // 0 cover, 1 contain, 2 stretch, 3 tile
uniform vec2  u_offset;         // NDC
uniform float u_scale;
uniform float u_hue;            // 0-1 = full turn

// Hue rotation around the grey axis, same as radial.frag
vec3 hueShift(vec3 col, float h) {
    if (h == 0.0) return col;
    const vec3 k = vec3(0.57735026919);
    float c = cos(h * 6.28318530718), s = sin(h * 6.28318530718);
    return col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c);
}

void main() {
    if (u_has_image == 0) {
        fragColor = vec4(0.0, 0.0, 0.0, u_opacity);
        return;
    }

    // Kick zoom is centred on the screen, the offset and scale are the image's own.
    float kz = max(u_zoom, 0.0001);
    vec2 uv = v_uv - 0.5 - u_offset * 0.5 * kz;
    float k = u_canvas_aspect / u_img_aspect;
    if (u_fit == 0) {                                  // cover: crop the overflow
        if (k > 1.0) uv.y /= k; else uv.x *= k;
    } else if (u_fit != 2) {                           // contain / tile: whole image
        if (k > 1.0) uv.x *= k; else uv.y /= k;
    }                                                  // 2 = stretch
    uv = uv / kz / max(u_scale, 0.0001) + 0.5;

    vec3 c;
    if (u_fit == 3) {
        c = texture(u_tex, uv).rgb;                    // the texture repeats
    } else {
        // Nothing outside the image, with a 1-pixel edge
        vec2 e = (0.5 - abs(uv - 0.5)) / max(fwidth(uv), vec2(1e-6)) + 1.0;
        c = texture(u_tex, clamp(uv, 0.0, 1.0)).rgb * clamp(min(e.x, e.y), 0.0, 1.0);
    }
    fragColor = vec4(clamp(hueShift(c, u_hue), 0.0, 1.0), u_opacity);
}
