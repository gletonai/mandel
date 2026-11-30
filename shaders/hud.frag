#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D u_hud;

void main() {
    // RGBA8 HUD image, rows top-down, same orientation as the screen.
    outColor = texture(u_hud, v_uv);
}
