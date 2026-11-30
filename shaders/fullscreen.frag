#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D u_image;

void main() {
    // CUDA writes row 0 at the bottom (as the OpenGL backend displayed it);
    // Vulkan samples v=0 at the top, so flip.
    outColor = texture(u_image, vec2(v_uv.x, 1.0 - v_uv.y));
}
