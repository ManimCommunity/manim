#version 330

#include ../include/camera_uniform_declarations.glsl

in vec3 point;
in vec3 normal;
in vec4 color;
in vec2 uv;

out vec3 v_scene_point;
out vec3 v_scene_normal;
out vec4 v_color;
out vec2 v_uv;
// The point's z in the camera's frame: its depth (frame_depth) per fragment.
out float v_frame_z;

#include ../include/position_point_into_frame.glsl
#include ../include/get_gl_Position.glsl

void main(){
    v_scene_point = point;
    v_scene_normal = normal;
    v_color = color;
    v_uv = uv;
    vec3 frame_point = position_point_into_frame(point);
    v_frame_z = frame_point.z;
    gl_Position = get_gl_Position(frame_point);
}
