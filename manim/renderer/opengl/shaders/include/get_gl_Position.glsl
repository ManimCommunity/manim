// Assumes the following uniforms exist in the surrounding context:
// uniform vec2 frame_shape;
// uniform float focal_distance;
//
// get_gl_Position gives clip coordinates of a point in the camera's frame (see
// position_point_into_frame): x and y scaled to the frame, and w the perspective
// divide, which the GPU applies. So everything interpolated across a triangle
// (texture coordinates, scene points, colors) is interpolated in perspective, and
// points behind the camera (w <= 0) are clipped. z holds frame_depth; shaders that
// test depth write it per fragment (rasterized depth is interpolated in screen
// space).

#include frame_depth.glsl

float perspective_scale_factor(float z, float focal_distance){
    return max(0.0, focal_distance / (focal_distance - z));
}

// The perspective divide of a point at frame z: 1 at the frame, 0 at the camera.
float clip_w(float z){
    return (focal_distance - z) / focal_distance;
}

vec4 get_gl_Position(vec3 point){
    float w = clip_w(point.z);
    vec2 xy = point.xy * 2.0 / frame_shape;
    return vec4(xy, (2.0 * frame_depth(point.z) - 1.0) * w, w);
}
