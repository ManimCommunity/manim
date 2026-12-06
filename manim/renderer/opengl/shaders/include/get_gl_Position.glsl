// Assumes the following uniforms exist in the surrounding context:
// uniform vec2 frame_shape;
// uniform float focal_distance;
//
// get_gl_Position gives clip coordinates of a point in the camera's frame (see
// position_point_into_frame): x and y scaled to the frame, and w the perspective
// divide, which the GPU applies. So everything interpolated across a triangle
// (texture coordinates, scene points, colors) is interpolated in perspective, and
// points behind the camera are clipped at a near plane just in front of it.
//
// z only places that near plane: z = w - 2 * NEAR_W is inside the near and far
// planes exactly where w > NEAR_W, so a triangle reaching behind the camera is cut
// there by every OpenGL implementation. Shaders that test depth write it per
// fragment (frame_depth.glsl): depth computed from z would be interpolated in
// screen space, and for points near the camera z and w are both near 0, which
// clipping implementations handle differently (Apple's software renderer drew
// such triangles with whole parts missing).

float perspective_scale_factor(float z, float focal_distance){
    return max(0.0, focal_distance / (focal_distance - z));
}

// The perspective divide of a point at frame z: 1 at the frame, 0 at the camera.
float clip_w(float z){
    return (focal_distance - z) / focal_distance;
}

// The perspective divide where points are clipped: just in front of the camera.
const float NEAR_W = 1e-3;

vec4 get_gl_Position(vec3 point){
    float w = clip_w(point.z);
    vec2 xy = point.xy * 2.0 / frame_shape;
    return vec4(xy, w - 2.0 * NEAR_W, w);
}
