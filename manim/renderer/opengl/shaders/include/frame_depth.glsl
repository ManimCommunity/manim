// Depth in [0, 1] of a point at frame z (see position_point_into_frame): nearer the
// camera (larger z), smaller. The same for flat and perspective views, so meshes
// keep their depth order however the camera is set.
float frame_depth(float z){
    return clamp(0.5 - 0.005 * z, 0.0, 1.0);
}
