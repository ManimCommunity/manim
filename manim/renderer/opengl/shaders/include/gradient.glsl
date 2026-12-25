// See PathPaints. An offset of zero leaves a solid path's color unchanged.
uniform sampler2D gradient_table;
flat in float gradient_offset;

vec4 gradient_texel(int index) {
    int width = textureSize(gradient_table, 0).x;
    return texelFetch(gradient_table, ivec2(index % width, index / width), 0);
}

vec4 path_color(vec4 solid) {
    if (gradient_offset == 0.0) return solid;
    int first = int(gradient_offset);
    vec4 line = gradient_texel(first - 1);
    float t = clamp(dot(line.xyz, vec3(gl_FragCoord.xy, 1.0)), 0.0, 1.0);
    float stop = t * line.w;
    int low = min(int(stop), int(line.w) - 1);
    return mix(gradient_texel(first + low), gradient_texel(first + low + 1),
               stop - float(low));
}
