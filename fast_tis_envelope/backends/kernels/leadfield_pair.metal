uint t = thread_position_in_grid.x;
uint row = t / 32;
uint lane = t % 32;
if (row >= a_shape[0]) return;
float s1 = 0.0f, s2 = 0.0f;
long ar = (long)row * a_strides[0];
for (uint k = lane; k < a_shape[1]; k += 32) {
    float v = a[ar + (long)k * a_strides[1]];
    long ci = (long)k * currents_strides[0];
    s1 = metal::fma(v, currents[ci], s1);
    s2 = metal::fma(v, currents[ci + currents_strides[1]], s2);
}
s1 = simd_sum(s1);
s2 = simd_sum(s2);
if (lane == 0) {
    out[(long)row * 2] = s1;
    out[(long)row * 2 + 1] = s2;
}
