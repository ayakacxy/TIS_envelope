__device__ __forceinline__ float envelope_value_n4_strict(
    float e1x0, float e1y0, float e1z0,
    const float e2x, const float e2y, const float e2z
) {
    const float eps = 1.0e-12f;
    const float lx = sqrtf(e1x0 * e1x0 + e1y0 * e1y0 + e1z0 * e1z0);
    const float ly = sqrtf(e2x * e2x + e2y * e2y + e2z * e2z);
    const float point = e1x0 * e2x + e1y0 * e2y + e1z0 * e2z;
    float denom = lx * ly;
    if (denom < eps) denom = eps;
    float cosv = point / denom;
    if (cosv <= 0.0f) {
        e1x0 = -e1x0; e1y0 = -e1y0; e1z0 = -e1z0;
        cosv = -cosv;
    }
    float val = 0.0f;
    const bool equal_vectors =
        (e1x0 == e2x) && (e1y0 == e2y) && (e1z0 == e2z);
    if (equal_vectors) {
        val = 2.0f * lx;
    } else {
        if (ly <= lx) {
            if (ly < lx * cosv) {
                val = 2.0f * ly;
            } else {
                const float dx = e1x0 - e2x;
                const float dy = e1y0 - e2y;
                const float dz = e1z0 - e2z;
                const float cx = e2y * dz - e2z * dy;
                const float cy = e2z * dx - e2x * dz;
                const float cz = e2x * dy - e2y * dx;
                float dn = sqrtf(dx * dx + dy * dy + dz * dz);
                if (dn < eps) dn = eps;
                val = 2.0f * sqrtf(cx * cx + cy * cy + cz * cz) / dn;
            }
        }
        if (lx < ly) {
            if (lx < ly * cosv) {
                val = 2.0f * lx;
            } else {
                const float dx = e2x - e1x0;
                const float dy = e2y - e1y0;
                const float dz = e2z - e1z0;
                const float cx = e1y0 * dz - e1z0 * dy;
                const float cy = e1z0 * dx - e1x0 * dz;
                const float cz = e1x0 * dy - e1y0 * dx;
                float dn = sqrtf(dx * dx + dy * dy + dz * dz);
                if (dn < eps) dn = eps;
                val = 2.0f * sqrtf(cx * cx + cy * cy + cz * cz) / dn;
            }
        }
    }
    return val;
}

extern "C" __global__ void envelope_existing(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = envelope_value_n4_strict(a[3*i], a[3*i+1], a[3*i+2], b[3*i], b[3*i+1], b[3*i+2]);
}
