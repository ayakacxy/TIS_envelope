extern "C" __global__ void directional(const float* a, const float* b, const float* d, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t j = (size_t)i * 3;
    float x = a[j]*d[j]+a[j+1]*d[j+1]+a[j+2]*d[j+2];
    float y = b[j]*d[j]+b[j+1]*d[j+1]+b[j+2]*d[j+2];
    out[i] = 2.0f * fminf(fabsf(x), fabsf(y));
}
