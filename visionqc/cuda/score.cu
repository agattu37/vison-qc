#include <cuda_runtime.h>

constexpr int warps = 4;
constexpr int max_dim = 128;

// Each warp owns a (patch, image) pair. Adjacent warps reuse the same factor.
template<bool cached>
__global__ void distances(const float* x, const float* mean, const float* factor,
                          float* out, int B, int D, int P) {
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int pair = blockIdx.x * warps + w;
    int p = pair / B, b = pair % B;
    if (p >= P) return;

    __shared__ float buf[warps][max_dim];
    float* v = buf[w];
    for (int i=lane; i<D; i+=32)
        v[i] = x[(b*D+i)*P+p] - mean[p*D+i];
    __syncwarp();

    const float* A = factor + p*D*D;
    float sum = 0;
    if constexpr (cached) {
        // A is inverse(L) transposed so lanes read consecutive rows.
        for (int i=lane; i<D; i+=32) {
            float y = 0;
            for (int j=0; j<=i; ++j)
                y = fmaf(A[j*D+i], v[j], y);
            sum = fmaf(y,y,sum);
        }
        for (int k=16; k; k/=2)
            sum += __shfl_down_sync(0xffffffff, sum, k);
    } else {
        for (int i=0; i<D; ++i) {
            float dot = 0;
            for (int j=lane; j<i; j+=32)
                dot = fmaf(A[i*D+j],v[j],dot);
            for (int k=16; k; k/=2)
                dot += __shfl_down_sync(0xffffffff, dot, k);
            if (lane==0) {
                v[i] = (v[i]-dot)/A[i*D+i];
                sum = fmaf(v[i],v[i],sum);
            }
            __syncwarp();
        }
    }
    if (lane==0) out[b*P+p] = sqrtf(sum);
}

extern "C" int launch(const float* x, const float* mu, const float* a, float* out,
                      int b, int d, int p, int cached, cudaStream_t stream) {
    int blocks = (b*p+warps-1)/warps;
    if (cached)
        distances<true><<<blocks,32*warps,0,stream>>>(x,mu,a,out,b,d,p);
    else
        distances<false><<<blocks,32*warps,0,stream>>>(x,mu,a,out,b,d,p);
    return cudaGetLastError();
}
