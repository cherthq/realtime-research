// Specialize the two common channel-first decoder operations. The mean
// follows ATen's 4-way vector reduction across four warps. Keep the
// interleaved accumulators and the final reduction tree in that order.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

struct alignas(8) Packed {
    __nv_bfloat16 v[4];
};

__device__ __forceinline__ float4 read4(const Packed* src, int offset) {
    Packed p = src[offset];
    return make_float4(__bfloat162float(p.v[0]), __bfloat162float(p.v[1]),
                       __bfloat162float(p.v[2]), __bfloat162float(p.v[3]));
}

__device__ __forceinline__ float4 read4(const float4* src, int offset) {
    return src[offset];
}

__device__ __forceinline__ float4 sum4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <class Input>
__global__ void denominator(const Input* __restrict__ src, float4* __restrict__ out,
                            int n, int stride, int channels, float eps) {
    __shared__ float4 tile[4][32];
    int x = threadIdx.x, y = threadIdx.y;
    int offset = 32 * blockIdx.x + x;
    float4 sums[4] = {};
    if (offset < n) {
        for (int c = y; c < channels; c += 16) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 a = read4(src, offset + (c + 4 * i) * stride);
                sums[i] = sum4(sums[i], make_float4(a.x * a.x, a.y * a.y,
                                                   a.z * a.z, a.w * a.w));
            }
        }
    }
    tile[y][x] = sum4(sum4(sum4(sums[0], sums[1]), sums[2]), sums[3]);
    __syncthreads();
    if (y == 0 && offset < n) {
        float4 m = sum4(sum4(tile[0][x], tile[2][x]), sum4(tile[1][x], tile[3][x]));
        const float f = 1.0f / channels;
        out[offset] = make_float4(sqrtf(m.x * f + eps), sqrtf(m.y * f + eps),
                                  sqrtf(m.z * f + eps), sqrtf(m.w * f + eps));
    }
}

__device__ __forceinline__ __nv_bfloat16 activate(float x) {
    return __float2bfloat16_rn(x / (1.0f + expf(-x)));
}

template <class Input>
__global__ void normalize_silu(const Input* __restrict__ src,
                               const float4* __restrict__ rms,
                               Packed* __restrict__ out, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = blockIdx.y;
    float4 a = read4(src, c * stride + i);
    float4 d = rms[i];
    Packed result = {{activate(a.x / d.x), activate(a.y / d.y),
                      activate(a.z / d.z), activate(a.w / d.w)}};
    out[c*n + i] = result;
}

template <class T>
int launch(const T* in, float4* temp, Packed* out, int size, int stride,
           int channels, float eps, cudaStream_t stream) {
    const int n = size / 4;
    denominator<<<(n + 31) / 32, dim3(32,4), 0, stream>>>(
        in, temp, n, stride/4, channels, eps);
    auto ok = cudaGetLastError();
    if (ok != cudaSuccess) return ok;
    normalize_silu<<<dim3((n + 127) / 128, channels), 128, 0, stream>>>(
        in, temp, out, n, stride/4);
    return cudaGetLastError();
}

extern "C" int pixels(const void* in, float4* temp, Packed* out, int size,
                      int stride, int channels, float eps, int fp32,
                      cudaStream_t stream) {
    if (size <= 0 || size % 4 || stride < size || stride % 4 ||
        channels < 64 || channels > 512 || channels % 16)
        return cudaErrorInvalidValue;
    if (fp32)
        return launch(static_cast<const float4*>(in), temp, out, size, stride,
                      channels, eps, stream);
    return launch(static_cast<const Packed*>(in), temp, out, size, stride,
                  channels, eps, stream);
}
