// BF16 inference only. One warp owns a complete row. Match the vector and
// reduction order of ATen 2.7.1's contiguous float mean on these shapes.
// See PHASE3.md for the supported input domain and the exactness checks.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

struct alignas(8) Four {
    __nv_bfloat16 v[4];
};

template <int Width, bool Weighted>
__global__ void normalize(Four* __restrict__ out, const Four* __restrict__ src,
                          const Four* __restrict__ weight, int rows, float eps) {
    constexpr int groups = Width / 128;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const int first = row * (Width / 4) + lane;
    Four data[groups];
    float squares[4] = {};
    #pragma unroll
    for (int j = 0; j < groups; ++j) {
        data[j] = src[first + 32 * j];
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const float x = __bfloat162float(data[j].v[col]);
            squares[col] += x * x;
        }
    }
    float mass = ((squares[0] + squares[1]) + squares[2]) + squares[3];
    #pragma unroll
    for (int gap = 1; gap < 32; gap *= 2)
        mass += __shfl_down_sync(0xffffffff, mass, gap);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, mass, 0) * (1.0f / Width) + eps);

    #pragma unroll
    for (int j = 0; j < groups; ++j) {
        Four w, result;
        if (Weighted) w = weight[lane + 32 * j];
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            float value = __bfloat162float(data[j].v[col]) * inv;
            if (Weighted) value *= __bfloat162float(w.v[col]);
            result.v[col] = __float2bfloat16_rn(value);
        }
        out[first + 32 * j] = result;
    }
}

template <int Width>
void run(Four* out, const Four* src, const Four* weight, int rows, float eps,
         cudaStream_t stream) {
    constexpr int warps = 4;
    const dim3 block(32, warps);
    const int grid = (rows + warps - 1) / warps;
    if (weight)
        normalize<Width, true><<<grid, block, 0, stream>>>(out, src, weight, rows, eps);
    else
        normalize<Width, false><<<grid, block, 0, stream>>>(out, src, weight, rows, eps);
}

extern "C" int rms(Four* out, const Four* x, const Four* w, int rows, int width,
                    float eps, cudaStream_t stream) {
    switch (width) {
        case 2048: run<2048>(out, x, w, rows, eps, stream); break;
        case 4096: run<4096>(out, x, w, rows, eps, stream); break;
        default: return -1;
    }
    return cudaPeekAtLastError();
}

// LTX split RoPE, where paired channels occupy separate half-heads.
// The cosine term rounds to BF16 *before* the addcmul, as in eager PyTorch.
__global__ void apply_rotation(__nv_bfloat16* dst, const __nv_bfloat16* x,
                               const __nv_bfloat16* cosine, const __nv_bfloat16* sine,
                               int n, int heads, int half_dim, int hs, int ts) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= n) return;
    int row = pair / half_dim;
    int channel = pair - row * half_dim;
    int t = row / heads;
    int h = row - t * heads;
    int c = t * ts + h * hs + channel;
    int start = row * (2 * half_dim) + channel;
    float a = __bfloat162float(x[start]);
    float b = __bfloat162float(x[start + half_dim]);
    float cs = __bfloat162float(cosine[c]);
    float sn = __bfloat162float(sine[c]);
    float u = __bfloat162float(__float2bfloat16_rn(a * cs));
    float v = __bfloat162float(__float2bfloat16_rn(b * cs));
    dst[start] = __float2bfloat16_rn(u - sn*b);
    dst[start+half_dim] = __float2bfloat16_rn(v + sn*a);
}

extern "C" int rotate(__nv_bfloat16* dst, const __nv_bfloat16* x,
                      const __nv_bfloat16* cosine, const __nv_bfloat16* sine,
                      int n, int heads, int half_dim, int hs, int ts,
                      cudaStream_t stream) {
    apply_rotation<<<(n+255)/256, 256, 0, stream>>>(dst,x,cosine,sine,n,heads,half_dim,hs,ts);
    return cudaPeekAtLastError();
}

// One pass over the activations for BF16 (x * scale) + shift, or
// residual + (branch * gate). Preserve both original rounding points.
// x and result are dense. One scale and shift row per temporal group.
struct alignas(16) Packed {
    __nv_bfloat162 lanes[4];
};

__global__ void grouped(Packed* out, const Packed* x, const Packed* scale,
                        const Packed* add, int ss, int as, int cols,
                        int per_group, bool residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= per_group) return;
    int g = blockIdx.y;
    int col = i % cols;
    int at = i + g * per_group;
    Packed row = x[at], mul = scale[g * ss + col];
    Packed rhs = add[residual ? at : g * as + col];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        auto product = __hmul2_rn(row.lanes[j], mul.lanes[j]);
        row.lanes[j] = __hadd2_rn(product, rhs.lanes[j]);
    }
    out[at] = row;
}

extern "C" int modulate(Packed* out, const Packed* x, const Packed* scale,
                         const Packed* add, int ss, int as, int cols,
                         int tokens, int groups, int residual, cudaStream_t stream) {
    const int n = tokens * cols;
    dim3 grid((n+255)/256, groups);
    grouped<<<grid, 256, 0, stream>>>(out,x,scale,add,ss,as,cols,n,residual);
    return cudaPeekAtLastError();
}
