// Specialize two layouts, preserving both earlier rounding points. All other
// signatures use the original implementation compiled with the same flags.
#include "../phase3/rms.cu"
#include <stdint.h>
#include <type_traits>

template <int V>
struct alignas(2 * V) Group {
    __nv_bfloat16 items[V];
};

template <int V, int D>
__global__ void pairs(Group<V>* __restrict__ y,
                      const Group<V>* __restrict__ x,
                      const Group<V>* c, const Group<V>* s,
                      int n, int shift, int hs, int ts) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    constexpr int width = D / V;
    int row = i / width;
    int k = i & (width - 1);
    int at = (row >> shift) * ts + (row & ((1 << shift) - 1)) * hs + k;
    int p = 2 * width * row + k;
    Group<V> a = x[p], b = x[p + width], cs = c[at], sn = s[at], u, w;
    #pragma unroll
    for (int j = 0; j < V; ++j) {
        float r = __bfloat162float(a.items[j]), t = __bfloat162float(b.items[j]);
        float co = __bfloat162float(cs.items[j]), si = __bfloat162float(sn.items[j]);
        float real = __bfloat162float(__float2bfloat16_rn(r * co));
        float imag = __bfloat162float(__float2bfloat16_rn(t * co));
        u.items[j] = __float2bfloat16_rn(real - si * t);
        w.items[j] = __float2bfloat16_rn(imag + si * r);
    }
    y[p] = u;
    y[p + width] = w;
}

template <int V>
int apply_pairs(__nv_bfloat16* dst, const __nv_bfloat16* src, const __nv_bfloat16* c,
                const __nv_bfloat16* s, int size, int heads, int width,
                int hs, int ts, cudaStream_t stream) {
    uintptr_t bits = (uintptr_t)dst | (uintptr_t)src | (uintptr_t)c | (uintptr_t)s;
    if (size % V || hs % V || ts % V || (bits & (2 * V - 1)) ||
        (width != 32 && width != 64) || heads < 1 || heads > 128 || (heads & (heads - 1))) {
        return rotate(dst, src, c, s, size, heads, width, hs, ts, stream);
    }
    int shift = __builtin_ctz((unsigned)heads);
    int n = size / V;
    auto launch = [&](auto d) {
        pairs<V, decltype(d)::value><<<(n + 255) / 256, 256, 0, stream>>>(
            (Group<V>*)dst, (const Group<V>*)src, (const Group<V>*)c,
            (const Group<V>*)s, n, shift, hs / V, ts / V);
    };
    if (width == 32) launch(std::integral_constant<int, 32>{});
    else launch(std::integral_constant<int, 64>{});
    return cudaPeekAtLastError();
}

#define ENTRY(V) \
extern "C" int stripe##V(__nv_bfloat16* y, const __nv_bfloat16* x, \
                         const __nv_bfloat16* c, const __nv_bfloat16* s, \
                         int size, int h, int d, int hs, int ts, cudaStream_t stream) { \
    return apply_pairs<V>(y,x,c,s,size,h,d,hs,ts,stream); \
}
ENTRY(2)
ENTRY(4)
ENTRY(8)

template <bool Residual>
__global__ void scale_rows(Packed* out, const Packed* x, const Packed* scale,
                           const Packed* add, int ss, int as, int mask, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int at = i + blockIdx.y * n;
    int col = i & mask;
    Packed val = x[at], mul = scale[blockIdx.y * ss + col];
    Packed rhs = add[Residual ? at : blockIdx.y * as + col];
    #pragma unroll
    for (int j=0; j<4; ++j)
        val.lanes[j] = __hadd2_rn(__hmul2_rn(val.lanes[j], mul.lanes[j]), rhs.lanes[j]);
    out[at] = val;
}

extern "C" int rowwise(Packed* y, const Packed* x, const Packed* s, const Packed* a,
                        int ss, int as, int cols, int tokens, int groups, int residual,
                        cudaStream_t stream) {
    if (cols != 512 && cols != 256)
        return modulate(y, x, s, a, ss, as, cols, tokens, groups, residual, stream);
    const int n = tokens * cols;
    dim3 grid((n + 255) / 256, groups);
    if (residual) scale_rows<true><<<grid, 256, 0, stream>>>(y, x, s, a, ss, as, cols-1, n);
    else scale_rows<false><<<grid, 256, 0, stream>>>(y, x, s, a, ss, as, cols-1, n);
    return cudaPeekAtLastError();
}
