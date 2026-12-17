// Experimental CUDA extension. Shared type, sum order, conversion and activation
// with the qualified baseline. Both paths write symmetric temporal padding once.
#include "../phase3/pixels.cu"

template <class Input>
__global__ void write_border(const Input* __restrict__ src, const float4* rms,
                              Packed* out, int n, int stride, int plane) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = blockIdx.y;
    const float4 a = read4(src, c * stride + i);
    const float4 d = rms[i];
    const Packed v = {{activate(a.x / d.x), activate(a.y / d.y),
                       activate(a.z / d.z), activate(a.w / d.w)}};
    const int k = c * (n + 2 * plane) + plane + i;
    out[k] = v;
    if (i < plane) out[k - plane] = v;
    if (i >= n - plane) out[k + plane] = v;
}

// One group of 16 threads per spatial sample. Match the original NCDHW
// channel reduction tree *including* the four sequential additions.
template <class T, int C>
__global__ void channel_border(const T* src, __nv_bfloat16* out, int n, int plane,
                               float eps) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (i >= n) return;
    const int lane = threadIdx.x % 16;
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    float a[C/16], sq = 0.0f;
    #pragma unroll
    for (int j=0; j<C/16; j++) {
        a[j] = static_cast<float>(src[i*C + j*16 + lane]);
        sq += a[j] * a[j];
    }
    float sum = sq;
    #pragma unroll
    for (int k=4; k<=12; k+=4)
        sum += __shfl_xor_sync(mask, sq, k, 16);
    sum += __shfl_xor_sync(mask, sum, 2, 16);
    sum += __shfl_xor_sync(mask, sum, 1, 16);
    const float d = sqrtf(__shfl_sync(mask, sum, 0, 16) * (1.0f / C) + eps);
    #pragma unroll
    for (int j=0; j<C/16; j++) {
        const __nv_bfloat16 v = activate(a[j] / d);
        const int k = (i + plane) * C + j*16 + lane;
        out[k] = v;
        if (i < plane) out[k - plane*C] = v;
        if (i >= n - plane) out[k + plane*C] = v;
    }
}

template <class T, class V>
int stage(const void* in, void* out, float4* temp, int n, int stride, int channels,
          int plane, float eps, cudaStream_t stream) {
    if (temp) {
        const V* ptr = static_cast<const V*>(in);
        n /= 4;
        denominator<<<(n+31)/32,dim3(32,4),0,stream>>>(ptr,temp,n,stride/4,channels,eps);
        cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        write_border<<<dim3((n+127)/128,channels),128,0,stream>>>(
            ptr,temp,static_cast<Packed*>(out),n,stride/4,plane/4);
    } else {
        const T* ptr = static_cast<const T*>(in);
        auto output = static_cast<__nv_bfloat16*>(out);
        switch (channels) {
        case 64: channel_border<T,64><<<(n+7)/8,128,0,stream>>>(ptr,output,n,plane,eps);break;
        case 128: channel_border<T,128><<<(n+7)/8,128,0,stream>>>(ptr,output,n,plane,eps);break;
        case 256: channel_border<T,256><<<(n+7)/8,128,0,stream>>>(ptr,output,n,plane,eps);break;
        case 512: channel_border<T,512><<<(n+7)/8,128,0,stream>>>(ptr,output,n,plane,eps);break;
        default: return cudaErrorInvalidValue;
        }
    }
    return cudaGetLastError();
}

extern "C" int border(const void* in, void* out, float4* temp, int n, int stride,
                      int channels, int plane, float eps, int fp32, cudaStream_t stream) {
    if (!in || !out || n<=0 || plane<=0 || n%plane || plane%4 ||
        (temp && (stride<n || stride%4)) || channels<64 || channels>512 ||
        channels%16 || (static_cast<long long>(n)+2LL*plane)*channels >= (1LL<<31))
        return cudaErrorInvalidValue;
    return fp32
        ? stage<float,float4>(in,out,temp,n,stride,channels,plane,eps,stream)
        : stage<__nv_bfloat16,Packed>(in,out,temp,n,stride,channels,plane,eps,stream);
}
