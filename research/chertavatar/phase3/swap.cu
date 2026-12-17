// These banks are private to a single serialized renderer. Each pair
// names disjoint, equal, contiguous allocations. No value is converted.
#include <cuda_runtime.h>
#include <cstdint>

struct Bank {
    uint4* active;
    uint4* inactive;
    int64_t size;
};
static_assert(sizeof(Bank) == 3 * sizeof(int64_t));

__global__ void exchange(const Bank* pairs) {
    const auto row = pairs[blockIdx.y];
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < row.size) {
        uint4 tmp = row.active[i];
        row.active[i] = row.inactive[i];
        row.inactive[i] = tmp;
    }
}

extern "C" int exchange_cues(const Bank* pairs, int n, int width, cudaStream_t stream) {
    if (!pairs || n <= 0 || n > 65535 || width <= 0) return cudaErrorInvalidValue;
    dim3 grid((width + 255) / 256, n);
    exchange<<<grid, 256, 0, stream>>>(pairs);
    return cudaPeekAtLastError();
}
