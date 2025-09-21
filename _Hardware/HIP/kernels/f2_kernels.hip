// f2_kernels.hip
// F₂演算用HIPカーネル - 完全実装

#ifndef F2_KERNELS_HIP
#define F2_KERNELS_HIP

#include <hip/hip_runtime.h>
#include <stdint.h>

// AMDのウェーブフロントサイズ
#define WARP_SIZE 64
#define BLOCK_SIZE 256  // 4ウェーブフロント

// エラーチェックマクロ
#define HIP_CHECK(call) do { \
    hipError_t error = call; \
    if (error != hipSuccess) { \
        printf("HIP error at %s:%d - %s\n", __FILE__, __LINE__, \
               hipGetErrorString(error)); \
        abort(); \
    } \
} while(0)

// デバイス関数：64ビット整数のポップカウント
__device__ inline int popcount64(uint64_t x) {
    return __popcll(x);
}

// デバイス関数：パリティ計算（1の個数が奇数なら1）
__device__ inline uint64_t parity64(uint64_t x) {
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1;
}

// ===============================================
// 基本演算カーネル
// ===============================================

// XOR演算カーネル（F₂の加算）
__global__ void f2_xor_kernel(
    const uint64_t* __restrict__ left,
    const uint64_t* __restrict__ right,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    // グリッドストライドループで全要素を処理
    for (size_t i = tid; i < count; i += stride) {
        result[i] = left[i] ^ right[i];
    }
}

// AND演算カーネル（F₂の乗算）
__global__ void f2_and_kernel(
    const uint64_t* __restrict__ left,
    const uint64_t* __restrict__ right,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = left[i] & right[i];
    }
}

// NOT演算カーネル
__global__ void f2_not_kernel(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = ~input[i];
    }
}

// ===============================================
// 融合カーネル（複数演算を一度に実行）
// ===============================================

// XOR + AND融合カーネル（a XOR b AND c）
__global__ void f2_xor_and_fused_kernel(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    const uint64_t* __restrict__ c,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = (a[i] ^ b[i]) & c[i];
    }
}

// 3項XOR演算カーネル（a XOR b XOR c）
__global__ void f2_triple_xor_kernel(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    const uint64_t* __restrict__ c,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = a[i] ^ b[i] ^ c[i];
    }
}

// ===============================================
// ポップカウント・パリティカーネル
// ===============================================

// ポップカウント（1のビット数を数える）
__global__ void f2_popcount_kernel(
    const uint64_t* __restrict__ input,
    uint32_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = popcount64(input[i]);
    }
}

// パリティ計算カーネル
__global__ void f2_parity_kernel(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ result,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        result[i] = parity64(input[i]);
    }
}

// ===============================================
// リダクションカーネル
// ===============================================

// XORリダクション（全要素のXOR）
__global__ void f2_xor_reduce_kernel(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ partial_sums,
    size_t count)
{
    extern __shared__ uint64_t sdata[];

    size_t tid = threadIdx.x;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    // 各スレッドが要素を共有メモリにロード
    sdata[tid] = (i < count) ? input[i] : 0;
    __syncthreads();

    // ツリーリダクション
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < count) {
            sdata[tid] ^= sdata[tid + s];
        }
        __syncthreads();
    }

    // ブロックごとの結果を書き出し
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

// ANDリダクション（全要素のAND）
__global__ void f2_and_reduce_kernel(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ partial_sums,
    size_t count)
{
    extern __shared__ uint64_t sdata[];

    size_t tid = threadIdx.x;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < count) ? input[i] : 0xFFFFFFFFFFFFFFFFULL;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < count) {
            sdata[tid] &= sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

// ===============================================
// ビット転置カーネル（8x8ブロック）
// ===============================================

__device__ inline uint64_t transpose8x8_device(uint64_t x) {
    uint64_t t;

    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);

    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);

    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28);

    return x;
}

__global__ void f2_transpose8x8_kernel(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ output,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = tid; i < count; i += stride) {
        output[i] = transpose8x8_device(input[i]);
    }
}

// ===============================================
// メモリコピー最適化カーネル
// ===============================================

// 合体メモリアクセスを保証するコピー
__global__ void f2_aligned_copy_kernel(
    const uint64_t* __restrict__ src,
    uint64_t* __restrict__ dst,
    size_t count)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    // 128バイト（16要素）単位でアクセス
    for (size_t i = tid * 16; i < count; i += stride * 16) {
        #pragma unroll
        for (int j = 0; j < 16 && i + j < count; j++) {
            dst[i + j] = src[i + j];
        }
    }
}

#endif // F2_KERNELS_HIP