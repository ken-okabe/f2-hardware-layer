// f2_hip_api.cpp
// P/Invoke用のC APIラッパー - 完全実装

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <atomic>
#include <mutex>

// カーネル宣言（f2_kernels.hipから）
extern "C" {

// デバイス管理構造体
struct F2HipDevice {
    int device_id;
    hipDeviceProp_t properties;
    size_t free_memory;
    size_t total_memory;
    bool is_initialized;
};

// ストリーム管理
struct F2HipStream {
    hipStream_t stream;
    bool is_busy;
    std::atomic<int> ref_count;
};

// グローバルなデバイス管理
static std::vector<F2HipDevice> g_devices;
static std::mutex g_device_mutex;
static thread_local int tls_current_device = -1;

// メモリプール管理
struct F2MemoryBlock {
    void* device_ptr;
    size_t size;
    bool in_use;
};

static std::vector<F2MemoryBlock> g_memory_pool;
static std::mutex g_memory_mutex;

// ===============================================
// 初期化・終了処理
// ===============================================

int f2_hip_initialize() {
    std::lock_guard<std::mutex> lock(g_device_mutex);

    if (!g_devices.empty()) {
        return 0; // すでに初期化済み
    }

    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess) {
        return -1;
    }

    g_devices.resize(device_count);

    for (int i = 0; i < device_count; i++) {
        g_devices[i].device_id = i;
        hipGetDeviceProperties(&g_devices[i].properties, i);

        hipSetDevice(i);
        size_t free, total;
        hipMemGetInfo(&free, &total);
        g_devices[i].free_memory = free;
        g_devices[i].total_memory = total;
        g_devices[i].is_initialized = true;
    }

    if (device_count > 0) {
        hipSetDevice(0);
        tls_current_device = 0;
    }

    return device_count;
}

void f2_hip_finalize() {
    std::lock_guard<std::mutex> lock(g_device_mutex);

    // メモリプールのクリーンアップ
    for (auto& block : g_memory_pool) {
        if (block.device_ptr) {
            hipFree(block.device_ptr);
        }
    }
    g_memory_pool.clear();

    g_devices.clear();
    tls_current_device = -1;

    hipDeviceReset();
}

// ===============================================
// デバイス管理
// ===============================================

int f2_hip_get_device_count() {
    std::lock_guard<std::mutex> lock(g_device_mutex);
    return static_cast<int>(g_devices.size());
}

int f2_hip_set_device(int device_id) {
    if (device_id < 0 || device_id >= static_cast<int>(g_devices.size())) {
        return -1;
    }

    hipError_t err = hipSetDevice(device_id);
    if (err != hipSuccess) {
        return -1;
    }

    tls_current_device = device_id;
    return 0;
}

int f2_hip_get_current_device() {
    return tls_current_device;
}

void f2_hip_get_device_info(int device_id, char* name_buffer, int buffer_size,
                            size_t* total_memory, size_t* free_memory,
                            int* compute_units, int* warp_size) {
    if (device_id < 0 || device_id >= static_cast<int>(g_devices.size())) {
        return;
    }

    const F2HipDevice& dev = g_devices[device_id];

    if (name_buffer && buffer_size > 0) {
        strncpy(name_buffer, dev.properties.name, buffer_size - 1);
        name_buffer[buffer_size - 1] = '\0';
    }

    if (total_memory) *total_memory = dev.total_memory;
    if (free_memory) *free_memory = dev.free_memory;
    if (compute_units) *compute_units = dev.properties.multiProcessorCount;
    if (warp_size) *warp_size = dev.properties.warpSize;
}

// ===============================================
// メモリ管理
// ===============================================

void* f2_hip_malloc(size_t size) {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, size);

    if (err != hipSuccess) {
        return nullptr;
    }

    // メモリプールに追加
    std::lock_guard<std::mutex> lock(g_memory_mutex);
    g_memory_pool.push_back({ptr, size, true});

    return ptr;
}

void f2_hip_free(void* ptr) {
    if (!ptr) return;

    hipFree(ptr);

    // メモリプールから削除
    std::lock_guard<std::mutex> lock(g_memory_mutex);
    g_memory_pool.erase(
        std::remove_if(g_memory_pool.begin(), g_memory_pool.end(),
                      [ptr](const F2MemoryBlock& block) {
                          return block.device_ptr == ptr;
                      }),
        g_memory_pool.end());
}

void* f2_hip_malloc_host(size_t size) {
    void* ptr = nullptr;
    hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocDefault);
    return (err == hipSuccess) ? ptr : nullptr;
}

void f2_hip_free_host(void* ptr) {
    if (ptr) {
        hipHostFree(ptr);
    }
}

int f2_hip_memcpy_h2d(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyHostToDevice);
    return (err == hipSuccess) ? 0 : -1;
}

int f2_hip_memcpy_d2h(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyDeviceToHost);
    return (err == hipSuccess) ? 0 : -1;
}

int f2_hip_memcpy_d2d(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyDeviceToDevice);
    return (err == hipSuccess) ? 0 : -1;
}

// 非同期メモリコピー
int f2_hip_memcpy_h2d_async(void* dst, const void* src, size_t size, void* stream) {
    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;
    hipError_t err = hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice, hip_stream);
    return (err == hipSuccess) ? 0 : -1;
}

int f2_hip_memcpy_d2h_async(void* dst, const void* src, size_t size, void* stream) {
    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;
    hipError_t err = hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost, hip_stream);
    return (err == hipSuccess) ? 0 : -1;
}

// ===============================================
// ストリーム管理
// ===============================================

void* f2_hip_create_stream() {
    hipStream_t stream;
    hipError_t err = hipStreamCreate(&stream);
    return (err == hipSuccess) ? stream : nullptr;
}

void f2_hip_destroy_stream(void* stream) {
    if (stream) {
        hipStreamDestroy(static_cast<hipStream_t>(stream));
    }
}

int f2_hip_stream_synchronize(void* stream) {
    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;
    hipError_t err = hipStreamSynchronize(hip_stream);
    return (err == hipSuccess) ? 0 : -1;
}

int f2_hip_device_synchronize() {
    hipError_t err = hipDeviceSynchronize();
    return (err == hipSuccess) ? 0 : -1;
}

// ===============================================
// カーネル起動関数
// ===============================================

// グリッドとブロックサイズの計算
void calculate_grid_block(size_t count, dim3& grid, dim3& block) {
    block.x = 256;  // 4ウェーブフロント
    block.y = 1;
    block.z = 1;

    grid.x = (count + block.x - 1) / block.x;
    grid.y = 1;
    grid.z = 1;

    // 最大グリッドサイズの制限
    if (grid.x > 65535) {
        grid.x = 65535;
    }
}

// XOR演算
int f2_hip_xor(const uint64_t* d_left, const uint64_t* d_right,
               uint64_t* d_result, size_t count, void* stream) {
    if (!d_left || !d_right || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_xor_kernel, grid, block, 0, hip_stream,
                       d_left, d_right, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// AND演算
int f2_hip_and(const uint64_t* d_left, const uint64_t* d_right,
               uint64_t* d_result, size_t count, void* stream) {
    if (!d_left || !d_right || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_and_kernel, grid, block, 0, hip_stream,
                       d_left, d_right, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// NOT演算
int f2_hip_not(const uint64_t* d_input, uint64_t* d_result,
               size_t count, void* stream) {
    if (!d_input || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_not_kernel, grid, block, 0, hip_stream,
                       d_input, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// 融合演算：XOR + AND
int f2_hip_xor_and_fused(const uint64_t* d_a, const uint64_t* d_b,
                         const uint64_t* d_c, uint64_t* d_result,
                         size_t count, void* stream) {
    if (!d_a || !d_b || !d_c || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_xor_and_fused_kernel, grid, block, 0, hip_stream,
                       d_a, d_b, d_c, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// 3項XOR
int f2_hip_triple_xor(const uint64_t* d_a, const uint64_t* d_b,
                      const uint64_t* d_c, uint64_t* d_result,
                      size_t count, void* stream) {
    if (!d_a || !d_b || !d_c || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_triple_xor_kernel, grid, block, 0, hip_stream,
                       d_a, d_b, d_c, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// ポップカウント
int f2_hip_popcount(const uint64_t* d_input, uint32_t* d_result,
                    size_t count, void* stream) {
    if (!d_input || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_popcount_kernel, grid, block, 0, hip_stream,
                       d_input, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// パリティ
int f2_hip_parity(const uint64_t* d_input, uint64_t* d_result,
                  size_t count, void* stream) {
    if (!d_input || !d_result || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_parity_kernel, grid, block, 0, hip_stream,
                       d_input, d_result, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// XORリダクション
int f2_hip_xor_reduce(const uint64_t* d_input, uint64_t* d_result,
                      size_t count, void* stream) {
    if (!d_input || !d_result || count == 0) {
        return -1;
    }

    const int block_size = 256;
    int num_blocks = (count + block_size - 1) / block_size;

    // 部分和用の一時バッファ
    uint64_t* d_partial;
    hipMalloc(&d_partial, num_blocks * sizeof(uint64_t));

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    // 第1段階：各ブロックで部分リダクション
    hipLaunchKernelGGL(f2_xor_reduce_kernel, num_blocks, block_size,
                       block_size * sizeof(uint64_t), hip_stream,
                       d_input, d_partial, count);

    // 第2段階：部分和を最終リダクション
    if (num_blocks > 1) {
        hipLaunchKernelGGL(f2_xor_reduce_kernel, 1, block_size,
                           block_size * sizeof(uint64_t), hip_stream,
                           d_partial, d_result, num_blocks);
    } else {
        hipMemcpy(d_result, d_partial, sizeof(uint64_t), hipMemcpyDeviceToDevice);
    }

    hipFree(d_partial);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// ビット転置
int f2_hip_transpose8x8(const uint64_t* d_input, uint64_t* d_output,
                        size_t count, void* stream) {
    if (!d_input || !d_output || count == 0) {
        return -1;
    }

    dim3 grid, block;
    calculate_grid_block(count, grid, block);

    hipStream_t hip_stream = (stream) ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(f2_transpose8x8_kernel, grid, block, 0, hip_stream,
                       d_input, d_output, count);

    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : -1;
}

// ===============================================
// エラー処理
// ===============================================

const char* f2_hip_get_error_string(int error_code) {
    return hipGetErrorString(static_cast<hipError_t>(error_code));
}

int f2_hip_get_last_error() {
    return static_cast<int>(hipGetLastError());
}

} // extern "C"