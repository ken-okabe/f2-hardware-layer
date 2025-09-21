// f2_hip_advanced_api.cpp
// 第3段階：高度なカーネル用APIラッパー

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <atomic>
#include <mutex>
#include <unordered_map>

extern "C" {

// ===============================================
// パフォーマンスプロファイリング構造体
// ===============================================

struct KernelProfile {
    std::string name;
    size_t input_size;
    double execution_time_ms;
    double bandwidth_gbps;
    double compute_gflops;
    int invocation_count;

    KernelProfile() :
        input_size(0),
        execution_time_ms(0),
        bandwidth_gbps(0),
        compute_gflops(0),
        invocation_count(0) {}
};

// グローバルプロファイリングデータ
static std::unordered_map<std::string, KernelProfile> g_profiles;
static std::mutex g_profile_mutex;

// タイミングイベント
struct TimingEvent {
    hipEvent_t start;
    hipEvent_t stop;

    TimingEvent() {
        hipEventCreate(&start);
        hipEventCreate(&stop);
    }

    ~TimingEvent() {
        hipEventDestroy(start);
        hipEventDestroy(stop);
    }

    void record_start(hipStream_t stream = 0) {
        hipEventRecord(start, stream);
    }

    void record_stop(hipStream_t stream = 0) {
        hipEventRecord(stop, stream);
    }

    float get_elapsed_ms() {
        hipEventSynchronize(stop);
        float ms = 0;
        hipEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

// ===============================================
// 動的閾値調整システム
// ===============================================

struct ThresholdManager {
    std::unordered_map<std::string, size_t> thresholds;
    std::unordered_map<std::string, double> cpu_times;
    std::unordered_map<std::string, double> gpu_times;
    std::mutex mutex;

    size_t get_threshold(const std::string& operation) {
        std::lock_guard<std::mutex> lock(mutex);

        auto it = thresholds.find(operation);
        if (it != thresholds.end()) {
            return it->second;
        }

        // デフォルト閾値
        if (operation == "matrix_multiply") {
            return 64;  // 64x64以上でGPU
        } else if (operation == "transpose") {
            return 128; // 128x128以上でGPU
        } else {
            return 1000; // その他の演算
        }
    }

    void update_threshold(const std::string& operation,
                         size_t size,
                         double cpu_time,
                         double gpu_time) {
        std::lock_guard<std::mutex> lock(mutex);

        cpu_times[operation] = cpu_time;
        gpu_times[operation] = gpu_time;

        // GPU時間（転送含む）がCPU時間より短ければ閾値を下げる
        if (gpu_time < cpu_time * 0.8) { // 20%以上高速
            thresholds[operation] = size * 3 / 4;  // 25%減
        } else if (gpu_time > cpu_time * 1.2) { // 20%以上低速
            thresholds[operation] = size * 5 / 4;  // 25%増
        }
    }

    double get_speedup(const std::string& operation) {
        std::lock_guard<std::mutex> lock(mutex);

        auto cpu_it = cpu_times.find(operation);
        auto gpu_it = gpu_times.find(operation);

        if (cpu_it != cpu_times.end() && gpu_it != gpu_times.end()) {
            return cpu_it->second / gpu_it->second;
        }

        return 1.0;
    }
};

static ThresholdManager g_threshold_manager;

// ===============================================
// 行列積API
// ===============================================

// 基本行列積
int f2_hip_matrix_multiply(
    const uint64_t* d_A,
    const uint64_t* d_B,
    uint64_t* d_C,
    int M, int N, int K,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    TimingEvent timing;
    timing.record_start(hip_stream);

    // グリッドとブロックの設定
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);

    // カーネル起動
    hipLaunchKernelGGL(
        f2_matrix_multiply_basic,
        grid, block, 0, hip_stream,
        d_A, d_B, d_C, M, N, K
    );

    timing.record_stop(hip_stream);

    // プロファイリング記録
    if (stream == nullptr) {
        float elapsed = timing.get_elapsed_ms();

        std::lock_guard<std::mutex> lock(g_profile_mutex);
        auto& profile = g_profiles["matrix_multiply_basic"];
        profile.name = "matrix_multiply_basic";
        profile.input_size = M * N * K;
        profile.execution_time_ms = elapsed;
        profile.bandwidth_gbps = (2.0 * M * N * K * sizeof(uint64_t)) / (elapsed * 1e6);
        profile.invocation_count++;
    }

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// タイル化行列積
int f2_hip_matrix_multiply_tiled(
    const uint64_t* d_A,
    const uint64_t* d_B,
    uint64_t* d_C,
    int M_blocks, int N_blocks, int K_blocks,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(N_blocks, M_blocks);

    hipLaunchKernelGGL(
        f2_matrix_multiply_tiled,
        grid, block,
        2 * TILE_SIZE * TILE_SIZE * sizeof(uint64_t),
        hip_stream,
        d_A, d_B, d_C, M_blocks, N_blocks, K_blocks
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// ビットパック行列積
int f2_hip_matrix_multiply_bitpacked(
    const uint64_t* d_A,
    const uint64_t* d_B,
    uint64_t* d_C,
    int M, int N_blocks, int K_blocks,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(16, 16);
    dim3 grid((N_blocks + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);

    hipLaunchKernelGGL(
        f2_matrix_multiply_bitpacked,
        grid, block, 0, hip_stream,
        d_A, d_B, d_C, M, N_blocks, K_blocks
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// ウェーブフロント最適化行列積
int f2_hip_matrix_multiply_wavefront(
    const uint64_t* d_A,
    const uint64_t* d_B,
    uint64_t* d_C,
    int M, int N, int K,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    // ウェーブフロントサイズに合わせた設定
    dim3 block(256);  // 4ウェーブフロント
    dim3 grid((N + 63) / 64, (M + 3) / 4);

    hipLaunchKernelGGL(
        f2_matrix_multiply_wavefront,
        grid, block, 0, hip_stream,
        d_A, d_B, d_C, M, N, K
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// 最適な行列積を自動選択
int f2_hip_matrix_multiply_auto(
    const uint64_t* d_A,
    const uint64_t* d_B,
    uint64_t* d_C,
    int M, int N, int K,
    void* stream)
{
    // サイズに基づいて最適なカーネルを選択
    size_t total_ops = (size_t)M * N * K;

    if (total_ops < 1000) {
        // 小さい行列：基本カーネル
        return f2_hip_matrix_multiply(d_A, d_B, d_C, M, N, K, stream);
    } else if ((M % TILE_SIZE == 0) && (N % TILE_SIZE == 0) && (K % TILE_SIZE == 0)) {
        // タイルサイズの倍数：タイル化カーネル
        return f2_hip_matrix_multiply_tiled(
            d_A, d_B, d_C,
            M / TILE_SIZE, N / TILE_SIZE, K / TILE_SIZE,
            stream);
    } else if ((N % 64 == 0) && (K % 64 == 0)) {
        // ビット境界に整列：ビットパックカーネル
        return f2_hip_matrix_multiply_bitpacked(
            d_A, d_B, d_C,
            M, N / 64, K / 64,
            stream);
    } else {
        // その他：ウェーブフロント最適化
        return f2_hip_matrix_multiply_wavefront(d_A, d_B, d_C, M, N, K, stream);
    }
}

// ===============================================
// 転置API
// ===============================================

// 基本転置
int f2_hip_matrix_transpose(
    const uint64_t* d_input,
    uint64_t* d_output,
    int rows, int cols,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(16, 16);
    dim3 grid((cols + block.x - 1) / block.x,
              (rows + block.y - 1) / block.y);

    hipLaunchKernelGGL(
        f2_matrix_transpose_basic,
        grid, block, 0, hip_stream,
        d_input, d_output, rows, cols
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// タイル化転置（最適化版）
int f2_hip_matrix_transpose_tiled(
    const uint64_t* d_input,
    uint64_t* d_output,
    int rows, int cols,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(TRANSPOSE_TILE_SIZE, TRANSPOSE_TILE_SIZE);
    dim3 grid((cols + TRANSPOSE_TILE_SIZE - 1) / TRANSPOSE_TILE_SIZE,
              (rows + TRANSPOSE_TILE_SIZE - 1) / TRANSPOSE_TILE_SIZE);

    size_t shared_size = TRANSPOSE_TILE_SIZE * (TRANSPOSE_TILE_SIZE + 1) * sizeof(uint64_t);

    hipLaunchKernelGGL(
        f2_matrix_transpose_tiled,
        grid, block, shared_size, hip_stream,
        d_input, d_output, rows, cols
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// ビット転置（64x64専用）
int f2_hip_matrix_transpose_bit64(
    const uint64_t* d_input,
    uint64_t* d_output,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    hipLaunchKernelGGL(
        f2_matrix_transpose_bit64,
        1, 64, 64 * sizeof(uint64_t), hip_stream,
        d_input, d_output
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// 階層的転置（大規模行列用）
int f2_hip_matrix_transpose_hierarchical(
    const uint64_t* d_input,
    uint64_t* d_output,
    int row_blocks, int col_blocks,
    int block_size,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(16, 16);
    dim3 grid(col_blocks, row_blocks);

    size_t shared_size = block_size * block_size * sizeof(uint64_t);

    hipLaunchKernelGGL(
        f2_matrix_transpose_hierarchical,
        grid, block, shared_size, hip_stream,
        d_input, d_output, row_blocks, col_blocks, block_size
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// 最適な転置を自動選択
int f2_hip_matrix_transpose_auto(
    const uint64_t* d_input,
    uint64_t* d_output,
    int rows, int cols,
    void* stream)
{
    if (rows == 64 && cols == 64) {
        // 64x64：特殊最適化
        return f2_hip_matrix_transpose_bit64(d_input, d_output, stream);
    } else if ((rows % TRANSPOSE_TILE_SIZE == 0) && (cols % TRANSPOSE_TILE_SIZE == 0)) {
        // タイルサイズの倍数：タイル化転置
        return f2_hip_matrix_transpose_tiled(d_input, d_output, rows, cols, stream);
    } else {
        // その他：基本転置
        return f2_hip_matrix_transpose(d_input, d_output, rows, cols, stream);
    }
}

// ===============================================
// 特殊演算API
// ===============================================

// ランク計算
int f2_hip_matrix_rank(
    uint64_t* d_matrix,
    int* d_pivot_cols,
    int rows, int cols,
    int* h_rank,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    int* d_rank;
    hipMalloc(&d_rank, sizeof(int));

    size_t shared_size = cols * sizeof(int);

    hipLaunchKernelGGL(
        f2_matrix_rank_kernel,
        1, 256, shared_size, hip_stream,
        d_matrix, d_pivot_cols, rows, cols, d_rank
    );

    hipMemcpy(h_rank, d_rank, sizeof(int), hipMemcpyDeviceToHost);
    hipFree(d_rank);

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// 逆行列計算
int f2_hip_matrix_inverse(
    const uint64_t* d_input,
    uint64_t* d_output,
    int n,
    bool* h_is_invertible,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    bool* d_is_invertible;
    hipMalloc(&d_is_invertible, sizeof(bool));

    size_t shared_size = n * n * 2 * sizeof(uint64_t);

    hipLaunchKernelGGL(
        f2_matrix_inverse_kernel,
        1, 256, shared_size, hip_stream,
        d_input, d_output, n, d_is_invertible
    );

    hipMemcpy(h_is_invertible, d_is_invertible, sizeof(bool), hipMemcpyDeviceToHost);
    hipFree(d_is_invertible);

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// ===============================================
// プロファイリングAPI
// ===============================================

// 帯域幅測定
double f2_hip_measure_bandwidth(size_t size, int iterations) {
    uint64_t* d_src;
    uint64_t* d_dst;

    hipMalloc(&d_src, size);
    hipMalloc(&d_dst, size);

    TimingEvent timing;

    dim3 block(256);
    dim3 grid((size / sizeof(uint64_t) + block.x - 1) / block.x);

    // ウォームアップ
    hipLaunchKernelGGL(
        f2_bandwidth_test_kernel,
        grid, block, 0, 0,
        d_src, d_dst, size / sizeof(uint64_t), 1
    );
    hipDeviceSynchronize();

    // 本測定
    timing.record_start();

    hipLaunchKernelGGL(
        f2_bandwidth_test_kernel,
        grid, block, 0, 0,
        d_src, d_dst, size / sizeof(uint64_t), iterations
    );

    timing.record_stop();

    float elapsed = timing.get_elapsed_ms();
    double bandwidth_gbps = (2.0 * size * iterations) / (elapsed * 1e6);

    hipFree(d_src);
    hipFree(d_dst);

    return bandwidth_gbps;
}

// 計算性能測定
double f2_hip_measure_compute(size_t count, int iterations) {
    uint64_t* d_data;
    hipMalloc(&d_data, count * sizeof(uint64_t));

    TimingEvent timing;

    dim3 block(256);
    dim3 grid((count + block.x - 1) / block.x);

    // ウォームアップ
    hipLaunchKernelGGL(
        f2_compute_test_kernel,
        grid, block, 0, 0,
        d_data, count, 1
    );
    hipDeviceSynchronize();

    // 本測定
    timing.record_start();

    hipLaunchKernelGGL(
        f2_compute_test_kernel,
        grid, block, 0, 0,
        d_data, count, iterations
    );

    timing.record_stop();

    float elapsed = timing.get_elapsed_ms();

    // F₂演算を仮想的なFLOPSに換算（1 XOR = 1 op, 1 AND = 1 op）
    double ops_per_iteration = count * 10.0;  // カーネル内の演算数
    double total_ops = ops_per_iteration * iterations;
    double gflops = total_ops / (elapsed * 1e6);

    hipFree(d_data);

    return gflops;
}

// プロファイル情報の取得
void f2_hip_get_profile(
    const char* kernel_name,
    double* execution_time_ms,
    double* bandwidth_gbps,
    double* compute_gflops,
    int* invocation_count)
{
    std::lock_guard<std::mutex> lock(g_profile_mutex);

    std::string name(kernel_name);
    auto it = g_profiles.find(name);

    if (it != g_profiles.end()) {
        if (execution_time_ms) *execution_time_ms = it->second.execution_time_ms;
        if (bandwidth_gbps) *bandwidth_gbps = it->second.bandwidth_gbps;
        if (compute_gflops) *compute_gflops = it->second.compute_gflops;
        if (invocation_count) *invocation_count = it->second.invocation_count;
    } else {
        if (execution_time_ms) *execution_time_ms = 0;
        if (bandwidth_gbps) *bandwidth_gbps = 0;
        if (compute_gflops) *compute_gflops = 0;
        if (invocation_count) *invocation_count = 0;
    }
}

// 閾値の取得と更新
size_t f2_hip_get_threshold(const char* operation) {
    return g_threshold_manager.get_threshold(std::string(operation));
}

void f2_hip_update_threshold(
    const char* operation,
    size_t size,
    double cpu_time_ms,
    double gpu_time_ms)
{
    g_threshold_manager.update_threshold(
        std::string(operation),
        size,
        cpu_time_ms,
        gpu_time_ms
    );
}

double f2_hip_get_speedup(const char* operation) {
    return g_threshold_manager.get_speedup(std::string(operation));
}

// プロファイリングのリセット
void f2_hip_reset_profiles() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_profiles.clear();
}

} // extern "C"