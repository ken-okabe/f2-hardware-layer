// f2_mpo_ipeps_api.cpp
// MPO-iPEPS特化API - 最終完成版

#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>
#include <vector>
#include <queue>
#include <unordered_map>
#include <memory>
#include <chrono>
#include <algorithm>
#include <atomic>

extern "C" {

// ===============================================
// 局所計算リクエスト管理
// ===============================================

struct LocalComputationRequest {
    int center_x;
    int center_y;
    int radius;
    int request_id;
    int priority;  // 整数優先度（F₂ポリシー準拠）

    bool operator<(const LocalComputationRequest& other) const {
        return priority < other.priority;  // 高優先度が先
    }
};

// リクエストキュー管理
class RequestQueueManager {
private:
    std::priority_queue<LocalComputationRequest> pending_requests;
    std::vector<LocalComputationRequest> active_requests;
    std::unordered_map<int, uint64_t> completed_results;
    std::atomic<int> next_request_id{0};
    std::mutex queue_mutex;

    static constexpr int MAX_CONCURRENT = 32;  // 最大同時実行数

public:
    int submit_request(int center_x, int center_y, int radius, int priority) {
        std::lock_guard<std::mutex> lock(queue_mutex);

        int request_id = next_request_id.fetch_add(1);

        LocalComputationRequest req;
        req.center_x = center_x;
        req.center_y = center_y;
        req.radius = radius;
        req.request_id = request_id;
        req.priority = priority;

        pending_requests.push(req);

        return request_id;
    }

    std::vector<LocalComputationRequest> get_next_batch() {
        std::lock_guard<std::mutex> lock(queue_mutex);

        std::vector<LocalComputationRequest> batch;

        while (!pending_requests.empty() &&
               active_requests.size() + batch.size() < MAX_CONCURRENT) {
            batch.push_back(pending_requests.top());
            pending_requests.pop();
        }

        active_requests.insert(active_requests.end(), batch.begin(), batch.end());

        return batch;
    }

    void mark_completed(int request_id, uint64_t result) {
        std::lock_guard<std::mutex> lock(queue_mutex);

        completed_results[request_id] = result;

        active_requests.erase(
            std::remove_if(active_requests.begin(), active_requests.end(),
                          [request_id](const LocalComputationRequest& req) {
                              return req.request_id == request_id;
                          }),
            active_requests.end());
    }

    bool get_result(int request_id, uint64_t* result) {
        std::lock_guard<std::mutex> lock(queue_mutex);

        auto it = completed_results.find(request_id);
        if (it != completed_results.end()) {
            *result = it->second;
            completed_results.erase(it);
            return true;
        }
        return false;
    }

    int get_queue_size() {
        std::lock_guard<std::mutex> lock(queue_mutex);
        return pending_requests.size() + active_requests.size();
    }
};

static RequestQueueManager g_request_queue;

// ===============================================
// 環境テンソル管理
// ===============================================

struct EnvironmentTensor {
    uint64_t* d_corners;
    uint64_t* d_edges;
    int chi;
    int D;
    size_t memory_size;

    EnvironmentTensor(int chi_, int D_) : chi(chi_), D(D_) {
        memory_size = chi * chi * sizeof(uint64_t) +           // corners
                     chi * chi * D * sizeof(uint64_t);         // edges

        hipMalloc(&d_corners, chi * chi * sizeof(uint64_t));
        hipMalloc(&d_edges, chi * chi * D * sizeof(uint64_t));
    }

    ~EnvironmentTensor() {
        hipFree(d_corners);
        hipFree(d_edges);
    }
};

// 環境テンソルプール
class EnvironmentPool {
private:
    std::vector<std::unique_ptr<EnvironmentTensor>> pool;
    std::vector<bool> in_use;
    std::mutex pool_mutex;
    int chi;
    int D;

public:
    EnvironmentPool(int chi_, int D_, int initial_size = 16)
        : chi(chi_), D(D_) {
        for (int i = 0; i < initial_size; i++) {
            pool.push_back(std::make_unique<EnvironmentTensor>(chi, D));
            in_use.push_back(false);
        }
    }

    EnvironmentTensor* acquire() {
        std::lock_guard<std::mutex> lock(pool_mutex);

        for (size_t i = 0; i < pool.size(); i++) {
            if (!in_use[i]) {
                in_use[i] = true;
                return pool[i].get();
            }
        }

        // プールが空の場合、新規作成
        pool.push_back(std::make_unique<EnvironmentTensor>(chi, D));
        in_use.push_back(true);
        return pool.back().get();
    }

    void release(EnvironmentTensor* env) {
        std::lock_guard<std::mutex> lock(pool_mutex);

        for (size_t i = 0; i < pool.size(); i++) {
            if (pool[i].get() == env) {
                in_use[i] = false;
                break;
            }
        }
    }

    size_t get_total_memory() {
        std::lock_guard<std::mutex> lock(pool_mutex);
        return pool.size() * pool[0]->memory_size;
    }
};

static std::unique_ptr<EnvironmentPool> g_env_pool;

// ===============================================
// ACE-CTMRG実装
// ===============================================

// ACE-CTMRGセッション
struct ACESession {
    EnvironmentTensor* environment;
    uint64_t* d_workspace;
    hipStream_t stream;
    int iteration;
    bool converged;

    ACESession(int chi, int D) {
        environment = g_env_pool->acquire();

        size_t workspace_size = chi * chi * D * D * sizeof(uint64_t);
        hipMalloc(&d_workspace, workspace_size);
        hipStreamCreate(&stream);

        iteration = 0;
        converged = false;
    }

    ~ACESession() {
        g_env_pool->release(environment);
        hipFree(d_workspace);
        hipStreamDestroy(stream);
    }
};

// ACE-CTMRG初期化
int f2_mpo_ipeps_init(int chi, int D, int pool_size) {
    g_env_pool = std::make_unique<EnvironmentPool>(chi, D, pool_size);
    return 0;
}

// ACE-CTMRGクリーンアップ
void f2_mpo_ipeps_cleanup() {
    g_env_pool.reset();
}

// ACE-CTMRGセッション作成
void* f2_mpo_ipeps_create_session(int chi, int D) {
    return new ACESession(chi, D);
}

// ACE-CTMRGセッション破棄
void f2_mpo_ipeps_destroy_session(void* session) {
    delete static_cast<ACESession*>(session);
}

// ACE-CTMRG実行ステップ
int f2_mpo_ipeps_ace_step(
    void* session,
    const uint64_t* d_peps,
    int d,
    int* converged)
{
    ACESession* ace = static_cast<ACESession*>(session);

    dim3 block(256);
    dim3 grid((ace->environment->chi * ace->environment->chi *
               ace->environment->D * ace->environment->D + block.x - 1) / block.x);

    // 融合カーネルの実行
    int* d_convergence_flag;
    hipMalloc(&d_convergence_flag, sizeof(int));
    hipMemsetAsync(d_convergence_flag, 0, sizeof(int), ace->stream);

    void* kernel_args[] = {
        &ace->environment->d_corners,
        &ace->environment->d_edges,
        (void*)&d_peps,
        &ace->d_workspace,
        &d_convergence_flag,
        &ace->environment->chi,
        &ace->environment->D,
        &d,
        &ace->iteration
    };

    hipLaunchCooperativeKernel(
        (void*)f2_ace_ctmrg_fused_step,
        grid, block, kernel_args,
        0, ace->stream);

    // 収束状態の取得
    int h_converged = 0;
    hipMemcpyAsync(&h_converged, d_convergence_flag, sizeof(int),
                   hipMemcpyDeviceToHost, ace->stream);

    hipStreamSynchronize(ace->stream);

    *converged = h_converged;
    ace->converged = (h_converged != 0);
    ace->iteration++;

    hipFree(d_convergence_flag);

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// ===============================================
// 局所計算API
// ===============================================

// 局所計算リクエスト提出
int f2_mpo_ipeps_submit_local(
    int center_x, int center_y, int radius, int priority)
{
    return g_request_queue.submit_request(center_x, center_y, radius, priority);
}

// バッチ局所計算実行
int f2_mpo_ipeps_execute_batch(
    const uint64_t* d_peps,
    uint64_t* d_results,
    int chi, int D, int d)
{
    auto batch = g_request_queue.get_next_batch();

    if (batch.empty()) {
        return 0;  // 処理するリクエストなし
    }

    // リクエストをGPUメモリに転送
    size_t requests_size = batch.size() * 3 * sizeof(uint64_t);
    uint64_t* d_requests;
    hipMalloc(&d_requests, requests_size);

    std::vector<uint64_t> h_requests;
    for (const auto& req : batch) {
        h_requests.push_back(req.center_x);
        h_requests.push_back(req.center_y);
        h_requests.push_back(req.radius);
    }

    hipMemcpy(d_requests, h_requests.data(), requests_size, hipMemcpyHostToDevice);

    // ワークスペースの確保
    size_t workspace_size = batch.size() * chi * chi * (1 + D) *
                           MAX_LOCAL_RADIUS * MAX_LOCAL_RADIUS * sizeof(uint64_t);
    uint64_t* d_workspace;
    hipMalloc(&d_workspace, workspace_size);

    // カーネル起動
    dim3 grid(batch.size());
    dim3 block(256);
    size_t shared_size = chi * chi * sizeof(uint64_t);

    hipLaunchKernelGGL(
        f2_parallel_local_computations,
        grid, block, shared_size, 0,
        d_requests, d_results, d_workspace,
        batch.size(), chi, D, d
    );

    // 結果の取得
    std::vector<uint64_t> h_results(batch.size());
    hipMemcpy(h_results.data(), d_results,
              batch.size() * sizeof(uint64_t),
              hipMemcpyDeviceToHost);

    // 完了マーク
    for (size_t i = 0; i < batch.size(); i++) {
        g_request_queue.mark_completed(batch[i].request_id, h_results[i]);
    }

    hipFree(d_requests);
    hipFree(d_workspace);

    return batch.size();
}

// 結果取得
bool f2_mpo_ipeps_get_result(int request_id, uint64_t* result) {
    return g_request_queue.get_result(request_id, result);
}

// キューサイズ取得
int f2_mpo_ipeps_get_queue_size() {
    return g_request_queue.get_queue_size();
}

// ===============================================
// 転送行列とスペクトル計算
// ===============================================

// 転送行列構築
int f2_mpo_ipeps_construct_transfer(
    void* session,
    const uint64_t* d_peps,
    uint64_t* d_transfer,
    int d)
{
    ACESession* ace = static_cast<ACESession*>(session);

    int matrix_dim = ace->environment->chi * ace->environment->chi;

    dim3 block(16, 16);
    dim3 grid((matrix_dim + block.x - 1) / block.x,
              (matrix_dim + block.y - 1) / block.y);

    hipLaunchKernelGGL(
        f2_construct_transfer_matrix,
        grid, block, 0, ace->stream,
        ace->environment->d_corners,
        ace->environment->d_edges,
        d_peps, d_transfer,
        ace->environment->chi,
        ace->environment->D,
        d
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// プロジェクター性検証
bool f2_mpo_ipeps_verify_projector(
    const uint64_t* d_transfer,
    int dim,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    uint64_t* d_t_squared;
    hipMalloc(&d_t_squared, dim * dim * sizeof(uint64_t));

    bool* d_is_projector;
    hipMalloc(&d_is_projector, sizeof(bool));
    bool h_is_projector = true;
    hipMemcpy(d_is_projector, &h_is_projector, sizeof(bool), hipMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((dim + block.x - 1) / block.x,
              (dim + block.y - 1) / block.y);

    hipLaunchKernelGGL(
        f2_verify_projector_property,
        grid, block, 0, hip_stream,
        d_transfer, d_t_squared, d_is_projector, dim
    );

    hipMemcpy(&h_is_projector, d_is_projector, sizeof(bool), hipMemcpyDeviceToHost);

    hipFree(d_t_squared);
    hipFree(d_is_projector);

    return h_is_projector;
}

// スペクトルギャップ計算
void f2_mpo_ipeps_compute_gap(
    const uint64_t* d_transfer,
    int dim,
    int* rank,
    int* nullity,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    int* d_rank;
    int* d_nullity;
    hipMalloc(&d_rank, sizeof(int));
    hipMalloc(&d_nullity, sizeof(int));

    dim3 block(256);
    size_t shared_size = block.x * sizeof(int);

    hipLaunchKernelGGL(
        f2_compute_spectral_gap,
        1, block, shared_size, hip_stream,
        d_transfer, d_rank, d_nullity, dim
    );

    hipMemcpy(rank, d_rank, sizeof(int), hipMemcpyDeviceToHost);
    hipMemcpy(nullity, d_nullity, sizeof(int), hipMemcpyDeviceToHost);

    hipFree(d_rank);
    hipFree(d_nullity);
}

// ===============================================
// メモリ最適化
// ===============================================

// ビットパック環境管理
int f2_mpo_ipeps_manage_packed_envs(
    uint64_t* d_packed_envs,
    const int* d_active_regions,
    int num_active,
    int env_size_per_region,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(256);
    dim3 grid((num_active + block.x - 1) / block.x);

    hipLaunchKernelGGL(
        f2_manage_bitpacked_local_env,
        grid, block, 0, hip_stream,
        d_packed_envs, d_active_regions,
        num_active, env_size_per_region
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// スパーステンソルコンパクション
int f2_mpo_ipeps_compact_sparse(
    const uint64_t* d_sparse,
    const int* d_indices,
    uint64_t* d_dense,
    int num_nonzero,
    int total_size,
    void* stream)
{
    hipStream_t hip_stream = stream ? static_cast<hipStream_t>(stream) : 0;

    dim3 block(256);
    dim3 grid((num_nonzero + block.x - 1) / block.x);

    hipLaunchKernelGGL(
        f2_compact_sparse_tensors,
        grid, block, 0, hip_stream,
        d_sparse, d_indices, d_dense,
        num_nonzero, total_size
    );

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}