// ROCmF2AdvancedOps.fs
// 第3段階：複雑カーネルと動的最適化 - 完全実装

namespace E8.HardwareAbstraction.GPU.Advanced

open System
open System.Runtime.InteropServices
open System.Diagnostics
open System.Threading
open System.Collections.Concurrent
open E8.HardwareAbstraction
open E8.HardwareAbstraction.GPU

// ===============================================
// 拡張P/Invoke宣言
// ===============================================

module NativeAdvancedAPI =

    [<Literal>]
    let LibraryName = "f2_hip"

    // 行列積
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_multiply(
        nativeint A, nativeint B, nativeint C,
        int M, int N, int K, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_multiply_tiled(
        nativeint A, nativeint B, nativeint C,
        int M_blocks, int N_blocks, int K_blocks, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_multiply_bitpacked(
        nativeint A, nativeint B, nativeint C,
        int M, int N_blocks, int K_blocks, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_multiply_wavefront(
        nativeint A, nativeint B, nativeint C,
        int M, int N, int K, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_multiply_auto(
        nativeint A, nativeint B, nativeint C,
        int M, int N, int K, nativeint stream)

    // 転置
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_transpose(
        nativeint input, nativeint output,
        int rows, int cols, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_transpose_tiled(
        nativeint input, nativeint output,
        int rows, int cols, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_transpose_bit64(
        nativeint input, nativeint output, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_transpose_hierarchical(
        nativeint input, nativeint output,
        int row_blocks, int col_blocks, int block_size, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_transpose_auto(
        nativeint input, nativeint output,
        int rows, int cols, nativeint stream)

    // 特殊演算
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_rank(
        nativeint matrix, nativeint pivot_cols,
        int rows, int cols, int& rank, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_matrix_inverse(
        nativeint input, nativeint output,
        int n, bool& is_invertible, nativeint stream)

    // プロファイリング
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern float64 f2_hip_measure_bandwidth(uint64 size, int iterations)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern float64 f2_hip_measure_compute(uint64 count, int iterations)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_get_profile(
        string kernel_name,
        float64& execution_time_ms,
        float64& bandwidth_gbps,
        float64& compute_gflops,
        int& invocation_count)

    // 閾値管理
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern uint64 f2_hip_get_threshold(string operation)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_update_threshold(
        string operation,
        uint64 size,
        float64 cpu_time_ms,
        float64 gpu_time_ms)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern float64 f2_hip_get_speedup(string operation)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_reset_profiles()

// ===============================================
// パフォーマンスプロファイル型
// ===============================================

type KernelProfile = {
    KernelName: string
    ExecutionTimeMs: float
    BandwidthGBps: float
    ComputeGFlops: float
    InvocationCount: int
}

type PerformanceMetrics = {
    PeakBandwidthGBps: float
    PeakComputeGFlops: float
    CurrentUtilization: int  // パーセンテージ（整数）
    Profiles: Map<string, KernelProfile>
}

// ===============================================
// 動的閾値管理
// ===============================================

type ThresholdManager() =
    let thresholds = ConcurrentDictionary<string, int>()
    let speedups = ConcurrentDictionary<string, float>()

    member _.GetThreshold(operation: string) =
        int(NativeAdvancedAPI.f2_hip_get_threshold(operation))

    member _.UpdateThreshold(operation: string, size: int, cpuTime: float, gpuTime: float) =
        NativeAdvancedAPI.f2_hip_update_threshold(
            operation, uint64 size, cpuTime, gpuTime)

        speedups.[operation] <- cpuTime / gpuTime

    member _.GetSpeedup(operation: string) =
        NativeAdvancedAPI.f2_hip_get_speedup(operation)

    member _.GetAllSpeedups() =
        speedups |> Seq.map (fun kvp -> kvp.Key, kvp.Value) |> Map.ofSeq

    member _.Reset() =
        thresholds.Clear()
        speedups.Clear()

// ===============================================
// 高度なROCm F₂演算実装
// ===============================================

/// 第3段階：複雑カーネル実装
type AdvancedROCmF2Operations() =
    inherit ROCmF2Operations()

    let thresholdManager = ThresholdManager()
    let mutable profilingEnabled = false

    // CPU実装（比較用）
    let cpu = ScalarF2Operations() :> IF2Operations

    // プロファイリングのオン/オフ
    member _.EnableProfiling(enable: bool) =
        profilingEnabled <- enable
        if not enable then
            NativeAdvancedAPI.f2_hip_reset_profiles()

    // パフォーマンスメトリクス取得
    member _.GetPerformanceMetrics() =
        let peakBandwidth = NativeAdvancedAPI.f2_hip_measure_bandwidth(1024UL * 1024UL * 1024UL, 10)
        let peakCompute = NativeAdvancedAPI.f2_hip_measure_compute(1024UL * 1024UL, 100)

        let profiles =
            ["matrix_multiply"; "matrix_transpose"; "xor_batch"; "and_batch"]
            |> List.map (fun name ->
                let mutable execTime = 0.0
                let mutable bandwidth = 0.0
                let mutable compute = 0.0
                let mutable invocations = 0

                NativeAdvancedAPI.f2_hip_get_profile(
                    name, &execTime, &bandwidth, &compute, &invocations)

                name, {
                    KernelName = name
                    ExecutionTimeMs = execTime
                    BandwidthGBps = bandwidth
                    ComputeGFlops = compute
                    InvocationCount = invocations
                })
            |> Map.ofList

        {
            PeakBandwidthGBps = peakBandwidth
            PeakComputeGFlops = peakCompute
            CurrentUtilization =
                if peakBandwidth > 0.0 then
                    let avgBandwidth =
                        profiles
                        |> Map.toSeq
                        |> Seq.map (fun (_, p) -> p.BandwidthGBps)
                        |> Seq.filter (fun b -> b > 0.0)
                        |> Seq.average
                    int((avgBandwidth / peakBandwidth) * 100.0)
                else 0
            Profiles = profiles
        }

    // 動的デバイス選択（プロファイリング付き）
    member private this.SelectDeviceWithProfiling(operation: string, size: int) =
        let threshold = thresholdManager.GetThreshold(operation)

        if size < threshold then
            "CPU"
        else
            "GPU"

    // 行列積（完全実装）
    override this.MatrixMultiplyLocal left right rowBlocks colBlocks innerBlocks =
        let operation = "matrix_multiply"
        let totalSize = rowBlocks * colBlocks

        let device = this.SelectDeviceWithProfiling(operation, totalSize)

        if device = "CPU" || not this.IsInitialized then
            // CPU実行
            let sw = Stopwatch.StartNew()
            let result = cpu.MatrixMultiplyLocal left right rowBlocks colBlocks innerBlocks
            sw.Stop()

            if profilingEnabled then
                thresholdManager.UpdateThreshold(
                    operation, totalSize,
                    sw.Elapsed.TotalMilliseconds,
                    sw.Elapsed.TotalMilliseconds)

            result
        else
            // GPU実行
            let M = rowBlocks * 64
            let N = colBlocks * 64
            let K = innerBlocks * 64

            let leftSize = int64(rowBlocks * innerBlocks * 8)
            let rightSize = int64(innerBlocks * colBlocks * 8)
            let resultSize = int64(rowBlocks * colBlocks * 8)

            use d_left = new GpuBuffer(leftSize)
            use d_right = new GpuBuffer(rightSize)
            use d_result = new GpuBuffer(resultSize)
            use stream = new GpuStream()

            // ホストからデバイスへ転送
            let sw = Stopwatch.StartNew()
            d_left.CopyFromHost(left)
            d_right.CopyFromHost(right)

            // カーネル実行（自動選択）
            let kernelResult = NativeAdvancedAPI.f2_hip_matrix_multiply_auto(
                d_left.DevicePointer,
                d_right.DevicePointer,
                d_result.DevicePointer,
                M, N, K,
                stream.StreamPointer)

            if kernelResult <> 0 then
                failwithf "Matrix multiply kernel failed: %d" kernelResult

            // 同期と結果取得
            stream.Synchronize()
            let result = Array.zeroCreate (rowBlocks * colBlocks)
            d_result.CopyToHost(result)
            sw.Stop()

            if profilingEnabled then
                // CPU時間を測定して比較
                let cpuSw = Stopwatch.StartNew()
                let _ = cpu.MatrixMultiplyLocal left right rowBlocks colBlocks innerBlocks
                cpuSw.Stop()

                thresholdManager.UpdateThreshold(
                    operation, totalSize,
                    cpuSw.Elapsed.TotalMilliseconds,
                    sw.Elapsed.TotalMilliseconds)

            result

    // 行列転置（完全実装）
    override this.TransposeMatrix matrix rowBlocks colBlocks =
        let operation = "matrix_transpose"
        let totalSize = rowBlocks * colBlocks

        let device = this.SelectDeviceWithProfiling(operation, totalSize)

        if device = "CPU" || not this.IsInitialized then
            // CPU実行
            let sw = Stopwatch.StartNew()
            let result = cpu.TransposeMatrix matrix rowBlocks colBlocks
            sw.Stop()

            if profilingEnabled then
                thresholdManager.UpdateThreshold(
                    operation, totalSize,
                    sw.Elapsed.TotalMilliseconds,
                    sw.Elapsed.TotalMilliseconds)

            result
        else
            // GPU実行
            let rows = rowBlocks * 64
            let cols = colBlocks * 64
            let size = int64(matrix.Length * 8)

            use d_input = new GpuBuffer(size)
            use d_output = new GpuBuffer(size)
            use stream = new GpuStream()

            let sw = Stopwatch.StartNew()
            d_input.CopyFromHost(matrix)

            // カーネル実行（自動選択）
            let kernelResult = NativeAdvancedAPI.f2_hip_matrix_transpose_auto(
                d_input.DevicePointer,
                d_output.DevicePointer,
                rows, cols,
                stream.StreamPointer)

            if kernelResult <> 0 then
                failwithf "Transpose kernel failed: %d" kernelResult

            stream.Synchronize()
            let result = Array.zeroCreate matrix.Length
            d_output.CopyToHost(result)
            sw.Stop()

            if profilingEnabled then
                // CPU時間を測定
                let cpuSw = Stopwatch.StartNew()
                let _ = cpu.TransposeMatrix matrix rowBlocks colBlocks
                cpuSw.Stop()

                thresholdManager.UpdateThreshold(
                    operation, totalSize,
                    cpuSw.Elapsed.TotalMilliseconds,
                    sw.Elapsed.TotalMilliseconds)

            result

    // ランク計算（GPU実装）
    override this.ComputeRank matrix rowBlocks colBlocks =
        if not this.IsInitialized then
            cpu.ComputeRank matrix rowBlocks colBlocks
        else
            let rows = rowBlocks * 64
            let cols = colBlocks * 64
            let size = int64(matrix.Length * 8)

            use d_matrix = new GpuBuffer(size)
            use d_pivots = new GpuBuffer(int64(cols * 4))
            use stream = new GpuStream()

            d_matrix.CopyFromHost(matrix)

            let mutable rank = 0
            let kernelResult = NativeAdvancedAPI.f2_hip_matrix_rank(
                d_matrix.DevicePointer,
                d_pivots.DevicePointer,
                rows, cols,
                &rank,
                stream.StreamPointer)

            if kernelResult <> 0 then
                // フォールバックとしてCPU実行
                cpu.ComputeRank matrix rowBlocks colBlocks
            else
                stream.Synchronize()
                rank

    // 動的閾値の取得
    member this.GetThresholds() =
        ["matrix_multiply"; "matrix_transpose"; "xor_batch"; "and_batch"]
        |> List.map (fun op -> op, thresholdManager.GetThreshold(op))
        |> Map.ofList

    // スピードアップ情報の取得
    member this.GetSpeedups() =
        thresholdManager.GetAllSpeedups()

// ===============================================
// 局所計算最適化
// ===============================================

/// MPO-iPEPS局所計算用の特殊最適化実装
type LocalComputationOptimizer(maxRadius: int) =
    let gpu = new AdvancedROCmF2Operations()
    let cpu = ScalarF2Operations() :> IF2Operations

    // 局所領域ごとのデバイス選択
    let selectDeviceForLocal(radius: int) =
        let localSize = (2 * radius + 1) * (2 * radius + 1)
        if localSize < 256 then  // 16x16未満はCPU
            "CPU"
        else
            "GPU"

    // 局所行列積
    member _.LocalMatrixMultiply(center: int*int, radius: int,
                                 left: BitBlock64[], right: BitBlock64[]) =
        let device = selectDeviceForLocal(radius)
        let localSize = 2 * radius + 1
        let blockSize = (localSize + 63) / 64

        if device = "CPU" then
            cpu.MatrixMultiplyLocal left right blockSize blockSize blockSize
        else
            gpu.MatrixMultiplyLocal left right blockSize blockSize blockSize

    // 複数局所計算の並列実行
    member _.ParallelLocalComputations(requests: (int*int*int)[]) =
        // GPUストリームごとにグループ化
        let numStreams = 4
        let groups =
            requests
            |> Array.indexed
            |> Array.groupBy (fun (i, _) -> i % numStreams)

        let results = Array.zeroCreate requests.Length

        groups
        |> Array.Parallel.iter (fun (streamId, group) ->
            use stream = new GpuStream()

            for (idx, (centerX, centerY, radius)) in group do
                // 各局所計算を実行
                let localSize = (2 * radius + 1) * (2 * radius + 1)
                let data = Array.init localSize (fun i ->
                    { Bits = uint64(centerX * 1000 + centerY + i) })

                let result =
                    if localSize < 256 then
                        cpu.AddBatch data data
                    else
                        gpu.AddBatch data data

                results.[idx] <- result.[0].Bits

            stream.Synchronize()
        )

        results

    // パフォーマンス統計
    member _.GetStatistics() =
        let metrics = gpu.GetPerformanceMetrics()
        let thresholds = gpu.GetThresholds()
        let speedups = gpu.GetSpeedups()

        {|
            Metrics = metrics
            Thresholds = thresholds
            Speedups = speedups
            OptimalRadius =
                if speedups.Count > 0 then
                    let avgSpeedup = speedups |> Map.toSeq |> Seq.map snd |> Seq.average
                    if avgSpeedup > 2.0 then 8
                    elif avgSpeedup > 1.5 then 16
                    else 32
                else 16
        |}
