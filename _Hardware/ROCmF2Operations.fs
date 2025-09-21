// ROCmF2Operations.fs
// 第2段階：基本HIPカーネルとの統合 - 完全実装

namespace E8.HardwareAbstraction.GPU

open System
open System.Runtime.InteropServices
open System.Threading
open System.Collections.Concurrent
open E8.HardwareAbstraction

// ===============================================
// P/Invoke宣言
// ===============================================

module NativeAPI =

    [<Literal>]
    let LibraryName = "f2_hip"

    // 初期化・終了
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_initialize()

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_finalize()

    // デバイス管理
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_get_device_count()

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_set_device(int device_id)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_get_current_device()

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_get_device_info(
        int device_id,
        [<Out>] byte[] name_buffer,
        int buffer_size,
        [<Out>] uint64& total_memory,
        [<Out>] uint64& free_memory,
        [<Out>] int& compute_units,
        [<Out>] int& warp_size)

    // メモリ管理
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint f2_hip_malloc(uint64 size)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_free(nativeint ptr)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint f2_hip_malloc_host(uint64 size)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_free_host(nativeint ptr)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_memcpy_h2d(nativeint dst, nativeint src, uint64 size)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_memcpy_d2h(nativeint dst, nativeint src, uint64 size)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_memcpy_d2d(nativeint dst, nativeint src, uint64 size)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_memcpy_h2d_async(nativeint dst, nativeint src, uint64 size, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_memcpy_d2h_async(nativeint dst, nativeint src, uint64 size, nativeint stream)

    // ストリーム管理
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint f2_hip_create_stream()

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern void f2_hip_destroy_stream(nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_stream_synchronize(nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_device_synchronize()

    // カーネル呼び出し
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_xor(nativeint left, nativeint right, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_and(nativeint left, nativeint right, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_not(nativeint input, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_xor_and_fused(nativeint a, nativeint b, nativeint c, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_triple_xor(nativeint a, nativeint b, nativeint c, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_popcount(nativeint input, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_parity(nativeint input, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_xor_reduce(nativeint input, nativeint result, uint64 count, nativeint stream)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_transpose8x8(nativeint input, nativeint output, uint64 count, nativeint stream)

    // エラー処理
    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern string f2_hip_get_error_string(int error_code)

    [<DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)>]
    extern int f2_hip_get_last_error()

// ===============================================
// GPU メモリ管理
// ===============================================

/// GPUメモリバッファ
type GpuBuffer(size: int64) =
    let mutable devicePtr = nativeint 0
    let mutable isDisposed = false

    do
        devicePtr <- NativeAPI.f2_hip_malloc(uint64 size)
        if devicePtr = nativeint 0 then
            failwithf "Failed to allocate GPU memory of size %d" size

    member _.DevicePointer = devicePtr
    member _.Size = size

    /// ホストからデバイスへデータコピー
    member _.CopyFromHost(hostData: BitBlock64[]) =
        let bytes = hostData.Length * 8
        if int64 bytes > size then
            failwith "Host data exceeds buffer size"

        let handle = GCHandle.Alloc(hostData, GCHandleType.Pinned)
        try
            let hostPtr = handle.AddrOfPinnedObject()
            let result = NativeAPI.f2_hip_memcpy_h2d(devicePtr, hostPtr, uint64 bytes)
            if result <> 0 then
                failwithf "Failed to copy to device: %d" result
        finally
            handle.Free()

    /// デバイスからホストへデータコピー
    member _.CopyToHost(hostData: BitBlock64[]) =
        let bytes = hostData.Length * 8
        if int64 bytes > size then
            failwith "Host buffer too small"

        let handle = GCHandle.Alloc(hostData, GCHandleType.Pinned)
        try
            let hostPtr = handle.AddrOfPinnedObject()
            let result = NativeAPI.f2_hip_memcpy_d2h(hostPtr, devicePtr, uint64 bytes)
            if result <> 0 then
                failwithf "Failed to copy from device: %d" result
        finally
            handle.Free()

    /// 非同期コピー（ホストからデバイス）
    member _.CopyFromHostAsync(hostData: BitBlock64[], stream: nativeint) =
        let bytes = hostData.Length * 8
        if int64 bytes > size then
            failwith "Host data exceeds buffer size"

        let handle = GCHandle.Alloc(hostData, GCHandleType.Pinned)
        let hostPtr = handle.AddrOfPinnedObject()
        let result = NativeAPI.f2_hip_memcpy_h2d_async(devicePtr, hostPtr, uint64 bytes, stream)
        if result <> 0 then
            handle.Free()
            failwithf "Failed to copy to device async: %d" result
        handle  // 呼び出し側で管理する必要がある

    /// 非同期コピー（デバイスからホスト）
    member _.CopyToHostAsync(hostData: BitBlock64[], stream: nativeint) =
        let bytes = hostData.Length * 8
        if int64 bytes > size then
            failwith "Host buffer too small"

        let handle = GCHandle.Alloc(hostData, GCHandleType.Pinned)
        let hostPtr = handle.AddrOfPinnedObject()
        let result = NativeAPI.f2_hip_memcpy_d2h_async(hostPtr, devicePtr, uint64 bytes, stream)
        if result <> 0 then
            handle.Free()
            failwithf "Failed to copy from device async: %d" result
        handle

    interface IDisposable with
        member _.Dispose() =
            if not isDisposed then
                if devicePtr <> nativeint 0 then
                    NativeAPI.f2_hip_free(devicePtr)
                    devicePtr <- nativeint 0
                isDisposed <- true

    override _.Finalize() =
        (this :> IDisposable).Dispose()

/// ピン留めホストメモリ
type PinnedHostBuffer(size: int64) =
    let mutable hostPtr = nativeint 0
    let mutable isDisposed = false

    do
        hostPtr <- NativeAPI.f2_hip_malloc_host(uint64 size)
        if hostPtr = nativeint 0 then
            failwithf "Failed to allocate pinned host memory of size %d" size

    member _.HostPointer = hostPtr
    member _.Size = size

    /// マネージ配列からコピー
    member _.CopyFrom(data: BitBlock64[]) =
        let bytes = data.Length * 8
        if int64 bytes > size then
            failwith "Data exceeds buffer size"

        Marshal.Copy(data |> Array.map (fun b -> int64 b.Bits), 0, hostPtr, data.Length)

    /// マネージ配列へコピー
    member _.CopyTo(data: BitBlock64[]) =
        let bytes = data.Length * 8
        if int64 bytes > size then
            failwith "Buffer too small"

        let temp = Array.zeroCreate data.Length
        Marshal.Copy(hostPtr, temp, 0, data.Length)
        for i in 0 .. data.Length - 1 do
            data.[i] <- { Bits = uint64 temp.[i] }

    interface IDisposable with
        member _.Dispose() =
            if not isDisposed then
                if hostPtr <> nativeint 0 then
                    NativeAPI.f2_hip_free_host(hostPtr)
                    hostPtr <- nativeint 0
                isDisposed <- true

    override _.Finalize() =
        (this :> IDisposable).Dispose()

// ===============================================
// GPU ストリーム管理
// ===============================================

/// GPUストリーム
type GpuStream() =
    let mutable streamPtr = nativeint 0
    let mutable isDisposed = false

    do
        streamPtr <- NativeAPI.f2_hip_create_stream()
        if streamPtr = nativeint 0 then
            failwith "Failed to create GPU stream"

    member _.StreamPointer = streamPtr

    /// ストリームの同期
    member _.Synchronize() =
        let result = NativeAPI.f2_hip_stream_synchronize(streamPtr)
        if result <> 0 then
            failwithf "Failed to synchronize stream: %d" result

    interface IDisposable with
        member _.Dispose() =
            if not isDisposed then
                if streamPtr <> nativeint 0 then
                    NativeAPI.f2_hip_destroy_stream(streamPtr)
                    streamPtr <- nativeint 0
                isDisposed <- true

    override _.Finalize() =
        (this :> IDisposable).Dispose()

// ===============================================
// GPU デバイス情報
// ===============================================

type GpuDeviceInfo = {
    DeviceId: int
    Name: string
    TotalMemory: int64
    FreeMemory: int64
    ComputeUnits: int
    WarpSize: int
}

// ===============================================
// ROCm F₂演算実装
// ===============================================

/// AMD GPU用F₂演算実装（第2段階：基本カーネル実装）
type ROCmF2Operations() =
    let mutable isInitialized = false
    let mutable deviceCount = 0
    let mutable currentDevice = 0
    let scalarFallback = ScalarF2Operations() :> IF2Operations

    // ストリームプール（再利用のため）
    let streamPool = ConcurrentBag<GpuStream>()

    // バッファプール（メモリ再利用）
    let bufferPool = ConcurrentDictionary<int64, ConcurrentBag<GpuBuffer>>()

    // 初期化
    let initialize() =
        if not isInitialized then
            let count = NativeAPI.f2_hip_initialize()
            if count > 0 then
                deviceCount <- count
                isInitialized <- true
                true
            else
                false
        else
            true

    // GPUバッファの取得（プールから）
    let getBuffer(size: int64) =
        let pool = bufferPool.GetOrAdd(size, fun _ -> ConcurrentBag<GpuBuffer>())
        let mutable buffer = Unchecked.defaultof<GpuBuffer>
        if pool.TryTake(&buffer) then
            buffer
        else
            new GpuBuffer(size)

    // GPUバッファの返却（プールへ）
    let returnBuffer(buffer: GpuBuffer) =
        let pool = bufferPool.GetOrAdd(buffer.Size, fun _ -> ConcurrentBag<GpuBuffer>())
        pool.Add(buffer)

    // ストリームの取得
    let getStream() =
        let mutable stream = Unchecked.defaultof<GpuStream>
        if streamPool.TryTake(&stream) then
            stream
        else
            new GpuStream()

    // ストリームの返却
    let returnStream(stream: GpuStream) =
        streamPool.Add(stream)

    // 閾値設定（この値以下はCPUで処理）
    let gpuThreshold = 1000

    member _.IsInitialized = isInitialized
    member _.DeviceCount = deviceCount

    /// デバイス情報の取得
    member _.GetDeviceInfo(deviceId: int) =
        if not (initialize()) then
            None
        elif deviceId < 0 || deviceId >= deviceCount then
            None
        else
            let nameBuffer = Array.zeroCreate 256
            let mutable totalMem = 0UL
            let mutable freeMem = 0UL
            let mutable computeUnits = 0
            let mutable warpSize = 0

            NativeAPI.f2_hip_get_device_info(
                deviceId, nameBuffer, nameBuffer.Length,
                &totalMem, &freeMem, &computeUnits, &warpSize)

            let name = System.Text.Encoding.ASCII.GetString(nameBuffer)
                        |> fun s -> s.Substring(0, s.IndexOf('\000'))

            Some {
                DeviceId = deviceId
                Name = name
                TotalMemory = int64 totalMem
                FreeMemory = int64 freeMem
                ComputeUnits = computeUnits
                WarpSize = warpSize
            }

    /// デバイスの設定
    member _.SetDevice(deviceId: int) =
        if not (initialize()) then
            false
        elif deviceId < 0 || deviceId >= deviceCount then
            false
        else
            let result = NativeAPI.f2_hip_set_device(deviceId)
            if result = 0 then
                currentDevice <- deviceId
                true
            else
                false

    /// デバイス全体の同期
    member _.DeviceSynchronize() =
        if initialize() then
            NativeAPI.f2_hip_device_synchronize() = 0
        else
            false

    /// クリーンアップ
    member _.Cleanup() =
        if isInitialized then
            // すべてのプールをクリア
            streamPool |> Seq.iter (fun s -> (s :> IDisposable).Dispose())
            bufferPool.Values |> Seq.iter (fun bag ->
                bag |> Seq.iter (fun b -> (b :> IDisposable).Dispose()))

            NativeAPI.f2_hip_finalize()
            isInitialized <- false

    interface IF2Operations with
        /// XOR演算（F₂の加算）
        member _.Add left right =
            // 単一要素はCPUで処理
            { Bits = left.Bits ^^^ right.Bits }

        /// AND演算（F₂の乗算）
        member _.Multiply left right =
            { Bits = left.Bits &&& right.Bits }

        /// NOT演算
        member _.Not block =
            { Bits = ~~~block.Bits }

        /// バッチXOR演算
        member _.AddBatch left right =
            if not (initialize()) || left.Length < gpuThreshold then
                // GPUが利用できないか、小さいバッチはCPUで処理
                scalarFallback.AddBatch left right
            else
                if left.Length <> right.Length then
                    failwith "Batch arrays must have same length"

                let count = uint64 left.Length
                let bytes = int64(count * 8UL)

                // GPUバッファの取得
                let d_left = getBuffer(bytes)
                let d_right = getBuffer(bytes)
                let d_result = getBuffer(bytes)

                try
                    // ストリームの取得
                    use stream = getStream()

                    // ホストからデバイスへコピー
                    d_left.CopyFromHost(left)
                    d_right.CopyFromHost(right)

                    // カーネル実行
                    let result = NativeAPI.f2_hip_xor(
                        d_left.DevicePointer,
                        d_right.DevicePointer,
                        d_result.DevicePointer,
                        count,
                        stream.StreamPointer)

                    if result <> 0 then
                        failwithf "XOR kernel failed: %d" result

                    // 同期
                    stream.Synchronize()

                    // 結果をホストへコピー
                    let output = Array.zeroCreate left.Length
                    d_result.CopyToHost(output)
                    output

                finally
                    // バッファをプールに返却
                    returnBuffer(d_left)
                    returnBuffer(d_right)
                    returnBuffer(d_result)

        /// バッチAND演算
        member _.MultiplyBatch left right =
            if not (initialize()) || left.Length < gpuThreshold then
                scalarFallback.MultiplyBatch left right
            else
                if left.Length <> right.Length then
                    failwith "Batch arrays must have same length"

                let count = uint64 left.Length
                let bytes = int64(count * 8UL)

                let d_left = getBuffer(bytes)
                let d_right = getBuffer(bytes)
                let d_result = getBuffer(bytes)

                try
                    use stream = getStream()

                    d_left.CopyFromHost(left)
                    d_right.CopyFromHost(right)

                    let result = NativeAPI.f2_hip_and(
                        d_left.DevicePointer,
                        d_right.DevicePointer,
                        d_result.DevicePointer,
                        count,
                        stream.StreamPointer)

                    if result <> 0 then
                        failwithf "AND kernel failed: %d" result

                    stream.Synchronize()

                    let output = Array.zeroCreate left.Length
                    d_result.CopyToHost(output)
                    output

                finally
                    returnBuffer(d_left)
                    returnBuffer(d_right)
                    returnBuffer(d_result)

        /// 行列積（まだGPU実装なし、次段階で実装）
        member _.MatrixMultiplyLocal left right rowBlocks colBlocks innerBlocks =
            scalarFallback.MatrixMultiplyLocal left right rowBlocks colBlocks innerBlocks

        /// 行列転置（まだGPU実装なし、次段階で実装）
        member _.TransposeMatrix matrix rowBlocks colBlocks =
            scalarFallback.TransposeMatrix matrix rowBlocks colBlocks

        /// 8x8転置
        member _.Transpose8x8 x =
            scalarFallback.Transpose8x8 x

        /// ランク計算（CPUで実行）
        member _.ComputeRank matrix rowBlocks colBlocks =
            scalarFallback.ComputeRank matrix rowBlocks colBlocks

        /// メモリ使用量推定
        member _.EstimateMemoryUsage localRadius =
            scalarFallback.EstimateMemoryUsage localRadius

        /// デバイス名取得
        member _.GetDeviceName() =
            if initialize() && deviceCount > 0 then
                match this.GetDeviceInfo(currentDevice) with
                | Some info -> sprintf "AMD GPU: %s" info.Name
                | None -> "AMD GPU (unknown)"
            else
                "AMD GPU (not available)"

    interface IDisposable with
        member this.Dispose() =
            this.Cleanup()

    override this.Finalize() =
        this.Cleanup()
 