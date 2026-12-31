const std = @import("std");

pub const Stream = ?*anyopaque;
pub const CublasHandle = ?*anyopaque;

pub const CudaMemcpyKind = enum(c_int) {
    host_to_host = 0,
    host_to_device = 1,
    device_to_host = 2,
    device_to_device = 3,
};

extern "c" fn cudaMalloc(devPtr: *?*anyopaque, size: usize) c_int;
extern "c" fn cudaFree(devPtr: ?*anyopaque) c_int;
extern "c" fn cudaMemcpyAsync(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int, stream: Stream) c_int;
extern "c" fn cudaMemsetAsync(devPtr: ?*anyopaque, value: c_int, count: usize, stream: Stream) c_int;
extern "c" fn cudaStreamCreate(pStream: *Stream) c_int;
extern "c" fn cudaStreamDestroy(stream: Stream) c_int;
extern "c" fn cudaStreamSynchronize(stream: Stream) c_int;
extern "c" fn cudaGetErrorString(err: c_int) [*:0]const u8;

// Custom RTX 3090 (sm_86) JEPA CUDA Kernels (jepa_kernels.h)
pub extern "c" fn jepa_cublas_create() CublasHandle;
pub extern "c" fn jepa_cublas_destroy(handle: CublasHandle) void;

pub extern "c" fn jepa_gemm_f32(
    handle: CublasHandle,
    stream: Stream,
    trans_a: c_int,
    trans_b: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A: [*]const f32,
    B: [*]const f32,
    beta: f32,
    C: [*]f32,
) c_int;

pub extern "c" fn jepa_rmsnorm_fwd(
    stream: Stream,
    x: [*]const f32,
    weight: [*]const f32,
    out: [*]f32,
    inv_rms: ?[*]f32,
    rows: c_int,
    dim: c_int,
    eps: f32,
) void;

pub extern "c" fn jepa_rmsnorm_bwd(
    stream: Stream,
    dout: [*]const f32,
    x: [*]const f32,
    weight: [*]const f32,
    inv_rms: [*]const f32,
    dx: [*]f32,
    dweight: [*]f32,
    rows: c_int,
    dim: c_int,
) void;

pub extern "c" fn jepa_swiglu_fwd(stream: Stream, gate: [*]const f32, up: [*]const f32, out: [*]f32, n: c_int) void;
pub extern "c" fn jepa_swiglu_bwd(
    stream: Stream,
    dout: [*]const f32,
    gate: [*]const f32,
    up: [*]const f32,
    dgate: [*]f32,
    dup: [*]f32,
    n: c_int,
) void;

pub extern "c" fn jepa_causal_conv1d_silu_fwd(
    stream: Stream,
    x: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    B: c_int,
    L: c_int,
    C: c_int,
) void;

pub extern "c" fn jepa_deltanet_sram_fwd(
    stream: Stream,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    g: [*]const f32,
    beta: [*]const f32,
    valid_mask: ?[*]const u8,
    out: [*]f32,
    final_state: ?[*]f32,
    state_ckpts: ?[*]f32,
    B: c_int,
    H: c_int,
    L: c_int,
) void;

pub extern "c" fn jepa_deltanet_sram_bwd(
    stream: Stream,
    dout: [*]const f32,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    g: [*]const f32,
    beta: [*]const f32,
    valid_mask: ?[*]const u8,
    state_ckpts: [*]const f32,
    dq: [*]f32,
    dk: [*]f32,
    dv: [*]f32,
    dg: [*]f32,
    dbeta: [*]f32,
    B: c_int,
    H: c_int,
    L: c_int,
) void;

pub extern "c" fn jepa_qsa_gqa_fwd(
    stream: Stream,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    valid_mask: ?[*]const u8,
    out: [*]f32,
    lse: ?[*]f32,
    B: c_int,
    H_q: c_int,
    H_kv: c_int,
    L: c_int,
) void;

pub extern "c" fn jepa_qsa_gqa_bwd(
    stream: Stream,
    dout: [*]const f32,
    out: [*]const f32,
    lse: [*]const f32,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    valid_mask: ?[*]const u8,
    dq: [*]f32,
    dk: [*]f32,
    dv: [*]f32,
    B: c_int,
    H_q: c_int,
    H_kv: c_int,
    L: c_int,
) void;

pub extern "c" fn jepa_hnet_route_and_pack(
    stream: Stream,
    h_byte: [*]const f32,
    router_q: [*]const f32,
    router_k: [*]const f32,
    probs: [*]f32,
    bmask: [*]u8,
    packed_h: [*]f32,
    chunk_conf: [*]f32,
    chunk_ends: [*]i32,
    valid_mask: [*]u8,
    chunk_counts: [*]i32,
    B: c_int,
    L: c_int,
    D_byte: c_int,
    K_cap: c_int,
) void;

pub extern "c" fn jepa_causal_block_pool(
    stream: Stream,
    h_online: [*]const f32,
    chunk_ends: [*]const i32,
    valid_mask: [*]const u8,
    h_blocks: [*]f32,
    B: c_int,
    K_cap: c_int,
    D: c_int,
    M: c_int,
    block_len: c_int,
) void;

pub extern "c" fn jepa_infonce_fwd_bwd(
    stream: Stream,
    pred: [*]const f32,
    tgt: [*]const f32,
    dpred: [*]f32,
    dtgt: ?[*]f32,
    out_loss: [*]f32,
    out_acc: [*]f32,
    B: c_int,
    D: c_int,
    temp: f32,
    cosine_weight: f32,
) void;

pub extern "c" fn jepa_embedding_fwd(stream: Stream, byte_ids: [*]const u8, table: [*]const f32, out: [*]f32, N: c_int, D: c_int) void;
pub extern "c" fn jepa_embedding_bwd(stream: Stream, byte_ids: [*]const u8, dout: [*]const f32, dtable: [*]f32, N: c_int, D: c_int) void;

pub extern "c" fn jepa_adamw_step(
    stream: Stream,
    param: [*]f32,
    grad: [*]const f32,
    m: [*]f32,
    v: [*]f32,
    n: c_int,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    step: c_int,
) void;

pub extern "c" fn jepa_muon_step(
    cublas: CublasHandle,
    stream: Stream,
    param: [*]f32,
    grad: [*]const f32,
    mom_buf: [*]f32,
    scratch: [*]f32,
    rows: c_int,
    cols: c_int,
    lr: f32,
    momentum: f32,
    wd: f32,
) void;

pub fn check(err: c_int) void {
    if (err != 0) {
        std.debug.panic("CUDA error {d}: {s}", .{ err, cudaGetErrorString(err) });
    }
}

pub fn createStream() Stream {
    var s: Stream = null;
    check(cudaStreamCreate(&s));
    return s;
}

pub fn destroyStream(s: Stream) void {
    check(cudaStreamDestroy(s));
}

pub fn sync(s: Stream) void {
    check(cudaStreamSynchronize(s));
}

pub fn memcpyH2D(dst: anytype, src: anytype, bytes: usize, s: Stream) void {
    check(cudaMemcpyAsync(@ptrCast(dst), @ptrCast(src), bytes, @intFromEnum(CudaMemcpyKind.host_to_device), s));
}

pub fn memcpyD2H(dst: anytype, src: anytype, bytes: usize, s: Stream) void {
    check(cudaMemcpyAsync(@ptrCast(dst), @ptrCast(src), bytes, @intFromEnum(CudaMemcpyKind.device_to_host), s));
}

pub fn memsetZero(dst: anytype, bytes: usize, s: Stream) void {
    check(cudaMemsetAsync(@ptrCast(dst), 0, bytes, s));
}

/// Contiguous bump-allocated GPU arena (eliminates all per-step cudaMalloc overhead on RTX 3090).
pub const DeviceArena = struct {
    base: [*]u8,
    capacity: usize,
    offset: usize,

    pub fn init(bytes: usize) DeviceArena {
        var ptr: ?*anyopaque = null;
        check(cudaMalloc(&ptr, bytes));
        return .{
            .base = @ptrCast(ptr.?),
            .capacity = bytes,
            .offset = 0,
        };
    }

    pub fn deinit(self: *DeviceArena) void {
        check(cudaFree(@ptrCast(self.base)));
    }

    pub fn alloc(self: *DeviceArena, comptime T: type, count: usize) [*]T {
        const alignment: usize = 256; // 256-byte alignment for coalesced Tensor Core loads
        const aligned = (self.offset + alignment - 1) & ~(alignment - 1);
        const bytes = count * @sizeOf(T);
        if (aligned + bytes > self.capacity) {
            std.debug.panic("DeviceArena OOM: requested {d} bytes, remaining {d}", .{ bytes, self.capacity - aligned });
        }
        const ptr: [*]T = @ptrCast(@alignCast(self.base + aligned));
        self.offset = aligned + bytes;
        return ptr;
    }

    pub fn reset(self: *DeviceArena) void {
        self.offset = 0;
    }
};
