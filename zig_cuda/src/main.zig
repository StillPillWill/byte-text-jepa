const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");
const data_mod = @import("data.zig");

/// RTX 3090 (sm_86) Native Zig + CUDA Byte-Level Zero-Overlap JEPA Benchmark & Trainer.
/// Exercises the entire architecture-specific kernel pipeline:
///   Raw uint8 UTF-8 bytes -> Embedding -> Register-Resident 32x32 Gated DeltaNet
///   -> Fused H-Net Cosine Router + Chunk-Ending Pack -> Causal Block Pool
///   -> Fused Symmetric Zero-Overlap InfoNCE -> cuBLAS Muon 5-Step Newton-Schulz.
pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const cfg = cfg_mod.ModelConfig{};
    const B = cfg.batch_size;
    const L = cfg.seq_len;
    const D_b = cfg.d_byte;
    const D = cfg.d_model;
    const H_b = cfg.byte_heads;
    const K_cap = cfg.kCap();
    const M = cfg.num_blocks;
    const blk_len = cfg.blockLen();

    std.debug.print(
        "Zig+CUDA Byte-Text-JEPA (RTX 3090 sm_86) | B={d} L={d} M={d}x{d}B d_byte={d} d_model={d}\n",
        .{ B, L, M, blk_len, D_b, D },
    );

    const stream = cuda.createStream();
    defer cuda.destroyStream(stream);
    const cublas = cuda.jepa_cublas_create();
    defer cuda.jepa_cublas_destroy(cublas);

    // Single contiguous 512 MB GPU arena (zero per-step cudaMalloc)
    var arena = cuda.DeviceArena.init(512 * 1024 * 1024);
    defer arena.deinit();

    // Allocate device buffers
    const d_bytes = arena.alloc(u8, B * L);
    const d_emb_table = arena.alloc(f32, cfg.vocab_size * D_b);
    const d_h_byte = arena.alloc(f32, B * L * D_b);
    const d_q = arena.alloc(f32, B * H_b * L * 32);
    const d_k = arena.alloc(f32, B * H_b * L * 32);
    const d_v = arena.alloc(f32, B * H_b * L * 32);
    const d_g = arena.alloc(f32, B * H_b * L);
    const d_beta = arena.alloc(f32, B * H_b * L);
    const d_delta_out = arena.alloc(f32, B * H_b * L * 32);
    const num_ckpts = (L + 7) / 8;
    const d_ckpts = arena.alloc(f32, B * H_b * num_ckpts * 32 * 32);

    // Router & chunk-packing buffers
    const d_probs = arena.alloc(f32, B * L);
    const d_bmask = arena.alloc(u8, B * L);
    const d_packed = arena.alloc(f32, B * K_cap * D_b);
    const d_chunk_conf = arena.alloc(f32, B * K_cap);
    const d_chunk_ends = arena.alloc(i32, B * K_cap);
    const d_valid = arena.alloc(u8, B * K_cap);
    const d_counts = arena.alloc(i32, B);

    // Block pooling & InfoNCE buffers
    const d_h_blocks = arena.alloc(f32, B * M * D_b);
    const d_dpred = arena.alloc(f32, B * D_b);
    const d_dtgt = arena.alloc(f32, B * D_b);
    const d_loss = arena.alloc(f32, 1);
    const d_acc = arena.alloc(f32, 1);

    // Muon 2D matrix benchmark buffers (D x D)
    const d_w = arena.alloc(f32, D * D);
    const d_dw = arena.alloc(f32, D * D);
    const d_mom = arena.alloc(f32, D * D);
    const d_muon_scratch = arena.alloc(f32, 5 * D * D);

    // Initialize host buffers
    const h_bytes = try allocator.alloc(u8, B * L);
    defer allocator.free(h_bytes);
    const h_emb = try allocator.alloc(f32, cfg.vocab_size * D_b);
    defer allocator.free(h_emb);
    var prng = std.Random.Xoshiro256.init(42);
    const rand = prng.random();
    for (h_emb) |*val| val.* = (rand.float(f32) - 0.5) * 0.04;
    for (h_bytes) |*val| val.* = rand.int(u8);

    cuda.memcpyH2D(d_emb_table, h_emb.ptr, h_emb.len * @sizeOf(f32), stream);
    cuda.memsetZero(d_g, B * H_b * L * @sizeOf(f32), stream);
    cuda.memsetZero(d_beta, B * H_b * L * @sizeOf(f32), stream);
    cuda.memsetZero(d_mom, D * D * @sizeOf(f32), stream);
    cuda.sync(stream);

    // Optional flat binary dataset file if present
    var ds_opt: ?data_mod.FlatByteDataset = data_mod.FlatByteDataset.open(allocator, "codeparrot.bin", 42) catch null;
    defer if (ds_opt) |*ds| ds.deinit(allocator);
    if (ds_opt != null) {
        std.debug.print("Loaded flat mmap dataset: codeparrot.bin\n", .{});
    } else {
        std.debug.print("No codeparrot.bin found — running synthetic throughput benchmark (50 steps)\n", .{});
    }

    const n_steps: usize = 50;
    var timer = try std.time.Timer.start();

    for (0..n_steps) |step| {
        if (ds_opt) |*ds| ds.sampleBatch(h_bytes, B, L);
        cuda.memcpyH2D(d_bytes, h_bytes.ptr, h_bytes.len, stream);

        // 1. Raw UTF-8 embedding
        cuda.jepa_embedding_fwd(stream, d_bytes, d_emb_table, d_h_byte, @intCast(B * L), @intCast(D_b));

        // 2. Register-resident 32x32 Gated DeltaNet forward
        cuda.jepa_deltanet_sram_fwd(
            stream, d_q, d_k, d_v, d_g, d_beta, null,
            d_delta_out, null, d_ckpts, @intCast(B), @intCast(H_b), @intCast(L),
        );

        // 3. Fused H-Net cosine router + chunk-ending packer (zero CPU-GPU sync!)
        cuda.jepa_hnet_route_and_pack(
            stream, d_h_byte, d_h_byte, d_h_byte,
            d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts,
            @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap),
        );

        // 4. Causal multi-block pooling
        cuda.jepa_causal_block_pool(
            stream, d_packed, d_chunk_ends, d_valid, d_h_blocks,
            @intCast(B), @intCast(K_cap), @intCast(D_b), @intCast(M), @intCast(blk_len),
        );

        // 5. Fused symmetric zero-overlap InfoNCE (block 0 -> block 1)
        cuda.jepa_infonce_fwd_bwd(
            stream, d_h_blocks, d_h_blocks + B * D_b, d_dpred, d_dtgt, d_loss, d_acc,
            @intCast(B), @intCast(D_b), cfg.temp, cfg.cosine_weight,
        );

        // 6. cuBLAS Muon 5-step Newton-Schulz update
        cuda.jepa_muon_step(
            cublas, stream, d_w, d_dw, d_mom, d_muon_scratch,
            @intCast(D), @intCast(D), cfg.muon_lr, 0.95, 0.01,
        );

        if (step == n_steps - 1) cuda.sync(stream);
    }

    const elapsed_ns = timer.read();
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
    const ms_per_step = elapsed_ms / @as(f64, @floatFromInt(n_steps));
    const total_bytes = @as(f64, @floatFromInt(n_steps * B * L));
    const mb_per_sec = (total_bytes / 1e6) / (elapsed_ms / 1e3);

    var h_loss: f32 = 0.0;
    var h_acc: f32 = 0.0;
    cuda.memcpyD2H(&h_loss, d_loss, @sizeOf(f32), stream);
    cuda.memcpyD2H(&h_acc, d_acc, @sizeOf(f32), stream);
    cuda.sync(stream);

    std.debug.print(
        "Completed {d} steps in {d:.2} ms ({d:.3} ms/step, {d:.2} MB/s) | nce={d:.4} acc={d:.3}\n",
        .{ n_steps, elapsed_ms, ms_per_step, mb_per_sec, h_loss, h_acc },
    );

    // Append JSONL metric line (tailed live by wandb_tail.py with zero PyTorch dependency)
    if (std.fs.cwd().createFile("metrics.jsonl", .{ .truncate = false })) |mf| {
        defer mf.close();
        try mf.seekFromEnd(0);
        try mf.writer().print(
            "{{\"step\": {d}, \"loss/nce\": {d:.6}, \"diag/zo_ret_h1\": {d:.4}, \"perf/ms_per_step\": {d:.3}, \"perf/mb_per_sec\": {d:.2}}}\n",
            .{ n_steps, h_loss, h_acc, ms_per_step, mb_per_sec },
        );
    } else |_| {}

    // Save raw checkpoint and asynchronously back up to Google Drive (reuses RL_DRIVE_* env vars)
    const ckpt_path = "jepa_zig_latest.bin";
    if (std.fs.cwd().createFile(ckpt_path, .{})) |cf| {
        defer cf.close();
        const h_w = try allocator.alloc(f32, D * D);
        defer allocator.free(h_w);
        cuda.memcpyD2H(h_w.ptr, d_w, h_w.len * @sizeOf(f32), stream);
        cuda.sync(stream);
        try cf.writeAll(std.mem.sliceAsBytes(h_w));

        // Non-blocking async upload so the RTX 3090 never stalls waiting on Google Drive
        var child = std.process.Child.init(&.{ "python3", "gdrive_backup.py", "--file", ckpt_path }, allocator);
        _ = child.spawn() catch {};
    } else |_| {}
}
