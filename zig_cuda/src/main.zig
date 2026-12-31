const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");
const data_mod = @import("data.zig");
const ckpt_mod = @import("checkpoint.zig");
const live_mod = @import("live_config.zig");
const tape = @import("model_tape.zig");

const CliArgs = struct {
    preset: []const u8 = "190m",
    stage: cfg_mod.TrainStage = .all,
    train_bin: []const u8 = "train_stream.bin",
    val_bin: []const u8 = "val_stream.bin",
    ckpt_dir: []const u8 = "checkpoints_zig",
    live_cfg: []const u8 = "live_config.kv",
    resume_path: ?[]const u8 = null,
    auto_resume: bool = true,
    pull_gdrive: bool = true,
    metrics_jsonl: []const u8 = "metrics.jsonl",
    steps_override: ?usize = null,
    rvq_steps_override: ?usize = null,
    ncm_steps_override: ?usize = null,
    bs_override: ?usize = null,
    grad_accum_override: ?usize = null,
    ckpt_every_override: ?usize = null,
    bf16: bool = true,
    enable_gdrive: bool = true,
    wait_stream_sec: usize = 120,
};

fn parseArgs(allocator: std.mem.Allocator) !CliArgs {
    var out = CliArgs{};
    var it = try std.process.argsWithAllocator(allocator);
    defer it.deinit();
    _ = it.next();

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--preset")) {
            if (it.next()) |v| out.preset = v;
        } else if (std.mem.eql(u8, arg, "--stage")) {
            if (it.next()) |v| {
                if (std.mem.eql(u8, v, "jepa")) out.stage = .jepa
                else if (std.mem.eql(u8, v, "ncm_rvq")) out.stage = .ncm_rvq
                else if (std.mem.eql(u8, v, "ncm_gen")) out.stage = .ncm_gen
                else if (std.mem.eql(u8, v, "bench")) out.stage = .bench
                else out.stage = .all;
            }
        } else if (std.mem.eql(u8, arg, "--train-bin")) {
            if (it.next()) |v| out.train_bin = v;
        } else if (std.mem.eql(u8, arg, "--val-bin")) {
            if (it.next()) |v| out.val_bin = v;
        } else if (std.mem.eql(u8, arg, "--ckpt-dir")) {
            if (it.next()) |v| out.ckpt_dir = v;
        } else if (std.mem.eql(u8, arg, "--live-cfg")) {
            if (it.next()) |v| out.live_cfg = v;
        } else if (std.mem.eql(u8, arg, "--resume")) {
            out.resume_path = it.next();
        } else if (std.mem.eql(u8, arg, "--no-auto-resume")) {
            out.auto_resume = false;
        } else if (std.mem.eql(u8, arg, "--no-pull-gdrive")) {
            out.pull_gdrive = false;
        } else if (std.mem.eql(u8, arg, "--metrics")) {
            if (it.next()) |v| out.metrics_jsonl = v;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            if (it.next()) |v| out.steps_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--rvq-steps")) {
            if (it.next()) |v| out.rvq_steps_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--ncm-steps")) {
            if (it.next()) |v| out.ncm_steps_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--bs")) {
            if (it.next()) |v| out.bs_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            if (it.next()) |v| out.grad_accum_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--ckpt-every")) {
            if (it.next()) |v| out.ckpt_every_override = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--fp32")) {
            out.bf16 = false;
        } else if (std.mem.eql(u8, arg, "--no-gdrive")) {
            out.enable_gdrive = false;
            out.pull_gdrive = false;
        } else if (std.mem.eql(u8, arg, "--wait-stream")) {
            if (it.next()) |v| out.wait_stream_sec = try std.fmt.parseInt(usize, v, 10);
        }
    }
    return out;
}

fn appendMetricLine(path: []const u8, line: []const u8) void {
    if (std.fs.cwd().createFile(path, .{ .truncate = false })) |mf| {
        defer mf.close();
        mf.seekFromEnd(0) catch return;
        mf.writeAll(line) catch return;
    } else |_| {}
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    ckpt_mod.installPreemptionHandler();

    const cli = try parseArgs(allocator);
    var cfg = if (std.mem.eql(u8, cli.preset, "small"))
        cfg_mod.ModelConfig.smallSmoke()
    else if (std.mem.eql(u8, cli.preset, "140m"))
        cfg_mod.ModelConfig.rtx3090Medium140M()
    else
        cfg_mod.ModelConfig.rtx3090Full190M();

    cfg.use_bf16 = cli.bf16;
    if (cli.steps_override) |s| cfg.steps = s;
    if (cli.rvq_steps_override) |s| cfg.rvq_steps = s;
    if (cli.ncm_steps_override) |s| cfg.ncm_steps = s;
    if (cli.bs_override) |b| cfg.batch_size = b;
    if (cli.grad_accum_override) |g| cfg.grad_accum = g;
    if (cli.ckpt_every_override) |c| cfg.ckpt_interval = c;

    var lr_mult: f32 = 1.0;
    var watcher = live_mod.LiveConfigWatcher.init(cli.live_cfg, cfg, cli.train_bin, cli.val_bin);

    const compute_stream = cuda.createStream();
    defer cuda.destroyStream(compute_stream);
    const copy_stream = cuda.createStream();
    defer cuda.destroyStream(copy_stream);
    const cublas = cuda.jepa_cublas_create();
    defer cuda.jepa_cublas_destroy(cublas);

    // Instantiate FULL multi-layer 122M Byte-Text-JEPA model (all 16 layers + activation checkpointing!)
    var model = try tape.JepaFullModel.init(allocator, cfg, compute_stream);
    defer model.deinit(allocator);

    const actual_jepa_m = @as(f64, @floatFromInt(model.weightFloats())) / 1e6;
    const ncm_est_m = @as(f64, @floatFromInt(cfg.paramCountNcm())) / 1e6;

    std.debug.print(
        \\================================================================================
        \\  Zig+CUDA FULL Byte-Text-JEPA + NCM Engine (RTX 3090 sm_86, Zero PyTorch)
        \\  Preset: {s} | Stage: {s} | Precision: {s}
        \\  JEPA Core (LIVE): {d:.2}M params ({d}L d={d} H={d} GQA={d} ff={d}) | seq={d}B ({d}x{d}B)
        \\  NCM Scaled Est. : {d:.1}M params (RVQ d={d} V={d} 4-scale + Gen {d}L d={d})
        \\  Batch: bs={d} x grad_accum={d} (eff={d}) | ckpt_every={d} | LiveCfg={s}
        \\================================================================================
        \\
    , .{
        cli.preset, @tagName(cli.stage),
        if (cfg.use_bf16) "BF16 Tensor Cores (142 TFLOPS) + FP32 Recurrence/Master" else "FP32/TF32",
        actual_jepa_m, cfg.num_layers, cfg.d_model, cfg.num_heads, cfg.qsa_kv_heads, cfg.ffn_hidden,
        cfg.seq_len, cfg.num_blocks, cfg.blockLen(),
        ncm_est_m, cfg.d_vae, cfg.rvq_codebook_size, cfg.ncm_layers, cfg.d_ncm,
        cfg.batch_size, cfg.grad_accum, cfg.batch_size * cfg.grad_accum, cfg.ckpt_interval, cli.live_cfg,
    });

    // Instant-start live-growing streaming dataset (WikiText-103 default)
    var train_ds = if (cli.stage == .bench)
        data_mod.FlatByteDataset.open(allocator, cli.train_bin, 42) catch null
    else
        data_mod.FlatByteDataset.waitAndOpen(allocator, cli.train_bin, 42, 4 * 1024 * 1024, cli.wait_stream_sec) catch null;
    defer if (train_ds) |*ds| ds.deinit(allocator);

    var val_ds = data_mod.FlatByteDataset.open(allocator, cli.val_bin, 9999) catch null;
    defer if (val_ds) |*ds| ds.deinit(allocator);

    if (train_ds) |ds| {
        std.debug.print("[data] Live stream ready: {s} ({d:.1} MB initial, auto-expands!)\n", .{ cli.train_bin, ds.sizeMB() });
    } else {
        std.debug.print("[data] {s} not found — using synthetic UTF-8 stream\n", .{cli.train_bin});
    }
    if (val_ds) |ds| {
        std.debug.print("[data] Held-out val ready: {s} ({d:.2} MB)\n", .{ cli.val_bin, ds.sizeMB() });
    }

    // IO, routing, zero-overlap target, InfoNCE, VICReg & Muon scratch arena (~1.5 GB)
    var io_arena = cuda.DeviceArena.init(2 * 1024 * 1024 * 1024);
    defer io_arena.deinit();

    const B = cfg.batch_size;
    const L = cfg.seq_len;
    const D_b = cfg.d_byte;
    const D = cfg.d_model;
    const d_ff = cfg.ffn_hidden;
    const K_cap = cfg.kCap();
    const M = cfg.num_blocks;
    const blk_len = cfg.blockLen();
    const B_tgt = B * (M - 1);
    const K_tgt = blk_len / 2;

    var h_bytes = [2]cuda.PinnedBytes{ cuda.PinnedBytes.init(B * L), cuda.PinnedBytes.init(B * L) };
    defer h_bytes[0].deinit();
    defer h_bytes[1].deinit();
    var h_val_bytes = cuda.PinnedBytes.init(B * L);
    defer h_val_bytes.deinit();

    const d_bytes = [2][*]u8{ io_arena.alloc(u8, B * L), io_arena.alloc(u8, B * L) };
    const d_tgt_bytes = io_arena.alloc(u8, B_tgt * blk_len);

    // Online front-end buffers
    const d_h_byte = io_arena.alloc(f32, B * L * D_b);
    const d_dh_byte = io_arena.alloc(f32, B * L * D_b);
    const d_rq = io_arena.alloc(f32, B * L * D_b);
    const d_rk = io_arena.alloc(f32, B * L * D_b);
    const d_probs = io_arena.alloc(f32, B * L);
    const d_dprobs = io_arena.alloc(f32, B * L);
    const d_bmask = io_arena.alloc(u8, B * L);
    const d_packed = io_arena.alloc(f32, B * K_cap * D_b);
    const d_dpacked = io_arena.alloc(f32, @max(B * K_cap, B_tgt * K_tgt) * D_b);
    const d_chunk_conf = io_arena.alloc(f32, B * K_cap);
    const d_chunk_ends = io_arena.alloc(i32, B * K_cap);
    const d_valid = io_arena.alloc(u8, B * K_cap);
    const d_counts = io_arena.alloc(i32, B);

    // Target front-end buffers (ZERO BYTE OVERLAP!)
    const d_t_h_byte = io_arena.alloc(f32, B_tgt * blk_len * D_b);
    const d_t_rq = io_arena.alloc(f32, B_tgt * blk_len * D_b);
    const d_t_rk = io_arena.alloc(f32, B_tgt * blk_len * D_b);
    const d_t_probs = io_arena.alloc(f32, B_tgt * blk_len);
    const d_t_bmask = io_arena.alloc(u8, B_tgt * blk_len);
    const d_t_packed = io_arena.alloc(f32, B_tgt * K_tgt * D_b);
    const d_t_conf = io_arena.alloc(f32, B_tgt * K_tgt);
    const d_t_ends = io_arena.alloc(i32, B_tgt * K_tgt);
    const d_t_valid = io_arena.alloc(u8, B_tgt * K_tgt);
    const d_t_counts = io_arena.alloc(i32, B_tgt);

    // Backbone outputs & pooled blocks
    const d_h_online = io_arena.alloc(f32, B * K_cap * D);
    const d_inv_rms_on = io_arena.alloc(f32, B * K_cap);
    const d_dh_online = io_arena.alloc(f32, B * K_cap * D);
    const d_h_tgt_out = io_arena.alloc(f32, B_tgt * K_tgt * D);
    const d_inv_rms_tg = io_arena.alloc(f32, B_tgt * K_tgt);
    const d_dh_tgt_out = io_arena.alloc(f32, B_tgt * K_tgt * D);

    const d_h_blocks = io_arena.alloc(f32, B * M * D);
    const d_dh_blocks = io_arena.alloc(f32, B * M * D);
    const d_y_future = io_arena.alloc(f32, B_tgt * D); // (B, M-1, D)
    const d_dy_future = io_arena.alloc(f32, B_tgt * D);

    // Horizon SwiGLU predictor buffers (B, D) -> (B, d_ff) -> (B, D)
    const d_ctx_i = io_arena.alloc(f32, B * D);
    const d_tgt_j = io_arena.alloc(f32, B * D);
    const d_hz_gate = io_arena.alloc(f32, B * d_ff);
    const d_hz_up = io_arena.alloc(f32, B * d_ff);
    const d_hz_act = io_arena.alloc(f32, B * d_ff);
    const d_pred_ij = io_arena.alloc(f32, B * D);
    const d_dpred = io_arena.alloc(f32, B * D);
    const d_dtgt = io_arena.alloc(f32, B * D);
    const d_dhz_act = io_arena.alloc(f32, B * d_ff);
    const d_dhz_gate = io_arena.alloc(f32, B * d_ff);
    const d_dhz_up = io_arena.alloc(f32, B * d_ff);
    const d_dctx_i = io_arena.alloc(f32, B * D);
    const d_dctx_tmp = io_arena.alloc(f32, B * D);

    // Scalars & shared scratch (zero cudaMallocAsync!)
    const d_nce_loss = io_arena.alloc(f32, 1);
    const d_nce_acc = io_arena.alloc(f32, 1);
    const d_var_loss = io_arena.alloc(f32, 1);
    const d_cov_loss = io_arena.alloc(f32, 1);
    const d_ratio_loss = io_arena.alloc(f32, 1);
    const d_ratio_scratch = io_arena.alloc(f32, 2);
    const d_grad_norm_sq = io_arena.alloc(f32, 1);
    const d_nonfinite = io_arena.alloc(i32, 1);

    const max_dim = @max(3 * D, d_ff);
    const muon_scratch_len = 6 * max_dim * max_dim + 1024;
    const nce_scratch_len = 2 * B * D + 3 * B * B + 2 * B;
    const vic_scratch_len = B * M * D + D * D + 2 * D;
    const d_scratch = io_arena.alloc(f32, @max(@max(muon_scratch_len, nce_scratch_len), vic_scratch_len));

    // Exact resumability (full 122M weights + optimizer + RNG)
    var start_step: usize = 0;
    const w_ptr: [*]f32 = @ptrCast(@alignCast(model.w_arena.base));
    const o_ptr: [*]f32 = @ptrCast(@alignCast(model.o_arena.base));
    if (cli.stage != .bench) {
        if (cli.resume_path) |rp| {
            const hdr = try ckpt_mod.loadIntoDevice(allocator, rp, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream);
            start_step = @intCast(hdr.step);
            if (train_ds) |*ds| ds.setRngState(hdr.rng_state);
        } else if (cli.auto_resume) {
            const local_latest = try std.fmt.allocPrint(allocator, "{s}/jepa_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(local_latest);
            if (ckpt_mod.loadIntoDevice(allocator, local_latest, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream)) |hdr| {
                start_step = @intCast(hdr.step);
                if (train_ds) |*ds| ds.setRngState(hdr.rng_state);
            } else |_| {
                if (cli.pull_gdrive) {
                    if (ckpt_mod.pullLatestFromGDrive(allocator, cli.ckpt_dir, "jepa")) |dl_path| {
                        defer allocator.free(dl_path);
                        if (ckpt_mod.loadIntoDevice(allocator, dl_path, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream)) |hdr| {
                            start_step = @intCast(hdr.step);
                            if (train_ds) |*ds| ds.setRngState(hdr.rng_state);
                        } else |_| {}
                    }
                }
            }
        }
    }

    const mem = cuda.memInfo();
    std.debug.print("[gpu] Full {d:.2}M model ready | VRAM={d:.2}/{d:.2} GB | start_step={d}\n", .{ actual_jepa_m, mem.used_gb, mem.total_gb, start_step });

    // =========================================================================
    // PHASE 1: Full 16-Layer Zero-Overlap Siamese Byte-Text-JEPA Training Loop
    // =========================================================================
    if (cli.stage == .jepa or cli.stage == .all or cli.stage == .bench) {
        const total_steps = if (cli.stage == .bench) @min(cfg.steps, 20) else cfg.steps;
        std.debug.print("\n=== Phase 1: Full 16L Byte-Text-JEPA ({d} steps, start={d}) ===\n", .{ total_steps, start_step });

        var prng = std.Random.Xoshiro256.init(1337);
        const rand = prng.random();
        if (train_ds) |*ds| {
            ds.sampleBatch(h_bytes[0].slice, B, L);
        } else {
            for (h_bytes[0].slice) |*v| v.* = rand.int(u8);
        }
        cuda.memcpyH2D(d_bytes[0], h_bytes[0].slice.ptr, B * L, copy_stream);
        cuda.sync(copy_stream);

        var timer = try std.time.Timer.start();
        var log_buf: [640]u8 = undefined;
        var last_val_acc: f32 = 0.0;
        var buf_idx: usize = 0;

        for (start_step..total_steps) |step| {
            if (step % 50 == 0) {
                if (train_ds) |*ds| ds.refreshIfGrown(allocator);
            }

            model.zeroGrads(compute_stream);
            var acc_nce: f32 = 0.0;
            var acc_ret_h1: f32 = 0.0;
            var acc_var: f32 = 0.0;
            var acc_cov: f32 = 0.0;
            var acc_rat: f32 = 0.0;

            const micro_scale: f32 = 1.0 / @as(f32, @floatFromInt(cfg.grad_accum));

            for (0..cfg.grad_accum) |_| {
                const cur = buf_idx & 1;
                const nxt = cur ^ 1;
                buf_idx += 1;

                if (train_ds) |*ds| {
                    ds.sampleBatch(h_bytes[nxt].slice, B, L);
                } else {
                    for (h_bytes[nxt].slice) |*v| v.* = rand.int(u8);
                }
                cuda.memcpyH2D(d_bytes[nxt], h_bytes[nxt].slice.ptr, B * L, copy_stream);

                // --- A. INDEPENDENT ZERO-OVERLAP TARGET ENCODING (blocks B_1..B_{M-1} from fresh zero state!) ---
                cuda.jepa_slice_future_blocks_u8(compute_stream, d_bytes[cur], d_tgt_bytes, @intCast(B), @intCast(L), @intCast(M), @intCast(blk_len));
                cuda.jepa_embedding_fwd(compute_stream, d_tgt_bytes, model.emb_table, d_t_h_byte, @intCast(B_tgt * blk_len), @intCast(D_b));
                model.router_q.fwd(cublas, compute_stream, d_t_h_byte, d_t_rq, model.wk.x_bf16, B_tgt * blk_len, cfg.use_bf16);
                model.router_k.fwd(cublas, compute_stream, d_t_h_byte, d_t_rk, model.wk.x_bf16, B_tgt * blk_len, cfg.use_bf16);
                cuda.jepa_hnet_route_and_pack(
                    compute_stream, d_t_h_byte, d_t_rq, d_t_rk,
                    d_t_probs, d_t_bmask, d_t_packed, d_t_conf, d_t_ends, d_t_valid, d_t_counts,
                    @intCast(B_tgt), @intCast(blk_len), @intCast(D_b), @intCast(K_tgt),
                );
                model.chunk_proj.fwd(cublas, compute_stream, d_t_packed, model.layer_inputs[0], model.wk.x_bf16, B_tgt * K_tgt, cfg.use_bf16);
                model.forwardBackbone(cublas, compute_stream, d_t_valid, d_h_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
                // Pool each target block (M=1 block of length blk_len per B_tgt sequence) -> y_future (B, M-1, D)
                cuda.jepa_causal_block_pool(compute_stream, d_h_tgt_out, d_t_ends, d_t_valid, d_y_future, @intCast(B_tgt), @intCast(K_tgt), @intCast(D), 1, @intCast(blk_len));

                // --- B. ONLINE FULL-SEQUENCE CAUSAL ENCODING (B x 1024B) ---
                cuda.jepa_embedding_fwd(compute_stream, d_bytes[cur], model.emb_table, d_h_byte, @intCast(B * L), @intCast(D_b));
                model.router_q.fwd(cublas, compute_stream, d_h_byte, d_rq, model.wk.x_bf16, B * L, cfg.use_bf16);
                model.router_k.fwd(cublas, compute_stream, d_h_byte, d_rk, model.wk.x_bf16, B * L, cfg.use_bf16);
                cuda.jepa_hnet_route_and_pack(
                    compute_stream, d_h_byte, d_rq, d_rk,
                    d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts,
                    @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap),
                );
                cuda.jepa_router_ratio_loss_bwd(
                    compute_stream, d_probs, d_bmask, d_dprobs, d_ratio_loss, d_ratio_scratch,
                    @intCast(B), @intCast(L), cfg.target_compression, cfg.ratio_loss_weight,
                );
                model.chunk_proj.fwd(cublas, compute_stream, d_packed, model.layer_inputs[0], model.wk.x_bf16, B * K_cap, cfg.use_bf16);
                model.forwardBackbone(cublas, compute_stream, d_valid, d_h_online, d_inv_rms_on, B, K_cap);
                cuda.jepa_causal_block_pool(compute_stream, d_h_online, d_chunk_ends, d_valid, d_h_blocks, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));

                // --- C. ZERO-OVERLAP MULTI-BLOCK SYMMETRIC INFONCE + VICREG FLOOR ---
                cuda.memsetZero(d_dh_blocks, B * M * D * @sizeOf(f32), compute_stream);
                cuda.memsetZero(d_dy_future, B_tgt * D * @sizeOf(f32), compute_stream);

                // Adjacent + 2-hop zero-overlap pairs (i -> i+1 and i -> i+2)
                const n_pairs: usize = (M - 1) + (if (M >= 3) M - 2 else 0);
                const pair_scale: f32 = micro_scale / @as(f32, @floatFromInt(n_pairs));

                var h1_sum: f32 = 0.0;
                var nce_sum: f32 = 0.0;
                var h1_cnt: usize = 0;

                for (0..M - 1) |i| {
                    const max_hop: usize = if (i + 2 < M) 2 else 1;
                    for (1..max_hop + 1) |hop| {
                        const j = i + hop;
                        cuda.jepa_gather_block_slice(compute_stream, d_h_blocks, d_ctx_i, @intCast(B), @intCast(M), @intCast(D), @intCast(i));
                        cuda.jepa_gather_block_slice(compute_stream, d_y_future, d_tgt_j, @intCast(B), @intCast(M - 1), @intCast(D), @intCast(j - 1));

                        // Residual SwiGLU horizon head: pred = ctx_i + down(silu(gate(ctx_i)) * up(ctx_i))
                        model.horizon_gate.fwd(cublas, compute_stream, d_ctx_i, d_hz_gate, model.wk.x_bf16, B, cfg.use_bf16);
                        model.horizon_up.fwd(cublas, compute_stream, d_ctx_i, d_hz_up, model.wk.x_bf16, B, cfg.use_bf16);
                        cuda.jepa_swiglu_fwd(compute_stream, d_hz_gate, d_hz_up, d_hz_act, @intCast(B * d_ff));
                        model.horizon_down.fwd(cublas, compute_stream, d_hz_act, d_pred_ij, model.wk.x_bf16, B, cfg.use_bf16);
                        cuda.jepa_add_inplace(compute_stream, d_pred_ij, d_ctx_i, @intCast(B * D));

                        cuda.jepa_infonce_fwd_bwd(
                            cublas, compute_stream, d_pred_ij, d_tgt_j,
                            d_dpred, d_dtgt, d_nce_loss, d_nce_acc, d_scratch,
                            @intCast(B), @intCast(D), cfg.temp, cfg.cosine_weight,
                        );

                        // Backprop through horizon head into d_dh_blocks[:, i] and d_dy_future[:, j-1]
                        model.horizon_down.bwd(cublas, compute_stream, d_hz_act, d_dpred, d_dhz_act, B);
                        cuda.jepa_swiglu_bwd(compute_stream, d_dhz_act, d_hz_gate, d_hz_up, d_dhz_gate, d_dhz_up, @intCast(B * d_ff));
                        model.horizon_gate.bwd(cublas, compute_stream, d_ctx_i, d_dhz_gate, d_dctx_i, B);
                        model.horizon_up.bwd(cublas, compute_stream, d_ctx_i, d_dhz_up, d_dctx_tmp, B);
                        cuda.jepa_add_inplace(compute_stream, d_dctx_i, d_dctx_tmp, @intCast(B * D));
                        cuda.jepa_add_inplace(compute_stream, d_dctx_i, d_dpred, @intCast(B * D));

                        cuda.jepa_scatter_add_block_slice(compute_stream, d_dctx_i, d_dh_blocks, @intCast(B), @intCast(M), @intCast(D), @intCast(i), pair_scale);
                        cuda.jepa_scatter_add_block_slice(compute_stream, d_dtgt, d_dy_future, @intCast(B), @intCast(M - 1), @intCast(D), @intCast(j - 1), pair_scale);

                        if (hop == 1 and i == 0) {
                            var l0: f32 = 0;
                            var a0: f32 = 0;
                            cuda.memcpyD2H(&l0, d_nce_loss, @sizeOf(f32), compute_stream);
                            cuda.memcpyD2H(&a0, d_nce_acc, @sizeOf(f32), compute_stream);
                            cuda.sync(compute_stream);
                            nce_sum += l0;
                            h1_sum += a0;
                            h1_cnt += 1;
                        }
                    }
                }

                // Exact FP32 VICReg Var+Cov anti-collapse floor on d_h_blocks
                cuda.jepa_vicreg_var_cov_fwd_bwd(
                    cublas, compute_stream, d_h_blocks, d_dh_blocks,
                    d_var_loss, d_cov_loss, d_scratch,
                    @intCast(B * M), @intCast(D), cfg.vicreg_var_weight * micro_scale, cfg.vicreg_cov_weight * micro_scale,
                );

                // --- D. FULL 16-LAYER BACKPROP (ONLINE SEQUENCE) ---
                cuda.jepa_causal_block_pool_bwd(compute_stream, d_dh_blocks, d_chunk_ends, d_valid, d_dh_online, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));
                model.backwardBackbone(cublas, compute_stream, d_valid, d_dh_online, d_inv_rms_on, B, K_cap);
                model.chunk_proj.bwd(cublas, compute_stream, d_packed, d_dh_online, d_dpacked, B * K_cap);
                cuda.jepa_hnet_pack_bwd(compute_stream, d_dpacked, d_chunk_ends, d_valid, d_dh_byte, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
                cuda.jepa_embedding_bwd(compute_stream, d_bytes[cur], d_dh_byte, model.demb_table, @intCast(B * L), @intCast(D_b));

                // --- E. FULL 16-LAYER SIAMESE TARGET BACKPROP (ZERO BYTE OVERLAP!) ---
                model.chunk_proj.fwd(cublas, compute_stream, d_t_packed, model.layer_inputs[0], model.wk.x_bf16, B_tgt * K_tgt, cfg.use_bf16);
                model.forwardBackbone(cublas, compute_stream, d_t_valid, d_h_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
                cuda.jepa_causal_block_pool_bwd(compute_stream, d_dy_future, d_t_ends, d_t_valid, d_dh_tgt_out, @intCast(B_tgt), @intCast(K_tgt), @intCast(D), 1, @intCast(blk_len));
                model.backwardBackbone(cublas, compute_stream, d_t_valid, d_dh_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
                model.chunk_proj.bwd(cublas, compute_stream, d_t_packed, d_dh_tgt_out, d_dpacked, B_tgt * K_tgt);

                var vl: f32 = 0;
                var cl: f32 = 0;
                var rl: f32 = 0;
                cuda.memcpyD2H(&vl, d_var_loss, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&cl, d_cov_loss, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&rl, d_ratio_loss, @sizeOf(f32), compute_stream);
                cuda.sync(compute_stream);
                cuda.sync(copy_stream);

                acc_nce += if (h1_cnt > 0) nce_sum / @as(f32, @floatFromInt(h1_cnt)) else 0.0;
                acc_ret_h1 += if (h1_cnt > 0) h1_sum / @as(f32, @floatFromInt(h1_cnt)) else 0.0;
                acc_var += vl;
                acc_cov += cl;
                acc_rat += rl;
            }

            // --- F. GLOBAL GRAD CLIP + NaN GUARD + MUON (BF16 TENSOR CORES) + ADAMW STEP ---
            const step1 = step + 1;
            const lr_muon = cfg.scheduledLr(step, cfg.muon_lr, total_steps) * lr_mult;
            const lr_adamw = cfg.scheduledLr(step, cfg.adamw_lr, total_steps) * lr_mult;
            const mom = cfg_mod.ModelConfig.muonMomentum(step);

            model.clipAndStepAll(cublas, compute_stream, d_grad_norm_sq, d_nonfinite, d_scratch, lr_muon, lr_adamw, mom, step1);

            var force_save = false;
            if (step1 % cfg.log_interval == 0) {
                const hs = watcher.poll(allocator, &cfg, &lr_mult);
                if (hs.save_now) force_save = true;
                if (hs.new_train_bin) |nt| {
                    defer allocator.free(nt);
                    if (train_ds) |*ds| ds.hotSwap(allocator, nt) catch {};
                }
                if (hs.new_val_bin) |nv| {
                    defer allocator.free(nv);
                    if (val_ds) |*ds| ds.hotSwap(allocator, nv) catch {};
                }
            }

            if (step1 == 1 or step1 % cfg.log_interval == 0 or step1 == total_steps) {
                var gn2: f32 = 0;
                var nf: i32 = 0;
                cuda.memcpyD2H(&gn2, d_grad_norm_sq, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&nf, d_nonfinite, @sizeOf(i32), compute_stream);
                cuda.sync(compute_stream);

                const ga_f: f32 = @floatFromInt(cfg.grad_accum);
                const m_nce = acc_nce / ga_f;
                const m_ret = acc_ret_h1 / ga_f;
                const m_var = acc_var / ga_f;
                const m_cov = acc_cov / ga_f;
                const m_rat = acc_rat / ga_f;

                const elapsed_ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
                const done_steps = step1 - start_step;
                const ms_step = elapsed_ms / @as(f64, @floatFromInt(done_steps));
                const mb_s = (@as(f64, @floatFromInt(done_steps * B * cfg.grad_accum * L)) / 1e6) / (elapsed_ms / 1e3);
                const mi = cuda.memInfo();
                const ds_mb = if (train_ds) |ds| ds.sizeMB() else 0.0;

                std.debug.print(
                    "[JEPA {d:.0}M] step {d:5}/{d} | nce={d:.4} retH1={d:.3} var={d:.3} cov={d:.3} rat={d:.4} | gn={d:.2} nf={d} lr={d:.5} | {d:.0}ms/st ({d:.2}MB/s) ds={d:.0}MB VRAM={d:.2}GB\n",
                    .{ actual_jepa_m, step1, total_steps, m_nce, m_ret, m_var, m_cov, m_rat, @sqrt(gn2), nf, lr_muon, ms_step, mb_s, ds_mb, mi.used_gb },
                );

                const line = std.fmt.bufPrint(
                    &log_buf,
                    "{{\"step\":{d},\"stage\":\"jepa\",\"loss/nce\":{d:.6},\"loss/vicreg_var\":{d:.6},\"loss/vicreg_cov\":{d:.6},\"loss/ratio\":{d:.6},\"diag/zo_ret_h1\":{d:.4},\"opt/grad_norm\":{d:.4},\"opt/nonfinite\":{d},\"opt/lr_muon\":{d:.6},\"data/stream_mb\":{d:.1},\"perf/ms_per_step\":{d:.2},\"perf/mb_per_sec\":{d:.3},\"sys/vram_used_gb\":{d:.2}}}\n",
                    .{ step1, m_nce, m_var, m_cov, m_rat, m_ret, @sqrt(gn2), nf, lr_muon, ds_mb, ms_step, mb_s, mi.used_gb },
                ) catch "";
                appendMetricLine(cli.metrics_jsonl, line);
            }

            // Periodic held-out WikiText validation pass (ZERO overlap!)
            if (val_ds != null and (step1 % cfg.eval_interval == 0 or step1 == total_steps)) {
                val_ds.?.sampleDeterministicBatch(h_val_bytes.slice, 0, B, L);
                cuda.memcpyH2D(d_bytes[0], h_val_bytes.slice.ptr, B * L, compute_stream);
                cuda.jepa_slice_future_blocks_u8(compute_stream, d_bytes[0], d_tgt_bytes, @intCast(B), @intCast(L), @intCast(M), @intCast(blk_len));
                cuda.jepa_embedding_fwd(compute_stream, d_tgt_bytes, model.emb_table, d_t_h_byte, @intCast(B_tgt * blk_len), @intCast(D_b));
                model.router_q.fwd(cublas, compute_stream, d_t_h_byte, d_t_rq, model.wk.x_bf16, B_tgt * blk_len, cfg.use_bf16);
                model.router_k.fwd(cublas, compute_stream, d_t_h_byte, d_t_rk, model.wk.x_bf16, B_tgt * blk_len, cfg.use_bf16);
                cuda.jepa_hnet_route_and_pack(compute_stream, d_t_h_byte, d_t_rq, d_t_rk, d_t_probs, d_t_bmask, d_t_packed, d_t_conf, d_t_ends, d_t_valid, d_t_counts, @intCast(B_tgt), @intCast(blk_len), @intCast(D_b), @intCast(K_tgt));
                model.chunk_proj.fwd(cublas, compute_stream, d_t_packed, model.layer_inputs[0], model.wk.x_bf16, B_tgt * K_tgt, cfg.use_bf16);
                model.forwardBackbone(cublas, compute_stream, d_t_valid, d_h_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
                cuda.jepa_causal_block_pool(compute_stream, d_h_tgt_out, d_t_ends, d_t_valid, d_y_future, @intCast(B_tgt), @intCast(K_tgt), @intCast(D), 1, @intCast(blk_len));

                cuda.jepa_embedding_fwd(compute_stream, d_bytes[0], model.emb_table, d_h_byte, @intCast(B * L), @intCast(D_b));
                model.router_q.fwd(cublas, compute_stream, d_h_byte, d_rq, model.wk.x_bf16, B * L, cfg.use_bf16);
                model.router_k.fwd(cublas, compute_stream, d_h_byte, d_rk, model.wk.x_bf16, B * L, cfg.use_bf16);
                cuda.jepa_hnet_route_and_pack(compute_stream, d_h_byte, d_rq, d_rk, d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
                model.chunk_proj.fwd(cublas, compute_stream, d_packed, model.layer_inputs[0], model.wk.x_bf16, B * K_cap, cfg.use_bf16);
                model.forwardBackbone(cublas, compute_stream, d_valid, d_h_online, d_inv_rms_on, B, K_cap);
                cuda.jepa_causal_block_pool(compute_stream, d_h_online, d_chunk_ends, d_valid, d_h_blocks, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));

                cuda.jepa_gather_block_slice(compute_stream, d_h_blocks, d_ctx_i, @intCast(B), @intCast(M), @intCast(D), 0);
                cuda.jepa_gather_block_slice(compute_stream, d_y_future, d_tgt_j, @intCast(B), @intCast(M - 1), @intCast(D), 0);
                model.horizon_gate.fwd(cublas, compute_stream, d_ctx_i, d_hz_gate, model.wk.x_bf16, B, cfg.use_bf16);
                model.horizon_up.fwd(cublas, compute_stream, d_ctx_i, d_hz_up, model.wk.x_bf16, B, cfg.use_bf16);
                cuda.jepa_swiglu_fwd(compute_stream, d_hz_gate, d_hz_up, d_hz_act, @intCast(B * d_ff));
                model.horizon_down.fwd(cublas, compute_stream, d_hz_act, d_pred_ij, model.wk.x_bf16, B, cfg.use_bf16);
                cuda.jepa_add_inplace(compute_stream, d_pred_ij, d_ctx_i, @intCast(B * D));
                cuda.jepa_infonce_fwd_bwd(cublas, compute_stream, d_pred_ij, d_tgt_j, d_dpred, null, d_nce_loss, d_nce_acc, d_scratch, @intCast(B), @intCast(D), cfg.temp, cfg.cosine_weight);

                var val_nce: f32 = 0;
                var val_acc: f32 = 0;
                cuda.memcpyD2H(&val_nce, d_nce_loss, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&val_acc, d_nce_acc, @sizeOf(f32), compute_stream);
                cuda.sync(compute_stream);
                last_val_acc = val_acc;
                std.debug.print("  [VAL held-out] step {d} | val_nce={d:.4} val_zo_ret_h1={d:.3}\n", .{ step1, val_nce, val_acc });
                const vline = std.fmt.bufPrint(&log_buf, "{{\"step\":{d},\"val/nce\":{d:.6},\"val/zo_ret_h1\":{d:.4}}}\n", .{ step1, val_nce, val_acc }) catch "";
                appendMetricLine(cli.metrics_jsonl, vline);
            }

            // Frequent atomic checkpoint + async Google Drive backup (or immediate preemption save!)
            const preempted = ckpt_mod.stop_requested.load(.seq_cst);
            if (cli.stage != .bench and (preempted or force_save or step1 % cfg.ckpt_interval == 0 or step1 == total_steps)) {
                const rng_s = if (train_ds) |ds| ds.getRngState() else .{ 0, 0, 0, 0 };
                if (preempted) std.debug.print("\n[signal] Preemption/Ctrl+C — saving emergency checkpoint + syncing Drive!\n", .{});
                try ckpt_mod.saveAtomicAndBackup(
                    allocator, cli.ckpt_dir, "jepa", 0, step1, D, cfg.num_layers, last_val_acc,
                    rng_s, w_ptr, model.weightFloats(), o_ptr, model.optFloats(),
                    compute_stream, cli.enable_gdrive, preempted,
                );
                if (preempted) return;
            }
        }
    }
}
