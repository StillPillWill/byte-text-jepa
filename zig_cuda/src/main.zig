const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");
const data_mod = @import("data.zig");
const ckpt_mod = @import("checkpoint.zig");
const live_mod = @import("live_config.zig");
const tape = @import("model_tape.zig");
const hnet_dec_mod = @import("hnet_decoder.zig");

const CliArgs = struct {
    preset: []const u8 = "190m",
    stage: cfg_mod.TrainStage = .all,
    train_bin: []const u8 = "fineweb_train.bin",
    val_bin: []const u8 = "fineweb_val.bin",
    ckpt_dir: []const u8 = "checkpoints_zig",
    live_cfg: []const u8 = "live_config.kv",
    resume_path: ?[]const u8 = null,
    auto_resume: bool = true,
    pull_gdrive: bool = true,
    metrics_jsonl: []const u8 = "metrics.jsonl",
    steps_override: ?usize = null,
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
                else if (std.mem.eql(u8, v, "profile")) out.stage = .profile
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

fn printSanitizedBytes(prefix: []const u8, raw: []const u8) void {
    var clean: [256]u8 = undefined;
    var n: usize = 0;
    for (raw) |c| {
        if (n >= clean.len) break;
        if (c == '\n' or c == '\r' or c == '\t') {
            clean[n] = ' ';
        } else if (c >= 32 and c <= 126) {
            clean[n] = c;
        } else {
            clean[n] = '.';
        }
        n += 1;
    }
    std.debug.print("  {s}: \"{s}\"\n", .{ prefix, clean[0..n] });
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
    if (cli.bs_override) |b| cfg.batch_size = b;
    if (cli.grad_accum_override) |g| cfg.grad_accum = g;
    if (cli.ckpt_every_override) |c| cfg.ckpt_interval = c;

    var lr_mult: f32 = 1.0;
    var watcher = live_mod.LiveConfigWatcher.init(cli.live_cfg, cfg, cli.train_bin, cli.val_bin);
    // Apply any existing live_config.kv immediately on boot so restarts keep hot-swapped LR/weights!
    watcher.last_mtime = 0;
    _ = watcher.poll(allocator, &cfg, &lr_mult);

    const compute_stream = cuda.createStream();
    defer cuda.destroyStream(compute_stream);
    const copy_stream = cuda.createStream();
    defer cuda.destroyStream(copy_stream);
    const cublas = cuda.jepa_cublas_create();
    defer cuda.jepa_cublas_destroy(cublas);

    var model = try tape.JepaFullModel.init(allocator, cfg, compute_stream);
    defer model.deinit(allocator);

    var hnet_dec = try hnet_dec_mod.HNetRevDecoder.init(allocator, cfg.batch_size, cfg.seq_len, cfg.kCap(), cfg.d_model, cfg.use_bf16, compute_stream);
    defer hnet_dec.deinit(allocator);

    const actual_jepa_m = @as(f64, @floatFromInt(model.weightFloats())) / 1e6;
    const actual_dec_m = @as(f64, @floatFromInt(hnet_dec.weightFloats())) / 1e6;

    std.debug.print(
        \\================================================================================
        \\  Zig+CUDA v5: EMA Multi-Horizon Byte-JEPA + Reversed H-Net Adaptive Decoder
        \\  JEPA Core: {d:.2}M params (2L byte + 16L 3:1 Hybrid) + EMA Target (tau={d:.3})
        \\  H-Net Rev Decoder: {d:.2}M params (Causal Dechunk + 4L DeltaNet + Conf Gate)
        \\  Seq={d}B ({d}x{d}B | 1n/2n/4n/8n | {d}-pool hard negs) | bs={d}x{d} | gw={d:.2}
        \\================================================================================
        \\
    , .{
        actual_jepa_m, cfg.ema_decay, actual_dec_m,
        cfg.seq_len, cfg.num_blocks, cfg.blockLen(), cfg.batch_size * (cfg.num_blocks - 1),
        cfg.batch_size, cfg.grad_accum, cfg.ncm_grad_weight,
    });

    var train_ds = if (cli.stage == .bench or cli.stage == .profile)
        data_mod.FlatByteDataset.open(allocator, cli.train_bin, 42) catch null
    else
        data_mod.FlatByteDataset.waitAndOpen(allocator, cli.train_bin, 42, 4 * 1024 * 1024, cli.wait_stream_sec) catch null;
    defer if (train_ds) |*ds| ds.deinit(allocator);

    var val_ds = data_mod.FlatByteDataset.open(allocator, cli.val_bin, 9999) catch null;
    defer if (val_ds) |*ds| ds.deinit(allocator);

    if (train_ds) |ds| std.debug.print("[data] Live train stream: {s} ({d:.1} MB)\n", .{ cli.train_bin, ds.sizeMB() });
    if (val_ds) |ds| std.debug.print("[data] Held-out val: {s} ({d:.2} MB)\n", .{ cli.val_bin, ds.sizeMB() });

    var io_arena = cuda.DeviceArena.init(1500 * 1024 * 1024);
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
    const K_tgt = cfg.kTgt();

    var h_bytes = [2]cuda.PinnedBytes{ cuda.PinnedBytes.init(B * L), cuda.PinnedBytes.init(B * L) };
    defer h_bytes[0].deinit();
    defer h_bytes[1].deinit();
    var h_val_bytes = cuda.PinnedBytes.init(B * L);
    defer h_val_bytes.deinit();
    const h_counts = try allocator.alloc(i32, B);
    defer allocator.free(h_counts);

    const d_bytes = [2][*]u8{ io_arena.alloc(u8, B * L), io_arena.alloc(u8, B * L) };
    const d_tgt_bytes = io_arena.alloc(u8, B_tgt * blk_len);

    // Online front-end & router buffers
    const d_dh_byte = io_arena.alloc(f32, B * L * D_b);
    const d_dh_router_tmp = io_arena.alloc(f32, B * L * D_b);
    const d_rq = io_arena.alloc(f32, B * L * D_b);
    const d_rk = io_arena.alloc(f32, B * L * D_b);
    const d_drq = io_arena.alloc(f32, B * L * D_b);
    const d_drk = io_arena.alloc(f32, B * L * D_b);
    const d_probs = io_arena.alloc(f32, B * L);
    const d_dprobs = io_arena.alloc(f32, B * L);
    const d_bmask = io_arena.alloc(u8, B * L);
    const d_packed = io_arena.alloc(f32, B * K_cap * D_b);
    const d_dpacked = io_arena.alloc(f32, B * K_cap * D_b);
    const d_chunk_conf = io_arena.alloc(f32, B * K_cap);
    const d_chunk_ends = io_arena.alloc(i32, B * K_cap);
    const d_valid = io_arena.alloc(u8, B * K_cap);
    const d_counts = io_arena.alloc(i32, B);

    // EMA target front-end buffers (forward-only!)
    const d_t_rq = io_arena.alloc(f32, B_tgt * blk_len * D_b);
    const d_t_rk = io_arena.alloc(f32, B_tgt * blk_len * D_b);
    const d_t_probs = io_arena.alloc(f32, B_tgt * blk_len);
    const d_t_bmask = io_arena.alloc(u8, B_tgt * blk_len);
    const d_t_packed = io_arena.alloc(f32, B_tgt * K_tgt * D_b);
    const d_t_conf = io_arena.alloc(f32, B_tgt * K_tgt);
    const d_t_ends = io_arena.alloc(i32, B_tgt * K_tgt);
    const d_t_valid = io_arena.alloc(u8, B_tgt * K_tgt);
    const d_t_counts = io_arena.alloc(i32, B_tgt);

    const d_h_online = io_arena.alloc(f32, B * K_cap * D);
    const d_h_dec_cond = io_arena.alloc(f32, B * K_cap * D); // h_online + pred_1n(h_online) for decoder!
    const d_inv_rms_on = io_arena.alloc(f32, B * K_cap);
    const d_dh_online = io_arena.alloc(f32, B * K_cap * D);
    const d_h_tgt_out = io_arena.alloc(f32, B_tgt * K_tgt * D);
    const d_inv_rms_tg = io_arena.alloc(f32, B_tgt * K_tgt);

    const d_h_blocks = io_arena.alloc(f32, B * M * D);
    const d_dh_blocks = io_arena.alloc(f32, B * M * D);
    const Q_SLOTS: usize = 1; // 240-pool (high in-doc hard-negative ratio -> drove 52.5% val_indoc_h1!)
    const d_y_pool = io_arena.alloc(f32, Q_SLOTS * B_tgt * D);
    const d_y_future = d_y_pool;
    var q_filled_slots: usize = 1;

    const d_ctx_i = io_arena.alloc(f32, B * D);
    const d_ctx_h = io_arena.alloc(f32, B * D); // ctx_i + horizon_emb[hi]
    const d_hz_gate = io_arena.alloc(f32, B * d_ff);
    const d_hz_up = io_arena.alloc(f32, B * d_ff);
    const d_hz_act = io_arena.alloc(f32, B * d_ff);
    const d_pred_ij = io_arena.alloc(f32, B * D);
    const d_dpred = io_arena.alloc(f32, B * D);
    const d_gen_bytes = io_arena.alloc(u8, 512);
    const d_dhz_act = io_arena.alloc(f32, B * d_ff);
    const d_dhz_gate = io_arena.alloc(f32, B * d_ff);
    const d_dhz_up = io_arena.alloc(f32, B * d_ff);
    const d_dctx_i = io_arena.alloc(f32, B * D);
    const d_dctx_tmp = io_arena.alloc(f32, B * D);

    const d_nce_loss = io_arena.alloc(f32, 1);
    const d_nce_acc = io_arena.alloc(f32, 1);
    const d_indoc_acc = io_arena.alloc(f32, 1);
    const d_var_loss = io_arena.alloc(f32, 1);
    const d_cov_loss = io_arena.alloc(f32, 1);
    const d_ratio_loss = io_arena.alloc(f32, 1);
    const d_ratio_scratch = io_arena.alloc(f32, 2);
    const d_grad_norm_sq = io_arena.alloc(f32, 1);
    const d_nonfinite = io_arena.alloc(i32, 1);

    const max_dim = @max(3 * D, d_ff);
    const muon_scratch_len = 6 * max_dim * max_dim + 1024;
    const pool_scratch_len = (B + Q_SLOTS * B_tgt) * D + 2 * B * (Q_SLOTS * B_tgt) + B + (Q_SLOTS * B_tgt) + 256;
    const vic_scratch_len = B * M * D + D * D + 2 * D;
    const d_scratch = io_arena.alloc(f32, @max(@max(muon_scratch_len, pool_scratch_len), vic_scratch_len));

    // Exact resumability (warm-starts 124.4M JEPA + aligns EMA Target + loads Reversed H-Net Decoder if present!)
    var start_step: usize = 0;
    var dec_start_step: usize = 0;
    const w_ptr: [*]f32 = @ptrCast(@alignCast(model.w_arena.base));
    const o_ptr: [*]f32 = @ptrCast(@alignCast(model.o_arena.base));
    const dw_ptr: [*]f32 = @ptrCast(@alignCast(hnet_dec.w_arena.base));
    const do_ptr: [*]f32 = @ptrCast(@alignCast(hnet_dec.o_arena.base));

    if (cli.stage != .bench and cli.stage != .profile) {
        if (cli.resume_path) |rp| {
            const hdr = try ckpt_mod.loadIntoDevice(allocator, rp, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream);
            start_step = @intCast(hdr.step);
            if (cfg.use_bf16) model.syncAllBf16(compute_stream);
            model.syncEmaFromOnline(compute_stream);
        } else if (cli.auto_resume) {
            const local_latest = try std.fmt.allocPrint(allocator, "{s}/jepa_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(local_latest);
            if (ckpt_mod.loadIntoDevice(allocator, local_latest, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream)) |hdr| {
                start_step = @intCast(hdr.step);
                if (cfg.use_bf16) model.syncAllBf16(compute_stream);
                model.syncEmaFromOnline(compute_stream);
            } else |_| {}

            // Restore learned 4-horizon embeddings sidecar if present (prevents restart re-warmup!)
            const hemb_path = try std.fmt.allocPrint(allocator, "{s}/horizon_emb_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(hemb_path);
            if (std.fs.cwd().openFile(hemb_path, .{})) |hf| {
                defer hf.close();
                const hemb_n = 4 * D;
                const h_buf = try allocator.alloc(f32, 3 * hemb_n);
                defer allocator.free(h_buf);
                if ((hf.readAll(std.mem.sliceAsBytes(h_buf)) catch 0) == 3 * hemb_n * @sizeOf(f32)) {
                    cuda.memcpyH2D(model.horizon_emb, h_buf.ptr, hemb_n * @sizeOf(f32), compute_stream);
                    cuda.memcpyH2D(model.m_horizon_emb, h_buf.ptr + hemb_n, hemb_n * @sizeOf(f32), compute_stream);
                    cuda.memcpyH2D(model.v_horizon_emb, h_buf.ptr + 2 * hemb_n, hemb_n * @sizeOf(f32), compute_stream);
                    cuda.sync(compute_stream);
                    std.debug.print("[ckpt] Restored learned 4-horizon embeddings from {s}\n", .{hemb_path});
                }
            } else |_| {}

            const dec_latest = try std.fmt.allocPrint(allocator, "{s}/hnet_dec_v53_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(dec_latest);
            if (ckpt_mod.loadIntoDevice(allocator, dec_latest, dw_ptr, hnet_dec.weightFloats(), do_ptr, hnet_dec.optFloats(), compute_stream)) |dhdr| {
                dec_start_step = @intCast(dhdr.step);
                if (cfg.use_bf16) hnet_dec.syncAllBf16(compute_stream);
                std.debug.print("[hnet-dec] Resumed {s} from dec_step={d}\n", .{ dec_latest, dec_start_step });
            } else |_| {
                std.debug.print("[hnet-dec] Starting fresh v5.3 9.63M Scaled-Down JEPA-Mirror Decoder (3L DeltaNet + 1L QSA)\n", .{});
            }
        }
    }

    const mem = cuda.memInfo();
    std.debug.print("[gpu] Full {d:.2}M JEPA + {d:.2}M HNet-Dec ready | VRAM={d:.2}/{d:.2} GB | start_step={d}\n", .{
        actual_jepa_m, actual_dec_m, mem.used_gb, mem.total_gb, start_step,
    });

    const total_steps = if (cli.stage == .bench) @min(cfg.steps, 20) else cfg.steps;
    std.debug.print("\n=== Phase 1+2 Concurrent: EMA Multi-Horizon JEPA + Reversed H-Net Adaptive Decoder ({d} steps) ===\n", .{total_steps});

    var prng = std.Random.Xoshiro256.init(1337 + start_step);
    const rand = prng.random();
    if (train_ds) |*ds| ds.sampleBatch(h_bytes[0].slice, B, L) else for (h_bytes[0].slice) |*v| v.* = rand.int(u8);
    cuda.memcpyH2D(d_bytes[0], h_bytes[0].slice.ptr, B * L, copy_stream);
    cuda.sync(copy_stream);

    var timer = try std.time.Timer.start();
    var log_buf: [1024]u8 = undefined;
    var last_val_acc: f32 = 0.0;
    var buf_idx: usize = 0;
    const horizons = [_]usize{ 1, 2, 4, 8 };

    for (start_step..total_steps) |step| {
        if (step % 25 == 0) {
            if (train_ds) |*ds| ds.refreshIfGrown(allocator);
        }

        model.zeroGrads(compute_stream);
        hnet_dec.zeroGrads(compute_stream);
        const micro_scale: f32 = 1.0 / @as(f32, @floatFromInt(cfg.grad_accum));
        var h_loss_sum = [_]f32{ 0, 0, 0, 0 };
        var h_acc_sum = [_]f32{ 0, 0, 0, 0 };
        var h_indoc_sum = [_]f32{ 0, 0, 0, 0 };
        var h_count = [_]usize{ 0, 0, 0, 0 };
        var dec_bpb_sum: f32 = 0.0;
        var sel_bpb_sum: f32 = 0.0;
        var commit_sum: f32 = 0.0;
        var dec_cnt: usize = 0;

        // Warm up fresh Reversed H-Net Byte Decoder for 100 steps before ramping joint-grad flow into JEPA!
        const dec_age = dec_start_step + (step - start_step);
        const eff_dec_gw: f32 = if (dec_age < 100)
            0.0
        else if (dec_age < 300)
            cfg.ncm_grad_weight * (@as(f32, @floatFromInt(dec_age - 100)) / 200.0)
        else
            cfg.ncm_grad_weight;

        const collect_metrics = ((step + 1) == 1 or (step + 1) % cfg.log_interval == 0 or (step + 1) == total_steps);

        for (0..cfg.grad_accum) |micro_i| {
            const cur = buf_idx & 1;
            const nxt = cur ^ 1;
            buf_idx += 1;
            const drop_skip = (micro_i & 1) == 1; // 50% byte-skip dropout: forces decoder to decode from 124M JEPA concepts!

            if (train_ds) |*ds| ds.sampleBatch(h_bytes[nxt].slice, B, L) else for (h_bytes[nxt].slice) |*v| v.* = rand.int(u8);
            cuda.memcpyH2D(d_bytes[nxt], h_bytes[nxt].slice.ptr, B * L, copy_stream);

            // --- A. EMA TARGET ENCODING (FORWARD-ONLY! ZERO Target backward, ZERO Target cache!) ---
            cuda.jepa_slice_future_blocks_u8(compute_stream, d_bytes[cur], d_tgt_bytes, @intCast(B), @intCast(L), @intCast(M), @intCast(blk_len));
            const d_t_h_byte = model.forwardByteFrontEndEma(cublas, compute_stream, d_tgt_bytes, B_tgt, blk_len);
            model.ema_router_q.fwd(cublas, compute_stream, d_t_h_byte, d_t_rq, model.byte_sc.x_bf16, B_tgt * blk_len, cfg.use_bf16);
            model.ema_router_k.fwd(cublas, compute_stream, d_t_h_byte, d_t_rk, model.byte_sc.x_bf16, B_tgt * blk_len, cfg.use_bf16);
            cuda.jepa_hnet_route_and_pack(
                compute_stream, d_t_h_byte, d_t_rq, d_t_rk,
                d_t_probs, d_t_bmask, d_t_packed, d_t_conf, d_t_ends, d_t_valid, d_t_counts,
                @intCast(B_tgt), @intCast(blk_len), @intCast(D_b), @intCast(K_tgt),
            );
            model.ema_chunk_proj.fwd(cublas, compute_stream, d_t_packed, model.tgt_ping[0], model.wk.x_bf16, B_tgt * K_tgt, cfg.use_bf16);
            model.forwardBackboneEma(cublas, compute_stream, d_t_valid, d_h_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
            // Shift previous EMA targets in FIFO ring buffer (slots 0..2 -> 1..3) so slot 0 holds current microbatch!
            var qs: usize = Q_SLOTS - 1;
            while (qs > 0) : (qs -= 1) {
                cuda.memcpyD2D(d_y_pool + qs * B_tgt * D, d_y_pool + (qs - 1) * B_tgt * D, B_tgt * D * @sizeOf(f32), compute_stream);
            }
            cuda.jepa_causal_block_pool(compute_stream, d_h_tgt_out, d_t_ends, d_t_valid, d_y_future, @intCast(B_tgt), @intCast(K_tgt), @intCast(D), 1, @intCast(blk_len));
            const cur_pool_n = q_filled_slots * B_tgt;
            if (q_filled_slots < Q_SLOTS) q_filled_slots += 1;

            // --- B. ONLINE FULL-SEQUENCE ENCODING (ZERO-recompute cache!) ---
            const d_h_byte = model.forwardByteFrontEnd(cublas, compute_stream, d_bytes[cur], B, L, true);
            model.router_q.fwd(cublas, compute_stream, d_h_byte, d_rq, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
            model.router_k.fwd(cublas, compute_stream, d_h_byte, d_rk, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
            cuda.jepa_hnet_route_and_pack(
                compute_stream, d_h_byte, d_rq, d_rk,
                d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts,
                @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap),
            );
            cuda.jepa_router_ratio_loss_bwd(
                compute_stream, d_probs, d_bmask, d_dprobs, d_ratio_loss, d_ratio_scratch,
                @intCast(B), @intCast(L), cfg.target_compression, cfg.ratio_loss_weight * micro_scale,
            );
            model.chunk_proj.fwd(cublas, compute_stream, d_packed, model.online_inputs[0], model.wk.x_bf16, B * K_cap, cfg.use_bf16);
            model.forwardBackboneOnline(cublas, compute_stream, d_valid, d_h_online, d_inv_rms_on, B, K_cap, true);
            cuda.jepa_causal_block_pool(compute_stream, d_h_online, d_chunk_ends, d_valid, d_h_blocks, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));

            // --- C1. MULTI-HORIZON (1n, 2n, 4n, 8n) + LEARNED HORIZON EMB + 240-POOL HARD-NEG INFONCE ---
            cuda.memsetZero(d_dh_blocks, B * M * D * @sizeOf(f32), compute_stream);

            var n_pairs: usize = 0;
            for (horizons) |hop| {
                if (M > hop) n_pairs += (M - hop);
            }
            const pair_scale: f32 = micro_scale / @as(f32, @floatFromInt(@max(1, n_pairs)));

            for (horizons, 0..) |hop, hi| {
                if (M <= hop) continue;
                const hemb_row = model.horizon_emb + hi * D;
                const dhemb_row = model.d_horizon_emb + hi * D;

                for (0..M - hop) |i| {
                    const j = i + hop;
                    cuda.jepa_gather_block_slice(compute_stream, d_h_blocks, d_ctx_i, @intCast(B), @intCast(M), @intCast(D), @intCast(i));
                    cuda.jepa_add_row_bias_fwd(compute_stream, d_ctx_i, hemb_row, d_ctx_h, @intCast(B), @intCast(D));

                    model.horizon_gate.fwd(cublas, compute_stream, d_ctx_h, d_hz_gate, model.wk.x_bf16, B, cfg.use_bf16);
                    model.horizon_up.fwd(cublas, compute_stream, d_ctx_h, d_hz_up, model.wk.x_bf16, B, cfg.use_bf16);
                    cuda.jepa_swiglu_fwd(compute_stream, d_hz_gate, d_hz_up, d_hz_act, @intCast(B * d_ff));
                    model.horizon_down.fwd(cublas, compute_stream, d_hz_act, d_pred_ij, model.wk.x_bf16, B, cfg.use_bf16);
                    // No forced +ctx_i copy-skip! Lets horizon_emb freely rotate forward away from current block i!

                    // All-blocks Hard-Negative InfoNCE (B=16 queries vs up to 960 FIFO EMA targets, incl. 14 in-doc hard negs!)
                    cuda.jepa_infonce_pool_fwd_bwd(
                        cublas, compute_stream, d_pred_ij, d_y_pool, d_dpred,
                        d_nce_loss, d_nce_acc, d_indoc_acc, d_scratch,
                        @intCast(B), @intCast(cur_pool_n), @intCast(M - 1), @intCast(j - 1), @intCast(D),
                        cfg.temp, cfg.cosine_weight,
                    );
                    if (collect_metrics) {
                        var l_tmp: f32 = 0;
                        var a_tmp: f32 = 0;
                        var id_tmp: f32 = 0;
                        cuda.memcpyD2H(&l_tmp, d_nce_loss, @sizeOf(f32), compute_stream);
                        cuda.memcpyD2H(&a_tmp, d_nce_acc, @sizeOf(f32), compute_stream);
                        cuda.memcpyD2H(&id_tmp, d_indoc_acc, @sizeOf(f32), compute_stream);
                        cuda.sync(compute_stream);
                        h_loss_sum[hi] += l_tmp;
                        h_acc_sum[hi] += a_tmp;
                        h_indoc_sum[hi] += id_tmp;
                        h_count[hi] += 1;
                    }

                    model.horizon_down.bwdScaled(cublas, compute_stream, d_hz_act, d_dpred, d_dhz_act, model.wk.x_bf16, model.wk.dy_bf16, B, pair_scale, cfg.use_bf16);
                    cuda.jepa_swiglu_bwd(compute_stream, d_dhz_act, d_hz_gate, d_hz_up, d_dhz_gate, d_dhz_up, @intCast(B * d_ff));
                    model.horizon_gate.bwd(cublas, compute_stream, d_ctx_h, d_dhz_gate, d_dctx_i, model.wk.x_bf16, model.wk.dy_bf16, B, cfg.use_bf16);
                    model.horizon_up.bwd(cublas, compute_stream, d_ctx_h, d_dhz_up, d_dctx_tmp, model.wk.x_bf16, model.wk.dy_bf16, B, cfg.use_bf16);
                    cuda.jepa_add_inplace(compute_stream, d_dctx_i, d_dctx_tmp, @intCast(B * D));
                    cuda.jepa_add_row_bias_bwd(compute_stream, d_dctx_i, dhemb_row, @intCast(B), @intCast(D), 1.0);

                    cuda.jepa_scatter_add_block_slice(compute_stream, d_dctx_i, d_dh_blocks, @intCast(B), @intCast(M), @intCast(D), @intCast(i), 1.0);
                }
            }

            // --- C2. CONCURRENT 9.63M REVERSED H-NET DECODER: JEPA (h_online + pred_1n) + 50% SKIP DROPOUT! ---
            // Compute JEPA's 1n future forecast for every chunk k and add to h_online -> decoder sees BOTH past & forecast!
            {
                const rk = B * K_cap;
                cuda.jepa_add_row_bias_fwd(compute_stream, d_h_online, model.horizon_emb, d_h_dec_cond, @intCast(rk), @intCast(D));
                model.horizon_gate.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_gate, model.wk.x_bf16, rk, cfg.use_bf16);
                model.horizon_up.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_up, model.wk.x_bf16, rk, cfg.use_bf16);
                cuda.jepa_swiglu_fwd(compute_stream, model.wk.d_gate, model.wk.d_up, model.wk.ff_act, @intCast(rk * d_ff));
                model.horizon_down.fwd(cublas, compute_stream, model.wk.ff_act, d_h_dec_cond, model.wk.x_bf16, rk, cfg.use_bf16);
                cuda.jepa_add_inplace(compute_stream, d_h_dec_cond, d_h_online, @intCast(rk * D));
            }
            const dmet = hnet_dec.forwardBackward(
                cublas, compute_stream, d_h_dec_cond, d_chunk_ends, d_valid, d_probs, d_h_byte, d_bytes[cur],
                micro_scale, collect_metrics and !drop_skip, drop_skip,
            );
            if (collect_metrics and !drop_skip) {
                dec_bpb_sum += dmet.dec_bpb;
                sel_bpb_sum += dmet.sel_bpb;
                commit_sum += dmet.commit_rate;
                dec_cnt += 1;
            }

            cuda.jepa_vicreg_var_cov_fwd_bwd(
                cublas, compute_stream, d_h_blocks, d_dh_blocks,
                d_var_loss, d_cov_loss, d_scratch,
                @intCast(B * M), @intCast(D), cfg.vicreg_var_weight * micro_scale, cfg.vicreg_cov_weight * micro_scale,
            );

            // --- D. ONLINE 16L BACKBONE + H-NET ROUTER + 2L BYTE FRONT-END BACKPROP ONLY (NO Target BWD!) ---
            cuda.jepa_causal_block_pool_bwd(compute_stream, d_dh_blocks, d_chunk_ends, d_valid, d_dh_online, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));
            // Update dechunk_proj.dw & skip_proj.dw (and accumulate into JEPA ONLY if eff_dec_gw > 0, hard-clamped <= 20% of JEPA grad!)
            hnet_dec.accumulateIntoJepa(
                cublas, compute_stream, d_h_dec_cond, d_h_byte, d_chunk_ends, d_valid, d_probs,
                d_dh_online, null, model.wk.d_sub, eff_dec_gw, drop_skip,
            );
            model.backwardBackboneOnline(cublas, compute_stream, d_valid, d_dh_online, d_inv_rms_on, B, K_cap);
            model.chunk_proj.bwd(cublas, compute_stream, d_packed, d_dh_online, d_dpacked, model.wk.x_bf16, model.wk.dy_bf16, B * K_cap, cfg.use_bf16);
            cuda.jepa_hnet_pack_bwd(compute_stream, d_dpacked, d_chunk_ends, d_valid, d_dh_byte, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
            if (eff_dec_gw > 0.0 and !drop_skip) {
                hnet_dec.accumulateIntoJepa(
                    cublas, compute_stream, d_h_dec_cond, d_h_byte, d_chunk_ends, d_valid, d_probs,
                    null, d_dh_byte, d_dh_router_tmp, eff_dec_gw, false,
                );
            }

            cuda.jepa_cosine_router_bwd(compute_stream, d_dprobs, d_rq, d_rk, d_drq, d_drk, @intCast(B), @intCast(L), @intCast(D_b));
            model.router_q.bwd(cublas, compute_stream, d_h_byte, d_drq, d_dh_router_tmp, model.byte_sc.x_bf16, model.byte_sc.dy_bf16, B * L, cfg.use_bf16);
            cuda.jepa_add_inplace(compute_stream, d_dh_byte, d_dh_router_tmp, @intCast(B * L * D_b));
            model.router_k.bwd(cublas, compute_stream, d_h_byte, d_drk, d_dh_router_tmp, model.byte_sc.x_bf16, model.byte_sc.dy_bf16, B * L, cfg.use_bf16);
            cuda.jepa_add_inplace(compute_stream, d_dh_byte, d_dh_router_tmp, @intCast(B * L * D_b));

            model.backwardByteFrontEnd(cublas, compute_stream, d_bytes[cur], d_dh_byte, B, L);
            cuda.sync(copy_stream);
        }

        // --- F. NaN-GUARDED CLIP + MUON + ADAMW + EMA TARGET UPDATE + NCM OPTIM STEP ---
        const step1 = step + 1;
        const lr_muon = cfg.scheduledLr(step, cfg.muon_lr, total_steps) * lr_mult;
        const lr_adamw = cfg.scheduledLr(step, cfg.adamw_lr, total_steps) * lr_mult;
        const mom = cfg_mod.ModelConfig.muonMomentum(step);
        const jepa_ok = model.clipAndStepAll(cublas, compute_stream, d_grad_norm_sq, d_nonfinite, d_scratch, lr_muon, lr_adamw, mom, step1, cfg.ema_decay);
        const dec_lr_m = hnet_dec_mod.HNetRevDecoder.scheduledDecLr(dec_age, 0.005);
        const dec_lr_a = hnet_dec_mod.HNetRevDecoder.scheduledDecLr(dec_age, 4e-4);
        const dec_ok = hnet_dec.clipAndStepAll(cublas, compute_stream, d_scratch, dec_lr_m, dec_lr_a, mom, cfg.weight_decay, dec_age + 1);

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

        if (collect_metrics) {
            const h_nce: f32 = if (h_count[0] > 0) h_loss_sum[0] / @as(f32, @floatFromInt(h_count[0])) else 0.0;
            const r1: f32 = if (h_count[0] > 0) h_acc_sum[0] / @as(f32, @floatFromInt(h_count[0])) else 0.0;
            const r2: f32 = if (h_count[1] > 0) h_acc_sum[1] / @as(f32, @floatFromInt(h_count[1])) else 0.0;
            const r4: f32 = if (h_count[2] > 0) h_acc_sum[2] / @as(f32, @floatFromInt(h_count[2])) else 0.0;
            const r8: f32 = if (h_count[3] > 0) h_acc_sum[3] / @as(f32, @floatFromInt(h_count[3])) else 0.0;
            const id1: f32 = if (h_count[0] > 0) h_indoc_sum[0] / @as(f32, @floatFromInt(h_count[0])) else 0.0;
            const id8: f32 = if (h_count[3] > 0) h_indoc_sum[3] / @as(f32, @floatFromInt(h_count[3])) else 0.0;
            const dec_bpb: f32 = if (dec_cnt > 0) dec_bpb_sum / @as(f32, @floatFromInt(dec_cnt)) else 0.0;
            const sel_bpb: f32 = if (dec_cnt > 0) sel_bpb_sum / @as(f32, @floatFromInt(dec_cnt)) else 0.0;
            const commit_r: f32 = if (dec_cnt > 0) commit_sum / @as(f32, @floatFromInt(dec_cnt)) else 0.0;

            var h_var: f32 = 0;
            var h_cov: f32 = 0;
            var h_rat: f32 = 0;
            var gn2: f32 = 0;
            var nf: i32 = 0;
            cuda.memcpyD2H(&h_var, d_var_loss, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&h_cov, d_cov_loss, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&h_rat, d_ratio_loss, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&gn2, d_grad_norm_sq, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&nf, d_nonfinite, @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(h_counts.ptr, d_counts, B * @sizeOf(i32), compute_stream);
            cuda.sync(compute_stream);

            var sum_c: f64 = 0.0;
            for (h_counts) |c| sum_c += @floatFromInt(c);
            const mean_chunks = @max(1.0, sum_c / @as(f64, @floatFromInt(B)));
            const comp_ratio = @as(f64, @floatFromInt(L)) / mean_chunks;

            const elapsed_ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
            const done_steps = step1 - start_step;
            const ms_step = elapsed_ms / @as(f64, @floatFromInt(done_steps));
            const mb_s = (@as(f64, @floatFromInt(done_steps * B * cfg.grad_accum * L)) / 1e6) / (elapsed_ms / 1e3);
            const mi = cuda.memInfo();
            const ds_mb = if (train_ds) |ds| ds.sizeMB() else 0.0;

            std.debug.print(
                "[JEPA+HNET] step {d:5}/{d} | nce={d:.3} ret240(1/2/4/8n)={d:.2}/{d:.2}/{d:.2}/{d:.2} inDoc(1/8n)={d:.2}/{d:.2} | decBpb={d:.3} selBpb={d:.3} cmt={d:.0}% gw={d:.2} | var={d:.2} cov={d:.2} comp={d:.2}B/c | gn={d:.2} nf={d} lr={d:.5} | {d:.0}ms/st VRAM={d:.2}GB\n",
                .{ step1, total_steps, h_nce, r1, r2, r4, r8, id1, id8, dec_bpb, sel_bpb, commit_r * 100.0, eff_dec_gw, h_var, h_cov, comp_ratio, @sqrt(gn2), nf, lr_muon, ms_step, mi.used_gb },
            );

            const line = std.fmt.bufPrint(
                &log_buf,
                "{{\"step\":{d},\"loss/nce\":{d:.6},\"loss/vicreg_var\":{d:.6},\"loss/vicreg_cov\":{d:.6},\"loss/ratio\":{d:.6},\"diag/zo_ret_h1\":{d:.4},\"diag/zo_ret_h2\":{d:.4},\"diag/zo_ret_h4\":{d:.4},\"diag/zo_ret_h8\":{d:.4},\"diag/indoc_h1\":{d:.4},\"diag/indoc_h8\":{d:.4},\"dec/bpb\":{d:.4},\"dec/sel_bpb\":{d:.4},\"dec/commit_rate\":{d:.4},\"ncm/pred_bpb\":{d:.4},\"ncm/grad_weight\":{d:.4},\"router/compression_ratio\":{d:.3},\"opt/grad_norm\":{d:.4},\"opt/nonfinite\":{d},\"opt/lr_muon\":{d:.6},\"data/stream_mb\":{d:.1},\"perf/ms_per_step\":{d:.2},\"perf/mb_per_sec\":{d:.3},\"sys/vram_used_gb\":{d:.2}}}\n",
                .{ step1, h_nce, h_var, h_cov, h_rat, r1, r2, r4, r8, id1, id8, dec_bpb, sel_bpb, commit_r, dec_bpb, eff_dec_gw, comp_ratio, @sqrt(gn2), nf, lr_muon, ds_mb, ms_step, mb_s, mi.used_gb },
            ) catch "";
            appendMetricLine(cli.metrics_jsonl, line);
        }

        // Held-out validation + LIVE 4-STEP PARALLEL NCM TEXT GENERATION!
        if (val_ds != null and (step1 % cfg.eval_interval == 0 or step1 == total_steps)) {
            val_ds.?.sampleDeterministicBatch(h_val_bytes.slice, 0, B, L);
            cuda.memcpyH2D(d_bytes[0], h_val_bytes.slice.ptr, B * L, compute_stream);
            cuda.jepa_slice_future_blocks_u8(compute_stream, d_bytes[0], d_tgt_bytes, @intCast(B), @intCast(L), @intCast(M), @intCast(blk_len));
            const vt_hb = model.forwardByteFrontEndEma(cublas, compute_stream, d_tgt_bytes, B_tgt, blk_len);
            model.ema_router_q.fwd(cublas, compute_stream, vt_hb, d_t_rq, model.byte_sc.x_bf16, B_tgt * blk_len, cfg.use_bf16);
            model.ema_router_k.fwd(cublas, compute_stream, vt_hb, d_t_rk, model.byte_sc.x_bf16, B_tgt * blk_len, cfg.use_bf16);
            cuda.jepa_hnet_route_and_pack(compute_stream, vt_hb, d_t_rq, d_t_rk, d_t_probs, d_t_bmask, d_t_packed, d_t_conf, d_t_ends, d_t_valid, d_t_counts, @intCast(B_tgt), @intCast(blk_len), @intCast(D_b), @intCast(K_tgt));
            model.ema_chunk_proj.fwd(cublas, compute_stream, d_t_packed, model.tgt_ping[0], model.wk.x_bf16, B_tgt * K_tgt, cfg.use_bf16);
            model.forwardBackboneEma(cublas, compute_stream, d_t_valid, d_h_tgt_out, d_inv_rms_tg, B_tgt, K_tgt);
            cuda.jepa_causal_block_pool(compute_stream, d_h_tgt_out, d_t_ends, d_t_valid, d_y_future, @intCast(B_tgt), @intCast(K_tgt), @intCast(D), 1, @intCast(blk_len));

            const vo_hb = model.forwardByteFrontEnd(cublas, compute_stream, d_bytes[0], B, L, false);
            model.router_q.fwd(cublas, compute_stream, vo_hb, d_rq, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
            model.router_k.fwd(cublas, compute_stream, vo_hb, d_rk, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
            cuda.jepa_hnet_route_and_pack(compute_stream, vo_hb, d_rq, d_rk, d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
            model.chunk_proj.fwd(cublas, compute_stream, d_packed, model.online_inputs[0], model.wk.x_bf16, B * K_cap, cfg.use_bf16);
            model.forwardBackboneOnline(cublas, compute_stream, d_valid, d_h_online, d_inv_rms_on, B, K_cap, false);
            cuda.jepa_causal_block_pool(compute_stream, d_h_online, d_chunk_ends, d_valid, d_h_blocks, @intCast(B), @intCast(K_cap), @intCast(D), @intCast(M), @intCast(blk_len));

            var val_nce_sum: f32 = 0;
            var val_acc_sum: f32 = 0;
            var val_indoc_sum: f32 = 0;
            for (0..M - 1) |vi| {
                cuda.jepa_gather_block_slice(compute_stream, d_h_blocks, d_ctx_i, @intCast(B), @intCast(M), @intCast(D), @intCast(vi));
                cuda.jepa_add_row_bias_fwd(compute_stream, d_ctx_i, model.horizon_emb, d_ctx_h, @intCast(B), @intCast(D));
                model.horizon_gate.fwd(cublas, compute_stream, d_ctx_h, d_hz_gate, model.wk.x_bf16, B, cfg.use_bf16);
                model.horizon_up.fwd(cublas, compute_stream, d_ctx_h, d_hz_up, model.wk.x_bf16, B, cfg.use_bf16);
                cuda.jepa_swiglu_fwd(compute_stream, d_hz_gate, d_hz_up, d_hz_act, @intCast(B * d_ff));
                model.horizon_down.fwd(cublas, compute_stream, d_hz_act, d_pred_ij, model.wk.x_bf16, B, cfg.use_bf16);
                cuda.jepa_infonce_pool_fwd_bwd(
                    cublas, compute_stream, d_pred_ij, d_y_future, null,
                    d_nce_loss, d_nce_acc, d_indoc_acc, d_scratch,
                    @intCast(B), @intCast(B_tgt), @intCast(M - 1), @intCast(vi), @intCast(D),
                    cfg.temp, cfg.cosine_weight,
                );
                var vn: f32 = 0;
                var va: f32 = 0;
                var vid: f32 = 0;
                cuda.memcpyD2H(&vn, d_nce_loss, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&va, d_nce_acc, @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(&vid, d_indoc_acc, @sizeOf(f32), compute_stream);
                cuda.sync(compute_stream);
                val_nce_sum += vn;
                val_acc_sum += va;
                val_indoc_sum += vid;
            }
            const val_nce = val_nce_sum / @as(f32, @floatFromInt(M - 1));
            const val_acc = val_acc_sum / @as(f32, @floatFromInt(M - 1));
            const val_indoc = val_indoc_sum / @as(f32, @floatFromInt(M - 1));
            last_val_acc = val_acc;

            // Build JEPA cond = h_online + pred_1n(h_online) for held-out eval & ablations!
            {
                const rk = B * K_cap;
                cuda.jepa_add_row_bias_fwd(compute_stream, d_h_online, model.horizon_emb, d_h_dec_cond, @intCast(rk), @intCast(D));
                model.horizon_gate.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_gate, model.wk.x_bf16, rk, cfg.use_bf16);
                model.horizon_up.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_up, model.wk.x_bf16, rk, cfg.use_bf16);
                cuda.jepa_swiglu_fwd(compute_stream, model.wk.d_gate, model.wk.d_up, model.wk.ff_act, @intCast(rk * d_ff));
                model.horizon_down.fwd(cublas, compute_stream, model.wk.ff_act, d_h_dec_cond, model.wk.x_bf16, rk, cfg.use_bf16);
                cuda.jepa_add_inplace(compute_stream, d_h_dec_cond, d_h_online, @intCast(rk * D));
            }
            const val_dec = hnet_dec.evalBatch(cublas, compute_stream, d_h_dec_cond, d_chunk_ends, d_valid, d_probs, vo_hb, d_bytes[0]);
            const val_no_jepa = hnet_dec.evalBatchAblated(cublas, compute_stream, d_h_dec_cond, d_chunk_ends, d_valid, d_probs, vo_hb, d_bytes[0], true, false);
            const val_jepa_only = hnet_dec.evalBatchAblated(cublas, compute_stream, d_h_dec_cond, d_chunk_ends, d_valid, d_probs, vo_hb, d_bytes[0], false, true);
            const jepa_bpb_gain = val_no_jepa.dec_bpb - val_dec.dec_bpb;
            std.debug.print("  [VAL held-out] step {d} | val_nce={d:.4} val_ret240_h1={d:.3} val_indoc_h1={d:.3} | val_dec_bpb={d:.3} (noJEPA={d:.3} gain={d:.3} jepaOnly={d:.3}) sel={d:.3} cmt={d:.0}%\n", .{
                step1, val_nce, val_acc, val_indoc, val_dec.dec_bpb, val_no_jepa.dec_bpb, jepa_bpb_gain, val_jepa_only.dec_bpb, val_dec.sel_bpb, val_dec.commit_rate * 100.0,
            });
            const vline = std.fmt.bufPrint(&log_buf, "{{\"step\":{d},\"val/nce\":{d:.6},\"val/zo_ret_h1\":{d:.4},\"val/indoc_h1\":{d:.4},\"val/dec_bpb\":{d:.4},\"val/zero_jepa_bpb\":{d:.4},\"val/jepa_bpb_gain\":{d:.4},\"val/jepa_only_bpb\":{d:.4},\"val/sel_bpb\":{d:.4},\"val/commit_rate\":{d:.4}}}\n", .{
                step1, val_nce, val_acc, val_indoc, val_dec.dec_bpb, val_no_jepa.dec_bpb, jepa_bpb_gain, val_jepa_only.dec_bpb, val_dec.sel_bpb, val_dec.commit_rate,
            }) catch "";
            appendMetricLine(cli.metrics_jsonl, vline);

            // Live Adaptive-Horizon Reversed H-Net Generation on held-out doc 0 (prompt=128B -> generate 128B!)
            // Emits up to MAX_EMIT=12 bytes per JEPA concept refresh, stopping early whenever conf < 0.50!
            const sample_i: usize = 7;
            var gen_seq: [256]u8 = undefined;
            @memcpy(gen_seq[0..128], h_val_bytes.slice[sample_i * blk_len .. (sample_i + 1) * blk_len]);
            var gen_pos: usize = 128;
            var jepa_bursts: usize = 0;
            var burst_len: usize = hnet_dec_mod.HNetRevDecoder.MAX_EMIT; // force initial JEPA pass
            var gen_k_cur: usize = 0;
            while (gen_pos < 256) {
                const L_cur = gen_pos + 1;
                if (burst_len >= hnet_dec_mod.HNetRevDecoder.MAX_EMIT) {
                    // Refresh 124.4M JEPA concept states on REAL committed bytes [0..gen_pos) ONLY (never the 0 placeholder!)
                    cuda.memcpyH2D(d_gen_bytes, &gen_seq, gen_pos, compute_stream);
                    const j_hb = model.forwardByteFrontEnd(cublas, compute_stream, d_gen_bytes, 1, gen_pos, false);
                    model.router_q.fwd(cublas, compute_stream, j_hb, d_rq, model.byte_sc.x_bf16, gen_pos, cfg.use_bf16);
                    model.router_k.fwd(cublas, compute_stream, j_hb, d_rk, model.byte_sc.x_bf16, gen_pos, cfg.use_bf16);
                    gen_k_cur = @min(K_cap, @max(16, (gen_pos + 3) / 4));
                    cuda.jepa_hnet_route_and_pack(compute_stream, j_hb, d_rq, d_rk, d_probs, d_bmask, d_packed, d_chunk_conf, d_chunk_ends, d_valid, d_counts, 1, @intCast(gen_pos), @intCast(D_b), @intCast(gen_k_cur));
                    model.chunk_proj.fwd(cublas, compute_stream, d_packed, model.online_inputs[0], model.wk.x_bf16, gen_k_cur, cfg.use_bf16);
                    model.forwardBackboneOnline(cublas, compute_stream, d_valid, d_h_online, d_inv_rms_on, 1, gen_k_cur, false);
                    cuda.jepa_add_row_bias_fwd(compute_stream, d_h_online, model.horizon_emb, d_h_dec_cond, @intCast(gen_k_cur), @intCast(D));
                    model.horizon_gate.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_gate, model.wk.x_bf16, gen_k_cur, cfg.use_bf16);
                    model.horizon_up.fwd(cublas, compute_stream, d_h_dec_cond, model.wk.d_up, model.wk.x_bf16, gen_k_cur, cfg.use_bf16);
                    cuda.jepa_swiglu_fwd(compute_stream, model.wk.d_gate, model.wk.d_up, model.wk.ff_act, @intCast(gen_k_cur * d_ff));
                    model.horizon_down.fwd(cublas, compute_stream, model.wk.ff_act, d_h_dec_cond, model.wk.x_bf16, gen_k_cur, cfg.use_bf16);
                    cuda.jepa_add_inplace(compute_stream, d_h_dec_cond, d_h_online, @intCast(gen_k_cur * D));
                    jepa_bursts += 1;
                    burst_len = 0;
                }
                gen_seq[gen_pos] = 0; // causal placeholder (never seen by byte[t-1] or chunks<t!)
                cuda.memcpyH2D(d_gen_bytes, &gen_seq, L_cur, compute_stream);
                const g_hb = model.forwardByteFrontEnd(cublas, compute_stream, d_gen_bytes, 1, L_cur, false);
                const pred_res = hnet_dec.predictNextByte(cublas, compute_stream, d_h_dec_cond, d_chunk_ends, d_valid, d_probs, g_hb, L_cur, gen_k_cur, 0.70, rand);
                gen_seq[gen_pos] = pred_res.byte;
                gen_pos += 1;
                burst_len += 1;
                // Adaptive early-stop: stop emitting & re-consult JEPA whenever distribution entropy > ABSTAIN_TAU (1.80 nats => conf < 0.675)!
                if (pred_res.conf < (1.0 - hnet_dec_mod.HNetRevDecoder.ABSTAIN_TAU / @log(@as(f32, 256.0)))) burst_len = hnet_dec_mod.HNetRevDecoder.MAX_EMIT;
            }
            const avg_emit = 128.0 / @as(f32, @floatFromInt(@max(1, jepa_bursts)));
            std.debug.print("  [LIVE REVERSED H-NET ADAPTIVE SAMPLE (avgEmit={d:.1}B/JEPA-step, max={d}B, T=0.70)]\n", .{ avg_emit, hnet_dec_mod.HNetRevDecoder.MAX_EMIT });
            printSanitizedBytes("PROMPT   ", h_val_bytes.slice[sample_i * blk_len .. (sample_i + 1) * blk_len]);
            printSanitizedBytes("TRUE NEXT", h_val_bytes.slice[(sample_i + 1) * blk_len .. (sample_i + 2) * blk_len]);
            printSanitizedBytes("HNET-REV ", gen_seq[128..256]);
        }

        const preempted = ckpt_mod.stop_requested.load(.seq_cst);
        if (cli.stage != .bench and jepa_ok and dec_ok and (preempted or force_save or step1 % cfg.ckpt_interval == 0 or step1 == total_steps)) {
            const rng_s = if (train_ds) |ds| ds.getRngState() else .{ 0, 0, 0, 0 };
            if (preempted) std.debug.print("\n[signal] Preemption/Ctrl+C — saving JEPA + HNet-Dec checkpoints!\n", .{});
            try ckpt_mod.saveAtomicAndBackup(
                allocator, cli.ckpt_dir, "jepa", 0, step1, D, cfg.num_layers, last_val_acc,
                rng_s, w_ptr, model.weightFloats(), o_ptr, model.optFloats(),
                compute_stream, cli.enable_gdrive, preempted,
            );
            // Save learned 4-horizon embeddings sidecar atomically (36 KB)
            {
                const hemb_n = 4 * D;
                const h_buf = try allocator.alloc(f32, 3 * hemb_n);
                defer allocator.free(h_buf);
                cuda.memcpyD2H(h_buf.ptr, model.horizon_emb, hemb_n * @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(h_buf.ptr + hemb_n, model.m_horizon_emb, hemb_n * @sizeOf(f32), compute_stream);
                cuda.memcpyD2H(h_buf.ptr + 2 * hemb_n, model.v_horizon_emb, hemb_n * @sizeOf(f32), compute_stream);
                cuda.sync(compute_stream);
                const hemb_tmp = try std.fmt.allocPrint(allocator, "{s}/horizon_emb_latest.bin.tmp", .{cli.ckpt_dir});
                defer allocator.free(hemb_tmp);
                const hemb_dst = try std.fmt.allocPrint(allocator, "{s}/horizon_emb_latest.bin", .{cli.ckpt_dir});
                defer allocator.free(hemb_dst);
                if (std.fs.cwd().createFile(hemb_tmp, .{})) |hf| {
                    hf.writeAll(std.mem.sliceAsBytes(h_buf)) catch {};
                    hf.close();
                    std.fs.cwd().rename(hemb_tmp, hemb_dst) catch {};
                } else |_| {}
            }
            try ckpt_mod.saveAtomicAndBackup(
                allocator, cli.ckpt_dir, "hnet_dec_v53", 3, dec_age + 1, hnet_dec_mod.HNetRevDecoder.D_DEC, hnet_dec_mod.HNetRevDecoder.NUM_LAYERS, last_val_acc,
                rng_s, dw_ptr, hnet_dec.weightFloats(), do_ptr, hnet_dec.optFloats(),
                compute_stream, cli.enable_gdrive, false,
            );
            if (preempted) return;
        }
    }
}
