const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");
const data_mod = @import("data.zig");
const ckpt_mod = @import("checkpoint.zig");
const live_mod = @import("live_config.zig");
const tape = @import("model_tape.zig");
const SD = @import("state_decoder.zig").StateDecoder;

const CliArgs = struct {
    preset: []const u8 = "190m",
    stage: cfg_mod.TrainStage = .jepa,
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
                else if (std.mem.eql(u8, v, "bench")) out.stage = .bench
                else if (std.mem.eql(u8, v, "profile")) out.stage = .profile
                else std.debug.panic("--stage must be jepa, bench or profile, got {s}", .{v});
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
        } else if (std.mem.eql(u8, arg, "--attn-ref")) {
            tape.attn_use_ref = true;
        } else if (std.mem.eql(u8, arg, "--diag-dir")) {
            Diag.dir = it.next();
        } else if (std.mem.eql(u8, arg, "--diag-every")) {
            if (it.next()) |v| Diag.every = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--diag-w-every")) {
            if (it.next()) |v| Diag.w_every = try std.fmt.parseInt(usize, v, 10);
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

/// Restores the EMA target from its sidecar (first matching directory wins), else re-seeds it from the online weights.
/// Call after the online weights (and their BF16 copies) are loaded.
fn restoreEma(
    allocator: std.mem.Allocator,
    model: *tape.JepaFullModel,
    dirs: []const []const u8,
    step: u64,
    stream: cuda.Stream,
) !void {
    const ema_ptr: [*]f32 = @ptrCast(@alignCast(model.ema_w_arena.base));
    for (dirs) |dir| {
        const path = try std.fmt.allocPrint(allocator, "{s}/jepa_ema_latest.bin", .{dir});
        defer allocator.free(path);
        if (ckpt_mod.loadEmaSidecar(allocator, path, ema_ptr, model.weightFloats(), step, stream)) |_| {
            if (model.cfg.use_bf16) model.syncEmaBf16(stream);
            std.debug.print("[ckpt] Restored EMA target from {s}\n", .{path});
            return;
        } else |err| {
            if (err != error.FileNotFound) std.debug.print("[ckpt] Rejected EMA sidecar {s}: {s}\n", .{ path, @errorName(err) });
        }
    }
    std.debug.print("[ckpt] WARNING: no usable EMA sidecar for step {d} — EMA target RESET to online weights!\n", .{step});
    model.syncEmaFromOnline(stream);
}


// ============================================================================================================
// DESIGN.md pipeline (D1, D8-D15):
//   one causal EMA pass over the whole window gives prefix-inclusive targets y(q) at every EMA chunk end q;
//   contexts s(t) sit at online chunk ends t; each context predicts y(t+n) for several n drawn log-uniformly;
//   loss = 1 - cos(LN(y_hat), LN(y)); the decoder sees only y_hat(t+128) and writes the next 128 bytes.
// ============================================================================================================

const DOC_SEP: u8 = 0xFF; // D10: document separator written by stream_dataset.py
const N_BUCKETS: usize = 4; // horizon buckets: n < 256, < 512, < 1024, >= 1024 bytes

/// Buffers of one router + encoder pass (online or EMA).
const EncBufs = struct {
    rq: [*]f32,
    rk: [*]f32,
    probs: [*]f32,
    bmask: [*]u8,
    packed_h: [*]f32,
    conf: [*]f32,
    ends: [*]i32,
    valid: [*]u8,
    counts: [*]i32,
    raw_counts: [*]i32,
    h_out: [*]f32,
    inv_rms: [*]f32,

    fn init(a: *cuda.DeviceArena, B: usize, L: usize, K: usize, D_b: usize, D: usize) EncBufs {
        return .{
            .rq = a.alloc(f32, B * L * D_b),
            .rk = a.alloc(f32, B * L * D_b),
            .probs = a.alloc(f32, B * L),
            .bmask = a.alloc(u8, B * L),
            .packed_h = a.alloc(f32, B * K * D_b),
            .conf = a.alloc(f32, B * K),
            .ends = a.alloc(i32, B * K),
            .valid = a.alloc(u8, B * K),
            .counts = a.alloc(i32, B),
            .raw_counts = a.alloc(i32, B),
            .h_out = a.alloc(f32, B * K * D),
            .inv_rms = a.alloc(f32, B * K),
        };
    }
};

// ---- Diagnostics (--diag-dir DIR): raw dumps of the model's state over time, for offline analysis. ----
// Every `every` steps (micro-batch 0): each layer's activations (online + EMA, bytes + backbone), final states,
// predictions/targets of every pair. Every `w_every` steps: online weights before/after the update, EMA weights and
// the accumulated gradient. map.txt names every weight tensor (offsets into the w/ema/g dumps).
const Diag = struct {
    var dir: ?[]const u8 = null;
    var every: usize = 10;
    var w_every: usize = 50;
    var active: bool = false;
    var step: usize = 0;
    var B: usize = 0;
    var L: usize = 0;
    var K: usize = 0;
    var D: usize = 0;
    var Db: usize = 0;
    var host: []u8 = &.{};
    var stream: cuda.Stream = undefined;
    const BYTE_STRIDE: usize = 32; // keep every 32nd byte position of each window
    const CHUNK_STRIDE: usize = 8; // keep every 8th chunk slot of each window
};

fn diagWrite(name: []const u8, data: []const u8) void {
    var pbuf: [512]u8 = undefined;
    const p = std.fmt.bufPrint(&pbuf, "{s}/s{d:0>6}_{s}", .{ Diag.dir.?, Diag.step, name }) catch return;
    const f = std.fs.cwd().createFile(p, .{}) catch |e| {
        std.debug.print("[diag] cannot write {s}: {}\n", .{ p, e });
        return;
    };
    defer f.close();
    f.writeAll(data) catch |e| std.debug.print("[diag] write {s} failed: {}\n", .{ p, e });
}

/// Device buffer of `bytes` bytes -> file, whole.
fn diagRaw(name: []const u8, ptr: anytype, bytes: usize) void {
    if (bytes > Diag.host.len) @panic("diag host buffer too small");
    cuda.memcpyD2H(Diag.host.ptr, ptr, bytes, Diag.stream);
    cuda.sync(Diag.stream);
    diagWrite(name, Diag.host[0..bytes]);
}

/// groups x per rows of `dim` elements of T -> keep every `stride`-th row of each group -> file.
fn diagRows(comptime T: type, name: []const u8, ptr: [*]const T, groups: usize, per: usize, stride: usize, dim: usize) void {
    const row = dim * @sizeOf(T);
    const total = groups * per * row;
    if (total > Diag.host.len) @panic("diag host buffer too small");
    cuda.memcpyD2H(Diag.host.ptr, ptr, total, Diag.stream);
    cuda.sync(Diag.stream);
    var o: usize = 0;
    for (0..groups) |g| {
        var k: usize = 0;
        while (k < per) : (k += stride) {
            const src = (g * per + k) * row;
            std.mem.copyForwards(u8, Diag.host[o .. o + row], Diag.host[src .. src + row]);
            o += row;
        }
    }
    diagWrite(name, Diag.host[0..o]);
}

fn diagHook(tag: u8, l: usize, x: [*]const f32) void {
    if (!Diag.active) return;
    var nb: [32]u8 = undefined;
    const name = std.fmt.bufPrint(&nb, "{c}{d:0>2}.f32", .{ tag, l }) catch return;
    if (tag == 'b' or tag == 'B') {
        diagRows(f32, name, x, Diag.B, Diag.L, Diag.BYTE_STRIDE, Diag.Db);
    } else {
        diagRows(f32, name, x, Diag.B, Diag.K, Diag.CHUNK_STRIDE, Diag.D);
    }
}

fn diagMapLine(f: std.fs.File, name: []const u8, w: [*]const f32, dw: ?[*]const f32, n: usize, m: *const tape.JepaFullModel) void {
    const wo = @intFromPtr(w) - @intFromPtr(m.w_arena.base);
    const go: isize = if (dw) |g| @as(isize, @intCast(@intFromPtr(g))) - @as(isize, @intCast(@intFromPtr(m.g_arena.base))) else -1;
    f.writer().print("{s} {d} {d} {d}\n", .{ name, wo, go, n }) catch {};
}

fn diagMapValue(f: std.fs.File, prefix: []const u8, v: anytype, m: *const tape.JepaFullModel) void {
    const T = @TypeOf(v);
    if (T == tape.Linear) {
        diagMapLine(f, prefix, v.w, v.dw, v.in_dim * v.out_dim, m);
    } else if (T == tape.RmsNormParam) {
        diagMapLine(f, prefix, v.w, v.dw, v.dim, m);
    } else if (T == tape.SwiGLUBlock or T == tape.HybridLayer) {
        inline for (std.meta.fields(T)) |fld| {
            var nb: [160]u8 = undefined;
            const name = std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, fld.name }) catch unreachable;
            const fv = @field(v, fld.name);
            switch (@typeInfo(fld.type)) {
                .Optional => if (fv) |x| diagMapValue(f, name, x, m),
                else => diagMapValue(f, name, fv, m),
            }
        }
    }
}

fn diagWriteMap(m: *const tape.JepaFullModel) void {
    var pbuf: [512]u8 = undefined;
    const p = std.fmt.bufPrint(&pbuf, "{s}/map.txt", .{Diag.dir.?}) catch return;
    const f = std.fs.cwd().createFile(p, .{}) catch return;
    defer f.close();
    f.writer().print("# name w_offset_bytes g_offset_bytes numel | w_bytes {d} g_bytes {d}\n", .{ m.w_arena.offset, m.g_arena.offset }) catch {};
    diagMapLine(f, "emb_table", m.emb_table, m.demb_table, m.cfg.vocab_size * m.cfg.d_byte, m);
    var nb: [64]u8 = undefined;
    for (m.byte_layers, 0..) |bl, i| diagMapValue(f, std.fmt.bufPrint(&nb, "byte{d}", .{i}) catch unreachable, bl, m);
    diagMapValue(f, "router_q", m.router_q, m);
    diagMapValue(f, "router_k", m.router_k, m);
    diagMapValue(f, "chunk_proj", m.chunk_proj, m);
    for (m.layers, 0..) |ly, i| diagMapValue(f, std.fmt.bufPrint(&nb, "layer{d:0>2}", .{i}) catch unreachable, ly, m);
    diagMapValue(f, "final_norm", m.final_norm, m);
    diagMapValue(f, "horizon_gate", m.horizon_gate, m);
    diagMapValue(f, "horizon_up", m.horizon_up, m);
    diagMapValue(f, "horizon_down", m.horizon_down, m);
}

/// Target encoder: the EMA network over the full window, forward only (D1: y(q) sees every byte up to q).
/// Must run before the online forward of the same micro-batch: the EMA byte front-end reuses the online caches.
fn encodeEma(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, bytes: [*]const u8, B: usize, L: usize, K: usize, eb: EncBufs) void {
    const cfg = model.cfg;
    const hb = model.forwardByteFrontEndEma(cublas, s, bytes, B, L);
    model.ema_router_q.fwd(cublas, s, hb, eb.rq, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    model.ema_router_k.fwd(cublas, s, hb, eb.rk, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    cuda.jepa_hnet_route_and_pack(
        s, hb, eb.rq, eb.rk, eb.probs, eb.bmask, eb.packed_h, eb.conf, eb.ends, eb.valid, eb.counts,
        @intCast(B), @intCast(L), @intCast(cfg.d_byte), @intCast(K), eb.raw_counts,
    );
    model.ema_chunk_proj.fwd(cublas, s, eb.packed_h, model.tgt_ping[0], model.wk.x_bf16, B * K, cfg.use_bf16);
    model.forwardBackboneEma(cublas, s, eb.valid, eb.h_out, eb.inv_rms, B, K);
}

/// Online context encoder. Returns the byte front-end output (needed by the backward pass).
fn encodeOnline(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, bytes: [*]const u8, B: usize, L: usize, K: usize, ob: EncBufs, save: bool) [*]f32 {
    const cfg = model.cfg;
    const hb = model.forwardByteFrontEnd(cublas, s, bytes, B, L, save);
    model.router_q.fwd(cublas, s, hb, ob.rq, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    model.router_k.fwd(cublas, s, hb, ob.rk, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    cuda.jepa_hnet_route_and_pack(
        s, hb, ob.rq, ob.rk, ob.probs, ob.bmask, ob.packed_h, ob.conf, ob.ends, ob.valid, ob.counts,
        @intCast(B), @intCast(L), @intCast(cfg.d_byte), @intCast(K), ob.raw_counts,
    );
    model.chunk_proj.fwd(cublas, s, ob.packed_h, model.online_inputs[0], model.wk.x_bf16, B * K, cfg.use_bf16);
    model.forwardBackboneOnline(cublas, s, ob.valid, ob.h_out, ob.inv_rms, B, K, save);
    return hb;
}

/// Activations of one predictor pass: s(t) + sinusoid(log n) -> SwiGLU -> y_hat(t+n). No +ctx residual (A.1).
const PredBufs = struct {
    rows_max: usize,
    ctx: [*]f32,
    ctx_h: [*]f32,
    gate: [*]f32,
    up: [*]f32,
    act: [*]f32,
    out: [*]f32,
    d_act: [*]f32,
    d_gate: [*]f32,
    d_up: [*]f32,
    d_ctx: [*]f32,
    d_tmp: [*]f32,

    fn init(a: *cuda.DeviceArena, rows: usize, D: usize, d_ff: usize) PredBufs {
        return .{
            .rows_max = rows,
            .ctx = a.alloc(f32, rows * D),
            .ctx_h = a.alloc(f32, rows * D),
            .gate = a.alloc(f32, rows * d_ff),
            .up = a.alloc(f32, rows * d_ff),
            .act = a.alloc(f32, rows * d_ff),
            .out = a.alloc(f32, rows * D),
            .d_act = a.alloc(f32, rows * d_ff),
            .d_gate = a.alloc(f32, rows * d_ff),
            .d_up = a.alloc(f32, rows * d_ff),
            .d_ctx = a.alloc(f32, rows * D),
            .d_tmp = a.alloc(f32, rows * D),
        };
    }
};

fn predictorFwd(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, pb: PredBufs, n: [*]const f32, rows: usize) void {
    std.debug.assert(rows <= pb.rows_max);
    const cfg = model.cfg;
    cuda.jepa_add_horizon_sin(s, pb.ctx, n, pb.ctx_h, @intCast(rows), @intCast(cfg.d_model), cfg.horizon_amp);
    model.horizon_gate.fwd(cublas, s, pb.ctx_h, pb.gate, model.wk.x_bf16, rows, cfg.use_bf16);
    model.horizon_up.fwd(cublas, s, pb.ctx_h, pb.up, model.wk.x_bf16, rows, cfg.use_bf16);
    cuda.jepa_swiglu_fwd(s, pb.gate, pb.up, pb.act, @intCast(rows * cfg.ffn_hidden));
    model.horizon_down.fwd(cublas, s, pb.act, pb.out, model.wk.x_bf16, rows, cfg.use_bf16);
}

/// Accumulates predictor weight grads; leaves d(loss)/d(s(t)) * scale in pb.d_ctx.
fn predictorBwd(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, pb: PredBufs, d_out: [*]const f32, rows: usize, scale: f32) void {
    const cfg = model.cfg;
    model.horizon_down.bwdScaled(cublas, s, pb.act, d_out, pb.d_act, model.wk.x_bf16, model.wk.dy_bf16, rows, scale, cfg.use_bf16);
    cuda.jepa_swiglu_bwd(s, pb.d_act, pb.gate, pb.up, pb.d_gate, pb.d_up, @intCast(rows * cfg.ffn_hidden));
    model.horizon_gate.bwd(cublas, s, pb.ctx_h, pb.d_gate, pb.d_ctx, model.wk.x_bf16, model.wk.dy_bf16, rows, cfg.use_bf16);
    model.horizon_up.bwd(cublas, s, pb.ctx_h, pb.d_up, pb.d_tmp, model.wk.x_bf16, model.wk.dy_bf16, rows, cfg.use_bf16);
    cuda.jepa_add_inplace(s, pb.d_ctx, pb.d_tmp, @intCast(rows * cfg.d_model));
}

/// Device-side outputs of the pair sampler.
const PairBufs = struct {
    ctx_row: [*]i32,
    tgt_row: [*]i32,
    copy_row: [*]i32,
    copy_valid: [*]u8,
    n: [*]f32,
    valid: [*]u8,
    // one entry per context (decoder rows); sized for the larger of training and eval row counts
    c_row: [*]i32,
    c_b: [*]i32,
    c_end: [*]i32,
    c_span: [*]i32,
    c_valid: [*]u8,
    valid_count: [*]f32,
};

fn samplePairs(s: cuda.Stream, cfg: cfg_mod.ModelConfig, bytes: [*]const u8, sepcnt: [*]i32, ob: EncBufs, eb: EncBufs, pr: PairBufs, B: usize, K: usize, L: usize, seed: u32) void {
    cuda.jepa_sep_prefix_count(s, bytes, sepcnt, @intCast(B), @intCast(L), DOC_SEP);
    cuda.jepa_sweep_sample_pairs(
        s, bytes, sepcnt, ob.ends, ob.counts, eb.ends, eb.counts,
        @intCast(B), @intCast(K), @intCast(L), @intCast(cfg.ctx_per_row), @intCast(cfg.tgt_per_ctx),
        @intCast(cfg.ctx_lo), @intCast(cfg.ctx_hi), @intCast(cfg.n_min), @intCast(cfg.n_max), @intCast(SD.SPAN), DOC_SEP, seed,
        pr.ctx_row, pr.tgt_row, pr.copy_row, pr.copy_valid, pr.n, pr.valid,
        pr.c_row, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, pr.valid_count,
    );
}

/// Loss statistics layout written by jepa_ln_cos_loss: [sum, count, bucket sums x4, bucket counts x4].
const LossStats = struct {
    mean: f32 = 0,
    count: f32 = 0,
    bucket: [N_BUCKETS]f32 = .{ 0, 0, 0, 0 },
    bucket_n: [N_BUCKETS]f32 = .{ 0, 0, 0, 0 },

    fn fromRaw(r: [10]f32) LossStats {
        var o = LossStats{ .count = r[1], .mean = if (r[1] > 0) r[0] / r[1] else 0 };
        for (0..N_BUCKETS) |i| {
            o.bucket_n[i] = r[6 + i];
            o.bucket[i] = if (r[6 + i] > 0) r[2 + i] / r[6 + i] else 0;
        }
        return o;
    }
};

fn readStats10(d: [*]f32, s: cuda.Stream) [10]f32 {
    var r: [10]f32 = undefined;
    cuda.memcpyD2H(&r, d, 10 * @sizeOf(f32), s);
    cuda.sync(s);
    return r;
}

/// Cosine of mean-centred vectors (the D14 similarity).
fn cosLn(a: []const f32, b: []const f32) f32 {
    var ma: f64 = 0;
    var mb: f64 = 0;
    for (a, b) |x, y| {
        ma += x;
        mb += y;
    }
    ma /= @floatFromInt(a.len);
    mb /= @floatFromInt(b.len);
    var uu: f64 = 0;
    var vv: f64 = 0;
    var uv: f64 = 0;
    for (a, b) |x, y| {
        const u = x - ma;
        const v = y - mb;
        uu += u * u;
        vv += v * v;
        uv += u * v;
    }
    return @floatCast(uv / (@sqrt(uu) * @sqrt(vv) + 1e-12));
}

const CollapseStats = struct {
    std_min: f32 = 0,
    std_mean: f32 = 0,
    eff_rank: f32 = 0,
    xwin_cos: f32 = 0,
    rows: usize = 0,
};

/// Target-space collapse detectors (D13) from EMA states on the host.
///   std_min / std_mean: per-dimension std across all valid target states.
///   eff_rank: participation ratio tr(C)^2 / ||C||_F^2 of up to 512 states (1 = one direction, D = isotropic).
///   xwin_cos: mean centred cosine between states of different eval windows (near 1 = everything looks alike).
fn collapseStats(allocator: std.mem.Allocator, states: []const f32, ends: []const i32, counts: []const i32, B: usize, K: usize, D: usize, L: usize) !CollapseStats {
    var rows = std.ArrayList(usize).init(allocator);
    defer rows.deinit();
    for (0..B) |b| {
        const c: usize = @intCast(@max(0, counts[b]));
        for (0..@min(c, K)) |k| {
            if (ends[b * K + k] < @as(i32, @intCast(L - 1))) try rows.append(b * K + k);
        }
    }
    var out = CollapseStats{ .rows = rows.items.len };
    if (rows.items.len < 8) return out;

    const mean = try allocator.alloc(f64, D);
    defer allocator.free(mean);
    const sq = try allocator.alloc(f64, D);
    defer allocator.free(sq);
    @memset(mean, 0);
    @memset(sq, 0);
    for (rows.items) |r| {
        const v = states[r * D .. (r + 1) * D];
        for (0..D) |d| {
            mean[d] += v[d];
            sq[d] += @as(f64, v[d]) * v[d];
        }
    }
    const nr: f64 = @floatFromInt(rows.items.len);
    var smin: f64 = std.math.inf(f64);
    var ssum: f64 = 0;
    for (0..D) |d| {
        const m = mean[d] / nr;
        const sd = @sqrt(@max(0.0, sq[d] / nr - m * m));
        smin = @min(smin, sd);
        ssum += sd;
        mean[d] = m;
    }
    out.std_min = @floatCast(smin);
    out.std_mean = @floatCast(ssum / @as(f64, @floatFromInt(D)));

    const N = @min(@as(usize, 512), rows.items.len);
    const stride = rows.items.len / N;
    const X = try allocator.alloc(f32, N * D);
    defer allocator.free(X);
    for (0..N) |i| {
        const r = rows.items[i * stride];
        for (0..D) |d| X[i * D + d] = @floatCast(states[r * D + d] - mean[d]);
    }
    var tr: f64 = 0;
    var fro: f64 = 0;
    for (0..N) |i| {
        const xi = X[i * D .. (i + 1) * D];
        for (i..N) |j| {
            const xj = X[j * D .. (j + 1) * D];
            var g: f32 = 0;
            for (xi, xj) |p, q| g += p * q;
            if (i == j) {
                tr += g;
                fro += @as(f64, g) * g;
            } else {
                fro += 2.0 * @as(f64, g) * g;
            }
        }
    }
    out.eff_rank = if (fro > 0) @floatCast(tr * tr / fro) else 0;

    // One state per window: the last natural chunk end at or before L/2.
    var picks: [256]usize = undefined;
    var np: usize = 0;
    for (0..@min(B, picks.len)) |b| {
        const c: usize = @intCast(@max(0, counts[b]));
        var best: ?usize = null;
        for (0..@min(c, K)) |k| {
            if (ends[b * K + k] <= @as(i32, @intCast(L / 2))) best = b * K + k;
        }
        if (best) |r| {
            picks[np] = r;
            np += 1;
        }
    }
    var cs: f64 = 0;
    var cn: f64 = 0;
    for (0..np) |i| {
        for (i + 1..np) |j| {
            cs += cosLn(states[picks[i] * D .. (picks[i] + 1) * D], states[picks[j] * D .. (picks[j] + 1) * D]);
            cn += 1;
        }
    }
    out.xwin_cos = if (cn > 0) @floatCast(cs / cn) else 0;
    return out;
}

fn firstChunkAtOrAfter(ends: []const i32, count: usize, pos: usize) ?usize {
    for (0..count) |k| {
        if (ends[k] >= @as(i32, @intCast(pos))) return k;
    }
    return null;
}

fn lastChunkAtOrBefore(ends: []const i32, count: usize, pos: usize) ?usize {
    var best: ?usize = null;
    for (0..count) |k| {
        if (ends[k] <= @as(i32, @intCast(pos))) best = k;
    }
    return best;
}

const SensStats = struct {
    d: [4]f32 = .{ 0, 0, 0, 0 }, // 1 - cos(y_orig, y_spliced) at splice + probe[i]
    ref: f32 = 0, // 1 - cos between different windows at the same probes
    ratio: f32 = 0, // mean d / ref: ~0 means the state ignores new text
    pre_splice_maxdiff: f32 = 0, // states before the splice must be identical (causality check)
};

/// New-text sensitivity (DESIGN §2): keep the prefix, swap the text after `splice`, see whether y changes.
fn sensitivityStats(orig: []const f32, spl: []const f32, o_ends: []const i32, o_counts: []const i32, s_ends: []const i32, s_counts: []const i32, B: usize, K: usize, D: usize, splice: usize, probes: [4]usize, L: usize) SensStats {
    var out = SensStats{};
    var dsum: [4]f64 = .{ 0, 0, 0, 0 };
    var dn: [4]f64 = .{ 0, 0, 0, 0 };
    var rsum: f64 = 0;
    var rn: f64 = 0;
    var maxdiff: f32 = 0;
    for (0..B) |b| {
        const oc: usize = @min(K, @as(usize, @intCast(@max(0, o_counts[b]))));
        const sc: usize = @min(K, @as(usize, @intCast(@max(0, s_counts[b]))));
        const b2 = (b + 1) % B;
        const oc2: usize = @min(K, @as(usize, @intCast(@max(0, o_counts[b2]))));
        const oe = o_ends[b * K .. b * K + oc];
        const se = s_ends[b * K .. b * K + sc];
        if (lastChunkAtOrBefore(oe, oc, splice - 1)) |k| {
            if (k < sc and se[k] == oe[k]) {
                const va = orig[(b * K + k) * D .. (b * K + k + 1) * D];
                const vb = spl[(b * K + k) * D .. (b * K + k + 1) * D];
                for (va, vb) |x, y| maxdiff = @max(maxdiff, @abs(x - y));
            }
        }
        for (probes, 0..) |pn, i| {
            const pos = splice + pn;
            if (pos >= L - 1) continue;
            const ko = firstChunkAtOrAfter(oe, oc, pos) orelse continue;
            const ks = firstChunkAtOrAfter(se, sc, pos) orelse continue;
            if (oe[ko] >= @as(i32, @intCast(L - 1)) or se[ks] >= @as(i32, @intCast(L - 1))) continue;
            const c = cosLn(orig[(b * K + ko) * D .. (b * K + ko + 1) * D], spl[(b * K + ks) * D .. (b * K + ks + 1) * D]);
            dsum[i] += 1.0 - c;
            dn[i] += 1;
            if (firstChunkAtOrAfter(o_ends[b2 * K .. b2 * K + oc2], oc2, pos)) |k2| {
                const c2 = cosLn(orig[(b * K + ko) * D .. (b * K + ko + 1) * D], orig[(b2 * K + k2) * D .. (b2 * K + k2 + 1) * D]);
                rsum += 1.0 - c2;
                rn += 1;
            }
        }
    }
    var dall: f64 = 0;
    var nall: f64 = 0;
    for (0..4) |i| {
        out.d[i] = if (dn[i] > 0) @floatCast(dsum[i] / dn[i]) else 0;
        dall += dsum[i];
        nall += dn[i];
    }
    out.ref = if (rn > 0) @floatCast(rsum / rn) else 0;
    out.ratio = if (out.ref > 0 and nall > 0) @floatCast((dall / nall) / out.ref) else 0;
    out.pre_splice_maxdiff = maxdiff;
    return out;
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
    // Apply any existing live_config.kv immediately on boot so restarts keep hot-swapped values.
    watcher.last_mtime = 0;
    _ = watcher.poll(allocator, &cfg, &lr_mult);

    const B = cfg.batch_size;
    const L = cfg.seq_len;
    const D_b = cfg.d_byte;
    const D = cfg.d_model;
    const d_ff = cfg.ffn_hidden;
    const K_cap = cfg.kCap();
    const S_ctx = cfg.ctx_per_row;
    const T_tgt = cfg.tgt_per_ctx;
    const P = B * S_ctx * T_tgt; // (context, target) pairs per micro-batch
    const R_train = B * @min(S_ctx, 4); // decoder rows per micro-batch: first 4 contexts per window (kernel DEC_S)
    const R_dec = @max(R_train, 64); // decoder row capacity (eval uses up to 64 rows per call)

    // Sweep configuration must fit the window (phase 1: horizons stay inside one window, D9).
    if (cfg.ctx_lo > cfg.ctx_hi or cfg.ctx_hi + cfg.n_min >= L or cfg.n_min < 1 or cfg.n_max < cfg.n_min) {
        std.debug.print("[config] invalid sweep: ctx=[{d},{d}] n=[{d},{d}] L={d}\n", .{ cfg.ctx_lo, cfg.ctx_hi, cfg.n_min, cfg.n_max, L });
        return error.InvalidSweepConfig;
    }
    if (cfg.dec_span != SD.SPAN) {
        std.debug.print("[config] dec_span={d} but the decoder is built for {d} bytes; using {d}\n", .{ cfg.dec_span, SD.SPAN, SD.SPAN });
    }

    const compute_stream = cuda.createStream();
    defer cuda.destroyStream(compute_stream);
    const copy_stream = cuda.createStream();
    defer cuda.destroyStream(copy_stream);
    const cublas = cuda.jepa_cublas_create();
    defer cuda.jepa_cublas_destroy(cublas);

    var model = try tape.JepaFullModel.init(allocator, cfg, compute_stream);
    defer model.deinit(allocator);

    var sdec = try SD.init(allocator, R_dec, D, cfg.use_bf16, compute_stream);
    defer sdec.deinit(allocator);

    const actual_jepa_m = @as(f64, @floatFromInt(model.weightFloats())) / 1e6;
    const actual_dec_m = @as(f64, @floatFromInt(sdec.weightFloats())) / 1e6;

    std.debug.print(
        \\================================================================================
        \\  Zig+CUDA v6: swept prefix-inclusive Byte-JEPA + state-only decoder (DESIGN.md)
        \\  JEPA: {d:.2}M params (2L byte + 16L 3:1 hybrid) | EMA target tau={d:.4}
        \\  Pairs: {d} ctx/row in [{d},{d}] B x {d} targets, n log-uniform in [{d},{d}] B | loss 1-cos(LN)
        \\  Decoder: {d:.2}M params, y_hat(t+{d}) only -> {d} bytes | dec_grad_weight={d:.3}
        \\  Seq={d}B | bs={d}x{d}
        \\================================================================================
        \\
    , .{
        actual_jepa_m,   cfg.ema_decay, S_ctx, cfg.ctx_lo, cfg.ctx_hi, T_tgt, cfg.n_min, cfg.n_max,
        actual_dec_m,    SD.SPAN,       SD.SPAN, cfg.dec_grad_weight,
        L,               B,             cfg.grad_accum,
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

    var io_arena = cuda.DeviceArena.initGrowable(); // exact size
    defer io_arena.deinit();
    if (Diag.dir) |dd| {
        std.fs.cwd().makePath(dd) catch |e| std.debug.panic("[diag] cannot create {s}: {}", .{ dd, e });
        Diag.B = B;
        Diag.L = L;
        Diag.K = K_cap;
        Diag.D = D;
        Diag.Db = D_b;
        Diag.stream = compute_stream;
        const need = @max(@max(model.w_arena.offset, model.g_arena.offset), @max(B * L * D_b * 4, @max(B * K_cap * D * 4, P * D * 4)));
        Diag.host = try allocator.alloc(u8, need);
        diagWriteMap(&model);
        tape.diag_hook = &diagHook;
        std.debug.print("[diag] dumping to {s}: activations every {d} steps, weights every {d}\n", .{ dd, Diag.every, Diag.w_every });
    }

    var h_bytes = [2]cuda.PinnedBytes{ cuda.PinnedBytes.init(B * L), cuda.PinnedBytes.init(B * L) };
    defer h_bytes[0].deinit();
    defer h_bytes[1].deinit();
    var h_val_bytes = cuda.PinnedBytes.init(B * L);
    defer h_val_bytes.deinit();
    const h_counts = try allocator.alloc(i32, B);
    defer allocator.free(h_counts);
    const h_raw_counts = try allocator.alloc(i32, B);
    defer allocator.free(h_raw_counts);

    const d_bytes = [2][*]u8{ io_arena.alloc(u8, B * L), io_arena.alloc(u8, B * L) };
    // Held-out eval has its own device buffers, so it never overwrites the prefetched training batch.
    const d_val_bytes = io_arena.alloc(u8, B * L);
    const d_splice_bytes = io_arena.alloc(u8, B * L);

    const ob = EncBufs.init(&io_arena, B, L, K_cap, D_b, D); // online
    const eb = EncBufs.init(&io_arena, B, L, K_cap, D_b, D); // EMA target, full window (D1)

    // Online backward buffers
    const d_dh_byte = io_arena.alloc(f32, B * L * D_b);
    const d_dh_router_tmp = io_arena.alloc(f32, B * L * D_b);
    const d_drq = io_arena.alloc(f32, B * L * D_b);
    const d_drk = io_arena.alloc(f32, B * L * D_b);
    const d_dprobs = io_arena.alloc(f32, B * L);
    const d_dpacked = io_arena.alloc(f32, B * K_cap * D_b);
    const d_dh_online = io_arena.alloc(f32, B * K_cap * D);

    // Pair sampling (D8) and the D14 loss
    const d_sepcnt = io_arena.alloc(i32, B * L);
    const pr = PairBufs{
        .ctx_row = io_arena.alloc(i32, P),
        .tgt_row = io_arena.alloc(i32, P),
        .copy_row = io_arena.alloc(i32, P),
        .copy_valid = io_arena.alloc(u8, P),
        .n = io_arena.alloc(f32, P),
        .valid = io_arena.alloc(u8, P),
        .c_row = io_arena.alloc(i32, R_dec),
        .c_b = io_arena.alloc(i32, R_dec),
        .c_end = io_arena.alloc(i32, R_dec),
        .c_span = io_arena.alloc(i32, R_dec),
        .c_valid = io_arena.alloc(u8, R_dec),
        .valid_count = io_arena.alloc(f32, 1),
    };
    const pb_main = PredBufs.init(&io_arena, P, D, d_ff);
    const pb_dec = PredBufs.init(&io_arena, R_dec, D, d_ff);
    const d_y_tgt = io_arena.alloc(f32, P * D);
    const d_y_copy = io_arena.alloc(f32, P * D);
    const d_dpred = io_arena.alloc(f32, P * D);
    const d_jstats = io_arena.alloc(f32, 10);
    const d_vic = io_arena.alloc(f32, 4); // [var sum, cov sum, n, 1/(n-1)] over the step's micro-batches
    const d_vic_scratch = io_arena.alloc(f32, B * K_cap * D + D * D + D);
    // VICReg runs on the gain-free normalized state x_hat (final RMSNorm without its weight): on h_out the std>=1
    // hinge can only be met by growing final_norm.w (each row's RMS equals the gain), a standing pull on the gain.
    const d_xhat = io_arena.alloc(f32, B * K_cap * D);      // x_hat, then reused as scratch in the backward
    const d_xhat_grad = io_arena.alloc(f32, B * K_cap * D);
    const d_xhat_inv = io_arena.alloc(f32, B * K_cap);
    const d_ones = io_arena.alloc(f32, D);
    const d_dummy_dw = io_arena.alloc(f32, D);
    {
        const h_ones = try allocator.alloc(f32, D);
        defer allocator.free(h_ones);
        for (h_ones) |*v| v.* = 1.0;
        cuda.memcpyH2D(d_ones, h_ones.ptr, D * @sizeOf(f32), compute_stream);
    }
    const d_cstats = io_arena.alloc(f32, 10);
    const d_n_dec = io_arena.alloc(f32, R_dec); // every decoder row predicts at n = SPAN
    const d_dec_tgt = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_dec_mask = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_dyhat = io_arena.alloc(f32, R_dec * D);
    const d_gen_bytes = io_arena.alloc(u8, L);
    {
        const h_n = try allocator.alloc(f32, R_dec);
        defer allocator.free(h_n);
        for (h_n) |*v| v.* = @floatFromInt(SD.SPAN);
        cuda.memcpyH2D(d_n_dec, h_n.ptr, R_dec * @sizeOf(f32), compute_stream);
        cuda.sync(compute_stream);
    }

    const d_ratio_loss = io_arena.alloc(f32, 1);
    const d_ratio_scratch = io_arena.alloc(f32, 2);
    const d_grad_norm_sq = io_arena.alloc(f32, 1);
    const d_nonfinite = io_arena.alloc(i32, 1);

    const max_dim = @max(3 * D, d_ff);
    const muon_scratch_len = 6 * max_dim * max_dim + 1024;
    const d_scratch = io_arena.alloc(f32, muon_scratch_len);

    // Host buffers for eval-time detection metrics
    const h_states_a = try allocator.alloc(f32, B * K_cap * D);
    defer allocator.free(h_states_a);
    const h_states_b = try allocator.alloc(f32, B * K_cap * D);
    defer allocator.free(h_states_b);
    const h_ends_a = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_ends_a);
    const h_ends_b = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_ends_b);
    const h_counts_a = try allocator.alloc(i32, B);
    defer allocator.free(h_counts_a);
    const h_counts_b = try allocator.alloc(i32, B);
    defer allocator.free(h_counts_b);
    const h_on_ends = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_on_ends);
    const h_on_counts = try allocator.alloc(i32, B);
    defer allocator.free(h_on_counts);
    const h_splice = try allocator.alloc(u8, B * L);
    defer allocator.free(h_splice);
    const h_logits = try allocator.alloc(f32, SD.SPAN * 256);
    defer allocator.free(h_logits);
    // Rows for generation-style bpb (one per online chunk)
    const h_vr_row = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_vr_row);
    const h_vr_b = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_vr_b);
    const h_vr_end = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_vr_end);
    const h_vr_span = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_vr_span);
    const h_vr_valid = try allocator.alloc(u8, B * K_cap);
    defer allocator.free(h_vr_valid);

    // Exact resumability
    var start_step: usize = 0;
    var dec_start_step: usize = 0;
    const w_ptr: [*]f32 = @ptrCast(@alignCast(model.w_arena.base));
    const o_ptr: [*]f32 = @ptrCast(@alignCast(model.o_arena.base));
    const dw_ptr: [*]f32 = @ptrCast(@alignCast(sdec.w_arena.base));
    const do_ptr: [*]f32 = @ptrCast(@alignCast(sdec.o_arena.base));
    const DEC_CKPT = "state_dec"; // new name: the old hnet_dec_v53 format is a different network and is never loaded

    if (cli.stage != .bench and cli.stage != .profile) {
        if (cli.resume_path) |rp| {
            const hdr = try ckpt_mod.loadIntoDevice(allocator, rp, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream);
            start_step = @intCast(hdr.step);
            if (cfg.use_bf16) model.syncAllBf16(compute_stream);
            const rp_dir = std.fs.path.dirname(rp) orelse ".";
            try restoreEma(allocator, &model, &.{ rp_dir, cli.ckpt_dir }, hdr.step, compute_stream);
            if (train_ds) |*ds| ds.setRngState(hdr.rng_state);
        } else if (cli.auto_resume) {
            const local_latest = try std.fmt.allocPrint(allocator, "{s}/jepa_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(local_latest);
            if (ckpt_mod.loadIntoDevice(allocator, local_latest, w_ptr, model.weightFloats(), o_ptr, model.optFloats(), compute_stream)) |hdr| {
                start_step = @intCast(hdr.step);
                if (cfg.use_bf16) model.syncAllBf16(compute_stream);
                try restoreEma(allocator, &model, &.{cli.ckpt_dir}, hdr.step, compute_stream);
                if (train_ds) |*ds| ds.setRngState(hdr.rng_state);
            } else |_| {}
        }
        if (cli.resume_path != null or cli.auto_resume) {
            const dec_latest = try std.fmt.allocPrint(allocator, "{s}/" ++ DEC_CKPT ++ "_latest.bin", .{cli.ckpt_dir});
            defer allocator.free(dec_latest);
            if (ckpt_mod.loadIntoDevice(allocator, dec_latest, dw_ptr, sdec.weightFloats(), do_ptr, sdec.optFloats(), compute_stream)) |dhdr| {
                dec_start_step = @intCast(dhdr.step);
                if (cfg.use_bf16) sdec.syncAllBf16(compute_stream);
                std.debug.print("[state-dec] Resumed {s} from dec_step={d}\n", .{ dec_latest, dec_start_step });
            } else |_| {
                std.debug.print("[state-dec] Starting a fresh state-only decoder\n", .{});
            }
        }
    }

    const mem = cuda.memInfo();
    std.debug.print("[gpu] {d:.2}M JEPA + {d:.2}M decoder ready | VRAM={d:.2}/{d:.2} GB | start_step={d}\n", .{
        actual_jepa_m, actual_dec_m, mem.used_gb, mem.total_gb, start_step,
    });

    const total_steps = if (cli.stage == .bench) @min(cfg.steps, 20) else cfg.steps;
    std.debug.print("\n=== Training: swept JEPA targets + state-only decoder ({d} steps) ===\n", .{total_steps});

    var prng = std.Random.Xoshiro256.init(1337 + start_step);
    const rand = prng.random();
    if (train_ds) |*ds| ds.sampleBatch(h_bytes[0].slice, B, L) else for (h_bytes[0].slice) |*v| v.* = rand.int(u8);
    cuda.memcpyH2D(d_bytes[0], h_bytes[0].slice.ptr, B * L, copy_stream);
    cuda.sync(copy_stream);

    var timer = try std.time.Timer.start();
    var log_buf: [8192]u8 = undefined;
    var last_val_bpb: f32 = 0.0;
    var buf_idx: usize = 0;

    // Per-phase GPU timing (perf/gpu_ms_*), recorded on metric steps only. Events only mark the stream: no syncs added.
    const MAX_TIMED_MICRO = 64;
    const N_PH = 5; // ema, online, jepa (pairs+predictor+loss), dec, bwd
    var ph_ev: [MAX_TIMED_MICRO][N_PH + 1]cuda.Event = undefined;
    for (&ph_ev) |*row| for (row) |*e| {
        e.* = cuda.eventCreate();
    };
    defer for (ph_ev) |row| for (row) |e| cuda.eventDestroy(e);
    const opt_ev = [2]cuda.Event{ cuda.eventCreate(), cuda.eventCreate() };
    defer for (opt_ev) |e| cuda.eventDestroy(e);

    for (start_step..total_steps) |step| {
        if (step % 25 == 0) {
            if (train_ds) |*ds| ds.refreshIfGrown(allocator);
        }

        model.zeroGrads(compute_stream);
        sdec.zeroGrads(compute_stream);
        cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_vic, 4 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_cstats, 10 * @sizeOf(f32), compute_stream);
        const micro_scale: f32 = 1.0 / @as(f32, @floatFromInt(cfg.grad_accum));
        const dec_age = dec_start_step + (step - start_step);
        const dec_gw = cfg.dec_grad_weight; // D11: no ramp, no clamp
        var dec_nats: f64 = 0.0;
        var dec_bytes: f64 = 0.0;
        var trunc_online: usize = 0;
        var trunc_target: usize = 0;
        var router_micro: usize = 0;

        const collect_metrics = ((step + 1) == 1 or (step + 1) % cfg.log_interval == 0 or (step + 1) == total_steps);

        for (0..cfg.grad_accum) |micro_i| {
            const timed = collect_metrics and micro_i < MAX_TIMED_MICRO;
            const cur = buf_idx & 1;
            const nxt = cur ^ 1;
            buf_idx += 1;

            if (train_ds) |*ds| ds.sampleBatch(h_bytes[nxt].slice, B, L) else for (h_bytes[nxt].slice) |*v| v.* = rand.int(u8);
            cuda.memcpyH2D(d_bytes[nxt], h_bytes[nxt].slice.ptr, B * L, copy_stream);

            // --- A. EMA targets: one causal pass over the whole window (D1, D8). Forward only. ---
            if (timed) cuda.eventRecord(ph_ev[micro_i][0], compute_stream);
            const diag_now = Diag.dir != null and micro_i == 0 and ((step + 1) == 1 or (step + 1) % Diag.every == 0);
            Diag.active = diag_now;
            Diag.step = step + 1;
            encodeEma(&model, cublas, compute_stream, d_bytes[cur], B, L, K_cap, eb);
            if (timed) cuda.eventRecord(ph_ev[micro_i][1], compute_stream);

            // --- B. Online context encoder (activations saved for backward). ---
            const d_h_byte = encodeOnline(&model, cublas, compute_stream, d_bytes[cur], B, L, K_cap, ob, true);
            Diag.active = false;
            if (timed) cuda.eventRecord(ph_ev[micro_i][2], compute_stream);
            if (collect_metrics) {
                cuda.memcpyD2H(h_raw_counts.ptr, ob.raw_counts, B * @sizeOf(i32), compute_stream);
                cuda.sync(compute_stream);
                for (h_raw_counts[0..B]) |c| trunc_online += @intFromBool(c > @as(i32, @intCast(K_cap)));
                cuda.memcpyD2H(h_raw_counts.ptr, eb.raw_counts, B * @sizeOf(i32), compute_stream);
                cuda.sync(compute_stream);
                for (h_raw_counts[0..B]) |c| trunc_target += @intFromBool(c > @as(i32, @intCast(K_cap)));
                router_micro += 1;
            }
            cuda.jepa_router_ratio_loss_bwd(
                compute_stream, ob.probs, ob.bmask, d_dprobs, d_ratio_loss, d_ratio_scratch,
                @intCast(B), @intCast(L), cfg.target_compression, cfg.ratio_loss_weight * micro_scale,
            );

            // --- C. Swept pairs (D8/P5/D10): contexts at online chunk ends, targets at EMA chunk ends >= t + n. ---
            samplePairs(compute_stream, cfg, d_bytes[cur], d_sepcnt, ob, eb, pr, B, K_cap, L, rand.int(u32));
            cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.ctx_row, pr.valid, pb_main.ctx, @intCast(P), @intCast(D));
            predictorFwd(&model, cublas, compute_stream, pb_main, pr.n, P);
            cuda.jepa_gather_rows(compute_stream, eb.h_out, pr.tgt_row, pr.valid, d_y_tgt, @intCast(P), @intCast(D));
            // D14: 1 - cos(LN(y_hat), LN(y)), mean over valid pairs, times micro_scale.
            cuda.jepa_ln_cos_loss(compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, d_dpred, d_jstats, pr.valid_count, micro_scale, @intCast(P), @intCast(D));
            if (collect_metrics) {
                // Copy baseline: how well y(t) itself would score as the prediction of y(t+n). Metrics only.
                cuda.jepa_gather_rows(compute_stream, eb.h_out, pr.copy_row, pr.copy_valid, d_y_copy, @intCast(P), @intCast(D));
                cuda.jepa_ln_cos_loss(compute_stream, d_y_copy, d_y_tgt, pr.copy_valid, pr.n, null, d_cstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            }
            if (diag_now) {
                diagRaw("bytes.u8", d_bytes[cur], B * L);
                diagRows(f32, "O_state.f32", ob.h_out, B, K_cap, Diag.CHUNK_STRIDE, D);
                diagRows(f32, "E_state.f32", eb.h_out, B, K_cap, Diag.CHUNK_STRIDE, D);
                diagRaw("O_valid.u8", ob.valid, B * K_cap);
                diagRaw("E_valid.u8", eb.valid, B * K_cap);
                diagRaw("O_ends.i32", ob.ends, B * K_cap * 4);
                diagRaw("E_ends.i32", eb.ends, B * K_cap * 4);
                diagRaw("pred.f32", pb_main.out, P * D * 4);
                diagRaw("ytgt.f32", d_y_tgt, P * D * 4);
                diagRaw("ycopy.f32", d_y_copy, P * D * 4);
                diagRaw("pair_valid.u8", pr.valid, P);
                diagRaw("pair_copy_valid.u8", pr.copy_valid, P);
                diagRaw("pair_n.f32", pr.n, P * 4);
                diagRaw("pair_ctx_row.i32", pr.ctx_row, P * 4);
                diagRaw("pair_tgt_row.i32", pr.tgt_row, P * 4);
                diagRaw("dpred.f32", d_dpred, P * D * 4);
            }
            predictorBwd(&model, cublas, compute_stream, pb_main, d_dpred, P, 1.0);
            cuda.memsetZero(d_dh_online, B * K_cap * D * @sizeOf(f32), compute_stream);
            cuda.jepa_scatter_add_rows(compute_stream, pb_main.d_ctx, pr.ctx_row, pr.valid, d_dh_online, @intCast(P), @intCast(D), 1.0);
            // D13 (revised): VICReg variance + covariance on every valid online state s(t) of the micro-batch.
            model.finalXhat(compute_stream, d_ones, d_xhat, d_xhat_inv, B, K_cap);
            cuda.memsetZero(d_xhat_grad, B * K_cap * D * @sizeOf(f32), compute_stream);
            cuda.jepa_vicreg_masked(cublas, compute_stream, d_xhat, ob.valid, d_xhat_grad, d_vic, d_vic_scratch, @intCast(B * K_cap), @intCast(D), cfg.vicreg_var_weight * micro_scale, cfg.vicreg_cov_weight * micro_scale);

            if (timed) cuda.eventRecord(ph_ev[micro_i][3], compute_stream);

            // --- D. State-only decoder (D5): y_hat(t + SPAN) -> the SPAN bytes after t, every byte scored (D12). ---
            cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(R_train), @intCast(D));
            predictorFwd(&model, cublas, compute_stream, pb_dec, d_n_dec, R_train);
            cuda.jepa_gather_span_bytes(compute_stream, d_bytes[cur], pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(R_train), @intCast(L), @intCast(SD.SPAN));
            const want_dy = dec_gw > 0.0;
            const dres = sdec.trainStep(cublas, compute_stream, pb_dec.out, d_dec_tgt, d_dec_mask, R_train, micro_scale, collect_metrics, if (want_dy) d_dyhat else null);
            if (collect_metrics) {
                dec_nats += dres.nats;
                dec_bytes += dres.count;
            }
            if (want_dy) {
                // D11: the decoder's gradient reaches the predictor and encoder only through this knob.
                predictorBwd(&model, cublas, compute_stream, pb_dec, d_dyhat, R_train, dec_gw);
                cuda.jepa_scatter_add_rows(compute_stream, pb_dec.d_ctx, pr.c_row, pr.c_valid, d_dh_online, @intCast(R_train), @intCast(D), 1.0);
            }

            if (timed) cuda.eventRecord(ph_ev[micro_i][4], compute_stream);

            // --- E. Backward through the online backbone, router and byte front-end (no target backward). ---
            model.backwardBackboneOnline(cublas, compute_stream, ob.valid, d_dh_online, ob.inv_rms, B, K_cap, d_xhat_grad, d_ones, d_dummy_dw, d_xhat);
            model.chunk_proj.bwd(cublas, compute_stream, ob.packed_h, d_dh_online, d_dpacked, model.wk.x_bf16, model.wk.dy_bf16, B * K_cap, cfg.use_bf16);
            cuda.jepa_hnet_pack_bwd(compute_stream, d_dpacked, ob.ends, ob.valid, d_dh_byte, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
            cuda.jepa_cosine_router_bwd(compute_stream, d_dprobs, ob.rq, ob.rk, d_drq, d_drk, @intCast(B), @intCast(L), @intCast(D_b));
            model.router_q.bwd(cublas, compute_stream, d_h_byte, d_drq, d_dh_router_tmp, model.byte_sc.x_bf16, model.byte_sc.dy_bf16, B * L, cfg.use_bf16);
            cuda.jepa_add_inplace(compute_stream, d_dh_byte, d_dh_router_tmp, @intCast(B * L * D_b));
            model.router_k.bwd(cublas, compute_stream, d_h_byte, d_drk, d_dh_router_tmp, model.byte_sc.x_bf16, model.byte_sc.dy_bf16, B * L, cfg.use_bf16);
            cuda.jepa_add_inplace(compute_stream, d_dh_byte, d_dh_router_tmp, @intCast(B * L * D_b));
            model.backwardByteFrontEnd(cublas, compute_stream, d_bytes[cur], d_dh_byte, B, L);
            if (timed) cuda.eventRecord(ph_ev[micro_i][5], compute_stream);
            cuda.sync(copy_stream);
        }

        // --- F. NaN-guarded clip + Muon/AdamW + EMA target update; decoder step ---
        const step1 = step + 1;
        const lr_muon = cfg.scheduledLr(step, cfg.muon_lr, total_steps) * lr_mult;
        const lr_adamw = cfg.scheduledLr(step, cfg.adamw_lr, total_steps) * lr_mult;
        const mom = cfg_mod.ModelConfig.muonMomentum(step);
        const diag_w = Diag.dir != null and ((step + 1) == 1 or (step + 1) % Diag.w_every == 0);
        if (diag_w) {
            Diag.step = step + 1;
            diagRaw("w.bin", model.w_arena.base, model.w_arena.offset);
            diagRaw("ema.bin", model.ema_w_arena.base, model.w_arena.offset);
            diagRaw("g.bin", model.g_arena.base, model.g_arena.offset);
        }
        if (collect_metrics) cuda.eventRecord(opt_ev[0], compute_stream);
        // EMA warm-up (TF ExponentialMovingAverage num_updates form): decay = min(ema_decay, (1+step)/(10+step)).
        // With a fixed 0.992 the EMA byte front-end lagged the online one for ~250 steps at startup, so the target
        // router (same weights, stale inputs) over-chunked and every target window was truncated at K_cap (run v6).
        const s_f: f32 = @floatFromInt(step1);
        const ema_decay_now: f32 = @min(cfg.ema_decay, (1.0 + s_f) / (10.0 + s_f));
        const jepa_ok = model.clipAndStepAll(cublas, compute_stream, d_grad_norm_sq, d_nonfinite, d_scratch, lr_muon, lr_adamw, mom, step1, ema_decay_now, cfg.pred_lr_mult);
        const dec_lr_m = SD.scheduledLr(dec_age, 0.005);
        const dec_lr_a = SD.scheduledLr(dec_age, 4e-4);
        const dec_ok = sdec.clipAndStepAll(cublas, compute_stream, d_scratch, dec_lr_m, dec_lr_a, mom, cfg.weight_decay, dec_age + 1, 1.0);
        if (collect_metrics) cuda.eventRecord(opt_ev[1], compute_stream);
        if (diag_w) {
            diagRaw("wpost.bin", model.w_arena.base, model.w_arena.offset);
            diagRaw("emapost.bin", model.ema_w_arena.base, model.w_arena.offset);
        }

        var force_save = false;
        // Snapshot the values this step trained with, before a hot-swap can change them.
        const used_cfg = cfg;
        const used_lr_mult = lr_mult;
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
            const js = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            const cs = LossStats.fromRaw(readStats10(d_cstats, compute_stream));
            var gap: [N_BUCKETS]f32 = undefined;
            for (0..N_BUCKETS) |i| gap[i] = if (js.bucket_n[i] > 0 and cs.bucket_n[i] > 0) cs.bucket[i] - js.bucket[i] else 0;
            const pairs_valid_frac = js.count / @as(f32, @floatFromInt(P * cfg.grad_accum));
            var h_vic: [4]f32 = undefined;
            cuda.memcpyD2H(&h_vic, d_vic, 4 * @sizeOf(f32), compute_stream);
            cuda.sync(compute_stream);
            const vic_var = h_vic[0] / @as(f32, @floatFromInt(cfg.grad_accum));
            const vic_cov = h_vic[1] / @as(f32, @floatFromInt(cfg.grad_accum));
            const dec_bpb: f32 = if (dec_bytes > 0) @floatCast(dec_nats / dec_bytes / std.math.ln2) else 0;

            var h_rat: f32 = 0;
            var gn2: f32 = 0;
            var nf: i32 = 0;
            cuda.memcpyD2H(&h_rat, d_ratio_loss, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&gn2, d_grad_norm_sq, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&nf, d_nonfinite, @sizeOf(i32), compute_stream);
            // raw_counts: chunks the router emitted before the K_cap clamp (counts is clamped -> hid overflow).
            cuda.memcpyD2H(h_counts.ptr, ob.raw_counts, B * @sizeOf(i32), compute_stream);
            cuda.sync(compute_stream);

            var sum_c: f64 = 0.0;
            for (h_counts) |c| sum_c += @floatFromInt(c);
            const mean_chunks = @max(1.0, sum_c / @as(f64, @floatFromInt(B)));
            const comp_ratio = @as(f64, @floatFromInt(L)) / mean_chunks;

            // GPU time per phase, summed over this step's micro-batches (the stream is synced above).
            cuda.sync(compute_stream);
            var gpu_ms = [_]f32{0} ** N_PH;
            for (0..@min(cfg.grad_accum, MAX_TIMED_MICRO)) |m| {
                for (0..N_PH) |ph| gpu_ms[ph] += cuda.eventMs(ph_ev[m][ph], ph_ev[m][ph + 1]);
            }
            const gpu_ms_opt = cuda.eventMs(opt_ev[0], opt_ev[1]);
            var gpu_ms_total: f32 = gpu_ms_opt;
            for (gpu_ms) |v| gpu_ms_total += v;
            std.debug.print("[perf] gpu ms/step: ema {d:.0} | online fwd {d:.0} | jepa {d:.0} | decoder {d:.0} | backward {d:.0} | optim {d:.0} | total {d:.0} (attn={s})\n", .{
                gpu_ms[0], gpu_ms[1], gpu_ms[2], gpu_ms[3], gpu_ms[4], gpu_ms_opt, gpu_ms_total, if (tape.attn_use_ref) "ref" else "gemm",
            });

            const elapsed_ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
            const done_steps = step1 - start_step;
            const ms_step = elapsed_ms / @as(f64, @floatFromInt(done_steps));
            const mb_s = (@as(f64, @floatFromInt(done_steps * B * cfg.grad_accum * L)) / 1e6) / (elapsed_ms / 1e3);
            const mi = cuda.memInfo();
            const ds_mb = if (train_ds) |ds| ds.sizeMB() else 0.0;
            const n_micro = @max(1, router_micro);
            const trunc_frac_online = @as(f32, @floatFromInt(trunc_online)) / @as(f32, @floatFromInt(n_micro * B));
            const trunc_frac_target = @as(f32, @floatFromInt(trunc_target)) / @as(f32, @floatFromInt(n_micro * B));

            std.debug.print(
                "[JEPA] step {d:5}/{d} | loss={d:.4} (n128 {d:.3} n256 {d:.3} n512 {d:.3} n1k {d:.3}) copy={d:.4} gap(n128/n512)={d:.3}/{d:.3} pairs={d:.2} vic(var/cov)={d:.3}/{d:.4} | decBpb={d:.3} gw={d:.2} | comp={d:.2}B/c trunc(on/tg)={d:.3}/{d:.3} | gn={d:.2} nf={d} lr={d:.5} | {d:.0}ms/st VRAM={d:.2}GB\n",
                .{ step1, total_steps, js.mean, js.bucket[0], js.bucket[1], js.bucket[2], js.bucket[3], cs.mean, gap[0], gap[2], pairs_valid_frac, vic_var, vic_cov, dec_bpb, used_cfg.dec_grad_weight, comp_ratio, trunc_frac_online, trunc_frac_target, @sqrt(gn2), nf, lr_muon, ms_step, mi.used_gb },
            );

            // std.fmt allows at most 32 arguments per call: the line is written in three parts.
            var len: usize = 0;
            const p1 = std.fmt.bufPrint(
                log_buf[len..],
                "{{\"step\":{d},\"loss/jepa\":{d:.6},\"loss/jepa_n128\":{d:.6},\"loss/jepa_n256\":{d:.6},\"loss/jepa_n512\":{d:.6},\"loss/jepa_n1024\":{d:.6},\"diag/copy_loss\":{d:.6},\"diag/copy_n128\":{d:.6},\"diag/copy_n256\":{d:.6},\"diag/copy_n512\":{d:.6},\"diag/copy_n1024\":{d:.6},\"diag/gap_n128\":{d:.6},\"diag/gap_n256\":{d:.6},\"diag/gap_n512\":{d:.6},\"diag/gap_n1024\":{d:.6},\"diag/pairs_valid_frac\":{d:.4},\"dec/bpb_train\":{d:.4}",
                .{ step1, js.mean, js.bucket[0], js.bucket[1], js.bucket[2], js.bucket[3], cs.mean, cs.bucket[0], cs.bucket[1], cs.bucket[2], cs.bucket[3], gap[0], gap[1], gap[2], gap[3], pairs_valid_frac, dec_bpb },
            ) catch "";
            len += p1.len;
            const p2 = std.fmt.bufPrint(
                log_buf[len..],
                ",\"loss/ratio\":{d:.6},\"router/compression_ratio\":{d:.3},\"router/trunc_frac_online\":{d:.4},\"router/trunc_frac_target\":{d:.4},\"opt/grad_norm\":{d:.4},\"opt/nonfinite\":{d},\"opt/jepa_step_ok\":{d},\"opt/dec_step_ok\":{d},\"opt/lr_muon\":{d:.6},\"data/stream_mb\":{d:.1},\"perf/ms_per_step\":{d:.2},\"perf/mb_per_sec\":{d:.3},\"sys/vram_used_gb\":{d:.2}",
                .{ h_rat, comp_ratio, trunc_frac_online, trunc_frac_target, @sqrt(gn2), nf, @intFromBool(jepa_ok), @intFromBool(dec_ok), lr_muon, ds_mb, ms_step, mb_s, mi.used_gb },
            ) catch "";
            len += p2.len;
            const p3 = std.fmt.bufPrint(
                log_buf[len..],
                ",\"cfg/dec_grad_weight\":{d:.5},\"cfg/ema_decay\":{d:.6},\"cfg/ratio_loss_weight\":{d:.5},\"cfg/lr_mult\":{d:.5},\"perf/gpu_ms_ema\":{d:.2},\"perf/gpu_ms_online\":{d:.2},\"perf/gpu_ms_jepa\":{d:.2},\"perf/gpu_ms_dec\":{d:.2},\"perf/gpu_ms_bwd\":{d:.2},\"perf/gpu_ms_optim\":{d:.2},\"perf/gpu_ms_total\":{d:.2},\"cfg/attn_ref\":{d},\"loss/vic_var\":{d:.6},\"loss/vic_cov\":{d:.6},\"cfg/vicreg_var_weight\":{d:.4},\"cfg/vicreg_cov_weight\":{d:.4},\"cfg/pred_lr_mult\":{d:.3}}}\n",
                .{ used_cfg.dec_grad_weight, ema_decay_now, used_cfg.ratio_loss_weight, used_lr_mult, gpu_ms[0], gpu_ms[1], gpu_ms[2], gpu_ms[3], gpu_ms[4], gpu_ms_opt, gpu_ms_total, @intFromBool(tape.attn_use_ref), vic_var, vic_cov, used_cfg.vicreg_var_weight, used_cfg.vicreg_cov_weight, used_cfg.pred_lr_mult },
            ) catch "";
            len += p3.len;
            if (p1.len > 0 and p2.len > 0 and p3.len > 0) appendMetricLine(cli.metrics_jsonl, log_buf[0..len]);
        }

        // ---------------------------------------------------------------------------------------------------
        // Held-out evaluation: D15 bpb, forecast gain (§5), D14 loss vs copy, collapse and sensitivity detectors
        // ---------------------------------------------------------------------------------------------------
        if (val_ds != null and (step1 % cfg.eval_interval == 0 or step1 == total_steps)) {
            val_ds.?.sampleDeterministicBatch(h_val_bytes.slice, 0, B, L);
            cuda.memcpyH2D(d_val_bytes, h_val_bytes.slice.ptr, B * L, compute_stream);

            // 1. Spliced copy: row b keeps its prefix up to `splice`, then continues with row b+1's text.
            const splice = L / 2;
            for (0..B) |b| {
                const b2 = (b + 1) % B;
                @memcpy(h_splice[b * L .. b * L + splice], h_val_bytes.slice[b * L .. b * L + splice]);
                @memcpy(h_splice[b * L + splice .. (b + 1) * L], h_val_bytes.slice[b2 * L + splice .. (b2 + 1) * L]);
            }
            cuda.memcpyH2D(d_splice_bytes, h_splice.ptr, B * L, compute_stream);
            encodeEma(&model, cublas, compute_stream, d_splice_bytes, B, L, K_cap, eb);
            cuda.memcpyD2H(h_states_b.ptr, eb.h_out, B * K_cap * D * @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(h_ends_b.ptr, eb.ends, B * K_cap * @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(h_counts_b.ptr, eb.counts, B * @sizeOf(i32), compute_stream);

            // 2. EMA targets of the real val windows (kept on device for the val loss below).
            encodeEma(&model, cublas, compute_stream, d_val_bytes, B, L, K_cap, eb);
            cuda.memcpyD2H(h_states_a.ptr, eb.h_out, B * K_cap * D * @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(h_ends_a.ptr, eb.ends, B * K_cap * @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(h_counts_a.ptr, eb.counts, B * @sizeOf(i32), compute_stream);
            cuda.sync(compute_stream);

            const coll = try collapseStats(allocator, h_states_a, h_ends_a, h_counts_a, B, K_cap, D, L);
            const q = splice / 8;
            const sens = sensitivityStats(h_states_a, h_states_b, h_ends_a, h_counts_a, h_ends_b, h_counts_b, B, K_cap, D, splice, .{ q, 2 * q, 4 * q, 7 * q }, L);

            // 3. Online contexts on the val windows.
            _ = encodeOnline(&model, cublas, compute_stream, d_val_bytes, B, L, K_cap, ob, false);

            // 4. D14 loss and copy baseline on val pairs (fixed seed, so every eval scores the same pairs).
            cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
            cuda.memsetZero(d_cstats, 10 * @sizeOf(f32), compute_stream);
            samplePairs(compute_stream, cfg, d_val_bytes, d_sepcnt, ob, eb, pr, B, K_cap, L, 0x5EED5EED);
            cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.ctx_row, pr.valid, pb_main.ctx, @intCast(P), @intCast(D));
            predictorFwd(&model, cublas, compute_stream, pb_main, pr.n, P);
            cuda.jepa_gather_rows(compute_stream, eb.h_out, pr.tgt_row, pr.valid, d_y_tgt, @intCast(P), @intCast(D));
            cuda.jepa_ln_cos_loss(compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, null, d_jstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            cuda.jepa_gather_rows(compute_stream, eb.h_out, pr.copy_row, pr.copy_valid, d_y_copy, @intCast(P), @intCast(D));
            cuda.jepa_ln_cos_loss(compute_stream, d_y_copy, d_y_tgt, pr.copy_valid, pr.n, null, d_cstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            const vjs = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            const vcs = LossStats.fromRaw(readStats10(d_cstats, compute_stream));

            // 5. Decoder on the training-style 128-byte spans of the same val contexts.
            cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(R_train), @intCast(D));
            predictorFwd(&model, cublas, compute_stream, pb_dec, d_n_dec, R_train);
            cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(R_train), @intCast(L), @intCast(SD.SPAN));
            const vspan = sdec.evalRows(cublas, compute_stream, pb_dec.out, d_dec_tgt, d_dec_mask, R_train);
            const val_span_bpb: f32 = if (vspan.count > 0) vspan.nats / vspan.count / std.math.ln2 else 0;

            // 6. D15 bpb, generation-style: each chunk's bytes scored from y_hat of the state just before it.
            //    Forecast gain (§5) = bpb with a zero decoder input - bpb with y_hat.
            cuda.memcpyD2H(h_on_ends.ptr, ob.ends, B * K_cap * @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(h_on_counts.ptr, ob.counts, B * @sizeOf(i32), compute_stream);
            cuda.sync(compute_stream);
            var n_vr: usize = 0;
            var unscored: usize = 0;
            for (0..B) |b| {
                const cnt: usize = @min(K_cap, @as(usize, @intCast(@max(0, h_on_counts[b]))));
                if (cnt < 2) continue;
                for (0..cnt - 1) |k| {
                    const e: usize = @intCast(h_on_ends[b * K_cap + k]);
                    const e2: usize = @intCast(h_on_ends[b * K_cap + k + 1]);
                    if (e2 <= e) continue;
                    var span: usize = @min(e2 - e, SD.SPAN);
                    unscored += (e2 - e) - span;
                    for (1..span + 1) |j| {
                        if (h_val_bytes.slice[b * L + e + j] == DOC_SEP) {
                            span = j;
                            break;
                        }
                    }
                    h_vr_row[n_vr] = @intCast(b * K_cap + k);
                    h_vr_b[n_vr] = @intCast(b);
                    h_vr_end[n_vr] = @intCast(e);
                    h_vr_span[n_vr] = @intCast(span);
                    h_vr_valid[n_vr] = 1;
                    n_vr += 1;
                }
            }
            var bpb_nats: f64 = 0;
            var bpb_zero_nats: f64 = 0;
            var bpb_bytes: f64 = 0;
            var off: usize = 0;
            while (off < n_vr) : (off += R_dec) {
                const nr = @min(R_dec, n_vr - off);
                cuda.memcpyH2D(pr.c_row, h_vr_row.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_b, h_vr_b.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_end, h_vr_end.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_span, h_vr_span.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_valid, h_vr_valid.ptr + off, nr, compute_stream);
                cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(nr), @intCast(D));
                predictorFwd(&model, cublas, compute_stream, pb_dec, d_n_dec, nr);
                cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(nr), @intCast(L), @intCast(SD.SPAN));
                const r1 = sdec.evalRows(cublas, compute_stream, pb_dec.out, d_dec_tgt, d_dec_mask, nr);
                cuda.memsetZero(pb_dec.out, nr * D * @sizeOf(f32), compute_stream);
                const r0 = sdec.evalRows(cublas, compute_stream, pb_dec.out, d_dec_tgt, d_dec_mask, nr);
                bpb_nats += r1.nats;
                bpb_zero_nats += r0.nats;
                bpb_bytes += r1.count;
            }
            const val_bpb: f32 = if (bpb_bytes > 0) @floatCast(bpb_nats / bpb_bytes / std.math.ln2) else 0;
            const val_bpb_zero: f32 = if (bpb_bytes > 0) @floatCast(bpb_zero_nats / bpb_bytes / std.math.ln2) else 0;
            const forecast_gain = val_bpb_zero - val_bpb;
            last_val_bpb = val_bpb;

            // 7. Live generation: predict -> decode -> re-encode (O2), P4 emission rule.
            const PROMPT: usize = @min(512, cfg.ctx_lo);
            const GEN_MAX: usize = 256;
            const sample_i: usize = 7 % B;
            var gen_seq: [512 + 256]u8 = undefined;
            @memcpy(gen_seq[0..PROMPT], h_val_bytes.slice[sample_i * L .. sample_i * L + PROMPT]);
            var pos: usize = PROMPT;
            var gen_steps: usize = 0;
            gen: while (pos < PROMPT + GEN_MAX) {
                const Lc = pos;
                const Kc = @min(K_cap, Lc);
                cuda.memcpyH2D(d_gen_bytes, &gen_seq, Lc, compute_stream);
                _ = encodeOnline(&model, cublas, compute_stream, d_gen_bytes, 1, Lc, Kc, ob, false);
                var n_ch: i32 = 0;
                cuda.memcpyD2H(&n_ch, ob.counts, @sizeOf(i32), compute_stream);
                cuda.sync(compute_stream);
                if (n_ch <= 0) break;
                const nc: usize = @intCast(n_ch);
                cuda.memcpyD2H(h_on_ends.ptr, ob.ends, nc * @sizeOf(i32), compute_stream);
                cuda.sync(compute_stream);
                // Use the last *natural* chunk end: the router forces one on the final byte, which training never
                // uses as a context. Bytes after it that are already written are skipped in the decoder output.
                var kx: usize = nc - 1;
                if (nc >= 2 and h_on_ends[nc - 2] < @as(i32, @intCast(Lc - 1)) and (Lc - 1) - @as(usize, @intCast(h_on_ends[nc - 2])) < SD.SPAN) kx = nc - 2;
                const e: usize = @intCast(h_on_ends[kx]);
                const skip = (Lc - 1) - e;
                const one_row: i32 = @intCast(kx);
                const one_valid: u8 = 1;
                cuda.memcpyH2D(pr.c_row, &one_row, @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_valid, &one_valid, 1, compute_stream);
                cuda.jepa_gather_rows(compute_stream, ob.h_out, pr.c_row, pr.c_valid, pb_dec.ctx, 1, @intCast(D));
                predictorFwd(&model, cublas, compute_stream, pb_dec, d_n_dec, 1);
                sdec.forward(cublas, compute_stream, pb_dec.out, 1, false);
                cuda.memcpyD2H(h_logits.ptr, sdec.d_logits, SD.SPAN * 256 * @sizeOf(f32), compute_stream);
                cuda.sync(compute_stream);
                gen_steps += 1;
                // P4: emit the longest run with summed doubt sum(1 - p_i) <= emit_eps; always at least one byte.
                var doubt: f32 = 0;
                var emitted: usize = 0;
                var j: usize = skip;
                while (j < SD.SPAN and pos < PROMPT + GEN_MAX) : (j += 1) {
                    const lg = h_logits[j * 256 .. (j + 1) * 256];
                    var mx: f32 = -std.math.inf(f32);
                    for (lg) |v| mx = @max(mx, v);
                    var z1: f32 = 0;
                    var zt: f32 = 0;
                    for (lg) |v| {
                        z1 += @exp(v - mx);
                        zt += @exp((v - mx) / 0.7);
                    }
                    var u = rand.float(f32) * zt;
                    var pick: usize = 255;
                    for (lg, 0..) |v, i| {
                        u -= @exp((v - mx) / 0.7);
                        if (u <= 0) {
                            pick = i;
                            break;
                        }
                    }
                    const p_model = @exp(lg[pick] - mx) / z1;
                    if (emitted > 0 and doubt + (1.0 - p_model) > used_cfg.emit_eps) break;
                    doubt += 1.0 - p_model;
                    gen_seq[pos] = @intCast(pick);
                    pos += 1;
                    emitted += 1;
                    if (pick == DOC_SEP) break :gen;
                }
            }
            const gen_bytes = pos - PROMPT;
            const avg_emit = @as(f32, @floatFromInt(gen_bytes)) / @as(f32, @floatFromInt(@max(1, gen_steps)));

            std.debug.print(
                "  [VAL] step {d} | bpb={d:.4} (zero-input {d:.4}, forecast gain {d:.4}, {d:.0} bytes, {d} unscored) spanBpb={d:.4} | loss={d:.4} copy={d:.4} | tgt std min/mean={d:.4}/{d:.4} effRank={d:.1} xwinCos={d:.3} | sens={d:.3}/{d:.3}/{d:.3}/{d:.3} ref={d:.3} ratio={d:.3} preSplice={e:.2}\n",
                .{ step1, val_bpb, val_bpb_zero, forecast_gain, bpb_bytes, unscored, val_span_bpb, vjs.mean, vcs.mean, coll.std_min, coll.std_mean, coll.eff_rank, coll.xwin_cos, sens.d[0], sens.d[1], sens.d[2], sens.d[3], sens.ref, sens.ratio, sens.pre_splice_maxdiff },
            );
            std.debug.print("  [GEN] {d} bytes in {d} steps (avg {d:.1} B/step, eps={d:.2}, T=0.70)\n", .{ gen_bytes, gen_steps, avg_emit, used_cfg.emit_eps });
            printSanitizedBytes("PROMPT(end)", gen_seq[PROMPT - @min(PROMPT, 200) .. PROMPT]);
            printSanitizedBytes("TRUE NEXT  ", h_val_bytes.slice[sample_i * L + PROMPT .. sample_i * L + PROMPT + @min(GEN_MAX, L - PROMPT)]);
            printSanitizedBytes("GENERATED  ", gen_seq[PROMPT..pos]);

            var len: usize = 0;
            const v1 = std.fmt.bufPrint(
                log_buf[len..],
                "{{\"step\":{d},\"val/bpb\":{d:.5},\"val/bpb_zero\":{d:.5},\"val/forecast_gain\":{d:.5},\"val/bytes_scored\":{d:.0},\"val/bytes_unscored\":{d},\"val/span_bpb\":{d:.5},\"val/jepa_loss\":{d:.6},\"val/jepa_n128\":{d:.6},\"val/jepa_n256\":{d:.6},\"val/jepa_n512\":{d:.6},\"val/jepa_n1024\":{d:.6},\"val/copy_loss\":{d:.6},\"val/copy_n128\":{d:.6},\"val/copy_n256\":{d:.6},\"val/copy_n512\":{d:.6},\"val/copy_n1024\":{d:.6}",
                .{ step1, val_bpb, val_bpb_zero, forecast_gain, bpb_bytes, unscored, val_span_bpb, vjs.mean, vjs.bucket[0], vjs.bucket[1], vjs.bucket[2], vjs.bucket[3], vcs.mean, vcs.bucket[0], vcs.bucket[1], vcs.bucket[2], vcs.bucket[3] },
            ) catch "";
            len += v1.len;
            const v2 = std.fmt.bufPrint(
                log_buf[len..],
                ",\"collapse/tgt_std_min\":{d:.6},\"collapse/tgt_std_mean\":{d:.6},\"collapse/eff_rank\":{d:.3},\"collapse/xwin_cos\":{d:.5},\"collapse/rows\":{d},\"sens/p1\":{d:.5},\"sens/p2\":{d:.5},\"sens/p4\":{d:.5},\"sens/p7\":{d:.5},\"sens/ref\":{d:.5},\"sens/ratio\":{d:.5},\"sens/pre_splice_maxdiff\":{d:.7},\"gen/bytes\":{d},\"gen/steps\":{d},\"gen/avg_emit\":{d:.3}}}\n",
                .{ coll.std_min, coll.std_mean, coll.eff_rank, coll.xwin_cos, coll.rows, sens.d[0], sens.d[1], sens.d[2], sens.d[3], sens.ref, sens.ratio, sens.pre_splice_maxdiff, gen_bytes, gen_steps, avg_emit },
            ) catch "";
            len += v2.len;
            if (v1.len > 0 and v2.len > 0) appendMetricLine(cli.metrics_jsonl, log_buf[0..len]);
        }

        const preempted = ckpt_mod.stop_requested.load(.seq_cst);
        if (cli.stage != .bench and jepa_ok and dec_ok and (preempted or force_save or step1 % cfg.ckpt_interval == 0 or step1 == total_steps)) {
            const rng_s = if (train_ds) |ds| ds.getRngState() else .{ 0, 0, 0, 0 };
            if (preempted) std.debug.print("\n[signal] Preemption/Ctrl+C — saving JEPA + decoder checkpoints!\n", .{});
            // EMA sidecar first: the JEPA save below may block on a Drive upload during preemption.
            const ema_ptr: [*]const f32 = @ptrCast(@alignCast(model.ema_w_arena.base));
            try ckpt_mod.saveEmaSidecar(allocator, cli.ckpt_dir, step1, ema_ptr, model.weightFloats(), compute_stream);
            try ckpt_mod.saveAtomicAndBackup(
                allocator, cli.ckpt_dir, "jepa", 0, step1, D, cfg.num_layers, last_val_bpb,
                rng_s, w_ptr, model.weightFloats(), o_ptr, model.optFloats(),
                compute_stream, cli.enable_gdrive, preempted,
            );
            try ckpt_mod.saveAtomicAndBackup(
                allocator, cli.ckpt_dir, DEC_CKPT, 4, dec_age + 1, SD.D_DEC, SD.N_CHUNK_LAYERS + SD.N_BYTE_LAYERS, last_val_bpb,
                rng_s, dw_ptr, sdec.weightFloats(), do_ptr, sdec.optFloats(),
                compute_stream, cli.enable_gdrive, false,
            );
            if (preempted) return;
        }
    }
}
