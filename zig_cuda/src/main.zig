const std = @import("std");
const cfg_mod = @import("config.zig");
const cuda = @import("cuda.zig");
const data_mod = @import("data.zig");
const ckpt_mod = @import("checkpoint.zig");
const live_mod = @import("live_config.zig");
const tape = @import("model_tape.zig");
const dec_mod = @import("state_decoder.zig");
const SD = dec_mod.StateDecoder;

const CliArgs = struct {
    preset: []const u8 = "70m",
    stage: cfg_mod.TrainStage = .jepa,
    branch_test: bool = false,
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
    enc_all_qsa: bool = false,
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
        } else if (std.mem.eql(u8, arg, "--enc-all-qsa")) {
            out.enc_all_qsa = true;
        } else if (std.mem.eql(u8, arg, "--no-gdrive")) {
            out.enable_gdrive = false;
            out.pull_gdrive = false;
        } else if (std.mem.eql(u8, arg, "--branch-test")) {
            out.branch_test = true;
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
    h_out: [*]f32, // online: predictor sequence output (final_norm); EMA: the target y (enc_norm)
    inv_rms: [*]f32,
    s_out: [*]f32, // online only (D16): world state s(t) = enc_norm(x after layer enc_layers)
    s_inv: [*]f32,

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
            .s_out = a.alloc(f32, B * K * D),
            .s_inv = a.alloc(f32, B * K),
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
    diagMapValue(f, "enc_norm", m.enc_norm, m);
    diagMapValue(f, "q_emb", m.q_emb, m);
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

/// Online context encoder. When `shared_ends` is non-null (training/eval), packs chunks at the EMA router's exact
/// boundaries (eliminating online-vs-EMA boundary drift) while still computing online router probs/bmask for ratio loss.
/// Returns the byte front-end output (needed by the backward pass).
fn encodeOnline(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, bytes: [*]const u8, B: usize, L: usize, K: usize, ob: EncBufs, shared_ends: ?EncBufs, save: bool) [*]f32 {
    const cfg = model.cfg;
    const hb = model.forwardByteFrontEnd(cublas, s, bytes, B, L, save);
    model.router_q.fwd(cublas, s, hb, ob.rq, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    model.router_k.fwd(cublas, s, hb, ob.rk, model.byte_sc.x_bf16, B * L, cfg.use_bf16);
    if (shared_ends) |se| {
        cuda.jepa_hnet_route_probs_only(s, ob.rq, ob.rk, ob.probs, ob.bmask, @intCast(B), @intCast(L), @intCast(cfg.d_byte));
        cuda.memcpyD2D(ob.ends, se.ends, B * K * @sizeOf(i32), s);
        cuda.memcpyD2D(ob.valid, se.valid, B * K, s);
        cuda.memcpyD2D(ob.counts, se.counts, B * @sizeOf(i32), s);
        cuda.memcpyD2D(ob.raw_counts, se.raw_counts, B * @sizeOf(i32), s);
        cuda.jepa_hnet_pack_from_ends(s, hb, ob.ends, ob.valid, ob.packed_h, @intCast(B), @intCast(L), @intCast(cfg.d_byte), @intCast(K));
    } else {
        cuda.jepa_hnet_route_and_pack(
            s, hb, ob.rq, ob.rk, ob.probs, ob.bmask, ob.packed_h, ob.conf, ob.ends, ob.valid, ob.counts,
            @intCast(B), @intCast(L), @intCast(cfg.d_byte), @intCast(K), ob.raw_counts,
        );
    }
    model.chunk_proj.fwd(cublas, s, ob.packed_h, model.online_inputs[0], model.wk.x_bf16, B * K, cfg.use_bf16);
    model.forwardEncoderOnline(cublas, s, ob.valid, ob.s_out, ob.s_inv, B, K, save);
    return hb;
}

/// Row buffers around the D16 predictor: ctx = gathered s(t) rows (decoder input), out = y_hat rows.
const PredBufs = struct {
    ctx: [*]f32,
    out: [*]f32,

    fn init(a: *cuda.DeviceArena, rows: usize, D: usize) PredBufs {
        return .{ .ctx = a.alloc(f32, rows * D), .out = a.alloc(f32, rows * D) };
    }
};

/// Scratch of the forward-only blind predictor passes (decoder input, eval, generation).
const FoBufs = struct { h: [*]f32, inv: [*]f32, q_row: [*]i32, q_valid: [*]u8 };

/// Forward-only pure blind JEPA predictor over R rows of Lp slots with T query tokens each (ZERO target/noise input).
fn predictFO(model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream, fo: FoBufs, x_src: [*]const f32, ctx_row: [*]const i32, pair_valid: [*]const u8, n: [*]const f32, src_valid: [*]const u8, R: usize, T: usize, Lp: usize, B: usize, K: usize, y_hat: [*]f32) void {
    const D = model.cfg.d_model;
    const G = @max(1, (B * K) / Lp);
    var off: usize = 0;
    while (off < R) : (off += G) {
        const nr = @min(G, R - off);
        const p0 = off * T;
        model.predictorForward(cublas, s, x_src, ctx_row + p0, pair_valid + p0, n + p0, src_valid, null, null, nr, K, Lp, T, false, fo.h, fo.inv, fo.q_row + p0, fo.q_valid + p0, y_hat + p0 * D);
    }
}

/// --branch-test: the branched predictor (T query tokens per row) must match one row per query (T = 1), forward
/// (y_hat) and backward (gradient wrt x_enc and every parameter gradient), on random states and a random loss grad.
fn branchTest(allocator: std.mem.Allocator, model: *tape.JepaFullModel, cublas: cuda.CublasHandle, s: cuda.Stream) !void {
    const cfg = model.cfg;
    const D = cfg.d_model;
    const B = cfg.batch_size;
    const K = cfg.kCap();
    const T: usize = 8;
    const Lp: usize = 48;
    // As many rows as the copies fit (small preset: DeltaNet backward in many chunks; 190m: in one chunk).
    const R: usize = @min(64, (B * K) / (Lp * T));
    const P = R * T;
    if (R < 3) return error.BranchTestTooSmall;
    var arena = cuda.DeviceArena.initGrowable();
    defer arena.deinit();
    var prng = std.rand.DefaultPrng.init(1234);
    const rnd = prng.random();

    const enc_x = model.online_inputs[cfg.enc_layers];
    const hx = try allocator.alloc(f32, B * K * D);
    defer allocator.free(hx);
    for (hx) |*v| v.* = rnd.floatNorm(f32);
    cuda.memcpyH2D(enc_x, hx.ptr, hx.len * 4, s);
    const hv = try allocator.alloc(u8, B * K);
    defer allocator.free(hv);
    @memset(hv, 1);
    hv[1 * K + 5] = 0; // an invalid prefix slot inside row 1's context
    const d_sv = arena.alloc(u8, B * K);
    cuda.memcpyH2D(d_sv, hv.ptr, hv.len, s);

    const h_ctx = try allocator.alloc(i32, P);
    defer allocator.free(h_ctx);
    const h_pv = try allocator.alloc(u8, P);
    defer allocator.free(h_pv);
    const h_n = try allocator.alloc(f32, P);
    defer allocator.free(h_n);
    for (0..R) |r| for (0..T) |m| {
        const p = r * T + m;
        const kr: usize = 5 + (r * 13) % 34; // k + T < Lp
        h_ctx[p] = @intCast((r % B) * K + kr);
        h_pv[p] = if (p == 3 or p == 13) 0 else 1;
        h_n[p] = 128.0 * std.math.pow(f32, 8.0, rnd.float(f32));
    };
    const d_ctx = arena.alloc(i32, P);
    const d_pv = arena.alloc(u8, P);
    const d_n = arena.alloc(f32, P);
    cuda.memcpyH2D(d_ctx, h_ctx.ptr, P * 4, s);
    cuda.memcpyH2D(d_pv, h_pv.ptr, P, s);
    cuda.memcpyH2D(d_n, h_n.ptr, P * 4, s);

    const hg = try allocator.alloc(f32, P * D);
    defer allocator.free(hg);
    for (hg) |*v| v.* = rnd.floatNorm(f32);
    const d_g = arena.alloc(f32, P * D);
    cuda.memcpyH2D(d_g, hg.ptr, hg.len * 4, s);

    const d_h = arena.alloc(f32, B * K * D);
    const d_inv = arena.alloc(f32, B * K);
    const d_dh = arena.alloc(f32, B * K * D);
    const d_dx = arena.alloc(f32, B * K * D);
    const d_qrow = arena.alloc(i32, P);
    const d_qv = arena.alloc(u8, P);
    const d_y = arena.alloc(f32, P * D);
    const ng = model.g_arena.offset / 4;

    const Res = struct { y: []f32, dx: []f32, g: []f32 };
    var res: [2]Res = undefined;
    for (0..2) |mode| {
        const rows: usize = if (mode == 0) R else P;
        const t: usize = if (mode == 0) T else 1;
        model.zeroGrads(s);
        model.predictorForward(cublas, s, enc_x, d_ctx, d_pv, d_n, d_sv, null, null, rows, K, Lp, t, true, d_h, d_inv, d_qrow, d_qv, d_y);
        cuda.memsetZero(d_dh, B * K * D * 4, s);
        cuda.jepa_scatter_add_rows(s, d_g, d_qrow, d_qv, d_dh, @intCast(P), @intCast(D), 1.0);
        cuda.memsetZero(d_dx, B * K * D * 4, s);
        model.backwardPredictor(cublas, s, d_dh, d_inv, d_ctx, d_pv, rows, K, Lp, t, d_dx);
        const y = try allocator.alloc(f32, P * D);
        const dx = try allocator.alloc(f32, B * K * D);
        const g = try allocator.alloc(f32, ng);
        cuda.memcpyD2H(y.ptr, d_y, y.len * 4, s);
        cuda.memcpyD2H(dx.ptr, d_dx, dx.len * 4, s);
        cuda.memcpyD2H(g.ptr, @as([*]f32, @ptrCast(@alignCast(model.g_arena.base))), g.len * 4, s);
        cuda.sync(s);
        res[mode] = .{ .y = y, .dx = dx, .g = g };
    }
    defer for (res) |r| {
        allocator.free(r.y);
        allocator.free(r.dx);
        allocator.free(r.g);
    };
    const names = [_][]const u8{ "y_hat", "d x_enc", "param grads" };
    var worst: f64 = 0;
    for (0..3) |i| {
        const a = switch (i) { 0 => res[0].y, 1 => res[0].dx, else => res[0].g };
        const b = switch (i) { 0 => res[1].y, 1 => res[1].dx, else => res[1].g };
        var md: f64 = 0;
        var mx: f64 = 0;
        var nz: usize = 0;
        for (a, b) |u, v| {
            md = @max(md, @abs(@as(f64, u) - v));
            mx = @max(mx, @abs(@as(f64, v)));
            if (v != 0) nz += 1;
        }
        const rel = md / (mx + 1e-30);
        worst = @max(worst, rel);
        std.debug.print("[branch-test] {s:<12} max|diff|={e:.3} max|ref|={e:.3} rel={e:.3} nonzero={d}/{d}\n", .{ names[i], md, mx, rel, nz, a.len });
    }
    std.debug.print("[branch-test] {s} (worst rel {e:.3}, bf16={}, rows={d}, heads={d})\n", .{ if (worst < 2e-2) "PASS" else "FAIL", worst, cfg.use_bf16, R, cfg.num_heads });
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

/// Predictor row length: delegated to ModelConfig.predLen (independent of ctx_per_row so we can sample 4-8x denser!).
fn predLen(cfg: cfg_mod.ModelConfig) usize {
    return cfg.predLen();
}

fn samplePairs(s: cuda.Stream, cfg: cfg_mod.ModelConfig, bytes: [*]const u8, sepcnt: [*]i32, ob: EncBufs, eb: EncBufs, pr: PairBufs, B: usize, K: usize, L: usize, seed: u32) void {
    cuda.jepa_sep_prefix_count(s, bytes, sepcnt, @intCast(B), @intCast(L), DOC_SEP);
    cuda.jepa_sweep_sample_pairs(
        s, bytes, sepcnt, ob.ends, ob.counts, eb.ends, eb.counts,
        @intCast(B), @intCast(K), @intCast(L), @intCast(cfg.ctx_per_row), @intCast(cfg.tgt_per_ctx), @intCast(predLen(cfg) - cfg.tgt_per_ctx - 1),
        @intCast(cfg.ctx_lo), @intCast(cfg.ctx_hi), @intCast(cfg.n_min), @intCast(cfg.n_max), @intCast(SD.SPAN), DOC_SEP, seed,
        pr.ctx_row, pr.tgt_row, pr.copy_row, pr.copy_valid, pr.n, pr.valid,
        pr.c_row, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, pr.valid_count,
    );
}

/// Target / copy rows: horizon-proportional span-pooling over clamp(round(n/8), tgt_pool, 32) chunks (dir +1 forward, -1 backward).
fn gatherPooled(s: cuda.Stream, cfg: cfg_mod.ModelConfig, eb: EncBufs, sepcnt: [*]const i32, row: [*]const i32, valid: [*]const u8, pair_n: ?[*]const f32, dst: [*]f32, P: usize, K: usize, L: usize, D: usize, dir: c_int) void {
    cuda.jepa_pool_gather(s, eb.h_out, row, valid, eb.valid, eb.ends, sepcnt, pair_n, dst, @intCast(P), @intCast(K), @intCast(L), @intCast(D), @intCast(cfg.tgt_pool), dir);
}

/// 1 - cos(LN(pred), LN(tgt)), optionally batch-centred: pred and tgt minus their mean over valid pairs, and the
/// gradient projected the same way (the backward of x - mean). pc, tc: P x D scratch; scr: D + 1 floats.
fn lnCos(center: bool, st: cuda.Stream, pred: [*]const f32, tgt: [*]const f32, valid: [*]const u8, n: [*]const f32, dpred: ?[*]f32, stats: [*]f32, vc: [*]const f32, scale: f32, P: usize, D: usize, pc: [*]f32, tc: [*]f32, scr: [*]f32) void {
    if (!center) {
        cuda.jepa_ln_cos_loss(st, pred, tgt, valid, n, dpred, stats, vc, scale, @intCast(P), @intCast(D));
        return;
    }
    cuda.jepa_batch_center(st, pred, valid, pc, scr, @intCast(P), @intCast(D));
    cuda.jepa_batch_center(st, tgt, valid, tc, scr, @intCast(P), @intCast(D));
    cuda.jepa_ln_cos_loss(st, pc, tc, valid, n, dpred, stats, vc, scale, @intCast(P), @intCast(D));
    if (dpred) |dp| cuda.jepa_batch_center(st, dp, valid, dp, scr, @intCast(P), @intCast(D));
}

/// Dense per-chunk LLM-JEPA anchor (v18): single linear readout s(k) -> pure-future next 4B [e+1..e+4] across ALL valid chunks k.
/// Lazily allocated only when lm_anchor_weight > 0. Strictly norm-capped at <= lm_max_ratio * ||ds_jepa||.
const ChunkLmAnchor = struct {
    const SLOTS: usize = 4; // 4 pure-future bytes [e+1..e+4] (2x sharper SNR than next8, zero past bytes!)
    const OUT_DIM: usize = SLOTS * 256; // 1024
    w_a: cuda.DeviceArena,
    g_a: cuda.DeviceArena,
    o_a: cuda.DeviceArena,
    b_a: cuda.DeviceArena,
    act_a: cuda.DeviceArena,
    proj: tape.Linear,
    bias: tape.RmsNormParam, // absorbs unigram byte offsets so s(k) stays zero-mean (no xwinCos collapse!)
    d_logits: [*]f32,
    d_dlogits: [*]f32,
    d_ds: [*]f32,
    d_tgt: [*]u8,
    d_mask: [*]u8,
    d_stats: [*]f32,
    d_nmask: [*]f32,
    d_x_bf16: [*]u16,
    d_dy_bf16: [*]u16,
    d_norm_sq: [*]f32,
    d_nonfinite: [*]i32,
    rows_cap: usize,
    d_model: usize,
    use_bf16: bool,

    pub fn init(allocator: std.mem.Allocator, rows_cap: usize, D: usize, use_bf16: bool, s: cuda.Stream) !ChunkLmAnchor {
        const n = D * OUT_DIM;
        var w_a = cuda.DeviceArena.init((n + OUT_DIM) * @sizeOf(f32) + 4096);
        var g_a = cuda.DeviceArena.init((n + OUT_DIM) * @sizeOf(f32) + 4096);
        var o_a = cuda.DeviceArena.init((n + 3 * OUT_DIM) * @sizeOf(f32) + 4096);
        var b_a = cuda.DeviceArena.init(n * @sizeOf(u16) + 4096);
        var act_a = cuda.DeviceArena.initGrowable();
        const proj = tape.Linear.init(&w_a, &g_a, &o_a, &b_a, D, OUT_DIM);
        const bias = tape.RmsNormParam.init(&w_a, &g_a, &o_a, OUT_DIM);

        const h_init = try allocator.alloc(f32, n);
        defer allocator.free(h_init);
        var prng = std.Random.Xoshiro256.init(8821);
        const rnd = prng.random();
        for (h_init) |*v| {
            const u = (rnd.float(f32) + rnd.float(f32) + rnd.float(f32)) - 1.5;
            v.* = u * 0.02;
        }
        cuda.memcpyH2D(proj.w, h_init.ptr, n * @sizeOf(f32), s);
        cuda.memsetZero(bias.w, OUT_DIM * @sizeOf(f32), s);
        cuda.memsetZero(g_a.base, g_a.offset, s);
        cuda.memsetZero(o_a.base, o_a.offset, s);
        if (use_bf16) proj.syncBf16(s);

        const res = ChunkLmAnchor{
            .w_a = w_a, .g_a = g_a, .o_a = o_a, .b_a = b_a, .act_a = act_a,
            .proj = proj,
            .bias = bias,
            .d_logits = act_a.alloc(f32, rows_cap * OUT_DIM),
            .d_dlogits = act_a.alloc(f32, rows_cap * OUT_DIM),
            .d_ds = act_a.alloc(f32, rows_cap * D),
            .d_tgt = act_a.alloc(u8, rows_cap * SLOTS),
            .d_mask = act_a.alloc(u8, rows_cap * SLOTS),
            .d_stats = act_a.alloc(f32, 2),
            .d_nmask = act_a.alloc(f32, 1),
            .d_x_bf16 = act_a.alloc(u16, rows_cap * D),
            .d_dy_bf16 = act_a.alloc(u16, rows_cap * OUT_DIM),
            .d_norm_sq = act_a.alloc(f32, 1),
            .d_nonfinite = act_a.alloc(i32, 1),
            .rows_cap = rows_cap,
            .d_model = D,
            .use_bf16 = use_bf16,
        };
        std.debug.print("[lm-anchor] Dense per-chunk pure-future next4 head ready ({d:.2}M params, act={d:.1} MB)\n", .{
            @as(f64, @floatFromInt(n)) / 1e6, res.act_a.usedMB(),
        });
        return res;
    }

    pub fn deinit(self: *ChunkLmAnchor) void {
        self.act_a.deinit();
        self.b_a.deinit();
        self.o_a.deinit();
        self.g_a.deinit();
        self.w_a.deinit();
    }

    pub fn zeroGrads(self: ChunkLmAnchor, s: cuda.Stream) void {
        cuda.memsetZero(self.g_a.base, self.g_a.offset, s);
    }

    pub fn trainMicro(
        self: ChunkLmAnchor, cublas: cuda.CublasHandle, s: cuda.Stream,
        s_out: [*]const f32, bytes: [*]const u8, sepcnt: [*]const i32, ends: [*]const i32, valid: [*]const u8,
        B: usize, K: usize, L: usize, scale: f32, read_stats: bool,
    ) [2]f32 {
        const rows = B * K;
        cuda.memsetZero(self.d_stats, 2 * @sizeOf(f32), s);
        cuda.jepa_gather_chunk_lm_bytes(s, bytes, sepcnt, ends, valid, self.d_tgt, self.d_mask, @intCast(B), @intCast(K), @intCast(L), DOC_SEP);
        self.proj.fwd(cublas, s, s_out, self.d_logits, self.d_x_bf16, rows, self.use_bf16);
        cuda.jepa_add_bias_fwd(s, self.d_logits, self.bias.w, @intCast(rows), @intCast(OUT_DIM));
        cuda.jepa_masked_byte_ce(s, self.d_logits, self.d_tgt, self.d_mask, self.d_dlogits, self.d_stats, self.d_nmask, scale, @intCast(rows * SLOTS));
        cuda.jepa_add_bias_bwd(s, self.d_dlogits, self.bias.dw, @intCast(rows), @intCast(OUT_DIM));
        self.proj.bwd(cublas, s, s_out, self.d_dlogits, self.d_ds, self.d_x_bf16, self.d_dy_bf16, rows, self.use_bf16);
        if (!read_stats) return .{ 0, 0 };
        var st: [2]f32 = .{ 0, 0 };
        cuda.memcpyD2H(&st, self.d_stats, 2 * @sizeOf(f32), s);
        cuda.sync(s);
        return st;
    }

    pub fn stepOptim(self: ChunkLmAnchor, cublas: cuda.CublasHandle, s: cuda.Stream, d_scratch: [*]f32, lr: f32, mom: f32, wd: f32, step1: usize) void {
        const n: c_int = @intCast(self.d_model * OUT_DIM);
        cuda.memsetZero(self.d_norm_sq, @sizeOf(f32), s);
        cuda.memsetZero(self.d_nonfinite, @sizeOf(i32), s);
        cuda.jepa_grad_norm_sq_accum(s, self.proj.dw, self.d_norm_sq, self.d_nonfinite, n);
        var h_nf: i32 = 0;
        var h_gn2: f32 = 0.0;
        cuda.memcpyD2H(&h_nf, self.d_nonfinite, @sizeOf(i32), s);
        cuda.memcpyD2H(&h_gn2, self.d_norm_sq, @sizeOf(f32), s);
        cuda.sync(s);
        if (h_nf != 0 or !std.math.isFinite(h_gn2)) return;
        cuda.jepa_grad_clip_scale(s, self.proj.dw, self.d_norm_sq, n, 1.0);
        self.proj.stepMuon(cublas, s, d_scratch, lr, mom, wd, step1, self.use_bf16);
        self.bias.stepAdamW(s, 0.01, step1); // fast unigram bias convergence so s(k) stays zero-mean!
        if (self.use_bf16) self.proj.syncBf16(s);
    }
};

fn bufL2Norm(s: cuda.Stream, ptr: [*]const f32, n: usize, d_tmp: [*]f32) f32 {
    if (n == 0) return 0.0;
    cuda.memsetZero(d_tmp, @sizeOf(f32), s);
    cuda.jepa_grad_norm_sq_accum(s, ptr, d_tmp, null, @intCast(n));
    var h_sq: f32 = 0.0;
    cuda.memcpyD2H(&h_sq, d_tmp, @sizeOf(f32), s);
    cuda.sync(s);
    return @sqrt(@max(0.0, h_sq));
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
    else if (std.mem.eql(u8, cli.preset, "70m"))
        cfg_mod.ModelConfig.rtx3090Launch70M()
    else if (std.mem.eql(u8, cli.preset, "140m"))
        cfg_mod.ModelConfig.rtx3090Medium140M()
    else
        cfg_mod.ModelConfig.rtx3090Full190M();

    cfg.use_bf16 = cli.bf16;
    if (cli.enc_all_qsa) cfg.enc_all_qsa = true;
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
    const R_pred = B * S_ctx; // D16 predictor rows per micro-batch (one per context)
    const Lp = predLen(cfg); // D16 predictor row length: the context prefix + T_tgt query slots fit in it
    const pred_rows = @max(B * K_cap, R_pred * Lp);
    if (Lp < T_tgt + 2) {
        std.debug.print("[config] predictor rows do not fit: K_cap={d} ctx_per_row={d} tgt_per_ctx={d} Lp={d}\n", .{ K_cap, S_ctx, T_tgt, Lp });
        return error.InvalidSweepConfig;
    }
    const R_train = B * @min(S_ctx, 8); // decoder rows per micro-batch: up to 8 contexts per window (kernel DEC_S)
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
    if (cli.branch_test) return branchTest(allocator, &model, cublas, compute_stream);
    defer model.deinit(allocator);

    const dec_cfg = dec_mod.DecConfig{
        .d_dec = cfg.dec_d_model,
        .h_dec = cfg.dec_heads,
        .h_kv_dec = cfg.dec_kv_heads,
        .ff_dec = cfg.dec_ffn_hidden,
        .n_chunk_layers = cfg.dec_chunk_layers,
        .n_byte_layers = cfg.dec_byte_layers,
    };
    var sdec = try SD.init(allocator, R_dec, D, dec_cfg, cfg.use_bf16, compute_stream);
    defer sdec.deinit(allocator);
    // T3 reconstruction anchor: allocated lazily only when recon_weight > 0 (saves ~450 MB VRAM when off!).
    var rdec: ?SD = if (cfg.recon_weight > 0.0) try SD.init(allocator, R_dec, D, dec_cfg, cfg.use_bf16, compute_stream) else null;
    defer if (rdec) |*rd| rd.deinit(allocator);
    // Dense per-chunk LLM-JEPA anchor: allocated lazily only when lm_anchor_weight > 0.
    var lm_anchor: ?ChunkLmAnchor = if (cfg.lm_anchor_weight > 0.0) try ChunkLmAnchor.init(allocator, B * K_cap, D, cfg.use_bf16, compute_stream) else null;
    defer if (lm_anchor) |*la| la.deinit();

    const actual_jepa_m = @as(f64, @floatFromInt(model.weightFloats())) / 1e6;
    const actual_dec_m = @as(f64, @floatFromInt(sdec.weightFloats())) / 1e6;

    const enc_arch_str: []const u8 = if (cfg.enc_all_qsa) "100% All-QSA (2L 16B-win byte QSA + QSA enc + 4L QSA pred)" else "Hybrid (2L byte DN + [1QSA+3DN] enc + 4L All-QSA pred)";
    std.debug.print(
        \\================================================================================
        \\  Zig+CUDA v6: swept prefix-inclusive Byte-JEPA + state-only decoder (DESIGN.md)
        \\  JEPA: {d:.2}M params ({s}, enc_L={d}) | EMA target tau={d:.4}
        \\  Pairs: {d} ctx/row in [{d},{d}] B x {d} targets, n log-uniform in [{d},{d}] B | loss 1-cos(LN)
        \\  Decoder: {d:.2}M params, y_hat(t+{d}) only -> {d} bytes | dec_grad_weight={d:.3}
        \\  Seq={d}B | bs={d}x{d}
        \\================================================================================
        \\
    , .{
        actual_jepa_m,   enc_arch_str, cfg.enc_layers, cfg.ema_decay, S_ctx, cfg.ctx_lo, cfg.ctx_hi, T_tgt, cfg.n_min, cfg.n_max,
        actual_dec_m,    cfg.dec_horizon, SD.SPAN, cfg.dec_grad_weight,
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
    const pb_main = PredBufs.init(&io_arena, P, D);
    const pb_dec = PredBufs.init(&io_arena, R_dec, D);
    // D16 predictor: training pass output / grad (sized to pred_rows), query rows, and forward-only scratch.
    const d_pred_h = io_arena.alloc(f32, pred_rows * D);
    const d_pred_inv = io_arena.alloc(f32, pred_rows);
    const d_hp = io_arena.alloc(f32, pred_rows * D);
    const d_qrow = io_arena.alloc(i32, P);
    const d_qvalid = io_arena.alloc(u8, P);
    const fo = FoBufs{
        .h = io_arena.alloc(f32, B * K_cap * D),
        .inv = io_arena.alloc(f32, B * K_cap),
        .q_row = io_arena.alloc(i32, @max(P, R_dec)),
        .q_valid = io_arena.alloc(u8, @max(P, R_dec)),
    };
    const d_y_tgt = io_arena.alloc(f32, P * D);
    const d_y_copy = io_arena.alloc(f32, P * D);
    const d_dpred = io_arena.alloc(f32, P * D);
    const d_pc = io_arena.alloc(f32, P * D); // batch-centred predictions (loss_center)
    const d_tc = io_arena.alloc(f32, P * D); // batch-centred targets
    const d_bc_scr = io_arena.alloc(f32, D + 1);
    const d_jstats = io_arena.alloc(f32, 10);
    // Document-Queue Anti-Collapse (Fix 1): VICReg runs strictly across DIFFERENT documents (B live docs + stop-grad
    // FIFO ring buffer of Q_DOC >= max(1024, 2*D) past document states), NEVER across chunks of the same document!
    const Q_DOC: usize = ((@max(@as(usize, 1024), 2 * D) + B - 1) / B) * B;
    const d_doc_rows = io_arena.alloc(i32, B);
    const d_doc_valid = io_arena.alloc(u8, B);
    const d_doc_buf = io_arena.alloc(f32, (B + Q_DOC) * D);
    const d_doc_mask = io_arena.alloc(u8, B + Q_DOC);
    const d_doc_grad = io_arena.alloc(f32, (B + Q_DOC) * D);
    cuda.memsetZero(d_doc_buf, (B + Q_DOC) * D * @sizeOf(f32), compute_stream);
    cuda.memsetZero(d_doc_mask, B + Q_DOC, compute_stream);
    var doc_q_head: usize = 0;
    var doc_q_filled: usize = 0;
    const d_vic = io_arena.alloc(f32, 4); // [var sum, cov sum, n, 1/(n-1)] over the step's micro-batches
    const d_vic_scratch = io_arena.alloc(f32, @max(B * K_cap, B + Q_DOC) * D + D * D + D);
    const d_pm = io_arena.alloc(f32, 3); // shared-vector guard: [penalty sum, |m_k|^2/D sum, active positions]
    // VICReg runs on the gain-free normalized state x_hat (final RMSNorm without its weight): on h_out the std>=1
    // hinge can only be met by growing final_norm.w (each row's RMS equals the gain), a standing pull on the gain.
    const d_xhat = io_arena.alloc(f32, B * K_cap * D);      // x_hat, then reused as scratch in the backward
    const d_xhat_grad = io_arena.alloc(f32, B * K_cap * D);
    const d_xhat_inv = io_arena.alloc(f32, B * K_cap);
    const d_swap_valid = io_arena.alloc(u8, B * K_cap); // val document-swap metric: validity of the rotated states
    const d_ones = io_arena.alloc(f32, D);
    const d_dummy_dw = io_arena.alloc(f32, D);
    {
        const h_ones = try allocator.alloc(f32, D);
        defer allocator.free(h_ones);
        for (h_ones) |*v| v.* = 1.0;
        cuda.memcpyH2D(d_ones, h_ones.ptr, D * @sizeOf(f32), compute_stream);
    }
    const d_cstats = io_arena.alloc(f32, 10);
    const d_n_dec = io_arena.alloc(f32, R_dec); // every decoder row gets y_hat(t + cfg.dec_horizon) (hot-swappable!)
    const d_dec_tgt = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_rec_end = io_arena.alloc(i32, R_dec);
    const d_rec_span = io_arena.alloc(i32, R_dec);
    const d_rec_tgt = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_rec_mask = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_rec_ds = io_arena.alloc(f32, R_dec * D);
    const d_rec_zero = io_arena.alloc(f32, R_dec * D); // the head gets no forecast: y_hat input is zero
    cuda.memsetZero(d_rec_zero, R_dec * D * @sizeOf(f32), compute_stream);
    const d_dec_mask = io_arena.alloc(u8, R_dec * SD.SPAN);
    const d_dsctx = io_arena.alloc(f32, R_dec * D); // decoder grad wrt s(t), used only when dec_grad_weight > 0
    const d_ds_enc = io_arena.alloc(f32, B * K_cap * D); // that gradient scattered onto the world-state rows (D16 tap)
    const d_gen_bytes = io_arena.alloc(u8, @max(L, 512 + 256));
    var cur_dec_horizon: usize = cfg.dec_horizon;
    cuda.jepa_fill_f32(compute_stream, d_n_dec, @floatFromInt(cur_dec_horizon), @intCast(R_dec));
    cuda.sync(compute_stream);

    const d_ratio_loss = io_arena.alloc(f32, 1);
    const d_ratio_scratch = io_arena.alloc(f32, 2);
    const d_grad_norm_sq = io_arena.alloc(f32, 1);
    const d_nonfinite = io_arena.alloc(i32, 1);
    const d_trunc_acc = io_arena.alloc(i32, 2); // [online, target] truncation count accumulated async on GPU
    const d_sel_bpb = io_arena.alloc(f32, 2); // [nats, emitted_bytes] for P4 selective BPB on metric steps

    const max_dim = @max(@max(3 * D, @max(d_ff, ChunkLmAnchor.OUT_DIM)), @max(sdec.d_dec, sdec.ff_dec));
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
    // Decoder input ablation: EMA row of the true y(t + dec_horizon) for each generation-style row.
    const h_dg_row = try allocator.alloc(i32, B * K_cap);
    defer allocator.free(h_dg_row);
    const h_dg_valid = try allocator.alloc(u8, B * K_cap);
    defer allocator.free(h_dg_valid);

    // Exact resumability
    var start_step: usize = 0;
    var dec_start_step: usize = 0;
    const w_ptr: [*]f32 = @ptrCast(@alignCast(model.w_arena.base));
    const o_ptr: [*]f32 = @ptrCast(@alignCast(model.o_arena.base));
    const dw_ptr: [*]f32 = @ptrCast(@alignCast(sdec.w_arena.base));
    const do_ptr: [*]f32 = @ptrCast(@alignCast(sdec.o_arena.base));
    const DEC_CKPT = "dfm_dec"; // Discrete Flow Matching 64-byte bidirectional decoder (byte_emb 257x384): never loads state_dec*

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
        if (cfg.recon_weight > 0.0 and rdec == null) {
            rdec = try SD.init(allocator, R_dec, D, dec_cfg, cfg.use_bf16, compute_stream);
        }
        if (rdec) |*rd| rd.zeroGrads(compute_stream);
        if (cfg.lm_anchor_weight > 0.0 and lm_anchor == null) {
            lm_anchor = try ChunkLmAnchor.init(allocator, B * K_cap, D, cfg.use_bf16, compute_stream);
        }
        if (lm_anchor) |*la| la.zeroGrads(compute_stream);
        cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_vic, 4 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_pm, 3 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_cstats, 10 * @sizeOf(f32), compute_stream);
        cuda.memsetZero(d_trunc_acc, 2 * @sizeOf(i32), compute_stream);
        cuda.memsetZero(d_sel_bpb, 2 * @sizeOf(f32), compute_stream);
        const micro_scale: f32 = 1.0 / @as(f32, @floatFromInt(cfg.grad_accum));
        const dec_age = dec_start_step + (step - start_step);
        const dec_gw = cfg.dec_grad_weight; // D11: no ramp, no clamp
        var dec_nats: f64 = 0.0;
        var dec_bytes: f64 = 0.0;
        var rec_nats: f64 = 0.0;
        var rec_bytes: f64 = 0.0;
        const rec_w = cfg.recon_weight;
        var lm_nats: f64 = 0.0;
        var lm_bytes: f64 = 0.0;
        const lm_w = cfg.lm_anchor_weight;
        const lm_cap_now: f32 = if (cfg.lm_min_ratio >= 0.0 and cfg.lm_min_ratio < cfg.lm_max_ratio) blk: {
            if (step <= 300) break :blk cfg.lm_max_ratio;
            const p: f32 = @min(1.0, @as(f32, @floatFromInt(step - 300)) / 400.0);
            const c: f32 = 0.5 * (1.0 + @cos(std.math.pi * p));
            break :blk cfg.lm_min_ratio + (cfg.lm_max_ratio - cfg.lm_min_ratio) * c;
        } else cfg.lm_max_ratio;
        var trunc_online: usize = 0;
        var trunc_target: usize = 0;
        var router_micro: usize = 0;
        var gnorm_dpred: f32 = 0.0;
        var gnorm_ds_jepa: f32 = 0.0;
        var gnorm_ds_aux: f32 = 0.0;
        var gnorm_xhat_vic: f32 = 0.0;
        var gnorm_xhat_tot: f32 = 0.0;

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

            // --- B. Online context encoder (activations saved for backward; shares EMA chunk boundaries). ---
            const d_h_byte = encodeOnline(&model, cublas, compute_stream, d_bytes[cur], B, L, K_cap, ob, eb, true);
            Diag.active = false;
            if (timed) cuda.eventRecord(ph_ev[micro_i][2], compute_stream);
            if (collect_metrics) {
                // Async device counter (zero mid-step cuda.sync stalls!)
                cuda.jepa_count_gt_i32(compute_stream, ob.raw_counts, @intCast(B), @intCast(K_cap), d_trunc_acc);
                cuda.jepa_count_gt_i32(compute_stream, eb.raw_counts, @intCast(B), @intCast(K_cap), d_trunc_acc + 1);
                router_micro += 1;
            }
            cuda.jepa_router_ratio_loss_bwd(
                compute_stream, ob.probs, ob.bmask, d_dprobs, d_ratio_loss, d_ratio_scratch,
                @intCast(B), @intCast(L), cfg.target_compression, cfg.ratio_loss_weight * micro_scale,
            );

            // --- C. Swept pairs (D8/P5/D10) + Pure Blind JEPA 1 - cos(LN(y_hat), LN(y)) regression (ZERO z_tau!) ---
            samplePairs(compute_stream, cfg, d_bytes[cur], d_sepcnt, ob, eb, pr, B, K_cap, L, rand.int(u32));
            gatherPooled(compute_stream, cfg, eb, d_sepcnt, pr.tgt_row, pr.valid, pr.n, d_y_tgt, P, K_cap, L, D, 1);
            // D16: predictor sees ONLY prefix states s_1..s_k and blank horizon query q(n). ZERO target info!
            model.predictorForward(cublas, compute_stream, ob.s_out, pr.ctx_row, pr.valid, pr.n, ob.valid, null, null, R_pred, K_cap, Lp, T_tgt, true, d_pred_h, d_pred_inv, d_qrow, d_qvalid, pb_main.out);
            lnCos(cfg.loss_center > 0.5, compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, d_dpred, d_jstats, pr.valid_count, micro_scale, P, D, d_pc, d_tc, d_bc_scr);
            if (collect_metrics) {
                // Copy baseline: how well y(t) itself would score as the prediction of y(t+n). Metrics only.
                gatherPooled(compute_stream, cfg, eb, d_sepcnt, pr.copy_row, pr.copy_valid, pr.n, d_y_copy, P, K_cap, L, D, -1);
                lnCos(cfg.loss_center > 0.5, compute_stream, d_y_copy, d_y_tgt, pr.copy_valid, pr.n, null, d_cstats, pr.valid_count, 0.0, P, D, d_pc, d_tc, d_bc_scr);
            }
            if (diag_now) {
                diagRaw("bytes.u8", d_bytes[cur], B * L);
                diagRows(f32, "O_state.f32", ob.s_out, B, K_cap, Diag.CHUNK_STRIDE, D);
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
            // Predictor backward: loss grad at the query rows -> 4 predictor layers -> prefix slots of x_enc + q_emb.
            cuda.memsetZero(d_hp, pred_rows * D * @sizeOf(f32), compute_stream);
            cuda.jepa_scatter_add_rows(compute_stream, d_dpred, d_qrow, d_qvalid, d_hp, @intCast(P), @intCast(D), 1.0);
            cuda.memsetZero(d_dh_online, B * K_cap * D * @sizeOf(f32), compute_stream);
            // The predictor reads s_j = enc_norm(x_j) (D16): its prefix gradient is wrt s_out and goes through enc_norm
            // in backwardEncoderOnline, together with the decoder's s(t) tap.
            cuda.memsetZero(d_ds_enc, B * K_cap * D * @sizeOf(f32), compute_stream);
            model.backwardPredictor(cublas, compute_stream, d_hp, d_pred_inv, pr.ctx_row, pr.valid, R_pred, K_cap, Lp, T_tgt, d_ds_enc);
            const need_jnorm = (dec_gw > 0.0 or rec_w > 0.0 or lm_w > 0.0 or (collect_metrics and micro_i == 0));
            const j_norm_cur: f32 = if (need_jnorm) bufL2Norm(compute_stream, d_ds_enc, B * K_cap * D, d_grad_norm_sq) else 0.0;
            if (collect_metrics and micro_i == 0) {
                gnorm_dpred = bufL2Norm(compute_stream, d_dpred, P * D, d_grad_norm_sq);
                gnorm_ds_jepa = j_norm_cur;
            }
            // D13 (revised 2027-01-02): Document-Queue VICReg on gain-free online states x_hat.
            // Samples 1 chunk per document (B live rows) + stop-grad FIFO queue of Q_DOC past documents so variance
            // & covariance are enforced strictly across DIFFERENT documents (zero within-document noise tax!).
            model.finalXhat(compute_stream, d_ones, d_xhat, d_xhat_inv, B, K_cap);
            cuda.memsetZero(d_xhat_grad, B * K_cap * D * @sizeOf(f32), compute_stream);
            cuda.jepa_sample_doc_rows(compute_stream, ob.ends, ob.counts, @intCast(B), @intCast(K_cap), @intCast(cfg.ctx_lo), rand.int(u32), d_doc_rows, d_doc_valid);
            cuda.jepa_gather_rows(compute_stream, d_xhat, d_doc_rows, d_doc_valid, d_doc_buf, @intCast(B), @intCast(D));
            cuda.memcpyD2D(d_doc_mask, d_doc_valid, B, compute_stream);
            const n_doc_total: usize = B + doc_q_filled;
            const doc_cov_w: f32 = if (n_doc_total >= D / 2) cfg.vicreg_cov_weight * micro_scale else 0.0;
            cuda.memsetZero(d_doc_grad, n_doc_total * D * @sizeOf(f32), compute_stream);
            cuda.jepa_vicreg_masked(cublas, compute_stream, d_doc_buf, d_doc_mask, d_doc_grad, d_vic, d_vic_scratch, @intCast(n_doc_total), @intCast(D), cfg.vicreg_var_weight * micro_scale, doc_cov_w);
            // Norm-preserving queue scaling sqrt(N/B) scatters ONLY the B live document rows' gradients into d_xhat_grad
            // (avoids the 33x whitening blowup of linear N/B that overpowered JEPA after step 500!).
            const live_scale: f32 = @sqrt(@as(f32, @floatFromInt(n_doc_total)) / @as(f32, @floatFromInt(B)));
            cuda.jepa_scatter_add_rows(compute_stream, d_doc_grad, d_doc_rows, d_doc_valid, d_xhat_grad, @intCast(B), @intCast(D), live_scale);
            if (collect_metrics and micro_i == 0) {
                gnorm_xhat_vic = bufL2Norm(compute_stream, d_xhat_grad, B * K_cap * D, d_grad_norm_sq);
            }
            // Push current batch's B document states into the stop-grad FIFO ring buffer (exact multiple of B).
            cuda.memcpyD2D(d_doc_buf + (B + doc_q_head) * D, d_doc_buf, B * D * @sizeOf(f32), compute_stream);
            cuda.memcpyD2D(d_doc_mask + (B + doc_q_head), d_doc_valid, B, compute_stream);
            doc_q_head = (doc_q_head + B) % Q_DOC;
            doc_q_filled = @min(Q_DOC, doc_q_filled + B);
            // Light shared-vector guard across documents at each chunk position (belt-and-suspenders against clocks).
            if (cfg.posmean_weight > 0.0) {
                cuda.jepa_posmean_penalty(compute_stream, d_xhat, ob.valid, d_xhat_grad, d_pm, @intCast(B), @intCast(K_cap), @intCast(D), cfg.posmean_weight * micro_scale, cfg.posmean_tau);
            }
            if (collect_metrics and micro_i == 0) {
                gnorm_xhat_tot = bufL2Norm(compute_stream, d_xhat_grad, B * K_cap * D, d_grad_norm_sq);
            }

            if (timed) cuda.eventRecord(ph_ev[micro_i][3], compute_stream);

            // --- D. Discrete Flow Matching Decoder (D5): (s(t), y_hat(t + SPAN)) -> SPAN bytes ---
            cuda.jepa_gather_rows(compute_stream, ob.s_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(R_train), @intCast(D));
            predictFO(&model, cublas, compute_stream, fo, ob.s_out, pr.c_row, pr.c_valid, d_n_dec, ob.valid, R_train, 1, Lp, B, K_cap, pb_dec.out);
            cuda.jepa_gather_span_bytes(compute_stream, d_bytes[cur], pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(R_train), @intCast(L), @intCast(SD.SPAN));
            const want_dy = dec_gw > 0.0;
            const dres = sdec.trainStep(cublas, compute_stream, pb_dec.out, pb_dec.ctx, d_dec_tgt, d_dec_mask, R_train, micro_scale, rand.int(u32), collect_metrics, null, if (want_dy) d_dsctx else null);
            if (collect_metrics) {
                dec_nats += dres.nats;
                dec_bytes += dres.count;
                cuda.jepa_dfm_sel_bpb(compute_stream, sdec.d_logits, d_dec_tgt, sdec.d_loss_mask, cfg.emit_eps, d_sel_bpb, @intCast(R_train), @intCast(SD.SPAN));
            }
            if (want_dy) {
                // D11 + JEPA-dominance guard: decoder gradient into s(t) is capped at <= 0.35 * ||ds_jepa|| so JEPA
                // ALWAYS stays strictly bigger than the decoder signal inside the encoder!
                const dn = bufL2Norm(compute_stream, d_dsctx, R_train * D, d_grad_norm_sq);
                const eff_dec: f32 = if (dn > 1e-12 and j_norm_cur > 1e-12) @min(dec_gw, 0.35 * j_norm_cur / dn) else 0.0;
                if (collect_metrics and micro_i == 0) gnorm_ds_aux += eff_dec * dn;
                if (eff_dec > 0.0) {
                    cuda.jepa_scatter_add_rows(compute_stream, d_dsctx, pr.c_row, pr.c_valid, d_ds_enc, @intCast(R_train), @intCast(D), eff_dec);
                }
            }
            if (rec_w > 0.0) {
                // T3 + JEPA-dominance guard: rebuild the SPAN bytes ending at t from s(t) alone, capped at <= 0.35 * ||ds_jepa||.
                cuda.jepa_recon_span(compute_stream, pr.c_end, pr.c_valid, d_rec_end, d_rec_span, @intCast(R_train), @intCast(SD.SPAN));
                cuda.jepa_gather_span_bytes(compute_stream, d_bytes[cur], pr.c_b, d_rec_end, d_rec_span, pr.c_valid, d_rec_tgt, d_rec_mask, @intCast(R_train), @intCast(L), @intCast(SD.SPAN));
                const rres = rdec.?.trainStep(cublas, compute_stream, d_rec_zero, pb_dec.ctx, d_rec_tgt, d_rec_mask, R_train, micro_scale, rand.int(u32), collect_metrics, null, d_rec_ds);
                if (collect_metrics) {
                    rec_nats += rres.nats;
                    rec_bytes += rres.count;
                }
                const rn = bufL2Norm(compute_stream, d_rec_ds, R_train * D, d_grad_norm_sq);
                const eff_rec: f32 = if (rn > 1e-12 and j_norm_cur > 1e-12) @min(rec_w, 0.35 * j_norm_cur / rn) else 0.0;
                if (collect_metrics and micro_i == 0) gnorm_ds_aux += eff_rec * rn;
                if (eff_rec > 0.0) {
                    cuda.jepa_scatter_add_rows(compute_stream, d_rec_ds, pr.c_row, pr.c_valid, d_ds_enc, @intCast(R_train), @intCast(D), eff_rec);
                }
            }
            if (lm_w > 0.0) {
                // Dense per-chunk LLM-JEPA anchor (cur 4B + next 4B across all K chunks), strictly capped at <= lm_max_ratio * ||ds_jepa||!
                const lres = lm_anchor.?.trainMicro(cublas, compute_stream, ob.s_out, d_bytes[cur], d_sepcnt, ob.ends, ob.valid, B, K_cap, L, micro_scale, collect_metrics);
                if (collect_metrics) {
                    lm_nats += lres[0];
                    lm_bytes += lres[1];
                }
                const ln = bufL2Norm(compute_stream, lm_anchor.?.d_ds, B * K_cap * D, d_grad_norm_sq);
                const eff_lm: f32 = if (ln > 1e-12 and j_norm_cur > 1e-12) @min(lm_w, lm_cap_now * j_norm_cur / ln) else 0.0;
                if (collect_metrics and micro_i == 0) gnorm_ds_aux += eff_lm * ln;
                if (eff_lm > 0.0) {
                    cuda.jepa_axpy_f32(compute_stream, d_ds_enc, lm_anchor.?.d_ds, eff_lm, @intCast(B * K_cap * D));
                }
            }

            if (timed) cuda.eventRecord(ph_ev[micro_i][4], compute_stream);

            // --- E. Backward through the online backbone, router and byte front-end (no target backward). ---
            model.backwardEncoderOnline(cublas, compute_stream, ob.valid, d_dh_online, ob.s_inv, B, K_cap, d_ds_enc, d_xhat_grad, d_ones, d_dummy_dw, d_xhat);
            model.chunk_proj.bwd(cublas, compute_stream, ob.packed_h, d_dh_online, d_dpacked, model.wk.x_bf16, model.wk.dy_bf16, B * K_cap, cfg.use_bf16);
            cuda.jepa_hnet_pack_bwd(compute_stream, d_dpacked, ob.ends, ob.valid, d_dh_byte, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap));
            // v17: zero-mean per-doc H-Net STE confidence gradient so router_q/k learn consistent word boundaries directly from JEPA!
            cuda.jepa_hnet_ste_bwd(compute_stream, d_dpacked, d_h_byte, ob.ends, ob.valid, d_dprobs, @intCast(B), @intCast(L), @intCast(D_b), @intCast(K_cap), 0.5);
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
        // Fresher cosine EMA schedule (v16): startup (5+s)/(8+s) joins ema_lo=0.990 around step 300 (2.5x fresher
        // early targets than 0.996!), then cosine-ramps 0.990 -> cfg.ema_decay (0.999) over the run!
        const s_f: f32 = @floatFromInt(step1);
        const ema_horizon: f32 = @floatFromInt(@max(total_steps, 4000));
        const ema_prog: f32 = @min(1.0, s_f / ema_horizon);
        const ema_lo: f32 = @min(0.990, cfg.ema_decay);
        const ema_sched: f32 = ema_lo + (cfg.ema_decay - ema_lo) * (0.5 * (1.0 - @cos(std.math.pi * ema_prog)));
        const ema_decay_now: f32 = @min(ema_sched, (5.0 + s_f) / (8.0 + s_f));
        var gnorm_w_enc: f32 = 0.0;
        var gnorm_w_pred: f32 = 0.0;
        if (collect_metrics) {
            const g_base: [*]const f32 = @ptrCast(@alignCast(model.g_arena.base));
            const enc_end_floats = if (cfg.enc_layers < cfg.num_layers)
                (@intFromPtr(model.layers[cfg.enc_layers].norm1.dw) - @intFromPtr(model.g_arena.base)) / @sizeOf(f32)
            else
                model.weightFloats();
            const tot_floats = model.weightFloats();
            gnorm_w_enc = bufL2Norm(compute_stream, g_base, enc_end_floats, d_grad_norm_sq);
            gnorm_w_pred = if (tot_floats > enc_end_floats) bufL2Norm(compute_stream, g_base + enc_end_floats, tot_floats - enc_end_floats, d_grad_norm_sq) else 0.0;
        }
        const jepa_ok = model.clipAndStepAll(cublas, compute_stream, d_grad_norm_sq, d_nonfinite, d_scratch, lr_muon, lr_adamw, mom, step1, ema_decay_now, cfg.pred_lr_mult);
        // Decoder uses RMS-matched Cautious NorMuon at 2.5e-3 (2.5x faster BPB convergence + 4x denser spans!).
        const dec_lr_m = SD.scheduledLr(dec_age, 2.5e-3);
        const dec_lr_a = SD.scheduledLr(dec_age, 1.0e-3);
        const dec_ok = sdec.clipAndStepAll(cublas, compute_stream, d_scratch, dec_lr_m, dec_lr_a, mom, cfg.weight_decay, dec_age + 1, 1.0);
        if (rec_w > 0.0) {
            const rec_age = step - start_step;
            _ = rdec.?.clipAndStepAll(cublas, compute_stream, d_scratch, SD.scheduledLr(rec_age, 1e-3), SD.scheduledLr(rec_age, 4e-4), mom, cfg.weight_decay, rec_age + 1, 1.0);
        }
        if (lm_w > 0.0) {
            lm_anchor.?.stepOptim(cublas, compute_stream, d_scratch, lr_muon * 3.0, mom, cfg.weight_decay, step1);
        }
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
            if (cfg.dec_horizon != cur_dec_horizon) {
                cur_dec_horizon = cfg.dec_horizon;
                cuda.jepa_fill_f32(compute_stream, d_n_dec, @floatFromInt(cur_dec_horizon), @intCast(R_dec));
                std.debug.print("[hot-swap] Updated decoder horizon -> y_hat(t + {d})\n", .{cur_dec_horizon});
            }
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
            var h_pm: [3]f32 = undefined;
            cuda.memcpyD2H(&h_pm, d_pm, 3 * @sizeOf(f32), compute_stream);
            cuda.sync(compute_stream);
            const pm_pen = h_pm[0] / @as(f32, @floatFromInt(cfg.grad_accum));
            const pm_msq: f32 = if (h_pm[2] > 0) h_pm[1] / h_pm[2] else 0;
            std.debug.print("[SHVEC] step {d} | shared-vector |m_k|^2/D={d:.4} (tau {d:.2}) penalty={d:.5} w={d:.2}\n", .{ step + 1, pm_msq, cfg.posmean_tau, pm_pen, cfg.posmean_weight });
            const vic_over_jepa = if (gnorm_ds_jepa > 1e-12) gnorm_xhat_tot / gnorm_ds_jepa else 0.0;
            const aux_over_jepa = if (gnorm_ds_jepa > 1e-12) gnorm_ds_aux / gnorm_ds_jepa else 0.0;
            std.debug.print("[GNORM] step {d} | dpred={e:.2} ds_jepa={e:.2} aux={e:.2} ({d:.2}x) xhat={e:.2} ({d:.2}x) | w_enc={e:.2} w_pred={e:.2}\n", .{
                step + 1, gnorm_dpred, gnorm_ds_jepa, gnorm_ds_aux, aux_over_jepa, gnorm_xhat_tot, vic_over_jepa, gnorm_w_enc, gnorm_w_pred,
            });
            const dec_bpb: f32 = if (dec_bytes > 0) @floatCast(dec_nats / dec_bytes / std.math.ln2) else 0;
            const rec_bpb: f32 = if (rec_bytes > 0) @floatCast(rec_nats / rec_bytes / std.math.ln2) else 0;
            const lm_bpb: f32 = if (lm_bytes > 0) @floatCast(lm_nats / lm_bytes / std.math.ln2) else 0;
            if (lm_w > 0.0) {
                std.debug.print("[LM-ANCHOR] step {d} | dense next4 lmBpb={d:.3} (w={d:.2}, cap={d:.2}x jepa)\n", .{ step + 1, lm_bpb, lm_w, lm_cap_now });
            }

            var h_rat: f32 = 0;
            var gn2: f32 = 0;
            var nf: i32 = 0;
            var h_trunc: [2]i32 = .{ 0, 0 };
            var h_sel: [2]f32 = .{ 0, 0 };
            cuda.memcpyD2H(&h_rat, d_ratio_loss, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&gn2, d_grad_norm_sq, @sizeOf(f32), compute_stream);
            cuda.memcpyD2H(&nf, d_nonfinite, @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(&h_trunc, d_trunc_acc, 2 * @sizeOf(i32), compute_stream);
            cuda.memcpyD2H(&h_sel, d_sel_bpb, 2 * @sizeOf(f32), compute_stream);
            // raw_counts: chunks the router emitted before the K_cap clamp (counts is clamped -> hid overflow).
            cuda.memcpyD2H(h_counts.ptr, ob.raw_counts, B * @sizeOf(i32), compute_stream);
            cuda.sync(compute_stream);
            trunc_online = @intCast(@max(0, h_trunc[0]));
            trunc_target = @intCast(@max(0, h_trunc[1]));
            const sel_bpb: f32 = if (h_sel[1] > 0) @floatCast(h_sel[0] / h_sel[1] / std.math.ln2) else 0;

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
                "[JEPA] step {d:5}/{d} | loss={d:.4} (n128 {d:.3} n256 {d:.3} n512 {d:.3} n1k {d:.3}) copy={d:.4} gap(n128/n512)={d:.3}/{d:.3} pairs={d:.2} vic(var/cov)={d:.3}/{d:.4} | decBpb={d:.3} selBpb={d:.3} gw={d:.2} recBpb={d:.3} rw={d:.2} | comp={d:.2}B/c trunc(on/tg)={d:.3}/{d:.3} | gn={d:.2} nf={d} lr={d:.5} | {d:.0}ms/st VRAM={d:.2}GB\n",
                .{ step1, total_steps, js.mean, js.bucket[0], js.bucket[1], js.bucket[2], js.bucket[3], cs.mean, gap[0], gap[2], pairs_valid_frac, vic_var, vic_cov, dec_bpb, sel_bpb, used_cfg.dec_grad_weight, rec_bpb, used_cfg.recon_weight, comp_ratio, trunc_frac_online, trunc_frac_target, @sqrt(gn2), nf, lr_muon, ms_step, mi.used_gb },
            );

            // std.fmt allows at most 32 arguments per call: the line is written in three parts.
            var len: usize = 0;
            const p1 = std.fmt.bufPrint(
                log_buf[len..],
                "{{\"step\":{d},\"loss/jepa\":{d:.6},\"loss/jepa_n128\":{d:.6},\"loss/jepa_n256\":{d:.6},\"loss/jepa_n512\":{d:.6},\"loss/jepa_n1024\":{d:.6},\"diag/copy_loss\":{d:.6},\"diag/copy_n128\":{d:.6},\"diag/copy_n256\":{d:.6},\"diag/copy_n512\":{d:.6},\"diag/copy_n1024\":{d:.6},\"diag/gap_n128\":{d:.6},\"diag/gap_n256\":{d:.6},\"diag/gap_n512\":{d:.6},\"diag/gap_n1024\":{d:.6},\"diag/pairs_valid_frac\":{d:.4},\"dec/bpb_train\":{d:.4},\"dec/sel_bpb_train\":{d:.4},\"dec/recon_bpb\":{d:.4},\"cfg/recon_weight\":{d:.4}",
                .{ step1, js.mean, js.bucket[0], js.bucket[1], js.bucket[2], js.bucket[3], cs.mean, cs.bucket[0], cs.bucket[1], cs.bucket[2], cs.bucket[3], gap[0], gap[1], gap[2], gap[3], pairs_valid_frac, dec_bpb, sel_bpb, rec_bpb, used_cfg.recon_weight },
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
                ",\"cfg/dec_grad_weight\":{d:.5},\"cfg/ema_decay\":{d:.6},\"cfg/ratio_loss_weight\":{d:.5},\"cfg/lr_mult\":{d:.5},\"perf/gpu_ms_ema\":{d:.2},\"perf/gpu_ms_online\":{d:.2},\"perf/gpu_ms_jepa\":{d:.2},\"perf/gpu_ms_dec\":{d:.2},\"perf/gpu_ms_bwd\":{d:.2},\"perf/gpu_ms_optim\":{d:.2},\"perf/gpu_ms_total\":{d:.2},\"cfg/attn_ref\":{d},\"loss/vic_var\":{d:.6},\"loss/vic_cov\":{d:.6},\"cfg/vicreg_var_weight\":{d:.4},\"cfg/vicreg_cov_weight\":{d:.4},\"cfg/pred_lr_mult\":{d:.3},\"loss/posmean\":{d:.6},\"diag/posmean_msq\":{d:.5},\"cfg/posmean_weight\":{d:.4},\"cfg/posmean_tau\":{d:.4},\"cfg/loss_center\":{d:.1},\"cfg/tgt_pool\":{d}}}\n",
                .{ used_cfg.dec_grad_weight, ema_decay_now, used_cfg.ratio_loss_weight, used_lr_mult, gpu_ms[0], gpu_ms[1], gpu_ms[2], gpu_ms[3], gpu_ms[4], gpu_ms_opt, gpu_ms_total, @intFromBool(tape.attn_use_ref), vic_var, vic_cov, used_cfg.vicreg_var_weight, used_cfg.vicreg_cov_weight, used_cfg.pred_lr_mult, pm_pen, pm_msq, used_cfg.posmean_weight, used_cfg.posmean_tau, used_cfg.loss_center, used_cfg.tgt_pool },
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

            // 3. Online contexts on the val windows (shares EMA chunk boundaries).
            _ = encodeOnline(&model, cublas, compute_stream, d_val_bytes, B, L, K_cap, ob, eb, false);

            // 4. Blind y_hat vs EMA target (1 - cos) and copy baseline on val pairs.
            cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
            cuda.memsetZero(d_cstats, 10 * @sizeOf(f32), compute_stream);
            samplePairs(compute_stream, cfg, d_val_bytes, d_sepcnt, ob, eb, pr, B, K_cap, L, 0x5EED5EED);
            predictFO(&model, cublas, compute_stream, fo, ob.s_out, pr.ctx_row, pr.valid, pr.n, ob.valid, R_pred, T_tgt, Lp, B, K_cap, pb_main.out);
            gatherPooled(compute_stream, cfg, eb, d_sepcnt, pr.tgt_row, pr.valid, pr.n, d_y_tgt, P, K_cap, L, D, 1);
            cuda.jepa_ln_cos_loss(compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, null, d_jstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            gatherPooled(compute_stream, cfg, eb, d_sepcnt, pr.copy_row, pr.copy_valid, pr.n, d_y_copy, P, K_cap, L, D, -1);
            cuda.jepa_ln_cos_loss(compute_stream, d_y_copy, d_y_tgt, pr.copy_valid, pr.n, null, d_cstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            const vjs = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            const vcs = LossStats.fromRaw(readStats10(d_cstats, compute_stream));
            // Centred versions (the training objective when loss_center = 1): JEPA, then copy. d_y_copy is intact.
            cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
            lnCos(true, compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, null, d_jstats, pr.valid_count, 0.0, P, D, d_pc, d_tc, d_bc_scr);
            const vjs_c = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            cuda.memsetZero(d_cstats, 10 * @sizeOf(f32), compute_stream);
            lnCos(true, compute_stream, d_y_copy, d_y_tgt, pr.copy_valid, pr.n, null, d_cstats, pr.valid_count, 0.0, P, D, d_pc, d_tc, d_bc_scr);
            const vcs_c = LossStats.fromRaw(readStats10(d_cstats, compute_stream));
            // Document swap: the same pairs and targets, but every prefix s_1 .. s_k taken from the next window
            // (b+1 mod B, another document). swap ~ loss: the query ignores the document; swap >> loss: it reads it.
            // d_xhat is free outside the training micro-batch.
            {
                const wsz = K_cap * D;
                cuda.memcpyD2D(d_xhat, ob.s_out + wsz, (B - 1) * wsz * @sizeOf(f32), compute_stream);
                cuda.memcpyD2D(d_xhat + (B - 1) * wsz, ob.s_out, wsz * @sizeOf(f32), compute_stream);
                cuda.memcpyD2D(d_swap_valid, ob.valid + K_cap, (B - 1) * K_cap, compute_stream);
                cuda.memcpyD2D(d_swap_valid + (B - 1) * K_cap, ob.valid, K_cap, compute_stream);
            }
            predictFO(&model, cublas, compute_stream, fo, d_xhat, pr.ctx_row, pr.valid, pr.n, d_swap_valid, R_pred, T_tgt, Lp, B, K_cap, pb_main.out);
            cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
            cuda.jepa_ln_cos_loss(compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, null, d_jstats, pr.valid_count, 0.0, @intCast(P), @intCast(D));
            const vsw = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            cuda.memsetZero(d_jstats, 10 * @sizeOf(f32), compute_stream);
            lnCos(true, compute_stream, pb_main.out, d_y_tgt, pr.valid, pr.n, null, d_jstats, pr.valid_count, 0.0, P, D, d_pc, d_tc, d_bc_scr);
            const vsw_c = LossStats.fromRaw(readStats10(d_jstats, compute_stream));
            std.debug.print("  [CENTRED] jepa={d:.4} copy={d:.4} docSwap={d:.4} | margin={d:.4} swapGap={d:.4}\n", .{ vjs_c.mean, vcs_c.mean, vsw_c.mean, vcs_c.mean - vjs_c.mean, vsw_c.mean - vjs_c.mean });

            // 5. Decoder on the training-style spans of the same val contexts (4-stratum DFM ELBO).
            cuda.jepa_gather_rows(compute_stream, ob.s_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(R_train), @intCast(D));
            predictFO(&model, cublas, compute_stream, fo, ob.s_out, pr.c_row, pr.c_valid, d_n_dec, ob.valid, R_train, 1, Lp, B, K_cap, pb_dec.out);
            cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(R_train), @intCast(L), @intCast(SD.SPAN));
            const vspan = sdec.evalRows(cublas, compute_stream, pb_dec.out, pb_dec.ctx, d_dec_tgt, d_dec_mask, R_train, 0xDF010001);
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
            // Decoder input ablation on nearly fully masked spans (tau = 0.02): the score can only come from the inputs.
            // Inputs: 0 (s, y_hat)  1 (s, 0)  2 (0, 0)  3 (s, true y)  4 (0, true y). true y = EMA state at the first
            // chunk ending >= t + dec_horizon, i.e. a state that has read the span (DESIGN §5 diagnostic, O4).
            const DIAG_ROWS: usize = 3072;
            const n_dg = @min(n_vr, DIAG_ROWS);
            var dg = [5]f64{ 0, 0, 0, 0, 0 };
            var dg_bytes: f64 = 0;
            @memset(h_dg_valid, 0);
            @memset(h_dg_row, 0);
            for (0..n_dg) |i| {
                const b: usize = @intCast(h_vr_b[i]);
                const e: usize = @intCast(h_vr_end[i]);
                const ec: usize = @min(K_cap, @as(usize, @intCast(@max(0, h_counts_a[b]))));
                if (firstChunkAtOrAfter(h_ends_a[b * K_cap .. b * K_cap + ec], ec, e + cur_dec_horizon)) |kq| {
                    const qe: usize = @intCast(h_ends_a[b * K_cap + kq]);
                    var sep = false;
                    for (e + 1..qe + 1) |j| {
                        if (h_val_bytes.slice[b * L + j] == DOC_SEP) {
                            sep = true;
                            break;
                        }
                    }
                    if (!sep) {
                        h_dg_row[i] = @intCast(b * K_cap + kq);
                        h_dg_valid[i] = 1;
                    }
                }
            }
            var off: usize = 0;
            while (off < n_vr) : (off += R_dec) {
                const nr = @min(R_dec, n_vr - off);
                cuda.memcpyH2D(pr.c_row, h_vr_row.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_b, h_vr_b.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_end, h_vr_end.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_span, h_vr_span.ptr + off, nr * @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_valid, h_vr_valid.ptr + off, nr, compute_stream);
                cuda.jepa_gather_rows(compute_stream, ob.s_out, pr.c_row, pr.c_valid, pb_dec.ctx, @intCast(nr), @intCast(D));
                predictFO(&model, cublas, compute_stream, fo, ob.s_out, pr.c_row, pr.c_valid, d_n_dec, ob.valid, nr, 1, K_cap, B, K_cap, pb_dec.out);
                cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(nr), @intCast(L), @intCast(SD.SPAN));
                const r1 = sdec.evalRows(cublas, compute_stream, pb_dec.out, pb_dec.ctx, d_dec_tgt, d_dec_mask, nr, 0xDF020001 ^ @as(u32, @intCast(off)));
                if (off < n_dg) {
                    cuda.memcpyH2D(pr.tgt_row, h_dg_row.ptr + off, nr * @sizeOf(i32), compute_stream);
                    cuda.memcpyH2D(pr.copy_valid, h_dg_valid.ptr + off, nr, compute_stream);
                    gatherPooled(compute_stream, cfg, eb, d_sepcnt, pr.tgt_row, pr.copy_valid, null, pb_main.out, nr, K_cap, L, D, 1);
                    cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.copy_valid, d_dec_tgt, d_dec_mask, @intCast(nr), @intCast(L), @intCast(SD.SPAN));
                    const sd: u32 = 0xD1A60001 ^ @as(u32, @intCast(off));
                    const ins = [5][2][*]const f32{
                        .{ pb_dec.out, pb_dec.ctx },
                        .{ d_rec_zero, pb_dec.ctx },
                        .{ d_rec_zero, d_rec_zero },
                        .{ pb_main.out, pb_dec.ctx },
                        .{ pb_main.out, d_rec_zero },
                    };
                    for (ins, 0..) |in, ii| {
                        const rr = sdec.evalAtTau(cublas, compute_stream, in[0], in[1], d_dec_tgt, d_dec_mask, nr, sd, 0.02);
                        dg[ii] += rr.nats;
                        if (ii == 0) dg_bytes += rr.count;
                    }
                    // Restore the normal span selection for the zero-input pass below.
                    cuda.jepa_gather_span_bytes(compute_stream, d_val_bytes, pr.c_b, pr.c_end, pr.c_span, pr.c_valid, d_dec_tgt, d_dec_mask, @intCast(nr), @intCast(L), @intCast(SD.SPAN));
                }
                cuda.memsetZero(pb_dec.out, nr * D * @sizeOf(f32), compute_stream);
                // Forecast gain (DESIGN.md sec 2): decoder(s(t), y_hat) vs decoder(s(t), zeros); s(t) is kept.
                const r0 = sdec.evalRows(cublas, compute_stream, pb_dec.out, pb_dec.ctx, d_dec_tgt, d_dec_mask, nr, 0xDF020001 ^ @as(u32, @intCast(off)));
                bpb_nats += r1.nats;
                bpb_zero_nats += r0.nats;
                bpb_bytes += r1.count;
            }
            const val_bpb: f32 = if (bpb_bytes > 0) @floatCast(bpb_nats / bpb_bytes / std.math.ln2) else 0;
            const val_bpb_zero: f32 = if (bpb_bytes > 0) @floatCast(bpb_zero_nats / bpb_bytes / std.math.ln2) else 0;
            const forecast_gain = val_bpb_zero - val_bpb;
            last_val_bpb = val_bpb;
            var abl: [5]f32 = .{ 0, 0, 0, 0, 0 };
            for (0..5) |ii| abl[ii] = if (dg_bytes > 0) @floatCast(dg[ii] / dg_bytes / std.math.ln2) else 0;
            std.debug.print("  [ABL] tau=0.02, {d:.0} bytes | (s,y_hat)={d:.4} (s,0)={d:.4} (0,0)={d:.4} (s,y_true)={d:.4} (0,y_true)={d:.4}\n", .{ dg_bytes, abl[0], abl[1], abl[2], abl[3], abl[4] });

            // 7. Live generation: predict -> decode -> re-encode (O2), P4 emission rule.
            const PROMPT: usize = @min(512, cfg.ctx_hi);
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
                _ = encodeOnline(&model, cublas, compute_stream, d_gen_bytes, 1, Lc, Kc, ob, null, false);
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
                if (e >= Lc) break :gen;
                const skip = (Lc - 1) - e;
                // Guard against chunk truncation (raw_counts > K_cap) leaving skip >= SD.SPAN:
                // otherwise h_noisy[0..skip] would overflow and rem_total = SD.SPAN - skip would wrap & loop forever!
                if (skip >= SD.SPAN) break :gen;
                const one_row: i32 = @intCast(kx);
                const one_valid: u8 = 1;
                cuda.memcpyH2D(pr.c_row, &one_row, @sizeOf(i32), compute_stream);
                cuda.memcpyH2D(pr.c_valid, &one_valid, 1, compute_stream);
                cuda.jepa_gather_rows(compute_stream, ob.s_out, pr.c_row, pr.c_valid, pb_dec.ctx, 1, @intCast(D));
                predictFO(&model, cublas, compute_stream, fo, ob.s_out, pr.c_row, pr.c_valid, d_n_dec, ob.valid, 1, 1, K_cap, B, K_cap, pb_dec.out);
                // 8-step parallel Discrete Flow Matching unmasking over the SPAN bytes!
                var h_noisy: [SD.SPAN]u16 = .{SD.MASK_TOK} ** SD.SPAN;
                var h_conf: [SD.SPAN]f32 = .{0.0} ** SD.SPAN;
                for (0..skip) |sj| {
                    h_noisy[sj] = gen_seq[e + 1 + sj];
                    h_conf[sj] = 1.0;
                }
                const DFM_STEPS: usize = 8;
                const rem_total: usize = SD.SPAN - skip;
                for (0..DFM_STEPS) |ds| {
                    const tau_dfm: f32 = @as(f32, @floatFromInt(ds)) / @as(f32, @floatFromInt(DFM_STEPS));
                    cuda.memcpyH2D(sdec.d_noisy_bytes, &h_noisy, SD.SPAN * @sizeOf(u16), compute_stream);
                    cuda.memcpyH2D(sdec.d_tau, &tau_dfm, @sizeOf(f32), compute_stream);
                    sdec.forward(cublas, compute_stream, pb_dec.out, pb_dec.ctx, sdec.d_noisy_bytes, sdec.d_tau, 1, false);
                    cuda.memcpyD2H(h_logits.ptr, sdec.d_logits, SD.SPAN * 256 * @sizeOf(f32), compute_stream);
                    cuda.sync(compute_stream);
                    var cand_tok: [SD.SPAN]u16 = .{0} ** SD.SPAN;
                    var cand_p: [SD.SPAN]f32 = .{-1.0} ** SD.SPAN;
                    for (skip..SD.SPAN) |jj| {
                        if (h_noisy[jj] != SD.MASK_TOK) continue;
                        const lg = h_logits[jj * 256 .. (jj + 1) * 256];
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
                        cand_tok[jj] = @intCast(pick);
                        cand_p[jj] = @exp(lg[pick] - mx) / z1;
                    }
                    const target_unmasked = if (ds + 1 == DFM_STEPS) rem_total else (rem_total * (ds + 1)) / DFM_STEPS;
                    var cur_unmasked: usize = 0;
                    for (skip..SD.SPAN) |jj| if (h_noisy[jj] != SD.MASK_TOK) { cur_unmasked += 1; };
                    while (cur_unmasked < target_unmasked) : (cur_unmasked += 1) {
                        var best_j: usize = SD.SPAN;
                        var best_p: f32 = -1.0;
                        for (skip..SD.SPAN) |jj| {
                            if (h_noisy[jj] == SD.MASK_TOK and cand_p[jj] > best_p) {
                                best_p = cand_p[jj];
                                best_j = jj;
                            }
                        }
                        if (best_j >= SD.SPAN) break;
                        h_noisy[best_j] = cand_tok[best_j];
                        h_conf[best_j] = best_p;
                    }
                }
                gen_steps += 1;
                // P4: emit the longest prefix with summed doubt sum(1 - p_i) <= emit_eps; always at least one byte.
                var doubt: f32 = 0;
                var emitted: usize = 0;
                var j: usize = skip;
                while (j < SD.SPAN and pos < PROMPT + GEN_MAX) : (j += 1) {
                    const pick: usize = h_noisy[j];
                    const p_model = h_conf[j];
                    if (emitted > 0 and doubt + (1.0 - p_model) > used_cfg.emit_eps) break;
                    doubt += 1.0 - p_model;
                    gen_seq[pos] = @intCast(pick);
                    pos += 1;
                    emitted += 1;
                    if (pick == DOC_SEP) break :gen;
                }
                if (emitted == 0 or gen_steps >= GEN_MAX) break :gen;
            }
            const gen_bytes = pos - PROMPT;
            const avg_emit = @as(f32, @floatFromInt(gen_bytes)) / @as(f32, @floatFromInt(@max(1, gen_steps)));

            std.debug.print(
                "  [VAL] step {d} | bpb={d:.4} (zero-input {d:.4}, forecast gain {d:.4}, {d:.0} bytes, {d} unscored) spanBpb={d:.4} | loss={d:.4} copy={d:.4} docSwap={d:.4} | tgt std min/mean={d:.4}/{d:.4} effRank={d:.1} xwinCos={d:.3} | sens={d:.3}/{d:.3}/{d:.3}/{d:.3} ref={d:.3} ratio={d:.3} preSplice={e:.2}\n",
                .{ step1, val_bpb, val_bpb_zero, forecast_gain, bpb_bytes, unscored, val_span_bpb, vjs.mean, vcs.mean, vsw.mean, coll.std_min, coll.std_mean, coll.eff_rank, coll.xwin_cos, sens.d[0], sens.d[1], sens.d[2], sens.d[3], sens.ref, sens.ratio, sens.pre_splice_maxdiff },
            );
            std.debug.print("  [GEN] {d} bytes in {d} steps (avg {d:.1} B/step, eps={d:.2}, T=0.70)\n", .{ gen_bytes, gen_steps, avg_emit, used_cfg.emit_eps });
            printSanitizedBytes("PROMPT(end)", gen_seq[PROMPT - @min(PROMPT, 200) .. PROMPT]);
            printSanitizedBytes("TRUE NEXT  ", h_val_bytes.slice[sample_i * L + PROMPT .. sample_i * L + PROMPT + @min(GEN_MAX, L - PROMPT)]);
            printSanitizedBytes("GENERATED  ", gen_seq[PROMPT..pos]);

            var len: usize = 0;
            const v1 = std.fmt.bufPrint(
                log_buf[len..],
                "{{\"step\":{d},\"val/bpb\":{d:.5},\"val/bpb_zero\":{d:.5},\"val/forecast_gain\":{d:.5},\"val/bytes_scored\":{d:.0},\"val/bytes_unscored\":{d},\"val/span_bpb\":{d:.5},\"val/jepa_loss\":{d:.6},\"val/jepa_n128\":{d:.6},\"val/jepa_n256\":{d:.6},\"val/jepa_n512\":{d:.6},\"val/jepa_n1024\":{d:.6},\"val/copy_loss\":{d:.6},\"val/copy_n128\":{d:.6},\"val/copy_n256\":{d:.6},\"val/copy_n512\":{d:.6},\"val/copy_n1024\":{d:.6},\"val/jepa_docswap\":{d:.6},\"val/jepa_docswap_n128\":{d:.6},\"val/jepa_docswap_n1024\":{d:.6},\"valc/jepa_loss\":{d:.6},\"valc/copy_loss\":{d:.6},\"valc/jepa_docswap\":{d:.6}",
                .{ step1, val_bpb, val_bpb_zero, forecast_gain, bpb_bytes, unscored, val_span_bpb, vjs.mean, vjs.bucket[0], vjs.bucket[1], vjs.bucket[2], vjs.bucket[3], vcs.mean, vcs.bucket[0], vcs.bucket[1], vcs.bucket[2], vcs.bucket[3], vsw.mean, vsw.bucket[0], vsw.bucket[3], vjs_c.mean, vcs_c.mean, vsw_c.mean },
            ) catch "";
            len += v1.len;
            const v2 = std.fmt.bufPrint(
                log_buf[len..],
                ",\"collapse/tgt_std_min\":{d:.6},\"collapse/tgt_std_mean\":{d:.6},\"collapse/eff_rank\":{d:.3},\"collapse/xwin_cos\":{d:.5},\"collapse/rows\":{d},\"sens/p1\":{d:.5},\"sens/p2\":{d:.5},\"sens/p4\":{d:.5},\"sens/p7\":{d:.5},\"sens/ref\":{d:.5},\"sens/ratio\":{d:.5},\"sens/pre_splice_maxdiff\":{d:.7},\"gen/bytes\":{d},\"gen/steps\":{d},\"gen/avg_emit\":{d:.3},\"abl/s_yhat\":{d:.5},\"abl/s_zero\":{d:.5},\"abl/zero_zero\":{d:.5},\"abl/s_ytrue\":{d:.5},\"abl/zero_ytrue\":{d:.5},\"abl/bytes\":{d:.0}}}\n",
                .{ coll.std_min, coll.std_mean, coll.eff_rank, coll.xwin_cos, coll.rows, sens.d[0], sens.d[1], sens.d[2], sens.d[3], sens.ref, sens.ratio, sens.pre_splice_maxdiff, gen_bytes, gen_steps, avg_emit, abl[0], abl[1], abl[2], abl[3], abl[4], dg_bytes },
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
                allocator, cli.ckpt_dir, DEC_CKPT, 4, dec_age + 1, sdec.d_dec, sdec.n_chunk_layers + sdec.n_byte_layers, last_val_bpb,
                rng_s, dw_ptr, sdec.weightFloats(), do_ptr, sdec.optFloats(),
                compute_stream, cli.enable_gdrive, false,
            );
            if (preempted) return;
        }
    }
}
