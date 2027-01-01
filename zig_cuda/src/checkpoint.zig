const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda.zig");

/// Atomic Binary Checkpoint Format (JEPAZIG4) saving ALL contiguous FP32 weights + ALL optimizer states + RNG!
pub const CheckpointHeader = extern struct {
    magic: [8]u8 = .{ 'J', 'E', 'P', 'A', 'Z', 'I', 'G', '4' },
    version: u32 = 4,
    stage: u32 = 0, // 0 = jepa (header field kept for format compatibility)
    step: u64 = 0,
    d_model: u32 = 0,
    num_layers: u32 = 0,
    weight_floats: u64 = 0,
    opt_floats: u64 = 0,
    val_metric: f32 = 0.0,
    _pad: u32 = 0,
    rng_state: [4]u64 = .{ 0, 0, 0, 0 },
};

pub var stop_requested: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

fn handleSignal(_: c_int) callconv(.C) void {
    stop_requested.store(true, .seq_cst);
}

pub fn installPreemptionHandler() void {
    if (builtin.os.tag == .linux or builtin.os.tag == .macos) {
        const act = std.posix.Sigaction{
            .handler = .{ .handler = handleSignal },
            .mask = std.posix.empty_sigset,
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.INT, &act, null) catch {};
        std.posix.sigaction(std.posix.SIG.TERM, &act, null) catch {};
    }
}

pub fn saveAtomicAndBackup(
    allocator: std.mem.Allocator,
    ckpt_dir: []const u8,
    stage_name: []const u8,
    stage_id: u32,
    step: usize,
    d_model: usize,
    num_layers: usize,
    val_metric: f32,
    rng_state: [4]u64,
    d_weights: [*]const f32,
    weight_floats: usize,
    d_opt: [*]const f32,
    opt_floats: usize,
    stream: cuda.Stream,
    enable_gdrive: bool,
    wait_upload: bool,
) !void {
    try std.fs.cwd().makePath(ckpt_dir);

    const h_w = try allocator.alloc(f32, weight_floats);
    defer allocator.free(h_w);
    const h_o = try allocator.alloc(f32, opt_floats);
    defer allocator.free(h_o);
    cuda.memcpyD2H(h_w.ptr, d_weights, weight_floats * @sizeOf(f32), stream);
    cuda.memcpyD2H(h_o.ptr, d_opt, opt_floats * @sizeOf(f32), stream);
    cuda.sync(stream);

    const header = CheckpointHeader{
        .stage = stage_id,
        .step = @intCast(step),
        .d_model = @intCast(d_model),
        .num_layers = @intCast(num_layers),
        .weight_floats = @intCast(weight_floats),
        .opt_floats = @intCast(opt_floats),
        .val_metric = val_metric,
        .rng_state = rng_state,
    };

    const final_path = try std.fmt.allocPrint(allocator, "{s}/{s}_step{d:0>6}.bin", .{ ckpt_dir, stage_name, step });
    defer allocator.free(final_path);
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{final_path});
    defer allocator.free(tmp_path);
    const latest_path = try std.fmt.allocPrint(allocator, "{s}/{s}_latest.bin", .{ ckpt_dir, stage_name });
    defer allocator.free(latest_path);

    {
        const f = try std.fs.cwd().createFile(tmp_path, .{});
        defer f.close();
        try f.writeAll(std.mem.asBytes(&header));
        try f.writeAll(std.mem.sliceAsBytes(h_w));
        try f.writeAll(std.mem.sliceAsBytes(h_o));
    }
    try std.fs.cwd().rename(tmp_path, final_path);
    std.fs.cwd().copyFile(final_path, std.fs.cwd(), latest_path, .{}) catch {};

    const mb = @as(f64, @floatFromInt(@sizeOf(CheckpointHeader) + (weight_floats + opt_floats) * @sizeOf(f32))) / (1024.0 * 1024.0);
    std.debug.print("[ckpt] Saved {s} ({d:.1} MB, step={d}, full {d:.1}M weights+opt+rng)\n", .{ final_path, mb, step, @as(f64, @floatFromInt(weight_floats)) / 1e6 });

    if (enable_gdrive) {
        var child = std.process.Child.init(
            &.{ "python3", "gdrive_backup.py", "--file", final_path, "--also-latest", latest_path },
            allocator,
        );
        if (wait_upload) {
            _ = child.spawnAndWait() catch {};
        } else {
            _ = child.spawn() catch {};
        }
    }
}

pub fn pullLatestFromGDrive(allocator: std.mem.Allocator, ckpt_dir: []const u8, stage_name: []const u8) ?[]u8 {
    std.fs.cwd().makePath(ckpt_dir) catch {};
    const remote_name = std.fmt.allocPrint(allocator, "{s}_latest.bin", .{stage_name}) catch return null;
    defer allocator.free(remote_name);
    const local_path = std.fmt.allocPrint(allocator, "{s}/{s}_latest.bin", .{ ckpt_dir, stage_name }) catch return null;

    var child = std.process.Child.init(
        &.{ "python3", "gdrive_backup.py", "--download", remote_name, "--out", local_path },
        allocator,
    );
    const term = child.spawnAndWait() catch {
        allocator.free(local_path);
        return null;
    };
    switch (term) {
        .Exited => |code| if (code == 0) return local_path,
        else => {},
    }
    allocator.free(local_path);
    return null;
}

/// EMA target weights sidecar (`jepa_ema_latest.bin`). The main checkpoint only holds online weights + optimizer.
pub const EmaSidecarHeader = extern struct {
    magic: [8]u8 = .{ 'J', 'E', 'P', 'A', 'E', 'M', 'A', '1' },
    step: u64,
    weight_floats: u64,
};

pub fn saveEmaSidecar(
    allocator: std.mem.Allocator,
    ckpt_dir: []const u8,
    step: usize,
    d_ema: [*]const f32,
    weight_floats: usize,
    stream: cuda.Stream,
) !void {
    try std.fs.cwd().makePath(ckpt_dir);
    const h_ema = try allocator.alloc(f32, weight_floats);
    defer allocator.free(h_ema);
    cuda.memcpyD2H(h_ema.ptr, d_ema, weight_floats * @sizeOf(f32), stream);
    cuda.sync(stream);

    const dst = try std.fmt.allocPrint(allocator, "{s}/jepa_ema_latest.bin", .{ckpt_dir});
    defer allocator.free(dst);
    const tmp = try std.fmt.allocPrint(allocator, "{s}.tmp", .{dst});
    defer allocator.free(tmp);
    {
        const f = try std.fs.cwd().createFile(tmp, .{});
        defer f.close();
        const header = EmaSidecarHeader{ .step = @intCast(step), .weight_floats = @intCast(weight_floats) };
        try f.writeAll(std.mem.asBytes(&header));
        try f.writeAll(std.mem.sliceAsBytes(h_ema));
    }
    try std.fs.cwd().rename(tmp, dst);
}

/// Loads the EMA sidecar only if magic, size and step all match the online checkpoint being resumed.
pub fn loadEmaSidecar(
    allocator: std.mem.Allocator,
    path: []const u8,
    d_ema: [*]f32,
    expected_w: usize,
    expected_step: u64,
    stream: cuda.Stream,
) !void {
    const f = try std.fs.cwd().openFile(path, .{});
    defer f.close();

    var header: EmaSidecarHeader = undefined;
    if ((try f.readAll(std.mem.asBytes(&header))) != @sizeOf(EmaSidecarHeader)) return error.InvalidEmaHeader;
    if (!std.mem.eql(u8, &header.magic, "JEPAEMA1")) return error.BadEmaMagic;
    if (header.weight_floats != expected_w) return error.EmaSizeMismatch;
    if ((try f.getEndPos()) != @sizeOf(EmaSidecarHeader) + expected_w * @sizeOf(f32)) return error.EmaSizeMismatch;
    if (header.step != expected_step) return error.EmaStepMismatch;

    const h_ema = try allocator.alloc(f32, expected_w);
    defer allocator.free(h_ema);
    if ((try f.readAll(std.mem.sliceAsBytes(h_ema))) != expected_w * @sizeOf(f32)) return error.TruncatedEmaSidecar;
    cuda.memcpyH2D(d_ema, h_ema.ptr, expected_w * @sizeOf(f32), stream);
    cuda.sync(stream);
}

pub fn loadIntoDevice(
    allocator: std.mem.Allocator,
    path: []const u8,
    d_weights: [*]f32,
    expected_w: usize,
    d_opt: [*]f32,
    expected_o: usize,
    stream: cuda.Stream,
) !CheckpointHeader {
    const f = try std.fs.cwd().openFile(path, .{});
    defer f.close();

    var header: CheckpointHeader = undefined;
    if ((try f.readAll(std.mem.asBytes(&header))) != @sizeOf(CheckpointHeader)) return error.InvalidCheckpointHeader;
    if (!std.mem.eql(u8, &header.magic, "JEPAZIG4")) return error.BadCheckpointMagic;
    if (header.weight_floats != expected_w or header.opt_floats != expected_o) return error.CheckpointSizeMismatch;

    const h_w = try allocator.alloc(f32, expected_w);
    defer allocator.free(h_w);
    const h_o = try allocator.alloc(f32, expected_o);
    defer allocator.free(h_o);
    if ((try f.readAll(std.mem.sliceAsBytes(h_w))) != expected_w * @sizeOf(f32)) return error.TruncatedCheckpoint;
    if ((try f.readAll(std.mem.sliceAsBytes(h_o))) != expected_o * @sizeOf(f32)) return error.TruncatedCheckpoint;

    cuda.memcpyH2D(d_weights, h_w.ptr, expected_w * @sizeOf(f32), stream);
    cuda.memcpyH2D(d_opt, h_o.ptr, expected_o * @sizeOf(f32), stream);
    cuda.sync(stream);
    std.debug.print("[ckpt] Resumed {s} from step={d} (val={d:.4}, {d:.1}M params+opt restored!)\n", .{ path, header.step, header.val_metric, @as(f64, @floatFromInt(expected_w)) / 1e6 });
    return header;
}
