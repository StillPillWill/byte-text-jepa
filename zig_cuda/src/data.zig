const std = @import("std");
const builtin = @import("builtin");

/// Live-growing, hot-swappable zero-copy OS mmap raw UTF-8 byte dataset reader.
///   - Starts training ASAP as soon as stream_dataset.py flushes the first few MB!
///   - Seamlessly expands mmap window as train_stream.bin grows in the background!
///   - Hot-swaps to a completely different dataset file mid-run with zero restart!
///   - Saves & restores Xoshiro256 RNG state inside checkpoints for exact resumability!
pub const FlatByteDataset = struct {
    path: []u8,
    data: []align(std.mem.page_size) const u8,
    mapped: bool,
    rng: std.Random.Xoshiro256,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, seed: u64) !FlatByteDataset {
        const owned_path = try allocator.dupe(u8, path);
        errdefer allocator.free(owned_path);
        var ds = FlatByteDataset{
            .path = owned_path,
            .data = &.{},
            .mapped = false,
            .rng = std.Random.Xoshiro256.init(seed),
        };
        try ds.mapFile(allocator, path);
        return ds;
    }

    /// Block briefly (up to timeout_sec) waiting for background stream_dataset.py to flush >= min_bytes.
    pub fn waitAndOpen(
        allocator: std.mem.Allocator,
        path: []const u8,
        seed: u64,
        min_bytes: usize,
        timeout_sec: usize,
    ) !FlatByteDataset {
        var waited: usize = 0;
        while (waited < timeout_sec) : (waited += 1) {
            if (std.fs.cwd().statFile(path)) |st| {
                if (st.size >= min_bytes) {
                    return open(allocator, path, seed);
                }
            } else |_| {}
            if (waited == 0) {
                std.debug.print("[data] Waiting for streaming dataset {s} (>= {d} MB)...\n", .{ path, min_bytes / (1024 * 1024) });
            }
            std.time.sleep(1 * std.time.ns_per_s);
        }
        return open(allocator, path, seed);
    }

    fn mapFile(self: *FlatByteDataset, allocator: std.mem.Allocator, path: []const u8) !void {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const stat = try file.stat();
        if (stat.size < 4096) return error.DatasetTooSmall;

        if (builtin.os.tag == .linux or builtin.os.tag == .macos) {
            const ptr = try std.posix.mmap(
                null,
                stat.size,
                std.posix.PROT.READ,
                .{ .TYPE = .PRIVATE },
                file.handle,
                0,
            );
            self.data = ptr;
            self.mapped = true;
        } else {
            const buf = try allocator.alignedAlloc(u8, std.mem.page_size, stat.size);
            const n_read = try file.readAll(buf);
            self.data = buf[0..n_read];
            self.mapped = false;
        }
    }

    fn unmapCurrent(self: *FlatByteDataset, allocator: std.mem.Allocator) void {
        if (self.data.len == 0) return;
        if (self.mapped) {
            std.posix.munmap(self.data);
        } else {
            allocator.free(self.data);
        }
        self.data = &.{};
    }

    pub fn deinit(self: *FlatByteDataset, allocator: std.mem.Allocator) void {
        self.unmapCurrent(allocator);
        allocator.free(self.path);
    }

    /// Seamlessly expand mmap window when background stream_dataset.py has flushed >= 4 MB more data.
    pub fn refreshIfGrown(self: *FlatByteDataset, allocator: std.mem.Allocator) void {
        const st = std.fs.cwd().statFile(self.path) catch return;
        if (st.size >= self.data.len + 4 * 1024 * 1024) {
            const old_mb = self.sizeMB();
            self.unmapCurrent(allocator);
            self.mapFile(allocator, self.path) catch return;
            std.debug.print("[data] Live stream expanded: {d:.1} MB -> {d:.1} MB ({s})\n", .{ old_mb, self.sizeMB(), self.path });
        }
    }

    /// Hot-swap to a new dataset file mid-run with zero restart!
    pub fn hotSwap(self: *FlatByteDataset, allocator: std.mem.Allocator, new_path: []const u8) !void {
        if (std.mem.eql(u8, self.path, new_path)) return;
        const owned = try allocator.dupe(u8, new_path);
        self.unmapCurrent(allocator);
        allocator.free(self.path);
        self.path = owned;
        try self.mapFile(allocator, self.path);
        std.debug.print("[hot-swap] Switched live dataset -> {s} ({d:.1} MB)\n", .{ self.path, self.sizeMB() });
    }

    pub fn sizeMB(self: FlatByteDataset) f64 {
        return @as(f64, @floatFromInt(self.data.len)) / (1024.0 * 1024.0);
    }

    pub fn getRngState(self: FlatByteDataset) [4]u64 {
        return self.rng.s;
    }

    pub fn setRngState(self: *FlatByteDataset, s: [4]u64) void {
        if (s[0] != 0 or s[1] != 0 or s[2] != 0 or s[3] != 0) {
            self.rng.s = s;
        }
    }

    pub fn sampleBatch(self: *FlatByteDataset, out_bytes: []u8, batch_size: usize, seq_len: usize) void {
        const max_start = self.data.len - seq_len;
        const rand = self.rng.random();
        for (0..batch_size) |b| {
            const start = rand.uintLessThan(usize, max_start);
            const dst = out_bytes[b * seq_len .. (b + 1) * seq_len];
            @memcpy(dst, self.data[start .. start + seq_len]);
        }
    }

    pub fn sampleDeterministicBatch(self: FlatByteDataset, out_bytes: []u8, batch_idx: usize, batch_size: usize, seq_len: usize) void {
        const stride = (self.data.len - seq_len) / @max(1, batch_size * 16);
        const base = batch_idx * batch_size;
        for (0..batch_size) |b| {
            const start = ((base + b) * @max(seq_len, stride)) % (self.data.len - seq_len);
            const dst = out_bytes[b * seq_len .. (b + 1) * seq_len];
            @memcpy(dst, self.data[start .. start + seq_len]);
        }
    }
};
