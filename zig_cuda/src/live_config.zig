const std = @import("std");
const cfg_mod = @import("config.zig");

/// Hot-swappable live configuration watcher (`live_config.kv`).
/// Edit any key=value pair while the RTX 3090 is training — applied cleanly on the next log tick
/// with ZERO restart and ZERO lost steps!
pub const HotSwapResult = struct {
    changed: bool = false,
    save_now: bool = false,
    new_train_bin: ?[]u8 = null,
    new_val_bin: ?[]u8 = null,
};

pub const LiveConfigWatcher = struct {
    path: []const u8,
    last_mtime: i128 = 0,

    pub fn init(path: []const u8, cfg: cfg_mod.ModelConfig, train_bin: []const u8, val_bin: []const u8) LiveConfigWatcher {
        // Create a readable template on first launch if missing so the user can edit live!
        if (std.fs.cwd().openFile(path, .{})) |f| {
            f.close();
        } else |_| {
            if (std.fs.cwd().createFile(path, .{})) |f| {
                defer f.close();
                f.writer().print(
                    \\# Hot-swappable live training config (edit & save anytime — zero restart!)
                    \\# Changes are picked up automatically every log_interval steps.
                    \\muon_lr={d:.6}
                    \\adamw_lr={d:.6}
                    \\lr_mult=1.0
                    \\vicreg_var_weight={d:.4}
                    \\vicreg_cov_weight={d:.4}
                    \\posmean_weight={d:.4}
                    \\tgt_pool={d}
                    \\lm_anchor_weight={d:.4}
                    \\lm_max_ratio={d:.4}
                    \\lm_min_ratio={d:.4}
                    \\pred_lr_mult={d:.3}
                    \\ratio_loss_weight={d:.4}
                    \\ema_decay={d:.5}
                    \\dec_grad_weight={d:.4}
                    \\recon_weight={d:.4}
                    \\n_min={d}
                    \\n_max={d}
                    \\dec_horizon={d}
                    \\target_compression={d:.2}
                    \\max_grad_norm={d:.2}
                    \\ckpt_interval={d}
                    \\eval_interval={d}
                    \\log_interval={d}
                    \\train_bin={s}
                    \\val_bin={s}
                    \\# Set save_now=1 to trigger an immediate checkpoint + Google Drive upload:
                    \\save_now=0
                    \\
                , .{
                    cfg.muon_lr,
                    cfg.adamw_lr,
                    cfg.vicreg_var_weight,
                    cfg.vicreg_cov_weight,
                    cfg.posmean_weight,
                    cfg.tgt_pool,
                    cfg.lm_anchor_weight,
                    cfg.lm_max_ratio,
                    cfg.lm_min_ratio,
                    cfg.pred_lr_mult,
                    cfg.ratio_loss_weight,
                    cfg.ema_decay,
                    cfg.dec_grad_weight,
                    cfg.recon_weight,
                    cfg.n_min,
                    cfg.n_max,
                    cfg.dec_horizon,
                    cfg.target_compression,
                    cfg.max_grad_norm,
                    cfg.ckpt_interval,
                    cfg.eval_interval,
                    cfg.log_interval,
                    train_bin,
                    val_bin,
                }) catch {};
            } else |_| {}
        }

        var w = LiveConfigWatcher{ .path = path };
        if (std.fs.cwd().statFile(path)) |st| {
            w.last_mtime = st.mtime;
        } else |_| {}
        return w;
    }

    pub fn poll(self: *LiveConfigWatcher, allocator: std.mem.Allocator, cfg: *cfg_mod.ModelConfig, lr_mult: *f32) HotSwapResult {
        var res = HotSwapResult{};
        const st = std.fs.cwd().statFile(self.path) catch return res;
        if (st.mtime == self.last_mtime) return res;
        self.last_mtime = st.mtime;

        const file = std.fs.cwd().openFile(self.path, .{}) catch return res;
        defer file.close();
        var buf: [8192]u8 = undefined;
        const n = file.readAll(&buf) catch return res;
        const text = buf[0..n];

        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const key = std.mem.trim(u8, line[0..eq], " \t");
            const val = std.mem.trim(u8, line[eq + 1 ..], " \t");

            if (std.mem.eql(u8, key, "muon_lr")) {
                cfg.muon_lr = std.fmt.parseFloat(f32, val) catch cfg.muon_lr;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "adamw_lr")) {
                cfg.adamw_lr = std.fmt.parseFloat(f32, val) catch cfg.adamw_lr;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "lr_mult")) {
                lr_mult.* = std.fmt.parseFloat(f32, val) catch lr_mult.*;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "vicreg_var_weight")) {
                cfg.vicreg_var_weight = std.fmt.parseFloat(f32, val) catch cfg.vicreg_var_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "pred_lr_mult")) {
                cfg.pred_lr_mult = std.fmt.parseFloat(f32, val) catch cfg.pred_lr_mult;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "posmean_weight")) {
                cfg.posmean_weight = std.fmt.parseFloat(f32, val) catch cfg.posmean_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "tgt_pool")) {
                cfg.tgt_pool = std.fmt.parseInt(u32, val, 10) catch cfg.tgt_pool;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "loss_center")) {
                cfg.loss_center = std.fmt.parseFloat(f32, val) catch cfg.loss_center;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "posmean_tau")) {
                cfg.posmean_tau = std.fmt.parseFloat(f32, val) catch cfg.posmean_tau;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "vicreg_cov_weight")) {
                cfg.vicreg_cov_weight = std.fmt.parseFloat(f32, val) catch cfg.vicreg_cov_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "ratio_loss_weight")) {
                cfg.ratio_loss_weight = std.fmt.parseFloat(f32, val) catch cfg.ratio_loss_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "ema_decay")) {
                cfg.ema_decay = std.fmt.parseFloat(f32, val) catch cfg.ema_decay;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "recon_weight")) {
                cfg.recon_weight = std.fmt.parseFloat(f32, val) catch cfg.recon_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "lm_anchor_weight")) {
                cfg.lm_anchor_weight = std.fmt.parseFloat(f32, val) catch cfg.lm_anchor_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "lm_max_ratio")) {
                cfg.lm_max_ratio = std.fmt.parseFloat(f32, val) catch cfg.lm_max_ratio;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "lm_min_ratio")) {
                cfg.lm_min_ratio = std.fmt.parseFloat(f32, val) catch cfg.lm_min_ratio;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "dec_grad_weight")) {
                cfg.dec_grad_weight = std.fmt.parseFloat(f32, val) catch cfg.dec_grad_weight;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "n_min")) {
                const v = std.fmt.parseInt(usize, val, 10) catch cfg.n_min;
                if (v >= 1 and v <= cfg.n_max) {
                    cfg.n_min = v;
                    res.changed = true;
                }
            } else if (std.mem.eql(u8, key, "n_max")) {
                const v = std.fmt.parseInt(usize, val, 10) catch cfg.n_max;
                if (v >= cfg.n_min and v <= cfg.seq_len) {
                    cfg.n_max = v;
                    res.changed = true;
                }
            } else if (std.mem.eql(u8, key, "dec_horizon")) {
                const v = std.fmt.parseInt(usize, val, 10) catch cfg.dec_horizon;
                if (v >= 1 and v <= cfg.seq_len) {
                    cfg.dec_horizon = v;
                    res.changed = true;
                }
            } else if (std.mem.eql(u8, key, "target_compression")) {
                cfg.target_compression = std.fmt.parseFloat(f32, val) catch cfg.target_compression;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "max_grad_norm")) {
                cfg.max_grad_norm = std.fmt.parseFloat(f32, val) catch cfg.max_grad_norm;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "ckpt_interval")) {
                cfg.ckpt_interval = std.fmt.parseInt(usize, val, 10) catch cfg.ckpt_interval;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "eval_interval")) {
                cfg.eval_interval = std.fmt.parseInt(usize, val, 10) catch cfg.eval_interval;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "log_interval")) {
                cfg.log_interval = std.fmt.parseInt(usize, val, 10) catch cfg.log_interval;
                res.changed = true;
            } else if (std.mem.eql(u8, key, "save_now")) {
                if (std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true")) res.save_now = true;
            } else if (std.mem.eql(u8, key, "train_bin") and val.len > 0) {
                res.new_train_bin = allocator.dupe(u8, val) catch null;
            } else if (std.mem.eql(u8, key, "val_bin") and val.len > 0) {
                res.new_val_bin = allocator.dupe(u8, val) catch null;
            }
        }

        if (res.changed or res.save_now) {
            std.debug.print(
                "[hot-swap] Reloaded {s}: muon_lr={d:.5} lr_mult={d:.2} ema_decay={d:.4} n_min={d} dec_h={d} ckpt_every={d} save_now={}\n",
                .{ self.path, cfg.muon_lr, lr_mult.*, cfg.ema_decay, cfg.n_min, cfg.dec_horizon, cfg.ckpt_interval, res.save_now },
            );
        }
        return res;
    }
};
