const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const cuda_arch = b.option([]const u8, "cuda_arch", "CUDA SM architecture (default: sm_86 for RTX 3090)") orelse "sm_86";
    const cuda_path = b.option([]const u8, "cuda_path", "CUDA toolkit root") orelse "/usr/local/cuda";
    const ccbin = b.option([]const u8, "ccbin", "Optional host C++ compiler for nvcc (e.g. g++-12)");

    const cu_files = [_][]const u8{
        "kernels/elementwise.cu",
        "kernels/deltanet.cu",
        "kernels/qsa_attn.cu",
        "kernels/hnet_router.cu",
        "kernels/jepa_ops.cu",
        "kernels/sweep_ops.cu",
        "kernels/attn_gemm.cu",
    };

    const exe = b.addExecutable(.{
        .name = "jepa_train",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });

    for (cu_files) |cu_src| {
        const obj_name = std.fmt.allocPrint(b.allocator, "{s}.o", .{std.fs.path.stem(cu_src)}) catch @panic("OOM");
        const nvcc_cmd = b.addSystemCommand(&.{
            "nvcc",
            "-allow-unsupported-compiler",
            "-O3",
            "--use_fast_math",
            "-Wno-deprecated-gpu-targets",
            "-Xcompiler",
            "-fPIC",
            "-I",
            "kernels",
            "-c",
        });
        if (ccbin) |cc| {
            nvcc_cmd.addArg("-ccbin");
            nvcc_cmd.addArg(cc);
        }
        nvcc_cmd.addArg(std.fmt.allocPrint(b.allocator, "-arch={s}", .{cuda_arch}) catch @panic("OOM"));
        nvcc_cmd.addFileArg(b.path(cu_src));
        nvcc_cmd.addArg("-o");
        const obj_file = nvcc_cmd.addOutputFileArg(obj_name);
        exe.addObjectFile(obj_file);
    }

    exe.addIncludePath(b.path("kernels"));
    exe.addLibraryPath(.{ .cwd_relative = "/usr/lib/x86_64-linux-gnu" });
    exe.addLibraryPath(.{ .cwd_relative = std.fmt.allocPrint(b.allocator, "{s}/lib64", .{cuda_path}) catch @panic("OOM") });
    exe.linkLibC();
    exe.linkSystemLibrary("cudart");
    exe.linkSystemLibrary("cublas");
    exe.linkSystemLibrary("stdc++");

    b.installArtifact(exe);
}
