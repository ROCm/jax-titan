# The ROCm tree that a gpu test loads: libraries, device code and rocminfo.
filegroup(
    name = "rocm_dist",
    srcs = glob(
        ["%{rocm_root}/**"],
        exclude = [
            "%{rocm_root}/lib/llvm/include/**",
            "%{rocm_root}/tests/**",
            "%{rocm_root}/libexec/**",
            "%{rocm_root}/lib/rocm_sysdeps/share/terminfo/**",
            # Bazel refuses file names with spaces in runfiles.
            "%{rocm_root}/**/* *",
        ],
    ),
    visibility = ["//visibility:public"],
)

# Marks the root of the tree in the runfiles.
exports_files(
    ["%{rocm_root}/.info/version"],
    visibility = ["//visibility:public"],
)
