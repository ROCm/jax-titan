load("@rules_python//python:defs.bzl", "py_library")

py_library(
    name = "maxdiffusion",
    srcs = glob(["src/maxdiffusion/**/*.py"]),
    data = glob(
        ["src/maxdiffusion/**"],
        exclude = ["**/*.py"],
    ),
    imports = ["src"],
    visibility = ["//visibility:public"],
)

# The whole patched tree, which //:maxdiffusion_tar packs for a pip install
# outside Bazel. BUILD.bazel is this file, which MaxDiffusion does not carry;
# the archive has no other, so the tree is one package.
exports_files(["pyproject.toml"])

filegroup(
    name = "sources",
    srcs = glob(
        ["**"],
        exclude = ["BUILD.bazel"],
    ),
    visibility = ["//visibility:public"],
)
