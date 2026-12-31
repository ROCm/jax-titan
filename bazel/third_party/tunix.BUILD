load("@rules_python//python:defs.bzl", "py_library")

py_library(
    name = "tunix",
    srcs = glob(["tunix/**/*.py"]),
    imports = ["."],
    visibility = ["//visibility:public"],
)

# The tunix package alone, which //:tunix_tar packs for a pip environment
# outside Bazel. Tunix is not installed with pip: its own dependencies pin JAX
# below the one built here, and jax_titan.rl.tunix_loss loads none of its native
# extensions, so the sources go on the path by themselves
# (docker/atomrl.Dockerfile does the same).
exports_files(["pyproject.toml"])

filegroup(
    name = "sources",
    srcs = glob(["tunix/**"]),
    visibility = ["//visibility:public"],
)
