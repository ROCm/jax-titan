load("@rules_python//python:defs.bzl", "py_library")

exports_files(["MODULE.bazel"])

# The Python package of jax/, as the jax wheel holds it. jaxlib, with the
# compiled code, is built from the same source.
py_library(
    name = "jax",
    srcs = glob(["jax/**/*.py"]),
    data = glob([
        "jax-*.dist-info/METADATA",
        "jax/**/*.pyi",
        "jax/py.typed",
    ]),
    imports = ["."],
    visibility = ["//visibility:public"],
    deps = [
        "@jax_module//jaxlib/tools:jaxlib_py_import",
        "@pypi//ml_dtypes",
        "@pypi//numpy",
        "@pypi//opt_einsum",
    ],
)
