load("@rules_python//python:defs.bzl", "py_library")

# The Python package of jax/, as the jax wheel holds it. jaxlib, with the
# compiled code, comes from our wheel release.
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
        "@pypi//jaxlib",
        "@pypi//ml_dtypes",
        "@pypi//numpy",
        "@pypi//opt_einsum",
    ],
)
