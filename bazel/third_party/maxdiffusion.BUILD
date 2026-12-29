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
