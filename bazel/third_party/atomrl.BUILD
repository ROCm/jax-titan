load("@rules_python//python:defs.bzl", "py_library")

# The atomrl package, under atomrl/, and the atom package it imports, at the
# root: the two entries of PYTHONPATH in docker/atomrl.Dockerfile. The tests also
# read AtomRL's example configs.
py_library(
    name = "atomrl",
    srcs = glob([
        "atom/**/*.py",
        "atomrl/atomrl/**/*.py",
    ]),
    data = glob(
        [
            "atom/**",
            "atomrl/atomrl/**",
            "atomrl/examples/**",
        ],
        exclude = [
            "**/*.py",
            "**/BUILD",
            "**/BUILD.bazel",
        ],
    ),
    imports = [
        ".",
        "atomrl",
    ],
    visibility = ["//visibility:public"],
)
