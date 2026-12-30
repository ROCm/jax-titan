"""Shardy's MPMD JAX package, from the Shardy that XLA builds jaxlib with.

Shardy has no Bazel target for its Python code, so this repository links the
files from @shardy and declares a library and a wheel of them.
"""

_PACKAGE = "shardy/integrations/python/jax/mpmd"

_BUILD = """
load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:packaging.bzl", "py_wheel")

py_library(
    name = "shardy_mpmd",
    srcs = glob(["shardy/**/*.py"]),
    imports = ["."],
    visibility = ["//visibility:public"],
    deps = [
        "@jax",
        "@jax_module//jaxlib/tools:jaxlib_py_import",
        "@pypi//absl_py",
        "@pypi//immutabledict",
        "@pypi//jaxtyping",
        "@pypi//numpy",
        "@pypi//typing_extensions",
    ],
)

# The package's own files: py_wheel packs what its deps hold, without theirs.
py_library(
    name = "sources",
    srcs = glob(["shardy/**/*.py"]),
)

# What scripts/build_jax_titan.sh installs outside Bazel.
py_wheel(
    name = "wheel",
    distribution = "shardy_mpmd",
    extra_distinfo_files = {{"LICENSE": "LICENSE"}},
    python_tag = "py3",
    requires = [
        "absl-py",
        "immutabledict",
        "jax",
        "jaxlib",
        "jaxtyping",
        "numpy",
        "typing_extensions",
    ],
    strip_path_prefixes = ["../{repo}/"],
    version = "0.0.1",
    visibility = ["//visibility:public"],
    deps = [":sources"],
)
"""

def _shardy_mpmd_impl(repository_ctx):
    # A file of the package's jaxlib/ directory, which has a BUILD file.
    source = repository_ctx.path(repository_ctx.attr.shardy_file).dirname.dirname
    for path in source.readdir():
        if path.basename.endswith(".py") and not path.basename.endswith("_test.py"):
            repository_ctx.symlink(path, _PACKAGE + "/" + path.basename)

    root = source
    for _ in _PACKAGE.split("/"):
        root = root.dirname
    repository_ctx.symlink(root.get_child("LICENSE"), "LICENSE")
    repository_ctx.file("BUILD.bazel", _BUILD.format(repo = repository_ctx.name))

shardy_mpmd = repository_rule(
    implementation = _shardy_mpmd_impl,
    attrs = {"shardy_file": attr.label(mandatory = True)},
)
