"""Shardy's MPMD JAX package, from the Shardy that XLA builds jaxlib with.

Shardy has no Bazel target for its Python code, so this repository links the
files from @shardy and declares a library and a wheel of them. The wheel also
holds COMMITS.json, the JAX, XLA and Shardy commits that it and the JAX wheels
beside it are built from: jax_titan.observability.env records them, and
scripts/publish_ci_wheels.sh names them in the release.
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
    extra_distinfo_files = {{"COMMITS.json": "COMMITS.json", "LICENSE": "LICENSE"}},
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

def _commit(repository_ctx, root, commit):
    # --override_module takes a checkout, whose commit is not MODULE.bazel's. An
    # archive has no .git. Watched, or Bazel keeps the file it wrote without the flag.
    git = root.get_child(".git")
    repository_ctx.watch(git)
    if git.exists:
        return {"commit": None, "checkout": str(root.realpath)}
    return {"commit": commit}

def _commits(repository_ctx):
    jax = repository_ctx.path(repository_ctx.attr.jax_file).dirname
    workspace = repository_ctx.path(repository_ctx.attr.shardy_workspace)
    xla = workspace.dirname.dirname.dirname
    shardy = repository_ctx.read(workspace).split('SHARDY_COMMIT = "')[1].split('"')[0]
    return {
        "jax": _commit(repository_ctx, jax, repository_ctx.attr.jax_commit),
        "shardy": {"commit": shardy},
        "xla": _commit(repository_ctx, xla, repository_ctx.attr.xla_commit),
    }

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
    repository_ctx.file("COMMITS.json", json.encode(_commits(repository_ctx)) + "\n")
    repository_ctx.file("BUILD.bazel", _BUILD.format(repo = repository_ctx.name))

shardy_mpmd = repository_rule(
    implementation = _shardy_mpmd_impl,
    attrs = {
        "jax_commit": attr.string(mandatory = True),
        "jax_file": attr.label(mandatory = True, doc = "A file at the root of JAX."),
        "shardy_file": attr.label(mandatory = True),
        "shardy_workspace": attr.label(mandatory = True, doc = "XLA's file that names the Shardy commit."),
        "xla_commit": attr.string(mandatory = True),
    },
)
