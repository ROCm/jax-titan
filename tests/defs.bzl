"""The Bazel targets of one test file."""

load("@rules_python//python:defs.bzl", "py_test")

# The pool of bb-rbe.amd.com that gives a test this many GPUs.
_GPU_POOLS = {
    1: "linux_x64_gpu",
    2: "linux_x64_multigpu_2",
    4: "linux_x64_multigpu_4",
    8: "linux_x64_multigpu_8",
}

def jax_titan_test(name, cpu_shards = 1, tags = [], data = [], helpers = [], deps = [], expected_skips = []):
    """Declares the targets that run tests/<name>.py with pytest.

    Args:
      name: the test file without .py; the target of its CPU tests.
      cpu_shards: how many shards the CPU tests run in.
      tags: "gpu:N" declares a target on N GPUs for the file's gpu tests that
        need at most N: <name>_gpu for one GPU, <name>_gpu_N for more. N is 1,
        2, 4 or 8. Other tags go to the CPU target; "high_memory" runs it in
        the GPU pool, whose workers do not limit the memory of a test.
      data: the files the test reads besides jax_titan.
      helpers: the modules of tests/ that it imports.
      deps: the packages the test uses beyond those of jax_titan.
      expected_skips: regular expressions of the reasons for which tests of the
        file may be skipped. Any other skip fails (tests/conftest.py).
    """
    src = name + ".py"
    gpu_counts = []
    cpu_tags = []
    for tag in tags:
        if tag.startswith("gpu:"):
            count = int(tag[len("gpu:"):])
            if count not in _GPU_POOLS:
                fail("%s: no pool has %d GPUs" % (name, count))
            gpu_counts.append(count)
        else:
            cpu_tags.append(tag)

    skip_args = ["--fail-on-skip"]
    for reason in expected_skips:
        if "'" in reason:
            fail("%s: an expected skip cannot hold a quote: %s" % (name, reason))

        # Bazel splits args as a shell does.
        skip_args.append("'--expected-skip=%s'" % reason)

    common = {
        "srcs": ["//bazel:pytest_main.py", "conftest.py", src] + helpers,
        "main": "//bazel:pytest_main.py",
        "size": "large",
    }
    data = ["//:pyproject.toml"] + data
    deps = ["//bazel:test_deps", "//jax_titan"] + deps

    # Every file has a CPU target, also one whose tests are all marked gpu: it
    # fails when a marker has no gpu:N tag (tests/conftest.py).
    py_test(
        name = name,
        args = [
            "tests/" + src,
            "--gpu-targets=" + ",".join([str(count) for count in gpu_counts]),
        ] + skip_args,
        # pytest-split reads the durations to make the shards.
        data = data + (["cpu_test_durations.json"] if cpu_shards > 1 else []),
        shard_count = cpu_shards if cpu_shards > 1 else None,
        exec_properties = {"test.Pool": _GPU_POOLS[1]} if "high_memory" in cpu_tags else {},
        tags = cpu_tags,
        deps = deps,
        **common
    )

    rocm = "@rocm_dist//:rocm_dist/.info/version"
    for count in gpu_counts:
        py_test(
            name = name + ("_gpu" if count == 1 else "_gpu_%d" % count),
            args = [
                "tests/" + src,
                "--gpus=%d" % count,
                "--rocm=$(rootpath %s)" % rocm,
            ] + skip_args,
            data = data + [rocm, "@rocm_dist"],
            exec_properties = {"test.Pool": _GPU_POOLS[count]},
            # The first tag selects single or multi GPU targets with a tag filter.
            tags = ["gpu" if count == 1 else "multi_gpu", "gpu:%d" % count],
            # The ROCm plugin wheels, built from source, which only these targets need.
            deps = deps + [
                "@jax_module//jaxlib/tools:jax_rocm_pjrt_py_import",
                "@jax_module//jaxlib/tools:jax_rocm_plugin_py_import",
            ],
            **common
        )
