"""The Bazel targets of one test file."""

load("@rules_python//python:defs.bzl", "py_test")

# The pool of bb-rbe.amd.com that gives a test this many GPUs.
_GPU_POOLS = {
    1: "linux_x64_gpu",
    2: "linux_x64_multigpu_2",
    4: "linux_x64_multigpu_4",
    8: "linux_x64_multigpu_8",
}

def jax_titan_test(name, cpu_shards = 1, tags = []):
    """Declares the targets that run tests/<name>.py with pytest.

    Args:
      name: the test file without .py; the target of its CPU tests.
      cpu_shards: how many shards the CPU tests run in.
      tags: "gpu:N" declares a target on N GPUs for the file's gpu tests that
        need at most N: <name>_gpu for one GPU, <name>_gpu_N for more. N is 1,
        2, 4 or 8. Other tags go to the CPU target; "high_memory" runs it in
        the GPU pool, whose workers do not limit the memory of a test.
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

    common = {
        "srcs": ["//bazel:pytest_main.py", src],
        "main": "//bazel:pytest_main.py",
        "deps": [
            ":helpers",
            "//bazel:test_deps",
            "//jax_titan",
        ],
        "size": "large",
    }
    data = [
        "cpu_test_durations.json",
        "//:test_data",
    ] + native.glob(["*.py"])

    py_test(
        name = name,
        args = ["tests/" + src],
        data = data,
        shard_count = cpu_shards if cpu_shards > 1 else None,
        exec_properties = {"test.Pool": _GPU_POOLS[1]} if "high_memory" in cpu_tags else {},
        tags = cpu_tags,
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
            ],
            data = data + [rocm, "@rocm_dist"],
            exec_properties = {"test.Pool": _GPU_POOLS[count]},
            # The first tag is what --config=gpu and --config=multi_gpu select.
            tags = ["gpu" if count == 1 else "multi_gpu", "gpu:%d" % count],
            **common
        )
