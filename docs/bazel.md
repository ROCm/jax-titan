# Bazel

Bazel runs the tests of `tests/` on a remote execution cluster, with bzlmod
(`MODULE.bazel`). It does not replace pip: JAX-Titan installs as
[getting_started.md](getting_started.md) says. It needs Bazel 9.4
(`.bazelversion`).

## Running the tests

```bash
bazel test //tests/... --config=rocm_rbe_dev    # every test, CPU and GPU
bazel test //tests:test_losses --config=rocm_rbe_dev --test_filter=NAME
```

To run one kind of target, give both tag filters the same value: `gpu` for the
tests that need one GPU, `multi_gpu` for those that need two, or
`-gpu,-multi_gpu` for the CPU tests:

```bash
bazel test //tests/... --config=rocm_rbe_dev \
  --build_tag_filters=gpu --test_tag_filters=gpu
```

The GPU targets compile XLA to build the ROCm PJRT and plugin wheels, which
takes long when the cluster has not cached it.

Add `--test_env=XLA_PYTHON_CLIENT_PREALLOCATE=false` to a run of GPU tests, as the
pull request workflow does: without it, the processes that tests start can find
too little GPU memory.

The RBE configurations are those of XLA's `rocm_xla.bazelrc`, for the
Buildbarn cluster, which is reachable only from the AMD internal network:

- **`rocm_rbe_dev`** authenticates with the client certificate
  `/data/bb-rbe-client.crt` and its key `/data/bb-rbe-client.key`.
- **`rocm_rbe_internal`** authenticates with bearer tokens that
  `bazel/rbe/bb_rbe_credential_helper.py` fetches; it needs no files.

## Tests that need much memory

The cluster's CPU workers give a test 8 GiB of memory. The CPU target of a file
tagged `high_memory` runs in the `linux_x64_gpu` pool instead, whose workers set
no such limit; it uses no GPU. Every test prints its peak memory at the end of
its log; tag a file when it nears 8 GiB.

## Pull requests

The workflow `JAX-Titan CI`
([jax_titan_ci.yml](../.github/workflows/jax_titan_ci.yml)) runs every test
target, CPU and GPU, on every pull request, in one `bazel test` with
`rocm_rbe_dev`. Its runner must resolve `bb-rbe.amd.com` and have the client
certificate in `/data`; the repository variable `JAX_TITAN_RBE_RUNNER` names
it, and without the variable it is `amd-do-linux.jax-titan.gpu.gfx950.1`. Pull
requests from forks are not run.

## Targets

Each file `tests/test_x.py` has a target `//tests:test_x` for its CPU tests,
unless its entry says `cpu = False` because all its tests are marked `gpu`.
The tags of its entry in `tests/BUILD.bazel` declare more:

| Tag | Target | Pool |
|---|---|---|
| `gpu:1` | `test_x_gpu`, for tests marked `gpu` | `linux_x64_gpu` |
| `gpu:2`, `gpu:4`, `gpu:8` | `test_x_gpu_N`, for tests marked `gpu(N)` or less | `linux_x64_multigpu_N` |

The `gpu:1` targets have the Bazel tag `gpu` and the others `multi_gpu`.
`tests/BUILD.bazel` also gives the number of shards of the slow files;
`tests/test_bazel.py` fails when a test file has no entry there. Add the tag
when a file gets its first test for that number of GPUs.

The targets run `python -m pytest` through `bazel/pytest_main.py`, with
`tests/conftest.py` as usual. A test reads only the files its entry declares,
and Bazel reuses its cached result while they and `jax_titan` are unchanged.
Name what a test reads in `data`, with a filegroup of the root `BUILD.bazel`,
and the modules of `tests/` it imports in `helpers`.

A test has the packages of `jax_titan/BUILD.bazel` and pytest. Name in `deps`
what else it uses: a target of `bazel/BUILD.bazel`, one for each extra of
`pyproject.toml`, or a package as `@pypi//name`. A new version of a package
reruns only the tests that have it. The GPU targets also get the ROCm plugin
wheels. A test that imports a missing package with `pytest.importorskip` is
skipped, not failed, so check the skips in its log after changing `deps`.

## Dependencies

| Dependency | Where it is fixed |
|---|---|
| Python 3.12 | `MODULE.bazel` |
| JAX's Python code | `MODULE.bazel`: a commit of ROCm/jax, the one `jaxlib` is built from |
| The ROCm PJRT and plugin wheels | Built by Bazel from that commit, as the JAX module of `MODULE.bazel`, with XLA |
| jaxlib, Shardy's MPMD package | `bazel/requirements.in`: the release of wheels that CI installs |
| Every other Python package | `bazel/requirements_lock.txt`, at the versions of `.github/ci-constraints.txt` |
| MaxDiffusion | `MODULE.bazel`, with `third_party/patches/maxdiffusion-*.patch` |
| ROCm for the GPU tests | `MODULE.bazel`: by default the 10.2.0 tarball the ROCm wheels were built for |

The GPU tests take another ROCm from `--repo_env`:

```bash
--repo_env=ROCM_PATH=/opt/rocm                       # a local installation
--repo_env=ROCM_DISTRO_URL=<url of a tarball> --repo_env=ROCM_DISTRO_HASH=<sha256>
```

`ROCM_PATH` wins over the URL. The rule is a copy of `rules_ml_toolchain`'s.

`jaxlib` comes from the released wheels and JAX's Python code from source. Only
the GPU tests compile XLA, for the ROCm PJRT and plugin wheels.
The wheels' GPU kernels are built for gfx950.

After a change to `bazel/requirements.in` or `.github/ci-constraints.txt`, run
`bazel/update_lock.sh` (it needs [uv](https://docs.astral.sh/uv/)) and commit
the lock. A new release of wheels ([ci.md](ci.md#new-wheels)) goes into
`requirements.in` as well.

The CPU tests have PyTorch, transformers and diffusers, so the comparisons of
Ideogram 4 and Command A+ with those run too.
The `triton` extra and the submodules of `third_party/` are not included.
