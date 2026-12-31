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

Every target builds `jaxlib` from JAX's source, with XLA, and the GPU targets
also the ROCm PJRT and plugin wheels. Without the cluster, or when it has not
cached them, that takes long. The GPU targets need ROCm, which `--config=rocm`
adds and the RBE configurations include.

Add `--test_env=XLA_PYTHON_CLIENT_PREALLOCATE=false` to a run of GPU tests, as the
pull request workflow does: without it, the processes that tests start can find
too little GPU memory.

The RBE configurations are those of XLA's `rocm_xla.bazelrc`, for the
Buildbarn cluster, which is reachable only from the AMD internal network:

- **`rocm_rbe_dev`** authenticates with the client certificate
  `/data/bb-rbe-client.crt` and its key `/data/bb-rbe-client.key`.
- **`rocm_rbe_internal`** authenticates with bearer tokens that
  `bazel/rbe/bb_rbe_credential_helper.py` fetches; it needs no files.

Add `--config=rocm_rbe_dynamic` after either of them to race each build action on
this host against the cluster, with a head start for the cluster. It uses all of
the host's CPUs; tests run as without it.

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

Each file `tests/test_x.py` has a target `//tests:test_x` for its CPU tests. It
fails when a test of the file is marked `gpu(N)` and the entry has no tag
`gpu:N`, as no target would run that test. The tags of its entry in `tests/BUILD.bazel` declare more:

| Tag | Target | Pool |
|---|---|---|
| `gpu:1` | `test_x_gpu`, for tests marked `gpu` | `linux_x64_gpu` |
| `gpu:2`, `gpu:4`, `gpu:8` | `test_x_gpu_N`, for tests marked `gpu(N)` or less | `linux_x64_multigpu_N` |

The `gpu:1` targets have the Bazel tag `gpu` and the others `multi_gpu`.
`tests/BUILD.bazel` also gives the number of shards of the slow files;
`tests/test_bazel.py` fails when a test file has no entry there. Add the tag
when a file gets its first test for that number of GPUs.

`//csrc/selene_rt/...` holds SeleneRT's agent and its C++ unit tests, which
the hermetic toolchain builds and the pull request workflow runs with the tests;
`tests/test_agent.py` and `tests/test_recovery.py` take the agent from it. Its
sanitizer and fuzzing builds take a pinned host Clang instead
([selene_rt.md](selene_rt.md#build-contract)), in the workflow's job `SeleneRT
agent`. `MODULE.bazel` declares `rules_cc` after `rules_ml_toolchain`: the host
toolchain that `rules_cc` registers would otherwise come first.

The targets run `python -m pytest` through `bazel/pytest_main.py`, with
`tests/conftest.py` as usual. A test reads only the files its entry declares,
and Bazel reuses its cached result while they and `jax_titan` are unchanged.
Name what a test reads in `data`, with a filegroup of the root `BUILD.bazel`,
and the modules of `tests/` it imports in `helpers`.

A test has the packages of `jax_titan/BUILD.bazel` and pytest. Name in `deps`
what else it uses: a target of `bazel/BUILD.bazel`, one for each extra of
`pyproject.toml`, or a package as `@pypi//name`. A new version of a package
reruns only the tests that have it. The GPU targets also get the ROCm plugin
wheels.

A skipped test fails its target, so that a package missing from `deps` cannot
pass as a green target that tests nothing. When a skip is right, because the
test needs what CI does not have, name its reason in `expected_skips`, a list of
regular expressions, with a comment that says why. A GPU test that needs more
GPUs than its target has is always allowed, since another target runs it. The
guard is `--fail-on-skip` of `tests/conftest.py`; pytest outside Bazel, and so
the nightly, runs without it.

## Dependencies

Every version JAX-Titan builds and tests against is declared to Bazel:
`MODULE.bazel` pins the sources — JAX, and through it XLA and Shardy,
MaxDiffusion, AtomRL, Tunix and the ROCm tarball, each with the patches of
`third_party/patches` — and `bazel/requirements_lock.txt` pins every PyPI
package, at the versions `.github/ci-constraints.txt` names. Nothing CI builds,
installs or tests resolves a version of its own.

Bazel builds from those pins, and the wheels the nightly installs are the
output of that same build, so the stack a user installs is the stack the tests
ran on: we test what we deliver.

```
  MODULE.bazel                          bazel/requirements_lock.txt
  JAX_COMMIT, MAXDIFFUSION_COMMIT,      every PyPI package, at the
  ATOMRL_COMMIT, TUNIX_COMMIT, the      versions of
  ROCm tarball, third_party/patches     .github/ci-constraints.txt
            |                                       |
            +-------------------+-------------------+
                                |
                    the only place a version
                       is written down
                                |
                              bazel
                  builds jaxlib with XLA and Shardy,
                   the patches applied, on the cluster
                                |
             +------------------+------------------+
             |                                     |
             v                                     v
   bazel test //tests/...                scripts/build_jax_titan.sh
   jax_titan_ci.yml, on every            the nightly's `Wheels` job
   pull request: the tests                         |
   import the Bazel targets                        v
             |                           ${DIST}: jax, jaxlib,
             |                           jax_rocm10_plugin, jax_rocm10_pjrt,
             |                           shardy_mpmd, jax_titan,
             |                           maxdiffusion.tar.gz, tunix.tar.gz,
             |                           atomrl.tar.gz
             |                                     |
             |                                     v
             |                           pip install, then pytest tests/
             |                           six CPU shards, AtomRL, one MI350 job
             v                                     v
    the sources are correct              what we deliver is correct
```

The two arms are why one source of pins is worth keeping. The pull request
workflow is fast because the tests import Bazel's own targets, but it never
runs an installed package: a wheel that fails to build, a module left out of
one, or a dependency pip resolves differently would all pass it. The nightly
closes that gap by installing the wheels of the same build and running the same
tests on them ([ci.md](ci.md#the-nightly-workflow)). Because both start from
the same pins, a failure there is a packaging fault and never a version drift.

Three dependencies have no wheel, so Bazel packs their sources instead and
`${DIST}` carries them beside the wheels:

- **`//:maxdiffusion_tar`** is the tree fetched at `MAXDIFFUSION_COMMIT` with
  its patches applied, which a pip environment installs with `--no-deps -e`.
- **`//:tunix_tar`** is Tunix's `tunix/` package at `TUNIX_COMMIT`, unpacked
  into a `site-packages` directory rather than installed: its own dependencies
  pin JAX below the one built here, and `jax_titan.rl.tunix_loss` needs its
  sources alone, with the `flax` that the `maxtext` extra already brings.
- **`//:atomrl_tar`** is AtomRL and the `atom` package it imports at
  `ATOMRL_COMMIT`, laid out as in ROCm/ATOM and put on `PYTHONPATH`. It does not
  import without `torch` and `ray[default]`, so one job of the nightly installs
  it rather than all of them ([ci.md](ci.md#the-nightly-workflow)).

Bazel and a pip environment therefore take each from one pin, with no second
checkout.

`docker/atomrl.Dockerfile` keeps pins of its own: `WHEELS` with
`.github/ci-wheels.sha256`, and its own `TUNIX_COMMIT`, because it is built
outside CI and takes Tunix from GitHub rather than from `${DIST}`. Nothing
checks its `TUNIX_COMMIT` against `MODULE.bazel`, so change them together.

| Dependency | Where it is fixed |
|---|---|
| Python 3.12 | `MODULE.bazel` |
| JAX: its Python code, `jaxlib`, the ROCm PJRT and plugin wheels | `JAX_COMMIT` in `MODULE.bazel`, a commit of ROCm/jax; Bazel builds the wheels, with XLA |
| Shardy's MPMD package | The Shardy that XLA pins (`bazel/third_party/shardy_mpmd.bzl`) |
| Every other Python package | `bazel/requirements_lock.txt`, at the versions of `.github/ci-constraints.txt` |
| MaxDiffusion | `MODULE.bazel`, with `third_party/patches/maxdiffusion-*.patch` |
| AtomRL and Tunix | `MODULE.bazel`: ROCm/ATOM and google/tunix at the commits `jax_titan/rl` names |
| ROCm for the wheel build and the GPU tests | `.bazelrc` and `MODULE.bazel`: the 10.1.0 tarball |

The GPU tests take another ROCm from `--repo_env`:

```bash
--repo_env=ROCM_PATH=/opt/rocm                       # a local installation
--repo_env=ROCM_DISTRO_URL=<url of a tarball> --repo_env=ROCM_DISTRO_HASH=<sha256>
```

`ROCM_PATH` wins over the URL. The rule is a copy of `rules_ml_toolchain`'s.

The ROCm kernels are built for gfx950.

After a change to `bazel/requirements.in` or `.github/ci-constraints.txt`, run
`bazel/update_lock.sh` (it needs [uv](https://docs.astral.sh/uv/)) and commit
the lock.

The CPU tests have PyTorch, transformers and diffusers, so the comparisons of
Ideogram 4 and Command A+ with those run too.
The `triton` extra and the submodules of `third_party/` are not included.
