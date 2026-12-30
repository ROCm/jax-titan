# Continuous integration

What CI runs, which tests need a GPU, how to run them locally, and how to update
what CI installs. The workflow is
[.github/workflows/jax_titan_ci.yml](../.github/workflows/jax_titan_ci.yml).

## The workflow

The workflow `JAX-Titan CI` runs on every pull request and on every push to
`main`, and `gh workflow run jax_titan_ci.yml --ref BRANCH` starts it by hand. A
new push to a pull request cancels the run of the older one.

It is one job, which runs `bazel test //tests/...` on the Buildbarn cluster
([bazel.md](bazel.md)): every test, those on CPU and those on one and two GPUs.
The self-hosted runner only drives Bazel. The job uploads the build events of
the run (`jax-titan-bep`) and, when it fails, the logs of the tests.

**Forks.** A pull request from a fork is not tested: it would run on the
self-hosted runner, with access to the cluster. Run its tests from a branch of
this repository once its code has been reviewed.

A pull request also runs the workflow `Security scan (PR)`, which this page does
not cover.

## CPU tests and GPU tests

A test in `tests/` is a CPU test unless it is marked `gpu`:

```python
def test_on_cpu():  # no marker: a CPU test
  ...


@pytest.mark.gpu  # needs one GPU
def test_on_gpu():
  ...


@pytest.mark.gpu(4)  # needs four GPUs
def test_on_4_gpus():
  ...
```

Bazel runs the two kinds as separate targets, which `tests/BUILD.bazel`
declares: add the tag `gpu:N` when a file gets its first test for N GPUs
([bazel.md](bazel.md#targets)). The file's CPU target fails until it is there. [tests/conftest.py](../tests/conftest.py) makes
each pytest command run one kind:

- **`python -m pytest tests/`** runs the CPU tests, with JAX on 8 CPU devices,
  and never a `gpu` test.
- **`python -m pytest tests/ --gpus=N`** runs only the `gpu` tests, with JAX on
  ROCm, and skips those that need more than N GPUs. When JAX sees fewer than N
  GPUs, it stops with an error instead of running on CPU.

## Running the tests locally

With access to the cluster, run them as CI does ([bazel.md](bazel.md)). Without
it, the environment of [getting_started.md](getting_started.md) runs them with
pytest:

```bash
python -m pytest tests/             # the CPU tests
python -m pytest tests/ --gpus=1    # the GPU tests that need one GPU
```

pytest ends with a line for every skipped test and its reason.

### The shards of the slow files

Bazel runs a slow file's CPU tests in several shards.
[pytest-split](https://github.com/jerry-git/pytest-split) makes them from the
times in [tests/cpu_test_durations.json](../tests/cpu_test_durations.json); a
test with no time counts as an average one. To measure all the tests again:

```bash
python -m pytest tests/ --store-durations --clean-durations \
  --durations-path=tests/cpu_test_durations.json
```

## The packages CI installs

| Package | Fixed by | To update |
|---|---|---|
| JAX: its Python code, `jaxlib` and the ROCm PJRT and plugin wheels | `JAX_COMMIT` and `JAX_SHA256` in `MODULE.bazel`, from whose source Bazel builds them | Change both, and copy JAX's overrides and their patches from that commit |
| Shardy's MPMD package | The Shardy that XLA pins, through `bazel/third_party/shardy_mpmd.bzl` | Changes with the XLA commit |
| MaxDiffusion | `MAXDIFFUSION_COMMIT` in `MODULE.bazel` and `PINNED_COMMIT` in `jax_titan/models/adapters/maxdiffusion.py`, with `third_party/patches/maxdiffusion-*.patch` | Change both commits together |
| AtomRL and Tunix | `ATOMRL_COMMIT` and `TUNIX_COMMIT` in `MODULE.bazel` and in `jax_titan/rl/`; AtomRL's requirements are in the lock | Change both copies of a commit together |
| Every other Python package | `bazel/requirements_lock.txt`, at the versions of [.github/ci-constraints.txt](../.github/ci-constraints.txt) | Edit the versions, then run `bazel/update_lock.sh` |
| The ROCm of the GPU tests | `MODULE.bazel`: 10.2.0 | Change the tarball and its checksum |
| The container of the job and of the cluster's workers | The workflow and `.bazelrc` | Change the digest in both |
| GitHub Actions | Commit hashes in the workflow | Dependabot opens the pull requests |

### New wheels

Bazel builds JAX and Shardy's MPMD package from source, so a new commit or
patch needs no new wheels for CI. To publish wheels for use without a build:

1. Build the wheels with `scripts/build_jax_rocm.sh`
   ([getting_started.md](getting_started.md#3-build)).
2. Run `scripts/publish_ci_wheels.sh` on the host. It uploads the wheels as a
   draft release and writes their checksums to `.github/ci-wheels.sha256`.
3. Review the draft, and publish it with the `gh release edit` command the
   script prints.
## Pitfalls

- **Released wheels.** CI does not test them.
- **ROCm versions differ.** CI runs the GPU tests on ROCm 10.2.0, and the
  containers of [getting_started.md](getting_started.md) run 10.1.
- **Versions written twice.** `tests/test_bazel.py` fails when `MODULE.bazel` and
  the adapter name different MaxDiffusion, AtomRL or Tunix commits.
- **GPUs.** CI has targets for the counts that `tests/BUILD.bazel` tags, so far
  one and two GPUs. A test marked `gpu(4)` needs the tag `gpu:4`.
- **No autotuning.** Unless `XLA_FLAGS` is set, `--gpus` makes XLA run
  hipBLASLt's first choice for every GEMM
  (`--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false`). With XLA's
  defaults, compiling makes the GPU tests several times slower.
