# Continuous integration

What CI runs, which tests need a GPU, how to run them locally, and how to update
what CI installs. There are two workflows:
[.github/workflows/jax_titan_ci.yml](../.github/workflows/jax_titan_ci.yml),
which tests every pull request with Bazel, and
[.github/workflows/jax_titan_nightly.yml](../.github/workflows/jax_titan_nightly.yml),
which builds the wheels and tests them with pip and pytest, once a night and on
a pull request that changes what it builds or installs.

## The pull request workflow

The workflow `JAX-Titan CI` runs on every pull request and on every push to
`main`, and `gh workflow run jax_titan_ci.yml --ref BRANCH` starts it by hand. A
new push to a pull request cancels the run of the older one.

It is one job, which runs `bazel test //tests/...` on the Buildbarn cluster
([bazel.md](bazel.md)): every test, those on CPU and those on one and two GPUs.
The self-hosted runner only drives Bazel. When the job fails, it uploads the logs
of the tests. The build events are in the build portal alone: they hold the
runner's environment variables, and anyone can download an artifact of this
repository.

**Forks.** A pull request from a fork is not tested: it would run on the
self-hosted runner, with access to the cluster. Run its tests from a branch of
this repository once its code has been reviewed.

The workflow `Pylint` ([pylint.yml](../.github/workflows/pylint.yml)) checks every
push on the Python versions that JAX supports, with none of the packages the code
imports installed. [.pylintrc](../.pylintrc) says what it leaves out: style, and
`third_party/`. To run it, in an environment that holds Pylint alone:

```bash
pip install pylint==4.2.1
pylint $(git ls-files '*.py')
```

A pull request also runs the workflow `Security scan (PR)`, which this page does
not cover.

The workflow `ShellCheck` ([shellcheck.yml](../.github/workflows/shellcheck.yml))
checks the shell scripts outside `third_party/` on every pull request and every
push to `main`. Where a message does not apply, put a `# shellcheck disable=` with
the reason above the line.

## The nightly workflow

The pull request workflow runs the tests against JAX's and Shardy's Python
sources inside Bazel and installs nothing, so nothing there runs the wheels
themselves. The workflow `JAX-Titan nightly`
([jax_titan_nightly.yml](../.github/workflows/jax_titan_nightly.yml)) does: it
is the install of [getting_started.md](getting_started.md) in four jobs, which
is what CI ran on every pull request before Bazel. It starts at 02:41 UTC, and
`gh workflow run jax_titan_nightly.yml` starts it by hand.

The job `Wheels` runs `scripts/build_jax_titan.sh` on the cluster and uploads
its `${DIST}` as three artifacts, so that everything installed below is built
here, not downloaded from a release or from a checkout of its own.
[bazel.md](bazel.md#dependencies) has the diagram of where the versions come
from and why they are written down once:

| Artifact | What it holds | Who takes it |
|---|---|---|
| `wheels` | `jax`, `jaxlib`, `shardy_mpmd`, `maxdiffusion.tar.gz` and `tunix.tar.gz` | Every test job |
| `rocm-wheels` | `jax_rocm10_plugin` and `jax_rocm10_pjrt` | The GPU job |
| `atomrl` | `atomrl.tar.gz` | The AtomRL job |

Three of the dependencies publish no wheel, so Bazel packs the tree it fetched and
the jobs unpack that:

- `//:maxdiffusion_tar` holds MaxDiffusion at `MAXDIFFUSION_COMMIT` with the
  `maxdiffusion-*` patches applied. The jobs `pip install --no-deps -e` it,
  since its own requirements name PyTorch and TensorFlow.
- `//:tunix_tar` holds Tunix's `tunix/` package at `TUNIX_COMMIT`. The jobs
  untar it straight into `site-packages` rather than installing it, because
  Tunix's requirements pin JAX below the one built here, and
  `jax_titan.rl.tunix_loss` needs its sources alone.
  [docker/atomrl.Dockerfile](../docker/atomrl.Dockerfile) puts it on the path
  the same way.
- `//:atomrl_tar` holds AtomRL, its example configs and the `atom` package it
  imports at `ATOMRL_COMMIT`. The AtomRL job puts it on `PYTHONPATH`.

The `jax_titan` wheel of the build is not used: the jobs install this checkout
with `pip install -e`, as CI did before.

| | CPU tests | GPU tests (MI350) |
|---|---|---|
| Runner | Six of GitHub's `ubuntu-24.04`, each with a sixth of the tests | Self-hosted, with one gfx950 GPU, in the TheRock 10.1 container |
| JAX | `jax`, `jaxlib` and `shardy_mpmd` of the `Wheels` job | The same, with that build's two ROCm wheels |
| JAX-Titan | `pip install -e` with the extras `test,plots,maxtext,maxdiffusion,command_a,ideogram,mlperf` | `pip install -e` with `test,maxtext,maxdiffusion,transformers,diffusers,command_a`, so transformers and diffusers run through torchax on PyTorch's CPU build |
| Command | `python -m pytest tests/`, in six groups of about equal time that pytest-split makes from [tests/cpu_test_durations.json](../tests/cpu_test_durations.json) | `python -m pytest tests/ --gpus=1` |

The job `AtomRL actor tests (CPU)` is a third one, on one `ubuntu-24.04` runner. It
installs the same wheels with the extras `test,maxtext,atomrl`, which bring
PyTorch's CPU build and Ray, and runs `tests/test_rl_*.py`. It passes
`--fail-on-skip`, so a test that skips for a missing package fails the job.

The jobs take every other package at the version
[.github/ci-constraints.txt](../.github/ci-constraints.txt) names, and install
into a Python 3.12, which is what the wheels are built for: the CPU jobs take
one from `actions/setup-python`, and the GPU job the container's, in a virtual
environment made with `--system-site-packages`, since the container's ROCm is a
set of Python packages.

It also runs on a pull request that changes what it builds or installs, so that
such a change is tested before it merges rather than a night later. Its `paths`
are the files this run reads and the Bazel workflow does not: the workflow
itself, `.github/ci-constraints.txt`, `pyproject.toml` and its extras,
`BUILD.bazel`, `MODULE.bazel` and its lock, `.bazelrc`, `.bazelversion`,
`scripts/build_jax_titan.sh`, `bazel/BUILD.bazel`,
`bazel/build_jax_titan_wheel.py`, `bazel/platforms/`, `bazel/third_party/`,
`third_party/patches/` and `jax_titan/BUILD.bazel`. A change to `tests/` or to
the code of `jax_titan` does not start it, because the Bazel workflow runs the same tests on
every pull request.

**Forks.** The `Wheels` job needs the cluster, so it does not run for a pull
request from a fork, and the test jobs are skipped with it.

GitHub runs a scheduled workflow from the default branch only, and offers
`workflow_dispatch` only for a file that is already on it. The workflow is in
its own `paths`, so a change to it is run by the pull request that makes it.

### What the nightly does not install

A test target in [tests/BUILD.bazel](../tests/BUILD.bazel) names the package
groups it needs, and the nightly installs the matching extras of
`pyproject.toml`. The two lists do not agree everywhere, and where they do not
the tests **skip rather than fail**, so the nightly stays green while covering
less.

Under Bazel this cannot happen: `--fail-on-skip` turns a skip nobody declared
into a failure ([bazel.md](bazel.md#targets)). In the
nightly only the AtomRL job passes that option, so the gaps below are held by
this table alone. Check it before changing an extra above:

| Not installed | Where | Tests that skip | Why not |
|---|---|---|---|
| `atomrl`, with PyTorch and Ray | CPU and GPU jobs | 88 cases of `tests/test_rl_*.py`, in the CPU job | The AtomRL job runs them, on one runner instead of six. |
| `transformers` | CPU job | `test_transformers_adapter`, `test_qwen3`, `test_mlperf_training`, `test_command_a*` | Deliberate, and inherited from the pre-Bazel CI: PyTorch on six CPU runners, and these compare against a reference implementation the GPU job already runs. |
| `diffusers` | CPU job | `test_flux`, `test_flux2_vae`, `test_counters`, `test_grad_norm` | The same. |

`tunix` is the one that was fixed rather than written down: `jax_titan/rl/`
imports it, and nothing outside the ATOM image used to install it, so every one
of the 20 cases of `test_rl_tunix_loss.py` skipped in a pip environment.
`//:tunix_tar` is why they no longer do.

A skip is silent in a green run, so `addopts` in `pyproject.toml` carries
`-rfEs`: every job's log ends with a line per skipped test and its reason. Read
it before concluding that a green nightly ran what you changed.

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
| The ROCm of the wheel build and the GPU tests | `.bazelrc` and `MODULE.bazel`: 10.1.0 | Change the tarball and its checksum in both |
| The container of the job and of the cluster's workers | `jax_titan_ci.yml` and `.bazelrc` | Change the digest in both |
| GitHub Actions | Commit hashes in the workflows | Dependabot opens the pull requests |
| The containers of the nightly's jobs | The digests in `jax_titan_nightly.yml`: the build image of `jax_titan_ci.yml` for `Wheels`, and TheRock for the GPU job | Change the digest |

### New wheels

Both workflows build JAX and Shardy's MPMD package from source, so a new commit
or patch needs no new wheels for either. `docker/atomrl.Dockerfile` installs a
release, and keeps installing the old one until it is replaced:

1. Build the wheels with `scripts/build_jax_titan.sh`
   ([getting_started.md](getting_started.md#3-build)).
2. Run `scripts/publish_ci_wheels.sh` on the host. It uploads the wheels as a
   draft release and writes their checksums to `.github/ci-wheels.sha256`.
3. Review the draft, and publish it with the `gh release edit` command the
   script prints.
4. Put the release's name into `WHEELS` in `docker/atomrl.Dockerfile`, and
   commit it with the checksum file.

## Pitfalls

- **Released wheels.** CI does not install them. The nightly builds its own
  from the sources of the branch, so a release on the releases page can lag the
  patches and pinned commits that CI tests.
- **Versions written twice.** `tests/test_bazel.py` fails when `MODULE.bazel` and
  the adapter name different MaxDiffusion, AtomRL or Tunix commits.
- **GPUs.** CI has targets for the counts that `tests/BUILD.bazel` tags, so far
  one and two GPUs. A test marked `gpu(4)` needs the tag `gpu:4`.
- **No autotuning.** Unless `XLA_FLAGS` is set, `--gpus` makes XLA run
  hipBLASLt's first choice for every GEMM
  (`--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false`). With XLA's
  defaults, compiling makes the GPU tests several times slower.
