# Continuous integration

What CI runs on every pull request and on `main`, how a test joins the CPU or
the GPU job, how to run the same tests locally, and how to update the packages
CI installs. The workflow is
[.github/workflows/ci.yml](../.github/workflows/ci.yml).

## The jobs

The workflow `CI` runs on every pull request and on every push to `main`. A
new push to a pull request cancels the run of the older one, and
`gh workflow run ci.yml --ref BRANCH` starts a run by hand.

| | CPU tests | AtomRL actor tests (CPU) | GPU tests (MI350) |
|---|---|---|---|
| Runner | Six of GitHub's `ubuntu-24.04`, with Python 3.12, each with a sixth of the tests | One of GitHub's `ubuntu-24.04`, with Python 3.12 | Self-hosted, with one gfx950 GPU, in the TheRock 10.1 container |
| JAX | jax, jaxlib and Shardy's MPMD package, built from source | The same | The same, with the two ROCm plugin wheels of that build |
| JAX-Titan | With MaxText and MaxDiffusion | With MaxText, PyTorch's CPU build, Ray, and AtomRL with the ATOM it imports, from ROCm/ATOM at `ATOMRL_COMMIT` | With MaxText, MaxDiffusion, and transformers and diffusers through torchax, with PyTorch's CPU build |
| Command | `python -m pytest tests/`, with the flags of [the split](#the-split-of-the-cpu-tests) | `python -m pytest tests/test_rl_*.py` | `python -m pytest tests/ --gpus=1` |
| Tests | Every test not marked `gpu`, on 8 CPU devices | The CPU tests of `jax_titan.rl`, with those that need AtomRL: the actor against AtomRL's trainer contract and setup checks, and the losses, packing, schedules and FP8 weight quantization against AtomRL's | The tests marked `gpu` that need one GPU |
| Time | About 10 minutes | About 5 minutes | About 8 minutes |

The jobs test one stack: the wheels of one release, and every other package
at the version [.github/ci-constraints.txt](../.github/ci-constraints.txt)
names, but for the AtomRL job's omegaconf, which AtomRL holds below 2.4. A
pull request also runs the workflow `Security scan (PR)`, which this page
does not cover.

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

The marker alone decides which job runs a test, so a new test needs no change
to `ci.yml`. [tests/conftest.py](../tests/conftest.py) makes each pytest
command run one kind:

- **`python -m pytest tests/`** runs the CPU tests, with JAX on 8 CPU devices,
  and never a `gpu` test.
- **`python -m pytest tests/ --gpus=N`** runs only the `gpu` tests, with JAX
  on ROCm, and skips those that need more than N GPUs. When JAX sees fewer
  than N GPUs, it stops with an error instead of running on CPU.

### The split of the CPU tests

On one runner the CPU tests take 30 to 55 minutes, most of it in a few dozen
tests that train. The job `CPU tests` therefore runs six times side by side,
as `CPU tests (1/6)` to `(6/6)`.
[pytest-split](https://github.com/jerry-git/pytest-split) gives each a group
of tests, chosen by the times in
[tests/cpu_test_durations.json](../tests/cpu_test_durations.json) so that all
take about as long. Every test runs in exactly one group.

A new test needs no entry in that file: pytest-split counts it as an average
test. When one group takes much longer than the others, measure all the tests
again and commit the file:

```bash
python -m pytest tests/ --store-durations --clean-durations \
  --durations-path=tests/cpu_test_durations.json
```

To run one group as CI does, copy the command of the step `Run tests` with the
group's number. To change the number of groups, change it in the job's name,
its `matrix` and `--splits`.

## Running the tests locally

The environment of [getting_started.md](getting_started.md) runs the same two
commands:

```bash
python -m pytest tests/             # the CPU job's tests
python -m pytest tests/ --gpus=1    # the GPU job's tests; needs a free GPU
```

When a test fails in CI and passes locally, two things can differ:

- **Skipped tests.** The MaxText and MaxDiffusion tests are skipped where
  those packages are not installed, and they run in CI, as do the tests that
  need AtomRL and torch, in the AtomRL job alone. Ideogram 4's
  comparisons with diffusers', transformers' and the Ideogram branch's models
  and Command A+'s comparisons with transformers' model and processor are
  skipped in CI: they are CPU tests, and the CPU job has neither `torch` nor
  that branch. They run only where these are installed. pytest ends with a
  line for every skipped test and its reason.
- **Package versions.** The step `Show installed versions` of each job prints
  every package it installed, to compare with `python -m pip freeze`.

For the CPU job's exact packages, run its `run:` lines in a new Python 3.12
environment, with `WHEELS` (the release's name), `GITHUB_REPOSITORY`
(`ROCm/jax-titan`), `GITHUB_WORKSPACE` (the checkout) and `RUNNER_TEMP` (an
empty directory) set.

## The packages CI installs

Every package CI installs has its version fixed in the repository:

| Package | Fixed by | To update |
|---|---|---|
| jax, jaxlib, the ROCm plugin wheels and Shardy's MPMD package | `WHEELS` in `ci.yml`, which names a release of this repository, and the checksums in `.github/ci-wheels.sha256` | Publish new wheels (below) |
| MaxText | `maxtext==0.2.6` in the `maxtext` extra of `pyproject.toml` | Change the pin, and its line in the constraints file |
| MaxDiffusion | `PINNED_COMMIT` in `jax_titan/models/adapters/maxdiffusion.py`, with `third_party/patches/maxdiffusion-*.patch` | Change the commit or the patches: every run applies them to a new checkout |
| transformers, diffusers, torchax and PyTorch | The `transformers` and `diffusers` extras of `pyproject.toml` and their lines in the constraints file; PyTorch's CPU build comes from `download.pytorch.org/whl/cpu` | Change the pins, then compare the adapters with PyTorch again ([adapters/transformers.md](adapters/transformers.md)) |
| AtomRL | `ATOMRL_COMMIT` in `jax_titan/rl/atomrl_worker.py`, a commit of ROCm/ATOM | Change the commit; the AtomRL job then tests the actor against that AtomRL |
| Ray, accelerate and the AtomRL job's omegaconf | The AtomRL job's install line in `ci.yml`, as in `docker/atomrl.Dockerfile`: Ray at the version of AtomRL's image, the others in AtomRL's ranges | Change both files together |
| Every other Python package | `.github/ci-constraints.txt` | Replace its lines, as its first lines say |
| ROCm 10.1 and the rest of the GPU job's system | The digest of the container image in `ci.yml` | Change the digest |
| GitHub Actions | Commit hashes in `ci.yml` | Dependabot opens the pull requests |

### New wheels

The wheels hold jaxlib with the patch of
[third_party/patches](../third_party/patches), built at the revisions of
`scripts/setup_sources.sh`. After a change to that patch or a revision, CI
keeps testing the old build until `WHEELS` names a new one:

1. Build the wheels with `scripts/build_jax_rocm.sh`
   ([getting_started.md](getting_started.md#3-build)).
2. Run `scripts/publish_ci_wheels.sh` on the host. It uploads the wheels as a
   draft release and writes their checksums to `.github/ci-wheels.sha256`.
3. Review the draft, and publish it with the `gh release edit` command the
   script prints.
4. Put the release's name into `WHEELS` in `ci.yml` and the wheels' URLs into
   `bazel/requirements.in`, run `bazel/update_lock.sh` ([bazel.md](bazel.md)), and
   commit them with the checksum file.

## Pitfalls

- **Old wheels.** A change to a jaxlib patch, or to a revision in
  `scripts/setup_sources.sh`, passes CI untested until `WHEELS` names a build
  that has it.
- **A package without a line.** pip installs a package that
  `.github/ci-constraints.txt` does not name at its newest version. Add its
  line together with a new dependency.
- **A new AtomRL.** CI tests the actor against the AtomRL of `ATOMRL_COMMIT`
  alone. A change to AtomRL's trainer contract after it passes here untested
  until the commit moves.
- **One GPU.** The runner gives a job one GPU, so CI skips a test marked
  `gpu(2)` or higher. Run it by hand on a node with that many GPUs, with
  `--gpus=N`.
- **No autotuning.** Unless `XLA_FLAGS` is set, `--gpus` makes XLA run
  hipBLASLt's first choice for every GEMM
  (`--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false`). With
  XLA's defaults, compiling makes the GPU tests several times slower.
- **Forks.** The GPU job does not run for a pull request from a fork: the
  self-hosted runner never runs a fork's code.
- **Memory.** The CPU runner has 16 GB of memory, and the tests peak near
  10 GB.
