# Patches

JAX-Titan applies these patches to its upstream dependencies until the changes
land upstream.

| Patch | Applies to | Change | Upstream |
|---|---|---|---|
| `jaxlib-ifrt-ir-on-pjrt.patch` | jax-ml/jax | Compile IFRT IR MPMD programs on PJRT-backed IFRT clients | |
| `shardy-mpmd-oss-mlir-import.patch` | openxla/shardy | Import MLIR from JAX in the MPMD JAX API | |
| `shardy-mpmd-parse-partitioning-options.patch` | openxla/shardy | Pass every boolean MPMD partitioning option to the partitioner. jaxlib dropped five of them silently, including `mpmd_merge_inferred_after_scheduling` | |
| `triton-mfma-schedule-transposed-lds.patch` | triton-lang/triton | Charge gfx950 transposed LDS reads one MFMA issue slot so the opt-in scheduler hides both lane-group phases | |
| `triton-mfma-schedule-permutation.patch` | triton-lang/triton | Interleave gfx950 lane-local MFMA operand permutations proportionally with global loads and LDS reads | |
| `triton-mfma-row-major-lds.patch` | triton-lang/triton | Add an opt-in gfx950 MFMA lane mapping and BF16 in-register conversion for row-major LDS operands | |
| `jax-triton-extern-libs.patch` | jax-ml/jax-triton | Make external LLVM bitcode libraries content-addressed, hashable compiler options | |
| `jax-triton-gluon-language-stages.patch` | jax-ml/jax-triton | Compile Gluon IR through Triton's Gluon-specific stage sequence instead of treating it as Triton IR | |
| `gluon-native-layout-wgrad.patch` | ROCm/gfx950-gluon-tutorials | Add row-major B and column-major A variants for JAX-Titan’s stored operands and weight gradients | |
| `mori-gluon-cco.patch` | ROCm/mori | Generate Gluon builtins for every CCO device symbol and add LSA/SDMA method facades | |
| `maxdiffusion-optional-torch.patch` | AI-Hypercomputer/maxdiffusion | Import the PyTorch weight converter only when loading PyTorch weights, so Flax models import without PyTorch | |
| `maxdiffusion-flux1-guidance-embedding.patch` | AI-Hypercomputer/maxdiffusion | FLUX.1 with guidance (FLUX.1-dev): project timestep and guidance to sinusoids once, as before the FLUX.2 Klein change `64450df4`, instead of twice | |
| `mori-local-rdma-headers.patch` | ROCm/mori | Accept a pinned local rdma-core include tree when the container has no system libibverbs development package | |

jaxlib compiles Shardy's MPMD partitioner from the Shardy source tree, so
`scripts/build_jax_rocm.sh` builds against the patched `shardy` worktree
instead of the archive XLA pins.

CI runs the tests on wheels built with the jaxlib and Shardy patches. After
changing one of them, or a revision in `scripts/setup_sources.sh`, publish new
wheels ([docs/ci.md](../../docs/ci.md#new-wheels)), or CI keeps testing the
old build. The MaxDiffusion patches need no such step: every CI run applies
them to a new checkout.

The XLA patch that accepted the ROCm platform in the IFRT IR atom program
passes is gone: it landed upstream as
[openxla/xla#52290](https://github.com/openxla/xla/pull/52290) (`dfca2c9`).

The MaxDiffusion patches apply to the pinned commit `821afc36`. Since
`64450df4`, FLUX.1-dev embeds its timestep and guidance twice, and its forward
pass fails with a shape error. With the patch, the embedding matches the code
before `64450df4` exactly, parameter names included. FLUX.1-schnell does not
use guidance and is unaffected.

The JAX, Shardy, JAX-Triton and MaxDiffusion patches contain and modify
Apache-2.0 code and are provided under that license. The Triton, MORI and
Gluon tutorial patches contain and modify MIT-licensed code and are provided
under their respective upstream licenses.
