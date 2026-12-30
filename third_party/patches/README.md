# Patches

JAX-Titan applies these patches to its upstream dependencies until the changes
land upstream.

| Patch | Applies to | Change | Upstream |
|---|---|---|---|
| `jaxlib-ifrt-ir-on-pjrt.patch` | jax-ml/jax | Compile IFRT IR MPMD programs on PJRT-backed IFRT clients | [jax-ml/jax#42394](https://github.com/jax-ml/jax/pull/42394), open |
| `maxdiffusion-optional-torch.patch` | AI-Hypercomputer/maxdiffusion | Import the PyTorch weight converter only when loading PyTorch weights, so Flax models import without PyTorch | |
| `maxdiffusion-flux1-guidance-embedding.patch` | AI-Hypercomputer/maxdiffusion | FLUX.1 with guidance (FLUX.1-dev): project timestep and guidance to sinusoids once, as before the FLUX.2 Klein change `64450df4`, instead of twice | |
| `jax-aiter-mxfp4-gemm-correctness.patch` | ROCm/jax-aiter | MXFP4 GEMMs: the weight shuffled once on one device, the Hadamard transform on both operands of a GEMM, a contraction that is not a multiple of 256 refused, and the activation and gradient cast to layouts that FSDP's reshards keep | [ROCm/jax-aiter#48](https://github.com/ROCm/jax-aiter/pull/48), open |

The JAX-AITER patch applies to the commit of the `third_party/jax-aiter`
submodule, and `scripts/build_jax_aiter.sh` applies it before it builds: after
the patch changes, build JAX-AITER again. CI does not build JAX-AITER.

The jaxlib patch applies to the revision of `scripts/setup_sources.sh`, the
branch `rocm-jaxlib-v0.12.2` of ROCm/jax.

CI runs the tests on wheels built with the jaxlib patch. After changing it, or
a revision in `scripts/setup_sources.sh`, publish new
wheels ([docs/ci.md](../../docs/ci.md#new-wheels)), or CI keeps testing the
old build. The MaxDiffusion patches need no such step: every CI run applies
them to a new checkout.

Patches that landed upstream and are gone from here, all in the revisions JAX
v0.12.2 pins:

- XLA: accept the ROCm platform in the IFRT IR atom program passes,
  [openxla/xla#52290](https://github.com/openxla/xla/pull/52290) (`dfca2c9`).
- Shardy: pass every boolean MPMD partitioning option to the partitioner,
  [openxla/shardy#1821](https://github.com/openxla/shardy/pull/1821)
  (`330568b6`).
- Shardy: import MLIR from JAX in the MPMD JAX API,
  [openxla/shardy#1822](https://github.com/openxla/shardy/pull/1822)
  (`449ee45d`).

The MaxDiffusion patches apply to the pinned commit `821afc36`. Since
`64450df4`, FLUX.1-dev embeds its timestep and guidance twice, and its forward
pass fails with a shape error. With the patch, the embedding matches the code
before `64450df4` exactly, parameter names included. FLUX.1-schnell does not
use guidance and is unaffected.

The patches contain and modify code from those projects, which are licensed
under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
They are provided under that license, not the MIT license that covers the rest
of JAX-Titan.
