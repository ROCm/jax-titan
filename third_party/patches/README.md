# Patches

JAX-Titan applies these patches to its upstream dependencies until the changes
land upstream.

| Patch | Applies to | Change | Upstream |
|---|---|---|---|
| `jaxlib-ifrt-ir-on-pjrt.patch` | jax-ml/jax | Compile IFRT IR MPMD programs on PJRT-backed IFRT clients | [jax-ml/jax#42394](https://github.com/jax-ml/jax/pull/42394), open |
| `xla-socket-transfer-copy-on-enobufs.patch` | openxla/xla | Socket cross-host transfers (the CPU backend's) copy the rest of a message when a `MSG_ZEROCOPY` send fails with `ENOBUFS`, past `RLIMIT_MEMLOCK` or `net.core.optmem_max`, where they dropped it without an error and the receiver waited for ever | |
| `maxdiffusion-optional-torch.patch` | AI-Hypercomputer/maxdiffusion | Import the PyTorch weight converter only when loading PyTorch weights, so Flax models import without PyTorch | |
| `maxdiffusion-flux1-guidance-embedding.patch` | AI-Hypercomputer/maxdiffusion | FLUX.1 with guidance (FLUX.1-dev): project timestep and guidance to sinusoids once, as before the FLUX.2 Klein change `64450df4`, instead of twice | |

A JAX-AITER patch here, `jax-aiter-*.patch`, would apply to the commit of the
`third_party/jax-aiter` submodule, and `scripts/build_jax_aiter.sh` applies one
before it builds: after a patch changes, build JAX-AITER again. CI does not
build JAX-AITER.

The jaxlib patch applies to `JAX_COMMIT` of `MODULE.bazel`, on the branch
`rocm-jaxlib-v0.12.2` of ROCm/jax, and the XLA patch to its `XLA_COMMIT`.
Bazel applies all these patches to what it fetches, so CI tests a changed
patch as it is.

Patches that landed upstream and are gone from here, in the revisions JAX
v0.12.2 pins for XLA and Shardy, and in the submodule's commit for JAX-AITER:

- JAX-AITER: MXFP4 GEMMs right on one device, with the Hadamard transform, and
  under FSDP, [ROCm/jax-aiter#48](https://github.com/ROCm/jax-aiter/pull/48)
  (`2403d4d5`).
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
