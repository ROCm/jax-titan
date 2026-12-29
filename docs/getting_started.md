# Getting started

JAX-Titan runs in a TheRock ROCm container with JAX built from source, because
the stock jaxlib cannot compile Shardy MPMD programs without Pathways. All
build trees, the venv, data and logs live in `JAX_TITAN_ROOT`, which defaults to
`.jax_titan` next to this repository.

## 1. Container

On the host:

```bash
scripts/container.sh     # starts ${USER}_therock-10.1_jax_titan from
                         # ghcr.io/rocm/jax-base-ubu24.therock-10.1
docker exec -it -u ${USER} ${USER}_therock-10.1_jax_titan bash
```

The container mounts the repository's parent directory at the same path and
runs as your uid, so files keep their host owner.

## 2. Sources

`scripts/setup_sources.sh` creates these trees in `${JAX_TITAN_ROOT}/src` and
applies the jaxlib patch from `third_party/patches`:

| Tree | Revision | Patch |
|---|---|---|
| `jax` | ROCm/jax [`rocm-jaxlib-v0.12.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.2) (`bf8427aeb2`): the tag `jax-v0.12.2` with XLA pinned to the tree below | `jaxlib-ifrt-ir-on-pjrt.patch` |
| `xla` | ROCm/xla [`rocm-jaxlib-v0.12.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.12.2) (`34f9aac6d4`): the XLA that `jax-v0.12.2` pins and three ROCm commits | none |
| `shardy` | the commit pinned in that XLA's `third_party/shardy/workspace.bzl` (`b0fe9487`) | none |

The build script builds against the `xla` tree, which is the commit jax's
`MODULE.bazel` pins, so a change there is built. Shardy's C++ comes from XLA's
own archive of the pinned commit; the `shardy` tree is where step 4 installs
the MPMD Python package from.

To move an existing `JAX_TITAN_ROOT` to new revisions, remove its `jax`, `xla`
and `shardy` trees first (`git worktree remove --force` for a worktree): the
script leaves a tree that exists as it is, and warns when it lacks the tested
revision. Then build again and make a new `venv`. A second `JAX_TITAN_ROOT`
keeps the old stack beside the new one.

The operator providers JAX-AITER and JAX-Triton, and the Gluon GEMMs of
gfx950-gluon-tutorials, are git submodules in `third_party/`, pinned to tested
commits. JAX-AITER has AITER as its own submodule, which the `triton` provider
takes AITER's Triton kernels from:

```bash
git submodule update --init third_party/jax-triton third_party/gfx950-gluon-tutorials
git submodule update --init --recursive third_party/jax-aiter   # with AITER
```

Transformer Engine is not built from source: ROCm/maxtext publishes nightly
ROCm TransformerEngine wheels for ROCm 10.1, Python 3.12 and MI355X on its
[releases page](https://github.com/ROCm/maxtext/releases); step 4 installs
one.

## 3. Build

Inside the container, build the `jax`, `jaxlib`, `jax-rocm-plugin` and
`jax-rocm-pjrt` wheels for gfx950:

```bash
scripts/build_jax_rocm.sh                 # about 25 minutes on 256 cores
WHEELS=jaxlib scripts/build_jax_rocm.sh   # jaxlib only, about 2 minutes
```

The script follows the ROCm/xla `rocm-dev-infra` README: hermetic Clang and
the TheRock 10.0 tarball for the build. Runs use the container's ROCm 10.1.

## 4. Python environment

```bash
python3 -m venv --system-site-packages ${JAX_TITAN_ROOT}/venv
source ${JAX_TITAN_ROOT}/venv/bin/activate
D=${JAX_TITAN_ROOT}/src/jax/dist
pip install $D/jax-*.whl $D/jaxlib-*.whl
pip install --no-deps $D/jax_rocm10_plugin-*.whl $D/jax_rocm10_pjrt-*.whl
pip install optax scipy tiktoken pyarrow jaxtyping absl-py immutabledict typing_extensions chex
pip install --no-deps -e ${JAX_TITAN_ROOT}/src/shardy/shardy/integrations/python/jax/mpmd
# Optional, for TE operators: the ROCm/maxtext nightly TE wheel of 2026-11-02
# (TE 199f548960fa). It pins jax==0.12.0; --no-deps keeps the jax built above.
pip install --no-deps "https://github.com/ROCm/maxtext/releases/download/te-rocm-wheels-2026-11-02-199f548960fa/transformer_engine-2.20.0.dev0%2B199f54896-1.mi355-cp312-cp312-linux_x86_64.whl"
# Optional, for JAX-AITER operators: build the submodule against this jaxlib
# (prebuilt AITER JIT libraries, about two minutes).
git submodule update --init --recursive third_party/jax-aiter
scripts/build_jax_aiter.sh
# Optional, for the Triton and Gluon operators: Triton from PyPI, which has the
# AMD backend and Gluon, and JAX-Triton from its submodule.
pip install "triton==3.9.0"
pip install --no-deps -e third_party/jax-triton
```

`--system-site-packages` exposes the container's TheRock `rocm` wheels. In
every new shell, run `source scripts/env.sh`.

For MaxText models, install the `maxtext` extra from the repository root:
MaxText 0.2.6 and the packages its model code imports. Naming the installed
jax and jaxlib keeps pip from replacing the ones built above. In a
venv that already has flax 0.12.12 from PyPI, run `pip uninstall flax` first:
the extra pins a later commit of the same version, which pip would skip.

```bash
pip install -e ".[maxtext]" "jax==$(python -c 'import jax; print(jax.__version__)')" \
  "jaxlib==$(python -c 'import jaxlib; print(jaxlib.__version__)')"
```

For MaxDiffusion's FLUX.1, install MaxDiffusion from a checkout of the pinned
commit with the `maxdiffusion-*` patches from `third_party/patches`, without
its own requirements (PyTorch, TensorFlow and libtpu), then the
`maxdiffusion` extra:

```bash
M=${JAX_TITAN_ROOT}/src/maxdiffusion
git clone https://github.com/AI-Hypercomputer/maxdiffusion $M
git -C $M checkout 821afc364ac1889c1039112843f4f7a17c1bef7b
git -C $M apply $PWD/third_party/patches/maxdiffusion-*.patch
pip install --no-deps -e $M
pip install -e ".[maxdiffusion]" "jax==$(python -c 'import jax; print(jax.__version__)')" \
  "jaxlib==$(python -c 'import jaxlib; print(jaxlib.__version__)')"
```

JAX-Titan's own Ideogram 4 (`--model=ideogram4`) needs none of these. Its
tests against diffusers' and transformers' models run when `torch`,
`diffusers` 0.39 or later and a `transformers` with Qwen3-VL are installed,
and are skipped otherwise. Generating pictures and fine-tuning on images need
the `ideogram` extra (`pip install -e ".[ideogram]"`), for the text encoder's
tokenizer and image files, and a checkpoint in diffusers' layout, such as a
snapshot of `ideogram-ai/ideogram-4-fp8`, whose weights are under Ideogram's
non-commercial license. `--model=maxdiffusion:ideogram4` needs
MaxDiffusion's Ideogram branch in place of the pinned commit:
`yaomingamd/maxdiffusion` at `6db5c172` (branch `ymmu/ideogram_v4_training`),
which is not upstream.

JAX-Titan's own Command A+ (`--model=command-a-plus`) needs none of these
either. Its tests against transformers' model run when `torch` and
`transformers` 5.9 or later are installed, and are skipped otherwise; the one
against the published processor also needs `COMMAND_A_CHECKPOINT`, a
directory with the published checkpoint's tokenizer, chat template and image
settings. Generating text and caching conversations to fine-tune on need the
`command_a` extra (`pip install -e ".[command_a]"`), for the chat template,
the tokenizer and image files, and a checkpoint in the published layout, such
as a snapshot of `CohereLabs/command-a-plus-05-2026-bf16`.

JAX-Titan's own Qwen3-30B-A3B (`--model=qwen3-30b-a3b`) needs none of these
either. Its test against transformers' model runs when `torch` and a
`transformers` with `qwen3_moe` are installed, and is skipped otherwise. It
trains on a token file of Qwen3's tokenizer, which
`python -m jax_titan.data.text --tokenizer=DIR --name=qwen3` writes from a
directory with the published tokenizer, and `--init_from` takes a checkpoint
in the published layout, such as a snapshot of
`Qwen/Qwen3-30B-A3B-Thinking-2507`.

## 5. Runs

The node is shared, so check it is idle on the host first:
`scripts/gpus_free.sh`.

```bash
# One-time data preparation (CPU only).
python -m jax_titan.data.text

# Two-stage MLP step on two 4-GPU meshes, checked against jax.jit.
python examples/mpmd_two_mesh_spike.py --platform=rocm

# Llama pipeline step (microbatches, 1F1B) against a single-mesh reference.
python examples/llama_mpmd_parity.py --platform=cpu

# CPU tests: every schedule and layout against jax.jit, and checkpoint resume.
python -m pytest tests/

# Operator providers against native JAX on MI355X: outputs and gradients, on one
# GPU, under vmap, sharded, inside shard_map and inside an MPMD step, plus
# timings. Run TE and JAX-AITER in separate processes (see docs/pipelines.md).
# With --recipe, linear and swiglu quantized by it, also with their weights
# sharded as FSDP places them (fsdp_k, fsdp_n): fp8 on te fails these two,
# which is why the trainer refuses it with FSDP.
python -m jax_titan.ops.conformance --providers=te
python -m jax_titan.ops.conformance --providers=te --recipe=mxfp8
python -m jax_titan.ops.conformance --providers=te --recipe=fp8 --modes=single,vmap,sharded,mpmd
python -m jax_titan.ops.conformance --providers=aiter --modes=bench
python -m jax_titan.ops.conformance --providers=triton,gluon --modes=single,sharded,manual,mpmd,bench

# Llama 3.1 8B, 2 stages x 4 MI355X with data parallelism inside each,
# zero-bubble schedule, WikiText-103.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --pipeline_parallel=2 --data_parallel=4 \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=100

# The same with FSDP inside each stage, 17 and 15 layers per stage, and a
# checkpoint every 50 steps; rerunning it resumes from the latest checkpoint.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --pipeline_parallel=2 --stage_layers=17,15 \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=100 \
  --checkpoint_dir=${JAX_TITAN_ROOT}/checkpoints/llama8b --checkpoint_every=50

# The same model, weights and batches without the pipeline: one jax.jit
# program on all 8 GPUs, with replicated parameters (--data_parallel=8), or
# sharded ones without the flag (FSDP).
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --data_parallel=8 \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=100

# MaxText's Llama 3.1 8B (the maxtext extra) on the same data: MaxText's
# Transformer called whole, on all 8 GPUs with sharded state (FSDP), or
# replicated with --data_parallel=8. A model of another repository has no
# pipeline (docs/adapters).
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=maxtext:llama3.1-8b \
  --microbatches=1 --microbatch_size=32 --seq_len=2048 --steps=100

# From pretrained weights: convert Hugging Face's Llama 3.1 8B once with
# MaxText's converter (needs a Hugging Face token with access to the model, or
# --hf_model_path to a local copy), then start from the converted parameters.
HF_AUTH_TOKEN=$HF_TOKEN python -m maxtext.checkpoint_conversion.to_maxtext \
  ${JAX_TITAN_ROOT}/src/maxtext/src/maxtext/configs/base.yml model_name=llama3.1-8b \
  base_output_directory=${JAX_TITAN_ROOT}/checkpoints/llama3.1-8b-hf hardware=cpu \
  skip_jax_distributed_system=True scan_layers=True --lazy_load_tensors=True
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=maxtext:llama3.1-8b \
  --microbatches=1 --microbatch_size=32 --seq_len=2048 \
  --init_from=${JAX_TITAN_ROOT}/checkpoints/llama3.1-8b-hf/0/items --steps=100

# A pipeline's no-pipeline reference for Gate 0: the same stages, weights and
# batches as one data-parallel jax.jit program.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --num_stages=2 --data_parallel=8 \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=10 --run_dir=runs/dp

# Any other MaxText model, here Qwen3-8B, the same way. The token files are
# the model's own (see the data preparation below); the defaults of --data and
# --eval_data hold Llama 3's token ids.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=maxtext:qwen3-8b \
  --microbatches=1 --microbatch_size=32 --seq_len=2048 --steps=100 \
  --data=${JAX_TITAN_ROOT}/data/wikitext103_train.qwen3.bin \
  --eval_data=${JAX_TITAN_ROOT}/data/wikitext103_validation.qwen3.bin

# Any run with --run_dir records the scaling book's training metrics (step
# records and timeline, env.json, GPU power, validation with --eval_every) and
# writes results.json; docs/metrics.md lists them and the tools that read them.
# Here the pipeline to set against the reference above; then compare the
# first 10 steps' losses.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --pipeline_parallel=2 --data_parallel=4 \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=10 --run_dir=runs/pp2
python -m jax_titan.observability.summarize --gate0 runs/dp runs/pp2 \
  --gate0_steps 10 --gate0_rtol 2e-3

# MaxText's Llama against JAX-Titan's own, trained alike: the same arguments
# but --model, and then their losses and speed side by side
# (docs/adapters/comparison.md).
ARGS="--microbatches=1 --microbatch_size=32 --seq_len=2048 --steps=100"
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b $ARGS --run_dir=runs/jax-titan
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=maxtext:llama3.1-8b $ARGS --run_dir=runs/maxtext
python -m jax_titan.observability.compare runs/jax-titan runs/maxtext

# MaxDiffusion's FLUX.1-dev (12B) on synthetic 512x512 batches: noised random
# latents and text embeddings, with the flow-matching loss.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=maxdiffusion:flux-dev \
  --microbatches=1 --microbatch_size=8 --resolution=512 --steps=30 --lr=1e-5

# JAX-Titan's own FLUX.1-dev (12B) on the same synthetic batches, with FSDP
# over all GPUs and no pipeline; docs/recipes/flux.md has the recipe.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=flux-dev \
  --microbatches=1 --microbatch_size=8 --resolution=512 --steps=30 --lr=1e-5

# JAX-Titan's own Ideogram 4 (9.3B) on synthetic 1024x1024 batches, with FSDP
# over all GPUs and no pipeline; docs/recipes/ideogram4.md has the recipe.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=ideogram4 \
  --microbatches=1 --microbatch_size=8 --steps=30 --lr=1e-5

# A picture from Ideogram 4's published weights, on one GPU; the recipe also
# fine-tunes the model on images.
HIP_VISIBLE_DEVICES=0 python -m jax_titan.models.ideogram.generate --checkpoint=$CKPT \
  --prompt=@examples/ideogram4_caption.json --out=picture.png

# An answer from Command A+'s published weights (218.75B) about a picture, on 4
# GPUs; docs/recipes/command_a_plus.md also trains a reduced size of the model
# and fine-tunes the published weights on conversations.
HIP_VISIBLE_DEVICES=0,1,2,3 python -m jax_titan.models.command_a.generate --checkpoint=$CKPT \
  --prompt="What is in this image?" --image=docs/images/ideogram4_retriever.jpg

# JAX-Titan's own Qwen3-30B-A3B (30.53B) on WikiText-103 in Qwen3's tokens,
# with FSDP over all GPUs and no pipeline; docs/recipes/qwen3_30b_a3b.md has
# the recipe, which also starts from the published weights.
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=qwen3-30b-a3b \
  --microbatches=1 --microbatch_size=32 --seq_len=2048 --steps=30 \
  --data=${JAX_TITAN_ROOT}/data/wikitext103_train.qwen3.bin \
  --eval_data=${JAX_TITAN_ROOT}/data/wikitext103_validation.qwen3.bin
```

`--model_overrides` takes a JSON object of MaxText config, FLUX.1 transformer,
Ideogram 4, Command A+ or Qwen3-30B-A3B config settings, for example
`'{"base_num_decoder_layers": 4}'` for a 4-layer MaxText model. MaxText's
`mistral-7b` config takes `'{"rope_max_timescale": 10000}'` to match the
published Mistral 7B v0.1 weights ([adapters/maxtext.md](adapters/maxtext.md)).
A key that the configuration of a JAX-Titan model does not have is refused.
The options of a run that are no part of a model's configuration are flags of
their own: `--dtype` for the compute dtype of a JAX-Titan model and of a
`transformers:` or `diffusers:` model, `--timestep_mean` and `--timestep_std`
for JAX-Titan's Ideogram 4, and `--image_tiles` and `--freeze` for Command A+
([recipes/command_a_plus.md](recipes/command_a_plus.md)).

`--ops` picks operator providers per op, with native JAX as the fallback:
`--ops=attention=te` runs TE's fused attention,
`--quantization=mxfp8 --ops=attention=te,linear=te,swiglu=te` adds TE's MXFP8
GEMMs ([quantization.md](quantization.md)), and
`--ops=rms_norm=triton,rope=triton,linear=gluon` runs AITER's Triton RMSNorm and
RoPE with Gluon GEMMs. Providers whose kernels cannot run under `jax.vmap`
(TE's GEMMs, JAX-AITER, and the `triton` and `gluon` providers) need
`--per_device=shard_map` when gradients are reduced per step; without it a
BF16 call falls back to native and a quantized one stops the run, and the
trainer prints what each op ran on after compiling.

A run without a flag of parallelism is FSDP over all GPUs, with no pipeline;
`--pipeline_parallel=N` makes it a pipeline of N device meshes, and
`--data_parallel` and `--tensor_parallel` set what runs inside each.
[pipelines.md](pipelines.md) describes these flags, the models that take
each, the schedules, the layouts inside a device mesh (`--data_parallel`,
`--tensor_parallel`, `--stage_layers`, `--reduce_grads`), `--show_placement`
and checkpointing.

Before a large run, the budget planner estimates its time, GPU-hours, energy
and memory, on one GPU type or several side by side (CPU only;
[planning.md](planning.md)):

```bash
python -m jax_titan.planning.budget --model=maxtext:llama3.1-70b --tokens=15e12 \
  --gpu=MI300X,MI325X,MI355X --gpus=2048 --tp=8 --fsdp
python -m jax_titan.planning.budget --model=llama3.1-8b --tokens=2e12 \
  --gpu=MI325X --gpus=256 --seq_len=2048 --from_run=runs/pp2
```

When a job is done, free the GPUs for the next user. On the host,
`scripts/cleanup_after_train.sh` shows what it would do: stop your JAX-Titan
processes, remove your stale RCCL segments in `/dev/shm`, and remove the
checkpoint directories you name with `--checkpoint`. Rerun it with `--yes` to
apply. It never touches other users' processes or files.

Prepare the training data once with `python -m jax_titan.data.text`, which
downloads WikiText-103 and writes Llama 3 token ids to `${JAX_TITAN_ROOT}/data`.
The tokenizer comes from a sibling MaxText checkout (override with
`JAX_TITAN_LLAMA3_TOKENIZER`). A model with another tokenizer trains on its
own token ids: `python -m jax_titan.data.text --tokenizer=DIR --name=qwen3`
reads the tokenizer of a published model from `DIR`, a download of its
`tokenizer.json` and `config.json` from the Hugging Face Hub, and writes
`wikitext103_train.qwen3.bin` and `wikitext103_validation.qwen3.bin`, which
`--data` and `--eval_data` take; a `maxtext:` model with another vocabulary
than Llama 3's is refused without them. It needs the `tokenizers` package,
which the `maxtext` extra installs.

[tools.md](tools.md) lists every script, command-line tool and agent skill by
the stage of a training job it serves.

## Results

[pipelines.md](pipelines.md#results-2026-11-05-8x-mi355x) has the step time,
memory and bubble of every schedule and layout on 8x MI355X. For Llama 3.1
8B with 65,536 tokens per step, the 2-stage zero-bubble pipeline takes 1.43 s
per step with 17 and 15 layers per stage, 1F1B takes 1.68 s, and the same
step without a pipeline takes 0.83 s with data parallelism and 0.80 s with
FSDP.
