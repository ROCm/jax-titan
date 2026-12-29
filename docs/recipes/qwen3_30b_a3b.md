# Recipe: Qwen3-30B-A3B with FSDP on 8x MI350X

Qwen3-30B-A3B is an open-weight language model of the Qwen team, of 30.53B
parameters. It is a sparse mixture-of-experts transformer: in each of its 48
layers a router sends a token to 8 of 128 experts. JAX-Titan has it as its
own model (`models/qwen3_moe.py`), written after transformers'
`Qwen3MoeForCausalLM` 5.23.0: it trains the model on text, from random
weights or from the published ones. It generates no text yet
([Known limits](#known-limits)).

## Running the recipe

`CKPT` is a snapshot of `Qwen/Qwen3-30B-A3B-Thinking-2507` (Apache-2.0), 61
GB in bf16. Training from random weights reads its tokenizer alone.

### Training on text

```bash
python -m jax_titan.data.text --tokenizer=$CKPT --name=qwen3
export JAX_TITAN_LAUNCH_TIME=$(date +%s.%N)
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" \
  python -m jax_titan.trainer.train --model=qwen3-30b-a3b \
  --microbatches=1 --microbatch_size=32 --seq_len=2048 --steps=300 --eval_every=50 \
  --data=$JAX_TITAN_ROOT/data/wikitext103_train.qwen3.bin \
  --eval_data=$JAX_TITAN_ROOT/data/wikitext103_validation.qwen3.bin \
  --run_dir=runs/qwen3-30b-a3b
python -m jax_titan.observability.summarize runs/qwen3-30b-a3b
```

- **Model:** `qwen3-30b-a3b` has the published model's sizes, 30.53B
  parameters: 48 layers of width 2,048, 32 query heads and 4 key-value heads
  of 128 dimensions, 128 experts of width 768 per layer, and a vocabulary of
  151,936 tokens. `--model_overrides` takes config fields, and `--dtype` sets
  the compute dtype.
- **Layout:** FSDP over the 8 GPUs in one `jax.jit` program, no pipeline.
  The parameters and AdamW's state take 366 GB in fp32, which FSDP spreads
  over the GPUs. Data parallelism holds all of it on every GPU, so
  `--data_parallel` takes reduced sizes of the model only.
- **Batch:** 32 sequences of 2,048 tokens per step, 65,536 tokens.
- **Precision:** fp32 parameters and AdamW state, bf16 compute;
  `--dtype=float32` computes in fp32.
- **Optimizer:** AdamW at 3e-4 after 10 warmup steps, then a cosine decay to
  3e-5 at the last step; weight decay 0.1 on all but the norm weights;
  gradient norm clipped at 1.0.
- **Data:** windows of WikiText-103 in Qwen3's tokens. The first command
  writes the token files from `$CKPT`, a directory with the published
  tokenizer; the trainer refuses its default token files, which hold Llama
  3's tokens. `--data=synthetic` takes random tokens.
- **Weights:** random: normal with a standard deviation of 0.02, the kernels
  that write to the residual stream scaled by (2 x 48)^-0.5, norm weights one.
- **Experts:** every token goes through all 128 experts of a layer, and those
  its router did not choose are weighted by zero: the published model's
  result at the cost of every expert.

### Starting from the published weights

```bash
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" \
  python -m jax_titan.trainer.train --model=qwen3-30b-a3b --init_from=$CKPT \
  --microbatches=1 --microbatch_size=8 --seq_len=1024 --steps=2 \
  --data=$JAX_TITAN_ROOT/data/wikitext103_validation.qwen3.bin \
  --run_dir=runs/qwen3-30b-a3b-published
```

- **Config:** the model takes its sizes from the checkpoint's `config.json`,
  and refuses a variant of transformers' model that it does not compute, such
  as one with a sliding window or with dense layers among the sparse ones.
- **Placement:** each tensor is read straight onto the GPUs that hold it, and
  transposed and cast to fp32 there. Reading the 16 files and making the
  optimizer's state took 87 s in one run and 23 s in the next.
- **What the command shows:** the loss at step 0 is the published model's on
  the trainer's first batch ([Correctness](#the-loss-of-the-published-weights)).
  Training on from these weights was not run beyond these two steps.
- **Saved parameters:** `--save_params=DIR` writes the parameters after the
  last step, 122 GB at this size, and `--init_from=DIR` reads them again.
  This was run at a small size only.

## Correctness

### The loss of the published weights

The published weights give PyTorch's loss. Both sides compute the mean
cross-entropy of the batch the trainer draws at step 0 from WikiText-103's
validation split, 8 sequences of 1,024 tokens: the command above, with
`--dtype=float32` for the first row, under FSDP on 8 MI350X, against
transformers 5.23.0's model in PyTorch 2.10.0 on CPU.
PyTorch's bf16 row holds bf16 weights; JAX-Titan's holds fp32 weights and
computes in bf16.

| Compute | PyTorch | JAX-Titan | Difference | Peak HBM per GPU |
|---|---|---|---|---|
| fp32 | 2.107349 | 2.107371 | 2.2e-05 | 61.4 GiB |
| bf16 | 2.106362 | 2.107165 | 8.0e-04 | 59.7 GiB |

- **In fp32 the loss is PyTorch's within 2.2e-5.** The two adapters that run
  this model, MaxText's and transformers', gave 2.107361 and 2.107363 on the
  same batch ([adapters/maxtext.md](../adapters/maxtext.md#published-weights),
  [adapters/transformers.md](../adapters/transformers.md)).
- **In bf16 it is 1.8e-4 from PyTorch's fp32 loss,** where PyTorch's own bf16
  is 9.9e-4 from it.

### The model against transformers'

The same weights on both sides, in fp32 on CPU:

| Reference | Size | Largest difference |
|---|---|---|
| transformers' model | 4 layers of width 32, 8 experts of which a token takes 2, 2 sequences of 12 tokens | logits within the test's 1e-4, loss within its 1e-5, every gradient within its 1e-3 |
| transformers' model | 4 layers of width 256 with heads of 128 dimensions, 16 experts of which a token takes 4, 2 sequences of 1,024 tokens | loss 7.1e-8 of its value, 6.687613; logits within 4.8e-6, of values up to 5.06, and no further apart at late positions than at early ones |

The second row has the published model's sequence length, head size, rotary
base and epsilon, which the 12 tokens of the first do not reach.

`tests/test_qwen3_moe.py` holds the first row. It also checks the routing
against each token's experts computed one by one, with and without the
scaling of the chosen scores and with every expert chosen; the checkpoint
layout both ways; FSDP against data parallelism over 4 steps, with and
without rematerialization; a resumed run against the uninterrupted one; a
start from a checkpoint in the published layout and from saved parameters;
and that the model has the 30,532,122,624 parameters of the published one,
each sharded under FSDP, never along the layer axis.

### Loss convergence

The recipe's run from random weights, beside MaxText's Qwen3-30B-A3B through
its adapter (`--model=maxtext:qwen3-30b-a3b`,
[adapters/maxtext.md](../adapters/maxtext.md)) with the same arguments, on the
same node, stack and day. One run of each, read with
`python -m jax_titan.observability.compare`; the validation loss is over 4
held-out batches of the recipe's size.

| Training loss, mean over steps | 0-49 | 50-99 | 100-149 | 150-199 | 200-249 | 250-299 |
|---|---|---|---|---|---|---|
| `maxtext:qwen3-30b-a3b` | 7.7658 | 6.3437 | 5.9062 | 5.6002 | 5.4098 | 5.2924 |
| `qwen3-30b-a3b` | 8.0062 (+0.2404) | 6.5996 (+0.2559) | 6.0881 (+0.1819) | 5.7227 (+0.1225) | 5.5066 (+0.0968) | 5.3678 (+0.0754) |

| Validation loss, after step | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| `maxtext:qwen3-30b-a3b` | 6.5254 | 6.0666 | 5.6804 | 5.4294 | 5.2838 | 5.2008 |
| `qwen3-30b-a3b` | 6.8873 (+0.3620) | 6.2902 (+0.2236) | 5.8199 (+0.1395) | 5.5473 (+0.1179) | 5.3701 (+0.0863) | 5.2658 (+0.0650) |

- **The model trains:** its loss falls from 12.32 at step 0 to 5.37 over the
  last 50 steps, and its validation loss to 5.27.
- **It stays above MaxText's model, by less at every validation:** 0.36 after
  50 steps and 0.07 after 300. The two start from other random weights:
  this model draws its weights as JAX-Titan's Llama does, and its first
  gradient has a norm of 45.7, where that of MaxText's model has 7.6.
  JAX-Titan's Llama begins behind MaxText's in the same way
  ([adapters/comparison.md](../adapters/comparison.md#llama-31-8b)). The runs
  do not show whether the two curves meet: they end at 300 steps, and they
  were not repeated.

## Performance

With FSDP on 8 MI350X the recipe's command runs at 3,607 tokens/s per GPU,
and every GPU peaks at 72.3 GiB. The table sets it beside MaxText's model
through its adapter, run in turns with it. Tokens/s per GPU is the median of
three runs, one of 300 steps and two of 40, each taken over its steps 5-39,
and the spread is their range over that median. "Over 300 steps" is the
300-step run over its steps 5-299.

| Model | Tokens/s per GPU | Spread | Over 300 steps | Peak HBM per GPU |
|---|---|---|---|---|
| `qwen3-30b-a3b` | 3,607 | 0.11% | 3,410 | 72.3 GiB |
| `maxtext:qwen3-30b-a3b` | 2,350 | 0.25% | 2,298 | 74.3 GiB |

- **This model runs 1.5 times as fast as MaxText's through its adapter,**
  which computes its experts in the same form, every expert for every token.
  The runs do not show where the difference lies.
- **Over 300 steps the throughput is 5% below that of the first 40:** the
  step grows from 2.27 s to 2.41 s. MaxText's model loses 2%.
- **Not measured:** other GPU counts, other batches, and fp32 at this batch.

## Known limits

- **Every expert computes every token.** A layer runs its 128 experts on all
  tokens and keeps the 8 a token was sent to: 16 times the experts' GEMM
  work. A GEMM that groups the tokens by expert would compute those 8 alone;
  `jax_titan.ops` has none yet.
- **No generation:** the model has no tokenizer, chat template or sampling
  code, so the recipe prints no text.
- **One stage:** FSDP or data parallelism in one program on one node, with
  no pipeline and no tensor parallelism.
- **No checkpoint at this size:** the runs here wrote none. A checkpoint
  holds the parameters and AdamW's state, 366 GB.
- **Not checked:** quantization, whose default region is the projections of
  attention ([quantization.md](../quantization.md#what-is-quantized)), and
  providers of `jax_titan.ops` other than `native`.

The GPU runs and the second comparison with transformers' model are of
2026-12-29, on MI350X with JAX 0.12.2 and MaxText 0.2.6; neither their scripts
nor their records are in the repository.
