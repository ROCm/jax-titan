"""Reinforcement-learning post-training on JAX-Titan's trainer.

The modules here are the trainer side of an RL loop, neutral to the controller
that drives it: `losses` (the policy losses, pure `jnp`), `packing` (ragged
rollouts into a fixed ladder of batch shapes), `optim` (the learning-rate
schedules and AdamW of the controllers' torch trainers), `policy` (the policy
under training: log-probs, one optimizer step per call, the reference copy,
checkpoints and weight exports), `hf` (the parameters in a published
checkpoint's names and layout) and `sync` (the senders of the weight-sync
backends, by name). None imports a controller or a weight-sync project.

`atomrl_worker` adapts all of it to AtomRL's Ray controller, and `atomrl_rdma`
sends the weights by AtomRL's own `rdma` backend. They and this package import
no JAX at the top, so a driver without JAX can build the Ray actor; the modules
are imported where they are used.
"""
