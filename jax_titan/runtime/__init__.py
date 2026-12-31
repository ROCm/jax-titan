"""The trainer as several JAX processes, one per host or per group of devices.

`distributed` starts JAX's distributed runtime from the trainer's flags and has
every process agree on what the run does, `placement` says which device each
slot of the run's device meshes is and places host data on them, and `status`
reads the scalars a step returns on every process. See docs/multi_process.md.
"""
