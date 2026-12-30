# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# AtomRL's image, which runs the driver and the rollout, with the module that
# defines JAX-Titan's actor: JAX-Titan installed without its dependencies, so
# that the driver, which has no JAX, resolves the actor key actor.jax_titan
# through the package's entry point. The install is editable, so a checkout
# mounted at /opt/jax-titan (scripts/atomrl_run.sh) replaces the copy.
# Built from the repository root:
#
#   docker build -f docker/atomrl-rollout.Dockerfile -t jax-titan-atomrl-rollout .

# AtomRL's release image (atomrl/examples/examples.yaml in ROCm/ATOM).
ARG BASE=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125
FROM ${BASE}

WORKDIR /opt/jax-titan
COPY pyproject.toml README.md LICENSE ./
COPY jax_titan jax_titan
RUN python3 -m pip install --no-cache-dir --no-deps -e .

# Not root by default. scripts/atomrl_run.sh runs the container as the host's user,
# who owns what it writes to its mounts. The PATH is the base's without root's
# ~/.cargo/bin, which other users can't enter: a program missing from PATH would fail
# to start with a PermissionError, and torch's inductor, which probes for nvcc
# whenever vLLM compiles, handles only FileNotFoundError.
ENV PATH=/opt/venv/bin:/usr/local/go/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
RUN useradd --create-home --user-group atomrl
USER atomrl
