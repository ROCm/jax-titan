# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The JAX image of JAX-Titan's actor under AtomRL (jax_titan.rl.atomrl_worker):
# the ROCm stack of CI's GPU job, which is TheRock 10.1's container and the JAX
# wheels of the release WHEELS names, with JAX-Titan and MaxText, PyTorch's CPU
# build for AtomRL's batches, Ray at the version of AtomRL's image, and AtomRL's
# dependencies. ATOM, with AtomRL in its atomrl directory, is the driver's
# checkout, which scripts/atomrl_run.sh mounts at /opt/atomrl/ATOM as AtomRL's
# image has it, so that the actor runs the driver's commit. Built from the
# repository root:
#
#   docker build -f docker/atomrl.Dockerfile -t jax-titan-atomrl .
#
# The rdma weight sync (jax_titan.rl.atomrl_rdma) also needs PyTorch for ROCm on
# this image's ROCm line, which is not here.

# The TheRock container of docs/getting_started.md.
ARG BASE=ghcr.io/rocm/jax-base-ubu24.therock-10.1@sha256:9abb85fde7485b89db61f87d5f583bb1c3b980d479fff7d6d7ed988d652c57b3
FROM ${BASE}

# A release of scripts/publish_ci_wheels.sh, whose checksums are in
# .github/ci-wheels.sha256. This image is the only thing that installs one: CI
# builds its wheels from source (docs/ci.md).
ARG WHEELS=jax-wheels-2026-12-29-bf8427a
ARG REPOSITORY=ROCm/jax-titan
# AtomRL's release image, the BASE of docker/atomrl-rollout.Dockerfile, runs Ray
# 2.60.1 under Python 3.12; the nodes of a cluster match.
ARG RAY_VERSION=2.60.1
# What `rocm-sdk path --root` names in BASE: the ROCm plugin wheels bundle no
# ROCm and load TheRock's libraries from there.
ARG ROCM_SDK_ROOT=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
WORKDIR /opt/jax-titan

RUN test "$(rocm-sdk path --root)" = "${ROCM_SDK_ROOT}"

COPY .github/ci-wheels.sha256 .github/ci-constraints.txt .github/
RUN mkdir wheels && \
    while read -r _ file; do \
      curl --fail --silent --show-error --location --output "${file}" \
        "https://github.com/${REPOSITORY}/releases/download/${WHEELS}/$(basename "${file//+/%2B}")"; \
    done < .github/ci-wheels.sha256 && \
    sha256sum --check .github/ci-wheels.sha256

COPY pyproject.toml README.md LICENSE ./
COPY jax_titan jax_titan
COPY tests tests
# --system-site-packages: the container's ROCm is a set of Python packages.
# AtomRL's own dependencies (atomrl/pyproject.toml) hold omegaconf below 2.4,
# which MaxText takes too, so CI's omegaconf pin is left out.
RUN python3 -m venv --system-site-packages /opt/venv && \
    grep -v '^omegaconf==' .github/ci-constraints.txt > /tmp/constraints.txt && \
    /opt/venv/bin/python -m pip install --no-cache-dir wheels/*.whl \
      -e ".[test,maxtext,atomrl]" "ray[default]==${RAY_VERSION}" \
      "accelerate>=1.16,<2" "omegaconf>=2.3,<2.4" \
      -c /tmp/constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu && \
    rm -rf wheels /tmp/constraints.txt
# Tunix's policy losses (jax_titan.rl.tunix_loss) need its Python sources at the
# commit tunix_loss.TUNIX_COMMIT names, not its dependencies, which pin JAX
# below this image's, nor its native extensions, which those losses do not load.
ARG TUNIX_COMMIT=edfb3fec0678ded22012e1b3aec58f1911ef0f54
RUN curl --fail --silent --show-error --location \
      "https://github.com/google/tunix/archive/${TUNIX_COMMIT}.tar.gz" | \
    tar -xz -C /opt/venv/lib/python3.12/site-packages --strip-components=1 \
      "tunix-${TUNIX_COMMIT}/tunix"
# Ray counts a node's AMD GPUs through amdsmi; without it, Ray takes them for
# NVIDIA's and ignores HIP_VISIBLE_DEVICES. TheRock's package finds its library
# from its own path.
RUN ln -s "${ROCM_SDK_ROOT}/share/amd_smi/amdsmi" /opt/venv/lib/python3.12/site-packages/amdsmi

ENV PATH=/opt/venv/bin:${PATH} \
    PYTHONPATH=/opt/atomrl/ATOM/atomrl:/opt/atomrl/ATOM \
    LD_LIBRARY_PATH=${ROCM_SDK_ROOT}/lib:${ROCM_SDK_ROOT}/lib/rocm_sysdeps/lib \
    HSA_DISABLE_COREDUMP_ON_EXCEPTION=1

# Not root by default. scripts/atomrl_run.sh runs the container as the host's user,
# who owns what it writes to its mounts.
RUN useradd --create-home --user-group atomrl
USER atomrl
