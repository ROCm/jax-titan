"""Isolated native-layout KM/KN weight-gradient candidate controls."""

import jax
import jax.numpy as jnp
import pytest

from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1
from jax_titan.ops.kernels.gluon_mori.experimental import layout_contract


def test_candidate_problem_fingerprint():
  assert (km_kn_v1.K, km_kn_v1.M, km_kn_v1.N) == (
      8192,
      4096,
      14336,
  )
  assert km_kn_v1.GRID_MN == 896
  assert km_kn_v1.NUM_XCDS == 8
  assert "bf16-km-kn-v1:k8192:m4096:n14336" in km_kn_v1.FINGERPRINT


def test_candidate_shape_and_dtype_gate():
  valid_a = jax.ShapeDtypeStruct(
      (km_kn_v1.K, km_kn_v1.M), jnp.bfloat16
  )
  valid_b = jax.ShapeDtypeStruct(
      (km_kn_v1.K, km_kn_v1.N), jnp.bfloat16
  )
  km_kn_v1._validate(valid_a, valid_b)
  with pytest.raises(ValueError, match="requires"):
    km_kn_v1._validate(
        jax.ShapeDtypeStruct((km_kn_v1.K - 1, km_kn_v1.M), jnp.bfloat16),
        valid_b,
    )
  with pytest.raises(ValueError, match="must be BF16"):
    km_kn_v1._validate(
        jax.ShapeDtypeStruct((km_kn_v1.K, km_kn_v1.M), jnp.float32),
        valid_b,
    )


def test_candidate_traces_on_cpu():
  a = jax.ShapeDtypeStruct(
      (km_kn_v1.K, km_kn_v1.M), jnp.bfloat16
  )
  b = jax.ShapeDtypeStruct(
      (km_kn_v1.K, km_kn_v1.N), jnp.bfloat16
  )
  assert jax.eval_shape(km_kn_v1.wide_v4_local, a, b) == (
      km_kn_v1.OUTPUT
  )


def test_full_panel_layout_contract():
  proof = layout_contract.prove_full_panel()
  assert proof == {
      "producer_unique": 8192,
      "producer_replication": 1,
      "lhs_unique": 8192,
      "lhs_replication": 2,
      "rhs_unique": 8192,
      "rhs_replication": 2,
      "global_vector_bits": 128,
      "strict_lds_vector_bits": 64,
      "relayout_lds_vector_bits": 128,
      "joint_vector_rank": 6,
      "address_low_bit_budget": 3,
      "simultaneous_direct_b128": False,
      "blocker": (
          "physical row vectors and version-4 K packets span independent "
          "three-bit subspaces"
      ),
  }


def test_full_panel_schedule_consumes_each_k_half_once():
  iterations = km_kn_v1.K // km_kn_v1.BLOCK_K
  assert layout_contract.consumed_k_halves(iterations) == tuple(
      range(2 * iterations)
  )
