"""Isolated native-layout KM/KN weight-gradient candidate controls."""

import jax
import jax.numpy as jnp
import pytest

from jax_titan.ops.kernels.gluon_mori import wgrad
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


def test_production_does_not_reference_candidate():
  assert "km_kn_v1" not in wgrad.__dict__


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
      "lds_vector_bits": 128,
  }
