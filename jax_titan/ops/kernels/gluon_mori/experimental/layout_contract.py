"""Executable layout proof for the full-panel ``KM,KN`` experiment."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence


Basis = tuple[int, int]

_PRODUCER_REG: tuple[Basis, ...] = (
    (0, 1),
    (0, 2),
    (0, 4),
    (8, 0),
    (16, 0),
)
_PRODUCER_LANE: tuple[Basis, ...] = (
    (0, 8),
    (0, 16),
    (0, 32),
    (0, 64),
    (0, 128),
    (1, 0),
)
_PRODUCER_WARP: tuple[Basis, ...] = ((2, 0), (4, 0))

_LHS_V4_REG: tuple[Basis, ...] = (
    (0, 1),
    (0, 2),
    (0, 4),
    (32, 0),
    (64, 0),
    (128, 0),
)
_LHS_V4_LANE: tuple[Basis, ...] = (
    (1, 0),
    (2, 0),
    (4, 0),
    (8, 0),
    (0, 8),
    (0, 16),
)
_LHS_V4_WARP: tuple[Basis, ...] = ((0, 0), (16, 0))

_RHS_V4_REG: tuple[Basis, ...] = tuple(
    (second, first) for first, second in _LHS_V4_REG
)
_RHS_V4_LANE: tuple[Basis, ...] = tuple(
    (second, first) for first, second in _LHS_V4_LANE
)
_RHS_V4_WARP: tuple[Basis, ...] = tuple(
    (second, first) for first, second in _LHS_V4_WARP
)


def _xor_coordinate(index: int, bases: Sequence[Basis]) -> Basis:
  first = 0
  second = 0
  for bit, (basis_first, basis_second) in enumerate(bases):
    if index & (1 << bit):
      first ^= basis_first
      second ^= basis_second
  return first, second


def _coordinates(
    register_bases: Sequence[Basis],
    lane_bases: Sequence[Basis],
    warp_bases: Sequence[Basis],
) -> Counter[Basis]:
  counts: Counter[Basis] = Counter()
  for register in range(1 << len(register_bases)):
    register_coordinate = _xor_coordinate(register, register_bases)
    for lane in range(1 << len(lane_bases)):
      lane_coordinate = _xor_coordinate(lane, lane_bases)
      for warp in range(1 << len(warp_bases)):
        warp_coordinate = _xor_coordinate(warp, warp_bases)
        counts[
            (
                register_coordinate[0]
                ^ lane_coordinate[0]
                ^ warp_coordinate[0],
                register_coordinate[1]
                ^ lane_coordinate[1]
                ^ warp_coordinate[1],
            )
        ] += 1
  return counts


def _gf2_rank(vectors: Iterable[Basis]) -> int:
  rows = [first | (second << 16) for first, second in vectors]
  rank = 0
  while rows:
    pivot = max(rows)
    rows.remove(pivot)
    if pivot == 0:
      break
    rank += 1
    pivot_bit = 1 << (pivot.bit_length() - 1)
    rows = [
        row ^ pivot if row & pivot_bit else row
        for row in rows
    ]
  return rank


def _coverage(counts: Counter[Basis]) -> tuple[int, int]:
  replications = set(counts.values())
  if len(replications) != 1:
    raise AssertionError(f"nonuniform replication: {replications}")
  return len(counts), replications.pop()


def prove_full_panel() -> dict[str, int | bool | str]:
  """Returns the checked coverage and the unavoidable vector-space conflict."""
  producer_unique, producer_replication = _coverage(
      _coordinates(_PRODUCER_REG, _PRODUCER_LANE, _PRODUCER_WARP)
  )
  lhs_unique, lhs_replication = _coverage(
      _coordinates(_LHS_V4_REG, _LHS_V4_LANE, _LHS_V4_WARP)
  )
  rhs_unique, rhs_replication = _coverage(
      _coordinates(_RHS_V4_REG, _RHS_V4_LANE, _RHS_V4_WARP)
  )

  producer_vector = _PRODUCER_REG[:3]
  v4_k_packet: tuple[Basis, ...] = ((1, 0), (2, 0), (4, 0))
  joint_vector_rank = _gf2_rank((*producer_vector, *v4_k_packet))
  address_low_bit_budget = 3
  return {
      "producer_unique": producer_unique,
      "producer_replication": producer_replication,
      "lhs_unique": lhs_unique,
      "lhs_replication": lhs_replication,
      "rhs_unique": rhs_unique,
      "rhs_replication": rhs_replication,
      "global_vector_bits": 128,
      "strict_lds_vector_bits": 64,
      "relayout_lds_vector_bits": 128,
      "joint_vector_rank": joint_vector_rank,
      "address_low_bit_budget": address_low_bit_budget,
      "simultaneous_direct_b128": joint_vector_rank
      <= address_low_bit_budget,
      "blocker": (
          "physical row vectors and version-4 K packets span independent "
          "three-bit subspaces"
      ),
  }


def consumed_k_halves(iterations: int) -> tuple[int, ...]:
  """Returns the K32 halves consumed by the rolling loop and drain."""
  if iterations < 2:
    raise ValueError("the two-stage schedule requires at least two K64 panels")
  rolling = tuple(
      half
      for panel in range(iterations - 2)
      for half in (2 * panel, 2 * panel + 1)
  )
  drain = tuple(range(2 * (iterations - 2), 2 * iterations))
  return rolling + drain
