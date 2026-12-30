"""Ragged rollouts packed into a fixed ladder of batch shapes.

An RL controller hands the trainer a left-padded batch, AtomRL's layout:
`input_ids [B, S]` with each sequence's `sl` real tokens at `[S - sl, S)`, and
per-token arrays of width S - 1 (the response mask, the log-probs of the old
policy, the reference and the rollout), whose index j is about token j + 1. S
and the lengths change every step, and under jit every shape is a compile, so
the trainer packs the batch instead:

* micro-batches: consecutive sequences while their real tokens fit a budget, as
  AtomRL's FSDP2 engine splits a batch by `max_token_len_per_gpu`;
* rows: a micro-batch's sequences placed by first-fit decreasing into rows of a
  length T, several to a row, told apart by segment ids, their positions
  restarting at 0, so attention stays within a sequence;
* buckets: the (rows, T) of a micro-batch, the smallest of a ladder fixed up
  front that holds it, its rows a multiple of the devices that split them.

A packed position predicts the next token of its sequence: `source` is the flat
index, `b * (S - 1) + j`, of the per-token arrays it takes values from and that
`unpack` writes results back to, and -1 at the last position of a sequence and
between sequences. Nothing here imports JAX.
"""

from collections.abc import Sequence
import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True, order=True)
class Bucket:
  """A packed micro-batch's shape: `rows` rows of `length` positions."""

  rows: int
  length: int

  @property
  def tokens(self) -> int:
    return self.rows * self.length


def _round_up(n: int, k: int) -> int:
  return -(-n // k) * k


def ladder(max_len: int, budget: int, n_devices: int = 1, lengths: Sequence[int] = (),
           align: int = 128) -> tuple[Bucket, ...]:
  """The buckets for sequences of up to `max_len` tokens and micro-batches of
  up to `budget`: for each row length, `max_len` and any of `lengths` below it,
  rounded up to `align`, the row counts doubling from `n_devices` to the first
  that holds `budget` tokens. Smallest first."""
  if max_len < 1 or n_devices < 1:
    raise ValueError(f"max_len={max_len} and n_devices={n_devices} must be positive")
  top = _round_up(max_len, align)
  buckets = set()
  for length in {top, *(_round_up(n, align) for n in lengths if 0 < n < top)}:
    rows = n_devices
    buckets.add(Bucket(rows, length))
    while rows * length < budget:
      rows *= 2
      buckets.add(Bucket(rows, length))
  return tuple(sorted(buckets, key=lambda b: (b.tokens, b.length)))


def first_fit_decreasing(lengths: np.ndarray, rows: int, length: int):
  """The row and offset of each sequence, longest placed first, each in the
  first row it fits; None when they do not fit."""
  lengths = np.asarray(lengths)
  free = np.full(rows, length)
  row_of = np.zeros(len(lengths), np.int64)
  offset = np.zeros(len(lengths), np.int64)
  for i in np.argsort(-lengths, kind="stable"):
    fits = np.flatnonzero(free >= lengths[i])
    if not len(fits):
      return None
    r = fits[0]
    row_of[i], offset[i] = r, length - free[r]
    free[r] -= lengths[i]
  return row_of, offset


def sequence_lengths(attention_mask: np.ndarray) -> np.ndarray:
  """The real tokens of each left-padded sequence. Raises unless each row's mask
  is a run of ones that ends the row."""
  mask = np.asarray(attention_mask).astype(bool)
  lengths = mask.sum(axis=1)
  suffix = np.arange(mask.shape[1])[None, :] >= (mask.shape[1] - lengths)[:, None]
  if (mask != suffix).any():
    rows = np.flatnonzero((mask != suffix).any(axis=1))
    raise ValueError(f"rows {rows[:8].tolist()} are not left-padded: real tokens must end the row")
  return lengths


@dataclasses.dataclass(frozen=True)
class Micro:
  """A packed micro-batch: the batch rows it holds, ascending, and its [rows,
  length] arrays. `seq` numbers each position's sequence by its place in
  `index` (0 between sequences, where the mask is 0)."""

  bucket: Bucket
  index: np.ndarray
  tokens: np.ndarray
  positions: np.ndarray
  segments: np.ndarray
  targets: np.ndarray
  seq: np.ndarray
  source: np.ndarray

  @property
  def valid(self) -> np.ndarray:
    """The positions that predict a token of their sequence."""
    return self.source >= 0

  def lay(self, per_token: np.ndarray, fill=0) -> np.ndarray:
    """A batch's per-token array, `[B, S - 1]`, at this micro-batch's positions;
    `fill` where none predicts a token."""
    flat = np.asarray(per_token).reshape(-1)
    return np.where(self.valid, flat[np.maximum(self.source, 0)], fill).astype(flat.dtype)

  def lay_rows(self, per_row: np.ndarray, fill=0) -> np.ndarray:
    """A batch's per-sequence array, `[B]`, at every position of its sequence."""
    per_row = np.asarray(per_row)
    return np.where(self.valid, per_row[self.index][self.seq], fill).astype(per_row.dtype)


def pack(input_ids: np.ndarray, attention_mask: np.ndarray, buckets: Sequence[Bucket],
         budget: int) -> list[Micro]:
  """A left-padded batch split into micro-batches of consecutive sequences that
  hold at most `budget` real tokens (or one sequence, if longer) and that fit a
  bucket, each packed into the smallest bucket that holds it."""
  input_ids = np.asarray(input_ids)
  batch, width = input_ids.shape
  lengths = sequence_lengths(attention_mask)
  buckets = sorted(buckets, key=lambda b: (b.tokens, b.length))
  longest = max(b.length for b in buckets)
  if lengths.max(initial=0) > longest:
    raise ValueError(f"a sequence of {lengths.max()} tokens exceeds the longest bucket, {longest}")

  def fitting(index):
    for bucket in buckets:
      if bucket.length >= lengths[index].max(initial=0):
        placed = first_fit_decreasing(lengths[index], bucket.rows, bucket.length)
        if placed is not None:
          return bucket, placed
    return None

  micros, start = [], 0
  while start < batch:
    end, tokens = start, 0
    while end < batch and (end == start or tokens + lengths[end] <= budget):
      tokens += lengths[end]
      end += 1
    found = fitting(np.arange(start, end))
    while found is None:
      end -= 1
      found = fitting(np.arange(start, end))
    micros.append(_lay_out(input_ids, lengths, np.arange(start, end), *found))
    start = end
  return micros


def _lay_out(input_ids, lengths, index, bucket, placed) -> Micro:
  rows, length = bucket.rows, bucket.length
  width = input_ids.shape[1]
  tokens = np.zeros((rows, length), np.int32)
  positions = np.zeros((rows, length), np.int32)
  segments = np.zeros((rows, length), np.int32)
  targets = np.zeros((rows, length), np.int32)
  seq = np.zeros((rows, length), np.int32)
  source = np.full((rows, length), -1, np.int64)
  count = np.zeros(rows, np.int32)
  row_of, offset = placed
  for i in np.argsort(offset, kind="stable"):
    b, sl, r, o = index[i], lengths[index[i]], row_of[i], offset[i]
    count[r] += 1
    span = slice(o, o + sl)
    tokens[r, span] = input_ids[b, width - sl:]
    positions[r, span] = np.arange(sl)
    segments[r, span] = count[r]
    seq[r, span] = i
    if sl > 1:
      targets[r, o:o + sl - 1] = input_ids[b, width - sl + 1:]
      source[r, o:o + sl - 1] = b * (width - 1) + (width - sl) + np.arange(sl - 1)
  return Micro(bucket, index, tokens, positions, segments, targets, seq, source)


def unpack(micros: Sequence[Micro], values: Sequence[np.ndarray], shape, fill=0.0) -> np.ndarray:
  """Per-position results of each micro-batch written back to the batch's
  per-token layout, `shape = (B, S - 1)`, and `fill` where no position predicts
  a token: AtomRL's layout of log-probs."""
  out = np.full(int(np.prod(shape)), fill, np.float32)
  for micro, value in zip(micros, values, strict=True):
    valid = micro.valid
    out[micro.source[valid]] = np.asarray(value, np.float32)[valid]
  return out.reshape(shape)
