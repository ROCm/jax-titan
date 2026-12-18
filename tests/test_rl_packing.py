import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan.rl import losses
from jax_titan.rl import packing


def _left_padded(seed, batch=13, width=40, vocab=50, min_len=1):
  rng = np.random.default_rng(seed)
  lengths = rng.integers(min_len, width + 1, batch)
  lengths[2] = width  # one without padding
  lengths[5] = 1  # one that predicts nothing
  ids = rng.integers(1, vocab, (batch, width)).astype(np.int64)
  mask = (np.arange(width)[None, :] >= (width - lengths)[:, None]).astype(np.int64)
  return np.where(mask == 1, ids, 0), mask, lengths


def test_ladder():
  buckets = packing.ladder(max_len=300, budget=2000, n_devices=2, lengths=[100, 900])
  # 900 is above max_len: only 300 and 100, rounded up to 384 and 128.
  assert {b.length for b in buckets} == {128, 384}
  assert all(b.rows % 2 == 0 for b in buckets)
  for length in (128, 384):
    rows = sorted(b.rows for b in buckets if b.length == length)
    assert rows[0] == 2 and all(b == 2 * a for a, b in zip(rows, rows[1:]))
    assert rows[-1] * length >= 2000 > rows[-2] * length
  assert list(buckets) == sorted(buckets, key=lambda b: (b.tokens, b.length))


def test_pack_lays_out_each_sequence_and_unpack_restores_the_batch():
  ids, mask, lengths = _left_padded(0)
  batch, width = ids.shape
  buckets = packing.ladder(max_len=width, budget=96, n_devices=2, lengths=[16], align=8)
  micros = packing.pack(ids, mask, buckets, budget=96)

  # Consecutive sequences, all of them once, each micro-batch within the budget
  # unless it holds a single sequence.
  np.testing.assert_array_equal(np.concatenate([m.index for m in micros]), np.arange(batch))
  for m in micros:
    assert len(m.index) == 1 or lengths[m.index].sum() <= 96
    assert m.bucket in buckets and m.bucket.rows % 2 == 0
    # The smallest bucket that holds the micro-batch.
    smaller = [b for b in buckets if (b.tokens, b.length) < (m.bucket.tokens, m.bucket.length)]
    for b in smaller:
      assert (b.length < lengths[m.index].max()
              or packing.first_fit_decreasing(lengths[m.index], b.rows, b.length) is None)

  for m in micros:
    for r in range(m.bucket.rows):
      segs = m.segments[r]
      # Segments number 1, 2, ... along a row and 0 after the last one.
      used = segs[segs > 0]
      assert (np.diff(used) >= 0).all() and (used.size == 0 or used[0] == 1)
      for s in np.unique(used):
        where = np.flatnonzero(segs == s)
        assert (np.diff(where) == 1).all()
        np.testing.assert_array_equal(m.positions[r, where], np.arange(where.size))
        b = m.index[m.seq[r, where[0]]]
        np.testing.assert_array_equal(m.tokens[r, where], ids[b, width - lengths[b]:])
        # Each position but the last predicts the next token of its own sequence.
        np.testing.assert_array_equal(m.targets[r, where[:-1]], m.tokens[r, where[1:]])
        assert m.source[r, where[-1]] == -1

  per_token = np.random.default_rng(1).standard_normal((batch, width - 1)).astype(np.float32)
  predicts = np.arange(width - 1)[None, :] >= (width - lengths)[:, None]
  restored = packing.unpack(micros, [m.lay(per_token) for m in micros], (batch, width - 1))
  np.testing.assert_array_equal(restored, np.where(predicts, per_token, 0))
  advantages = np.arange(batch, dtype=np.float32) + 1
  for m in micros:
    laid = m.lay_rows(advantages)
    assert (laid[~m.valid] == 0).all()
    np.testing.assert_array_equal(laid[m.valid], advantages[m.index[m.seq[m.valid]]])


def test_log_probs_match_atomrl_packing():
  """A model whose logits depend on a token and its position alone gives the
  same log-probs through AtomRL's packing and through the ladder."""
  torch = pytest.importorskip("torch")
  atomrl_packing = pytest.importorskip("atomrl.engine.training.packing")
  ids, mask, _ = _left_padded(2, vocab=50)
  batch, width = ids.shape
  rng = np.random.default_rng(3)
  table, at = rng.standard_normal((50, 50)), rng.standard_normal((width, 50))

  def logits(tokens, positions):
    return (table[tokens] + at[positions]).astype(np.float32)

  pb = atomrl_packing.pack_sequences(torch.tensor(ids), torch.tensor(mask))
  flat = atomrl_packing.packed_token_log_probs(
      torch.tensor(logits(pb.input_ids[0].numpy(), pb.position_ids[0].numpy())), pb.input_ids[0],
      pb.cu_seqlens, temperature=0.8)
  want = atomrl_packing.unpack_log_probs(flat, pb.cu_seqlens, pb.seq_lens, width).numpy()

  micros = packing.pack(ids, mask, packing.ladder(width, 128, 4, align=8), budget=128)
  got = packing.unpack(micros, [
      np.asarray(losses.token_log_probs(jnp.asarray(logits(m.tokens, m.positions)),
                                        jnp.asarray(m.targets), 0.8)) for m in micros
  ], (batch, width - 1))
  np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_a_micro_batch_that_does_not_fit_a_bucket_is_split():
  # Three sequences of 5 fit the budget of 15, not two rows of 8.
  ids = np.ones((3, 5), np.int64)
  mask = np.ones_like(ids)
  micros = packing.pack(ids, mask, [packing.Bucket(2, 8)], budget=15)
  assert [m.index.tolist() for m in micros] == [[0, 1], [2]]


def test_pack_refuses_what_it_cannot_lay_out():
  ids = np.ones((2, 6), np.int64)
  with pytest.raises(ValueError, match="not left-padded"):
    packing.pack(ids, np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1]]), [packing.Bucket(2, 8)], 16)
  with pytest.raises(ValueError, match="exceeds the longest bucket"):
    packing.pack(ids, np.ones_like(ids), [packing.Bucket(2, 4)], 16)
