"""jax_titan.rl.tunix_loss on the small model of test_rl_policy, over 8 CPU
devices: Tunix's losses as Policy.train_step runs them, against JAX-Titan's
port of AtomRL's where the two are one loss, and what is refused.

Needs Tunix's sources (tunix_loss.TUNIX_COMMIT) on the path; skipped without.
"""

import jax
import numpy as np
import pytest

pytest.importorskip("tunix.rl.algo.algo_core")

# pylint: disable=g-import-not-at-top,wrong-import-position
from jax_titan.rl import losses
from jax_titan.rl import tunix_loss
from test_rl_policy import _batch, _mesh, _policy, _train_batch

TEMPERATURE = 0.9


def _off_policy(policy, ids, mask, response, seed=2):
  """A batch whose old log-probs are off the policy's, so that ratios clip."""
  batch = _train_batch(policy, ids, mask, response, seed)
  rng = np.random.default_rng(seed + 1)
  batch["old_log_probs"] = batch["old_log_probs"] + (
      0.3 * response * rng.standard_normal(response.shape).astype(np.float32))
  del batch["ref_log_probs"]
  return batch


def _run(loss_fn, budget=64, extra=None):
  """One step from the same parameters on the same batch, with what `extra`
  adds to it: the metrics and the parameters after."""
  policy = _policy(_mesh(), budget=budget)
  ids, mask, response, _ = _batch()
  batch = _off_policy(policy, ids, mask, response)
  if extra is not None:
    batch.update(extra(batch, response))
  metrics = policy.train_step(batch, loss_fn, temperature=TEMPERATURE,
                              batch_num_tokens=response.sum(), global_batch_size=ids.shape[0])
  return metrics, jax.device_get(policy.params)


def _assert_same_step(got, want):
  (got_metrics, got_params), (want_metrics, want_params) = got, want
  np.testing.assert_allclose(got_metrics["loss"], want_metrics["loss"], rtol=1e-5)
  np.testing.assert_allclose(got_metrics["grad_norm"], want_metrics["grad_norm"], rtol=1e-5)
  for name in ("ppo_kl_sum", "ppo_kl_tok"):
    if name in got_metrics:
      np.testing.assert_allclose(got_metrics[name], want_metrics[name], rtol=1e-5, atol=1e-6)
  for name, value in got_params.items():
    np.testing.assert_allclose(value, want_params[name], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("budget", [24, 400])
@pytest.mark.parametrize("tunix,atomrl", [
    (("dapo", {}), ("dapo", {})),
    (("dapo", {"epsilon_c": 1.2}), ("dapo", {"dapo": {"clip_ratio_c": 1.2}})),
    (("grpo", {"beta": 0.0, "epsilon_high": 0.28}),
     ("grpo", {"loss_agg_mode": "seq-mean-token-mean"})),
])
def test_where_tunix_and_atomrl_have_one_loss_a_step_is_the_same(budget, tunix, atomrl):
  """DAPO's token mean, with and without the dual clip, and GRPO's mean of
  sequence means: the same step, over one micro-batch or several. The dual
  clip's cap is low enough to bite on this batch's ratios."""
  name, fields = tunix
  got = _run(tunix_loss.TunixLoss.create(name, {"use_rollout_logps": False, **fields},
                                         TEMPERATURE), budget)
  want = _run(losses.PolicyLoss.from_algo_config(*atomrl), budget)
  assert (got[0]["micro_batches"] > 1) == (budget == 24)
  _assert_same_step(got, want)


def test_a_ppo_step_is_atomrls_on_one_micro_batch():
  """Tunix's PPO and AtomRL's clipped policy gradient, both a token mean, which
  AtomRL takes per micro-batch."""
  got = _run(tunix_loss.TunixLoss.create("ppo", {"beta": 0.0}, TEMPERATURE), 400)
  want = _run(losses.PolicyLoss.from_algo_config("ppo", {}), 400)
  _assert_same_step(got, want)


def _rollout(batch, response):
  rng = np.random.default_rng(7)
  return {"rollout_log_probs": batch["old_log_probs"] + (
      0.2 * response * rng.standard_normal(response.shape).astype(np.float32))}


def test_the_rollout_log_probs_are_the_old_policys_by_default():
  """With use_rollout_logps, as by default, the rollout's log-probs stand for the
  old policy's, and Tunix reports how they agree with the trainer's."""
  got = _run(tunix_loss.TunixLoss.create("dapo", {}, TEMPERATURE), extra=_rollout)
  want = _run(tunix_loss.TunixLoss.create("dapo", {"use_rollout_logps": False}, TEMPERATURE),
              extra=lambda batch, response: {"old_log_probs": _rollout(batch, response)[
                  "rollout_log_probs"]})
  _assert_same_step(got, want)
  assert "tunix/rollout_corr/logp_diff_mean" in got[0]
  assert "tunix/rollout_corr/logp_diff_mean" not in want[0]


def test_the_controllers_importance_weights_weigh_the_token_losses():
  """The controller's rollout importance weights are Tunix's precomputed
  sampler weights, against old_log_probs, as AtomRL's loss applies them."""

  def weights(batch, response):
    rng = np.random.default_rng(5)
    return {"rollout_is_weights": rng.uniform(0.5, 1.5, response.shape).astype(np.float32),
            **_rollout(batch, response)}

  got = _run(tunix_loss.TunixLoss.create("dapo", {}, TEMPERATURE), extra=weights)
  want = _run(losses.PolicyLoss.from_algo_config("dapo", {}), extra=weights)
  _assert_same_step(got, want)


@pytest.mark.parametrize("budget", [24, 400])
def test_the_mismatch_is_atomrls_when_the_old_log_probs_are_the_policys(budget):
  """As in a batch's only step, where the old log-probs are the policy's own:
  the mismatch with the rollout is the one AtomRL's loss reports."""
  ids, mask, response, _ = _batch()
  reported = []
  for loss_fn in (tunix_loss.TunixLoss.create("dapo", {}, TEMPERATURE),
                  losses.PolicyLoss.from_algo_config("dapo", {})):
    policy = _policy(_mesh(), budget=budget)
    batch = _train_batch(policy, ids, mask, response)
    batch["old_log_probs"] = policy.log_probs(ids, mask, temperature=TEMPERATURE)["log_probs"]
    batch.update(_rollout(batch, response))
    reported.append(policy.train_step(batch, loss_fn, temperature=TEMPERATURE,
                                      batch_num_tokens=response.sum(),
                                      global_batch_size=ids.shape[0]))
  got, want = reported
  names = [name for name in want if name.startswith(("rollout_corr_kl", "mismatch_"))]
  assert len(names) == 9 and set(names) <= set(got)
  for name in names:
    np.testing.assert_allclose(got[name], want[name], rtol=1e-5, atol=1e-6, err_msg=name)


def test_the_entropy_and_the_reference_kl_are_the_policys():
  """The entropy and GRPO's reference KL are those of the policy's predictions
  of the response tokens, before the step."""
  loss_fn = tunix_loss.TunixLoss.create(
      "grpo", {"beta": 0.01, "kl_loss_mode": "low_var_kl", "loss_agg_mode": "token-mean",
               "use_rollout_logps": False}, TEMPERATURE)
  policy = _policy(_mesh())
  ids, mask, response, _ = _batch()
  batch = _train_batch(policy, ids, mask, response)
  before = policy.log_probs(ids, mask, temperature=TEMPERATURE, entropy=True)
  metrics = policy.train_step(batch, loss_fn, temperature=TEMPERATURE)
  np.testing.assert_allclose(metrics["ent_sum"] / metrics["ent_tok"],
                             (before["entropy"] * response).sum() / response.sum(), rtol=1e-5)
  d = batch["ref_log_probs"] - before["log_probs"]
  np.testing.assert_allclose(metrics["tunix/kl"],
                             ((np.exp(d) - d - 1) * response).sum() / response.sum(), rtol=1e-5)
  assert metrics["ent_tok"] == metrics["ppo_kl_tok"] == response.sum()


def test_the_reference_kl_is_tunixs_not_atomrls():
  """The same estimate, so the same loss, but Tunix differentiates it as it is,
  without the score-function term of AtomRL's: another gradient."""

  def reference(batch, response):
    rng = np.random.default_rng(9)
    return {"ref_log_probs": batch["old_log_probs"] + (
        0.1 * response * rng.standard_normal(response.shape).astype(np.float32))}

  got, _ = _run(tunix_loss.TunixLoss.create(
      "grpo", {"beta": 0.05, "kl_loss_mode": "low_var_kl", "epsilon_high": 0.28,
               "loss_agg_mode": "token-mean", "use_rollout_logps": False}, TEMPERATURE),
                extra=reference)
  want, _ = _run(losses.PolicyLoss.from_algo_config(
      "grpo", {"loss_agg_mode": "token-mean", "grpo": {"kl_coeff": 0.05},
               "kl_penalty": "low_var_kl"}), extra=reference)
  np.testing.assert_allclose(got["loss"], want["loss"], rtol=1e-5)
  assert abs(got["grad_norm"] - want["grad_norm"]) > 1e-5 * want["grad_norm"]


def test_a_reference_kl_needs_the_reference_log_probs():
  with pytest.raises(ValueError, match="reference"):
    _run(tunix_loss.TunixLoss.create("grpo", {"beta": 0.01}, TEMPERATURE))


def test_refuses_two_corrections_of_the_rollout():

  def weights(batch, response):
    return {"rollout_is_weights": np.ones_like(response), **_rollout(batch, response)}

  with pytest.raises(ValueError, match="keep one"):
    _run(tunix_loss.TunixLoss.create("dapo", {"sampler_is": "token"}, TEMPERATURE), extra=weights)
  with pytest.raises(ValueError, match="lacks"):
    _run(tunix_loss.TunixLoss.create("dapo", {"sampler_is": "token"}, TEMPERATURE))


@pytest.mark.parametrize("algorithm,fields,error", [
    ("drgrpo", {}, NotImplementedError),  # sequence-mean-token-scale
    ("ppo", {}, NotImplementedError),  # beta=0.04, on the rewards
    ("grpo", {"beta": 0.0, "score_centering": True}, (ValueError, NotImplementedError)),
    ("reinforce", {}, ValueError),
    ("dapo", {"no_such_field": 1}, ValueError),
])
def test_refuses_what_it_cannot_run(algorithm, fields, error):
  with pytest.raises(error):
    tunix_loss.TunixLoss.create(algorithm, fields)
