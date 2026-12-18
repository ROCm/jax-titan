"""jax_titan.rl.optim against the torch optimizer and schedulers of AtomRL's
FSDP2 engine. The comparisons need torch and AtomRL and are skipped without them."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan.rl import optim


@pytest.mark.parametrize("style", ["cosine", "constant"])
def test_fsdp2_schedule_matches_atomrl(style):
  torch = pytest.importorskip("torch")
  lr_scheduler = pytest.importorskip("atomrl.utils.lr_scheduler")
  param = torch.nn.Parameter(torch.zeros(1))
  opt = torch.optim.AdamW([param], lr=2e-6)
  if style == "cosine":
    scheduler = lr_scheduler.get_cosine_schedule_with_warmup(opt, 7, 50, min_lr_ratio=0.1)
    schedule = optim.Schedule(2e-6, 7, "cosine", total_steps=50, min_lr_ratio=0.1)
  else:
    scheduler = lr_scheduler.get_constant_schedule_with_warmup(opt, 7)
    schedule = optim.Schedule(2e-6, 7, "constant")
  for step in range(60):
    # The rate step `step` takes, and the one AtomRL reports after it.
    assert opt.param_groups[0]["lr"] == pytest.approx(schedule(step), rel=1e-12, abs=0)
    opt.step()
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(schedule(step + 1), rel=1e-12, abs=0)


def test_schedule_from_atomrl_policy():
  policy = {"learning_rate": 1e-6, "lr_warmup_steps": 10, "lr_decay_style": "linear",
            "min_lr": 0.0, "lr_warmup_init": 1e-7, "wsd_decay_ratio": 0.2}
  # FSDP2 takes no notice of lr_decay_style: cosine over 1000 steps.
  fsdp2 = optim.Schedule.from_policy(policy)
  assert (fsdp2.style, fsdp2.total_steps, fsdp2.warmup_steps) == ("cosine", 1000, 10)
  assert fsdp2(0) == pytest.approx(1e-7) and fsdp2(9) == pytest.approx(1e-6)
  assert fsdp2(1000) == pytest.approx(0.0, abs=1e-20)
  # Without warmup steps, a share of the steps.
  assert optim.Schedule.from_policy({**policy, "lr_warmup_steps": 0, "warmup_ratio": 0.05}).warmup_steps == 50

  megatron = optim.Schedule.from_policy(policy, convention="megatron")
  # The first step at lr_warmup_init, lr at the end of warmup, then linear to min_lr.
  assert megatron(0) == pytest.approx(1e-7) and megatron(10) == pytest.approx(1e-6)
  assert megatron(5) == pytest.approx(1e-7 + 0.5 * 9e-7)
  assert megatron(505) == pytest.approx(0.5e-6)
  assert megatron(1001) == 0.0
  constant = optim.Schedule.from_policy({**policy, "lr_decay_style": "constant"}, "megatron")
  assert constant(3) == pytest.approx(1e-7 + 0.3 * 9e-7) and constant(5000) == 1e-6


@pytest.mark.parametrize("wsd_style,at_end_of_decay", [
    ("linear", 0.0), ("cosine", 0.0), ("exponential", 0.0), ("minus_sqrt", 0.0)])
def test_megatron_wsd(wsd_style, at_end_of_decay):
  schedule = optim.Schedule(1.0, 0, "WSD", "megatron", total_steps=100, min_lr=0.0,
                            wsd_decay_steps=20, wsd_decay_style=wsd_style)
  assert schedule(1) == schedule(80) == 1.0
  assert 0.0 < schedule(90) < 1.0
  assert schedule(100) == pytest.approx(at_end_of_decay, abs=1e-12)


def test_schedule_refuses_unknown_settings():
  with pytest.raises(ValueError, match="style='linear'"):
    optim.Schedule(1e-6, style="linear")
  with pytest.raises(ValueError, match="convention"):
    optim.Schedule(1e-6, convention="deepspeed")


def test_update_matches_torch_adamw_with_clipping_and_a_skipped_step():
  torch = pytest.importorskip("torch")
  lr_scheduler = pytest.importorskip("atomrl.utils.lr_scheduler")
  rng = np.random.default_rng(0)
  shapes = {"w": (5, 3), "scale": (3,)}
  start = {k: rng.standard_normal(s).astype(np.float32) for k, s in shapes.items()}
  policy = {"learning_rate": 1e-2, "weight_decay": 0.1, "max_grad_norm": 1.0,
            "lr_warmup_steps": 3}

  tparams = {k: torch.nn.Parameter(torch.tensor(v)) for k, v in start.items()}
  topt = torch.optim.AdamW(list(tparams.values()), lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95),
                           eps=1e-8)
  tsched = lr_scheduler.get_cosine_schedule_with_warmup(topt, 3, 1000)

  schedule = optim.Schedule.from_policy(policy)
  optimizer = optim.adamw(policy)
  params = {k: jnp.asarray(v) for k, v in start.items()}
  state = optimizer.init(params)
  step = jax.jit(functools.partial(optim.apply_update, optimizer, max_norm=1.0))

  for k in range(8):
    # Large gradients, which the clip scales, and small ones, which it leaves.
    grads = {n: (rng.standard_normal(s) * (5.0 if k % 2 else 0.05)).astype(np.float32)
             for n, s in shapes.items()}
    if k == 4:
      grads["w"][0, 0] = np.inf
    for n, p in tparams.items():
      p.grad = torch.tensor(grads[n])
    want_norm = float(torch.nn.utils.clip_grad_norm_(list(tparams.values()), max_norm=1.0))
    if np.isfinite(want_norm):
      topt.step()
    topt.zero_grad(set_to_none=True)
    tsched.step()

    params, state, norm = step(params, state, {n: jnp.asarray(g) for n, g in grads.items()},
                               schedule(k))
    if k == 4:
      assert not np.isfinite(float(norm))
    else:
      np.testing.assert_allclose(float(norm), want_norm, rtol=1e-6)
    for n, p in tparams.items():
      np.testing.assert_allclose(np.asarray(params[n]), p.detach().numpy(), rtol=2e-6, atol=1e-7,
                                 err_msg=f"{n} after step {k}")
  # The skipped step advanced neither Adam's count nor anything else.
  assert int(state.count) == 7


def test_decay_mask_exempts_parameters():
  policy = {"learning_rate": 0.1, "weight_decay": 0.5}
  params = {"w": jnp.ones((2,)), "scale": jnp.ones((2,))}
  optimizer = optim.adamw(policy, decay_mask={"w": True, "scale": False})
  state = optimizer.init(params)
  zeros = jax.tree.map(jnp.zeros_like, params)
  params, _, _ = optim.apply_update(optimizer, params, state, zeros, 0.1, max_norm=1.0)
  np.testing.assert_allclose(params["w"], 1 - 0.1 * 0.5)
  np.testing.assert_array_equal(params["scale"], 1.0)
