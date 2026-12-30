"""Operator providers, the policy that picks one per op, and what it picked.

A provider is a named set of op implementations backed by a kernel library
(TE, JAX-AITER, ...), imported on first use, in BF16 or for one recipe of
quantization; its name is the backend's. The policy lists, per op, the
backends to try in order, and may hold a recipe with the region it applies
to. A call that the policy quantizes runs on the first listed backend that has
the recipe and supports the call, on `xla` when none is listed, and stops the
run when none can. Any other call runs on the first that supports it, and
`native` is always the last resort. The choice is made while tracing, so it is
fixed for a compiled program, and every choice is recorded with the kernel
library behind it.
"""

from collections.abc import Callable, Mapping
import contextlib
import contextvars
import dataclasses
import functools
import importlib.metadata
import threading

NATIVE = "native"
# The backend of a quantized call when the policy names none for its op.
XLA = "xla"
ENTRY_POINT_GROUP = "jax_titan.ops_providers"
# Provider names of quantized GEMMs from before recipes were set apart from backends.
_REPLACED = {
    "xla_fp8": "write --quantization=fp8",
    "xla_mxfp8": "write --quantization=mxfp8",
    "xla_mxfp4": "write --quantization=mxfp4",
    "te_fp8": "write --quantization=fp8 --ops=linear=te,swiglu=te",
    "te_mxfp8": "write --quantization=mxfp8 --ops=linear=te,swiglu=te",
    "aiter_mxfp4": "write --quantization=mxfp4 --ops=linear=aiter,swiglu=aiter",
}


def _always(*args, **kwargs):
  del args, kwargs


def under_vmap(*args) -> bool:
  """Whether any argument is being traced by jax.vmap, under any other transform.

  Providers use it to decline kernels whose batching rules are missing or wrong.
  """
  for x in args:
    while x is not None:
      if type(x).__name__ == "BatchTracer":
        return True
      x = getattr(x, "primal", None)
  return False


def in_manual_computation() -> bool:
  """Whether the trace is inside a manual computation, such as jax.shard_map,
  where an array is one device's share."""
  import jax  # pylint: disable=g-import-not-at-top

  return bool(jax.sharding.get_abstract_mesh().manual_axes)


@dataclasses.dataclass(frozen=True)
class Impl:
  """One provider's implementation of an op.

  `fn` takes the op's arguments. `supports(*args, **kwargs)` returns None when
  `fn` handles the call and otherwise the reason it does not. `kernel_origin`
  names the kernels behind `fn`, since providers wrap overlapping libraries.
  """

  fn: Callable
  kernel_origin: str
  supports: Callable[..., str | None] = _always


@dataclasses.dataclass
class Provider:
  """A named set of op implementations, in BF16 or, with `recipe`, for that
  recipe of quantization.

  `load()` imports the backing library and returns {op name: Impl}. It runs
  once; an exception marks the provider unavailable, with its message.
  """

  name: str
  load: Callable[[], Mapping[str, Impl]]
  recipe: str | None = None
  _impls: Mapping[str, Impl] | None = dataclasses.field(default=None, repr=False)
  _error: str | None = dataclasses.field(default=None, repr=False)
  _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, repr=False)

  def _load(self):
    with self._lock:
      if self._impls is None and self._error is None:
        try:
          self._impls = dict(self.load())
        except Exception as e:  # pylint: disable=broad-exception-caught
          self._error = f"{type(e).__name__}: {e}"

  def unavailable(self) -> str | None:
    """None if the provider loaded, else why it did not."""
    self._load()
    return self._error

  def impls(self) -> Mapping[str, Impl]:
    self._load()
    return self._impls or {}


_PROVIDERS: dict[tuple[str, str | None], Provider] = {}
_discovered = False


def register(provider: Provider) -> None:
  _PROVIDERS[(provider.name, provider.recipe)] = provider


def _discover():
  global _discovered
  if _discovered:
    return
  _discovered = True
  for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
    if (ep.name, None) not in _PROVIDERS:
      register(Provider(ep.name, ep.load()))


def provider(name: str, recipe: str | None = None) -> Provider | None:
  """The provider of backend `name` for `recipe`, None for BF16; None if the
  backend has none. Raises for a name that no provider has."""
  _check_name(name)
  return _PROVIDERS.get((name, recipe))


def names() -> list[str]:
  _discover()
  return sorted({name for name, _ in _PROVIDERS})


def _check_name(name: str) -> None:
  if name in _REPLACED:
    raise ValueError(f"operator provider {name!r} is gone: {_REPLACED[name]}")
  if name not in names():
    raise ValueError(f"unknown operator provider {name!r}; known: {', '.join(names())}")


def entry_stage(entry: str) -> int | None:
  """The stage that an entry of `include` or `exclude` names, None for every stage."""
  head = entry.partition(".")[0]
  if head.startswith("stage") and head[5:].isdigit():
    return int(head[5:])
  return None


def _in_stage(entries: tuple[str, ...], stage: int) -> tuple[str, ...]:
  """`entries` as they read in `stage`: `stageN.name` is `name` in stage N and
  nothing elsewhere, `stageN` alone is every name of stage N, written ""."""
  kept = []
  for entry in entries:
    number = entry_stage(entry)
    if number is None:
      kept.append(entry)
    elif number == stage:
      kept.append(entry.partition(".")[2])
  return tuple(kept)


def _covers(entries: tuple[str, ...], name: str) -> bool:
  """Whether an entry is `name`, a dotted prefix of it, or "" for every name."""
  return any(e == "" or name == e or name.startswith(e + ".") for e in entries)


@dataclasses.dataclass(frozen=True)
class Policy:
  """Backends to try per op, in order, and the recipe of quantization with its
  region.

  `stages` holds per-stage preferences, which override `prefs` op by op.
  The spec form is comma-separated `op=provider[:provider...]` entries, with
  a `stageN.` prefix for one stage: `attention=te:aiter,stage1.attention=native`.

  `recipe` names the recipe of the calls in the region, None for none. A call
  is in the region when its name is in `default_region` or `include` and not
  in `exclude`. An entry is a name or a dotted prefix of names (`attn` covers
  `attn.q`); in `include` and `exclude` it may start with `stageN.`, or be
  `stageN` for every name of that stage, which `for_stage` resolves. `stage` is
  the stage that `for_stage` made the policy for.
  """

  prefs: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
  stages: Mapping[int, Mapping[str, tuple[str, ...]]] = dataclasses.field(default_factory=dict)
  recipe: str | None = None
  default_region: tuple[str, ...] = ()
  include: tuple[str, ...] = ()
  exclude: tuple[str, ...] = ()
  stage: int | None = None

  @classmethod
  def parse(cls, spec: str) -> "Policy":
    prefs, stages = {}, {}
    for entry in filter(None, (e.strip() for e in spec.split(","))):
      key, sep, value = entry.partition("=")
      providers = tuple(filter(None, value.split(":")))
      if not sep or not key or not providers:
        raise ValueError(f"bad ops policy entry {entry!r}; expected op=provider[:provider...]")
      for p in providers:
        _check_name(p)
      stage, dot, op = key.rpartition(".")
      if dot:
        if not stage.startswith("stage") or not stage[5:].isdigit():
          raise ValueError(f"bad ops policy entry {entry!r}; expected stageN.op=...")
        stages.setdefault(int(stage[5:]), {})[op] = providers
      else:
        prefs[op] = providers
    return cls(prefs, stages)

  def quantizes(self, name: str | None) -> bool:
    """Whether the recipe applies to the call of this name: in the default
    region or `include`, and not in `exclude`. A call without a name never
    takes it."""
    if self.recipe is None or name is None:
      return False
    return ((_covers(self.default_region, name) or _covers(self.include, name))
            and not _covers(self.exclude, name))

  def for_stage(self, stage: int) -> "Policy":
    """The policy of stage `stage`: its preferences, and `include` and
    `exclude` as they read there."""
    return dataclasses.replace(
        self, prefs={**self.prefs, **self.stages.get(stage, {})}, stages={},
        include=_in_stage(self.include, stage), exclude=_in_stage(self.exclude, stage),
        stage=stage)

  def merged(self, other: "Policy") -> "Policy":
    """This policy with `other`'s preferences taking precedence, op by op, and
    with its recipe and region when it names a recipe."""
    stages = {s: {**self.stages.get(s, {}), **other.stages.get(s, {})}
              for s in {*self.stages, *other.stages}}
    merged = dataclasses.replace(self, prefs={**self.prefs, **other.prefs}, stages=stages)
    if other.recipe is None:
      return merged
    return dataclasses.replace(merged, recipe=other.recipe, default_region=other.default_region,
                               include=other.include, exclude=other.exclude)

  def __str__(self) -> str:
    entries = [f"{op}={':'.join(p)}" for op, p in sorted(self.prefs.items())]
    entries += [f"stage{s}.{op}={':'.join(p)}"
                for s, ops in sorted(self.stages.items()) for op, p in sorted(ops.items())]
    return ",".join(entries)


_global_policy = Policy()
_scoped_policy: contextvars.ContextVar[Policy | None] = contextvars.ContextVar(
    "jax_titan_ops_policy", default=None)


def set_policy(policy: Policy | str) -> None:
  """Sets the process-wide policy."""
  global _global_policy
  _global_policy = Policy.parse(policy) if isinstance(policy, str) else policy


def current_policy() -> Policy:
  scoped = _scoped_policy.get()
  return _global_policy if scoped is None else scoped


@contextlib.contextmanager
def policy(override: Policy | str):
  """Applies `override` on top of the current policy while tracing inside."""
  override = Policy.parse(override) if isinstance(override, str) else override
  token = _scoped_policy.set(current_policy().merged(override))
  try:
    yield
  finally:
    _scoped_policy.reset(token)


_batch_placement: contextvars.ContextVar[Callable | None] = contextvars.ContextVar(
    "jax_titan_ops_batch_placement", default=None)


@contextlib.contextmanager
def batch_placement(constrain: Callable | None):
  """While tracing inside, `constrain` keeps an activation in the batch's
  tensor placement for the ops that ask (`in_batch_placement`): a run's
  `Parallelism.constrain`."""
  token = _batch_placement.set(constrain)
  try:
    yield
  finally:
    _batch_placement.reset(token)


def in_batch_placement(x):
  """`x`, an activation that leads with the batch, kept in the batch's tensor
  placement where the trace has one (`batch_placement`, `for_stage`), and
  unchanged where it has none."""
  constrain = _batch_placement.get()
  return x if constrain is None else constrain(x)


def for_stage(fn: Callable, stage: int, constrain: Callable | None = None) -> Callable:
  """`fn` traced under the current policy as it reads in `stage`, with
  `constrain` as the batch's tensor placement (`batch_placement`)."""
  stage_policy = current_policy().for_stage(stage)

  @functools.wraps(fn)
  def wrapped(*args, **kwargs):
    token = _scoped_policy.set(stage_policy)
    try:
      with batch_placement(constrain):
        return fn(*args, **kwargs)
    finally:
      _scoped_policy.reset(token)

  return wrapped


@dataclasses.dataclass(frozen=True)
class Selection:
  """One dispatch decision: the provider that ran `op` on `signature`.

  `skipped` lists the preferred providers passed over, with the reason.
  `name` is the call's, `recipe` the one it ran in, None for BF16, and
  `stage` the stage whose policy it was traced under.
  """

  op: str
  provider: str
  kernel_origin: str
  signature: str
  skipped: tuple[tuple[str, str], ...] = ()
  name: str | None = None
  recipe: str | None = None
  stage: int | None = None


_selections: dict[Selection, None] = {}


class CannotRun(ValueError):
  """No backend of the policy's order runs a call that the policy quantizes.
  `skipped` lists each backend with its reason."""

  def __init__(self, recipe: str, name: str, skipped: list[tuple[str, str]]):
    reasons = "\n".join(f"  {b}: {r}" for b, r in skipped)
    super().__init__(f"--quantization={recipe} cannot run on {name}:\n{reasons}\n"
                     f"Leave it in BF16 with --quantization_exclude={name}.")
    self.skipped = skipped


def _signature(args) -> str:
  parts = []
  for a in args:
    shape, dtype = getattr(a, "shape", None), getattr(a, "dtype", None)
    if shape is not None and dtype is not None:
      parts.append(f"{dtype}{list(shape)}")
  return " ".join(parts)


def dispatch(op: str, *args, name: str | None = None, state=None, **kwargs):
  """Runs `op` on the first backend of the policy's order that can.

  A call that the policy quantizes runs on a backend of its recipe: one the
  policy lists for `op`, or `xla` if it lists none; when none can run it, the
  run stops with the reasons. Any other call runs in BF16 on the first listed
  backend that supports it, else on `native`.

  `state` is the state of the call under `fp8_delayed`
  (`jax_titan.ops.delayed`), which its implementation gets as `state`.
  """
  current = current_policy()
  recipe = current.recipe if current.quantizes(name) else None
  stateful = {} if state is None else {"state": state}
  order = current.prefs.get(op, ())
  if recipe is not None:
    order = order or (XLA,)
  elif NATIVE not in order:
    order = order + (NATIVE,)
  skipped = []
  for backend in order:
    p = provider(backend, recipe)
    impl = None
    if p is None:
      reason = f"has no {recipe or 'BF16'} implementations"
    else:
      reason = p.unavailable()
    if reason is None:
      impl = p.impls().get(op)
      reason = f"has no {op}" if impl is None else impl.supports(*args, **kwargs)
    if reason is None:
      selection = Selection(
          op=op, provider=backend, kernel_origin=impl.kernel_origin, signature=_signature(args),
          skipped=tuple(skipped), name=name, recipe=recipe, stage=current.stage)
      _selections[selection] = None
      return impl.fn(*args, **kwargs, **stateful)
    skipped.append((backend, reason))
  if recipe is not None:
    raise CannotRun(recipe, name, skipped)
  raise RuntimeError(f"no provider ran {op}: {skipped}")


def check_region() -> None:
  """Raises unless the current policy's region is what its entries say, from
  the selections of the stages' trace: every entry of `include` and `exclude`
  covers a linear layer of its stage, and some call took the recipe."""
  current = current_policy()
  if current.recipe is None:
    return
  carried = {}
  for s in _selections:
    if s.name is not None:
      carried.setdefault(s.stage, set()).add(s.name)
  every = set().union(*carried.values())
  for flag, entries in (("include", current.include), ("exclude", current.exclude)):
    for entry in entries:
      stage = entry_stage(entry)
      rest = entry.partition(".")[2]
      names_there = every if stage is None else carried.get(stage, set())
      if not any(_covers((entry if stage is None else rest,), n) for n in names_there):
        where = "" if stage is None else f" of stage {stage}"
        raise ValueError(
            f"--quantization_{flag}={entry} names no linear layer{where}; the model's linear "
            f"layers are {', '.join(sorted(every)) or 'none'}")
  if not any(s.recipe for s in _selections):
    raise ValueError(f"--quantization={current.recipe} reaches no linear layer of the model")


def selections() -> list[Selection]:
  """Every distinct dispatch decision since the last `reset_selections()`."""
  return list(_selections)


def reset_selections() -> None:
  _selections.clear()


def summary() -> str:
  """One line per op, name and provider, with the recipe, the kernels and what
  was skipped."""
  lines = {}
  for s in _selections:
    skipped = "; ".join(f"{p} skipped: {r}" for p, r in s.skipped)
    call = s.op + (f" {s.name}" if s.name else "")
    ran = s.provider + (f" {s.recipe}" if s.recipe else "")
    line = f"{call} -> {ran} ({s.kernel_origin})" + (f" [{skipped}]" if skipped else "")
    lines[line] = None
  return "\n".join(lines) or "(no ops dispatched)"
