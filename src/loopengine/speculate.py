"""Pipelined self-speculative decode for Ouro, following LoopSpec.

A shallow loop drafts the next token and starts a child branch before the
parent reaches full depth. Active branches advance together so one weight
read serves several loop depths. Each branch keeps the KV for its own token;
a rejected draft drops that branch and its descendants without touching the
committed prefix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

from loopengine.cache import LoopKVCache
from loopengine.model import LoopModel


@dataclass
class SpecStats:
    recurrent_steps: int = 0
    verified: int = 0
    accepted_first: int = 0
    accepted_second: int = 0
    rejected: int = 0
    drafted: int = 0
    gated: int = 0
    max_branches: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.verified == 0:
            return 0.0
        return (self.accepted_first + self.accepted_second) / self.verified

    @property
    def tokens_per_step(self) -> float:
        return self.verified / self.recurrent_steps if self.recurrent_steps else 0.0


@dataclass
class _Branch:
    bid: int
    parent: int | None
    position: int
    token: int
    depth: int
    hidden: mx.array
    draft1: int | None = None
    draft2: int | None = None
    child1: int | None = None
    child2: int | None = None
    verified: bool = False
    alive: bool = True
    keys: list[mx.array | None] = field(default_factory=list)
    values: list[mx.array | None] = field(default_factory=list)
    ready: list[bool] = field(default_factory=list)
    side: bool = False
    slot: int = -1
    diverge: int = -1


def speculate_decode(
    model: LoopModel,
    cache: LoopKVCache,
    first_token: int,
    max_tokens: int,
    loops: int,
    eos_id: int | None,
    stop_on_eos: bool,
    draft_depth: int = 1,
    second_draft: bool = True,
    max_branches: int = 8,
    draft_prefix: str = "aligned",
    spec_prob: float = 0.0,
    spec_margin: float = 0.0,
    spec_dynamic: bool = False,
) -> tuple[list[int], SpecStats]:
    """Decode greedily from an already chosen first token.

    The returned tokens match full-depth greedy decode. Speculation only
    changes how those tokens are computed.
    """
    if model.family != "ouro":
        raise ValueError("self-speculation is implemented for Ouro")
    if cache.policy != "full":
        raise ValueError("self-speculation currently requires the full KV policy")
    if draft_depth < 1 or draft_depth >= loops:
        raise ValueError("draft depth must be between 1 and loops-1")
    second_depth = draft_depth + 1 if second_draft and draft_depth + 1 < loops else None

    stats = SpecStats()
    if max_tokens <= 0:
        return [], stats
    if max_tokens == 1 or (stop_on_eos and first_token == eos_id):
        return [first_token], stats
    cache.allocate_fixed()
    scratch = _Scratch(model, cache, slots=8)
    recent: list[int] = []
    speculate_on = True
    probe_after = 0
    generated = [first_token]

    branches: dict[int, _Branch] = {}
    next_id = 0

    def spawn(token: int, position: int, parent: int | None, side: bool = False, diverge: int = -1) -> _Branch:
        nonlocal next_id
        hidden = model.embed(mx.array([[token]], dtype=mx.int32)).astype(model.dtype)
        slot = scratch.acquire() if side else -1
        branch = _Branch(
            bid=next_id,
            parent=parent,
            position=position,
            token=token,
            depth=0,
            hidden=hidden,
            keys=[None] * cache.n_planes,
            values=[None] * cache.n_planes,
            ready=[False] * cache.n_planes,
            side=side,
            slot=slot,
            diverge=diverge if side else position,
        )
        branches[next_id] = branch
        next_id += 1
        return branch

    root = spawn(first_token, cache.offset, None)
    frontier = root.bid

    def live() -> list[_Branch]:
        return [b for b in branches.values() if b.alive]

    while len(generated) < max_tokens:
        active = [b for b in live() if b.depth < loops]
        if not active:
            # The frontier finished verification and no child survived.
            parent = branches[frontier]
            token = generated[-1]
            root = spawn(token, cache.offset, None)
            frontier = root.bid
            active = [root]
        stats.max_branches = max(stats.max_branches, len(active))
        # Keep the verifying branch on its own loop planes. A deep prefix read
        # is only a side probe for the draft token.
        probe_from = {
            b.bid: b.hidden
            for b in active
            if draft_prefix != "aligned" and b.depth + 1 == draft_depth and not b.side
        }
        _advance(model, cache, scratch, branches, active, loops)
        stats.recurrent_steps += 1

        for branch in active:
            if branch.depth == draft_depth and branch.child1 is None and len(generated) < max_tokens:
                if sum(1 for b in live() if b.depth < loops) >= max_branches:
                    continue
                if branch.side and not scratch.free:
                    continue
                if not speculate_on:
                    stats.gated += 1
                    continue
                draft_hidden = branch.hidden
                if branch.bid in probe_from:
                    draft_hidden = _draft_probe(
                        model, cache, branch, probe_from[branch.bid], loops, draft_prefix
                    )
                if spec_prob > 0 or spec_margin > 0:
                    draft, prob, margin = _draft_readout(model, draft_hidden)
                    if (spec_prob > 0 and prob < spec_prob) or (spec_margin > 0 and margin < spec_margin):
                        stats.gated += 1
                        continue
                else:
                    draft = _greedy(model, draft_hidden)
                stats.drafted += 1
                child = spawn(
                    draft, branch.position + 1, branch.bid,
                    side=branch.side, diverge=branch.diverge if branch.side else branch.position + 1,
                )
                branch.draft1 = draft
                branch.child1 = child.bid
            if (
                second_depth is not None
                and branch.depth == second_depth
                and branch.draft1 is not None
                and branch.child2 is None
            ):
                proposal = _greedy(model, branch.hidden)
                if proposal != branch.draft1 and scratch.free and sum(1 for b in live() if b.depth < loops) < max_branches:
                    stats.drafted += 1
                    child = spawn(proposal, branch.position + 1, branch.bid, side=True, diverge=branch.position + 1)
                    branch.draft2 = proposal
                    branch.child2 = child.bid

        finished = [b for b in live() if b.depth == loops and not b.verified]
        finished.sort(key=lambda b: b.position)
        for branch in finished:
            if branch.bid != frontier:
                continue
            branch.verified = True
            target = _greedy(model, branch.hidden)
            stats.verified += 1
            accepted = None
            if branch.draft1 is not None and branch.draft1 == target:
                stats.accepted_first += 1
                accepted = branch.child1
                _drop_subtree(branches, scratch, branch.child2)
                recent.append(1)
            elif branch.draft2 is not None and branch.draft2 == target:
                stats.accepted_second += 1
                accepted = branch.child2
                _drop_subtree(branches, scratch, branch.child1)
                recent.append(1)
            else:
                stats.rejected += 1
                _drop_subtree(branches, scratch, branch.child1)
                _drop_subtree(branches, scratch, branch.child2)
                if branch.draft1 is not None:
                    recent.append(0)
            if spec_dynamic:
                if len(recent) > 6:
                    recent.pop(0)
                if speculate_on and len(recent) >= 4 and (sum(recent) / len(recent)) < 0.5:
                    speculate_on = False
                    probe_after = 4
                    recent.clear()
                elif not speculate_on:
                    probe_after -= 1
                    if probe_after <= 0:
                        speculate_on = True

            _commit_branch(cache, scratch, branches, branch)
            branch.alive = False
            generated.append(target)
            if len(generated) >= max_tokens or (stop_on_eos and eos_id is not None and target == eos_id):
                return generated, stats
            if accepted is not None and branches[accepted].alive:
                frontier = accepted
            else:
                nxt = spawn(target, cache.offset, None)
                frontier = nxt.bid
            break

    return generated, stats


_COMPILED: dict[tuple, object] = {}


class _Scratch:
    def __init__(self, model: LoopModel, cache: LoopKVCache, slots: int) -> None:
        self.slots = slots
        self.free = list(range(slots))
        shape = (1, model.n_kv_heads, slots, model.head_dim)
        self.keys = [mx.zeros(shape, dtype=cache.dtype) for _ in range(cache.n_planes)]
        self.values = [mx.zeros(shape, dtype=cache.dtype) for _ in range(cache.n_planes)]

    def acquire(self) -> int:
        if not self.free:
            raise RuntimeError("scratch slots exhausted")
        return self.free.pop()

    def release(self, slot: int) -> None:
        if slot >= 0 and slot not in self.free:
            self.free.append(slot)


def _advance(model, cache, scratch, branches, active, loops) -> None:
    primary = [b for b in active if not b.side]
    side = [b for b in active if b.side]
    if primary:
        _advance_primary(model, cache, primary)
    for branch in side:
        _advance_side(model, cache, scratch, branches, [branch])


def _draft_probe(model, cache, branch, hidden, loops, draft_prefix):
    n_layers = model.n_layers
    offsets = mx.array([branch.position], dtype=mx.int32)
    committed = mx.array(cache.offset, dtype=mx.int32)
    keys, values, mature_keys, mature_values = [], [], [], []
    for layer_i in range(n_layers):
        plane = branch.depth * n_layers + layer_i
        # The branch has already advanced, so its draft plane is depth-1.
        plane = (branch.depth - 1) * n_layers + layer_i
        mature = (loops - 1) * n_layers + layer_i
        keys.append(cache.keys[plane])
        values.append(cache.values[plane])
        mature_keys.append(cache.keys[mature])
        mature_values.append(cache.values[mature])
    probed, _, _ = _compiled_draft(model, 1, cache.capacity, draft_prefix)(
        hidden, offsets, committed, keys, values, mature_keys, mature_values
    )
    return probed


def _advance_primary(model, cache, active) -> None:
    n_layers = model.n_layers
    batch = len(active)
    hidden = mx.concatenate([b.hidden for b in active], axis=0)
    offsets = mx.array([b.position for b in active], dtype=mx.int32)
    keys, values = [], []
    for branch in active:
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            keys.append(cache.keys[plane])
            values.append(cache.values[plane])
    hidden, keys, values = _compiled_primary(model, batch, cache.capacity)(hidden, offsets, keys, values)
    for i, branch in enumerate(active):
        branch.hidden = hidden[i : i + 1]
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            slot = i * n_layers + layer_i
            cache.keys[plane] = keys[slot]
            cache.values[plane] = values[slot]
            branch.ready[plane] = True
        branch.depth += 1


def _advance_side(model, cache, scratch, branches, active) -> None:
    n_layers = model.n_layers
    batch = len(active)
    hidden = mx.concatenate([b.hidden for b in active], axis=0)
    offsets = mx.array([b.position for b in active], dtype=mx.int32)
    diverge = mx.array([b.diverge for b in active], dtype=mx.int32)
    slot_ids = mx.array([b.slot for b in active], dtype=mx.int32)
    slot_mask = mx.array([_visible_slots(branches, b, scratch.slots) for b in active])
    keys, values, scratch_k, scratch_v = [], [], [], []
    for branch in active:
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            keys.append(cache.keys[plane])
            values.append(cache.values[plane])
            scratch_k.append(scratch.keys[plane])
            scratch_v.append(scratch.values[plane])
    hidden, scratch_k, scratch_v = _compiled_side(model, batch, cache.capacity, scratch.slots)(
        hidden, offsets, diverge, slot_ids, slot_mask, keys, values, scratch_k, scratch_v
    )
    for i, branch in enumerate(active):
        branch.hidden = hidden[i : i + 1]
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            slot = i * n_layers + layer_i
            scratch.keys[plane] = scratch_k[slot]
            scratch.values[plane] = scratch_v[slot]
            branch.ready[plane] = True
        branch.depth += 1


def _visible_slots(branches, branch, slots: int) -> list[bool]:
    visible = [False] * slots
    current = branch
    while current is not None and current.side:
        if current.slot >= 0:
            visible[current.slot] = True
        current = branches.get(current.parent) if current.parent is not None else None
    return visible


def _compiled_primary(model, batch, capacity):
    key = ("p", id(model), batch, capacity)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = model.compile_ouro_branch_loop(batch, capacity)
        _COMPILED[key] = fn
    return fn


def _compiled_draft(model, batch, capacity, prefix_mode):
    key = ("d", id(model), batch, capacity, prefix_mode)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = model.compile_ouro_draft_loop(batch, capacity, prefix_mode)
        _COMPILED[key] = fn
    return fn


def _compiled_side(model, batch, capacity, slots):
    key = ("s", id(model), batch, capacity, slots)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = model.compile_ouro_side_loop(batch, capacity, slots)
        _COMPILED[key] = fn
    return fn


def _commit_branch(cache, scratch, branches, branch) -> None:
    if branch.position != cache.offset:
        raise RuntimeError("committed branch is not at the cache frontier")
    if not all(branch.ready):
        raise RuntimeError("committed branch is missing loop KV")
    if branch.side:
        _promote(cache, scratch, branches, branch)
    cache.advance(1)


def _promote(cache, scratch, branches, branch) -> None:
    if not branch.side:
        return
    pos = branch.position
    for plane in range(cache.n_planes):
        if not branch.ready[plane]:
            continue
        cache.keys[plane][:, :, pos : pos + 1, :] = scratch.keys[plane][:, :, branch.slot : branch.slot + 1, :]
        cache.values[plane][:, :, pos : pos + 1, :] = scratch.values[plane][:, :, branch.slot : branch.slot + 1, :]
    scratch.release(branch.slot)
    branch.slot = -1
    branch.side = False
    for child_id in (branch.child1, branch.child2):
        if child_id is not None and branches[child_id].alive:
            _promote(cache, scratch, branches, branches[child_id])


def _drop_subtree(branches, scratch, root) -> None:
    if root is None or root not in branches or not branches[root].alive:
        return
    stack = [root]
    while stack:
        bid = stack.pop()
        branch = branches[bid]
        if not branch.alive:
            continue
        branch.alive = False
        if branch.side:
            scratch.release(branch.slot)
            branch.slot = -1
        if branch.child1 is not None:
            stack.append(branch.child1)
        if branch.child2 is not None:
            stack.append(branch.child2)


def _greedy(model: LoopModel, hidden: mx.array) -> int:
    token = _compiled_token(model)(hidden)
    mx.eval(token)
    return int(token.item())


def _draft_readout(model: LoopModel, hidden: mx.array) -> tuple[int, float, float]:
    token, prob, margin = _compiled_draft_readout(model)(hidden)
    mx.eval(token, prob, margin)
    return int(token.item()), float(prob.item()), float(margin.item())


def _compiled_token(model):
    key = ("tok", id(model))
    fn = _COMPILED.get(key)
    if fn is None:
        def read(hidden):
            return mx.argmax(model.lm_head(hidden)[0, -1])
        fn = mx.compile(read)
        _COMPILED[key] = fn
    return fn


def _compiled_draft_readout(model):
    key = ("draft", id(model))
    fn = _COMPILED.get(key)
    if fn is None:
        def read(hidden):
            logits = model.lm_head(hidden)[0, -1].astype(mx.float32)
            token = mx.argmax(logits)
            shifted = logits - mx.max(logits)
            weights = mx.exp(shifted)
            probs = weights / mx.sum(weights)
            top1 = probs[token]
            masked = mx.where(mx.arange(logits.shape[0]) == token, mx.array(-1e9, dtype=mx.float32), logits)
            top2 = probs[mx.argmax(masked)]
            return token, top1, top1 - top2
        fn = mx.compile(read)
        _COMPILED[key] = fn
    return fn
