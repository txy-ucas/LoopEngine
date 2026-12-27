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
    max_branches: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.verified == 0:
            return 0.0
        return (self.accepted_first + self.accepted_second) / self.verified

    @property
    def tokens_per_step(self) -> float:
        return 0.0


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

    cache.allocate_fixed()
    stats = SpecStats()
    generated = [first_token]
    if max_tokens <= 1 or (stop_on_eos and eos_id is not None and first_token == eos_id):
        return generated, stats

    branches: dict[int, _Branch] = {}
    next_id = 0

    def spawn(token: int, position: int, parent: int | None, side: bool = False) -> _Branch:
        nonlocal next_id
        hidden = model.embed(mx.array([[token]], dtype=mx.int32)).astype(model.dtype)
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
        _advance(model, cache, branches, active, loops)
        stats.recurrent_steps += 1

        for branch in active:
            if branch.depth == draft_depth and branch.child1 is None and len(generated) < max_tokens:
                if sum(1 for b in live() if b.depth < loops) >= max_branches:
                    continue
                draft = _greedy(model, branch.hidden)
                stats.drafted += 1
                child = spawn(draft, branch.position + 1, branch.bid, side=branch.side)
                branch.draft1 = draft
                branch.child1 = child.bid
            if (
                second_depth is not None
                and branch.depth == second_depth
                and branch.draft1 is not None
                and branch.child2 is None
            ):
                proposal = _greedy(model, branch.hidden)
                if proposal != branch.draft1 and sum(1 for b in live() if b.depth < loops) < max_branches:
                    stats.drafted += 1
                    child = spawn(proposal, branch.position + 1, branch.bid, side=True)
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
                _drop_subtree(branches, branch.child2)
            elif branch.draft2 is not None and branch.draft2 == target:
                stats.accepted_second += 1
                accepted = branch.child2
                _drop_subtree(branches, branch.child1)
            else:
                stats.rejected += 1
                _drop_subtree(branches, branch.child1)
                _drop_subtree(branches, branch.child2)

            _commit_branch(cache, branch)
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


_COMPILED: dict[tuple[int, int, int], object] = {}


def _advance(model: LoopModel, cache: LoopKVCache, branches: dict[int, _Branch], active: list[_Branch], loops: int) -> None:
    primary = [b for b in active if not b.side]
    side = [b for b in active if b.side]
    if primary:
        _advance_group(model, cache, branches, primary, side=False)
    if side:
        _advance_group(model, cache, branches, side, side=True)


def _advance_group(model, cache, branches, active, side: bool) -> None:
    n_layers = model.n_layers
    batch = len(active)
    if side:
        for branch in active:
            for layer_i in range(n_layers):
                _ensure_side_plane(model, cache, branches, branch, branch.depth * n_layers + layer_i)
    hidden = mx.concatenate([b.hidden for b in active], axis=0)
    offsets = mx.array([b.position for b in active], dtype=mx.int32)
    keys = []
    values = []
    planes = []
    for branch in active:
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            planes.append(plane)
            if side:
                keys.append(branch.keys[plane])
                values.append(branch.values[plane])
            else:
                keys.append(cache.keys[plane])
                values.append(cache.values[plane])
    compiled = _compiled_step(model, batch, cache.capacity)
    hidden, keys, values = compiled(hidden, offsets, keys, values)
    for i, branch in enumerate(active):
        branch.hidden = hidden[i : i + 1]
        for layer_i in range(n_layers):
            plane = branch.depth * n_layers + layer_i
            slot = i * n_layers + layer_i
            if side:
                branch.keys[plane] = keys[slot]
                branch.values[plane] = values[slot]
            else:
                cache.keys[plane] = keys[slot]
                cache.values[plane] = values[slot]
            branch.ready[plane] = True
        branch.depth += 1


def _compiled_step(model: LoopModel, batch: int, capacity: int):
    key = (id(model), batch, capacity)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = model.compile_ouro_branch_loop(batch, capacity)
        _COMPILED[key] = fn
    return fn


def _ensure_side_plane(model: LoopModel, cache: LoopKVCache, branches: dict[int, _Branch], branch: _Branch, plane: int) -> None:
    if branch.ready[plane]:
        return
    key = mx.array(cache.keys[plane])
    value = mx.array(cache.values[plane])
    parent = branch.parent
    while parent is not None:
        ancestor = branches[parent]
        if ancestor.side and ancestor.position >= cache.offset:
            if not ancestor.ready[plane]:
                raise RuntimeError("side branch is missing a parent loop plane")
            pos = ancestor.position
            key[:, :, pos : pos + 1, :] = ancestor.keys[plane][:, :, pos : pos + 1, :]
            value[:, :, pos : pos + 1, :] = ancestor.values[plane][:, :, pos : pos + 1, :]
        parent = ancestor.parent
    branch.keys[plane] = key
    branch.values[plane] = value
    branch.ready[plane] = True


def _commit_branch(cache: LoopKVCache, branch: _Branch) -> None:
    if branch.position != cache.offset:
        raise RuntimeError("committed branch is not at the cache frontier")
    if branch.side:
        for plane in range(cache.n_planes):
            if not branch.ready[plane]:
                raise RuntimeError("committed branch is missing loop KV")
            pos = branch.position
            cache.keys[plane][:, :, pos : pos + 1, :] = branch.keys[plane][:, :, pos : pos + 1, :]
            cache.values[plane][:, :, pos : pos + 1, :] = branch.values[plane][:, :, pos : pos + 1, :]
    elif not all(branch.ready):
        raise RuntimeError("committed branch is missing loop KV")
    cache.advance(1)


def _drop_subtree(branches: dict[int, _Branch], root: int | None) -> None:
    if root is None or root not in branches or not branches[root].alive:
        return
    stack = [root]
    while stack:
        bid = stack.pop()
        branch = branches[bid]
        if not branch.alive:
            continue
        branch.alive = False
        if branch.child1 is not None:
            stack.append(branch.child1)
        if branch.child2 is not None:
            stack.append(branch.child2)


def _greedy(model: LoopModel, hidden: mx.array) -> int:
    logits = model.lm_head(hidden)
    token = mx.argmax(logits[0, -1])
    mx.eval(token)
    return int(token.item())
