"""Host driver for compiled single-step depth-1 speculative decode."""

from __future__ import annotations

import mlx.core as mx

from loopengine.speculate import SpecStats
from loopengine.spec_device import flatten_state, init_state, spec_step, unflatten_state


_COMPILED = {}


def device_decode(model, cache, first_token, max_tokens, loops, eos_id, stop_on_eos, draft_depth, chunk_k):
    if max_tokens <= 0:
        return [], SpecStats()
    if max_tokens == 1 or (stop_on_eos and first_token == eos_id):
        return [first_token], SpecStats()
    cache.allocate_fixed()
    eos = eos_id if stop_on_eos else None
    state = init_state(model, cache, first_token, max_tokens, eos)

    arrays, meta = flatten_state(state)
    compiled = _compiled_step(model, meta, loops, draft_depth, max_tokens, eos, cache.capacity)

    tokens = [first_token]
    guard = 0
    limit = max_tokens * loops * 4 + 8
    pending = None
    while len(tokens) < max_tokens and guard < limit:
        nxt = arrays
        for _ in range(chunk_k):
            nxt = compiled(*nxt)
        ring, emitted, finished = _snapshot(nxt, meta)
        # Submit the next K-step window before reading the previous ring.
        mx.async_eval(nxt, ring, emitted, finished)
        if pending is not None:
            tokens = _read_pending(pending, max_tokens, eos_id, stop_on_eos)
            if _done(tokens, max_tokens, eos_id, stop_on_eos):
                arrays = pending[3]
                pending = None
                break
        pending = (ring, emitted, finished, nxt)
        arrays = nxt
        guard += chunk_k
    if pending is not None:
        tokens = _read_pending(pending, max_tokens, eos_id, stop_on_eos)
        arrays = pending[3]
    state = unflatten_state(arrays, meta)
    mx.eval(state["accept"], state["reject"], state["verified"], state["steps"])
    stats = SpecStats(
        recurrent_steps=int(state["steps"].item()),
        verified=int(state["verified"].item()),
        accepted_first=int(state["accept"].item()),
        rejected=int(state["reject"].item()),
    )
    if not tokens:
        tokens = [first_token]
    cache.keys, cache.values = state["keys"], state["values"]
    cache.advance(stats.verified)
    return tokens[:max_tokens], stats


def _snapshot(arrays, meta):
    state = unflatten_state(arrays, meta)
    # Copy so a later compiled call cannot reuse the buffer being read back.
    return mx.array(state["ring"]), mx.array(state["emitted"]), mx.array(state["finished"])


def _done(tokens, max_tokens, eos_id, stop_on_eos) -> bool:
    if len(tokens) >= max_tokens:
        return True
    return bool(stop_on_eos and eos_id is not None and tokens and tokens[-1] == eos_id)


def _read_pending(pending, max_tokens, eos_id, stop_on_eos):
    ring, emitted, finished, _arrays = pending
    mx.eval(ring, emitted, finished)
    count = max(0, min(int(emitted.item()), max_tokens))
    tokens = [int(x) for x in ring[:count].tolist()]
    if stop_on_eos and eos_id is not None and eos_id in tokens:
        tokens = tokens[: tokens.index(eos_id) + 1]
    return tokens[:max_tokens]


def _compiled_step(model, meta, loops, draft_depth, max_tokens, eos_id, capacity):
    key = (id(model), loops, draft_depth, max_tokens, eos_id, capacity)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn

    def one(*arrays):
        state = unflatten_state(arrays, meta)
        state = spec_step(model, state, loops, draft_depth, max_tokens, eos_id, capacity)
        flat, _ = flatten_state(state)
        return flat

    fn = mx.compile(one)
    _COMPILED[key] = fn
    return fn
