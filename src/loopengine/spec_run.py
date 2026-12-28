"""Host driver for compiled single-step depth-1 speculative decode."""

from __future__ import annotations

import mlx.core as mx

from loopengine.spec_device import flatten_state, init_state, spec_step, unflatten_state
from loopengine.speculate import SpecStats


def device_decode(
    model,
    cache,
    first_token,
    max_tokens,
    loops,
    eos_id,
    stop_on_eos,
    draft_depth,
    chunk_k,
):
    if max_tokens <= 0:
        return [], SpecStats()
    if chunk_k < 1:
        raise ValueError("device chunk size must be >= 1")
    if max_tokens == 1 or (stop_on_eos and first_token == eos_id):
        return [first_token], SpecStats()
    cache.allocate_fixed()
    eos = eos_id if stop_on_eos else None
    state = init_state(model, cache, first_token, max_tokens, eos)

    arrays, meta = flatten_state(state)
    compiled = _compiled_step(
        model, meta, loops, draft_depth, max_tokens, eos, cache.capacity
    )

    # One verification takes at most 'loops' recurrent steps. Poll a
    # single completion flag per window; copying the entire growing token
    # ring after every window made host traffic quadratic in output length.
    remaining = (max_tokens - 1) * loops
    pending = None
    while remaining > 0:
        window = min(chunk_k, remaining)
        for _ in range(window):
            arrays = compiled(*arrays)
        remaining -= window
        mx.async_eval(arrays)
        if pending is not None and pending[0].item():
            arrays = pending[1]
            break
        state = unflatten_state(arrays, meta)
        pending = (state["finished"], arrays)

    state = unflatten_state(arrays, meta)
    mx.eval(
        state["finished"],
        state["emitted"],
        state["ring"],
        state["accept"],
        state["reject"],
        state["verified"],
        state["steps"],
    )
    if not state["finished"].item():
        raise RuntimeError("device speculation exceeded the full-depth step budget")
    count = int(state["emitted"].item())
    tokens = state["ring"][:count].tolist()
    stats = SpecStats(
        recurrent_steps=int(state["steps"].item()),
        verified=int(state["verified"].item()),
        accepted_first=int(state["accept"].item()),
        rejected=int(state["reject"].item()),
    )
    cache.keys, cache.values = state["keys"], state["values"]
    cache.advance(stats.verified)
    return tokens, stats


def _compiled_step(model, meta, loops, draft_depth, max_tokens, eos_id, capacity):
    key = ("device", loops, draft_depth, max_tokens, eos_id, capacity)

    def one(model, *arrays):
        state = unflatten_state(arrays, meta)
        state = spec_step(
            model, state, loops, draft_depth, max_tokens, eos_id, capacity
        )
        flat, _ = flatten_state(state)
        return flat

    return model.compiled_step(key, one)
