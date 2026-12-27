"""Host driver for compiled K-step speculative decode."""

from __future__ import annotations

import mlx.core as mx

from loopengine.speculate import SpecStats
from loopengine.spec_device import flatten_state, init_state, spec_step, unflatten_state


_COMPILED = {}


def device_decode(model, cache, first_token, max_tokens, loops, eos_id, stop_on_eos, draft_depth, second_draft, chunk_k):
    cache.allocate_fixed()
    state = init_state(model, cache, first_token, max_tokens, eos_id if stop_on_eos else None)
    if max_tokens <= 1 or int(state["finished"].item()) == 1:
        return [first_token], SpecStats()

    arrays, meta = flatten_state(state)
    compiled = _compiled_chunk(model, meta, loops, draft_depth, second_draft, max_tokens, eos_id if stop_on_eos else None, cache.capacity, chunk_k)

    tokens = [first_token]
    guard = 0
    limit = max_tokens * loops * 4 + 8
    pending = None
    while len(tokens) < max_tokens and guard < limit:
        next_arrays = compiled(*arrays)
        mx.async_eval(next_arrays)
        if pending is not None:
            mx.eval(pending)
            tokens = _tokens_from_state(pending, meta, max_tokens, eos_id, stop_on_eos)
            arrays = pending
            if len(tokens) >= max_tokens or (stop_on_eos and eos_id is not None and tokens and tokens[-1] == eos_id):
                pending = next_arrays
                break
        else:
            arrays = next_arrays
        pending = next_arrays
        guard += chunk_k
    if pending is not None:
        mx.eval(pending)
        tokens = _tokens_from_state(pending, meta, max_tokens, eos_id, stop_on_eos)
        arrays = pending
    state = unflatten_state(arrays, meta)
    mx.eval(state["accept1"], state["accept2"], state["reject"], state["verified_n"], state["steps"])
    stats = SpecStats(
        recurrent_steps=int(state["steps"].item()),
        verified=int(state["verified_n"].item()),
        accepted_first=int(state["accept1"].item()),
        accepted_second=int(state["accept2"].item()),
        rejected=int(state["reject"].item()),
    )
    return tokens[:max_tokens], stats


def _tokens_from_state(arrays, meta, max_tokens, eos_id, stop_on_eos):
    state = unflatten_state(arrays, meta)
    mx.eval(state["ring"], state["emitted"])
    count = max(0, min(int(state["emitted"].item()), max_tokens))
    tokens = [int(x) for x in state["ring"][:count].tolist()]
    if stop_on_eos and eos_id is not None and eos_id in tokens:
        tokens = tokens[: tokens.index(eos_id) + 1]
    return tokens[:max_tokens]


def _compiled_chunk(model, meta, loops, draft_depth, second_draft, max_tokens, eos_id, capacity, chunk_k):
    key = (id(model), loops, draft_depth, second_draft, max_tokens, eos_id, capacity, chunk_k)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn

    def one(*arrays):
        state = unflatten_state(arrays, meta)
        state = spec_step(model, state, loops, draft_depth, second_draft, max_tokens, eos_id, capacity)
        flat, _ = flatten_state(state)
        return flat

    compiled_one = mx.compile(one)

    def chunk(*arrays):
        # A fully unrolled K=4 Ouro graph hit a Metal command-buffer timeout.
        # One compiled step, repeated K times, keeps the same device state machine.
        for _ in range(chunk_k):
            arrays = compiled_one(*arrays)
        return arrays

    fn = chunk
    _COMPILED[key] = fn
    return fn
