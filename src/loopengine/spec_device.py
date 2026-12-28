"""Depth-1 device-side LoopSpec step.

The step is a pure function of fixed-shape arrays. Depth-2 side branches are
left out. Every live slot writes its own token into the shared main KV, and a
rejected draft only drops later slots. No input buffer is updated in place.
"""

from __future__ import annotations

import mlx.core as mx

from loopengine.cache import LoopKVCache
from loopengine.model import LoopModel
from loopengine.ops import rms_norm, rope, swiglu

B = 4


def init_state(model: LoopModel, cache: LoopKVCache, first_token: int, max_tokens: int, eos_id: int | None):
    hidden0 = model.embed(mx.array([[first_token]], dtype=mx.int32)).astype(model.dtype)
    hidden = mx.concatenate([hidden0] + [mx.zeros_like(hidden0) for _ in range(B - 1)], axis=0)
    zeros = mx.zeros((B,), dtype=mx.int32)
    ring = mx.zeros((max_tokens,), dtype=mx.int32)
    ring = _write(ring, mx.array(0, dtype=mx.int32), mx.array(first_token, dtype=mx.int32))
    finished = 1 if eos_id is not None and first_token == eos_id else 0
    return {
        "hidden": hidden,
        "alive": _write(zeros, mx.array(0, dtype=mx.int32), mx.array(1, dtype=mx.int32)),
        "depth": zeros,
        "pos": _write(zeros, mx.array(0, dtype=mx.int32), mx.array(cache.offset, dtype=mx.int32)),
        "token": _write(zeros, mx.array(0, dtype=mx.int32), mx.array(first_token, dtype=mx.int32)),
        "draft": zeros,
        "child": mx.full((B,), -1, dtype=mx.int32),
        "has_draft": zeros,
        "frontier": mx.array(0, dtype=mx.int32),
        "length": mx.array(cache.offset, dtype=mx.int32),
        "emitted": mx.array(1, dtype=mx.int32),
        "finished": mx.array(finished, dtype=mx.int32),
        "ring": ring,
        "accept": mx.array(0, dtype=mx.int32),
        "reject": mx.array(0, dtype=mx.int32),
        "verified": mx.array(0, dtype=mx.int32),
        "steps": mx.array(0, dtype=mx.int32),
        "keys": [mx.array(k) for k in cache.keys],
        "values": [mx.array(v) for v in cache.values],
    }


def spec_step(model: LoopModel, state: dict, loops: int, draft_depth: int, max_tokens: int, eos_id: int | None, capacity: int):
    finished = state["finished"]
    active = state["alive"] * (state["depth"] < loops) * (1 - finished)
    hidden, keys, values = _advance(model, state, active, capacity, loops)
    depth = mx.where(active.astype(mx.bool_), state["depth"] + 1, state["depth"])
    state = dict(state)
    state["hidden"] = mx.where(active[:, None, None].astype(mx.bool_), hidden, state["hidden"])
    state["depth"] = depth
    state["keys"] = keys
    state["values"] = values
    state["steps"] = state["steps"] + (1 - finished)
    # Verify before drafting so a slot that just finished can be reused.
    # Drafting first needs a fifth slot, because four live branches fill B=4.
    state = _verify(model, state, loops, max_tokens, eos_id, finished)
    state = _draft(model, state, draft_depth, max_tokens)
    return state


def _advance(model, state, active, capacity, loops):
    cfg = model.config
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 10000.0))
    n_layers = model.n_layers
    hidden = state["hidden"]
    keys = list(state["keys"])
    values = list(state["values"])
    depth = state["depth"]
    pos = state["pos"]
    for layer_i, layer in enumerate(model.layers):
        residual = hidden
        x = rms_norm(hidden, layer.n1, eps)
        q = layer.q_proj(x).reshape(B, 1, model.n_heads, model.head_dim).transpose(0, 2, 1, 3)
        k = layer.k_proj(x).reshape(B, 1, model.n_kv_heads, model.head_dim).transpose(0, 2, 1, 3)
        v = layer.v_proj(x).reshape(B, 1, model.n_kv_heads, model.head_dim).transpose(0, 2, 1, 3)
        q = rope(q, model.head_dim, theta, pos, False)
        k = rope(k, model.head_dim, theta, pos, False)
        # Work on this layer's loop planes only. A 4-plane stack is cheap to
        # update; scattering into the full cache copied every plane.
        local_depth = mx.minimum(depth, loops - 1)
        cand_k = mx.stack([keys[local * n_layers + layer_i] for local in range(loops)], axis=0)
        cand_v = mx.stack([values[local * n_layers + layer_i] for local in range(loops)], axis=0)
        gathered_k = []
        gathered_v = []
        for b in range(B):
            write = active[b].astype(mx.bool_)
            plane_k = mx.take(cand_k, local_depth[b], axis=0)
            plane_v = mx.take(cand_v, local_depth[b], axis=0)
            updated_k = mx.where(
                write,
                mx.slice_update(plane_k, k[b : b + 1], start_indices=pos[b : b + 1], axes=(2,)),
                plane_k,
            )
            updated_v = mx.where(
                write,
                mx.slice_update(plane_v, v[b : b + 1], start_indices=pos[b : b + 1], axes=(2,)),
                plane_v,
            )
            cand_k = mx.where(
                write,
                mx.slice_update(cand_k, updated_k, start_indices=local_depth[b].reshape(1), axes=(0,)),
                cand_k,
            )
            cand_v = mx.where(
                write,
                mx.slice_update(cand_v, updated_v, start_indices=local_depth[b].reshape(1), axes=(0,)),
                cand_v,
            )
            gathered_k.append(updated_k)
            gathered_v.append(updated_v)
        for local in range(loops):
            keys[local * n_layers + layer_i] = cand_k[local]
            values[local * n_layers + layer_i] = cand_v[local]
        key = mx.concatenate(gathered_k, axis=0)
        value = mx.concatenate(gathered_v, axis=0)
        mask = (mx.arange(capacity)[None, :] <= pos[:, None])[:, None, None, :]
        out = mx.fast.scaled_dot_product_attention(
            q, key, value, scale=model.head_dim**-0.5, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, 1, model.n_heads * model.head_dim)
        x = layer.o_proj(out)
        x = rms_norm(x, layer.n2, eps)
        hidden = residual + x
        residual = hidden
        x = rms_norm(hidden, layer.n3, eps)
        x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
        x = rms_norm(x, layer.n4, eps)
        hidden = residual + x
    hidden = rms_norm(hidden, model.final_norm, eps)
    return hidden, keys, values


def _draft(model, state, draft_depth, max_tokens):
    logits = model.lm_head(state["hidden"])
    proposal = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
    # Verification can have killed a child or recycled its slot. Only the
    # post-verification state can safely start new branches.
    last = state["length"] + max_tokens - state["emitted"]
    need = (
        state["alive"] * (state["depth"] == draft_depth)
        * (1 - state["has_draft"]) * (1 - state["finished"])
        * (state["pos"] + 1 < last)
    )
    for b in range(B):
        free = mx.argmin(state["alive"]).astype(mx.int32)
        has_free = mx.any(state["alive"] == 0)
        do_spawn = (need[b] == 1) & has_free
        token = proposal[b]
        hidden = model.embed(token.reshape(1, 1)).astype(model.dtype)
        state["alive"] = _set(state["alive"], free, mx.array(1, dtype=mx.int32), do_spawn)
        state["depth"] = _set(state["depth"], free, mx.array(0, dtype=mx.int32), do_spawn)
        state["pos"] = _set(state["pos"], free, state["pos"][b] + 1, do_spawn)
        state["token"] = _set(state["token"], free, token, do_spawn)
        state["draft"] = _set(state["draft"], free, mx.array(0, dtype=mx.int32), do_spawn)
        state["child"] = _set(state["child"], free, mx.array(-1, dtype=mx.int32), do_spawn)
        state["has_draft"] = _set(state["has_draft"], free, mx.array(0, dtype=mx.int32), do_spawn)
        state["hidden"] = _set_hidden(state["hidden"], free, hidden, do_spawn)
        state["draft"] = _set(state["draft"], mx.array(b, dtype=mx.int32), token, do_spawn)
        state["child"] = _set(state["child"], mx.array(b, dtype=mx.int32), free, do_spawn)
        state["has_draft"] = _set(state["has_draft"], mx.array(b, dtype=mx.int32), mx.array(1, dtype=mx.int32), do_spawn)
    return state


def _verify(model, state, loops, max_tokens, eos_id, finished):
    frontier = state["frontier"]
    ready = (
        (mx.take(state["depth"], frontier, axis=0) == loops)
        & (mx.take(state["alive"], frontier, axis=0) == 1)
        & (finished == 0)
    )
    hidden = mx.take(state["hidden"], frontier, axis=0)[None]
    target = mx.argmax(model.lm_head(hidden)[0, -1, :]).astype(mx.int32)
    draft = mx.take(state["draft"], frontier, axis=0)
    child = mx.take(state["child"], frontier, axis=0)
    has_draft = mx.take(state["has_draft"], frontier, axis=0) == 1
    accept = ready & has_draft & (draft == target) & (child >= 0) & (mx.take(state["alive"], mx.maximum(child, 0), axis=0) == 1)
    reject = ready & (~accept)

    emit_at = state["emitted"]
    can_emit = ready & (emit_at < max_tokens)
    state["ring"] = mx.where(can_emit, _write(state["ring"], emit_at, target), state["ring"])
    state["emitted"] = mx.where(can_emit, emit_at + 1, emit_at)
    state["length"] = mx.where(ready, state["length"] + 1, state["length"])
    eos = mx.array(-1 if eos_id is None else eos_id, dtype=mx.int32)
    hit_eos = can_emit & (eos >= 0) & (target == eos)
    done = can_emit & ((state["emitted"] >= max_tokens) | hit_eos)
    state["finished"] = mx.where(done | (finished == 1), mx.array(1, dtype=mx.int32), state["finished"])

    state["accept"] = state["accept"] + accept.astype(mx.int32)
    state["reject"] = state["reject"] + reject.astype(mx.int32)
    state["verified"] = state["verified"] + ready.astype(mx.int32)
    state["alive"] = _set(state["alive"], frontier, mx.array(0, dtype=mx.int32), ready)

    # A rejected draft drops every slot after the frontier position.
    frontier_pos = mx.take(state["pos"], frontier, axis=0)
    drop = reject & (state["pos"] > frontier_pos)
    state["alive"] = mx.where(drop, mx.array(0, dtype=mx.int32), state["alive"])

    restart = reject & (state["finished"] == 0)
    state = _restart(model, state, target, restart)
    state["frontier"] = mx.where(accept, child, mx.where(restart, state["frontier"], frontier))
    return state


def _restart(model, state, token, do):
    free = mx.argmin(state["alive"]).astype(mx.int32)
    hidden = model.embed(token.reshape(1, 1)).astype(model.dtype)
    state["alive"] = _set(state["alive"], free, mx.array(1, dtype=mx.int32), do)
    state["depth"] = _set(state["depth"], free, mx.array(0, dtype=mx.int32), do)
    state["pos"] = _set(state["pos"], free, state["length"], do)
    state["token"] = _set(state["token"], free, token, do)
    state["draft"] = _set(state["draft"], free, mx.array(0, dtype=mx.int32), do)
    state["child"] = _set(state["child"], free, mx.array(-1, dtype=mx.int32), do)
    state["has_draft"] = _set(state["has_draft"], free, mx.array(0, dtype=mx.int32), do)
    state["hidden"] = _set_hidden(state["hidden"], free, hidden, do)
    state["frontier"] = mx.where(do, free, state["frontier"])
    return state


def _write(arr, index, value):
    return mx.slice_update(arr, value.reshape(1), start_indices=index.reshape(1), axes=(0,))


def _set(arr, index, value, do):
    updated = _write(arr, index, value)
    return mx.where(do, updated, arr)


def _set_hidden(hidden, index, value, do):
    updated = mx.slice_update(hidden, value, start_indices=index.reshape(1), axes=(0,))
    return mx.where(do, updated, hidden)


def flatten_state(state: dict):
    arrays = []
    meta = []
    for key, value in state.items():
        if isinstance(value, list):
            meta.append((key, "list", len(value)))
            arrays.extend(value)
        else:
            meta.append((key, "arr", 1))
            arrays.append(value)
    return arrays, meta


def unflatten_state(arrays, meta):
    state = {}
    i = 0
    for key, kind, n in meta:
        if kind == "list":
            state[key] = list(arrays[i : i + n])
            i += n
        else:
            state[key] = arrays[i]
            i += 1
    return state
