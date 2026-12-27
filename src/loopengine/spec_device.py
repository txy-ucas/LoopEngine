"""Device-side LoopSpec step.

Control state stays in mx.array values so a compiled chunk of K recurrent
steps can run without a host readback. Dead branches and a finished request
leave the state unchanged through mx.where.
"""

from __future__ import annotations

import mlx.core as mx

from loopengine.cache import LoopKVCache
from loopengine.model import LoopModel
from loopengine.ops import rms_norm, rope, swiglu

B = 8
S = 8


def init_state(model: LoopModel, cache: LoopKVCache, first_token: int, max_tokens: int, eos_id: int | None):
    hidden = model.embed(mx.array([[first_token]], dtype=mx.int32)).astype(model.dtype)
    hidden = mx.concatenate([hidden] + [mx.zeros_like(hidden) for _ in range(B - 1)], axis=0)
    zeros_i = mx.zeros((B,), dtype=mx.int32)
    alive = mx.concatenate([mx.array([1], dtype=mx.int32), mx.zeros((B - 1,), dtype=mx.int32)])
    token = mx.concatenate([mx.array([first_token], dtype=mx.int32), zeros_i[:-1]])
    pos = mx.concatenate([mx.array([cache.offset], dtype=mx.int32), zeros_i[:-1]])
    ring = mx.zeros((max_tokens,), dtype=mx.int32)
    ring = _ring_write(ring, mx.array(0, dtype=mx.int32), mx.array(first_token, dtype=mx.int32))
    scratch_shape = (cache.n_planes, 1, model.n_kv_heads, S, model.head_dim)
    state = {
        "hidden": hidden,
        "alive": alive,
        "depth": zeros_i,
        "pos": pos,
        "token": token,
        "parent": mx.full((B,), -1, dtype=mx.int32),
        "side": zeros_i,
        "slot": mx.full((B,), -1, dtype=mx.int32),
        "diverge": pos,
        "draft1": zeros_i,
        "draft2": zeros_i,
        "child1": mx.full((B,), -1, dtype=mx.int32),
        "child2": mx.full((B,), -1, dtype=mx.int32),
        "has1": zeros_i,
        "has2": zeros_i,
        "verified": zeros_i,
        "frontier": mx.array(0, dtype=mx.int32),
        "length": mx.array(cache.offset, dtype=mx.int32),
        "emitted": mx.array(1, dtype=mx.int32),
        "finished": mx.array(1 if eos_id is not None and first_token == eos_id else 0, dtype=mx.int32),
        "ring": ring,
        "accept1": mx.array(0, dtype=mx.int32),
        "accept2": mx.array(0, dtype=mx.int32),
        "reject": mx.array(0, dtype=mx.int32),
        "verified_n": mx.array(0, dtype=mx.int32),
        "steps": mx.array(0, dtype=mx.int32),
        "keys": list(cache.keys),
        "values": list(cache.values),
        "scratch_k": mx.zeros(scratch_shape, dtype=cache.dtype),
        "scratch_v": mx.zeros(scratch_shape, dtype=cache.dtype),
        "scratch_used": mx.zeros((S,), dtype=mx.int32),
    }
    return state


def _ring_write(ring, index, value):
    return mx.slice_update(ring, value.reshape(1), start_indices=index.reshape(1), axes=(0,))


def spec_step(model: LoopModel, state: dict, loops: int, draft_depth: int, second_draft: bool, max_tokens: int, eos_id: int | None, capacity: int):
    finished = state["finished"]
    active = state["alive"] * (state["depth"] < loops) * (1 - finished)
    hidden, keys, values, scratch_k, scratch_v = _advance(
        model, state, active, capacity
    )
    depth = mx.where(active.astype(mx.bool_), state["depth"] + 1, state["depth"])
    state = dict(state)
    state["hidden"] = mx.where(active[:, None, None].astype(mx.bool_), hidden, state["hidden"])
    state["depth"] = depth
    state["keys"] = keys
    state["values"] = values
    state["scratch_k"] = scratch_k
    state["scratch_v"] = scratch_v
    state["steps"] = state["steps"] + (1 - finished)

    state = _draft(model, state, active, depth, draft_depth, loops, second_draft, finished)
    state = _verify(model, state, loops, max_tokens, eos_id, finished)
    return state


def debug_alive(state):
    mx.eval(state["alive"])
    return state["alive"].tolist()


def _advance(model, state, active, capacity):
    cfg = model.config
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 10000.0))
    n_layers = model.n_layers
    h = state["hidden"]
    keys = list(state["keys"])
    values = list(state["values"])
    scratch_k = state["scratch_k"]
    scratch_v = state["scratch_v"]
    depth = state["depth"]
    pos = state["pos"]
    side = state["side"]
    slot = state["slot"]
    diverge = state["diverge"]
    stacked_k = mx.stack(keys, axis=0)
    stacked_v = mx.stack(values, axis=0)
    for layer_i, layer in enumerate(model.layers):
        residual = h
        x = rms_norm(h, layer.n1, eps)
        q = layer.q_proj(x).reshape(B, 1, model.n_heads, model.head_dim).transpose(0, 2, 1, 3)
        k = layer.k_proj(x).reshape(B, 1, model.n_kv_heads, model.head_dim).transpose(0, 2, 1, 3)
        v = layer.v_proj(x).reshape(B, 1, model.n_kv_heads, model.head_dim).transpose(0, 2, 1, 3)
        q = rope(q, model.head_dim, theta, pos, False)
        k = rope(k, model.head_dim, theta, pos, False)
        plane = depth * n_layers + layer_i
        outs = []
        for b in range(B):
            kb = k[b : b + 1]
            vb = v[b : b + 1]
            write_main = (active[b] * (1 - side[b])).astype(mx.bool_)
            write_side = (active[b] * side[b]).astype(mx.bool_)
            main_k_b = mx.take(stacked_k, plane[b], axis=0)
            main_v_b = mx.take(stacked_v, plane[b], axis=0)
            main_k_b = mx.where(
                write_main,
                mx.slice_update(main_k_b, kb, start_indices=pos[b : b + 1], axes=(2,)),
                main_k_b,
            )
            main_v_b = mx.where(
                write_main,
                mx.slice_update(main_v_b, vb, start_indices=pos[b : b + 1], axes=(2,)),
                main_v_b,
            )
            stacked_k = _scatter_plane(stacked_k, plane[b], main_k_b, write_main)
            stacked_v = _scatter_plane(stacked_v, plane[b], main_v_b, write_main)
            scratch_k = _scratch_write(scratch_k, plane[b], slot[b], kb, write_side)
            scratch_v = _scratch_write(scratch_v, plane[b], slot[b], vb, write_side)
            key_main = mx.take(stacked_k, plane[b], axis=0)
            val_main = mx.take(stacked_v, plane[b], axis=0)
            key_scr = mx.take(scratch_k, plane[b], axis=0)
            val_scr = mx.take(scratch_v, plane[b], axis=0)
            key = mx.concatenate([key_main, key_scr], axis=2)
            val = mx.concatenate([val_main, val_scr], axis=2)
            main_mask = mx.where(
                side[b].astype(mx.bool_),
                mx.arange(capacity) < diverge[b],
                mx.arange(capacity) <= pos[b],
            )
            scr_mask = _slot_visible(state, b, side, slot)
            mask = mx.concatenate([main_mask, scr_mask], axis=0)[None, None, None, :]
            out = mx.fast.scaled_dot_product_attention(
                q[b : b + 1], key, val, scale=model.head_dim**-0.5, mask=mask
            )
            outs.append(out)
        out = mx.concatenate(outs, axis=0)
        out = out.transpose(0, 2, 1, 3).reshape(B, 1, model.n_heads * model.head_dim)
        x = layer.o_proj(out)
        x = rms_norm(x, layer.n2, eps)
        h = residual + x
        residual = h
        x = rms_norm(h, layer.n3, eps)
        x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
        x = rms_norm(x, layer.n4, eps)
        h = residual + x
    h = rms_norm(h, model.final_norm, eps)
    keys = [stacked_k[p] for p in range(stacked_k.shape[0])]
    values = [stacked_v[p] for p in range(stacked_v.shape[0])]
    return h, keys, values, scratch_k, scratch_v


def _scatter_plane(stacked, plane, value, write):
    current = mx.take(stacked, plane, axis=0)[None]
    chosen = mx.where(write, value, current)
    return mx.slice_update(stacked, chosen, start_indices=plane.reshape(1), axes=(0,))


def _scratch_write(scratch, plane, slot, value, write):
    # scratch: [P, 1, kv, S, D]
    safe_slot = mx.maximum(slot, 0)
    plane_buf = mx.take(scratch, plane, axis=0)
    current = mx.expand_dims(mx.take(plane_buf, safe_slot, axis=2), 2)
    chosen = mx.where(write, value, current)
    plane_buf = mx.slice_update(plane_buf, chosen, start_indices=safe_slot.reshape(1), axes=(2,))
    return mx.slice_update(scratch, plane_buf, start_indices=plane.reshape(1), axes=(0,))


def _slot_visible(state, b, side, slot):
    visible = mx.zeros((S,), dtype=mx.bool_)
    # A side branch sees its own slot and side ancestors. Unrolled parent walk.
    current = mx.array(b, dtype=mx.int32)
    for _ in range(B):
        is_side = mx.take(side, current, axis=0).astype(mx.bool_)
        cur_slot = mx.take(slot, current, axis=0)
        mark = mx.arange(S) == cur_slot
        visible = mx.where(is_side, mx.logical_or(visible, mark), visible)
        parent = mx.take(state["parent"], current, axis=0)
        current = mx.where(parent >= 0, parent, current)
    return visible


def _draft(model, state, active, depth, draft_depth, loops, second_draft, finished):
    logits = model.lm_head(state["hidden"])
    proposal = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
    need1 = active * (depth == draft_depth) * (1 - state["has1"]) * (1 - finished)
    state = _spawn_children(model, state, need1, proposal, side_child=False)
    if second_draft and draft_depth + 1 < loops:
        need2 = (
            state["alive"]
            * (state["depth"] == draft_depth + 1)
            * state["has1"]
            * (1 - state["has2"])
            * (1 - finished)
            * (proposal != state["draft1"]).astype(mx.int32)
        )
        state = _spawn_children(model, state, need2, proposal, side_child=True)
    return state


def _spawn_children(model, state, need, proposal, side_child: bool):
    alive = state["alive"]
    for b in range(B):
        free = mx.argmin(mx.where(alive.astype(mx.bool_), mx.array(1, dtype=mx.int32), mx.array(0, dtype=mx.int32)))
        # argmin of 0/1 picks the first dead slot only if some slot is dead.
        has_free = mx.any(alive == 0)
        do_spawn = (need[b] == 1) & has_free
        child = free.astype(mx.int32)
        token = proposal[b]
        hidden = model.embed(token.reshape(1, 1)).astype(model.dtype)
        parent_side = state["side"][b] == 1
        child_side = mx.array(1 if side_child else 0, dtype=mx.int32)
        child_side = mx.where(parent_side, mx.array(1, dtype=mx.int32), child_side)
        slot = _free_scratch(state["scratch_used"])
        use_slot = do_spawn & (child_side == 1) & (slot >= 0)
        do_spawn = do_spawn & ((child_side == 0) | (slot >= 0))
        state["alive"] = _set_i(state["alive"], child, mx.array(1, dtype=mx.int32), do_spawn)
        state["depth"] = _set_i(state["depth"], child, mx.array(0, dtype=mx.int32), do_spawn)
        state["pos"] = _set_i(state["pos"], child, state["pos"][b] + 1, do_spawn)
        state["token"] = _set_i(state["token"], child, token, do_spawn)
        state["parent"] = _set_i(state["parent"], child, mx.array(b, dtype=mx.int32), do_spawn)
        state["side"] = _set_i(state["side"], child, child_side, do_spawn)
        state["slot"] = _set_i(state["slot"], child, mx.where(child_side == 1, slot, mx.array(-1, dtype=mx.int32)), do_spawn)
        diverge = mx.where(child_side == 1, mx.where(parent_side, state["diverge"][b], state["pos"][b] + 1), state["pos"][b] + 1)
        state["diverge"] = _set_i(state["diverge"], child, diverge, do_spawn)
        state["hidden"] = _set_hidden(state["hidden"], child, hidden, do_spawn)
        state["has1"] = _set_i(state["has1"], child, mx.array(0, dtype=mx.int32), do_spawn)
        state["has2"] = _set_i(state["has2"], child, mx.array(0, dtype=mx.int32), do_spawn)
        state["verified"] = _set_i(state["verified"], child, mx.array(0, dtype=mx.int32), do_spawn)
        state["child1"] = _set_i(state["child1"], child, mx.array(-1, dtype=mx.int32), do_spawn)
        state["child2"] = _set_i(state["child2"], child, mx.array(-1, dtype=mx.int32), do_spawn)
        if side_child:
            state["draft2"] = _set_i(state["draft2"], mx.array(b, dtype=mx.int32), token, do_spawn)
            state["child2"] = _set_i(state["child2"], mx.array(b, dtype=mx.int32), child, do_spawn)
            state["has2"] = _set_i(state["has2"], mx.array(b, dtype=mx.int32), mx.array(1, dtype=mx.int32), do_spawn)
        else:
            state["draft1"] = _set_i(state["draft1"], mx.array(b, dtype=mx.int32), token, do_spawn)
            state["child1"] = _set_i(state["child1"], mx.array(b, dtype=mx.int32), child, do_spawn)
            state["has1"] = _set_i(state["has1"], mx.array(b, dtype=mx.int32), mx.array(1, dtype=mx.int32), do_spawn)
        state["scratch_used"] = _set_i(state["scratch_used"], slot, mx.array(1, dtype=mx.int32), use_slot)
        alive = state["alive"]
    return state


def _free_scratch(used):
    free = mx.argmin(used)
    has = mx.any(used == 0)
    return mx.where(has, free.astype(mx.int32), mx.array(-1, dtype=mx.int32))


def _set_i(arr, index, value, do):
    updated = mx.slice_update(arr, value.reshape(1), start_indices=index.reshape(1), axes=(0,))
    return mx.where(do, updated, arr)


def _set_hidden(hidden, index, value, do):
    updated = mx.slice_update(hidden, value, start_indices=index.reshape(1), axes=(0,))
    return mx.where(do, updated, hidden)


def _verify(model, state, loops, max_tokens, eos_id, finished):
    frontier = state["frontier"]
    ready = (mx.take(state["depth"], frontier, axis=0) == loops) & (mx.take(state["verified"], frontier, axis=0) == 0) & (finished == 0)
    hidden = mx.take(state["hidden"], frontier, axis=0)[None]
    target = mx.argmax(model.lm_head(hidden)[0, -1, :]).astype(mx.int32)
    draft1 = mx.take(state["draft1"], frontier, axis=0)
    draft2 = mx.take(state["draft2"], frontier, axis=0)
    has1 = mx.take(state["has1"], frontier, axis=0) == 1
    has2 = mx.take(state["has2"], frontier, axis=0) == 1
    accept1 = ready & has1 & (draft1 == target)
    accept2 = ready & (~accept1) & has2 & (draft2 == target)
    reject = ready & (~accept1) & (~accept2)
    child1 = mx.take(state["child1"], frontier, axis=0)
    child2 = mx.take(state["child2"], frontier, axis=0)

    # Commit the frontier token KV. Side frontier copies scratch into main at its position.
    state = _commit_frontier(state, frontier, ready)
    state = _promote_subtree(state, child2, accept2)
    length = mx.where(ready, state["length"] + 1, state["length"])
    state["length"] = length

    emit_at = state["emitted"]
    can_emit = ready & (emit_at < max_tokens)
    state["ring"] = mx.where(can_emit, _ring_write(state["ring"], emit_at, target), state["ring"])
    state["emitted"] = mx.where(can_emit, emit_at + 1, emit_at)
    eos = mx.array(-1 if eos_id is None else eos_id, dtype=mx.int32)
    hit_eos = can_emit & (target == eos) & (eos >= 0)
    done = can_emit & ((state["emitted"] >= max_tokens) | hit_eos)
    state["finished"] = mx.where(done, mx.array(1, dtype=mx.int32), state["finished"])

    state["accept1"] = state["accept1"] + accept1.astype(mx.int32)
    state["accept2"] = state["accept2"] + accept2.astype(mx.int32)
    state["reject"] = state["reject"] + reject.astype(mx.int32)
    state["verified_n"] = state["verified_n"] + ready.astype(mx.int32)
    state["verified"] = _set_i(state["verified"], frontier, mx.array(1, dtype=mx.int32), ready)
    state["alive"] = _set_i(state["alive"], frontier, mx.array(0, dtype=mx.int32), ready)

    # Drop the rejected subtree, or the losing proposal subtree.
    drop_root = mx.where(accept1, child2, mx.where(accept2, child1, mx.array(-1, dtype=mx.int32)))
    drop_all = reject
    state = _drop(state, drop_root, ready & (~drop_all) & (drop_root >= 0))
    state = _drop(state, child1, drop_all & (child1 >= 0))
    state = _drop(state, child2, drop_all & (child2 >= 0))

    next_frontier = mx.where(accept1, child1, mx.where(accept2, child2, mx.array(-1, dtype=mx.int32)))
    restart = ready & (next_frontier < 0) & (state["finished"] == 0)
    state = _restart(model, state, target, restart)
    state["frontier"] = mx.where(ready & (next_frontier >= 0), next_frontier, mx.where(restart, state["frontier"], frontier))
    return state


def _commit_frontier(state, frontier, ready):
    side = mx.take(state["side"], frontier, axis=0) == 1
    pos = mx.take(state["pos"], frontier, axis=0)
    slot = mx.take(state["slot"], frontier, axis=0)
    keys = list(state["keys"])
    values = list(state["values"])
    if True:
        for p in range(len(keys)):
            safe = mx.maximum(slot, 0)
            src_k = mx.expand_dims(mx.take(mx.take(state["scratch_k"], mx.array(p), axis=0), safe, axis=2), 2)
            src_v = mx.expand_dims(mx.take(mx.take(state["scratch_v"], mx.array(p), axis=0), safe, axis=2), 2)
            written_k = mx.slice_update(keys[p], src_k, start_indices=pos.reshape(1), axes=(2,))
            written_v = mx.slice_update(values[p], src_v, start_indices=pos.reshape(1), axes=(2,))
            keys[p] = mx.where(ready & side, written_k, keys[p])
            values[p] = mx.where(ready & side, written_v, values[p])
    state["keys"] = keys
    state["values"] = values
    return state


def _promote_subtree(state, root, do):
    member = mx.zeros((B,), dtype=mx.bool_)
    member = mx.where(do & (root >= 0), mx.logical_or(member, mx.arange(B) == root), member)
    for _ in range(B):
        grown = member
        for b in range(B):
            parent = state["parent"][b]
            grown = mx.where(
                (parent >= 0) & mx.take(member, mx.maximum(parent, 0), axis=0),
                mx.logical_or(grown, mx.arange(B) == b),
                grown,
            )
        member = grown
    keys = list(state["keys"])
    values = list(state["values"])
    used = state["scratch_used"]
    side = state["side"]
    for b in range(B):
        take = member[b] & (state["side"][b] == 1) & (state["alive"][b] == 1)
        pos = state["pos"][b]
        slot = state["slot"][b]
        for p in range(len(keys)):
            safe = mx.maximum(slot, 0)
            src_k = mx.expand_dims(mx.take(mx.take(state["scratch_k"], mx.array(p), axis=0), safe, axis=2), 2)
            src_v = mx.expand_dims(mx.take(mx.take(state["scratch_v"], mx.array(p), axis=0), safe, axis=2), 2)
            keys[p] = mx.where(take, mx.slice_update(keys[p], src_k, start_indices=pos.reshape(1), axes=(2,)), keys[p])
            values[p] = mx.where(take, mx.slice_update(values[p], src_v, start_indices=pos.reshape(1), axes=(2,)), values[p])
        used = _set_i(used, mx.maximum(slot, 0), mx.array(0, dtype=mx.int32), take & (slot >= 0))
        side = _set_i(side, mx.array(b, dtype=mx.int32), mx.array(0, dtype=mx.int32), take)
    state["keys"] = keys
    state["values"] = values
    state["scratch_used"] = used
    state["side"] = side
    return state


def _drop(state, root, do):
    # Mark descendants dead. Parent links are static during the walk, unrolled.
    dead = mx.zeros((B,), dtype=mx.bool_)
    dead = mx.where(do, mx.logical_or(dead, mx.arange(B) == root), dead)
    for _ in range(B):
        parent_dead = mx.zeros((B,), dtype=mx.bool_)
        for b in range(B):
            parent = state["parent"][b]
            parent_dead = mx.where(
                (parent >= 0) & mx.take(dead, mx.maximum(parent, 0), axis=0),
                mx.logical_or(parent_dead, mx.arange(B) == b),
                parent_dead,
            )
        dead = mx.logical_or(dead, parent_dead)
    alive = mx.where(dead, mx.array(0, dtype=mx.int32), state["alive"])
    # free scratch slots of newly dead side branches
    used = state["scratch_used"]
    for b in range(B):
        release = dead[b] & (state["side"][b] == 1) & (state["slot"][b] >= 0)
        used = _set_i(used, state["slot"][b], mx.array(0, dtype=mx.int32), release)
    state["alive"] = alive
    state["scratch_used"] = used
    return state


def _restart(model, state, token, do):
    free = mx.argmin(mx.where(state["alive"].astype(mx.bool_), mx.array(1, dtype=mx.int32), mx.array(0, dtype=mx.int32))).astype(mx.int32)
    hidden = model.embed(token.reshape(1, 1)).astype(model.dtype)
    state["alive"] = _set_i(state["alive"], free, mx.array(1, dtype=mx.int32), do)
    state["depth"] = _set_i(state["depth"], free, mx.array(0, dtype=mx.int32), do)
    state["pos"] = _set_i(state["pos"], free, state["length"], do)
    state["token"] = _set_i(state["token"], free, token, do)
    state["parent"] = _set_i(state["parent"], free, mx.array(-1, dtype=mx.int32), do)
    state["side"] = _set_i(state["side"], free, mx.array(0, dtype=mx.int32), do)
    state["slot"] = _set_i(state["slot"], free, mx.array(-1, dtype=mx.int32), do)
    state["diverge"] = _set_i(state["diverge"], free, state["length"], do)
    state["hidden"] = _set_hidden(state["hidden"], free, hidden, do)
    state["has1"] = _set_i(state["has1"], free, mx.array(0, dtype=mx.int32), do)
    state["has2"] = _set_i(state["has2"], free, mx.array(0, dtype=mx.int32), do)
    state["verified"] = _set_i(state["verified"], free, mx.array(0, dtype=mx.int32), do)
    state["child1"] = _set_i(state["child1"], free, mx.array(-1, dtype=mx.int32), do)
    state["child2"] = _set_i(state["child2"], free, mx.array(-1, dtype=mx.int32), do)
    state["frontier"] = mx.where(do, free, state["frontier"])
    return state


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
