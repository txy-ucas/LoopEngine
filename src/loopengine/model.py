"""Ouro-style full-stack loops and Huginn-style prelude/core/coda loops."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from weakref import proxy

import mlx.core as mx

from loopengine.cache import LoopKVCache, plan_planes, update_decode_plane
from loopengine.halt import gate_should_exit, latent_should_exit
from loopengine.ops import Embedding, Linear, attention, rms_norm, swiglu
from loopengine.weights import load_weight_map, take_embedding, take_linear, take_norm

# Bound the number of prompt shapes retained by long-lived servers.
MAX_COMPILED_STEPS = 32


@dataclass
class StepStats:
    loops_ran: int = 0
    halted: bool = False


@dataclass
class OuroLayer:
    q_proj: Linear
    k_proj: Linear
    v_proj: Linear
    o_proj: Linear
    gate_proj: Linear
    up_proj: Linear
    down_proj: Linear
    n1: mx.array
    n2: mx.array
    n3: mx.array
    n4: mx.array


@dataclass
class HuginnLayer:
    wqkv: Linear
    proj: Linear
    fc: Linear
    mlp_proj: Linear
    n1: mx.array
    n2: mx.array
    n3: mx.array
    n4: mx.array
    q_bias: mx.array | None = None
    k_bias: mx.array | None = None


@dataclass
class LoopModel:
    family: str
    config: dict
    embed: Embedding
    lm_head: Linear
    layers: list = field(default_factory=list)
    prelude: list = field(default_factory=list)
    core: list = field(default_factory=list)
    coda: list = field(default_factory=list)
    adapter: Linear | None = None
    final_norm: mx.array | None = None
    exit_gate: Linear | None = None
    dtype: mx.Dtype = mx.float32
    _compiled: OrderedDict[tuple, Callable] = field(
        default_factory=OrderedDict, init=False, repr=False, compare=False
    )

    def compiled_step(self, key: tuple, step: Callable) -> Callable:
        """Reuse a graph without capturing request buffers or keeping the model alive."""
        if key in self._compiled:
            self._compiled.move_to_end(key)
            return self._compiled[key]
        model = proxy(self)

        def run(*args):
            return step(model, *args)

        fn = mx.compile(run)
        self._compiled[key] = fn
        if len(self._compiled) > MAX_COMPILED_STEPS:
            self._compiled.popitem(last=False)
        return fn

    @property
    def hidden(self) -> int:
        return int(self.config["hidden_size"])

    @property
    def n_heads(self) -> int:
        return int(self.config["num_attention_heads"])

    @property
    def n_kv_heads(self) -> int:
        return int(self.config["num_key_value_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.config.get("head_dim") or self.hidden // self.n_heads)

    @property
    def default_loops(self) -> int:
        if self.family == "huginn":
            return int(self.config.get("mean_recurrence", 32))
        return int(self.config.get("total_ut_steps", 4))

    @property
    def n_layers(self) -> int:
        if self.family == "huginn":
            return int(self.config["n_layers_in_recurrent_block"])
        return int(self.config["num_hidden_layers"])

    def make_cache(self, max_seq: int, policy: str, loops: int, ring_slots: int, batch: int = 1) -> LoopKVCache:
        if self.family == "huginn":
            prelude = int(self.config["n_layers_in_prelude"])
            core = int(self.config["n_layers_in_recurrent_block"])
            coda = int(self.config["n_layers_in_coda"])
            planes = plan_planes("huginn", policy, core, loops, prelude, core, coda, ring_slots)
            return LoopKVCache(
                planes, batch, self.n_kv_heads, max_seq, self.head_dim, self.dtype,
                policy=policy, n_layers=core, n_loops=loops, family="huginn",
                prelude=prelude, core_layers=core, coda=coda, ring_slots=ring_slots,
            )
        layers = int(self.config["num_hidden_layers"])
        planes = plan_planes("ouro", policy, layers, loops, ring_slots=ring_slots)
        return LoopKVCache(
            planes, batch, self.n_kv_heads, max_seq, self.head_dim, self.dtype,
            policy=policy, n_layers=layers, n_loops=loops, family="ouro", ring_slots=ring_slots,
        )

    def logits_no_cache(self, ids: mx.array, loops: int) -> mx.array:
        """Full-sequence causal forward used by training and parity checks."""
        cache = self.make_cache(max_seq=int(ids.shape[1]), policy="full", loops=loops, ring_slots=loops)
        logits, _ = self.forward(ids, cache, loops=loops, halt="off")
        return logits

    def compile_ouro_decode(self, cache: LoopKVCache, loops: int, *, grow: bool = False):
        """Return a compiled single-token Ouro step.

        Cache buffers are explicit inputs and outputs. mx.compile rejects the
        in-place Python cache updates used by the eager path, and a closure over
        those buffers bakes the first offset into the graph.
        """
        if self.family != "ouro":
            raise ValueError("compiled decode is implemented for Ouro")
        quantized = cache.policy == "kv_int8"
        if grow:
            cache.reserve(cache.offset + 1)
        else:
            cache.allocate_fixed()
        capacity = cache.capacity
        # Only the logical-to-physical mapping is static. Capturing cache
        # itself here would retain the last request's entire KV allocation.
        planes = tuple(cache.plane_for(i) for i in range(loops * self.n_layers))

        def step(model, token, offset, keys, values, *scales):
            if quantized:
                keys = list(zip(keys, scales[0], strict=True))
                values = list(zip(values, scales[1], strict=True))
            logits, keys, values = model._decode_ouro_compiled(
                token, offset, keys, values, planes, loops, capacity
            )
            if quantized:
                kq, ks = zip(*keys, strict=True)
                vq, vs = zip(*values, strict=True)
                return logits, list(kq), list(vq), list(ks), list(vs)
            return logits, keys, values

        return self.compiled_step(("decode", loops, capacity, planes, quantized), step)

    def _decode_ouro_compiled(self, token, offset, keys, values, planes, loops, capacity):
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        h = self.embed(token).astype(self.dtype)
        n_layers = len(self.layers)
        keys = list(keys)
        values = list(values)
        mask = mx.arange(capacity) <= offset
        for step in range(loops):
            for layer_i, layer in enumerate(self.layers):
                logical = step * n_layers + layer_i
                plane = planes[logical]
                h, keys[plane], values[plane] = _ouro_block_compiled(
                    h, layer, keys[plane], values[plane], offset, mask,
                    theta, eps, self.n_heads, self.n_kv_heads, self.head_dim,
                )
            h = rms_norm(h, self.final_norm, eps)
        logits = self.lm_head(h)
        return logits, keys, values

    def compile_ouro_side_loop(self, batch: int, capacity: int, slots: int):
        """Compile one loop for side branches that read main KV plus scratch slots."""
        if self.family != "ouro":
            raise ValueError("side-branch loop is implemented for Ouro")
        def step(model, hidden, offsets, diverge, slot_ids, slot_mask, keys, values, scratch_k, scratch_v):
            return model._side_loop(
                hidden, offsets, diverge, slot_ids, slot_mask,
                keys, values, scratch_k, scratch_v, batch, capacity, slots,
            )

        return self.compiled_step(("side", batch, capacity, slots), step)

    def _side_loop(
        self, hidden, offsets, diverge, slot_ids, slot_mask,
        keys, values, scratch_k, scratch_v, batch, capacity, slots,
    ):
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        from loopengine.ops import rope

        h = hidden
        keys = list(keys)
        values = list(values)
        scratch_k = list(scratch_k)
        scratch_v = list(scratch_v)
        n_layers = len(self.layers)
        main_visible = mx.arange(capacity)[None, :] < diverge[:, None]
        mask = mx.concatenate([main_visible, slot_mask], axis=1)[:, None, None, :]
        for layer_i, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.n1, eps)
            q = layer.q_proj(x).reshape(batch, 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = layer.k_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = layer.v_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q = rope(q, self.head_dim, theta, offsets, False)
            k = rope(k, self.head_dim, theta, offsets, False)
            layer_keys = []
            layer_values = []
            for b in range(batch):
                slot = b * n_layers + layer_i
                start = slot_ids[b : b + 1]
                scratch_k[slot] = mx.slice_update(
                    scratch_k[slot], k[b : b + 1].astype(scratch_k[slot].dtype), start_indices=start, axes=(2,)
                )
                scratch_v[slot] = mx.slice_update(
                    scratch_v[slot], v[b : b + 1].astype(scratch_v[slot].dtype), start_indices=start, axes=(2,)
                )
                layer_keys.append(mx.concatenate([keys[slot], scratch_k[slot]], axis=2))
                layer_values.append(mx.concatenate([values[slot], scratch_v[slot]], axis=2))
            key = mx.concatenate(layer_keys, axis=0)
            value = mx.concatenate(layer_values, axis=0)
            out = mx.fast.scaled_dot_product_attention(
                q, key, value, scale=self.head_dim**-0.5, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, 1, self.n_heads * self.head_dim)
            x = layer.o_proj(out)
            x = rms_norm(x, layer.n2, eps)
            h = residual + x
            residual = h
            x = rms_norm(h, layer.n3, eps)
            x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
            x = rms_norm(x, layer.n4, eps)
            h = residual + x
        h = rms_norm(h, self.final_norm, eps)
        return h, scratch_k, scratch_v

    def compile_ouro_branch_loop(self, batch: int, capacity: int):
        """Compile one shared-weight loop for a fixed number of speculative branches."""
        if self.family != "ouro":
            raise ValueError("batched loop advance is implemented for Ouro")
        def step(model, hidden, offsets, keys, values):
            return model._branch_loop(hidden, offsets, keys, values, batch, capacity)

        return self.compiled_step(("branch", batch, capacity), step)

    def compile_ouro_draft_loop(self, batch: int, capacity: int, prefix_mode: str):
        """Compile the shallow draft loop.

        The draft still writes its own loop plane. Only the verified prefix is
        read from the mature plane, so later verification keeps its own KV.
        """
        if prefix_mode not in ("mature_v", "deep_kv"):
            raise ValueError(f"unknown draft prefix mode {prefix_mode!r}")
        def step(model, hidden, offsets, committed, keys, values, mature_keys, mature_values):
            return model._draft_loop(
                hidden, offsets, committed, keys, values, mature_keys, mature_values,
                batch, capacity, prefix_mode,
            )

        return self.compiled_step(("draft", batch, capacity, prefix_mode), step)

    def _draft_loop(
        self, hidden, offsets, committed, keys, values, mature_keys, mature_values,
        batch, capacity, prefix_mode,
    ):
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        from loopengine.ops import rope

        h = hidden
        keys = list(keys)
        values = list(values)
        n_layers = len(self.layers)
        visible = mx.arange(capacity)[None, :] <= offsets[:, None]
        mask = visible[:, None, None, :]
        verified = (mx.arange(capacity) < committed)[None, None, :, None]
        for layer_i, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.n1, eps)
            q = layer.q_proj(x).reshape(batch, 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = layer.k_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = layer.v_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q = rope(q, self.head_dim, theta, offsets, False)
            k = rope(k, self.head_dim, theta, offsets, False)
            layer_keys = []
            layer_values = []
            for b in range(batch):
                slot = b * n_layers + layer_i
                start = offsets[b : b + 1]
                keys[slot] = mx.slice_update(keys[slot], k[b : b + 1].astype(keys[slot].dtype), start_indices=start, axes=(2,))
                values[slot] = mx.slice_update(values[slot], v[b : b + 1].astype(values[slot].dtype), start_indices=start, axes=(2,))
                if prefix_mode == "deep_kv":
                    key_b = mx.where(verified, mature_keys[slot], keys[slot])
                else:
                    key_b = keys[slot]
                value_b = mx.where(verified, mature_values[slot], values[slot])
                layer_keys.append(key_b)
                layer_values.append(value_b)
            key = mx.concatenate(layer_keys, axis=0)
            value = mx.concatenate(layer_values, axis=0)
            out = mx.fast.scaled_dot_product_attention(
                q, key, value, scale=self.head_dim**-0.5, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, 1, self.n_heads * self.head_dim)
            x = layer.o_proj(out)
            x = rms_norm(x, layer.n2, eps)
            h = residual + x
            residual = h
            x = rms_norm(h, layer.n3, eps)
            x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
            x = rms_norm(x, layer.n4, eps)
            h = residual + x
        h = rms_norm(h, self.final_norm, eps)
        return h, keys, values

    def _branch_loop(self, hidden, offsets, keys, values, batch, capacity):
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        from loopengine.ops import rope

        h = hidden
        keys = list(keys)
        values = list(values)
        n_layers = len(self.layers)
        visible = mx.arange(capacity)[None, :] <= offsets[:, None]
        mask = visible[:, None, None, :]
        for layer_i, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.n1, eps)
            q = layer.q_proj(x).reshape(batch, 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = layer.k_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = layer.v_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q = rope(q, self.head_dim, theta, offsets, False)
            k = rope(k, self.head_dim, theta, offsets, False)
            # Each branch already has a contiguous KV plane. Join only the
            # single-token attention results, not the entire cache capacity.
            parts = []
            for b in range(batch):
                slot = b * n_layers + layer_i
                start = offsets[b : b + 1]
                keys[slot] = mx.slice_update(keys[slot], k[b : b + 1].astype(keys[slot].dtype), start_indices=start, axes=(2,))
                values[slot] = mx.slice_update(values[slot], v[b : b + 1].astype(values[slot].dtype), start_indices=start, axes=(2,))
                parts.append(mx.fast.scaled_dot_product_attention(
                    q[b : b + 1], keys[slot], values[slot],
                    scale=self.head_dim**-0.5, mask=mask[b : b + 1],
                ))
            out = mx.concatenate(parts, axis=0) if batch > 1 else parts[0]
            out = out.transpose(0, 2, 1, 3).reshape(batch, 1, self.n_heads * self.head_dim)
            x = layer.o_proj(out)
            x = rms_norm(x, layer.n2, eps)
            h = residual + x
            residual = h
            x = rms_norm(h, layer.n3, eps)
            x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
            x = rms_norm(x, layer.n4, eps)
            h = residual + x
        h = rms_norm(h, self.final_norm, eps)
        return h, keys, values

    def advance_ouro_loops(
        self,
        hidden: mx.array,
        positions: list[int],
        loop_ids: list[int],
        prefixes: list[list[tuple[mx.array, mx.array]]],
    ) -> tuple[mx.array, list[list[tuple[mx.array, mx.array]]]]:
        """Advance several Ouro branches by one loop, sharing each layer's weights.

        `prefixes[b][layer]` is the visible prefix KV for that branch at the
        loop being executed. Branches may sit at different loop depths and
        positions; attention is padded to the longest prefix in the batch.
        """
        if self.family != "ouro":
            raise ValueError("batched loop advance is implemented for Ouro")
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        batch = hidden.shape[0]
        offset = mx.array(positions, dtype=mx.int32)
        written: list[list[tuple[mx.array, mx.array]]] = [[] for _ in range(batch)]
        h = hidden
        for layer_i, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.n1, eps)
            q = layer.q_proj(x).reshape(batch, 1, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = layer.k_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = layer.v_proj(x).reshape(batch, 1, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            from loopengine.ops import rope

            q = rope(q, self.head_dim, theta, offset, False)
            k = rope(k, self.head_dim, theta, offset, False)
            keys = []
            values = []
            lengths = []
            for b in range(batch):
                pk, pv = prefixes[b][layer_i]
                keys.append(mx.concatenate([pk, k[b : b + 1]], axis=2) if pk.shape[2] else k[b : b + 1])
                values.append(mx.concatenate([pv, v[b : b + 1]], axis=2) if pv.shape[2] else v[b : b + 1])
                lengths.append(keys[-1].shape[2])
                written[b].append((k[b : b + 1], v[b : b + 1]))
            max_len = max(lengths)
            if max_len > 1 or batch > 1:
                keys = [_pad_kv(item, max_len) for item in keys]
                values = [_pad_kv(item, max_len) for item in values]
            key = mx.concatenate(keys, axis=0)
            value = mx.concatenate(values, axis=0)
            mask = mx.arange(max_len)[None, :] < mx.array(lengths)[:, None]
            out = mx.fast.scaled_dot_product_attention(
                q, key, value, scale=self.head_dim**-0.5, mask=mask[:, None, None, :]
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, 1, self.n_heads * self.head_dim)
            x = layer.o_proj(out)
            x = rms_norm(x, layer.n2, eps)
            h = residual + x
            residual = h
            x = rms_norm(h, layer.n3, eps)
            x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
            x = rms_norm(x, layer.n4, eps)
            h = residual + x
        h = rms_norm(h, self.final_norm, eps)
        return h, written

    def forward(
        self,
        ids: mx.array,
        cache: LoopKVCache,
        loops: int,
        halt: str = "off",
        halt_threshold: float = 1.0,
    ) -> tuple[mx.array, StepStats]:
        h, stats = self.forward_hidden(ids, cache, loops, halt, halt_threshold)
        return self.lm_head(h), stats

    def forward_hidden(
        self,
        ids: mx.array,
        cache: LoopKVCache,
        loops: int,
        halt: str = "off",
        halt_threshold: float = 1.0,
    ) -> tuple[mx.array, StepStats]:
        """Advance KV without projecting a vocabulary distribution at every position."""
        if self.family == "huginn":
            return self._forward_huginn(ids, cache, loops, halt, halt_threshold)
        return self._forward_ouro(ids, cache, loops, halt, halt_threshold)

    def _forward_ouro(self, ids, cache, loops, halt, halt_threshold):
        cfg = self.config
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 10000.0))
        h = self.embed(ids).astype(self.dtype)
        offset = cache.offset
        seq = ids.shape[1]
        stats = StepStats()
        gate_logits: list[mx.array] = []
        n_layers = len(self.layers)
        last_loop = loops - 1
        for step in range(loops):
            for layer_i, layer in enumerate(self.layers):
                logical = step * n_layers + layer_i
                h = _ouro_block(
                    h, layer, cache, logical, offset, theta, eps,
                    self.n_heads, self.n_kv_heads, self.head_dim, True,
                )
            h = rms_norm(h, self.final_norm, eps)
            stats.loops_ran = step + 1
            if halt == "gate" and self.exit_gate is not None and step < last_loop and halt_threshold < 1:
                gate_logits.append(self.exit_gate(h[:, -1:]))
                if gate_should_exit(gate_logits, halt_threshold):
                    stats.halted = True
                    self._fill_skipped(cache, step, last_loop, n_layers, offset, seq, family="ouro")
                    break
            elif halt == "fixed" and step + 1 >= int(halt_threshold):
                stats.halted = step < last_loop
                if stats.halted:
                    self._fill_skipped(cache, step, last_loop, n_layers, offset, seq, family="ouro")
                break
        cache.advance(seq)
        return h, stats

    def _forward_huginn(self, ids, cache, loops, halt, halt_threshold):
        cfg = self.config
        eps = float(cfg.get("norm_eps", 1e-6))
        theta = float(cfg.get("rope_base", 50000.0))
        scale = math.sqrt(self.hidden)
        embeds = self.embed(ids).astype(self.dtype) * scale
        offset = cache.offset
        seq = ids.shape[1]
        prelude_n = len(self.prelude)
        core_n = len(self.core)
        for i, layer in enumerate(self.prelude):
            embeds = _huginn_block(
                embeds, layer, cache, i, offset, theta, eps,
                self.n_heads, self.n_kv_heads, self.head_dim, True,
            )
        state = _init_state(embeds, float(cfg.get("init_std", math.sqrt(2 / (5 * self.hidden)))), scale)
        stats = StepStats()
        last_loop = loops - 1
        prev = state
        coda_base = prelude_n + loops * core_n
        for step in range(loops):
            state = rms_norm(state, self.core[-1].n4, eps)
            state = self.adapter(_concat_last(state, embeds))
            for j, layer in enumerate(self.core):
                logical = prelude_n + step * core_n + j
                state = _huginn_block(
                    state, layer, cache, logical, offset, theta, eps,
                    self.n_heads, self.n_kv_heads, self.head_dim, True,
                )
            stats.loops_ran = step + 1
            if step < last_loop and (
                (halt == "fixed" and step + 1 >= halt_threshold)
                or (halt == "latent" and latent_should_exit(state, prev, halt_threshold))
            ):
                stats.halted = True
                self._fill_skipped_huginn(cache, step, last_loop, prelude_n, core_n, offset, seq)
                break
            prev = state
        h = rms_norm(state, self.final_norm, eps)
        for i, layer in enumerate(self.coda):
            logical = coda_base + i
            # After decode_last compact, coda planes move. Cache remaps via stored loop count.
            h = _huginn_block(
                h, layer, cache, logical, offset, theta, eps,
                self.n_heads, self.n_kv_heads, self.head_dim, True,
            )
        h = rms_norm(h, self.final_norm, eps)
        cache.advance(seq)
        return h, stats

    def _fill_skipped(self, cache, exited, last_loop, n_layers, offset, seq, family):
        if cache.policy == "decode_last" and cache.phase == "decode":
            return
        for step in range(exited + 1, last_loop + 1):
            for layer_i in range(n_layers):
                cache.copy_plane(exited * n_layers + layer_i, step * n_layers + layer_i, offset, seq)

    def _fill_skipped_huginn(self, cache, exited, last_loop, prelude_n, core_n, offset, seq):
        if cache.policy == "decode_last" and cache.phase == "decode":
            return
        for step in range(exited + 1, last_loop + 1):
            for j in range(core_n):
                cache.copy_plane(
                    prelude_n + exited * core_n + j,
                    prelude_n + step * core_n + j,
                    offset,
                    seq,
                )


def _pad_kv(x: mx.array, length: int) -> mx.array:
    if x.shape[2] == length:
        return x
    pad = mx.zeros((x.shape[0], x.shape[1], length - x.shape[2], x.shape[3]), dtype=x.dtype)
    return mx.concatenate([x, pad], axis=2)


def _concat_last(a: mx.array, b: mx.array) -> mx.array:
    return mx.concatenate([a, b], axis=-1)


def _init_state(embeds: mx.array, std: float, scale: float) -> mx.array:
    noise = mx.random.truncated_normal(-3.0, 3.0, embeds.shape) * std
    return (noise * scale).astype(embeds.dtype)


def _ouro_block_compiled(h, layer, key, value, offset, mask, theta, eps, n_heads, n_kv, head_dim):
    from loopengine.ops import rope

    residual = h
    x = rms_norm(h, layer.n1, eps)
    batch, seq, _ = x.shape
    q = layer.q_proj(x).reshape(batch, seq, n_heads, head_dim)
    k = layer.k_proj(x).reshape(batch, seq, n_kv, head_dim)
    v = layer.v_proj(x).reshape(batch, seq, n_kv, head_dim)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    q = rope(q, head_dim, theta, offset, False)
    k = rope(k, head_dim, theta, offset, False)
    start = offset.reshape(1) if offset.ndim == 0 else offset
    # A shared plane can overwrite the same offset each loop: only the
    # prefix before this position and the current loop's KV are visible.
    key, attn_k = update_decode_plane(key, k, start)
    value, attn_v = update_decode_plane(value, v, start)
    out = mx.fast.scaled_dot_product_attention(
        q, attn_k, attn_v, scale=head_dim**-0.5, mask=mask
    )
    out = out.transpose(0, 2, 1, 3).reshape(batch, seq, n_heads * head_dim)
    x = layer.o_proj(out)
    x = rms_norm(x, layer.n2, eps)
    h = residual + x
    residual = h
    x = rms_norm(h, layer.n3, eps)
    x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
    x = rms_norm(x, layer.n4, eps)
    return residual + x, key, value


def _ouro_block(h, layer, cache, logical, offset, theta, eps, n_heads, n_kv, head_dim, commit):
    residual = h
    x = rms_norm(h, layer.n1, eps)
    x = attention(
        x, layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
        n_heads, n_kv, head_dim, theta, offset, cache, logical, commit, False,
    )
    x = rms_norm(x, layer.n2, eps)
    h = residual + x
    residual = h
    x = rms_norm(h, layer.n3, eps)
    x = swiglu(x, layer.gate_proj, layer.up_proj, layer.down_proj)
    x = rms_norm(x, layer.n4, eps)
    return residual + x


def _huginn_block(h, layer, cache, logical, offset, theta, eps, n_heads, n_kv, head_dim, commit):
    x = rms_norm(h, layer.n1, eps)
    x = _huginn_attention(x, layer, cache, logical, offset, theta, n_heads, n_kv, head_dim, commit)
    h = rms_norm(x + h, layer.n2, eps)
    mlp_in = rms_norm(h, layer.n3, eps)
    gate, up = mx.split(layer.fc(mlp_in), 2, axis=-1)
    mlp_out = layer.mlp_proj(gate * mx.sigmoid(gate) * up)
    return rms_norm(mlp_out + h, layer.n4, eps)


def _huginn_attention(x, layer, cache, logical, offset, theta, n_heads, n_kv, head_dim, commit):
    batch, seq, hidden = x.shape
    qkv = layer.wqkv(x)
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    q = qkv[..., :q_dim]
    k = qkv[..., q_dim : q_dim + kv_dim]
    v = qkv[..., q_dim + kv_dim :]
    # Reuse the shared attention path by projecting through identities already applied.
    # Build temporary linears is wasteful; run the fused projection here.
    q = q.reshape(batch, seq, n_heads, head_dim)
    k = k.reshape(batch, seq, n_kv, head_dim)
    v = v.reshape(batch, seq, n_kv, head_dim)
    if layer.q_bias is not None:
        q = q + layer.q_bias.astype(q.dtype)
        k = k + layer.k_bias.astype(k.dtype)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    from loopengine.ops import causal_keep_mask, rope

    q = rope(q, head_dim, theta, offset, True)
    k = rope(k, head_dim, theta, offset, True)
    k, v = cache.attend(logical, k, v, offset, commit=commit)
    kv_len = k.shape[2]
    if seq == 1:
        mask = None
    elif offset == 0 and seq == kv_len:
        mask = "causal"
    else:
        mask = causal_keep_mask(seq, kv_len)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(batch, seq, hidden)
    return layer.proj(out)


def load_model(model_dir: Path) -> LoopModel:
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    family = _family(config)
    weights = load_weight_map(model_dir)
    if family == "huginn":
        model = _load_huginn(config, weights)
    else:
        model = _load_ouro(config, weights)
    mx.eval(_collect_arrays(model))
    return model


def _family(config: dict) -> str:
    kind = str(config.get("model_type", ""))
    if kind in ("huginn_raven", "huginn") or "n_layers_in_recurrent_block" in config:
        return "huginn"
    return "ouro"


def _load_ouro(config: dict, weights: dict) -> LoopModel:
    n_layers = int(config["num_hidden_layers"])
    layers = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        layers.append(
            OuroLayer(
                q_proj=take_linear(weights, f"{p}.self_attn.q_proj", config),
                k_proj=take_linear(weights, f"{p}.self_attn.k_proj", config),
                v_proj=take_linear(weights, f"{p}.self_attn.v_proj", config),
                o_proj=take_linear(weights, f"{p}.self_attn.o_proj", config),
                gate_proj=take_linear(weights, f"{p}.mlp.gate_proj", config),
                up_proj=take_linear(weights, f"{p}.mlp.up_proj", config),
                down_proj=take_linear(weights, f"{p}.mlp.down_proj", config),
                n1=take_norm(weights, f"{p}.input_layernorm"),
                n2=take_norm(weights, f"{p}.input_layernorm_2"),
                n3=take_norm(weights, f"{p}.post_attention_layernorm"),
                n4=take_norm(weights, f"{p}.post_attention_layernorm_2"),
            )
        )
    embed = take_embedding(weights, "model.embed_tokens", config)
    if config.get("tie_word_embeddings"):
        head = embed.as_linear()
    else:
        head = take_linear(weights, "lm_head", config)
    gate = None
    if "model.early_exit_gate.weight" in weights:
        gate = take_linear(weights, "model.early_exit_gate", config, bias=True)
    dtype = _infer_dtype(embed)
    config = dict(config)
    config.setdefault("hidden_size", config.get("n_embd"))
    return LoopModel(
        family="ouro",
        config=config,
        embed=embed,
        lm_head=head,
        layers=layers,
        final_norm=take_norm(weights, "model.norm"),
        exit_gate=gate,
        dtype=dtype,
    )


def _load_huginn(config: dict, weights: dict) -> LoopModel:
    hidden = int(config["n_embd"])
    heads = int(config["n_heads"])
    config = dict(config)
    config["hidden_size"] = hidden
    config["num_attention_heads"] = heads
    config["num_key_value_heads"] = int(config.get("num_key_value_heads", heads))
    config["head_dim"] = hidden // heads
    config["init_std"] = math.sqrt(2 / (5 * hidden))

    def layer(prefix: str) -> HuginnLayer:
        q_bias = k_bias = None
        if f"{prefix}.attn.qk_bias" in weights:
            bias = weights[f"{prefix}.attn.qk_bias"]
            q_bias = bias[0]
            k_bias = bias[1]
        return HuginnLayer(
            wqkv=take_linear(weights, f"{prefix}.attn.Wqkv", config),
            proj=take_linear(weights, f"{prefix}.attn.proj", config),
            fc=take_linear(weights, f"{prefix}.mlp.fc", config),
            mlp_proj=take_linear(weights, f"{prefix}.mlp.proj", config),
            n1=take_norm(weights, f"{prefix}.norm_1"),
            n2=take_norm(weights, f"{prefix}.norm_2"),
            n3=take_norm(weights, f"{prefix}.norm_3"),
            n4=take_norm(weights, f"{prefix}.norm_4"),
            q_bias=q_bias,
            k_bias=k_bias,
        )

    prelude = [layer(f"transformer.prelude.{i}") for i in range(int(config["n_layers_in_prelude"]))]
    core = [layer(f"transformer.core_block.{i}") for i in range(int(config["n_layers_in_recurrent_block"]))]
    coda = [layer(f"transformer.coda.{i}") for i in range(int(config["n_layers_in_coda"]))]
    embed = take_embedding(weights, "transformer.wte", config)
    if config.get("tie_embeddings", True) and "lm_head.weight" not in weights:
        head = embed.as_linear()
    else:
        head = take_linear(weights, "lm_head", config)
    return LoopModel(
        family="huginn",
        config=config,
        embed=embed,
        lm_head=head,
        prelude=prelude,
        core=core,
        coda=coda,
        adapter=take_linear(weights, "transformer.adapter", config),
        final_norm=take_norm(weights, "transformer.ln_f"),
        dtype=_infer_dtype(embed),
    )


def _infer_dtype(embed: Embedding) -> mx.Dtype:
    if embed.scales is not None:
        return embed.scales.dtype
    if embed.weight.dtype in (mx.float16, mx.bfloat16, mx.float32):
        return embed.weight.dtype
    return mx.float32


def _collect_arrays(model: LoopModel) -> list:
    arrays = []

    def walk(obj):
        if isinstance(obj, mx.array):
            arrays.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item)
        elif hasattr(obj, "__dict__"):
            for value in vars(obj).values():
                walk(value)

    walk(model)
    return arrays
