"""Loop-indexed KV cache with policies aimed at Apple unified memory.

A looped transformer stores a separate K/V plane for every recurrent visit.
Decode on Apple silicon is bandwidth-bound, so the cache policy decides how
many of those planes stay resident while tokens are generated.
"""

from __future__ import annotations

import mlx.core as mx


def _nbytes(arr: mx.array) -> int:
    return int(arr.size) * int(arr.dtype.size)


class LoopKVCache:
    def __init__(
        self,
        n_planes: int,
        batch: int,
        n_kv_heads: int,
        max_seq: int,
        head_dim: int,
        dtype: mx.Dtype,
        policy: str = "full",
        n_layers: int = 1,
        n_loops: int = 1,
        family: str = "ouro",
        prelude: int = 0,
        core_layers: int = 0,
        coda: int = 0,
        ring_slots: int = 4,
    ) -> None:
        self.policy = policy
        self.n_layers = n_layers
        self.n_loops = n_loops
        self.family = family
        self.prelude = prelude
        self.core_layers = core_layers
        self.coda = coda
        self.ring_slots = ring_slots
        self.max_seq = max_seq
        self.offset = 0
        self.phase = "prefill"
        self.compacted = False
        self.trained_loops = n_loops
        self.dtype = dtype
        self.batch = batch
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_planes = n_planes
        self.keys = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=dtype)
        self.values = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=dtype)
        self.k_scale = None
        self.v_scale = None
        if policy == "kv_int8":
            self.keys_q = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=mx.int8)
            self.values_q = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=mx.int8)
            self.k_scale = mx.ones((n_planes, batch, n_kv_heads, max_seq, 1), dtype=mx.float32)
            self.v_scale = mx.ones((n_planes, batch, n_kv_heads, max_seq, 1), dtype=mx.float32)
        else:
            self.keys_q = None
            self.values_q = None

    def memory_bytes(self) -> int:
        if self.policy == "kv_int8":
            used = self.offset
            planes = self.n_planes
            elems = planes * self.batch * self.n_kv_heads * used * self.head_dim
            scales = planes * self.batch * self.n_kv_heads * used
            return elems * 2 + scales * 4 * 2
        elems = self.n_planes * self.batch * self.n_kv_heads * self.offset * self.head_dim
        return elems * 2 * int(self.dtype.size)

    def allocated_bytes(self) -> int:
        total = _nbytes(self.keys) + _nbytes(self.values)
        if self.keys_q is not None:
            total += _nbytes(self.keys_q) + _nbytes(self.values_q)
            total += _nbytes(self.k_scale) + _nbytes(self.v_scale)
        return total

    def plane_for(self, logical: int, loop: int | None = None) -> int:
        if self.family == "ouro":
            layer = logical % self.n_layers
            if self.compacted or (self.policy == "decode_last" and self.phase == "decode"):
                return layer if self.compacted else (self.trained_loops - 1) * self.n_layers + layer
            step = logical // self.n_layers if loop is None else loop
            if self.policy == "ring":
                step = step % self.ring_slots
            return step * self.n_layers + layer
        # Huginn logical planes: prelude, then one plane group per core step, then coda.
        if logical < self.prelude:
            return logical
        coda_start = self.prelude + self.trained_loops * self.core_layers
        if logical >= coda_start:
            coda_i = logical - coda_start
            if self.compacted:
                core_slots = 1
            elif self.policy == "decode_last" and self.phase == "decode":
                core_slots = self.trained_loops
            else:
                core_slots = self._core_slots()
            return self.prelude + core_slots * self.core_layers + coda_i
        core_index = logical - self.prelude
        layer = core_index % self.core_layers
        if self.compacted:
            return self.prelude + layer
        step = core_index // self.core_layers
        if self.policy == "ring":
            step = step % max(1, min(self.ring_slots, self.trained_loops))
        elif self.policy == "decode_last" and self.phase == "decode":
            step = self.trained_loops - 1
        return self.prelude + step * self.core_layers + layer

    def _core_slots(self) -> int:
        if self.policy == "ring":
            return max(1, min(self.ring_slots, self.trained_loops))
        return self.trained_loops

    def begin_decode(self) -> None:
        if self.policy == "decode_last" and self.phase != "decode":
            self._compact_to_last()
        self.phase = "decode"

    def _compact_to_last(self) -> None:
        """Drop non-final loop planes after prefill. Decode reads the last loop."""
        if self.family == "ouro":
            last = (self.trained_loops - 1) * self.n_layers
            keep = self.n_layers
            src = slice(last, last + keep)
            self.keys = mx.contiguous(self.keys[src])
            self.values = mx.contiguous(self.values[src])
            self.n_planes = keep
        else:
            last = self.prelude + (self.trained_loops - 1) * self.core_layers
            keep_core = self.core_layers
            new_planes = self.prelude + keep_core + self.coda
            new_k = mx.zeros((new_planes, self.batch, self.n_kv_heads, self.max_seq, self.head_dim), dtype=self.dtype)
            new_v = mx.zeros_like(new_k)
            new_k[: self.prelude] = self.keys[: self.prelude]
            new_v[: self.prelude] = self.values[: self.prelude]
            new_k[self.prelude : self.prelude + keep_core] = self.keys[last : last + keep_core]
            new_v[self.prelude : self.prelude + keep_core] = self.values[last : last + keep_core]
            coda_src = self.prelude + self.trained_loops * self.core_layers
            new_k[self.prelude + keep_core :] = self.keys[coda_src : coda_src + self.coda]
            new_v[self.prelude + keep_core :] = self.values[coda_src : coda_src + self.coda]
            self.keys, self.values = new_k, new_v
            self.n_planes = new_planes
        self.compacted = True
        mx.eval(self.keys, self.values)

    def attend(
        self,
        logical: int,
        k: mx.array,
        v: mx.array,
        offset: int,
        commit: bool,
    ) -> tuple[mx.array, mx.array]:
        plane = self.plane_for(logical)
        seq = k.shape[2]
        end = offset + seq
        if end > self.max_seq:
            raise ValueError(f"sequence length {end} exceeds cache capacity {self.max_seq}")
        if commit:
            self._write(plane, k, v, offset)
            return self._read(plane, end)
        prefix_k, prefix_v = self._read(plane, offset) if offset else (None, None)
        if prefix_k is None:
            return k, v
        return mx.concatenate([prefix_k, k], axis=2), mx.concatenate([prefix_v, v], axis=2)

    def copy_plane(self, src_logical: int, dst_logical: int, offset: int, seq: int) -> None:
        src = self.plane_for(src_logical)
        dst = self.plane_for(dst_logical)
        if src == dst:
            return
        end = offset + seq
        k, v = self._read(src, end)
        self._write(dst, k[:, :, offset:end, :], v[:, :, offset:end, :], offset)

    def advance(self, seq: int) -> None:
        self.offset += seq

    def export_span(self, start: int, end: int) -> tuple[list[mx.array], list[mx.array]]:
        """Copy KV for token span [start, end) from every resident plane."""
        if self.compacted:
            raise RuntimeError("export prefix KV before decode_last compaction")
        keys, values = [], []
        for plane in range(self.n_planes):
            k, v = self._read(plane, end)
            keys.append(mx.contiguous(k[:, :, start:end, :]))
            values.append(mx.contiguous(v[:, :, start:end, :]))
        mx.eval(keys, values)
        return keys, values

    def import_prefix(self, keys: list[mx.array], values: list[mx.array]) -> None:
        """Install a reused prefix at position 0 and set the cache offset."""
        if self.offset != 0:
            raise RuntimeError("prefix import requires an empty cache")
        if len(keys) != self.n_planes or len(values) != self.n_planes:
            raise ValueError("prefix plane count does not match this cache")
        length = keys[0].shape[2]
        for plane, (k, v) in enumerate(zip(keys, values)):
            self._write(plane, k, v, 0)
        self.offset = length
        mx.eval(self.keys, self.values)

    def _write(self, plane: int, k: mx.array, v: mx.array, offset: int) -> None:
        end = offset + k.shape[2]
        if self.policy == "kv_int8":
            kq, ks = _quantize_kv(k)
            vq, vs = _quantize_kv(v)
            self.keys_q[plane, :, :, offset:end, :] = kq
            self.values_q[plane, :, :, offset:end, :] = vq
            self.k_scale[plane, :, :, offset:end, :] = ks
            self.v_scale[plane, :, :, offset:end, :] = vs
            self.keys[plane, :, :, offset:end, :] = k
            self.values[plane, :, :, offset:end, :] = v
        else:
            self.keys[plane, :, :, offset:end, :] = k.astype(self.dtype)
            self.values[plane, :, :, offset:end, :] = v.astype(self.dtype)

    def _read(self, plane: int, end: int) -> tuple[mx.array, mx.array]:
        if end <= 0:
            empty = self.keys[plane, :, :, :0, :]
            return empty, empty
        if self.policy == "kv_int8":
            k = self.keys_q[plane, :, :, :end, :].astype(mx.float32) * self.k_scale[plane, :, :, :end, :]
            v = self.values_q[plane, :, :, :end, :].astype(mx.float32) * self.v_scale[plane, :, :, :end, :]
            return k.astype(self.dtype), v.astype(self.dtype)
        return self.keys[plane, :, :, :end, :], self.values[plane, :, :, :end, :]


def _quantize_kv(x: mx.array) -> tuple[mx.array, mx.array]:
    xf = x.astype(mx.float32)
    scale = mx.max(mx.abs(xf), axis=-1, keepdims=True) / 127.0
    scale = mx.maximum(scale, 1e-8)
    q = mx.clip(mx.round(xf / scale), -127, 127).astype(mx.int8)
    return q, scale


def plan_planes(
    family: str,
    policy: str,
    n_layers: int,
    n_loops: int,
    prelude: int = 0,
    core_layers: int = 0,
    coda: int = 0,
    ring_slots: int = 4,
) -> int:
    if family == "ouro":
        slots = n_loops
        if policy == "ring":
            slots = min(ring_slots, n_loops)
        return n_layers * slots
    core_slots = n_loops
    if policy == "ring":
        core_slots = min(ring_slots, n_loops)
    return prelude + core_slots * core_layers + coda
