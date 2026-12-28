"""Loop-indexed KV cache with policies aimed at Apple unified memory.

A looped transformer stores a separate K/V plane for every recurrent visit.
Decode on Apple silicon is bandwidth-bound, so the cache policy decides how
many of those planes stay resident while tokens are generated.

Each plane grows in steps of 256 tokens, matching mlx-lm's KVCache. A single
5D buffer made every decode write scale with the allocated sequence capacity,
so a longer prompt slowed every later token even when the live prefix was short.
"""

from __future__ import annotations

import mlx.core as mx

STEP = 256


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
        self.capacity = 0
        self.phase = "prefill"
        self.compacted = False
        self.trained_loops = n_loops
        self.dtype = dtype
        self.batch = batch
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_planes = n_planes
        self.keys: list[mx.array | None] = [None] * n_planes
        self.values: list[mx.array | None] = [None] * n_planes
        self.keys_q: list[mx.array | None] | None = None
        self.values_q: list[mx.array | None] | None = None
        self.k_scale: list[mx.array | None] | None = None
        self.v_scale: list[mx.array | None] | None = None
        if policy == "kv_int8":
            self.keys_q = [None] * n_planes
            self.values_q = [None] * n_planes
            self.k_scale = [None] * n_planes
            self.v_scale = [None] * n_planes

    def memory_bytes(self) -> int:
        """Logical live KV size, excluding the unused part of each buffer."""
        return self.offset * self.bytes_per_token

    @property
    def bytes_per_token(self) -> int:
        vectors = 2 * self.n_planes * self.batch * self.n_kv_heads
        if self.policy == "kv_int8":
            # One signed byte per element plus a float32 scale per vector.
            return vectors * (self.head_dim + 4)
        return vectors * self.head_dim * int(self.dtype.size)

    def allocated_bytes(self) -> int:
        total = 0
        for plane in range(self.n_planes):
            if self.keys[plane] is not None:
                total += _nbytes(self.keys[plane]) + _nbytes(self.values[plane])
            if self.keys_q is not None and self.keys_q[plane] is not None:
                total += _nbytes(self.keys_q[plane]) + _nbytes(self.values_q[plane])
                total += _nbytes(self.k_scale[plane]) + _nbytes(self.v_scale[plane])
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

    def allocate_fixed(self) -> None:
        """Materialize every plane at max_seq so a compiled decode step sees fixed shapes."""
        self._ensure(self.max_seq)
        self._eval_storage()

    def reserve(self, end: int) -> None:
        """Grow on demand, preserving in-flight speculative positions as well as committed KV."""
        if end > self.capacity:
            self._ensure(end, preserve=self.capacity)
            self._eval_storage()

    def decode_step(self, compiled, token: mx.array, offset: mx.array) -> mx.array:
        """Pass only this policy's storage through the compiled graph."""
        if self.keys_q is None:
            logits, self.keys, self.values = compiled(token, offset, self.keys, self.values)
        else:
            logits, self.keys_q, self.values_q, self.k_scale, self.v_scale = compiled(
                token, offset, self.keys_q, self.values_q, self.k_scale, self.v_scale
            )
        self.advance(1)
        return logits

    def _compact_to_last(self) -> None:
        """Drop non-final loop planes after prefill. Decode reads the last loop."""
        if self.family == "ouro":
            last = (self.trained_loops - 1) * self.n_layers
            keep = self.n_layers
            self._keep_planes(list(range(last, last + keep)))
        else:
            last = self.prelude + (self.trained_loops - 1) * self.core_layers
            keep = list(range(self.prelude))
            keep += list(range(last, last + self.core_layers))
            coda_src = self.prelude + self.trained_loops * self.core_layers
            keep += list(range(coda_src, coda_src + self.coda))
            self._keep_planes(keep)
        self.compacted = True
        self._eval_storage()

    def _keep_planes(self, indices: list[int]) -> None:
        self.keys = [self.keys[i] for i in indices]
        self.values = [self.values[i] for i in indices]
        if self.keys_q is not None:
            self.keys_q = [self.keys_q[i] for i in indices]
            self.values_q = [self.values_q[i] for i in indices]
            self.k_scale = [self.k_scale[i] for i in indices]
            self.v_scale = [self.v_scale[i] for i in indices]
        self.n_planes = len(indices)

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
        # Early exit copies a freshly written span. Keep quantized values and
        # their scales intact instead of dequantizing the entire prefix.
        buffers = (self.keys, self.values) if self.keys_q is None else (
            self.keys_q, self.values_q, self.k_scale, self.v_scale
        )
        for planes in buffers:
            planes[dst][..., offset:end, :] = planes[src][..., offset:end, :]

    def advance(self, seq: int) -> None:
        self.offset += seq

    def export_span(self, start: int, end: int) -> tuple[list[mx.array], list[mx.array]]:
        """Copy KV for token span [start, end) from every resident plane."""
        if self.compacted:
            raise RuntimeError("export prefix KV before decode_last compaction")
        if not 0 <= start <= end <= self.offset:
            raise ValueError("prefix span must be inside the live cache")
        keys, values = [], []
        for plane in range(self.n_planes):
            k, v = self._read(plane, end, start)
            keys.append(mx.contiguous(k))
            values.append(mx.contiguous(v))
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
        self._eval_storage()

    def _ensure(self, end: int, *, preserve: int | None = None) -> None:
        if end <= self.capacity:
            return
        new_cap = ((end + STEP - 1) // STEP) * STEP
        new_cap = min(new_cap, self.max_seq)
        if new_cap < end:
            raise ValueError(f"sequence length {end} exceeds cache capacity {self.max_seq}")
        shape = (self.batch, self.n_kv_heads, new_cap, self.head_dim)
        scale_shape = (*shape[:-1], 1)
        live = self.offset if preserve is None else preserve
        for plane in range(self.n_planes):
            if self.keys_q is None:
                self.keys[plane] = _grow(self.keys[plane], shape, self.dtype, live)
                self.values[plane] = _grow(self.values[plane], shape, self.dtype, live)
            else:
                self.keys_q[plane] = _grow(self.keys_q[plane], shape, mx.int8, live)
                self.values_q[plane] = _grow(self.values_q[plane], shape, mx.int8, live)
                self.k_scale[plane] = _grow(self.k_scale[plane], scale_shape, mx.float32, live)
                self.v_scale[plane] = _grow(self.v_scale[plane], scale_shape, mx.float32, live)
        self.capacity = new_cap

    def _write(self, plane: int, k: mx.array, v: mx.array, offset: int) -> None:
        end = offset + k.shape[2]
        self._ensure(end)
        if self.policy == "kv_int8":
            kq, ks = _quantize_kv(k)
            vq, vs = _quantize_kv(v)
            self.keys_q[plane][..., offset:end, :] = kq
            self.values_q[plane][..., offset:end, :] = vq
            self.k_scale[plane][..., offset:end, :] = ks
            self.v_scale[plane][..., offset:end, :] = vs
            return
        self.keys[plane][..., offset:end, :] = k.astype(self.dtype)
        self.values[plane][..., offset:end, :] = v.astype(self.dtype)

    def _read(self, plane: int, end: int, start: int = 0) -> tuple[mx.array, mx.array]:
        if end <= start or self.capacity == 0:
            empty = mx.zeros((self.batch, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return empty, empty
        if self.policy == "kv_int8":
            k = self.keys_q[plane][:, :, start:end, :].astype(mx.float32) * self.k_scale[plane][:, :, start:end, :]
            v = self.values_q[plane][:, :, start:end, :].astype(mx.float32) * self.v_scale[plane][:, :, start:end, :]
            return k.astype(self.dtype), v.astype(self.dtype)
        return self.keys[plane][:, :, start:end, :], self.values[plane][:, :, start:end, :]

    def _eval_storage(self) -> None:
        arrays = []
        for plane in range(self.n_planes):
            if self.keys[plane] is not None:
                arrays.extend([self.keys[plane], self.values[plane]])
            if self.keys_q is not None and self.keys_q[plane] is not None:
                arrays.extend(
                    [self.keys_q[plane], self.values_q[plane], self.k_scale[plane], self.v_scale[plane]]
                )
        if arrays:
            mx.eval(arrays)


def _grow(buf: mx.array | None, shape: tuple[int, ...], dtype: mx.Dtype, live: int) -> mx.array:
    fresh = mx.zeros(shape, dtype=dtype)
    if buf is None or live <= 0:
        return fresh
    fresh[..., :live, :] = buf[..., :live, :]
    return fresh


def _quantize_kv(x: mx.array) -> tuple[mx.array, mx.array]:
    xf = x.astype(mx.float32)
    scale = mx.max(mx.abs(xf), axis=-1, keepdims=True) / 127.0
    scale = mx.maximum(scale, 1e-8)
    q = mx.clip(mx.round(xf / scale), -127, 127).astype(mx.int8)
    return q, scale


def update_decode_plane(plane, data: mx.array, start: mx.array):
    """Functional update for a dense plane or an (int8 data, float32 scale) pair.

    Return the persistent state and the temporary attention input separately.
    """
    if isinstance(plane, tuple):
        q, scales = plane
        q_data, scale = _quantize_kv(data)
        q = mx.slice_update(q, q_data, start_indices=start, axes=(2,))
        scales = mx.slice_update(scales, scale, start_indices=start, axes=(2,))
        return (q, scales), (q.astype(mx.float32) * scales).astype(data.dtype)
    plane = mx.slice_update(plane, data.astype(plane.dtype), start_indices=start, axes=(2,))
    return plane, plane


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
