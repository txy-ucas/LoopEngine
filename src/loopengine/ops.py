"""Metal-backed primitives used by every looped block."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


@dataclass
class Linear:
    weight: mx.array
    bias: mx.array | None = None
    scales: mx.array | None = None
    quant_biases: mx.array | None = None
    group_size: int = 64
    bits: int = 4

    @property
    def quantized(self) -> bool:
        return self.scales is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            xd = x.astype(self.scales.dtype)
            # Wide single-token batches may use a different reduction order
            # from greedy matvec on Metal. Keep each speculative row on the
            # narrow path. Do not split multi-token prefill or dense weights.
            if xd.ndim == 3 and xd.shape[1] == 1 and xd.shape[0] > 2:
                y = mx.concatenate([self._qmm(xd[i : i + 2]) for i in range(0, xd.shape[0], 2)])
            else:
                y = self._qmm(xd)
            y = y.astype(x.dtype)
        else:
            y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y

    def _qmm(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, self.scales, self.quant_biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


@dataclass
class Embedding:
    weight: mx.array
    scales: mx.array | None = None
    quant_biases: mx.array | None = None
    group_size: int = 64
    bits: int = 4

    @property
    def quantized(self) -> bool:
        return self.scales is not None

    def __call__(self, ids: mx.array) -> mx.array:
        if self.quantized:
            return mx.dequantize(
                self.weight[ids],
                self.scales[ids],
                self.quant_biases[ids],
                group_size=self.group_size,
                bits=self.bits,
            )
        return self.weight[ids]

    def as_linear(self) -> Linear:
        return Linear(
            weight=self.weight,
            scales=self.scales,
            quant_biases=self.quant_biases,
            group_size=self.group_size,
            bits=self.bits,
        )


def rope(x: mx.array, head_dim: int, theta: float, offset, traditional: bool) -> mx.array:
    return mx.fast.rope(
        x,
        head_dim,
        traditional=traditional,
        base=theta,
        scale=1.0,
        offset=offset,
    )


def causal_keep_mask(q_len: int, kv_len: int) -> mx.array:
    """Boolean mask, True = visible. Queries sit on the right edge of the KV axis."""
    q_pos = mx.arange(kv_len - q_len, kv_len)[:, None]
    k_pos = mx.arange(kv_len)[None, :]
    return k_pos <= q_pos


def attention(
    x: mx.array,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    theta: float,
    offset: int,
    cache,
    plane: int,
    commit: bool,
    traditional_rope: bool,
    q_bias: mx.array | None = None,
    k_bias: mx.array | None = None,
) -> mx.array:
    batch, seq, _ = x.shape
    q = q_proj(x).reshape(batch, seq, n_heads, head_dim)
    k = k_proj(x).reshape(batch, seq, n_kv_heads, head_dim)
    v = v_proj(x).reshape(batch, seq, n_kv_heads, head_dim)
    if q_bias is not None:
        q = q + q_bias.astype(q.dtype)
        k = k + k_bias.astype(k.dtype)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    q = rope(q, head_dim, theta, offset, traditional_rope)
    k = rope(k, head_dim, theta, offset, traditional_rope)
    k, v = cache.attend(plane, k, v, offset, commit=commit)
    kv_len = k.shape[2]
    if seq == 1:
        mask = None
    elif offset == 0 and seq == kv_len:
        mask = "causal"
    else:
        mask = causal_keep_mask(seq, kv_len)
    out = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=head_dim**-0.5, mask=mask
    )
    out = out.transpose(0, 2, 1, 3).reshape(batch, seq, n_heads * head_dim)
    return o_proj(out)


def swiglu(x: mx.array, gate: Linear, up: Linear, down: Linear) -> mx.array:
    return down(silu(gate(x)) * up(x))
