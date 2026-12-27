"""Adaptive depth: spend loops on tokens that are still changing."""

from __future__ import annotations

import mlx.core as mx


def gate_should_exit(gate_logits: list[mx.array], threshold: float) -> bool:
    """Ouro cumulative exit probability on the last position of the batch."""
    remaining = 1.0
    cdf = 0.0
    last = len(gate_logits) - 1
    for i, logit in enumerate(gate_logits):
        lam = float(mx.sigmoid(logit.reshape(-1)[-1]).item())
        if i < last:
            cdf += lam * remaining
            remaining *= 1.0 - lam
        else:
            cdf += remaining
        if cdf >= threshold:
            return True
    return False


def latent_should_exit(current: mx.array, previous: mx.array, threshold: float) -> bool:
    delta = current.astype(mx.float32) - previous.astype(mx.float32)
    num = mx.sqrt(mx.sum(delta * delta))
    den = mx.sqrt(mx.sum(previous.astype(mx.float32) ** 2)) + 1e-6
    rel = float((num / den).item())
    return rel < threshold
