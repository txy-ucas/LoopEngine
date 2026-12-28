"""Adaptive depth: spend loops on tokens that are still changing."""

from __future__ import annotations

import mlx.core as mx


def gate_should_exit(gate_logits: list[mx.array], threshold: float) -> bool:
    """Ouro cumulative exit probability on the last position of the batch."""
    if not gate_logits or threshold >= 1.0:
        return False
    # The unused mass belongs to the *final model loop*, not the last loop
    # observed so far. Assigning it here made every request exit at depth 1.
    logits = mx.stack([x.reshape(-1)[-1] for x in gate_logits]).astype(mx.float32)
    remaining = mx.prod(mx.sigmoid(-logits))
    return float((1.0 - remaining).item()) >= threshold


def latent_should_exit(current: mx.array, previous: mx.array, threshold: float) -> bool:
    delta = current.astype(mx.float32) - previous.astype(mx.float32)
    num = mx.sqrt(mx.sum(delta * delta))
    den = mx.sqrt(mx.sum(previous.astype(mx.float32) ** 2)) + 1e-6
    rel = float((num / den).item())
    return rel < threshold
