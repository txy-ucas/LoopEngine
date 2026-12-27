"""Load dense or MLX-quantized safetensors into loop-engine modules."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from loopengine.ops import Embedding, Linear


def load_weight_map(model_dir: Path) -> dict[str, mx.array]:
    model_dir = Path(model_dir)
    single = model_dir / "model.safetensors"
    if single.exists():
        return dict(mx.load(str(single)))
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no safetensors in {model_dir}")
        weights: dict[str, mx.array] = {}
        for shard in shards:
            weights.update(dict(mx.load(str(shard))))
        return weights
    index = json.loads(index_path.read_text())
    weights = {}
    for shard in sorted(set(index["weight_map"].values())):
        weights.update(dict(mx.load(str(model_dir / shard))))
    return weights


def _quant_params(config: dict) -> tuple[int, int]:
    quant = config.get("quantization") or config.get("quantization_config") or {}
    return int(quant.get("group_size", 64)), int(quant.get("bits", 0))


def take_linear(weights: dict[str, mx.array], prefix: str, config: dict, bias: bool = False) -> Linear:
    group_size, bits = _quant_params(config)
    weight = weights[f"{prefix}.weight"]
    scales = weights.get(f"{prefix}.scales")
    linear_bias = weights.get(f"{prefix}.bias") if bias or f"{prefix}.bias" in weights else None
    if scales is None:
        return Linear(weight=weight, bias=linear_bias)
    return Linear(
        weight=weight,
        bias=linear_bias,
        scales=scales,
        quant_biases=weights.get(f"{prefix}.biases"),
        group_size=group_size,
        bits=bits or 4,
    )


def take_embedding(weights: dict[str, mx.array], prefix: str, config: dict) -> Embedding:
    group_size, bits = _quant_params(config)
    weight = weights[f"{prefix}.weight"]
    scales = weights.get(f"{prefix}.scales")
    if scales is None:
        return Embedding(weight=weight)
    return Embedding(
        weight=weight,
        scales=scales,
        quant_biases=weights.get(f"{prefix}.biases"),
        group_size=group_size,
        bits=bits or 4,
    )


def take_norm(weights: dict[str, mx.array], prefix: str) -> mx.array:
    return weights[f"{prefix}.weight"]
