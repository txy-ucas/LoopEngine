"""Build and train the built-in byte-level looped model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from loopengine.ops import rms_norm, silu


TINY_CONFIG = {
    "model_type": "ouro",
    "tokenizer": "byte",
    "vocab_size": 256,
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "total_ut_steps": 4,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
}


def init_tiny_weights(seed: int = 0) -> dict[str, mx.array]:
    mx.random.seed(seed)
    cfg = TINY_CONFIG
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": mx.random.normal((cfg["vocab_size"], hidden)) * 0.02,
        "lm_head.weight": mx.random.normal((cfg["vocab_size"], hidden)) * 0.02,
        "model.norm.weight": mx.ones((hidden,)),
        "model.early_exit_gate.weight": mx.zeros((1, hidden)),
        "model.early_exit_gate.bias": mx.zeros((1,)),
    }
    scale = 0.02
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        weights[f"{p}.self_attn.q_proj.weight"] = mx.random.normal((hidden, hidden)) * scale
        weights[f"{p}.self_attn.k_proj.weight"] = mx.random.normal((hidden, hidden)) * scale
        weights[f"{p}.self_attn.v_proj.weight"] = mx.random.normal((hidden, hidden)) * scale
        weights[f"{p}.self_attn.o_proj.weight"] = mx.random.normal((hidden, hidden)) * scale
        weights[f"{p}.mlp.gate_proj.weight"] = mx.random.normal((inter, hidden)) * scale
        weights[f"{p}.mlp.up_proj.weight"] = mx.random.normal((inter, hidden)) * scale
        weights[f"{p}.mlp.down_proj.weight"] = mx.random.normal((hidden, inter)) * scale
        for name in (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
        ):
            weights[f"{p}.{name}.weight"] = mx.ones((hidden,))
    return weights


def save_model_dir(model_dir: Path, weights: dict[str, mx.array], config: dict | None = None) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config or TINY_CONFIG, indent=2))
    mx.eval(list(weights.values()))
    mx.save_safetensors(str(model_dir / "model.safetensors"), weights)


def _linear(x, w):
    return x @ w.T


def _rope(x, offset_unused: int = 0):
    # x: B, H, T, D
    head_dim = x.shape[-1]
    return mx.fast.rope(x, head_dim, traditional=False, base=TINY_CONFIG["rope_theta"], scale=1.0, offset=0)


def functional_logits(weights: dict[str, mx.array], ids: mx.array, loops: int) -> mx.array:
    cfg = TINY_CONFIG
    heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    h = weights["model.embed_tokens.weight"][ids]
    batch, seq, hidden = h.shape
    for _step in range(loops):
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            residual = h
            x = rms_norm(h, weights[f"{p}.input_layernorm.weight"], eps)
            q = _linear(x, weights[f"{p}.self_attn.q_proj.weight"]).reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
            k = _linear(x, weights[f"{p}.self_attn.k_proj.weight"]).reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
            v = _linear(x, weights[f"{p}.self_attn.v_proj.weight"]).reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)
            q = _rope(q)
            k = _rope(k)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask="causal")
            attn = attn.transpose(0, 2, 1, 3).reshape(batch, seq, hidden)
            attn = _linear(attn, weights[f"{p}.self_attn.o_proj.weight"])
            attn = rms_norm(attn, weights[f"{p}.input_layernorm_2.weight"], eps)
            h = residual + attn
            residual = h
            x = rms_norm(h, weights[f"{p}.post_attention_layernorm.weight"], eps)
            gate = silu(_linear(x, weights[f"{p}.mlp.gate_proj.weight"]))
            up = _linear(x, weights[f"{p}.mlp.up_proj.weight"])
            mlp = _linear(gate * up, weights[f"{p}.mlp.down_proj.weight"])
            mlp = rms_norm(mlp, weights[f"{p}.post_attention_layernorm_2.weight"], eps)
            h = residual + mlp
        h = rms_norm(h, weights["model.norm.weight"], eps)
    return _linear(h, weights["lm_head.weight"])


def train_tiny(
    corpus_path: Path,
    out_dir: Path,
    steps: int = 6000,
    batch_size: int = 8,
    seq_len: int = 128,
    loops: int = 4,
    lr: float = 3e-4,
    seed: int = 0,
) -> dict:
    text = Path(corpus_path).read_bytes()
    data = np.frombuffer(text, dtype=np.uint8).astype(np.int32)
    if data.size < seq_len + 2:
        raise ValueError("corpus is too small")
    weights = init_tiny_weights(seed)
    optimizer = optim.AdamW(learning_rate=lr)

    def loss_fn(params, batch):
        logits = functional_logits(params, batch[:, :-1], loops)
        return nn.losses.cross_entropy(logits, batch[:, 1:], reduction="mean")

    loss_and_grad = mx.value_and_grad(loss_fn)
    rng = np.random.default_rng(seed)
    last = None
    for step in range(1, steps + 1):
        starts = rng.integers(0, data.size - seq_len - 1, size=batch_size)
        batch = np.stack([data[s : s + seq_len + 1] for s in starts])
        batch_mx = mx.array(batch)
        loss, grads = loss_and_grad(weights, batch_mx)
        weights = optimizer.apply_gradients(grads, weights)
        mx.eval(weights, optimizer.state, loss)
        last = float(loss.item())
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"step {step:4d}  loss {last:.4f}", flush=True)
    save_model_dir(out_dir, weights)
    return {"steps": steps, "loss": last, "parameters": _count(weights)}


def _count(weights: dict[str, mx.array]) -> int:
    return int(sum(int(v.size) for v in weights.values()))
