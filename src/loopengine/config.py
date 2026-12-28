"""Runtime configuration for loop-native inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

CACHE_POLICIES = ("full", "decode_last", "ring", "kv_int8")
HALT_MODES = ("off", "gate", "latent", "fixed")


@dataclass
class GenerateConfig:
    max_tokens: int = 64
    loops: int | None = None
    cache_policy: str = "full"
    ring_slots: int = 4
    halt: str = "off"
    halt_threshold: float = 1.0
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    prefill_chunk: int = 256
    stop_on_eos: bool = True
    reuse_prefix: bool = False
    speculate: bool = False
    draft_depth: int = 1
    second_draft: bool = False
    spec_k: int = 4
    device_spec: bool = False
    draft_prefix: str = "aligned"
    spec_prob: float = 0.0
    spec_margin: float = 0.0
    spec_dynamic: bool = False

    def validate(self) -> None:
        if self.cache_policy not in CACHE_POLICIES:
            raise ValueError(f"unknown cache policy {self.cache_policy!r}")
        if self.halt not in HALT_MODES:
            raise ValueError(f"unknown halt mode {self.halt!r}")
        for name in (
            "stop_on_eos",
            "reuse_prefix",
            "speculate",
            "second_draft",
            "device_spec",
            "spec_dynamic",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("temperature", "top_p", "halt_threshold", "spec_prob", "spec_margin"):
            if type(getattr(self, name)) not in (float, int):
                raise ValueError(f"{name} must be a number")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name in ("max_tokens", "loops", "ring_slots", "prefill_chunk", "draft_depth", "spec_k"):
            value = getattr(self, name)
            if name == "loops" and value is None:
                continue
            minimum = 0 if name == "max_tokens" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not math.isfinite(self.halt_threshold) or self.halt_threshold < 0:
            raise ValueError("halt_threshold must be finite and >= 0")
        if self.halt == "fixed" and (self.halt_threshold < 1 or self.halt_threshold % 1):
            raise ValueError("fixed halt_threshold must be a positive integer")
        if self.draft_prefix not in ("aligned", "mature_v", "deep_kv"):
            raise ValueError(f"unknown draft prefix {self.draft_prefix!r}")
        if not 0 <= self.spec_prob <= 1 or not 0 <= self.spec_margin <= 1:
            raise ValueError("speculation gates must be in [0, 1]")
