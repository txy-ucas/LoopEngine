"""Runtime configuration for loop-native inference."""

from __future__ import annotations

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
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if self.ring_slots < 1:
            raise ValueError("ring_slots must be >= 1")
        if self.prefill_chunk < 1:
            raise ValueError("prefill_chunk must be >= 1")
        if self.draft_depth < 1:
            raise ValueError("draft_depth must be >= 1")
        if self.spec_k < 1:
            raise ValueError("spec_k must be >= 1")
        if self.draft_prefix not in ("aligned", "mature_v", "deep_kv"):
            raise ValueError(f"unknown draft prefix {self.draft_prefix!r}")
        if self.spec_prob < 0 or self.spec_margin < 0:
            raise ValueError("speculation gates must be >= 0")
