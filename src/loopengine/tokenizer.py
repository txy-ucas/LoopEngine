"""Byte tokenizer for the built-in model, plus Hugging Face tokenizer.json."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


class ByteTokenizer:
    vocab_size = 256
    bos_id = None
    eos_id = None

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        raw = bytes(int(i) % 256 for i in ids)
        return raw.decode("utf-8", errors="replace")

    def apply_chat(self, prompt: str) -> str:
        return prompt


class HFTokenizer:
    def __init__(self, model_dir: Path) -> None:
        model_dir = Path(model_dir)
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"tokenizer.json missing in {model_dir}")
        loaded = Tokenizer.from_file(str(tok_path))
        self._tok = loaded.compile() if hasattr(loaded, "compile") else loaded
        self.bos_id = _special_id(model_dir, "bos_token_id")
        self.eos_id = _special_id(model_dir, "eos_token_id")
        self.vocab_size = self._tok.get_vocab_size()
        template = model_dir / "chat_template.jinja"
        self._chat_template = template.read_text() if template.exists() else None

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def apply_chat(self, prompt: str) -> str:
        if self._chat_template and "<|im_start|>" in self._chat_template:
            return (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        return prompt


def _special_id(model_dir: Path, key: str) -> int | None:
    import json

    for name in ("config.json", "tokenizer_config.json"):
        path = model_dir / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        value = data.get(key)
        if isinstance(value, int):
            return value
    return None


def load_tokenizer(model_dir: Path | None, kind: str):
    if kind == "byte" or model_dir is None:
        return ByteTokenizer()
    return HFTokenizer(model_dir)
