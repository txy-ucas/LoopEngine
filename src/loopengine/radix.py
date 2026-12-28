"""Radix tree storing one copy of each shared span of prefix KV."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import mlx.core as mx

from loopengine.cache import LoopKVCache

_Span = tuple[list[mx.array], list[mx.array]]


@dataclass
class _Node:
    edge: tuple[int, ...] = ()
    keys: list[mx.array] = field(default_factory=list)
    values: list[mx.array] = field(default_factory=list)
    children: OrderedDict[int, _Node] = field(default_factory=OrderedDict)
    logits: mx.array | None = None


@dataclass
class PrefixHit:
    length: int
    keys: list[mx.array]
    values: list[mx.array]
    logits: mx.array | None = None


class RadixPrefixCache:
    def __init__(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        self.root = _Node()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.reused_tokens = 0
        self._context: tuple | None = None

    def select_context(self, context: tuple) -> None:
        """Drop incompatible planes while keeping a single bounded memory budget."""
        if context != self._context:
            self.root = _Node()
            self.bytes = 0
            self._context = context

    def match(
        self, tokens: list[int], *, for_generation: bool = False
    ) -> PrefixHit | None:
        node = self.root
        index = 0
        spans = []
        logits = None
        while index < len(tokens):
            first = tokens[index]
            child = node.children.get(first)
            if child is None:
                break
            node.children.move_to_end(first)
            take = _common(child.edge, tokens, index)
            if index + take == len(tokens):
                if take == len(child.edge):
                    logits = child.logits
                if for_generation and logits is None:
                    # A shorter query may end inside an existing edge. Only
                    # replay its last token if no prediction is cached there.
                    take -= 1
                    if take == 0:
                        break
            spans.append(
                (child.keys, child.values)
                if take == len(child.edge)
                else _slice(child.keys, child.values, 0, take)
            )
            index += take
            if take < len(child.edge):
                break
            node = child
        if not spans:
            self.misses += 1
            return None
        self.hits += 1
        self.reused_tokens += index
        if len(spans) == 1:
            keys, values = spans[0]
        else:
            # Join each plane once, even for a path with many short edges.
            keys, values = (
                [mx.concatenate(parts, axis=2) for parts in zip(*planes, strict=True)]
                for planes in zip(*spans, strict=True)
            )
        return PrefixHit(index, keys, values, logits)

    def insert(
        self, tokens: list[int], keys: list[mx.array], values: list[mx.array]
    ) -> None:
        if not tokens:
            return
        if (
            not keys
            or len(keys) != len(values)
            or any(x.shape[2] != len(tokens) for x in keys + values)
        ):
            raise ValueError("KV span length must equal token count")
        self._insert(
            tokens,
            lambda start, end: _slice(keys, values, start, end),
            _span_bytes(keys, values) // len(tokens),
        )

    def insert_cache(
        self, tokens: list[int], cache: LoopKVCache, logits: mx.array | None = None
    ) -> None:
        """Export only a new suffix. An exact repeat needs no KV export."""
        # Prefix edges store floating-point vectors, including for kv_int8.
        size = (
            2
            * cache.n_planes
            * cache.batch
            * cache.n_kv_heads
            * cache.head_dim
            * int(cache.dtype.size)
        )
        self._insert(tokens, cache.export_span, size, logits)

    def _insert(
        self,
        tokens: list[int],
        export: Callable[[int, int], _Span],
        token_bytes: int,
        logits: mx.array | None = None,
    ) -> None:
        # Never materialize more than one cache budget for a very long prompt.
        end = min(len(tokens), self.max_bytes // token_bytes)
        if end == 0:
            return
        if (
            logits is not None
            and len(tokens) * token_bytes + logits.nbytes > self.max_bytes
        ):
            logits = None
        start = 0
        node = self.root
        while start < end:
            first = tokens[start]
            child = node.children.get(first)
            if child is None:
                keys, values = export(start, end)
                mx.eval(keys, values)
                child = _Node(tuple(tokens[start:end]), keys, values)
                node.children[first] = child
                self.bytes += _span_bytes(keys, values)
                node = child
                break
            node.children.move_to_end(first)
            shared = _common(child.edge, tokens, start)
            if start + shared >= end and logits is None:
                return
            if shared < len(child.edge):
                self._split(child, shared)
            node = child
            start += shared
        if logits is not None and node.logits is None:
            node.logits = logits
            self.bytes += logits.nbytes
        self._evict_if_needed()

    def _split(self, node: _Node, at: int) -> None:
        tail = _Node(
            node.edge[at:],
            *_slice(node.keys, node.values, at, len(node.edge)),
            node.children,
            node.logits,
        )
        node.logits = None
        node.edge = node.edge[:at]
        node.keys, node.values = _slice(node.keys, node.values, 0, at)
        node.children = OrderedDict([(tail.edge[0], tail)])
        mx.eval(node.keys, node.values, tail.keys, tail.values)

    def _evict_if_needed(self) -> None:
        # Most chat prompts share a BOS token. Evict cold leaves before the
        # shared path rather than flushing the entire tree at that token.
        while self.bytes > self.max_bytes and self.root.children:
            parent = self.root
            child = next(iter(parent.children.values()))
            while child.children:
                parent = child
                child = next(iter(parent.children.values()))
            del parent.children[child.edge[0]]
            self.bytes -= _span_bytes(child.keys, child.values)
            if child.logits is not None:
                self.bytes -= child.logits.nbytes


def _common(edge: tuple[int, ...], tokens: list[int], start: int) -> int:
    limit = min(len(edge), len(tokens) - start)
    shared = 0
    while shared < limit and edge[shared] == tokens[start + shared]:
        shared += 1
    return shared


def _slice(keys: list[mx.array], values: list[mx.array], start: int, end: int) -> _Span:
    return (
        [mx.contiguous(k[:, :, start:end, :]) for k in keys],
        [mx.contiguous(v[:, :, start:end, :]) for v in values],
    )


def _span_bytes(keys: list[mx.array], values: list[mx.array]) -> int:
    return sum(int(arr.size) * int(arr.dtype.size) for arr in keys + values)
