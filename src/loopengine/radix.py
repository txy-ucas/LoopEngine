"""Radix tree for loop-transformer prefix KV reuse.

A node edge stores the token span and the KV for every loop plane of that span.
A later request that shares a prefix walks the tree, concatenates the matched
KV, and prefills only the unmatched suffix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx


@dataclass
class _Node:
    edge: tuple[int, ...] = ()
    keys: list[mx.array] | None = None
    values: list[mx.array] | None = None
    children: dict[int, "_Node"] = field(default_factory=dict)


@dataclass
class PrefixHit:
    length: int
    keys: list[mx.array]
    values: list[mx.array]


class RadixPrefixCache:
    def __init__(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        self.root = _Node()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.reused_tokens = 0

    def match(self, tokens: list[int]) -> PrefixHit | None:
        node = self.root
        index = 0
        keys: list[mx.array] | None = None
        values: list[mx.array] | None = None
        while index < len(tokens):
            child = node.children.get(tokens[index])
            if child is None or child.keys is None or child.values is None:
                break
            edge = child.edge
            take = 0
            limit = min(len(edge), len(tokens) - index)
            while take < limit and edge[take] == tokens[index + take]:
                take += 1
            if take == 0:
                break
            span_k = [k[:, :, :take, :] for k in child.keys]
            span_v = [v[:, :, :take, :] for v in child.values]
            keys = span_k if keys is None else [mx.concatenate([a, b], axis=2) for a, b in zip(keys, span_k)]
            values = span_v if values is None else [mx.concatenate([a, b], axis=2) for a, b in zip(values, span_v)]
            index += take
            if take < len(edge):
                break
            node = child
        if index == 0 or keys is None or values is None:
            self.misses += 1
            return None
        self.hits += 1
        self.reused_tokens += index
        mx.eval(keys, values)
        return PrefixHit(index, keys, values)

    def insert(self, tokens: list[int], keys: list[mx.array], values: list[mx.array]) -> None:
        if not tokens:
            return
        if keys[0].shape[2] != len(tokens):
            raise ValueError("KV span length must equal token count")
        self._insert(self.root, tuple(tokens), keys, values, 0)
        self._evict_if_needed()

    def _insert(
        self,
        node: _Node,
        tokens: tuple[int, ...],
        keys: list[mx.array],
        values: list[mx.array],
        start: int,
    ) -> None:
        if start >= len(tokens):
            return
        first = tokens[start]
        child = node.children.get(first)
        if child is None:
            leaf = _Node(
                edge=tokens[start:],
                keys=[mx.contiguous(k[:, :, start:, :]) for k in keys],
                values=[mx.contiguous(v[:, :, start:, :]) for v in values],
            )
            mx.eval(leaf.keys, leaf.values)
            node.children[first] = leaf
            self.bytes += _span_bytes(leaf.keys, leaf.values)
            return
        edge = child.edge
        shared = 0
        limit = min(len(edge), len(tokens) - start)
        while shared < limit and edge[shared] == tokens[start + shared]:
            shared += 1
        if shared < len(edge):
            self._split(child, shared)
        self._insert(child, tokens, keys, values, start + shared)

    def _split(self, node: _Node, at: int) -> None:
        tail = _Node(
            edge=node.edge[at:],
            keys=[mx.contiguous(k[:, :, at:, :]) for k in node.keys or []],
            values=[mx.contiguous(v[:, :, at:, :]) for v in node.values or []],
            children=node.children,
        )
        node.edge = node.edge[:at]
        node.keys = [mx.contiguous(k[:, :, :at, :]) for k in node.keys or []]
        node.values = [mx.contiguous(v[:, :, :at, :]) for v in node.values or []]
        node.children = {tail.edge[0]: tail} if tail.edge else {}
        mx.eval(node.keys, node.values, tail.keys, tail.values)

    def _evict_if_needed(self) -> None:
        # Prefix entries are small relative to the default budget. If the tree
        # grows past the budget, drop the root's oldest child edge.
        while self.bytes > self.max_bytes and self.root.children:
            first = next(iter(self.root.children))
            dropped = self.root.children.pop(first)
            self.bytes -= _tree_bytes(dropped)


def _span_bytes(keys: list[mx.array] | None, values: list[mx.array] | None) -> int:
    if not keys or not values:
        return 0
    total = 0
    for arr in keys + values:
        total += int(arr.size) * int(arr.dtype.size)
    return total


def _tree_bytes(node: _Node) -> int:
    total = _span_bytes(node.keys, node.values)
    for child in node.children.values():
        total += _tree_bytes(child)
    return total
