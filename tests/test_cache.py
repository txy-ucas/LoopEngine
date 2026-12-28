import mlx.core as mx
import numpy as np
import pytest

from loopengine.cache import STEP, LoopKVCache


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_int8_storage_grows_without_dense_shadow(dtype):
    capacity = STEP + 2
    cache = LoopKVCache(2, 1, 2, capacity, 64, dtype, policy="kv_int8", n_layers=2)
    assert cache.allocated_bytes() == 0
    k = mx.broadcast_to(mx.arange(64, dtype=mx.float32) / 64, (1, 2, STEP, 64)).astype(
        dtype
    )
    v = -k
    cache.attend(0, k, v, 0, commit=True)
    cache.copy_plane(0, 1, 0, STEP)
    cache.advance(STEP)
    one_token = 2 * 2 * 2 * (64 + 4)
    assert cache.memory_bytes() == cache.allocated_bytes() == one_token * STEP
    assert all(x is None for x in cache.keys + cache.values)

    zeros = mx.zeros((1, 2, 1, 64), dtype=dtype)
    cache.attend(0, zeros, zeros, STEP, commit=True)
    cache.copy_plane(0, 1, STEP, 1)
    cache.advance(1)
    assert cache.allocated_bytes() == capacity * one_token
    assert cache.memory_bytes() == (STEP + 1) * one_token
    keys, values = cache.export_span(STEP - 1, STEP + 1)
    for key, value in zip(keys, values, strict=True):
        expected = mx.concatenate([k[:, :, -1:], zeros], axis=2).astype(mx.float32)
        np.testing.assert_allclose(
            np.array(key.astype(mx.float32)), np.array(expected), atol=0.005
        )
        np.testing.assert_allclose(
            np.array(value.astype(mx.float32)), np.array(-expected), atol=0.005
        )


def test_int8_import_and_uncommitted_read():
    cache = LoopKVCache(1, 1, 1, 8, 128, mx.float16, policy="kv_int8")
    ones = mx.ones((1, 1, 2, 128), dtype=mx.float16)
    cache.import_prefix([ones], [-ones])
    k, v = cache.attend(0, -ones, ones, 2, commit=False)
    assert cache.offset == 2
    assert mx.array_equal(k, mx.concatenate([ones, -ones], axis=2)).item()
    assert mx.array_equal(v, -k).item()
    assert cache.allocated_bytes() == 8 * 2 * (128 + 4)
    with pytest.raises(ValueError):
        cache.export_span(0, 3)


def test_reserve_keeps_in_flight_speculative_rows():
    cache = LoopKVCache(1, 1, 1, STEP + 1, 4, mx.float32)
    k = mx.ones((1, 1, STEP, 4))
    cache.attend(0, k, -k, 0, commit=True)
    cache.advance(STEP - 3)
    cache.reserve(STEP + 1)
    assert cache.capacity == STEP + 1
    assert cache.offset == STEP - 3
    assert mx.array_equal(cache.keys[0][:, :, :STEP, :], k).item()
    assert mx.array_equal(cache.values[0][:, :, :STEP, :], -k).item()
