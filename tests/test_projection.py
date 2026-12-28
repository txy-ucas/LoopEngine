"""Shape and numerical invariants for speculative projection batches."""

import mlx.core as mx
import pytest

from loopengine.ops import Linear


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_quantized_one_token_batches_equal_individual_projections(batch, dtype):
    mx.random.seed(23 + batch)
    w = mx.random.normal((1024, 2048)).astype(dtype)
    weight, scales, biases = mx.quantize(w, group_size=64, bits=4)
    layer = Linear(weight, scales=scales, quant_biases=biases)
    inputs = mx.random.normal((batch, 1, w.shape[1])).astype(dtype)
    expected = mx.concatenate([layer(inputs[i : i + 1]) for i in range(batch)])

    # Pass lazy quantization outputs as graph inputs so that the comparison
    # tests projection, not a recompiled random weight initializer.
    def project(x, w, s, b):
        return Linear(w, scales=s, quant_biases=b)(x)

    explicit = mx.compile(project)(inputs, weight, scales, biases)
    assert mx.array_equal(explicit, expected).item()
    # load_model evaluates all weights before tracing a decode step.
    mx.eval(weight, scales, biases)
    captured = mx.compile(lambda x: layer(x))(inputs)
    assert mx.array_equal(captured, expected).item()
