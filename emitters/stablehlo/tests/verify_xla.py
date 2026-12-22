"""Execute freshly emitted MLIR on CPU. Requires JAX and NumPy."""
from pathlib import Path
import subprocess
import tempfile

from verify import prepare_air

import jax
from jax.extend import backend
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def emit(plugin, name):
    air = prepare_air(plugin.parent, ROOT / "tests" / f"{name}.fab")
    return subprocess.check_output([plugin, "emit", "-"], input=air).decode()


def check(module, name, args, *expected):
    # PJRT needs a main entry and flat results. Keep the generated functions
    # intact and call the gradient through a tuple-unpacking entry point.
    if name == "weighted_backward":
        entry = """
  func.func public @main(%x: tensor<7xf32>, %w: tensor<7xf32>, %seed: tensor<f32>) -> (tensor<7xf32>, tensor<7xf32>) {
    %pair = func.call @"weighted_backward"(%x, %w, %seed) : (tensor<7xf32>, tensor<7xf32>, tensor<f32>) -> tuple<tensor<7xf32>, tensor<7xf32>>
    %dx = stablehlo.get_tuple_element %pair[0] : (tuple<tensor<7xf32>, tensor<7xf32>>) -> tensor<7xf32>
    %dw = stablehlo.get_tuple_element %pair[1] : (tuple<tensor<7xf32>, tensor<7xf32>>) -> tensor<7xf32>
    return %dx, %dw : tensor<7xf32>, tensor<7xf32>
  }
"""
        module = module[:module.rindex("}")] + entry + "}"
    else:
        module = module.replace(f'func.func public @"{name}"(', "func.func public @main(")
    client = backend.get_backend("cpu")
    device = client.local_devices()[0]
    program = client.compile_and_load(module, [device])
    results = program.execute([jax.device_put(arg, device) for arg in args])
    for result, reference in zip(results, expected, strict=True):
        actual = np.asarray(result)
        np.testing.assert_equal(actual.shape, np.shape(reference))
        np.testing.assert_equal(actual.dtype, np.dtype("float32"))
        np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-6, equal_nan=False)
    print(name, "passed")


def verify(plugin):
    model = emit(plugin, "numerics")
    x = np.arange(12, dtype=np.float32).reshape(3, 4) - 4
    weights = np.arange(8, dtype=np.float32).reshape(4, 2)
    check(model, "project", [x, weights], x @ weights)
    scale = np.array([2, -1, 3, 0.5], dtype=np.float32)
    check(model, "normalize", [x, scale], x * scale / np.sqrt((x*x).mean(1, keepdims=True) + 1e-5))
    indices = np.array([2, 0], dtype=np.int32)
    check(model, "rows", [x, indices], x[indices])
    check(model, "columns", [x, indices], x[:, indices])
    # Faber requires an unsigned gather axis. Exercise signed spellings on
    # direct plugin input and check the normalized dimension with XLA.
    air = prepare_air(plugin.parent, ROOT / "tests/numerics.fab")
    marker = b"indexed-gather v0 v1 (axis 1)"
    assert air.count(marker) == 1
    for axis in (b"-1", b"+1"):
        signed = air.replace(marker, b"indexed-gather v0 v1 (axis " + axis + b")")
        module = subprocess.check_output([plugin, "emit", "-"], input=signed).decode()
        check(module, "columns", [x, indices], x[:, indices])
    logits = x + np.array([[1000], [-1000], [0]], dtype=np.float32)
    exp = np.exp(logits - logits.max(1, keepdims=True))
    probs = exp / exp.sum(1, keepdims=True)
    check(model, "scores", [logits], probs)
    labels = np.eye(3, 4, dtype=np.float32)
    check(model, "objective", [logits, labels], -(labels * np.log(probs + 1e-7)).sum() / 3)

    control = emit(plugin, "control")
    check(control, "bounded", [np.float32(2), np.float32(6)], 4)
    check(control, "bounded", [np.float32(6), np.float32(2)], 2)
    check(control, "scale", [x, np.float32(-2)], -2*x)

    rotary = subprocess.check_output([plugin, "emit", ROOT / "tests/rotary.air"]).decode()
    vector = x.reshape(2, 1, 6)
    theta = np.array([[0.0, 1.5], [3.0, -0.75]], dtype=np.float32)
    table = np.stack([np.zeros_like(theta), np.cos(theta), np.sin(theta)], axis=-1)
    pairs = vector[:, 0, :4].reshape(2, 2, 2)
    rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * np.exp(1j * theta)
    reference = vector.copy()
    reference[:, 0, :4] = np.stack([rotated.real, rotated.imag], axis=-1).reshape(2, 4)
    check(rotary, "rotate", [vector, table], reference)

    indexed = emit(plugin, "indexed")
    values = np.array([2, -1, 4, 3, -6, 2], dtype=np.float32)
    check(indexed, "prefix", [values, np.float32(3)], np.cumsum(values) + 3)
    columns = np.array([2, 1, 2], dtype=np.int32)
    updates = np.arange(9, dtype=np.float32).reshape(3, 3)
    destination = x.copy()
    np.add.at(destination, (slice(None), columns), updates)
    check(indexed, "add_columns", [x, columns, updates], destination)

    scatter = subprocess.check_output([plugin, "emit", ROOT / "tests/scatter-add.air"]).decode()
    ids = np.array([2, 0, 2], dtype=np.int32)
    updates = np.arange(6, dtype=np.float32).reshape(3, 2) + 1
    accumulated = np.zeros((4, 2), dtype=np.float32)
    np.add.at(accumulated, ids, updates)
    check(scatter, "scatter_add", [ids, updates], accumulated)

    learning = emit(plugin, "learning")
    centered = x - x.mean(1, keepdims=True)
    norm = centered / np.sqrt((centered**2).mean(1, keepdims=True) + 1e-5)
    check(learning, "affine", [x, scale, scale[::-1].copy()], norm * scale + scale[::-1])
    check(learning, "positive", [scale], np.maximum(scale, 0).sum())
    classes = np.array([2, 0, 1], dtype=np.int32)
    check(learning, "category", [logits, classes], -np.log(probs[np.arange(3), classes]).mean())
    data = np.stack([logits, logits + 1], axis=2)
    peak = data.max(1, keepdims=True)
    check(learning, "partition", [data], peak[:, 0] + np.log(np.exp(data - peak).sum(1)))

    rng = np.random.default_rng(123)
    q = rng.standard_normal((2, 2, 3, 4), dtype=np.float32)
    k, v = rng.standard_normal((2, 2, 3, 4), dtype=np.float32)
    scores = np.einsum("hgtd,hsd->hgts", q, k) * 0.5
    scores = np.where(np.tri(3, dtype=bool), scores, -np.inf)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    context = np.einsum("hgts,hsd->thgd", p, v).reshape(3, 16)
    check(learning, "attention", [q, k, v], context)

    grad = emit(plugin, "backward")
    samples = np.arange(7, dtype=np.float32)
    coefficients = samples[::-1].copy()
    check(grad, "weighted", [samples, coefficients], (samples * coefficients).mean())
    check(grad, "weighted_backward", [samples, coefficients, np.float32(2)],
          2 * coefficients / 7, 2 * samples / 7)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["faber", "build", ROOT, "-o", tmp], check=True)
        verify(Path(tmp) / "faber-emit-stablehlo")
