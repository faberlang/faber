# StableHLO emitter

This pure-Faber plugin reads compiler-validated AIR schema 1 and writes a single
MLIR module. Build the binary and add it to PATH from this directory.

```sh
faber build . -o target
export PATH="$PWD/target:$PATH"
faber-emit-stablehlo capabilities
faber targets | grep stablehlo
faber emit -t stablehlo tests/numerics.fab > target/model.mlir
python3 tests/verify.py
```

A target listing with `plugin=` confirms external dispatch. The aliases
`tpu` and `xla` also emit text. Faber 1.36.0 reserves these names for its
built-in emitter. The verifier uses a temporary alias to exercise discovery
on both compiler versions and checks file input, stdin and discovery against
pinned 1.36.0 output hashes. It also checks JSON refusals and empty stdout
on failure.

## Preview coverage

- Scalar arithmetic, comparisons, conditional regions, calls, tuple construction and returns.
- Tensor arithmetic, scalar and bias broadcasting, matrix products, transposes,
  gathers, indexed scatter policies and rank-one scans.
- Widened reductions, ReLU, GELU, softmax, affine layer normalization, RMS
  normalization, rotary embeddings, causal and full grouped attention, dense and integer-label
  cross-entropy, log-sum-exp and generated backward functions.

The plugin requests `standalone_air` for source dispatch. Compilers implementing
that profile reject host declarations and project structural records to tuples
in lexical field order. With older compilers or direct AIR input, use AIR-only
sources. The emitter cannot diagnose declarations omitted from its input.

Direct `emit -` input must use materialized numeric types. Ordinary AIR
inspection may retain exact expressions. Prefer compiler dispatch for source
files. Unsupported operations produce a JSON refusal.

## Optional XLA CPU verification

Run `uv run --python 3.12 --with jax==0.12.1 python tests/verify_xla.py`
from this directory. The test builds the plugin, compiles its output on XLA
CPU, and checks shapes, f32 types and values against NumPy. It exercises
both conditional branches, large positive and negative logits, and both
gradients with a non-unit seed. The gradient test adds a small MLIR entry
point to unpack the tuple for PJRT.
