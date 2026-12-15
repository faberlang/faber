# StableHLO XLA parity

The source-pipeline suite compiles the Faber sources under
`scripta/fixtures/stablehlo-xla/source/` through the same AIR → StableHLO
emission pipeline as `faber emit --target stablehlo`. It compiles the freshly
emitted text with the JAX PJRT client and executes it on the requested backend.
The suite requires `faber-emit-stablehlo` on PATH. Build the standalone
`stablehlo/` package from `faberlang/faber-emit` and add its output directory
to PATH. Each test prepares a standalone schema-1 AIR document and runs
the plugin on that document. A missing plugin fails the suite.

```sh
python3 -m venv .venv-stablehlo
.venv-stablehlo/bin/pip install 'jax[cpu]==0.12.1'
.venv-stablehlo/bin/python scripta/run-stablehlo-xla.py --suite --backend cpu
python3 scripta/run-stablehlo-xla-test.py
```

The suite requires Cargo and runs targeted `radix-module` tests. It prints a
JSON comparison per workload with backend and exact JAX/jaxlib versions and
fails if compilation, execution, reference evaluation or comparison fails.
Inputs are fixed in the test; f32 and i32 inputs, dimensions and values are
passed identically to the two paths. The reference executes the AIR graph with
`radix_air_nodes::independent_reference`: the forward evaluator interprets the
supported tensor operations, and `reference_gradients_f32` interprets the
generated backward companion. Both fail closed on unsupported operations.
The training case calls the actual generated companion, compares both gradient
outputs for two cotangents, uses a PJRT gradient in an SGD update, and checks the
primal at the updated inputs against the independent AIR evaluator. The stencil
is a static-shape f32 centred four-neighbour Euler step with unit coefficient
and explicit periodic indices, inspired by the neighbourhood access pattern in
`corpus/device/a2-flood-stencil/src/`, not a port of that flood solver.

The entry is the function name in each source (the generated companion for AD).
PJRT requires `@main`: the verifier adds a wrapper calling the selected entry,
and unpacks each element of a returned tuple; the companion's residual is an
empty tuple. Every output tensor is checked by shape, dtype and element. f32
values use `abs(actual-reference) <= 1e-5 + 1e-4 * abs(reference)`, allowing
for CPU reduction and transcendental rounding while still checking near-zero
values with an absolute bound; i32 is exact. The first mismatch reports case,
output, element and values. Nonfinite outputs fail. A checksum is not used.

`--self-test` runs hand-written MLIR fixtures to test the harness only; it is
not emitter parity evidence. The stdlib-only test needs no JAX. For individual
modules use `--mlir`, `--cases`, `--reference`, and `--entry`; alternatively
`--reference-adapter COMMAND [ARG ...]` sends the case JSON to a reference
producer on stdin. JSON has a `cases` array, each containing a unique `name`
and `inputs` or `outputs` list. Tensors contain `dtype` (`f32` or `i32`),
`shape` and row-major flat `data`. `--tuple-output` unpacks a flat result tuple;
`--unit-arg INDEX` inserts a zero-based empty-tuple argument. An arbitrary
reference file, hand-written MLIR, or fake runner does not establish parity.

## Colab

Provision `colab new --tpu V5E1` or `colab new --tpu V6E1`, install a JAX TPU
build compatible with that runtime, make this repository and Cargo available,
and run `python3 scripta/run-stablehlo-xla.py --suite --backend tpu`. The
script selects the first local PJRT device; it does not provision a TPU. This
CPU-scoped work makes **no TPU parity claim**; physical TPU verification is
deferred.
