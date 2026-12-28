import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { checkCase } from "./fixture_runner.mjs";

const cases = [
  // Wave 10 regressions & quick handoffs
  "corpus/reference/conformance/word-boundary/word-boundary.fab",
  "corpus/reference/keyword/genus/print.fab",
  "corpus/behavior/inf/a-runaway-power-ends-in-inf-size-exhausted/main.fab",
  "corpus/behavior/exit-status/a-failed-text-to-bool-conversion-exits-sixty-five/main.fab",
  // CPU N-D tensor reference suite
  "corpus/reference/method/tensor/activations.fab",
  "corpus/reference/method/tensor/arithmetic-elementwise.fab",
  "corpus/reference/method/tensor/arithmetic-matmul.fab",
  "corpus/reference/method/tensor/arithmetic-reduction.fab",
  "corpus/reference/method/tensor/axis-builtins.fab",
  "corpus/reference/method/tensor/axis-builtins-la.fab",
  "corpus/reference/method/tensor/axis-builtins-rank-n.fab",
  "corpus/reference/method/tensor/axis-int-mean.fab",
  "corpus/reference/method/tensor/elementary-elementwise.fab",
  "corpus/reference/method/tensor/fill-bound-source-immutable.fab",
  "corpus/reference/method/tensor/formata.fab",
  "corpus/reference/method/tensor/hypot-elementwise.fab",
  "corpus/reference/method/tensor/math-functions.fab",
  "corpus/reference/method/tensor/normalization-and-rope.fab",
  "corpus/reference/method/tensor/store-exact-intermediate.fab",
  "corpus/reference/method/tensor/swiglu-fork-join-observed.fab",
  "corpus/reference/method/tensor/swiglu-fork-join-unobserved.fab",
  // CPU N-D tensor behavior suite
  "corpus/behavior/tensor/a-mut-tensor-parameter-rebind-reaches-the-caller/main.fab",
  "corpus/behavior/tensor/tensor-permute-kernel-runner/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-elementwise-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-matmul-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-reduction-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-decl-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-indexed-access/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-math-functions-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-runtime-abi-success-path/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-shape-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-textus-fixture/main.fab",
  "corpus/behavior/tensor/runner-rejects-shaped-lista-tensor-count-mismatch/main.fab",
  "corpus/behavior/tensor/runner-reports-tensor-negative-index/main.fab",
  "corpus/behavior/tensor/runner-reports-tensor-ponde-out-of-bounds/main.fab",
  "corpus/behavior/tensor/runner-traps-on-computed-out-of-range-tensor-bracket-read/main.fab",
  "corpus/behavior/tensor/tensor-store-overflow-text-lower/main.fab",
  "corpus/behavior/tensor/tensor-store-overflow-text-upper/main.fab",
  "corpus/behavior/tensor/widened-sum-store-traps/main.fab",
];

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-tensor-"));
try {
  for (const rel of cases) {
    checkCase(tmpDir, rel);
  }
  console.log(`[PASS] tensor_support_test.mjs: ${cases.length}/${cases.length} passed`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
