import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { checkCase } from "./fixture_runner.mjs";

const cases = [
  "emitters/wasm/tests/fixtures/display_side_fixes.fab",
  "corpus/behavior/inf/a-runaway-multiply-ends-in-inf-size-exhausted/main.fab",
];
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-display-inf-"));
try {
  for (const rel of cases) checkCase(tmpDir, rel);
  console.log(`[PASS] display_and_inf_test.mjs: ${cases.length}/${cases.length} passed`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
