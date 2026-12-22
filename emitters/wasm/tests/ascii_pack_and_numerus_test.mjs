#!/usr/bin/env node
// Standalone end-to-end tests for ascii[N] fixed-width format pack/recovery,
// text/bytes to ascii validation, bits unsigned comparisons, signed narrowing
// store traps, text-to-sized-numerus range checks, u64 explicit wide narrowing,
// non-short-circuiting all/any/first reductions, and plain list widening.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM ||
  process.env.FABER_EMIT_WASM_BIN ||
  path.join(WASM_DIR, "target", "faber", "clif", "faber-emit-wasm");

function emitHir(fabPath) {
  const res = spawnSync(FABER, ["emit", "--target", "hir", fabPath], {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(
    res.status,
    0,
    `faber emit --target hir failed for ${fabPath}:\n${res.stderr.toString()}`,
  );
  return res.stdout;
}

function buildAndRun(tmpDir, label, source) {
  const fabPath = path.join(tmpDir, `${label}.fab`);
  fs.writeFileSync(fabPath, source, "utf8");
  const hir = emitHir(fabPath);
  const em = spawnSync(PLUGIN, ["emit", "-"], {
    input: hir,
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(
    em.status,
    0,
    `faber-emit-wasm failed for ${label} (exit ${em.status}):\n${em.stderr.toString()}`,
  );
  const wasmPath = path.join(tmpDir, `${label}.wasm`);
  fs.writeFileSync(wasmPath, em.stdout);
  return spawnSync(process.execPath, [HOST_MJS, wasmPath], {
    encoding: "utf8",
  });
}

function expectPass(tmpDir, label, source, expectedStdout) {
  const run = buildAndRun(tmpDir, label, source);
  assert.equal(
    run.status,
    0,
    `host.mjs failed for ${label} (exit ${run.status}):\n${run.stderr}`,
  );
  assert.equal(run.stdout, expectedStdout, `stdout mismatch for ${label}`);
}

function expectTrap(
  tmpDir,
  label,
  source,
  expectedStderrSubstr,
  expectedStdout = null,
  expectedExit = null,
) {
  const run = buildAndRun(tmpDir, label, source);
  if (expectedExit !== null) {
    assert.equal(
      run.status,
      expectedExit,
      `expected exit ${expectedExit} for ${label}, got ${run.status} (stdout=${JSON.stringify(run.stdout)}, stderr=${JSON.stringify(run.stderr)})`,
    );
  } else {
    assert.notEqual(
      run.status,
      0,
      `expected non-zero exit for ${label}, got 0 (stdout=${JSON.stringify(run.stdout)})`,
    );
  }
  assert.match(
    run.stderr,
    new RegExp(expectedStderrSubstr),
    `stderr mismatch for ${label}: got ${JSON.stringify(run.stderr)}`,
  );
  if (expectedStdout !== null) {
    assert.equal(run.stdout, expectedStdout, `stdout mismatch for ${label}`);
  }
}

function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-ascii-numerus-"));

  try {
    // 1. Fixed-width ascii[N] via hex|bin|oct + inferred ascii[_].
    expectPass(
      tmpDir,
      "ascii_pack_ok",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let ascii[2] hex ← 255 ↦ ascii[2] via hex
    let ascii[8] padded ← 37 ↦ ascii[8] via hex
    let ascii[8] bin ← 255 ↦ ascii[8] via bin
    let ascii[3] oct ← 255 ↦ ascii[3] via oct
    let ascii[2] inferred_hex ← 255 ↦ ascii[_] via hex
    let u8 u ← 255
    let ascii[2] from_u8 ← u ↦ ascii[2] via hex
    console.out ⇇ "§\\n"(hex)
    console.out ⇇ "§\\n"(padded)
    console.out ⇇ "§\\n"(bin)
    console.out ⇇ "§\\n"(oct)
    console.out ⇇ "§\\n"(inferred_hex)
    console.out ⇇ "§\\n"(from_u8)
}
`,
      "ff\n00000025\n11111111\n377\nff\nff\n",
    );

    // 2. ascii[N] pack recovery via ⊥ fallback.
    expectPass(
      tmpDir,
      "ascii_pack_recovery",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn pack(signed n) → ascii[2] {
    let ascii[2] fallback ← 0 ↦ ascii[2] via hex
    return n ↦ ascii[2] via hex ⊥ fallback
}

main {
    console.out ⇇ "§\\n"(pack(-1))
    console.out ⇇ "§\\n"(pack(256))
    console.out ⇇ "§\\n"(pack(42))
}
`,
      "00\n00\n2a\n",
    );

    // 3. ascii[N] negative and width overflow traps.
    expectTrap(
      tmpDir,
      "ascii_pack_neg_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn pack(signed n) → ascii[4] {
    return n ↦ ascii[4] via hex
}

main {
    console.out ⇇ "§\\n"(pack(37))
    console.out ⇇ "§\\n"(pack(-5))
}
`,
      "ascii packing cannot use a negative source",
      "0025\n",
    );
    expectTrap(
      tmpDir,
      "ascii_pack_width_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn pack(signed n) → ascii[2] {
    return n ↦ ascii[2] via hex
}

main {
    console.out ⇇ "§\\n"(pack(42))
    console.out ⇇ "§\\n"(pack(256))
}
`,
      "ascii packing exceeds the available width",
      "2a\n",
    );

    // 4. text -> ascii and bytes -> ascii validation.
    expectTrap(
      tmpDir,
      "text_to_ascii_invalid",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string text ← "é"
    let ascii result ← text ↦ ascii
    console.out ⇇ "§\\n"(result)
}
`,
      "text to ascii conversion failed",
    );
    expectTrap(
      tmpDir,
      "bytes_to_ascii_invalid",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<b8> bytes ← |ff|
    let ascii text ← bytes ↦ ascii
    console.out ⇇ "§\\n"(text)
}
`,
      "list<b8> to ascii conversion failed",
    );

    // 5. bits unsigned comparisons (b8 and b64).
    expectPass(
      tmpDir,
      "bits_order",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let b8 hi ← 128
    let b8 lo ← 127
    let b64 big ← 9223372036854775808
    let b64 small ← 9223372036854775807
    console.out ⇇ "§\\n"(hi ≻ lo)
    console.out ⇇ "§\\n"(big ≻ small)
    console.out ⇇ "§\\n"(big ≡ small)
}
`,
      "true\ntrue\nfalse\n",
    );

    // 6. Signed narrowing store traps (including abs/negativa into i8 and non-catchable store trap).
    expectTrap(
      tmpDir,
      "floor_div_i32_store_max",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn halve(i32 a, i32 b) → void {
    let signed s ← a + b
    let i32 cell ← s / 1
    console.out ⇇ "§\\n"(cell)
}

main {
    halve(2147483647, 2147483647)
}
`,
      "4294967294 does not fit in `i32` \\(declaration of `cell`\\)",
    );
    expectTrap(
      tmpDir,
      "abs_i8_store_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let i8 n ← -128
    let i8 m ← n.abs()
    console.out ⇇ "§\\n"(m)
}
`,
      "128 does not fit in `i8` \\(declaration of `m`\\)",
    );
    expectTrap(
      tmpDir,
      "narrow_store_not_caught",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn value() → signed ⇥ string {
    return 160
}

fn fallback() → i8 {
    console.out ⇇ "§\\n"("unexpected fallback")
    return 0
}

main {
    console.out ⇇ "§\\n"("before")
    let i8 x ← value() ⊥ fallback()
    console.out ⇇ "§\\n"(x)
}
`,
      "160 does not fit in `i8`",
      "before\n",
    );

    // 7. text -> unsigned sized numerus rejects negative (uncaught ERR017 + ⊥ recovery).
    expectTrap(
      tmpDir,
      "text_to_u8_negative",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let u8 v ← "-1" ↦ u8
    console.out ⇇ "§\\n"(v)
}
`,
      "error\\[ERR017\\]: text to integer conversion out of range",
      null,
      65,
    );
    expectPass(
      tmpDir,
      "text_to_u8_negative_recovery",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let u8 v ← "-1" ↦ u8 ⊥ 9
    console.out ⇇ "§\\n"(v)
}
`,
      "9\n",
    );

    // 7b. Explicit (non-store) signed narrowing (⊥ recovery + uncaught ERR017).
    expectPass(
      tmpDir,
      "explicit_signed_narrow_recovery",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let signed x ← 200
    let i8 y ← x ↦ i8 ⊥ 0
    console.out ⇇ "§\\n"(y)
}
`,
      "0\n",
    );
    expectTrap(
      tmpDir,
      "explicit_signed_narrow_err017",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let signed x ← 200
    let i8 y ← x ↦ i8
    console.out ⇇ "§\\n"(y)
}
`,
      "error\\[ERR017\\]: integer conversion out of range",
      null,
      65,
    );

    // 8. u64 explicit high conversion and negative wide -> u64 recovery.
    expectPass(
      tmpDir,
      "u64_explicit_high",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let u64 high ← 9223372036854775808 ↦ u64
    let u64 top ← 18446744073709551615 ↦ u64
    let u64 recovered ← (high - top) ↦ u64 ⊥ 7
    let u64 preserved ← high ↦ u64 ⊥ 7
    console.out ⇇ "§\\n"(recovered ≡ 7)
    console.out ⇇ "§\\n"(preserved ≡ high)
}
`,
      "true\ntrue\n",
    );

    // 9. all / any / first reductions evaluate later terms even after result is known.
    expectTrap(
      tmpDir,
      "reduce_all_later_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(reduce via all exclusive 2 let k {
        return 0 / (1 - k) ≻ 0
    })
}
`,
      "integer division failed",
    );
    expectTrap(
      tmpDir,
      "reduce_any_later_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(reduce via any exclusive 2 let k {
        return 1 / (1 - k) ≻ 0
    })
}
`,
      "integer division failed",
    );
    expectTrap(
      tmpDir,
      "reduce_first_later_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(reduce via first inclusive 1 let k {
        return 1 / (1 - k) ≻ 0
    })
}
`,
      "integer division failed",
    );

    // 10. Plain list<i32> -> list<i64> widening without imp_array_set_cap crash.
    expectPass(
      tmpDir,
      "plain_list_widen",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    mut list<i32> t ← [1, 2, 3]
    mut list<i32> b ← t
    let list<i64> o ← b ↦ list<i64>
    console.out ⇇ "§\\n"(o)
}
`,
      "[1, 2, 3]\n",
    );

    console.log("ascii_pack_and_numerus_test: all 19 checks passed");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
