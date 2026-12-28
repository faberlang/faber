#!/usr/bin/env node
// Standalone end-to-end tests for bulk bits/integer/float list endian and
// same-width conversions, plus skipping uncalled generic declarations while
// refusing genuinely called generic declarations with `*_not_yet`.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const FABER = process.env.FABER_BIN || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM ||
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

function emitWasm(tmpDir, label, source) {
  const fabPath = path.join(tmpDir, `${label}.fab`);
  fs.writeFileSync(fabPath, source, "utf8");
  const hir = emitHir(fabPath);
  const em = spawnSync(PLUGIN, ["emit", "-"], {
    input: hir,
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  return { em, fabPath };
}

function runFaber(tmpDir, label, source) {
  const { em } = emitWasm(tmpDir, label, source);
  assert.equal(
    em.status,
    0,
    `faber-emit-wasm failed for ${label} (exit ${em.status}):\n${em.stderr.toString()}`,
  );
  assert.deepEqual(
    [...em.stdout.subarray(0, 8)],
    [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
    `bad wasm header for ${label}`,
  );
  const wasmPath = path.join(tmpDir, `${label}.wasm`);
  fs.writeFileSync(wasmPath, em.stdout);
  const run = spawnSync(process.execPath, [HOST_MJS, wasmPath], {
    encoding: "utf8",
  });
  assert.equal(
    run.status,
    0,
    `host.mjs failed for ${label} (exit ${run.status}):\n${run.stderr}`,
  );
  return run.stdout;
}

function expectRefusal(tmpDir, label, source, expectedIssue) {
  const { em } = emitWasm(tmpDir, label, source);
  assert.equal(
    em.status,
    2,
    `expected refusal (exit 2) for ${label}, got ${em.status}:\n${em.stderr.toString()}`,
  );
  const lines = em.stderr.toString().trim().split(/\r?\n/);
  const refusal = JSON.parse(lines[lines.length - 1]);
  assert.equal(refusal.kind, "refusal", JSON.stringify(refusal));
  assert.equal(refusal.target, "wasm", JSON.stringify(refusal));
  assert.equal(refusal.category, "not_yet", JSON.stringify(refusal));
  assert.equal(refusal.issue, expectedIssue, JSON.stringify(refusal));
}

function expectTrap(tmpDir, label, source) {
  const { em } = emitWasm(tmpDir, label, source);
  assert.equal(
    em.status,
    0,
    `faber-emit-wasm failed for ${label} (exit ${em.status}):\n${em.stderr.toString()}`,
  );
  const wasmPath = path.join(tmpDir, `${label}.wasm`);
  fs.writeFileSync(wasmPath, em.stdout);
  const run = spawnSync(process.execPath, [HOST_MJS, wasmPath], {
    encoding: "utf8",
  });
  assert.notEqual(
    run.status,
    0,
    `expected runtime trap for ${label}, but exited 0 with stdout:\n${run.stdout}`,
  );
  return run;
}

function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-bulk-generics-"));

  try {
    // 1. Same-width & sign-extending bulk conversions.
    const sameWidthOut = runFaber(
      tmpDir,
      "same_width",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<b8> raw ← |01 7f 80 ff|
    let list<u8> us ← raw ↦ list<u8>
    let list<i8> ss ← raw ↦ list<i8>
    let list<b8> from_u ← us ↦ list<b8>
    let list<b8> from_s ← ss ↦ list<b8>
    console.out ⇇ "§\\n"(us)
    console.out ⇇ "§\\n"(ss)
    console.out ⇇ "§\\n"(from_u)
    console.out ⇇ "§\\n"(from_s)
    let list<b16> w16 ← |01 02 ff fe| ↦ list<b16> via be
    console.out ⇇ "§\\n"(w16 ↦ list<i16>)
    console.out ⇇ "§\\n"(w16 ↦ list<u16>)
    let list<u16> u16_in_range ← [0, 32767]
    let list<i16> i16_in_range ← [0, 32767]
    let list<u16> u16_oob_lo ← [0, 32768]
    let list<u16> u16_oob_hi ← [65535]
    let list<i16> i16_oob_neg ← [0, -1]
    let list<i16> i16_oob_min ← [-32768]
    console.out ⇇ "§\\n"(u16_in_range ↦ list<i16>)
    console.out ⇇ "§\\n"(i16_in_range ↦ list<u16>)
    console.out ⇇ "§\\n"(u16_oob_lo ↦ list<i16> ⊥ [-9])
    console.out ⇇ "§\\n"(u16_oob_hi ↦ list<i16> ⊥ [-9])
    console.out ⇇ "§\\n"(i16_oob_neg ↦ list<u16> ⊥ [9])
    console.out ⇇ "§\\n"(i16_oob_min ↦ list<u16> ⊥ [9])
    let list<u64> u64_in_range ← [0, 9223372036854775807]
    let list<i64> i64_in_range ← [0, 42]
    let list<u64> u64_oob ← [1, 9223372036854775808]
    let list<i64> i64_oob ← [1, -1]
    console.out ⇇ "§\\n"(u64_in_range ↦ list<i64>)
    console.out ⇇ "§\\n"(i64_in_range ↦ list<u64>)
    console.out ⇇ "§\\n"(u64_oob ↦ list<i64> ⊥ [-9])
    console.out ⇇ "§\\n"(i64_oob ↦ list<u64> ⊥ [9])
    let list<signed> signed_in_range ← [0, 42]
    let list<unsigned> unsigned_in_range ← [0, 42]
    let list<signed> signed_oob ← [1, -1]
    let list<unsigned> unsigned_oob ← [1, 9223372036854775808]
    console.out ⇇ "§\\n"(signed_in_range ↦ list<unsigned>)
    console.out ⇇ "§\\n"(unsigned_in_range ↦ list<signed>)
    console.out ⇇ "§\\n"(signed_oob ↦ list<unsigned> ⊥ [9])
    console.out ⇇ "§\\n"(unsigned_oob ↦ list<signed> ⊥ [-9])
    let list<b32> w32 ← |00 00 80 3f| ↦ list<b32> via le
    console.out ⇇ "§\\n"(w32 ↦ list<f32>)
    let list<b64> w64 ← |00 00 00 00 00 00 f0 3f| ↦ list<b64> via le
    console.out ⇇ "§\\n"(w64 ↦ list<f64>)
}
`,
    );
    assert.equal(
      sameWidthOut,
      [
        "[1, 127, 128, 255]",
        "[1, 127, -128, -1]",
        "[0x01, 0x7f, 0x80, 0xff]",
        "[0x01, 0x7f, 0x80, 0xff]",
        "[258, -2]",
        "[258, 65534]",
        "[0, 32767]",
        "[0, 32767]",
        "[-9]",
        "[-9]",
        "[9]",
        "[9]",
        "[0, 9223372036854775807]",
        "[0, 42]",
        "[-9]",
        "[9]",
        "[0, 42]",
        "[0, 42]",
        "[9]",
        "[-9]",
        "[1.0]",
        "[1.0]",
        "",
      ].join("\n"),
    );

    // 1b. Unhandled out-of-range hint-free integer list conversions trap.
    expectTrap(
      tmpDir,
      "u16_to_i16_oob_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<u16> xs ← [0, 32768]
    console.out ⇇ "§\\n"(xs ↦ list<i16>)
}
`,
    );

    expectTrap(
      tmpDir,
      "i16_to_u16_oob_trap",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<i16> xs ← [0, -1]
    console.out ⇇ "§\\n"(xs ↦ list<u16>)
}
`,
    );

    // 2. Width-changing endian pack/unpack across b8/u16/i16/u32/i32/u64/i64/b16/b32/b64/f32/f64.
    const endianOut = runFaber(
      tmpDir,
      "endian_bulk",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<b8> raw ← |01 02 03 04 05 06 07 08|
    let list<u16> u16le ← raw ↦ list<u16> via le
    let list<u16> u16be ← raw ↦ list<u16> via be
    console.out ⇇ "§\\n"(u16le)
    console.out ⇇ "§\\n"(u16be)
    console.out ⇇ "§\\n"(u16le ↦ list<b8> via le)
    console.out ⇇ "§\\n"(u16le ↦ list<b8> via be)
    console.out ⇇ "§\\n"(raw ↦ list<b16> via be)
    let list<b16> b16be ← raw ↦ list<b16> via be
    console.out ⇇ "§\\n"(b16be ↦ list<b32> via be)
    console.out ⇇ "§\\n"(b16be ↦ list<b32> via le)
    console.out ⇇ "§\\n"(raw ↦ list<u64> via le)
    console.out ⇇ "§\\n"(raw ↦ list<i64> via be)
    let list<b8> f32_bytes ← |01 00 c0 7f 00 00 00 80 01 00 00 00 00 00 80 ff|
    let list<f32> fs ← f32_bytes ↦ list<f32> via le
    console.out ⇇ "§\\n"(fs.length())
    console.out ⇇ "§\\n"((fs ↦ list<b8> via le) ≡ f32_bytes)
    let list<b8> f64_bytes ← |01 00 00 00 00 00 f8 7f 00 00 00 00 00 00 00 80 00 00 00 00 00 00 f0 ff|
    let list<f64> ds ← f64_bytes ↦ list<f64> via le
    console.out ⇇ "§\\n"(ds.length())
    console.out ⇇ "§\\n"((ds ↦ list<b8> via le) ≡ f64_bytes)
    console.out ⇇ "§\\n"(|01 02 03| ↦ list<u16> via le ⊥ [])
    console.out ⇇ "§\\n"(|01 02 03 04 05| ↦ list<u32> via be ⊥ [99])
    console.out ⇇ "§\\n"(|| ↦ list<u16> via le ⊥ [7])
    let list<u16> one_u16 ← [513]
    let list<b8, [2]> bnd_bytes_ok ← (one_u16 ↦ list<b8> via le) ↦ list<b8, [2]>
    console.out ⇇ "§\\n"(bnd_bytes_ok)
    let list<u16> two_u16 ← [513, 1027]
    let list<b8> four_b ← two_u16 ↦ list<b8> via le
    let list<b8, [2]> fb_b ← |aa bb| ↦ list<b8, [2]>
    console.out ⇇ "§\\n"(four_b ↦ list<b8, [2]> ⊥ fb_b)
}
`,
    );
    assert.equal(
      endianOut,
      [
        "[513, 1027, 1541, 2055]",
        "[258, 772, 1286, 1800]",
        "[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]",
        "[0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07]",
        "[0x0102, 0x0304, 0x0506, 0x0708]",
        "[0x01020304, 0x05060708]",
        "[0x03040102, 0x07080506]",
        "[578437695752307201]",
        "[72623859790382856]",
        "4",
        "true",
        "3",
        "true",
        "[]",
        "[99]",
        "[]",
        "[0x01, 0x02]",
        "[0xaa, 0xbb]",
        "",
      ].join("\n"),
    );

    // 3. Uncalled generic functions, structs, enums, and methods are skipped cleanly.
    const genericsOut = runFaber(
      tmpDir,
      "uncalled_generics",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn identitas<T>(T value) → T {
    return value
}

class Box<T> {
    let T item
}

class Concrete {
    let signed n

    fn get_n() → signed {
        return self.n
    }

    fn echo<T>(T x) → T {
        return x
    }
}

main {
    let Concrete c ← Concrete { n = 42 }
    console.out ⇇ "§\\n"(c.get_n())
}
`,
    );
    assert.equal(genericsOut, "42\n");

    // 4. Called generic function still cleanly refuses with `*_not_yet`.
    expectRefusal(
      tmpDir,
      "called_generic_fn",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn identitas<T>(T value) → T {
    return value
}

main {
    console.out ⇇ "§\\n"(identitas<signed>(7))
}
`,
      "wasm_unsupported_generic_not_yet",
    );

    // 5. Called generic method on concrete struct still cleanly refuses with `*_not_yet`.
    expectRefusal(
      tmpDir,
      "called_generic_method",
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Concrete {
    let signed n

    fn echo<T>(T x) → T {
        return x
    }
}

main {
    let Concrete c ← Concrete { n = 1 }
    console.out ⇇ "§\\n"(c.echo<signed>(9))
}
`,
      "wasm_unsupported_generic_not_yet",
    );

    // Applied types in signatures and explicit ascriptions use the generic refusal.
    expectRefusal(
      tmpDir,
      "applied_parameter",
      `+++ toml
locale = "en"

+++ faber
class Box<T> {
    let T item
}

fn take(Box<signed> x) → signed {
    return 1
}

main {}
`,
      "wasm_unsupported_generic_not_yet",
    );

    expectRefusal(
      tmpDir,
      "applied_ascription",
      `+++ toml
locale = "en"

+++ faber
class Box<T> {
    let T item
}

main {
    let _ x ← (_ { item ← 1 } ∷ Box<signed>)
}
`,
      "wasm_unsupported_generic_not_yet",
    );

    console.log("[PASS] bulk bits/endian/float conversions and uncalled generic skipping tests passed");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
