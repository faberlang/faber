// Standalone tests for Wave 5 PR 1 in `faber-emit-wasm`:
//   1. CLI parsing via `core.mjs` / `host.mjs`: `@ cli`, options, flags, `--`,
//      operands, `list<b8>` bytes operand, rest operands, defaults, error exit 64/2,
//      mounted `@ commands` + aliases, `--help`/`--version`, and raw `argumenta`
//   2. `main exit <expr>` (`0`, `255`, `-1` trap 70, `256` trap 70, wide `i64::MAX + 1` trap 70)
//   3. `bytes_to_scalar` exact byte-length enforcement (`endian-recovery-scope`)
//   4. Unsigned `u64` array display (`arr:u64`)
//   5. Genus ↔ anonymous `record` name-based field conversion & collection independence
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { instantiateFaber } from "../runtime/core.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EMITTER_DIR = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(EMITTER_DIR, "..", "..");
const HOST_MJS = path.join(EMITTER_DIR, "runtime", "host.mjs");
const EMITTER_BIN = path.join(EMITTER_DIR, "target", "faber", "clif", "faber-emit-wasm");
const FABER_BIN = process.env.FABER || path.join(REPO_ROOT, "target", "release", "faber");

// ---------------------------------------------------------------------------
// 1. Direct `core.mjs` unit tests (no toolchain required)
// ---------------------------------------------------------------------------
function encodeUleb128(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function encodeStr(s) {
  const bytes = Array.from(Buffer.from(s, "utf8"));
  return [...encodeUleb128(bytes.length), ...bytes];
}

function section(id, body) {
  return [id, ...encodeUleb128(body.length), ...body];
}

function buildCliUnitHarnessWasm() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const types = [
    [[I64, I32], []], // 0: set_exit_code(i64, i32)
    [[], [I32]], // 1: cli_argv() -> i32
    [[I32], [I32]], // 2: cli_parse(i32) -> i32 / cli_has(i32) -> i32 / cli_get_ptr(i32) -> i32
    [[I32], [I64]], // 3: cli_get_i64(i32) -> i64
    [[I32, I32, I32, I32, I32, I32], [I64]], // 4: bytes_to_scalar
    [[I32], [I32]], // 5: array_new
    [[I32, I64], [I32]], // 6: array_push
    [[I64, I32], [I32]], // 7: display_desc
    [[I64], [I64]], // 8: wide_int
  ];
  const imports = [
    ["__faber_rt_v1_set_exit_code", 0],
    ["__faber_rt_v1_cli_argv", 1],
    ["__faber_rt_v1_cli_parse", 2],
    ["__faber_rt_v1_cli_has", 2],
    ["__faber_rt_v1_cli_get_i64", 3],
    ["__faber_rt_v1_cli_get_ptr", 2],
    ["__faber_rt_v1_bytes_to_scalar", 4],
    ["__faber_rt_v1_array_new", 5],
    ["__faber_rt_v1_array_push", 6],
    ["__faber_rt_v1_display_desc", 7],
    ["__faber_rt_v1_wide_int", 8],
  ];
  const typeBody = [
    ...encodeUleb128(types.length),
    ...types.flatMap(([ps, rs]) => [0x60, ...encodeUleb128(ps.length), ...ps, ...encodeUleb128(rs.length), ...rs]),
  ];
  const importBody = [
    ...encodeUleb128(imports.length),
    ...imports.flatMap(([name, ti]) => [...encodeStr("faber_rt_v1"), ...encodeStr(name), 0x00, ...encodeUleb128(ti)]),
  ];
  const exportNames = [
    "set_exit_code", "cli_argv", "cli_parse", "cli_has", "cli_get_i64", "cli_get_ptr",
    "bytes_to_scalar", "array_new", "array_push", "display_desc", "wide_int",
  ];
  const exportBody = [
    ...encodeUleb128(exportNames.length + 1),
    ...encodeStr("memory"), 0x02, 0x00,
    ...exportNames.flatMap((n, i) => [...encodeStr(n), 0x00, ...encodeUleb128(i)]),
  ];
  const memBody = [0x01, 0x00, 0x01];
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, typeBody),
    ...section(2, importBody),
    ...section(5, memBody),
    ...section(7, exportBody),
  ]);
}

const wasmBytes = buildCliUnitHarnessWasm();

// 1a. Raw argv preserves order and never prepends program name
{
  const inst = instantiateFaber(wasmBytes, { argv: ["alpha", "beta"] });
  const listH = inst.exports.cli_argv();
  const obj = inst.handles.get(listH);
  assert.equal(obj.kind, "array");
  assert.deepEqual(obj.items.map((h) => inst.texts.read(Number(h))), ["alpha", "beta"]);
}

// 1b. Exit code bounds (0, 255, -1, 256, wide)
{
  const inst = instantiateFaber(wasmBytes, {});
  inst.exports.set_exit_code(0n, 0);
  assert.equal(inst.getExitCode(), 0);
  inst.exports.set_exit_code(255n, 0);
  assert.equal(inst.getExitCode(), 255);
  assert.throws(
    () => inst.exports.set_exit_code(-1n, 0),
    (e) => e.faberExitCode === 70 && e.faberStderr.includes("main exit code outside 0..255"),
  );
  assert.throws(
    () => inst.exports.set_exit_code(256n, 0),
    (e) => e.faberExitCode === 70 && e.faberStderr.includes("main exit code outside 0..255"),
  );
  const wide255 = inst.exports.wide_int(255n);
  inst.exports.set_exit_code(wide255, 1);
  assert.equal(inst.getExitCode(), 255);
  const wideNeg = inst.exports.wide_int(-1n);
  assert.throws(
    () => inst.exports.set_exit_code(wideNeg, 1),
    (e) => e.faberExitCode === 70 && e.faberStderr.includes("main exit code outside 0..255"),
  );
}

// 1c. bytes_to_scalar rejects slices longer than target byte width
{
  const inst = instantiateFaber(wasmBytes, {});
  const arrH = inst.exports.array_new(1);
  inst.exports.array_push(arrH, 1n);
  inst.exports.array_push(arrH, 2n);
  inst.exports.array_push(arrH, 3n);
  assert.throws(
    () => inst.exports.bytes_to_scalar(arrH, 16, 0, 0, 0, 0),
    (e) => e.faberExitCode === 65 && /length mismatch/i.test(e.message),
  );
  const twoH = inst.exports.array_new(1);
  inst.exports.array_push(twoH, 0x01n);
  inst.exports.array_push(twoH, 0x02n);
  assert.equal(inst.exports.bytes_to_scalar(twoH, 16, 0, 0, 0, 0), 0x0201n);
}

// 1d. Unsigned u64 array display
{
  const inst = instantiateFaber(wasmBytes, {});
  const arrH = inst.exports.array_new(1);
  inst.exports.array_push(arrH, BigInt.asIntN(64, 9223372036854775808n));
  const txtH = inst.exports.display_desc(BigInt(arrH), inst.texts.intern("arr:u64"));
  assert.equal(inst.texts.read(txtH), "[9223372036854775808]");
}

// 1e. CLI parser: options, flags, --, bytes operand, rest operands, defaults, errors, mounted aliases, help/version
{
  const singleSpec = JSON.stringify({
    name: "tool",
    version: "1.2.3",
    summary: "Demo tool",
    sharedOptions: [],
    sharedOperands: [],
    rootOptions: [
      { binding: "verbose", kind: "bool", short: "v", long: "verbose", desc: "Verbose", default: { t: "bool", v: false }, flag: true },
      { binding: "name", kind: "text", short: "n", long: "name", desc: "Name", default: null, flag: false },
      { binding: "count", kind: "int", short: "c", long: "count", desc: "Count", default: { t: "int", v: "4" }, flag: false },
    ],
    rootOperands: [
      { binding: "raw", kind: "bytes", rest: false, desc: "Bytes", default: null },
      { binding: "extra", kind: "text", rest: true, desc: "Extra", default: null },
    ],
    commands: [],
  });

  // happy path with inline option, negative int, bytes, and rest
  const inst = instantiateFaber(wasmBytes, { argv: ["-v", "--name=Ada", "--count", "-7", "Az", "one", "two"] });
  assert.equal(inst.exports.cli_parse(inst.texts.intern(singleSpec)), -1);
  assert.equal(inst.exports.cli_get_ptr(inst.texts.intern("verbose")), 1);
  assert.equal(inst.texts.read(inst.exports.cli_get_ptr(inst.texts.intern("name"))), "Ada");
  assert.equal(inst.exports.cli_get_i64(inst.texts.intern("count")), -7n);
  const rawBytes = inst.handles.get(inst.exports.cli_get_ptr(inst.texts.intern("raw")));
  assert.deepEqual(rawBytes.items, [65n, 122n]);
  const extra = inst.handles.get(inst.exports.cli_get_ptr(inst.texts.intern("extra")));
  assert.deepEqual(extra.items.map((h) => inst.texts.read(Number(h))), ["one", "two"]);

  // missing value for --name -> exit 2
  const bad1 = instantiateFaber(wasmBytes, { argv: ["--name"] });
  assert.throws(
    () => bad1.exports.cli_parse(bad1.texts.intern(singleSpec)),
    (e) => e.faberExitCode === 2 && e.faberStderr.includes("missing value for --name") && e.faberStderr.includes("Usage: tool"),
  );

  // non-numeric integer option -> exit 2 with canonical `signatus` wording
  const badInt = instantiateFaber(wasmBytes, { argv: ["--count", "not-a-number"] });
  assert.throws(
    () => badInt.exports.cli_parse(badInt.texts.intern(singleSpec)),
    (e) => e.faberExitCode === 2 && e.faberStderr.includes("invalid signatus value 'not-a-number' for option 'count'"),
  );

  // --version -> stdout + exit 0
  let out = "";
  const ver = instantiateFaber(wasmBytes, { argv: ["--version"], onStdout: (s) => { out += s; } });
  assert.throws(
    () => ver.exports.cli_parse(ver.texts.intern(singleSpec)),
    (e) => e.faberExitCode === 0,
  );
  assert.equal(out, "1.2.3\n");

  // --help -> Operands rows append ... for rest operands and leave non-rest bare
  let helpOut = "";
  const help = instantiateFaber(wasmBytes, { argv: ["--help"], onStdout: (s) => { helpOut += s; } });
  assert.throws(
    () => help.exports.cli_parse(help.texts.intern(singleSpec)),
    (e) => e.faberExitCode === 0,
  );
  assert.ok(helpOut.includes("Usage: tool [OPTIONS] <raw> [extra...]\n"), helpOut);
  assert.ok(helpOut.includes("  raw                     Bytes\n"), helpOut);
  assert.ok(helpOut.includes("  extra...                Extra\n"), helpOut);

  // --help -> list-shaped operand kinds also show ... in Operands rows (usageLine stays unchanged)
  const listOpsSpec = JSON.stringify({
    name: "listtool",
    version: null,
    summary: null,
    sharedOptions: [],
    sharedOperands: [],
    rootOptions: [],
    rootOperands: [
      { binding: "single", kind: "text", rest: false, desc: "One", default: null },
      { binding: "nums", kind: "int-list", rest: false, desc: "Nums", default: null },
      { binding: "tags", kind: "text-list", rest: false, desc: "Tags", default: null },
      { binding: "blobs", kind: "bytes-list", rest: false, desc: "Blobs", default: null },
    ],
    commands: [],
  });
  let listHelpOut = "";
  const listHelp = instantiateFaber(wasmBytes, { argv: ["-h"], onStdout: (s) => { listHelpOut += s; } });
  assert.throws(
    () => listHelp.exports.cli_parse(listHelp.texts.intern(listOpsSpec)),
    (e) => e.faberExitCode === 0,
  );
  assert.ok(listHelpOut.includes("  single                  One\n"), listHelpOut);
  assert.ok(listHelpOut.includes("  nums...                 Nums\n"), listHelpOut);
  assert.ok(listHelpOut.includes("  tags...                 Tags\n"), listHelpOut);
  assert.ok(listHelpOut.includes("  blobs...                Blobs\n"), listHelpOut);

  // mounted command alias + global flag + -- ending global options
  const mountedSpec = JSON.stringify({
    name: "tool",
    version: null,
    summary: null,
    sharedOptions: [
      { binding: "verbose", kind: "bool", short: "v", long: "verbose", desc: null, default: { t: "bool", v: false }, flag: true },
    ],
    sharedOperands: [],
    rootOptions: [],
    rootOperands: [],
    commands: [
      {
        path: ["jobs", "run"],
        aliases: ["jobs/start"],
        desc: "Run job",
        options: [],
        operands: [{ binding: "target", kind: "text", rest: false, desc: null, default: null }],
      },
    ],
  });
  const m1 = instantiateFaber(wasmBytes, { argv: ["--verbose", "--", "jobs", "start", "--", "-x"] });
  assert.equal(m1.exports.cli_parse(m1.texts.intern(mountedSpec)), 0);
  assert.equal(m1.exports.cli_get_ptr(m1.texts.intern("verbose")), 1);
  assert.equal(m1.texts.read(m1.exports.cli_get_ptr(m1.texts.intern("target"))), "-x");

  // mounted unknown command -> exit 64
  const mBad = instantiateFaber(wasmBytes, { argv: ["jobs", "nope"] });
  assert.throws(
    () => mBad.exports.cli_parse(mBad.texts.intern(mountedSpec)),
    (e) => e.faberExitCode === 64 && e.faberStderr.includes("unknown command 'jobs nope'"),
  );
}

// ---------------------------------------------------------------------------
// 2. End-to-end `faber build -t wasm` + `node host.mjs` tests (when built)
// ---------------------------------------------------------------------------
if (fs.existsSync(EMITTER_BIN) && fs.existsSync(FABER_BIN)) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-cli-test-"));
  const env = { ...process.env, PATH: `${path.dirname(EMITTER_BIN)}:${process.env.PATH}` };
  const corpusRoot = path.join(REPO_ROOT, "corpus");

  const runCase = (relPath, args, expectedExit, expectedOut, expectedErrContains = "") => {
    const outDir = path.join(tmp, relPath.replace(/[^a-zA-Z0-9_-]/g, "_"));
    const build = spawnSync(FABER_BIN, ["build", "-t", "wasm", "--out-dir", outDir, path.join(corpusRoot, relPath)], {
      env,
      encoding: "utf8",
    });
    assert.equal(build.status, 0, `build failed for ${relPath}: ${build.stderr}`);
    const wasmFile = fs.readdirSync(outDir).find((f) => f.endsWith(".wasm"));
    assert.ok(wasmFile, `no .wasm output for ${relPath}`);
    const run = spawnSync(process.execPath, [HOST_MJS, path.join(outDir, wasmFile), ...args], {
      env,
      encoding: "utf8",
    });
    if (expectedExit === "nonzero") {
      assert.notEqual(run.status, 0, `expected nonzero exit for ${relPath}`);
    } else {
      assert.equal(run.status, expectedExit, `exit mismatch for ${relPath}: got ${run.status}, stderr=${run.stderr}`);
    }
    if (expectedOut !== null) {
      assert.equal(run.stdout, expectedOut, `stdout mismatch for ${relPath}`);
    }
    if (expectedErrContains) {
      assert.ok(run.stderr.includes(expectedErrContains), `stderr missing ${expectedErrContains} for ${relPath}: ${run.stderr}`);
    }
  };

  try {
    runCase("product/cli-mounted-command-runs", ["jobs", "run"], 0, "running\n");
    runCase("product/cli-mounted-command-alias", ["jobs", "start", "Ian"], 0, "Ian\n");
    runCase("product/cli-mounted-double-dash-ends-global-options", ["--verbose", "--", "jobs", "run", "Ian"], 0, "Ian\n");
    runCase("product/cli-mounted-rest-integer-operand", ["jobs", "sum", "3", "5", "8"], 0, "3\n");
    runCase("behavior/cli-args/a-bytes-operand-is-the-argument-as-utf8-bytes/main.fab", ["Az"], 0, "2\n");
    runCase("behavior/cli-args/a-long-value-option-with-no-value-is-refused/main.fab", ["--name"], "nonzero", null, "missing value for --name");
    runCase("reference/existing-home/argumenta/argumenta-raw-la.fab", ["a", "b"], 0, '["a", "b"]\n');
    runCase("reference/keyword/main/exit-code-255.fab", [], 255, "");
    runCase("behavior/entry-exit/computed-call-status-at-upper-bound/main.fab", [], 255, "before\n");
    runCase("behavior/entry-exit/computed-call-status-over-integer-carrier/main.fab", [], 70, "before\n", "main exit code outside 0..255");
    runCase("reference/conversio/bits/endian-recovery-scope.fab", [], 0, "9\n42\n9\ncaught-inline\ncaught\n");
    runCase("behavior/bounded-value/optional-record-genus-conversion-independence/main.fab", [], 0, "1\n2\n3\n2\n1\n2\ntrue\ntrue\ntrue\ntrue\n");

    // Optional integer CLI bindings (int ∪ none) must read via cli_get_i64, not cli_get_ptr.
    const optIntDir = path.join(tmp, "opt_int_cli");
    fs.mkdirSync(optIntDir, { recursive: true });
    const optIntFab = path.join(optIntDir, "main.fab");
    fs.writeFileSync(
      optIntFab,
      [
        "+++ toml",
        'locale = "en"',
        "",
        "+++ faber",
        'import from "norma:console"',
        "",
        '@ cli { name = "tool" }',
        '@ option { binding = limit, long = "limit", type = signed }',
        "@ operand { type = signed, binding = count }",
        "main args args {",
        '    console.out ⇇ "§\\n"(args.limit coalesce -99)',
        '    console.out ⇇ "§\\n"(args.count)',
        "}",
        "",
      ].join("\n"),
    );
    const optIntOutDir = path.join(tmp, "opt_int_cli_out");
    const optIntBuild = spawnSync(FABER_BIN, ["build", "-t", "wasm", "--out-dir", optIntOutDir, optIntFab], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntBuild.status, 0, `build failed for opt_int_cli: ${optIntBuild.stderr}`);
    const optIntWasm = fs.readdirSync(optIntOutDir).find((f) => f.endsWith(".wasm"));
    assert.ok(optIntWasm, "no .wasm output for opt_int_cli");
    const optIntPresent = spawnSync(process.execPath, [HOST_MJS, path.join(optIntOutDir, optIntWasm), "--limit", "42", "7"], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntPresent.status, 0, optIntPresent.stderr);
    assert.equal(optIntPresent.stdout, "42\n7\n");
    const optIntAbsent = spawnSync(process.execPath, [HOST_MJS, path.join(optIntOutDir, optIntWasm), "7"], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntAbsent.status, 0, optIntAbsent.stderr);
    assert.equal(optIntAbsent.stdout, "-99\n7\n");

    // Optional integer @ operand with default must also read via cli_get_i64.
    const optIntOpFab = path.join(optIntDir, "op_main.fab");
    fs.writeFileSync(
      optIntOpFab,
      [
        "+++ toml",
        'locale = "en"',
        "",
        "+++ faber",
        'import from "norma:console"',
        "",
        '@ cli { name = "tool" }',
        "@ operand { type = signed, binding = count, coalesce = 12 }",
        "main args args {",
        '    console.out ⇇ "§\\n"(args.count)',
        "}",
        "",
      ].join("\n"),
    );
    const optIntOpOutDir = path.join(tmp, "opt_int_op_out");
    const optIntOpBuild = spawnSync(FABER_BIN, ["build", "-t", "wasm", "--out-dir", optIntOpOutDir, optIntOpFab], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntOpBuild.status, 0, `build failed for opt_int_op: ${optIntOpBuild.stderr}`);
    const optIntOpWasm = fs.readdirSync(optIntOpOutDir).find((f) => f.endsWith(".wasm"));
    assert.ok(optIntOpWasm, "no .wasm output for opt_int_op");
    const optIntOpDef = spawnSync(process.execPath, [HOST_MJS, path.join(optIntOpOutDir, optIntOpWasm)], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntOpDef.status, 0, optIntOpDef.stderr);
    assert.equal(optIntOpDef.stdout, "12\n");
    const optIntOpGiven = spawnSync(process.execPath, [HOST_MJS, path.join(optIntOpOutDir, optIntOpWasm), "99"], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntOpGiven.status, 0, optIntOpGiven.stderr);
    assert.equal(optIntOpGiven.stdout, "99\n");

    // Optional integer @ option (explicit `int ∪ none`) tested for absent `none` formatting and present value.
    const optIntNoneFab = path.join(optIntDir, "none_main.fab");
    fs.writeFileSync(
      optIntNoneFab,
      [
        "+++ toml",
        'locale = "en"',
        "",
        "+++ faber",
        'import from "norma:console"',
        "",
        '@ cli { name = "tool" }',
        '@ option { binding = limit, long = "limit", type = signed }',
        "main args args {",
        '    console.out ⇇ "§\\n"(args.limit)',
        "}",
        "",
      ].join("\n"),
    );
    const optIntNoneOutDir = path.join(tmp, "opt_int_none_out");
    const optIntNoneBuild = spawnSync(FABER_BIN, ["build", "-t", "wasm", "--out-dir", optIntNoneOutDir, optIntNoneFab], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntNoneBuild.status, 0, `build failed for opt_int_none: ${optIntNoneBuild.stderr}`);
    const optIntNoneWasm = fs.readdirSync(optIntNoneOutDir).find((f) => f.endsWith(".wasm"));
    assert.ok(optIntNoneWasm, "no .wasm output for opt_int_none");
    const optIntNoneRes = spawnSync(process.execPath, [HOST_MJS, path.join(optIntNoneOutDir, optIntNoneWasm)], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntNoneRes.status, 0, optIntNoneRes.stderr);
    assert.equal(optIntNoneRes.stdout, "none\n");
    const optIntValRes = spawnSync(process.execPath, [HOST_MJS, path.join(optIntNoneOutDir, optIntNoneWasm), "--limit", "42"], {
      env,
      encoding: "utf8",
    });
    assert.equal(optIntValRes.status, 0, optIntValRes.stderr);
    assert.equal(optIntValRes.stdout, "42\n");
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

console.log("[PASS] cli_and_exit_test.mjs");
