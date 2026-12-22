// Run: node --test runtime/typescript/leaf/process.test.ts   (Node 24+ strips types)
//
// The `processus:*` routes keep the Rust and Go leaf semantics: env records,
// cwd/chdir, pid and argv; capture and exec; and the spawned-child handles,
// which block the main thread while a worker thread owns the child table.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { routeHandler } from "./index.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string; path: string; message: string } };

function serve(route: string, opener?: unknown): Outcome {
  const handler = routeHandler(route);
  assert.ok(handler !== undefined, `${route} must have a handler`);
  return handler.run(opener) as Outcome;
}

function value(route: string, opener?: unknown): unknown {
  const outcome = serve(route, opener);
  assert.ok(outcome.ok, `${route} faulted`);
  return outcome.value;
}

function failure(route: string, opener?: unknown): { kind: string; path: string; message: string } {
  const outcome = serve(route, opener);
  assert.equal(outcome.ok, false, `${route} must fault`);
  return (outcome as { ok: false; error: { kind: string; path: string; message: string } }).error;
}

function kind(route: string, opener?: unknown): string {
  return failure(route, opener).kind;
}

test("runtime typechecks without Node ambient types", () => {
  const dir = mkdtempSync(join(tmpdir(), "faber-runtime-tsc-"));
  try {
    const config = join(dir, "tsconfig.json");
    writeFileSync(config, JSON.stringify({
      extends: fileURLToPath(new URL("../tsconfig.json", import.meta.url)),
      compilerOptions: { types: [], noEmit: true },
    }));
    const result = spawnSync("tsc", ["-p", config], { encoding: "utf8" });
    assert.equal(result.status, 0, `${result.error ?? ""}\n${result.stdout}\n${result.stderr}`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("all twelve process routes are registered", () => {
  for (const route of [
    "processus:lege",
    "processus:sedes",
    "processus:muta",
    "processus:identitas",
    "processus:argumenta",
    "processus:genera",
    "processus:dimitte",
    "processus:captura",
    "processus:exsequi",
    "processus:exsequetur",
    "processus:exspecta",
    "processus:neca",
  ]) {
    assert.ok(routeHandler(route) !== undefined, `${route} is not registered`);
  }
});

test("lege distinguishes set, set-empty and unset names", () => {
  const name = "FABER_LEAF_PROCESS_TS_58B2EABD";
  const empty = "FABER_LEAF_PROCESS_TS_EMPTY_58B2EABD";
  const unset = "FABER_LEAF_PROCESS_TS_UNSET_58B2EABD";
  process.env[name] = "salve-processus";
  process.env[empty] = "";
  delete process.env[unset];

  assert.deepEqual(value("processus:lege", name), { present: true, value: "salve-processus" });
  assert.deepEqual(value("processus:lege", empty), { present: true, value: "" });
  assert.deepEqual(value("processus:lege", unset), { present: false, value: "" });
});

test("sedes is the process working directory", () => {
  assert.equal(value("processus:sedes"), process.cwd());
});

test("identitas is the process id", () => {
  assert.equal(BigInt(value("processus:identitas") as number), BigInt(process.pid));
});

test("argumenta is argv after the launcher script", () => {
  assert.deepEqual(value("processus:argumenta"), process.argv.slice(2));
});

test("muta changes the directory and reports the resolved seat", () => {
  const previous = process.cwd();
  const dir = mkdtempSync(join(tmpdir(), "faber-leaf-process-"));
  try {
    assert.equal(value("processus:muta", dir), undefined);
    assert.equal(realpathSync(value("processus:sedes") as string), realpathSync(dir));
  } finally {
    process.chdir(previous);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("chdir to a missing path is NotFound with the argument and no Node text", () => {
  const dir = mkdtempSync(join(tmpdir(), "faber-leaf-process-"));
  const missing = join(dir, "absent");
  try {
    const fault = failure("processus:muta", missing);
    assert.equal(fault.kind, "NotFound");
    assert.equal(fault.path, missing);
    assert.equal(fault.message, "NotFound");
    assert.ok(!fault.message.includes("ENOENT"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("captura reports node output and a non-zero exit as data", () => {
  const result = value("processus:captura", [
    "node",
    "-e",
    "process.stdout.write('out'); process.stderr.write('err'); process.exit(9)",
  ]) as { status: unknown; stdout: unknown; stderr: unknown };
  assert.equal(BigInt(result.status as number), 9n);
  assert.equal(result.stdout, "out");
  assert.equal(result.stderr, "err");

  const ok = value("processus:captura", ["printf", "proof-ok"]) as {
    status: unknown;
    stdout: unknown;
  };
  assert.equal(BigInt(ok.status as number), 0n);
  assert.equal(ok.stdout, "proof-ok");
});

test("captura accepts one intact argv list as well as flattened positions", () => {
  const result = value("processus:captura", [["printf", "nested-ok"]]) as { stdout: unknown };
  assert.equal(result.stdout, "nested-ok");
});

test("captura decodes malformed UTF-8 lossily", () => {
  const result = value("processus:captura", [
    "sh",
    "-c",
    "printf '\\377A\\342\\202B\\303\\251'; printf '\\376C\\342\\202D\\303\\251' >&2",
  ]) as { stdout: unknown; stderr: unknown };
  assert.equal(result.stdout, "\uFFFDA\uFFFDB\u00e9");
  assert.equal(result.stderr, "\uFFFDC\uFFFDD\u00e9");
});

test("captura of a missing executable is NotFound with its path", () => {
  const missing = join(tmpdir(), "faber-missing-process-command-58b2eabd");
  const fault = failure("processus:captura", [missing]);
  assert.equal(fault.kind, "NotFound");
  assert.equal(fault.path, missing);
});

test("captura rejects an empty argv", () => {
  assert.equal(kind("processus:captura", []), "InvalidArgument");
  assert.equal(kind("processus:captura", [""]), "InvalidArgument");
});

test("exsequi and exsequetur report shell stdout and fault on a non-zero exit", () => {
  for (const route of ["processus:exsequi", "processus:exsequetur"]) {
    assert.equal(value(route, "printf proof-ok"), "proof-ok");
  }
  const fault = failure("processus:exsequi", "exit 3");
  assert.equal(fault.kind, "Io");
  assert.equal(fault.path, "exit 3");
  assert.equal(kind("processus:exsequi", ""), "InvalidArgument");
  assert.equal(kind("processus:exsequetur"), "InvalidArgument");
});

test("exsequi decodes malformed UTF-8 lossily", () => {
  assert.equal(value("processus:exsequi", "printf '\\377A\\342\\202B\\303\\251'"), "\uFFFDA\uFFFDB\u00e9");
});

test("genera then exspecta returns the exit code and consumes the handle", () => {
  const pid = value("processus:genera", ["node", "-e", "process.exit(3)"]);
  assert.ok(BigInt(pid as number) > 0n, "genera must answer a positive pid");
  assert.equal(BigInt(value("processus:exspecta", pid) as number), 3n);
  assert.equal(kind("processus:exspecta", pid), "InvalidArgument");
});

test("neca kills a tracked child and exspecta reports the signal exit", () => {
  const pid = value("processus:genera", ["node", "-e", "setTimeout(() => {}, 30000)"]);
  assert.ok(BigInt(pid as number) > 0n, "genera must answer a positive pid");
  assert.equal(value("processus:neca", pid), undefined);
  const started = performance.now();
  assert.equal(BigInt(value("processus:exspecta", pid) as number), -1n);
  assert.ok(performance.now() - started < 5000, "exspecta after neca must return promptly");
});

test("neca and exspecta reject an unknown pid", () => {
  assert.equal(kind("processus:neca", 987654), "InvalidArgument");
  assert.equal(kind("processus:exspecta", 987654), "InvalidArgument");
});

test("dimitte answers an untracked positive pid", () => {
  const pid = value("processus:dimitte", ["node", "-e", ""]);
  assert.ok(BigInt(pid as number) > 0n, "dimitte must answer a positive pid");
});

test("handle routes reject an empty argv", () => {
  assert.equal(kind("processus:genera"), "InvalidArgument");
  assert.equal(kind("processus:genera", [""]), "InvalidArgument");
  assert.equal(kind("processus:dimitte", [""]), "InvalidArgument");
});

test("no-argument routes reject extra arguments", () => {
  for (const route of ["processus:sedes", "processus:identitas", "processus:argumenta"]) {
    assert.equal(kind(route, "extra"), "InvalidArgument");
  }
});

test("text routes reject a missing or non-text argument", () => {
  for (const route of ["processus:lege", "processus:muta"]) {
    for (const opener of [undefined, 7]) {
      const fault = failure(route, opener);
      assert.equal(fault.kind, "InvalidArgument");
      assert.equal(fault.path, "");
    }
  }
});

test("captura options pipe stdin and apply cwd, env, a deadline and raw bytes", () => {
  const name = "FABER_LEAF_PROCESS_TS_OPTIONS_58B2EABD";
  const dir = mkdtempSync(join(tmpdir(), "faber-leaf-process-"));
  try {
    const run = (source: string, options: unknown[]) =>
      value("processus:captura", [["node", "-e", source], options]) as {
        status: unknown;
        stdout: unknown;
        stderr: unknown;
      };
    const read =
      `process.stdout.write(require("node:fs").readFileSync(0, "utf8") + "-" + process.env.${name}` +
      ' + ":" + (process.cwd().length > 0))';

    const piped = run(read, ["piped", dir, { [name]: "envd" }, -1, false]);
    assert.equal(BigInt(piped.status as number), 0n);
    assert.equal(piped.stdout, "piped-envd:true");

    const here = run("process.stdout.write(process.cwd())", ["", dir, {}, -1, false]);
    assert.equal(realpathSync(here.stdout as string), realpathSync(dir));

    const raw = run("process.stdout.write(Buffer.from([255, 65]))", ["", "", {}, -1, true]);
    assert.deepEqual(raw.stdout, Uint8Array.from([255, 65]));
    assert.deepEqual(raw.stderr, Uint8Array.from([]));

    const started = performance.now();
    const killed = run("setTimeout(() => {}, 30000)", ["", "", {}, 100, false]);
    assert.notEqual(BigInt(killed.status as number), 0n);
    assert.ok(performance.now() - started < 10000, "a deadline must kill the child");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("captura rejects a wrong options shape as InvalidArgument", () => {
  const good = ["", "", {}, -1, false];
  const wrong: Array<[string, unknown[]]> = [
    ["empty", []],
    ["four", good.slice(0, 4)],
    ["six", [...good, false]],
    ["stdin", [7, "", {}, -1, false]],
    ["cwd", ["", 7, {}, -1, false]],
    ["env text", ["", "", "A=B", -1, false]],
    ["env list", ["", "", ["A=B"], -1, false]],
    ["env value", ["", "", { A: 7 }, -1, false]],
    ["env map value", ["", "", new Map([["A", 7]]), -1, false]],
    ["timeout", ["", "", {}, "1000", false]],
    ["timeout below -1", ["", "", {}, -2, false]],
    ["raw", ["", "", {}, -1, "yes"]],
    ["raw int", ["", "", {}, -1, 1]],
  ];
  for (const [label, options] of wrong) {
    assert.equal(kind("processus:captura", [["true"], options]), "InvalidArgument", label);
  }
});

test("genera options apply cwd, env and a new process group, and the child is reapable", () => {
  const name = "FABER_LEAF_PROCESS_TS_SPAWN_58B2EABD";
  const dir = mkdtempSync(join(tmpdir(), "faber-leaf-process-"));
  const previous = process.cwd();
  try {
    const source =
      `require("node:fs").writeFileSync("spawned", process.env.${name}); process.exit(4)`;
    const pid = value("processus:genera", [
      ["node", "-e", source],
      [dir, { [name]: "spawned" }, true],
    ]);
    assert.ok(BigInt(pid as number) > 0n, "genera must answer a positive pid");
    assert.equal(BigInt(value("processus:exspecta", pid) as number), 4n);
    assert.equal(readFileSync(join(dir, "spawned"), "utf8"), "spawned");
  } finally {
    process.chdir(previous);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("genera rejects a wrong options shape as InvalidArgument", () => {
  const wrong: Array<[string, unknown[]]> = [
    ["empty", []],
    ["two", ["", {}]],
    ["four", ["", {}, false, false]],
    ["cwd", [7, {}, false]],
    ["env text", ["", "A=B", false]],
    ["env list", ["", [], false]],
    ["env value", ["", { A: 7 }, false]],
    ["env map value", ["", new Map([["A", 7]]), false]],
    ["group", ["", {}, 1]],
  ];
  for (const [label, options] of wrong) {
    assert.equal(kind("processus:genera", [["true"], options]), "InvalidArgument", label);
  }
});
