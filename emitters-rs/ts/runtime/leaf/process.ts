/**
 * Process context, command capture, and spawned-child handles for the
 * `processus:*` routes on Node.
 *
 * Port of `runtime/go/leaf_process.go` and the shared Rust leaf
 * (`crates/faber-leaf/src/process.rs`): `lege` reads an environment variable
 * as `{present, value}`, `sedes`/`muta` read and change the working directory,
 * `identitas` is the process id, and `argumenta` is the program argv after the
 * launcher. `captura` runs an argv vector without a shell and reports
 * `{status, stdout, stderr}`; a non-zero status is data. A trailing options
 * list (`[stdin, cwd, env, timeout_ms, raw]` for `captura`, `[cwd, env,
 * new_process_group]` for `genera`) pipes stdin, sets the working directory,
 * applies environment overrides, bounds the capture, and returns raw bytes.
 * `exsequi` and
 * `exsequetur` run `sh -c` and report stdout, with a non-zero status as an Io
 * fault carrying the command.
 *
 * The handle routes cross a dedicated `node:worker_threads` worker that owns
 * the child table: `genera` spawns with inherited stdio and answers the pid,
 * `exspecta` removes and waits for it, `neca` sends SIGKILL and keeps it for
 * the wait, and `dimitte` spawns a null-stdio child, unrefs it, and drops the
 * handle. Each reply is made synchronously on the main thread with
 * `Atomics.wait`; the worker posts the answer and notifies the shared slot.
 */
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { spawnSync } from "node:child_process";
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { MessageChannel, Worker, receiveMessageOnPort } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { faultFromNode, invalidArgument, leafFault, type LeafErrorKind } from "./wire.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafInt, leafNoArgs, type LeafFamily } from "./index.ts";

/** The Node host object, looked up at call time so a test can interpose one. */
function host(): any {
  return (globalThis as any).process;
}

/** Route table for this family. */
export const processRoutes: LeafFamily = {
  "processus:lege": { reply: true, run: (args) => readEnv(args) },
  "processus:sedes": { reply: true, run: (args) => cwd(args) },
  "processus:muta": { reply: false, run: (args) => chdir(args) },
  "processus:identitas": { reply: true, run: (args) => pid(args) },
  "processus:argumenta": { reply: true, run: (args) => argv(args) },
  "processus:genera": { reply: true, run: (args) => spawnChild(args) },
  "processus:dimitte": { reply: true, run: (args) => detachChild(args) },
  "processus:captura": { reply: true, run: (args) => capture(args) },
  "processus:exsequi": { reply: true, run: (args) => exec(args) },
  "processus:exsequetur": { reply: true, run: (args) => exec(args) },
  "processus:exspecta": { reply: true, run: (args) => waitChild(args) },
  "processus:neca": { reply: false, run: (args) => killChild(args) },
};

/** Read position `index` as text; a missing or non-text argument is InvalidArgument. */
function textArg(args: unknown[], index: number): string {
  const value = args[index];
  if (typeof value !== "string") {
    throw invalidArgument(`leaf argument ${index} must be text`);
  }
  return value;
}

/**
 * Collect a child argv the way the Go bridge does: one intact string list, or
 * one positional string per element. An empty program is InvalidArgument.
 */
function childArgv(args: unknown[]): string[] {
  const source = args.length === 1 && Array.isArray(args[0]) ? args[0] : args;
  const argv = source.map((arg, index) => {
    if (typeof arg !== "string") {
      throw invalidArgument(`leaf argument ${index} must be text`);
    }
    return arg;
  });
  if (argv.length === 0 || argv[0] === "") {
    throw invalidArgument("empty argv / empty command");
  }
  return argv;
}

/** Run an argv vector with closed stdin and buffered output (`spawnSync`). */
function runSync(argv: string[]): any {
  return spawnSync(argv[0], argv.slice(1), {
    stdio: ["ignore", "pipe", "pipe"],
    maxBuffer: Number.MAX_SAFE_INTEGER,
  });
}

/**
 * Split a trailing options list off the positional arguments, as the Rust
 * `split_options` does: only a trailing list is options. A lone list is the
 * intact argv form.
 */
function splitOptions(args: unknown[]): { argv: unknown[]; options: unknown[] | undefined } {
  if (args.length > 1 && Array.isArray(args[args.length - 1])) {
    return { argv: args.slice(0, -1), options: args[args.length - 1] as unknown[] };
  }
  return { argv: args, options: undefined };
}

/** Read one required options slot as text. */
function textSlot(slot: string, value: unknown): string {
  if (typeof value !== "string") {
    throw invalidArgument(`option ${slot} must be text`);
  }
  return value;
}

/** Read one required options slot as a `{name: value}` environment record. */
function envSlot(slot: string, value: unknown): Record<string, string> {
  const env: Record<string, string> = {};
  if (value instanceof Map) {
    for (const [key, item] of value) {
      if (typeof key !== "string" || typeof item !== "string") {
        throw invalidArgument(`option ${slot} must map text to text`);
      }
      env[key] = item;
    }
    return env;
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw invalidArgument(`option ${slot} must be a record`);
  }
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    if (typeof item !== "string") {
      throw invalidArgument(`option ${slot} must map text to text`);
    }
    env[key] = item;
  }
  return env;
}

/** Read one required options slot as an integer. */
function intSlot(slot: string, value: unknown): number {
  let integer: number;
  if (typeof value === "bigint") integer = Number(value);
  else if (typeof value === "number" && Number.isInteger(value)) integer = value;
  else throw invalidArgument(`option ${slot} must be an integer`);
  if (!Number.isSafeInteger(integer)) throw invalidArgument(`option ${slot} must be an integer`);
  return integer;
}

/** Read one required options slot as a boolean. */
function boolSlot(slot: string, value: unknown): boolean {
  if (typeof value !== "boolean") {
    throw invalidArgument(`option ${slot} must be a boolean`);
  }
  return value;
}

/** Apply `cwd` and `env` over the inherited environment. */
function childContext(cwd: string, env: Record<string, string>): { cwd?: string; env: Record<string, string | undefined> } {
  return { ...(cwd === "" ? {} : { cwd }), env: { ...host().env, ...env } };
}

/** Decode captured bytes lossily, like Rust's `String::from_utf8_lossy`. */
function text(bytes: unknown): string {
  if (bytes === undefined || bytes === null) return "";
  if (typeof bytes === "string") return bytes;
  return new TextDecoder("utf-8").decode(bytes as Uint8Array);
}

/** The exit status of a completed child; a signal death has no numeric code. */
function statusOf(result: any): number {
  return typeof result.status === "number" ? result.status : -1;
}

/** `processus:lege` — `{present, value}`; an unset name is absent with an empty value. */
function readEnv(args: unknown[]): unknown {
  const name = textArg(args, 0);
  const env = host()?.env ?? {};
  const present = Object.prototype.hasOwnProperty.call(env, name);
  return { present, value: present ? env[name] : "" };
}

/** `processus:sedes` — the current working directory. */
function cwd(args: unknown[]): unknown {
  leafNoArgs(args);
  try {
    return host().cwd();
  } catch (err) {
    throw faultFromNode(err, "");
  }
}

/** `processus:muta` — change the working directory; the fault carries the argument. */
function chdir(args: unknown[]): unknown {
  const path = textArg(args, 0);
  try {
    host().chdir(path);
  } catch (err) {
    throw faultFromNode(err, path);
  }
  return undefined;
}

/** `processus:identitas` — the process id. */
function pid(args: unknown[]): unknown {
  leafNoArgs(args);
  return normalize(BigInt(host().pid));
}

/** `processus:argumenta` — argv after the launcher script. */
function argv(args: unknown[]): unknown {
  leafNoArgs(args);
  return host().argv.slice(2);
}

/** `processus:captura` — run an argv vector and report status plus both streams. */
function capture(args: unknown[]): unknown {
  const { argv, options } = splitOptions(args);
  const child = childArgv(argv);
  if (options === undefined) return captureResult(runSync(child), child[0]);
  if (options.length !== 5) {
    throw invalidArgument("capture options must be [stdin, cwd, env, timeout_ms, raw]");
  }
  const stdin = textSlot("stdin", options[0]);
  const cwd = textSlot("cwd", options[1]);
  const env = envSlot("env", options[2]);
  const timeoutMs = intSlot("timeout_ms", options[3]);
  const raw = boolSlot("raw", options[4]);
  if (timeoutMs < -1) {
    throw invalidArgument("timeout_ms must be -1 (no deadline) or non-negative");
  }
  const result = spawnSync(child[0], child.slice(1), {
    ...childContext(cwd, env),
    stdio: [stdin === "" ? "ignore" : "pipe", "pipe", "pipe"],
    input: stdin === "" ? undefined : stdin,
    ...(timeoutMs < 0 ? {} : { timeout: timeoutMs, killSignal: "SIGKILL" }),
    maxBuffer: Number.MAX_SAFE_INTEGER,
  });
  // A deadline kill is data: the child died without an exit code, as in the Rust leaf.
  if (result.error !== undefined && result.error !== null && result.error.code !== "ETIMEDOUT") {
    throw faultFromNode(result.error, child[0]);
  }
  return {
    status: normalize(BigInt(statusOf(result))),
    stdout: raw ? new Uint8Array(result.stdout as Uint8Array) : text(result.stdout),
    stderr: raw ? new Uint8Array(result.stderr as Uint8Array) : text(result.stderr),
  };
}

/** The shared `{status, stdout, stderr}` reply of a text capture. */
function captureResult(result: any, program: string): unknown {
  if (result.error !== undefined && result.error !== null) {
    throw faultFromNode(result.error, program);
  }
  return {
    status: normalize(BigInt(statusOf(result))),
    stdout: text(result.stdout),
    stderr: text(result.stderr),
  };
}

/** `processus:exsequi` / `processus:exsequetur` — shell command stdout. */
function exec(args: unknown[]): unknown {
  const command = textArg(args, 0);
  if (command === "") {
    throw invalidArgument("empty command");
  }
  const result = spawnSync("sh", ["-c", command], {
    stdio: ["ignore", "pipe", "pipe"],
    maxBuffer: Number.MAX_SAFE_INTEGER,
  });
  if (result.error !== undefined && result.error !== null) {
    throw faultFromNode(result.error, command);
  }
  if (statusOf(result) !== 0) {
    throw leafFault("Io", command);
  }
  return text(result.stdout);
}

/** `processus:genera` — spawn with inherited stdio and answer the pid. */
function spawnChild(args: unknown[]): unknown {
  const { argv, options } = splitOptions(args);
  const child = childArgv(argv);
  if (options === undefined) return request({ op: "genera", argv: child });
  if (options.length !== 3) {
    throw invalidArgument("spawn options must be [cwd, env, new_process_group]");
  }
  const cwd = textSlot("cwd", options[0]);
  const env = envSlot("env", options[1]);
  const newProcessGroup = boolSlot("new_process_group", options[2]);
  return request({ op: "genera", argv: child, cwd, env, newProcessGroup });
}

/** `processus:dimitte` — spawn with null stdio, unref it, and answer the pid. */
function detachChild(args: unknown[]): unknown {
  return request({ op: "dimitte", argv: childArgv(args) });
}

/** `processus:exspecta` — remove a tracked child, block, and answer its exit code. */
function waitChild(args: unknown[]): unknown {
  return request({ op: "exspecta", id: Number(leafInt(args, 0)) });
}

/** `processus:neca` — signal a tracked child, leaving it for `exspecta`. */
function killChild(args: unknown[]): unknown {
  return request({ op: "neca", id: Number(leafInt(args, 0)) });
}

/** One reply from the process worker: a value, or a leaf fault's two facts. */
type WorkerReply =
  | { ok: true; value?: unknown }
  | { ok: false; kind: string; path: string };

/** The worker that owns the child table, started on the first handle route. */
let worker: any = undefined;
/** The main-side port the worker answers on; read synchronously after each wait. */
let replies: any = undefined;

/** The worker script, resolved beside the running module in source and build form. */
function workerUrl(): URL {
  const script = import.meta.url.endsWith(".ts") ? "./process_worker.ts" : "./process_worker.js";
  return new URL(script, import.meta.url);
}

/** Start the child-table worker once; unref it so tracked children never keep the program alive. */
function ensureWorker(): void {
  if (worker !== undefined) return;
  const channel = new MessageChannel();
  replies = channel.port1;
  worker = new Worker(workerUrl(), {
    workerData: { reply: channel.port2 },
    transferList: [channel.port2],
  });
  worker.unref();
  replies.unref();
}

/**
 * Send one request and block the main thread until the worker answers.
 * `Atomics.wait` is the Node twin of the Rust leaf's blocking wait; the reply
 * itself is read from the message channel synchronously.
 */
function request(fields: {
  op: string;
  argv?: string[];
  id?: number;
  cwd?: string;
  env?: Record<string, string>;
  newProcessGroup?: boolean;
}): unknown {
  ensureWorker();
  const signal = new SharedArrayBuffer(4);
  const view = new Int32Array(signal);
  worker.postMessage({ ...fields, signal });
  Atomics.wait(view, 0, 0);
  const received = receiveMessageOnPort(replies);
  if (received === undefined) {
    throw leafFault("Io");
  }
  const reply = received.message as WorkerReply;
  if (!reply.ok) {
    throw leafFault(reply.kind as LeafErrorKind, reply.path);
  }
  return reply.value;
}
