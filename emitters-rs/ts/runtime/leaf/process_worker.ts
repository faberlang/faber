/**
 * The `node:worker_threads` half of the `processus:*` handle routes.
 *
 * `leaf/process.ts` starts one of these workers on the first spawn and then
 * blocks the main thread while this thread owns the child table. Each request
 * carries a shared signal slot; after posting the answer on the reply port the
 * worker stores and notifies that slot, which releases the main thread.
 *
 * Port of the registry and wait/kill behaviour in
 * `crates/faber-leaf/src/process.rs` and `runtime/go/leaf_process.go`: pids
 * identify live children, `exspecta` removes and waits, `neca` sends SIGKILL
 * and keeps the entry, and `dimitte` unrefs an untracked null-stdio child.
 */
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { parentPort, workerData } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { faultFromNode } from "./wire.ts";

/** One tracked child: its exit status is recorded even before anyone waits. */
type ChildEntry = {
  child: any;
  done: boolean;
  code: number | null;
  waiters: Array<(code: number) => void>;
};

/** Live children keyed by pid, the same identity the Go/Rust tables use. */
const children = new Map<number, ChildEntry>();

/** The request shape `leaf/process.ts` posts. */
type Request = {
  op: string;
  argv?: string[];
  id?: number;
  cwd?: string;
  env?: Record<string, string>;
  newProcessGroup?: boolean;
  signal: SharedArrayBuffer;
};

/** A reply is an optional value, or the two facts of a leaf fault. */
type Reply =
  | { ok: true; value?: unknown }
  | { ok: false; kind: string; path: string };

/** Post one answer, then release the main thread's `Atomics.wait`. */
function respond(request: Request, reply: Reply): void {
  (workerData as any).reply.postMessage(reply);
  const view = new Int32Array(request.signal);
  Atomics.store(view, 0, 1);
  Atomics.notify(view, 0);
}

/** Record a spawned child's exit so a later `exspecta` can still read it. */
function track(child: any): ChildEntry {
  const entry: ChildEntry = { child, done: false, code: null, waiters: [] };
  child.once("exit", (code: number | null) => {
    entry.done = true;
    entry.code = code;
    const waiters = entry.waiters;
    entry.waiters = [];
    for (const waiter of waiters) {
      waiter(code ?? -1);
    }
  });
  child.once("error", () => {});
  return entry;
}

/** Start a child and report its pid once the OS spawn succeeds. */
function start(request: Request, stdio: "inherit" | "ignore", tracked: boolean): void {
  const argv = request.argv ?? [];
  if (request.newProcessGroup === true && (globalThis as any).process.platform === "win32") {
    // Process groups are a Unix concept; a non-Unix host refuses rather than ignores.
    respond(request, { ok: false, kind: "InvalidArgument", path: "" });
    return;
  }
  let child: any;
  try {
    child = requireChildProcess().spawn(argv[0], argv.slice(1), {
      stdio,
      ...(request.cwd ? { cwd: request.cwd } : {}),
      env: { ...(globalThis as any).process.env, ...request.env },
      // `detached` on Unix makes the child its own process-group leader.
      detached: request.newProcessGroup === true,
    });
  } catch (err) {
    respond(request, faultReply(err, argv[0]));
    return;
  }
  let settled = false;
  child.once("spawn", () => {
    if (settled) return;
    settled = true;
    const pid = child.pid as number;
    if (tracked) {
      children.set(pid, track(child));
    } else {
      child.once("exit", () => {});
      child.unref();
    }
    respond(request, { ok: true, value: pid });
  });
  child.once("error", (err: unknown) => {
    if (settled) return;
    settled = true;
    respond(request, faultReply(err, argv[0]));
  });
}

/** The child_process module, read through the host so no type package is required. */
function requireChildProcess(): any {
  return (globalThis as any).process.getBuiltinModule("node:child_process");
}

/** Map a Node error onto the wire fault's kind and path, never its message. */
function faultReply(err: unknown, path: string): Reply {
  const fault = faultFromNode(err, path);
  return { ok: false, kind: fault.kind, path: fault.path };
}

/** Handle one request; every branch answers through `respond`. */
function serve(request: Request): void {
  switch (request.op) {
    case "genera":
      start(request, "inherit", true);
      return;
    case "dimitte":
      start(request, "ignore", false);
      return;
    case "exspecta": {
      const entry = children.get(request.id as number);
      if (entry === undefined) {
        respond(request, { ok: false, kind: "InvalidArgument", path: "" });
        return;
      }
      children.delete(request.id as number);
      const done = (code: number) => respond(request, { ok: true, value: code });
      if (entry.done) {
        done(entry.code ?? -1);
      } else {
        entry.waiters.push(done);
      }
      return;
    }
    case "neca": {
      const entry = children.get(request.id as number);
      if (entry === undefined) {
        respond(request, { ok: false, kind: "InvalidArgument", path: "" });
        return;
      }
      // Suppress OS kill errors for a known pid, matching the Go/Rust leaf.
      try {
        entry.child.kill("SIGKILL");
      } catch {
        // The entry stays for `exspecta` to reap and report.
      }
      respond(request, { ok: true });
      return;
    }
    default:
      respond(request, { ok: false, kind: "InvalidArgument", path: "" });
  }
}

parentPort?.on("message", serve);
