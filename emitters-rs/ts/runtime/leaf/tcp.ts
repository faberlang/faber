// Synchronous TCP/TLS client operations for the `caelum:*` routes on Node.
//
// Socket ownership stays in `tcp_worker.ts`; each route blocks only its caller
// on a SharedArrayBuffer while the worker performs the asynchronous Node I/O.
// Server listeners and accept loops are refused by the TypeScript codegen gate.
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { isIP } from "node:net";
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { MessageChannel, Worker, receiveMessageOnPort } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { invalidArgument, leafFault, type LeafErrorKind } from "./wire.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafInt, type LeafFamily } from "./index.ts";

type WorkerReply =
  | { ok: true; value?: unknown }
  | { ok: false; kind: string; path: string };

let worker: any;
let replies: any;

function workerUrl(): URL {
  const script = import.meta.url.endsWith(".ts") ? "./tcp_worker.ts" : "./tcp_worker.js";
  return new URL(script, import.meta.url);
}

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

function request(fields: Record<string, unknown>): unknown {
  ensureWorker();
  const signal = new SharedArrayBuffer(4);
  const view = new Int32Array(signal);
  worker.postMessage({ ...fields, signal });
  Atomics.wait(view, 0, 0);
  const received = receiveMessageOnPort(replies);
  if (received === undefined) throw leafFault("Io");
  const reply = received.message as WorkerReply;
  if (!reply.ok) throw leafFault(reply.kind as LeafErrorKind, reply.path);
  return reply.value;
}

function textArg(args: unknown[], index: number): string {
  if (typeof args[index] !== "string") throw invalidArgument(`leaf argument ${index} must be text`);
  return args[index] as string;
}

function idArg(args: unknown[]): bigint {
  return leafInt(args, 0);
}

export type TcpConnectOptions = { timeoutMs?: number; caPath?: string };

/** Internal synchronous bridge used by clients that share the TCP worker. */
export const tcpBridge = {
  connect(host: string, port: number, secure: boolean, options: TcpConnectOptions = {}): bigint {
    return request({ op: "connect", host, port, secure, ...options }) as bigint;
  },
  read(id: bigint, limit: number, timeoutMs?: number): Uint8Array {
    return request({ op: "read", id, limit, timeoutMs }) as Uint8Array;
  },
  write(id: bigint, bytes: Uint8Array, timeoutMs?: number): void {
    request({ op: "write", id, bytes, timeoutMs });
  },
  close(id: bigint): void {
    request({ op: "close", id });
  },
};

// Match leafTcpValidServerName: IP literals or ASCII DNS labels.
function validServerName(name: string): boolean {
  if (isIP(name) !== 0) return true;
  if (name.length === 0 || name.length > 253) return false;
  return name.split(".").every((label) =>
    label.length > 0 && label.length <= 63 &&
    /^[A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?$/.test(label));
}

function connect(args: unknown[]): unknown {
  const host = textArg(args, 0);
  const port = leafInt(args, 1);
  if (port < 1n || port > 65535n) throw invalidArgument("port out of range");
  const secure = args[2] === true ||
    (typeof args[2] === "number" && Number.isInteger(args[2]) && args[2] !== 0) ||
    (typeof args[2] === "bigint" && args[2] !== 0n);
  const serverName = typeof args[3] === "string" ? args[3] : host;
  if (secure && !validServerName(serverName)) throw invalidArgument("invalid server name");
  const id = request({ op: "connect", host, port: Number(port), secure, serverName });
  return normalize(id as bigint);
}

function read(args: unknown[]): unknown {
  const id = idArg(args);
  const requested = args[1];
  const limit = (typeof requested === "bigint" ? requested :
    typeof requested === "number" && Number.isInteger(requested) ? BigInt(requested) : 0n);
  const size = limit > 0n ? (limit > 16_777_216n ? 16_777_216 : Number(limit)) : 65_536;
  return request({ op: "read", id, limit: size });
}

function write(args: unknown[]): unknown {
  const id = idArg(args);
  if (!(args[1] instanceof Uint8Array)) throw invalidArgument("bytes required");
  request({ op: "write", id, bytes: args[1] });
  return undefined;
}

function endpoint(args: unknown[], side: "local" | "remote"): unknown {
  const value = request({ op: side, id: idArg(args) }) as { host: string; port: number };
  return { host: value.host, port: normalize(BigInt(value.port)) };
}

function close(args: unknown[]): unknown {
  request({ op: "close", id: idArg(args) });
  return undefined;
}

export const tcpRoutes: LeafFamily = {
  "caelum:necte": { reply: true, run: connect },
  "caelum:nectet": { reply: true, run: connect },
  "caelum:hauri": { reply: true, run: read },
  "caelum:hauriet": { reply: true, run: read },
  "caelum:funde": { reply: false, run: write },
  "caelum:fundet": { reply: false, run: write },
  "caelum:claude": { reply: false, run: close },
  "caelum:remotus": { reply: true, run: (args) => endpoint(args, "remote") },
  "caelum:locus": { reply: true, run: (args) => endpoint(args, "local") },
};
