// Synchronous WebSocket client routes backed by a worker-owned Node socket.
// @ts-ignore TS5097: Node requires the source extension.
import { MessageChannel, Worker, receiveMessageOnPort } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { invalidArgument, leafFault, type LeafErrorKind } from "./wire.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafInt, type LeafFamily } from "./index.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";

type WorkerReply = { ok: true; value?: unknown } | { ok: false; kind: string; path: string };
let worker: any;
let replies: any;

function ensureWorker(): void {
  if (worker !== undefined) return;
  const channel = new MessageChannel();
  replies = channel.port1;
  const script = import.meta.url.endsWith(".ts") ? "./websocket_worker.ts" : "./websocket_worker.js";
  worker = new Worker(new URL(script, import.meta.url), {
    workerData: { reply: channel.port2 },
    transferList: [channel.port2],
  });
  worker.unref();
  replies.unref();
}

function request(fields: Record<string, unknown>): unknown {
  ensureWorker();
  const signal = new SharedArrayBuffer(4);
  worker.postMessage({ ...fields, signal });
  Atomics.wait(new Int32Array(signal), 0, 0);
  const received = receiveMessageOnPort(replies);
  if (received === undefined) throw leafFault("Io");
  const reply = received.message as WorkerReply;
  if (!reply.ok) throw leafFault(reply.kind as LeafErrorKind, reply.path);
  return reply.value;
}

function text(args: unknown[], index: number): string {
  if (typeof args[index] !== "string") throw invalidArgument(`leaf argument ${index} must be text`);
  return args[index] as string;
}
function connect(args: unknown[], op: "connect" | "connect_open"): unknown {
  const url = text(args, 0);
  if (!url.startsWith("ws://") && !url.startsWith("wss://")) throw invalidArgument("invalid websocket URL");
  const caPath = typeof args[1] === "string" ? args[1] : undefined;
  const id = request({ op, url, caPath });
  return normalize(id as bigint);
}
function finish(args: unknown[]): undefined {
  request({ op: "finish", id: leafInt(args, 0) });
  return undefined;
}
function send(args: unknown[], binary: boolean): undefined {
  const id = leafInt(args, 0);
  if (!binary) request({ op: "send", id, data: text(args, 1) });
  else if (args[1] instanceof Uint8Array || typeof args[1] === "string") request({ op: "send_bytes", id, data: args[1] });
  else throw invalidArgument("websocket bytes required");
  return undefined;
}
function receive(args: unknown[]): unknown { return request({ op: "receive", id: leafInt(args, 0) }); }
function close(args: unknown[]): undefined { request({ op: "close", id: leafInt(args, 0) }); return undefined; }

export const websocketRoutes: LeafFamily = {
  "websocket:connect": { reply: true, run: (args) => connect(args, "connect") },
  "websocket:connect_open": { reply: true, run: (args) => connect(args, "connect_open") },
  "websocket:connect_finish": { reply: false, run: finish },
  "websocket:send": { reply: false, run: (args) => send(args, false) },
  "websocket:send_bytes": { reply: false, run: (args) => send(args, true) },
  "websocket:receive": { reply: true, run: receive },
  "websocket:close": { reply: false, run: close },
};
