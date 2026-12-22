// Worker owns WebSocket client connections; the caller waits on one shared slot per reply.
// @ts-ignore TS2307: Node type declarations are supplied by the runtime environment.
import { parentPort, workerData } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { faultFromNode } from "./wire.ts";

type Request = { op: string; signal: SharedArrayBuffer; id?: bigint; url?: string; caPath?: string; data?: string | Uint8Array };
type Reply = { ok: true; value?: unknown } | { ok: false; kind: string; path: string };
type Peer = { socket: WebSocket; opened: Promise<void>; openedState: boolean; pending: boolean; closed: boolean; queue: unknown[]; waiter?: (value: unknown) => void; failure?: unknown };
const peers = new Map<bigint, Peer>();
let nextId = 1n;
function respond(request: Request, reply: Reply): void {
  (workerData as any).reply.postMessage(reply);
  const view = new Int32Array(request.signal);
  Atomics.store(view, 0, 1);
  Atomics.notify(view, 0);
}
function errorReply(error: unknown): Reply {
  const fault = faultFromNode(error);
  return { ok: false, kind: fault.kind, path: fault.path };
}
function peerOf(request: Request): Peer | undefined { return peers.get(request.id as bigint); }
function createPeer(request: Request): { id: bigint; peer: Peer } {
  const Constructor = (globalThis as any).WebSocket;
  if (typeof Constructor !== "function") throw new Error("WebSocket unavailable");
  const socket = new Constructor(request.url) as WebSocket;
  socket.binaryType = "arraybuffer";
  let resolveOpen!: () => void;
  let rejectOpen!: (error: unknown) => void;
  const opened = new Promise<void>((resolve, reject) => { resolveOpen = resolve; rejectOpen = reject; });
  void opened.catch(() => undefined);
  const peer: Peer = { socket, opened, openedState: false, pending: request.op === "connect_open", closed: false, queue: [] };
  socket.addEventListener("open", () => { peer.openedState = true; resolveOpen(); });
  socket.addEventListener("error", (event) => {
    const error = new Error("websocket transport failure");
    peer.failure = error;
    rejectOpen(error);
    peer.waiter?.({ failure: error });
    peer.waiter = undefined;
    void event;
  });
  socket.addEventListener("close", () => {
    peer.closed = true;
    peer.waiter?.({ close: true });
    peer.waiter = undefined;
  });
  socket.addEventListener("message", (event) => {
    const data = (event as MessageEvent).data;
    const value = typeof data === "string"
      ? { text: data, done: false }
      : { text: "", bytes: data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data as ArrayBuffer), done: false };
    if (peer.waiter !== undefined) { const resolve = peer.waiter; peer.waiter = undefined; resolve(value); }
    else peer.queue.push(value);
  });
  const id = nextId++;
  peers.set(id, peer);
  return { id, peer };
}
async function withTimeout<T>(promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([promise, new Promise<T>((_, reject) => { timer = setTimeout(() => reject(Object.assign(new Error("timeout"), { code: "ETIMEDOUT" })), 60_000); })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}
async function serve(request: Request): Promise<void> {
  try {
    switch (request.op) {
      case "connect": {
        const { id, peer } = createPeer(request);
        await withTimeout(peer.opened);
        respond(request, { ok: true, value: id });
        return;
      }
      case "connect_open": {
        const { id } = createPeer(request);
        respond(request, { ok: true, value: id });
        return;
      }
      case "finish": {
        const peer = peerOf(request);
        if (peer === undefined) { respond(request, { ok: false, kind: "Closed", path: "" }); return; }
        if (!peer.pending) { respond(request, { ok: false, kind: "InvalidArgument", path: "" }); return; }
        await withTimeout(peer.opened);
        peer.pending = false;
        respond(request, { ok: true });
        return;
      }
      case "send":
      case "send_bytes": {
        const peer = peerOf(request);
        if (peer === undefined) { respond(request, { ok: false, kind: "Closed", path: "" }); return; }
        if (!peer.openedState || peer.closed) { respond(request, { ok: false, kind: "Io", path: "" }); return; }
        peer.socket.send(request.data as string | Uint8Array<ArrayBuffer>);
        respond(request, { ok: true });
        return;
      }
      case "receive": {
        const peer = peerOf(request);
        if (peer === undefined) { respond(request, { ok: false, kind: "Closed", path: "" }); return; }
        if (peer.queue.length) { respond(request, { ok: true, value: peer.queue.shift() }); return; }
        if (peer.closed) { respond(request, { ok: true, value: { text: "", done: true } }); return; }
        if (peer.failure !== undefined) { respond(request, errorReply(peer.failure)); return; }
        const value = await withTimeout(new Promise<unknown>((resolve) => { peer.waiter = resolve; }));
        if ((value as any)?.failure !== undefined) respond(request, errorReply((value as any).failure));
        else if ((value as any)?.close) respond(request, { ok: true, value: { text: "", done: true } });
        else respond(request, { ok: true, value });
        return;
      }
      case "close": {
        const peer = peerOf(request);
        peers.delete(request.id as bigint);
        if (peer !== undefined && peer.socket.readyState < 2) peer.socket.close();
        respond(request, { ok: true });
        return;
      }
      default: respond(request, { ok: false, kind: "InvalidArgument", path: "" });
    }
  } catch (error) {
    respond(request, errorReply(error));
  }
}
parentPort?.on("message", (request: Request) => { void serve(request); });
