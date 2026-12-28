// Node worker that owns every TypeScript TCP/TLS client socket.
// @ts-ignore TS2307: the runtime build supplies no Node type declarations.
import { parentPort, workerData } from "node:worker_threads";
// @ts-ignore TS5097: Node requires the source extension.
import { faultFromNode } from "./wire.ts";

type Request = {
  op: string;
  signal: SharedArrayBuffer;
  host?: string;
  port?: number;
  secure?: boolean;
  serverName?: string;
  timeoutMs?: number;
  caPath?: string;
  id?: bigint;
  limit?: number;
  bytes?: Uint8Array;
};
type Reply = { ok: true; value?: unknown } | { ok: false; kind: string; path: string };

const net = (globalThis as any).process.getBuiltinModule("node:net");
const tls = (globalThis as any).process.getBuiltinModule("node:tls");
const fs = (globalThis as any).process.getBuiltinModule("node:fs");
const Buffer = (globalThis as any).Buffer;
const sockets = new Map<bigint, any>();
const pendingData = new Map<bigint, Uint8Array>();
const ended = new Set<bigint>();
const socketErrors = new Map<bigint, unknown>();
let nextId = 1n;

function respond(request: Request, reply: Reply): void {
  (workerData as any).reply.postMessage(reply);
  const view = new Int32Array(request.signal);
  Atomics.store(view, 0, 1);
  Atomics.notify(view, 0);
}

function errorReply(error: unknown, path = ""): Reply {
  const fault = faultFromNode(error, path);
  return { ok: false, kind: fault.kind, path: fault.path };
}

function closed(request: Request): void {
  respond(request, { ok: false, kind: "Closed", path: "" });
}

function serveConnect(request: Request): void {
  const host = request.host as string;
  const port = request.port as number;
  const addr = `${host}:${port}`;
  let socket: any;
  try {
    const ca = !request.secure || request.caPath === undefined
      ? undefined
      : [...tls.rootCertificates, fs.readFileSync(request.caPath)];
    // Node rejects explicit TLS server names for IP literals; the host still drives certificate checks.
    const name = request.serverName ?? host;
    const servername = net.isIP(name) === 0
      ? { servername: name }
      : { checkServerIdentity: (_host: string, cert: unknown) => tls.checkServerIdentity(name, cert) };
    socket = request.secure
      ? tls.connect({ host, port, ...servername, ...(ca === undefined ? {} : { ca }) })
      : net.createConnection({ host, port });
  } catch (error) {
    respond(request, errorReply(error, request.caPath ?? addr));
    return;
  }
  // Keep idle socket errors from becoming uncaught worker exceptions.
  socket.on("error", () => {});
  let settled = false;
  let connectTimer: ReturnType<typeof setTimeout> | undefined;
  const clearConnectTimer = () => {
    if (connectTimer !== undefined) clearTimeout(connectTimer);
    connectTimer = undefined;
  };
  const onReady = () => {
    if (settled) return;
    settled = true;
    clearConnectTimer();
    socket.setTimeout(0);
    const id = nextId++;
    sockets.set(id, socket);
    socket.on("end", () => ended.add(id));
    socket.on("error", (error: unknown) => socketErrors.set(id, error));
    socket.pause();
    respond(request, { ok: true, value: id });
  };
  socket.once(request.secure ? "secureConnect" : "connect", onReady);
  socket.once("error", (error: unknown) => {
    if (settled) return;
    settled = true;
    clearConnectTimer();
    socket.destroy();
    respond(request, errorReply(error, addr));
  });
  if (request.timeoutMs !== undefined && request.timeoutMs > 0) {
    // Keep a wall-clock deadline for TLS handshakes that have not reached secureConnect.
    const onTimeout = () => {
      if (settled) return;
      settled = true;
      clearConnectTimer();
      socket.destroy();
      respond(request, { ok: false, kind: "TimedOut", path: addr });
    };
    connectTimer = setTimeout(onTimeout, request.timeoutMs);
    socket.setTimeout(request.timeoutMs, onTimeout);
  }
}

function withSocket(request: Request, operation: (socket: any) => void): void {
  const socket = sockets.get(request.id as bigint);
  if (socket === undefined) {
    closed(request);
    return;
  }
  operation(socket);
}

function serveRead(request: Request): void {
  const id = request.id as bigint;
  const limit = request.limit as number;
  const buffered = pendingData.get(id);
  if (buffered !== undefined && buffered.length > 0) {
    const chunk = buffered.slice(0, limit);
    if (buffered.length > limit) pendingData.set(id, buffered.slice(limit));
    else pendingData.delete(id);
    respond(request, { ok: true, value: chunk });
    return;
  }
  if (ended.has(id)) {
    respond(request, { ok: true, value: new Uint8Array() });
    return;
  }
  const socketError = socketErrors.get(id);
  if (socketError !== undefined) {
    respond(request, errorReply(socketError));
    return;
  }
  withSocket(request, (socket) => {
    let settled = false;
    const cleanup = () => {
      socket.off("data", onData);
      socket.off("end", onEnd);
      socket.off("error", onError);
      socket.setTimeout(0);
      socket.pause();
    };
    const finish = (reply: Reply) => {
      if (settled) return;
      settled = true;
      cleanup();
      respond(request, reply);
    };
    const onData = (chunk: Uint8Array) => {
      socket.pause();
      const bytes = new Uint8Array(chunk);
      const result = bytes.slice(0, limit);
      if (bytes.length > limit) pendingData.set(id, bytes.slice(limit));
      finish({ ok: true, value: result });
    };
    const onEnd = () => finish({ ok: true, value: new Uint8Array() });
    const onError = (error: unknown) => finish(errorReply(error));
    socket.once("data", onData);
    socket.once("end", onEnd);
    socket.once("error", onError);
    socket.setTimeout(request.timeoutMs ?? 60_000, () => finish({ ok: false, kind: "TimedOut", path: "" }));
    socket.resume();
  });
}

function serveWrite(request: Request): void {
  const socketError = socketErrors.get(request.id as bigint);
  if (socketError !== undefined) {
    respond(request, errorReply(socketError));
    return;
  }
  withSocket(request, (socket) => {
    let settled = false;
    const finish = (reply: Reply) => {
      if (settled) return;
      settled = true;
      socket.setTimeout(0);
      respond(request, reply);
    };
    socket.setTimeout(request.timeoutMs ?? 60_000, () => finish({ ok: false, kind: "TimedOut", path: "" }));
    socket.write(Buffer.from(request.bytes as Uint8Array), (error?: unknown) => {
      if (error !== undefined && error !== null) finish(errorReply(error));
      else finish({ ok: true });
    });
  });
}

function normalizedAddress(address: string | undefined): string {
  if (address === undefined) return "";
  return address.startsWith("::ffff:") ? address.slice(7) : address;
}

function serve(request: Request): void {
  switch (request.op) {
    case "connect":
      serveConnect(request);
      return;
    case "read":
      serveRead(request);
      return;
    case "write":
      serveWrite(request);
      return;
    case "local":
    case "remote":
      withSocket(request, (socket) => {
        const address = request.op === "local" ? socket.localAddress : socket.remoteAddress;
        const port = request.op === "local" ? socket.localPort : socket.remotePort;
        if (address === undefined || port === undefined) {
          respond(request, { ok: false, kind: "Io", path: "" });
        } else {
          respond(request, { ok: true, value: { host: normalizedAddress(address), port } });
        }
      });
      return;
    case "close": {
      const socket = sockets.get(request.id as bigint);
      sockets.delete(request.id as bigint);
      pendingData.delete(request.id as bigint);
      ended.delete(request.id as bigint);
      socketErrors.delete(request.id as bigint);
      socket?.destroy();
      respond(request, { ok: true });
      return;
    }
    default:
      respond(request, { ok: false, kind: "InvalidArgument", path: "" });
  }
}

parentPort?.on("message", serve);
