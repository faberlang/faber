// Run: node --test runtime/typescript/leaf/tcp.test.ts
// The TCP leaf connects synchronously through its socket-owning worker; the
// loopback peer is a separate worker so Atomics.wait never blocks the server.
import assert from "node:assert/strict";
import { once } from "node:events";
import { Worker } from "node:worker_threads";
import { test } from "node:test";
import { routeHandler } from "./index.ts";
import { tcpBridge } from "./tcp.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string; path: string } };
type Peer = { worker: Worker; port: number; stop: () => Promise<void> };

function serve(route: string, opener?: unknown): Outcome {
  const handler = routeHandler(route);
  assert.ok(handler !== undefined, `${route} must have a handler`);
  return handler.run(opener) as Outcome;
}

function value(route: string, opener?: unknown): unknown {
  const result = serve(route, opener);
  assert.ok(result.ok, `${route} faulted`);
  return result.value;
}

function failure(route: string, opener?: unknown): { kind: string; path: string } {
  const result = serve(route, opener);
  assert.equal(result.ok, false, `${route} must fault`);
  return (result as { ok: false; error: { kind: string; path: string } }).error;
}

async function silentPeer(): Promise<Peer> {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const net = require('node:net');
    const sockets = new Set();
    const server = net.createServer((socket) => { sockets.add(socket); socket.on('close', () => sockets.delete(socket)); });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', (message) => {
      if (message === 'stop') { for (const socket of sockets) socket.destroy(); server.close(() => parentPort.postMessage('stopped')); }
    });
  `;
  const worker = new Worker(source, { eval: true });
  const [port] = await once(worker, "message");
  return {
    worker,
    port: port as number,
    stop: async () => {
      worker.postMessage("stop");
      await once(worker, "message");
      await worker.terminate();
    },
  };
}

async function loopbackPeer(): Promise<Peer> {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const net = require('node:net');
    const server = net.createServer((socket) => {
      socket.on('data', (chunk) => socket.end(chunk));
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', (message) => {
      if (message === 'stop') server.close(() => parentPort.postMessage('stopped'));
    });
  `;
  const worker = new Worker(source, { eval: true });
  const [port] = await once(worker, "message");
  return {
    worker,
    port: port as number,
    stop: async () => {
      worker.postMessage("stop");
      await once(worker, "message");
      await worker.terminate();
    },
  };
}

test("all TCP client routes and aliases are registered", () => {
  for (const route of [
    "caelum:necte", "caelum:nectet", "caelum:hauri", "caelum:hauriet",
    "caelum:funde", "caelum:fundet", "caelum:claude", "caelum:remotus", "caelum:locus",
  ]) {
    assert.ok(routeHandler(route) !== undefined, `${route} is not registered`);
  }
  assert.equal(routeHandler("caelum:ausculta"), undefined);
  assert.equal(routeHandler("caelum:accipe"), undefined);
  assert.equal(routeHandler("caelum:portus"), undefined);
});

test("TCP client reads, writes, endpoints and closes through a loopback worker peer", async () => {
  const peer = await loopbackPeer();
  let id: unknown;
  try {
    id = value("caelum:necte", ["127.0.0.1", peer.port, 0.5]);
    assert.deepEqual(value("caelum:remotus", id), { host: "127.0.0.1", port: peer.port });
    const local = value("caelum:locus", id) as { host: string; port: unknown };
    assert.equal(local.host, "127.0.0.1");
    assert.ok(BigInt(local.port as number) > 0n);

    assert.equal(value("caelum:fundet", [id, Uint8Array.from([112, 105, 110, 103])]), undefined);
    assert.deepEqual(value("caelum:hauriet", [id, 2]), Uint8Array.from([112, 105]));
    assert.deepEqual(value("caelum:hauri", [id, 2]), Uint8Array.from([110, 103]));
    assert.deepEqual(value("caelum:hauri", [id, 2]), new Uint8Array());
    assert.equal(value("caelum:claude", id), undefined);
    assert.equal(failure("caelum:hauri", [id, 1]).kind, "Closed");
  } finally {
    if (id !== undefined) value("caelum:claude", id);
    await peer.stop();
  }
});

test("a refused loopback TCP connect maps ECONNREFUSED without platform text", async () => {
  const peer = await loopbackPeer();
  await peer.stop();
  const fault = failure("caelum:nectet", ["127.0.0.1", peer.port]);
  assert.equal(fault.kind, "ConnectionRefused");
  assert.equal(fault.path, `127.0.0.1:${peer.port}`);
});

test("the shared TCP bridge applies a per-read timeout", async () => {
  const peer = await silentPeer();
  const id = tcpBridge.connect("127.0.0.1", peer.port, false, { timeoutMs: 1000 });
  try {
    assert.throws(
      () => tcpBridge.read(id, 1, 25),
      (error: unknown) => (error as { kind?: string }).kind === "TimedOut",
    );
  } finally {
    tcpBridge.close(id);
    await peer.stop();
  }
});

test("the shared TCP bridge bounds TLS handshakes by the connect timeout", async () => {
  const peer = await silentPeer();
  try {
    assert.throws(
      () => tcpBridge.connect("127.0.0.1", peer.port, true, { timeoutMs: 100 }),
      (error: unknown) => {
        const fault = error as { kind?: string; path?: string };
        return fault.kind === "TimedOut" && fault.path === `127.0.0.1:${peer.port}`;
      },
    );
  } finally {
    await peer.stop();
  }
});

test("a missing custom CA maps its Node errno and retains the CA path", () => {
  const caPath = "leaf/__missing_ca_for_test.pem";
  assert.throws(
    () => tcpBridge.connect("127.0.0.1", 443, true, { caPath }),
    (error: unknown) => {
      const fault = error as { kind?: string; path?: string };
      return fault.kind === "NotFound" && fault.path === caPath;
    },
  );
});

test("TCP argument validation and optional read limits follow the leaf contract", async () => {
  assert.equal(failure("caelum:necte", ["127.0.0.1", 0]).kind, "InvalidArgument");
  assert.equal(failure("caelum:necte", [7, 80]).kind, "InvalidArgument");
  assert.equal(failure("caelum:funde", [1, "not-bytes"]).kind, "InvalidArgument");
});
