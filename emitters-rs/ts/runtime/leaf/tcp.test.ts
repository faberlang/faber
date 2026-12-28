// Run: node --test runtime/typescript/leaf/tcp.test.ts
// The TCP leaf connects synchronously through its socket-owning worker; the
// loopback peer is a separate worker so Atomics.wait never blocks the server.
import assert from "node:assert/strict";
import { generateKeyPairSync, sign } from "node:crypto";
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

// Throwaway TLS material is generated per run: key material must never be
// tracked in the tree (scripta/check-no-key-material).
function derLength(length: number): Buffer {
  if (length < 0x80) return Buffer.from([length]);
  const bytes: number[] = [];
  for (let v = length; v > 0; v >>= 8) bytes.unshift(v & 0xff);
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function der(tag: number, ...parts: Buffer[]): Buffer {
  const body = Buffer.concat(parts);
  return Buffer.concat([Buffer.from([tag]), derLength(body.length), body]);
}

function derOid(hex: string): Buffer {
  return der(0x06, Buffer.from(hex, "hex"));
}

function derInt(bytes: Buffer): Buffer {
  const value = bytes.length === 0
    ? Buffer.from([0])
    : bytes[0] & 0x80 ? Buffer.concat([Buffer.from([0]), bytes]) : bytes;
  return der(0x02, value);
}

function selfSignedLocalhost(): { key: string; cert: string } {
  const { publicKey, privateKey } = generateKeyPairSync("ec", { namedCurve: "prime256v1" });
  const sigAlg = der(0x30, derOid("2a8648ce3d040302")); // ecdsa-with-SHA256
  const cn = der(0x30, derOid("550403"), der(0x0c, Buffer.from("localhost")));
  const name = der(0x30, der(0x31, cn));
  const validity = der(
    0x30,
    der(0x17, Buffer.from("260101000000Z")),
    der(0x17, Buffer.from("360101000000Z")),
  );
  const tbs = der(
    0x30,
    der(0xa0, derInt(Buffer.from([2]))),
    derInt(Buffer.from([1])),
    sigAlg,
    name,
    validity,
    name,
    publicKey.export({ type: "spki", format: "der" }),
  );
  const signature = der(0x03, Buffer.concat([Buffer.from([0]), sign("sha256", tbs, privateKey)]));
  const derCert = der(0x30, tbs, sigAlg, signature);
  const body = derCert.toString("base64").match(/.{1,64}/g)?.join("\n") ?? "";
  return {
    key: privateKey.export({ type: "pkcs8", format: "pem" }).toString(),
    cert: `-----BEGIN CERTIFICATE-----\n${body}\n-----END CERTIFICATE-----\n`,
  };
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

test("TLS server name override is sent to the peer", async () => {
  const { key, cert } = selfSignedLocalhost();
  const source = `
    const { parentPort, workerData } = require('node:worker_threads');
    const tls = require('node:tls');
    const server = tls.createServer({ key: workerData.key, cert: workerData.cert }, (socket) => {
      parentPort.postMessage(socket.servername);
      socket.end();
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', () => server.close(() => parentPort.postMessage('stopped')));
  `;
  const worker = new Worker(source, { eval: true, workerData: { key, cert } });
  const [port] = await once(worker, "message");
  const previous = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
  process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
  try {
    const name = once(worker, "message");
    const id = value("caelum:nectet", ["127.0.0.1", port, true, "localhost"]);
    assert.deepEqual(await name, ["localhost"]);
    value("caelum:claude", id);
  } finally {
    if (previous === undefined) delete process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    else process.env.NODE_TLS_REJECT_UNAUTHORIZED = previous;
    worker.postMessage("stop");
    await once(worker, "message");
    await worker.terminate();
  }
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

test("TLS rejects malformed server names with an empty path", () => {
  for (const name of ["", "bad name", "-bad", "a..b", "a".repeat(64), "é"]) {
    const fault = failure("caelum:necte", ["127.0.0.1", 1, true, name]);
    assert.equal(fault.kind, "InvalidArgument");
    assert.equal(fault.path, "");
  }
});
