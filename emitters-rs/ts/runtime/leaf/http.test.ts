// HTTP client leaf tests use isolated loopback workers so Atomics.wait never blocks the peer.
import assert from "node:assert/strict";
import { once } from "node:events";
import { Worker } from "node:worker_threads";
import { test } from "node:test";
import { routeHandler } from "./index.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string; path: string } };
type Peer = { worker: Worker; port: number; stop: () => Promise<unknown> };
function call(route: string, opener?: unknown): Outcome {
  const handler = routeHandler(route);
  assert.ok(handler !== undefined, `${route} must be registered`);
  return handler.run(opener) as Outcome;
}
function value(route: string, opener?: unknown): unknown {
  const result = call(route, opener);
  assert.equal(result.ok, true, `${route} faulted: ${JSON.stringify(result)}`);
  return result.value;
}
function fault(route: string, opener?: unknown): { kind: string; path: string } {
  const result = call(route, opener);
  assert.equal(result.ok, false, `${route} should fault`);
  return (result as { ok: false; error: { kind: string; path: string } }).error;
}
async function peer(silent = false): Promise<Peer> {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const net = require('node:net');
    const sockets = new Set();
    const requests = [];
    const server = net.createServer(socket => {
      sockets.add(socket);
      socket.on('close', () => sockets.delete(socket));
      let bytes = Buffer.alloc(0);
      socket.on('data', chunk => {
        bytes = Buffer.concat([bytes, chunk]);
        const end = bytes.indexOf('\\r\\n\\r\\n');
        if (end < 0) return;
        const head = bytes.subarray(0, end + 4).toString();
        const match = /content-length: (\\d+)/i.exec(head);
        const length = match ? Number(match[1]) : 0;
        if (bytes.length < end + 4 + length) return;
        requests.push(bytes.subarray(0, end + 4 + length).toString());
        ${silent ? "return;" : `
        if (head.includes('/chunk')) socket.end('HTTP/1.1 200 OK\\r\\nTransfer-Encoding: chunked\\r\\nConnection: close\\r\\n\\r\\n1\\r\\na\\r\\n2\\r\\nbc\\r\\n0\\r\\n\\r\\n');
        else socket.end('HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\nConnection: close\\r\\n\\r\\nok');
        `}
      });
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', msg => {
      if (msg === 'stop') {
        for (const socket of sockets) socket.destroy();
        server.close(() => parentPort.postMessage({ stopped: true, requests }));
      }
    });
  `;
  const worker = new Worker(source, { eval: true });
  const [port] = await once(worker, "message");
  return {
    worker,
    port: port as number,
    stop: async () => {
      worker.postMessage("stop");
      const [result] = await once(worker, "message");
      await worker.terminate();
      return result;
    },
  };
}

test("all eleven HTTP client routes are registered without server routes", () => {
  for (const route of ["http:agent", "http:get", "http:delete", "http:post", "http:put", "http:patch", "http:request", "http:request_open", "http:read", "http:request_send", "http:request_head"]) {
    assert.ok(routeHandler(route) !== undefined, route);
  }
  for (const route of ["http:listen", "http:accept", "http:respond", "http:stop", "http:port"]) assert.equal(routeHandler(route), undefined);
});

test("GET, POST, chunked readers, and split send/head work against a loopback peer", async () => {
  const server = await peer();
  try {
    const base = `http://127.0.0.1:${server.port}`;
    assert.deepEqual(value("http:get", `${base}/get`), { status: 200, headers: [{ name: "Content-Length", value: "2" }, { name: "Connection", value: "close" }], body: "ok" });
    assert.equal((value("http:post", [`${base}/post`, { "X-Sent": "yes" }, "body"]) as { body: string }).body, "ok");
    assert.equal((value("http:request", ["PUT", `${base}/generic`, { "X-Generic": "yes" }, "payload"]) as { body: string }).body, "ok");
    const opened = value("http:request_open", ["GET", `${base}/chunk`]) as { reader: unknown; status: number };
    assert.equal(opened.status, 200);
    assert.deepEqual(value("http:read", opened.reader), { bytes: new TextEncoder().encode("abc"), done: true });
    const pending = value("http:request_send", ["GET", `${base}/split`]);
    const head = value("http:request_head", pending) as { reader: unknown; status: number };
    assert.equal(head.status, 200);
    assert.deepEqual(value("http:read", head.reader), { bytes: new TextEncoder().encode("ok"), done: true });
    const result = await server.stop() as { requests: string[] };
    assert.equal(result.requests.length, 5);
    assert.match(result.requests[0], /^GET \/get HTTP\/1\.1\r\nHost: 127\.0\.0\.1/);
    assert.match(result.requests[1], /POST \/post HTTP\/1\.1/);
    assert.match(result.requests[1], /Content-Length: 4\r\n/);
    assert.match(result.requests[1], /X-Sent: yes\r\n/);
    assert.ok(result.requests[1].endsWith("\r\n\r\nbody"));
    assert.match(result.requests[2], /^PUT \/generic HTTP\/1\.1/);
    assert.match(result.requests[2], /Content-Length: 7\r\n/);
    assert.ok(result.requests[2].endsWith("\r\n\r\npayload"));
  } finally {
    await server.worker.terminate();
  }
});

test("HTTP connect faults name the endpoint and unknown reader ids are closed", async () => {
  const server = await peer();
  const port = server.port;
  await server.stop();
  const refused = fault("http:get", `http://127.0.0.1:${port}/`);
  assert.equal(refused.kind, "ConnectionRefused");
  assert.equal(refused.path, `127.0.0.1:${port}`);
  assert.equal(fault("http:read", 987654321).kind, "Closed");
});

test("an HTTP agent timeout applies while waiting for a loopback response", async () => {
  const server = await peer(true);
  try {
    const agent = value("http:agent", [30]);
    const timedOut = fault("http:get", [agent, `http://127.0.0.1:${server.port}/silent`]);
    assert.equal(timedOut.kind, "TimedOut");
  } finally {
    await server.stop();
  }
});
