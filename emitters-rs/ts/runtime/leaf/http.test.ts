// HTTP client leaf tests use isolated loopback workers so Atomics.wait never blocks the peer.
import assert from "node:assert/strict";
import { once } from "node:events";
import { Worker } from "node:worker_threads";
import { test } from "node:test";
import { routeHandler } from "./index.ts";
import { resetHttpHandles } from "./http.ts";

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
      socket.on('error', () => {});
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

test("all fifteen HTTP client routes are registered without server routes", () => {
  for (const route of ["http:agent", "http:get", "http:delete", "http:post", "http:put", "http:patch", "http:request", "http:request_open", "http:read", "http:request_send", "http:upload_open", "http:upload_chunk", "http:upload_finish", "http:stop", "http:request_head"]) {
    assert.ok(routeHandler(route) !== undefined, route);
  }
  for (const route of ["http:listen", "http:accept", "http:respond", "http:port"]) assert.equal(routeHandler(route), undefined);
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

async function chunkedPeer(): Promise<Peer> {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const net = require('node:net');
    const sockets = new Set();
    const uploads = [];
    const server = net.createServer(socket => {
      sockets.add(socket);
      let raw = Buffer.alloc(0);
      let head = '';
      let parsed = false;
      let recorded = false;
      let body = Buffer.alloc(0);
      let cursor = 0;
      let done = false;
      let readySent = false;
      const drainChunks = () => {
        if (!parsed) {
          const end = raw.indexOf('\\r\\n\\r\\n');
          if (end < 0) return;
          head = raw.subarray(0, end + 4).toString();
          parsed = true;
          cursor = end + 4;
        }
        while (!done) {
          const nl = raw.indexOf('\\r\\n', cursor);
          if (nl < 0) return;
          const size = parseInt(raw.subarray(cursor, nl).toString().trim(), 16);
          if (size === 0) {
            if (raw.length < nl + 4) return;
            done = true;
            if (!recorded) {
              recorded = true;
              uploads.push({ head, body: body.toString(), complete: true });
            }
            socket.end('HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\nConnection: close\\r\\n\\r\\nok');
            return;
          }
          if (raw.length < nl + 2 + size + 2) return;
          body = Buffer.concat([body, raw.subarray(nl + 2, nl + 2 + size)]);
          cursor = nl + 2 + size + 2;
        }
      };
      const recordIncomplete = () => {
        if (recorded || !parsed) return;
        recorded = true;
        uploads.push({ head, body: body.toString(), complete: false });
        if (head.includes('/abort')) parentPort.postMessage({ aborted: true });
      };
      socket.on('data', chunk => {
        raw = Buffer.concat([raw, chunk]);
        drainChunks();
        if (!readySent && head.includes('/abort') && body.toString() === 'onetwothree') {
          readySent = true;
          parentPort.postMessage({ ready: true });
        }
      });
      socket.on('end', () => { drainChunks(); recordIncomplete(); });
      socket.on('error', () => { recordIncomplete(); });
      socket.on('close', () => { recordIncomplete(); sockets.delete(socket); });
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', msg => {
      if (msg === 'stop') {
        for (const socket of sockets) socket.destroy();
        server.close(() => parentPort.postMessage({ stopped: true, uploads }));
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
      let message: unknown;
      do {
        [message] = await once(worker, "message");
      } while (!(message !== null && typeof message === "object" && "stopped" in message));
      await worker.terminate();
      return message;
    },
  };
}

async function waitForMessage(worker: Worker, key: string): Promise<unknown> {
  let message: unknown;
  do {
    [message] = await once(worker, "message");
  } while (!(message !== null && typeof message === "object" && key in message));
  return message;
}

test("streamed and aborted chunked uploads isolate per-handle http:stop against a loopback peer", async () => {
  const server = await chunkedPeer();
  try {
    const base = `http://127.0.0.1:${server.port}`;
    const ready = waitForMessage(server.worker, "ready");
    const upload = value("http:upload_open", ["POST", `${base}/stream`, { "X-Up": "yes" }]);
    const aborted = value("http:upload_open", ["POST", `${base}/abort`]);

    value("http:upload_chunk", [upload, new Uint8Array()]);
    value("http:upload_chunk", [upload, new TextEncoder().encode("one")]);
    value("http:upload_chunk", [upload, ""]);
    for (const part of ["one", "two", "three"]) {
      value("http:upload_chunk", [aborted, new TextEncoder().encode(part)]);
    }
    await ready;

    const abortedClosed = waitForMessage(server.worker, "aborted");
    value("http:stop", aborted);
    value("http:stop", aborted);
    value("http:stop", 987654321);
    assert.equal(fault("http:stop").kind, "InvalidArgument");
    assert.equal(fault("http:stop", "not-an-id").kind, "InvalidArgument");
    await abortedClosed;
    assert.equal(fault("http:upload_chunk", [aborted, "late"]).kind, "Closed");
    assert.equal(fault("http:upload_finish", aborted).kind, "Closed");

    value("http:upload_chunk", [upload, new TextEncoder().encode("two")]);
    value("http:upload_chunk", [upload, new TextEncoder().encode("three")]);
    const pending = value("http:upload_finish", upload);
    assert.equal(fault("http:upload_chunk", [upload, "late"]).kind, "Closed");
    assert.equal(fault("http:upload_finish", upload).kind, "Closed");
    const head = value("http:request_head", pending) as { reader: unknown; status: number };
    assert.equal(head.status, 200);
    assert.deepEqual(value("http:read", head.reader), { bytes: new TextEncoder().encode("ok"), done: true });

    const result = await server.stop() as { uploads: Array<{ head: string; body: string; complete: boolean }> };
    assert.equal(result.uploads.length, 2);
    const completed = result.uploads.find((entry) => entry.head.includes("/stream"));
    const truncated = result.uploads.find((entry) => entry.head.includes("/abort"));
    assert.ok(completed !== undefined && truncated !== undefined);
    assert.match(completed.head, /Transfer-Encoding: chunked\r\n/);
    assert.doesNotMatch(completed.head, /content-length:/i);
    assert.match(completed.head, /X-Up: yes\r\n/);
    assert.equal(completed.body, "onetwothree");
    assert.equal(completed.complete, true);
    assert.equal(truncated.body, "onetwothree");
    assert.equal(truncated.complete, false);
  } finally {
    resetHttpHandles();
    await server.worker.terminate();
  }
});

test("http:stop closes agent, pending, and reader handles without affecting unrelated handles", async () => {
  const server = await peer();
  try {
    const base = `http://127.0.0.1:${server.port}`;
    const agent = value("http:agent", [5_000]);
    const keptPending = value("http:request_send", ["GET", `${base}/kept`]);
    const stoppedPending = value("http:request_send", ["GET", `${base}/stopped-pending`]);
    const stoppedReader = (value("http:request_open", ["GET", `${base}/chunk`]) as { reader: unknown }).reader;

    value("http:stop", agent);
    value("http:stop", agent);
    value("http:stop", stoppedPending);
    value("http:stop", stoppedReader);

    assert.equal(fault("http:request_head", stoppedPending).kind, "Closed");
    assert.equal(fault("http:read", stoppedReader).kind, "Closed");

    const head = value("http:request_head", keptPending) as { reader: unknown; status: number };
    assert.equal(head.status, 200);
    assert.deepEqual(value("http:read", head.reader), { bytes: new TextEncoder().encode("ok"), done: true });
    await server.stop();
  } finally {
    resetHttpHandles();
    await server.worker.terminate();
  }
});

test("upload_open rejects bodies and framing headers, and upload routes validate handles and chunk limits", async () => {
  const url = "http://127.0.0.1:1/";
  for (const body of ["hello", new Uint8Array([1, 2, 3])]) {
    assert.equal(fault("http:upload_open", ["POST", url, null, body]).kind, "InvalidArgument");
  }
  for (const [name, headerValue] of [
    ["Content-Length", "0"],
    ["content-length", "5"],
    ["CoNtEnT-lEnGtH", "1"],
    ["Transfer-Encoding", "chunked"],
    ["transfer-encoding", "gzip"],
    ["TRANSFER-ENCODING", "chunked"],
  ]) {
    assert.equal(fault("http:upload_open", ["POST", url, { [name]: headerValue }]).kind, "InvalidArgument");
    assert.equal(fault("http:upload_open", ["POST", url, [{ name, value: headerValue }]]).kind, "InvalidArgument");
  }
  const agent = value("http:agent", [100]);
  assert.equal(fault("http:upload_chunk", [agent, "x"]).kind, "InvalidArgument");
  assert.equal(fault("http:upload_finish", agent).kind, "InvalidArgument");
  assert.equal(fault("http:upload_chunk", [987654321, "x"]).kind, "Closed");
  assert.equal(fault("http:upload_finish", 987654321).kind, "Closed");

  const server = await chunkedPeer();
  try {
    const id = value("http:upload_open", ["POST", `http://127.0.0.1:${server.port}/big`]);
    value("http:upload_chunk", [id, new TextEncoder().encode("before")]);
    assert.equal(fault("http:upload_chunk", [id, new Uint8Array(1_048_577)]).kind, "InvalidArgument");
    value("http:upload_chunk", [id, new TextEncoder().encode("-after")]);
    const pending = value("http:upload_finish", id);
    const head = value("http:request_head", pending) as { status: number };
    assert.equal(head.status, 200);
    const result = await server.stop() as { uploads: Array<{ body: string; complete: boolean }> };
    assert.equal(result.uploads.length, 1);
    assert.equal(result.uploads[0].body, "before-after");
    assert.equal(result.uploads[0].complete, true);
  } finally {
    resetHttpHandles();
    await server.worker.terminate();
  }
});
