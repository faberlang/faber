// Node loopback coverage for worker-backed WebSocket client routes.
import assert from "node:assert/strict";
import { once } from "node:events";
import { Worker } from "node:worker_threads";
import { test } from "node:test";
import { routeHandler } from "./index.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string; path: string } };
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
async function loopbackWebSocket(): Promise<{ worker: Worker; port: number; stop: () => Promise<void> }> {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const http = require('node:http');
    const crypto = require('node:crypto');
    const server = http.createServer();
    const sockets = new Set();
    server.on('connection', socket => { sockets.add(socket); socket.on('close', () => sockets.delete(socket)); });
    server.on('upgrade', (req, socket) => {
      const accept = crypto.createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
      socket.write('HTTP/1.1 101 Switching Protocols\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\nSec-WebSocket-Accept: ' + accept + '\\r\\n\\r\\n');
      let buffered = Buffer.alloc(0);
      socket.on('data', chunk => {
        buffered = Buffer.concat([buffered, chunk]);
        if (buffered.length < 6) return;
        const len = buffered[1] & 127;
        if (buffered.length < 2 + 4 + len) return;
        const mask = buffered.subarray(2, 6);
        const payload = Buffer.from(buffered.subarray(6, 6 + len));
        for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i % 4];
        const opcode = buffered[0] & 15;
        const frame = Buffer.concat([Buffer.from([0x80 | opcode, payload.length]), payload]);
        socket.write(frame);
        buffered = buffered.subarray(6 + len);
      });
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', msg => { if (msg === 'stop') { for (const socket of sockets) socket.destroy(); server.close(() => parentPort.postMessage('stopped')); } });
  `;
  const worker = new Worker(source, { eval: true });
  const [port] = await once(worker, "message");
  return { worker, port: port as number, stop: async () => { worker.postMessage("stop"); await once(worker, "message"); await worker.terminate(); } };
}

test("WebSocket client routes connect, exchange text, and close via a loopback peer", async () => {
  const peer = await loopbackWebSocket();
  let id: unknown;
  try {
    id = value("websocket:connect", `ws://127.0.0.1:${peer.port}/echo`);
    assert.equal(value("websocket:send", [id, "hello"]), undefined);
    assert.deepEqual(value("websocket:receive", id), { text: "hello", done: false });
    assert.equal(value("websocket:close", id), undefined);
    assert.equal(routeHandler("websocket:accept"), undefined);
  } finally {
    if (id !== undefined) value("websocket:close", id);
    await peer.stop();
  }
});

test("WebSocket split connect routes retain a pending handshake in the worker", async () => {
  const peer = await loopbackWebSocket();
  let id: unknown;
  try {
    id = value("websocket:connect_open", `ws://127.0.0.1:${peer.port}/split`);
    assert.equal(value("websocket:connect_finish", id), undefined);
    assert.equal(value("websocket:send_bytes", [id, Uint8Array.from([65, 66])]), undefined);
    const reply = value("websocket:receive", id) as { bytes: Uint8Array };
    assert.deepEqual(reply.bytes, Uint8Array.from([65, 66]));
  } finally {
    if (id !== undefined) value("websocket:close", id);
    await peer.stop();
  }
});
