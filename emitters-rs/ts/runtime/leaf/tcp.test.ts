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

test("TLS server name override is sent to the peer", async () => {
  const source = `
    const { parentPort } = require('node:worker_threads');
    const tls = require('node:tls');
    const server = tls.createServer({ key: ${JSON.stringify('-----BEGIN PRIVATE KEY-----\nMIIEvwIBADANBgkqhkiG9w0BAQEFAASCBKkwggSlAgEAAoIBAQC6BlyXK1854yen\nJ6frG5Rq4GBsY1Hcd171SogzNgmf/BTLzw6kxdgd64ORlnYdF1yfW4FUgIfiUFEG\nZqlHhI9KTPf8nJlXWpE6D5I283cuKDnmP6S5uK45qmfQ1hj+Hq1Blq2RlKZPCM03\nP8A+Yh9TE1YrnQT5JmLim/b4mtm2yA3+evCSnXuqhmiePk4Px3ChtpBi/VcrALHn\nxhp1a1AZs6aqCgpF15zHQQjqMVEHq1IFUWFdZ7+5R8YOCwyc7uoUYsNKOZwX5U60\n7aeC041FPJ6428qD2RnNUbcdYrUCKjgMF9hXyPWiVieHK7j1OwBHyy0zgvluAQPP\nO2Ji9xslAgMBAAECggEAAngApRHyiNRiq5V7ZUOfr95r8SxNQxGDfVpgndte+9RO\n21iTX2zvvg/o1lcKmL69YDEI8ZvmEcMSnDTjFLul4izM0rmqUE43pK9dt6R6Ba8L\ne6qHD17r0wCXsZ4RxVeXYYo0If04ys45WP0b2kgXldTpHRmPnhXcFJlQyQJXFtWh\njP6GJKfnEdguekH1EMYTfcNNzkgr5M5FO76TnC/q11k5PMfFqr+fz63xA+PfvE6S\n5OaSbPjAGWo4F60oyqGSdBlGQedDvT0ZHgfrQ0cCf/yJd/TmzLW03rXKmCm6gtZ+\nRAAbz1TrDHZ99U1xZxL8r5IdGS3eCAfjaIrteApgMQKBgQDcsejsAGJL0CJ5ayc+\nfdKctf0c12xT/M2uOrzClndO/BR6gnqRG3mXfAYgWivIvHbayULH0/ICGUHZWS29\n4gsE0VxXIX4iQoW5oxu2VInRHBqKH5AnoadpSIE0wgoWZCvAj222BlravrUg9Lvv\n4P+l2kQDHC7NUTdnx6TS/bHt1QKBgQDXyJyS1Jc/hwTXmM2HTCgcmI+PxrwnnIcJ\nQ5KMHJvXiS7bgUHIoWok/i+9awqSnazwEVCCRX1fY3Ft4LhgrDanLg9eWLPtp4Et\n3ckGiTtN7rI+1o5NRa2n3EJBLKwWLBWKscGEIRd1NlNq2rnAPm2bwPVFOyyrS9Ti\nw7fRHaUQEQKBgQC6NIWgscY9zxN3PHh1GnYb8NTpg70Ls+3aRgbDa26ovrmMkBBX\n5EWYEXWd0FbG3HSvrkXhEitLqAHOH5cfcdv4KajufvzMbTIk6cDU+sj5HOwrg+v9\n9D+q7hjN6bXXJJdhteJMRVpc27E5aCQ1hbJNPjZKJXo7k33a2zBvMMvyLQKBgQCM\niFDAp8fhTdPvfcrNROISzaEh6DJ+MckYVXPJ4I/2bZegyavIOKfic9Evsdju59XL\ne9tNHGisiR1EjEhIXaAyfSLxNR/ptV/COWFE6nc/KCfaGO4QkUKpwh88RxXEUu2s\nqFv563tVkQ3+13iGJaJJAAA9GG7dGMQK86BxhrcLoQKBgQCOrdpONlPynqBLrrfv\ndz/jnDKW/ZDXvKBNRuHxJVkLnjcvSnS+IclvTKJHN1WZXHgUf5ydgVHlUuv99ibF\nuR0OjtGB3W9xQjhuI2RBPqKSpUY+yq/KCPxVw0TJrJ7+vLp7ijnKC0GdPpOmLr/J\nRW0yfUSHxrkFoZC9uQRim+lxAQ==\n-----END PRIVATE KEY-----\n')}, cert: ${JSON.stringify('-----BEGIN CERTIFICATE-----\nMIIC/jCCAeagAwIBAgIULS09wHT4jZyJJI7WLrH+QQOPf/QwDQYJKoZIhvcNAQEL\nBQAwFDESMBAGA1UEAwwJbG9jYWxob3N0MB4XDTI2MTIyODAwMzczMVoXDTM2MTIy\nNTAwMzczMVowFDESMBAGA1UEAwwJbG9jYWxob3N0MIIBIjANBgkqhkiG9w0BAQEF\nAAOCAQ8AMIIBCgKCAQEAugZclytfOeMnpyen6xuUauBgbGNR3Hde9UqIMzYJn/wU\ny88OpMXYHeuDkZZ2HRdcn1uBVICH4lBRBmapR4SPSkz3/JyZV1qROg+SNvN3Lig5\n5j+kubiuOapn0NYY/h6tQZatkZSmTwjNNz/APmIfUxNWK50E+SZi4pv2+JrZtsgN\n/nrwkp17qoZonj5OD8dwobaQYv1XKwCx58YadWtQGbOmqgoKRdecx0EI6jFRB6tS\nBVFhXWe/uUfGDgsMnO7qFGLDSjmcF+VOtO2ngtONRTyeuNvKg9kZzVG3HWK1Aio4\nDBfYV8j1olYnhyu49TsAR8stM4L5bgEDzztiYvcbJQIDAQABo0gwRjAdBgNVHQ4E\nFgQU0/qjwcQIMenc9Ka8cOQILYdBB9AwDwYDVR0TAQH/BAUwAwEB/zAUBgNVHREE\nDTALgglsb2NhbGhvc3QwDQYJKoZIhvcNAQELBQADggEBAAZPoarYIYbHHPB0mzBd\nWmtSMjWMblmVhfG1qNVvOxqeCjc3qusS+nfg3EYgc/aeWkS2Pl0bxiOqjHgAGuFN\n6lap3wZw+ApwHIa6zvwyGNyfmAmMfe42DJsxEI1cpu+Dqwo+Q85ghoYvBcfn0UUW\nfRO8V2Y8k5yzrPyeICx00cig2hyEx8cAfVM0rHMJvozEvz1axXDKQ1raDC8TqkRc\nBTd8Yoz+4i9G2ej6tcn7+gJHvI3gxuRX+QO6DDcSlHYfXSCMl8zNHUhbLgO+s19j\nhCQDM93ZpO2uO6Tq09Yms6rJ08AnSEZTQxw8JWy3q87l0UDL6MetwtHREWngdbHI\nFIs=\n-----END CERTIFICATE-----\n')} }, (socket) => {
      parentPort.postMessage(socket.servername);
      socket.end();
    });
    server.listen(0, '127.0.0.1', () => parentPort.postMessage(server.address().port));
    parentPort.on('message', () => server.close(() => parentPort.postMessage('stopped')));
  `;
  const worker = new Worker(source, { eval: true });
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
