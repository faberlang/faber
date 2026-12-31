import assert from "node:assert/strict";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createTsChecker, tryLoadTypeScript } from "./checker.mjs";
import {
  COORD_DRAIN_ROUTE,
  COORD_REGISTER_ROUTE,
  DECODER_SHRINK_THRESHOLD,
  DEFAULT_TTL,
  FLAG_END_STREAM,
  FrameDecoder,
  FrameKind,
  HEADER_LEN,
  MAX_LSA_ENDPOINTS,
  MAX_VALUE_DEPTH,
  decodeDbdSummary,
  decodeEndpointDbd,
  decodeLsa,
  decodeValue,
  decodeValueTyped,
  decodeWindowUpdate,
  encodeDbdSummary,
  encodeEndpointDbd,
  encodeLsa,
  encodeLsaWithEndpoints,
  encodeRawFrame,
  encodeValueVec,
  encodeWindowUpdate,
  fchFloat,
  fnv1a64,
  makeValueFrame,
  validMeshEndpoint,
  workerRoute,
} from "./fch1.mjs";
import { runWorker } from "./worker.mjs";

test("FCH1 28-byte header layout matches canonical LE specification", () => {
  const payload = Buffer.from([1, 2, 3]);
  const wire = encodeRawFrame({
    kind: FrameKind.Open,
    flags: FLAG_END_STREAM,
    ttl: 128,
    hops: 2,
    conv_id: 0x01020304,
    seq: 0x05060708,
    deadline_ms: 5000,
    route: "corpus:w/ts-1",
    payload,
  });

  assert.equal(wire.subarray(0, 4).toString("ascii"), "FCH1");
  assert.equal(wire[4], FrameKind.Open);
  assert.equal(wire[5], FLAG_END_STREAM);
  assert.equal(wire[6], 128);
  assert.equal(wire[7], 2);
  assert.equal(wire.readUInt32LE(8), 0x01020304);
  assert.equal(wire.readUInt32LE(12), 0x05060708);
  assert.equal(wire.readUInt32LE(16), 5000);
  assert.equal(wire.readUInt16LE(20), Buffer.byteLength("corpus:w/ts-1", "utf8"));
  assert.equal(wire.readUInt16LE(22), 0);
  assert.equal(wire.readUInt32LE(24), 3);
  assert.equal(
    wire.subarray(HEADER_LEN, HEADER_LEN + 13).toString("utf8"),
    "corpus:w/ts-1",
  );
  assert.deepEqual(wire.subarray(HEADER_LEN + 13), payload);
});

test("FCH1 8-tag Value codec round-trips chunked frames and rejects invalid input", () => {
  const value = {
    nil: null,
    bool: true,
    int: -42000000000,
    bigInt: 9223372036854775807n,
    float: fchFloat(3.5),
    str: "hello channel",
    bytes: Buffer.from([0, 1, 127, 255]),
    list: [1, "two", false],
    nested: { k: 99 },
  };
  const f1 = makeValueFrame(
    FrameKind.Open,
    FLAG_END_STREAM,
    DEFAULT_TTL,
    7,
    0,
    "@org/svc:op",
    value,
  );
  const f2 = {
    kind: FrameKind.WindowUpdate,
    flags: 0,
    ttl: 1,
    hops: 0,
    conv_id: 7,
    seq: 1,
    deadline_ms: 5000,
    route: "",
    payload: encodeWindowUpdate(262144),
  };
  const f3 = {
    kind: FrameKind.Done,
    flags: 0,
    ttl: 1,
    hops: 3,
    conv_id: 7,
    seq: 2,
    deadline_ms: 0,
    route: "",
    payload: Buffer.alloc(0),
  };

  assert.equal(encodeValueVec(null).length, 0);
  assert.equal(decodeValue(Buffer.alloc(0)), null);

  const wire = Buffer.concat([encodeRawFrame(f1), encodeRawFrame(f2), encodeRawFrame(f3)]);
  const dec = new FrameDecoder();
  const out = [];
  for (let i = 0; i < wire.length; i += 5) {
    dec.push(wire.subarray(i, Math.min(i + 5, wire.length)));
    let frame;
    while ((frame = dec.nextFrame()) !== null) {
      out.push(frame);
    }
  }
  assert.equal(out.length, 3);
  const decoded = decodeValue(out[0].payload);
  assert.equal(decoded.nil, null);
  assert.equal(decoded.bool, true);
  assert.equal(decoded.int, -42000000000);
  assert.equal(decoded.bigInt, 9223372036854775807n);
  assert.equal(decoded.float, 3.5);
  assert.equal(decoded.str, "hello channel");
  assert.deepEqual(decoded.bytes, Buffer.from([0, 1, 127, 255]));
  assert.deepEqual(decoded.list, [1, "two", false]);
  assert.equal(decoded.nested.k, 99);

  const typed = decodeValueTyped(out[0].payload);
  const floatEntry = typed.value.find(([k]) => k === "float")[1];
  assert.equal(floatEntry.tag, 7);
  assert.equal(floatEntry.value, 3.5);

  assert.equal(decodeWindowUpdate(out[1].payload), 262144);
  assert.equal(decodeValue(out[2].payload), null);

  // Nested depth > MAX_VALUE_DEPTH rejected.
  let deep = null;
  for (let i = 0; i < MAX_VALUE_DEPTH + 6; i++) {
    deep = [deep];
  }
  const deepBytes = encodeValueVec(deep);
  assert.throws(() => decodeValue(deepBytes), /depth exceeded/);

  // Trailing bytes and bad tag rejected.
  assert.throws(() => decodeValue(Buffer.from([0, 0])), /trailing bytes/);
  assert.throws(() => decodeValue(Buffer.from([99])), /invalid value tag/);

  // Bad magic & bad kind rejected.
  const badMagic = Buffer.alloc(HEADER_LEN);
  badMagic.write("BAD!");
  const decBad = new FrameDecoder();
  decBad.push(badMagic);
  assert.throws(() => decBad.nextFrame(), /bad channel frame magic/);

  const badKind = Buffer.alloc(HEADER_LEN);
  badKind.write("FCH1");
  badKind[4] = 250;
  const decKind = new FrameDecoder();
  decKind.push(badKind);
  assert.throws(() => decKind.nextFrame(), /invalid channel frame kind/);

  // Buffer shrinks after large frame.
  const big = encodeRawFrame({
    kind: FrameKind.Item,
    flags: 0,
    ttl: 16,
    hops: 1,
    conv_id: 1,
    seq: 0,
    deadline_ms: 0,
    route: "",
    payload: Buffer.alloc(256 * 1024, 0xab),
  });
  const decBig = new FrameDecoder();
  decBig.push(big);
  const got = decBig.nextFrame();
  assert.equal(got.payload.length, 256 * 1024);
  assert.ok(decBig.capacity() <= DECODER_SHRINK_THRESHOLD * 2);
});

test("LSA, DBD, endpoint trailer, and FNV-1a match faber-channel-wire golden bytes", () => {
  const neighbors = [1, 4, 17, 1024];
  const routes = ["@mesh/n-0:compute", "@mesh/pool:work"];
  const wire = encodeLsa(42, 1700000000000n, 9n, neighbors, routes);
  const dec = decodeLsa(wire);
  assert.deepEqual(dec, {
    origin: 42,
    incarnation: 1700000000000n,
    seq: 9n,
    neighbors,
    routes,
    endpoints: [],
  });
  assert.equal(decodeLsa(wire.subarray(0, wire.length - 1)), null);

  // Endpoint trailer golden bytes matching routing_test.rs.
  const legacy = encodeLsa(1, 2n, 3n, [], []);
  const withEp = encodeLsaWithEndpoints(1, 2n, 3n, [], [], ["tcp://a:1"]);
  const expectedEp = Buffer.concat([legacy, Buffer.from("EP\x01\x01\x09\x00tcp://a:1", "latin1")]);
  assert.deepEqual(withEp, expectedEp);
  assert.deepEqual(decodeLsa(withEp).endpoints, ["tcp://a:1"]);
  assert.equal(encodeLsaWithEndpoints(0, 0, 0, [], [], Array(MAX_LSA_ENDPOINTS + 1).fill("tcp://a:1")), null);

  // Endpoint validation parity.
  for (const ep of [
    "tcp://example.com:123",
    "tls://127.0.0.1:443",
    "ws://[::1]:8080/path",
    "wss://example.com:443/",
  ]) {
    assert.equal(validMeshEndpoint(ep), true, ep);
  }
  for (const ep of [
    "file:///tmp/x",
    "tcp://user@host:1",
    "tcp://host:0",
    "tcp://0.0.0.0:1",
    "tcp://[::]:1",
    "tcp://host:1/path",
    "ws://host:1/?x",
    "ws://host:1/#x",
  ]) {
    assert.equal(validMeshEndpoint(ep), false, ep);
  }

  // DBD bitmap golden bytes matching routing_test.rs.
  const entries = [];
  for (let i = 0; i < 10; i++) {
    entries.push([i, 2n, 3n, i === 0 || i === 7 || i === 8]);
  }
  const dbdLegacy = encodeDbdSummary(entries.map(([o, i, s]) => [o, i, s]));
  const dbdExpected = Buffer.concat([dbdLegacy, Buffer.from([0x45, 0x50, 0x01, 0x81, 0x01])]);
  assert.deepEqual(encodeEndpointDbd(entries), dbdExpected);
  assert.deepEqual(decodeEndpointDbd(dbdExpected), entries);
  assert.deepEqual(decodeDbdSummary(dbdLegacy), entries.map(([o, i, s]) => [o, i, s]));

  assert.equal(fnv1a64("@mesh/n-1:compute"), fnv1a64("@mesh/n-1:compute"));
  assert.notEqual(fnv1a64("@mesh/n-1:compute"), fnv1a64("@mesh/n-2:compute"));
});

test("TypeScript checker validates single-file, type errors, multi-file ESM, and @faber/runtime", () => {
  const hasTs = tryLoadTypeScript() !== null;
  const checker = createTsChecker();
  try {
    assert.ok(checker.fileCount > 10, "expected @faber/runtime files loaded");
    if (hasTs) {
      assert.equal(checker.mode, "typescript");
      assert.match(checker.toolchainId, /^typescript-/);
    }

    // Valid single-file TS.
    const okSingle = checker.check({
      job_id: "j1",
      case_id: "single-ok",
      target: "ts",
      tier: "check",
      entry: "main.ts",
      files: [{ path: "main.ts", content: "export const answer: number = 42;\n" }],
    });
    assert.equal(okSingle.ok, true, okSingle.diagnostics);
    assert.equal(okSingle.exit_code, 0);
    assert.equal(okSingle.phase, "check");

    // Same path overwritten with type error (proves no stale cache across jobs).
    const badType = checker.check({
      job_id: "j2",
      case_id: "single-bad",
      target: "ts",
      tier: "check",
      entry: "main.ts",
      files: [{ path: "main.ts", content: 'export const answer: number = "not-a-number";\n' }],
    });
    if (hasTs) {
      assert.equal(badType.ok, false);
      assert.match(badType.diagnostics, /TS2322/);
      assert.equal(badType.exit_code, null);
    }

    // Overwritten back to valid.
    const okAgain = checker.check({
      job_id: "j3",
      case_id: "single-ok-again",
      target: "ts",
      tier: "check",
      entry: "main.ts",
      files: [{ path: "main.ts", content: "export const answer: number = 7;\n" }],
    });
    assert.equal(okAgain.ok, true, okAgain.diagnostics);

    // Multi-file virtual ESM package with `@faber/runtime` and `@faber/runtime/*` imports.
    const multiPkg = checker.check({
      job_id: "j4",
      case_id: "multi-pkg",
      target: "ts",
      tier: "check",
      entry: "src/main.ts",
      files: [
        {
          path: "src/math.ts",
          content: "export function add(a: number, b: number): number { return a + b; }\n",
        },
        {
          path: "src/main.ts",
          content: [
            'import { display } from "@faber/runtime";',
            'import type { Result } from "@faber/runtime/result";',
            'import { add } from "./math.js";',
            "function formatResult(r: Result<number, string>): string {",
            '  return r.ok ? display.value(r.value, "numerus") : r.error;',
            "}",
            "export const msg: string = formatResult({ ok: true, value: add(2, 3) });",
            "",
          ].join("\n"),
        },
      ],
    });
    assert.equal(multiPkg.ok, true, multiPkg.diagnostics);
  } finally {
    checker.dispose();
  }
});

test("node-strip-ts fallback validates syntax and rejects malformed TS", () => {
  const checker = createTsChecker({ forceFallback: true });
  try {
    assert.equal(checker.mode, "node-strip-ts");
    assert.equal(checker.toolchainId, "node-strip-ts");

    const ok = checker.check({
      job_id: "fb1",
      case_id: "fb-ok",
      target: "ts",
      tier: "check",
      entry: "main.ts",
      files: [{ path: "main.ts", content: "export const x: number = 1;\n" }],
    });
    assert.equal(ok.ok, true, ok.diagnostics);

    const bad = checker.check({
      job_id: "fb2",
      case_id: "fb-bad",
      target: "ts",
      tier: "check",
      entry: "main.ts",
      files: [{ path: "main.ts", content: "export const x: = ;\n" }],
    });
    assert.equal(bad.ok, false);
    assert.ok(bad.diagnostics.length > 0);
  } finally {
    checker.dispose();
  }
});

test("loopback Unix socket mock coordinator completes registration, jobs, ping, and drain", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "fch1-ts-worker-"));
  const sockPath = path.join(tmpDir, "coord.sock");
  const coordNodeId = 65000;
  const workerId = "ts-test-1";
  const hasTs = tryLoadTypeScript() !== null;

  let receivedRegister = null;
  let receivedDrain = null;
  let workerRouteSeen = null;
  let pongSeq = null;
  const jobResponses = new Map();

  const send = (socket, frame) => {
    if (!socket.destroyed) socket.write(encodeRawFrame(frame));
  };

  let coordSocket = null;
  let pendingResolve = null;
  const sendJob = (convId, req) =>
    new Promise((resolve) => {
      pendingResolve = (frame) => {
        const resp = decodeValue(frame.payload);
        jobResponses.set(req.job_id, resp);
        resolve(resp);
      };
      send(
        coordSocket,
        makeValueFrame(
          FrameKind.Open,
          FLAG_END_STREAM,
          DEFAULT_TTL,
          convId,
          0,
          workerRoute(workerId),
          req,
        ),
      );
    });

  const ac = new AbortController();
  let jobsPromise = null;

  const server = net.createServer((socket) => {
    coordSocket = socket;
    const dec = new FrameDecoder();
    socket.on("data", (chunk) => {
      dec.push(chunk);
      let frame;
      while ((frame = dec.nextFrame()) !== null) {
        if (frame.kind === FrameKind.Hello) {
          const hello = decodeValue(frame.payload);
          assert.equal(hello.kind, "mesh");
          assert.equal(hello.node_id, 1);
          send(
            socket,
            makeValueFrame(FrameKind.Hello, 0, 1, 0, 0, "", {
              kind: "mesh",
              lsa_endpoints: 1,
              node_id: coordNodeId,
            }),
          );
          send(socket, {
            kind: FrameKind.Lsa,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: "",
            payload: encodeLsa(coordNodeId, 1n, 1n, [1], [COORD_REGISTER_ROUTE, COORD_DRAIN_ROUTE]),
          });
        } else if (frame.kind === FrameKind.Lsa) {
          const lsa = decodeLsa(frame.payload);
          if (lsa.routes.includes(workerRoute(workerId))) {
            workerRouteSeen = workerRoute(workerId);
          }
        } else if (frame.kind === FrameKind.Open && frame.route === COORD_REGISTER_ROUTE) {
          receivedRegister = decodeValue(frame.payload);
          send(
            socket,
            makeValueFrame(FrameKind.Item, FLAG_END_STREAM, 1, frame.conv_id, 0, "", {
              accepted: true,
              reason: null,
            }),
          );
          // Run ping + 3 jobs once registered.
          jobsPromise = (async () => {
            send(socket, {
              kind: FrameKind.Ping,
              flags: 0,
              ttl: 1,
              hops: 0,
              conv_id: 0,
              seq: 77,
              deadline_ms: 0,
              route: "",
              payload: Buffer.alloc(0),
            });
            await sendJob(2, {
              job_id: "loop-ok",
              case_id: "ok",
              target: "ts",
              tier: "check",
              entry: "main.ts",
              files: [{ path: "main.ts", content: "export const n: number = 10;\n" }],
              args: [],
              stdin: null,
              timeout_ms: 5000,
            });
            await sendJob(4, {
              job_id: "loop-err",
              case_id: "err",
              target: "ts",
              tier: "check",
              entry: "main.ts",
              files: [{ path: "main.ts", content: 'export const n: number = "oops";\n' }],
              args: [],
              stdin: null,
              timeout_ms: 5000,
            });
            await sendJob(6, {
              job_id: "loop-multi",
              case_id: "multi",
              target: "ts",
              tier: "check",
              entry: "src/main.ts",
              files: [
                { path: "src/util.ts", content: "export const greeting: string = 'hi';\n" },
                {
                  path: "src/main.ts",
                  content:
                    'import { display } from "@faber/runtime";\nimport { greeting } from "./util.js";\nexport const out: string = display.value(greeting, "textus");\n',
                },
              ],
              args: [],
              stdin: null,
              timeout_ms: 5000,
            });
            ac.abort();
          })();
        } else if (frame.kind === FrameKind.Open && frame.route === COORD_DRAIN_ROUTE) {
          receivedDrain = decodeValue(frame.payload);
          send(socket, {
            kind: FrameKind.Done,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: frame.conv_id,
            seq: 0,
            deadline_ms: 0,
            route: "",
            payload: Buffer.alloc(0),
          });
          socket.end();
        } else if (frame.kind === FrameKind.Pong) {
          pongSeq = frame.seq;
        } else if (frame.kind === FrameKind.Item && pendingResolve) {
          const resolve = pendingResolve;
          pendingResolve = null;
          resolve(frame);
        }
      }
    });
  });

  await new Promise((resolve) => server.listen(sockPath, resolve));
  try {
    const worker = await runWorker({
      connect: `unix://${sockPath}`,
      workerId,
      nodeId: 1,
      coordNodeId,
      slots: 2,
      maxInflightBytes: 16 * 1024 * 1024,
      linkTimeoutMs: 5000,
      signal: ac.signal,
    });
    const stats = await worker.done;
    await jobsPromise;

    assert.equal(workerRouteSeen, workerRoute(workerId));
    assert.ok(receivedRegister);
    assert.equal(receivedRegister.protocol_version, 1);
    assert.equal(receivedRegister.worker_id, workerId);
    assert.equal(receivedRegister.node_id, "1");
    assert.equal(receivedRegister.route, workerRoute(workerId));
    assert.equal(receivedRegister.kind, "target");
    assert.equal(receivedRegister.slots, 2);
    assert.equal(receivedRegister.capabilities[0].target, "ts");
    assert.deepEqual(receivedRegister.capabilities[0].tiers, ["check"]);
    assert.equal(receivedRegister.capabilities[0].toolchain_id, stats.toolchainId);

    assert.equal(pongSeq, 77);
    assert.equal(jobResponses.get("loop-ok").ok, true);
    assert.equal(jobResponses.get("loop-multi").ok, true);
    if (hasTs) {
      assert.equal(jobResponses.get("loop-err").ok, false);
      assert.match(jobResponses.get("loop-err").diagnostics, /TS2322/);
    }
    assert.equal(receivedDrain.worker_id, workerId);
    assert.equal(stats.drainSent, true);
    assert.equal(stats.registrations, 1);
  } finally {
    if (coordSocket && !coordSocket.destroyed) coordSocket.destroy();
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
