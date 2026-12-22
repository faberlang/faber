import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { isMainThread, MessageChannel, receiveMessageOnPort, Worker, workerData } from "node:worker_threads";
import { Tensor } from "./tensor.ts";
import { lane_launch } from "./index.ts";

/** Unwrap the success case, naming the failure that arrived instead. */
function chunksOf(result: lane_launch.LaneLaunchResult): lane_launch.LaneChunk[] {
  if (!("chunks" in result)) {
    throw new Error(`expected chunk logs, got ${JSON.stringify(result)}`);
  }
  return result.chunks;
}

function faultOf(result: lane_launch.LaneLaunchResult): { lane: number; error: unknown; writes: lane_launch.LaneChunk[] } {
  if (!("fault" in result)) {
    throw new Error(`expected a recoverable fault, got ${JSON.stringify(result)}`);
  }
  return result.fault;
}

function overlapOf(result: lane_launch.LaneLaunchResult): string {
  if (!("overlap" in result)) {
    throw new Error(`expected an overlap refusal, got ${JSON.stringify(result)}`);
  }
  return result.overlap;
}

test("typed writes publish in chunk order and keep snapshot reads", () => {
  const snapshot = new Tensor([5, 5, 5, 5, 5, 5, 5, 5], [8]);
  const destination = new Tensor(new Array(8).fill(0), [8]);
  const roots = { launch_start: { tensor: snapshot }, out: { tensor: destination, buffer: 1 } };
  const chunks = chunksOf(lane_launch.run(8, 2, roots, (lane, lanes) => {
    assert.equal(lanes.launch_start.get(lane), 5);
    lanes.out.set(lane, lane);
  }));
  assert.equal(chunks.length, 8);
  assert.deepEqual(chunks.flat().map((write) => write.value), [0, 1, 2, 3, 4, 5, 6, 7]);
  lane_launch.publish(roots, chunks);
  assert.deepEqual(destination.data, [0, 1, 2, 3, 4, 5, 6, 7]);
});

test("typed fault keeps the lowest lane prefix", () => {
  const result = lane_launch.run(12, 1, { out: { tensor: new Tensor(new Array(12).fill(0), [12]), buffer: 2 } }, (lane, lanes) => {
    lanes.out.set(lane, lane);
    if (lane === 2 || lane === 9) {
      throw lane;
    }
  });
  const fault = faultOf(result);
  assert.equal(fault.lane, 2);
  assert.equal(fault.error, 2);
  assert.equal(fault.writes.length, 1);
  assert.deepEqual(fault.writes.flat().map((write) => write.index), [0, 1, 2]);
});

test("typed overlap uses byte offsets", () => {
  const result = lane_launch.run(4, 1, { out: { tensor: new Tensor(new Array(4).fill(0), [4]), buffer: 9, elementBytes: 4 } }, (_lane, lanes) => {
    lanes.out.set(0, _lane);
  });
  assert.equal(
    overlapOf(result),
    "buffer 9: chunks 0 and 1 both write bytes 0..4 (lanes must write disjoint ranges)",
  );
});

test("chunk count and ranges are contiguous", () => {
  assert.equal(lane_launch.chunkCount(0, 8), 0);
  assert.equal(lane_launch.chunkCount(3, 8), 3);
  assert.equal(lane_launch.chunkCount(100, 2), 8);
  assert.deepEqual(lane_launch.chunkRanges(17, 2), [
    { start: 0, end: 3 },
    { start: 3, end: 5 },
    { start: 5, end: 7 },
    { start: 7, end: 9 },
    { start: 9, end: 11 },
    { start: 11, end: 13 },
    { start: 13, end: 15 },
    { start: 15, end: 17 },
  ]);
  const ranges = lane_launch.chunkRanges(37, 3);
  for (let at = 1; at < ranges.length; at++) {
    assert.equal(ranges[at - 1].end, ranges[at].start);
  }
});

test("results match at all worker counts", () => {
  const snapshot = new Tensor(new Array(32).fill(10), [32]);
  let reference: number[] | undefined;
  for (const workers of [1, 2, 3, 8, 16]) {
    const output = chunksOf(lane_launch.run(32, workers, { out: { tensor: snapshot } }, (lane, lanes) => {
      assert.equal(lanes.out.get(lane), 10);
      lanes.out.set(lane, lane);
    })).flat().map((write) => write.index);
    if (reference === undefined) {
      reference = output;
    } else {
      assert.deepEqual(output, reference);
    }
  }
});

test("reads share the launch start snapshot", () => {
  const source = new Tensor([3, 5, 8, 13], [4]);
  const destination = new Tensor(new Array(4).fill(0), [4]);
  const roots = { launch_start: { tensor: source }, out: { tensor: destination, buffer: 1, elementBytes: 4 } };
  const chunks = chunksOf(lane_launch.run(4, 3, roots, (lane, lanes) => {
    lanes.out.set(lane, lanes.launch_start.get(lane));
  }));
  assert.deepEqual(chunks.flat().map((write) => write.value), [3, 5, 8, 13]);
  lane_launch.publish(roots, chunks);
  assert.deepEqual(destination.data, [3, 5, 8, 13]);
});

test("rejects cross-chunk overlaps with device text", () => {
  const result = lane_launch.run(4, 1, { out: { tensor: new Tensor(new Array(4).fill(0), [4]), buffer: 7, elementBytes: 1 } }, (_lane, lanes) => {
    lanes.out.set(0, 0);
  });
  assert.equal(
    overlapOf(result),
    "buffer 7: chunks 0 and 1 both write bytes 0..1 (lanes must write disjoint ranges)",
  );
});

test("fault keeps only prefix and reports lowest lane", () => {
  const result = lane_launch.run(12, 1, { out: { tensor: new Tensor(new Array(12).fill(0), [12]), buffer: 7, elementBytes: 1 } }, (lane, lanes) => {
    lanes.out.set(lane, lane);
    if (lane === 2 || lane === 9) {
      throw lane;
    }
  });
  const fault = faultOf(result);
  assert.equal(fault.lane, 2);
  assert.equal(fault.error, 2);
  assert.equal(fault.writes.length, 1);
  assert.deepEqual(fault.writes.flat().map((write) => write.index), [0, 1, 2]);
});

test("allows overlapping writes within one chunk", () => {
  const chunks = chunksOf(lane_launch.run(8, 1, { out: { tensor: new Tensor(new Array(8).fill(0), [8]), buffer: 7, elementBytes: 1 } }, (lane, lanes) => {
    const chunk = Math.floor(lane / 2);
    lanes.out.set(chunk, lane);
    lanes.out.set(chunk, lane);
  }));
  assert.equal(chunks.length, 4);
  assert.deepEqual(chunks.map((chunk) => chunk.length), [4, 4, 4, 4]);
});

test("aliased roots share one buffer and read the launch start snapshot", () => {
  const tensor = new Tensor([7, 7, 7, 7], [4]);
  const roots = { src: { tensor }, dst: { tensor } };
  const chunks = chunksOf(lane_launch.run(4, 1, roots, (lane, lanes) => {
    assert.equal(lanes.src.buffer, lanes.dst.buffer);
    assert.equal(lanes.dst.get(0), 7);
    lanes.dst.set(lane, lane);
  }));
  assert.deepEqual(chunks.flat().map((write) => write.buffer), [0, 0, 0, 0]);
  lane_launch.publish(roots, chunks);
  assert.deepEqual(tensor.data, [0, 1, 2, 3]);
});

test("coordinate access refuses rank mismatch, negative and out-of-range indices", () => {
  const tensor = new Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
  const chunks = chunksOf(lane_launch.run(1, 1, { out: { tensor } }, (_lane, lanes) => {
    assert.throws(() => lanes.out.get([0]), /tensor lane index rank mismatch/);
    assert.throws(() => lanes.out.get([-1, 0]), /tensor lane index is negative/);
    assert.throws(() => lanes.out.get([0, 3]), /tensor lane index outside the launch shape/);
    assert.throws(() => lanes.out.set([-2, 0], 0), /tensor lane index is negative/);
    assert.throws(() => lanes.out.set([2, 0], 0), /tensor lane index outside the launch shape/);
    lanes.out.set([1, 2], 99);
    assert.equal(lanes.out.get([1, 2]), 6);
  }));
  assert.deepEqual(chunks.flat(), [{ buffer: 0, index: 5, value: 99 }]);
});

test("a launch over no lanes yields no chunks and runs no bodies", () => {
  const chunks = chunksOf(lane_launch.run(0, 4, {}, () => {
    throw new Error("no lane should run");
  }));
  assert.deepEqual(chunks, []);
});

test("node worker_threads + SharedArrayBuffer matches in-thread #311 semantics across worker counts", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-lane-worker-"));
  const workerScript = path.join(tmpDir, "worker_entry.ts");
  const indexUrl = new URL("./index.ts", import.meta.url).href;
  const tensorUrl = new URL("./tensor.ts", import.meta.url).href;
  const workerUrl = new URL(`file://${workerScript}`).href;
  fs.writeFileSync(
    workerScript,
    `import { isMainThread, MessageChannel, receiveMessageOnPort, Worker, workerData } from "node:worker_threads";
import { lane_launch } from ${JSON.stringify(indexUrl)};
import { Tensor } from ${JSON.stringify(tensorUrl)};

lane_launch.register("shift", (lane, lanes, captures) => {
  const [bias] = captures;
  const v = lanes.src.get(lane);
  lanes.dst.set(lane, lane === 0 ? v + bias : lanes.src.get(lane - 1) + bias);
});

lane_launch.register("faulty", (lane, lanes) => {
  lanes.out.set(lane, lane + 10);
  if (lane === 9 || lane === 14) {
    throw "fault at lane " + lane;
  }
});

lane_launch.register("overlap", (lane, lanes) => {
  if (lane === 0 || lane === 4) {
    lanes.out.set(0, lane);
  }
});

if (!isMainThread) {
  lane_launch.runWorker(workerData);
}

export function runSuite(workers: number) {
  const nodeApi = { Worker, MessageChannel, receiveMessageOnPort };
  const spec = new URL(${JSON.stringify(workerUrl)});

  const src = new Tensor([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110], [12]);
  const dst = new Tensor(new Array(12).fill(0), [12]);
  const shiftRoots = {
    src: { tensor: src, elementBytes: 4, elementKind: "i32" as const },
    dst: { tensor: dst, elementBytes: 4, elementKind: "i32" as const },
  };
  const shiftRes = lane_launch.runNode(spec, "shift", [3], 12, workers, shiftRoots, nodeApi);
  if (!("chunks" in shiftRes)) throw new Error("expected chunks");
  lane_launch.publish(shiftRoots, shiftRes.chunks);

  const outFault = new Tensor(new Array(16).fill(0), [16]);
  const faultRoots = { out: { tensor: outFault, elementBytes: 4, elementKind: "i32" as const } };
  const faultRes = lane_launch.runNode(spec, "faulty", [], 16, workers, faultRoots, nodeApi);
  if (!("fault" in faultRes)) throw new Error("expected fault");
  lane_launch.publish(faultRoots, faultRes.fault.writes);

  const outOverlap = new Tensor([0], [1]);
  const overlapRoots = { out: { tensor: outOverlap, buffer: 1, elementBytes: 4, elementKind: "i32" as const } };
  const overlapRes = lane_launch.runNode(spec, "overlap", [], 8, workers, overlapRoots, nodeApi);
  if (!("overlap" in overlapRes)) throw new Error("expected overlap");

  return {
    shifted: dst.data,
    faultLane: faultRes.fault.lane,
    faultError: faultRes.fault.error,
    faultOut: outFault.data,
    overlapMsg: overlapRes.overlap,
    overlapOut: outOverlap.data[0],
  };
}
`,
  );

  try {
    const mod = await import(workerUrl);
    for (const workers of [1, 2, 7, 8]) {
      const res = mod.runSuite(workers);
      assert.deepEqual(res.shifted, [3, 3, 13, 23, 33, 43, 53, 63, 73, 83, 93, 103]);
      assert.equal(res.faultLane, 9);
      assert.equal(res.faultError, "fault at lane 9");
      assert.deepEqual(res.faultOut, [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 0, 0, 0, 0, 0]);
      const secondChunk = workers === 1 ? 2 : 4;
      assert.equal(
        res.overlapMsg,
        `buffer 1: chunks 0 and ${secondChunk} both write bytes 0..4 (lanes must write disjoint ranges)`,
      );
      assert.equal(res.overlapOut, 0);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("node worker_threads preserves string/littera, i64, u64, and mixed num values identically to run", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-lane-carrier-"));
  const workerScript = path.join(tmpDir, "worker_entry.ts");
  const indexUrl = new URL("./index.ts", import.meta.url).href;
  const tensorUrl = new URL("./tensor.ts", import.meta.url).href;
  const workerUrl = new URL(`file://${workerScript}`).href;
  fs.writeFileSync(
    workerScript,
    `import { isMainThread, MessageChannel, receiveMessageOnPort, Worker, workerData } from "node:worker_threads";
import { lane_launch } from ${JSON.stringify(indexUrl)};
import { Tensor } from ${JSON.stringify(tensorUrl)};

lane_launch.register("littera_copy", (lane, lanes) => {
  const v = lanes.src.get(lane);
  if (typeof v !== "string") {
    throw new TypeError("expected string element, got " + typeof v);
  }
  lanes.dst.set(lane, v + "!");
});

lane_launch.register("i64_add", (lane, lanes, captures) => {
  const [bias] = captures;
  const v = lanes.src.get(lane);
  lanes.dst.set(lane, v + bias);
});

lane_launch.register("num_identity", (lane, lanes) => {
  lanes.dst.set(lane, lanes.src.get(lane));
});

if (!isMainThread) {
  lane_launch.runWorker(workerData);
}

export function runCarrierSuite(workers: number) {
  const nodeApi = { Worker, MessageChannel, receiveMessageOnPort };
  const spec = new URL(${JSON.stringify(workerUrl)});

  const litSrc = new Tensor(["a", "b", "c", "d", "e", "f", "g", "h"], [8]);
  const litDstNode = new Tensor(new Array(8).fill(""), [8]);
  const litDstInThread = new Tensor(new Array(8).fill(""), [8]);
  const litRootsNode = {
    src: { tensor: litSrc, elementBytes: 4 },
    dst: { tensor: litDstNode, elementBytes: 4 },
  };
  const litRootsInThread = {
    src: { tensor: litSrc, elementBytes: 4 },
    dst: { tensor: litDstInThread, elementBytes: 4 },
  };
  const litResNode = lane_launch.runNode(spec, "littera_copy", [], 8, workers, litRootsNode, nodeApi);
  if (!("chunks" in litResNode)) throw new Error("expected chunks for littera");
  lane_launch.publish(litRootsNode, litResNode.chunks);
  const litResInThread = lane_launch.run(8, workers, litRootsInThread, (lane, lanes) => {
    lanes.dst.set(lane, lanes.src.get(lane) + "!");
  });
  if (!("chunks" in litResInThread)) throw new Error("expected in-thread chunks for littera");
  lane_launch.publish(litRootsInThread, litResInThread.chunks);

  const i64Src = new Tensor([1, 2, 3, 4, 5, 6, 7, 8], [8]);
  const i64DstNode = new Tensor(new Array(8).fill(0), [8]);
  const i64DstInThread = new Tensor(new Array(8).fill(0), [8]);
  const i64RootsNode = {
    src: { tensor: i64Src, elementBytes: 8, elementKind: "i64" as const },
    dst: { tensor: i64DstNode, elementBytes: 8, elementKind: "i64" as const },
  };
  const i64RootsInThread = {
    src: { tensor: i64Src, elementBytes: 8, elementKind: "i64" as const },
    dst: { tensor: i64DstInThread, elementBytes: 8, elementKind: "i64" as const },
  };
  const i64ResNode = lane_launch.runNode(spec, "i64_add", [10], 8, workers, i64RootsNode, nodeApi);
  if (!("chunks" in i64ResNode)) throw new Error("expected chunks for i64");
  lane_launch.publish(i64RootsNode, i64ResNode.chunks);
  const i64ResInThread = lane_launch.run(8, workers, i64RootsInThread, (lane, lanes) => {
    lanes.dst.set(lane, lanes.src.get(lane) + 10);
  });
  if (!("chunks" in i64ResInThread)) throw new Error("expected in-thread chunks for i64");
  lane_launch.publish(i64RootsInThread, i64ResInThread.chunks);

  const u64Src = new Tensor([10, 20, 30, 40], [4]);
  const u64DstNode = new Tensor(new Array(4).fill(0), [4]);
  const u64DstInThread = new Tensor(new Array(4).fill(0), [4]);
  const u64RootsNode = {
    src: { tensor: u64Src, elementBytes: 8, elementKind: "u64" as const },
    dst: { tensor: u64DstNode, elementBytes: 8, elementKind: "u64" as const },
  };
  const u64RootsInThread = {
    src: { tensor: u64Src, elementBytes: 8, elementKind: "u64" as const },
    dst: { tensor: u64DstInThread, elementBytes: 8, elementKind: "u64" as const },
  };
  const u64ResNode = lane_launch.runNode(spec, "i64_add", [5], 4, workers, u64RootsNode, nodeApi);
  if (!("chunks" in u64ResNode)) throw new Error("expected chunks for u64");
  lane_launch.publish(u64RootsNode, u64ResNode.chunks);
  const u64ResInThread = lane_launch.run(4, workers, u64RootsInThread, (lane, lanes) => {
    lanes.dst.set(lane, lanes.src.get(lane) + 5);
  });
  if (!("chunks" in u64ResInThread)) throw new Error("expected in-thread chunks for u64");
  lane_launch.publish(u64RootsInThread, u64ResInThread.chunks);

  const numSrc = new Tensor([1, 2n, 3, 4n], [4]);
  const numDstNode = new Tensor<number | bigint>(new Array(4).fill(0), [4]);
  const numDstInThread = new Tensor<number | bigint>(new Array(4).fill(0), [4]);
  const numRootsNode = {
    src: { tensor: numSrc, elementBytes: 8, elementKind: "num" as const },
    dst: { tensor: numDstNode, elementBytes: 8, elementKind: "num" as const },
  };
  const numRootsInThread = {
    src: { tensor: numSrc, elementBytes: 8, elementKind: "num" as const },
    dst: { tensor: numDstInThread, elementBytes: 8, elementKind: "num" as const },
  };
  const numResNode = lane_launch.runNode(spec, "num_identity", [], 4, workers, numRootsNode, nodeApi);
  if (!("chunks" in numResNode)) throw new Error("expected chunks for num");
  lane_launch.publish(numRootsNode, numResNode.chunks);
  const numResInThread = lane_launch.run(4, workers, numRootsInThread, (lane, lanes) => {
    lanes.dst.set(lane, lanes.src.get(lane));
  });
  if (!("chunks" in numResInThread)) throw new Error("expected in-thread chunks for num");
  lane_launch.publish(numRootsInThread, numResInThread.chunks);

  return {
    litNode: litDstNode.data,
    litInThread: litDstInThread.data,
    i64Node: i64DstNode.data,
    i64InThread: i64DstInThread.data,
    u64Node: u64DstNode.data,
    u64InThread: u64DstInThread.data,
    numNode: numDstNode.data,
    numInThread: numDstInThread.data,
  };
}
`,
  );

  try {
    const mod = await import(workerUrl);
    for (const workers of [1, 2, 7]) {
      const res = mod.runCarrierSuite(workers);
      assert.deepEqual(res.litNode, ["a!", "b!", "c!", "d!", "e!", "f!", "g!", "h!"]);
      assert.deepEqual(res.litNode, res.litInThread);
      assert.deepEqual(res.i64Node, [11, 12, 13, 14, 15, 16, 17, 18]);
      assert.deepEqual(res.i64Node, res.i64InThread);
      assert.deepEqual(res.u64Node, [15, 25, 35, 45]);
      assert.deepEqual(res.u64Node, res.u64InThread);
      assert.deepEqual(res.numNode, [1, 2n, 3, 4n]);
      assert.deepEqual(res.numNode, res.numInThread);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("node worker_threads wakes immediately and throws when a worker exits unexpectedly", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-lane-crash-"));
  const workerScript = path.join(tmpDir, "worker_crash.ts");
  const indexUrl = new URL("./index.ts", import.meta.url).href;
  const tensorUrl = new URL("./tensor.ts", import.meta.url).href;
  const workerUrl = new URL(`file://${workerScript}`).href;
  fs.writeFileSync(
    workerScript,
    `import { isMainThread, MessageChannel, receiveMessageOnPort, Worker, workerData } from "node:worker_threads";
import { lane_launch } from ${JSON.stringify(indexUrl)};
import { Tensor } from ${JSON.stringify(tensorUrl)};

lane_launch.register("crash_in_worker", (lane, lanes) => {
  if (!isMainThread) {
    process.exit(2);
  }
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
  lanes.out.set(lane, lane);
});

if (!isMainThread) {
  lane_launch.runWorker(workerData);
}

export function runCrash() {
  const nodeApi = { Worker, MessageChannel, receiveMessageOnPort };
  const spec = new URL(${JSON.stringify(workerUrl)});
  const out = new Tensor(new Array(8).fill(0), [8]);
  return lane_launch.runNode(spec, "crash_in_worker", [], 8, 2, { out: { tensor: out, elementBytes: 4, elementKind: "i32" } }, nodeApi);
}
`,
  );

  try {
    const mod = await import(workerUrl);
    assert.throws(() => mod.runCrash(), /lane worker exited or failed unexpectedly/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("lane slice traps on a non-positive step and invalid empty bounds", () => {
  const grid = new Tensor([0, 1, 2, 3, 4, 5, 6, 7], [2, 4]);
  const trap = (spec: { lo: number; hi: number; inclusive: boolean; step?: number }): string => {
    const result = lane_launch.run(1, 1, { grid: { tensor: grid } }, (_lane, lanes) => {
      lanes.grid.slice([0, spec]);
    });
    return (faultOf(result).error as Error).message;
  };
  // A non-positive step must trap before the range loop can spin.
  assert.equal(trap({ lo: 0, hi: 4, inclusive: false, step: 0 }), "range step must be positive");
  assert.equal(trap({ lo: 0, hi: 4, inclusive: false, step: -2 }), "range step must be positive");
  // An empty range still validates its bounds: negative, inverted, or past the axis.
  assert.equal(trap({ lo: -1, hi: -1, inclusive: false }), "tensor lane index outside the launch shape");
  assert.equal(trap({ lo: 2, hi: 0, inclusive: false }), "tensor lane index outside the launch shape");
  assert.equal(trap({ lo: 5, hi: 4, inclusive: false }), "tensor lane index outside the launch shape");
  assert.equal(trap({ lo: 4, hi: 4, inclusive: true }), "tensor lane index outside the launch shape");
  assert.equal(trap({ lo: 5, hi: 6, inclusive: false }), "tensor lane index outside the launch shape");
  // A valid empty range at the far edge still slices to a zero-extent axis.
  const empty = lane_launch.run(1, 1, { grid: { tensor: grid } }, (_lane, lanes) => {
    assert.deepEqual(lanes.grid.slice([0, { lo: 4, hi: 4, inclusive: false }]).shape, [0]);
  });
  assert.ok("chunks" in empty);
});

test("lane slice windows read the launch-start snapshot", () => {
  const grid = new Tensor([0, 1, 2, 3, 4, 5, 6, 7], [2, 4]);
  const out = new Tensor(new Array(2).fill(0), [2]);
  const roots = { grid: { tensor: grid }, out: { tensor: out, buffer: 1 } };
  const seen: number[][] = [];
  const chunks = chunksOf(lane_launch.run(2, 1, roots, (lane, lanes) => {
    // `grid[lane, 0 ‥ 4]` and `grid[lane, 1 ‥ 4 step 2]` as the emitter
    // spells them: fixed axis first, ranged axis with and without a step.
    const row = lanes.grid.slice([lane, { lo: 0, hi: 4, inclusive: false }]);
    const stepped = lanes.grid.slice([lane, { lo: 1, hi: 4, inclusive: false, step: 2 }]);
    seen.push([...row.data, ...stepped.data]);
    lanes.out.set(lane, row.data.reduce((a, b) => a + b, 0) + stepped.data[0]);
  }));
  lane_launch.publish(roots, chunks);
  assert.deepEqual(seen, [
    [0, 1, 2, 3, 1, 3],
    [4, 5, 6, 7, 5, 7],
  ]);
  assert.deepEqual(out.data, [6 + 1, 22 + 5]);
});

test("worker lane faults preserve Faber tags and native errors", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-lane-trap-"));
  const workerScript = path.join(tmpDir, "worker_entry.ts");
  const workerUrl = new URL(`file://${workerScript}`).href;
  const indexUrl = new URL("./index.ts", import.meta.url).href;
  fs.writeFileSync(workerScript, `
import { isMainThread, MessageChannel, receiveMessageOnPort, Worker, workerData } from "node:worker_threads";
import { lane_launch } from ${JSON.stringify(indexUrl)};
lane_launch.register("fault", (lane, _lanes, captures) => {
  const signal = new Int32Array(captures[0]);
  if (isMainThread) {
    if (Atomics.wait(signal, 0, 0, 10000) === "timed-out") throw new Error("worker did not start");
  } else {
    Atomics.store(signal, 0, 1);
    Atomics.notify(signal, 0);
    if (captures[1] === "native") throw new TypeError("native fault");
    if (captures[1] === "object") throw { tagged: true, message: "ordinary object" };
    if (captures[1] === "assertion") throw Object.assign(new Error("assertion fault"), { __faberTrap: true, __faberClass: 65, __faberAbortLine: true, __faberAssertion: true });
    if (captures[1] === "both") throw Object.assign(new Error("both fault"), { __faberTrap: true, __faberConversion: true, __faberAssertion: true });
    throw Object.assign(new Error("conversion fault"), { __faberTrap: true, __faberClass: 65, __faberAbortLine: false, __faberConversion: true });
  }
});
if (!isMainThread) lane_launch.runWorker(workerData);
export function run(kind) {
  return lane_launch.runNode(new URL(${JSON.stringify(workerUrl)}), "fault", [new SharedArrayBuffer(4), kind], 8, 2, {}, { Worker, MessageChannel, receiveMessageOnPort });
}
`);
  try {
    const mod = await import(workerUrl);
    const trap = faultOf(mod.run("trap")).error as any;
    assert.ok(trap instanceof Error);
    assert.equal(trap.message, "conversion fault");
    assert.equal(trap.__faberTrap, true);
    assert.equal(trap.__faberClass, 65);
    assert.equal(trap.__faberAbortLine, false);
    assert.equal(trap.__faberConversion, true);
    assert.equal(trap.__faberAssertion, undefined);
    const assertion = faultOf(mod.run("assertion")).error as any;
    assert.ok(assertion instanceof Error);
    assert.equal(assertion.message, "assertion fault");
    assert.equal(assertion.__faberTrap, true);
    assert.equal(assertion.__faberClass, 65);
    assert.equal(assertion.__faberAbortLine, true);
    assert.equal(assertion.__faberAssertion, true);
    assert.equal(assertion.__faberConversion, undefined);
    const both = faultOf(mod.run("both")).error as any;
    assert.equal(both.__faberAssertion, true);
    assert.equal(both.__faberConversion, true);
    const native = faultOf(mod.run("native")).error;
    assert.ok(native instanceof TypeError);
    assert.equal(native.message, "native fault");
    assert.deepEqual(faultOf(mod.run("object")).error, { tagged: true, message: "ordinary object" });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
