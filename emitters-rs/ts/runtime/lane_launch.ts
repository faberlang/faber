// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/**
 * Faber TypeScript runtime — the `lane_launch` namespace.
 *
 * Deterministic chunk-semantics execution for generated lane kernels, ported
 * from `runtime/rust/src/lane_launch.rs` (`run_typed`, `LaneAccess` and the
 * cross-chunk write-independence check). Lanes are grouped into contiguous
 * balanced chunks; chunks run in order on one thread (real workers are
 * tracked separately), each collecting a write log of `{buffer, index,
 * value}` entries. Every lane reads its tensors through a `LaneTensor`
 * facade over the launch-start snapshot, so no lane can see another lane's
 * logged writes — including its own chunk's writes. A body faults by
 * throwing: the faulting chunk stops, every later chunk never runs, and the
 * fault carries the logs of chunks 0..=faultChunk. On success the logs are
 * checked for cross-chunk byte overlap (writes inside one chunk may
 * overlap); only then may the caller `publish` them into the tensors.
 */

// @ts-ignore TS5097: the `.ts` extension is required by Node, not by tsc.
import { Tensor } from "./tensor.ts";

/** One logged write: destination buffer, row-major element index, value. */
export interface LaneWrite<T = unknown> {
  buffer: number;
  index: number;
  value: T;
}

/** The write log collected by one chunk. */
export type LaneChunk<T = unknown> = LaneWrite<T>[];

/** A half-open contiguous lane range. */
export interface LaneRange {
  start: number;
  end: number;
}

/** Supported numeric element kinds for `SharedArrayBuffer`-backed snapshots. */
export type ElementKind =
  | "i8"
  | "u8"
  | "i16"
  | "u16"
  | "i32"
  | "u32"
  | "f32"
  | "f64"
  | "i64"
  | "u64"
  | "num"
  | "bool";

/** One kernel tensor parameter. Aliases (`step(a, mut a)`) repeat the object. */
export interface LaneRoot<T = unknown> {
  tensor: Tensor<T>;
  /** Launch-local buffer identity, not a CPU-device handle; defaults to first-seen position. */
  buffer?: number;
  /** Element width in bytes for the overlap check; defaults to 8. */
  elementBytes?: number;
  /** Element kind for `SharedArrayBuffer` typed-array snapshots on Node. */
  elementKind?: ElementKind;
}

/** Kernel parameters by name, or as a positional list. */
export type LaneRoots<T = unknown> = Record<string, LaneRoot<T>> | LaneRoot<T>[];

/** Outcome of a launch: chunk logs, the lowest-lane fault, or an overlap refusal. */
export type LaneLaunchResult =
  | { chunks: LaneChunk[] }
  | { fault: { lane: number; error: unknown; writes: LaneChunk[] } }
  | { overlap: string };

/** Number of contiguous chunks selected for a lane region. */
export function chunkCount(lanes: number, workers: number): number {
  return Math.min(lanes, Math.max(workers, 1) * 4);
}

/** Contiguous balanced chunk ranges in row-major linear lane order. */
export function chunkRanges(lanes: number, workers: number): LaneRange[] {
  const count = chunkCount(lanes, workers);
  if (count <= 0) {
    return [];
  }
  const base = Math.floor(lanes / count);
  const extra = lanes % count;
  const ranges: LaneRange[] = [];
  for (let chunk = 0; chunk < count; chunk++) {
    const start = chunk * base + Math.min(chunk, extra);
    ranges.push({ start, end: start + base + (chunk < extra ? 1 : 0) });
  }
  return ranges;
}

/** Row-major offset checks with the typed-lane refusals: rank mismatch,
 * negative index, out of range. */
function laneOffset(coords: readonly number[], shape: readonly number[]): number {
  if (coords.length !== shape.length) {
    throw raise("tensor lane index rank mismatch", 70); // 70: ProgramLogic (lane launch)
  }
  let offset = 0;
  for (let axis = 0; axis < shape.length; axis++) {
    const index = coords[axis];
    if (index < 0) {
      throw raise("tensor lane index is negative", 70); // 70: ProgramLogic (lane launch)
    }
    if (index >= shape[axis]) {
      throw raise("tensor lane index outside the launch shape", 70); // 70: ProgramLogic (lane launch)
    }
    const base = offset * shape[axis] + index;
    if (!Number.isSafeInteger(base)) {
      throw raise("tensor lane offset overflow", 70); // 70: ProgramLogic (arithmetic)
    }
    offset = base;
  }
  return offset;
}

/** Per-lane access over one launch-start snapshot. Reads never see this
 * launch's logged writes; `set` appends to the current chunk log and never
 * mutates either the snapshot or the published tensor. */
export class LaneTensor<T> {
  readonly buffer: number;
  readonly elementBytes: number;
  readonly shape: readonly number[];
  private readonly snapshot: ArrayLike<any>;
  private readonly log: LaneWrite<T>[];
  private readonly isBool: boolean;

  constructor(
    buffer: number,
    elementBytes: number,
    snapshot: ArrayLike<any>,
    shape: readonly number[],
    log: LaneWrite<T>[],
    isBool = false,
  ) {
    this.buffer = buffer;
    this.elementBytes = elementBytes;
    this.snapshot = snapshot;
    this.shape = shape;
    this.log = log;
    this.isBool = isBool;
  }

  /** Read from the launch-start snapshot: a linear element index, or tensor coordinates. */
  get(at: number | readonly number[]): T {
    const offset = typeof at === "number" ? at : laneOffset(at, this.shape);
    if (offset < 0 || offset >= this.snapshot.length) {
      throw raise("tensor lane read outside the launch snapshot", 70); // 70: ProgramLogic (lane launch)
    }
    const value = this.snapshot[offset];
    return (this.isBool ? Boolean(value) : value) as T;
  }

  /** Log a write: a linear element index, or tensor coordinates. */
  set(at: number | readonly number[], value: T): void {
    const index = typeof at === "number" ? at : laneOffset(at, this.shape);
    this.log.push({ buffer: this.buffer, index, value });
  }

  /** Bracket read with slot ranges over the launch-start snapshot: an axis is
   * a coordinate or a `{ lo, hi, inclusive, step? }` descriptor, exactly as
   * `Tensor.slice` spells them. The returned view is per-lane private state
   * built from the snapshot; reads of it never see this launch's logged
   * writes. */
  slice(
    indices: Array<number | { lo: number; hi: number; inclusive: boolean; step?: number }>,
  ): Tensor<T> {
    const picks: number[][] = indices.map((spec, axis) => {
      if (spec !== null && typeof spec === "object") {
        const out: number[] = [];
        const stride = spec.step ?? 1;
        if (!(stride > 0)) throw raise("range step must be positive", 70); // 70: ProgramLogic (range step)
        const endExclusive = spec.inclusive ? spec.hi + 1 : spec.hi;
        if (!(spec.lo >= 0) || !(endExclusive >= spec.lo) || !(endExclusive <= this.shape[axis])) {
          throw raise("tensor lane index outside the launch shape", 70); // 70: ProgramLogic (lane launch)
        }
        for (let i = spec.lo; spec.inclusive ? i <= spec.hi : i < spec.hi; i += stride) {
          out.push(i);
        }
        return out;
      }
      return [spec as number];
    });
    picks.forEach((list, axis) =>
      list.forEach((i) => {
        if (!(i >= 0) || i >= this.shape[axis]) {
          throw raise("tensor lane index outside the launch shape", 70); // 70: ProgramLogic (lane launch)
        }
      }),
    );
    const rangedAxes = indices
      .map((spec, axis) => (spec !== null && typeof spec === "object" ? axis : -1))
      .filter((axis) => axis >= 0);
    const extents = rangedAxes.map((axis) => picks[axis].length);
    const count = extents.reduce((product, extent) => product * extent, 1);
    const data = new Array<T>(count);
    const slot = new Array(rangedAxes.length).fill(0);
    for (let n = 0; n < count; n++) {
      let remainder = n;
      for (let d = rangedAxes.length - 1; d >= 0; d--) {
        slot[d] = remainder % extents[d];
        remainder = Math.floor(remainder / extents[d]);
      }
      const coord = picks.map((list, axis) => {
        const ranged = rangedAxes.indexOf(axis);
        return ranged >= 0 ? list[slot[ranged]] : list[0];
      });
      const offset = laneOffset(coord, this.shape);
      if (offset < 0 || offset >= this.snapshot.length) {
        throw raise("tensor lane read outside the launch snapshot", 70); // 70: ProgramLogic (lane launch)
      }
      const value = this.snapshot[offset];
      data[n] = (this.isBool ? Boolean(value) : value) as T;
    }
    return new Tensor<T>(data, extents);
  }
}

/** One lane body call: faults by throwing. */
export type LaneBody = (lane: number, lanes: Record<string, LaneTensor<any>>) => void;

interface LaneBuffer {
  name: string;
  buffer: number;
  elementBytes: number;
  tensor: Tensor<any>;
  snapshot: readonly any[];
  shape: readonly number[];
}

function laneBuffers(roots: LaneRoots): { named: Array<[string, LaneBuffer]>; ordered: LaneBuffer[] } {
  const entries = Array.isArray(roots)
    ? roots.map((root, position) => [String(position), root] as const)
    : Object.entries(roots);
  const byTensor = new Map<Tensor<any>, LaneBuffer>();
  const named: Array<[string, LaneBuffer]> = [];
  const ordered: LaneBuffer[] = [];
  let position = 0;
  for (const [name, root] of entries) {
    let info = byTensor.get(root.tensor);
    if (!info) {
      // `step(a, mut a)`: one buffer and one snapshot per distinct tensor object.
      const buffer = root.buffer ?? position;
      position = Math.max(position, buffer + 1);
      info = {
        name,
        buffer,
        elementBytes: root.elementBytes ?? 8,
        tensor: root.tensor,
        snapshot: root.tensor.data.slice(),
        shape: root.tensor.shape,
      };
      byTensor.set(root.tensor, info);
      ordered.push(info);
    }
    named.push([name, info]);
  }
  return { named, ordered };
}

/** Run every lane in chunk order on one thread, following `run_typed` in
 * `lane_launch.rs`: a fault keeps the lowest failing lane and the logs of
 * chunks 0..=faultChunk; otherwise distinct chunks must write disjoint byte
 * ranges (`index * elementBytes`), while writes inside one chunk may overlap. */
export function run(lanes: number, workers: number, roots: LaneRoots, body: LaneBody): LaneLaunchResult {
  const ranges = chunkRanges(lanes, workers);
  if (ranges.length === 0) {
    return { chunks: [] };
  }
  const buffers = laneBuffers(roots);
  const chunks: LaneChunk[] = [];
  for (const range of ranges) {
    const log: LaneWrite[] = [];
    const access: Record<string, LaneTensor<any>> = {};
    for (const [name, info] of buffers.named) {
      access[name] = new LaneTensor(info.buffer, info.elementBytes, info.snapshot, info.shape, log);
    }
    let fault: { lane: number; error: unknown } | undefined;
    for (let lane = range.start; lane < range.end; lane++) {
      try {
        body(lane, access);
      } catch (error) {
        fault = { lane, error };
        break;
      }
    }
    chunks.push(log);
    if (fault) {
      return { fault: { lane: fault.lane, error: fault.error, writes: chunks } };
    }
  }
  const overlap = findOverlap(chunks, buffers.ordered);
  if (overlap !== null) {
    return { overlap };
  }
  return { chunks };
}

/** Apply logged writes in chunk order to the tensors of `roots`. */
export function publish(roots: LaneRoots, chunks: LaneChunk[]): void {
  const byBuffer = new Map<number, Tensor<any>>();
  for (const info of laneBuffers(roots).ordered) {
    byBuffer.set(info.buffer, info.tensor);
  }
  for (const chunk of chunks) {
    for (const write of chunk) {
      const tensor = byBuffer.get(write.buffer);
      if (!tensor) {
        throw new Error("lane publish references a buffer outside the launch roots"); // Internal invariant: fails natively because the lane emitter only publishes buffers it registered in the launch roots.
      }
      tensor.data[write.index] = write.value;
    }
  }
}

/** Find the first cross-chunk overlap in buffer/range ordering, while merging
 * each chunk's own intervals (same-chunk overlap is explicitly permitted). */
function findOverlap(chunks: LaneChunk[], buffers: LaneBuffer[]): string | null {
  const widthOf = new Map<number, number>();
  for (const info of buffers) {
    widthOf.set(info.buffer, info.elementBytes);
  }
  type Interval = [start: number, end: number, chunk: number];
  const byBuffer = new Map<number, Interval[]>();
  for (let chunk = 0; chunk < chunks.length; chunk++) {
    const own = new Map<number, Array<[start: number, end: number]>>();
    for (const write of chunks[chunk]) {
      const width = widthOf.get(write.buffer);
      if (width === undefined || width <= 0) {
        continue;
      }
      const start = write.index * width;
      if (!own.has(write.buffer)) {
        own.set(write.buffer, []);
      }
      own.get(write.buffer)!.push([start, start + width]);
    }
    for (const [buffer, intervals] of own) {
      intervals.sort((left, right) => left[0] - right[0] || left[1] - right[1]);
      const merged: Array<[start: number, end: number]> = [];
      for (const [start, end] of intervals) {
        const last = merged[merged.length - 1];
        if (last && start <= last[1]) {
          last[1] = Math.max(last[1], end);
        } else {
          merged.push([start, end]);
        }
      }
      if (!byBuffer.has(buffer)) {
        byBuffer.set(buffer, []);
      }
      byBuffer.get(buffer)!.push(...merged.map(([start, end]) => [start, end, chunk] as Interval));
    }
  }
  const ordered = [...byBuffer.keys()].sort((left, right) => left - right);
  for (const buffer of ordered) {
    const intervals = byBuffer.get(buffer)!;
    intervals.sort((left, right) => left[0] - right[0] || left[1] - right[1] || left[2] - right[2]);
    let reach: Interval | undefined;
    for (const [start, end, chunk] of intervals) {
      if (reach && start < reach[1] && reach[2] !== chunk) {
        return `buffer ${buffer}: chunks ${reach[2]} and ${chunk} both write bytes ${start}..${Math.min(end, reach[1])} (lanes must write disjoint ranges)`;
      }
      if (!reach || end > reach[1]) {
        reach = [start, end, chunk];
      }
    }
  }
  return null;
}

/** One registered Node kernel lane body: receives lane index, root facade, and captured scalars. */
export type NodeLaneBody = (lane: number, lanes: Record<string, LaneTensor<any>>, captures: any[]) => void;

/** Minimal `node:worker_threads` surface passed in by Node-targeted modules so `lane_launch.ts` stays browser-safe. */
export interface NodeWorkerApi {
  Worker: new (
    filename: string | URL,
    options?: { workerData?: unknown; transferList?: unknown[] },
  ) => {
    unref(): void;
    on?(event: string, listener: (...args: any[]) => void): unknown;
  };
  MessageChannel: new () => {
    port1: { postMessage(value: unknown): void; unref(): void };
    port2: unknown;
  };
  receiveMessageOnPort: (port: unknown) => { message: unknown } | undefined;
}

interface SharedSnapshot {
  sab?: SharedArrayBuffer;
  kind?: ElementKind;
  isBool: boolean;
  view: ArrayLike<any>;
  arrayFallback?: readonly any[];
}

interface WorkerRootDesc {
  buffer: number;
  elementBytes: number;
  kind?: ElementKind;
  sab?: SharedArrayBuffer;
  arrayFallback?: readonly any[];
  shape: readonly number[];
}

interface ChunkResult {
  chunk: number;
  log: LaneWrite[];
  fault?: { lane: number; error: unknown };
}

// Error structured cloning drops custom properties; carry Faber tags separately.
function encodeWorkerFault(error: unknown): unknown {
  if (error instanceof Error && (error as any).__faberTrap === true) {
    const trap = error as any;
    return { tagged: true, message: error.message, cls: trap.__faberClass,
      abort: trap.__faberAbortLine, conversion: trap.__faberConversion === true,
      assertion: trap.__faberAssertion === true };
  }
  return { tagged: false, value: error };
}

function decodeWorkerFault(error: unknown): unknown {
  if (error && typeof error === "object" && (error as any).tagged === true) {
    const trap = error as any;
    const restored = Object.assign(new Error(trap.message), {
      __faberTrap: true, __faberClass: trap.cls, __faberAbortLine: trap.abort,
    });
    if (trap.conversion) Object.assign(restored, { __faberConversion: true });
    if (trap.assertion) Object.assign(restored, { __faberAssertion: true });
    return restored;
  }
  return (error as any).value;
}

interface WorkerSlot {
  worker: { unref(): void };
  port: { postMessage(value: unknown): void; unref(): void };
  failure?: Error;
}

const nodeKernels = new Map<string, NodeLaneBody>();
const workerPools = new Map<string, WorkerSlot[]>();
const attachedPorts = new WeakSet<object>();

/** Register a top-level kernel lane body so both main and worker threads can invoke it by ID. */
export function register(id: string, body: NodeLaneBody): void {
  nodeKernels.set(id, body);
}

/** Resolve the current module specifier (`__filename` in CJS or caller stack `file:///...` URL in ESM). */
export function moduleSpec(filenameOrStack?: string): string | URL {
  if (typeof filenameOrStack === "string" && !filenameOrStack.includes("\n")) {
    return filenameOrStack;
  }
  const stack = typeof filenameOrStack === "string" ? filenameOrStack : new Error().stack;
  const line = stack?.split("\n").find((entry) => entry.includes("file:///"));
  const match = line?.match(/file:\/\/\/[^\r\n)]+/);
  if (!match) {
    throw new Error("cannot determine module URL for worker_threads");
  }
  return new URL(match[0].replace(/:\d+:\d+$/, ""));
}

function makeSharedSnapshot(data: readonly any[], kind?: ElementKind): SharedSnapshot {
  switch (kind) {
    case "i8": {
      const sab = new SharedArrayBuffer(data.length);
      const view = new Int8Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "u8": {
      const sab = new SharedArrayBuffer(data.length);
      const view = new Uint8Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "bool": {
      const sab = new SharedArrayBuffer(data.length);
      const view = new Uint8Array(sab);
      for (let i = 0; i < data.length; i++) {
        view[i] = data[i] ? 1 : 0;
      }
      return { sab, kind, isBool: true, view };
    }
    case "i16": {
      const sab = new SharedArrayBuffer(data.length * 2);
      const view = new Int16Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "u16": {
      const sab = new SharedArrayBuffer(data.length * 2);
      const view = new Uint16Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "i32": {
      const sab = new SharedArrayBuffer(data.length * 4);
      const view = new Int32Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "u32": {
      const sab = new SharedArrayBuffer(data.length * 4);
      const view = new Uint32Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "f32": {
      const sab = new SharedArrayBuffer(data.length * 4);
      const view = new Float32Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "f64": {
      const sab = new SharedArrayBuffer(data.length * 8);
      const view = new Float64Array(sab);
      view.set(data);
      return { sab, kind, isBool: false, view };
    }
    case "i64":
    case "u64": {
      const copy = data.slice();
      return { isBool: false, view: copy, arrayFallback: copy };
    }
    case "num": {
      if (data.some((value) => typeof value !== "number")) {
        const copy = data.slice();
        return { isBool: false, view: copy, arrayFallback: copy };
      }
      const sab = new SharedArrayBuffer(data.length * 8);
      const view = new Float64Array(sab);
      view.set(data);
      return { sab, kind: "f64", isBool: false, view };
    }
    default: {
      const copy = data.slice();
      return { isBool: false, view: copy, arrayFallback: copy };
    }
  }
}

function viewFromDescriptor(desc: WorkerRootDesc): { view: ArrayLike<any>; isBool: boolean } {
  if (!desc.sab) {
    return { view: desc.arrayFallback ?? [], isBool: false };
  }
  switch (desc.kind) {
    case "i8":
      return { view: new Int8Array(desc.sab), isBool: false };
    case "u8":
      return { view: new Uint8Array(desc.sab), isBool: false };
    case "bool":
      return { view: new Uint8Array(desc.sab), isBool: true };
    case "i16":
      return { view: new Int16Array(desc.sab), isBool: false };
    case "u16":
      return { view: new Uint16Array(desc.sab), isBool: false };
    case "i32":
      return { view: new Int32Array(desc.sab), isBool: false };
    case "u32":
      return { view: new Uint32Array(desc.sab), isBool: false };
    case "f32":
      return { view: new Float32Array(desc.sab), isBool: false };
    case "f64":
      return { view: new Float64Array(desc.sab), isBool: false };
    case "i64":
      return { view: new BigInt64Array(desc.sab), isBool: false };
    case "u64":
      return { view: new BigUint64Array(desc.sab), isBool: false };
    default:
      return { view: desc.arrayFallback ?? [], isBool: false };
  }
}

function executeChunk(
  chunk: number,
  range: LaneRange,
  ordered: Array<{ buffer: number; elementBytes: number; view: ArrayLike<any>; isBool: boolean; shape: readonly number[] }>,
  named: Array<[string, number]>,
  body: NodeLaneBody,
  captures: any[],
): ChunkResult {
  const log: LaneWrite[] = [];
  const access: Record<string, LaneTensor<any>> = {};
  for (const [name, index] of named) {
    const info = ordered[index];
    access[name] = new LaneTensor(info.buffer, info.elementBytes, info.view, info.shape, log, info.isBool);
  }
  for (let lane = range.start; lane < range.end; lane++) {
    try {
      body(lane, access, captures);
    } catch (error) {
      return { chunk, log, fault: { lane, error } };
    }
  }
  return { chunk, log };
}

function getPool(spec: string | URL, count: number, nodeApi: NodeWorkerApi): WorkerSlot[] {
  const key = typeof spec === "string" ? spec : spec.href;
  let pool = workerPools.get(key);
  if (!pool) {
    pool = [];
    workerPools.set(key, pool);
  }
  while (pool.length < count) {
    const { port1, port2 } = new nodeApi.MessageChannel();
    const worker = new nodeApi.Worker(spec, {
      workerData: { __faberLaneWorker: true, port: port2 },
      transferList: [port2],
    });
    const slot: WorkerSlot = { worker, port: port1 };
    worker.on?.("error", (error: unknown) => {
      slot.failure = error instanceof Error ? error : new Error(String(error));
    });
    worker.on?.("exit", (code: number) => {
      if (code !== 0 && !slot.failure) {
        slot.failure = new Error(`lane worker exited with code ${code}`);
      }
    });
    worker.unref();
    port1.unref();
    pool.push(slot);
  }
  return pool;
}

/** Run every lane in parallel on Node `worker_threads` over `SharedArrayBuffer`
 * snapshots, preserving `#311`'s exact chunking, prefix-fault, and overlap rules. */
export function runNode(
  spec: string | URL,
  kernelId: string,
  captures: any[],
  lanes: number,
  workers: number,
  roots: LaneRoots,
  nodeApi: NodeWorkerApi,
): LaneLaunchResult {
  const body = nodeKernels.get(kernelId);
  if (!body) {
    throw new Error(`unregistered node kernel: ${kernelId}`);
  }
  const ranges = chunkRanges(lanes, workers);
  if (ranges.length === 0) {
    return { chunks: [] };
  }

  const entries = Array.isArray(roots)
    ? roots.map((root, position) => [String(position), root] as const)
    : Object.entries(roots);
  const byTensor = new Map<Tensor<any>, number>();
  const orderedMeta: LaneBuffer[] = [];
  const orderedDesc: WorkerRootDesc[] = [];
  const orderedLocal: Array<{ buffer: number; elementBytes: number; view: ArrayLike<any>; isBool: boolean; shape: readonly number[] }> = [];
  const namedIdx: Array<[string, number]> = [];
  let position = 0;

  for (const [name, root] of entries) {
    let idx = byTensor.get(root.tensor);
    if (idx === undefined) {
      const buffer = root.buffer ?? position;
      const elementBytes = root.elementBytes ?? 8;
      position = Math.max(position, buffer + 1);
      const snap = makeSharedSnapshot(root.tensor.data, root.elementKind);
      idx = orderedMeta.length;
      orderedMeta.push({
        name,
        buffer,
        elementBytes,
        tensor: root.tensor,
        snapshot: snap.view as any,
        shape: root.tensor.shape,
      });
      orderedDesc.push({
        buffer,
        elementBytes,
        kind: snap.kind,
        sab: snap.sab,
        arrayFallback: snap.arrayFallback,
        shape: root.tensor.shape,
      });
      orderedLocal.push({
        buffer,
        elementBytes,
        view: snap.view,
        isBool: snap.isBool,
        shape: root.tensor.shape,
      });
      byTensor.set(root.tensor, idx);
    }
    namedIdx.push([name, idx]);
  }

  if (workers <= 1 || ranges.length <= 1) {
    const chunks: LaneChunk[] = [];
    for (let chunk = 0; chunk < ranges.length; chunk++) {
      const res = executeChunk(chunk, ranges[chunk], orderedLocal, namedIdx, body, captures);
      chunks.push(res.log);
      if (res.fault) {
        return { fault: { lane: res.fault.lane, error: res.fault.error, writes: chunks } };
      }
    }
    const overlap = findOverlap(chunks, orderedMeta);
    if (overlap !== null) {
      return { overlap };
    }
    return { chunks };
  }

  const totalThreads = Math.min(workers, ranges.length);
  const workerCount = totalThreads - 1;
  const pool = getPool(spec, workerCount, nodeApi);

  const ctrlSab = new SharedArrayBuffer(16);
  const ctrl = new Int32Array(ctrlSab);
  ctrl[0] = 0; // nextChunk
  ctrl[1] = 0; // doneWorkers
  ctrl[2] = ranges.length; // earliestFaultChunk
  ctrl[3] = 0; // workerFailure

  const payload = {
    kernelId,
    captures,
    ranges,
    ctrlSab,
    ordered: orderedDesc,
    named: namedIdx,
  };
  for (let i = 0; i < workerCount; i++) {
    const failure = pool[i].failure;
    if (failure) {
      throw failure;
    }
    pool[i].port.postMessage(payload);
  }

  const allResults: ChunkResult[] = [];
  while (true) {
    const chunk = Atomics.add(ctrl, 0, 1);
    if (chunk >= ranges.length || chunk >= Atomics.load(ctrl, 2)) {
      break;
    }
    const res = executeChunk(chunk, ranges[chunk], orderedLocal, namedIdx, body, captures);
    allResults.push(res);
    if (res.fault) {
      let cur = Atomics.load(ctrl, 2);
      while (chunk < cur && Atomics.compareExchange(ctrl, 2, cur, chunk) !== cur) {
        cur = Atomics.load(ctrl, 2);
      }
      break;
    }
  }

  while (true) {
    if (Atomics.load(ctrl, 3) !== 0) {
      throw new Error("lane worker exited or failed unexpectedly");
    }
    const done = Atomics.load(ctrl, 1);
    if (done >= workerCount) {
      break;
    }
    for (let i = 0; i < workerCount; i++) {
      const failure = pool[i].failure;
      if (failure) {
        throw failure;
      }
    }
    // Keep waiting on "timed-out": healthy kernels may run longer than 30 s,
    // while unexpected worker exits set ctrl[3] and wake this wait immediately.
    Atomics.wait(ctrl, 1, done, 30_000);
  }

  for (let i = 0; i < workerCount; i++) {
    const received = nodeApi.receiveMessageOnPort(pool[i].port);
    if (received && Array.isArray(received.message)) {
      for (const item of received.message as ChunkResult[]) {
        if (item.fault) item.fault.error = decodeWorkerFault(item.fault.error);
        allResults.push(item);
      }
    }
  }

  const chunkLogs: LaneChunk[] = new Array(ranges.length);
  let earliestFault: { chunk: number; lane: number; error: unknown } | undefined;
  for (const res of allResults) {
    chunkLogs[res.chunk] = res.log;
    if (res.fault && (!earliestFault || res.chunk < earliestFault.chunk)) {
      earliestFault = { chunk: res.chunk, lane: res.fault.lane, error: res.fault.error };
    }
  }

  if (earliestFault) {
    return {
      fault: {
        lane: earliestFault.lane,
        error: earliestFault.error,
        writes: chunkLogs.slice(0, earliestFault.chunk + 1),
      },
    };
  }

  const overlap = findOverlap(chunkLogs, orderedMeta);
  if (overlap !== null) {
    return { overlap };
  }
  return { chunks: chunkLogs };
}

/** Worker-thread message loop invoked behind the `isMainThread` guard. */
export function runWorker(workerData: any): void {
  if (!workerData || !workerData.__faberLaneWorker || !workerData.port) {
    return;
  }
  const port = workerData.port;
  if (typeof port === "object" && attachedPorts.has(port)) {
    return;
  }
  if (typeof port === "object") {
    attachedPorts.add(port);
  }
  let activeCtrl: Int32Array | null = null;
  const proc = (globalThis as { process?: { on?: (event: string, listener: () => void) => void } }).process;
  if (proc && typeof proc.on === "function") {
    proc.on("exit", () => {
      if (activeCtrl) {
        Atomics.store(activeCtrl, 3, 1);
        Atomics.add(activeCtrl, 1, 1);
        Atomics.notify(activeCtrl, 1);
      }
    });
  }
  port.on("message", (msg: {
    kernelId: string;
    captures: any[];
    ranges: LaneRange[];
    ctrlSab: SharedArrayBuffer;
    ordered: WorkerRootDesc[];
    named: Array<[string, number]>;
  }) => {
    const ctrl = new Int32Array(msg.ctrlSab);
    activeCtrl = ctrl;
    const localResults: ChunkResult[] = [];
    try {
      const body = nodeKernels.get(msg.kernelId);
      if (!body) {
        throw new Error(`unregistered node kernel: ${msg.kernelId}`);
      }
      const ordered = msg.ordered.map((desc) => {
        const { view, isBool } = viewFromDescriptor(desc);
        return {
          buffer: desc.buffer,
          elementBytes: desc.elementBytes,
          view,
          isBool,
          shape: desc.shape,
        };
      });
      while (true) {
        const chunk = Atomics.add(ctrl, 0, 1);
        if (chunk >= msg.ranges.length || chunk >= Atomics.load(ctrl, 2)) {
          break;
        }
        const res = executeChunk(chunk, msg.ranges[chunk], ordered, msg.named, body, msg.captures);
        if (res.fault) res.fault.error = encodeWorkerFault(res.fault.error);
        localResults.push(res);
        if (res.fault) {
          let cur = Atomics.load(ctrl, 2);
          while (chunk < cur && Atomics.compareExchange(ctrl, 2, cur, chunk) !== cur) {
            cur = Atomics.load(ctrl, 2);
          }
          break;
        }
      }
      port.postMessage(localResults);
    } catch (error) {
      port.postMessage([{ chunk: 0, log: [], fault: { lane: 0, error: encodeWorkerFault(error) } }]);
    } finally {
      activeCtrl = null;
      Atomics.add(ctrl, 1, 1);
      Atomics.notify(ctrl, 1);
    }
  });
}
