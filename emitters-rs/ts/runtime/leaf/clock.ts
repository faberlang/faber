/**
 * Host clocks and one-shot sleeping for the `tempus:*` routes on Node.
 *
 * Port of `runtime/go/leaf_clock.go` and the shared Rust leaf
 * (`crates/faber-leaf/src/clock.rs`): `nunc` is wall nanoseconds since the
 * Unix epoch, `monotonicum` is nanoseconds since this module's origin,
 * `activum` is process CPU nanoseconds, and `dormiet` blocks for a
 * nonnegative millisecond count. Civil datetime stays pure Faber.
 *
 * Readings reply as `numerus` (`number | bigint`), so each integer goes
 * through `normalize`. `dormiet` waits synchronously on `Atomics.wait`, the
 * Node twin of the Rust leaf's blocking sleep.
 */
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { invalidArgument, leafInt, leafNoArgs, type LeafFamily } from "./wire.ts";

/** The Node host object, looked up at call time so a test can interpose one. */
function host(): any {
  return (globalThis as any).process;
}

/** Monotonic nanoseconds, or wall milliseconds widened when the host has no hrtime. */
function hrtime(): bigint {
  const process = host();
  return typeof process?.hrtime?.bigint === "function"
    ? process.hrtime.bigint()
    : BigInt(Date.now()) * 1_000_000n;
}

/** The monotonic origin, taken once at module init, like the Rust leaf's origin. */
const MONOTONIC_ORIGIN: bigint = hrtime();

/** The wall-clock anchor: a millisecond reading plus the monotonic offset from it. */
const WALL_ORIGIN_MS: bigint = BigInt(Date.now());
const WALL_ORIGIN_NS: bigint = hrtime();

/** Route table for this family. */
export const clockRoutes: LeafFamily = {
  "tempus:nunc": { reply: true, run: (args) => nunc(args) },
  "tempus:monotonicum": { reply: true, run: (args) => monotonic(args) },
  "tempus:activum": { reply: true, run: (args) => active(args) },
  "tempus:dormiet": { reply: false, run: (args) => sleep(args) },
};

/** Wall time in nanoseconds since the Unix epoch (`tempus:nunc`). */
function nunc(args: unknown[]): unknown {
  leafNoArgs(args);
  const elapsed = hrtime() - WALL_ORIGIN_NS;
  return normalize(WALL_ORIGIN_MS * 1_000_000n + elapsed);
}

/** Nanoseconds of monotonic time since module init (`tempus:monotonicum`). */
function monotonic(args: unknown[]): unknown {
  leafNoArgs(args);
  return normalize(hrtime() - MONOTONIC_ORIGIN);
}

/** Process CPU time in nanoseconds, zero when the host has no reading (`tempus:activum`). */
function active(args: unknown[]): unknown {
  leafNoArgs(args);
  const usage = host()?.cpuUsage?.();
  if (usage === undefined || usage === null) {
    return normalize(0n);
  }
  return normalize(BigInt(usage.user + usage.system) * 1_000n);
}

/** Sleep for a nonnegative millisecond count (`tempus:dormiet`). */
function sleep(args: unknown[]): unknown {
  const ms = leafInt(args, 0);
  if (ms < 0n) {
    throw invalidArgument("ms must be non-negative");
  }
  if (ms === 0n) {
    return undefined;
  }
  // `Atomics.wait` takes a 32-bit millisecond timeout; the Rust leaf's
  // duration conversion saturates rather than overflowing.
  const capped = ms > 2_147_483_647n ? 2_147_483_647 : Number(ms);
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, capped);
  return undefined;
}
