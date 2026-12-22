// Run: node --test runtime/typescript/leaf/clock.test.ts   (Node 24+ strips types)
//
// The `tempus:*` routes keep the Rust and Go leaf semantics: nanosecond
// integer readings, and a synchronous `dormiet` that rejects a negative
// millisecond count.
import assert from "node:assert/strict";
import { test } from "node:test";
import { routeHandler } from "./index.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string } };

function serve(route: string, opener?: unknown): Outcome {
  const handler = routeHandler(route);
  assert.ok(handler !== undefined, `${route} must have a handler`);
  return handler.run(opener) as Outcome;
}

function value(route: string, opener?: unknown): unknown {
  const outcome = serve(route, opener);
  assert.ok(outcome.ok, `${route} faulted`);
  return outcome.value;
}

function kind(route: string, opener?: unknown): string {
  const outcome = serve(route, opener);
  assert.equal(outcome.ok, false, `${route} must fault`);
  return (outcome as { ok: false; error: { kind: string } }).error.kind;
}

test("monotonicum is non-decreasing", () => {
  const first = value("tempus:monotonicum") as number | bigint;
  const second = value("tempus:monotonicum") as number | bigint;
  assert.ok(BigInt(second) >= BigInt(first), `${second} < ${first}`);
});

test("nunc is wall time above 1.6e18 nanoseconds", () => {
  const now = value("tempus:nunc");
  assert.equal(typeof now, "bigint");
  assert.ok((now as bigint) > 1_600_000_000_000_000_000n);
});

test("activum is a non-negative CPU reading", () => {
  const cpu = value("tempus:activum") as number | bigint;
  assert.ok(BigInt(cpu) >= 0n);
});

test("dormiet blocks for at least the requested time", () => {
  const start = performance.now();
  assert.equal(value("tempus:dormiet", 20), undefined);
  assert.ok(performance.now() - start >= 19, "dormiet returned early");
});

test("dormiet(0) returns without waiting", () => {
  assert.equal(value("tempus:dormiet", 0), undefined);
});

test("dormiet reads a bigint millisecond count", () => {
  const start = performance.now();
  assert.equal(value("tempus:dormiet", 10n), undefined);
  assert.ok(performance.now() - start >= 9, "dormiet returned early");
});

test("a fractional sleep is InvalidArgument", () => {
  assert.equal(kind("tempus:dormiet", 1.5), "InvalidArgument");
});

test("a negative sleep is InvalidArgument", () => {
  assert.equal(kind("tempus:dormiet", -1), "InvalidArgument");
});

test("a clock read rejects arguments", () => {
  assert.equal(kind("tempus:nunc", 1), "InvalidArgument");
  assert.equal(kind("tempus:monotonicum", 1), "InvalidArgument");
  assert.equal(kind("tempus:activum", 1), "InvalidArgument");
});
