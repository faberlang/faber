// Run: node --test runtime/typescript/leaf/entropy.test.ts   (Node 24+ strips types)
//
// Seeded draws must match the Rust leaf: `leaf/entropy.ts` says
// "seeded: matches Rust", and these are the values
// `crates/faber-leaf/src/entropy_test.rs::seed_seven_pins_the_first_draws`
// pins after `semina(7)`.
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

test("only the float draw carries the float reply hint", () => {
  assert.equal(routeHandler("aleator:fractum")?.replyIsFloat, true);
  assert.notEqual(routeHandler("aleator:sortire")?.replyIsFloat, true);
});

test("seed 7 pins the first fractum and sortire draws", () => {
  value("aleator:semina", 7);
  const floats = [0, 1, 2, 3].map(() => value("aleator:fractum"));
  const ints = [0, 1, 2, 3].map(() => value("aleator:sortire", [-5, 5]));
  assert.deepEqual(floats, [
    0.7005764821796896,
    0.27875122947378417,
    0.8396274618764197,
    0.9810977250149351,
  ]);
  assert.deepEqual(ints, [5, 4, -5, -4]);
  value("aleator:semina", 0);
});

test("re-seeding replays the same stream", () => {
  value("aleator:semina", 7);
  const first = value("aleator:fractum");
  const second = value("aleator:sortire", [1, 9]);
  value("aleator:semina", 7);
  assert.equal(value("aleator:fractum"), first);
  assert.equal(value("aleator:sortire", [1, 9]), second);
  value("aleator:semina", 0);
});

test("sortire stays inside the inclusive bounds", () => {
  value("aleator:semina", 11);
  for (let i = 0; i < 64; i += 1) {
    const draw = value("aleator:sortire", [-5, 5]) as number | bigint;
    assert.ok(draw >= -5 && draw <= 5, `${draw} outside [-5, 5]`);
  }
  value("aleator:semina", 0);
});

test("an inverted sortire range is InvalidArgument", () => {
  assert.equal(kind("aleator:sortire", [5, -5]), "InvalidArgument");
});

test("a negative octetos length is InvalidArgument", () => {
  assert.equal(kind("aleator:octetos", -1), "InvalidArgument");
});

test("octetos returns the requested bytes, ignoring the seed", () => {
  value("aleator:semina", 7);
  const bytes = value("aleator:octetos", 16);
  assert.ok(bytes instanceof Uint8Array);
  assert.equal(bytes.length, 16);
  assert.equal((value("aleator:octetos", 0) as Uint8Array).length, 0);
  value("aleator:semina", 0);
});

test("uuid is a lowercase version-4 UUID", () => {
  const id = value("aleator:uuid") as string;
  assert.match(
    id,
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
  );
});
