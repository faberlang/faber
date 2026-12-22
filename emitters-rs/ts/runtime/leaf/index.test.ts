// Run: node --test runtime/typescript/leaf/index.test.ts   (Node 24+ strips types)
//
// The dispatcher is the one seam every Norma-on-TypeScript leaf goes through:
// it flattens the opener like the Go bridge, merges the family tables, and
// keeps the routes the operator ruled out (server accept loops) absent.
import assert from "node:assert/strict";
import { test } from "node:test";
import { leafArgs, leafInt, routeHandler } from "./index.ts";

type Outcome = { ok: true; value: unknown } | { ok: false; error: { kind: string; path: string } };

test("leafArgs matches the Go opener rules", () => {
  assert.deepEqual(leafArgs(undefined), []);
  assert.deepEqual(leafArgs(null), []);
  assert.deepEqual(leafArgs(7), [7]);
  assert.deepEqual(leafArgs(["a", 2]), ["a", 2]);
});

test("leafInt accepts both numerus carriers and rejects fractions", () => {
  assert.equal(leafInt([7], 0), 7n);
  assert.equal(leafInt([7n], 0), 7n);
  assert.throws(() => leafInt([1.5], 0), { name: "LeafFault" });
  assert.throws(() => leafInt(["7"], 0), { name: "LeafFault" });
});

test("every admitted client family resolves through the dispatcher", () => {
  for (const route of [
    "tempus:nunc",
    "aleator:fractum",
    "solum:lege",
    "processus:identitas",
    "caelum:necte",
    "http:get",
    "websocket:connect",
  ]) {
    assert.notEqual(routeHandler(route), undefined, `${route} must have a handler`);
  }
});

test("server accept loops and unknown routes stay absent", () => {
  for (const route of [
    "caelum:ausculta",
    "caelum:auscultabit",
    "caelum:accipe",
    "caelum:accipiet",
    "caelum:portus",
    "http:listen",
    "http:accept",
    "http:respond",
    "http:stop",
    "websocket:accept",
    "machina:specimen",
    "no:such-route",
  ]) {
    assert.equal(routeHandler(route), undefined, `${route} must not be served`);
  }
});

test("a leaf fault becomes a failable channel error, not a throw", () => {
  const handler = routeHandler("aleator:sortire");
  assert.ok(handler !== undefined);
  const outcome = handler.run([5, -5]) as Outcome;
  assert.equal(outcome.ok, false);
  assert.equal((outcome as { ok: false; error: { kind: string } }).error.kind, "InvalidArgument");
});
