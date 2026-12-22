import assert from "node:assert/strict";
import test from "node:test";
import { dup, variant } from "./index.ts";

test("variant preserves identity, fields and non-enumerable display", () => {
  const fields = { tag: "Click", x: 4 };
  const value = variant.value(fields, () => "Event.Click { x = 4 }");
  assert.equal(value, fields);
  assert.equal(String(value), "Event.Click { x = 4 }");
  assert.deepEqual(Object.keys(value), ["tag", "x"]);
  assert.equal(JSON.stringify(value), '{"tag":"Click","x":4}');
  assert.deepEqual(Object.getOwnPropertyDescriptor(value, "toString"), {
    value: value.toString, writable: false, enumerable: false, configurable: false,
  });
});

test("colliding tag field keeps the authored discriminant", () => {
  const value = variant.value({ __tag: "V", tag: "payload" }, () => 'U.V { tag = "payload" }');
  assert.equal(value.__tag, "V");
  assert.equal(value.tag, "payload");
  assert.equal(String(value), 'U.V { tag = "payload" }');
});

test("optional enumId attaches a symbol-keyed non-enumerable enum marker", () => {
  const fields = { tag: "Shared" };
  const value = variant.value(fields, () => "Alpha.Shared", "Alpha");
  assert.equal((value as Record<symbol, unknown>)[Symbol.for("faber.variant.enum")], "Alpha");
  assert.deepEqual(Object.keys(value), ["tag"]);
  assert.equal(JSON.stringify(value), '{"tag":"Shared"}');
});

test("authored __faberEnum payload field is preserved and remains enumerable", () => {
  const fields = { tag: "Shared", __faberEnum: "authored" };
  const value = variant.value(fields, () => 'Alpha.Shared { __faberEnum = "authored" }', "Alpha");
  assert.equal(value.__faberEnum, "authored");
  assert.equal((value as Record<symbol, unknown>)[Symbol.for("faber.variant.enum")], "Alpha");
  assert.deepEqual(Object.keys(value), ["tag", "__faberEnum"]);
  assert.equal(JSON.stringify(value), '{"tag":"Shared","__faberEnum":"authored"}');
});

test("dup.duplicate preserves symbol-keyed enum marker as non-enumerable", () => {
  const enumKey = Symbol.for("faber.variant.enum");
  const original = variant.value({ tag: "Shared", x: 1 }, () => "Alpha.Shared { x = 1 }", "Alpha");
  const copied = dup.duplicate(original);
  assert.notEqual(copied, original);
  assert.equal((copied as Record<symbol, unknown>)[enumKey], "Alpha");
  assert.deepEqual(Object.keys(copied), ["tag", "x"]);
  assert.deepEqual(Object.getOwnPropertyDescriptor(copied, enumKey), {
    value: "Alpha",
    writable: false,
    enumerable: false,
    configurable: false,
  });
});

test("dup.duplicate preserves enum markers on nested variants in arrays, objects, and maps", () => {
  const enumKey = Symbol.for("faber.variant.enum");
  const v1 = variant.value({ tag: "Shared" }, () => "Alpha.Shared", "Alpha");
  const v2 = variant.value({ tag: "Shared" }, () => "Beta.Shared", "Beta");
  const v3 = variant.value({ tag: "Other" }, () => "Alpha.Other", "Alpha");
  const graph = {
    list: [v1, v2],
    map: new Map([["entry", v3]]),
  };
  const copied = dup.duplicate(graph);
  assert.notEqual(copied.list[0], v1);
  assert.notEqual(copied.list[1], v2);
  assert.notEqual(copied.map.get("entry"), v3);
  assert.equal((copied.list[0] as Record<symbol, unknown>)[enumKey], "Alpha");
  assert.equal((copied.list[1] as Record<symbol, unknown>)[enumKey], "Beta");
  assert.equal((copied.map.get("entry") as Record<symbol, unknown>)[enumKey], "Alpha");
  assert.deepEqual(Object.keys(copied.list[0]), ["tag"]);
});
