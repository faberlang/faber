import assert from "node:assert/strict";
import { buildFaberHost } from "../runtime/core.mjs";

// Export the runtime equality import directly, without an emitter binary.
const str = (s) => [s.length, ...Buffer.from(s)];
const sec = (id, bytes) => [id, bytes.length, ...bytes];
const wasm = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0,
  ...sec(1, [1, 0x60, 2, 0x7f, 0x7f, 1, 0x7f]),
  ...sec(2, [1, ...str("faber_rt_v1"), ...str("__faber_rt_v1_aggregate_eq"), 0, 0]),
  ...sec(7, [1, ...str("eq"), 0, 0]),
]);
const host = buildFaberHost();
const session = host.createSession();
assert.equal(session.exports, undefined);
const first = host.instantiate(wasm);
assert.equal(session.exports, first.exports);
const second = host.instantiate(wasm);
assert.equal(session.exports, second.exports);
let ran = false;
assert.throws(() => session.withSession(async () => { ran = true; }), /synchronous/);
assert.equal(ran, false);

session.withSession(() => {
  const alloc = (obj) => session.handles.alloc(obj);
  const a = alloc({ kind: "array", elemKind: 3, items: [] });
  const b = alloc({ kind: "array", elemKind: 3, items: [] });
  session.handles.get(a).items.push(BigInt(a));
  session.handles.get(b).items.push(BigInt(b));
  const wrap = (h) => alloc({ kind: "struct", genusId: 42, fieldKinds: ["h"], fields: [h] });
  const x = wrap(a), y = wrap(b);
  assert.equal(session.exports.eq(x, y), 1);
  session.handles.get(a).items.push(1n);
  assert.equal(session.exports.eq(x, y), 0);
});
console.log("session and recursive aggregate equality: ok");
