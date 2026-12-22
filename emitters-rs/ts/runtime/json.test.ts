import assert from "node:assert/strict";
import test from "node:test";
import { json } from "./index.ts";

test("ordinary JSON codecs keep native values and failures", () => {
  const value: json.Value = { wire_name: "Ada", items: [1, { ok: true }] };
  const wire = json.stringify(value);
  assert.equal(wire, '{"wire_name":"Ada","items":[1,{"ok":true}]}');
  assert.deepEqual(json.parse(wire), value);
  assert.throws(() => json.parse("{"), SyntaxError);
});

test("inf JSON preserves integer tokens and emits bare numbers", () => {
  const wire = '{"big":18446744073709551616,"negative":-18446744073709551617,"safe":9007199254740991,"float":1.5,"exp":1e3,"text":"9007199254740993"}';
  const value = json.parseBigInt(wire);
  assert.equal(value.big, 18446744073709551616n);
  assert.equal(value.negative, -18446744073709551617n);
  assert.equal(value.safe, 9007199254740991);
  assert.equal(value.float, 1.5);
  assert.equal(value.exp, 1000);
  assert.equal(value.text, "9007199254740993");
  assert.equal(json.stringifyBigInt([value.big, value.negative]), "[18446744073709551616,-18446744073709551617]");
  assert.throws(() => json.parseBigInt("{"), SyntaxError);
});

test("thousand-digit JSON integers round trip exactly", () => {
  const digits = "9" + "7".repeat(999);
  const wire = `{"n":${digits},"xs":[${digits},-${digits}]}`;
  assert.equal(json.stringifyBigInt(json.parseBigInt(wire)), wire);
});

test("integer record fields and nested lists keep the split carrier exactly", () => {
  // Match the emitted Record, including its JSON assignment's structural check.
  const record: { id: number | bigint; name: string; score: number | bigint; parts: (number | bigint)[] } = {
    id: 9007199254740993n,
    name: "item",
    score: -9223372036854775808n,
    parts: [9007199254740991, 9007199254740992n, -9007199254740993n, 9223372036854775807n],
  };
  const encoded: json.Value = record;
  const wire = '{"id":9007199254740993,"name":"item","score":-9223372036854775808,"parts":[9007199254740991,9007199254740992,-9007199254740993,9223372036854775807]}';
  assert.equal(json.stringifyBigInt(encoded), wire);
  assert.deepEqual(json.parseBigInt(wire), record);
  const safe: json.Value = { id: 7, name: "item", score: -5, parts: [0, 1, 2] };
  assert.deepEqual(json.parseBigInt(json.stringifyBigInt(safe)), safe);
  assert.equal(typeof json.parseBigInt(json.stringifyBigInt({ id: 7n })).id, "number");
});
