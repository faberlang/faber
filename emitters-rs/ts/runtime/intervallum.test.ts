import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";

import { Intervallum } from "./intervallum.ts";

test("mixed integer bounds advance exactly across the safe-integer boundary", () => {
  const runtime = new URL("./intervallum.ts", import.meta.url).href;
  const script = `import { Intervallum } from ${JSON.stringify(runtime)};
const values = new Intervallum(9007199254740991, 9007199254740993n, true).toArray();
console.log(JSON.stringify(values.map((value) => [typeof value, String(value)])));`;
  const result = spawnSync(process.execPath, ["--input-type=module", "--eval", script], {
    encoding: "utf8",
    timeout: 1000,
  });
  assert.equal(result.error, undefined, `range materialization did not terminate: ${result.error}`);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    result.stdout,
    '[["number","9007199254740991"],["bigint","9007199254740992"],["bigint","9007199254740993"]]\n',
  );
});

test("bigint strides walk both number and bigint bound carriers without mixed arithmetic", () => {
  assert.deepEqual(new Intervallum<number | bigint>(0, 6, false, 2n).toArray(), [0, 2, 4]);
  assert.deepEqual(new Intervallum<number>(0, 6, false, 2n).toArray(), [0, 2, 4]);
  assert.deepEqual(new Intervallum<number | bigint>(0n, 6n, false, 2).toArray(), [0n, 2n, 4n]);
  assert.deepEqual(new Intervallum<number | bigint>(0, 6n, true, 2n).toArray(), [0, 2, 4, 6]);
  const mixed = new Intervallum<number | bigint>(0, 9007199254740993n, false, 2n);
  assert.equal(mixed.continet(9007199254740992n), true);
  assert.equal(mixed.continet(9007199254740993n), false);
  assert.deepEqual(new Intervallum<number | bigint>(0n, 6n, true, 2n).toArray(), [0n, 2n, 4n, 6n]);
  assert.throws(() => new Intervallum<number>(0, 5, false, 0n).toArray(), /range step must be positive/);
});

test("bigint strides handle descending and fractional number bounds", () => {
  const descending = new Intervallum<number>(6, 0, true, 2n);
  assert.deepEqual(descending.toArray(), [6, 4, 2, 0]);
  assert.equal(descending.continet(4), true);
  assert.equal(descending.continet(3), false);

  const fractional = new Intervallum<number>(0.5, 5.5, true, 2n);
  assert.deepEqual(fractional.toArray(), [0.5, 2.5, 4.5]);
  assert.equal(fractional.continet(2.5), true);
  assert.equal(fractional.continet(3.5), false);
  assert.throws(() => new Intervallum<number>(0, -1, false, -1n, true), /range step must be positive/);
});

test("iteration preserves inclusive bounds and stride", () => {
  assert.deepEqual([...new Intervallum(1, 5, true, 2)], [1, 3, 5]);
});

test("implied ranges are ascending-only, including empty negative bounds", () => {
  assert.deepEqual(new Intervallum(0, -3, false, 1, true).toArray(), []);
  assert.deepEqual(new Intervallum(0, -3, true, 1, true).toArray(), []);
  assert.deepEqual(new Intervallum(0, 0, false, 1, true).toArray(), []);
  assert.deepEqual(new Intervallum(0, 0, true, 1, true).toArray(), [0]);
  assert.equal(new Intervallum(0, -3, true, 1, true).continet(0), false);
  assert.throws(() => new Intervallum(0, -3, false, -2, true), /range step must be positive/);
});

test("coerce clamps to the requested interval", () => {
  const range = new Intervallum(2, 6, true);
  assert.equal(Intervallum.coerce(9, range), 6);
  assert.deepEqual(Intervallum.coerce(new Intervallum(1, 4, true), range), new Intervallum(2, 4, true));
  assert.equal(new Intervallum(5, 10, false).clamp(10), 9);
  assert.equal(new Intervallum(5, 5, false).clamp(3), 3);
  assert.equal(new Intervallum(-(1n << 63n), -(1n << 63n), false).clamp(0n), 0n);
  assert.equal(new Intervallum(10, 5, false).clamp(20), 10);
  assert.equal(new Intervallum(10, 5, false).clamp(3), 6);
  assert.equal(new Intervallum(10, 5, false).clamp(8), 8);
  assert.equal(new Intervallum(10, 5, true).clamp(20), 10);
  assert.equal(new Intervallum(10, 5, true).clamp(3), 5);
  assert.equal(new Intervallum(10, 5, true).clamp(8), 8);
  assert.equal(new Intervallum(0, -3, true, 1, true).clamp(5), 5);
  assert.equal(new Intervallum(0, -3, false, 1, true).clamp(5), 5);
  assert.equal(new Intervallum(0, 0, false, 1, true).clamp(5), 5);
});

test("clamp narrows an interval across number, bigint, and mixed carriers", () => {
  const narrow = new Intervallum<number | bigint>(0, 10, false).clamp(
    new Intervallum<number | bigint>(2, 8, true),
  );
  assert.deepEqual(narrow, new Intervallum<number | bigint>(2, 8, true));
  assert.equal(narrow.longitudo(), 7);

  const exclusive = new Intervallum<number>(0, 10, false).clamp(new Intervallum<number>(2, 8, false));
  assert.deepEqual(exclusive, new Intervallum<number>(2, 8, false));
  assert.equal(exclusive.longitudo(), 6);

  const boundedByReceiver = new Intervallum<number>(0, 5, false).clamp(
    new Intervallum<number>(2, 8, true),
  );
  assert.deepEqual(boundedByReceiver, new Intervallum<number>(2, 4, true));
  assert.equal(boundedByReceiver.longitudo(), 3);

  const wideBig = new Intervallum<bigint>(0n, 10n, false).clamp(
    new Intervallum<bigint>(2n, 8n, true),
  );
  assert.deepEqual(wideBig, new Intervallum<bigint>(2n, 8n, true));
  assert.equal(wideBig.longitudo(), 7);

  const mixed = new Intervallum<number | bigint>(0, 100n, false).clamp(
    new Intervallum<number | bigint>(2, 8, true),
  );
  assert.deepEqual(mixed, new Intervallum<number | bigint>(2, 8, true));
  assert.equal(mixed.longitudo(), 7);

  const descInclusive = new Intervallum<number>(10, 0, true).clamp(
    new Intervallum<number>(2, 8, true),
  );
  assert.deepEqual(descInclusive, new Intervallum<number>(8, 2, true));
  assert.deepEqual(descInclusive.toArray(), [8, 7, 6, 5, 4, 3, 2]);

  const descExclusive = new Intervallum<number>(10, 0, false).clamp(
    new Intervallum<number>(2, 8, false),
  );
  assert.deepEqual(descExclusive, new Intervallum<number>(7, 1, false));
  assert.deepEqual(descExclusive.toArray(), [7, 6, 5, 4, 3, 2]);

  const steppedTarget = new Intervallum<number>(0, 20, true).clamp(
    new Intervallum<number>(0, 10, true, 2),
  );
  assert.deepEqual(steppedTarget, new Intervallum<number>(0, 10, true, 2));
  assert.equal(steppedTarget.longitudo(), 6);

  const i64Max = (1n << 63n) - 1n;
  const i64Min = -(1n << 63n);
  const atMax = new Intervallum<bigint>(0n, i64Max, true).clamp(
    new Intervallum<bigint>(i64Max, 0n, false),
  );
  assert.deepEqual(atMax, new Intervallum<bigint>(1n, i64Max, true));
  const atMin = new Intervallum<bigint>(0n, i64Min, true).clamp(
    new Intervallum<bigint>(i64Min, 0n, false),
  );
  assert.deepEqual(atMin, new Intervallum<bigint>(-1n, i64Min, true));

  assert.throws(
    () => new Intervallum<number>(0, 5, false).clamp(new Intervallum<number>(5, 10, true)),
    /interval clamp produced an empty interval/,
  );
});

test("continet honors the stride and the direction", () => {
  const ascending = new Intervallum(0, 10, true, 2);
  assert.equal(ascending.longitudo(), 6);
  assert.equal(ascending.continet(4), true);
  assert.equal(ascending.continet(10), true);
  assert.equal(ascending.continet(3), false);
  assert.equal(ascending.continet(11), false);

  const descending = new Intervallum(5, 1, false, 2);
  assert.deepEqual([...descending], [5, 3]);
  assert.equal(descending.continet(3), true);
  assert.equal(descending.continet(2), false);

  const bigAscending = new Intervallum<number | bigint>(0n, 6n, false, 2n);
  assert.equal(bigAscending.continet(2), true);
  assert.equal(bigAscending.continet(3), false);
  assert.equal(bigAscending.continet(2.5), false);
  assert.equal(bigAscending.continet(6), false);
  const bigDescending = new Intervallum<number | bigint>(6n, 0n, true, 2);
  assert.equal(bigDescending.continet(4), true);
  assert.equal(bigDescending.continet(3), false);
  assert.equal(bigDescending.continet(0), true);
});

test("an implied range never descends: a negative bound runs empty, zero inclusive runs once", () => {
  assert.deepEqual([...new Intervallum(0, -3, false, 1, true)], []);
  assert.deepEqual([...new Intervallum(0, 0, false, 1, true)], []);
  assert.deepEqual([...new Intervallum(0, -1, true, 1, true)], []);
  assert.deepEqual([...new Intervallum(0, 0, true, 1, true)], [0]);
  assert.deepEqual([...new Intervallum(0, 5, false, 2, true)], [0, 2, 4]);
  const empty = new Intervallum(0, -3, false, 1, true);
  assert.equal(empty.continet(0), false);
  assert.equal(empty.continet(-1), false);
  assert.equal(empty.longitudo(), 0);
  // The entry step trap stays unconditional even when the walk runs nothing.
  assert.throws(() => new Intervallum(0, -3, false, -2, true).toArray(), /range step must be positive/);
  assert.throws(() => new Intervallum(0, 0, true, 0, true).toArray(), /range step must be positive/);
  assert.throws(() => new Intervallum(0, -3, false, 0).toArray(), /range step must be positive/);
  // An authored two-bound range keeps its bidirectional walk.
  assert.deepEqual([...new Intervallum(0, -3, false)], [0, -1, -2]);
});

test("toString renders glyph form and optional non-unit step", () => {
  assert.equal(new Intervallum(2, 5, false).toString(), "2‥5");
  assert.equal(new Intervallum(2, 5, true).toString(), "2…5");
  assert.equal(new Intervallum(3, 3, false).toString(), "3‥3");
  assert.equal(new Intervallum(0, 9, true, 3).toString(), "0…9 per 3");
  assert.equal(new Intervallum(0n, 10n, false, 2n).toString(), "0‥10 per 2");
  assert.equal(new Intervallum(0n, 10n, true, 1n).toString(), "0…10");
  assert.equal(new Intervallum(-(1n << 63n), (1n << 63n) - 1n, true).toString(), "-9223372036854775808…9223372036854775807");
  assert.equal(new Intervallum(-(2 ** 63), 0, false).toString(), "-9223372036854775808‥0");
});

test("range heads keep source-order bounds and reverse from the highest member", () => {
  assert.deepEqual([...new Intervallum(8, 1, true, 2, true)], []);
  assert.deepEqual([...Intervallum.reverse(1, 8, false, 2)], [7, 5, 3, 1]);
  assert.deepEqual([...Intervallum.reverse(1, 8, true, 2)], [8, 6, 4, 2]);
  assert.deepEqual([...Intervallum.reverse(8, 1, true)], []);
  const min = -(1n << 63n);
  assert.deepEqual([...Intervallum.reverse(min, min, false)], []);
  assert.deepEqual([...Intervallum.reverse(min, min, true)], [min]);
  assert.throws(() => Intervallum.reverse(8, 1, true, 0), /range step must be positive/);
  assert.throws(() => Intervallum.reverse(1, 1, false, -1), /range step must be positive/);
});
