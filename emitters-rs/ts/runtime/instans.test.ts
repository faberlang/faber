import assert from "node:assert/strict";
import test from "node:test";

import { Instans } from "./instans.ts";

test("parse preserves the requested precision and normalizes offsets", () => {
  const utc = Instans.parse("1979-05-27T07:32:00Z", "s");
  const offset = Instans.parse("1979-05-27T03:32:00-04:00", "s");
  assert.equal(utc.text(), "1979-05-27T07:32:00Z");
  assert.equal(utc.equals(offset), true);
});

test("fromEpoch retains subsecond precision", () => {
  assert.equal(Instans.fromEpoch(123456n, "ms").text(), "1970-01-01T00:02:03.456Z");
});

test("approxEquals and compare read the coarser of two precisions", () => {
  const whole = Instans.parse("1979-05-27T07:32:00Z", "s");
  const half = Instans.parse("1979-05-27T07:32:00.500Z", "ms");
  const later = Instans.parse("1979-05-27T07:32:01.250Z", "ms");
  assert.equal(whole.approxEquals(half), true);
  assert.equal(whole.compare(half), 0);
  assert.equal(half.compare(whole), 0);
  assert.equal(whole.compare(later) < 0, true);
  assert.equal(later.compare(whole) > 0, true);
});

test("compare orders same-precision instants below a millisecond", () => {
  const a = Instans.parse("1979-05-27T07:32:00.000001Z", "us");
  const b = Instans.parse("1979-05-27T07:32:00.000002Z", "us");
  assert.equal(a.compare(b) < 0, true);
  assert.equal(a.approxEquals(b), false);
});

test("compare floors instants before the epoch", () => {
  const a = Instans.parse("1969-12-31T23:59:59.500Z", "ms");
  const b = Instans.parse("1969-12-31T23:59:59Z", "s");
  assert.equal(a.compare(b), 0);
});

test("a failed parse is a tagged Conversion trap", () => {
  try {
    Instans.parse("not-a-time");
    assert.fail("no trap");
  } catch (error) {
    assert.equal((error as any).__faberTrap, true);
    assert.equal((error as any).__faberClass, 65);
  }
});
