// Run: node --test runtime/typescript/exact.test.ts   (Node 24+ strips types)
//
// Every trap text is the text the Faber MIR runner reports for the same
// failure; the rows pin the former inline helpers' results and messages.
import assert from "node:assert/strict";
import { test } from "node:test";
import { exact } from "./index.ts";

const MAX = 9007199254740991;

function trapText(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    assert.ok(error instanceof Error, "a trap is an Error");
    return error.message;
  }
  return "no trap";
}

test("chk normalizes safe BigInts and preserves wide values", () => {
  assert.equal(exact.chk(MAX), MAX);
  assert.equal(exact.chk(-MAX), -MAX);
  assert.equal(exact.chk(9007199254740992n), 9007199254740992n);
  assert.equal(exact.chk(-9007199254740992n), -9007199254740992n);
  assert.ok(Object.is(exact.chk(-0), 0));
  assert.equal(trapText(() => exact.chk(MAX + 2)), "integer overflow");
});

test("an expression keeps its exact value past 64 bits until the store", () => {
  const min = -9223372036854775808n;
  const max = 18446744073709551615n;
  assert.equal(exact.chk(min - 1n), min - 1n);
  assert.equal(exact.chk(max + 1n), max + 1n);
  assert.equal(exact.add(max, 1), max + 1n);
  assert.equal(exact.sub(min, 1), min - 1n);
  assert.equal(exact.mul(max, max), max * max);
  assert.equal(exact.not(max), -max - 1n);
  assert.equal(exact.shl(255, 60), 255n << 60n);
  assert.equal(exact.shr(exact.shl(5, 70), 69), 10);
  assert.equal(exact.div(exact.mul(max, 2), 2), max);
  assert.equal(exact.clamp(exact.sub(exact.add(max, 1), 5), 0n, max), max - 4n);
  assert.equal(exact.clamp(exact.add(max, 1), 0n, max), max);
  assert.equal(exact.wrap(exact.add(max, 1), 64, false), 0);
  assert.equal(
    trapText(() => exact.store(exact.add(max, 1), 0n, max, "u64", "assignment to `x`", "")),
    "18446744073709551616 does not fit in `u64` (assignment to `x`) (integer overflow)",
  );
});

test("arithmetic promotes only when the exact result leaves the safe range", () => {
  assert.equal(exact.add(2, 3), 5);
  assert.equal(exact.sub(2, 3), -1);
  assert.equal(exact.mul(-4, 5), -20);
  assert.equal(exact.add(MAX - 1, 1), MAX);
  assert.equal(exact.add(MAX, 1), 9007199254740992n);
  assert.equal(exact.sub(-MAX, 2), -9007199254740993n);
  assert.equal(exact.mul(MAX, 2), 18014398509481982n);
  assert.equal(exact.add(9007199254740992n, -1), MAX);
});

test("cmpFloatInt compares in float-left source order without losing exactness", () => {
  assert.equal(exact.cmpFloatInt(3.5, 3), 1);
  assert.equal(exact.cmpFloatInt(2.5, 3), -1);
  assert.equal(exact.cmpFloatInt(-3.5, -3), -1);
  assert.equal(exact.cmpFloatInt(3, 3), 0);
  assert.equal(exact.cmpFloatInt(Number.NaN, 3), null);
  assert.equal(exact.cmpFloatInt(Number.POSITIVE_INFINITY, 9007199254740992n), 1);
  assert.equal(exact.cmpFloatInt(9007199254740992, 9007199254740993n), -1);
});

test("safe integer operations keep the number carrier", () => {
  for (const value of [
    exact.add(2, 3),
    exact.sub(9, 4),
    exact.mul(3, 7),
    exact.div(7, 2),
    exact.mod(7, 3),
    exact.shl(1, 20),
    exact.shr(64, 2),
    exact.neg(5),
    exact.not(5),
    exact.abs(-5),
    exact.pow(3, 4),
    exact.and(12, 10),
    exact.or(12, 10),
    exact.xor(12, 10),
    exact.wrap(7, 64, false),
    exact.store(7n, -128, 127, "i8", "assignment", ""),
  ]) {
    assert.equal(typeof value, "number");
  }
});

test("div floors and traps on a zero divisor", () => {
  assert.equal(exact.div(7, 2), 3);
  assert.equal(exact.div(-7, 2), -4);
  assert.equal(exact.div(7, -2), -4);
  assert.equal(exact.div(-7, -2), 3);
  assert.equal(trapText(() => exact.div(1, 0)), "integer division failed");
});

test("mod takes the divisor's sign and traps on a zero divisor", () => {
  assert.equal(exact.mod(7, 2), 1);
  assert.equal(exact.mod(-7, 2), 1);
  assert.equal(exact.mod(7, -2), -1);
  assert.equal(exact.mod(-7, -2), -1);
  assert.ok(Object.is(exact.mod(-4, 2), 0));
  assert.equal(trapText(() => exact.mod(1, 0)), "integer division failed");
});

test("shl and shr scale by exact powers of two", () => {
  assert.equal(exact.shl(1, 52), 4503599627370496);
  assert.equal(exact.shl(0, 70), 0);
  assert.equal(exact.shr(-5, 1), -3);
  assert.equal(exact.shr(5, 1), 2);
  assert.equal(exact.shr(-1, 63), -1);
  assert.equal(exact.shr(1, 63), 0);
  assert.equal(exact.shl(1, 53), 9007199254740992n);
  assert.equal(exact.shl(1, 63), 9223372036854775808n);
  assert.equal(trapText(() => exact.shl(1, -1)), "negative shift count");
  assert.equal(trapText(() => exact.shr(1, -1)), "negative shift count");
});

test("floatRem takes the divisor's sign, including a signed zero", () => {
  assert.equal(exact.floatRem(7.5, 2), 1.5);
  assert.equal(exact.floatRem(-7.5, 2), 0.5);
  assert.equal(exact.floatRem(7.5, -2), -0.5);
  assert.ok(Object.is(exact.floatRem(4, 2), 0));
  assert.ok(Object.is(exact.floatRem(4, -2), -0));
  assert.ok(Number.isNaN(exact.floatRem(1, 0)));
});

test("neg, not and abs normalize wide results", () => {
  assert.equal(exact.neg(5), -5);
  assert.ok(Object.is(exact.neg(0), 0));
  assert.equal(exact.not(5), -6);
  assert.equal(exact.not(-1), 0);
  assert.equal(exact.abs(-5), 5);
  assert.equal(exact.neg(9007199254740992n), -9007199254740992n);
  assert.equal(exact.abs(-9007199254740992n), 9007199254740992n);
});

test("pow is exact across the safe boundary", () => {
  assert.equal(exact.pow(2, 10), 1024);
  assert.equal(exact.pow(3, 41), 36472996377170786403n);
  assert.equal(exact.pow(-3, 3), -27);
  assert.equal(exact.pow(5, 0), 1);
  assert.equal(
    trapText(() => exact.pow(2, -1)),
    "integer power failed: negative exponent",
  );
  assert.equal(exact.pow(2, 53), 9007199254740992n);
});

test("pow preserves the expression value until a bounded store", () => {
  assert.equal(exact.pow(20, 2), 400);
  assert.equal(exact.pow(20, 2) / 2, 200);
  assert.equal(exact.wrap(exact.pow(20, 2) / 2, 8, false), 200);
  assert.equal(exact.wrap(exact.pow(20, 2), 8, false), 144);
  assert.equal(exact.clamp(exact.pow(20, 2), 0, 255), 255);
});

test("pow preserves zero-exponent and signed-base behavior", () => {
  assert.equal(exact.pow(0, 0), 1);
  assert.equal(exact.pow(0, 5), 0);
  assert.equal(exact.pow(-3, 2), 9);
  assert.equal(exact.pow(-1, 63), -1);
  assert.equal(exact.pow(2, 52), 4503599627370496);
  assert.equal(exact.pow(2, 53), 9007199254740992n);
});

test("hi, lo and join split and rejoin a value", () => {
  for (const v of [0, 1, -1, 4294967295, 4294967296, -4294967297, MAX, -MAX]) {
    assert.equal(exact.join(exact.hi(v), exact.lo(v)), v);
  }
  assert.equal(exact.hi(-1), -1);
  assert.equal(exact.lo(-1), 4294967295);
  assert.equal(trapText(() => exact.hi(MAX + 2)), "integer overflow");
});

test("and, or and xor are two's complement on the full value", () => {
  assert.equal(exact.and(12, 10), 8);
  assert.equal(exact.or(12, 10), 14);
  assert.equal(exact.xor(12, 10), 6);
  assert.equal(exact.and(-1, 4294967296 + 5), 4294967296 + 5);
  assert.equal(exact.or(-4294967296, 7), -4294967289);
  assert.equal(exact.xor(-1, 1), -2);
});

test("store passes an in-range value and names a failure", () => {
  assert.equal(exact.store(5, 0, 255, "u8", "declaration of `x`", ""), 5);
  assert.ok(Object.is(exact.store(-0, -128, 127, "i8", "assignment", ""), 0));
  assert.equal(
    trapText(() => exact.store(300, 0, 255, "u8", "declaration of `x`", "")),
    "300 does not fit in `u8` (declaration of `x`)",
  );
  assert.equal(
    trapText(() => exact.store(200, -128, 127, "i8", "argument `n`", "")),
    "200 does not fit in `i8` (argument `n`)",
  );
});

test("store adds the inferred-slot note and the unsigned-negative note", () => {
  assert.equal(
    trapText(() =>
      exact.store(
        -1,
        0,
        255,
        "u8",
        "declaration of `x`",
        "; `x` was inferred as `u8` from a literal, declare its type",
      ),
    ),
    "-1 does not fit in `u8` (declaration of `x`); `x` was inferred as `u8` from a literal, declare its type (a negative value cannot be stored in an unsigned slot)",
  );
  assert.equal(
    trapText(() => exact.store(-1, 0, 255, "u8", "assignment", "")),
    "-1 does not fit in `u8` (assignment) (a negative value cannot be stored in an unsigned slot)",
  );
});

test("clamp saturates to the nearer bound", () => {
  assert.equal(exact.clamp(300, 0, 255), 255);
  assert.equal(exact.clamp(-5, 0, 255), 0);
  assert.equal(exact.clamp(7, 0, 255), 7);
  assert.ok(Object.is(exact.clamp(-0, -10, 10), 0));
});

test("wrap reduces modulo 2^bits", () => {
  assert.equal(exact.wrap(256, 8, false), 0);
  assert.equal(exact.wrap(-1, 8, false), 255);
  assert.equal(exact.wrap(128, 8, true), -128);
  assert.equal(exact.wrap(127, 8, true), 127);
  assert.equal(exact.wrap(-129, 8, true), 127);
  assert.equal(exact.wrap(4294967296 + 5, 32, false), 5);
});

// The modular-word rotate sequence: the growing `⇐` result leaves the safe
// number range and keeps its exact bigint carrier, the mixed `∨` joins it on
// the bigint path, and the wrapping store reduces the whole value mod 2^32
// instead of trapping on a narrowed unsafe number.
test("wrap reduces a mixed-carrier rotate tree without trapping", () => {
  const e = 1359893119;
  const grown = exact.shl(e, 26);
  assert.equal(typeof grown, "bigint");
  assert.ok((grown as bigint) > 2n ** 53n);
  const rotated = exact.or(Number(exact.shr(e, 6)), grown);
  assert.equal(exact.wrap(rotated, 32, false), ((e >>> 6) | (e << 26)) >>> 0);
  // Narrowing the growing operand loses the exact carrier and must not be
  // silently accepted, either by the bitwise operation or by the store.
  assert.equal(trapText(() => exact.or(Number(exact.shr(e, 6)), Number(grown))), "integer overflow");
  assert.equal(trapText(() => exact.wrap(Number(grown), 32, false)), "integer overflow");
});

test("ranged wide stores check both bounds and normalize clamp endpoints", () => {
  for (const v of [0, 0n, 11, 11n]) {
    assert.equal(trapText(() => exact.store(v, 1n, 10n, "T", "return", " extra")),
      `${v} does not fit in ` + "`T` (return) extra");
  }
  assert.equal(trapText(() => exact.store(-1, 0n, 10n, "u64", "assignment", "")),
    "-1 does not fit in `u64` (assignment) (a negative value cannot be stored in an unsigned slot)");
  assert.equal(exact.clamp(0, 9007199254740992n, 9007199254740993n), 9007199254740992n);
  assert.equal(exact.clamp(11, 1n, 10n), 10);
  assert.equal(Object.is(exact.clamp(-0, 0n, 10n), -0), false);
  assert.equal(Object.is(exact.store(-0, 0n, 10n, "u64", "return", ""), -0), false);
});

test("wide 64-bit stores and saturation retain exact BigInts", () => {
  assert.equal(exact.store(9007199254740992n, -(1n << 63n), (1n << 63n) - 1n, "i64", "assignment", ""), 9007199254740992n);
  assert.equal(exact.store(7n, -128, 127, "i8", "assignment", ""), 7);
  assert.equal(exact.clamp(1n << 64n, 0n, (1n << 64n) - 1n), (1n << 64n) - 1n);
  assert.equal(exact.wrap(1n << 63n, 64, true), -(1n << 63n));
});

test("trueDiv and trueDivF32 divide as floats and trap on zero", () => {
  assert.equal(exact.trueDiv(7, 2), 3.5);
  assert.equal(exact.trueDivF32(1, 3), Math.fround(1 / 3));
  assert.equal(trapText(() => exact.trueDiv(1, 0)), "integer division failed");
  assert.equal(
    trapText(() => exact.trueDivF32(1, 0)),
    "integer division failed",
  );
});

// Preserve source magnitudes in diagnostics even beyond the number carrier.
test("literal diagnostics preserve their exact source magnitude", () => {
  assert.equal(
    trapText(() => exact.chkLiteral("18446744073709551615")),
    "18446744073709551615 does not fit in `i64`",
  );
});

test("a store overflow is a tagged ProgramLogic trap", () => {
  try {
    exact.store(300, 0, 255, "u8", "test.fab:1", "");
    assert.fail("no trap");
  } catch (error) {
    assert.equal((error as any).__faberTrap, true);
    assert.equal((error as any).__faberClass, 70);
  }
});
