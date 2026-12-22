// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/**
 * Faber TypeScript runtime — the `modulus` namespace.
 *
 * The word-ring operations formerly emitted inline, with number carriers for
 * 8/16/32 bits and the split number/bigint carrier for 64 bits. These are ring
 * operations, not the width-policy stores of `exact.wrap` or `exact.clamp`.
 * Division/remainder floor on signed representatives; zero divisors keep the
 * runner's failure text. Shift counts are never masked (ruling 10).
 *
 * The family is built by width and operation, rather than copying twelve
 * function bodies for each of the eight widths.
 */

type Ring<T> = {
  add: (a: T, b: T) => T;
  sub: (a: T, b: T) => T;
  mul: (a: T, b: T) => T;
  and: (a: T, b: T) => T;
  or: (a: T, b: T) => T;
  xor: (a: T, b: T) => T;
  neg: (a: T) => T;
  bitNot: (a: T) => T;
  div: (a: T, b: T) => T;
  mod: (a: T, b: T) => T;
  shl: (a: T, b: T) => T;
  shr: (a: T, b: T) => T;
};

type Integer = number | bigint;
type NumberDivision = (a: Integer, b: Integer) => Integer;
type NumberWidth = "U8" | "U16" | "U32" | "I8" | "I16" | "I32";
type BigWidth = "U64" | "I64";
type Family = {
  [Op in Exclude<keyof Ring<number>, "div" | "mod"> as `${Op}${NumberWidth}`]: Ring<number>[Op];
} & {
  [Op in "div" | "mod" as `${Op}${NumberWidth}`]: NumberDivision;
} & {
  [Op in keyof Ring<Integer> as `${Op}${BigWidth}`]: Ring<Integer>[Op];
};

function divisionFailed(): never {
  throw raise("modular division failed", 70); // 70: ProgramLogic (arithmetic)
}

function numberRing(bits: number, signed: boolean): Omit<Ring<number>, "div" | "mod"> & { div: NumberDivision; mod: NumberDivision } {
  const shift = 32 - bits;
  const mask = bits === 8 ? 0xff : 0xffff;
  const reduce = signed
    ? (a: number) => bits === 32 ? a | 0 : (a << shift) >> shift
    : (a: number) => bits === 32 ? a >>> 0 : a & mask;
  return {
    add: (a, b) => reduce(a + b),
    sub: (a, b) => reduce(a - b),
    mul: (a, b) => reduce(bits === 32 ? Math.imul(a, b) : a * b),
    and: (a, b) => signed ? a & b : reduce(a & b),
    or: (a, b) => signed ? a | b : reduce(a | b),
    xor: (a, b) => signed ? a ^ b : reduce(a ^ b),
    neg: (a) => reduce(-a),
    bitNot: (a) => signed ? ~a : reduce(~a),
    div: (a, b) => {
      const x = asBig(a), y = asBig(b);
      if (y === 0n) return divisionFailed();
      const q = x / y, r = x % y;
      const floor = r !== 0n && (r < 0n) !== (y < 0n) ? q - 1n : q;
      return normalize(floor);
    },
    mod: (a, b) => {
      const x = asBig(a), y = asBig(b);
      if (y === 0n) return divisionFailed();
      const r = x % y;
      const floor = r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r;
      return normalize(floor);
    },
    shl: (a, b) => b >= bits ? 0 : reduce(a << b),
    shr: (a, b) => signed
      ? b >= bits ? (a < 0 ? -1 : 0) : a >> b
      : b >= bits ? 0 : reduce(a >>> b),
  };
}

function asBig(value: Integer): bigint {
  return typeof value === "bigint" ? value : BigInt(value);
}

function normalize(value: bigint): Integer {
  return value >= -9007199254740991n && value <= 9007199254740991n
    ? Number(value)
    : value;
}

function bigRing(signed: boolean): Ring<Integer> {
  const reduce = signed
    ? (a: bigint) => BigInt.asIntN(64, a)
    : (a: bigint) => BigInt.asUintN(64, a);
  const result = (value: bigint) => normalize(reduce(value));
  return {
    add: (a, b) => result(asBig(a) + asBig(b)),
    sub: (a, b) => result(asBig(a) - asBig(b)),
    mul: (a, b) => result(asBig(a) * asBig(b)),
    and: (a, b) => result(asBig(a) & asBig(b)),
    or: (a, b) => result(asBig(a) | asBig(b)),
    xor: (a, b) => result(asBig(a) ^ asBig(b)),
    neg: (a) => result(-asBig(a)),
    bitNot: (a) => result(~asBig(a)),
    div: (a, b) => {
      const x = asBig(a), y = asBig(b);
      if (y === 0n) return divisionFailed();
      const q = signed && x % y !== 0n && (x < 0n) !== (y < 0n) ? x / y - 1n : x / y;
      return signed ? result(q) : normalize(q);
    },
    mod: (a, b) => {
      const x = asBig(a), y = asBig(b);
      if (y === 0n) return divisionFailed();
      const r = x % y;
      return normalize(signed && r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r);
    },
    shl: (a, b) => {
      const shift = asBig(b);
      return shift >= 64n ? 0 : result(asBig(a) << shift);
    },
    shr: (a, b) => {
      const value = asBig(a), shift = asBig(b);
      return shift >= 64n ? (signed && value < 0n ? -1 : 0) : result(signed ? value >> shift : BigInt.asUintN(64, value >> shift));
    },
  };
}

function family(): Family {
  const functions: Record<string, Ring<number>[keyof Ring<number>] | Ring<Integer>[keyof Ring<Integer>]> = {};
  for (const signed of [false, true]) {
    for (const bits of [8, 16, 32, 64]) {
      const suffix = `${signed ? "I" : "U"}${bits}`;
      const ring = bits === 64 ? bigRing(signed) : numberRing(bits, signed);
      for (const [op, body] of Object.entries(ring)) {
        functions[op + suffix] = body as Ring<number>[keyof Ring<number>] | Ring<Integer>[keyof Ring<Integer>];
      }
    }
  }
  return functions as Family;
}

export const {
  addU8, subU8, mulU8, andU8, orU8, xorU8, negU8, bitNotU8, divU8, modU8, shlU8, shrU8,
  addU16, subU16, mulU16, andU16, orU16, xorU16, negU16, bitNotU16, divU16, modU16, shlU16, shrU16,
  addU32, subU32, mulU32, andU32, orU32, xorU32, negU32, bitNotU32, divU32, modU32, shlU32, shrU32,
  addU64, subU64, mulU64, andU64, orU64, xorU64, negU64, bitNotU64, divU64, modU64, shlU64, shrU64,
  addI8, subI8, mulI8, andI8, orI8, xorI8, negI8, bitNotI8, divI8, modI8, shlI8, shrI8,
  addI16, subI16, mulI16, andI16, orI16, xorI16, negI16, bitNotI16, divI16, modI16, shlI16, shrI16,
  addI32, subI32, mulI32, andI32, orI32, xorI32, negI32, bitNotI32, divI32, modI32, shlI32, shrI32,
  addI64, subI64, mulI64, andI64, orI64, xorI64, negI64, bitNotI64, divI64, modI64, shlI64, shrI64,
} = family();

// The checked 64-bit word stores: an exact total landing in the word slot
// traps past the word's range instead of wrapping (the summa seam; a plain
// store node wraps, this seam is the checked one).
export function storeU64(value: Integer): Integer {
  const exact = asBig(value);
  if (exact < 0n || exact > 0xffffffffffffffffn) {
    throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
  }
  return normalize(exact);
}

export function storeI64(value: Integer): Integer {
  const exact = asBig(value);
  if (exact < -0x8000000000000000n || exact > 0x7fffffffffffffffn) {
    throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
  }
  return normalize(exact);
}
