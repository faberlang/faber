// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
export class Intervallum<T extends number | bigint> {
  readonly start: T;
  readonly end: T;
  readonly inclusive: boolean;
  readonly step: number | bigint;
  // Forward range heads never descend, even with inverted bounds.
  readonly ascendingOnly: boolean;

  constructor(start: T, end: T, inclusive = false, step: number | bigint = 1, ascendingOnly = false) {
    this.start = start;
    this.end = end;
    this.inclusive = inclusive;
    this.step = step;
    this.ascendingOnly = ascendingOnly;
    if (ascendingOnly && !(step > 0)) throw raise("range step must be positive", 70);
  }

  // Reverse heads keep their bounds in source order. Admit before subtracting
  // one so an empty exclusive interval never steps past the carrier minimum.
  static reverse<T extends number | bigint>(start: T, end: T, inclusive: boolean, step: number | bigint = 1): Intervallum<T> {
    if (!(step > 0)) throw raise("range step must be positive", 70);
    if (inclusive ? start > end : start >= end) return new Intervallum(start, start, false, step, true);
    const seed = inclusive ? end : (typeof end === "bigint" ? end - 1n : end - 1);
    return new Intervallum<T>(seed as T, start, true, step);
  }

  // The exact `bigint` carrier walks ranges too (`0 ‥ n` over `inf`), so
  // every bound computation branches on the bound's runtime type: a `number`
  // bound keeps number arithmetic, a `bigint` bound steps by `BigInt(step)`.
  private static oneOf(value: number | bigint): any {
    return typeof value === "bigint" ? 1n : 1;
  }

  private static maxOf(a: number | bigint, b: number | bigint): number | bigint {
    return a > b ? a : b;
  }

  private static minOf(a: number | bigint, b: number | bigint): number | bigint {
    return a < b ? a : b;
  }

  private exclusiveEnd(): number | bigint {
    return this.inclusive ? (this.end as any) + Intervallum.oneOf(this.end) : this.end;
  }

  longitudo(): number {
    return this.toArray().length;
  }

  continet(value: T): boolean {
    const ascending = this.start <= this.end;
    const within = this.ascendingOnly
      ? this.inclusive
        ? value >= this.start && value <= this.end
        : value >= this.start && value < this.end
      : ascending
        ? this.inclusive
          ? value >= this.start && value <= this.end
          : value >= this.start && value < this.end
        : this.inclusive
          ? value <= this.start && value >= this.end
          : value <= this.start && value > this.end;
    if (!within) return false;
    if (this.step <= 1) return true;
    if (typeof this.start === "bigint") {
      if (typeof value === "number" && !Number.isInteger(value)) return false;
      return (BigInt(value) - this.start) % BigInt(this.step) === 0n;
    }
    if (
      typeof value === "bigint" &&
      Number.isInteger(this.start) &&
      (typeof this.step === "bigint" || Number.isInteger(this.step))
    ) {
      return (value - BigInt(this.start)) % BigInt(this.step) === 0n;
    }
    if (typeof this.step === "bigint" && Number.isInteger(value) && Number.isInteger(this.start)) {
      return (BigInt(value) - BigInt(this.start)) % this.step === 0n;
    }
    return ((typeof value === "bigint" ? Number(value) : value as number) - (this.start as number)) % Number(this.step) === 0;
  }

  inter(other: Intervallum<T>): Intervallum<T> | null {
    const start = Intervallum.maxOf(this.start, other.start) as T;
    const endExclusive = Intervallum.minOf(this.exclusiveEnd(), other.exclusiveEnd());
    return endExclusive <= start ? null : new Intervallum<T>(start, endExclusive as T, false);
  }

  clamp(range: Intervallum<T>): Intervallum<T>;
  clamp(value: T): T;
  clamp(target: Intervallum<T> | T): Intervallum<T> | T {
    if (target instanceof Intervallum) {
      const aEmpty = this.ascendingOnly
        ? (this.inclusive ? this.start > this.end : this.start >= this.end)
        : (!this.inclusive && this.start === this.end);
      const bEmpty = target.ascendingOnly
        ? (target.inclusive ? target.start > target.end : target.start >= target.end)
        : (!target.inclusive && target.start === target.end);
      if (aEmpty || bEmpty) {
        throw raise("interval clamp produced an empty interval", 70);
      }
      const aAsc = this.start <= this.end;
      const aRawLo = aAsc ? this.start : this.end;
      const aRawHi = aAsc ? this.end : this.start;
      const aLo = !this.inclusive && !aAsc ? (aRawLo as any) + Intervallum.oneOf(aRawLo) : aRawLo;
      const aHi = !this.inclusive && aAsc ? (aRawHi as any) - Intervallum.oneOf(aRawHi) : aRawHi;

      const bAsc = target.start <= target.end;
      const bRawLo = bAsc ? target.start : target.end;
      const bRawHi = bAsc ? target.end : target.start;
      const bLo = !target.inclusive && !bAsc ? (bRawLo as any) + Intervallum.oneOf(bRawLo) : bRawLo;
      const bHi = !target.inclusive && bAsc ? (bRawHi as any) - Intervallum.oneOf(bRawHi) : bRawHi;

      const lo = Intervallum.maxOf(aLo, bLo);
      const hi = Intervallum.minOf(aHi, bHi);
      if (lo > hi) {
        throw raise("interval clamp produced an empty interval", 70);
      }
      if (aAsc) {
        const canBumpHi = typeof hi === "bigint" ? hi < ((1n << 63n) - 1n) : hi < Number.MAX_SAFE_INTEGER;
        if (!target.inclusive && canBumpHi) {
          return new Intervallum<T>(lo as T, ((hi as any) + Intervallum.oneOf(hi)) as T, false, target.step);
        }
        return new Intervallum<T>(lo as T, hi as T, true, target.step);
      }
      const canDropLo = typeof lo === "bigint" ? lo > -(1n << 63n) : lo > Number.MIN_SAFE_INTEGER;
      if (!target.inclusive && canDropLo) {
        return new Intervallum<T>(hi as T, ((lo as any) - Intervallum.oneOf(lo)) as T, false, target.step);
      }
      return new Intervallum<T>(hi as T, lo as T, true, target.step);
    }
    const empty = this.ascendingOnly
      ? (this.inclusive ? this.start > this.end : this.start >= this.end)
      : (!this.inclusive && this.start === this.end);
    if (empty) {
      return target;
    }
    const ascending = this.start <= this.end;
    const lo = ascending ? this.start : this.end;
    const hi = ascending ? this.end : this.start;
    const one = Intervallum.oneOf(this.end);
    const loValid = !this.inclusive && !ascending ? (lo as any) + one : lo;
    const hiValid = !this.inclusive && ascending ? (hi as any) - one : hi;
    return Intervallum.minOf(Intervallum.maxOf(target, loValid), hiValid) as T;
  }

  union(other: Intervallum<T>): Intervallum<T> | null {
    const start = Intervallum.minOf(this.start, other.start) as T;
    const endExclusive = Intervallum.maxOf(this.exclusiveEnd(), other.exclusiveEnd());
    if (Intervallum.maxOf(this.start, other.start) > Intervallum.minOf(this.exclusiveEnd(), other.exclusiveEnd())) return null;
    return new Intervallum<T>(start, endExclusive as T, false);
  }

  private closedBounds(): [number | bigint, number | bigint] | null {
    const empty = this.ascendingOnly
      ? (this.inclusive ? this.start > this.end : this.start >= this.end)
      : (!this.inclusive && this.start === this.end);
    if (empty) return null;
    if (this.ascendingOnly || this.start <= this.end) {
      const hi = this.inclusive ? this.end : ((this.end as any) - Intervallum.oneOf(this.end));
      return [this.start, hi];
    }
    const lo = this.inclusive ? this.end : ((this.end as any) + Intervallum.oneOf(this.end));
    return [lo, this.start];
  }

  private static closedIncluded(
    inner: [number | bigint, number | bigint] | null,
    outer: [number | bigint, number | bigint] | null,
    strict: boolean,
  ): boolean {
    if (inner === null && outer === null) return !strict;
    if (inner === null) return true;
    if (outer === null) return false;
    const [iLo, iHi] = inner;
    const [oLo, oHi] = outer;
    return oLo <= iLo && iHi <= oHi && (!strict || oLo < iLo || iHi < oHi);
  }

  subseteq(other: Intervallum<T>): boolean {
    return Intervallum.closedIncluded(this.closedBounds(), other.closedBounds(), false);
  }

  subset(other: Intervallum<T>): boolean {
    return Intervallum.closedIncluded(this.closedBounds(), other.closedBounds(), true);
  }

  supseteq(other: Intervallum<T>): boolean {
    return Intervallum.closedIncluded(other.closedBounds(), this.closedBounds(), false);
  }

  supset(other: Intervallum<T>): boolean {
    return Intervallum.closedIncluded(other.closedBounds(), this.closedBounds(), true);
  }

  toArray(): T[] {
    const out: T[] = [];
    const stride = this.step;
    if (!(stride > 0)) throw raise("range step must be positive", 70); // 70: ProgramLogic (range step)
    const ascending = this.ascendingOnly || this.start <= this.end;
    if (
      typeof this.start === "number" &&
      typeof this.end === "bigint" &&
      Number.isInteger(this.start) &&
      (typeof stride === "bigint" || Number.isInteger(stride))
    ) {
      // A mixed integer range needs exact stepping even when its first bound
      // is still a safe `number`: adding one eventually stalls at 2^53.
      const start = BigInt(this.start);
      const end = this.end;
      const step = typeof stride === "bigint" ? stride : BigInt(stride);
      const asCarrier = (value: bigint): T => (
        value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER)
          ? Number(value)
          : value
      ) as T;
      if (ascending) {
        for (let value = start; this.inclusive ? value <= end : value < end; value += step) {
          out.push(asCarrier(value));
        }
      } else if (!this.ascendingOnly) {
        for (let value = start; this.inclusive ? value >= end : value > end; value -= step) {
          out.push(asCarrier(value));
        }
      }
      return out;
    }
    if (
      typeof this.start === "number" &&
      typeof this.end === "number" &&
      typeof stride === "bigint" &&
      Number.isInteger(this.start) &&
      Number.isInteger(this.end)
    ) {
      // Keep an exact bigint stride exact for integer number bounds too; only
      // project each yielded member back to the range's number carrier.
      const start = BigInt(this.start);
      const end = BigInt(this.end);
      if (ascending) {
        for (let value = start; this.inclusive ? value <= end : value < end; value += stride) {
          out.push(Number(value) as T);
        }
      } else if (!this.ascendingOnly) {
        for (let value = start; this.inclusive ? value >= end : value > end; value -= stride) {
          out.push(Number(value) as T);
        }
      }
      return out;
    }
    const stepValue: any = typeof this.start === "bigint"
      ? (typeof stride === "bigint" ? stride : BigInt(stride))
      : (typeof stride === "bigint" ? Number(stride) : stride);
    if (ascending) {
      for (let value: any = this.start; this.inclusive ? value <= this.end : value < this.end; value += stepValue) out.push(value as T);
    } else if (!this.ascendingOnly) {
      for (let value: any = this.start; this.inclusive ? value >= this.end : value > this.end; value -= stepValue) out.push(value as T);
    }
    return out;
  }

  [Symbol.iterator](): Iterator<T> {
    return this.toArray()[Symbol.iterator]();
  }

  private static formatBound(value: number | bigint): string {
    if (typeof value === "number" && Number.isInteger(value) && Math.abs(value) > Number.MAX_SAFE_INTEGER) {
      return BigInt(value).toString();
    }
    return String(value);
  }

  toString(): string {
    const glyph = this.inclusive ? "…" : "‥";
    const base = `${Intervallum.formatBound(this.start)}${glyph}${Intervallum.formatBound(this.end)}`;
    if (this.step !== 1 && this.step !== 1n) {
      return `${base} per ${Intervallum.formatBound(this.step)}`;
    }
    return base;
  }

  static coerce<T extends number | bigint>(value: any, range: Intervallum<T>): any {
    if (value instanceof Intervallum) {
      return value.clamp(range);
    }
    return range.clamp(value);
  }
}
