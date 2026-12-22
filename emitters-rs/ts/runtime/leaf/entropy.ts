/**
 * Seedable scalar randomness and byte/UUID generation for the `aleator:*`
 * routes on Node.
 *
 * Port of `runtime/go/leaf_entropy.go` and the shared Rust leaf
 * (`crates/faber-leaf/src/entropy.rs`): seeded: matches Rust. A positive
 * `semina` installs a process-global xoshiro256** stream expanded by
 * SplitMix64; a nonpositive seed clears it. Unseeded scalar draws create a
 * temporary generator from 32 OS bytes, and `octetos`/`uuid` always read OS
 * entropy and ignore the seed. All state is 64-bit, carried in BigInt with an
 * explicit mask.
 */
// @ts-ignore TS5097: Node requires the source extension.
import { normalize } from "../exact.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { invalidArgument, leafFault, leafInt, leafNoArgs, type LeafFamily } from "./wire.ts";

const MASK64 = 0xffff_ffff_ffff_ffffn;
const GOLDEN = 0x9e37_79b9_7f4a_7c15n;
const MIX_A = 0xbf58_476d_1ce4_e5b9n;
const MIX_B = 0x94d0_49bb_1331_11ebn;
const ONE_HALF_OPEN = 0x3ff0_0000_0000_0000n;
const MAX_LEN = BigInt(Number.MAX_SAFE_INTEGER);

/** One 64-bit draw view, reused by `genF64`. */
const floatBits = new DataView(new ArrayBuffer(8));

/** OS entropy bytes, falling back to Web Crypto when available on browser hosts. */
function osBytes(n: number): Uint8Array {
  const crypto = (globalThis as any).process?.getBuiltinModule?.("node:crypto");
  if (typeof crypto?.randomBytes === "function") {
    const bytes = crypto.randomBytes(n);
    return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  const webCrypto = (globalThis as any).crypto;
  if (typeof webCrypto?.getRandomValues === "function") {
    const bytes = new Uint8Array(n);
    for (let offset = 0; offset < n; offset += 65536) {
      webCrypto.getRandomValues(bytes.subarray(offset, Math.min(offset + 65536, n)));
    }
    return bytes;
  }
  throw leafFault("Unavailable");
}

/** The stream installed by `aleator:semina`, or `null` for OS entropy. */
let stream: Rng | null = null;

/** Route table for this family. */
export const entropyRoutes: LeafFamily = {
  "aleator:fractum": { reply: true, replyIsFloat: true, run: (args) => fractum(args) },
  "aleator:sortire": { reply: true, run: (args) => sortire(args) },
  "aleator:octetos": { reply: true, run: (args) => octetos(args) },
  "aleator:uuid": { reply: true, run: (args) => uuid(args) },
  "aleator:semina": { reply: false, run: (args) => semina(args) },
};

/** A float in `[0, 1)` (`aleator:fractum`). */
function fractum(args: unknown[]): unknown {
  leafNoArgs(args);
  return active().genF64();
}

/** An integer in the inclusive `[min, max]` window (`aleator:sortire`). */
function sortire(args: unknown[]): unknown {
  const min = leafInt(args, 0);
  const max = leafInt(args, 1);
  if (min > max) {
    throw invalidArgument("min must be <= max");
  }
  return normalize(active().genI64Inclusive(min, max));
}

/** `n` bytes from OS entropy (`aleator:octetos`); a negative length faults. */
function octetos(args: unknown[]): unknown {
  const n = leafInt(args, 0);
  if (n < 0n) {
    throw invalidArgument("n must be non-negative");
  }
  if (n > MAX_LEN) {
    throw invalidArgument("n is too large");
  }
  const length = Number(n);
  return length === 0 ? new Uint8Array(0) : osBytes(length);
}

/** A version-4 UUID in the lowercase 8-4-4-4-12 layout (`aleator:uuid`). */
function uuid(args: unknown[]): unknown {
  leafNoArgs(args);
  const bytes = osBytes(16);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return formatUuid(bytes);
}

/** Install the deterministic stream for a positive seed, clear it otherwise (`aleator:semina`). */
function semina(args: unknown[]): unknown {
  const n = leafInt(args, 0);
  stream = n > 0n ? Rng.seedFromU64(BigInt.asUintN(64, n)) : null;
  return undefined;
}

/** The generator to draw from: the installed stream, or a temporary OS-seeded one. */
function active(): Rng {
  return stream ?? Rng.fromOS();
}

/** Format 16 bytes as lowercase `8-4-4-4-12` hex. */
function formatUuid(bytes: Uint8Array): string {
  const hex: string[] = [];
  for (const byte of bytes) {
    hex.push(byte.toString(16).padStart(2, "0"));
  }
  return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10, 16).join("")}`;
}

/** Advance and mix one seed word to expand a scalar seed into generator state. */
function splitmix64(seed: bigint): [bigint, bigint] {
  const next = (seed + GOLDEN) & MASK64;
  let z = next;
  z = ((z ^ (z >> 30n)) * MIX_A) & MASK64;
  z = ((z ^ (z >> 27n)) * MIX_B) & MASK64;
  return [next, z ^ (z >> 31n)];
}

/** Rotate a 64-bit word left by `bits` positions. */
function rotl64(value: bigint, bits: bigint): bigint {
  return ((value << bits) | (value >> (64n - bits))) & MASK64;
}

/** xoshiro256**, the generator the Rust leaf uses for `Rng::seed_from_u64`. */
class Rng {
  private state: [bigint, bigint, bigint, bigint];

  private constructor(state: [bigint, bigint, bigint, bigint]) {
    this.state = state;
  }

  /** Expand one seed into four words with SplitMix64. */
  static seedFromU64(seed: bigint): Rng {
    let sm = seed & MASK64;
    const words: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
    for (let index = 0; index < 4; index += 1) {
      [sm, words[index]] = splitmix64(sm);
    }
    return new Rng(words);
  }

  /** Seed from 32 bytes of OS entropy, little-endian, like `Rng::from_entropy`. */
  static fromOS(): Rng {
    const bytes = osBytes(32);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return new Rng([
      view.getBigUint64(0, true),
      view.getBigUint64(8, true),
      view.getBigUint64(16, true),
      view.getBigUint64(24, true),
    ]);
  }

  /** Draw one xoshiro256** word. */
  nextU64(): bigint {
    const state = this.state;
    const result = (rotl64((state[1] * 5n) & MASK64, 7n) * 9n) & MASK64;
    const t = (state[1] << 17n) & MASK64;
    state[2] ^= state[0];
    state[3] ^= state[1];
    state[1] ^= state[2];
    state[0] ^= state[3];
    state[2] ^= t;
    state[3] = rotl64(state[3], 45n);
    return result;
  }

  /** Sample `[0, 1)` from 52 mantissa bits, the Rust `gen_f64`. */
  genF64(): number {
    floatBits.setBigUint64(0, ONE_HALF_OPEN | (this.nextU64() >> 12n));
    return floatBits.getFloat64(0) - 1.0;
  }

  /** Sample the closed interval; `lo <= hi` is checked at the route boundary. */
  genI64Inclusive(lo: bigint, hi: bigint): bigint {
    const span = BigInt.asUintN(64, hi - lo + 1n);
    if (span === 0n) {
      return BigInt.asIntN(64, lo + BigInt.asIntN(64, this.nextU64()));
    }
    return BigInt.asIntN(64, lo + this.nextU64Below(span));
  }

  /** Sample `[0, span)` without modulo bias; `span` must be nonzero. */
  nextU64Below(span: bigint): bigint {
    let x = this.nextU64();
    let product = x * span;
    let low = product & MASK64;
    if (low < span) {
      const threshold = ((1n << 64n) - span) % span;
      while (low < threshold) {
        x = this.nextU64();
        product = x * span;
        low = product & MASK64;
      }
    }
    return product >> 64n;
  }
}
