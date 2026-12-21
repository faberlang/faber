// Fixed-size vector/matrix and f32/fma helpers for `faber-emit-wasm`.
// Imported by `./core.mjs` so Node (`host.mjs`) and browser (`browser.mjs`) share one implementation.

const f32FmtBuf = new ArrayBuffer(4);
const f32FmtDv = new DataView(f32FmtBuf);
const endianBuf = new ArrayBuffer(16);
const endianDv = new DataView(endianBuf);

export function formatF32(v) {
  const f = Math.fround(v);
  if (Number.isNaN(f)) return "NaN";
  if (f === Infinity) return "inf";
  if (f === -Infinity) return "-inf";
  if (Object.is(f, -0)) return "-0.0";
  if (Number.isInteger(f)) return f.toFixed(1);
  f32FmtDv.setFloat32(0, f, true);
  const bits = f32FmtDv.getUint32(0, true);
  for (let p = 1; p <= 9; p += 1) {
    const s = f.toPrecision(p);
    f32FmtDv.setFloat32(0, Number(s), true);
    if (f32FmtDv.getUint32(0, true) === bits) {
      const n = Number(s);
      if (Math.abs(n) > 0 && Math.abs(n) < 1e-4) {
        const fixed = n.toFixed(20).replace(/0+$/, "");
        if (fixed !== "0." && fixed !== "-0.") {
          f32FmtDv.setFloat32(0, Number(fixed), true);
          if (f32FmtDv.getUint32(0, true) === bits) return fixed;
        }
      }
      return String(n);
    }
  }
  return String(f);
}

function f64Decompose(x) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x, true);
  const bits = dv.getBigUint64(0, true);
  const sign = (bits >> 63n) ? -1n : 1n;
  const exp = Number((bits >> 52n) & 0x7ffn);
  const frac = bits & ((1n << 52n) - 1n);
  if (exp === 0) return { m: sign * frac, e: -1074 };
  return { m: sign * ((1n << 52n) | frac), e: exp - 1075 };
}

export function fmaF64(a, b, c) {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return a * b + c;
  if (a === 0 || b === 0) return c === 0 ? (Object.is(a * b, -0) && Object.is(c, -0) ? -0 : 0) : c;
  const da = f64Decompose(a);
  const db = f64Decompose(b);
  const pm = da.m * db.m;
  const pe = da.e + db.e;
  if (c === 0) {
    return pm === 0n ? (Object.is(a * b, -0) && Object.is(c, -0) ? -0 : 0) : Number(pm) * Math.pow(2, pe);
  }
  const dc = f64Decompose(c);
  const minE = Math.min(pe, dc.e);
  const sumM = (pm << BigInt(pe - minE)) + (dc.m << BigInt(dc.e - minE));
  if (sumM === 0n) return 0;
  const neg = sumM < 0n;
  let mag = neg ? -sumM : sumM;
  const blen = mag.toString(2).length;
  let e = minE;
  const targetExp = blen + e - 1;
  const shift = targetExp < -1022 ? (-1074 - e) : (blen - 53);
  if (shift > 0) {
    const sh = BigInt(shift);
    const half = 1n << (sh - 1n);
    const rem = mag & ((1n << sh) - 1n);
    mag >>= sh;
    if (rem > half || (rem === half && (mag & 1n) === 1n)) mag += 1n;
    e += shift;
  } else if (shift < 0) {
    mag <<= BigInt(-shift);
    e += shift;
  }
  const res = Number(mag) * Math.pow(2, e);
  return neg ? -res : res;
}

function vecSpec(elem) {
  switch (elem) {
    case "f16": case "bf16": return { cls: "float", bits: 32, byteWidth: 2, unsigned: false };
    case "f32": return { cls: "float", bits: 32, byteWidth: 4, unsigned: false };
    case "f64": case "float": return { cls: "float", bits: 64, byteWidth: 8, unsigned: false };
    case "bool": return { cls: "bool", bits: 1, byteWidth: 1, unsigned: true };
    case "i8": return { cls: "int", bits: 8, byteWidth: 1, unsigned: false };
    case "i16": return { cls: "int", bits: 16, byteWidth: 2, unsigned: false };
    case "i32": return { cls: "int", bits: 32, byteWidth: 4, unsigned: false };
    case "i64": case "int": return { cls: "int", bits: 64, byteWidth: 8, unsigned: false };
    case "u8": return { cls: "int", bits: 8, byteWidth: 1, unsigned: true };
    case "u16": return { cls: "int", bits: 16, byteWidth: 2, unsigned: true };
    case "u32": return { cls: "int", bits: 32, byteWidth: 4, unsigned: true };
    case "u64": return { cls: "int", bits: 64, byteWidth: 8, unsigned: true };
    case "cf32": return { cls: "complex", bits: 32, byteWidth: 8, unsigned: false };
    case "cf64": case "complex": return { cls: "complex", bits: 64, byteWidth: 16, unsigned: false };
    default: return { cls: "int", bits: 64, byteWidth: 8, unsigned: false };
  }
}

function vecSwizzleIdx(ch) {
  switch (ch) {
    case "x": case "r": return 0;
    case "y": case "g": return 1;
    case "z": case "b": return 2;
    case "w": case "a": return 3;
    default: return -1;
  }
}

function decodeLaneBytes(rawBytes, offset, spec, little) {
  for (let b = 0; b < spec.byteWidth; b += 1) {
    endianDv.setUint8(b, Number(rawBytes[offset + b]) & 0xff);
  }
  if (spec.cls === "complex") {
    if (spec.bits === 32) {
      return { re: endianDv.getFloat32(0, little), im: endianDv.getFloat32(4, little) };
    }
    return { re: endianDv.getFloat64(0, little), im: endianDv.getFloat64(8, little) };
  }
  if (spec.cls === "float") {
    if (spec.byteWidth === 4) return endianDv.getFloat32(0, little);
    return endianDv.getFloat64(0, little);
  }
  if (spec.cls === "bool") return endianDv.getUint8(0) !== 0;
  if (spec.byteWidth === 1) return BigInt(spec.unsigned ? endianDv.getUint8(0) : endianDv.getInt8(0));
  if (spec.byteWidth === 2) return BigInt(spec.unsigned ? endianDv.getUint16(0, little) : endianDv.getInt16(0, little));
  if (spec.byteWidth === 4) return BigInt(spec.unsigned ? endianDv.getUint32(0, little) : endianDv.getInt32(0, little));
  return spec.unsigned ? endianDv.getBigUint64(0, little) : endianDv.getBigInt64(0, little);
}

function encodeLaneBytes(val, spec, little, out) {
  if (spec.cls === "complex") {
    const c = (val && typeof val === "object" && "re" in val) ? val : { re: Number(val), im: 0 };
    if (spec.bits === 32) {
      endianDv.setFloat32(0, Number(c.re), little);
      endianDv.setFloat32(4, Number(c.im), little);
    } else {
      endianDv.setFloat64(0, Number(c.re), little);
      endianDv.setFloat64(8, Number(c.im), little);
    }
  } else if (spec.cls === "float") {
    if (spec.byteWidth === 4) endianDv.setFloat32(0, Number(val), little);
    else endianDv.setFloat64(0, Number(val), little);
  } else if (spec.cls === "bool") {
    endianDv.setUint8(0, val ? 1 : 0);
  } else if (spec.byteWidth === 1) {
    if (spec.unsigned) endianDv.setUint8(0, Number(BigInt.asUintN(8, BigInt(val))));
    else endianDv.setInt8(0, Number(BigInt.asIntN(8, BigInt(val))));
  } else if (spec.byteWidth === 2) {
    if (spec.unsigned) endianDv.setUint16(0, Number(BigInt.asUintN(16, BigInt(val))), little);
    else endianDv.setInt16(0, Number(BigInt.asIntN(16, BigInt(val))), little);
  } else if (spec.byteWidth === 4) {
    if (spec.unsigned) endianDv.setUint32(0, Number(BigInt.asUintN(32, BigInt(val))), little);
    else endianDv.setInt32(0, Number(BigInt.asIntN(32, BigInt(val))), little);
  } else if (spec.unsigned) {
    endianDv.setBigUint64(0, BigInt.asUintN(64, BigInt(val)), little);
  } else {
    endianDv.setBigInt64(0, BigInt.asIntN(64, BigInt(val)), little);
  }
  for (let b = 0; b < spec.byteWidth; b += 1) {
    out.push(BigInt(endianDv.getUint8(b)));
  }
}

function expandRange(start, end, step, inclusive) {
  const s = step === 0 ? 1 : Math.abs(step);
  const out = [];
  if (start <= end) {
    const limit = inclusive ? end : end - 1;
    for (let i = start; i <= limit; i += s) out.push(i);
  } else {
    const limit = inclusive ? end : end + 1;
    for (let i = start; i >= limit; i -= s) out.push(i);
  }
  return out;
}

export function createVectorRuntime({
  handles,
  texts,
  displayTokens,
  formatFloat,
  f64ToI64Bits,
  i64BitsToF64,
  aggregateEq,
  raiseHostError,
  faberError,
  faberRangeError,
}) {
  function vecCheckInt(v, spec, elem) {
    const b = BigInt(v);
    if (spec.bits < 64) {
      const ok = spec.unsigned ? BigInt.asUintN(spec.bits, b) === b : BigInt.asIntN(spec.bits, b) === b;
      if (!ok) {
        const msg = `${b} does not fit in \`${elem}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
      }
    } else if (spec.unsigned) {
      if (b < 0n || b > 18446744073709551615n) {
        const msg = `${b} does not fit in \`${elem}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
      }
    } else if (BigInt.asIntN(64, b) !== b) {
      const msg = `${b} does not fit in \`${elem}\``;
      if (raiseHostError(msg)) return 0n;
      throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
    }
    return b;
  }

  function vecCastVal(raw, spec, elem) {
    if (spec.cls === "complex") {
      const f = spec.bits === 32 ? Math.fround : (x) => x;
      if (raw && typeof raw === "object" && "re" in raw) return { re: f(Number(raw.re)), im: f(Number(raw.im)) };
      const obj = typeof raw === "bigint" || typeof raw === "number" ? handles.tryGet(Number(raw)) : null;
      if (obj && obj.kind === "complex") return { re: f(Number(obj.re)), im: f(Number(obj.im)) };
      return { re: f(Number(raw)), im: 0 };
    }
    if (spec.cls === "float") {
      const n = Number(raw);
      return spec.bits === 32 ? Math.fround(n) : n;
    }
    if (spec.cls === "bool") return typeof raw === "boolean" ? raw : BigInt(raw) !== 0n;
    const b = typeof raw === "boolean" ? (raw ? 1n : 0n) : (typeof raw === "number" ? BigInt(Math.trunc(raw)) : BigInt(raw));
    const norm = spec.unsigned && spec.bits === 64 && b < 0n ? BigInt.asUintN(64, b) : b;
    return vecCheckInt(norm, spec, elem);
  }

  function vecIndex(v, r, c) {
    if (v.kind === "vector") {
      if (c < 0 || c >= v.cols) {
        const msg = `array index out of bounds: vector index ${c} outside 0‥${v.cols}`;
        if (raiseHostError(msg)) return -1;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      return c;
    }
    if (r < 0 || r >= v.rows || c < 0 || c >= v.cols) {
      const msg = `tensor get invalid index: matrix index [${r}, ${c}] outside [${v.rows}, ${v.cols}]`;
      if (raiseHostError(msg)) return -1;
      throw faberError(msg, `error[ERR019]: ${msg}`, 70);
    }
    return r * v.cols + c;
  }

  function vecFloorDiv(x, y) {
    if (y === 0n) {
      if (raiseHostError("integer division failed")) return 0n;
      throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
    }
    const q = x / y;
    const r = x % y;
    return r !== 0n && (r < 0n) !== (y < 0n) ? q - 1n : q;
  }

  function vecFloorRem(x, y) {
    if (y === 0n) {
      if (raiseHostError("integer division failed")) return 0n;
      throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
    }
    const r = x % y;
    return r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r;
  }

  function vecLaneBinop(op, x, y, outSpec, inSpec, elem) {
    if (op === "and") return Boolean(x) && Boolean(y);
    if (op === "or") return Boolean(x) || Boolean(y);
    if (op === "lt" || op === "lt-eq" || op === "le" || op === "gt" || op === "gt-eq" || op === "ge" || op === "lane-eq" || op === "lane-ne") {
      if (inSpec.cls === "complex") {
        const a = (x && typeof x === "object" && "re" in x) ? x : { re: Number(x), im: 0 };
        const b = (y && typeof y === "object" && "re" in y) ? y : { re: Number(y), im: 0 };
        const eq = a.re === b.re && a.im === b.im;
        if (op === "lane-eq") return eq;
        if (op === "lane-ne") return !eq;
        return false;
      }
      const a = inSpec.cls === "float" ? Number(x) : inSpec.cls === "bool" ? (x ? 1n : 0n) : BigInt(x);
      const b = inSpec.cls === "float" ? Number(y) : inSpec.cls === "bool" ? (y ? 1n : 0n) : BigInt(y);
      if (op === "lt") return a < b;
      if (op === "lt-eq" || op === "le") return a <= b;
      if (op === "gt") return a > b;
      if (op === "gt-eq" || op === "ge") return a >= b;
      if (op === "lane-eq") return a === b;
      return a !== b;
    }
    if (op === "true-div") {
      if (inSpec.cls === "int" && BigInt(y) === 0n) {
        if (raiseHostError("integer division failed")) return 0;
        throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
      }
      const r = Number(x) / Number(y);
      return outSpec.bits === 32 ? Math.fround(r) : r;
    }
    if (outSpec.cls === "complex") {
      const f = outSpec.bits === 32 ? Math.fround : (v) => v;
      const a = (x && typeof x === "object" && "re" in x) ? x : { re: Number(x), im: 0 };
      const b = (y && typeof y === "object" && "re" in y) ? y : { re: Number(y), im: 0 };
      if (op === "add" || op === "addita") return { re: f(a.re + b.re), im: f(a.im + b.im) };
      if (op === "sub" || op === "subtracta") return { re: f(a.re - b.re), im: f(a.im - b.im) };
      if (op === "mul" || op === "multiplicata" || op === "hadamard") {
        return { re: f(a.re * b.re - a.im * b.im), im: f(a.re * b.im + a.im * b.re) };
      }
      if (op === "div" || op === "divisa" || op === "floor-div" || op === "hadamard-div") {
        const d = b.re * b.re + b.im * b.im;
        return { re: f((a.re * b.re + a.im * b.im) / d), im: f((a.im * b.re - a.re * b.im) / d) };
      }
      return a;
    }
    if (outSpec.cls === "float") {
      const a = Number(x);
      const b = Number(y);
      let r = 0;
      if (op === "add" || op === "addita") r = a + b;
      else if (op === "sub" || op === "subtracta") r = a - b;
      else if (op === "mul" || op === "multiplicata" || op === "hadamard") r = a * b;
      else if (op === "div" || op === "divisa" || op === "floor-div" || op === "hadamard-div") r = a / b;
      else if (op === "mod" || op === "rem") {
        const rest = a % b;
        r = rest !== 0 && (rest < 0) !== (b < 0) ? rest + b : rest;
      } else if (op === "maximus" || op === "max") r = a >= b ? a : b;
      else if (op === "minimus" || op === "min") r = a <= b ? a : b;
      return outSpec.bits === 32 ? Math.fround(r) : r;
    }
    const a = BigInt(x);
    const b = BigInt(y);
    if (op === "add" || op === "addita") return vecCheckInt(a + b, outSpec, elem);
    if (op === "sub" || op === "subtracta") return vecCheckInt(a - b, outSpec, elem);
    if (op === "mul" || op === "multiplicata" || op === "hadamard") return vecCheckInt(a * b, outSpec, elem);
    if (op === "div" || op === "divisa" || op === "floor-div" || op === "hadamard-div") return vecCheckInt(vecFloorDiv(a, b), outSpec, elem);
    if (op === "mod" || op === "rem") return vecCheckInt(vecFloorRem(a, b), outSpec, elem);
    if (op === "maximus" || op === "max") return a >= b ? a : b;
    if (op === "minimus" || op === "min") return a <= b ? a : b;
    return a;
  }

  function vecLaneUnary(op, x, spec, elem) {
    if (op === "not") return !Boolean(x);
    if (spec.cls === "complex") {
      const f = spec.bits === 32 ? Math.fround : (v) => v;
      const a = (x && typeof x === "object" && "re" in x) ? x : { re: Number(x), im: 0 };
      if (op === "neg") return { re: f(-a.re), im: f(-a.im) };
      if (op === "conj" || op === "conjugate") return { re: f(a.re), im: f(-a.im) };
      return { re: f(a.re), im: f(a.im) };
    }
    if (spec.cls === "float") {
      const a = Number(x);
      let r = a;
      switch (op) {
        case "neg": r = -a; break;
        case "abs": r = Math.abs(a); break;
        case "sqrt": case "radix": r = Math.sqrt(a); break;
        case "rsqrt": r = 1 / Math.sqrt(a); break;
        case "exp": r = Math.exp(a); break;
        case "exp2": r = Math.pow(2, a); break;
        case "expm1": r = Math.expm1(a); break;
        case "ln": case "log": r = Math.log(a); break;
        case "log2": r = Math.log2(a); break;
        case "log10": r = Math.log10(a); break;
        case "log1p": r = Math.log1p(a); break;
        case "sin": r = Math.sin(a); break;
        case "cos": r = Math.cos(a); break;
        case "tan": r = Math.tan(a); break;
        case "asin": r = Math.asin(a); break;
        case "acos": r = Math.acos(a); break;
        case "atan": r = Math.atan(a); break;
        case "sinh": r = Math.sinh(a); break;
        case "cosh": r = Math.cosh(a); break;
        case "tanh": r = Math.tanh(a); break;
        case "asinh": r = Math.asinh(a); break;
        case "acosh": r = Math.acosh(a); break;
        case "atanh": r = Math.atanh(a); break;
        case "floor": r = Math.floor(a); break;
        case "ceiling": case "ceil": r = Math.ceil(a); break;
        case "round": r = Math.round(a); break;
        case "trunc": case "truncate": r = Math.trunc(a); break;
        case "cbrt": r = Math.cbrt(a); break;
        case "sign": case "signum": r = Math.sign(a); break;
        default: break;
      }
      return spec.bits === 32 ? Math.fround(r) : r;
    }
    const a = BigInt(x);
    if (op === "neg") return vecCheckInt(-a, spec, elem);
    if (op === "abs") return vecCheckInt(a < 0n ? -a : a, spec, elem);
    if (op === "sign" || op === "signum") return a < 0n ? -1n : a > 0n ? 1n : 0n;
    return a;
  }

  function vecMatmul(a, b, outElem) {
    if (!a || !b) {
      const msg = "matmul requires vector or matrix operands";
      if (raiseHostError(msg)) return 0n;
      throw faberError(msg, `error[ERR019]: ${msg}`, 70);
    }
    const elem = outElem || a.elem;
    const spec = vecSpec(elem);
    const isF = spec.cls === "float";
    const f32 = isF && spec.bits === 32;
    if (a.kind === "matrix" && b.kind === "matrix") {
      if (a.cols !== b.rows) {
        const msg = `matrix dimension mismatch for matmul: [${a.rows}, ${a.cols}] * [${b.rows}, ${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const M = a.rows;
      const K = a.cols;
      const N = b.cols;
      const items = new Array(M * N);
      for (let r = 0; r < M; r += 1) {
        for (let c = 0; c < N; c += 1) {
          if (isF) {
            let acc = 0;
            for (let k = 0; k < K; k += 1) acc += Number(a.items[r * K + k]) * Number(b.items[k * N + c]);
            items[r * N + c] = f32 ? Math.fround(acc) : acc;
          } else {
            let acc = 0n;
            for (let k = 0; k < K; k += 1) acc += BigInt(a.items[r * K + k]) * BigInt(b.items[k * N + c]);
            items[r * N + c] = vecCheckInt(acc, spec, elem);
          }
        }
      }
      return BigInt(handles.alloc({ kind: "matrix", rows: M, cols: N, elem, items }));
    }
    if (a.kind === "matrix" && b.kind === "vector") {
      if (a.cols !== b.cols) {
        const msg = `matrix-vector dimension mismatch for matmul: [${a.rows}, ${a.cols}] * [${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const M = a.rows;
      const K = a.cols;
      const items = new Array(M);
      for (let r = 0; r < M; r += 1) {
        if (isF) {
          let acc = 0;
          for (let k = 0; k < K; k += 1) acc += Number(a.items[r * K + k]) * Number(b.items[k]);
          items[r] = f32 ? Math.fround(acc) : acc;
        } else {
          let acc = 0n;
          for (let k = 0; k < K; k += 1) acc += BigInt(a.items[r * K + k]) * BigInt(b.items[k]);
          items[r] = vecCheckInt(acc, spec, elem);
        }
      }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: M, elem, items }));
    }
    if (a.kind === "vector" && b.kind === "matrix") {
      if (a.cols !== b.rows) {
        const msg = `vector-matrix dimension mismatch for matmul: [${a.cols}] * [${b.rows}, ${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const K = a.cols;
      const N = b.cols;
      const items = new Array(N);
      for (let c = 0; c < N; c += 1) {
        if (isF) {
          let acc = 0;
          for (let k = 0; k < K; k += 1) acc += Number(a.items[k]) * Number(b.items[k * N + c]);
          items[c] = f32 ? Math.fround(acc) : acc;
        } else {
          let acc = 0n;
          for (let k = 0; k < K; k += 1) acc += BigInt(a.items[k]) * BigInt(b.items[k * N + c]);
          items[c] = vecCheckInt(acc, spec, elem);
        }
      }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: N, elem, items }));
    }
    const msg = `invalid operands for matmul: ${a.kind} * ${b.kind}`;
    if (raiseHostError(msg)) return 0n;
    throw faberError(msg, `error[ERR019]: ${msg}`, 70);
  }

  function det3(a00, a01, a02, a10, a11, a12, a20, a21, a22) {
    return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
  }

  function vecDet(m) {
    const n = m.rows;
    const a = m.items.map(Number);
    if (n === 1) return a[0];
    if (n === 2) return a[0] * a[3] - a[1] * a[2];
    if (n === 3) return det3(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    if (n === 4) {
      return (
        a[0] * det3(a[5], a[6], a[7], a[9], a[10], a[11], a[13], a[14], a[15]) -
        a[1] * det3(a[4], a[6], a[7], a[8], a[10], a[11], a[12], a[14], a[15]) +
        a[2] * det3(a[4], a[5], a[7], a[8], a[9], a[11], a[12], a[13], a[15]) -
        a[3] * det3(a[4], a[5], a[6], a[8], a[9], a[10], a[12], a[13], a[14])
      );
    }
    const mat = [];
    for (let r = 0; r < n; r += 1) mat.push(a.slice(r * n, (r + 1) * n));
    let det = 1;
    for (let i = 0; i < n; i += 1) {
      let piv = i;
      for (let r = i + 1; r < n; r += 1) if (Math.abs(mat[r][i]) > Math.abs(mat[piv][i])) piv = r;
      if (Math.abs(mat[piv][i]) === 0) return 0;
      if (piv !== i) { [mat[i], mat[piv]] = [mat[piv], mat[i]]; det = -det; }
      det *= mat[i][i];
      for (let r = i + 1; r < n; r += 1) {
        const f = mat[r][i] / mat[i][i];
        for (let c = i; c < n; c += 1) mat[r][c] -= f * mat[i][c];
      }
    }
    return det;
  }

  function vecInverseOption(m) {
    const n = m.rows;
    const aug = [];
    for (let r = 0; r < n; r += 1) {
      const row = new Array(2 * n).fill(0);
      for (let c = 0; c < n; c += 1) row[c] = Number(m.items[r * n + c]);
      row[n + r] = 1;
      aug.push(row);
    }
    for (let i = 0; i < n; i += 1) {
      let piv = i;
      for (let r = i + 1; r < n; r += 1) if (Math.abs(aug[r][i]) > Math.abs(aug[piv][i])) piv = r;
      if (Math.abs(aug[piv][i]) < 1e-12) {
        return handles.alloc({ kind: "option", elemKind: 3, present: false, value: 0n });
      }
      if (piv !== i) [aug[i], aug[piv]] = [aug[piv], aug[i]];
      const diag = aug[i][i];
      for (let c = 0; c < 2 * n; c += 1) aug[i][c] /= diag;
      for (let r = 0; r < n; r += 1) {
        if (r === i) continue;
        const f = aug[r][i];
        for (let c = 0; c < 2 * n; c += 1) aug[r][c] -= f * aug[i][c];
      }
    }
    const spec = vecSpec(m.elem);
    const items = new Array(n * n);
    for (let r = 0; r < n; r += 1) {
      for (let c = 0; c < n; c += 1) {
        items[r * n + c] = spec.bits === 32 ? Math.fround(aug[r][n + c]) : aug[r][n + c];
      }
    }
    const invH = handles.alloc({ kind: "matrix", rows: n, cols: n, elem: m.elem, items });
    return handles.alloc({ kind: "option", elemKind: 3, present: true, value: BigInt(invH) });
  }

  function vecFromList(listH, elemH, rows, cols) {
    const rawElem = texts.read(elemH);
    const colonIdx = rawElem.indexOf(":");
    const elem = colonIdx >= 0 ? rawElem.slice(0, colonIdx) : rawElem;
    const mode = colonIdx >= 0 ? rawElem.slice(colonIdx + 1) : "";
    const isMat = rows > 0;
    const count = isMat ? rows * cols : cols;
    const items = new Array(count);
    const spec = vecSpec(elem);
    if (listH === 0) {
      const z = spec.cls === "complex" ? { re: 0, im: 0 } : spec.cls === "float" ? 0 : spec.cls === "bool" ? false : 0n;
      items.fill(z);
      return handles.alloc({ kind: isMat ? "matrix" : "vector", rows: isMat ? rows : 0, cols, elem, items });
    }
    const arr = handles.get(listH);
    if (mode === "le" || mode === "be") {
      const needBytes = count * spec.byteWidth;
      if (arr.items.length !== needBytes) {
        const msg = `list<b8> endian width mismatch: expected ${needBytes} bytes, got ${arr.items.length}`;
        if (raiseHostError(msg)) return 0;
        throw faberError(msg, `error: ${msg}`, 70);
      }
      const little = mode === "le";
      for (let i = 0; i < count; i += 1) {
        items[i] = decodeLaneBytes(arr.items, i * spec.byteWidth, spec, little);
      }
      return handles.alloc({ kind: isMat ? "matrix" : "vector", rows: isMat ? rows : 0, cols, elem, items });
    }
    if (!isMat) {
      if (arr.items.length !== cols) {
        const msg = `expected vector length ${cols}, got ${arr.items.length}`;
        if (raiseHostError(msg)) return 0;
        throw faberError(msg, `error: ${msg}`, 70);
      }
      for (let i = 0; i < cols; i += 1) items[i] = vecCastVal(arr.items[i], spec, elem);
    } else if (arr.items.length === count && (count === 0 || typeof arr.items[0] !== "bigint" || !handles.tryGet(Number(arr.items[0])) || handles.tryGet(Number(arr.items[0])).kind !== "array")) {
      for (let i = 0; i < count; i += 1) items[i] = vecCastVal(arr.items[i], spec, elem);
    } else {
      if (arr.items.length !== rows) {
        const msg = `list to matrix conversion failed: expected ${rows} rows (or ${count} elements), got ${arr.items.length}`;
        if (raiseHostError(msg)) return 0;
        throw faberError(msg, `error: ${msg}`, 70);
      }
      for (let r = 0; r < rows; r += 1) {
        const rowArr = handles.tryGet(Number(arr.items[r]));
        if (!rowArr || rowArr.kind !== "array") {
          const msg = `list to matrix conversion failed: expected ${count} elements, got ${arr.items.length}`;
          if (raiseHostError(msg)) return 0;
          throw faberError(msg, `error: ${msg}`, 70);
        }
        if (rowArr.items.length !== cols) {
          const msg = `list to matrix conversion failed: expected matrix cols ${cols}, got ${rowArr.items.length}`;
          if (raiseHostError(msg)) return 0;
          throw faberError(msg, `error: ${msg}`, 70);
        }
        for (let c = 0; c < cols; c += 1) items[r * cols + c] = vecCastVal(rowArr.items[c], spec, elem);
      }
    }
    return handles.alloc({ kind: isMat ? "matrix" : "vector", rows: isMat ? rows : 0, cols, elem, items });
  }

  function vecToFlatList(v) {
    const spec = vecSpec(v.elem);
    const ek = spec.cls === "float" ? 2 : spec.cls === "bool" ? 4 : spec.cls === "complex" ? 3 : 1;
    const pack = (x) => {
      if (spec.cls === "complex") {
        const c = (x && typeof x === "object" && "re" in x) ? x : { re: Number(x), im: 0 };
        return BigInt(handles.alloc({ kind: "complex", re: c.re, im: c.im, isF32: spec.bits === 32 }));
      }
      return spec.cls === "float" ? Number(x) : spec.cls === "bool" ? (x ? 1n : 0n) : BigInt(x);
    };
    return handles.alloc({ kind: "array", elemKind: ek, items: v.items.map(pack) });
  }

  function vecToNestedList(v) {
    if (v.kind === "vector") return vecToFlatList(v);
    const spec = vecSpec(v.elem);
    const ek = spec.cls === "float" ? 2 : spec.cls === "bool" ? 4 : spec.cls === "complex" ? 3 : 1;
    const pack = (x) => {
      if (spec.cls === "complex") {
        const c = (x && typeof x === "object" && "re" in x) ? x : { re: Number(x), im: 0 };
        return BigInt(handles.alloc({ kind: "complex", re: c.re, im: c.im, isF32: spec.bits === 32 }));
      }
      return spec.cls === "float" ? Number(x) : spec.cls === "bool" ? (x ? 1n : 0n) : BigInt(x);
    };
    const rows = [];
    for (let r = 0; r < v.rows; r += 1) {
      const rowItems = [];
      for (let c = 0; c < v.cols; c += 1) rowItems.push(pack(v.items[r * v.cols + c]));
      rows.push(BigInt(handles.alloc({ kind: "array", elemKind: ek, items: rowItems })));
    }
    return handles.alloc({ kind: "array", elemKind: 3, items: rows });
  }

  function vecToList(h) {
    return vecToFlatList(handles.get(h));
  }

  function vecGetF64(h, r, c) {
    const v = handles.get(h);
    const idx = vecIndex(v, Number(r), Number(c));
    if (idx < 0) return 0;
    return Number(v.items[idx]);
  }

  function vecGetI64(h, r, c) {
    const v = handles.get(h);
    const idx = vecIndex(v, Number(r), Number(c));
    if (idx < 0) return 0n;
    const val = v.items[idx];
    if (typeof val === "boolean") return val ? 1n : 0n;
    if (val && typeof val === "object" && "re" in val) {
      return BigInt(handles.alloc({ kind: "complex", re: val.re, im: val.im, isF32: vecSpec(v.elem).bits === 32 }));
    }
    return BigInt.asIntN(64, BigInt(val));
  }

  function vecSetF64(h, r, c, val) {
    const v = handles.get(h);
    const idx = vecIndex(v, Number(r), Number(c));
    if (idx < 0) return;
    v.items[idx] = v.elem === "f32" ? Math.fround(val) : val;
  }

  function vecSetI64(h, r, c, val) {
    const v = handles.get(h);
    const idx = vecIndex(v, Number(r), Number(c));
    if (idx < 0) return;
    const spec = vecSpec(v.elem);
    v.items[idx] = vecCastVal(val, spec, v.elem);
  }

  function vecBinop(opH, aRaw, aKind, bRaw, bKind, outElemH) {
    const op = texts.read(opH);
    const outElem = outElemH ? texts.read(outElemH) : "";
    const aVec = aKind === 0 ? handles.get(Number(aRaw)) : null;
    const bVec = bKind === 0 ? handles.get(Number(bRaw)) : null;
    const unpackScalar = (raw, kind) => {
      if (kind === 2) return i64BitsToF64(raw);
      if (kind === 3) return Number(raw) !== 0;
      if (kind === 4) return BigInt.asUintN(64, BigInt(raw));
      if (kind === 5) {
        const c = handles.get(Number(raw));
        return { re: c.re, im: c.im };
      }
      return BigInt(raw);
    };
    if (op === "eq" || op === "not-eq" || op === "ne" || op === "strict-eq" || op === "strict-not-eq" || op === "approx-eq" || op === "approx-not-eq") {
      const eq = aVec && bVec && aggregateEq(Number(aRaw), Number(bRaw)) === 1;
      const neg = op === "not-eq" || op === "ne" || op === "strict-not-eq" || op === "approx-not-eq";
      return (neg ? !eq : eq) ? 1n : 0n;
    }
    if (op === "dot") {
      if (aVec && bVec && aVec.kind === "vector" && bVec.kind === "vector") {
        const spec = vecSpec(outElem || aVec.elem);
        if (spec.cls === "complex") {
          const f = spec.bits === 32 ? Math.fround : (v) => v;
          let re = 0;
          let im = 0;
          for (let i = 0; i < aVec.cols; i += 1) {
            const x = aVec.items[i];
            const y = bVec.items[i];
            re += x.re * y.re - x.im * y.im;
            im += x.re * y.im + x.im * y.re;
          }
          return BigInt(handles.alloc({ kind: "complex", re: f(re), im: f(im), isF32: spec.bits === 32 }));
        }
        if (spec.cls === "float") {
          let acc = 0;
          for (let i = 0; i < aVec.cols; i += 1) acc += Number(aVec.items[i]) * Number(bVec.items[i]);
          return f64ToI64Bits(spec.bits === 32 ? Math.fround(acc) : acc);
        }
        let acc = 0n;
        for (let i = 0; i < aVec.cols; i += 1) acc += BigInt(aVec.items[i]) * BigInt(bVec.items[i]);
        return BigInt.asIntN(64, vecCheckInt(acc, spec, aVec.elem));
      }
      return vecMatmul(aVec, bVec, outElem);
    }
    if (op === "matmul" || op === "applica") return vecMatmul(aVec, bVec, outElem);
    if (op === "cross") {
      const elem = outElem || aVec.elem;
      const spec = vecSpec(elem);
      const ax = aVec.items;
      const bx = bVec.items;
      const items = spec.cls === "float"
        ? [ax[1] * bx[2] - ax[2] * bx[1], ax[2] * bx[0] - ax[0] * bx[2], ax[0] * bx[1] - ax[1] * bx[0]].map((x) => spec.bits === 32 ? Math.fround(x) : x)
        : [ax[1] * bx[2] - ax[2] * bx[1], ax[2] * bx[0] - ax[0] * bx[2], ax[0] * bx[1] - ax[1] * bx[0]].map((x) => vecCheckInt(x, spec, elem));
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: 3, elem, items }));
    }
    if (op === "tensor-product") {
      const elem = outElem || aVec.elem;
      const spec = vecSpec(elem);
      const R = aVec.cols;
      const C = bVec.cols;
      const items = new Array(R * C);
      for (let r = 0; r < R; r += 1) {
        for (let c = 0; c < C; c += 1) {
          items[r * C + c] = spec.cls === "float"
            ? (spec.bits === 32 ? Math.fround(Number(aVec.items[r]) * Number(bVec.items[c])) : Number(aVec.items[r]) * Number(bVec.items[c]))
            : vecCheckInt(BigInt(aVec.items[r]) * BigInt(bVec.items[c]), spec, elem);
        }
      }
      return BigInt(handles.alloc({ kind: "matrix", rows: R, cols: C, elem, items }));
    }
    const ref = aVec || bVec;
    const isCmp = op === "lt" || op === "lt-eq" || op === "le" || op === "gt" || op === "gt-eq" || op === "ge" || op === "lane-eq" || op === "lane-ne";
    const isLogic = op === "and" || op === "or";
    const isTrueDiv = op === "true-div";
    const elem = isCmp || isLogic ? "bool" : isTrueDiv ? (outElem || "f64") : (outElem || ref.elem);
    const spec = vecSpec(elem);
    const inSpec = vecSpec(ref.elem);
    const aScalar = aVec ? null : unpackScalar(aRaw, aKind);
    const bScalar = bVec ? null : unpackScalar(bRaw, bKind);
    const n = ref.items.length;
    const items = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const x = aVec ? aVec.items[i] : aScalar;
      const y = bVec ? bVec.items[i] : bScalar;
      items[i] = vecLaneBinop(op, x, y, spec, inSpec, elem);
    }
    return BigInt(handles.alloc({ kind: ref.kind, rows: ref.rows, cols: ref.cols, elem, items }));
  }

  function vecUnary(opH, aH, arg1Raw, arg2Raw, argKinds) {
    const op = texts.read(opH);
    const a = handles.get(aH);
    const k1 = argKinds & 0xf;
    const k2 = (argKinds >> 4) & 0xf;
    const unpack = (raw, k) => {
      if (k === 0) return handles.get(Number(raw));
      if (k === 2) return i64BitsToF64(raw);
      if (k === 3) return Number(raw) !== 0;
      if (k === 4) return BigInt.asUintN(64, BigInt(raw));
      return BigInt(raw);
    };
    if (op === "to-bytes-le" || op === "to-bytes-be") {
      const spec = vecSpec(a.elem);
      const little = op === "to-bytes-le";
      const out = [];
      for (const x of a.items) encodeLaneBytes(x, spec, little, out);
      return BigInt(handles.alloc({ kind: "array", elemKind: 1, items: out }));
    }
    if (op === "to-list-flat") return BigInt(vecToFlatList(a));
    if (op === "to-list-nested") return BigInt(vecToNestedList(a));
    if (op === "slice" || op.startsWith("slice:")) {
      const r = handles.get(Number(arg1Raw));
      const idxs = expandRange(Number(r.start), Number(r.end), Number(r.step), Boolean(r.inclusive));
      const items = [];
      for (const idx of idxs) {
        if (idx < 0 || idx >= a.cols) {
          const msg = `array index out of bounds: vector slice index ${idx} outside 0‥${a.cols}`;
          if (raiseHostError(msg)) return 0n;
          throw faberError(msg, `error[ERR019]: ${msg}`, 70);
        }
        items.push(a.items[idx]);
      }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: items.length, elem: a.elem, items }));
    }
    if (op === "mslice") {
      const rSpec = k1 === 0 ? handles.get(Number(arg1Raw)) : null;
      const cSpec = k2 === 0 ? handles.get(Number(arg2Raw)) : null;
      const rIdxs = rSpec ? expandRange(Number(rSpec.start), Number(rSpec.end), Number(rSpec.step), Boolean(rSpec.inclusive)) : [Number(arg1Raw)];
      const cIdxs = cSpec ? expandRange(Number(cSpec.start), Number(cSpec.end), Number(cSpec.step), Boolean(cSpec.inclusive)) : [Number(arg2Raw)];
      const items = [];
      for (const ri of rIdxs) {
        for (const ci of cIdxs) {
          const idx = vecIndex(a, ri, ci);
          if (idx < 0) return 0n;
          items.push(a.items[idx]);
        }
      }
      if (!rSpec || !cSpec) {
        return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: items.length, elem: a.elem, items }));
      }
      return BigInt(handles.alloc({ kind: "matrix", rows: rIdxs.length, cols: cIdxs.length, elem: a.elem, items }));
    }
    if (op.startsWith("swizzle:")) {
      const pat = op.slice(8);
      const lanes = [];
      for (let i = 0; i < pat.length; i += 1) {
        const idx = vecSwizzleIdx(pat[i]);
        if (idx < 0 || idx >= a.cols) {
          const msg = `invalid swizzle lane '${pat[i]}'`;
          if (raiseHostError(msg)) return 0n;
          throw faberError(msg, `error[ERR019]: ${msg}`, 70);
        }
        lanes.push(a.items[idx]);
      }
      if (lanes.length === 1) {
        const v = lanes[0];
        const spec = vecSpec(a.elem);
        if (spec.cls === "complex") {
          const c = (v && typeof v === "object" && "re" in v) ? v : { re: Number(v), im: 0 };
          return BigInt(handles.alloc({ kind: "complex", re: c.re, im: c.im, isF32: spec.bits === 32 }));
        }
        if (spec.cls === "float") return f64ToI64Bits(Number(v));
        if (spec.cls === "bool") return v ? 1n : 0n;
        return BigInt.asIntN(64, BigInt(v));
      }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: lanes.length, elem: a.elem, items: lanes }));
    }
    if (op === "rows") return BigInt(a.rows);
    if (op === "cols") return BigInt(a.cols);
    if (op === "len" || op === "length" || op === "longitudo") return BigInt(a.items.length);
    if (op === "sum" || op === "summa" || op === "mean" || op === "norm") {
      const spec = vecSpec(a.elem);
      if (op === "norm" && spec.cls === "complex") {
        throw faberError("unary operation Sqrt on Complex", "error[E0002]: unary operation Sqrt on Complex", 70);
      }
      if (spec.cls === "complex") {
        const f = spec.bits === 32 ? Math.fround : (x) => x;
        let re = 0;
        let im = 0;
        for (const x of a.items) {
          re += Number(x.re);
          im += Number(x.im);
        }
        if (op === "mean") {
          re /= a.items.length;
          im /= a.items.length;
        }
        return BigInt(handles.alloc({ kind: "complex", re: f(re), im: f(im), isF32: spec.bits === 32 }));
      }
      if (spec.cls === "float") {
        let acc = 0;
        for (const x of a.items) acc += op === "norm" ? Number(x) * Number(x) : Number(x);
        if (op === "mean") acc /= a.items.length;
        if (op === "norm") acc = Math.sqrt(acc);
        return f64ToI64Bits(spec.bits === 32 ? Math.fround(acc) : acc);
      }
      let acc = 0n;
      for (const x of a.items) acc += BigInt(x);
      return BigInt.asIntN(64, acc);
    }
    if (op === "transpose") {
      const R = a.rows;
      const C = a.cols;
      const items = new Array(R * C);
      for (let r = 0; r < R; r += 1) for (let c = 0; c < C; c += 1) items[c * R + r] = a.items[r * C + c];
      return BigInt(handles.alloc({ kind: "matrix", rows: C, cols: R, elem: a.elem, items }));
    }
    if (op === "inversa") return BigInt(vecInverseOption(a));
    if (op === "determinans" || op === "det") return f64ToI64Bits(vecDet(a));
    if (op === "normalize") {
      const spec = vecSpec(a.elem);
      if (spec.cls === "complex") {
        throw faberError("unary operation Sqrt on Complex", "error[E0002]: unary operation Sqrt on Complex", 70);
      }
      let s = 0;
      for (const x of a.items) s += Number(x) * Number(x);
      const len = Math.sqrt(s);
      const items = len === 0
        ? a.items.map(() => 0)
        : a.items.map((x) => spec.bits === 32 ? Math.fround(Number(x) / len) : Number(x) / len);
      return BigInt(handles.alloc({ kind: a.kind, rows: a.rows, cols: a.cols, elem: a.elem, items }));
    }
    const spec = vecSpec(a.elem);
    const b = k1 !== 15 ? unpack(arg1Raw, k1) : null;
    const c = k2 !== 15 ? unpack(arg2Raw, k2) : null;
    const items = new Array(a.items.length);
    for (let i = 0; i < a.items.length; i += 1) {
      const x = a.items[i];
      if (op === "fma") {
        const y = k1 === 0 ? b.items[i] : b;
        const z = k2 === 0 ? c.items[i] : c;
        const res = fmaF64(Number(x), Number(y), Number(z));
        items[i] = spec.bits === 32 ? Math.fround(res) : res;
      } else if (op === "lerp") {
        const y = k1 === 0 ? b.items[i] : b;
        const t = k2 === 0 ? c.items[i] : c;
        const res = Number(x) + (Number(y) - Number(x)) * Number(t);
        items[i] = spec.bits === 32 ? Math.fround(res) : res;
      } else if (op === "clamp") {
        const lo = k1 === 0 ? b.items[i] : b;
        const hi = k2 === 0 ? c.items[i] : c;
        items[i] = spec.cls === "float"
          ? (spec.bits === 32 ? Math.fround(Math.min(Math.max(Number(x), Number(lo)), Number(hi))) : Math.min(Math.max(Number(x), Number(lo)), Number(hi)))
          : (x < lo ? lo : x > hi ? hi : x);
      } else {
        items[i] = vecLaneUnary(op, x, spec, a.elem);
      }
    }
    return BigInt(handles.alloc({ kind: a.kind, rows: a.rows, cols: a.cols, elem: a.elem, items }));
  }

  function vecSelect(maskH, aRaw, aKind, bRaw, bKind) {
    const m = handles.get(maskH);
    const aVec = aKind === 0 ? handles.get(Number(aRaw)) : null;
    const bVec = bKind === 0 ? handles.get(Number(bRaw)) : null;
    const ref = aVec || bVec;
    const elem = ref ? ref.elem : (aKind === 2 || bKind === 2 ? "f64" : aKind === 3 || bKind === 3 ? "bool" : "i64");
    const spec = vecSpec(elem);
    const unpack = (raw, k) => {
      if (k === 2) return i64BitsToF64(raw);
      if (k === 3) return Number(raw) !== 0;
      if (k === 4) return BigInt.asUintN(64, BigInt(raw));
      if (k === 5) {
        const c = handles.get(Number(raw));
        return { re: c.re, im: c.im };
      }
      return BigInt(raw);
    };
    const aSc = aVec ? null : vecCastVal(unpack(aRaw, aKind), spec, elem);
    const bSc = bVec ? null : vecCastVal(unpack(bRaw, bKind), spec, elem);
    const items = new Array(m.items.length);
    for (let i = 0; i < m.items.length; i += 1) {
      items[i] = m.items[i] ? (aVec ? aVec.items[i] : aSc) : (bVec ? bVec.items[i] : bSc);
    }
    return handles.alloc({ kind: m.kind, rows: m.rows, cols: m.cols, elem, items });
  }

  function vecCast(h, targetElemH) {
    const v = handles.get(h);
    const elem = texts.read(targetElemH);
    const spec = vecSpec(elem);
    const items = v.items.map((x) => vecCastVal(x, spec, elem));
    return handles.alloc({ kind: v.kind, rows: v.rows, cols: v.cols, elem, items });
  }

  function vecText(h) {
    const v = handles.get(h);
    const fmt = (x) => {
      if (v.elem === "bool") return x ? displayTokens.true : displayTokens.false;
      if (v.elem === "cf32" || v.elem === "cf64" || v.elem === "complex") {
        const f = v.elem === "cf32" ? formatF32 : formatFloat;
        const sign = x.im < 0 ? " - " : " + ";
        return `${f(x.re)}${sign}${f(Math.abs(x.im))}i`;
      }
      if (v.elem === "f32") return formatF32(Number(x));
      if (v.elem === "f64" || v.elem === "float" || v.elem === "f16" || v.elem === "bf16") return formatFloat(Number(x));
      return BigInt(x).toString();
    };
    if (v.kind === "vector") return texts.intern("[" + v.items.map(fmt).join(", ") + "]");
    const rowStrs = [];
    for (let r = 0; r < v.rows; r += 1) {
      const cols = [];
      for (let c = 0; c < v.cols; c += 1) cols.push(fmt(v.items[r * v.cols + c]));
      rowStrs.push("[" + cols.join(", ") + "]");
    }
    return texts.intern("[" + rowStrs.join(", ") + "]");
  }

  return {
    vecFromList,
    vecToList,
    vecGetF64,
    vecGetI64,
    vecSetF64,
    vecSetI64,
    vecBinop,
    vecUnary,
    vecSelect,
    vecCast,
    vecText,
  };
}
