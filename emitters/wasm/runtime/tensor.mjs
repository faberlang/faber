// Zero-dependency CPU N-D tensor runtime for `faber-emit-wasm`.
// Shared by `browser.mjs` and `host.mjs` via `./core.mjs`.

import { formatF32, fmaF64 } from "./vector.mjs";

const INT_BOUNDS = {
  i8: [-128n, 127n],
  i16: [-32768n, 32767n],
  i32: [-2147483648n, 2147483647n],
  i64: [-9223372036854775808n, 9223372036854775807n],
  u8: [0n, 255n],
  b8: [0n, 255n],
  u16: [0n, 65535n],
  b16: [0n, 65535n],
  u32: [0n, 4294967295n],
  b32: [0n, 4294967295n],
  u64: [0n, 18446744073709551615n],
  b64: [0n, 18446744073709551615n],
};

const FLOAT_ELEMS = new Set(["f16", "bf16", "f32", "f64", "float"]);
const UNSIGNED_ELEMS = new Set(["u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64"]);

function isFloatElem(elem) {
  return FLOAT_ELEMS.has(elem);
}

function isIntElem(elem) {
  return Object.prototype.hasOwnProperty.call(INT_BOUNDS, elem);
}

function isNumericElem(elem) {
  return isFloatElem(elem) || isIntElem(elem);
}

function isBoolElem(elem) {
  return elem === "bool";
}

function shapeSize(shape) {
  let n = 1;
  for (let i = 0; i < shape.length; i += 1) {
    n *= shape[i];
  }
  return n;
}

function computeStrides(shape) {
  const strides = new Array(shape.length);
  let s = 1;
  for (let i = shape.length - 1; i >= 0; i -= 1) {
    strides[i] = s;
    s *= shape[i];
  }
  return strides;
}

function normAxis(axis, rank) {
  const a = Number(axis);
  return a < 0 ? rank + a : a;
}

function broadcastShapes(a, b) {
  const ra = a.length;
  const rb = b.length;
  const r = Math.max(ra, rb);
  const out = new Array(r);
  for (let i = 0; i < r; i += 1) {
    const da = i < r - ra ? 1 : a[i - (r - ra)];
    const db = i < r - rb ? 1 : b[i - (r - rb)];
    if (da !== db && da !== 1 && db !== 1) return null;
    out[i] = Math.max(da, db);
  }
  return out;
}

function elemKindCode(elem) {
  if (isFloatElem(elem)) return 2;
  if (isIntElem(elem)) return 1;
  if (isBoolElem(elem)) return 4;
  if (elem === "string" || elem === "ascii" || elem === "char") return 4;
  return 3;
}

function zeroVal(elem) {
  if (isFloatElem(elem)) return 0.0;
  if (isIntElem(elem)) return 0n;
  if (isBoolElem(elem)) return 0n;
  return 0n;
}

function oneVal(elem) {
  if (isFloatElem(elem)) return 1.0;
  if (isIntElem(elem)) return 1n;
  if (isBoolElem(elem)) return 1n;
  return 1n;
}

function f32Bits(v) {
  const dv = new DataView(new ArrayBuffer(4));
  dv.setFloat32(0, v, true);
  return dv.getUint32(0, true);
}

function f16FromF64(v) {
  return Math.fround(v);
}

function geluExact(x) {
  const c = Math.sqrt(2.0 / Math.PI);
  return 0.5 * x * (1.0 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function siluVal(x) {
  return x / (1.0 + Math.exp(-x));
}

function sigmoidVal(x) {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1.0 / (1.0 + e);
  }
  const e = Math.exp(x);
  return e / (1.0 + e);
}

function shapeKey(shape) {
  return shape.join(",");
}

export function createTensorRuntime({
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
  function trap(msg, code = null, exitCode = 70) {
    if (raiseHostError(msg)) return 0;
    const line = code ? `error[${code}]: ${msg}` : `error: ${msg}`;
    throw faberError(msg, line, exitCode);
  }

  function trapRange(msg, code = null, exitCode = 70) {
    if (raiseHostError(msg)) return 0;
    const line = code ? `error[${code}]: ${msg}` : `error: ${msg}`;
    throw faberRangeError(msg, line, exitCode);
  }

  function roundFloatElem(v, elem) {
    const n = Number(v);
    if (elem === "f32") return Math.fround(n);
    if (elem === "f16" || elem === "bf16") return f16FromF64(n);
    return n;
  }

  function checkedIntElem(bi, elem) {
    const b = INT_BOUNDS[elem];
    if (!b) return bi;
    if (bi < b[0] || bi > b[1]) {
      trapRange(`integer overflow: ${bi} does not fit in \`${elem}\``, "ERR018", 70);
      return 0n;
    }
    return bi;
  }

  function coerceToElem(val, elem) {
    if (isFloatElem(elem)) {
      const n = typeof val === "bigint" ? Number(val) : Number(val);
      return roundFloatElem(n, elem);
    }
    if (isIntElem(elem)) {
      let bi;
      if (typeof val === "bigint") {
        bi = val;
      } else if (typeof val === "number") {
        bi = BigInt(Math.trunc(val));
      } else {
        bi = BigInt(val);
      }
      return checkedIntElem(bi, elem);
    }
    if (isBoolElem(elem)) {
      return val && val !== 0n ? 1n : 0n;
    }
    return typeof val === "bigint" ? val : BigInt(Number(val));
  }

  function coerceUncheckedU64(raw, elem) {
    if (UNSIGNED_ELEMS.has(elem)) {
      return BigInt.asUintN(64, typeof raw === "bigint" ? raw : BigInt(raw));
    }
    return BigInt.asIntN(64, typeof raw === "bigint" ? raw : BigInt(raw));
  }

  function coerceForStoreRaw(raw, elem) {
    if (isIntElem(elem)) {
      const bi = coerceUncheckedU64(raw, elem);
      return checkedIntElem(bi, elem);
    }
    if (isBoolElem(elem)) {
      return BigInt(raw) !== 0n ? 1n : 0n;
    }
    return typeof raw === "bigint" ? raw : BigInt(Number(raw));
  }

  function allocTensor(shape, elem, items) {
    return handles.alloc({
      kind: "tensor",
      shape: shape.slice(),
      elem,
      items,
    });
  }

  function readShapeList(shapeListH) {
    if (!shapeListH) return [];
    const arr = handles.get(shapeListH);
    return arr.items.map((x) => Number(x));
  }

  function readElem(elemPtr) {
    if (!elemPtr) return "f32";
    const s = texts.read(elemPtr);
    return s || "f32";
  }

  function readIntList(listH) {
    if (!listH) return [];
    const obj = handles.get(listH);
    if (obj.kind === "tensor") return obj.items.map((x) => Number(x));
    return obj.items.map((x) => Number(x));
  }

  function flattenNestedList(listH) {
    const arr = handles.get(listH);
    if (!arr || arr.kind !== "array") return { shape: [], items: [] };
    if (arr.items.length === 0) return { shape: [0], items: [] };
    const first = handles.tryGet(Number(arr.items[0]));
    if (arr.elemKind === 3 && first && first.kind === "array") {
      let innerShape = null;
      const out = [];
      for (let i = 0; i < arr.items.length; i += 1) {
        const sub = flattenNestedList(Number(arr.items[i]));
        if (innerShape === null) {
          innerShape = sub.shape;
        } else if (shapeKey(innerShape) !== shapeKey(sub.shape)) {
          trap("ragged nested list in tensor conversion", "ERR019", 70);
          return { shape: [], items: [] };
        }
        for (let j = 0; j < sub.items.length; j += 1) out.push(sub.items[j]);
      }
      return { shape: [arr.items.length, ...innerShape], items: out };
    }
    return { shape: [arr.items.length], items: arr.items.slice() };
  }

  function unpackBytesToElems(byteItems, elem, endianMode) {
    const le = endianMode !== 2;
    const u8 = new Uint8Array(byteItems.length);
    for (let i = 0; i < byteItems.length; i += 1) u8[i] = Number(byteItems[i]) & 0xff;
    const dv = new DataView(u8.buffer);
    const out = [];
    let stride = 8;
    if (elem === "f32" || elem === "i32" || elem === "u32" || elem === "b32") stride = 4;
    else if (elem === "i16" || elem === "u16" || elem === "b16" || elem === "f16" || elem === "bf16") stride = 2;
    else if (elem === "i8" || elem === "u8" || elem === "b8" || elem === "bool") stride = 1;
    if (u8.length % stride !== 0) {
      trap("byte length not divisible by element width", "ERR016", 65);
      return out;
    }
    for (let off = 0; off < u8.length; off += stride) {
      if (elem === "f32") out.push(dv.getFloat32(off, le));
      else if (elem === "f64" || elem === "float") out.push(dv.getFloat64(off, le));
      else if (elem === "i8") out.push(BigInt(dv.getInt8(off)));
      else if (elem === "u8" || elem === "b8") out.push(BigInt(dv.getUint8(off)));
      else if (elem === "bool") out.push(dv.getUint8(off) !== 0 ? 1n : 0n);
      else if (elem === "i16") out.push(BigInt(dv.getInt16(off, le)));
      else if (elem === "u16" || elem === "b16") out.push(BigInt(dv.getUint16(off, le)));
      else if (elem === "i32") out.push(BigInt(dv.getInt32(off, le)));
      else if (elem === "u32" || elem === "b32") out.push(BigInt(dv.getUint32(off, le)));
      else if (elem === "u64" || elem === "b64") out.push(dv.getBigUint64(off, le));
      else out.push(dv.getBigInt64(off, le));
    }
    return out;
  }

  function packElemsToBytes(items, elem, endianMode) {
    const le = endianMode !== 2;
    let stride = 8;
    if (elem === "f32" || elem === "i32" || elem === "u32" || elem === "b32") stride = 4;
    else if (elem === "i16" || elem === "u16" || elem === "b16" || elem === "f16" || elem === "bf16") stride = 2;
    else if (elem === "i8" || elem === "u8" || elem === "b8" || elem === "bool") stride = 1;
    const buf = new ArrayBuffer(items.length * stride);
    const dv = new DataView(buf);
    for (let i = 0; i < items.length; i += 1) {
      const off = i * stride;
      const v = items[i];
      if (elem === "f32") dv.setFloat32(off, Number(v), le);
      else if (elem === "f64" || elem === "float") dv.setFloat64(off, Number(v), le);
      else if (elem === "i8") dv.setInt8(off, Number(v));
      else if (elem === "u8" || elem === "b8") dv.setUint8(off, Number(v));
      else if (elem === "bool") dv.setUint8(off, v ? 1 : 0);
      else if (elem === "i16") dv.setInt16(off, Number(v), le);
      else if (elem === "u16" || elem === "b16") dv.setUint16(off, Number(v), le);
      else if (elem === "i32") dv.setInt32(off, Number(v), le);
      else if (elem === "u32" || elem === "b32") dv.setUint32(off, Number(v), le);
      else if (elem === "u64" || elem === "b64") dv.setBigUint64(off, BigInt(v), le);
      else dv.setBigInt64(off, BigInt(v), le);
    }
    const u8 = new Uint8Array(buf);
    const out = new Array(u8.length);
    for (let i = 0; i < u8.length; i += 1) out[i] = BigInt(u8[i]);
    return out;
  }

  function resolveFlatIndex(ten, idxListH, errPrefix) {
    const idxArr = idxListH ? handles.get(idxListH) : null;
    const coords = idxArr ? idxArr.items : [];
    const rank = ten.shape.length;
    if (rank === 0 && coords.length === 0) return 0;
    if (coords.length !== rank) {
      trapRange(`${errPrefix} invalid index`, "ERR019", 70);
      return -1;
    }
    let flat = 0;
    for (let i = 0; i < rank; i += 1) {
      const c = Number(coords[i]);
      const dim = ten.shape[i];
      if (!Number.isInteger(c) || c < 0 || c >= dim) {
        trapRange(`${errPrefix} invalid index`, "ERR019", 70);
        return -1;
      }
      flat = flat * dim + c;
    }
    return flat;
  }

  function formatElem(val, elem) {
    if (isFloatElem(elem)) {
      if (elem === "f32") return formatF32(Number(val));
      return formatFloat(Number(val));
    }
    if (isBoolElem(elem)) return val && val !== 0n ? displayTokens.true : displayTokens.false;
    if (isIntElem(elem)) return BigInt(val).toString();
    if (elem === "string" || elem === "ascii" || elem === "char") return JSON.stringify(texts.read(Number(val)));
    return String(val);
  }

  function formatNested(ten, dim, off) {
    if (dim === ten.shape.length) {
      return { str: formatElem(ten.items[off], ten.elem), next: off + 1 };
    }
    const len = ten.shape[dim];
    const parts = [];
    let cur = off;
    for (let i = 0; i < len; i += 1) {
      const r = formatNested(ten, dim + 1, cur);
      parts.push(r.str);
      cur = r.next;
    }
    return { str: `[${parts.join(", ")}]`, next: cur };
  }

  function asTensorFromPacked(raw, kind, fallbackElem) {
    if (kind === 0) return handles.get(Number(raw));
    let val;
    if (kind === 2) val = i64BitsToF64(raw);
    else if (kind === 3) val = BigInt(raw) !== 0n ? 1n : 0n;
    else if (kind === 4) val = BigInt.asUintN(64, raw);
    else val = BigInt(raw);
    return { kind: "tensor", shape: [], elem: fallbackElem, items: [val] };
  }

  function packScalarResult(val, elem) {
    if (isFloatElem(elem)) return f64ToI64Bits(roundFloatElem(val, elem));
    if (isBoolElem(elem)) return val && val !== 0n ? 1n : 0n;
    if (isIntElem(elem)) return checkedIntElem(typeof val === "bigint" ? val : BigInt(Math.trunc(Number(val))), elem);
    return typeof val === "bigint" ? val : BigInt(Number(val));
  }

  function evalElemBinop(op, a, b, outElem) {
    if (op === "eq" || op === "strict-eq" || op === "approx-eq" || op === "fuzzy-eq" || op === "is") {
      if (isFloatElem(outElem) || typeof a === "number" || typeof b === "number") return Number(a) === Number(b) ? 1n : 0n;
      return a === b ? 1n : 0n;
    }
    if (op === "ne" || op === "neq" || op === "not-eq" || op === "strict-not-eq" || op === "approx-not-eq" || op === "fuzzy-not-eq" || op === "is-not") {
      if (isFloatElem(outElem) || typeof a === "number" || typeof b === "number") return Number(a) !== Number(b) ? 1n : 0n;
      return a !== b ? 1n : 0n;
    }
    if (op === "lt") return (typeof a === "bigint" && typeof b === "bigint" ? a < b : Number(a) < Number(b)) ? 1n : 0n;
    if (op === "le" || op === "lt-eq") return (typeof a === "bigint" && typeof b === "bigint" ? a <= b : Number(a) <= Number(b)) ? 1n : 0n;
    if (op === "gt") return (typeof a === "bigint" && typeof b === "bigint" ? a > b : Number(a) > Number(b)) ? 1n : 0n;
    if (op === "ge" || op === "gt-eq") return (typeof a === "bigint" && typeof b === "bigint" ? a >= b : Number(a) >= Number(b)) ? 1n : 0n;
    if (op === "and") return (a && a !== 0n && b && b !== 0n) ? 1n : 0n;
    if (op === "or") return ((a && a !== 0n) || (b && b !== 0n)) ? 1n : 0n;
    if (op === "xor") return ((a && a !== 0n) !== (b && b !== 0n)) ? 1n : 0n;

    if (isFloatElem(outElem)) {
      const x = typeof a === "bigint" ? Number(a) : Number(a);
      const y = typeof b === "bigint" ? Number(b) : Number(b);
      let r;
      switch (op) {
        case "add": case "addita": case "plus": r = x + y; break;
        case "sub": case "subtracta": case "minus": r = x - y; break;
        case "mul": case "multiplicata": case "multiplied": case "hadamard": r = x * y; break;
        case "div": case "divisa": case "divided": case "true-div": r = x / y; break;
        case "rem": case "mod": case "floor-rem": r = x % y; break;
        case "floor-div": r = Math.floor(x / y); break;
        case "pow": case "power": r = Math.pow(x, y); break;
        case "min": case "minimus": case "minimum": r = Math.min(x, y); break;
        case "max": case "maximus": case "maximum": r = Math.max(x, y); break;
        case "hypot": r = Math.hypot(x, y); break;
        case "atan2": r = Math.atan2(x, y); break;
        default:
          trap(`unsupported tensor binary op: ${op}`);
          return 0;
      }
      return roundFloatElem(r, outElem);
    }

    const x = typeof a === "bigint" ? a : BigInt(Math.trunc(Number(a)));
    const y = typeof b === "bigint" ? b : BigInt(Math.trunc(Number(b)));
    let r;
    switch (op) {
      case "add": case "addita": case "plus": r = x + y; break;
      case "sub": case "subtracta": case "minus": r = x - y; break;
      case "mul": case "multiplicata": case "multiplied": case "hadamard": r = x * y; break;
      case "div": case "divisa": case "divided": case "floor-div":
        if (y === 0n) { trapRange("integer division failed", "ERR032", 70); return 0n; }
        {
          const r0 = x % y;
          const adj = r0 !== 0n && (r0 < 0n) !== (y < 0n);
          r = x / y - (adj ? 1n : 0n);
        }
        break;
      case "rem": case "mod": case "floor-rem":
        if (y === 0n) { trapRange("integer division failed", "ERR032", 70); return 0n; }
        {
          const r0 = x % y;
          const adj = r0 !== 0n && (r0 < 0n) !== (y < 0n);
          r = r0 + (adj ? y : 0n);
        }
        break;
      case "pow": case "power":
        if (y < 0n) { trapRange("integer power failed: negative exponent", "ERR032", 70); return 0n; }
        r = x ** y;
        break;
      case "min": case "minimus": case "minimum": r = x < y ? x : y; break;
      case "max": case "maximus": case "maximum": r = x > y ? x : y; break;
      case "bit-and": r = x & y; break;
      case "bit-or": r = x | y; break;
      case "bit-xor": r = x ^ y; break;
      default:
        trap(`unsupported tensor integer binary op: ${op}`);
        return 0n;
    }
    return checkedIntElem(r, outElem);
  }

  function isCmpOp(op) {
    return (
      op === "eq" || op === "ne" || op === "neq" || op === "not-eq" ||
      op === "strict-eq" || op === "strict-not-eq" || op === "approx-eq" || op === "approx-not-eq" ||
      op === "fuzzy-eq" || op === "fuzzy-not-eq" || op === "is" || op === "is-not" ||
      op === "lt" || op === "le" || op === "lt-eq" || op === "gt" || op === "ge" || op === "gt-eq"
    );
  }

  function matmulTensors(a, b, outElem) {
    const ra = a.shape.length;
    const rb = b.shape.length;
    if (ra === 1 && rb === 1) {
      if (a.shape[0] !== b.shape[0]) {
        trap("tensor matmul dimension mismatch");
        return 0n;
      }
      const n = a.shape[0];
      if (isFloatElem(outElem)) {
        let acc = 0.0;
        for (let k = 0; k < n; k += 1) acc += Number(a.items[k]) * Number(b.items[k]);
        return f64ToI64Bits(roundFloatElem(acc, outElem));
      }
      let acc = 0n;
      for (let k = 0; k < n; k += 1) acc += BigInt(a.items[k]) * BigInt(b.items[k]);
      return checkedIntElem(acc, outElem);
    }
    const aShape = ra === 1 ? [1, a.shape[0]] : a.shape;
    const bShape = rb === 1 ? [b.shape[0], 1] : b.shape;
    const M = aShape[aShape.length - 2];
    const K = aShape[aShape.length - 1];
    const Kb = bShape[bShape.length - 2];
    const N = bShape[bShape.length - 1];
    if (K !== Kb) {
      trap(`tensor matmul inner dimension mismatch: ${K} vs ${Kb}`);
      return 0n;
    }
    const aBatch = aShape.slice(0, -2);
    const bBatch = bShape.slice(0, -2);
    const outBatch = broadcastShapes(aBatch, bBatch);
    if (!outBatch) {
      trap("tensor matmul batch shape mismatch");
      return 0n;
    }
    const outBatchSize = shapeSize(outBatch);
    const outItems = new Array(outBatchSize * M * N);
    const aBatchStrides = computeStrides(aBatch);
    const bBatchStrides = computeStrides(bBatch);
    const aMatStride = M * K;
    const bMatStride = K * N;
    const isF = isFloatElem(outElem);
    const isF32 = outElem === "f32";

    for (let bi = 0; bi < outBatchSize; bi += 1) {
      let rem = bi;
      let aBase = 0;
      let bBase = 0;
      for (let d = outBatch.length - 1; d >= 0; d -= 1) {
        const coord = rem % outBatch[d];
        rem = Math.floor(rem / outBatch[d]);
        const da = d - (outBatch.length - aBatch.length);
        if (da >= 0 && aBatch[da] !== 1) aBase += coord * aBatchStrides[da];
        const db = d - (outBatch.length - bBatch.length);
        if (db >= 0 && bBatch[db] !== 1) bBase += coord * bBatchStrides[db];
      }
      aBase *= aMatStride;
      bBase *= bMatStride;
      const oBase = bi * M * N;
      for (let i = 0; i < M; i += 1) {
        for (let j = 0; j < N; j += 1) {
          if (isF) {
            let acc = 0.0;
            for (let k = 0; k < K; k += 1) {
              acc += Number(a.items[aBase + i * K + k]) * Number(b.items[bBase + k * N + j]);
            }
            outItems[oBase + i * N + j] = isF32 ? Math.fround(acc) : roundFloatElem(acc, outElem);
          } else {
            let acc = 0n;
            for (let k = 0; k < K; k += 1) {
              acc += BigInt(a.items[aBase + i * K + k]) * BigInt(b.items[bBase + k * N + j]);
            }
            outItems[oBase + i * N + j] = checkedIntElem(acc, outElem);
          }
        }
      }
    }
    let outShape;
    if (ra === 1 && rb === 2) outShape = [N];
    else if (ra === 2 && rb === 1) outShape = [M];
    else outShape = [...outBatch, M, N];
    return BigInt(allocTensor(outShape, outElem, outItems));
  }

  function crossEntropyTensors(logits, target) {
    const rank = logits.shape.length;
    const rows = rank <= 1 ? 1 : shapeSize(logits.shape.slice(0, -1));
    const cols = rank === 0 ? 1 : logits.shape[rank - 1];
    let total = 0.0;
    for (let r = 0; r < rows; r += 1) {
      const base = r * cols;
      let maxV = -Infinity;
      for (let c = 0; c < cols; c += 1) {
        const v = Number(logits.items[base + c]);
        if (v > maxV) maxV = v;
      }
      let sumExp = 0.0;
      for (let c = 0; c < cols; c += 1) {
        sumExp += Math.exp(Number(logits.items[base + c]) - maxV);
      }
      const logZ = maxV + Math.log(sumExp);
      if (target.items.length === logits.items.length) {
        for (let c = 0; c < cols; c += 1) {
          const t = Number(target.items[base + c]);
          if (t !== 0) total -= t * (Number(logits.items[base + c]) - logZ);
        }
      } else {
        const cls = Number(target.items[r]);
        if (cls < 0 || cls >= cols) {
          trapRange("cross_entropy target out of bounds", "ERR019", 70);
          return 0n;
        }
        total -= Number(logits.items[base + cls]) - logZ;
      }
    }
    const mean = total / rows;
    return f64ToI64Bits(roundFloatElem(mean, logits.elem));
  }

  function tenNew(shapeListH, elemPtr, initMode, fillF64, fillI64) {
    const shape = readShapeList(shapeListH);
    const elem = readElem(elemPtr);
    const total = shapeSize(shape);
    const items = new Array(total);
    if (initMode === 1) {
      const v = oneVal(elem);
      items.fill(v);
    } else if (initMode === 2) {
      const v = isFloatElem(elem) ? roundFloatElem(fillF64, elem) : coerceForStoreRaw(fillI64, elem);
      items.fill(v);
    } else if (initMode === 3) {
      for (let i = 0; i < total; i += 1) items[i] = isFloatElem(elem) ? roundFloatElem(i, elem) : checkedIntElem(BigInt(i), elem);
    } else if (initMode === 4 && shape.length === 2) {
      const z = zeroVal(elem);
      const o = oneVal(elem);
      items.fill(z);
      const d = Math.min(shape[0], shape[1]);
      for (let i = 0; i < d; i += 1) items[i * shape[1] + i] = o;
    } else if (initMode === 5) {
      items.fill(fillI64);
    } else {
      items.fill(zeroVal(elem));
    }
    return allocTensor(shape, elem, items);
  }

  function tenFromList(listH, shapeListH, elemPtr, endianMode) {
    const elem = readElem(elemPtr);
    let shape = shapeListH ? readShapeList(shapeListH) : null;
    if (!listH) {
      const s = shape || [];
      const total = shapeSize(s);
      const items = new Array(total).fill(zeroVal(elem));
      return allocTensor(s, elem, items);
    }
    const src = handles.get(listH);
    let rawItems;
    if (endianMode === 1 || endianMode === 2) {
      rawItems = unpackBytesToElems(src.items, elem, endianMode);
      if (!shape) shape = [rawItems.length];
    } else if (src.kind === "tensor") {
      rawItems = src.items.slice();
      if (!shape) shape = src.shape.slice();
    } else {
      const flat = flattenNestedList(listH);
      rawItems = flat.items;
      if (!shape) shape = flat.shape;
    }
    const expected = shapeSize(shape);
    if (rawItems.length !== expected) {
      trapRange(`tensor conversion expected ${expected} elements, got ${rawItems.length}`, "ERR019", 70);
      return 0;
    }
    const items = new Array(expected);
    for (let i = 0; i < expected; i += 1) {
      if (isFloatElem(elem)) items[i] = roundFloatElem(rawItems[i], elem);
      else if (isIntElem(elem)) items[i] = coerceToElem(rawItems[i], elem);
      else if (isBoolElem(elem)) items[i] = BigInt(rawItems[i]) !== 0n ? 1n : 0n;
      else items[i] = rawItems[i];
    }
    return allocTensor(shape, elem, items);
  }

  function buildNestedList(ten, dim, off, ek) {
    if (dim === ten.shape.length - 1) {
      const len = ten.shape[dim];
      const items = ten.items.slice(off, off + len);
      return { h: handles.alloc({ kind: "array", elemKind: ek, cap: -1, items }), next: off + len };
    }
    const len = ten.shape[dim];
    const items = [];
    let cur = off;
    for (let i = 0; i < len; i += 1) {
      const sub = buildNestedList(ten, dim + 1, cur, ek);
      items.push(BigInt(sub.h));
      cur = sub.next;
    }
    return { h: handles.alloc({ kind: "array", elemKind: 3, cap: -1, items }), next: cur };
  }

  function tenToList(tenH, mode, endianMode) {
    const ten = handles.get(tenH);
    if (mode === 3) {
      return handles.alloc({
        kind: "array",
        elemKind: 1,
        cap: -1,
        items: ten.shape.map((d) => BigInt(d)),
      });
    }
    if (mode === 2) {
      return handles.alloc({
        kind: "array",
        elemKind: 1,
        cap: -1,
        items: packElemsToBytes(ten.items, ten.elem, endianMode),
      });
    }
    const ek = elemKindCode(ten.elem);
    if (mode === 1 && ten.shape.length >= 2) {
      return buildNestedList(ten, 0, 0, ek).h;
    }
    return handles.alloc({
      kind: "array",
      elemKind: ek,
      cap: -1,
      items: ten.items.slice(),
    });
  }

  function tenGetF64(tenH, idxListH) {
    const ten = handles.get(tenH);
    const flat = resolveFlatIndex(ten, idxListH, "tensor get");
    if (flat < 0) return 0.0;
    return Number(ten.items[flat]);
  }

  function tenGetI64(tenH, idxListH) {
    const ten = handles.get(tenH);
    const flat = resolveFlatIndex(ten, idxListH, "tensor get");
    if (flat < 0) return 0n;
    const v = ten.items[flat];
    return typeof v === "bigint" ? v : BigInt(v);
  }

  function tenSetF64(tenH, idxListH, val) {
    const ten = handles.get(tenH);
    const flat = resolveFlatIndex(ten, idxListH, "tensor set");
    if (flat < 0) return;
    ten.items[flat] = roundFloatElem(val, ten.elem);
  }

  function tenSetI64(tenH, idxListH, val) {
    const ten = handles.get(tenH);
    const flat = resolveFlatIndex(ten, idxListH, "tensor set");
    if (flat < 0) return;
    ten.items[flat] = coerceForStoreRaw(val, ten.elem);
  }

  function resolveRangeSlice(specObj, dim) {
    const start = Number(specObj.start);
    const step = Number(specObj.step || 1n);
    const rawEnd = Number(specObj.end);
    const end = specObj.inclusive ? rawEnd + (step > 0 ? 1 : -1) : rawEnd;
    if (step === 0 || start < 0 || start > dim || end < 0 || end > dim) {
      trapRange("tensor slice out of range", "ERR019", 70);
      return [];
    }
    const idxs = [];
    if (step > 0) {
      for (let i = start; i < end; i += step) idxs.push(i);
    } else {
      for (let i = start; i > end; i += step) idxs.push(i);
    }
    return idxs;
  }

  function computeSliceCoords(ten, specList) {
    const rank = ten.shape.length;
    const outShape = [];
    const axisIdxs = new Array(rank);
    const axisKept = new Array(rank);
    for (let d = 0; d < rank; d += 1) {
      if (d >= specList.length) {
        const all = [];
        for (let i = 0; i < ten.shape[d]; i += 1) all.push(i);
        axisIdxs[d] = all;
        axisKept[d] = true;
        outShape.push(ten.shape[d]);
      } else {
        const raw = specList[d];
        const maybeObj = handles.tryGet(Number(raw));
        if (maybeObj && maybeObj.kind === "range") {
          const idxs = resolveRangeSlice(maybeObj, ten.shape[d]);
          axisIdxs[d] = idxs;
          axisKept[d] = true;
          outShape.push(idxs.length);
        } else {
          const c = Number(raw);
          if (!Number.isInteger(c) || c < 0 || c >= ten.shape[d]) {
            trapRange("tensor slice out of range", "ERR019", 70);
            return null;
          }
          axisIdxs[d] = [c];
          axisKept[d] = false;
        }
      }
    }
    return { outShape, axisIdxs, axisKept };
  }

  function tenSlice(tenH, specListH, mode) {
    const ten = handles.get(tenH);
    const specArr = specListH ? handles.get(specListH).items : [];

    if (mode === 0) {
      const info = computeSliceCoords(ten, specArr);
      if (!info) return 0;
      const inStrides = computeStrides(ten.shape);
      const outItems = [];
      function rec(d, base) {
        if (d === ten.shape.length) {
          outItems.push(ten.items[base]);
          return;
        }
        const idxs = info.axisIdxs[d];
        const st = inStrides[d];
        for (let i = 0; i < idxs.length; i += 1) rec(d + 1, base + idxs[i] * st);
      }
      rec(0, 0);
      return allocTensor(info.outShape, ten.elem, outItems);
    }

    if (mode === 1) {
      // gather(indices, axis)
      const idxSrc = handles.get(Number(specArr[0]));
      const axis = normAxis(specArr.length > 1 ? specArr[1] : 0, ten.shape.length);
      const idxList = idxSrc.items.map((x) => Number(x));
      const idxShape = idxSrc.kind === "tensor" ? idxSrc.shape : [idxList.length];
      const outShape = [...ten.shape.slice(0, axis), ...idxShape, ...ten.shape.slice(axis + 1)];
      const outer = shapeSize(ten.shape.slice(0, axis));
      const dim = ten.shape[axis];
      const inner = shapeSize(ten.shape.slice(axis + 1));
      const outItems = new Array(outer * idxList.length * inner);
      let p = 0;
      for (let o = 0; o < outer; o += 1) {
        for (let k = 0; k < idxList.length; k += 1) {
          const ci = idxList[k];
          if (ci < 0 || ci >= dim) { trapRange("tensor gather index out of bounds", "ERR019", 70); return 0; }
          const base = (o * dim + ci) * inner;
          for (let ii = 0; ii < inner; ii += 1) outItems[p++] = ten.items[base + ii];
        }
      }
      return allocTensor(outShape, ten.elem, outItems);
    }

    if (mode === 2) {
      // concat(other, axis)
      const other = handles.get(Number(specArr[0]));
      const axis = normAxis(specArr.length > 1 ? specArr[1] : 0, ten.shape.length);
      if (ten.shape.length !== other.shape.length || axis < 0 || axis >= ten.shape.length) {
        trap("tensor concat rank mismatch");
        return 0;
      }
      for (let d = 0; d < ten.shape.length; d += 1) {
        if (d !== axis && ten.shape[d] !== other.shape[d]) {
          trap("tensor concat off-axis dimension mismatch");
          return 0;
        }
      }
      const outShape = ten.shape.slice();
      outShape[axis] += other.shape[axis];
      const outer = shapeSize(ten.shape.slice(0, axis));
      const inner = shapeSize(ten.shape.slice(axis + 1));
      const da = ten.shape[axis] * inner;
      const db = other.shape[axis] * inner;
      const outItems = new Array(outer * (da + db));
      let p = 0;
      for (let o = 0; o < outer; o += 1) {
        for (let i = 0; i < da; i += 1) outItems[p++] = ten.items[o * da + i];
        for (let i = 0; i < db; i += 1) outItems[p++] = other.items[o * db + i];
      }
      return allocTensor(outShape, ten.elem, outItems);
    }

    if (mode === 3) {
      // stack(listOfTensors, axis)
      const tensors = handles.get(Number(specArr[0])).items.map((h) => handles.get(Number(h)));
      const axis = normAxis(specArr.length > 1 ? specArr[1] : 0, ten.shape.length + 1);
      if (tensors.length === 0) return allocTensor([0], ten.elem, []);
      const baseShape = tensors[0].shape;
      const outShape = [...baseShape.slice(0, axis), tensors.length, ...baseShape.slice(axis)];
      const outer = shapeSize(baseShape.slice(0, axis));
      const inner = shapeSize(baseShape.slice(axis));
      const outItems = new Array(outer * tensors.length * inner);
      let p = 0;
      for (let o = 0; o < outer; o += 1) {
        for (let t = 0; t < tensors.length; t += 1) {
          const base = o * inner;
          for (let i = 0; i < inner; i += 1) outItems[p++] = tensors[t].items[base + i];
        }
      }
      return allocTensor(outShape, tensors[0].elem, outItems);
    }

    if (mode === 4) {
      // reshape / view
      const newDims = specArr.map((x) => Number(x));
      let negIdx = -1;
      let known = 1;
      for (let i = 0; i < newDims.length; i += 1) {
        if (newDims[i] < 0) {
          if (negIdx >= 0) { trap("reshape allows at most one inferred dimension"); return 0; }
          negIdx = i;
        } else {
          known *= newDims[i];
        }
      }
      if (negIdx >= 0) {
        if (known === 0 || ten.items.length % known !== 0) { trap("reshape element count mismatch"); return 0; }
        newDims[negIdx] = ten.items.length / known;
      } else if (known !== ten.items.length) {
        trap(`reshape element count mismatch: expected ${known}, got ${ten.items.length}`);
        return 0;
      }
      return allocTensor(newDims, ten.elem, ten.items.slice());
    }

    if (mode === 5) {
      // expande / broadcast_to
      const target = specArr.map((x) => Number(x));
      const bShape = broadcastShapes(ten.shape, target);
      if (!bShape || shapeKey(bShape) !== shapeKey(target)) {
        trap("tensor expand incompatible shape");
        return 0;
      }
      const outTotal = shapeSize(target);
      const inStrides = computeStrides(ten.shape);
      const outStrides = computeStrides(target);
      const outItems = new Array(outTotal);
      const shift = target.length - ten.shape.length;
      for (let oi = 0; oi < outTotal; oi += 1) {
        let rem = oi;
        let ii = 0;
        for (let d = 0; d < target.length; d += 1) {
          const c = Math.floor(rem / outStrides[d]);
          rem %= outStrides[d];
          const sd = d - shift;
          if (sd >= 0 && ten.shape[sd] !== 1) ii += c * inStrides[sd];
        }
        outItems[oi] = ten.items[ii];
      }
      return allocTensor(target, ten.elem, outItems);
    }

    if (mode === 6) {
      // permute
      const perm = specArr.map((x) => Number(x));
      if (perm.length !== ten.shape.length) {
        trap("tensor permute axis count mismatch");
        return 0;
      }
      const outShape = perm.map((a) => ten.shape[a]);
      const inStrides = computeStrides(ten.shape);
      const outStrides = computeStrides(outShape);
      const total = ten.items.length;
      const outItems = new Array(total);
      for (let oi = 0; oi < total; oi += 1) {
        let rem = oi;
        let ii = 0;
        for (let d = 0; d < outShape.length; d += 1) {
          const c = Math.floor(rem / outStrides[d]);
          rem %= outStrides[d];
          ii += c * inStrides[perm[d]];
        }
        outItems[oi] = ten.items[ii];
      }
      return allocTensor(outShape, ten.elem, outItems);
    }

    if (mode === 7) {
      // copy_into (mutates tenH in place — also used for mut param rebind!)
      const rhs = handles.get(Number(specArr[0]));
      ten.shape = rhs.shape.slice();
      ten.elem = rhs.elem;
      ten.items = rhs.items.slice();
      return tenH;
    }

    if (mode === 8) {
      // window_copy_into(base, sliceSpecList, rhs)
      const sliceSpec = handles.get(Number(specArr[0])).items;
      const rhs = handles.get(Number(specArr[1]));
      const info = computeSliceCoords(ten, sliceSpec);
      if (!info) return 0;
      const inStrides = computeStrides(ten.shape);
      let p = 0;
      function rec(d, base) {
        if (d === ten.shape.length) {
          if (p >= rhs.items.length) { trapRange("tensor copy_into size mismatch", "ERR019", 70); return; }
          ten.items[base] = coerceToElem(rhs.items[p++], ten.elem);
          return;
        }
        const idxs = info.axisIdxs[d];
        const st = inStrides[d];
        for (let i = 0; i < idxs.length; i += 1) rec(d + 1, base + idxs[i] * st);
      }
      rec(0, 0);
      return tenH;
    }

    trap(`unsupported tensor slice mode: ${mode}`);
    return 0;
  }

  function tenBinop(aRaw, ak, bRaw, bk, opPtr, outElemPtr) {
    const op = texts.read(opPtr);
    const outElemHint = outElemPtr ? texts.read(outElemPtr) : "";
    const a = asTensorFromPacked(aRaw, ak, outElemHint || "f32");
    const b = asTensorFromPacked(bRaw, bk, outElemHint || a.elem || "f32");
    const outElem = outElemHint || (isCmpOp(op) ? "bool" : a.elem || b.elem || "f32");

    if (op === "matmul" || op === "dot") {
      return matmulTensors(a, b, outElem);
    }
    if (op === "cross_entropy") {
      return crossEntropyTensors(a, b);
    }

    const outShape = broadcastShapes(a.shape, b.shape);
    if (!outShape) {
      trap(`tensor shape mismatch in ${op}: [${a.shape.join(",")}] vs [${b.shape.join(",")}]`);
      return 0n;
    }
    const total = shapeSize(outShape);
    const aStrides = computeStrides(a.shape);
    const bStrides = computeStrides(b.shape);
    const oStrides = computeStrides(outShape);
    const aShift = outShape.length - a.shape.length;
    const bShift = outShape.length - b.shape.length;
    const outItems = new Array(total);
    for (let oi = 0; oi < total; oi += 1) {
      let rem = oi;
      let ai = 0;
      let bi = 0;
      for (let d = 0; d < outShape.length; d += 1) {
        const c = Math.floor(rem / oStrides[d]);
        rem %= oStrides[d];
        const ad = d - aShift;
        if (ad >= 0 && a.shape[ad] !== 1) ai += c * aStrides[ad];
        const bd = d - bShift;
        if (bd >= 0 && b.shape[bd] !== 1) bi += c * bStrides[bd];
      }
      outItems[oi] = evalElemBinop(op, a.items[ai], b.items[bi], outElem);
    }
    return BigInt(allocTensor(outShape, outElem, outItems));
  }

  function applySoftmax(ten, causal) {
    const rank = ten.shape.length;
    const cols = rank === 0 ? 1 : ten.shape[rank - 1];
    const rows = rank <= 1 ? 1 : shapeSize(ten.shape.slice(0, -1));
    const seqRows = rank >= 2 ? ten.shape[rank - 2] : 1;
    const outItems = new Array(ten.items.length);
    for (let r = 0; r < rows; r += 1) {
      const base = r * cols;
      const limit = causal ? Math.min(cols, (r % seqRows) + 1) : cols;
      let maxV = -Infinity;
      for (let c = 0; c < limit; c += 1) {
        const v = Number(ten.items[base + c]);
        if (v > maxV) maxV = v;
      }
      let sum = 0.0;
      for (let c = 0; c < limit; c += 1) {
        const e = Math.exp(Number(ten.items[base + c]) - maxV);
        outItems[base + c] = e;
        sum += e;
      }
      for (let c = 0; c < limit; c += 1) {
        outItems[base + c] = roundFloatElem(outItems[base + c] / sum, ten.elem);
      }
      for (let c = limit; c < cols; c += 1) {
        outItems[base + c] = 0.0;
      }
    }
    return allocTensor(ten.shape, ten.elem, outItems);
  }

  function tenUnary(aH, opPtr, arg1, arg2, argMode) {
    const ten = handles.get(aH);
    const op = texts.read(opPtr);

    switch (op) {
      case "length": case "longitudo": case "numel":
        return BigInt(ten.items.length);
      case "rank":
        return BigInt(ten.shape.length);
      case "count_nonzero": {
        let cnt = 0n;
        for (let i = 0; i < ten.items.length; i += 1) {
          const v = ten.items[i];
          if (typeof v === "bigint" ? v !== 0n : Number(v) !== 0) cnt += 1n;
        }
        return cnt;
      }
      case "copy": case "clone": case "materialize":
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.slice()));
      case "flatten":
        return BigInt(allocTensor([ten.items.length], ten.elem, ten.items.slice()));
      case "cast": {
        const target = texts.read(Number(arg1));
        const items = ten.items.map((v) => coerceToElem(v, target));
        return BigInt(allocTensor(ten.shape, target, items));
      }
      case "softmax":
        return BigInt(applySoftmax(ten, false));
      case "softmax-causal":
        return BigInt(applySoftmax(ten, true));
      case "transpose": case "transpone": {
        const rank = ten.shape.length;
        if (rank <= 1) return BigInt(allocTensor(ten.shape, ten.elem, ten.items.slice()));
        let axA = rank - 2;
        let axB = rank - 1;
        if (argMode === 1) {
          axA = normAxis(arg1, rank);
          axB = normAxis(arg2, rank);
        }
        const perm = [];
        for (let i = 0; i < rank; i += 1) perm.push(i);
        const tmp = perm[axA];
        perm[axA] = perm[axB];
        perm[axB] = tmp;
        const outShape = perm.map((p) => ten.shape[p]);
        const inStrides = computeStrides(ten.shape);
        const outStrides = computeStrides(outShape);
        const outItems = new Array(ten.items.length);
        for (let oi = 0; oi < ten.items.length; oi += 1) {
          let rem = oi;
          let ii = 0;
          for (let d = 0; d < rank; d += 1) {
            const c = Math.floor(rem / outStrides[d]);
            rem %= outStrides[d];
            ii += c * inStrides[perm[d]];
          }
          outItems[oi] = ten.items[ii];
        }
        return BigInt(allocTensor(outShape, ten.elem, outItems));
      }
      case "squeeze": {
        let outShape;
        if (argMode === 1) {
          const ax = normAxis(arg1, ten.shape.length);
          outShape = ten.shape.filter((d, i) => !(i === ax && d === 1));
        } else {
          outShape = ten.shape.filter((d) => d !== 1);
        }
        return BigInt(allocTensor(outShape, ten.elem, ten.items.slice()));
      }
      case "unsqueeze": {
        const ax = normAxis(arg1, ten.shape.length + 1);
        const outShape = ten.shape.slice();
        outShape.splice(ax, 0, 1);
        return BigInt(allocTensor(outShape, ten.elem, ten.items.slice()));
      }
      case "fill": case "imple": case "reple": {
        const v = isFloatElem(ten.elem) ? roundFloatElem(i64BitsToF64(arg1), ten.elem) : coerceForStoreRaw(arg1, ten.elem);
        if (op === "reple") {
          const items = new Array(ten.items.length).fill(v);
          return BigInt(allocTensor(ten.shape, ten.elem, items));
        }
        ten.items.fill(v);
        return BigInt(aH);
      }
      case "clamp": {
        if (isFloatElem(ten.elem)) {
          const lo = i64BitsToF64(arg1);
          const hi = i64BitsToF64(arg2);
          return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => roundFloatElem(Math.min(Math.max(Number(x), lo), hi), ten.elem))));
        }
        const lo = BigInt(arg1);
        const hi = BigInt(arg2);
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => (x < lo ? lo : x > hi ? hi : x))));
      }
      case "norm": {
        let sum = 0.0;
        for (let i = 0; i < ten.items.length; i += 1) {
          const v = Number(ten.items[i]);
          sum += v * v;
        }
        return f64ToI64Bits(roundFloatElem(Math.sqrt(sum), isFloatElem(ten.elem) ? ten.elem : "f64"));
      }
      case "normalize": {
        let sum = 0.0;
        for (let i = 0; i < ten.items.length; i += 1) {
          const v = Number(ten.items[i]);
          sum += v * v;
        }
        const n = Math.sqrt(sum);
        const outElem = isFloatElem(ten.elem) ? ten.elem : "f64";
        return BigInt(allocTensor(ten.shape, outElem, ten.items.map((v) => roundFloatElem(n === 0 ? 0 : Number(v) / n, outElem))));
      }
      case "sectio": {
        const specH = handles.alloc({ kind: "array", elemKind: 3, cap: -1, items: [arg1] });
        return BigInt(tenSlice(aH, specH, 0));
      }
      case "neg": case "nega": {
        if (isFloatElem(ten.elem)) {
          return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => roundFloatElem(-Number(x), ten.elem))));
        }
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => checkedIntElem(-BigInt(x), ten.elem))));
      }
      case "not":
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => (x && x !== 0n ? 0n : 1n))));
      case "abs": case "absolutum": {
        if (isFloatElem(ten.elem)) {
          return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => roundFloatElem(Math.abs(Number(x)), ten.elem))));
        }
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => checkedIntElem(BigInt(x) < 0n ? -BigInt(x) : BigInt(x), ten.elem))));
      }
      case "sign": case "signum": {
        if (isFloatElem(ten.elem)) {
          return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => roundFloatElem(Math.sign(Number(x)), ten.elem))));
        }
        return BigInt(allocTensor(ten.shape, ten.elem, ten.items.map((x) => (BigInt(x) < 0n ? -1n : BigInt(x) > 0n ? 1n : 0n))));
      }
      default: break;
    }

    const outElem = isFloatElem(ten.elem) ? ten.elem : "f64";
    const fn = (() => {
      switch (op) {
        case "sqrt": case "radix": return Math.sqrt;
        case "rsqrt": return (x) => 1.0 / Math.sqrt(x);
        case "cbrt": return Math.cbrt;
        case "exp": case "exponentia": return Math.exp;
        case "exp2": return (x) => Math.pow(2.0, x);
        case "expm1": return Math.expm1;
        case "ln": case "log": return Math.log;
        case "log2": return Math.log2;
        case "log10": return Math.log10;
        case "log1p": return Math.log1p;
        case "sin": return Math.sin;
        case "cos": return Math.cos;
        case "tan": return Math.tan;
        case "asin": return Math.asin;
        case "acos": return Math.acos;
        case "atan": return Math.atan;
        case "sinh": return Math.sinh;
        case "cosh": return Math.cosh;
        case "tanh": return Math.tanh;
        case "asinh": return Math.asinh;
        case "acosh": return Math.acosh;
        case "atanh": return Math.atanh;
        case "floor": return Math.floor;
        case "ceil": case "ceiling": return Math.ceil;
        case "round": return Math.round;
        case "trunc": case "truncate": return Math.trunc;
        case "relu": return (x) => (x > 0 ? x : 0);
        case "gelu": return geluExact;
        case "silu": return siluVal;
        case "sigmoid": return sigmoidVal;
        default: return null;
      }
    })();

    if (!fn) {
      trap(`unsupported tensor unary op: ${op}`);
      return 0n;
    }
    const items = ten.items.map((x) => roundFloatElem(fn(Number(x)), outElem));
    return BigInt(allocTensor(ten.shape, outElem, items));
  }

  function reduceSlice(vals, op, elem) {
    if (op === "count_nonzero") {
      let c = 0n;
      for (let i = 0; i < vals.length; i += 1) {
        if (typeof vals[i] === "bigint" ? vals[i] !== 0n : Number(vals[i]) !== 0) c += 1n;
      }
      return { val: c, outElem: "i64" };
    }
    if (op === "any") {
      for (let i = 0; i < vals.length; i += 1) if (vals[i] && vals[i] !== 0n) return { val: 1n, outElem: "bool" };
      return { val: 0n, outElem: "bool" };
    }
    if (op === "all") {
      for (let i = 0; i < vals.length; i += 1) if (!vals[i] || vals[i] === 0n) return { val: 0n, outElem: "bool" };
      return { val: 1n, outElem: "bool" };
    }
    if (vals.length === 0) {
      if (op === "sum" || op === "summa") return { val: zeroVal(elem), outElem: elem };
      if (op === "prod" || op === "product") return { val: oneVal(elem), outElem: elem };
      if (op === "mean" || op === "media") return { val: NaN, outElem: isFloatElem(elem) ? elem : "f64" };
      return { val: zeroVal(elem), outElem: elem };
    }
    if (op === "argmax" || op === "argmin") {
      let bestI = 0;
      let bestV = vals[0];
      for (let i = 1; i < vals.length; i += 1) {
        const better = op === "argmax" ? vals[i] > bestV : vals[i] < bestV;
        if (better) { bestV = vals[i]; bestI = i; }
      }
      return { val: BigInt(bestI), outElem: "i64" };
    }
    if (op === "mean" || op === "media") {
      const outElem = isFloatElem(elem) ? elem : "f64";
      let sum = 0.0;
      for (let i = 0; i < vals.length; i += 1) sum += Number(vals[i]);
      return { val: roundFloatElem(sum / vals.length, outElem), outElem };
    }
    if (op === "logsumexp") {
      const outElem = isFloatElem(elem) ? elem : "f64";
      let maxV = -Infinity;
      for (let i = 0; i < vals.length; i += 1) {
        const v = Number(vals[i]);
        if (v > maxV) maxV = v;
      }
      let s = 0.0;
      for (let i = 0; i < vals.length; i += 1) s += Math.exp(Number(vals[i]) - maxV);
      return { val: roundFloatElem(maxV + Math.log(s), outElem), outElem };
    }
    if (op === "norm") {
      const outElem = isFloatElem(elem) ? elem : "f64";
      let s = 0.0;
      for (let i = 0; i < vals.length; i += 1) {
        const v = Number(vals[i]);
        s += v * v;
      }
      return { val: roundFloatElem(Math.sqrt(s), outElem), outElem };
    }
    if (isFloatElem(elem)) {
      if (op === "sum" || op === "summa") {
        let s = 0.0;
        for (let i = 0; i < vals.length; i += 1) s += Number(vals[i]);
        return { val: roundFloatElem(s, elem), outElem: elem };
      }
      if (op === "prod" || op === "product") {
        let p = 1.0;
        for (let i = 0; i < vals.length; i += 1) p *= Number(vals[i]);
        return { val: roundFloatElem(p, elem), outElem: elem };
      }
      if (op === "min" || op === "minimus" || op === "minimum") {
        let m = Number(vals[0]);
        for (let i = 1; i < vals.length; i += 1) m = Math.min(m, Number(vals[i]));
        return { val: roundFloatElem(m, elem), outElem: elem };
      }
      if (op === "max" || op === "maximus" || op === "maximum") {
        let m = Number(vals[0]);
        for (let i = 1; i < vals.length; i += 1) m = Math.max(m, Number(vals[i]));
        return { val: roundFloatElem(m, elem), outElem: elem };
      }
    } else {
      if (op === "sum" || op === "summa") {
        let s = 0n;
        for (let i = 0; i < vals.length; i += 1) s += BigInt(vals[i]);
        return { val: s, outElem: elem };
      }
      if (op === "prod" || op === "product") {
        let p = 1n;
        for (let i = 0; i < vals.length; i += 1) p *= BigInt(vals[i]);
        return { val: p, outElem: elem };
      }
      if (op === "min" || op === "minimus" || op === "minimum") {
        let m = BigInt(vals[0]);
        for (let i = 1; i < vals.length; i += 1) if (BigInt(vals[i]) < m) m = BigInt(vals[i]);
        return { val: m, outElem: elem };
      }
      if (op === "max" || op === "maximus" || op === "maximum") {
        let m = BigInt(vals[0]);
        for (let i = 1; i < vals.length; i += 1) if (BigInt(vals[i]) > m) m = BigInt(vals[i]);
        return { val: m, outElem: elem };
      }
    }
    trap(`unsupported tensor reduce op: ${op}`);
    return { val: 0n, outElem: elem };
  }

  function tenReduce(aH, opPtr, axisArg, keepDims) {
    const ten = handles.get(aH);
    const op = texts.read(opPtr);
    if (axisArg < -1000) {
      const r = reduceSlice(ten.items, op, ten.elem);
      return packScalarResult(r.val, r.outElem);
    }
    const ax = normAxis(axisArg, ten.shape.length);
    if (ax < 0 || ax >= ten.shape.length) {
      trapRange(`tensor axis ${axisArg} out of bounds for rank ${ten.shape.length}`, "ERR019", 70);
      return 0n;
    }
    const outer = shapeSize(ten.shape.slice(0, ax));
    const dim = ten.shape[ax];
    const inner = shapeSize(ten.shape.slice(ax + 1));
    const outShape = ten.shape.slice();
    if (keepDims) outShape[ax] = 1;
    else outShape.splice(ax, 1);

    const outItems = new Array(outer * inner);
    let outElem = ten.elem;
    for (let o = 0; o < outer; o += 1) {
      for (let ii = 0; ii < inner; ii += 1) {
        const slice = new Array(dim);
        for (let k = 0; k < dim; k += 1) {
          slice[k] = ten.items[(o * dim + k) * inner + ii];
        }
        const r = reduceSlice(slice, op, ten.elem);
        outElem = r.outElem;
        outItems[o * inner + ii] = isIntElem(outElem) ? checkedIntElem(r.val, outElem) : r.val;
      }
    }
    return BigInt(allocTensor(outShape, outElem, outItems));
  }

  function tenNorm(aH, weightH, biasH, eps, axisArg, opPtr) {
    const op = texts.read(opPtr);
    const x = handles.get(aH);

    if (op === "rms_norm" || op === "layer_norm") {
      const ax = normAxis(axisArg, x.shape.length);
      const outer = shapeSize(x.shape.slice(0, ax));
      const dim = x.shape[ax];
      const inner = shapeSize(x.shape.slice(ax + 1));
      const w = weightH ? handles.get(weightH) : null;
      const b = biasH ? handles.get(biasH) : null;
      const outItems = new Array(x.items.length);
      for (let o = 0; o < outer; o += 1) {
        for (let ii = 0; ii < inner; ii += 1) {
          let mean = 0.0;
          if (op === "layer_norm") {
            for (let k = 0; k < dim; k += 1) mean += Number(x.items[(o * dim + k) * inner + ii]);
            mean /= dim;
          }
          let sq = 0.0;
          for (let k = 0; k < dim; k += 1) {
            const v = Number(x.items[(o * dim + k) * inner + ii]) - mean;
            sq += v * v;
          }
          const inv = 1.0 / Math.sqrt(sq / dim + eps);
          for (let k = 0; k < dim; k += 1) {
            const idx = (o * dim + k) * inner + ii;
            const normV = (Number(x.items[idx]) - mean) * inv;
            const wv = w ? Number(w.items[k % w.items.length]) : 1.0;
            const bv = b ? Number(b.items[k % b.items.length]) : 0.0;
            outItems[idx] = roundFloatElem(normV * wv + bv, x.elem);
          }
        }
      }
      return allocTensor(x.shape, x.elem, outItems);
    }

    if (op === "rope") {
      // rope(x, table, pos, dim)
      const table = handles.get(weightH);
      const pos = biasH;
      const dim = axisArg > 0 ? axisArg : x.shape[x.shape.length - 1];
      const half = Math.floor(dim / 2);
      const rowStride = half * 3;
      const outItems = x.items.slice();
      const rows = Math.floor(x.items.length / dim);
      for (let r = 0; r < rows; r += 1) {
        const base = r * dim;
        const tBase = pos * rowStride;
        for (let p = 0; p < half; p += 1) {
          const cos = Number(table.items[tBase + p * 3 + 1]);
          const sin = Number(table.items[tBase + p * 3 + 2]);
          const x0 = Number(x.items[base + p * 2]);
          const x1 = Number(x.items[base + p * 2 + 1]);
          outItems[base + p * 2] = roundFloatElem(x0 * cos - x1 * sin, x.elem);
          outItems[base + p * 2 + 1] = roundFloatElem(x0 * sin + x1 * cos, x.elem);
        }
      }
      return allocTensor(x.shape, x.elem, outItems);
    }

    if (op === "where" || op === "select") {
      const a = handles.get(weightH);
      const b = handles.get(biasH);
      const outItems = x.items.map((m, i) => (m && m !== 0n ? a.items[i % a.items.length] : b.items[i % b.items.length]));
      return allocTensor(x.shape, a.elem, outItems);
    }

    if (op === "fma") {
      const b = handles.get(weightH);
      const c = handles.get(biasH);
      const outItems = x.items.map((v, i) => roundFloatElem(fmaF64(Number(v), Number(b.items[i % b.items.length]), Number(c.items[i % c.items.length])), x.elem));
      return allocTensor(x.shape, x.elem, outItems);
    }

    trap(`unsupported tensor norm op: ${op}`);
    return 0;
  }

  function tenText(tenH) {
    const ten = handles.get(tenH);
    if (ten.shape.length === 0) return texts.intern(formatElem(ten.items[0], ten.elem));
    return texts.intern(formatNested(ten, 0, 0).str);
  }

  function tenEq(a, b) {
    if (a.shape.length !== b.shape.length) return 0;
    for (let i = 0; i < a.shape.length; i += 1) {
      if (a.shape[i] !== b.shape[i]) return 0;
    }
    if (a.items.length !== b.items.length) return 0;
    for (let i = 0; i < a.items.length; i += 1) {
      if (a.items[i] !== b.items[i]) return 0;
    }
    return 1;
  }

  return {
    tenNew,
    tenFromList,
    tenToList,
    tenGetF64,
    tenGetI64,
    tenSetF64,
    tenSetI64,
    tenSlice,
    tenBinop,
    tenUnary,
    tenReduce,
    tenNorm,
    tenText,
    tenEq,
  };
}
