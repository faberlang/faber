// Run: node --test runtime/typescript/tensor.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { tensor } from "./index.ts";

test("gelu rejects integer elements as a classified logic trap", () => {
  assert.throws(() => new tensor.Tensor([1n], [1]).gelu(), {
    message: "tensor gelu element type mismatch",
    __faberTrap: true, __faberClass: 70, __faberAbortLine: false,
  });
});

test("tensor constructors copy inputs and preserve reshape and fill semantics", () => {
  const data = [1, 2, 3, 4];
  const shape = [2, 2];
  const value = new tensor.Tensor(data, shape);
  data[0] = 99;
  shape[0] = 99;
  assert.deepEqual(value.flatten(), [1, 2, 3, 4]);
  assert.deepEqual(value.dims(), [2, 2]);
  assert.deepEqual(value.reshape([4]).data, [1, 2, 3, 4]);
  assert.deepEqual(value.strue([4, 3, 2, 1], [2, 2]).data, [4, 3, 2, 1]);
  const copy = value.materialize();
  copy.reple(8);
  assert.deepEqual(copy.data, [8, 8, 8, 8]);
  assert.deepEqual(value.data, [1, 2, 3, 4]);
});

test("tensor arithmetic, broadcasting, matmul, transpose and softmax", () => {
  const left = new tensor.Tensor([1, 2, 3, 4], [2, 2]);
  const row = new tensor.Tensor([10, 20], [2]);
  assert.deepEqual(left.addita(row).data, [11, 22, 13, 24]);
  assert.deepEqual(left.subtracta(row).data, [-9, -18, -7, -16]);
  assert.deepEqual(left.multiplicata(row).data, [10, 40, 30, 80]);
  assert.deepEqual(left.matmul(left).data, [7, 10, 15, 22]);
  assert.deepEqual(left.transpose().data, [1, 3, 2, 4]);
  assert.equal(left.summa(), 10);
  assert.equal(left.mean(), 2.5);
  assert.ok(Number.isNaN(new tensor.Tensor([], [0]).mean()));
  const probabilities = left.softmax().data;
  assert.ok(Math.abs(probabilities[0] + probabilities[1] - 1) < 1e-12);
  assert.ok(Math.abs(probabilities[2] + probabilities[3] - 1) < 1e-12);
});

test("relu clamps at zero and maps a NaN cell to zero", () => {
  const value = new tensor.Tensor([-2, 3, -0, -0.5], [2, 2]);
  assert.deepEqual(value.relu().data, [0, 3, 0, 0]);
  assert.deepEqual(new tensor.Tensor([NaN, 1], [2]).relu().data, [0, 1]);
});

test("tensor conversion recovery, indexing, and original shape traps", () => {
  const value = tensor.Tensor.fromArray([[1, 2], [3, 4]], [2, 2], Number);
  assert.equal(value.accipe([1, 0]), 3);
  assert.equal(value.accipe([2, 0]), null);
  value.ponde([1, 0], 9);
  assert.deepEqual(value.sectio(1, 2).data, [9, 4]);
  const fallback = tensor.Tensor.empty<number>([2, 2]);
  assert.equal(tensor.Tensor.fromArray([], [2, 2], Number, fallback), fallback);
  assert.throws(() => value.reshape([3]), { message: "tensor reshape element count mismatch" });
  assert.throws(() => value.strue([1], [2]), { message: "tensor construction element count does not match shape", __faberTrap: true, __faberClass: 70 });
  assert.throws(() => tensor.Tensor.fromArray([1], [2]), { message: "tensor construction element count does not match shape", __faberTrap: true, __faberClass: 70 });
  assert.throws(() => value.addita(new tensor.Tensor([1, 2, 3], [3])), { message: "tensor broadcast shape mismatch" });
});

test("bounded list snapshots pad the dead slots with the fill", () => {
  const zeroFill = tensor.Tensor.fromBounded([1, 2], [4], Number, 0);
  assert.deepEqual(zeroFill.data, [1, 2, 0, 0]);
  const oneFill = tensor.Tensor.fromBounded([1.5], [4], Number, 1);
  assert.deepEqual(oneFill.data, [1.5, 1, 1, 1]);
  assert.deepEqual(tensor.Tensor.fromBounded([1, 2, 3, 4], [2, 2], Number, 0).data, [1, 2, 3, 4]);
  assert.throws(() => tensor.Tensor.fromBounded([1, 2, 3], [2], Number, 0), {
    message: "bounded list to tensor conversion failed",
  });
  const fallback = tensor.Tensor.empty<number>([2]);
  assert.equal(tensor.Tensor.fromBounded([1, 2, 3], [2], Number, 0, fallback), fallback);
});

test("tensor checked method forms return the element or the runner's text error", () => {
  const grid = new tensor.Tensor([1, 2, 3, 4], [2, 2]);
  assert.deepEqual(grid.accipeChecked([1, 0]), { ok: true, value: 3 });
  assert.deepEqual(grid.accipeChecked([2, 0]), { ok: false, error: "tensor get invalid index" });
  assert.deepEqual(grid.pondeChecked([0, 1], 9), { ok: true, value: undefined });
  assert.deepEqual(grid.accipeChecked([0, 1]), { ok: true, value: 9 });
  assert.deepEqual(grid.pondeChecked([0, 5], 1), { ok: false, error: "tensor set invalid index" });
  assert.deepEqual(grid.flatten(), [1, 9, 3, 4]);
});

test("tensor expande inserts, stretches and rejects like the Rust carrier", () => {
  const row = new tensor.Tensor([7, 9], [2]);
  const inserted = row.expande([2, 2]);
  assert.deepEqual(inserted.dims(), [2, 2]);
  assert.deepEqual(inserted.flatten(), [7, 9, 7, 9]);
  // A copy: later writes to the receiver are not visible through it.
  row.ponde([0], 70);
  assert.deepEqual(inserted.flatten(), [7, 9, 7, 9]);

  const column = new tensor.Tensor([10, 20, 30], [3, 1]);
  assert.deepEqual(column.expande([3, 4]).flatten(), [10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30]);

  const three = new tensor.Tensor([2, 4, 6], [3]);
  assert.deepEqual(three.expande([2, 3]).flatten(), [2, 4, 6, 2, 4, 6]);
  assert.deepEqual(three.expande([3]).flatten(), [2, 4, 6]);

  assert.throws(() => three.expande([2, 2]), { message: "tensor broadcast shape mismatch" });
  assert.throws(() => three.expande([-1, 3]), { message: "tensor shape dimension must be non-negative" });
  assert.throws(() => three.expande([3, 1e300]), { message: "tensor element count overflow" });
});

test("writeValues copies lanes into existing storage and rejects a shape mismatch", () => {
  const target = new tensor.Tensor([10, 20, 30, 40], [2, 2]);
  const alias = target;
  target.writeValues(new tensor.Tensor([1, 2, 3, 4], [2, 2]));
  assert.deepEqual(alias.flatten(), [1, 2, 3, 4]);
  target.writeValues(target);
  assert.deepEqual(target.flatten(), [1, 2, 3, 4]);
  assert.throws(() => target.writeValues(new tensor.Tensor([1, 2, 3, 4], [4])), { message: "tensor copy into shape mismatch" });
  assert.deepEqual(target.flatten(), [1, 2, 3, 4]);
});

test("fromBytes reads the bytes as typed values in the named byte order", () => {
  const little = tensor.Tensor.fromBytes([0, 0, 0x80, 0x3f, 0, 0, 0, 0x40], [2], "getFloat32", true);
  assert.deepEqual(little.flatten(), [1, 2]);
  const big = tensor.Tensor.fromBytes([0x3f, 0x80, 0, 0, 0x40, 0, 0, 0], [2], "getFloat32", false);
  assert.deepEqual(big.flatten(), [1, 2]);
  const grid = tensor.Tensor.fromBytes([1, 0, 2, 0, 3, 0, 255, 255], [2, 2], "getInt16", true);
  assert.deepEqual(grid.flatten(), [1, 2, 3, -1]);
  assert.deepEqual(grid.dims(), [2, 2]);
  const unsigned = tensor.Tensor.fromBytes([1, 2, 255], [3], "getUint8", false);
  assert.deepEqual(unsigned.flatten(), [1, 2, 255]);
  const signed = tensor.Tensor.fromBytes([1, 255, 128], [3], "getInt8", false);
  assert.deepEqual(signed.flatten(), [1, -1, -128]);
  assert.throws(() => tensor.Tensor.fromBytes([1, 2], [3], "getUint8", false), /list<b8> to tensor/);
  assert.throws(() => tensor.Tensor.fromBytes([0, 0, 0x80], [2], "getFloat32", true), /list<b8> to tensor/);
  const fallback = new tensor.Tensor([9, 9], [2]);
  let fallbackCalls = 0;
  const recovered = tensor.Tensor.fromBytes([0, 0, 0x80], [2], "getFloat32", true, () => {
    fallbackCalls++;
    return fallback;
  });
  assert.equal(recovered, fallback);
  assert.equal(fallbackCalls, 1);

  let okCalls = 0;
  const ok = tensor.Tensor.fromBytes([0xff], [1], "getInt8", false, () => {
    okCalls++;
    return new tensor.Tensor([42], [1]);
  });
  assert.deepEqual(ok.flatten(), [-1]);
  assert.equal(okCalls, 0);
});

test("toBytes encodes tensor elements row-major in the named byte order", () => {
  const floats = new tensor.Tensor([1.0, -2.0], [2]);
  assert.deepEqual(floats.toBytes("setFloat32", true), [0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0]);
  const words = new tensor.Tensor([1, 2, 3, 258], [2, 2]);
  assert.deepEqual(words.toBytes("setUint16", false), [0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x01, 0x02]);
  assert.deepEqual(words.toBytes("setUint16", true), [0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x02, 0x01]);
  const unsigned = new tensor.Tensor([0, 127, 255], [3]);
  assert.deepEqual(unsigned.toBytes("setUint8", false), [0, 127, 255]);
  const signed = new tensor.Tensor([1, -1, -128], [3]);
  assert.deepEqual(signed.toBytes("setInt8", false), [1, 255, 128]);
  const wide = new tensor.Tensor<number | bigint>([1, -1n], [2]);
  assert.deepEqual(wide.toBytes("setBigInt64", true), [1, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255]);
  const shifted = new tensor.Tensor([1, 2, 3], [3]).disloco([1]).limes({ kind: "wrap" });
  assert.deepEqual(shifted.toBytes("setUint8", false), [2, 3, 1]);
});

test("matmul promotes a rank-1 right side and batches a receiver of rank 3", () => {
  const left = new tensor.Tensor([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]);
  const identity = new tensor.Tensor([0, 1, 1, 0], [2, 2]);
  const batched = left.matmul(identity);
  assert.deepEqual(batched.data, [2, 1, 4, 3, 6, 5, 8, 7]);
  assert.deepEqual(batched.shape, [2, 2, 2]);
  const column = new tensor.Tensor([1, 1], [2]);
  const gemv = new tensor.Tensor([1, 2, 3, 4], [2, 2]).matmul(column);
  assert.deepEqual(gemv.data, [3, 7]);
  assert.deepEqual(gemv.shape, [2]);
  assert.throws(() => left.matmul(left), /rank-2/);
});

test("shifted edge views resolve through builtin and custom policies", () => {
  const source = new tensor.Tensor([1, 2, 3], [3]);
  assert.throws(() => source.limes({ kind: "wrap" }), {
    message: "tensor edge resolution requires an unresolved edge descriptor",
  });
  assert.deepEqual(source.disloco([1]).limes({ kind: "clamp" }).materialize().data, [2, 3, 3]);
  assert.deepEqual(source.disloco([1]).limes({ kind: "wrap" }).materialize().data, [2, 3, 1]);
  assert.deepEqual(source.disloco([1]).limes({ kind: "reflect" }).materialize().data, [2, 3, 2]);
  const ghost = {
    remap: (_coordinate: number[]) => [0],
    transform: (_coordinate: number[], value: number) => -value,
  };
  assert.deepEqual(source.disloco([1]).limes(ghost).materialize().data, [2, 3, -1]);
  assert.deepEqual(source.disloco([1]).limes({ kind: "clamp" }).flatten(), [2, 3, 3]);
  assert.deepEqual(source.disloco([1]).limes(ghost).flatten(), [2, 3, -1]);
  assert.deepEqual(source.disloco([-1]).limes({ kind: "wrap" }).flatten(), [3, 1, 2]);
  assert.throws(() => source.disloco([1]).flatten(), {
    message: "tensor flatten cannot escape unresolved shifted edges",
  });
  assert.throws(() => source.disloco([1]).materialize(), {
    message: "tensor materialize cannot escape unresolved shifted edges",
  });
});

test("integer tensor cells stay exact while custom edge coordinates normalize", () => {
  const source = new tensor.Tensor<number | bigint>([9007199254740993n, 7], [2n]);
  const ghost = {
    remap: (_coordinate: number[]) => [0n],
    transform: (_coordinate: number[], value: number | bigint) => value,
  };
  assert.deepEqual(source.shape, [2]);
  assert.deepEqual(source.disloco([1]).limes(ghost).materialize().data, [7, 9007199254740993n]);
});

test("fromArray classifies the conversion route and the shape trap", () => {
  try {
    tensor.Tensor.fromArray([1, 2, 3], [2, 2]);
    assert.fail("no trap");
  } catch (error) {
    assert.equal((error as any).__faberClass, 70);
  }
  try {
    tensor.Tensor.fromArray([1, 2, 3], [2, 2], (value) => value, undefined, () => "count mismatch");
    assert.fail("no trap");
  } catch (error) {
    assert.equal((error as any).__faberClass, 65);
  }
});

test("register conversion failures retain source text and recovery", () => {
  for (const source of ["matrix", "vector"]) {
    const failure = () => `${source} to tensor conversion failed`;
    assert.throws(() => tensor.Tensor.fromArray([1], [2], Number, undefined, failure), {
      message: `${source} to tensor conversion failed`, __faberTrap: true, __faberClass: 65,
    });
    const fallback = tensor.Tensor.empty<number>([2]);
    assert.equal(tensor.Tensor.fromArray([1], [2], Number, fallback, failure), fallback);
    assert.deepEqual(tensor.Tensor.fromArray([1, 2], [2], Number, undefined, failure).data, [1, 2]);
  }
});

test("tensor slice keeps ranged axes in order and honors a step descriptor", () => {
  const grid = new tensor.Tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4]);
  // `grid[1, 0 ‥ 4]`: one fixed axis, one ranged axis reading row 1.
  const row = grid.slice([1, { lo: 0, hi: 4, inclusive: false }]);
  assert.deepEqual(row.shape, [4]);
  assert.deepEqual(row.data, [4, 5, 6, 7]);
  // `grid[0 ‥ 3, 1 ‥ 4 step 2]`: both axes ranged, second stepped.
  const corners = grid.slice([
    { lo: 0, hi: 3, inclusive: false },
    { lo: 1, hi: 4, inclusive: false, step: 2 },
  ]);
  assert.deepEqual(corners.shape, [3, 2]);
  assert.deepEqual(corners.data, [1, 3, 5, 7, 9, 11]);
  // An inclusive descriptor keeps its end; an out-of-range coordinate traps.
  const last = grid.slice([{ lo: 2, hi: 2, inclusive: true }, { lo: 0, hi: 4, inclusive: false }]);
  assert.deepEqual(last.shape, [1, 4]);
  assert.deepEqual(last.data, [8, 9, 10, 11]);
  assert.throws(() => grid.slice([3, { lo: 0, hi: 4, inclusive: false }]));
});

test("tensor slice traps on a non-positive step and invalid empty bounds", () => {
  const grid = new tensor.Tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4]);
  // A non-positive step must trap before the range loop can spin.
  assert.throws(() => grid.slice([0, { lo: 0, hi: 4, inclusive: false, step: 0 }]), {
    message: "range step must be positive",
  });
  assert.throws(() => grid.slice([0, { lo: 0, hi: 4, inclusive: false, step: -2 }]), {
    message: "range step must be positive",
  });
  // An empty range still validates its bounds: negative, inverted, or past the axis.
  assert.throws(() => grid.slice([0, { lo: -1, hi: -1, inclusive: false }]), {
    message: "tensor get invalid index",
  });
  assert.throws(() => grid.slice([0, { lo: 2, hi: 0, inclusive: false }]), {
    message: "tensor get invalid index",
  });
  assert.throws(() => grid.slice([0, { lo: 5, hi: 4, inclusive: false }]), {
    message: "tensor get invalid index",
  });
  assert.throws(() => grid.slice([0, { lo: 5, hi: 6, inclusive: false }]), {
    message: "tensor get invalid index",
  });
  assert.throws(() => grid.slice([{ lo: 3, hi: 3, inclusive: true }, { lo: 0, hi: 4, inclusive: false }]), {
    message: "tensor get invalid index",
  });
  // A valid empty range at the far edge still slices to a zero-extent axis.
  const empty = grid.slice([0, { lo: 4, hi: 4, inclusive: false }]);
  assert.deepEqual(empty.shape, [0]);
  assert.deepEqual(empty.data, []);
});

test("gelu, softmax_causal, rms_norm, layer_norm, cross_entropy, rope and rope_half match reference semantics", () => {
  const a = new tensor.Tensor([-1, 0, 1, 2], [2, 2]);
  assert.deepEqual(a.gelu(true).flatten(), [-0.15880801, 0, 0.841192, 1.9545977].map(Math.fround));
  assert.notEqual(a.gelu().flatten()[2], Math.fround(a.gelu().flatten()[2]));
  assert.throws(() => new tensor.Tensor([Infinity, 0], [2]).gelu(), { message: "gelu non-finite input" });

  assert.deepEqual(a.softmax_causal(true).flatten(), [1, 0, 0.26894143, 0.7310586].map(Math.fround));
  assert.notEqual(a.softmax_causal().flatten()[2], Math.fround(a.softmax_causal().flatten()[2]));
  assert.throws(() => new tensor.Tensor([1, 2], [2]).softmax_causal(), { message: "softmax_causal requires a rank-2 to rank-4 tensor" });

  const n = new tensor.Tensor([1, 2, 3, 4], [2, 2]);
  const w = new tensor.Tensor([1, 1], [2]);
  const b = new tensor.Tensor([0, 0], [2]);
  assert.deepEqual(
    n.rms_norm(1, 1e-5, w, true).flatten(),
    [0.6324543, 1.2649086, 0.8485278, 1.1313704].map(Math.fround),
  );
  assert.notEqual(n.rms_norm(1, 1e-5, w).flatten()[0], Math.fround(n.rms_norm(1, 1e-5, w).flatten()[0]));
  assert.deepEqual(
    n.layer_norm(1, 1e-5, w, b, true).flatten(),
    [-0.99998, 0.99998, -0.99998, 0.99998].map(Math.fround),
  );
  assert.deepEqual(
    n.layer_norm(1, 1e-5, undefined, undefined, true).flatten(),
    [-0.99998, 0.99998, -0.99998, 0.99998].map(Math.fround),
  );
  assert.notEqual(n.layer_norm(1, 1e-5, w, b).flatten()[0], Math.fround(n.layer_norm(1, 1e-5, w, b).flatten()[0]));
  assert.throws(() => n.rms_norm(0, 1e-5, w), { message: "tensor rms_norm axis must be the last axis" });
  assert.throws(() => n.layer_norm(1, 0, w), { message: "tensor layer_norm invalid epsilon" });

  const p = new tensor.Tensor([1, 2, 3, 4], [4]);
  const tg = new tensor.Tensor([0, 0, 1, 0], [4]);
  assert.equal(p.cross_entropy(tg, true), Math.fround(1.4401897));
  assert.notEqual(p.cross_entropy(tg), Math.fround(p.cross_entropy(tg)));
  assert.throws(() => p.cross_entropy(new tensor.Tensor([0, 2, 0, 0], [4])), { message: "tensor cross_entropy invalid target" });
  const extreme = new tensor.Tensor([1000, -1000, -1000, 1000], [2, 2]);
  assert.equal(extreme.cross_entropy(new tensor.Tensor([0, 1, 0, 0], [2, 2])), 1000);
  assert.equal(new tensor.Tensor([1000, -1000], [2]).cross_entropy(new tensor.Tensor([1, 0], [2])), 0);
  // A confident row keeps its small log-softmax tail instead of rounding
  // `1 + tail` back to one; only one of equal maxima leaves the sum.
  assert.equal(
    new tensor.Tensor([0, -40], [2]).cross_entropy(new tensor.Tensor([1, 0], [2])),
    Math.log1p(Math.exp(-40)),
  );
  assert.equal(
    new tensor.Tensor([0, -40, -40], [3]).cross_entropy(new tensor.Tensor([1, 0, 0], [3])),
    Math.log1p(2 * Math.exp(-40)),
  );
  // Two minimum-subnormal row tails must be summed before batch division.
  assert.equal(
    new tensor.Tensor([0, -745, 0, -745], [2, 2]).cross_entropy(new tensor.Tensor([1, 0, 1, 0], [2, 2])),
    Number.MIN_VALUE,
  );
  assert.equal(new tensor.Tensor([0, 0], [2]).cross_entropy(new tensor.Tensor([1, 0], [2])), Math.log(2));
  assert.equal(new tensor.Tensor([Number.MAX_VALUE, -Number.MAX_VALUE], [2]).cross_entropy(new tensor.Tensor([0, 0.5], [2])), Number.MAX_VALUE);
  assert.equal(new tensor.Tensor([Number.MAX_VALUE, 0, Number.MAX_VALUE, 0], [2, 2]).cross_entropy(new tensor.Tensor([0, 1, 0, 1], [2, 2])), Number.MAX_VALUE);
  assert.equal(new tensor.Tensor([Number.MAX_VALUE, -Number.MAX_VALUE], [2]).cross_entropy(new tensor.Tensor([1, 0], [2])), 0);
  assert.throws(() => new tensor.Tensor([Infinity, 0], [2]).cross_entropy(new tensor.Tensor([1, 0], [2])), { message: "softmax non-finite input" });

  const x = new tensor.Tensor([1, 0, 0, 0], [4]);
  const table = new tensor.Tensor([0, 0, 1, 0, 0, 1], [1, 2, 3]);
  assert.deepEqual(x.rope(0, 4, table, true).flatten(), [0, 1, 0, 0]);
  assert.deepEqual(x.rope_half(0, 4, table, true).flatten(), [0, 0, 1, 0]);
  const xAngle = new tensor.Tensor([1, 1, 0, 0], [4]);
  const angleTable = new tensor.Tensor([0, Math.cos(1), Math.sin(1), 0, 1, 0], [1, 2, 3]);
  assert.equal(xAngle.rope(0, 4, angleTable, true).flatten()[0], Math.fround(Math.cos(1) - Math.sin(1)));
  assert.notEqual(xAngle.rope(0, 4, angleTable).flatten()[0], Math.fround(Math.cos(1) - Math.sin(1)));
  assert.throws(() => x.rope(0, 3, table), { message: "tensor rope dimension must be positive, even, and within the last-axis extent" });
});
