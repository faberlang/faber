// Run: node --test runtime/typescript/matrix.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { matrix } from "./index.ts";

test("matrix arithmetic, indexing, application and iteration", () => {
  const left = new matrix.Matrix([1, 2, 3, 4], [2, 2]);
  const right = new matrix.Matrix([4, 3, 2, 1], [2, 2]);
  assert.deepEqual(left.addita(right).data, [5, 5, 5, 5]);
  assert.deepEqual(left.subtracta(right).data, [-3, -1, 1, 3]);
  assert.deepEqual(left.applica([10, 20]), [50, 110]);
  assert.equal(left.accipe([1, 0]), 3);
  assert.deepEqual([...left], [1, 2, 3, 4]);
  assert.equal(left.longitudo(), 4);
  const rect = new matrix.Matrix([1, 2, 3, 4, 5, 6], [2, 3]);
  assert.equal(rect.longitudo(), 6);
  const transposed = rect.transpose();
  assert.deepEqual(transposed.shape, [3, 2]);
  assert.deepEqual(transposed.data, [1, 4, 2, 5, 3, 6]);
});

test("matrix preserves copies and shape/index trap strings", () => {
  const data = [1, 2];
  const shape = [1, 2];
  const value = new matrix.Matrix(data, shape);
  data[0] = 9;
  shape[0] = 9;
  assert.deepEqual(value.data, [1, 2]);
  assert.deepEqual(value.shape, [1, 2]);
  const wrong = new matrix.Matrix([1], [1]);
  assert.throws(() => value.addita(wrong), { message: "matrix addition shape mismatch" });
  assert.throws(() => value.subtracta(wrong), { message: "matrix subtraction shape mismatch" });
  assert.throws(() => value.accipe([2, 0]), { message: "matrix get invalid index" });
  assert.throws(() => value.applica([1]), { message: "matrix application shape mismatch" });
  assert.throws(() => wrong.transpose(), { message: "matrix transpose requires a 2D matrix" });
});

test("matrix.fromArray fills row-major from flat or nested lists and checks the count", () => {
  const flat = matrix.Matrix.fromArray<number>([1, 2, 3, 4], [2, 2]);
  assert.deepEqual(flat.data, [1, 2, 3, 4]);
  assert.deepEqual(flat.shape, [2, 2]);
  const nested = matrix.Matrix.fromArray<number>([[1, 2], [3, 4]], [2, 2], (value) => Number(value));
  assert.deepEqual(nested.data, [1, 2, 3, 4]);
  assert.deepEqual(matrix.Matrix.fromArray<number>(nested, [4, 1]).data, [1, 2, 3, 4]);
  assert.throws(() => matrix.Matrix.fromArray<number>([1, 2, 3], [2, 2]), { message: "matrix element count does not match shape" });
  const fallback = new matrix.Matrix([0, 0, 0, 0], [2, 2]);
  assert.equal(matrix.Matrix.fromArray<number>([1], [2, 2], undefined, fallback), fallback);
});

test("a fromArray count mismatch is a tagged Conversion trap", () => {
  try {
    matrix.Matrix.fromArray([1, 2, 3], [2, 2]);
    assert.fail("no trap");
  } catch (error) {
    assert.equal((error as any).__faberTrap, true);
    assert.equal((error as any).__faberClass, 65);
  }
});
