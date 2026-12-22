// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/** Faber sparsa carrier, moved from the TypeScript emitter without changing checks or traps. */
// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import * as tensor from "./tensor.ts";

export class Sparsa<T> {
    shape: number[];
    entries: Map<number, T>;
    defaultValue: T;
    constructor(shape: number[], entries: Map<string, T> | Map<number, T> = new Map(), defaultValue: T = 0 as T) {
        if (shape.some((dim) => dim < 0)) {
            throw raise("sparse shape dimension must be non-negative", 70); // 70: ProgramLogic
        }
        this.shape = shape.slice();
        // Keys are flat row-major offsets; legacy string keys (JSON coordinates) normalize here.
        this.entries = new Map<number, T>();
        for (const [key, value] of entries) {
            this.entries.set(typeof key === "string" ? Sparsa.offset(shape, JSON.parse(key) as number[]) : key, value);
        }
        this.defaultValue = defaultValue;
    }
    private static elementCount(shape: number[]): number {
        if (shape.some((dim) => dim < 0)) {
            throw raise("sparse shape dimension must be non-negative", 70); // 70: ProgramLogic
        }
        return shape.reduce((total, dim) => total * dim, 1);
    }
    private static offset(shape: number[], indices: number[]): number {
        let offset = 0;
        let stride = 1;
        for (let axis = shape.length - 1; axis >= 0; axis--) {
            offset += indices[axis] * stride;
            stride *= shape[axis];
        }
        return offset;
    }
    static empty<T>(shape: number[] = [], defaultValue: T = 0 as T): Sparsa<T> {
        return new Sparsa<T>(shape, new Map(), defaultValue);
    }
    static fromTensor<T>(dense: tensor.Tensor<T>, defaultValue: T = 0 as T): Sparsa<T> {
        const entries = new Map<number, T>();
        const data = dense.data;
        for (let i = 0; i < data.length; i++) {
            const value = data[i];
            if (value !== defaultValue) {
                entries.set(i, value);
            }
        }
        return new Sparsa<T>(dense.shape, entries, defaultValue);
    }
    private validate(indices: number[]): void {
        if (indices.length !== this.shape.length) {
            throw raise("sparse index rank does not match shape rank", 70); // 70: ProgramLogic
        }
        for (let axis = 0; axis < indices.length; axis++) {
            const idx = indices[axis];
            if (idx < 0) {
                throw raise("sparse index must be non-negative", 70); // 70: ProgramLogic
            }
            if (idx >= this.shape[axis]) {
                throw raise("sparse index out of bounds", 70); // 70: ProgramLogic
            }
        }
    }
    /** Element count; the rank is `rank` (operator ruling 2026-10-15, Q-X1). */
    longitudo(): number {
        return this.shape.reduce((count, extent) => count * extent, 1);
    }
    /** Rank: the number of extents. */
    rank(): number {
        return this.shape.length;
    }
    dims(): Array<number> {
        return this.shape.slice();
    }
    count_nonzero(): number {
        return this.entries.size;
    }
    accipe(indices: number[]): T {
        this.validate(indices);
        return this.entries.get(Sparsa.offset(this.shape, indices)) ?? this.defaultValue;
    }
    ponde(indices: number[], value: T): void {
        this.validate(indices);
        const key = Sparsa.offset(this.shape, indices);
        if (value === this.defaultValue) {
            this.entries.delete(key);
        } else {
            this.entries.set(key, value);
        }
    }
    densata(): tensor.Tensor<T> {
        const data = new Array(Sparsa.elementCount(this.shape)).fill(this.defaultValue);
        for (const [key, value] of this.entries) {
            data[key] = value;
        }
        return new tensor.Tensor<T>(data, this.shape);
    }
}
