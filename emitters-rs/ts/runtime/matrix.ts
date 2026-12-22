// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/** Faber matrix carrier, moved from the TypeScript emitter without changing checks or traps. */
export class Matrix<T> {
    readonly data: T[];
    readonly shape: number[];
    constructor(data: T[], shape: number[]) {
        this.data = data.slice();
        this.shape = shape.slice();
    }
    /**
     * `list<T> ↦ matrix<T, [shape]>`: flatten a flat or nested list (or read
     * another matrix's cells) row-major, convert each element, and check the
     * count against the shape. A mismatch is the conversion's failure:
     * `fallback` when given, else a thrown error.
     */
    static fromArray<T>(source: unknown, shape: number[], convert: (value: any) => T = (value) => value as T, fallback?: Matrix<T>): Matrix<T> {
        try {
            const data: any[] = [];
            Matrix.flatten(source instanceof Matrix ? source.data : source, data);
            for (let i = 0; i < data.length; i++) {
                data[i] = convert(data[i]);
            }
            if (shape.reduce((count, dim) => count * dim, 1) !== data.length) {
                throw raise("matrix element count does not match shape", 65); // 65: Conversion
            }
            return new Matrix<T>(data, shape);
        } catch (error) {
            if (fallback === undefined) {
                throw error;
            }
            return fallback;
        }
    }
    private static flatten(source: unknown, out: any[]): void {
        if (!Array.isArray(source)) {
            out.push(source);
            return;
        }
        for (let axis = 0; axis < source.length; axis++) {
            if (axis in source) {
                Matrix.flatten(source[axis], out);
            }
        }
    }
    addita(other: Matrix<T>): Matrix<T> {
        if (this.shape.length !== other.shape.length || this.shape.some((dim, idx) => dim !== other.shape[idx])) {
            throw raise("matrix addition shape mismatch", 70); // 70: ProgramLogic
        }
        const data = new Array<T>(this.data.length);
        for (let idx = 0; idx < data.length; idx++) {
            if (idx in this.data) data[idx] = ((this.data[idx] as any) + (other.data[idx] as any)) as T; // map preserves holes
        }
        return new Matrix<T>(data as T[], this.shape);
    }
    subtracta(other: Matrix<T>): Matrix<T> {
        if (this.shape.length !== other.shape.length || this.shape.some((dim, idx) => dim !== other.shape[idx])) {
            throw raise("matrix subtraction shape mismatch", 70); // 70: ProgramLogic
        }
        const data = new Array<T>(this.data.length);
        for (let idx = 0; idx < data.length; idx++) {
            if (idx in this.data) data[idx] = ((this.data[idx] as any) - (other.data[idx] as any)) as T; // map preserves holes
        }
        return new Matrix<T>(data as T[], this.shape);
    }
    /**
     * `m[[r, c]] <- value`: write one cell. The coordinate is checked against
     * the declared shape exactly as `accipe` checks a read, so an out-of-shape
     * store is the same trap rather than a silent out-of-bounds write.
     */
    ponde(indices: number[], value: T): void {
        if (indices.length !== this.shape.length || indices.some((idx, axis) => idx < 0 || idx >= this.shape[axis])) {
            throw raise("matrix set invalid index", 70); // 70: ProgramLogic
        }
        let offset = 0;
        let stride = 1;
        for (let axis = this.shape.length - 1; axis >= 0; axis--) {
            offset += indices[axis] * stride;
            stride *= this.shape[axis];
        }
        this.data[offset] = value;
    }
    accipe(indices: number[]): T {
        if (indices.length !== this.shape.length || indices.some((idx, axis) => idx < 0 || idx >= this.shape[axis])) {
        throw raise("matrix get invalid index", 70); // 70: ProgramLogic
        }
        let offset = 0;
        let stride = 1;
        for (let axis = this.shape.length - 1; axis >= 0; axis--) {
        offset += indices[axis] * stride;
        stride *= this.shape[axis];
        }
        return this.data[offset];
    }
    applica(vector: T[]): T[] {
        if (this.shape.length !== 2 || vector.length !== this.shape[1]) {
            throw raise("matrix application shape mismatch", 70); // 70: ProgramLogic
        }
        const rows = this.shape[0];
        const columns = this.shape[1];
        const result = new Array<T>(rows);
        for (let row = 0; row < rows; row++) {
            let total: any = 0;
            for (let column = 0; column < columns; column++) {
                total += (this.data[row * columns + column] as any) * (vector[column] as any);
            }
            result[row] = total as T;
        }
        return result;
    }
    [Symbol.iterator](): Iterator<T> {
        return this.data[Symbol.iterator]();
    }
    longitudo(): number {
        return this.data.length;
    }
    transpose(): Matrix<T> {
        if (this.shape.length !== 2) {
            throw raise("matrix transpose requires a 2D matrix", 70); // 70: ProgramLogic
        }
        const [rows, cols] = this.shape;
        const data = new Array<T>(rows * cols);
        for (let col = 0; col < cols; col++) {
            for (let row = 0; row < rows; row++) {
                data[col * rows + row] = this.data[row * cols + col];
            }
        }
        return new Matrix<T>(data, [cols, rows]);
    }
    /**
     * Bracket read with slot ranges: an axis is either a coordinate or a
     * `{ lo, hi, inclusive }` descriptor. The result keeps the ranged axes in
     * order (one ranged axis is a flat `T[]`, two or more are a submatrix);
     * a coordinate outside the shape traps like `accipe`.
     */
    slice(indices: Array<number | { lo: number; hi: number; inclusive: boolean }>): T[] | Matrix<T> {
        const picks: number[][] = indices.map((spec, axis) => {
            if (spec !== null && typeof spec === "object") {
                const out: number[] = [];
                for (let i = spec.lo; spec.inclusive ? i <= spec.hi : i < spec.hi; i++) out.push(i);
                return out;
            }
            return [spec as number];
        });
        picks.forEach((list, axis) => list.forEach((i) => {
            if (!(i >= 0) || i >= this.shape[axis]) throw raise("matrix get invalid index", 70); // 70: ProgramLogic
        }));
        const rangedAxes = indices
            .map((spec, axis) => (spec !== null && typeof spec === "object" ? axis : -1))
            .filter((axis) => axis >= 0);
        const extents = rangedAxes.map((axis) => picks[axis].length);
        const count = extents.reduce((m, e) => m * e, 1);
        const flat = new Array<T>(count);
        const slot = new Array(rangedAxes.length).fill(0);
        for (let n = 0; n < count; n++) {
            let rem = n;
            for (let d = rangedAxes.length - 1; d >= 0; d--) {
                slot[d] = rem % extents[d];
                rem = Math.floor(rem / extents[d]);
            }
            const coord = picks.map((list, axis) => {
                const ranged = rangedAxes.indexOf(axis);
                return ranged >= 0 ? list[slot[ranged]] : list[0];
            });
            flat[n] = this.accipe(coord);
        }
        if (rangedAxes.length === 1) return flat;
        return new Matrix<T>(flat, extents);
    }
    matmul(other: Matrix<T>): Matrix<T> {
        if (this.shape.length !== 2 || other.shape.length !== 2 || this.shape[1] !== other.shape[0]) {
            throw raise("matmul inner dimension mismatch", 70); // 70: ProgramLogic
        }
        const rows = this.shape[0];
        const inner = this.shape[1];
        const columns = other.shape[1];
        const result = new Array<T>(rows * columns);
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < columns; j++) {
                let total: any = 0;
                for (let k = 0; k < inner; k++) {
                    total += (this.data[i * inner + k] as any) * (other.data[k * columns + j] as any);
                }
                result[i * columns + j] = total as T;
            }
        }
        return new Matrix<T>(result, [rows, columns]);
    }
    /**
     * `inversa`: Gauss-Jordan elimination with partial pivoting. A singular
     * matrix has no inverse: the failable read is `nihil` (`null`), so an
     * `adfirma inversa() est nihil` assertion holds instead of the run dying.
     */
    inversa(): Matrix<T> | null {
        if (this.shape.length !== 2 || this.shape[0] !== this.shape[1]) {
            throw raise("matrix inverse requires a square matrix", 70); // 70: ProgramLogic
        }
        const n = this.shape[0];
        const a = this.data.map((value) => Number(value));
        const inv = new Array<number>(n * n).fill(0);
        for (let i = 0; i < n; i++) {
            inv[i * n + i] = 1;
        }
        for (let col = 0; col < n; col++) {
            let pivot = col;
            for (let row = col + 1; row < n; row++) {
                if (Math.abs(a[row * n + col]) > Math.abs(a[pivot * n + col])) {
                    pivot = row;
                }
            }
            if (a[pivot * n + col] === 0) {
                return null;
            }
            if (pivot !== col) {
                for (let j = 0; j < n; j++) {
                    const t = a[col * n + j]; a[col * n + j] = a[pivot * n + j]; a[pivot * n + j] = t;
                    const v = inv[col * n + j]; inv[col * n + j] = inv[pivot * n + j]; inv[pivot * n + j] = v;
                }
            }
            const diag = a[col * n + col];
            for (let j = 0; j < n; j++) {
                a[col * n + j] /= diag;
                inv[col * n + j] /= diag;
            }
            for (let row = 0; row < n; row++) {
                if (row === col) continue;
                const factor = a[row * n + col];
                if (factor === 0) continue;
                for (let j = 0; j < n; j++) {
                    a[row * n + j] -= factor * a[col * n + j];
                    inv[row * n + j] -= factor * inv[col * n + j];
                }
            }
        }
        return new Matrix<T>(inv as unknown as T[], [n, n]);
    }
}
