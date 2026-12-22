// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/** Structurally the `result.Result` generated code unwraps (kept local: no cross-module import). */
type Checked<T> = { ok: true; value: T } | { ok: false; error: string };
/** A tensor edge policy: a built-in mapping or a custom `remap`/`transform`. */
export type TensorEdgePolicy =
    | { kind: "clamp" | "reflect" | "wrap" }
    | { remap: (coordinate: number[]) => Array<number | bigint>; transform: (coordinate: number[], value: any) => any };
/** Faber tensor carrier, moved from the TypeScript emitter without changing checks or traps. */
export class Tensor<T> {
    data: T[];
    shape: number[];
    edgeShift?: number[];
    edgePolicy?: TensorEdgePolicy;
    constructor(data: T[], shape: Array<number | bigint>) {
        this.data = data.slice();
        this.shape = shape.map(Number);
    }
    private static elementCount(shape: number[]): number {
        let count = 1;
        for (let axis = 0; axis < shape.length; axis++) {
            const dim = shape[axis];
            if (dim < 0) {
                throw raise("tensor shape dimension must be non-negative", 70); // 70: ProgramLogic
            }
            count *= dim;
        }
        return count;
    }
    private static offset(shape: number[], indices: Array<number | bigint>): number | null {
        if (indices.some((idx) => idx < 0)) {
            throw raise("tensor get invalid index", 70); // 70: ProgramLogic
        }
        if (indices.length !== shape.length) {
            return null;
        }
        let offset = 0;
        let stride = 1;
        for (let axis = shape.length - 1; axis >= 0; axis--) {
            const idx = Number(indices[axis]);
            const dim = shape[axis];
            if (idx >= dim) {
                return null;
            }
            offset += idx * stride;
            stride *= dim;
        }
        return offset;
    }
    private static broadcastShape(left: number[], right: number[]): number[] {
        const rank = Math.max(left.length, right.length);
        const shape = new Array(rank);
        for (let i = 0; i < rank; i++) {
            const l = left[left.length - rank + i] ?? 1;
            const r = right[right.length - rank + i] ?? 1;
            if (l !== r && l !== 1 && r !== 1) {
                throw raise("tensor broadcast shape mismatch", 70); // 70: ProgramLogic
            }
            shape[i] = Math.max(l, r);
        }
        return shape;
    }
    // flatMap skips holes at every level; the `in` guards keep that exact behavior.
    private static flatten(source: unknown, out: any[]): void {
        if (!Array.isArray(source)) {
            out.push(source);
            return;
        }
        for (let axis = 0; axis < source.length; axis++) {
            if (axis in source) {
                Tensor.flatten(source[axis], out);
            }
        }
    }
    static empty<T>(shape: Array<number | bigint> = []): Tensor<T> {
        return new Tensor<T>([], shape);
    }
    static fromArray<T>(source: unknown, shape: Array<number | bigint>, convert: (value: any) => T = (value) => value as T, fallback?: Tensor<T>, failureText?: (expected: number, actual: number) => string): Tensor<T> {
        const normalizedShape = shape.map(Number);
        try {
            const data: any[] = [];
            Tensor.flatten(source, data);
            for (let i = 0; i < data.length; i++) {
                data[i] = convert(data[i]);
            }
            if (Tensor.elementCount(normalizedShape) !== data.length) {
                throw raise(failureText === undefined
                    ? "tensor construction element count does not match shape"
                    : failureText(Tensor.elementCount(normalizedShape), data.length), failureText === undefined ? 70 : 65); // 70/65: ProgramLogic shape, or Conversion when failureText is given
            }
            return new Tensor<T>(data, normalizedShape);
        } catch (error) {
            if (fallback === undefined) {
                throw error;
            }
            return fallback;
        }
    }
    /**
     * `list<T, size N> ↦ tensor<T, [shape]>` (padded snapshot): flatten the live
     * prefix, convert each element, and fill the dead slots up to the shape's
     * element count with `fill`. A source longer than the shape is the
     * conversion's failure: `fallback` when given, else a thrown error. The
     * fill is written at the conversion site, never read from uninitialized
     * spare slots.
     */
    static fromBounded<T>(source: unknown, shape: Array<number | bigint>, convert: (value: any) => T, fill: T, fallback?: Tensor<T>): Tensor<T> {
        const normalizedShape = shape.map(Number);
        try {
            const live: any[] = [];
            Tensor.flatten(source, live);
            const count = Tensor.elementCount(normalizedShape);
            if (live.length > count) {
                throw raise("bounded list to tensor conversion failed", 65); // 65: Conversion
            }
            const data = new Array<T>(count).fill(fill);
            for (let i = 0; i < live.length; i++) {
                data[i] = convert(live[i]);
            }
            return new Tensor<T>(data, normalizedShape);
        } catch (error) {
            if (fallback === undefined) {
                throw error;
            }
            return fallback;
        }
    }
    /**
     * `bytes ↦ tensor<E, shape> [via le|be]`: reads the bytes as `E` values
     * with the named `DataView` getter and byte order. A byte count that does
     * not fill the shape is the conversion's failure: `fallback()` when given,
     * else a thrown error.
     */
    static fromBytes(
        bytes: number[],
        shape: Array<number | bigint>,
        getter:
            | "getInt8"
            | "getUint8"
            | "getInt16"
            | "getUint16"
            | "getInt32"
            | "getUint32"
            | "getFloat32"
            | "getFloat64",
        little: boolean,
        fallback?: () => Tensor<number>,
    ): Tensor<number> {
        const normalizedShape = shape.map(Number);
        const size = getter.endsWith("8") ? 1 : getter.endsWith("16") ? 2 : getter.endsWith("32") ? 4 : 8;
        if (bytes.length !== Tensor.elementCount(normalizedShape) * size) {
            if (fallback === undefined) {
                throw Object.assign(raise("list<b8> to tensor conversion failed", 65), { __faberConversion: true }); // 65: Conversion
            }
            return fallback();
        }
        const view = new DataView(new Uint8Array(bytes).buffer);
        const data = new Array<number>(bytes.length / size);
        if (getter === "getInt8" || getter === "getUint8") {
            for (let i = 0; i < data.length; i++) {
                data[i] = view[getter](i);
            }
        } else {
            for (let i = 0; i < data.length; i++) {
                data[i] = view[getter](i * size, little);
            }
        }
        return new Tensor<number>(data, normalizedShape);
    }
    /**
     * `tensor<E, shape> ↦ list<b8> [via le|be]`: encodes every element in
     * logical row-major order as bytes with the named `DataView` setter and
     * byte order.
     */
    toBytes(
        setter:
            | "setInt8"
            | "setUint8"
            | "setInt16"
            | "setUint16"
            | "setInt32"
            | "setUint32"
            | "setBigInt64"
            | "setBigUint64"
            | "setFloat32"
            | "setFloat64",
        little: boolean,
    ): number[] {
        const data = this.flatten();
        const size = setter.endsWith("8") ? 1 : setter.endsWith("16") ? 2 : setter.endsWith("32") ? 4 : 8;
        const buffer = new ArrayBuffer(data.length * size);
        const view = new DataView(buffer);
        if (setter === "setInt8" || setter === "setUint8") {
            for (let i = 0; i < data.length; i++) {
                view[setter](i, Number(data[i]));
            }
        } else if (setter === "setBigInt64" || setter === "setBigUint64") {
            for (let i = 0; i < data.length; i++) {
                view[setter](i * size, BigInt(data[i] as number | bigint), little);
            }
        } else {
            for (let i = 0; i < data.length; i++) {
                view[setter](i * size, Number(data[i]), little);
            }
        }
        return Array.from(new Uint8Array(buffer));
    }
    crea(fill: T, shape: Array<number | bigint>): Tensor<T> {
        const normalizedShape = shape.map(Number);
        return new Tensor<T>(new Array(Tensor.elementCount(normalizedShape)).fill(fill), normalizedShape);
    }
    strue(data: T[], shape: Array<number | bigint>): Tensor<T> {
        const normalizedShape = shape.map(Number);
        if (Tensor.elementCount(normalizedShape) !== data.length) {
            throw raise("tensor construction element count does not match shape", 70); // 70: ProgramLogic
        }
        return new Tensor<T>(data, normalizedShape);
    }
    /** Element count; the rank is `rank` (operator ruling 2026-10-15, Q-X1). */
    longitudo(): number {
        return Tensor.elementCount(this.shape);
    }
    /** Rank: the number of extents. */
    rank(): number {
        return this.shape.length;
    }
    /** Euclidean norm `sqrt(sum x²)` over the elements (operator ruling 2026-10-15, Q-X1). */
    norm(): number {
        let sum = 0;
        for (const value of this.data) {
            const x = Number(value);
            sum += x * x;
        }
        return Math.sqrt(sum);
    }
    dims(): Array<number> {
        return this.shape.slice();
    }
    reshape(shape: Array<number | bigint>): Tensor<T> {
        const normalizedShape = shape.map(Number);
        if (Tensor.elementCount(normalizedShape) !== this.data.length) {
            throw raise("tensor reshape element count mismatch", 70); // 70: ProgramLogic
        }
        return new Tensor<T>(this.data, normalizedShape);
    }
    /**
     * `t.expanded(shape)`: broadcast the receiver to `shape`, with the same
     * axis mapping as the Rust carrier (`Tensor::expanded`). Source axes map to
     * target axes in order; an exact extent is preferred, a source extent of 1
     * may stretch, and unmatched target axes are inserted. Among equally cheap
     * mappings the rightmost one wins. Rust returns a zero-stride view over the
     * shared storage; TypeScript has no zero-stride views here, so this returns
     * a materialized COPY with the same logical contents (later writes to the
     * receiver are not visible through it). Errors, as in Rust: a negative
     * extent, an element count overflow, or no valid axis mapping.
     */
    expande(dimensions: Array<number | bigint>): Tensor<T> {
        const shape: number[] = dimensions.map(Number);
        for (let axis = 0; axis < shape.length; axis++) {
            if (shape[axis] < 0) {
                throw raise("tensor shape dimension must be non-negative", 70); // 70: ProgramLogic
            }
        }
        let count = 1;
        for (let axis = 0; axis < shape.length; axis++) {
            count *= shape[axis];
            if (!Number.isSafeInteger(count)) {
                throw raise("tensor element count overflow", 70); // 70: ProgramLogic (arithmetic)
            }
        }
        const sourceRank = this.shape.length;
        const targetRank = shape.length;
        const IMPOSSIBLE = Number.POSITIVE_INFINITY;
        const stretchCost = (sourceAxis: number, targetAxis: number): number =>
            this.shape[sourceAxis] === shape[targetAxis] ? 0 : this.shape[sourceAxis] === 1 ? 1 : IMPOSSIBLE;
        // costs[s][t]: cheapest mapping of source axes s.. into target axes t..
        const costs: number[][] = [];
        for (let s = 0; s <= sourceRank; s++) {
            costs.push(new Array(targetRank + 1).fill(s === sourceRank ? 0 : IMPOSSIBLE));
        }
        for (let s = sourceRank - 1; s >= 0; s--) {
            for (let t = targetRank - 1; t >= 0; t--) {
                costs[s][t] = Math.min(costs[s][t + 1], stretchCost(s, t) + costs[s + 1][t + 1]);
            }
        }
        if (costs[0][0] === IMPOSSIBLE) {
            throw raise("tensor broadcast shape mismatch", 70); // 70: ProgramLogic
        }
        const targetToSource: number[] = new Array(targetRank).fill(-1);
        let sourceAxis = 0;
        let targetAxis = 0;
        while (sourceAxis < sourceRank) {
            const skipTarget = costs[sourceAxis][targetAxis + 1];
            const mapTarget = stretchCost(sourceAxis, targetAxis) + costs[sourceAxis + 1][targetAxis + 1];
            if (skipTarget <= mapTarget) {
                targetAxis++;
            } else {
                targetToSource[targetAxis] = sourceAxis;
                sourceAxis++;
                targetAxis++;
            }
        }
        // Per-target-axis source stride; 0 marks a stretched or inserted axis.
        const sourceStrides: number[] = new Array(sourceRank);
        let stride = 1;
        for (let axis = sourceRank - 1; axis >= 0; axis--) {
            sourceStrides[axis] = stride;
            stride *= this.shape[axis];
        }
        const strides: number[] = targetToSource.map((source, target) =>
            source >= 0 && this.shape[source] === shape[target] ? sourceStrides[source] : 0);
        const data = new Array(count);
        const counters: number[] = new Array(targetRank).fill(0);
        let position = 0;
        for (let i = 0; i < count; i++) {
            data[i] = this.data[position];
            for (let axis = targetRank - 1; axis >= 0; axis--) {
                if (++counters[axis] < shape[axis]) {
                    position += strides[axis];
                    break;
                }
                counters[axis] = 0;
                position -= strides[axis] * (shape[axis] - 1);
            }
        }
        return new Tensor<T>(data as T[], shape);
    }
    accipe(indices: number[]): T | null {
        const offset = Tensor.offset(this.shape, indices);
        return offset == null ? null : this.data[offset];
    }
    /** The failable read's offset: any out-of-shape coordinate (a negative
     * one included) is the failure, never a thrown trap. */
    private static checkedOffset(shape: number[], indices: number[]): number | null {
        if (indices.length !== shape.length) return null;
        let offset = 0;
        let stride = 1;
        for (let axis = shape.length - 1; axis >= 0; axis--) {
            const idx = indices[axis];
            const dim = shape[axis];
            if (!(idx >= 0) || idx >= dim) return null;
            offset += idx * stride;
            stride *= dim;
        }
        return offset;
    }
    /** The failable method form `t.accipe(idx)`: the element, or the runner's text error. */
    accipeChecked(indices: number[]): Checked<T> {
        const offset = Tensor.checkedOffset(this.shape, indices);
        if (offset == null) {
            return { ok: false, error: "tensor get invalid index" };
        }
        return { ok: true, value: this.data[offset] };
    }
    /** The failable method form `t.ponde(idx, v)`: stores, or the runner's text error. */
    pondeChecked(indices: number[], value: T): Checked<void> {
        const offset = Tensor.checkedOffset(this.shape, indices);
        if (offset == null) {
            return { ok: false, error: "tensor set invalid index" };
        }
        this.data[offset] = value;
        return { ok: true, value: undefined };
    }
    ponde(indices: number[], value: T): void {
        const offset = Tensor.offset(this.shape, indices);
        if (offset == null) {
            throw raise("tensor set invalid index", 70); // 70: ProgramLogic
        }
        this.data[offset] = value;
    }
    /**
     * `target ⇇ value`: copies the lanes of `source` into this tensor's own
     * storage (the shapes must agree); every other handle on it sees the write.
     */
    writeValues(source: Tensor<T>): void {
        if (this.shape.length !== source.shape.length || this.shape.some((dim, axis) => dim !== source.shape[axis])) {
            throw raise("tensor copy into shape mismatch", 70); // 70: ProgramLogic
        }
        for (let i = 0; i < this.data.length; i++) {
            this.data[i] = source.data[i];
        }
    }
    reple(value: T): void {
        this.data.fill(value);
    }
    flatten(): T[] {
        if (this.edgeShift !== undefined) {
            if (this.edgePolicy === undefined) {
                throw new Error("tensor flatten cannot escape unresolved shifted edges"); // Internal invariant: unresolved edge descriptors cannot escape.
            }
            return this.materialize().data;
        }
        return this.data.slice();
    }
    sectio(start: number, end: number): Tensor<T> {
        if (start < 0 || end < 0 || end < start) {
            throw raise("tensor slice invalid bounds", 70); // 70: ProgramLogic
        }
        const inner = Tensor.elementCount(this.shape.slice(1));
        const shape = [end - start, ...this.shape.slice(1)];
        return new Tensor<T>(this.data.slice(start * inner, end * inner), shape);
    }
    /**
     * `t.disloco(offsets)`: a lazy shifted view. A shifted read that leaves the
     * source is unresolved until `limes` attaches an edge policy; `materialize`
     * then resolves every displaced cell. Mirrors the MIR runner's `TensorShift`.
     */
    disloco(offsets: number[]): Tensor<T> {
        if (this.edgeShift !== undefined) {
            throw new Error("tensor shift requires an unresolved edge view"); // Internal invariant: fails natively because the edge-descriptor protocol is emitted, not written by Faber source.
        }
        if (offsets.length !== this.shape.length) {
            throw new Error("tensor shift offset rank differs from receiver rank"); // Internal invariant: fails natively because the edge-descriptor protocol is emitted, not written by Faber source.
        }
        const view = new Tensor<T>(this.data, this.shape);
        view.edgeShift = offsets.slice();
        return view;
    }

    /**
     * `t.limes(policy)`: resolves a shifted view's displaced cells through a
     * built-in clamp/reflect/wrap mapping or a custom `remap`/`transform`.
     */
    limes(policy: TensorEdgePolicy): Tensor<T> {
        if (this.edgeShift === undefined || this.edgePolicy !== undefined) {
            throw new Error("tensor edge resolution requires an unresolved edge descriptor"); // Internal invariant: fails natively because the edge-descriptor protocol is emitted, not written by Faber source.
        }
        const view = new Tensor<T>(this.data, this.shape);
        view.edgeShift = this.edgeShift;
        view.edgePolicy = policy;
        return view;
    }

    materialize(): Tensor<T> {
        if (this.edgeShift === undefined) {
            return new Tensor<T>(this.data, this.shape);
        }
        const shift = this.edgeShift;
        const policy = this.edgePolicy;
        if (policy === undefined) {
            throw new Error("tensor materialize cannot escape unresolved shifted edges"); // Internal invariant: fails natively because the edge-descriptor protocol is emitted, not written by Faber source.
        }
        const shape = this.shape;
        const count = Tensor.elementCount(shape);
        const data = new Array<T>(count);
        const counters = new Array<number>(shape.length).fill(0);
        for (let i = 0; i < count; i++) {
            data[i] = this.edgeRead(counters.slice(), shift, policy);
            for (let axis = shape.length - 1; axis >= 0; axis--) {
                if (++counters[axis] < shape[axis]) {
                    break;
                }
                counters[axis] = 0;
            }
        }
        return new Tensor<T>(data, shape);
    }

    /** Resolve one logical cell through the attached edge policy. */
    private edgeRead(coordinate: number[], shift: number[], policy: TensorEdgePolicy): T {
        const shifted = coordinate.map((value, axis) => value + shift[axis]);
        if ("kind" in policy) {
            const mapped = shifted.map((value, axis) =>
                Tensor.mapEdgeAxis(policy.kind, value, this.shape[axis]));
            const offset = Tensor.offset(this.shape, mapped);
            if (offset === null) {
                throw raise("tensor edge coordinate out of bounds", 70); // 70: ProgramLogic
            }
            return this.data[offset];
        }
        const direct = Tensor.offset(this.shape, shifted);
        if (direct !== null) {
            return this.data[direct];
        }
        const remapped = policy.remap(shifted);
        const offset = Tensor.offset(this.shape, remapped);
        if (offset === null) {
            throw raise("tensor edge mapped coordinate out of bounds", 70); // 70: ProgramLogic
        }
        return policy.transform(shifted, this.data[offset]);
    }

    /** One built-in edge axis mapping, matching the runner's `map_axis`. */
    private static mapEdgeAxis(
        policy: "clamp" | "reflect" | "wrap",
        coordinate: number,
        extent: number,
    ): number {
        if (extent <= 0) {
            throw raise("tensor edge axis is empty", 70); // 70: ProgramLogic
        }
        if (extent === 1) {
            return 0;
        }
        if (policy === "clamp") {
            return Math.min(Math.max(coordinate, 0), extent - 1);
        }
        if (policy === "wrap") {
            return ((coordinate % extent) + extent) % extent;
        }
        // Reflect around the endpoints without duplicating them.
        const period = 2 * (extent - 1);
        const folded = ((coordinate % period) + period) % period;
        return folded < extent ? folded : period - folded;
    }
    private elementwise(other: Tensor<T>, op: (left: any, right: any) => any): Tensor<T> {
        const shape = Tensor.broadcastShape(this.shape, other.shape);
        const data = new Array(Tensor.elementCount(shape));
        const rank = shape.length;
        if (this.shape.length === rank && other.shape.length === rank &&
            this.shape.every((dim, axis) => dim === shape[axis]) &&
            other.shape.every((dim, axis) => dim === shape[axis])) {
            for (let i = 0; i < data.length; i++) {
                data[i] = op(this.data[i], other.data[i]);
            }
            return new Tensor<T>(data as T[], shape);
        }
        // Per-result-axis source strides; 0 marks a stretched (broadcast) axis.
        const leftStrides = new Array(rank);
        const rightStrides = new Array(rank);
        for (let axis = 0; axis < rank; axis++) {
            let stride = 1;
            for (let inner = axis + 1; inner < rank; inner++) {
                stride *= shape[inner];
            }
            const leftAxis = axis - (rank - this.shape.length);
            leftStrides[axis] = leftAxis >= 0 && this.shape[leftAxis] !== 1 ? stride : 0;
            const rightAxis = axis - (rank - other.shape.length);
            rightStrides[axis] = rightAxis >= 0 && other.shape[rightAxis] !== 1 ? stride : 0;
        }
        const counters = new Array(rank).fill(0);
        let left = 0;
        let right = 0;
        for (let i = 0; i < data.length; i++) {
            data[i] = op(this.data[left], other.data[right]);
            for (let axis = rank - 1; axis >= 0; axis--) {
                if (++counters[axis] < shape[axis]) {
                    left += leftStrides[axis];
                    right += rightStrides[axis];
                    break;
                }
                counters[axis] = 0;
                left -= leftStrides[axis] * (shape[axis] - 1);
                right -= rightStrides[axis] * (shape[axis] - 1);
            }
        }
        return new Tensor<T>(data as T[], shape);
    }
    /**
     * Elementwise lift of a binary operator over a tensor against a tensor or a
     * scalar (`a ≅ b`, `a ÷ 2`, `a > b`): the result takes the broadcast shape,
     * the operator runs once per element pair with JS number semantics (IEEE).
     */
    static lift<R>(left: any, right: any, op: (left: any, right: any) => R): Tensor<R> {
        if (left instanceof Tensor && right instanceof Tensor) {
            return left.elementwise(right, op) as unknown as Tensor<R>;
        }
        if (left instanceof Tensor) {
            return new Tensor<R>(left.data.map((value) => op(value, right)), left.shape);
        }
        return new Tensor<R>((right as Tensor<any>).data.map((value) => op(left, value)), (right as Tensor<any>).shape);
    }
    /** Elementwise unary lift (`-t`, `non m`): `op` runs once per element, the shape is kept. */
    static map<R>(source: Tensor<any>, op: (value: any) => R): Tensor<R> {
        return new Tensor<R>(source.data.map((value) => op(value)), source.shape);
    }
    /**
     * `mask ✓ a ✗ b`: both arms are values already, the mask picks per element
     * over the broadcast shape; a scalar arm broadcasts.
     */
    static select<R>(mask: Tensor<boolean>, whenTrue: any, whenFalse: any): Tensor<R> {
        const paired = Tensor.lift<[boolean, any]>(mask, whenTrue, (flag, value) => [flag, value]);
        return Tensor.lift<R>(paired, whenFalse, (pick: [boolean, any], other: any) => (pick[0] ? pick[1] : other));
    }
    addita(other: Tensor<T>): Tensor<T> {
        return this.elementwise(other, (left, right) => left + right);
    }
    subtracta(other: Tensor<T>): Tensor<T> {
        return this.elementwise(other, (left, right) => left - right);
    }
    multiplicata(other: Tensor<T>): Tensor<T> {
        return this.elementwise(other, (left, right) => left * right);
    }
    /** Elementwise lower bound against a scalar or a broadcastable tensor (`t ⊔ b`). */
    maximus(bound: any): Tensor<T> {
        return Tensor.lift(this, bound, (value, other) => Math.max(value, other)) as unknown as Tensor<T>;
    }
    /** Elementwise upper bound against a scalar or a broadcastable tensor (`t ⊓ b`). */
    minimus(bound: any): Tensor<T> {
        return Tensor.lift(this, bound, (value, other) => Math.min(value, other)) as unknown as Tensor<T>;
    }
    summa(): T {
        return this.data.reduce((total: any, value: any) => total + value, 0) as T;
    }
    mean(): number {
        // The mean is sum / count: an empty source is 0 / 0, which is NaN.
        return this.data.reduce((total: any, value: any) => total + value, 0) / this.data.length;
    }
    /**
     * Matrix product. A rank-1 `other` is the GEMV promotion: it is read as a
     * `[K, 1]` column and the result is demoted back to rank 1. A receiver of
     * rank 3 or more is a batch of matrices that all multiply `other`: the
     * leading axes are kept. Cells accumulate exactly; `single` rounds each
     * result to single precision once, as an `f32` cell stores it.
     */
    matmul(other: Tensor<T>, single = false): Tensor<T> {
        const vector = other.shape.length === 1;
        if (this.shape.length < 2 || (other.shape.length !== 2 && !vector)) {
            throw raise("matmul requires rank-2 tensor", 70); // 70: ProgramLogic
        }
        const rank = this.shape.length;
        const lead = this.shape.slice(0, rank - 2);
        const k1 = this.shape[rank - 1];
        const m = Tensor.elementCount(this.shape) / k1;
        const [k2, n] = vector ? [other.shape[0], 1] : other.shape;
        if (k1 !== k2) {
            throw raise("matmul inner dimension mismatch", 70); // 70: ProgramLogic
        }
        const data = new Array(m * n).fill(0);
        for (let row = 0; row < m; row++) {
            const leftBase = row * k1;
            const outBase = row * n;
            for (let k = 0; k < k1; k++) {
                const left = this.data[leftBase + k] as any;
                const rightBase = k * n;
                for (let column = 0; column < n; column++) {
                    data[outBase + column] += left * (other.data[rightBase + column] as any);
                }
            }
        }
        if (single) {
            for (let i = 0; i < data.length; i++) {
                data[i] = Math.fround(data[i]);
            }
        }
        const rows = this.shape[rank - 2];
        return new Tensor<T>(data as T[], vector ? [...lead, rows] : [...lead, rows, n]);
    }
    /**
     * `gather`: rows of the receiver selected by a rank-1 id tensor, in id
     * order: `out[i] = row(ids[i])`. The result shape is `[n, ...rest]`; an
     * id outside the leading extent is the read's failure.
     */
    gather(ids: Tensor<T>): Tensor<T> {
        const count = Tensor.elementCount(ids.shape);
        const rest = this.shape.slice(1);
        const rowSize = Tensor.elementCount(rest);
        const rows = this.shape[0] ?? 0;
        const out = new Array<T>(count * rowSize);
        for (let i = 0; i < count; i++) {
            const id = Number(ids.data[i]);
            if (!Number.isInteger(id) || id < 0 || id >= rows) {
                throw raise("tensor gather index out of range", 70); // 70: ProgramLogic
            }
            for (let j = 0; j < rowSize; j++) {
                out[i * rowSize + j] = this.data[id * rowSize + j];
            }
        }
        return new Tensor<T>(out, [count, ...rest]);
    }
    /**
     * Bracket read with slot ranges: an axis is either a coordinate or a
     * `{ lo, hi, inclusive, step? }` descriptor (a missing step is 1). The
     * result keeps the ranged axes in order and drops the fixed ones; a
     * coordinate outside the shape traps like `accipe`.
     */
    slice(
        indices: Array<number | { lo: number; hi: number; inclusive: boolean; step?: number }>,
    ): Tensor<T> {
        const picks: number[][] = indices.map((spec, axis) => {
            if (spec !== null && typeof spec === "object") {
                const out: number[] = [];
                const stride = spec.step ?? 1;
                if (!(stride > 0)) throw raise("range step must be positive", 70); // 70: ProgramLogic (range step)
                const endExclusive = spec.inclusive ? spec.hi + 1 : spec.hi;
                if (!(spec.lo >= 0) || !(endExclusive >= spec.lo) || !(endExclusive <= this.shape[axis])) {
                    throw raise("tensor get invalid index", 70); // 70: ProgramLogic
                }
                for (let i = spec.lo; spec.inclusive ? i <= spec.hi : i < spec.hi; i += stride) {
                    out.push(i);
                }
                return out;
            }
            return [spec as number];
        });
        picks.forEach((list, axis) => list.forEach((i) => {
            if (!(i >= 0) || i >= this.shape[axis]) throw raise("tensor get invalid index", 70); // 70: ProgramLogic
        }));
        const rangedAxes = indices
            .map((spec, axis) => (spec !== null && typeof spec === "object" ? axis : -1))
            .filter((axis) => axis >= 0);
        const extents = rangedAxes.map((axis) => picks[axis].length);
        const count = extents.reduce((m, e) => m * e, 1);
        const data = new Array<T>(count);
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
            const offset = Tensor.offset(this.shape, coord);
            if (offset == null) throw raise("tensor get invalid index", 70); // 70: ProgramLogic
            data[n] = this.data[offset];
        }
        return new Tensor<T>(data, extents);
    }
    transpose(): Tensor<T> {
        if (this.shape.length <= 1) {
            return new Tensor<T>(this.data, this.shape);
        }
        if (this.shape.length !== 2) {
            throw raise("transpone requires rank-1 or rank-2 tensor", 70); // 70: ProgramLogic
        }
        const [rows, cols] = this.shape;
        const data = new Array(rows * cols);
        for (let col = 0; col < cols; col++) {
            for (let row = 0; row < rows; row++) {
                data[col * rows + row] = this.data[row * cols + col];
            }
        }
        return new Tensor<T>(data as T[], [cols, rows]);
    }
    private static requireFiniteSoftmax(value: number, label: string): void {
        if (!Number.isFinite(value)) {
            throw raise(`${label} non-finite input`, 70); // 70: ProgramLogic
        }
    }
    private static softmaxSlice(source: ArrayLike<unknown>, base: number, length: number, out: any[], outBase: number, label: string, single = false): void {
        const row = new Float64Array(length);
        let maxVal = -Infinity;
        for (let i = 0; i < length; i++) {
            const value = Number(source[base + i]);
            Tensor.requireFiniteSoftmax(value, label);
            if (value > maxVal) maxVal = value;
            row[i] = value;
        }
        let expSum = 0;
        for (let i = 0; i < length; i++) {
            const expVal = Math.exp(row[i] - maxVal);
            row[i] = expVal;
            expSum += expVal;
        }
        for (let i = 0; i < length; i++) {
            const prob = row[i] / expSum;
            out[outBase + i] = single ? Math.fround(prob) : prob;
        }
    }
    softmax(): Tensor<T> {
        if (this.data.length === 0 || this.shape.length === 0) {
            throw raise("softmax empty tensor", 70); // 70: ProgramLogic
        }
        const lastDim = this.shape[this.shape.length - 1];
        const batch = this.data.length / lastDim;
        const data = new Array(this.data.length);
        for (let b = 0; b < batch; b++) {
            const base = b * lastDim;
            Tensor.softmaxSlice(this.data, base, lastDim, data, base, "softmax");
        }
        return new Tensor<T>(data as T[], this.shape);
    }
    softmax_causal(single = false): Tensor<T> {
        const rank = this.shape.length;
        if (rank < 2 || rank > 4) {
            throw raise("softmax_causal requires a rank-2 to rank-4 tensor", 70); // 70: ProgramLogic
        }
        if (this.data.length === 0 || this.shape.some((d) => d <= 0)) {
            throw raise("softmax_causal requires positive dimensions", 70); // 70: ProgramLogic
        }
        const rows = this.shape[rank - 2];
        const cols = this.shape[rank - 1];
        const batch = this.data.length / (rows * cols);
        const data = new Array(this.data.length);
        for (let m = 0; m < batch; m++) {
            for (let r = 0; r < rows; r++) {
                const base = (m * rows + r) * cols;
                const visible = Math.min(r + 1, cols);
                Tensor.softmaxSlice(this.data, base, visible, data, base, "softmax_causal", single);
                for (let c = visible; c < cols; c++) {
                    data[base + c] = 0;
                }
            }
        }
        return new Tensor<T>(data as T[], this.shape);
    }
    gelu(single = false): Tensor<T> {
        const alpha = Math.sqrt(2.0 / Math.PI);
        const beta = 0.044715;
        const data = this.data.map((value: any) => {
            if (typeof value === "bigint") {
                throw raise("tensor gelu element type mismatch", 70); // 70: ProgramLogic
            }
            const x = Number(value);
            if (!Number.isFinite(x)) {
                throw raise("gelu non-finite input", 70); // 70: ProgramLogic
            }
            const cube = x * x * x;
            const y = 0.5 * x * (1.0 + Math.tanh(alpha * (x + beta * cube)));
            return (single ? Math.fround(y) : y) as T;
        });
        return new Tensor<T>(data, this.shape);
    }
    rms_norm(axis: number | bigint, epsilon: number, gamma: Tensor<T>, single = false): Tensor<T> {
        const rank = this.shape.length;
        if (rank < 1 || rank > 2) {
            throw raise("tensor rms_norm requires rank 1 or 2", 70); // 70: ProgramLogic
        }
        if (this.data.length === 0 || this.shape.some((d) => d <= 0)) {
            throw raise("tensor rms_norm requires non-empty tensor", 70); // 70: ProgramLogic
        }
        const axisNum = Number(axis);
        if (!Number.isInteger(axisNum) || axisNum < 0 || axisNum >= rank) {
            throw raise("tensor rms_norm axis out of range", 70); // 70: ProgramLogic
        }
        if (axisNum !== rank - 1) {
            throw raise("tensor rms_norm axis must be the last axis", 70); // 70: ProgramLogic
        }
        if (!Number.isFinite(epsilon) || epsilon < 0) {
            throw raise("tensor rms_norm invalid epsilon", 70); // 70: ProgramLogic
        }
        const normDim = this.shape[rank - 1];
        if (gamma.shape.length !== 1 || gamma.shape[0] !== normDim) {
            throw raise("tensor rms_norm gamma shape mismatch", 70); // 70: ProgramLogic
        }
        const gammaData = new Float64Array(normDim);
        for (let c = 0; c < normDim; c++) {
            const g = Number(gamma.data[c]);
            if (!Number.isFinite(g)) {
                throw raise("tensor rms_norm gamma non-finite", 70); // 70: ProgramLogic
            }
            gammaData[c] = g;
        }
        const batch = this.data.length / normDim;
        const out = new Array(this.data.length);
        for (let row = 0; row < batch; row++) {
            const base = row * normDim;
            let sumSq = 0;
            for (let c = 0; c < normDim; c++) {
                const v = Number(this.data[base + c]);
                if (!Number.isFinite(v)) {
                    throw raise("tensor rms_norm non-finite input", 70); // 70: ProgramLogic
                }
                sumSq += v * v;
            }
            const scale = 1.0 / Math.sqrt(sumSq / normDim + epsilon);
            for (let c = 0; c < normDim; c++) {
                const y = Number(this.data[base + c]) * scale * gammaData[c];
                out[base + c] = (single ? Math.fround(y) : y) as T;
            }
        }
        return new Tensor<T>(out, this.shape);
    }
    layer_norm(axis: number | bigint, epsilon: number, gamma?: Tensor<T>, beta?: Tensor<T>, single = false): Tensor<T> {
        if (!Number.isFinite(epsilon) || epsilon <= 0) {
            throw raise("tensor layer_norm invalid epsilon", 70); // 70: ProgramLogic
        }
        const rank = this.shape.length;
        if (rank < 1 || rank > 2) {
            throw raise("tensor layer_norm requires rank 1 or 2", 70); // 70: ProgramLogic
        }
        if (this.data.length === 0 || this.shape.some((d) => d <= 0)) {
            throw raise("tensor layer_norm requires non-empty tensor", 70); // 70: ProgramLogic
        }
        const axisNum = Number(axis);
        if (!Number.isInteger(axisNum) || axisNum < 0 || axisNum >= rank) {
            throw raise("tensor layer_norm axis out of range", 70); // 70: ProgramLogic
        }
        const normDim = this.shape[axisNum];
        const validateAffine = (param: Tensor<T> | undefined, name: string): Float64Array | undefined => {
            if (param === undefined) return undefined;
            if (param.shape.length !== 1 || param.shape[0] !== normDim) {
                throw raise(`tensor layer_norm ${name} shape mismatch`, 70); // 70: ProgramLogic
            }
            const values = new Float64Array(normDim);
            for (let i = 0; i < normDim; i++) {
                const v = Number(param.data[i]);
                if (!Number.isFinite(v)) {
                    throw raise(`tensor layer_norm ${name} non-finite`, 70); // 70: ProgramLogic
                }
                values[i] = v;
            }
            return values;
        };
        const gammaData = validateAffine(gamma, "gamma");
        const betaData = validateAffine(beta, "beta");
        const out = new Array(this.data.length);
        const outer = rank === 1 ? 1 : axisNum === 1 ? this.shape[0] : this.shape[1];
        const stride = rank === 1 || axisNum === 1 ? 1 : this.shape[1];
        const rowStep = rank === 1 || axisNum === 1 ? normDim : 1;
        for (let o = 0; o < outer; o++) {
            const base = o * rowStep;
            let sum = 0;
            for (let c = 0; c < normDim; c++) {
                const v = Number(this.data[base + c * stride]);
                if (!Number.isFinite(v)) {
                    throw raise("tensor layer_norm non-finite input", 70); // 70: ProgramLogic
                }
                sum += v;
            }
            const mean = sum / normDim;
            let sumSq = 0;
            for (let c = 0; c < normDim; c++) {
                const d = Number(this.data[base + c * stride]) - mean;
                sumSq += d * d;
            }
            const invStd = 1.0 / Math.sqrt(sumSq / normDim + epsilon);
            for (let c = 0; c < normDim; c++) {
                let y = (Number(this.data[base + c * stride]) - mean) * invStd;
                if (gammaData !== undefined) y *= gammaData[c];
                if (betaData !== undefined) y += betaData[c];
                out[base + c * stride] = (single ? Math.fround(y) : y) as T;
            }
        }
        return new Tensor<T>(out, this.shape);
    }
    cross_entropy(targets: Tensor<T>, single = false): number {
        const rank = this.shape.length;
        if (rank < 1 || rank > 2) {
            throw raise("tensor cross_entropy requires rank 1 or 2", 70); // 70: ProgramLogic
        }
        if (this.data.length === 0 || this.shape.some((d) => d <= 0)) {
            throw raise("tensor cross_entropy requires non-empty tensor", 70); // 70: ProgramLogic
        }
        if (this.shape.length !== targets.shape.length || this.shape.some((d, i) => d !== targets.shape[i])) {
            throw raise("tensor cross_entropy shape mismatch", 70); // 70: ProgramLogic
        }
        for (let i = 0; i < targets.data.length; i++) {
            const t = Number(targets.data[i]);
            if (!Number.isFinite(t) || t < 0 || t > 1) {
                throw raise("tensor cross_entropy invalid target", 70); // 70: ProgramLogic
            }
        }
        const lastDim = this.shape[rank - 1];
        const batch = this.data.length / lastDim;
        let totalLoss = 0;
        let unscaled = 0;
        for (let base = 0; base < this.data.length; base += lastDim) {
            let max = -Infinity;
            for (let c = 0; c < lastDim; c++) {
                const value = Number(this.data[base + c]);
                Tensor.requireFiniteSoftmax(value, "softmax");
                max = Math.max(max, value);
            }
            // Keep small tails when the largest probability is close to one:
            // leave one maximum out of the exponential sum and fold the rest
            // with log1p, so a confident row's loss is not rounded to zero.
            let tail = 0;
            let skippedMax = false;
            for (let c = 0; c < lastDim; c++) {
                const value = Number(this.data[base + c]);
                if (!skippedMax && value === max) {
                    skippedMax = true;
                } else {
                    tail += Math.exp(value - max);
                }
            }
            const logSum = Math.log1p(tail);
            for (let c = 0; c < lastDim; c++) {
                const target = Number(targets.data[base + c]);
                if (target !== 0) {
                    const value = Number(this.data[base + c]);
                    const distance = max - value;
                    if (!Number.isFinite(distance)) {
                        totalLoss += target * (max / batch) - target * (value / batch) + target * (logSum / batch);
                    } else {
                        // Accumulate before division to preserve subnormal tails,
                        // flushing before an intermediate sum overflows.
                        for (const term of [target * distance, target * logSum]) {
                            if (!Number.isFinite(unscaled + term) && Number.isFinite(term)) {
                                totalLoss += unscaled / batch;
                                unscaled = 0;
                            }
                            unscaled += term;
                        }
                    }
                }
            }
        }
        const loss = totalLoss + unscaled / batch;
        return single ? Math.fround(loss) : loss;
    }
    rope(_position: number | bigint, dim: number | bigint, table: Tensor<T>, single = false): Tensor<T> {
        return this.applyRope(dim, table, false, single);
    }
    rope_half(_position: number | bigint, dim: number | bigint, table: Tensor<T>, single = false): Tensor<T> {
        return this.applyRope(dim, table, true, single);
    }
    private applyRope(dim: number | bigint, table: Tensor<T>, rotateHalf: boolean, single: boolean): Tensor<T> {
        const rank = this.shape.length;
        if (rank < 1 || rank > 2) {
            throw raise("tensor rope requires rank 1 or 2", 70); // 70: ProgramLogic
        }
        const width = this.shape[rank - 1];
        const dimNum = Number(dim);
        if (!Number.isInteger(dimNum) || dimNum <= 0 || dimNum % 2 !== 0 || dimNum > width) {
            throw raise("tensor rope dimension must be positive, even, and within the last-axis extent", 70); // 70: ProgramLogic
        }
        const batch = this.data.length / width;
        if (batch === 0) {
            throw raise("tensor rope requires non-empty tensor", 70); // 70: ProgramLogic
        }
        const half = dimNum / 2;
        if (table.shape.length !== 3 || table.shape[0] !== batch || table.shape[1] !== half || table.shape[2] !== 3) {
            throw raise("tensor rope table shape does not match input rows and dimension", 70); // 70: ProgramLogic
        }
        const out = this.data.slice();
        for (let row = 0; row < batch; row++) {
            const base = row * width;
            for (let pair = 0; pair < half; pair++) {
                const tableBase = (row * half + pair) * 3;
                const cos = Number(table.data[tableBase + 1]);
                const sin = Number(table.data[tableBase + 2]);
                const left = rotateHalf ? pair : 2 * pair;
                const right = rotateHalf ? pair + half : 2 * pair + 1;
                const x0 = Number(out[base + left]);
                const x1 = Number(out[base + right]);
                const y0 = x0 * cos - x1 * sin;
                const y1 = x0 * sin + x1 * cos;
                out[base + left] = (single ? Math.fround(y0) : y0) as T;
                out[base + right] = (single ? Math.fround(y1) : y1) as T;
            }
        }
        return new Tensor<T>(out, this.shape);
    }
    /**
     * Elementwise `max(x, 0)` (`t.relu()`). Mirrors the runner's
     * `tensor_relu`: an integer or float cell clamps at zero, and a NaN float
     * becomes `0` (Rust's `f64::max` returns the non-NaN operand). A
     * non-numeric `bigint` cell is rejected, as the runner rejects it.
     */
    relu(): Tensor<T> {
        const data = this.data.map((value: any) => {
            if (typeof value === "bigint") {
                throw new Error("tensor relu element type mismatch"); // Internal invariant: fails natively because the typechecker guarantees the relu element type.
            }
            const numeric = Number(value);
            return (Number.isNaN(numeric) ? 0 : Math.max(numeric, 0)) as T;
        });
        return new Tensor<T>(data, this.shape);
    }
}
