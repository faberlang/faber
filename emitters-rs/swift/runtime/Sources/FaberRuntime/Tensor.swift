/// Shared, row-major tensor storage for generated Swift programs.
///
/// A tensor is a reference-type handle: assigning it shares the same backing
/// storage, and element writes are visible through every handle. Shape and
/// storage are exposed read-only; mutations go through checked element
/// operations so the two remain coherent.
public enum FaberTensorResult<Value> {
    case success(Value)
    case failure(String)
}

/// Runtime contract messages copied byte-for-byte from
/// `crates/radix-runtime-contract/src/tensor.rs` (`ERR_*` rows).
public enum FaberTensorErrorText {
    public static let accipeInvalidIndex = "tensor get invalid index"
    public static let pondeInvalidIndex = "tensor set invalid index"
    public static let negativeDimension = "tensor shape dimension must be non-negative"
    public static let elementCountOverflow = "tensor element count overflow"
    /// `trap.rs` `TENSOR_SHAPE_SCALAR_NEGATIVE`: a run-time shape extent is
    /// negative.
    public static let shapeScalarNegative = "tensor shape scalar is negative"
    /// `ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED`.
    public static let shapeHoleUnderdetermined =
        "tensor shape hole cannot be inferred uniquely from the available element count"
    public static let createInvalidShape = "tensor create invalid shape"
    public static let copyIntoShapeMismatch = "tensor copy into shape mismatch"
}

public final class FaberTensor<Element>: Sequence {
    /// Flat row-major elements. Callers may inspect the storage but mutations
    /// are performed through checked element writes.
    public private(set) var data: [Element]

    /// Extents in axis order. This is a snapshot of the supplied shape.
    public let shape: [Int]

    /// Create a dense row-major tensor from exactly one value per cell.
    public init(data: [Element], shape: [Int]) {
        let count = Self.elementCount(shape)
        precondition(data.count == count, "tensor construction element count does not match shape")
        self.data = data
        self.shape = shape
    }

    private init(uncheckedData data: [Element], shape: [Int]) {
        self.data = data
        self.shape = shape
    }

    /// Return an independent tensor handle with the same flat cells and shape.
    /// For value cells, Array's copy-on-write separates subsequent mutations.
    public func copied() -> FaberTensor<Element> {
        FaberTensor(uncheckedData: data, shape: shape)
    }

    /// Transform each flat row-major cell while preserving the tensor shape.
    public func mapCells<R>(_ f: (Element) throws -> R) rethrows -> FaberTensor<R> {
        let mapped = try data.map(f)
        return FaberTensor<R>(uncheckedData: mapped, shape: shape)
    }

    /// Transform corresponding cells of equally shaped tensors.
    public func zipCells<O, R>(
        _ other: FaberTensor<O>,
        _ f: (Element, O) throws -> R
    ) rethrows -> FaberTensor<R> {
        precondition(shape == other.shape, "tensor lift shapes \(shape) and \(other.shape) differ")
        let mapped = try zip(data, other.data).map { left, right in
            try f(left, right)
        }
        return FaberTensor<R>(uncheckedData: mapped, shape: shape)
    }

    /// Convert a flat lista into a tensor only when the shape accounts for
    /// every element. The failure text is shared with the runner's conversion
    /// route and remains catchable by generated `cape` handlers.
    public static func fromList(data: [Element], shape: [Int]) throws -> FaberTensor<Element> {
        let expected = elementCount(shape)
        guard data.count == expected else {
            throw FaberRuntimeError.error(
                "tensor conversion expected \(expected) elements, got \(data.count)"
            )
        }
        return FaberTensor(uncheckedData: data, shape: shape)
    }

    /// Convert a flat lista into a tensor while resolving exactly one shape
    /// hole (`nil` in `holedShape`). The hole is pinned only when the supplied
    /// element count determines an exact, unique non-negative extent; multiple
    /// holes and a zero known product stay ambiguous, including an empty
    /// buffer. Zero holes are also rejected. The failure texts are shared with
    /// the conversion route and remain catchable by generated `cape` handlers.
    public static func fromList(data: [Element], holedShape: [Int?]) throws -> FaberTensor<Element> {
        let resolved = try Self.resolveHoledShape(holedShape, elementCount: data.count)
        return try Self.fromList(data: data, shape: resolved)
    }

    /// Pin a shape's single hole (`nil`) from the element count, mirroring the
    /// Rust runtime's `infer_shape_hole` (`runtime/rust/src/tensor.rs`). A
    /// count the known product does not divide reaches the checked conversion
    /// route, which carries the count text.
    private static func resolveHoledShape(_ shape: [Int?], elementCount: Int) throws -> [Int] {
        if shape.compactMap({ $0 }).contains(where: { $0 < 0 }) {
            throw FaberRuntimeError.error(FaberTensorErrorText.shapeScalarNegative)
        }
        let holeAxes = shape.indices.filter { shape[$0] == nil }
        guard holeAxes.count == 1, let hole = holeAxes.first else {
            throw FaberRuntimeError.error(FaberTensorErrorText.shapeHoleUnderdetermined)
        }
        var knownProduct = 1
        for (axis, dimension) in shape.enumerated() where axis != hole {
            let (product, overflow) = knownProduct.multipliedReportingOverflow(by: dimension!)
            if overflow {
                throw FaberRuntimeError.error(FaberTensorErrorText.elementCountOverflow)
            }
            knownProduct = product
        }
        if knownProduct == 0 {
            throw FaberRuntimeError.error(FaberTensorErrorText.shapeHoleUnderdetermined)
        }
        var resolved = shape.map { $0 ?? 0 }
        // Dividing by a known product of at least one cannot exceed the
        // element count, so the inferred extent always fits `Int`.
        resolved[hole] = elementCount / knownProduct
        return resolved
    }

    /// An empty carrier for a known shape. Like the TypeScript carrier, this
    /// does not synthesize cells; `.crea` is the sized-literal initializer.
    public static func empty(_ shape: [Int] = []) -> FaberTensor<Element> {
        _ = Self.elementCount(shape)
        return FaberTensor<Element>(uncheckedData: [], shape: shape)
    }

    /// The element count implied by the shape (rank zero has one scalar cell).
    public func length() -> Int {
        Self.elementCount(shape)
    }

    /// Number of dimensions.
    public func rank() -> Int {
        shape.count
    }

    /// Construct a filled dense tensor for the sized tensor-literal form.
    public func created(_ value: Element, _ shape: [Int]) -> FaberTensor<Element> {
        let count = Self.elementCount(shape)
        return FaberTensor<Element>(uncheckedData: Array(repeating: value, count: count), shape: shape)
    }

    /// Return a fresh tensor of this shape with every cell set to `value`.
    public func filled(_ value: Element) -> FaberTensor<Element> {
        FaberTensor<Element>(uncheckedData: Array(repeating: value, count: data.count), shape: shape)
    }

    /// Fill this tensor's existing handle in place so aliases observe the write.
    public func fillInPlace(_ value: Element) {
        data = Array(repeating: value, count: data.count)
    }

    /// Sum one axis, preserving the order and extents of every other axis.
    /// The fold for each output cell walks the reduced axis from low to high,
    /// matching the scalar reduction order of the reference runtime.
    public func sum(axis: Int) -> FaberTensor<Element> where Element: AdditiveArithmetic {
        precondition(shape.indices.contains(axis), "tensor sum axis out of range")
        let resultShape = shape.enumerated().compactMap { index, extent in
            index == axis ? nil : extent
        }
        let resultCount = Self.elementCount(resultShape)
        var result = [Element](repeating: .zero, count: resultCount)
        var outputCoordinates = [Int](repeating: 0, count: resultShape.count)
        var inputCoordinates = [Int](repeating: 0, count: shape.count)

        for outputOffset in 0..<resultCount {
            var remainder = outputOffset
            for resultAxis in resultShape.indices.reversed() {
                let extent = resultShape[resultAxis]
                outputCoordinates[resultAxis] = remainder % extent
                remainder /= extent
            }
            var resultAxis = 0
            for inputAxis in shape.indices where inputAxis != axis {
                inputCoordinates[inputAxis] = outputCoordinates[resultAxis]
                resultAxis += 1
            }
            var total = Element.zero
            for reducedIndex in 0..<shape[axis] {
                inputCoordinates[axis] = reducedIndex
                let inputOffset = Self.offset(shape: shape, indices: inputCoordinates)!
                total += data[inputOffset]
            }
            result[outputOffset] = total
        }
        return FaberTensor(uncheckedData: result, shape: resultShape)
    }

    /// Fold one axis with caller-supplied seed, term and combine closures.
    ///
    /// `initial` seeds every output bucket, so an empty reduced axis yields the
    /// seed for that bucket. The fold walks the reduced axis from low to high,
    /// matching the scalar reduction order of the reference runtime.
    public func reduceAxis<R>(
        axis: Int,
        initial: R,
        term: (Element) throws -> R,
        combine: (R, R) -> R
    ) rethrows -> FaberTensor<R> {
        precondition(shape.indices.contains(axis), "tensor reduce axis out of range")
        let resultShape = shape.enumerated().compactMap { index, extent in
            index == axis ? nil : extent
        }
        let resultCount = Self.elementCount(resultShape)
        var result = [R](repeating: initial, count: resultCount)
        var outputCoordinates = [Int](repeating: 0, count: resultShape.count)
        var inputCoordinates = [Int](repeating: 0, count: shape.count)

        for outputOffset in 0..<resultCount {
            var remainder = outputOffset
            for resultAxis in resultShape.indices.reversed() {
                let extent = resultShape[resultAxis]
                outputCoordinates[resultAxis] = remainder % extent
                remainder /= extent
            }
            var resultAxis = 0
            for inputAxis in shape.indices where inputAxis != axis {
                inputCoordinates[inputAxis] = outputCoordinates[resultAxis]
                resultAxis += 1
            }
            var total = initial
            for reducedIndex in 0..<shape[axis] {
                inputCoordinates[axis] = reducedIndex
                let inputOffset = Self.offset(shape: shape, indices: inputCoordinates)!
                total = combine(total, try term(data[inputOffset]))
            }
            result[outputOffset] = total
        }
        return FaberTensor<R>(uncheckedData: result, shape: resultShape)
    }

    /// Materialize the rank-2 transpose as a dense row-major tensor.
    ///
    /// Each output cell `[column, row]` receives input cell `[row, column]`;
    /// the source handle and its backing values are left unchanged.
    public func transposed() -> FaberTensor<Element> {
        precondition(shape.count == 2, "tensor transpose requires rank two")
        let rows = shape[0]
        let columns = shape[1]
        var values: [Element] = []
        values.reserveCapacity(data.count)
        for column in 0..<columns {
            for row in 0..<rows {
                values.append(data[row * columns + column])
            }
        }
        return FaberTensor<Element>(data: values, shape: [columns, rows])
    }

    /// Multiply two rank-2 tensors in row-major order.
    ///
    /// The type checker proves rank and inner-dimension compatibility for the
    /// emitted Faber `·` operation; the runtime preconditions keep a malformed
    /// direct call from indexing either flat buffer incorrectly.
    public func matrixProduct(_ other: FaberTensor<Element>) -> FaberTensor<Element>
    where Element: Numeric {
        precondition(
            shape.count == 2 && other.shape.count == 2 && shape[1] == other.shape[0],
            "tensor matrix product shape mismatch"
        )
        let rows = shape[0]
        let inner = shape[1]
        let columns = other.shape[1]
        // Accumulate f32 dot products in Double and round once at the output cell.
        if Element.self == Float.self, let lhs = data as? [Float], let rhs = other.data as? [Float] {
            var values: [Float] = []
            values.reserveCapacity(rows * columns)
            for row in 0..<rows {
                for column in 0..<columns {
                    var total = 0.0
                    for index in 0..<inner {
                        total += Double(lhs[row * inner + index]) * Double(rhs[index * columns + column])
                    }
                    values.append(Float(total))
                }
            }
            return FaberTensor<Element>(data: values as! [Element], shape: [rows, columns])
        }
        var values: [Element] = []
        values.reserveCapacity(rows * columns)
        for row in 0..<rows {
            for column in 0..<columns {
                var total = Element.zero
                for index in 0..<inner {
                    total += data[row * inner + index] * other.data[index * columns + column]
                }
                values.append(total)
            }
        }
        return FaberTensor<Element>(data: values, shape: [rows, columns])
    }

    /// Checked element read using a full coordinate list.
    public func readElementChecked(_ indices: [Int]) -> FaberTensorResult<Element> {
        guard let offset = Self.offset(shape: shape, indices: indices), data.indices.contains(offset) else {
            return .failure(FaberTensorErrorText.accipeInvalidIndex)
        }
        return .success(data[offset])
    }

    /// Checked element write using a full coordinate list.
    public func writeElementChecked(_ indices: [Int], _ value: Element) -> FaberTensorResult<Void> {
        guard let offset = Self.offset(shape: shape, indices: indices), data.indices.contains(offset) else {
            return .failure(FaberTensorErrorText.pondeInvalidIndex)
        }
        data[offset] = value
        return .success(())
    }

    /// Copy the source's cells into this tensor without replacing this handle
    /// or its allocation. A local snapshot also makes self-copy and aliased
    /// source/destination handles safe under Swift Array's copy-on-write rules.
    public func writeValues(_ source: FaberTensor<Element>) -> FaberTensorResult<Void> {
        guard shape == source.shape else {
            return .failure(FaberTensorErrorText.copyIntoShapeMismatch)
        }
        let values = source.data
        data = values
        return .success(())
    }

    /// Checked read as a throwing operation so generated `cape` handlers and
    /// failable functions receive the same runtime error as other Swift reads.
    public func readElement(_ indices: [Int]) throws -> Element {
        switch readElementChecked(indices) {
        case .success(let value):
            return value
        case .failure(let message):
            throw FaberRuntimeError.error(message)
        }
    }

    /// Checked write as a throwing operation. The element is unchanged when
    /// the coordinate list is invalid.
    public func writeElement(_ indices: [Int], _ value: Element) throws {
        switch writeElementChecked(indices, value) {
        case .success:
            return
        case .failure(let message):
            throw FaberRuntimeError.error(message)
        }
    }

    /// Flat row-major iteration, with no coordinate tuple added to each value.
    public func makeIterator() -> IndexingIterator<[Element]> {
        data.makeIterator()
    }

    private static func elementCount(_ shape: [Int]) -> Int {
        var count = 1
        for dimension in shape {
            guard dimension >= 0 else {
                preconditionFailure(FaberTensorErrorText.negativeDimension)
            }
            let (next, overflow) = count.multipliedReportingOverflow(by: dimension)
            guard !overflow else {
                preconditionFailure(FaberTensorErrorText.elementCountOverflow)
            }
            count = next
        }
        return count
    }

    private static func offset(shape: [Int], indices: [Int]) -> Int? {
        guard shape.count == indices.count else { return nil }
        var result = 0
        var stride = 1
        for axis in shape.indices.reversed() {
            let index = indices[axis]
            let dimension = shape[axis]
            guard index >= 0, index < dimension else { return nil }
            let (term, multiplyOverflow) = index.multipliedReportingOverflow(by: stride)
            guard !multiplyOverflow else { return nil }
            let (next, addOverflow) = result.addingReportingOverflow(term)
            guard !addOverflow else { return nil }
            result = next
            let (nextStride, strideOverflow) = stride.multipliedReportingOverflow(by: dimension)
            guard !strideOverflow else { return nil }
            stride = nextStride
        }
        return result
    }
}

public extension FaberTensor {
    /// Compare shape and row-major cells using the scalar equality operation
    /// selected by the generated Faber expression.
    func elementsEqual(_ other: FaberTensor<Element>, by areEquivalent: (Element, Element) -> Bool) -> Bool {
        guard shape == other.shape, data.count == other.data.count else { return false }
        return zip(data, other.data).allSatisfy(areEquivalent)
    }
}
