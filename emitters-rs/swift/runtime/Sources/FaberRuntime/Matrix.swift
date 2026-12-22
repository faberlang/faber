/// A fixed-shape, row-major value carrier for register matrices on targets
/// without native SIMD matrix values. Swift arrays are copy-on-write, so both
/// assignment and cell updates retain Faber's value semantics.
public struct FaberMatrix<Element> {
    public private(set) var data: [Element]
    public let rows: Int
    public let cols: Int

    public init(data: [Element], rows: Int, cols: Int) {
        precondition(rows >= 0 && cols >= 0, "matrix dimensions must be non-negative")
        precondition(cols == 0 || rows <= Int.max / cols, "matrix element count overflow")
        precondition(data.count == rows * cols, "matrix data does not match dimensions")
        self.data = data
        self.rows = rows
        self.cols = cols
    }

    /// The default matrix value is the zero matrix.
    public static func zero(rows: Int, cols: Int) -> FaberMatrix<Element>
    where Element: AdditiveArithmetic {
        precondition(rows >= 0 && cols >= 0, "matrix dimensions must be non-negative")
        precondition(cols == 0 || rows <= Int.max / cols, "matrix element count overflow")
        return FaberMatrix(
            data: Array(repeating: .zero, count: rows * cols),
            rows: rows,
            cols: cols
        )
    }

    /// Read or replace a cell using the two-coordinate Faber matrix ABI.
    public subscript(_ indices: [Int]) -> Element {
        get {
            let offset = checkedOffset(indices)
            return data[offset]
        }
        set {
            let offset = checkedOffset(indices)
            data[offset] = newValue
        }
    }

    /// Number of cells in row-major storage.
    public func length() -> Int {
        rows * cols
    }

    /// Optional cell lookup; an invalid coordinate has no value.
    public func get(_ indices: [Int]) -> Element? {
        guard let offset = offset(indices) else { return nil }
        return data[offset]
    }

    /// Checked cell lookup used by the failable Faber `at` method.
    public func readElement(_ indices: [Int]) throws -> Element {
        guard let offset = offset(indices) else {
            throw FaberRuntimeError.error("matrix at: index out of range")
        }
        return data[offset]
    }

    /// Replace one cell. The coordinate validation precedes the mutation.
    public mutating func set(_ indices: [Int], _ value: Element) throws {
        guard let offset = offset(indices) else {
            throw FaberRuntimeError.error("matrix set: index out of range")
        }
        data[offset] = value
    }

    /// Elementwise addition over equal-shaped matrix values.
    public func added(_ other: FaberMatrix<Element>) -> FaberMatrix<Element>
    where Element: AdditiveArithmetic {
        precondition(rows == other.rows && cols == other.cols, "matrix addition shape mismatch")
        return FaberMatrix(
            data: zip(data, other.data).map { $0.0 + $0.1 },
            rows: rows,
            cols: cols
        )
    }

    private func checkedOffset(_ indices: [Int]) -> Int {
        guard let offset = offset(indices) else {
            preconditionFailure("matrix index out of range")
        }
        return offset
    }

    private func offset(_ indices: [Int]) -> Int? {
        guard indices.count == 2 else { return nil }
        let row = indices[0]
        let col = indices[1]
        guard row >= 0 && row < rows && col >= 0 && col < cols else { return nil }
        return row * cols + col
    }
}

extension FaberMatrix: Equatable where Element: Equatable {
    public static func == (lhs: FaberMatrix<Element>, rhs: FaberMatrix<Element>) -> Bool {
        lhs.rows == rhs.rows && lhs.cols == rhs.cols && lhs.data == rhs.data
    }
}

extension FaberMatrix: CustomStringConvertible {
    public var description: String {
        let rowStrings: [String] = (0..<rows).map { row in
            let cellStrings: [String] = (0..<cols).map { col in
                String(describing: data[row * cols + col])
            }
            return "[\(cellStrings.joined(separator: ", "))]"
        }
        return "[\(rowStrings.joined(separator: ", "))]"
    }
}
