import XCTest
import FaberRuntime

final class MatrixTests: XCTestCase {
    func testMatrixStoresRowMajorDataAndDimensions() {
        let matrix = FaberMatrix(data: [1, 2, 3, 4], rows: 2, cols: 2)

        XCTAssertEqual(matrix.data, [1, 2, 3, 4])
        XCTAssertEqual(matrix.rows, 2)
        XCTAssertEqual(matrix.cols, 2)
        XCTAssertEqual(matrix[[1, 0]], 3)
    }

    func testMatrixValuesCopyAndAddElementwise() {
        let original = FaberMatrix(data: [1, 2, 3, 4], rows: 2, cols: 2)
        var copy = original
        copy[[0, 1]] = 9

        let sum = original.added(copy)

        XCTAssertEqual(original.data, [1, 2, 3, 4])
        XCTAssertEqual(copy.data, [1, 9, 3, 4])
        XCTAssertEqual(sum.data, [2, 11, 6, 8])
        XCTAssertEqual(sum.rows, 2)
        XCTAssertEqual(sum.cols, 2)
    }

    func testZeroMatrixCarriesItsDeclaredShape() {
        let matrix = FaberMatrix<Int>.zero(rows: 2, cols: 3)

        XCTAssertEqual(matrix.data, [0, 0, 0, 0, 0, 0])
        XCTAssertEqual(matrix.rows, 2)
        XCTAssertEqual(matrix.cols, 3)
    }

    func testCheckedAccessAndStructuralEquality() throws {
        let matrix = FaberMatrix(data: [1, 2, 3, 4], rows: 2, cols: 2)

        XCTAssertEqual(matrix.get([1, 1]), 4)
        XCTAssertNil(matrix.get([2, 0]))
        XCTAssertEqual(try matrix.readElement([0, 1]), 2)
        XCTAssertEqual(matrix, FaberMatrix(data: [1, 2, 3, 4], rows: 2, cols: 2))
        XCTAssertNotEqual(matrix, FaberMatrix(data: [1, 2, 3, 4], rows: 1, cols: 4))
    }

    func testMatrixDescriptionIsNestedAndRowMajor() {
        let matrix = FaberMatrix(data: [1, 2, 3, 4, 5, 6], rows: 2, cols: 3)

        XCTAssertEqual(matrix.description, "[[1, 2, 3], [4, 5, 6]]")
    }
}
