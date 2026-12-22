import XCTest
import FaberRuntime

final class TensorTests: XCTestCase {
    func testTransposeMaterializesRowMajorShapeAndValues() {
        let source = FaberTensor(data: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape: [2, 3])

        let result = source.transposed()

        XCTAssertEqual(result.shape, [3, 2])
        XCTAssertEqual(result.data, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
        XCTAssertEqual(source.shape, [2, 3])
        XCTAssertEqual(source.data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    }

    func testMatrixProductUsesRowMajorCoordinates() {
        let left = FaberTensor(data: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape: [2, 3])
        let right = FaberTensor(data: [1.0, 4.0, 2.0, 5.0, 3.0, 6.0], shape: [3, 2])

        let result = left.matrixProduct(right)

        XCTAssertEqual(result.shape, [2, 2])
        XCTAssertEqual(result.data, [14.0, 32.0, 32.0, 77.0])
    }

    func testFloatMatrixProductAccumulatesInDoubleAndRoundsOnce() {
        let left = FaberTensor<Float>(data: [16_777_216.0, 1.0, -16_777_216.0], shape: [1, 3])
        let right = FaberTensor<Float>(data: [1.0, 1.0, 1.0], shape: [3, 1])

        let result = left.matrixProduct(right)

        XCTAssertEqual(result.shape, [1, 1])
        XCTAssertEqual(result.data, [1.0])
    }

    func testReduceAxisFoldsEachOutputBucketOverTheReducedAxis() {
        let source = FaberTensor(data: [1, 2, 3, 4, 5, 6], shape: [2, 3])

        let rows = source.reduceAxis(
            axis: 1,
            initial: 0,
            term: { $0 },
            combine: { $0 + $1 }
        )
        let columns = source.reduceAxis(
            axis: 0,
            initial: 0,
            term: { $0 },
            combine: { $0 + $1 }
        )

        XCTAssertEqual(rows.shape, [2])
        XCTAssertEqual(rows.data, [6, 15])
        XCTAssertEqual(columns.shape, [3])
        XCTAssertEqual(columns.data, [5, 7, 9])
    }

    func testReduceAxisSeedsEveryEmptyBucketWithTheInitialValue() {
        let source = FaberTensor<Int32>(data: [], shape: [0, 5])

        let columns = source.reduceAxis(
            axis: 0,
            initial: 7,
            term: { $0 },
            combine: { $0 + $1 }
        )

        XCTAssertEqual(columns.shape, [5])
        XCTAssertEqual(columns.data, [7, 7, 7, 7, 7])
    }

    func testReduceAxisKeepsAWideIntegerAccumulator() {
        guard #available(macOS 15.0, *) else { return }
        let source = FaberTensor<Int64>(data: [Int64.max, Int64.max], shape: [2])

        let total = source.reduceAxis(
            axis: 0,
            initial: Int128(0),
            term: { Int128($0) },
            combine: { $0 + $1 }
        )

        XCTAssertEqual(total.shape, [])
        XCTAssertEqual(total.data, [Int128(Int64.max) + Int128(Int64.max)])
    }

    func testReduceAxisSeedsExtremaAndLeavesNaNInTheFold() {
        let values = FaberTensor<Float>(data: [3, -1, 2], shape: [3])
        let high = values.reduceAxis(
            axis: 0,
            initial: -Float.infinity,
            term: { $0 },
            combine: { $0 > $1 ? $0 : $1 }
        )
        XCTAssertEqual(high.data, [3])

        let withNaN = FaberTensor<Float>(data: [1, .nan, 2], shape: [3])
        let folded = withNaN.reduceAxis(
            axis: 0,
            initial: -Float.infinity,
            term: { $0 },
            combine: { ($0.isNaN || $1.isNaN) ? $0 + $1 : ($0 > $1 ? $0 : $1) }
        )
        XCTAssertTrue(folded.data[0].isNaN)
    }

    func testFilledReturnsFreshSameShapeTensorWithoutChangingSource() {
        let source = FaberTensor(data: [1.0, 2.0, 3.0], shape: [1, 3])
        let alias = source

        let filled = source.filled(7.0)

        XCTAssertEqual(filled.shape, [1, 3])
        XCTAssertEqual(filled.data, [7.0, 7.0, 7.0])
        XCTAssertFalse(filled === source)
        XCTAssertEqual(source.data, [1.0, 2.0, 3.0])
        XCTAssertEqual(alias.data, [1.0, 2.0, 3.0])
    }

    func testRepleFillsTheExistingHandleForAliases() {
        let target = FaberTensor(data: [1.0, 2.0, 3.0], shape: [3])
        let alias = target

        target.fillInPlace(9.0)

        XCTAssertTrue(target === alias)
        XCTAssertEqual(alias.data, [9.0, 9.0, 9.0])
    }

    func testMapAndZipCellsPreserveShapeAndTransformValues() {
        let left = FaberTensor(data: [1, 2, 3], shape: [3])
        let right = FaberTensor(data: [10.0, 20.0, 30.0], shape: [3])

        let mapped = left.mapCells { $0 * 2 }
        let zipped = left.zipCells(right) { Double($0) + $1 }

        XCTAssertEqual(mapped.data, [2, 4, 6])
        XCTAssertEqual(mapped.shape, [3])
        XCTAssertEqual(zipped.data, [11.0, 22.0, 33.0])
        XCTAssertEqual(zipped.shape, [3])
    }

    func testMapAndZipCellsSupportEmptyTensors() {
        let left = FaberTensor<Int>.empty([0])
        let right = FaberTensor<Double>.empty([0])

        XCTAssertEqual(left.mapCells { String($0) }.data, [])
        let zipped = left.zipCells(right) { Double($0) + $1 }
        XCTAssertEqual(zipped.data, [])
        XCTAssertEqual(zipped.shape, [0])
    }

    func testWriteValuesUpdatesSharedStorageWithoutRebindingAliases() {
        let target = FaberTensor(data: [1.0, 2.0], shape: [2])
        let alias = target
        let source = FaberTensor(data: [5.0, 6.0], shape: [2])

        switch target.writeValues(source) {
        case .success:
            XCTAssertEqual(alias.data, [5.0, 6.0])
            XCTAssertTrue(target === alias)
        case .failure(let message):
            XCTFail("copy failed: \(message)")
        }
    }

    func testWriteValuesRejectsShapeMismatchWithoutChangingTarget() {
        let target = FaberTensor(data: [1.0, 2.0], shape: [2])
        let source = FaberTensor(data: [5.0, 6.0, 7.0], shape: [3])

        switch target.writeValues(source) {
        case .success:
            XCTFail("copy unexpectedly accepted different shapes")
        case .failure(let message):
            XCTAssertEqual(message, "tensor copy into shape mismatch")
            XCTAssertEqual(target.data, [1.0, 2.0])
        }
    }

    func testFromListHoledShapeInfersOneExactHole() {
        let result = try? FaberTensor<Int>.fromList(data: [0, 1, 2, 3, 4, 5], holedShape: [2, nil])

        XCTAssertEqual(result?.shape, [2, 3])
        XCTAssertEqual(result?.data, [0, 1, 2, 3, 4, 5])
    }

    func testFromListHoledShapeResolvesWhenTheHoleLeadsTheShape() {
        let result = try? FaberTensor<Int>.fromList(data: [0, 1, 2, 3], holedShape: [nil, 2])

        XCTAssertEqual(result?.shape, [2, 2])
        XCTAssertEqual(result?.data, [0, 1, 2, 3])
    }

    func testFromListHoledShapeWithNoHoleIsUnderdetermined() {
        var message: String?
        do {
            _ = try FaberTensor<Int>.fromList(data: [1, 2, 3, 4], holedShape: [2, 2])
            XCTFail("a fully known shape has no hole to infer")
        } catch {
            message = FaberRuntimeError.message(from: error)
        }
        XCTAssertEqual(message, "tensor shape hole cannot be inferred uniquely from the available element count")
    }

    func testFromListHoledShapeRejectsAmbiguousHolesAndZeroKnownProduct() {
        var message: String?
        do {
            _ = try FaberTensor<Int>.fromList(data: [1, 2, 3, 4], holedShape: [nil, nil])
            XCTFail("two holes are underdetermined")
        } catch {
            message = FaberRuntimeError.message(from: error)
        }
        XCTAssertEqual(
            message,
            "tensor shape hole cannot be inferred uniquely from the available element count"
        )

        message = nil
        do {
            _ = try FaberTensor<Int>.fromList(data: [], holedShape: [0, nil])
            XCTFail("a zero known product is underdetermined, including an empty buffer")
        } catch {
            message = FaberRuntimeError.message(from: error)
        }
        XCTAssertEqual(
            message,
            "tensor shape hole cannot be inferred uniquely from the available element count"
        )
    }

    func testFromListHoledShapeRejectsIndivisibleCountAndNegativeExtent() {
        var message: String?
        do {
            _ = try FaberTensor<Int>.fromList(data: [1, 2, 3, 4, 5, 6], holedShape: [4, nil])
            XCTFail("a count the known product does not divide must fail")
        } catch {
            message = FaberRuntimeError.message(from: error)
        }
        XCTAssertEqual(message, "tensor conversion expected 4 elements, got 6")

        message = nil
        do {
            _ = try FaberTensor<Int>.fromList(data: [1, 2], holedShape: [-1, nil])
            XCTFail("a negative known extent must fail")
        } catch {
            message = FaberRuntimeError.message(from: error)
        }
        XCTAssertEqual(message, "tensor shape scalar is negative")
    }

    func testEmptyInnerDimensionIntMatrixProductDoesNotUseFloatBranch() {
        let left = FaberTensor<Int>(data: [], shape: [1, 0])
        let right = FaberTensor<Int>(data: [], shape: [0, 1])

        let product = left.matrixProduct(right)

        XCTAssertEqual(product.shape, [1, 1])
        XCTAssertEqual(product.data, [0])
    }
}
