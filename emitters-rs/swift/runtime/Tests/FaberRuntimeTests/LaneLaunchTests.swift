import Dispatch
import XCTest
import FaberRuntime

final class LaneLaunchTests: XCTestCase {
    private struct LaneFailure: Error, Equatable {
        let lane: Int
    }

    private func entries<Value: Sendable>(
        in chunks: [FaberLaneWrites<Value>],
        buffer: UInt64
    ) -> [FaberLaneWrites<Value>.Entry] {
        chunks.flatMap { $0.entries(for: buffer) }
    }

    func testChunkCountsAndBalancedContiguousRanges() {
        XCTAssertEqual(chunkCount(lanes: 0, workers: 8), 0)
        XCTAssertEqual(chunkCount(lanes: 3, workers: 8), 3)
        XCTAssertEqual(chunkCount(lanes: 100, workers: 2), 8)
        XCTAssertEqual(
            chunkRanges(lanes: 17, workers: 2),
            [0..<3, 3..<5, 5..<7, 7..<9, 9..<11, 11..<13, 13..<15, 15..<17]
        )

        let ranges = chunkRanges(lanes: 37, workers: 3)
        XCTAssertEqual(ranges.first?.lowerBound, 0)
        XCTAssertEqual(ranges.last?.upperBound, 37)
        for index in 1..<ranges.count {
            XCTAssertEqual(ranges[index - 1].upperBound, ranges[index].lowerBound)
            XCTAssertLessThanOrEqual(ranges[index - 1].count, ranges[index].count + 1)
        }
    }

    func testResultsMatchAtOneTwoThreeSevenAndEightWorkers() throws {
        var reference: [Int]?
        for workers in [1, 2, 3, 7, 8] {
            let chunks = try FaberLaneLaunch.run(lanes: 32, workers: workers) { lane, writes in
                writes.append(buffer: 7, index: lane, value: UInt8(lane))
            }
            let output = entries(in: chunks, buffer: 7).map { Int($0.value) }
            if let reference {
                XCTAssertEqual(output, reference)
            } else {
                reference = output
            }
        }
        XCTAssertEqual(reference, Array(0..<32))
    }

    func testReadValuesComeFromTheLaunchStartSnapshot() throws {
        let snapshot = [3, 5, 8, 13]
        let chunks = try FaberLaneLaunch.run(lanes: 4, workers: 3) { lane, writes in
            writes.append(buffer: 1, index: lane, value: snapshot[lane])
        }

        let observed = entries(in: chunks, buffer: 1).map(\.value)
        XCTAssertEqual(observed, snapshot)
        XCTAssertEqual(snapshot, [3, 5, 8, 13])
    }

    func testCrossChunkOverlapUsesDeviceErrorText() {
        do {
            _ = try FaberLaneLaunch.run(lanes: 4, workers: 1) { _, writes in
                writes.append(buffer: 7, index: 0, value: UInt32(1))
            }
            XCTFail("expected cross-chunk overlap")
        } catch let error as FaberLaneLaunchError<UInt32> {
            guard case .overlap(let message) = error else {
                return XCTFail("expected overlap error")
            }
            XCTAssertEqual(
                message,
                "buffer 7: chunks 0 and 1 both write bytes 0..4 (lanes must write disjoint ranges)"
            )
        } catch {
            XCTFail("unexpected error: \(error)")
        }
    }

    func testFaultKeepsOnlyThePrefixThroughTheLowestFaultingChunk() {
        let laterFault = DispatchSemaphore(value: 0)
        do {
            _ = try FaberLaneLaunch.run(lanes: 12, workers: 2) { lane, writes in
                writes.append(buffer: 2, index: lane, value: lane)
                if lane == 9 {
                    laterFault.signal()
                    throw LaneFailure(lane: lane)
                }
                if lane == 2 {
                    guard laterFault.wait(timeout: .now() + .seconds(5)) == .success else {
                        throw LaneFailure(lane: -1)
                    }
                    throw LaneFailure(lane: lane)
                }
            }
            XCTFail("expected lane fault")
        } catch let error as FaberLaneLaunchError<Int> {
            guard case .fault(let lane, let underlying, let writes) = error else {
                return XCTFail("expected fault error")
            }
            XCTAssertEqual(lane, 2)
            XCTAssertEqual((underlying as? LaneFailure)?.lane, 2)
            XCTAssertEqual(entries(in: writes, buffer: 2).map(\.index), [0, 1, 2])
        } catch {
            XCTFail("unexpected error: \(error)")
        }
    }

    func testOverlapChecksAreScopedToEachBuffer() throws {
        let chunks = try FaberLaneLaunch.run(lanes: 4, workers: 1) { lane, writes in
            writes.append(buffer: UInt64(lane), index: 0, value: UInt8(lane))
        }

        XCTAssertEqual(chunks.count, 4)
    }

    func testOverlappingWritesWithinOneChunkAreAllowed() throws {
        let chunks = try FaberLaneLaunch.run(lanes: 8, workers: 1) { lane, writes in
            let index = lane / 2
            writes.append(buffer: 7, index: index, value: UInt8(lane))
            writes.append(buffer: 7, index: index, value: UInt8(lane))
        }

        XCTAssertEqual(chunks.count, 4)
        XCTAssertEqual(chunks.map { $0.entries(for: 7).count }, [4, 4, 4, 4])
    }
}
