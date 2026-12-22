import Dispatch
import Foundation

/// Typed writes produced by one chunk, grouped by destination buffer.
public struct FaberLaneWrites<Value: Sendable>: Sendable {
    /// One flat row-major element write.
    public struct Entry: Sendable {
        public let index: Int
        public let value: Value
    }

    private var storage: [UInt64: [Entry]] = [:]

    /// Destination buffers represented in this log, in stable identity order.
    public var buffers: [UInt64] {
        storage.keys.sorted()
    }

    /// Writes for one destination buffer, in the order the chunk produced them.
    public func entries(for buffer: UInt64) -> [Entry] {
        storage[buffer] ?? []
    }

    /// Append a write to the chunk-local log without mutating the destination.
    public mutating func append(buffer: UInt64, index: Int, value: Value) {
        precondition(index >= 0, "lane write index must be non-negative")
        storage[buffer, default: []].append(Entry(index: index, value: value))
    }
}

/// Faults retain the launch-order prefix logs; overlaps publish no logs.
public enum FaberLaneLaunchError<Value: Sendable>: Error {
    case fault(lane: Int, error: any Error, writes: [FaberLaneWrites<Value>])
    case overlap(message: String)
}

/// Number of contiguous chunks selected for a lane region.
public func chunkCount(lanes: Int, workers: Int) -> Int {
    precondition(lanes >= 0, "lane count must be non-negative")
    let workerCount = max(workers, 1)
    let (limit, overflow) = workerCount.multipliedReportingOverflow(by: 4)
    return min(lanes, overflow ? Int.max : limit)
}

/// Contiguous balanced chunk ranges in row-major linear lane order.
public func chunkRanges(lanes: Int, workers: Int) -> [Range<Int>] {
    let count = chunkCount(lanes: lanes, workers: workers)
    guard count > 0 else { return [] }

    let base = lanes / count
    let extra = lanes % count
    return (0..<count).map { chunk in
        let start = chunk * base + min(chunk, extra)
        let length = base + (chunk < extra ? 1 : 0)
        return start..<(start + length)
    }
}

/// Concurrent execution of row-major lanes over deterministic contiguous chunks.
public enum FaberLaneLaunch {
    /// Run each lane once, with one private typed write log per chunk.
    ///
    /// The closure is invoked in lane order within each chunk. A thrown error
    /// stops that chunk; after all worker slots join, the lowest faulting chunk
    /// and all lower chunk logs are returned in the fault. Otherwise writes in
    /// different chunks must not overlap in byte ranges for the same buffer.
    /// Returned logs are ordered by chunk and are not published to a destination
    /// by this executor.
    public static func run<Value: Sendable>(
        lanes: Int,
        workers: Int,
        body: @escaping @Sendable (Int, inout FaberLaneWrites<Value>) throws -> Void
    ) throws -> [FaberLaneWrites<Value>] {
        let ranges = chunkRanges(lanes: lanes, workers: workers)
        guard !ranges.isEmpty else { return [] }

        let state = FaberLaneLaunchState<Value>(chunkCount: ranges.count)
        DispatchQueue.concurrentPerform(iterations: max(workers, 1)) { _ in
            while let chunkIndex = state.claimChunk() {
                var writes = FaberLaneWrites<Value>()
                var fault: FaberLaneFault?
                for lane in ranges[chunkIndex] {
                    do {
                        try body(lane, &writes)
                    } catch {
                        fault = FaberLaneFault(lane: lane, error: error)
                        break
                    }
                }
                state.record(
                    FaberLaneChunkResult(writes: writes, fault: fault),
                    at: chunkIndex
                )
            }
        }

        let chunks = state.completedChunks()
        if let faultChunk = chunks.firstIndex(where: { $0.fault != nil }),
           let fault = chunks[faultChunk].fault {
            let prefix = chunks.prefix(through: faultChunk).map(\.writes)
            throw FaberLaneLaunchError<Value>.fault(
                lane: fault.lane,
                error: fault.error,
                writes: prefix
            )
        }

        if let overlap = firstOverlap(in: chunks.map(\.writes), elementSize: MemoryLayout<Value>.size) {
            let (buffer, start, end, firstChunk, secondChunk) = overlap
            throw FaberLaneLaunchError<Value>.overlap(
                message: "buffer \(buffer): chunks \(firstChunk) and \(secondChunk) both write bytes \(start)..\(end) (lanes must write disjoint ranges)"
            )
        }
        return chunks.map(\.writes)
    }
}

private struct FaberLaneFault {
    let lane: Int
    let error: any Error
}

private struct FaberLaneChunkResult<Value: Sendable> {
    let writes: FaberLaneWrites<Value>
    let fault: FaberLaneFault?
}

/// NSLock makes both work assignment and result publication atomic; the
/// concurrentPerform join makes the completed slots visible to the caller.
private final class FaberLaneLaunchState<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var nextChunk = 0
    private var chunks: [FaberLaneChunkResult<Value>?]

    init(chunkCount: Int) {
        chunks = Array(repeating: nil, count: chunkCount)
    }

    func claimChunk() -> Int? {
        lock.lock()
        defer { lock.unlock() }
        guard nextChunk < chunks.count else { return nil }
        let claimed = nextChunk
        nextChunk += 1
        return claimed
    }

    func record(_ result: FaberLaneChunkResult<Value>, at index: Int) {
        lock.lock()
        defer { lock.unlock() }
        chunks[index] = result
    }

    func completedChunks() -> [FaberLaneChunkResult<Value>] {
        lock.lock()
        defer { lock.unlock() }
        return chunks.map { result in
            guard let result else {
                preconditionFailure("lane worker joined before completing every chunk")
            }
            return result
        }
    }
}

private struct FaberLaneInterval {
    var start: Int
    var end: Int
    let chunk: Int
}

/// Find the first cross-chunk overlap by buffer and byte-range ordering.
private func firstOverlap<Value: Sendable>(
    in chunks: [FaberLaneWrites<Value>],
    elementSize: Int
) -> (UInt64, Int, Int, Int, Int)? {
    var byBuffer: [UInt64: [FaberLaneInterval]] = [:]

    for (chunkIndex, writes) in chunks.enumerated() {
        var own: [UInt64: [(start: Int, end: Int)]] = [:]
        for buffer in writes.buffers {
            for entry in writes.entries(for: buffer) {
                let start = saturatedProduct(entry.index, elementSize)
                let end = saturatedSum(start, elementSize)
                if start < end {
                    own[buffer, default: []].append((start, end))
                }
            }
        }

        for (buffer, rawIntervals) in own {
            var intervals = rawIntervals
            intervals.sort {
                if $0.start != $1.start { return $0.start < $1.start }
                return $0.end < $1.end
            }
            var merged: [(start: Int, end: Int)] = []
            for interval in intervals {
                if let last = merged.last, interval.start <= last.end {
                    merged[merged.count - 1].end = max(last.end, interval.end)
                } else {
                    merged.append(interval)
                }
            }
            byBuffer[buffer, default: []].append(contentsOf: merged.map {
                FaberLaneInterval(start: $0.start, end: $0.end, chunk: chunkIndex)
            })
        }
    }

    for buffer in byBuffer.keys.sorted() {
        var intervals = byBuffer[buffer] ?? []
        intervals.sort {
            if $0.start != $1.start { return $0.start < $1.start }
            if $0.end != $1.end { return $0.end < $1.end }
            return $0.chunk < $1.chunk
        }
        var reach: FaberLaneInterval?
        for interval in intervals {
            if let held = reach {
                if interval.start < held.end, interval.chunk != held.chunk {
                    return (
                        buffer,
                        interval.start,
                        min(interval.end, held.end),
                        held.chunk,
                        interval.chunk
                    )
                }
                if interval.end > held.end { reach = interval }
            } else {
                reach = interval
            }
        }
    }
    return nil
}

private func saturatedProduct(_ lhs: Int, _ rhs: Int) -> Int {
    let (result, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    return overflow ? Int.max : result
}

private func saturatedSum(_ lhs: Int, _ rhs: Int) -> Int {
    let (result, overflow) = lhs.addingReportingOverflow(rhs)
    return overflow ? Int.max : result
}
