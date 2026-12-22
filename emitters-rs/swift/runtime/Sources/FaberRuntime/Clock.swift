import Foundation

/// The timer surface of Faber-generated Swift code — the leaf behind Norma's
/// `tempus:dormiet` route. The sync wrapper `tempus.sleep(ms)` and the async
/// wrapper `tempus.sleep_async(ms)` materialize the same route; the caller's
/// posture selects which entry generated code calls.
///
/// Like `Console.swift`, this file is self-contained: it imports `Foundation`
/// and nothing from the rest of `FaberRuntime`.
///
/// - The argument is a whole number of milliseconds; zero returns at once.
/// - A negative duration is treated as zero rather than trapping.
/// - The sync entry blocks the calling thread; the async entry suspends and
///   returns early when the surrounding task is cancelled.
public enum FaberClock {
    /// Block the calling thread for `ms` milliseconds (`tempus:dormiet`).
    public static func sleep(_ ms: Int) {
        Thread.sleep(forTimeInterval: TimeInterval(max(0, ms)) / 1000.0)
    }

    /// Suspend the calling task for `ms` milliseconds (`tempus:dormiet`, async
    /// posture).
    public static func sleepAsync(_ ms: Int) async {
        var remaining = max(0, ms)
        // Keep each conversion and the underlying timer deadline comfortably in range.
        let chunkMilliseconds = 86_400_000
        repeat {
            let chunk = min(remaining, chunkMilliseconds)
            do {
                try await Task.sleep(nanoseconds: UInt64(chunk) * 1_000_000)
            } catch {
                return
            }
            remaining -= chunk
        } while remaining > 0
    }
}
