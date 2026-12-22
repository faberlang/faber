import XCTest

@testable import FaberRuntime

final class ClockTests: XCTestCase {
    func testNonpositiveAndShortSleep() async {
        await FaberClock.sleepAsync(Int.min)
        await FaberClock.sleepAsync(0)
        await FaberClock.sleepAsync(1)
    }

    func testLongSleepsRemainPendingAndCancel() async {
        let durations = [18_446_744_073_710, 18_446_744_073_709, Int.max]
        for duration in durations {
            let returned = expectation(description: "long sleep returned before cancellation")
            returned.isInverted = true
            let cancelled = expectation(description: "long sleep returns on cancellation")
            let task = Task {
                await FaberClock.sleepAsync(duration)
                returned.fulfill()
                cancelled.fulfill()
            }
            await fulfillment(of: [returned], timeout: 0.05)
            task.cancel()
            await fulfillment(of: [cancelled], timeout: 1)
        }
    }
}
