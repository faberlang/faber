import XCTest
@testable import FaberRuntime

final class SermoDirectionalTests: XCTestCase {
    func testAliasesShareQueueAndEchoBeforeFinish() throws {
        let channel = FaberSermo.open("runtime:echo", opener: "first")
        let outbound = channel.send(String.self)
        outbound.sink("second")
        XCTAssertEqual(outbound.finish(), .done)
        XCTAssertEqual(String(describing: FaberSermoStatus.done), "status.done")
        let first = channel.tuus(String.self)
        let second = channel.receive(String.self)
        XCTAssertEqual(first.get()?.data, "first")
        XCTAssertEqual(second.iterator().map { $0.data }, ["second"])
        XCTAssertNil(first.accipe())
        XCTAssertEqual(second.fini(), .done)
        XCTAssertTrue(try channel.close())
        XCTAssertFalse(try channel.close())
    }

    func testCloseReportsStoredFault() throws {
        let channel = FaberSermo.open("unknown:missing")
        XCTAssertThrowsError(try channel.close())
        XCTAssertFalse(try channel.close())
    }
}
