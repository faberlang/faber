/// Conversation (`sermo` / `call` / `answer`) runtime for Faber-generated Swift code.
///
/// Dispatch order in `FaberSermo.open(_:opener:)`:
///   1. Static Faber route table (installed via `FaberSermo.installRoutes(_:)` from
///      Faber `answer '<route>' (...)` declarations; local/test overrides win).
///   2. Built-in routes (`runtime:echo`, `faber:echo`).
///   3. Host dispatch hook (`FaberSermo.hostDispatch`, installed directly or through
///      a generated `FaberHost` protocol conformance).
///   4. Fail closed with `FaberSermoFault(kind: "unavailable", ...)`.
///
/// In the reverse direction (Host -> Faber), Swift hosts invoke Faber `answer`
/// handlers via `FaberSermo.answer(_:opener:)`.

import Foundation

private protocol _FaberOptionalBox {
    var _faberIsNil: Bool { get }
}

extension Optional: _FaberOptionalBox {
    var _faberIsNil: Bool {
        self == nil
    }
}

private final class _FaberSermoRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var routes: [String: FaberSermo.RouteHandler] = [:]
    private var host: FaberSermo.HostDispatch?

    func installRoutes(_ newRoutes: [String: FaberSermo.RouteHandler]) {
        lock.lock()
        defer { lock.unlock() }
        for (route, handler) in newRoutes {
            routes[route] = handler
        }
    }

    func registerRoute(_ route: String, handler: @escaping FaberSermo.RouteHandler) {
        lock.lock()
        defer { lock.unlock() }
        routes[route] = handler
    }

    func routeHandler(for route: String) -> FaberSermo.RouteHandler? {
        lock.lock()
        defer { lock.unlock() }
        return routes[route]
    }

    func getHostDispatch() -> FaberSermo.HostDispatch? {
        lock.lock()
        defer { lock.unlock() }
        return host
    }

    func setHostDispatch(_ dispatch: FaberSermo.HostDispatch?) {
        lock.lock()
        defer { lock.unlock() }
        host = dispatch
    }

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        routes.removeAll()
        host = nil
    }
}

public struct FaberSermoFault: Error, CustomStringConvertible, Equatable, @unchecked Sendable {
    public let kind: String
    public let message: String
    public let path: String?

    public init(kind: String, message: String, path: String? = nil) {
        self.kind = kind
        self.message = message
        self.path = path
    }

    public var description: String {
        message
    }
}

public enum FaberSermoStatus: Equatable, CustomStringConvertible, Sendable {
    case done
    case error(String)
    case cancelled

    public var description: String {
        switch self {
        case .done:
            return "status.done"
        case .error(let msg):
            return "error(\(msg))"
        case .cancelled:
            return "cancelled"
        }
    }
}

public struct FaberSermoScrinium<T> {
    public let data: T

    public init(data: T) {
        self.data = data
    }
}

public final class FaberSermo {
    public typealias RouteHandler = (_ opener: Any?) throws -> Any?
    public typealias HostDispatch = (_ route: String, _ opener: Any?) throws -> Any?

    private static let registry = _FaberSermoRegistry()

    public static var hostDispatch: HostDispatch? {
        get { registry.getHostDispatch() }
        set { registry.setHostDispatch(newValue) }
    }

    public let route: String
    private var frames: [Any]
    private var cursor: Int = 0
    private var fault: Error?
    private var closed: Bool = false
    private var outgoingClosed = false
    private var echo = false

    private init(route: String, frames: [Any] = [], fault: Error? = nil) {
        self.route = route
        self.frames = frames
        self.fault = fault
    }

    /// Install or replace the Swift host dispatch hook in a Swift 6 concurrency-safe way.
    public static func installHost(_ dispatch: HostDispatch?) {
        registry.setHostDispatch(dispatch)
    }

    /// Install or merge Faber-served `answer` route handlers.
    public static func installRoutes(_ routes: [String: RouteHandler]) {
        registry.installRoutes(routes)
    }

    /// Register a single Faber-served `answer` route handler.
    public static func registerRoute(_ route: String, handler: @escaping RouteHandler) {
        registry.registerRoute(route, handler: handler)
    }

    /// Reset installed routes and host hook (useful in unit tests).
    public static func reset() {
        registry.reset()
    }

    /// Host -> Faber entry point: invoke a registered Faber `answer` handler directly.
    @discardableResult
    public static func answer(_ route: String, opener: Any? = nil) throws -> Any? {
        guard let handler = registry.routeHandler(for: route) else {
            throw FaberSermoFault(kind: "unavailable", message: "unsupported ad route: \(route)")
        }
        return try handler(opener)
    }

    /// Faber -> Faber/Host entry point: open a conversation on `route`.
    public static func open(_ route: String, opener: Any? = nil) -> FaberSermo {
        // 1. Static Faber route table (includes `answer` overrides).
        if let handler = registry.routeHandler(for: route) {
            do {
                let reply = try handler(opener)
                if let reply, !((reply as? _FaberOptionalBox)?._faberIsNil ?? false) {
                    return FaberSermo(route: route, frames: [reply])
                }
                return FaberSermo(route: route, frames: [])
            } catch {
                return FaberSermo(route: route, fault: error)
            }
        }

        // 2. Built-in routes.
        if route == "runtime:echo" || route == "faber:echo" {
            if let opener, !((opener as? _FaberOptionalBox)?._faberIsNil ?? false) {
                let result = FaberSermo(route: route, frames: [opener])
                result.echo = true
                return result
            }
            let result = FaberSermo(route: route, frames: [])
            result.echo = true
            return result
        }

        // 3. Host dispatch hook.
        if let dispatch = registry.getHostDispatch() {
            do {
                let reply = try dispatch(route, opener)
                if let reply, !((reply as? _FaberOptionalBox)?._faberIsNil ?? false) {
                    return FaberSermo(route: route, frames: [reply])
                }
                return FaberSermo(route: route, frames: [])
            } catch {
                return FaberSermo(route: route, fault: error)
            }
        }

        // 4. Fail closed.
        return FaberSermo(
            route: route,
            fault: FaberSermoFault(kind: "unavailable", message: "unsupported ad route: \(route)")
        )
    }

    /// Extract a typed opener inside a generated route adapter.
    public static func decodeOpener<T>(_ opener: Any?, as type: T.Type = T.self, route: String) throws -> T {
        if let value = opener as? T {
            return value
        }
        if T.self == Int64.self, let n = opener as? Int {
            return Int64(n) as! T
        }
        if T.self == Int.self, let n = opener as? Int64 {
            return Int(n) as! T
        }
        if T.self == Double.self, let f = opener as? Float {
            return Double(f) as! T
        }
        throw FaberSermoFault(
            kind: "wrong_type",
            message: "route `\(route)` opener expected \(T.self)"
        )
    }

    /// Extract an optional opener inside a generated route adapter.
    public static func decodeOptionalOpener<T>(_ opener: Any?, as type: T.Type = T.self, route: String) throws -> T? {
        guard let opener else {
            return nil
        }
        if let boxed = opener as? _FaberOptionalBox, boxed._faberIsNil {
            return nil
        }
        return try decodeOpener(opener, as: type, route: route)
    }

    // --- Materializers (`sermo ↦ T`) ---

    public func readVoid() throws {
        if let fault { throw fault }
        closed = true
    }

    public func readText() throws -> String {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            throw FaberSermoFault(kind: "empty", message: "route `\(route)` returned no value")
        }
        if let s = first as? String {
            return s
        }
        return String(describing: first)
    }

    public func readInt() throws -> Int {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            throw FaberSermoFault(kind: "empty", message: "route `\(route)` returned no value")
        }
        if let v = first as? Int { return v }
        if let v = first as? Int64, let i = Int(exactly: v) { return i }
        if let v = first as? Int32 { return Int(v) }
        if let v = first as? UInt64, let i = Int(exactly: v) { return i }
        if let v = first as? UInt, let i = Int(exactly: v) { return i }
        throw FaberSermoFault(kind: "wrong_type", message: "route `\(route)` reply is not Int")
    }

    public func readFloat() throws -> Double {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            throw FaberSermoFault(kind: "empty", message: "route `\(route)` returned no value")
        }
        if let v = first as? Double { return v }
        if let v = first as? Float { return Double(v) }
        if let v = first as? Int64 { return Double(v) }
        if let v = first as? Int { return Double(v) }
        throw FaberSermoFault(kind: "wrong_type", message: "route `\(route)` reply is not Double")
    }

    public func readBool() throws -> Bool {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            throw FaberSermoFault(kind: "empty", message: "route `\(route)` returned no value")
        }
        if let v = first as? Bool { return v }
        throw FaberSermoFault(kind: "wrong_type", message: "route `\(route)` reply is not Bool")
    }

    public func readOptional<T>(_ type: T.Type = T.self) throws -> T? {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            return nil
        }
        if let boxed = first as? _FaberOptionalBox, boxed._faberIsNil {
            return nil
        }
        if let v = first as? T {
            return v
        }
        if T.self == Int64.self, let n = first as? Int {
            return (Int64(n) as! T)
        }
        if T.self == Double.self, let f = first as? Float {
            return (Double(f) as! T)
        }
        throw FaberSermoFault(
            kind: "wrong_type",
            message: "route `\(route)` reply expected \(T.self)?"
        )
    }

    public func readValue<T>(_ type: T.Type = T.self) throws -> T {
        if let fault { throw fault }
        closed = true
        guard let first = frames.first else {
            throw FaberSermoFault(kind: "empty", message: "route `\(route)` returned no value")
        }
        if let v = first as? T {
            return v
        }
        if T.self == Int64.self, let n = first as? Int {
            return Int64(n) as! T
        }
        if T.self == Int.self, let n = first as? Int64 {
            return Int(n) as! T
        }
        if T.self == Double.self, let f = first as? Float {
            return Double(f) as! T
        }
        throw FaberSermoFault(
            kind: "wrong_type",
            message: "route `\(route)` reply expected \(T.self)"
        )
    }

    public func meus<T>(_ type: T.Type) -> FaberSermoMeus<T> { FaberSermoMeus(self) }
    public func send<T>(_ type: T.Type) -> FaberSermoMeus<T> { meus(type) }
    public func tuus<T>(_ type: T.Type) -> FaberSermoTuus<T> { FaberSermoTuus(self) }
    public func receive<T>(_ type: T.Type) -> FaberSermoTuus<T> { tuus(type) }

    fileprivate func push<T>(_ value: T) {
        precondition(!outgoingClosed, "send half-stream is closed")
        if echo && !closed { frames.append(value) }
    }

    fileprivate func finishOutgoing() -> FaberSermoStatus {
        outgoingClosed = true
        return .done
    }

    fileprivate func next<T>() -> FaberSermoScrinium<T>? {
        guard !closed, fault == nil, cursor < frames.count else { return nil }
        let item = frames[cursor]
        cursor += 1
        guard let typed = item as? T else { return nil }
        return FaberSermoScrinium(data: typed)
    }

    fileprivate func finishInbound() -> FaberSermoStatus {
        cursor = frames.count
        if let fault { return .error(FaberRuntimeError.message(from: fault)) }
        return .done
    }

    @discardableResult
    public func close() throws -> Bool {
        if closed { return false }
        closed = true
        if let fault { throw fault }
        return true
    }
}

public final class FaberSermoMeus<T> {
    private let source: FaberSermo
    fileprivate init(_ source: FaberSermo) { self.source = source }
    public func sink(_ value: T) { source.push(value) }
    public func flush() {}
    @discardableResult public func fini() -> FaberSermoStatus { source.finishOutgoing() }
    @discardableResult public func finish() -> FaberSermoStatus { fini() }
}

public final class FaberSermoTuus<T> {
    private let source: FaberSermo
    fileprivate init(_ source: FaberSermo) { self.source = source }
    public func accipe() -> FaberSermoScrinium<T>? { source.next() }
    public func get() -> FaberSermoScrinium<T>? { accipe() }
    public func cursor() -> AnySequence<FaberSermoScrinium<T>> {
        AnySequence { AnyIterator { self.accipe() } }
    }
    public func iterator() -> AnySequence<FaberSermoScrinium<T>> { cursor() }
    public func exhauri() -> [T] { cursor().map { $0.data } }
    public func drain() -> [T] { exhauri() }
    @discardableResult public func fini() -> FaberSermoStatus { source.finishInbound() }
    @discardableResult public func finish() -> FaberSermoStatus { fini() }
}
