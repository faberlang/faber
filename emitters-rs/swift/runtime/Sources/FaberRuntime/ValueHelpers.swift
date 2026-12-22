/// Value helpers for the `FaberRuntimeError` surface.
///
/// Faber-generated `throw` sites convert values that do not conform to
/// `Error` into `FaberRuntimeError` (the emitter spells the wrap as
/// `FaberRuntimeError.error(...)`); `catch` sites convert back through
/// `FaberRuntimeError.message(from:)`. These helpers name both directions of
/// that value round-trip.
extension FaberRuntimeError {
    /// Wrap a payload value into the `FaberRuntimeError` surface so it can be
    /// thrown from generated code.
    ///
    /// Equivalent to the `error` case initializer; provided as the named
    /// value-helper entry point for the wrap direction.
    public static func wrap(_ payload: String) -> FaberRuntimeError {
        .error(payload)
    }

    /// Extract the wrapped payload from a thrown error.
    ///
    /// `nil` when the error is not a `FaberRuntimeError`. For the formatted
    /// message (with `String(describing:)` fallback) use
    /// `FaberRuntimeError.message(from:)`.
    public static func payload(of error: Error) -> String? {
        if case .error(let msg) = (error as? FaberRuntimeError) {
            return msg
        }
        return nil
    }

    /// Try to extract a typed payload from a thrown error without trapping.
    ///
    /// Unwraps `.value(payload)`, `.error(msg)` when `T` is `String`, or
    /// casts a nominal `Error` value directly to `T`.
    public static func tryUnwrap<T>(_ error: Error, as _: T.Type = T.self) -> T? {
        if case .value(let payload) = (error as? FaberRuntimeError), let typed = payload as? T {
            return typed
        }
        if case .error(let msg) = (error as? FaberRuntimeError), let typed = msg as? T {
            return typed
        }
        return error as? T
    }

    /// Extract a typed payload from a thrown error.
    ///
    /// Unwraps `.value(payload)` (and `.error(msg)` when `T` is `String`)
    /// or casts a nominal `Error` value directly to `T`.
    public static func unwrap<T>(_ error: Error, as _: T.Type = T.self) -> T {
        tryUnwrap(error, as: T.self) ?? (error as! T)
    }
}
