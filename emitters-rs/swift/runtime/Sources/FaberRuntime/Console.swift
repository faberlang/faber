import Foundation

/// The console surface of Faber-generated Swift code — the leaf behind Norma's
/// `consolum:*` routes (`consolum:dic`, `consolum:mone`, `consolum:lege`,
/// `consolum:desinit`, `consolum:hauri`, `consolum:funde`).
///
/// This file is deliberately self-contained: it imports `Foundation` and
/// nothing from the rest of `FaberRuntime`, so it compiles on its own
/// (`swiftc -parse-as-library -emit-library ... Console.swift`). The corpus
/// recipe globs the whole `Sources/FaberRuntime` directory, so the same file
/// also links into a generated program.
///
/// Stream contract, matching the Rust leaf in `crates/faber-leaf/src/stdio.rs`:
///
/// - No route adds a newline: `writePartial` and `writeErr` write the text
///   exactly as given, and Norma owns line endings.
/// - `writePartial` writes to standard output; `writeErr` writes to standard
///   error (debug output is not console output — ruling Q-16).
/// - Every write is flushed before the call returns, so text reaching a pipe
///   or a terminal is not left sitting in a buffer.
/// - EOF on `readBytes` is `nil`; a zero-length read is a present empty buffer,
///   never EOF.
public enum FaberConsole {
    /// Write `msg` to standard output with no trailing newline
    /// (`consolum:dic`).
    public static func writePartial(_ msg: String) {
        writeAll(Data(msg.utf8), to: .standardOutput)
    }

    /// Write `msg` to standard error with no trailing newline
    /// (`consolum:mone`).
    ///
    /// Warning and debug output go to standard error, not standard output: a
    /// program's diagnostics must not be mistaken for its console output.
    public static func writeErr(_ msg: String) {
        writeAll(Data(msg.utf8), to: .standardError)
    }

    /// Sink writes trap on host failure at the generated transfer site.
    /// Unlike the direct void route shims, these preserve write errors.
    public static func writeOutChecked(_ text: String) throws {
        try FileHandle.standardOutput.write(contentsOf: Data(text.utf8))
    }

    public static func writeErrChecked(_ text: String) throws {
        try FileHandle.standardError.write(contentsOf: Data(text.utf8))
    }

    /// Read one line from standard input, newline stripped; `nil` at EOF
    /// (`consolum:lege`).
    ///
    /// `Swift.readLine(strippingNewline:)` is spelled through the module because
    /// this namespace has a `readLine` of its own. Note the buffering seam: the
    /// `readLine` path goes through the C runtime's standard-input buffer,
    /// while `readBytes` reads the descriptor directly, so a caller should not
    /// interleave the two readings on one stream.
    public static func readLine() -> String? {
        Swift.readLine(strippingNewline: true)
    }

    /// Whether standard input has ended (`consolum:desinit`).
    ///
    /// Limitation: plain Swift offers no non-consuming end-of-file probe — a
    /// read either blocks or consumes bytes, and `ungetc` is not exposed. This
    /// implementation is therefore conservative and always reports `false`,
    /// leaving the fact to be discovered by the read itself (`readLine`
    /// returns `nil`, `readBytes` returns `nil`). Callers that guard a read
    /// with this probe — as Norma does — read exactly as they would without it
    /// and observe EOF from the return value, which never changes the bytes
    /// delivered.
    public static func inputEnded() -> Bool {
        false
    }

    /// Read up to `len` bytes from standard input (`consolum:hauri`).
    ///
    /// Returns `nil` at EOF, and whatever was available when EOF interrupts a
    /// short read. A non-positive `len` is an empty buffer, never EOF: the
    /// route's shape has no error channel, so an invalid length reads nothing
    /// rather than reporting an argument fault.
    public static func readBytes(_ len: Int) -> [UInt8]? {
        guard len > 0 else { return [] }
        var collected = [UInt8]()
        collected.reserveCapacity(len)
        let input = FileHandle.standardInput
        while collected.count < len {
            guard let chunk = try? input.read(upToCount: len - collected.count),
                !chunk.isEmpty
            else {
                break
            }
            collected.append(contentsOf: chunk)
        }
        return collected.isEmpty ? nil : collected
    }

    /// Write `data` to standard output (`consolum:funde`).
    ///
    /// Bytes cross the boundary unconverted, so a program writing text through
    /// this route keeps whatever encoding it already produced.
    public static func writeBytes(_ data: [UInt8]) {
        guard !data.isEmpty else { return }
        writeAll(Data(data), to: .standardOutput)
    }

    /// Write `data` to `handle` and flush it before returning.
    ///
    /// `FileHandle.write` is an unbuffered descriptor write, and
    /// `synchronizeFile` makes that flush explicit for the caller. Write
    /// failures are swallowed: the `consolum:funde`/`consolum:dic`/`consolum:mone`
    /// routes reply `void`, so there is no channel to report a closed pipe through.
    private static func writeAll(_ data: Data, to handle: FileHandle) {
        guard !data.isEmpty else { return }
        do {
            try handle.write(contentsOf: data)
        } catch {
            return
        }
        try? handle.synchronize()
    }
}
