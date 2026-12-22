import Foundation
import _StringProcessing

/// The primary engine behind a compiled pattern: Swift's own `Regex`, spelled
/// through its module because the namespace below is also called `Regex`.
private typealias Engine = _StringProcessing.Regex<AnyRegexOutput>

/// One match as the native engine reports it, before it becomes a Faber match value.
private typealias _Match = _StringProcessing.Regex<AnyRegexOutput>.Match

/// Compiled backend: Swift's native `Regex` by default, or ICU
/// `NSRegularExpression` when the dialect rewrite uses lookbehind (`(?m)^`, `\b`, `\B`).
private enum CompiledEngine {
    case native(Engine)
    case icu(NSRegularExpression, names: [String: Int])
}

/// The `regex` runtime namespace of Faber-generated Swift (`Namespace::Regex`
/// in the compiler's runtime-helper table; spelling `Regex.<name>`).
///
/// A Faber `regex` is a pattern compiled once, at the `↦ regex` conversion, by
/// Swift's native `Regex` under scalar semantics and the simple word boundary.
/// The dialect is RE2: the pattern is checked by `RegexPatternScanner` before
/// the engine sees it, so the constructs Swift accepts and the dialect does not
/// (lookaround, backreferences, ...) fail the conversion with a stable
/// construct id. Positions are Unicode code points, half-open; the empty-match
/// rule is the reference engine's: an empty match that starts where the
/// previous match ended is skipped.
///
/// Target gap (the engine cannot carry it; see `docs/design/regex-dialect.md`
/// "Target gap list"): linear-time matching (G-7, `linear_time`).
public enum Regex {
    /// A compiled pattern. Prints as its pattern text.
    public final class Regex: CustomStringConvertible {
        /// The pattern text, as written.
        public let pattern: String
        fileprivate let engine: CompiledEngine

        fileprivate init(pattern: String, engine: CompiledEngine) {
            self.pattern = pattern
            self.engine = engine
        }

        public var description: String { pattern }
    }

    /// One successful match: its text, its code point span and its groups.
    public struct Match {
        /// The matched text.
        public let text: String
        /// The code point offset of the match start.
        public let start: Int
        /// The code point offset just past the match end.
        public let end: Int
        /// Group 0 (the whole match) and each capture group, `nil` for a
        /// group that did not take part in the match.
        fileprivate let groups: [String?]
        /// Named group to group index.
        fileprivate let names: [String: Int]
    }

    // MARK: conversion

    /// Compile `pattern`; a pattern the dialect rejects fails with a payload
    /// `<construct id>: <detail>` (`syntax`, `lookahead`, ...). A conversion
    /// used as a statement only checks the pattern.
    @discardableResult
    public static func compile(_ pattern: String) throws -> Regex {
        let translated: String
        let needsLookbehind: Bool
        let groupNames: [String: Int]
        switch RegexPatternScanner.scan(pattern) {
        case .rejected(let id):
            throw FaberRuntimeError.error("\(id): \(pattern)")
        case .translated(let text, let lookbehind, let names):
            translated = text
            needsLookbehind = lookbehind
            groupNames = names
        }
        do {
            if needsLookbehind {
                let icu = try NSRegularExpression(pattern: translated, options: [])
                return Regex(pattern: pattern, engine: .icu(icu, names: groupNames))
            }
            let engine = try Engine(translated)
                .matchingSemantics(.unicodeScalar)
                .wordBoundaryKind(.simple)
            return Regex(pattern: pattern, engine: .native(engine))
        } catch {
            throw FaberRuntimeError.error("syntax: \(error)")
        }
    }

    // MARK: operations

    /// `consentit`: whether the pattern matches anywhere in `text`.
    public static func matches(_ regex: Regex, _ text: String) -> Bool {
        switch regex.engine {
        case .native(let engine):
            return text.firstMatch(of: engine) != nil
        case .icu(let icu, _):
            let full = NSRange(location: 0, length: text.utf16.count)
            return icu.firstMatch(in: text, options: [], range: full) != nil
        }
    }

    /// `inventa`: the leftmost-first match, or `nil`.
    public static func find(_ regex: Regex, _ text: String) -> Match? {
        var offsets = Offsets(text)
        switch regex.engine {
        case .native(let engine):
            guard let found = text.firstMatch(of: engine) else { return nil }
            return offsets.match(found)
        case .icu(let icu, let names):
            let full = NSRange(location: 0, length: text.utf16.count)
            guard let found = icu.firstMatch(in: text, options: [], range: full) else {
                return nil
            }
            return offsets.match(found, names: names)
        }
    }

    /// `collecta`: every match, left to right, in one pass.
    public static func findAll(_ regex: Regex, _ text: String) -> [Match] {
        var offsets = Offsets(text)
        switch regex.engine {
        case .native(let engine):
            return iterateNative(engine, text).map { offsets.match($0) }
        case .icu(let icu, let names):
            return iterateIcu(icu, text).map { offsets.match($0, names: names) }
        }
    }

    /// `divide`: the pieces between the matches; leading and trailing empty
    /// pieces are kept and capture groups are not spliced in.
    public static func split(_ regex: Regex, _ text: String) -> [String] {
        let scalars = text.unicodeScalars
        var pieces: [String] = []
        var from = scalars.startIndex
        for range in matchRanges(regex, text) {
            pieces.append(String(scalars[from..<range.lowerBound]))
            from = range.upperBound
        }
        pieces.append(String(scalars[from...]))
        return pieces
    }

    /// `muta` with a text: every match replaced by `replacement`, taken
    /// literally (`$1`, `${name}` and `\1` are plain text).
    public static func replace(_ regex: Regex, _ text: String, _ replacement: String) -> String {
        splice(regex, text) { _ in replacement }
    }

    /// `muta` with a closure: every match replaced by the closure's result
    /// for it, in order; results are literal and never searched again.
    public static func replaceEach(
        _ regex: Regex, _ text: String, _ replacement: (Match) -> String
    ) -> String {
        let scalars = text.unicodeScalars
        var out: [Unicode.Scalar] = []
        var from = scalars.startIndex
        var offsets = Offsets(text)
        switch regex.engine {
        case .native(let engine):
            for found in iterateNative(engine, text) {
                out.append(contentsOf: scalars[from..<found.range.lowerBound])
                out.append(contentsOf: replacement(offsets.match(found)).unicodeScalars)
                from = found.range.upperBound
            }
        case .icu(let icu, let names):
            var cursor = UTF16Cursor(text)
            for found in iterateIcu(icu, text) {
                let range = cursor.range(found.range)
                out.append(contentsOf: scalars[from..<range.lowerBound])
                out.append(contentsOf: replacement(offsets.match(found, names: names)).unicodeScalars)
                from = range.upperBound
            }
        }
        out.append(contentsOf: scalars[from...])
        var result = String.UnicodeScalarView()
        result.append(contentsOf: out)
        return String(result)
    }

    /// The text between the matches joined with `replacement(match)`; one
    /// pass, one string built.
    private static func splice(
        _ regex: Regex, _ text: String,
        _ replacement: (Range<String.Index>) -> String
    ) -> String {
        let scalars = text.unicodeScalars
        var out: [Unicode.Scalar] = []
        var from = scalars.startIndex
        for range in matchRanges(regex, text) {
            out.append(contentsOf: scalars[from..<range.lowerBound])
            out.append(contentsOf: replacement(range).unicodeScalars)
            from = range.upperBound
        }
        out.append(contentsOf: scalars[from...])
        var result = String.UnicodeScalarView()
        result.append(contentsOf: out)
        return String(result)
    }

    /// `munita`: a pattern text that matches `text` literally.
    public static func escape(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if metacharacters.contains(scalar) {
                out.append("\\")
            }
            out.append(scalar)
        }
        return String(out)
    }

    private static let metacharacters = Set("\\.+*?()|[]{}^$#&-~".unicodeScalars)

    // MARK: match accessors

    /// `inventum`: the matched text.
    public static func matchText(_ match: Match) -> String { match.text }

    /// `principium`: the code point offset of the match start.
    public static func matchStart(_ match: Match) -> Int { match.start }

    /// `terminus`: the code point offset just past the match end.
    public static func matchEnd(_ match: Match) -> Int { match.end }

    /// `coetus`: group `index` (0 is the whole match), `nil` for a group that
    /// did not take part and for an index outside the pattern.
    public static func matchGroup(_ match: Match, _ index: Int) -> String? {
        match.groups.indices.contains(index) ? match.groups[index] : nil
    }

    /// `nominatus`: the group called `name`, `nil` when it did not take part
    /// and when the pattern has no such name.
    public static func matchNamed(_ match: Match, _ name: String) -> String? {
        match.names[name].flatMap { match.groups[$0] }
    }

    // MARK: iteration

    /// The engine's matches in order, without the empty match that starts
    /// where the previous match ended (the reference engine's rule).
    private static func iterateNative(_ engine: Engine, _ text: String) -> [_Match] {
        var kept: [_Match] = []
        var previousEnd: String.Index?
        for found in text.matches(of: engine) {
            if found.range.isEmpty, found.range.lowerBound == previousEnd {
                continue
            }
            previousEnd = found.range.upperBound
            kept.append(found)
        }
        return kept
    }

    private static func iterateIcu(_ icu: NSRegularExpression, _ text: String) -> [NSTextCheckingResult] {
        let full = NSRange(location: 0, length: text.utf16.count)
        var kept: [NSTextCheckingResult] = []
        var previousEnd: Int?
        for found in icu.matches(in: text, options: [], range: full) {
            if found.range.length == 0, found.range.location == previousEnd {
                continue
            }
            previousEnd = found.range.location + found.range.length
            kept.append(found)
        }
        return kept
    }

    private static func matchRanges(_ regex: Regex, _ text: String) -> [Range<String.Index>] {
        switch regex.engine {
        case .native(let engine):
            return iterateNative(engine, text).map(\.range)
        case .icu(let icu, _):
            var cursor = UTF16Cursor(text)
            return iterateIcu(icu, text).map { cursor.range($0.range) }
        }
    }

    /// Incremental UTF-16 offset cursor for converting `NSRange`s in ascending
    /// order in O(N) total time.
    private struct UTF16Cursor {
        let utf16: String.UTF16View
        var utf16Index: String.UTF16View.Index
        var utf16Offset = 0

        init(_ text: String) {
            utf16 = text.utf16
            utf16Index = utf16.startIndex
        }

        mutating func index(at utf16Target: Int) -> String.Index {
            utf16Index = utf16.index(utf16Index, offsetBy: utf16Target - utf16Offset)
            utf16Offset = utf16Target
            return utf16Index
        }

        mutating func range(_ nsRange: NSRange) -> Range<String.Index> {
            let lower = index(at: nsRange.location)
            let upper = index(at: nsRange.location + nsRange.length)
            return lower..<upper
        }
    }

    /// Code point offsets for a text, for matches that arrive in ascending
    /// order: each step counts only the scalars since the previous match.
    private struct Offsets {
        let text: String
        var index: String.Index
        var count = 0
        var utf16Cursor: UTF16Cursor

        init(_ text: String) {
            self.text = text
            index = text.unicodeScalars.startIndex
            utf16Cursor = UTF16Cursor(text)
        }

        mutating func offset(_ at: String.Index) -> Int {
            let scalars = text.unicodeScalars
            if at >= index {
                count += scalars.distance(from: index, to: at)
            } else {
                count -= scalars.distance(from: at, to: index)
            }
            index = at
            return count
        }

        mutating func match(_ found: _Match) -> Match {
            let scalars = text.unicodeScalars
            let start = offset(found.range.lowerBound)
            let end = offset(found.range.upperBound)
            var groups: [String?] = []
            var names: [String: Int] = [:]
            for (position, element) in found.output.enumerated() {
                groups.append(element.substring.map { String($0.unicodeScalars) })
                if let name = element.name {
                    names[name] = position
                }
            }
            if groups.isEmpty {
                groups = [String(scalars[found.range])]
            }
            return Match(
                text: String(scalars[found.range]),
                start: start,
                end: end,
                groups: groups,
                names: names
            )
        }

        mutating func match(_ found: NSTextCheckingResult, names: [String: Int]) -> Match {
            let scalars = text.unicodeScalars
            let full = utf16Cursor.range(found.range)
            let start = offset(full.lowerBound)
            let end = offset(full.upperBound)
            var groups: [String?] = []
            groups.reserveCapacity(found.numberOfRanges)
            for idx in 0..<found.numberOfRanges {
                let r = found.range(at: idx)
                if r.location == NSNotFound {
                    groups.append(nil)
                } else {
                    groups.append(String(scalars[utf16Cursor.range(r)]))
                }
            }
            return Match(
                text: String(scalars[full]),
                start: start,
                end: end,
                groups: groups,
                names: names
            )
        }
    }
}
