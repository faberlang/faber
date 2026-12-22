//! Shared Unicode-scalar text operation helpers for the Swift backend.
//!
//! Each helper is file-scoped (`private func`) so standalone single-file
//! emissions, concatenated package emissions, and multi-file `--library`
//! Swift targets all avoid duplicate-symbol collisions while keeping
//! non-throwing text ops free of any `FaberRuntime` dependency.
//!
//! All indexing, slicing, trimming, searching, splitting, replacing, and
//! final-sigma lowercasing operate directly over `String.UnicodeScalarView`
//! without allocating an intermediate `Array(s.unicodeScalars)`.

use radix_codegen_shared::CodeWriter;

/// Which `faberText*` helpers a Swift unit references.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeTextHelpers {
    pub uses_contains: bool,
    pub uses_slice: bool,
    pub uses_get: bool,
    pub uses_lowercase: bool,
    pub uses_trim: bool,
    pub uses_split: bool,
    pub uses_replace: bool,
}

impl RuntimeTextHelpers {
    /// Detect helper calls present in an emitted Swift body and union with
    /// requirements seeded from sibling package members.
    #[must_use]
    pub(crate) fn detect(body_text: &str, seed: Self) -> Self {
        Self {
            uses_contains: seed.uses_contains || body_text.contains("faberTextContains("),
            uses_slice: seed.uses_slice || body_text.contains("faberTextSlice("),
            uses_get: seed.uses_get || body_text.contains("faberTextGet("),
            uses_lowercase: seed.uses_lowercase || body_text.contains("faberTextLowercase("),
            uses_trim: seed.uses_trim || body_text.contains("faberTextTrim("),
            uses_split: seed.uses_split || body_text.contains("faberTextSplit("),
            uses_replace: seed.uses_replace || body_text.contains("faberTextReplace("),
        }
    }
}

/// Scalar substring membership without copying either string into an array.
const TEXT_CONTAINS_HELPER: &str = r#"private func faberTextContains(_ h: String, _ n: String) -> Bool {
    let hs = h.unicodeScalars
    let ns = n.unicodeScalars
    guard let first = ns.first else { return true }
    var i = hs.startIndex
    while i < hs.endIndex {
        if hs[i] == first && hs[i...].starts(with: ns) { return true }
        hs.formIndex(after: &i)
    }
    return false
}"#;

/// Checked half-open Unicode-scalar slice; out-of-range throws
/// `FaberRuntimeError` with the requested bounds and scalar count.
const TEXT_SLICE_HELPER: &str = r#"private func faberTextSlice(_ s: String, _ a: Int, _ b: Int) throws -> String {
    let scalars = s.unicodeScalars
    guard a >= 0, a <= b,
          let start = scalars.index(scalars.startIndex, offsetBy: a, limitedBy: scalars.endIndex),
          let end = scalars.index(start, offsetBy: b - a, limitedBy: scalars.endIndex)
    else {
        throw FaberRuntimeError.error("slice_out_of_range \(a) \(b) \(scalars.count)")
    }
    return String(scalars[start..<end])
}"#;

/// Total Unicode-scalar lookup (`nil` for negative or past-the-end indices).
const TEXT_GET_HELPER: &str = r#"private func faberTextGet(_ s: String, _ i: Int) -> Unicode.Scalar? {
    guard i >= 0 else { return nil }
    let scalars = s.unicodeScalars
    guard let idx = scalars.index(scalars.startIndex, offsetBy: i, limitedBy: scalars.endIndex),
          idx < scalars.endIndex
    else {
        return nil
    }
    return scalars[idx]
}"#;

/// Unicode lowercase with the final-sigma rule (`Σ` → `ς` after a cased
/// scalar ignoring case-ignorable scalars, and before no cased scalar).
/// Strings without `U+03A3` take Swift's direct `lowercased()` fast path.
const TEXT_LOWERCASE_HELPER: &str = r#"private func faberTextLowercase(_ s: String) -> String {
    let scalars = s.unicodeScalars
    if !scalars.contains("\u{03A3}") {
        return s.lowercased()
    }
    var out = String.UnicodeScalarView()
    var i = scalars.startIndex
    while i < scalars.endIndex {
        let c = scalars[i]
        let next = scalars.index(after: i)
        if c == "\u{03A3}" {
            var b = i
            var before = false
            while b > scalars.startIndex {
                scalars.formIndex(before: &b)
                if scalars[b].properties.isCaseIgnorable { continue }
                before = scalars[b].properties.isCased
                break
            }
            var a = next
            var after = false
            while a < scalars.endIndex {
                if scalars[a].properties.isCaseIgnorable {
                    scalars.formIndex(after: &a)
                    continue
                }
                after = scalars[a].properties.isCased
                break
            }
            out.append(before && !after ? "\u{03C2}" : "\u{03C3}")
        } else {
            out.append(contentsOf: String(c).lowercased().unicodeScalars)
        }
        i = next
    }
    return String(out)
}"#;

/// Trim Unicode `White_Space` scalars from both ends without copying into an array.
const TEXT_TRIM_HELPER: &str = r#"private func faberTextTrim(_ s: String) -> String {
    let scalars = s.unicodeScalars
    var start = scalars.startIndex
    var end = scalars.endIndex
    while start < end && scalars[start].properties.isWhitespace {
        scalars.formIndex(after: &start)
    }
    while end > start {
        let prev = scalars.index(before: end)
        if !scalars[prev].properties.isWhitespace { break }
        end = prev
    }
    return String(scalars[start..<end])
}"#;

/// Split on a Unicode-scalar delimiter; an empty delimiter splits between
/// every scalar with an empty string at each end.
const TEXT_SPLIT_HELPER: &str = r#"private func faberTextSplit(_ s: String, _ d: String) -> [String] {
    let hs = s.unicodeScalars
    let ds = d.unicodeScalars
    var out: [String] = []
    guard let first = ds.first else {
        out.append("")
        for c in hs { out.append(String(c)) }
        out.append("")
        return out
    }
    let dLen = ds.count
    var segStart = hs.startIndex
    var i = hs.startIndex
    while i < hs.endIndex {
        if hs[i] == first && hs[i...].starts(with: ds) {
            out.append(String(hs[segStart..<i]))
            hs.formIndex(&i, offsetBy: dLen)
            segStart = i
        } else {
            hs.formIndex(after: &i)
        }
    }
    out.append(String(hs[segStart..<hs.endIndex]))
    return out
}"#;

/// Replace every non-overlapping Unicode-scalar occurrence left to right; an
/// empty pattern matches before every scalar and at the end.
const TEXT_REPLACE_HELPER: &str = r#"private func faberTextReplace(_ s: String, _ f: String, _ t: String) -> String {
    let hs = s.unicodeScalars
    let fs = f.unicodeScalars
    let ts = t.unicodeScalars
    var out = String.UnicodeScalarView()
    guard let first = fs.first else {
        out.append(contentsOf: ts)
        for c in hs {
            out.append(c)
            out.append(contentsOf: ts)
        }
        return String(out)
    }
    let fLen = fs.count
    var segStart = hs.startIndex
    var i = hs.startIndex
    while i < hs.endIndex {
        if hs[i] == first && hs[i...].starts(with: fs) {
            out.append(contentsOf: hs[segStart..<i])
            out.append(contentsOf: ts)
            hs.formIndex(&i, offsetBy: fLen)
            segStart = i
        } else {
            hs.formIndex(after: &i)
        }
    }
    if segStart == hs.startIndex { return s }
    out.append(contentsOf: hs[segStart..<hs.endIndex])
    return String(out)
}"#;

/// Emit only the `faberText*` helpers required by this Swift unit.
pub(crate) fn write_helpers(helpers: RuntimeTextHelpers, writer: &mut CodeWriter) {
    let blocks = [
        (helpers.uses_contains, TEXT_CONTAINS_HELPER),
        (helpers.uses_slice, TEXT_SLICE_HELPER),
        (helpers.uses_get, TEXT_GET_HELPER),
        (helpers.uses_lowercase, TEXT_LOWERCASE_HELPER),
        (helpers.uses_trim, TEXT_TRIM_HELPER),
        (helpers.uses_split, TEXT_SPLIT_HELPER),
        (helpers.uses_replace, TEXT_REPLACE_HELPER),
    ];
    for (enabled, block) in blocks {
        if enabled {
            for line in block.lines() {
                writer.writeln(line);
            }
            writer.newline();
        }
    }
}

#[cfg(test)]
#[path = "text_helpers_test.rs"]
mod tests;
