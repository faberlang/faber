//! Consumer-independent scanning and positional assignment of template holes.
//!
//! Input is UTF-8 literal content, without AST/HIR or interner state. Output owns hole rows
//! in source order, a label-to-position map, and text for positional consumers. Automatic
//! holes and first occurrences of labels share a counter; repeated labels reuse their first
//! slot, while numbered holes leave that counter unchanged. Positions are value-slot ordinals,
//! not byte offsets; no source spans are retained. Every `§` is scanned as a marker, with no
//! escape convention in this helper.
//!
//! Scanning is total and emits no diagnostics or I/O: malformed named syntax falls back to
//! a bare automatic marker and continues scanning its suffix; oversized numeric indexes remain
//! literal text. It does not decode string escapes: `\u{a7}` stays ordinary text, whereas
//! an actual marker character always starts a hole. Application lowering in
//! `lower::expr` owns labeled-argument validation, mix warnings, and interning the erased text.
//! This module neither validates value types nor guarantees that an application supplies
//! enough values. Keep the analysis and erased text together; rescanning erased text is not
//! a substitute for the original label map or a source-presentation witness.

use std::collections::{BTreeMap, BTreeSet};

/// The source spelling of one template hole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HoleKind {
    /// `§`, which consumes the next automatic position.
    Auto,
    /// `§N`, which addresses an explicit zero-based position. The scanner recognizes only
    /// indexes that fit in `usize`; `usize::MAX` is valid when explicitly written.
    Index(usize),
    /// `§{label}`, whose first occurrence consumes an automatic position and whose repeats
    /// reuse it. Labels start with `_` or an alphabetic character, followed by `_` or
    /// alphanumeric characters, according to Rust's Unicode character predicates.
    Named(String),
}

/// One hole in source order, with the position it addresses after analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hole {
    /// Recognized source form, retaining a label or parsed explicit index where present.
    pub kind: HoleKind,
    /// Zero-based value slot after assignment. `usize::MAX` is a valid position for a manually
    /// constructed result or a representable explicit index.
    pub position: usize,
}

/// Owned scan result for one template literal.
///
/// `analyze_template` produces all fields from a single scan. Public fields permit manually
/// constructed results, but queries read those fields directly and do not repair inconsistencies.
/// `holes` describes reads, not supplied arguments: repeated reads of a position do not require
/// repeated actuals. For a hole-free input, both collections are empty and `erased` equals the
/// input, including any braces or digits that did not follow a marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateHoleAnalysis {
    /// Holes in source order. Explicit indexes do not consume an automatic
    /// position, matching the existing `§`/`§N` consumers.
    pub holes: Vec<Hole>,
    /// The position assigned to each label. A repeated label keeps the first
    /// position it was assigned. Map iteration is lexical label order, not occurrence order;
    /// use `holes` when source order matters. No named holes yields an empty map.
    pub label_positions: BTreeMap<String, usize>,
    /// Text with named-hole syntax erased to positional syntax. If any label repeats, every
    /// automatic/named occurrence is numbered to preserve its assigned slot; otherwise those
    /// occurrences render as bare `§`. Explicit digit spellings and literal text are retained;
    /// fragments are concatenated without inserting separators before following literal digits.
    /// For example, `§{x}1` erases to `§1` even though the named hole's recorded position is zero;
    /// rescanning that output as numbered holes does not preserve the original reads.
    pub erased: String,
}

impl TemplateHoleAnalysis {
    /// Return the case-sensitive slot recorded for `label`, or `None` if it was not declared.
    /// The query uses the supplied spelling verbatim, without Unicode normalization.
    #[must_use]
    pub fn label_position(&self, label: &str) -> Option<usize> {
        self.label_positions.get(label).copied()
    }

    /// Count required and distinct value slots from `holes`, independently of erased text.
    ///
    /// Returns `(required, distinct)`: the largest hole position plus one using saturating
    /// addition, and the number of distinct addressed positions. No holes yields `(0, 0)`.
    /// Ordinarily `distinct < required` signals an unread slot. At `usize::MAX`, the required
    /// count saturates and cannot represent the mathematical number of values needed; it is
    /// not an allocation bound or an application-validity check. Scanning never creates a hole
    /// from an overflowing numeric spelling; manually constructed analyses may still use MAX.
    #[must_use]
    pub fn value_slots(&self) -> (usize, usize) {
        let Some(max_position) = self.holes.iter().map(|hole| hole.position).max() else {
            return (0, 0);
        };
        let distinct: BTreeSet<usize> = self.holes.iter().map(|hole| hole.position).collect();
        (max_position.saturating_add(1), distinct.len())
    }

    /// Describe what each plain hole reads when the literal mixes plain holes
    /// (`§`, `§{label}`) with numbered holes (`§N`).
    ///
    /// Automatic holes and first occurrences of labels count from zero independently of
    /// numbered holes, so mixing the forms can alias value slots. For example, `§0 §` reads
    /// slot zero twice rather than two successive values. Returns `None` unless
    /// at least one numbered and one plain hole exist. Otherwise returns plain-hole reads
    /// in source order, spelled `<hole>=§<position>` (`§=§0`, `§{name}=§1`) and joined by
    /// `, `. Duplicate rendered entries, including repeated labels, are listed once.
    #[must_use]
    pub fn plain_numbered_mix(&self) -> Option<String> {
        let numbered = self
            .holes
            .iter()
            .any(|hole| matches!(hole.kind, HoleKind::Index(_)));
        if !numbered {
            return None;
        }
        let mut reads: Vec<String> = Vec::new();
        for hole in &self.holes {
            let spelling = match &hole.kind {
                HoleKind::Index(_) => continue,
                HoleKind::Auto => "§".to_owned(),
                HoleKind::Named(label) => format!("§{{{label}}}"),
            };
            let entry = format!("{spelling}=§{}", hole.position);
            if !reads.contains(&entry) {
                reads.push(entry);
            }
        }
        (!reads.is_empty()).then(|| reads.join(", "))
    }

    /// The smallest required value slot that no hole addresses.
    ///
    /// Searches `0..required`, using the saturating required count from `value_slots`.
    /// Returns the first unaddressed position there, or `None` if every position in that range
    /// is read (including the empty-template case). For `§0 §2`, this returns `Some(1)`:
    /// supplying three values would not by itself repair the unread middle slot.
    /// The `usize::MAX` slot is outside that search range; a manually constructed analysis may
    /// address it, but the scanner treats overflowing numeric spellings as literal text.
    #[must_use]
    pub fn first_unread_slot(&self) -> Option<usize> {
        let (required, _) = self.value_slots();
        let read: BTreeSet<usize> = self.holes.iter().map(|hole| hole.position).collect();
        (0..required).find(|position| !read.contains(position))
    }
}

/// Scan `template` and assign all holes to the existing positional domain.
///
/// Automatic holes (`§`) and named holes (`§{label}`) consume positions from
/// the same zero-based counter. Explicit holes (`§N`) address `N` without
/// advancing that counter. A repeated label addresses its first position
/// without consuming another one. This preserves the established backend
/// behavior for interleaved explicit and automatic holes, including `§1 §` →
/// positions `[1, 0]`.
///
/// Named labels use the identifier predicate described on `HoleKind::Named`; malformed or
/// unclosed labels fall back to an automatic marker and normal scanning of the suffix. Indexes use
/// a maximal run of ASCII digits only; an index that does not fit `usize` remains literal text,
/// while representable indexes retain their digit spelling, including leading zeros. Automatic
/// counter increments saturate as well.
/// No argument-count/type check is performed, and `erased` is not a source round trip.
/// The owned result does not borrow `template`; byte positions are used only inside the scan.
///
/// Positional assignment examples (illustrative text, not Faber programs):
///
/// ```text
/// input             positions      erased
/// §1 §{x}           [1, 0]         §1 §
/// §{x} § §{x}       [0, 1, 0]      §0 §1 §0
/// §{bad label}      [0]            §{bad label}
/// ````
#[must_use]
pub fn analyze_template(template: &str) -> TemplateHoleAnalysis {
    let mut holes = Vec::new();
    let mut label_positions = BTreeMap::new();
    let mut pieces = Vec::new();
    let mut literal = String::new();
    let mut repeated_label = false;
    let mut next_auto_position = 0usize;
    let mut cursor = 0usize;

    // Character lengths and recognized fragment ends keep the cursor on UTF-8 boundaries,
    // so slicing never treats the multi-byte marker as a single byte.
    while cursor < template.len() {
        let Some(character) = template[cursor..].chars().next() else {
            break;
        };
        if character != '§' {
            literal.push(character);
            cursor += character.len_utf8();
            continue;
        }

        flush_literal(&mut pieces, &mut literal);

        let marker_end = cursor + character.len_utf8();
        if let Some((label, end)) = named_hole_at(template, marker_end) {
            let position = if let Some(first) = label_positions.get(label) {
                repeated_label = true;
                *first
            } else {
                let position = next_auto_position;
                next_auto_position = next_auto_position.saturating_add(1);
                label_positions.insert(label.to_owned(), position);
                position
            };
            holes.push(Hole {
                kind: HoleKind::Named(label.to_owned()),
                position,
            });
            pieces.push(ErasePiece::Sequential(position));
            cursor = end;
            continue;
        }

        if let Some((digits, end)) = indexed_hole_at(template, marker_end) {
            if let Ok(position) = digits.parse::<usize>() {
                holes.push(Hole {
                    kind: HoleKind::Index(position),
                    position,
                });
                pieces.push(ErasePiece::Explicit(digits.to_owned()));
            } else {
                // An unrepresentable numbered slot is ordinary literal text, not a hole.
                literal.push('§');
                literal.push_str(digits);
            }
            cursor = end;
            continue;
        }

        // A bare marker is the established automatic hole. This is also the
        // fallback for an invalid would-be label such as `§{a b}`: the marker
        // remains an ordinary hole and its following text remains literal.
        let position = next_auto_position;
        next_auto_position = next_auto_position.saturating_add(1);
        holes.push(Hole {
            kind: HoleKind::Auto,
            position,
        });
        pieces.push(ErasePiece::Sequential(position));
        cursor = marker_end;
    }

    flush_literal(&mut pieces, &mut literal);
    // A label repeated anywhere forces positional rendering everywhere. Rendering during
    // scanning would commit earlier holes to bare markers before that fact was available.
    let erased = render_erased(&pieces, repeated_label);

    TemplateHoleAnalysis {
        holes,
        label_positions,
        erased,
    }
}

/// One erased-output fragment collected during the scan.
///
/// Erasure is rendered only after the whole template is scanned because a
/// repeated label later in the text changes how every earlier sequential hole
/// must be spelled.
enum ErasePiece {
    /// Literal source text copied through unchanged.
    Literal(String),
    /// `§`, `§{label}`, or a repeated label. Rendered as `§<position>` when the
    /// template repeats a label, and as `§` otherwise.
    Sequential(usize),
    /// `§N`: the source digits are preserved.
    Explicit(String),
}

/// Move only nonempty literal runs into the fragment list, avoiding empty output fragments.
fn flush_literal(pieces: &mut Vec<ErasePiece>, literal: &mut String) {
    if !literal.is_empty() {
        pieces.push(ErasePiece::Literal(std::mem::take(literal)));
    }
}

/// Delay rendering until repeated labels are known: a later repeat requires earlier automatic
/// holes to be numbered too, otherwise consumers would advance their counters differently.
/// Fragments have no lexical separators added; a literal digit after an erased named hole can
/// therefore become adjacent to its positional marker. This is textual erasure, not re-lexing.
fn render_erased(pieces: &[ErasePiece], repeated_label: bool) -> String {
    let mut erased = String::new();
    for piece in pieces {
        match piece {
            ErasePiece::Literal(text) => erased.push_str(text),
            ErasePiece::Explicit(digits) => {
                erased.push('§');
                erased.push_str(digits);
            }
            ErasePiece::Sequential(position) => {
                erased.push('§');
                if repeated_label {
                    erased.push_str(&position.to_string());
                }
            }
        }
    }
    erased
}

/// Alias of `analyze_template`, with the same fallback, overflow, and ownership behavior.
#[must_use]
pub fn scan_template(template: &str) -> TemplateHoleAnalysis {
    analyze_template(template)
}

/// Recognize a braced identifier immediately after a marker and return its borrowed spelling
/// and the byte offset after `}`. `None` leaves the caller's automatic-hole fallback available.
fn named_hole_at(template: &str, marker_end: usize) -> Option<(&str, usize)> {
    if !template.get(marker_end..)?.starts_with('{') {
        return None;
    }
    let label_start = marker_end + '{'.len_utf8();
    let close_offset = template.get(label_start..)?.find('}')?;
    let close = label_start + close_offset;
    let label = template.get(label_start..close)?;
    is_identifier(label).then_some((label, close + '}'.len_utf8()))
}

/// Borrow a maximal ASCII digit run and its ending byte offset, without parsing the number.
/// `marker_end` must be a UTF-8 boundary supplied by the scanner; no digits yields `None`.
fn indexed_hole_at(template: &str, marker_end: usize) -> Option<(&str, usize)> {
    let bytes = template.as_bytes();
    let mut end = marker_end;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    (end > marker_end).then_some((&template[marker_end..end], end))
}

// This local Unicode character predicate keeps scanning independent of lexer/AST types.
// It accepts keyword spellings as labels and performs no identifier normalization; contextual
// keyword policy and labeled-actual validation belong to the consumer.
fn is_identifier(label: &str) -> bool {
    let mut characters = label.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    (first == '_' || first.is_alphabetic())
        && characters.all(|character| character == '_' || character.is_alphanumeric())
}
