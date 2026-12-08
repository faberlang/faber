//! Canonical HIR fingerprints used by checked Faber source re-emission.
//!
//! Takes one analyzed module with its own interner and type/index arenas and
//! returns ordered text segments. HIR is cloned for local shape normalization;
//! the input and its side tables are not mutated. Item kinds and annotations,
//! entry annotations, entry body, argument binding, and async posture participate.
//! Presentation-only annotation brace spelling is normalized to the canonical
//! bare form when an annotation has no fields or raw arguments.
//!
//! Debug renderings avoid a second field-by-field HIR walker, but make Debug
//! spelling part of this internal comparison protocol. Spans and source anchors
//! are erased; symbols resolve to text, type/index handles expand by content,
//! and selected identity families are renumbered across the whole fingerprint.
//! IDs in the normalized clone still address the original analysis's arenas.
//! Only explicit shape and spelling normalizations are applied. Equality is the
//! result of this comparison policy, not a general proof of runtime equivalence
//! or equality of every analysis side table.
//!
//! Unknown arena entries, unresolved symbols, and recursive arena expansion use
//! sentinel text rather than diagnostics; this is not an analyzed-state validator.
//! `compile::revalidate_emitted_output` owns re-analysis and turns a difference
//! into a refusal to return output, alongside authored-form and syntax checks.
//! This module performs no I/O and emits no diagnostics itself. Its text is an
//! ephemeral comparison format, not a stable digest or serialized HIR artifact.

use crate::driver::AnalyzedModule;
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral};
use radix_lexer::Symbol;
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::fmt::Write as _;

/// Identity namespaces whose raw numbers differ between analyses.
/// Each family gets an independent first-occurrence counter, shared by all segments.
const RENUMBERED_IDS: &[&str] = &["DefId", "HirId", "InferVar", "IndexVar"];

/// Presentation anchors carried inside HIR for trivia placement. They record
/// where authored text sat, not what the program does, so they are erased.
const ERASED_IDS: &[&str] = &["HirSourceAnchorId"];

/// Text patterns treated as equivalent by the fingerprint after ID rewriting.
///
/// These substitutions are applied to the complete rendered text, not parsed
/// Debug tokens. Keep the list explicit: each entry broadens accepted equality.
const ALIAS_NORMALIZATIONS: &[(&str, &str)] = &[
    // Canonical re-emission spells the output operation as `nota` rather than `scribe`.
    ("Output(Write, ", "Output(Print, "),
    // After anchor IDs and spans are erased, structural block-end markers
    // carry only presentation information and need not agree with `None`.
    ("Some(HirBlockEnd { id: _, span: _ })", "None"),
];

/// One ordered comparison segment; its label is only for locating a mismatch.
#[derive(Debug, Clone)]
pub(crate) struct MeaningSegment {
    /// Human label such as `item 3 (Color)` or `entry`; not compared for equality.
    /// An unrecognized item name is shown as `?`.
    pub label: String,
    /// Comparison text with spans erased and recognized identities normalized.
    /// Not source code, an artifact format, or a persistent hash.
    pub text: String,
}

/// First differing ordered segment, with bounded UTF-8 excerpts for diagnostics.
#[derive(Debug, Clone)]
pub(crate) struct MeaningDifference {
    /// Segment label where the difference starts.
    pub segment: String,
    /// Excerpt of the input's canonical form, or `<missing>` for an extra output segment.
    pub expected: String,
    /// Excerpt of the output's canonical form, or `<missing>` for a dropped segment.
    pub actual: String,
}

/// Build comparison segments from coherent analyzed HIR and its owning arenas.
///
/// Returns items in HIR order, then entry annotations and entry state. Even a
/// module with no items or entry produces the last two segments. A single
/// canonicalizer preserves identity relationships across segment boundaries;
/// callers must not reorder or independently canonicalize pieces for comparison.
/// Analysis and recovery-error rejection must have happened before this call.
/// Empty entry state remains explicit in the last segment, so losing an entry
/// is distinguishable from having no entry on either side.
///
/// # Panics
///
/// The float-normalization visitor indexes expression types directly and can
/// panic if they do not belong to `analysis.types`. Alias chains inspected there
/// must terminate. Later textual arena expansion has its own unknown/recursive
/// sentinels; they do not make malformed analyzed input safe.
pub(crate) fn meaning_fingerprint(analysis: &AnalyzedModule) -> Vec<MeaningSegment> {
    let mut hir = analysis.hir.clone();
    HandledBodyFlattener.visit_program_mut(&mut hir);
    FieldWalkAuthoredBodyCanonicalizer.visit_program_mut(&mut hir);
    MapAuthoredBodyOnly.visit_program_mut(&mut hir);
    BinaryFloatLiteralSpelling { types: &analysis.types }.visit_program_mut(&mut hir);
    normalize_empty_annotation_braces(&mut hir);
    normalize_nonselective_import_bindings(&mut hir);
    normalize_selective_import_bindings(&mut hir, &analysis.resolver);
    // The keyword head is represented as a `kernel`/`nucleum` annotation before stacked
    // annotations during re-analysis. Its source position is syntax, not declaration meaning;
    // normalize that marker to the trailing position while preserving all other annotation order.
    for item in &mut hir.items {
        let mut kernel_markers = Vec::new();
        item.annotations.retain(|annotation| {
            let family = analysis.interner.resolve(annotation.family);
            if matches!(family, "kernel" | "nucleum") {
                kernel_markers.push(annotation.clone());
                false
            } else {
                true
            }
        });
        item.annotations.extend(kernel_markers);
    }
    // Keep renumbering state across all items and the entry so a reference to
    // an earlier definition cannot be compared as a new independent identity.
    // Skip compiler-injected builtin item shells (`def_id.is_builtin()`): their
    // presence is gated by surface-spelling heuristics (`register_frame_types_if_needed`)
    // that can fire on one locale's library method name (e.g. `en` `Socket.send`
    // matching `meus` = `"send"`) and not on the target locale's projected name
    // (`la` `Nexus.mitte`), and `FaberCodegen` never emits them.
    let mut canon = Canonicalizer::new(analysis);
    let mut segments = Vec::with_capacity(hir.items.len() + 2);
    for (index, item) in hir
        .items
        .iter()
        .filter(|item| !item.def_id.is_builtin())
        .enumerate()
    {
        let text =
            canon.canonicalize(&format!("{:?}", item.kind)) + &canon.canonicalize(&format!("{:?}", item.annotations));
        segments.push(MeaningSegment { label: format!("item {index} ({})", item_name(&text)), text });
    }
    segments.push(MeaningSegment {
        label: "entry annotations".to_owned(),
        text: canon.canonicalize(&format!("{:?}", hir.entry_annotations)),
    });
    let entry = format!("{:?} args={:?} async={}", hir.entry, hir.entry_args_name, hir.entry_is_async);
    segments.push(MeaningSegment { label: "entry".to_owned(), text: canon.canonicalize(&entry) });
    segments
}

/// Reduce each non-selective import item to its effective local binding.
///
/// A module import's authored `name` plus `alias` pair (the retired
/// `name as alias` tail, the `* as alias` wildcard) and the canonical
/// `let <local>` form bind the same local name, so the fingerprint compares
/// the effective binding. Selective imports keep `name` (the exported member)
/// and `alias` distinct: which member is imported is meaning, not spelling.
fn normalize_nonselective_import_bindings(hir: &mut radix_hir::HirModule) {
    for item in &mut hir.items {
        if let HirItemKind::Import(import) = &mut item.kind
            && !import.selective
        {
            for imported in &mut import.items {
                if let Some(alias) = imported.alias.take() {
                    imported.name = alias;
                }
            }
        }
    }
}

/// Canonicalize selective import member spellings so cross-locale conversion
/// compares the imported library identity rather than its source-locale surface.
///
/// An explicit alias matching the canonical export name is semantically identical
/// to an unaliased import and collapses to `None`.
fn normalize_selective_import_bindings(hir: &mut radix_hir::HirModule, resolver: &crate::semantic::Resolver) {
    for item in &mut hir.items {
        if let HirItemKind::Import(import) = &mut item.kind
            && import.selective
        {
            for imported in &mut import.items {
                let canonical = resolver.imported_export_canonical_name(import.path, imported.name);
                imported.name = canonical;
                if imported.alias == Some(canonical) {
                    imported.alias = None;
                }
            }
        }
    }
}

/// Remove empty annotation brace spelling from the comparison clone.
///
/// The canonical emitter writes a bare marker for both authored `@ name` and
/// `@ name { }`; the distinction is presentation-only and cannot survive a
/// canonical round trip. Annotations with fields or raw arguments retain their
/// brace shape because it remains part of the emitted syntax.
fn normalize_empty_annotation_braces(hir: &mut radix_hir::HirModule) {
    for annotation in hir
        .items
        .iter_mut()
        .flat_map(|item| item.annotations.iter_mut())
        .chain(hir.entry_annotations.iter_mut())
    {
        if annotation.fields.is_empty() && annotation.raw_args.is_empty() {
            annotation.brace_authored = false;
        }
    }
}

/// Remove a handled body's statement-free wrapper around a tail block.
///
/// Standalone handled blocks and attached handlers can lower the same body with
/// different wrapper shapes. Only the empty-statement, tail-is-block case is
/// flattened; handlers and surrounding expression facts remain in the clone.
struct HandledBodyFlattener;

impl HirVisitorMut for HandledBodyFlattener {
    /// Leave non-block tails intact; only statement-free block wrappers are interchangeable.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Normalize children first so nested handled expressions are compared
        // under the same policy before this body's wrapper is removed.
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Handled { body, .. } = &mut expr.kind
            && body.statements.is_empty()
            && let Some(tail) = body.expr.take()
        {
            match tail.kind {
                HirExpressionKind::Block(inner) => *body = inner,
                kind => body.expr = Some(Box::new(HirExpression { kind, ..*tail })),
            }
        }
    }
}

/// Compare maps by their authored syntax, not their specialized execution clones.
struct MapAuthoredBodyOnly;

impl HirVisitorMut for MapAuthoredBodyOnly {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::MapFields { steps, .. } = &mut expr.kind {
            steps.clear();
        }
        walk_expr_mut(self, expr);
    }
}

/// A nonempty field walk's authored body stays untyped while its checked steps
/// canonicalize intrinsic method spellings.
///
/// On a cross-locale re-emission, an intrinsic method in `authored_body` keeps
/// the authored surface spelling (such as `append` vs `appende`), whereas the
/// checked steps hold the canonical intrinsic symbol. Project those canonical
/// method symbols from all steps onto `authored_body` by `Span` without
/// replacing `authored_body` with `steps[0]`, so every `match` arm in
/// `authored_body` remains part of the meaning fingerprint even when per-step
/// bodies are pruned.
struct FieldWalkAuthoredBodyCanonicalizer;

impl HirVisitorMut for FieldWalkAuthoredBodyCanonicalizer {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::ForFields { authored_body, steps, .. } = &mut expr.kind
            && !steps.is_empty()
        {
            let mut collector = FieldWalkMethodCollector::default();
            for step in steps {
                collector.visit_block(&step.body);
            }
            let mut projector = FieldWalkMethodProjector { methods: &collector.methods };
            projector.visit_block_mut(authored_body);
        }
    }
}

#[derive(Default)]
struct FieldWalkMethodCollector {
    methods: FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitor for FieldWalkMethodCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(_, name, ..) = &expr.kind {
            self.methods
                .entry((expr.span.start, expr.span.end))
                .or_insert(*name);
        }
        if let HirExpressionKind::ForFields { source, steps, .. } = &expr.kind {
            // Skip `authored_body` (which is untyped and retains authored
            // spellings) so checked `steps` win for nested field walks.
            self.visit_expr(source);
            for step in steps {
                self.visit_block(&step.body);
            }
        } else {
            walk_expr(self, expr);
        }
    }
}

struct FieldWalkMethodProjector<'a> {
    methods: &'a FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitorMut for FieldWalkMethodProjector<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::MethodCall(_, name, ..) = &mut expr.kind
            && let Some(&resolved) = self.methods.get(&(expr.span.start, expr.span.end))
        {
            *name = resolved;
        }
    }
}

/// Binary-float literal spelling is not meaning.
///
/// Typecheck retypes an integer constant in a `fractus` slot to
/// `Float(value)`; the emitter spells it `2.0`, which re-parses as
/// `FloatText { value, text: "2.0" }`. For a binary float the `text` carries
/// nothing the `value` does not (only decimal widths scale from the digits),
/// so both shapes render as `Float(value)`. The value still compares, so a
/// different number is still a different program; decimal-typed literals keep
/// their text.
struct BinaryFloatLiteralSpelling<'a> {
    /// Original analysis arena: the cloned HIR retains its type handles.
    types: &'a TypeTable,
}

impl BinaryFloatLiteralSpelling<'_> {
    /// Follow aliases to the two binary-float carriers accepted for text erasure.
    /// IDs must be valid and aliases acyclic; decimal and other types return false.
    fn is_binary_float(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => return true,
                _ => return false,
            }
        }
    }
}

impl HirVisitorMut for BinaryFloatLiteralSpelling<'_> {
    /// Erase only proven binary-float text; a missing type leaves the literal unchanged.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        if let HirExpressionKind::Literal(HirLiteral::FloatText { value, .. }) = &expr.kind
            && expr.ty.is_some_and(|ty| self.is_binary_float(ty))
        {
            expr.kind = HirExpressionKind::Literal(HirLiteral::Float(*value));
        }
    }
}

/// Compare segment text in order, ignoring labels except when reporting a difference.
///
/// `None` means equal segment counts and byte-identical normalized text, including
/// two empty slices. It does not independently validate either fingerprint.
/// The first mismatch or missing segment wins; excerpts show surrounding text,
/// with ellipses for truncation and `<missing>` for a segment absent on one side.
pub(crate) fn first_meaning_difference(
    expected: &[MeaningSegment],
    actual: &[MeaningSegment],
) -> Option<MeaningDifference> {
    for (index, want) in expected.iter().enumerate() {
        let Some(got) = actual.get(index) else {
            return Some(MeaningDifference {
                segment: want.label.clone(),
                expected: excerpt(&want.text, 0),
                actual: "<missing>".to_owned(),
            });
        };
        if want.text != got.text {
            let at = first_divergent_byte(&want.text, &got.text);
            return Some(MeaningDifference {
                segment: want.label.clone(),
                expected: excerpt(&want.text, at),
                actual: excerpt(&got.text, at),
            });
        }
    }
    actual.get(expected.len()).map(|extra| MeaningDifference {
        segment: extra.label.clone(),
        expected: "<missing>".to_owned(),
        actual: excerpt(&extra.text, 0),
    })
}

/// Extract a best-effort declaration name from normalized Debug text, or `?`.
/// This is diagnostic decoration, not an identity or part of the equality test.
fn item_name(text: &str) -> &str {
    // Declarations render as `Kind(HirX { name: Symbol("Foo"), ... })`.
    text.split_once("name: Symbol(\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or("?", |(name, _)| name)
}

/// Locate the first unequal byte or shared-prefix end, backed up to a UTF-8
/// boundary in `left` so diagnostic excerpts do not start within a character.
fn first_divergent_byte(left: &str, right: &str) -> usize {
    let mut at = left
        .bytes()
        .zip(right.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| left.len().min(right.len()));
    while at > 0 && !left.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// Show up to 60 bytes before and 100 after a difference, extending the window
/// to UTF-8 boundaries. `at` must be within the text; omitted context gets ellipses.
fn excerpt(text: &str, at: usize) -> String {
    const BEFORE: usize = 60;
    const AFTER: usize = 100;
    let mut start = at.saturating_sub(BEFORE);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (at + AFTER).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if end < text.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", &text[start..end])
}

/// Per-fingerprint state for resolving arena contents and preserving ID equality.
/// Debug names recognized by `try_rewrite` are a protocol, not Rust reflection.
struct Canonicalizer<'a> {
    /// Coherent owner of all symbol, type, and index handles being rendered.
    analysis: &'a AnalyzedModule,
    /// Original identity to first-occurrence number, separately for each family.
    renumbered: FxHashMap<(&'static str, u64), usize>,
    /// Next available number in each identity family.
    counters: FxHashMap<&'static str, usize>,
    /// Completed expansions keyed by `(is_type, arena_index)`; false denotes an index.
    arena_text: FxHashMap<(bool, u32), String>,
    /// Active expansions; re-entry yields `<recursive>` rather than infinite descent.
    in_progress: Vec<(bool, u32)>,
}

impl<'a> Canonicalizer<'a> {
    /// Start fresh numbering and expansion caches for one complete module.
    fn new(analysis: &'a AnalyzedModule) -> Self {
        Self {
            analysis,
            renumbered: FxHashMap::default(),
            counters: FxHashMap::default(),
            arena_text: FxHashMap::default(),
            in_progress: Vec::new(),
        }
    }

    /// Normalize recognized IDs first, then apply whole-text alias substitutions.
    ///
    /// Unlike ID rewriting, alias replacement does not track quoted payloads.
    /// A matching substring inside a literal is therefore replaced as well.
    fn canonicalize(&mut self, debug: &str) -> String {
        let mut out = self.canonicalize_ids(debug);
        for (alias, canonical) in ALIAS_NORMALIZATIONS {
            if out.contains(alias) {
                out = out.replace(alias, canonical);
            }
        }
        out
    }

    /// Scan Debug text at UTF-8 boundaries, rewriting only outside double-quoted
    /// strings. Backslash escape tracking keeps embedded quotes from ending a string.
    fn canonicalize_ids(&mut self, debug: &str) -> String {
        let mut out = String::with_capacity(debug.len());
        let mut index = 0;
        let mut in_string = false;
        let mut escaped = false;
        while let Some(ch) = debug[index..].chars().next() {
            if !in_string && let Some(consumed) = self.try_rewrite(debug, index, &mut out) {
                index += consumed;
                continue;
            }
            out.push(ch);
            index += ch.len_utf8();
            // ID-looking text inside a quoted payload is data, not an arena
            // reference. Only this ID-scanning step preserves it verbatim.
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
            } else if ch == '"' {
                in_string = true;
            }
        }
        out
    }

    /// Rewrite a recognized span or unsigned numeric handle at a word boundary.
    ///
    /// `index` must point to a nonempty suffix at a UTF-8 boundary outside a
    /// quoted string. Returns bytes consumed, or `None` for unmatched forms,
    /// unrecognized families, or numbers outside the accepted integer range.
    /// Unknown forms remain literal text rather than being silently erased.
    /// Span rewriting recognizes the Debug prefix and consumes through the next
    /// closing brace; it does not parse or validate the span's numeric fields.
    fn try_rewrite(&mut self, debug: &str, index: usize, out: &mut String) -> Option<usize> {
        let rest = &debug[index..];
        let starts_word = index == 0 || {
            let prev = debug.as_bytes()[index - 1];
            !(prev.is_ascii_alphanumeric() || prev == b'_')
        };
        if !starts_word || !rest.as_bytes()[0].is_ascii_uppercase() {
            return None;
        }
        if let Some(after) = rest.strip_prefix("Span { start: ") {
            let close = after.find('}')?;
            out.push('_');
            return Some("Span { start: ".len() + close + 1);
        }
        let open = rest.find('(')?;
        let head = &rest[..open];
        if !head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        let digits_len = rest[open + 1..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        if digits_len == 0 || rest.as_bytes().get(open + 1 + digits_len) != Some(&b')') {
            return None;
        }
        let value: u64 = rest[open + 1..open + 1 + digits_len].parse().ok()?;
        let consumed = open + 2 + digits_len;
        match head {
            "Symbol" => {
                let strings = self.analysis.interner.strings();
                match usize::try_from(value).ok().and_then(|i| strings.get(i)) {
                    Some(text) => {
                        out.push_str("Symbol(");
                        write!(out, "{text:?}").ok();
                        out.push(')');
                    }
                    None => out.push_str("Symbol(<unresolved>)"),
                }
            }
            "TypeId" | "IndexId" => {
                let id = u32::try_from(value).ok()?;
                let is_type = head == "TypeId";
                let text = self.arena_text(is_type, id);
                out.push_str(if is_type { "Type(" } else { "Index(" });
                out.push_str(&text);
                out.push(')');
            }
            _ if ERASED_IDS.contains(&head) => out.push('_'),
            _ => {
                let family = RENUMBERED_IDS.iter().find(|family| **family == head)?;
                let next = self.counters.entry(family).or_default();
                let number = *self.renumbered.entry((family, value)).or_insert_with(|| {
                    let assigned = *next;
                    *next += 1;
                    assigned
                });
                out.push_str(family);
                out.push('#');
                out.push_str(&number.to_string());
            }
        }
        Some(consumed)
    }

    /// Expand a type (`is_type == true`) or index expression using its own arena.
    ///
    /// Completed expansions are memoized. Re-entering an active key yields
    /// `<recursive>`; an out-of-range key yields `<unknown>`. These sentinels
    /// participate in equality and do not themselves reject malformed input.
    /// Nested handle expansions share the caller's renumbering state; the cache
    /// must remain local to this fingerprint and its first-occurrence numbering.
    fn arena_text(&mut self, is_type: bool, id: u32) -> String {
        let key = (is_type, id);
        if let Some(text) = self.arena_text.get(&key) {
            return text.clone();
        }
        if self.in_progress.contains(&key) {
            return "<recursive>".to_owned();
        }
        let types = &self.analysis.types;
        let index = id as usize;
        let debug = if is_type && index < types.type_count() {
            match types.get(radix_types::TypeId(id)) {
                // Record fields are a hash map keyed by analysis-local symbol
                // handles; list them in a stable order after resolving names.
                radix_types::Type::Record(fields) => {
                    let mut entries: Vec<(&str, radix_types::TypeId)> = fields
                        .iter()
                        .map(|(name, ty)| {
                            let text = self
                                .analysis
                                .interner
                                .strings()
                                .get(name.0 as usize)
                                .map_or("<unresolved>", String::as_str);
                            (text, *ty)
                        })
                        .collect();
                    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                    let rendered = entries
                        .iter()
                        .map(|(name, ty)| format!("{name:?}: {ty:?}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("Record {{{rendered}}}")
                }
                ty => format!("{ty:?}"),
            }
        } else if !is_type && index < types.index_count() {
            format!("{:?}", types.get_index(radix_types::IndexId(id)))
        } else {
            return "<unknown>".to_owned();
        };
        // Register before descending into referenced handles. Cache only a
        // completed expansion so cycles cannot masquerade as finished entries.
        self.in_progress.push(key);
        let text = self.canonicalize(&debug);
        self.in_progress.pop();
        self.arena_text.insert(key, text.clone());
        text
    }
}
