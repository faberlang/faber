//! Read-only projections of promoted annotation syntax into consumer-facing fields.
//!
//! Braced records and raw statement tokens arrive from the parser with their original
//! `Interner`. These helpers recognize `nondum`, `radix`, `verte`, `protecta`, and `shader_contract` without
//! rewriting the AST or establishing placement, target support, or resolved type meaning.
//! Symbols still belong to that interner; only the `allowed` type list borrows AST nodes.
//! Family and field names must already use the canonical keys compared here; reader-locale
//! spelling normalization belongs to the parser, not these projections.
//!
//! Optional views intentionally conflate an unrelated annotation with an unusable payload.
//! The strict `radix` views instead return [`AnnotationView::Malformed`] so semantic
//! validation can reject a recognized bad directive rather than silently skip it. Neither
//! form emits diagnostics, changes side tables, reads files, or launches tools. Callers
//! must supply coherent symbols: `Interner::resolve` panics for an out-of-range symbol.
//!
//! `braced_annotation.rs` owns family matching; `radix-semantic/src/radix_lane.rs` consumes
//! strict views, while `radix-semantic/src/lower/annotation.rs` builds HIR annotations.
//! [`verte_rust_methodus`] is a spelling selector, not a backend-availability check.

use crate::{
    Annotation, AnnotationFamily, AnnotationField, AnnotationFieldKey, AnnotationFieldValue,
    AnnotationKind, AnnotationStmt, BracedAnnotation, TypeExpr,
};
use radix_lexer::{Interner, KeywordId, Symbol, Token, TokenKind};

/// Recognition outcome that keeps an unrelated form distinct from invalid recognized syntax.
///
/// `Valid` proves only the field-shape checks performed by the producing helper, not
/// semantic legality. Consumers requiring rejection must handle `Malformed` explicitly.
#[derive(Debug, Clone, Copy)]
pub enum AnnotationView<T> {
    /// This helper does not claim the annotation or directive; another recognizer may handle it.
    Absent,
    /// The recognized fields meet this helper's shape checks and are ready for consumer
    /// validation.
    Valid(T),
    /// A recognized directive failed a shape check; retain these facts for a diagnostic.
    Malformed(InvalidAnnotationView),
}

/// Diagnostic facts for a recognized annotation with an unusable payload.
///
/// No diagnostic is emitted here; the consumer chooses severity and diagnostic code
/// and can use `issue` as a machine-readable argument rather than matching prose.
#[derive(Debug, Clone, Copy)]
pub struct InvalidAnnotationView {
    /// Human-readable annotation family or directive label used in diagnostic arguments.
    pub annotation: &'static str,
    /// Stable issue key identifying the failed field-shape requirement.
    pub issue: &'static str,
    /// Source byte span of the bad field, or the family name for a missing field.
    pub span: radix_lexer::Span,
}

/// Extracted `@ nondum` target and explanation, not a validity certificate.
///
/// Missing or wrongly shaped fields yield `None`. In a braced view a present invalid
/// field still has a span; statement views record spans only for accepted tokens.
pub struct UnimplementedView {
    /// First identifier-valued target, or `None` if absent or not an identifier.
    pub target: Option<Symbol>,
    /// First string-valued explanation, or `None` if absent or not a string.
    pub ratio: Option<Symbol>,
    /// Target field span for braced syntax or accepted target-token span for statement syntax.
    pub target_span: Option<radix_lexer::Span>,
    /// Explanation field span for braced syntax or accepted string-token span for statement
    /// syntax.
    pub ratio_span: Option<radix_lexer::Span>,
}

/// A shader contract role and its source token span.
pub struct ShaderContractView {
    /// Unvalidated role symbol.
    pub role: Symbol,
    /// Span of the string token.
    pub span: radix_lexer::Span,
}

/// Recognize exactly one string argument on a shader contract statement.
#[must_use]
pub fn shader_contract_from_stmt(stmt: &AnnotationStmt) -> Option<ShaderContractView> {
    if stmt.family != Some(AnnotationFamily::ShaderContract) {
        return None;
    }
    let [token] = stmt.args.as_slice() else {
        return None;
    };
    let TokenKind::String(role) = token.kind else {
        return None;
    };
    Some(ShaderContractView {
        role,
        span: token.span,
    })
}

/// Extracted lane string and its diagnostic location.
///
/// The lane name is not checked against the supported semantic lane set here.
pub struct RadixLaneView {
    /// Unvalidated lane string symbol in the caller's interner.
    pub lane: Symbol,
    /// Whole field span for braced syntax, or string-token span for statement syntax.
    pub span: radix_lexer::Span,
}

/// Type-parameter domain view borrowing allowed type expressions from a braced annotation.
///
/// The order of repeated `allowed` fields is retained. The permissive producer may
/// return an empty domain; the strict producer requires at least one well-shaped type.
/// Neither resolves the parameter or proves that the allowed types are concrete.
pub struct RadixTypeView<'a> {
    /// Unresolved type-parameter name in the caller's interner.
    pub param: Symbol,
    /// Borrowed type-position payloads in field order; empty is possible only in the permissive
    /// view.
    pub allowed: Vec<&'a TypeExpr>,
    /// Whole `param` field span, not merely the identifier span.
    pub param_span: radix_lexer::Span,
}

/// Extracted target and optional rename/template payload for `@ verte`.
///
/// The braced form may contain both payloads or neither; this view does not enforce
/// mutual exclusion. Symbols are copied, while `forma_spelling` owns its text.
pub struct TranslateView {
    /// Unvalidated target identifier; target aliases are not normalized.
    pub target: Symbol,
    /// String rename payload, or `None` when missing or not a string.
    pub methodus: Option<Symbol>,
    /// Owned template text, or `None` when absent or unusable.
    ///
    /// Statement tokens are rendered approximately, not as a lossless source slice.
    pub forma_spelling: Option<String>,
    /// Target field span for braced syntax, or first argument-token span for statement syntax.
    pub target_span: radix_lexer::Span,
    /// Rename field span if valid, otherwise template field span if present,
    /// otherwise target span. For statement syntax this is the first payload
    /// token only, not the full template.
    pub payload_span: radix_lexer::Span,
}

/// Extracted declaration deprecation metadata from `@ faber deprecated` (`la`: `@ faber obsoletum`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeprecationView {
    /// Optional version introduced (`since` / `ex`).
    pub since: Option<Symbol>,
    /// Optional human explanation (`note` / `ratio`).
    pub note: Option<Symbol>,
    /// Optional replacement hint (`replace` / `pro`).
    pub replace: Option<Symbol>,
    /// Optional retirement edition name (`retired` / `finis`).
    pub retired: Option<Symbol>,
    /// Source span of `retired` / `finis` when present.
    pub retired_span: Option<radix_lexer::Span>,
    /// Whole annotation span for fallback diagnostics.
    pub span: radix_lexer::Span,
}

/// Extracted scoped diagnostic directive view from `@ faber allow/warn/deny(...)`.
#[derive(Debug, Clone)]
pub struct DiagnosticDirectiveView<'a> {
    /// Selected policy level (`Allow`, `Warn`, or `Deny`).
    pub level: crate::DiagnosticDirectiveLevel,
    /// Borrowed target list in source order.
    pub targets: &'a [crate::DiagnosticDirectiveTarget],
    /// Directive word span.
    pub directive_span: radix_lexer::Span,
}

/// Extracted `@ faber kernel { suffix = "..." }` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaberKernelView {
    /// Emitted device-entry symbol suffix (`suffix = "..."`).
    pub suffix: Symbol,
    /// Source span of the `suffix` value literal.
    pub suffix_span: radix_lexer::Span,
    /// Whole annotation span for fallback diagnostics.
    pub span: radix_lexer::Span,
}

/// Strict decoder for `@ faber deprecated` (`la`: `@ faber obsoletum`).
///
/// Returns `Absent` for any other annotation, `Malformed` when a recognized deprecation
/// annotation carries invalid keys/values, and `Valid(DeprecationView)` otherwise.
#[must_use]
pub fn deprecation_view_strict(annotation: &Annotation) -> AnnotationView<DeprecationView> {
    let AnnotationKind::FaberDeprecated(dep) = &annotation.kind else {
        return AnnotationView::Absent;
    };
    if let Some((_, span)) = &dep.malformed {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ faber deprecated",
            issue: "invalid_deprecation_payload",
            span: *span,
        });
    }
    AnnotationView::Valid(DeprecationView {
        since: dep.since,
        note: dep.note,
        replace: dep.replace,
        retired: dep.retired,
        retired_span: dep.retired_span,
        span: annotation.span,
    })
}

/// Strict decoder for `@ faber allow/warn/deny(...)` (`la`: `permitte`/`mone`/`nega`).
///
/// Returns `Absent` for other annotations, `Malformed` for an empty target list,
/// and `Valid(DiagnosticDirectiveView)` otherwise.
#[must_use]
pub fn diagnostic_directive_view_strict(
    annotation: &Annotation,
) -> AnnotationView<DiagnosticDirectiveView<'_>> {
    let AnnotationKind::FaberDiagnostic(diag) = &annotation.kind else {
        return AnnotationView::Absent;
    };
    if diag.targets.is_empty() {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ faber",
            issue: "empty_diagnostic_targets",
            span: diag.directive_span,
        });
    }
    AnnotationView::Valid(DiagnosticDirectiveView {
        level: diag.level,
        targets: &diag.targets,
        directive_span: diag.directive_span,
    })
}

/// Strict decoder for `@ faber kernel { suffix = "..." }`.
///
/// Returns `Absent` for other annotations, `Malformed` when the payload has
/// structural errors or omits `suffix`, and `Valid(FaberKernelView)` otherwise.
#[must_use]
pub fn faber_kernel_view_strict(annotation: &Annotation) -> AnnotationView<FaberKernelView> {
    let AnnotationKind::FaberKernel(kernel) = &annotation.kind else {
        return AnnotationView::Absent;
    };
    if let Some((_, span)) = &kernel.malformed {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ faber kernel",
            issue: "invalid_kernel_directive_payload",
            span: *span,
        });
    }
    let Some(suffix) = kernel.suffix else {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ faber kernel",
            issue: "missing_kernel_suffix",
            span: annotation.span,
        });
    };
    AnnotationView::Valid(FaberKernelView {
        suffix,
        suffix_span: kernel.suffix_span.unwrap_or(annotation.span),
        span: annotation.span,
    })
}

/// Project the first `target` and `ratio` fields of a braced `nondum` annotation.
///
/// Returns `None` only for a different family. Missing or invalid fields become
/// optional values; unknown and duplicate fields are not rejected.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
pub fn braced_nondum_view(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> Option<UnimplementedView> {
    if !crate::braced_family_is(braced, interner, AnnotationFamily::Unimplemented) {
        return None;
    }
    let target_field = find_field(braced, AnnotationFieldKey::Target, interner);
    let ratio_field = find_field(braced, AnnotationFieldKey::Reason, interner);
    Some(UnimplementedView {
        target: target_field.and_then(ident_symbol_from_field),
        ratio: ratio_field.and_then(string_from_field),
        target_span: target_field.map(|field| field.span),
        ratio_span: ratio_field.map(|field| field.span),
    })
}

/// Extract a string-valued `lane` from a braced `radix` annotation.
///
/// Returns `None` for another family, a missing lane, or a non-string first lane
/// field. Use [`braced_radix_lane_view_strict`] when malformed input must be diagnosed.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn braced_radix_lane_view(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> Option<RadixLaneView> {
    if !braced
        .family
        .is_some_and(AnnotationFamily::is_faber_or_radix)
    {
        return None;
    }
    let lane_field = find_field(braced, AnnotationFieldKey::Lane, interner)?;
    let lane = string_from_field(lane_field)?;
    Some(RadixLaneView {
        lane,
        span: lane_field.span,
    })
}

/// Recognize a braced `radix` lane directive without swallowing a bad lane value.
///
/// Returns `Absent` for another family or no `lane` field, `Malformed` for a
/// non-string first lane field, and `Valid` otherwise. Extra fields and later
/// duplicates are ignored; the lane vocabulary is validated by the consumer.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn braced_radix_lane_view_strict(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> AnnotationView<RadixLaneView> {
    if !braced
        .family
        .is_some_and(AnnotationFamily::is_faber_or_radix)
    {
        return AnnotationView::Absent;
    }
    let Some(lane_field) = find_field(braced, AnnotationFieldKey::Lane, interner) else {
        return AnnotationView::Absent;
    };
    match string_from_field(lane_field) {
        Some(lane) => AnnotationView::Valid(RadixLaneView {
            lane,
            span: lane_field.span,
        }),
        None => AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ radix lane",
            issue: "non_string_lane_value",
            span: lane_field.span,
        }),
    }
}

/// Borrow the domain of a braced `radix` type-parameter directive.
///
/// Returns `None` for another family, any `lane` field, or a missing/non-identifier
/// first `param`. Repeated `allowed` fields contribute only type-position values,
/// in field order; invalid values are skipped and an empty result is permitted.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn braced_radix_typus_view<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> Option<RadixTypeView<'a>> {
    if !braced
        .family
        .is_some_and(AnnotationFamily::is_faber_or_radix)
    {
        return None;
    }
    // A lane field claims the directive even when its value is invalid; do not reinterpret it
    // as a type domain and hide the lane error from the strict lane recognizer.
    if find_field(braced, AnnotationFieldKey::Lane, interner).is_some() {
        return None;
    }
    let param_field = find_field(braced, AnnotationFieldKey::Param, interner)?;
    let param = ident_symbol_from_field(param_field)?;
    let allowed = braced
        .fields
        .iter()
        .filter(|field| field.key == Some(AnnotationFieldKey::Allowed))
        .filter_map(|field| type_from_field(field))
        .collect();
    Some(RadixTypeView {
        param,
        allowed,
        param_span: param_field.span,
    })
}

/// Borrow a braced `radix` type domain, preserving recognized failures for diagnostics.
///
/// Returns `Absent` for another family or any `lane` field. Otherwise requires an
/// identifier-valued first `param` and at least one `allowed` field, all in type
/// position. Missing directive/parameter/domain or any non-type domain value returns
/// `Malformed` at the offending field or family name. Unknown fields are ignored.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn braced_radix_typus_view_strict<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> AnnotationView<RadixTypeView<'a>> {
    if !braced
        .family
        .is_some_and(AnnotationFamily::is_faber_or_radix)
    {
        return AnnotationView::Absent;
    }
    // A lane field claims the directive even when its value is invalid; do not reinterpret it
    // as a type domain and hide the lane error from the strict lane recognizer.
    if find_field(braced, AnnotationFieldKey::Lane, interner).is_some() {
        return AnnotationView::Absent;
    }
    // The backward companion request (`backward`, with its optional `wrt` selection) is
    // spelled by field name rather than a typed field key, and claims the directive the
    // same way; its own parser reports a malformed payload.
    if braced_has_named_field(braced, "backward", interner)
        || braced_has_named_field(braced, "wrt", interner)
    {
        return AnnotationView::Absent;
    }
    if find_field(braced, AnnotationFieldKey::Param, interner).is_none()
        && find_field(braced, AnnotationFieldKey::Allowed, interner).is_none()
    {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ radix",
            issue: "missing_directive",
            span: braced.name.span,
        });
    }

    let Some(param_field) = find_field(braced, AnnotationFieldKey::Param, interner) else {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ radix typus",
            issue: "missing_type_param",
            span: braced.name.span,
        });
    };
    let Some(param) = ident_symbol_from_field(param_field) else {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ radix typus",
            issue: "non_identifier_type_param",
            span: param_field.span,
        });
    };

    let allowed_fields = braced
        .fields
        .iter()
        .filter(|field| field.key == Some(AnnotationFieldKey::Allowed))
        .collect::<Vec<_>>();
    if allowed_fields.is_empty() {
        return AnnotationView::Malformed(InvalidAnnotationView {
            annotation: "@ radix typus",
            issue: "empty_radix_typus_domain",
            span: braced.name.span,
        });
    }

    let mut allowed = Vec::with_capacity(allowed_fields.len());
    for field in allowed_fields {
        let Some(ty) = type_from_field(field) else {
            return AnnotationView::Malformed(InvalidAnnotationView {
                annotation: "@ radix typus",
                issue: "non_type_allowed",
                span: field.span,
            });
        };
        allowed.push(ty);
    }

    AnnotationView::Valid(RadixTypeView {
        param,
        allowed,
        param_span: param_field.span,
    })
}

/// Project a braced `verte` target with optional rename and template payloads.
///
/// Returns `None` for another family or a missing/non-identifier first target.
/// Only the first field of each name is read. Wrongly shaped payloads become
/// `None`; both payloads may coexist and neither is required. Template strings
/// are copied from the supplied interner.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
pub fn braced_verte_view(braced: &BracedAnnotation, interner: &Interner) -> Option<TranslateView> {
    if !crate::braced_family_is(braced, interner, AnnotationFamily::Translate) {
        return None;
    }
    let target_field = find_field(braced, AnnotationFieldKey::Target, interner)?;
    let target = ident_symbol_from_field(target_field)?;
    let methodus_field = find_field(braced, AnnotationFieldKey::Method, interner);
    let methodus = methodus_field.and_then(string_from_field);
    let forma_field = find_field(braced, AnnotationFieldKey::Template, interner);
    let forma_spelling = forma_field
        .and_then(string_from_field)
        .map(|sym| interner.resolve(sym).to_owned());
    let payload_span = methodus
        .and_then(|_| methodus_field.map(|field| field.span))
        .or_else(|| forma_field.map(|field| field.span))
        .unwrap_or(target_field.span);
    Some(TranslateView {
        target,
        methodus,
        forma_spelling,
        target_span: target_field.span,
        payload_span,
    })
}

/// Extract the first identifier and first string from raw `nondum` arguments.
///
/// Returns `None` only for a different family. Tokens of other kinds and later
/// identifiers/strings are ignored regardless of position; missing values and
/// their spans remain `None`.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn nondum_from_stmt(stmt: &AnnotationStmt, _interner: &Interner) -> Option<UnimplementedView> {
    if stmt.family != Some(AnnotationFamily::Unimplemented) {
        return None;
    }
    let mut target = None;
    let mut ratio = None;
    let mut target_span = None;
    let mut ratio_span = None;
    for arg in &stmt.args {
        match arg.kind {
            TokenKind::Ident(symbol) if target.is_none() => {
                target = Some(symbol);
                target_span = Some(arg.span);
            }
            TokenKind::String(symbol) if ratio.is_none() => {
                ratio = Some(symbol);
                ratio_span = Some(arg.span);
            }
            _ => {}
        }
    }
    Some(UnimplementedView {
        target,
        ratio,
        target_span,
        ratio_span,
    })
}

/// Recognize exactly `radix lane STRING` in raw statement syntax.
///
/// Returns `None` for another family, a different directive, missing or wrongly
/// shaped arguments, or any trailing token. The returned string is not checked
/// against supported lanes.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn radix_lane_from_stmt(stmt: &AnnotationStmt, interner: &Interner) -> Option<RadixLaneView> {
    if !stmt.family.is_some_and(AnnotationFamily::is_faber_or_radix) {
        return None;
    }
    let directive = stmt.args.first()?;
    let TokenKind::Ident(symbol) = directive.kind else {
        return None;
    };
    if AnnotationFieldKey::from_symbol(symbol, interner) != Some(AnnotationFieldKey::Lane) {
        return None;
    }
    let value = stmt.args.get(1)?;
    let TokenKind::String(lane) = value.kind else {
        return None;
    };
    if stmt.args.len() > 2 {
        return None;
    }
    Some(RadixLaneView {
        lane,
        span: value.span,
    })
}

/// Extract a target identifier followed by a rename string or template token tail.
///
/// Returns `None` for another family, a non-identifier target, or no payload. A
/// string in the second slot selects rename form and any later tokens are ignored.
/// Otherwise all tokens after the target are rendered with single-space separators;
/// this loses original trivia, literal delimiters, and some token spellings.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn verte_from_stmt(stmt: &AnnotationStmt, interner: &Interner) -> Option<TranslateView> {
    if stmt.family != Some(AnnotationFamily::Translate) {
        return None;
    }
    let target_token = stmt.args.first()?;
    let TokenKind::Ident(target) = target_token.kind else {
        return None;
    };
    let payload = stmt.args.get(1)?;
    match payload.kind {
        TokenKind::String(methodus) => Some(TranslateView {
            target,
            methodus: Some(methodus),
            forma_spelling: None,
            target_span: target_token.span,
            payload_span: payload.span,
        }),
        _ if stmt.args.len() > 1 => Some(TranslateView {
            target,
            methodus: None,
            forma_spelling: Some(token_args_to_source(&stmt.args[1..], interner)),
            target_span: target_token.span,
            payload_span: payload.span,
        }),
        _ => None,
    }
}

/// Whether an annotation is the payload-free `protecta` marker.
///
/// Accepts the dedicated variant, a raw statement with no arguments, or an empty
/// braced record of that family. Other forms return `false`; this does not decide
/// whether protected visibility is legal at the annotation's attachment site.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn annotation_has_protecta(annotation: &Annotation, interner: &Interner) -> bool {
    match &annotation.kind {
        AnnotationKind::Protected => true,
        AnnotationKind::Statement(stmt) => {
            stmt.family == Some(AnnotationFamily::Protected) && stmt.args.is_empty()
        }
        AnnotationKind::Braced(braced) => {
            crate::braced_family_is(braced, interner, AnnotationFamily::Protected)
                && braced.fields.is_empty()
        }
        _ => false,
    }
}

/// Copy the rename string for a raw or braced `verte` whose target is exactly `rs`.
///
/// Returns `None` for another annotation/target or a template-only/missing rename.
/// It delegates payload recognition to the permissive helpers, so trailing raw
/// tokens or a simultaneous braced template do not invalidate a rename. The result
/// is a spelling, not a checked identifier or proof that a backend is available.
///
/// Use the interner that owns the annotation's symbols.
///
/// # Panics
///
/// Panics if a symbol inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn verte_rust_methodus(annotation: &Annotation, interner: &Interner) -> Option<String> {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) => verte_from_stmt(stmt, interner).and_then(|view| {
            if interner.resolve(view.target) != "rs" {
                return None;
            }
            view.methodus.map(|sym| interner.resolve(sym).to_owned())
        }),
        AnnotationKind::Braced(braced) => braced_verte_view(braced, interner).and_then(|view| {
            if interner.resolve(view.target) != "rs" {
                return None;
            }
            view.methodus.map(|sym| interner.resolve(sym).to_owned())
        }),
        _ => None,
    }
}

/// Whether a braced annotation carries a field spelled `name` and owned by no typed key.
///
/// Reserves the field for the consumer that spells it (`backward`, `wrt`), so the type-domain
/// recognizer does not claim a backward request as a missing directive.
///
/// # Panics
///
/// Panics if a field name inspected through `Interner::resolve` is out of range.
#[must_use]
pub fn braced_has_named_field(braced: &BracedAnnotation, name: &str, interner: &Interner) -> bool {
    braced
        .fields
        .iter()
        .any(|field| field.key.is_none() && interner.resolve(field.name.name) == name)
}

// Use the first matching field consistently; duplicate rejection belongs to consumers.
// Unknown fields remain available in the original annotation.
fn find_field<'a>(
    braced: &'a BracedAnnotation,
    key: AnnotationFieldKey,
    _interner: &Interner,
) -> Option<&'a AnnotationField> {
    braced.fields.iter().find(|field| field.key == Some(key))
}

// Accept only an ordinary string literal expression, not an identifier or type payload.
fn string_from_field(field: &AnnotationField) -> Option<Symbol> {
    let expr = expr_from_field(field)?;
    match &expr.kind {
        crate::ExprKind::Literal(crate::Literal::String(sym)) => Some(*sym),
        _ => None,
    }
}

// Require a bare identifier expression; a type-position name is a different syntax contract.
fn ident_symbol_from_field(field: &AnnotationField) -> Option<Symbol> {
    let expr = expr_from_field(field)?;
    match &expr.kind {
        crate::ExprKind::Ident(ident) => Some(ident.name),
        _ => None,
    }
}

// Borrow only an explicitly type-position payload; never infer a type from an expression.
fn type_from_field(field: &AnnotationField) -> Option<&TypeExpr> {
    match &field.value {
        AnnotationFieldValue::Type(ty) => Some(ty),
        AnnotationFieldValue::Expr(_) => None,
    }
}

// Borrow the expression arm without changing the annotation's expression/type distinction.
fn expr_from_field(field: &AnnotationField) -> Option<&crate::Expr> {
    match &field.value {
        AnnotationFieldValue::Expr(expr) => Some(expr),
        AnnotationFieldValue::Type(_) => None,
    }
}

// Render legacy template tokens with normalized spacing, not their original source bytes.
// This is deliberately a limited spelling view rather than a general Faber printer.
fn token_args_to_source(args: &[Token], interner: &Interner) -> String {
    let mut out = String::new();
    for (index, token) in args.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&token_to_source(token, interner));
    }
    out
}

// Render the supported legacy template vocabulary; other tokens use debug names.
// String delimiters and escaping are not preserved, so the result is not a round-trip format.
fn token_to_source(token: &Token, interner: &Interner) -> String {
    match &token.kind {
        TokenKind::String(sym) | TokenKind::AsciiString(sym) | TokenKind::BacktickString(sym) => {
            format!("\"{}\"", interner.resolve(*sym))
        }
        TokenKind::Ident(sym) | TokenKind::Underscore(sym) => interner.resolve(*sym).to_owned(),
        TokenKind::Integer(value) => value.to_string(),
        TokenKind::BigInteger(text) => interner.resolve(*text).to_owned(),
        TokenKind::Infinity => "∞".to_owned(),
        // Preserve the numeric spelling route used by float tokens; exact digit text is not
        // retained in this legacy template projection.
        TokenKind::FloatText { value, .. } => value.to_string(),
        TokenKind::Verum => KeywordId::Verum.canonical_key().to_owned(),
        TokenKind::Falsum => KeywordId::Falsum.canonical_key().to_owned(),
        TokenKind::Nulla => KeywordId::Nulla.canonical_key().to_owned(),
        TokenKind::LParen => "(".to_owned(),
        TokenKind::RParen => ")".to_owned(),
        TokenKind::Comma => ",".to_owned(),
        TokenKind::Arrow => "→".to_owned(),
        TokenKind::ExitArrow => "⇥".to_owned(),
        other => format!("{other:?}"),
    }
}
