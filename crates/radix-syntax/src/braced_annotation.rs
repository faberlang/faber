//! Borrowed field views for braced CLI metadata in the untyped AST.
//!
//! Reads [`BracedAnnotation`] plus its lexer [`Interner`] and extracts `@ cli`,
//! `@ imperium`, `@ optio`, and `@ operandus` payloads without modifying either.
//! Parsing and expression/type classification belong to `radix-parser`;
//! promoted statement-form annotations belong to `annotation_promotion.rs`.
//! `radix-semantic` consumes these views in `cli.rs` for checks and diagnostics
//! (the strict views carry the failure context) and in `lower/annotation.rs`
//! for HIR annotation construction (the permissive views).
//!
//! Family and field comparisons use exact resolved spellings. Every lookup
//! takes the first matching field; unknown fields and later duplicates are
//! ignored. Permissive `Option` APIs conflate absence and invalid required
//! fields, discard invalid optional fields, and treat present non-boolean flag
//! fields as true. Strict APIs distinguish a different family from malformed
//! checked fields using [`BracedView`]. Neither mode validates the entire schema,
//! typechecks expressions, or checks a `vel` default beyond its expression shape.
//!
//! Returned references borrow the annotation; copied symbols still require the
//! same interner. The caller must supply that interner for all examined names.
//! An out-of-range symbol can panic during resolution, and a wrong in-range
//! symbol can silently compare incorrectly. These helpers emit no diagnostics
//! and perform no I/O; consumers decide how to report [`BracedAnnotationError`].

use crate::{
    AnnotationFamily, AnnotationField, AnnotationFieldKey, AnnotationFieldValue, BracedAnnotation,
    Expr, ExprKind, Ident, Literal, TypeExpr,
};
use radix_lexer::{Interner, Span};

/// Compare an annotation's resolved family name with a typed [`AnnotationFamily`].
///
/// This checks neither fields nor schema validity. `interner` must own the
/// annotation name; no locale conversion is performed here.
///
/// # Panics
/// Panics if the annotation name's symbol is out of range in `interner`.
#[must_use]
pub fn braced_family_is(
    braced: &BracedAnnotation,
    _interner: &Interner,
    family: AnnotationFamily,
) -> bool {
    braced.family == Some(family)
}

/// Outcome of extracting checked fields from one annotation family.
///
/// Unlike permissive `Option` views, this lets a consumer reject malformed known
/// metadata instead of treating it as an unrelated annotation. `Valid` proves
/// only the checks documented by the extractor, not full semantic validity.
#[derive(Debug, Clone, Copy)]
pub enum BracedView<T> {
    /// The annotation names a different family; no field validation was done.
    Absent,
    /// The requested fields satisfy the extractor's shape checks.
    Valid(T),
    /// A required field is missing or a checked field has the wrong shape.
    Malformed(BracedAnnotationError),
}

/// Structured context for a strict view failure, not a rendered diagnostic.
///
/// Extractors report the first failure in their check order. Consumers such as
/// semantic CLI checking use these identities as diagnostic arguments.
#[derive(Debug, Clone, Copy)]
pub struct BracedAnnotationError {
    /// Checked annotation family identity.
    pub family: AnnotationFamily,
    /// Missing or invalid field identity.
    pub field: AnnotationFieldKey,
    /// Expected payload category, such as `identifier`, `type`, or `string literal`.
    pub expected: &'static str,
    /// Offending field's source range, or the family name's range if it is missing.
    pub span: Span,
}

impl BracedAnnotationError {
    /// Display label of the checked family, including `@` (for example, `@ optio`).
    #[must_use]
    pub fn annotation_label(self) -> String {
        self.family.at_label()
    }

    /// Canonical spelling of the missing or invalid field.
    #[must_use]
    pub const fn field_name(self) -> &'static str {
        self.field.canonical_name()
    }
}

/// Extract the string symbol in `@ cli`'s first `nomen` field.
///
/// Returns `None` for a different family, a missing field, or any payload other
/// than an expression whose kind is `Literal::String`. No expression is evaluated
/// or unwrapped. The result belongs to `interner`; other fields are ignored.
/// Use [`braced_cli_nomen_strict`] when absence and invalid metadata must differ.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_cli_nomen(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> Option<radix_lexer::Symbol> {
    if !braced_family_is(braced, interner, AnnotationFamily::Cli) {
        return None;
    }
    find_field(braced, AnnotationFieldKey::Name, interner).and_then(string_from_field)
}

/// Extract `@ cli`'s required string-literal `nomen`, preserving failure context.
///
/// A different family returns [`BracedView::Absent`]. A missing `nomen` or a first
/// `nomen` not shaped as `Literal::String` returns [`BracedView::Malformed`]; the
/// latter uses the field's span and the former the family name's span. A valid
/// symbol belongs to `interner`. Other fields and later duplicates are ignored.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
#[must_use]
pub fn braced_cli_nomen_strict(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> BracedView<radix_lexer::Symbol> {
    string_field_strict(
        braced,
        interner,
        AnnotationFamily::Cli,
        AnnotationFieldKey::Name,
    )
}

/// Extract the string symbol in `@ imperium`'s first `nomen` field.
///
/// Returns `None` for a different family, a missing field, or any payload other
/// than an expression whose kind is `Literal::String`. No expression is evaluated
/// or unwrapped. The result belongs to `interner`; other fields are ignored.
/// Use [`braced_imperium_nomen_strict`] when absence and invalid metadata must differ.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_imperium_nomen(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> Option<radix_lexer::Symbol> {
    if !braced_family_is(braced, interner, AnnotationFamily::Command) {
        return None;
    }
    find_field(braced, AnnotationFieldKey::Name, interner).and_then(string_from_field)
}

/// Extract `@ imperium`'s required string-literal `nomen`, preserving failure context.
///
/// A different family returns [`BracedView::Absent`]. A missing `nomen` or a first
/// `nomen` not shaped as `Literal::String` returns [`BracedView::Malformed`]; the
/// latter uses the field's span and the former the family name's span. A valid
/// symbol belongs to `interner`. Other fields and later duplicates are ignored.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
#[must_use]
pub fn braced_imperium_nomen_strict(
    braced: &BracedAnnotation,
    interner: &Interner,
) -> BracedView<radix_lexer::Symbol> {
    string_field_strict(
        braced,
        interner,
        AnnotationFamily::Command,
        AnnotationFieldKey::Name,
    )
}

/// Selected `@ optio` fields borrowed from syntax for CLI checks and HIR lowering.
///
/// References borrow the annotation and symbols belong to its lexer interner.
/// Neither extractor resolves the binding or typechecks the default. For optional
/// fields, strict extraction rejects wrong shapes while permissive extraction
/// usually treats them as absent; the boolean's fallback is documented below.
pub struct BracedOptioView<'a> {
    /// Required `binding` expression, restricted to a bare identifier.
    pub binding: &'a Ident,
    /// `typus` type-position payload; `None` if absent or discarded by permissive extraction.
    pub ty: Option<&'a TypeExpr>,
    /// String-literal `brevis` symbol; `None` if absent or discarded as invalid.
    pub short: Option<radix_lexer::Symbol>,
    /// String-literal `longum` symbol; `None` if absent or discarded as invalid.
    pub long: Option<radix_lexer::Symbol>,
    /// String-literal `descriptio` symbol; `None` if absent or discarded as invalid.
    pub description: Option<radix_lexer::Symbol>,
    /// `ubique` boolean, false when absent; permissive extraction uses true for a wrong shape.
    pub global: bool,
    /// `vel` expression, unevaluated; `None` if absent or stored as a type in either mode.
    pub default: Option<&'a Expr>,
}

/// Extract `@ optio` fields without rejecting invalid optional payloads.
///
/// Returns `None` for a different family or a missing/non-identifier `binding`.
/// Optional type and string fields with wrong shapes become `None`; a present
/// non-boolean `ubique` becomes true. `vel` is retained only as an expression.
/// Each lookup uses the first matching field; unknown fields are ignored.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_optio_view<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> Option<BracedOptioView<'a>> {
    if !braced_family_is(braced, interner, AnnotationFamily::Option) {
        return None;
    }

    let binding_field = find_field(braced, AnnotationFieldKey::Binding, interner)?;
    let binding = ident_from_field(binding_field)?;

    // Keep shape inspection permissive here; callers needing rejection context
    // must use the strict view rather than infer validity from these fallbacks.
    Some(BracedOptioView {
        binding,
        ty: find_field(braced, AnnotationFieldKey::Type, interner).and_then(type_from_field),
        short: find_field(braced, AnnotationFieldKey::Short, interner).and_then(string_from_field),
        long: find_field(braced, AnnotationFieldKey::Long, interner).and_then(string_from_field),
        description: find_field(braced, AnnotationFieldKey::Description, interner)
            .and_then(string_from_field),
        global: find_field(braced, AnnotationFieldKey::Global, interner)
            .is_some_and(|field| bool_from_field(field).unwrap_or(true)),
        default: find_field(braced, AnnotationFieldKey::Default, interner)
            .and_then(expr_from_field),
    })
}

/// Extract checked `@ optio` fields, separating nonmatching and malformed metadata.
///
/// Returns [`BracedView::Absent`] for a different family. For `optio`, requires a
/// bare-identifier `binding`, then checks `typus`, `brevis`, `longum`, `descriptio`,
/// and `ubique` in that order, returning the first [`BracedView::Malformed`].
/// Optional absent fields are allowed and absent `ubique` is false. `vel` is
/// merely filtered to an expression, not validated; unknown fields and later
/// duplicates are ignored. Success does not prove CLI legality or type validity.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_optio_view_strict<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> BracedView<BracedOptioView<'a>> {
    if !braced_family_is(braced, interner, AnnotationFamily::Option) {
        return BracedView::Absent;
    }

    let family = AnnotationFamily::Option;
    let binding_field = match required_field(
        braced,
        interner,
        family,
        AnnotationFieldKey::Binding,
        "identifier",
    ) {
        Ok(field) => field,
        Err(error) => return BracedView::Malformed(error),
    };
    let Some(binding) = ident_from_field(binding_field) else {
        return malformed(
            family,
            AnnotationFieldKey::Binding,
            "identifier",
            binding_field.span,
        );
    };

    let ty = match optional_type_field(braced, interner, family, AnnotationFieldKey::Type) {
        Ok(ty) => ty,
        Err(error) => return BracedView::Malformed(error),
    };
    let short = match optional_string_field(braced, interner, family, AnnotationFieldKey::Short) {
        Ok(short) => short,
        Err(error) => return BracedView::Malformed(error),
    };
    let long = match optional_string_field(braced, interner, family, AnnotationFieldKey::Long) {
        Ok(long) => long,
        Err(error) => return BracedView::Malformed(error),
    };
    let description =
        match optional_string_field(braced, interner, family, AnnotationFieldKey::Description) {
            Ok(description) => description,
            Err(error) => return BracedView::Malformed(error),
        };
    let global = match optional_bool_field(braced, interner, family, AnnotationFieldKey::Global) {
        Ok(global) => global.unwrap_or(false),
        Err(error) => return BracedView::Malformed(error),
    };

    // A default remains unevaluated syntax for later semantic checks. Unlike
    // the optional fields above, a non-expression `vel` is simply omitted.
    BracedView::Valid(BracedOptioView {
        binding,
        ty,
        short,
        long,
        description,
        global,
        default: find_field(braced, AnnotationFieldKey::Default, interner)
            .and_then(expr_from_field),
    })
}

/// Selected positional-operand metadata borrowed from `@ operandus` syntax.
///
/// Both extractors require a type-position `typus` and bare-identifier `binding`.
/// References borrow the annotation; description symbols need its lexer interner.
/// No binding resolution, rest-operand legality, or type compatibility is checked.
pub struct BracedOperandusView<'a> {
    /// `ceteri` boolean for rest capture; false if absent, true if malformed in permissive mode.
    pub is_rest: bool,
    /// Required `typus` payload as written, not a resolved semantic type.
    pub ty: &'a TypeExpr,
    /// Required bare identifier in the `binding` expression.
    pub binding: &'a Ident,
    /// String-literal `descriptio` symbol; `None` if absent or discarded as invalid.
    pub description: Option<radix_lexer::Symbol>,
    /// `ubique` boolean, false when absent; permissive extraction uses true for a wrong shape.
    pub global: bool,
    /// `vel` expression, unevaluated; `None` if absent or stored as a type in either mode.
    pub default: Option<&'a Expr>,
}

/// Extract positional-operand fields with permissive optional-field fallbacks.
///
/// Returns `None` for a different family, a missing/non-type `typus`, or a
/// missing/non-identifier `binding`. Invalid `descriptio` is discarded; present
/// non-boolean `ceteri` and `ubique` become true. `vel` is retained only as an
/// expression. Unknown fields and later duplicate fields are ignored.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_operandus_view<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> Option<BracedOperandusView<'a>> {
    if !braced_family_is(braced, interner, AnnotationFamily::Operand) {
        return None;
    }

    let ty = find_field(braced, AnnotationFieldKey::Type, interner).and_then(type_from_field)?;
    let binding_field = find_field(braced, AnnotationFieldKey::Binding, interner)?;
    let binding = ident_from_field(binding_field)?;

    Some(BracedOperandusView {
        is_rest: find_field(braced, AnnotationFieldKey::Rest, interner)
            .is_some_and(|field| bool_from_field(field).unwrap_or(true)),
        ty,
        binding,
        description: find_field(braced, AnnotationFieldKey::Description, interner)
            .and_then(string_from_field),
        global: find_field(braced, AnnotationFieldKey::Global, interner)
            .is_some_and(|field| bool_from_field(field).unwrap_or(true)),
        default: find_field(braced, AnnotationFieldKey::Default, interner)
            .and_then(expr_from_field),
    })
}

/// Extract checked operand metadata without confusing a malformed family with absence.
///
/// Returns [`BracedView::Absent`] for a different family. For `operandus`, checks
/// required type-position `typus`, required identifier `binding`, optional string
/// `descriptio`, then optional boolean `ceteri` and `ubique`, in that order. The
/// first failure returns [`BracedView::Malformed`]. Missing booleans are false.
/// Unknown fields and later duplicates are ignored; `vel` is only filtered to an
/// expression. A valid view does not establish CLI legality or type compatibility.
///
/// # Panics
/// Panics if an examined family or field name is out of range in `interner`.
pub fn braced_operandus_view_strict<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
) -> BracedView<BracedOperandusView<'a>> {
    if !braced_family_is(braced, interner, AnnotationFamily::Operand) {
        return BracedView::Absent;
    }

    let family = AnnotationFamily::Operand;
    let ty_field = match required_field(braced, interner, family, AnnotationFieldKey::Type, "type")
    {
        Ok(field) => field,
        Err(error) => return BracedView::Malformed(error),
    };
    let Some(ty) = type_from_field(ty_field) else {
        return malformed(family, AnnotationFieldKey::Type, "type", ty_field.span);
    };

    let binding_field = match required_field(
        braced,
        interner,
        family,
        AnnotationFieldKey::Binding,
        "identifier",
    ) {
        Ok(field) => field,
        Err(error) => return BracedView::Malformed(error),
    };
    let Some(binding) = ident_from_field(binding_field) else {
        return malformed(
            family,
            AnnotationFieldKey::Binding,
            "identifier",
            binding_field.span,
        );
    };

    let description =
        match optional_string_field(braced, interner, family, AnnotationFieldKey::Description) {
            Ok(description) => description,
            Err(error) => return BracedView::Malformed(error),
        };
    let is_rest = match optional_bool_field(braced, interner, family, AnnotationFieldKey::Rest) {
        Ok(rest) => rest.unwrap_or(false),
        Err(error) => return BracedView::Malformed(error),
    };
    let global = match optional_bool_field(braced, interner, family, AnnotationFieldKey::Global) {
        Ok(global) => global.unwrap_or(false),
        Err(error) => return BracedView::Malformed(error),
    };

    BracedView::Valid(BracedOperandusView {
        is_rest,
        ty,
        binding,
        description,
        global,
        default: find_field(braced, AnnotationFieldKey::Default, interner)
            .and_then(expr_from_field),
    })
}

/// Find the first field with the typed key; later duplicates are ignored.
///
/// This is a shape view, not a schema validator: no unknown-field or uniqueness
/// check is performed here.
fn find_field<'a>(
    braced: &'a BracedAnnotation,
    key: AnnotationFieldKey,
    _interner: &Interner,
) -> Option<&'a AnnotationField> {
    braced.fields.iter().find(|field| field.key == Some(key))
}

/// Require presence before checking shape, locating a missing field at the family name.
fn required_field<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
    family: AnnotationFamily,
    field: AnnotationFieldKey,
    expected: &'static str,
) -> Result<&'a AnnotationField, BracedAnnotationError> {
    find_field(braced, field, interner).ok_or(BracedAnnotationError {
        family,
        field,
        expected,
        span: braced.name.span,
    })
}

/// Share required string-field checks while keeping unrelated families distinguishable.
fn string_field_strict(
    braced: &BracedAnnotation,
    interner: &Interner,
    family: AnnotationFamily,
    field: AnnotationFieldKey,
) -> BracedView<radix_lexer::Symbol> {
    if !braced_family_is(braced, interner, family) {
        return BracedView::Absent;
    }
    let field_value = match required_field(braced, interner, family, field, "string literal") {
        Ok(field_value) => field_value,
        Err(error) => return BracedView::Malformed(error),
    };
    match string_from_field(field_value) {
        Some(value) => BracedView::Valid(value),
        None => malformed(family, field, "string literal", field_value.span),
    }
}

/// Accept absence, but return a field-local error for a present non-string payload.
fn optional_string_field(
    braced: &BracedAnnotation,
    interner: &Interner,
    family: AnnotationFamily,
    field: AnnotationFieldKey,
) -> Result<Option<radix_lexer::Symbol>, BracedAnnotationError> {
    let Some(field_value) = find_field(braced, field, interner) else {
        return Ok(None);
    };
    string_from_field(field_value)
        .map(Some)
        .ok_or(BracedAnnotationError {
            family,
            field,
            expected: "string literal",
            span: field_value.span,
        })
}

/// Accept absence, but reject presence without a boolean literal in strict extraction.
fn optional_bool_field(
    braced: &BracedAnnotation,
    interner: &Interner,
    family: AnnotationFamily,
    field: AnnotationFieldKey,
) -> Result<Option<bool>, BracedAnnotationError> {
    let Some(field_value) = find_field(braced, field, interner) else {
        return Ok(None);
    };
    bool_from_field(field_value)
        .map(Some)
        .ok_or(BracedAnnotationError {
            family,
            field,
            expected: "boolean literal",
            span: field_value.span,
        })
}

/// Borrow a type-position payload; an expression is not reparsed or coerced into a type.
fn optional_type_field<'a>(
    braced: &'a BracedAnnotation,
    interner: &Interner,
    family: AnnotationFamily,
    field: AnnotationFieldKey,
) -> Result<Option<&'a TypeExpr>, BracedAnnotationError> {
    let Some(field_value) = find_field(braced, field, interner) else {
        return Ok(None);
    };
    type_from_field(field_value)
        .map(Some)
        .ok_or(BracedAnnotationError {
            family,
            field,
            expected: "type",
            span: field_value.span,
        })
}

/// Package a shape failure without emitting a diagnostic or constructing a partial view.
fn malformed<T>(
    family: AnnotationFamily,
    field: AnnotationFieldKey,
    expected: &'static str,
    span: Span,
) -> BracedView<T> {
    BracedView::Malformed(BracedAnnotationError {
        family,
        field,
        expected,
        span,
    })
}

/// Borrow expression-position syntax only; a type payload means no expression is available.
fn expr_from_field(field: &AnnotationField) -> Option<&Expr> {
    match &field.value {
        AnnotationFieldValue::Expr(expr) => Some(expr),
        AnnotationFieldValue::Type(_) => None,
    }
}

/// Borrow type-position syntax only, without resolving names or accepting expression lookalikes.
fn type_from_field(field: &AnnotationField) -> Option<&TypeExpr> {
    match &field.value {
        AnnotationFieldValue::Type(ty) => Some(ty),
        AnnotationFieldValue::Expr(_) => None,
    }
}

/// Accept only a direct `Literal::String`, not other literal forms or computed strings.
fn string_from_field(field: &AnnotationField) -> Option<radix_lexer::Symbol> {
    let expr = expr_from_field(field)?;
    match &expr.kind {
        ExprKind::Literal(Literal::String(sym)) => Some(*sym),
        _ => None,
    }
}

/// Accept a bare identifier expression, not a member path or a parenthesized identifier.
fn ident_from_field(field: &AnnotationField) -> Option<&Ident> {
    let expr = expr_from_field(field)?;
    match &expr.kind {
        ExprKind::Ident(ident) => Some(ident),
        _ => None,
    }
}

/// Accept a boolean in either `Literal` or `KeywordLiteral` expression syntax.
///
/// This uses the shared literal accessor, not evaluation or a truthiness conversion;
/// parentheses and computed boolean expressions are not accepted.
fn bool_from_field(field: &AnnotationField) -> Option<bool> {
    let expr = expr_from_field(field)?;
    match expr.kind.literal() {
        Some(Literal::Bool(value)) => Some(*value),
        _ => None,
    }
}
