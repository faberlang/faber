//! Re-emit normalized HIR annotations as Faber source through a keyword surface.
//!
//! Annotation lowering in `radix-semantic` supplies the records; semantic validation and
//! contract resolution are not repeated here. Declaration emission in `crate::decl` and entry
//! emission in `crate::module` supply a name table and an optional carrying definition. Symbols,
//! type IDs, names, and installed presentation facts must belong to the generator's arenas.
//!
//! Authored type forms use the carrying definition, the annotation's original list ordinal,
//! and an ordinal counting only type-valued fields. Callers must preserve that order; no owner
//! means canonical type rendering without a site lookup. Type-field counts must fit in `u32`.
//! Single-record emission leaves the line open; list emission terminates each annotation.
//! Structured fields and trailing raw arguments are both retained, but raw-token rendering is
//! a limited reconstruction, not a lossless token printer.
//!
//! Writers append to an in-memory `CodeWriter` and may record a deferred type-emission error.
//! `FaberCodegen::generate` returns that error instead of publishing the partial buffer. There
//! is no file access, process execution, or direct diagnostic reporting here. Invalid arena
//! handles can panic; these helpers do not validate arbitrary hand-built HIR. Type spelling
//! and literal delimiters are owned by `crate::types` and `crate::literal`, respectively.

use crate::surface::KeywordSurface;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirExpression, HirExpressionKind,
    HirLiteral, HirOwnerRef, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Symbol, Token, TokenKind, lookup_keyword_spec};

// Registered here, not in `lib.rs`, so the module stays beside its subject.
#[cfg(test)]
#[path = "annotation_test.rs"]
mod annotation_test;

impl super::FaberCodegen<'_> {
    /// Append an annotation list in its stored order, ending each record with a newline.
    ///
    /// `owner` identifies the carrying declaration for authored type-form lookup, not the
    /// annotation contract. `None`, as used for entry annotations, disables site lookup.
    /// `names` must describe the same HIR as the generator's arenas and presentation. Empty
    /// input writes nothing. Rendering failures are deferred to `FaberCodegen::generate`.
    pub(super) fn write_hir_annotations(
        &self,
        annotations: &[HirAnnotation],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        owner: Option<DefId>,
        writer: &mut CodeWriter,
    ) {
        for (annotation_ordinal, annotation) in annotations.iter().enumerate() {
            self.write_hir_annotation(
                annotation,
                owner,
                self.slot_ordinal(annotation_ordinal, "annotation count"),
                names,
                surface,
                writer,
            );
            writer.newline();
        }
    }

    /// Append a function's annotation list, optionally omitting every kernel marker.
    ///
    /// The caller must set `skip_kernel_marker` consistently with the declaration head: the
    /// keyword head represents the omitted marker. Owner and name-table requirements match
    /// `write_hir_annotations`; empty input writes nothing. Filtering preserves original
    /// annotation ordinals so later type-valued fields still address their authored sites.
    /// Each retained record ends with a newline; rendering errors remain deferred.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_function_annotations(
        &self,
        annotations: &[HirAnnotation],
        skip_kernel_marker: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        owner: Option<DefId>,
        writer: &mut CodeWriter,
    ) {
        for (annotation_ordinal, annotation) in annotations.iter().enumerate() {
            if skip_kernel_marker && self.is_nucleum_annotation(annotation) {
                continue;
            }
            self.write_hir_annotation(
                annotation,
                owner,
                self.slot_ordinal(annotation_ordinal, "annotation count"),
                names,
                surface,
                writer,
            );
            writer.newline();
        }
    }

    /// Test the canonical family spelling for `@ nucleum`, without validating its payload.
    ///
    /// The family symbol must belong to the generator's interner. Contract identity, tier,
    /// and presentation do not affect this predicate.
    pub(super) fn is_nucleum_annotation(&self, annotation: &HirAnnotation) -> bool {
        self.interner.resolve(annotation.family) == "nucleum"
    }

    /// Append one annotation without a terminating newline or leading trivia.
    ///
    /// `annotation_ordinal` is its zero-based position in the original annotation list, even
    /// when earlier records were omitted. `owner` is the carrying definition, or `None` when
    /// there is no definition-backed type site. Route and kernel-tier sugar take precedence
    /// over generic fields/raw arguments; callers supply normalized, validated records.
    /// Empty markers retain authored braces except for the always-bare conversion marker.
    /// Type-rendering failures record an error for `FaberCodegen::generate`, not a return value.
    pub(super) fn write_hir_annotation(
        &self,
        annotation: &HirAnnotation,
        owner: Option<DefId>,
        annotation_ordinal: u32,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write("@ ");
        writer.write(&self.annotation_surface_spelling(annotation.family, surface));

        // `@ ad '<route>'` re-emits its single-quoted ASCII route literal —
        // the parser production has no braced record form.
        if let Some(route) = annotation.ad_route(self.interner) {
            writer.write(" '");
            writer.write(self.interner.resolve(route));
            writer.write("'");
            return;
        }

        // `@ kernel relaxed` / `@ kernel unsafe`: the tier is a sugar word
        // after the family, spelled in the source locale. The parser admits
        // no braced tier, so the sugar form is the only round trip.
        let tier = annotation.kernel_tier(self.interner);
        if let Some(identity) = tier.identity() {
            writer.write(" ");
            writer.write(surface.contextual_keyword(identity));
            return;
        }

        if annotation.fields.is_empty() && annotation.raw_args.is_empty() {
            // Only an authored empty braced record re-emits braces; a bare
            // marker (`@ public`) stays bare. `@ conversio` is always bare:
            // its parser production accepts no braced record, so the braced
            // form fails PARSE018 on re-parse and breaks the locale round
            // trip.
            if annotation.brace_authored && self.symbol_to_string(annotation.family) != "conversio"
            {
                writer.write(" { }");
            }
            return;
        }

        if !annotation.fields.is_empty() {
            writer.write(" { ");
            // Lowering counts only type-valued fields in authored type-site keys. Counting
            // all fields here would attach the wrong spelling after a scalar-valued field.
            let mut type_field_ordinal = 0;
            for (index, field) in annotation.fields.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                let field_ordinal = if matches!(&field.value, HirAnnotationValue::Type(_)) {
                    let ordinal = type_field_ordinal;
                    type_field_ordinal += 1;
                    Some(ordinal)
                } else {
                    None
                };
                self.write_hir_annotation_field(
                    field,
                    owner,
                    annotation_ordinal,
                    field_ordinal,
                    names,
                    surface,
                    writer,
                );
            }
            writer.write(" }");
            // An annotation carrying both a promoted field payload and raw
            // trailing tokens must not drop the raw half.
            if annotation.raw_args.is_empty() {
                return;
            }
        }

        for token in &annotation.raw_args {
            writer.write(" ");
            self.write_annotation_token(token, surface, writer);
        }
    }

    /// Project a canonical annotation family or field symbol through the active surface.
    ///
    /// Registered keyword identities use [`KeywordSurface::contextual_keyword`]; unregistered
    /// spellings pass through unchanged. This is a spelling lookup, not contract resolution.
    fn annotation_surface_spelling(&self, symbol: Symbol, surface: &impl KeywordSurface) -> String {
        let spelling = self.symbol_to_string(symbol);
        if let Some(spec) = lookup_keyword_spec(&spelling) {
            surface.contextual_keyword(spec.text).to_owned()
        } else {
            spelling
        }
    }

    /// Append one named field, forwarding the type site's identity to value emission.
    ///
    /// `field_ordinal` counts type-valued fields only; `None` means this field has no type
    /// site. The caller owns record delimiters and separators. Carrying owner and ordinals
    /// travel together because a semantic type ID alone cannot recover an authored spelling.
    #[allow(clippy::too_many_arguments)]
    fn write_hir_annotation_field(
        &self,
        field: &HirAnnotationField,
        owner: Option<DefId>,
        annotation_ordinal: u32,
        field_ordinal: Option<u32>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(&self.annotation_surface_spelling(field.name, surface));
        writer.write(" = ");
        self.write_hir_annotation_value(
            &field.value,
            owner,
            annotation_ordinal,
            field_ordinal,
            names,
            surface,
            writer,
        );
    }

    /// Append a field value without surrounding separators.
    ///
    /// Text uses the shared literal policy, bare symbols keep their spelling, and boolean/null
    /// values use the keyword surface. Float values retain float syntax even when integral.
    /// Type values use an authored site only when both `owner` and `field_ordinal` are present;
    /// otherwise they use canonical rendering. Site errors are recorded for the outer
    /// generation result while a placeholder keeps local writing possible.
    #[allow(clippy::too_many_arguments)]
    fn write_hir_annotation_value(
        &self,
        value: &HirAnnotationValue,
        owner: Option<DefId>,
        annotation_ordinal: u32,
        field_ordinal: Option<u32>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match value {
            HirAnnotationValue::String(sym) => self.write_textus_literal(*sym, writer),
            HirAnnotationValue::Symbol(sym) => writer.write(&self.symbol_to_string(*sym)),
            HirAnnotationValue::Bool(true) => writer.write(surface.contextual_keyword("verum")),
            HirAnnotationValue::Bool(false) => writer.write(surface.contextual_keyword("falsum")),
            HirAnnotationValue::Int(n) => writer.write(&n.to_string()),
            HirAnnotationValue::Float(n) => writer.write(&self.format_float_literal(*n)),
            HirAnnotationValue::Nihil => writer.write(surface.contextual_keyword("nulla")),
            HirAnnotationValue::Type(ty) => {
                let rendered = match (owner, field_ordinal) {
                    (Some(owner), Some(field)) => {
                        let site = HirTypeSite {
                            owner: HirOwnerRef::Def(owner),
                            slot: HirTypeSlot::AnnotationField {
                                annotation: annotation_ordinal,
                                field,
                            },
                        };
                        self.type_to_faber_at(&site, *ty, names, surface)
                            .unwrap_or_else(|error| self.record_type_emission_error(error))
                    }
                    _ => self.type_to_faber(*ty, names, surface),
                };
                writer.write(&rendered);
            }
            HirAnnotationValue::Expr(expr) => {
                self.write_hir_annotation_expr(expr, names, surface, writer);
            }
        }
    }

    /// Append an expression-valued field, keeping string payloads on the text-literal path.
    ///
    /// Other expressions delegate to `crate::expr` with the same resolved name table and
    /// keyword surface; this helper neither evaluates nor validates the expression.
    fn write_hir_annotation_expr(
        &self,
        expr: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &expr.kind {
            self.write_textus_literal(*sym, writer);
            return;
        }
        self.write_expr(expr, names, surface, writer);
    }

    /// Append one retained raw argument token; the caller supplies its preceding space.
    ///
    /// String delimiter kinds normalize to the shared text-literal policy. Big integers retain
    /// their stored text, but floats use the stored numeric value rather than authored text.
    /// Only tokenless keyword identities in identifier payloads are localized here. Kinds
    /// outside the explicit cases use debug text, so arbitrary token streams do not have a
    /// source-round-trip guarantee and unsupported kinds do not produce a diagnostic.
    fn write_annotation_token(
        &self,
        token: &Token,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match &token.kind {
            TokenKind::String(sym)
            | TokenKind::AsciiString(sym)
            | TokenKind::BacktickString(sym) => {
                self.write_textus_literal(*sym, writer);
            }
            TokenKind::Integer(value) => writer.write(&value.to_string()),
            TokenKind::BigInteger(text) => writer.write(self.interner.resolve(*text)),
            // Raw float arguments use numeric formatting, unlike typed float fields; the
            // original FloatText payload is not consulted on this path.
            TokenKind::Float(value) | TokenKind::FloatText { value, .. } => {
                writer.write(&value.to_string());
            }
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                let spelling = self.interner.resolve(*sym);
                // Contextual keyword values arrive as identifiers rather than dedicated
                // keyword tokens, but still need projection through the output surface.
                if let Some(spec) = lookup_keyword_spec(spelling)
                    && spec.token_kind.is_none()
                {
                    writer.write(surface.contextual_keyword(spec.text));
                    return;
                }
                writer.write(spelling);
            }
            TokenKind::Colon => writer.write(":"),
            other => writer.write(&format!("{other:?}")),
        }
    }
}
