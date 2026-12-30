//! Annotation payload spelling for the Faber HIR source emitter.
//!
//! Declaration and entry writers supply normalized `HirAnnotation` records, a collected
//! definition-name map, and the output [`KeywordSurface`]. All symbols and type/index IDs
//! must belong to the generator's matching interner and type arena. Annotation normalization
//! and contract validation belong to `radix-semantic::lower::annotation` and its preceding
//! contract analysis, not this renderer; `contract_id` and source spans do not select spelling.
//!
//! The carrying definition, original annotation ordinal, and type-field-only ordinal locate
//! authored type forms in the installed `HirPresentation`. Missing sites use canonical types;
//! a present form must agree with its semantic witness. Route and kernel-tier sugar override
//! generic payloads, while ordinary records preserve field order and any trailing raw tokens.
//! Raw tokens have only partial source spelling support, not a general round-trip guarantee.
//!
//! Writers append to an in-memory `CodeWriter`. Type-form and runtime-extent failures, plus
//! checked annotation-ordinal overflow, record the first deferred error;
//! `FaberCodegen::generate` refuses the buffer at completion. Invalid arena handles can panic,
//! and unsupported raw token kinds instead print debug text without a diagnostic. No files are
//! read, tools launched, or payloads evaluated. Delegated expression rendering can also append
//! thread-local conversion-emission observations.
//! `crate::decl` chooses kernel heads and carrying owners; `crate::types`, `crate::literal`,
//! and `crate::expr` own payload rendering, with whole-module assembly in `crate::module`.

use crate::surface::KeywordSurface;
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, FormatStyle};
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirDeprecation, HirExpression,
    HirExpressionKind, HirLiteral, HirOwnerRef, HirTypeSite, HirTypeSlot,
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
    /// input writes nothing; leading trivia belongs to the caller. Ordinals count all input
    /// records, not just annotations that contain types. Type-rendering and ordinal-overflow
    /// failures are deferred to `FaberCodegen::generate`, which must check them before publishing
    /// the writer's text.
    ///
    /// # Panics
    ///
    /// Panics if rendering encounters an out-of-range symbol or type/index arena ID.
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
    /// Each retained record ends with a newline; rendering errors remain deferred. If every
    /// record is filtered, nothing is written. Filtering tests only the canonical family name,
    /// not contract identity or payload validity; the declaration writer owns that decision.
    /// Arena lookup panics are the same as for `write_hir_annotations`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_function_annotations(
        &self,
        annotations: &[HirAnnotation],
        skip_kernel_marker: bool,
        skip_route_marker: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        owner: Option<DefId>,
        writer: &mut CodeWriter,
    ) {
        for (annotation_ordinal, annotation) in annotations.iter().enumerate() {
            if skip_kernel_marker && self.is_nucleum_annotation(annotation) {
                continue;
            }
            if skip_route_marker && annotation.ad_route(self.interner).is_some() {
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
    /// and presentation do not affect this predicate. This recognizes a spelling, not whether
    /// a declaration is a valid device entry or whether a marker has a valid safety tier.
    ///
    /// # Panics
    ///
    /// Panics if the family symbol is outside the generator's interner.
    pub(super) fn is_nucleum_annotation(&self, annotation: &HirAnnotation) -> bool {
        self.interner.resolve(annotation.family) == "nucleum"
    }

    /// Append one annotation without a terminating newline or leading trivia.
    ///
    /// `annotation_ordinal` is its zero-based position in the original annotation list, even
    /// when earlier records were omitted. `owner` is the carrying definition, or `None` when
    /// there is no definition-backed type site. Route and kernel-tier sugar take precedence
    /// over generic fields/raw arguments; callers must supply normalized records for those
    /// early-return paths to be lossless. Route text must already be safe inside single quotes:
    /// this writer neither escapes it nor checks its route contract. Other records emit fields
    /// first, then raw arguments, without sorting or deduplicating either sequence. The number
    /// of type-valued fields must fit in `u32`; that counter is not checked here.
    ///
    /// Empty markers, whether authored bare or with an empty brace body, emit bare. Rendering
    /// failures record an error for `FaberCodegen::generate`, not a return value; callers must
    /// not expose partial text before that final check. `contract_id` is ignored.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range symbols or type/index IDs reached by payload rendering.
    pub(super) fn write_hir_annotation(
        &self,
        annotation: &HirAnnotation,
        owner: Option<DefId>,
        annotation_ordinal: u32,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(role) = annotation.shader_contract_role(self.interner) {
            writer.write("@ ");
            writer.write(&self.annotation_surface_spelling(annotation.family, surface));
            writer.write(" ");
            self.write_quoted_symbol(role, writer);
            return;
        }

        // `@ ad '<route>'` (en `@ answer '<route>'`) re-emits its single-quoted
        // ASCII route literal — the parser production has no braced record form.
        // Project through `responsum` when the pack spells it apart from `ad`
        // (en `answer`); packs without a `responsum` row (such as Latin) keep `ad`.
        if let Some(route) = annotation.authored_ad_route(self.interner) {
            writer.write("@ ");
            let spelling = surface.contextual_keyword(radix_lexer::KeywordId::Responsum);
            if spelling == radix_lexer::KeywordId::Responsum.canonical_key() {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ad));
            } else {
                writer.write(spelling);
            }
            writer.write(" '");
            writer.write(self.interner.resolve(route));
            writer.write("'");
            return;
        }

        // `@ faber kernel { suffix = "..." }` is unlocalized compiler syntax and
        // reads `fields` directly so it round-trips identically after FHIR decode.
        if let Some(suffix) = annotation.kernel_symbol_suffix(self.interner) {
            writer.write("@ ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Faber));
            writer.write(" kernel { suffix = ");
            self.write_quoted_symbol(suffix, writer);
            writer.write(" }");
            return;
        }

        // `@ faber deprecated ...` and `@ faber allow/warn/deny(...)` carry their
        // directive head in `raw_args[0]` and render with their canonical syntax.
        if radix_syntax::AnnotationFamily::from_symbol(annotation.family, self.interner)
            == Some(radix_syntax::AnnotationFamily::Faber)
            && let Some(first_raw) = annotation.raw_args.first()
            && let TokenKind::Ident(directive_sym) = first_raw.kind
        {
            let directive_id =
                lookup_keyword_spec(self.interner.resolve(directive_sym)).map(|spec| spec.id);
            if directive_id == Some(radix_lexer::KeywordId::Obsoletum) {
                self.write_faber_deprecated_fields(
                    &annotation.fields,
                    annotation.brace_authored,
                    surface,
                    writer,
                );
                return;
            }
            if let Some(
                kw @ (radix_lexer::KeywordId::Permitte
                | radix_lexer::KeywordId::Mone
                | radix_lexer::KeywordId::Nega),
            ) = directive_id
            {
                writer.write("@ ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Faber));
                writer.write(" ");
                writer.write(surface.contextual_keyword(kw));
                writer.write("(");
                for (index, token) in annotation.raw_args.iter().skip(1).enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    if let TokenKind::Ident(target_sym) = token.kind {
                        writer.write(self.interner.resolve(target_sym));
                    } else {
                        self.write_annotation_token(token, surface, writer);
                    }
                }
                writer.write(")");
                return;
            }
        }

        writer.write("@ ");
        writer.write(&self.annotation_surface_spelling(annotation.family, surface));

        // `@ kernel relaxed` / `@ kernel unsafe`: the tier is a sugar word
        // after the family, spelled in the source locale. The parser admits
        // no braced tier, so the sugar form is the only round trip.
        let tier = annotation.kernel_tier(self.interner);
        if let Some(keyword_id) = tier.keyword_id() {
            writer.write(" ");
            writer.write(surface.contextual_keyword(keyword_id));
            return;
        }

        if annotation.fields.is_empty() && annotation.raw_args.is_empty() {
            if self.format_style.is_canonical() {
                writer.write(" {}");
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
                // Attachment targets are compiler vocabulary, unlike arbitrary user symbols.
                if self.interner.resolve(annotation.family)
                    == radix_lexer::KeywordId::Annotatio.canonical_key()
                    && self.interner.resolve(field.name)
                        == radix_lexer::KeywordId::Target.canonical_key()
                    && let HirAnnotationValue::Symbol(sym) = &field.value
                    && let Some(spec) = lookup_keyword_spec(self.interner.resolve(*sym))
                    && matches!(
                        spec.id,
                        radix_lexer::KeywordId::Functio | radix_lexer::KeywordId::Field
                    )
                {
                    writer.write(&self.annotation_surface_spelling(field.name, surface));
                    writer.write(" = ");
                    writer.write(surface.contextual_keyword(spec.id));
                    continue;
                }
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

    /// Emit `@ faber deprecated ...` (la `@ faber obsoletum ...`) from a [`HirDeprecation`].
    pub(super) fn write_hir_deprecation(
        &self,
        deprecation: &HirDeprecation,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let use_latin_keys = surface.contextual_keyword(radix_lexer::KeywordId::Obsoletum)
            == radix_lexer::KeywordId::Obsoletum.canonical_key();
        writer.write("@ ");
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Faber));
        writer.write(" ");
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Obsoletum));
        let has_braced_only = deprecation.replace.is_some() || deprecation.retired.is_some();
        let has_any_field =
            deprecation.since.is_some() || deprecation.note.is_some() || has_braced_only;
        if !has_braced_only && !(has_any_field && self.format_style.is_common()) {
            if let Some(since) = deprecation.since {
                writer.write(" ");
                self.write_text_literal(since, writer);
            }
            if let Some(note) = deprecation.note {
                writer.write(" ");
                self.write_text_literal(note, writer);
            }
            writer.newline();
            return;
        }
        writer.write(" { ");
        let mut first = true;
        let mut push_field = |key: &str, value: Symbol| {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(key);
            writer.write(" = ");
            self.write_text_literal(value, writer);
        };
        if let Some(since) = deprecation.since {
            let key = if use_latin_keys {
                radix_lexer::KeywordId::Ex.canonical_key()
            } else {
                radix_syntax::AnnotationFieldKey::Since.canonical_name()
            };
            push_field(key, since);
        }
        if let Some(note) = deprecation.note {
            let key = if use_latin_keys {
                radix_syntax::AnnotationFieldKey::Reason.canonical_name()
            } else {
                radix_syntax::AnnotationFieldKey::Note.canonical_name()
            };
            push_field(key, note);
        }
        if let Some(replace) = deprecation.replace {
            let key = if use_latin_keys {
                radix_lexer::KeywordId::Pro.canonical_key()
            } else {
                radix_syntax::AnnotationFieldKey::Replace.canonical_name()
            };
            push_field(key, replace);
        }
        if let Some(retired) = deprecation.retired {
            let key = if use_latin_keys {
                radix_lexer::ANNOTATION_FIELD_FINIS
            } else {
                radix_syntax::AnnotationFieldKey::Retired.canonical_name()
            };
            push_field(key, retired);
        }
        writer.write(" }");
        writer.newline();
    }

    /// Emit one module-scoped `@ faber allow/warn/deny(...)` directive with a trailing newline.
    pub(super) fn write_hir_diagnostic_directive(
        &self,
        directive: &radix_hir::HirDiagnosticDirective,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let level_kw = match directive.level {
            radix_hir::HirDiagnosticLevel::Allow => radix_lexer::KeywordId::Permitte,
            radix_hir::HirDiagnosticLevel::Warn => radix_lexer::KeywordId::Mone,
            radix_hir::HirDiagnosticLevel::Deny => radix_lexer::KeywordId::Nega,
        };
        writer.write("@ ");
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Faber));
        writer.write(" ");
        writer.write(surface.contextual_keyword(level_kw));
        writer.write("(");
        for (index, target) in directive.targets.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(self.interner.resolve(*target));
        }
        writer.write(")");
        writer.newline();
    }

    fn write_faber_deprecated_fields(
        &self,
        fields: &[HirAnnotationField],
        brace_authored: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let mut since = None;
        let mut note = None;
        let mut replace = None;
        let mut retired = None;
        for field in fields {
            let HirAnnotationValue::String(sym) = field.value else {
                continue;
            };
            match radix_syntax::AnnotationFieldKey::from_symbol(field.name, self.interner) {
                Some(radix_syntax::AnnotationFieldKey::Since) => since = Some(sym),
                Some(
                    radix_syntax::AnnotationFieldKey::Note
                    | radix_syntax::AnnotationFieldKey::Reason,
                ) => note = Some(sym),
                Some(radix_syntax::AnnotationFieldKey::Replace) => replace = Some(sym),
                Some(radix_syntax::AnnotationFieldKey::Retired) => retired = Some(sym),
                _ => {}
            }
        }
        let use_latin_keys = surface.contextual_keyword(radix_lexer::KeywordId::Obsoletum)
            == radix_lexer::KeywordId::Obsoletum.canonical_key();
        writer.write("@ ");
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Faber));
        writer.write(" ");
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Obsoletum));
        if since.is_none() && note.is_none() && replace.is_none() && retired.is_none() {
            if self.format_style.is_canonical() {
                writer.write(" {}");
            }
            return;
        }
        if !matches!(
            self.format_style,
            FormatStyle::Canonical | FormatStyle::Common
        ) && !brace_authored
            && replace.is_none()
            && retired.is_none()
        {
            if let Some(since) = since {
                writer.write(" ");
                self.write_text_literal(since, writer);
            }
            if let Some(note) = note {
                writer.write(" ");
                self.write_text_literal(note, writer);
            }
            return;
        }
        writer.write(" { ");
        let mut first = true;
        let mut push_field = |key: &str, value: Symbol| {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(key);
            writer.write(" = ");
            self.write_text_literal(value, writer);
        };
        if let Some(since) = since {
            let key = if use_latin_keys {
                radix_lexer::KeywordId::Ex.canonical_key()
            } else {
                radix_syntax::AnnotationFieldKey::Since.canonical_name()
            };
            push_field(key, since);
        }
        if let Some(note) = note {
            let key = if use_latin_keys {
                radix_syntax::AnnotationFieldKey::Reason.canonical_name()
            } else {
                radix_syntax::AnnotationFieldKey::Note.canonical_name()
            };
            push_field(key, note);
        }
        if let Some(replace) = replace {
            let key = if use_latin_keys {
                radix_lexer::KeywordId::Pro.canonical_key()
            } else {
                radix_syntax::AnnotationFieldKey::Replace.canonical_name()
            };
            push_field(key, replace);
        }
        if let Some(retired) = retired {
            let key = if use_latin_keys {
                radix_lexer::ANNOTATION_FIELD_FINIS
            } else {
                radix_syntax::AnnotationFieldKey::Retired.canonical_name()
            };
            push_field(key, retired);
        }
        writer.write(" }");
    }

    /// Project a canonical annotation family or field symbol through the active surface.
    ///
    /// Registered keyword identities use [`KeywordSurface::contextual_keyword`]; unregistered
    /// spellings pass through unchanged. All registered spellings, including ones with a token
    /// kind, take this contextual lookup path. The symbol must use this generator's interner;
    /// this is a spelling lookup, not contract resolution or identifier escaping.
    fn annotation_surface_spelling(&self, symbol: Symbol, surface: &impl KeywordSurface) -> String {
        let spelling = self.symbol_to_string(symbol);
        if let Some(spec) = lookup_keyword_spec(&spelling) {
            surface.contextual_keyword(spec.id).to_owned()
        } else {
            spelling
        }
    }

    /// Append one named field, forwarding the type site's identity to value emission.
    ///
    /// `field_ordinal` counts type-valued fields only; `None` means this field has no type
    /// site. Both ordinals are zero-based and must match lowering's counters. The caller owns
    /// record delimiters and separators. Carrying owner and ordinals travel together because a
    /// semantic type ID alone cannot recover an authored spelling; field names are localized
    /// independently of their payloads.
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
    /// values use the keyword surface. Finite floats retain float syntax even when integral;
    /// infinities use glyphs, while NaN currently uses the shared formatter's Latin spelling
    /// without surface projection. No authored float digit text survives in this value arm.
    ///
    /// Type values use an authored site only when both `owner` and `field_ordinal` are present;
    /// otherwise they use canonical rendering. A missing site also falls back to canonical
    /// rendering. Present but mismatched or malformed forms record an error for the outer
    /// generation result while an internal `<error>` placeholder keeps local writing possible.
    /// Canonical rendering can separately defer runtime-extent errors.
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
            HirAnnotationValue::String(sym) => self.write_text_literal(*sym, writer),
            HirAnnotationValue::Symbol(sym) => writer.write(&self.symbol_to_string(*sym)),
            HirAnnotationValue::Bool(true) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Verum))
            }
            HirAnnotationValue::Bool(false) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Falsum))
            }
            HirAnnotationValue::Int(n) => writer.write(&n.to_string()),
            HirAnnotationValue::Float(n) => writer.write(&self.format_float_literal(*n)),
            HirAnnotationValue::Nil => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Nulla))
            }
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
    /// keyword surface; this helper neither evaluates nor validates the expression. Expression
    /// type sites and conversion observations therefore follow the expression writer, rather
    /// than being inferred from the annotation's field position.
    fn write_hir_annotation_expr(
        &self,
        expr: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &expr.kind {
            self.write_text_literal(*sym, writer);
            return;
        }
        self.write_expr(expr, names, surface, writer);
    }

    /// Append one retained raw argument token; the caller supplies its preceding space.
    ///
    /// String delimiter kinds normalize to the shared text-literal policy. Big integers retain
    /// their stored text, but floats use the stored numeric value rather than authored text.
    /// Unlike typed float fields, this path does not preserve `.0` for whole-valued floats or
    /// use the shared formatter for non-finite values. These tokens are not reparsed here.
    /// Only tokenless keyword identities in identifier payloads are localized; ordinary
    /// identifiers and registered token-bearing words retain their interned spelling. Colon
    /// is the only explicitly spelled punctuation. Kinds outside the explicit cases use debug
    /// text, so arbitrary token streams have no source-round-trip guarantee and unsupported
    /// kinds do not produce a diagnostic. Token spans do not affect spacing or spelling.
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
                self.write_text_literal(*sym, writer);
            }
            TokenKind::Integer(value) => writer.write(&value.to_string()),
            TokenKind::BigInteger(text) => writer.write(self.interner.resolve(*text)),
            TokenKind::Infinity => writer.write("∞"),
            // Raw float arguments use numeric formatting, unlike typed float fields; the
            // original FloatText payload is not consulted on this path.
            TokenKind::FloatText { value, .. } => {
                writer.write(&value.to_string());
            }
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                let spelling = self.interner.resolve(*sym);
                // Contextual keyword values arrive as identifiers rather than dedicated
                // keyword tokens, but still need projection through the output surface.
                if let Some(spec) = lookup_keyword_spec(spelling)
                    && spec.token_kind.is_none()
                {
                    writer.write(surface.contextual_keyword(spec.id));
                    return;
                }
                writer.write(spelling);
            }
            TokenKind::Colon => writer.write(":"),
            other => writer.write(&format!("{other:?}")),
        }
    }
}
