//! AST-to-HIR expression construction and syntax normalization.
//!
//! `lower_expr` accepts expressions from the parsed program being lowered with
//! the same resolver, symbol interner, and semantic type table. Callers in
//! `lower/stmt.rs`, `lower/decl.rs`, and `lower/annotation.rs` establish the
//! enclosing local/generic scopes, method self type, and initializer context.
//! This file consumes those bindings and introduces temporary scopes for
//! closures, reductions, scans, and sort keys. Pattern bindings and ordinary
//! statement/declaration construction belong to the sibling lowering modules.
//!
//! A non-parenthesized authored expression receives an allocated `HirId` and
//! its AST byte span; parentheses reuse the inner identity and widen its span.
//! Most expression `ty` fields remain `None`, meaning not yet typechecked.
//! Authored target types are interned here through `lower/types.rs`; the
//! synthetic tensor-constructor receiver also carries its claimed type.
//! Normalization preserves semantic operands without choosing overloads,
//! conversion routes, or target legality. The resulting HIR is not proof of
//! successful analysis; typecheck and later analyses under `passes` follow it.
//!
//! HIR IDs and synthetic binding IDs belong to this `Lowerer` run. Returned
//! `TypeId`s and symbols require its matching type table and interner. The
//! accompanying presentation sidecar records glyphs, authored type sites,
//! template holes, variant paths, and tuple labels erased by normalization;
//! delegated embed lowering also records authored paths. Synthesized nodes
//! use explicit spans or the current lowering span. Constructor arrays reuse
//! cloned element IDs; see `construct_zero` for that construction limitation.
//!
//! Failures accumulate structured diagnostics on the lowerer, usually with an
//! `Error` expression; some retain recovery structure or an error type instead.
//! Warnings can accompany a valid node. The semantic coordinator in `lib.rs`
//! stops before typecheck on error-severity diagnostics. Unsupported scan
//! operators are retained for typecheck to reject.
//! Mutations affect lowering state, the interner, type table, and resolver
//! metadata; the reader pack is borrowed read-only. This
//! phase does not print diagnostics, read embedded files, open streams, execute
//! templates or compile-time bodies, or launch processes. Initializer admission
//! and embed construction live in `lower/insere.rs`.

use super::Lowerer;
use crate::builtins::template::{self as builtin_forma};
use crate::template_holes::{TemplateHoleAnalysis, analyze_template};

fn has_overflowing_template_index(template: &str) -> bool {
    let mut chars = template.char_indices().peekable();
    while let Some((_, ch)) = chars.next() {
        if ch != '§' {
            continue;
        }
        let start = chars.peek().map_or(template.len(), |(index, _)| *index);
        let mut end = start;
        while let Some((index, digit)) = chars.peek() {
            if !digit.is_ascii_digit() {
                break;
            }
            end = *index + digit.len_utf8();
            chars.next();
        }
        if end > start && template[start..end].parse::<usize>().is_err() {
            return true;
        }
    }
    false
}

use crate::{Primitive, SemanticErrorKind, TypeId, WarningKind};
use handroll::FxHashSet;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirArrayElement, HirBinOp, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirId, HirLiteral, HirNonNullKind, HirObjectField, HirObjectKey, HirOptionalChainKind,
    HirReductionLockstep, HirUnOp,
};
use radix_syntax::{
    BinaryExpr, Expr, ExprKind, GenericArgExpr, Literal, TypeExpr, TypeExprKind, UnaryExpr,
};

/// The authored form of a template application with named holes: the authored
/// template text and the labeled actuals as `(label, positional slot)`.
///
/// `None` means the application had no named holes, in which case the erased
/// `§`-form text is byte-identical to the authored text and re-emission needs
/// no sidecar record.
type TemplateAuthored = Option<(radix_lexer::Symbol, Vec<(radix_lexer::Symbol, u32)>)>;

/// The parser's private method name for the source-only `⊺` suffix: `x ⊺`
/// parses as a call of this marker method, the same spelling typecheck later
/// rewrites to the transpose intrinsic. Lowering keeps the name and records
/// the call's node id in the presentation `glyph_ids` so re-emission restores
/// the authored glyph instead of the marker.
const GLYPH_TRANSPOSE_MARKER: &str = "__faber_glyph_transpose";

/// The parser's private method name for the source-only `ⅈ` suffix: `x ⅈ`
/// parses as a call of this marker method. Lowering keeps the name and records
/// the call's node id in the presentation `glyph_ids` so re-emission restores
/// the authored ` ⅈ` glyph instead of the marker.
const GLYPH_IMAGINARY_MARKER: &str = "__faber_glyph_imaginary";

/// The parser's private method name for postfix superscript integer powers
/// (`x²`, `r⁻¹`, `evolve¹⁰`). Lowering preserves it as the HIR method symbol
/// and records `HirExprMarkKind::Glyph` so typechecking, formatting, and MIR
/// lowering distinguish direct superscripts (no alternate failure channel;
/// trap on failure) from explicit `.power(n)` calls across serialized HIR.
use radix_semantic_core::passes::shared::GLYPH_POWER_MARKER;

/// Prefix of the private method name a rounding glyph lowers to; the canonical
/// twin (`pavimentum`, `tectum`, `rotunda`) rides after the colon. The private
/// marker spelling lets typecheck reject an ineligible operand (a tensor) by
/// name and then rewrite to the active reader pack's intrinsic surface, while
/// the recorded glyph id keeps re-emission on the authored delimiter.
const ROUNDING_GLYPH_MARKER: &str = "__faber_glyph_round:";
const ROUNDING_METHOD_CANONICALS: [&str; 4] = ["floor", "ceiling", "round", "truncate"];

/// Prefix of the private method name an inclusion glyph (`⊂`, `⊆`, `⊃`, `⊇`)
/// lowers to; the canonical set intrinsic (`subset`, `subseteq`, `supset`,
/// `supseteq`) rides after the colon. Typecheck validates the operands and
/// rewrites the symbol to the canonical set intrinsic so glyphs and methods
/// share one lowering path across every backend while the glyph presentation
/// mark preserves the authored glyph in Faber re-emission.
pub const INCLUSION_GLYPH_MARKER: &str = "__faber_glyph_inclusion:";

/// Lower one resolved AST expression, retaining its source span and semantic operands.
///
/// `expr` must use the symbols and resolver metadata of `lowerer`'s program.
/// The caller establishes enclosing scopes and context before entering here;
/// item bindings come from resolution, while local reads use lowering's own
/// synthetic bindings. The returned tree and any presentation records must
/// travel with that lowerer's interner, type table, and enclosing HIR.
///
/// Except for parentheses, the outer node gets a new run-local `HirId`, the
/// authored byte span, and `ty: None`. Parentheses retain the inner node's ID
/// and type, widening only its span so side tables still name a surviving node.
/// Helpers may allocate additional nodes or return only a normalized kind.
/// `current_span` is mutable diagnostic scratch state: recursive lowering can
/// leave it at a child's span; callers must not rely on restoration.
///
/// # Errors
///
/// Returns a tree rather than a `Result`. Missing names, failed template
/// validation, disallowed initializer forms, and unsupported shapes append
/// diagnostics available through `Lowerer::take_errors`. Recovery may be an
/// `Error` node, an error type, or a partially retained expression. A malformed
/// AST that violates the parser's label invariants can also return `Error`
/// without a new diagnostic during template reordering. A non-`Error` result
/// is not a success test; inspect diagnostic severity before continuing to
/// typecheck. Warnings alone do not invalidate the tree.
pub fn lower_expr(lowerer: &mut Lowerer, expr: &Expr) -> HirExpression {
    // Parentheses are not HIR nodes. Lower the inner expression under its own
    // identity so the presentation records keyed to it (an authored `∷`
    // ascription's `AscriptionTarget` site, for example) still name a node in
    // the finalized HIR. The authored paren extent stays the node's span.
    if let ExprKind::Paren(inner) = &expr.kind {
        let mut child = lower_expr(lowerer, inner);
        child.span = expr.span;
        return child;
    }
    let id = lowerer.next_hir_id();
    let span = expr.span;
    lowerer.current_span = span;

    let kind = match &expr.kind {
        ExprKind::Literal(lit) => {
            // An authored `π` is recorded so Faber re-emission prints the
            // glyph instead of its digits.
            if matches!(lit, Literal::MathAtom { .. }) {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
            }
            if let Literal::IntText { text, .. } = lit {
                lowerer
                    .presentation
                    .exprs
                    .push_int_literal_text(radix_hir::HirIntLiteralText {
                        expr: id,
                        text: *text,
                    });
            } else if let Literal::BigInt(text) = lit {
                let raw = lowerer.interner.resolve(*text);
                if raw.starts_with("0x")
                    || raw.starts_with("0X")
                    || raw.starts_with("0b")
                    || raw.starts_with("0B")
                    || raw.starts_with("0o")
                    || raw.starts_with("0O")
                    || raw.contains('_')
                {
                    lowerer.presentation.exprs.push_int_literal_text(
                        radix_hir::HirIntLiteralText {
                            expr: id,
                            text: *text,
                        },
                    );
                }
            }
            lower_literal(lowerer, lit, expr.span)
        }
        ExprKind::Empty(ident) => {
            lowerer.intern_typed_zero_crea_names();
            lowerer
                .lower_shadowed_builtin(expr.id, ident.name)
                .unwrap_or(HirExpressionKind::Empty)
        }
        ExprKind::KeywordLiteral(keyword) => {
            match lowerer.lower_shadowed_builtin(expr.id, keyword.ident.name) {
                Some(shadowed) => shadowed,
                None => lower_literal(lowerer, &keyword.literal, expr.span),
            }
        }
        ExprKind::Ident(ident) => lowerer.lower_nomen(ident),
        ExprKind::Binary(bin) => {
            // `coalesce each` (word or `⁇` glyph) lowers to the shared `Coalesce`
            // node; the id records the modifier and the authored spelling.
            if matches!(
                bin.op,
                radix_syntax::BinOp::CoalesceEach | radix_syntax::BinOp::CoalesceEachGlyph
            ) {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::CoalesceEach);
            }
            if matches!(
                bin.op,
                radix_syntax::BinOp::CoalesceGlyph | radix_syntax::BinOp::CoalesceEachGlyph
            ) {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
            }
            if matches!(
                bin.op,
                radix_syntax::BinOp::Maximum
                    | radix_syntax::BinOp::Minimum
                    | radix_syntax::BinOp::Subset
                    | radix_syntax::BinOp::SubsetEq
                    | radix_syntax::BinOp::Supset
                    | radix_syntax::BinOp::SupsetEq
                    | radix_syntax::BinOp::SquareBelow
                    | radix_syntax::BinOp::SquareBelowEq
                    | radix_syntax::BinOp::SquareAbove
                    | radix_syntax::BinOp::SquareAboveEq
            ) {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
            }
            lowerer.lower_binarius(bin)
        }
        ExprKind::Unary(unary) => lowerer.lower_unarius(unary, id),
        ExprKind::Ternary(ternary) => lowerer.lower_ternary(ternary),
        ExprKind::Call(call) => {
            let width = if lowerer.compile_time_depth > 0
                && call.type_args.is_empty()
                && call.args.len() == 1
            {
                if let ExprKind::Ident(ident) = &call.callee.kind
                    && lowerer.lookup_name(ident.name).is_none()
                {
                    radix_types::numeric_width::standalone_width_type(
                        lowerer.interner.resolve(ident.name),
                    )
                    .filter(|(_, width)| width.is_unsigned_int())
                } else {
                    None
                }
            } else {
                None
            };
            let kind = if let Some((primitive, width)) = width {
                let target = lowerer
                    .types
                    .intern(crate::Type::SizedNumeric(primitive, width));
                HirExpressionKind::Conversion {
                    source: Box::new(lower_expr(lowerer, &call.args[0].value)),
                    target: HirConversionTarget::Type(target),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                }
            } else {
                lowerer.lower_vocare(call, id)
            };
            if let HirExpressionKind::Call(callee, ..) = &kind
                && let HirExpressionKind::Path(def) = callee.kind
                && matches!(
                    lowerer.resolver.get_symbol(def).map(|s| s.kind),
                    Some(crate::SymbolKind::Variant)
                )
            {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::ParenthesizedCall);
            }
            kind
        }
        ExprKind::Member(member) if member.size_projection.is_some() => {
            let (Some((_, symbol)), ExprKind::Ident(base)) =
                (member.size_projection, &member.object.kind)
            else {
                return HirExpression {
                    id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span: expr.span,
                };
            };
            let Some(base_def) = lowerer
                .lexical_type_param(base.name)
                .and_then(|(id, kind)| (kind == radix_syntax::GenericParamKind::Type).then_some(id))
                .or_else(|| lowerer.resolver.lookup_type(base.name))
            else {
                return HirExpression {
                    id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span: expr.span,
                };
            };
            let index = lowerer.types.intern_index(crate::IndexExpr::Param(symbol));
            let def = lowerer.next_def_id();
            lowerer
                .types
                .assoc_size_value_indices
                .insert(def, (base_def, index));
            lowerer.resolver.register_unbound_symbol(crate::Symbol {
                def_id: def,
                name: symbol,
                kind: crate::SymbolKind::IndexParam,
                ty: None,
                mutable: false,
                span: expr.span,
            });
            HirExpressionKind::Path(def)
        }
        ExprKind::Member(member) => lowerer.lower_membrum(member, id),
        ExprKind::Index(index) => lowerer.lower_index(index),
        ExprKind::SuperscriptPower(power) => lowerer.lower_superscript_power(power, id),
        ExprKind::Gradient(gradient) => lowerer.lower_gradient(gradient),
        ExprKind::OptionalChain(optional) => lowerer.lower_optional_chain(optional),
        ExprKind::NonNull(non_null) => lowerer.lower_non_null(non_null),
        ExprKind::Assign(assign) => lowerer.lower_assign(assign, expr.span),
        ExprKind::Ascribe(verte) => lowerer.lower_verte(verte, id),
        ExprKind::Yield(cede_expr) => lowerer.lower_cede(cede_expr),
        ExprKind::Array(array) => lowerer.lower_serie(array),
        ExprKind::Object(_) => {
            // WHY: bare `{ }` is a JSON value; `ExprKind::Object` survives
            // only inside `Verte` for genus construction, lowered by `lower_verte`.
            // Reaching this arm means a parser invariant broke.
            lowerer.error(radix_diagnostics::DiagnosticId::UnknownLoweringError);
            HirExpressionKind::Error
        }
        ExprKind::Variant(finge) => lowerer.lower_finge(finge, id),
        ExprKind::Closure(closure) => lowerer.lower_clausura(closure, id),
        ExprKind::Range(range) => lowerer.lower_intervallum(range),
        ExprKind::Conversion(conversion) => lowerer.lower_conversion(conversion, id),
        ExprKind::ShapedConversion(conversion) => {
            let source = Box::new(lower_expr(lowerer, &conversion.expr));
            let target_element = lowerer.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Hir(id),
                    slot: radix_hir::HirTypeSlot::ConversionTarget,
                },
                &conversion.target,
                false,
                false,
            );
            let params = conversion.via.iter().map(|via| via.word.name).collect();
            let recovery = conversion
                .recovery
                .as_ref()
                .map(|fallback| Box::new(lower_expr(lowerer, fallback)));
            HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                operator_span: conversion.operator_span,
                source,
                target_element,
                params,
                recovery,
                span: expr.span,
            })
        }
        ExprKind::Route(ad_expr) => lowerer.lower_ad_expr(id, ad_expr),
        ExprKind::FormatCall(scriptum) => lowerer.lower_scriptum_or_binding(expr.id, scriptum),
        ExprKind::Read(lege) => {
            if let Some(kind) = lowerer.lower_shadowed_builtin(expr.id, lege.symbol) {
                kind
            } else {
                if lege.is_line {
                    lowerer.push_error(
                        radix_diagnostics::DiagnosticId::IoFormDeprecated,
                        SemanticErrorKind::Warning(WarningKind::IoFormDeprecated),
                        vec![
                            DiagnosticArg::new("replacement", "console.read_line()"),
                            DiagnosticArg::new("each", "console.read_line()"),
                        ],
                        expr.span,
                    );
                    // FABER-2-SUNSET: only parser-claimed, unshadowed line reads use Norma.
                    if let Some(receiver) = lowerer.deprecated_io_receiver(expr.span) {
                        HirExpressionKind::MethodCall(
                            Box::new(receiver),
                            lowerer.interner.intern("read_line"),
                            Vec::new(),
                            Vec::new(),
                            None,
                        )
                    } else {
                        lowerer.current_span = expr.span;
                        lowerer.error(radix_diagnostics::DiagnosticId::UndefinedName);
                        HirExpressionKind::Error
                    }
                } else {
                    HirExpressionKind::ReadLine
                }
            }
        }

        // `praefixum` is legal only as the whole initializer of a `=`
        // constant (module level, block level, genus field default), which
        // lowers through `lower_compile_time_initializer`. Every other
        // position (a runtime `←` store, an operand, an argument) reaches
        // here and is refused.
        ExprKind::Comptime(_) => {
            lowerer.push_error(
                radix_diagnostics::DiagnosticId::ComptimeOutsideConstant,
                SemanticErrorKind::PraefixumInvalid,
                Vec::new(),
                expr.span,
            );
            HirExpressionKind::Error
        }
        // The parser claims `insere "path"` in any expression position; it
        // is legal only inside a compile-time initializer tree.
        ExprKind::Embed(insere) => lowerer.lower_insere(insere, id, span),
        ExprKind::Self_(ident) => lowerer
            .lower_shadowed_builtin(expr.id, ident.name)
            .unwrap_or_else(|| lowerer.lower_ego(ident.span)),
        // Parentheses carry no HIR node; the early return above lowers them.
        // Reaching this arm means that invariant was violated after id allocation.
        ExprKind::Paren(_) => {
            lowerer.error(radix_diagnostics::DiagnosticId::UnknownLoweringError);
            HirExpressionKind::Error
        }
        ExprKind::TypeCheck(type_check) => lowerer.lower_type_check(type_check, id),
        ExprKind::Tuple(iuncta) => lowerer.lower_iuncta(iuncta, id),
        ExprKind::Construct(ty) => lowerer.lower_construct(ty, id, expr.span),
        ExprKind::Reduce(reduction) => {
            if reduction.glyph {
                lowerer
                    .presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
            }
            lower_reducta(lowerer, id, reduction)
        }
        ExprKind::CarriedReduce(reduction) => lower_carried_reducta(lowerer, reduction, span),
        ExprKind::Scan(scan_expr) => lower_scan(lowerer, scan_expr, id),
        ExprKind::Map(map) => {
            let space_source = map
                .sources
                .first()
                .is_some_and(|source| match &source.kind {
                    ExprKind::Ident(ident) => lowerer
                        .lookup_name(ident.name)
                        .and_then(|id| lowerer.resolver.bare_space_def_id(id))
                        .is_some(),
                    ExprKind::Member(member) => {
                        let ExprKind::Ident(namespace) = &member.object.kind else {
                            return false;
                        };
                        lowerer
                            .lookup_name(namespace.name)
                            .and_then(|id| lowerer.resolver.get_symbol(id))
                            .filter(|symbol| symbol.kind == crate::SymbolKind::Module)
                            .and_then(|symbol| {
                                lowerer
                                    .resolver
                                    .namespace_file_type_def(symbol.name, member.member.name)
                            })
                            .and_then(|id| lowerer.resolver.get_symbol(id))
                            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Space)
                    }
                    _ => false,
                });
            if space_source {
                lowerer.interner.intern("values");
                lowerer.interner.intern("valid");
            }
            // Each source has one value binder; a field name has one coordinate.
            let head_refusal = if map.binders.len() != map.sources.len() {
                Some(radix_diagnostics::DiagnosticId::MapFieldsRequiresSingleBinder)
            } else if map.apud.as_ref().is_some_and(|names| names.len() != 1) && !space_source {
                Some(radix_diagnostics::DiagnosticId::MapFieldsCoordinatesUnsupported)
            } else {
                None
            };
            if let Some(diagnostic) = head_refusal {
                lowerer.push_error(
                    diagnostic,
                    SemanticErrorKind::PraefixumInvalid,
                    Vec::new(),
                    expr.span,
                );
                return HirExpression {
                    id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span,
                };
            }
            // A supported single-source map lowers to `MapFields` with empty
            // steps; typecheck unrolls one checked step per field. The source
            // lowers outside the binder scope, so it may not reference the
            // binder. The term body keeps its control-flow boundary: `stop`
            // must not escape into an enclosing carried reduction.
            let source = Box::new(lower_expr(lowerer, &map.sources[0]));
            let conversion = map.conversion.as_ref().map(|ty| lowerer.lower_type(ty));
            let extra_sources: Vec<_> = map.sources[1..]
                .iter()
                .map(|source| lower_expr(lowerer, source))
                .collect();
            lowerer.push_scope();
            let binder = lowerer.next_def_id();
            lowerer.bind_local(map.binders[0].name, binder);
            let additional = extra_sources
                .into_iter()
                .zip(&map.binders[1..])
                .map(|(source, name)| {
                    let def = lowerer.next_def_id();
                    lowerer.bind_local(name.name, def);
                    (source, def, name.name)
                })
                .collect();
            let mut pending_labels = Vec::new();
            let name_binding = map.apud.as_ref().map(|items| {
                let first = &items[0];
                let def = lowerer.next_def_id();
                lowerer.bind_local(first.binding.name, def);
                if let Some(label_ident) = &first.label {
                    let label_def = lowerer.next_def_id();
                    lowerer.bind_local(label_ident.name, label_def);
                    pending_labels.push((0u32, label_def, label_ident.name, label_ident.span, def));
                }
                (def, first.binding.name)
            });
            let coordinates = map
                .apud
                .as_ref()
                .into_iter()
                .flatten()
                .enumerate()
                .skip(1)
                .map(|(slot, item)| {
                    let def = lowerer.next_def_id();
                    lowerer.bind_local(item.binding.name, def);
                    if let Some(label_ident) = &item.label {
                        let label_def = lowerer.next_def_id();
                        lowerer.bind_local(label_ident.name, label_def);
                        pending_labels.push((
                            u32::try_from(slot).unwrap_or(u32::MAX),
                            label_def,
                            label_ident.name,
                            label_ident.span,
                            def,
                        ));
                    }
                    (def, item.binding.name)
                })
                .collect();
            lowerer.body_frames.push(super::BodyFrame::TermBody);
            let before = lowerer.errors.len();
            let mut body = lowerer.lower_block(&map.body);
            lowerer.body_frames.pop();
            lowerer.pop_scope();
            if !pending_labels.is_empty() {
                let mut prelude = Vec::with_capacity(pending_labels.len());
                for (slot, label_def, label_name, label_span, pos_def) in pending_labels {
                    let subject_id = lowerer.next_hir_id();
                    let field_id = lowerer.next_hir_id();
                    let stmt_id = lowerer.next_hir_id();
                    prelude.push(radix_hir::HirStatement {
                        id: stmt_id,
                        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                            def_id: label_def,
                            name: label_name,
                            ty: None,
                            init: Some(HirExpression {
                                id: field_id,
                                kind: HirExpressionKind::Field(
                                    Box::new(HirExpression {
                                        id: subject_id,
                                        kind: HirExpressionKind::Path(binder),
                                        ty: None,
                                        span: label_span,
                                    }),
                                    label_name,
                                ),
                                ty: None,
                                span: label_span,
                            }),
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: radix_hir::HirLocalSize::None,
                        }),
                        span: label_span,
                    });
                    lowerer.presentation.loops.labeled_coordinates.push(
                        radix_hir::HirLabeledCoordinate {
                            expr: id,
                            slot,
                            stmt_id: Some(stmt_id),
                            label_local: label_def,
                            label: label_name,
                            position_local: pos_def,
                        },
                    );
                }
                body.statements.splice(0..0, prelude);
            }
            if lowerer.errors[before..].iter().any(|error| {
                error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionStopInClosure)
            }) {
                return HirExpression {
                    id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span,
                };
            }
            HirExpressionKind::MapFields {
                source,
                binder,
                binder_name: map.binders[0].name,
                additional,
                name_binding,
                coordinates,
                space_map: false,
                conversion,
                authored_body: Box::new(body),
                steps: Vec::new(),
            }
        }
        ExprKind::Sort(sort) => lower_sort(lowerer, sort),
        ExprKind::SortKeys(sort) => lower_sort_keys(lowerer, sort),
        // `⇇` copy-into lowers to the typed HIR node; typecheck owns the
        // tensor-storage, exact-type and alias rules.
        ExprKind::CopyInto(copy) => lowerer.lower_copy_into(copy),
        ExprKind::Trap(trap) => lower_trap(lowerer, trap),
        ExprKind::CallDefault(call_default) => lower_call_default(lowerer, call_default),
        // `value ¶ "spec"` keeps the spec literal's text; typecheck parses
        // and validates it against the value's type.
        ExprKind::Format(format) => HirExpressionKind::Format {
            value: Box::new(lower_expr(lowerer, &format.value)),
            spec: format.spec,
        },
        ExprKind::SpaceSpecialize(space) => HirExpressionKind::SpaceSpecialize {
            space: lowerer.lower_space_expr(space),
        },
    };

    HirExpression {
        id,
        kind,
        ty: None,
        span,
    }
}

/// Lower `reducta via <Op>` to the source-shaped `Reduction` node.
///
/// The node is deliberately not normalized to a loop: a reduction is an
/// expression with a term body, while `itera` remains a statement with its
/// own control-flow and mutation semantics, so keeping the two shapes
/// distinct keeps each consumer's rules simple. Admission and typing are
/// typecheck's business; this function only builds the node.
///
/// Synthetic `DefId`s distinguish the coordinates and
/// optional element bindings from resolver-owned definitions. The primary and
/// lockstep sources and optional identity lower in the enclosing scope. Extra
/// binders are paired with their sources and added after the primary binding,
/// inside the body scope. Coordinates are then bound for the group expression;
/// all element bindings are added only afterward for the optional
/// body. The temporary scope is popped before returning. Absent identity,
/// grouping, or body stays `None`, and no coordinates yields an empty list;
/// typecheck determines which combinations are valid for the chosen operator.
/// Lower a reduction's `pro` grouping expression, preserving fresh bare
/// identifiers as named-group-key candidates in `HirLoopPresentation` (#4946).
///
/// Identifiers already bound in outer scope or `at` (including labeled
/// `at [year: i]` axis bindings), size/space/index parameters, and bare union
/// variants lower through ordinary `lower_expr` and never define a second local.
fn lower_reducta_group(lowerer: &mut Lowerer, expr_id: HirId, group: &Expr) -> HirExpression {
    let mut fresh_defs: Vec<(radix_lexer::Symbol, radix_hir::DefId)> = Vec::new();
    let mut lower_key =
        |lowerer: &mut Lowerer, key: &Expr, slot: usize| -> HirExpression {
            if let ExprKind::Ident(ident) = &key.kind
                && lowerer.lookup_name(ident.name).is_none()
                && !matches!(
                    lowerer.lexical_type_param(ident.name),
                    Some((_, radix_syntax::GenericParamKind::Size))
                )
                && !(lowerer.lexical_space_param_kind(ident.name)
                    == Some(radix_syntax::SpaceParamKind::Space)
                    && lowerer.lexical_type_param(ident.name).is_some())
                && !lowerer
                    .resolver
                    .lookup(ident.name)
                    .and_then(|def_id| lowerer.resolver.get_symbol(def_id))
                    .is_some_and(|symbol| symbol.kind == crate::SymbolKind::IndexParam)
                && matches!(
                    lowerer.resolver.lookup_variant_bare(ident.name),
                    crate::BareVariantLookup::None
                )
            {
                let def_id = if let Some((_, existing)) =
                    fresh_defs.iter().find(|(name, _)| *name == ident.name)
                {
                    *existing
                } else {
                    let id = lowerer.next_def_id();
                    fresh_defs.push((ident.name, id));
                    id
                };
                lowerer.presentation.loops.group_key_candidates.push(
                    radix_hir::HirGroupKeyCandidate {
                        expr: expr_id,
                        slot: u32::try_from(slot).unwrap_or(u32::MAX),
                        def_id,
                        name: ident.name,
                    },
                );
                return HirExpression {
                    id: lowerer.next_hir_id(),
                    kind: HirExpressionKind::Path(def_id),
                    ty: None,
                    span: ident.span,
                };
            }
            lower_expr(lowerer, key)
        };

    let lowered = if let ExprKind::Array(array) = &group.kind {
        let mut slot = 0usize;
        let elements = array
            .elements
            .iter()
            .map(|element| match element {
                radix_syntax::ArrayElement::Expr { expr, marker: None } => {
                    let current = slot;
                    slot += 1;
                    HirArrayElement::Expr(lower_key(lowerer, expr, current))
                }
                radix_syntax::ArrayElement::Expr { expr, .. } => {
                    HirArrayElement::Expr(lower_expr(lowerer, expr))
                }
                radix_syntax::ArrayElement::Spread { expr, .. } => {
                    HirArrayElement::Spread(lower_expr(lowerer, expr))
                }
                radix_syntax::ArrayElement::Infer(hole_span) => HirArrayElement::Infer(*hole_span),
            })
            .collect();
        HirExpression {
            id: lowerer.next_hir_id(),
            kind: HirExpressionKind::Array(elements),
            ty: None,
            span: group.span,
        }
    } else {
        lower_key(lowerer, group, 0)
    };

    for (name, def_id) in fresh_defs {
        lowerer.bind_local(name, def_id);
    }
    lowered
}

fn lower_reducta(
    lowerer: &mut Lowerer,
    expr_id: HirId,
    reduction: &radix_syntax::ReduceExpr,
) -> HirExpressionKind {
    let directive = reduction
        .filum
        .as_ref()
        .map(|word| lowerer.collective_directive(word));
    let source = Box::new(lower_expr(lowerer, &reduction.source));
    let lockstep_sources = reduction
        .lockstep
        .iter()
        .map(|source| lower_expr(lowerer, source))
        .collect::<Vec<_>>();
    let identity = reduction
        .identity
        .as_ref()
        .map(|e| Box::new(lower_expr(lowerer, e)));
    lowerer.push_scope();
    let mut coordinates = Vec::with_capacity(reduction.apud.len());
    for (slot, item) in reduction.apud.iter().enumerate() {
        let pos_id = lowerer.next_def_id();
        lowerer.bind_local(item.binding.name, pos_id);
        coordinates.push((pos_id, item.binding.name));
        if let Some(label_ident) = &item.label {
            let label_id = lowerer.next_def_id();
            lowerer.bind_local(label_ident.name, label_id);
            lowerer
                .presentation
                .loops
                .labeled_coordinates
                .push(radix_hir::HirLabeledCoordinate {
                    expr: expr_id,
                    slot: u32::try_from(slot).unwrap_or(u32::MAX),
                    stmt_id: None,
                    label_local: label_id,
                    label: label_ident.name,
                    position_local: pos_id,
                });
        }
    }
    let group = reduction
        .group
        .as_ref()
        .map(|e| Box::new(lower_reducta_group(lowerer, expr_id, e)));
    // The `filum` word is a directive, not a binding: it enters no scope, so a
    // body reference resolves outside the head (an outer `lane` stays itself).
    let mut prelude = Vec::new();
    let mut raw_binding = None;
    let pattern_binding = reduction.binding_pattern.as_ref().map(|pattern| {
        let id = lowerer.next_def_id();
        let name = lowerer.fresh_itera_binding_name(pattern);
        lowerer.bind_local(name, id);
        let subject = radix_syntax::Expr {
            id: u32::MAX,
            kind: radix_syntax::ExprKind::Ident(radix_syntax::Ident {
                name,
                span: reduction.source.span,
            }),
            span: reduction.source.span,
        };
        prelude =
            lowerer.lower_array_destructure_pattern(pattern, &subject, reduction.mutability, false);
        (id, name)
    });
    let binding = pattern_binding.or_else(|| {
        reduction.binding.as_ref().map(|ident| {
            if let Some(tail) = &reduction.binding_conversion {
                let raw_id = lowerer.next_def_id();
                let raw_name = lowerer
                    .interner
                    .intern(&format!("__reducta_raw_{}", raw_id.0));
                // The synthetic path uses its DefId directly; do not shadow authored names.
                let (stmt, local_id) = lowerer.lower_itera_conversio_tail(
                    ident,
                    raw_id,
                    tail,
                    reduction.mutability == radix_syntax::AstMutability::Mutable,
                );
                let binding = (local_id, ident.name);
                prelude.push(stmt);
                raw_binding = Some((raw_id, raw_name));
                binding
            } else {
                let id = lowerer.next_def_id();
                lowerer.bind_local(ident.name, id);
                (id, ident.name)
            }
        })
    });
    let lockstep = reduction
        .lockstep_bindings
        .iter()
        .zip(lockstep_sources)
        .enumerate()
        .map(|(index, (ident, source))| {
            if let Some(tail) = reduction
                .lockstep_binding_conversions
                .get(index)
                .and_then(Option::as_ref)
            {
                // A converted lockstep binder mirrors the primary binder: the raw
                // source member lands in a hidden definition and the authored name
                // holds the converted value, spliced ahead of the filter and term.
                let raw_id = lowerer.next_def_id();
                let raw_name = lowerer
                    .interner
                    .intern(&format!("__reducta_raw_{}", raw_id.0));
                let (stmt, local_id) = lowerer.lower_itera_conversio_tail(
                    ident,
                    raw_id,
                    tail,
                    reduction.mutability == radix_syntax::AstMutability::Mutable,
                );
                prelude.push(stmt);
                return HirReductionLockstep {
                    source,
                    binding: (local_id, ident.name),
                    raw_binding: Some((raw_id, raw_name)),
                };
            }
            let id = lowerer.next_def_id();
            lowerer.bind_local(ident.name, id);
            HirReductionLockstep {
                source,
                binding: (id, ident.name),
                raw_binding: None,
            }
        })
        .collect();
    let filter = lowerer.lower_filter_chain(&reduction.filters).map(Box::new);
    let body = reduction.body.as_ref().map(|body| {
        lowerer.body_frames.push(super::BodyFrame::TermBody);
        let lowered = lowerer.lower_block(body);
        lowerer.body_frames.pop();
        lowered
    });
    lowerer.pop_scope();
    let op = match &reduction.op {
        radix_syntax::ReductionOperator::Param(ident) => lower_policy_reduction_slot(
            lowerer,
            ident,
            radix_diagnostics::DiagnosticId::ReductionUnknownOperator,
        ),
        radix_syntax::ReductionOperator::Word(op) => match op {
            radix_syntax::ReduceOp::Sum => radix_hir::HirReductionOp::Sum,
            radix_syntax::ReduceOp::Product => radix_hir::HirReductionOp::Product,
            radix_syntax::ReduceOp::Max => radix_hir::HirReductionOp::Max,
            radix_syntax::ReduceOp::Min => radix_hir::HirReductionOp::Min,
            radix_syntax::ReduceOp::ArgMax => radix_hir::HirReductionOp::ArgMax,
            radix_syntax::ReduceOp::ArgMin => radix_hir::HirReductionOp::ArgMin,
            radix_syntax::ReduceOp::All => radix_hir::HirReductionOp::All,
            radix_syntax::ReduceOp::Any => radix_hir::HirReductionOp::Any,
            radix_syntax::ReduceOp::Count => radix_hir::HirReductionOp::Count,
            radix_syntax::ReduceOp::First => radix_hir::HirReductionOp::First,
        },
    };
    HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        coordinates,
        walk_coordinates: Vec::new(),
        group,
        filum: directive,
        binding,
        filter,
        body,
        identity,
        mutable: reduction.mutability == radix_syntax::AstMutability::Mutable,
        prelude,
        raw_binding,
    }
}

/// Lower `reducta <head> cum <init> ut <carry> [sit ...] { ... }` to `CarriedReduce`.
///
/// The initializer lowers in the enclosing scope before any head binder or carry
/// enters scope. The head lowers through the shared `itera` lowering path so
/// comma-separated nests, lockstep `et`, ranges, `de`, `apud`, `?` holes, and
/// filters keep identical structure and diagnostics. The carry binding is bound
/// only for the leaf filters and body inside `BodyFrame::Carried`.
fn lower_carried_reducta(
    lowerer: &mut Lowerer,
    reduction: &radix_syntax::CarriedReduceExpr,
    span: radix_lexer::Span,
) -> HirExpressionKind {
    let init = Box::new(lower_expr(lowerer, &reduction.init));
    let carry_def = lowerer.next_def_id();
    let carry = (carry_def, reduction.carry.name);
    let levels = reduction.clauses.len();
    let input = super::stmt::IteraLowerInput {
        clauses: &reduction.clauses,
        bindings: &reduction.bindings,
        conversions: &[],
        apud: super::stmt::IteraApudInput::Unlabeled(&reduction.apud),
        filum: None,
        mutability: reduction.mutability,
        guard: None,
        filters: &reduction.filters,
        body: super::stmt::IteraBodyRef::Block(&reduction.body),
        catch: None,
        carried: Some(carry),
    };
    let nest = Box::new(lowerer.lower_itera_input_expr(&input, span));
    HirExpressionKind::CarriedReduce {
        init,
        carry,
        state_ty: None,
        levels,
        nest,
    }
}

/// Lower `scande via <Op>` to the source-shaped `Scan` node.
///
/// The source lowers outside the scan-local scope. Coordinates become visible
/// to grouping, then a fresh synthetic `DefId` for the element binding becomes
/// visible to the body. The required thread directive binds nothing.
/// `group_domain: None` means no finite grouping-domain fact has been established yet; typecheck owns it.
/// No grouping expression is represented by `group: None`.
/// Typecheck rejects operators that are not supported by scans.
fn lower_scan(
    lowerer: &mut Lowerer,
    scan: &radix_syntax::ScanExpr,
    scan_id: radix_hir::HirId,
) -> HirExpressionKind {
    let directive = lowerer.collective_directive(&scan.filum);
    let source = Box::new(lower_expr(lowerer, &scan.source));
    lowerer.push_scope();
    let coordinates = scan
        .apud
        .iter()
        .map(|ident| {
            let id = lowerer.next_def_id();
            lowerer.bind_local(ident.name, id);
            (id, ident.name)
        })
        .collect();
    let group = scan
        .group
        .as_ref()
        .map(|expr| Box::new(lower_expr(lowerer, expr)));
    // The `filum` word is a directive, not a binding (see lower_reduction).
    let (binding_id, binding_name, conversion_local) = if let Some(tail) = &scan.binding_conversion
    {
        let binding_id = lowerer.next_def_id();
        let binding_name = lowerer
            .interner
            .intern(&format!("__scan_element_{}", binding_id.0));
        let local = lowerer
            .lower_itera_conversio_tail(&scan.binding, binding_id, tail, false)
            .0;
        (binding_id, binding_name, Some(local))
    } else {
        let binding_id = lowerer.next_def_id();
        lowerer.bind_local(scan.binding.name, binding_id);
        (binding_id, scan.binding.name, None)
    };
    lowerer.body_frames.push(super::BodyFrame::TermBody);
    let mut body = lowerer.lower_block(&scan.body);
    lowerer.body_frames.pop();
    if let Some(local) = conversion_local {
        if let radix_hir::HirStatementKind::Local(local_data) = &local.kind {
            lowerer.presentation.loops.scan_binder_conversions.push(
                radix_hir::HirScanBinderConversion {
                    expr: scan_id,
                    local: local_data.def_id,
                },
            );
        }
        body.statements.insert(0, local);
    }
    lowerer.pop_scope();

    let op = match &scan.op {
        radix_syntax::ReductionOperator::Param(ident) => lower_policy_reduction_slot(
            lowerer,
            ident,
            radix_diagnostics::DiagnosticId::ScanUnknownOperator,
        ),
        radix_syntax::ReductionOperator::Word(op) => match op {
            radix_syntax::ReduceOp::Sum => radix_hir::HirReductionOp::Sum,
            radix_syntax::ReduceOp::Product => radix_hir::HirReductionOp::Product,
            radix_syntax::ReduceOp::Max => radix_hir::HirReductionOp::Max,
            radix_syntax::ReduceOp::Min => radix_hir::HirReductionOp::Min,
            radix_syntax::ReduceOp::All => radix_hir::HirReductionOp::All,
            radix_syntax::ReduceOp::Any => radix_hir::HirReductionOp::Any,
            radix_syntax::ReduceOp::Count => radix_hir::HirReductionOp::Count,
            radix_syntax::ReduceOp::ArgMax => radix_hir::HirReductionOp::ArgMax,
            radix_syntax::ReduceOp::ArgMin => radix_hir::HirReductionOp::ArgMin,
            radix_syntax::ReduceOp::First => radix_hir::HirReductionOp::First,
        },
    };
    let total = match scan.total {
        radix_syntax::ScanTotal::Inclusive => radix_hir::HirScanTotal::Inclusive,
        radix_syntax::ScanTotal::Exclusive => radix_hir::HirScanTotal::Exclusive,
    };
    let order = match scan.order {
        radix_syntax::SortDirection::Ascending => radix_hir::HirSortDirection::Ascending,
        radix_syntax::SortDirection::Descending => radix_hir::HirSortDirection::Descending,
    };
    HirExpressionKind::Scan {
        op,
        total,
        source,
        coordinates,
        group,
        group_domain: None,
        order,
        directive,
        binding: (binding_id, binding_name),
        body,
    }
}

/// Lower the source shape of `ordinata via <Direction>` while preserving its
/// declaration in HIR.
///
/// The optional key body binds its element name in its own scope, as the
/// reduction body does. The source lowers before that scope is opened;
/// `binding: None` and `body: None` retain the form without an authored key
/// body rather than synthesizing an identity key. Typecheck owns the source
/// and key rules.
fn lower_sort(lowerer: &mut Lowerer, sort: &radix_syntax::SortExpr) -> HirExpressionKind {
    let source = Box::new(lower_expr(lowerer, &sort.source));
    lowerer.push_scope();
    let binding = sort.binding.as_ref().map(|ident| {
        let id = lowerer.next_def_id();
        lowerer.bind_local(ident.name, id);
        (id, ident.name)
    });
    let body = sort.body.as_ref().map(|body| {
        lowerer.body_frames.push(super::BodyFrame::SortKey);
        let lowered = lowerer.lower_block(body);
        lowerer.body_frames.pop();
        lowered
    });
    lowerer.pop_scope();
    HirExpressionKind::Sort {
        direction: match &sort.direction {
            radix_syntax::SortOrder::Param(ident) => {
                validate_policy_slot(
                    lowerer,
                    ident,
                    radix_diagnostics::DiagnosticId::SortUnknownDirection,
                );
                radix_hir::HirSortDirection::Param(ident.name)
            }
            radix_syntax::SortOrder::Word(direction) => match direction {
                radix_syntax::SortDirection::Ascending => radix_hir::HirSortDirection::Ascending,
                radix_syntax::SortDirection::Descending => radix_hir::HirSortDirection::Descending,
            },
        },
        source_mode: match sort.source_mode {
            radix_syntax::SortSourceMode::Values => radix_hir::HirSortSource::Values,
            radix_syntax::SortSourceMode::Keys => radix_hir::HirSortSource::Keys,
        },
        source,
        binding,
        body,
        mutable: sort.mutability == radix_syntax::AstMutability::Mutable,
    }
}

/// Lower a triangle-keyed sort expression with optional trailing observation range.
///
/// Key projections are resolved and typed in typecheck via `lookup_named_projection`;
/// lowering preserves authored order, triangle directions, and trailing range verbatim.
fn lower_sort_keys(lowerer: &mut Lowerer, sort: &radix_syntax::SortKeysExpr) -> HirExpressionKind {
    let source = Box::new(lower_expr(lowerer, &sort.source));
    let keys = sort
        .keys
        .iter()
        .map(|key| radix_hir::HirSortKey {
            name: key.key.name,
            direction: match key.direction {
                radix_syntax::SortKeyDirection::AscNullsLast => {
                    radix_hir::HirSortKeyDirection::AscNullsLast
                }
                radix_syntax::SortKeyDirection::DescNullsLast => {
                    radix_hir::HirSortKeyDirection::DescNullsLast
                }
                radix_syntax::SortKeyDirection::AscNullsFirst => {
                    radix_hir::HirSortKeyDirection::AscNullsFirst
                }
                radix_syntax::SortKeyDirection::DescNullsFirst => {
                    radix_hir::HirSortKeyDirection::DescNullsFirst
                }
            },
            ty: None,
            span: key.span,
        })
        .collect();
    let range = sort.range.as_ref().map(|range| radix_hir::HirSortRange {
        mode: match range.mode {
            radix_syntax::SortRangeMode::Range => radix_hir::HirSortRangeMode::Range,
            radix_syntax::SortRangeMode::Exclusive => radix_hir::HirSortRangeMode::Exclusive,
            radix_syntax::SortRangeMode::Inclusive => radix_hir::HirSortRangeMode::Inclusive,
        },
        expr: Box::new(lower_expr(lowerer, &range.expr)),
        span: range.span,
    });
    HirExpressionKind::SortKeys {
        source_mode: match sort.source_mode {
            radix_syntax::SortSourceMode::Values => radix_hir::HirSortSource::Values,
            radix_syntax::SortSourceMode::Keys => radix_hir::HirSortSource::Keys,
        },
        source,
        keys,
        range,
    }
}

/// Lower the `capta { ... }` capture boundary.
///
/// The body is an ordinary block with its own scope; its trailing expression
/// statement is lifted into the block's tail slot as the success value. No
/// `cape` clause attaches and there is no early-success exit yet. The
/// boundary's result is the builtin genus `trapped<R, T>`, so lowering marks
/// the genus applied on the resolver: the injected HIR enum item then ships
/// with the module exactly as a written `trapped<...>` type position would.
fn lower_trap(lowerer: &mut Lowerer, trap: &radix_syntax::TrapExpr) -> HirExpressionKind {
    lowerer.current_span = trap.span;
    lowerer.resolver.mark_builtin_trapped_applied();
    let mut body = lowerer.lower_block(&trap.body);
    lift_trailing_expression_stmt(lowerer, &mut body);
    HirExpressionKind::Trap(Box::new(body))
}

/// Lower `call ⊥ default` through the trap machinery: the call becomes the
/// trailing expression of a synthetic trap body, and the default stays a
/// separate operand evaluated only on failure. `err_ty` starts `None`; it is
/// a typecheck fact, not a syntactic one.
fn lower_call_default(
    lowerer: &mut Lowerer,
    call_default: &radix_syntax::CallDefaultExpr,
) -> HirExpressionKind {
    let call = lower_expr(lowerer, &call_default.call);
    let span = call.span;
    let body = radix_hir::HirBlock::simple(Vec::new(), Some(Box::new(call)), span);
    HirExpressionKind::CallDefault {
        body: Box::new(body),
        default: Box::new(lower_expr(lowerer, &call_default.default)),
        err_ty: None,
    }
}

/// Lower a literal expression.
///
/// Backtick `Forma` literals construct the builtin capture even when unapplied
/// and given no arguments; they do not become string literals or rendered text.
/// Every other literal uses `lower/literal.rs`'s shared mapping. A mapping
/// failure becomes a lowering diagnostic and an `Error` expression.
fn lower_literal(
    lowerer: &mut Lowerer,
    lit: &Literal,
    span: radix_lexer::Span,
) -> HirExpressionKind {
    if matches!(lit, Literal::Unit) {
        return HirExpressionKind::Block(radix_hir::HirBlock::simple(
            vec![radix_hir::HirStatement {
                id: lowerer.next_hir_id(),
                kind: radix_hir::HirStatementKind::Pass,
                span,
            }],
            None,
            span,
        ));
    }
    if let Literal::Template(template) = lit {
        return lowerer.lower_forma_capture(*template, Vec::new());
    }
    match super::literal::literal_to_hir(lit, lowerer.interner) {
        Ok(literal) => {
            // Typecheck borrows the interner immutably. Reserve canonical digits here
            // without changing integer HIR, including for non-decimal spellings.
            match &literal {
                HirLiteral::Int(value) => {
                    lowerer.interner.intern(&value.to_string());
                }
                HirLiteral::BigInt(digits) => {
                    lowerer.interner.intern(digits);
                }
                _ => {}
            }
            HirExpressionKind::Literal(literal)
        }
        Err(message) => {
            lowerer.error_from_message(message);
            HirExpressionKind::Error
        }
    }
}

/// Lift a value-block's trailing expression statement into the block's
/// tail-expression slot.
///
/// Authored blocks lower with `expr: None` (block values are ordinarily
/// `redde`-driven), but some expression bodies are bare trailing expressions:
/// a predicate body and the `capta` trap body (whose final expression is the
/// success value). The last expression statement of the block becomes the
/// block value; everything before it is ordinary sequential preamble. The
/// source statement's presentation owner follows the expression into that
/// slot; leaving it on the removed statement would orphan its comments even
/// though the value itself survives.
fn lift_trailing_expression_stmt(lowerer: &mut Lowerer, body: &mut radix_hir::HirBlock) {
    if body.expr.is_some() {
        return;
    }
    let Some(trailing) = body.statements.pop() else {
        return;
    };
    let expr = match trailing.kind {
        radix_hir::HirStatementKind::Expr(expr) => expr,
        other => {
            body.statements.push(radix_hir::HirStatement {
                id: trailing.id,
                span: trailing.span,
                kind: other,
            });
            return;
        }
    };
    let statement_owner = radix_hir::HirOwnerRef::Hir(trailing.id);
    if let Some(owner) = lowerer
        .presentation
        .trivia
        .owners
        .iter_mut()
        .rev()
        .find(|owner| owner.semantic.as_ref() == Some(&statement_owner))
    {
        owner.semantic = Some(radix_hir::HirOwnerRef::Hir(expr.id));
    }
    body.expr = Some(Box::new(expr));
}

impl Lowerer<'_> {
    /// Resolve an expression identifier that must already name something.
    ///
    /// Pattern and declaration lowering allocate new bindings; this lookup
    /// only consumes existing bindings. Lowerer-local names take precedence
    /// over resolver bindings, followed by lexical or resolved size parameters
    /// and then an unambiguous bare variant. An absent or ambiguous variant
    /// records `undefined_name` at the identifier span and returns `Error`;
    /// this path never invents a definition to make a read succeed.
    fn lower_nomen(&mut self, ident: &radix_syntax::Ident) -> HirExpressionKind {
        if let Some(def_id) = self.lookup_name(ident.name) {
            return HirExpressionKind::Path(def_id);
        }
        // A `magnitudo` (size) parameter names a read-only compile-time
        // integer value: its `DefId` lowers as an ordinary path, and MIR
        // resolves it through the size-parameter side table
        // (`size_param_sources`) rather than from runtime storage, converting
        // to the integer value where the consumer needs one.
        if let Some((def_id, radix_syntax::GenericParamKind::Size)) =
            self.lexical_type_param(ident.name)
        {
            return HirExpressionKind::Path(def_id);
        }
        // Lexical `space S` witness parameters resolve to their own `DefId`
        // so `S.length()`, `S.capacity()`, `S.ordinal(p)`, and `S[i]` lower
        // through the exact same space-receiver path as concrete spaces.
        if self.lexical_space_param_kind(ident.name) == Some(radix_syntax::SpaceParamKind::Space)
            && let Some((def_id, _)) = self.lexical_type_param(ident.name)
        {
            return HirExpressionKind::Path(def_id);
        }
        if let Some(def_id) = self.resolver.lookup(ident.name)
            && self
                .resolver
                .get_symbol(def_id)
                .is_some_and(|symbol| symbol.kind == crate::SymbolKind::IndexParam)
        {
            return HirExpressionKind::Path(def_id);
        }
        match self.resolver.lookup_variant_bare(ident.name) {
            crate::BareVariantLookup::Single(def_id) => HirExpressionKind::Path(def_id),
            // Ambiguous and absent fail identically: the bare name does not
            // resolve to one variant path, and neither case may silently pick.
            crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => {
                self.current_span = ident.span;
                self.error(radix_diagnostics::DiagnosticId::UndefinedName);
                HirExpressionKind::Error
            }
        }
    }

    /// Intern the names the typed-zero `crea` rewrite needs.
    ///
    /// Typecheck may rewrite a bare `vacua` literal or an inferred-constructor
    /// hole into the typed-zero `crea` call (`empty_dense`) and cannot intern
    /// there, so the names it needs are interned here, where the interner is
    /// writable.
    fn intern_typed_zero_crea_names(&mut self) {
        self.intrinsic_surface_symbol("crea");
        self.interner.intern("crea");
    }

    /// Single-segment variant policy: a resolver binding wins, then the
    /// per-union namespace resolves an unambiguous bare variant name. An
    /// ambiguous or unowned bare name yields nothing rather than a silent
    /// pick; the caller reports the miss.
    fn lookup_variant_bare_single(&self, name: radix_lexer::Symbol) -> Option<radix_hir::DefId> {
        self.resolver
            .lookup(name)
            .or_else(|| match self.resolver.lookup_variant_bare(name) {
                crate::BareVariantLookup::Single(def_id) => Some(def_id),
                crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => None,
            })
    }

    /// Lower a binary expression: both operands lower first, then the
    /// operator is chosen.
    ///
    /// Most operators map one-to-one onto `HirBinOp`. Two families do not:
    /// the containment comparisons lower to placeholder operators that
    /// typecheck retargets by right-operand type (see the arm below), and the
    /// infix extrema are sugar for the canonical method twins, lowered by
    /// `lower_extremum_method_call`.
    fn lower_binarius(&mut self, bin: &BinaryExpr) -> HirExpressionKind {
        if matches!(bin.op, radix_syntax::BinOp::Eq | radix_syntax::BinOp::NotEq)
            && let radix_syntax::ExprKind::Ident(lhs_ident) = &bin.lhs.kind
            && self.is_policy_param(lhs_ident.name)
            && let radix_syntax::ExprKind::Ident(rhs_ident) = &bin.rhs.kind
        {
            return HirExpressionKind::PolicyTest {
                param: lhs_ident.name,
                member: rhs_ident.name,
                negated: bin.op == radix_syntax::BinOp::NotEq,
                member_span: rhs_ident.span,
            };
        }

        let lhs = lower_expr(self, &bin.lhs);
        let rhs = lower_expr(self, &bin.rhs);

        let op = match bin.op {
            radix_syntax::BinOp::Add => HirBinOp::Add,
            radix_syntax::BinOp::Sub => HirBinOp::Sub,
            radix_syntax::BinOp::Mul => HirBinOp::Mul,
            radix_syntax::BinOp::Div => HirBinOp::Div,
            radix_syntax::BinOp::TrueDiv => HirBinOp::TrueDiv,
            radix_syntax::BinOp::Mod => HirBinOp::Mod,
            radix_syntax::BinOp::Dot => HirBinOp::Dot,
            radix_syntax::BinOp::Cross => HirBinOp::Cross,
            radix_syntax::BinOp::TensorProduct => HirBinOp::TensorProduct,
            radix_syntax::BinOp::Hadamard => HirBinOp::Hadamard,
            radix_syntax::BinOp::HadamardDiv => HirBinOp::HadamardDiv,
            radix_syntax::BinOp::Eq => HirBinOp::Eq,
            radix_syntax::BinOp::NotEq => HirBinOp::NotEq,
            radix_syntax::BinOp::ApproxEq => HirBinOp::ApproxEq,
            radix_syntax::BinOp::ApproxNotEq => HirBinOp::ApproxNotEq,
            radix_syntax::BinOp::FuzzyEq => HirBinOp::FuzzyEq,
            radix_syntax::BinOp::FuzzyNotEq => HirBinOp::FuzzyNotEq,
            radix_syntax::BinOp::StrictEq => HirBinOp::StrictEq,
            radix_syntax::BinOp::StrictNotEq => HirBinOp::StrictNotEq,
            radix_syntax::BinOp::Lt => HirBinOp::Lt,
            radix_syntax::BinOp::Gt => HirBinOp::Gt,
            radix_syntax::BinOp::LtEq => HirBinOp::LtEq,
            radix_syntax::BinOp::GtEq => HirBinOp::GtEq,
            radix_syntax::BinOp::And => HirBinOp::And,
            radix_syntax::BinOp::Or => HirBinOp::Or,
            radix_syntax::BinOp::Coalesce
            | radix_syntax::BinOp::CoalesceEach
            | radix_syntax::BinOp::CoalesceGlyph
            | radix_syntax::BinOp::CoalesceEachGlyph => HirBinOp::Coalesce,
            radix_syntax::BinOp::BitAnd => HirBinOp::BitAnd,
            radix_syntax::BinOp::BitOr => HirBinOp::BitOr,
            radix_syntax::BinOp::BitXor => HirBinOp::BitXor,
            radix_syntax::BinOp::Shl => HirBinOp::Shl,
            radix_syntax::BinOp::Shr => HirBinOp::Shr,
            radix_syntax::BinOp::Is => HirBinOp::Is,
            radix_syntax::BinOp::IsNot => HirBinOp::IsNot,
            // WHY: placeholders; the checker retargets `Between` / `NotBetween`
            // to the range forms by right-operand type.
            radix_syntax::BinOp::Member => HirBinOp::Between,
            radix_syntax::BinOp::NotMember => HirBinOp::NotBetween,
            // Preserve written operand order and negation for reverse membership.
            radix_syntax::BinOp::Contains => HirBinOp::Contains,
            radix_syntax::BinOp::NotContains => HirBinOp::NotContains,
            radix_syntax::BinOp::Maximum => {
                return self.lower_extremum_method_call("maximus", lhs, rhs);
            }
            radix_syntax::BinOp::Minimum => {
                return self.lower_extremum_method_call("minimus", lhs, rhs);
            }
            radix_syntax::BinOp::Subset => {
                return self.lower_inclusion_glyph("subset", lhs, rhs);
            }
            radix_syntax::BinOp::SubsetEq => {
                return self.lower_inclusion_glyph("subseteq", lhs, rhs);
            }
            radix_syntax::BinOp::Supset => {
                return self.lower_inclusion_glyph("supset", lhs, rhs);
            }
            radix_syntax::BinOp::SupsetEq => {
                return self.lower_inclusion_glyph("supseteq", lhs, rhs);
            }
            radix_syntax::BinOp::SquareBelow => {
                return self.lower_shaped_compare(
                    radix_types::shaped_compare::ShapedCompareOp::Below,
                    lhs,
                    rhs,
                );
            }
            radix_syntax::BinOp::SquareBelowEq => {
                return self.lower_shaped_compare(
                    radix_types::shaped_compare::ShapedCompareOp::BelowEq,
                    lhs,
                    rhs,
                );
            }
            radix_syntax::BinOp::SquareAbove => {
                return self.lower_shaped_compare(
                    radix_types::shaped_compare::ShapedCompareOp::Above,
                    lhs,
                    rhs,
                );
            }
            radix_syntax::BinOp::SquareAboveEq => {
                return self.lower_shaped_compare(
                    radix_types::shaped_compare::ShapedCompareOp::AboveEq,
                    lhs,
                    rhs,
                );
            }
        };

        HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs))
    }

    /// Lower a set-inclusion glyph (`⊂`, `⊆`, `⊃`, `⊇`) to a marker `MethodCall`
    /// carrying the canonical intrinsic (`__faber_glyph_inclusion:<canonical>`).
    ///
    /// Pre-interning the canonical symbol lets typecheck rewrite the marker
    /// directly to the canonical set intrinsic without mutating the interner.
    fn lower_inclusion_glyph(
        &mut self,
        canonical: &str,
        lhs: HirExpression,
        rhs: HirExpression,
    ) -> HirExpressionKind {
        self.interner.intern(canonical);
        self.intrinsic_surface_symbol(canonical);
        let marker = self
            .interner
            .intern(&format!("{INCLUSION_GLYPH_MARKER}{canonical}"));
        HirExpressionKind::MethodCall(
            Box::new(lhs),
            marker,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: rhs.span,
                expr: rhs,
            }],
            None,
        )
    }

    /// Infix extrema are syntax sugar for the canonical method twins. Keep
    /// the HIR shape identical to an explicit `.maximus(n)` / `.minimus(n)`
    /// call so the existing typecheck, registry lookup, and MIR lowering
    /// paths remain the sole semantic owners.
    fn lower_extremum_method_call(
        &mut self,
        canonical: &str,
        lhs: HirExpression,
        rhs: HirExpression,
    ) -> HirExpressionKind {
        let surface = self
            .locale_pack
            .map_or(canonical, |pack| pack.intrinsic_surface(canonical));
        let name = self.interner.intern(surface);
        HirExpressionKind::MethodCall(
            Box::new(lhs),
            name,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: rhs.span,
                expr: rhs,
            }],
            None,
        )
    }

    /// Lower a square lattice comparison glyph (`⊏`, `⊑`, `⊐`, `⊒`) directly
    /// into `HirExpressionKind::ShapedCompare`; typecheck fills the resolved
    /// family, element type, shape, and broadcast mode.
    fn lower_shaped_compare(
        &self,
        op: radix_types::shaped_compare::ShapedCompareOp,
        lhs: HirExpression,
        rhs: HirExpression,
    ) -> HirExpressionKind {
        HirExpressionKind::ShapedCompare(radix_types::shaped_compare::ShapedCompare {
            op,
            ty: radix_types::shaped_compare::ShapedCompareType {
                family: radix_types::shaped_compare::ShapedFamily::Tensor,
                element: radix_types::TypeId(0),
                shape: radix_types::IndexId(0),
            },
            operands: radix_types::shaped_compare::ShapedCompareOperands::Shapes {
                left: Box::new(lhs),
                right: Box::new(rhs),
            },
        })
    }

    /// Lower a unary expression.
    ///
    /// Negation, boolean not, and bitwise not map directly onto `HirUnOp`.
    /// The rounding delimiters and radical glyphs are sugar for canonical
    /// method twins and return early from those arms; each records the node
    /// id with the glyph-id anchors so Faber re-emission prints the authored
    /// glyph instead of the method call.
    fn lower_unarius(&mut self, unary: &UnaryExpr, id: HirId) -> HirExpressionKind {
        let operand = lower_expr(self, &unary.operand);

        let op = match unary.op {
            radix_syntax::UnOp::Neg => HirUnOp::Neg,
            radix_syntax::UnOp::Not => HirUnOp::Not,
            radix_syntax::UnOp::NotGlyph => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                HirUnOp::Not
            }
            radix_syntax::UnOp::BitNot => HirUnOp::BitNot,
            // The rounding delimiters are sugar for the canonical rounding
            // method twins (`floor`, `ceiling`, `round`). The private
            // marker name lets typecheck reject a tensor operand by name and
            // then rewrite to the active pack's intrinsic surface.
            // The node id is recorded with the glyph ids so Faber re-emission
            // prints the authored delimiters instead of the method twin.
            radix_syntax::UnOp::Floor => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_rounding_glyph("floor", operand);
            }
            radix_syntax::UnOp::Ceil => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_rounding_glyph("ceiling", operand);
            }
            radix_syntax::UnOp::Nearest => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_rounding_glyph("round", operand);
            }
            // The radical glyphs are sugar for the canonical method twins
            // (`sqrt`, `cbrt`); the ordinary intrinsic checker owns
            // legality, so an integer operand inherits the `.sqrt()` error.
            // The node id is recorded with the glyph ids so Faber re-emission
            // prints the authored glyph instead of the method twin.
            radix_syntax::UnOp::RadicalSqrt => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_radical_glyph("sqrt", operand);
            }
            // A prefix math word (`sin x`) is sugar for its method twin, like
            // the radicals: the intrinsic checker owns legality, and the id is
            // recorded so Faber re-emission prints the authored word.
            radix_syntax::UnOp::MathWord(canonical) => {
                if matches!(unary.operand.kind, ExprKind::Paren(_)) {
                    self.presentation
                        .exprs
                        .mark(id, radix_hir::HirExprMarkKind::ParenthesizedCall);
                }
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_radical_glyph(canonical, operand);
            }
            radix_syntax::UnOp::RadicalCbrt => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::Glyph);
                return self.lower_radical_glyph("cbrt", operand);
            }
            // `∜ x` is `√ √ x`: `.sqrt().sqrt()`. The outer id is recorded in
            // its own set: authored `∜ x` and authored `√ x.sqrt()` lower to
            // the same nested shape, and only the set distinguishes them.
            radix_syntax::UnOp::RadicalFourth => {
                self.presentation
                    .exprs
                    .mark(id, radix_hir::HirExprMarkKind::FourthRoot);
                let span = operand.span;
                let squared = HirExpression {
                    id: self.next_hir_id(),
                    kind: self.lower_radical_glyph("sqrt", operand),
                    ty: None,
                    span,
                };
                return self.lower_radical_glyph("sqrt", squared);
            }
        };

        HirExpressionKind::Unary(op, Box::new(operand))
    }

    /// Lower a rounding glyph to a marker `MethodCall` whose name carries the
    /// canonical twin (`__faber_glyph_round:<canonical>`); typecheck rewrites it.
    fn lower_rounding_glyph(
        &mut self,
        canonical: &str,
        operand: HirExpression,
    ) -> HirExpressionKind {
        // Intern the pack surface so typecheck's lookup finds it.
        self.intrinsic_surface_symbol(canonical);
        let marker = self
            .interner
            .intern(&format!("{ROUNDING_GLYPH_MARKER}{canonical}"));
        HirExpressionKind::MethodCall(Box::new(operand), marker, Vec::new(), Vec::new(), None)
    }

    /// Lower a radical glyph to its canonical method twin: `√ x` is `x.sqrt()`,
    /// `∛ x` is `x.cbrt()`, and `∜ x` is `x.sqrt().sqrt()`. The HIR shape is the
    /// authored method call, so typecheck and codegen stay the sole owners of
    /// legality (an integer operand is the `.sqrt()` error).
    fn lower_radical_glyph(
        &mut self,
        canonical: &str,
        operand: HirExpression,
    ) -> HirExpressionKind {
        let name = self.intrinsic_surface_symbol(canonical);
        HirExpressionKind::MethodCall(Box::new(operand), name, Vec::new(), Vec::new(), None)
    }

    /// Lower the ternary conditional to the same `Si` node an `si`
    /// statement lowers to, each arm wrapped as a one-expression block. The
    /// expression and statement forms therefore share one consumer in
    /// typecheck and the backends; the arm blocks carry no `cape` clause.
    fn lower_ternary(&mut self, ternary: &radix_syntax::TernaryExpr) -> HirExpressionKind {
        let cond = lower_expr(self, &ternary.cond);
        let then_expr = lower_expr(self, &ternary.then);
        let else_expr = lower_expr(self, &ternary.else_);
        HirExpressionKind::If {
            cond: Box::new(cond),
            then_block: self.block_from_expr(then_expr),
            then_catch: None,
            else_block: Some(self.block_from_expr(else_expr)),
        }
    }

    /// Reject explicit generic arguments on string/backtick template application.
    ///
    /// Returns `true` after recording `template_type_args`; the caller then
    /// returns `Error` without lowering actuals. An empty list returns `false`.
    fn reject_template_call_type_args(&mut self, type_args: &[TypeId]) -> bool {
        if type_args.is_empty() {
            return false;
        }
        self.error(radix_diagnostics::DiagnosticId::TemplateTypeArgs);
        true
    }

    /// Normalize call syntax while preserving the semantic call boundary.
    ///
    /// String literals in callee position are Faber template application, and
    /// member callees are kept as `MethodCall` so receiver typing can select the
    /// method later. Ordinary calls retain an explicit callee expression.
    ///
    /// `id` is the call expression's own `HirId`; a glyph transpose (`x ⊺`,
    /// parsed as a call of the private marker method) records it as the
    /// presentation anchor so Faber re-emission restores the glyph.
    fn lower_vocare(
        &mut self,
        call: &radix_syntax::CallExpr,
        id: radix_hir::HirId,
    ) -> HirExpressionKind {
        let callee_params = if call.type_args.is_empty() {
            None
        } else {
            self.resolve_call_generic_params(&call.callee)
        };
        let mut unmarked_index = 0usize;
        let marked_policy_count = call
            .type_args
            .iter()
            .filter(|arg| {
                matches!(
                    arg,
                    GenericArgExpr::Policy { .. } | GenericArgExpr::PolicyInfer { .. }
                )
            })
            .count();
        let type_args: Vec<TypeId> = call
            .type_args
            .iter()
            .map(|arg| {
                let lowered = lower_call_generic_arg(
                    self,
                    arg,
                    callee_params.as_deref(),
                    unmarked_index,
                    marked_policy_count,
                );
                if !matches!(
                    arg,
                    GenericArgExpr::Size(_)
                        | GenericArgExpr::Policy { .. }
                        | GenericArgExpr::PolicyInfer { .. }
                ) {
                    unmarked_index += 1;
                }
                lowered
            })
            .collect();
        match &call.callee.kind {
            ExprKind::Literal(Literal::String(template)) => {
                if self.reject_template_call_type_args(&type_args) {
                    return HirExpressionKind::Error;
                }
                match self.lower_template_application(*template, &call.args) {
                    Some((erased, args, authored)) => {
                        self.record_template_holes(id, authored);
                        HirExpressionKind::FormatCall(erased, args)
                    }
                    None => HirExpressionKind::Error,
                }
            }
            ExprKind::Literal(Literal::Template(template)) => {
                if self.reject_template_call_type_args(&type_args) {
                    return HirExpressionKind::Error;
                }
                match self.lower_template_application(*template, &call.args) {
                    Some((erased, args, authored)) => {
                        self.record_template_holes(id, authored);
                        self.lower_forma_capture(erased, args)
                    }
                    None => HirExpressionKind::Error,
                }
            }
            // `base!.method(args)` is a method call on the asserted payload:
            // the assertion becomes the receiver, so every later phase sees
            // the same `MethodCall` shape as a call on a plain binding.
            ExprKind::NonNull(radix_syntax::NonNullExpr {
                object,
                chain: radix_syntax::NonNullKind::Member(method),
            }) => {
                let base = lower_expr(self, object);
                let span = base.span;
                let recv = HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::NonNull(Box::new(base), HirNonNullKind::Value),
                    ty: None,
                    span,
                };
                let args = self.lower_call_args(&call.args);
                self.member_name_spans.insert(id, method.span);
                HirExpressionKind::MethodCall(Box::new(recv), method.name, type_args, args, None)
            }
            ExprKind::Member(member) if member.size_projection.is_some() => {
                let callee = lower_expr(self, &call.callee);
                HirExpressionKind::Call(
                    Box::new(callee),
                    type_args,
                    self.lower_call_args(&call.args),
                    None,
                )
            }
            ExprKind::Member(member) => {
                // Variant paths are calls, not methods on the union namespace.
                let mut path = vec![member.member.name];
                let mut root = &member.object;
                while let ExprKind::Member(part) = &root.kind {
                    path.push(part.member.name);
                    root = &part.object;
                }
                if let ExprKind::Ident(base) = &root.kind {
                    path.push(base.name);
                    path.reverse();
                    let local = if path.len() == 2 {
                        self.lookup_name(base.name).and_then(|parent| {
                            self.resolver.variant_child(parent, member.member.name)
                        })
                    } else {
                        None
                    };
                    let qualified =
                        if self.lookup_name(base.name) == self.resolver.lookup(base.name) {
                            match self.resolver.qualified_variant_path(&path) {
                                crate::QualifiedVariantPathLookup::Variant(def) => Some(def),
                                _ => None,
                            }
                        } else {
                            None
                        };
                    if let Some(def) = local.or(qualified) {
                        self.record_variant_path(def, &path);
                        let callee = HirExpression {
                            id: self.next_hir_id(),
                            kind: HirExpressionKind::Path(def),
                            ty: None,
                            span: member.member.span,
                        };
                        return HirExpressionKind::Call(
                            Box::new(callee),
                            type_args,
                            self.lower_call_args(&call.args),
                            None,
                        );
                    }
                }
                let member_span = member.member.span;
                let (recv, name) = self.flatten_dotted_method_callee(member);
                let name = self.canonicalize_namespace_member(&recv, name);
                let method_spelling = self.interner.resolve(name);
                if method_spelling == GLYPH_TRANSPOSE_MARKER
                    || method_spelling == GLYPH_IMAGINARY_MARKER
                {
                    self.presentation
                        .exprs
                        .mark(id, radix_hir::HirExprMarkKind::Glyph);
                }
                let args = self.lower_call_args(&call.args);
                if args.is_empty() {
                    // Relation `pairs()`/`paria()` returns `record<left, right>` pairs;
                    // pre-intern the synthesized field names so typecheck lookup finds them.
                    let surface = self.interner.resolve(name);
                    let pairs_surface = self
                        .locale_pack
                        .map_or("paria", |pack| pack.intrinsic_surface("paria"));
                    if surface == "paria" || surface == pairs_surface {
                        self.interner.intern("left");
                        self.interner.intern("right");
                    }
                    // Rounding methods are the glyph twins; typecheck rewrites a
                    // resolved float rounding method to the glyph marker, and destination-driven
                    // integer conversions carry a `via` hint, so pre-intern both.
                    for canonical in ROUNDING_METHOD_CANONICALS {
                        self.interner
                            .intern(&format!("{ROUNDING_GLYPH_MARKER}{canonical}"));
                    }
                    for hint in ["floor", "ceil", "half_even", "trunc"] {
                        self.interner.intern(hint);
                    }
                }
                self.member_name_spans.insert(id, member_span);
                HirExpressionKind::MethodCall(Box::new(recv), name, type_args, args, None)
            }
            _ => {
                let callee = lower_expr(self, &call.callee);
                let args = self.lower_call_args(&call.args);
                HirExpressionKind::Call(Box::new(callee), type_args, args, None)
            }
        }
    }

    /// Lower a type-expression constructor for a tensor, vector, or matrix.
    ///
    /// The authored claimed type is recorded at `owner`'s `TypedZero` site.
    /// Vectors and matrices become literal zero arrays ascribed to that type;
    /// tensors become a `crea` method call on a `Vacua` receiver pre-typed with
    /// the claimed tensor type, passing a fill value and extent array. This
    /// distinction reuses existing aggregate and method-checking paths rather
    /// than requiring a separate HIR constructor variant. Other syntax kinds
    /// report `constructor_requires_extent_type` and return `Error`.
    fn lower_construct(
        &mut self,
        ty: &radix_syntax::TypeExpr,
        owner: HirId,
        span: radix_lexer::Span,
    ) -> HirExpressionKind {
        let claimed = self.lower_authored_type(
            radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Hir(owner),
                slot: radix_hir::HirTypeSlot::TypedZero,
            },
            ty,
            false,
            false,
        );
        if matches!(
            self.types.get(self.types.peel_access_marker(claimed).1),
            crate::Type::Heap { .. }
        ) {
            return HirExpressionKind::Ascribe {
                source: Box::new(HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Empty,
                    ty: None,
                    span,
                }),
                target: claimed,
                entries: None,
            };
        }
        match &ty.kind {
            radix_syntax::TypeExprKind::Tensor(..)
            | radix_syntax::TypeExprKind::Vector(..)
            | radix_syntax::TypeExprKind::Matrix(..) => self.construct_zero(ty, claimed, span).kind,
            _ => {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ConstructorRequiresExtentType,
                    Vec::new(),
                    span,
                );
                HirExpressionKind::Error
            }
        }
    }

    /// Build the zero-value expression selected jointly by syntax and `claimed`.
    ///
    /// `claimed` must belong to this lowerer's type table. Matching register
    /// syntax materializes arrays; matching tensor syntax recursively builds
    /// its element fill and lowers extents as values. All other pairings fall
    /// back to a scalar literal, so this helper is not type validation.
    ///
    /// Array materialization clones the zero expression (and matrix row
    /// contents) with their existing HIR IDs, without allocating fresh IDs for
    /// cloned children. Nonliteral register extents diagnose and recover as
    /// zero lanes; a matrix shape other than a two-element tuple also uses
    /// zero rows and columns, without a diagnostic in this helper.
    fn construct_zero(
        &mut self,
        ty: &radix_syntax::TypeExpr,
        claimed: radix_types::TypeId,
        span: radix_lexer::Span,
    ) -> HirExpression {
        let hir = |this: &mut Self, kind| HirExpression {
            id: this.next_hir_id(),
            kind,
            ty: None,
            span,
        };
        match (&ty.kind, self.types.get(claimed).clone()) {
            (radix_syntax::TypeExprKind::Vector(_, width), crate::Type::Vector(element, _)) => {
                // The short sugar `vf32[4]` parses its width as a one-element
                // bracket shape; the long form `vector<f32, size 4>` as the bare
                // literal. Both spell the same width.
                let width = match width {
                    radix_syntax::ShapeExpr::Tuple(dims) if dims.len() == 1 => &dims[0],
                    other => other,
                };
                let lanes = self.construct_literal_extent(width, span);
                let zero = self.construct_scalar_zero(element, span);
                let array = HirExpressionKind::Array(
                    (0..lanes)
                        .map(|_| HirArrayElement::Expr(zero.clone()))
                        .collect(),
                );
                let source = hir(self, array);
                hir(
                    self,
                    HirExpressionKind::Ascribe {
                        source: Box::new(source),
                        target: claimed,
                        entries: None,
                    },
                )
            }
            (radix_syntax::TypeExprKind::Matrix(_, shape), crate::Type::Matrix(element, _)) => {
                let (rows, cols) = match shape {
                    radix_syntax::ShapeExpr::Tuple(dims) if dims.len() == 2 => (
                        self.construct_literal_extent(&dims[0], span),
                        self.construct_literal_extent(&dims[1], span),
                    ),
                    _ => (0, 0),
                };
                let zero = self.construct_scalar_zero(element, span);
                let row = HirExpressionKind::Array(
                    (0..cols)
                        .map(|_| HirArrayElement::Expr(zero.clone()))
                        .collect(),
                );
                let mut row_exprs = Vec::new();
                for _ in 0..rows {
                    row_exprs.push(HirArrayElement::Expr(hir(self, row.clone())));
                }
                let source = hir(self, HirExpressionKind::Array(row_exprs));
                hir(
                    self,
                    HirExpressionKind::Ascribe {
                        source: Box::new(source),
                        target: claimed,
                        entries: None,
                    },
                )
            }
            (
                radix_syntax::TypeExprKind::Tensor(element_ty, figura),
                crate::Type::Tensor(element, _),
            ) => {
                let fill = self.construct_zero(element_ty, element, span);
                let dims: &[radix_syntax::ShapeExpr] = match figura {
                    radix_syntax::ShapeExpr::Tuple(dims) => dims,
                    single => std::slice::from_ref(single),
                };
                let extents = dims
                    .iter()
                    .map(|dim| self.construct_extent_expr(dim, span))
                    .collect::<Vec<_>>();
                let extents_array = hir(
                    self,
                    HirExpressionKind::Array(
                        extents.into_iter().map(HirArrayElement::Expr).collect(),
                    ),
                );
                let receiver = HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Empty,
                    ty: Some(claimed),
                    span,
                };
                let kind = HirExpressionKind::MethodCall(
                    Box::new(receiver),
                    self.intrinsic_surface_symbol("crea"),
                    Vec::new(),
                    vec![
                        HirCallArg {
                            name: None,
                            spread: false,
                            marker: None,
                            expr: fill,
                            span,
                        },
                        HirCallArg {
                            name: None,
                            spread: false,
                            marker: None,
                            expr: extents_array,
                            span,
                        },
                    ],
                    None,
                );
                hir(self, kind)
            }
            _ => self.construct_scalar_zero(claimed, span),
        }
    }

    /// The scalar zero of an element type, chosen lexically from the claimed
    /// element: `0.0` for a tensor-float element, the integer `0` for
    /// everything else. The choice happens before typecheck runs, which is
    /// why the claimed type — not the checker — decides.
    fn construct_scalar_zero(
        &mut self,
        element: radix_types::TypeId,
        span: radix_lexer::Span,
    ) -> HirExpression {
        let kind = if radix_types::numeric_width::is_tensor_float_element(self.types, element) {
            HirExpressionKind::Literal(HirLiteral::Float(0.0))
        } else {
            HirExpressionKind::Literal(HirLiteral::Int(0))
        };
        HirExpression {
            id: self.next_hir_id(),
            kind,
            ty: None,
            span,
        }
    }

    /// Read the literal extent needed to materialize a register's zero array.
    ///
    /// Accepts a literal directly or through a literal/parenthesized `size`
    /// lift. Other forms diagnose and return zero, which is indistinguishable
    /// from a valid zero extent without consulting diagnostics. Literal `u64`
    /// values must fit the host `usize` range; failure diagnoses and returns zero.
    fn construct_literal_extent(
        &mut self,
        dim: &radix_syntax::ShapeExpr,
        span: radix_lexer::Span,
    ) -> usize {
        match dim {
            radix_syntax::ShapeExpr::Literal(value) => usize::try_from(*value)
                .unwrap_or_else(|_| self.construct_literal_extent_refusal(span)),
            radix_syntax::ShapeExpr::Lift(extent) => match &**extent {
                radix_syntax::LiftExtent::Literal(value) => usize::try_from(*value)
                    .unwrap_or_else(|_| self.construct_literal_extent_refusal(span)),
                radix_syntax::LiftExtent::Paren(term) => self.construct_literal_extent(term, span),
                _ => self.construct_literal_extent_refusal(span),
            },
            _ => self.construct_literal_extent_refusal(span),
        }
    }

    /// Report a register extent that is not a literal and return zero lanes.
    /// The zero value of a register is materialised as a literal array, so
    /// without a known lane count there is nothing to build; the diagnostic
    /// carries the reason and the zero keeps lowering total.
    fn construct_literal_extent_refusal(&mut self, span: radix_lexer::Span) -> usize {
        self.error_with_args_at(
            radix_diagnostics::DiagnosticId::ConstructorRegisterExtentRequiresLiteral,
            Vec::new(),
            span,
        );
        0
    }

    /// One constructor extent term as a value expression. Extents admit
    /// literals, size names, and spelled size lifts; a `_` hole belongs in
    /// the annotation, and affine extent terms are a named residual.
    fn construct_extent_expr(
        &mut self,
        dim: &radix_syntax::ShapeExpr,
        span: radix_lexer::Span,
    ) -> HirExpression {
        let kind = match dim {
            radix_syntax::ShapeExpr::Literal(value) => {
                HirExpressionKind::Literal(HirLiteral::Int(*value))
            }
            radix_syntax::ShapeExpr::Var(ident) => self.lower_nomen(ident),
            radix_syntax::ShapeExpr::Lift(extent) => match &**extent {
                radix_syntax::LiftExtent::Literal(value) => {
                    HirExpressionKind::Literal(HirLiteral::Int(*value))
                }
                radix_syntax::LiftExtent::Name(ident) => self.lower_nomen(ident),
                radix_syntax::LiftExtent::Negative { value, .. } => {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::LowerSizeLiftNegative,
                        vec![DiagnosticArg::new("value", format!("-{value}"))],
                        span,
                    );
                    HirExpressionKind::Error
                }
                radix_syntax::LiftExtent::Paren(term) => {
                    return self.construct_extent_expr(term, span);
                }
                radix_syntax::LiftExtent::Infer
                | radix_syntax::LiftExtent::Shape(_)
                | radix_syntax::LiftExtent::Proj { .. } => {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::ConstructorAffineExtentUnsupported,
                        Vec::new(),
                        span,
                    );
                    HirExpressionKind::Error
                }
            },
            radix_syntax::ShapeExpr::Infer => {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ConstructorExtentRequiresTerm,
                    Vec::new(),
                    span,
                );
                HirExpressionKind::Error
            }
            radix_syntax::ShapeExpr::Proj { .. }
            | radix_syntax::ShapeExpr::Add(_, _)
            | radix_syntax::ShapeExpr::Subtract(_, _)
            | radix_syntax::ShapeExpr::AddExpr(_, _)
            | radix_syntax::ShapeExpr::SubtractExpr(_, _)
            | radix_syntax::ShapeExpr::Divide(_, _)
            | radix_syntax::ShapeExpr::Tuple(_)
            | radix_syntax::ShapeExpr::Range(_) => {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ConstructorAffineExtentUnsupported,
                    Vec::new(),
                    span,
                );
                HirExpressionKind::Error
            }
        };
        HirExpression {
            id: self.next_hir_id(),
            kind,
            ty: None,
            span,
        }
    }

    /// Lower the actual arguments of an ordinary (non-template) call.
    ///
    /// Labels are legal only on template application, so a labeled actual
    /// anywhere else is a diagnostic; the argument still lowers and travels
    /// unlabeled, so the rest of the call site stays checkable. Spread,
    /// axis, and access-marker spellings map one-to-one onto the HIR
    /// argument flags.
    fn lower_call_args(&mut self, args: &[radix_syntax::Argument]) -> Vec<HirCallArg> {
        args.iter()
            .map(|arg| {
                if let Some(label) = arg.label {
                    let name = self.interner.resolve(label).to_owned();
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::SemanticLabeledActualNotTemplateCall,
                        vec![DiagnosticArg::new("label", name)],
                        arg.span,
                    );
                }
                HirCallArg {
                    name: None,
                    spread: arg.is_spread,
                    marker: if arg.axis {
                        Some(radix_hir::HirArgMarker::Axis)
                    } else {
                        arg.marker.map(|mode| match mode {
                            radix_syntax::TypeMode::Ref => radix_hir::HirArgMarker::Ref,
                            radix_syntax::TypeMode::Mut => radix_hir::HirArgMarker::Mut,
                            radix_syntax::TypeMode::Own => radix_hir::HirArgMarker::Own,
                            radix_syntax::TypeMode::Copy => radix_hir::HirArgMarker::Copy,
                        })
                    },
                    expr: lower_expr(self, &arg.value),
                    span: arg.span,
                }
            })
            .collect()
    }

    /// Erase named holes and check labeled actuals at a template-call site.
    ///
    /// Returns erased template text, positional HIR actuals, and an optional
    /// authored-form witness. Symbols use this lowerer's interner; `None` for
    /// the witness means no text change needs preserving. All actuals lower in
    /// source order before validation, even if the application is rejected.
    /// Successful labeled actuals are then placed in template-slot order.
    /// Bare literals do not use this application-only rewrite.
    ///
    /// Mixed labeled/unlabeled actuals, unknown or unfilled labels, gaps in
    /// addressed positions, and arity mismatches diagnose and return `None`.
    /// Mixing plain and numbered holes only warns. The final reorder can also
    /// return `None` without a diagnostic for an unfilled positional slot in an
    /// AST that violates the parser's argument-label invariants.
    fn lower_template_application(
        &mut self,
        template: radix_lexer::Symbol,
        args: &[radix_syntax::Argument],
    ) -> Option<(radix_lexer::Symbol, Vec<HirExpression>, TemplateAuthored)> {
        let call_span = self.current_span;
        let text = self.interner.resolve(template).to_owned();
        let analysis = analyze_template(&text);
        let lowered: Vec<(Option<radix_lexer::Symbol>, HirExpression)> = args
            .iter()
            .map(|arg| (arg.label, lower_expr(self, &arg.value)))
            .collect();

        if let Some(reads) = analysis.plain_numbered_mix() {
            self.push_error(
                radix_diagnostics::DiagnosticId::MixedPlainNumberedTemplateHoles,
                SemanticErrorKind::Warning(WarningKind::MixedTemplateHoles),
                vec![DiagnosticArg::new("reads", reads)],
                call_span,
            );
        }

        let mut ok = true;
        let has_labeled = lowered.iter().any(|(label, _)| label.is_some());
        let has_unlabeled = lowered.iter().any(|(label, _)| label.is_none());
        if has_labeled && has_unlabeled {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::MixedTemplateActualsUnsupported,
                Vec::new(),
                call_span,
            );
            ok = false;
        }

        if has_labeled && !has_unlabeled {
            let labeled_actual_names: Vec<String> = lowered
                .iter()
                .filter_map(|(label, _)| {
                    label.map(|symbol| self.interner.resolve(symbol).to_owned())
                })
                .collect();
            let filled_labels: FxHashSet<&str> =
                labeled_actual_names.iter().map(String::as_str).collect();
            for name in &labeled_actual_names {
                if analysis.label_position(name).is_none() {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::UnknownTemplateHoleLabel,
                        vec![DiagnosticArg::new("label", name.clone())],
                        call_span,
                    );
                    ok = false;
                }
            }
            for name in analysis.label_positions.keys() {
                let filled = filled_labels.contains(name.as_str());
                if !filled {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::UnfillableTemplateHole,
                        vec![DiagnosticArg::new("label", name.clone())],
                        call_span,
                    );
                    ok = false;
                }
            }
        }

        if !self.check_template_arity(&analysis, &text, lowered.len(), call_span) {
            ok = false;
        }

        if !ok {
            return None;
        }

        // Template text is a string payload: keep source bytes (no NFKC).
        let erased = self.interner.intern_raw(&analysis.erased);
        // Authored form for re-emission: only a template with named holes
        // differs from its erased text, and labeled actuals are listed in
        // authored order with the positional slot each one fills.
        let labeled_actuals: Vec<(radix_lexer::Symbol, u32)> = lowered
            .iter()
            .filter_map(|(label, _)| {
                let label = (*label)?;
                let position = analysis.label_position(self.interner.resolve(label))?;
                Some((label, u32::try_from(position).ok()?))
            })
            .collect();
        let authored = (analysis.erased != text).then_some((template, labeled_actuals));
        let positional = if has_labeled {
            self.reorder_labeled_actuals(&analysis, lowered)?
        } else {
            lowered.into_iter().map(|(_, expr)| expr).collect()
        };
        Some((erased, positional, authored))
    }

    fn check_template_arity(
        &mut self,
        analysis: &TemplateHoleAnalysis,
        text: &str,
        actual: usize,
        call_span: radix_lexer::Span,
    ) -> bool {
        // A numbered hole `§N` addresses argument N, so repeated numbers share
        // one value. The template needs `max + 1` actuals, each position must be
        // read, and a supplied value must not go unread. A gap in the numbering
        // is not an arity defect, even when the argument count happens to
        // match: name the first unread position instead of the count.
        let (required_slots, distinct_slots) = analysis.value_slots();
        if distinct_slots < required_slots
            && let Some(index) = analysis.first_unread_slot()
        {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::TemplateHoleIndexGap,
                vec![
                    DiagnosticArg::new("index", index.to_string()),
                    DiagnosticArg::new("actual", actual.to_string()),
                ],
                call_span,
            );
            return false;
        } else if actual != required_slots
            && !(has_overflowing_template_index(text) && actual > required_slots)
        {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::TemplateApplicationArityMismatch,
                vec![
                    DiagnosticArg::new("actual", actual.to_string()),
                    DiagnosticArg::new("expected", required_slots.to_string()),
                ],
                call_span,
            );
            return false;
        }

        true
    }

    /// Record the authored template text and actual labels of the application
    /// `id` when its holes were named, so Faber re-emission restores them.
    fn record_template_holes(&mut self, id: radix_hir::HirId, authored: TemplateAuthored) {
        if let Some((template, labeled_actuals)) = authored {
            self.presentation
                .exprs
                .push_template_holes(radix_hir::HirTemplateHoles {
                    expr: id,
                    template,
                    labeled_actuals,
                });
        }
    }

    /// Place labeled actuals into the positional vector the backends consume.
    ///
    /// `analysis` must come from `analyze_template` for this application's text,
    /// so its label positions fit the slot vector derived from its holes.
    /// The parser rejects duplicate actual labels, and the caller checks arity,
    /// label coverage, and mixing with positional actuals before entering here.
    /// An unlabeled actual, unknown label, or unfilled slot returns `None`
    /// without a diagnostic. If given duplicate actual labels, this helper
    /// overwrites the earlier slot rather than rechecking uniqueness.
    /// `Some(Vec::new())` is valid for no slots and no actuals.
    fn reorder_labeled_actuals(
        &self,
        analysis: &TemplateHoleAnalysis,
        lowered: Vec<(Option<radix_lexer::Symbol>, HirExpression)>,
    ) -> Option<Vec<HirExpression>> {
        let slot_count = analysis
            .holes
            .iter()
            .map(|hole| hole.position)
            .max()
            .map_or(0, |position| position.saturating_add(1));
        let mut slots: Vec<Option<HirExpression>> = (0..slot_count).map(|_| None).collect();
        for (label, expr) in lowered {
            let name = self.interner.resolve(label?);
            let position = analysis.label_position(name)?;
            slots[position] = Some(expr);
        }
        slots.into_iter().collect()
    }

    /// Collapse namespace calls like `faber.json.solve(args)` into receiver
    /// `faber` and method name `json.solve`.
    ///
    /// WHY: module/kernel re-export calls use dotted method symbols, while
    /// value receiver chains such as `item.values.longitudo()` must preserve
    /// the immediate method boundary so typecheck/codegen see `item.values` as
    /// the receiver.
    fn flatten_dotted_method_callee(
        &mut self,
        member: &radix_syntax::MemberExpr,
    ) -> (radix_hir::HirExpression, radix_lexer::Symbol) {
        if self.dotted_call_root_is_value(&member.object) {
            return (lower_expr(self, &member.object), member.member.name);
        }
        let mut segment_names = vec![member.member.name];
        let mut object = &member.object;
        while let radix_syntax::ExprKind::Member(inner) = &object.kind {
            segment_names.insert(0, inner.member.name);
            object = &inner.object;
        }
        if let radix_syntax::ExprKind::Ident(base) = &object.kind
            && let Some(module) = segment_names.first().copied()
        {
            if let Some(def_id) = self.kernel_glob_imports.get(&(base.name, module)).copied() {
                if segment_names.len() == 1 {
                    self.error(radix_diagnostics::DiagnosticId::KernelGlobCallShape);
                }
                let recv = radix_hir::HirExpression {
                    id: self.next_hir_id(),
                    kind: radix_hir::HirExpressionKind::Path(def_id),
                    ty: None,
                    span: object.span,
                };
                let combined = segment_names
                    .iter()
                    .skip(1)
                    .map(|sym| self.interner.resolve(*sym))
                    .collect::<Vec<_>>()
                    .join(".");
                let name = self.interner.intern(&combined);
                return (recv, name);
            }
            if self.kernel_glob_aliases.contains(&base.name) {
                let module_name = self.interner.resolve(module);
                self.error_with_args(
                    radix_diagnostics::DiagnosticId::SemanticKernelUnknownModule008,
                    vec![radix_diagnostics::DiagnosticArg::new("module", module_name)],
                );
            } else if segment_names.len() > 1
                && self
                    .resolver
                    .namespace_exports_member_canonical(base.name, module)
            {
                return (lower_expr(self, &member.object), member.member.name);
            }
        }
        let recv = lower_expr(self, object);
        let combined = segment_names
            .iter()
            .map(|sym| self.interner.resolve(*sym))
            .collect::<Vec<_>>()
            .join(".");
        let name = self.interner.intern(&combined);
        (recv, name)
    }

    /// Whether the root of a dotted call chain names a value rather than a
    /// module. A module-rooted chain keeps its dots in the method name
    /// (`faber.json.solve`); a value-rooted chain must not, because
    /// `item.values.longitudo()` needs `item.values` as the receiver. A
    /// non-identifier root is a value by default, and an identifier that
    /// resolves to nothing counts as a module so the chain can still flatten
    /// as a (missing) module path and fail with the module-shaped diagnostic.
    fn dotted_call_root_is_value(&self, expr: &radix_syntax::Expr) -> bool {
        let mut object = expr;
        while let radix_syntax::ExprKind::Member(inner) = &object.kind {
            object = &inner.object;
        }
        let radix_syntax::ExprKind::Ident(base) = &object.kind else {
            return true;
        };
        let Some(def_id) = self.lookup_name(base.name) else {
            return false;
        };
        !matches!(
            self.resolver.get_symbol(def_id).map(|symbol| symbol.kind),
            Some(crate::SymbolKind::Module)
        )
    }

    /// Lower member access, including the enum-variant shorthand.
    ///
    /// If the left side is a known enum and the member names a known variant,
    /// this is a path to the variant constructor rather than a field access.
    /// Receiver-field legality remains a typecheck concern for every other
    /// member expression. `id` is the member expression's own `HirId`, which a
    /// by-label tuple read records as its presentation anchor.
    fn lower_membrum(
        &mut self,
        member: &radix_syntax::MemberExpr,
        id: radix_hir::HirId,
    ) -> HirExpressionKind {
        // WHY: postfix member chains are parsed iteratively and may be much
        // deeper than the native stack can safely lower recursively. Flatten
        // only this left spine, then rebuild HIR from the base outward.
        let mut chain = Vec::new();
        let mut cursor = member;
        loop {
            chain.push(cursor);
            let radix_syntax::ExprKind::Member(previous) = &cursor.object.kind else {
                break;
            };
            cursor = previous;
        }
        let mut object = if let radix_syntax::ExprKind::Ident(base) = &cursor.object.kind {
            let local = self
                .local_scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(&base.name).copied());
            let param = self.lexical_type_param(base.name).and_then(|(def, kind)| {
                (kind == radix_syntax::GenericParamKind::Type).then_some(def)
            });
            let marker = if local.is_none()
                && param.is_none()
                && self.resolver.lookup(base.name).is_none()
            {
                radix_types::NumericWidth::constant_marker(self.interner.resolve(base.name)).map(
                    |width| {
                        let def = self.resolver.fresh_builtin_def_id();
                        self.resolver.record_width_marker(def, width);
                        def
                    },
                )
            } else {
                None
            };
            if let Some(def) = param.filter(|_| local.is_none()).or(marker) {
                radix_hir::HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Path(def),
                    ty: None,
                    span: cursor.object.span,
                }
            } else {
                lower_expr(self, &cursor.object)
            }
        } else {
            lower_expr(self, &cursor.object)
        };
        for (index, item) in chain.iter().rev().enumerate() {
            let item_id = if index + 1 == chain.len() {
                id
            } else {
                self.next_hir_id()
            };
            let span = object.span.merge(item.member.span);
            let kind = self.lower_member_from_object(item, item_id, object);
            object = radix_hir::HirExpression {
                id: item_id,
                kind,
                ty: None,
                span,
            };
        }
        object.kind
    }

    /// Lower one member access whose object is already lowered, applying the
    /// special path shapes before the ordinary field read: the same-module
    /// enum-variant shorthand (`Color.rubrum`), the imported namespace
    /// variant value (`module.Type.VARIANT`), and the imported genus static
    /// (`module.Tab.Z`). Everything else becomes a `Field` node whose
    /// legality — does this type have that field, is it reachable from here —
    /// is typecheck's to decide.
    fn lower_member_from_object(
        &mut self,
        member: &radix_syntax::MemberExpr,
        id: radix_hir::HirId,
        object: radix_hir::HirExpression,
    ) -> HirExpressionKind {
        if let radix_syntax::ExprKind::Ident(base) = &member.object.kind
            && let Some(base_def) = self.lookup_name(base.name)
            && let Some(base_symbol) = self.resolver.get_symbol(base_def)
            && base_symbol.kind == crate::SymbolKind::Enum
        {
            if let Some(variant_def) = self.resolver.variant_child(base_def, member.member.name) {
                self.record_variant_path(variant_def, &[base.name, member.member.name]);
                return HirExpressionKind::Path(variant_def);
            }
            self.error(radix_diagnostics::DiagnosticId::LowerUnknownVariant);
            return HirExpressionKind::Error;
        }
        // Imported namespace variant values (`module.Type.VARIANT`):
        // the object is a two-segment path whose penultimate segment names a
        // type export of the module. When the terminal segment is one of that
        // type's variants, lower the whole path to the variant definition —
        // mirroring the same-module enum shorthand above and the qualified
        // `finge`/pattern-path resolution. The intermediate `module.Type` has
        // no expression role of its own; only the full variant path is a
        // first-class value reference.
        if let radix_syntax::ExprKind::Member(obj) = &member.object.kind
            && let radix_syntax::ExprKind::Ident(base) = &obj.object.kind
            && let Some(base_def) = self.lookup_name(base.name)
            && let Some(base_symbol) = self.resolver.get_symbol(base_def)
            && base_symbol.kind == crate::SymbolKind::Module
        {
            if let Some((variant_def, _)) = self.resolver.namespace_file_type_variant(
                base.name,
                obj.member.name,
                member.member.name,
            ) {
                self.record_variant_path(
                    variant_def,
                    &[base.name, obj.member.name, member.member.name],
                );
                return HirExpressionKind::Path(variant_def);
            }
            // The penultimate segment names a type export. A
            // member of a variant-bearing (enum/union) export
            // that is not one of its declared variants is a
            // genuine miss — fail closed like the same-module
            // enum shorthand. Struct exports keep the
            // field-access path.
            if let Some(type_def) = self
                .resolver
                .namespace_file_type_def(base.name, obj.member.name)
                && self.resolver.imported_nominal_has_variants(type_def)
            {
                self.error(radix_diagnostics::DiagnosticId::LowerUnknownVariant);
                return HirExpressionKind::Error;
            }
        }

        // `module.Tab.Z` where `Tab` is an imported genus: the object `module.Tab`
        // has no expression role of its own, so the read lowers against the
        // imported genus's definition exactly like the same-module `Tab.Z`;
        // typecheck decides from the field's modifier whether `Z` is static.
        if let radix_syntax::ExprKind::Member(obj) = &member.object.kind
            && let radix_syntax::ExprKind::Ident(base) = &obj.object.kind
            && let Some(base_def) = self.lookup_name(base.name)
            && self
                .resolver
                .get_symbol(base_def)
                .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Module)
            && let Some(type_def) = self
                .resolver
                .namespace_file_struct_def(base.name, obj.member.name)
        {
            let object = radix_hir::HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Path(type_def),
                ty: None,
                span: member.object.span,
            };
            return HirExpressionKind::Field(Box::new(object), member.member.name);
        }

        // Re-exported constants have a dotted key in the root namespace's
        // interface. Do not flatten value-rooted field accesses.
        let mut root = &object;
        let mut segments = vec![member.member.name];
        while let HirExpressionKind::Field(base, name) = &root.kind {
            segments.push(*name);
            root = base;
        }
        if segments.len() > 1
            && let HirExpressionKind::Path(def) = root.kind
            && let Some(namespace) = self.resolver.get_symbol(def)
            && namespace.kind == crate::SymbolKind::Module
        {
            let dotted = segments
                .iter()
                .rev()
                .map(|name| self.interner.resolve(*name))
                .collect::<Vec<_>>()
                .join(".");
            let key = self.interner.intern(&dotted);
            if self
                .resolver
                .namespace_member_rejection_issue(namespace.name, key)
                .is_none()
                && self
                    .resolver
                    .namespace_file_const(namespace.name, key)
                    .is_some()
            {
                let key = self
                    .resolver
                    .imported_export_canonical_name(namespace.name, key);
                return HirExpressionKind::Field(Box::new(root.clone()), key);
            }
        }

        let field = self.canonicalize_namespace_member(&object, member.member.name);
        if let Some(kind) = self.lower_tuple_label_member(&object, field, member.member.span, id) {
            return kind;
        }

        self.member_name_spans.insert(id, member.member.span);
        HirExpressionKind::Field(Box::new(object), field)
    }

    /// Rewrite `p.gx` on a labeled `iuncta` binding to a constant-index read.
    ///
    /// `None` means the object is not a path or has no tuple-label metadata,
    /// so ordinary field lowering should continue. `Some(Error)` means tuple
    /// labels exist but this label is absent: `unknown_tuple_element_label`
    /// has been recorded at `member_span`. A known label produces `Some(Index)`.
    ///
    /// The label is erased from semantic HIR, so it is recorded against `id`,
    /// the rewritten node's presentation anchor, for re-emission as `.gx`.
    fn lower_tuple_label_member(
        &mut self,
        object: &radix_hir::HirExpression,
        label: radix_lexer::Symbol,
        member_span: radix_lexer::Span,
        id: radix_hir::HirId,
    ) -> Option<HirExpressionKind> {
        let radix_hir::HirExpressionKind::Path(def_id) = &object.kind else {
            return None;
        };
        let pos = {
            let labels = self.resolver.tuple_element_labels(*def_id)?;
            crate::tuple_labels::position_of(labels, label)
        };
        if let Some(pos) = pos {
            let index = radix_hir::HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Literal(HirLiteral::Int(pos as u64)),
                ty: None,
                span: member_span,
            };
            self.presentation
                .exprs
                .push_tuple_label(radix_hir::HirTupleLabelAccess { expr_id: id, label });
            return Some(HirExpressionKind::Index(
                Box::new(object.clone()),
                Box::new(index),
            ));
        }
        self.current_span = member_span;
        self.error(radix_diagnostics::DiagnosticId::SemanticUnknownTupleElementLabel008);
        Some(HirExpressionKind::Error)
    }

    /// HIR stores canonical library export names. Locale surfaces exist only
    /// at the source boundary.
    fn canonicalize_namespace_member(
        &self,
        recv: &radix_hir::HirExpression,
        name: radix_lexer::Symbol,
    ) -> radix_lexer::Symbol {
        let radix_hir::HirExpressionKind::Path(def_id) = &recv.kind else {
            return name;
        };
        let Some(symbol) = self.resolver.get_symbol(*def_id) else {
            return name;
        };
        if symbol.kind != crate::SymbolKind::Module {
            return name;
        }
        self.resolver
            .imported_export_canonical_name(symbol.name, name)
    }

    /// Lower `object ?.member`, `?.[index]`, or `?(args)`. The chain step is
    /// carried, not proven: whether the object type is nullable, and what the
    /// step means on it, are typecheck facts. Only one step travels per node
    /// because the parser nests chains rather than flattening them.
    fn lower_optional_chain(
        &mut self,
        expr: &radix_syntax::OptionalChainExpr,
    ) -> HirExpressionKind {
        let object = lower_expr(self, &expr.object);
        let chain = match &expr.chain {
            radix_syntax::OptionalChainKind::Member(member) => {
                HirOptionalChainKind::Member(member.name)
            }
            radix_syntax::OptionalChainKind::Index(index) => {
                HirOptionalChainKind::Index(Box::new(lower_expr(self, index)))
            }
            radix_syntax::OptionalChainKind::Call(args) => {
                HirOptionalChainKind::Call(self.lower_call_args(args))
            }
        };
        HirExpressionKind::OptionalChain(Box::new(object), chain)
    }

    /// Lower the non-null assertion `object!` together with its one
    /// continuation step (member, index, or call). Like the optional chain,
    /// the assertion is represented, not checked: nullability is proven in
    /// typecheck, and a failed assertion is a runtime trap the backends own.
    fn lower_non_null(&mut self, expr: &radix_syntax::NonNullExpr) -> HirExpressionKind {
        let object = lower_expr(self, &expr.object);
        let chain = match &expr.chain {
            radix_syntax::NonNullKind::Member(member) => HirNonNullKind::Member(member.name),
            radix_syntax::NonNullKind::Index(index) => {
                HirNonNullKind::Index(Box::new(lower_expr(self, index)))
            }
            radix_syntax::NonNullKind::Call(args) => {
                HirNonNullKind::Call(self.lower_call_args(args))
            }
        };
        HirExpressionKind::NonNull(Box::new(object), chain)
    }

    /// Lower `object[index]` to an `Index` node with an ordinary expression
    /// as the index. Whether the index selects one element or a slice is a
    /// typecheck decision on the index's type, not a syntactic one.
    fn lower_index(&mut self, index: &radix_syntax::IndexExpr) -> HirExpressionKind {
        let object = lower_expr(self, &index.object);
        let idx = lower_expr(self, &index.index);

        HirExpressionKind::Index(Box::new(object), Box::new(idx))
    }

    /// Lower a dedicated postfix superscript integer power (`x²`, `x⁰`, `x⁻¹²`)
    /// to a method call carrying the lexically unspellable `GLYPH_POWER_MARKER`.
    ///
    /// Marking the node with `HirExprMarkKind::Glyph` and recording `exponent_span`
    /// in `member_name_spans` keeps presentation and diagnostics (such as `E0978`)
    /// anchored on the authored superscript token while preventing any source-written
    /// method call from impersonating the direct-trap power operation.
    fn lower_superscript_power(
        &mut self,
        power: &radix_syntax::SuperscriptPowerExpr,
        id: HirId,
    ) -> HirExpressionKind {
        let object = lower_expr(self, &power.object);
        // Typecheck borrows the interner immutably; pre-intern canonical digits
        // so float/decimal coercion preserves exact `FloatText` instead of falling
        // back to `Float` (which breaks superscript round-trip formatting).
        self.interner.intern(&power.value.to_string());
        let magnitude = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Int(power.value)),
            ty: None,
            span: power.exponent_span,
        };
        let exp_expr = if power.negative {
            HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(magnitude)),
                ty: None,
                span: power.exponent_span,
            }
        } else {
            magnitude
        };
        let arg = radix_hir::HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: exp_expr,
            span: power.exponent_span,
        };
        let marker = self.interner.intern(GLYPH_POWER_MARKER);
        self.presentation
            .exprs
            .mark(id, radix_hir::HirExprMarkKind::Glyph);
        self.member_name_spans.insert(id, power.exponent_span);
        HirExpressionKind::MethodCall(Box::new(object), marker, Vec::new(), vec![arg], None)
    }

    /// Lower a gradient expression: the forward call, plus the lowered
    /// selector expressions in authored order (empty for the bare form).
    /// Eligibility of the call and the differentiation shape are later
    /// phases'; the node preserves the authored selection.
    fn lower_gradient(&mut self, gradient: &radix_syntax::GradientExpr) -> HirExpressionKind {
        let call = lower_expr(self, &gradient.call);
        let selected_arguments = gradient
            .selectors
            .iter()
            .map(|selector| lower_expr(self, selector))
            .collect();

        HirExpressionKind::Gradient {
            call: Box::new(call),
            selected_arguments,
        }
    }

    /// Lower the `⇇` copy-into: `target ⇇ value`.
    fn lower_copy_into(&mut self, copy: &radix_syntax::CopyIntoExpr) -> HirExpressionKind {
        let target = lower_expr(self, &copy.target);
        let value = lower_expr(self, &copy.value);
        HirExpressionKind::CopyInto {
            target: Box::new(target),
            value: Box::new(value),
        }
    }

    /// Lower assignment.
    ///
    /// Plain `←` keeps the operator's copy marker, when present, as a
    /// `Marked` wrapper on the source so typecheck sees the authored transfer
    /// mode. Conversion-directed `↤` keeps its own node: the destination type
    /// is not known until typecheck, so the operator survives lowering (it is
    /// never erased into plain `Assign`) to be checked against the same
    /// conversion registry an explicit `↦` uses, and the inline `⊥` recovery
    /// and `via` hint travel with it.
    fn lower_assign(
        &mut self,
        assign: &radix_syntax::AssignExpr,
        span: radix_lexer::Span,
    ) -> HirExpressionKind {
        let target = lower_expr(self, &assign.target);
        let mut source = lower_expr(self, &assign.value);

        match assign.op {
            radix_syntax::AssignOp::Assign => {
                if assign.value_marker == Some(radix_syntax::TypeMode::Copy) {
                    let span = source.span;
                    let id = self.next_hir_id();
                    let ty = None;
                    source = radix_hir::HirExpression {
                        id,
                        kind: HirExpressionKind::Marked {
                            marker: radix_hir::HirArgMarker::Copy,
                            expr: Box::new(source),
                        },
                        ty,
                        span,
                    };
                }
                HirExpressionKind::Assign(Box::new(target), Box::new(source))
            }
            radix_syntax::AssignOp::ShapedConversionAssign(operator_span) => {
                let recovery = assign
                    .recovery
                    .as_ref()
                    .map(|fallback| Box::new(lower_expr(self, fallback)));
                HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                    operator_span,
                    target: Box::new(target),
                    source: Box::new(source),
                    params: assign.via.iter().map(|via| via.word.name).collect(),
                    recovery,
                    span,
                })
            }
            // `↤` (U+21A4) is conversion-directed assignment: the operator is
            // preserved through HIR (never erased into `Assign`) until the
            // destination type resolves in typecheck, and the `⊥` inline
            // recovery travels with the node. The right side must go through
            // the same conversion registry as an explicit `↦ TargetType`.
            radix_syntax::AssignOp::ConversionAssign => {
                let recovery = assign
                    .recovery
                    .as_ref()
                    .map(|fallback| Box::new(lower_expr(self, fallback)));
                // The cell type is not known until typecheck, so only the
                // hint's name is validated here; whether the pairing takes a
                // hint is the checker's rule (`check_conversion`).
                let mut params = Vec::new();
                if let Some(via) = &assign.via {
                    let authored = self.interner.resolve(via.word.name).to_owned();
                    let issue = self.unclaimed_via_hint_issue(via, &authored);
                    self.apply_via_hint_verdict(issue, authored, via, &mut params);
                }
                HirExpressionKind::ConversionAssign {
                    target: Box::new(target),
                    source: Box::new(source),
                    recovery,
                    params,
                }
            }
        }
    }

    /// Lower `cede expr` to a `Yield` node. Generator legality — that the
    /// enclosing callable is a generator at all — is a declaration-level
    /// fact checked against the function's posture, not something an
    /// expression can see.
    fn lower_cede(&mut self, cede_expr: &radix_syntax::YieldExpr) -> HirExpressionKind {
        let expr = lower_expr(self, &cede_expr.expr);
        HirExpressionKind::Yield(Box::new(expr))
    }

    /// Lower static type ascription (`∷`) into target-driven HIR.
    ///
    /// `owner` identifies the expression whose authored target type is recorded
    /// in presentation. The bare-generic-construction permission is temporarily
    /// set only while lowering the target, then restored before the source.
    ///
    /// `entries: Some(fields)` represents construction from a field list;
    /// `Some(Vec::new())` is an empty construction. Its empty tuple `source` is
    /// a structural placeholder, not another authored operand. `entries: None`
    /// retains an ordinary source expression to be checked against the target.
    /// Direct object sources are always extracted. Empty JSON objects and
    /// inferred field literals nested under an ascription adopt construction
    /// shape only for recognized struct targets.
    fn lower_verte(
        &mut self,
        verte: &radix_syntax::AscribeExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        let record_source = matches!(
            &verte.expr.kind,
            radix_syntax::ExprKind::Object(_)
                | radix_syntax::ExprKind::Literal(radix_syntax::Literal::JsonValue(
                    radix_syntax::JsonValue::Object(_)
                ))
        );
        if matches!(verte.ty.kind, radix_syntax::TypeExprKind::Infer) {
            self.intern_typed_zero_crea_names();
        }
        let previous_bare_generic_construction = self.allow_bare_generic_construction;
        self.allow_bare_generic_construction = matches!(
            &verte.expr.kind,
            radix_syntax::ExprKind::Object(_) | radix_syntax::ExprKind::Variant(_)
        );
        let target = self.lower_authored_type(
            radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Hir(owner),
                slot: radix_hir::HirTypeSlot::AscriptionTarget,
            },
            &verte.ty,
            false,
            false,
        );
        self.allow_bare_generic_construction = previous_bare_generic_construction;
        if record_source
            && matches!(
                self.types.get(self.types.peel_access_marker(target).1),
                crate::Type::Atomic(_)
            )
        {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::AtomicConstructionUnsupported,
                Vec::new(),
                verte.ty.span,
            );
            return HirExpressionKind::Error;
        }
        // A bare `{ field = value }` literal leaves its type slot out, so
        // its inferred target is a hole WITH a default — the field-shaped
        // record. The stated `record<*>` head is the same whole-field-list
        // hole and solves from the shape the same way; an explicit `_ { … }`
        // hole (form `LONG`) is unmarked and keeps failing closed without an
        // expected type.
        let explicit_record_hole =
            matches!(verte.ty.kind, radix_syntax::TypeExprKind::FieldListHole);
        let record_defaults_from_shape = explicit_record_hole
            || (matches!(verte.ty.kind, radix_syntax::TypeExprKind::Infer)
                && verte.ty.form == radix_syntax::TypeFormLevel::BARE_LITERAL);
        if record_defaults_from_shape && let crate::Type::Infer(var) = self.types.get(target) {
            let var = *var;
            self.types.mark_default_record_hole(var);
            if explicit_record_hole {
                self.types.mark_default_empty_record_hole(var);
            }
        }
        // WHY: `{} ∷ Genus` is the same value as `Genus {}` (constructor =
        // type + shape; the bare literal takes the ascribed cell type), so the
        // empty bare JSON object literal ascribed to a genus lowers as a
        // construction with zero entries rather than a JSON source.
        let empty_json_object_for_genus = matches!(
            &verte.expr.kind,
            radix_syntax::ExprKind::Literal(radix_syntax::Literal::JsonValue(
                radix_syntax::JsonValue::Object(members)
            )) if members.is_empty()
        ) && self.ascription_target_is_genus(target);
        if empty_json_object_for_genus {
            let placeholder = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Tuple(Vec::new(), None),
                ty: None,
                span: self.current_span,
            };
            HirExpressionKind::Ascribe {
                source: Box::new(placeholder),
                target,
                entries: Some(Vec::new()),
            }
        } else if let radix_syntax::TypeExprKind::Point(space_expr) = &verte.ty.kind
            && let radix_syntax::ExprKind::Object(object) = &verte.expr.kind
        {
            // Reuse the `HirSpaceExpr` captured while lowering `target` so inline
            // constraints are never lowered twice or emit duplicate diagnostics.
            let captured_space = self
                .presentation
                .authored_types
                .last()
                .filter(|record| {
                    record.site.owner == radix_hir::HirOwnerRef::Hir(owner)
                        && record.site.slot == radix_hir::HirTypeSlot::AscriptionTarget
                })
                .and_then(|record| match record.form.args.as_slice() {
                    [radix_hir::HirTypeFormArg::Space(space)] => Some((**space).clone()),
                    _ => None,
                });
            let space =
                captured_space.unwrap_or_else(|| self.lower_space_expr_for_point(space_expr));
            let fields = object
                .fields
                .iter()
                .map(|field| self.lower_object_field(field))
                .collect();
            HirExpressionKind::PointConstruct {
                space,
                target,
                fields,
            }
        } else if let Some(object) = match &verte.expr.kind {
            radix_syntax::ExprKind::Object(object) => Some(object),
            // WHY: `{ f = v } ∷ Genus` is `Genus { f = v }` (constructor =
            // type + shape), so the ascribed field literal takes the genus
            // instead of nesting a hole construction under an ascription
            // whose own entries would be missing in MIR.
            _ => Self::ascribed_field_hole(&verte.expr)
                .filter(|_| self.ascription_target_is_genus(target)),
        } {
            let mut entries = Vec::new();
            for field in &object.fields {
                entries.push(self.lower_object_field(field));
            }

            let placeholder = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Tuple(Vec::new(), None),
                ty: None,
                span: self.current_span,
            };
            HirExpressionKind::Ascribe {
                source: Box::new(placeholder),
                target,
                entries: Some(entries),
            }
        } else {
            let source = lower_expr(self, &verte.expr);
            HirExpressionKind::Ascribe {
                source: Box::new(source),
                target,
                entries: None,
            }
        }
    }

    /// Borrow the object fields of a parser-produced inferred constructor.
    ///
    /// Recognizes an `Infer`-targeted `Verte` over an `Object`, regardless of
    /// authored form level; all other shapes return `None` without diagnostics.
    fn ascribed_field_hole(expr: &radix_syntax::Expr) -> Option<&radix_syntax::ObjectExpr> {
        let radix_syntax::ExprKind::Ascribe(hole) = &expr.kind else {
            return None;
        };
        if !matches!(hole.ty.kind, radix_syntax::TypeExprKind::Infer) {
            return None;
        }
        match &hole.expr.kind {
            radix_syntax::ExprKind::Object(object) => Some(object),
            _ => None,
        }
    }

    /// Whether `target` is a struct or an application with a struct base.
    ///
    /// Reads this lowerer's type table without unfolding aliases or wrappers;
    /// this is a shape test for construction rewriting, not full normalization.
    fn ascription_target_is_genus(&self, target: TypeId) -> bool {
        match self.types.get(target) {
            crate::Type::Struct(_) => true,
            crate::Type::Applied(base, _) => {
                matches!(self.types.get(*base), crate::Type::Struct(_))
            }
            _ => false,
        }
    }

    /// Lower an array literal element-wise. Spread elements and `_` holes
    /// keep their own HIR element shapes: a hole is a span for typecheck to
    /// type from context, not a value.
    fn lower_serie(&mut self, array: &radix_syntax::ArrayExpr) -> HirExpressionKind {
        let mut elements = Vec::new();
        for el in &array.elements {
            let (marker, expr, is_spread) = match el {
                radix_syntax::ArrayElement::Expr { marker, expr } => (marker, expr, false),
                radix_syntax::ArrayElement::Spread { marker, expr } => (marker, expr, true),
                radix_syntax::ArrayElement::Infer(span) => {
                    elements.push(HirArrayElement::Infer(*span));
                    continue;
                }
            };
            let mut value = lower_expr(self, expr);
            if *marker == Some(radix_syntax::TypeMode::Copy) {
                let span = value.span;
                value = radix_hir::HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Marked {
                        marker: radix_hir::HirArgMarker::Copy,
                        expr: Box::new(value),
                    },
                    ty: None,
                    span,
                };
            }
            elements.push(if is_spread {
                HirArrayElement::Spread(value)
            } else {
                HirArrayElement::Expr(value)
            });
        }

        HirExpressionKind::Array(elements)
    }

    /// Lower a sort selector return value, converting a plain bracketed list
    /// into a lexicographic tuple key.
    ///
    /// Conversion is recursive, so nested bracket lists become nested tuples.
    /// Spread elements, inference holes, and marked elements keep their array
    /// shape; typecheck then refuses that key as unordered. Any other
    /// expression lowers normally, and a rejected bracket list is lowered
    /// exactly once by ordinary array lowering.
    #[doc(hidden)]
    pub fn lower_sort_key_value(&mut self, expr: &radix_syntax::Expr) -> HirExpression {
        if let radix_syntax::ExprKind::Array(array) = &expr.kind
            && let Some(elements) = self.lower_sort_key_tuple_elements(array)
        {
            return HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Tuple(elements, None),
                ty: None,
                span: expr.span,
            };
        }
        lower_expr(self, expr)
    }

    /// Lower the elements of a bracketed sort key, or return `None` when an
    /// element shape has no tuple-key analogue.
    ///
    /// Eligibility is decided for every immediate element before any child is
    /// lowered, so a late spread, inference hole, or marked element leaves no
    /// speculative prefix work for the ordinary array fallback to repeat.
    fn lower_sort_key_tuple_elements(
        &mut self,
        array: &radix_syntax::ArrayExpr,
    ) -> Option<Vec<HirExpression>> {
        let mut children = Vec::with_capacity(array.elements.len());
        for element in &array.elements {
            let radix_syntax::ArrayElement::Expr { marker: None, expr } = element else {
                return None;
            };
            children.push(expr.as_ref());
        }
        Some(
            children
                .into_iter()
                .map(|expr| self.lower_sort_key_value(expr))
                .collect(),
        )
    }

    /// Lower iuncta tuple construction: `iuncta<A, B> [a, b]`.
    ///
    /// Type arguments from the source syntax are lowered and preserved so
    /// typecheck can use them when no contextual expected tuple is available.
    /// Their authored sites use `owner` and zero-based tuple-argument ordinals.
    /// No explicit arguments becomes `None`, not `Some` of an empty list;
    /// tuple element expressions themselves may still form an empty list.
    fn lower_iuncta(
        &mut self,
        iuncta: &radix_syntax::TupleExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        let mut elements = Vec::new();
        for expr in &iuncta.elements {
            elements.push(lower_expr(self, expr));
        }
        let type_args: Vec<TypeId> = iuncta
            .type_args
            .iter()
            .enumerate()
            .map(|(ordinal, ta)| {
                self.lower_authored_type(
                    radix_hir::HirTypeSite {
                        owner: radix_hir::HirOwnerRef::Hir(owner),
                        slot: radix_hir::HirTypeSlot::TupleTypeArgument(crate::ordinal_u32(
                            ordinal,
                        )),
                    },
                    ta,
                    false,
                    false,
                )
            })
            .collect();
        let type_args = if type_args.is_empty() {
            None
        } else {
            Some(type_args)
        };
        HirExpressionKind::Tuple(elements, type_args)
    }

    /// Lower one conversion-directed field initializer (`field ↤ expr [via ...] [⊥ ...]`)
    /// into a `Conversion` expression whose destination type is filled from the
    /// resolved field slot during typechecking.
    fn lower_field_conversion_assign(
        &mut self,
        value: &radix_syntax::Expr,
        via: Option<&radix_syntax::PolicyClause>,
        recovery: Option<&radix_syntax::Expr>,
        span: radix_lexer::Span,
    ) -> HirExpression {
        let source = lower_expr(self, value);
        let recovery = recovery.map(|fallback| Box::new(lower_expr(self, fallback)));
        let mut params = Vec::new();
        if let Some(via) = via {
            let authored = self.interner.resolve(via.word.name).to_owned();
            let issue = self.unclaimed_via_hint_issue(via, &authored);
            self.apply_via_hint_verdict(issue, authored, via, &mut params);
        }
        let infer_id = self.next_def_id().0;
        let infer_ty = self
            .types
            .intern(crate::Type::Infer(radix_types::InferVar(infer_id)));
        let id = self.next_hir_id();
        self.presentation
            .exprs
            .mark(id, radix_hir::HirExprMarkKind::FieldConversionAssign);
        HirExpression {
            id,
            kind: HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(infer_ty),
                params,
                recovery,
                route: None,
                implicit: None,
            },
            ty: None,
            span,
        }
    }

    /// Lower one object-literal field. An identifier key with no value is
    /// shorthand for `key ← key`, so the value lowers as a name read of the
    /// key's own name. String, computed, and spread keys have no shorthand;
    /// a missing value there stays `None`, and the legality of that absence
    /// belongs to the consumer of the key's kind.
    fn lower_object_field(&mut self, field: &radix_syntax::ObjectField) -> HirObjectField {
        let key = match &field.key {
            radix_syntax::ObjectKey::Ident(ident) => HirObjectKey::Ident(ident.name),
            radix_syntax::ObjectKey::String(string) => HirObjectKey::String(*string),
            radix_syntax::ObjectKey::Computed(expr) => {
                HirObjectKey::Computed(lower_expr(self, expr))
            }
            radix_syntax::ObjectKey::Spread(expr) => HirObjectKey::Spread(lower_expr(self, expr)),
        };

        let value = match &field.value {
            Some(value) if field.op == Some(radix_syntax::FieldInitOp::ConversionAssign) => {
                Some(self.lower_field_conversion_assign(
                    value,
                    field.via.as_ref(),
                    field.recovery.as_deref(),
                    field.span,
                ))
            }
            Some(value) => {
                let expr = lower_expr(self, value);
                if field.op == Some(radix_syntax::FieldInitOp::LegacyEq) {
                    self.presentation
                        .exprs
                        .mark(expr.id, radix_hir::HirExprMarkKind::FieldEquals);
                }
                Some(expr)
            }
            None => match &field.key {
                radix_syntax::ObjectKey::Ident(ident) => Some(HirExpression {
                    id: self.next_hir_id(),
                    kind: self.lower_nomen(ident),
                    ty: None,
                    span: ident.span,
                }),
                radix_syntax::ObjectKey::String(_)
                | radix_syntax::ObjectKey::Computed(_)
                | radix_syntax::ObjectKey::Spread(_) => None,
            },
        };

        HirObjectField { key, value }
    }

    /// Lower `finge Variant { fields }` into a constructor call, optionally
    /// wrapped in an ascription when the surface carries a cast.
    ///
    /// Resolves the constructor path before lowering field values. Missing or
    /// ambiguous paths diagnose and return `Error` without lowering the fields.
    /// A resolver binding wins over the per-union bare-variant namespace; this
    /// helper does not independently validate the kind of that bare binding.
    /// Fields retain their names in `HirCallArg`s, unlike ordinary call labels.
    ///
    /// With two segments, a known parent enum's variant is preferred, then
    /// qualified lookup is tried. Only `NotQualified` allows bare-terminal
    /// fallback; `UnknownVariant` fails closed. Paths of three or more segments
    /// require qualified lookup and never fall back to a local terminal name.
    /// The optional cast lowers as an authored type at `owner`'s conversion
    /// target site; an error type discards the constructed call and returns
    /// `Error`. A successful cast wraps the call in `Verte` with no entries.
    fn lower_finge(
        &mut self,
        finge: &radix_syntax::VariantExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        let Some(last) = finge.variant.last() else {
            self.error(radix_diagnostics::DiagnosticId::UnknownVariantVariant);
            return HirExpressionKind::Error;
        };
        let resolved = if finge.variant.len() >= 3 {
            // A path with leading segments must resolve them as a real
            // qualifier before the penultimate segment can name the parent
            // union — `finge missing.A.X { … }` must never bind the local
            // `A.X`, and a shadowing local enum must never capture a
            // qualified imported construction.
            let symbols = variant_path_symbols(&finge.variant);
            match self.resolver.qualified_variant_path(&symbols) {
                crate::QualifiedVariantPathLookup::Variant(def_id) => Some(def_id),
                crate::QualifiedVariantPathLookup::UnknownVariant
                | crate::QualifiedVariantPathLookup::NotQualified => None,
            }
        } else if finge.variant.len() >= 2 {
            let parent = &finge.variant[finge.variant.len() - 2];
            if let Some(Some(variant_def)) =
                self.resolver.lookup(parent.name).and_then(|parent_def| {
                    self.resolver
                        .get_symbol(parent_def)
                        .filter(|symbol| symbol.kind == crate::SymbolKind::Enum)
                        .map(|_| self.resolver.variant_child(parent_def, last.name))
                })
            {
                Some(variant_def)
            } else {
                // Qualified lookup distinguishes a missing variant from a
                // path outside its namespace. Only the latter permits the
                // bare-terminal fallback; an identified parent must not
                // silently select a variant from another union.
                let symbols = variant_path_symbols(&finge.variant);
                match self.resolver.qualified_variant_path(&symbols) {
                    crate::QualifiedVariantPathLookup::Variant(def_id) => Some(def_id),
                    crate::QualifiedVariantPathLookup::UnknownVariant => None,
                    crate::QualifiedVariantPathLookup::NotQualified => {
                        self.lookup_variant_bare_single(last.name)
                    }
                }
            }
        } else {
            self.lookup_variant_bare_single(last.name)
        };
        let Some(variant_def_id) = resolved else {
            self.current_span = last.span;
            self.error(radix_diagnostics::DiagnosticId::UnknownVariantVariant);
            return HirExpressionKind::Error;
        };
        if finge.variant.len() >= 2 {
            let path = variant_path_symbols(&finge.variant);
            self.record_variant_path(variant_def_id, &path);
        }

        let callee = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Path(variant_def_id),
            ty: None,
            span: last.span,
        };
        let args = finge
            .fields
            .iter()
            .map(|field| {
                let expr = if field.op == radix_syntax::FieldInitOp::ConversionAssign {
                    self.lower_field_conversion_assign(
                        &field.value,
                        field.via.as_ref(),
                        field.recovery.as_deref(),
                        field.span,
                    )
                } else {
                    lower_expr(self, &field.value)
                };
                if field.op == radix_syntax::FieldInitOp::LegacyEq {
                    self.presentation
                        .exprs
                        .mark(expr.id, radix_hir::HirExprMarkKind::FieldEquals);
                }
                HirCallArg {
                    name: Some(field.name.name),
                    spread: false,
                    marker: None,
                    expr,
                    span: field.span,
                }
            })
            .collect();

        let call = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), args, None),
            ty: None,
            span: self.current_span,
        };

        if let Some(cast) = &finge.cast {
            // The cast is a full type annotation; lower it through the normal
            // type path so a qualified name (`∷ pkg.Exitus`) resolves the
            // imported union identity. Diagnostics for a non-type or unknown
            // cast surface as the standard type-lowering errors.
            let previous_bare_generic_construction = self.allow_bare_generic_construction;
            self.allow_bare_generic_construction = true;
            let cast_ty = self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Hir(owner),
                    slot: radix_hir::HirTypeSlot::ConversionTarget,
                },
                cast,
                false,
                false,
            );
            self.allow_bare_generic_construction = previous_bare_generic_construction;
            if cast_ty == self.types.intern(crate::Type::Error) {
                return HirExpressionKind::Error;
            }
            return HirExpressionKind::Ascribe {
                source: Box::new(call),
                target: cast_ty,
                entries: None,
            };
        }

        call.kind
    }

    /// Lower closures with a temporary scope for their parameters.
    ///
    /// Each parameter gets a synthetic definition and an authored type site;
    /// its binding is installed after its own type lowers. Bindings are visible
    /// while lowering the body and popped before return/error annotations lower.
    /// Those annotations use `owner` and remain `None` when omitted, leaving
    /// typecheck to reconcile the signature with the body. This phase neither
    /// computes captures nor executes the closure.
    fn lower_clausura(
        &mut self,
        closure: &radix_syntax::ClosureExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        let mut params = Vec::new();
        self.push_scope();
        for (ordinal, param) in closure.params.iter().enumerate() {
            let def_id = self.next_def_id();
            let ty = self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Def(def_id),
                    slot: radix_hir::HirTypeSlot::ClosureParameter(crate::ordinal_u32(ordinal)),
                },
                &param.ty,
                true,
                false,
            );
            self.local_types.insert(def_id, ty);
            let mode = match param.ty.mode {
                Some(type_mode) => super::type_mode_hir_param_mode(type_mode),
                None if matches!(param.ty.kind, TypeExprKind::Union(_)) => match self.types.get(ty)
                {
                    crate::Type::Ref(crate::SemanticMutability::Mutable, _) => {
                        radix_hir::HirParamMode::Mut
                    }
                    crate::Type::Ref(crate::SemanticMutability::Immutable, _) => {
                        radix_hir::HirParamMode::Ref
                    }
                    _ => radix_hir::HirParamMode::Owned,
                },
                None => radix_hir::HirParamMode::Owned,
            };
            params.push(radix_hir::HirParam {
                def_id,
                name: param.name.name,
                ty,
                mode,
                optional: false,
                sponte: false,

                default: None,
                span: param.span,
            });
            if self.interner.resolve(param.name.name) != "?" {
                self.bind_local(param.name.name, def_id);
            }
        }

        self.body_frames.push(super::BodyFrame::Closure);
        let body = match &closure.body {
            radix_syntax::ClosureBody::Expr(expr) => lower_expr(self, expr),
            radix_syntax::ClosureBody::Block(block) | radix_syntax::ClosureBody::Then(block) => {
                HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Block(self.lower_block(block)),
                    ty: None,
                    span: block.span,
                }
            }
            radix_syntax::ClosureBody::Do(stmt) => self.lower_fac_expr(stmt),
        };
        self.body_frames.pop();
        self.pop_scope();
        if matches!(closure.body, radix_syntax::ClosureBody::Then(_)) {
            self.presentation
                .exprs
                .mark(owner, radix_hir::HirExprMarkKind::ClosureThen);
        }

        let ret = closure.ret.as_ref().map(|ret| {
            self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Hir(owner),
                    slot: radix_hir::HirTypeSlot::Return,
                },
                ret,
                false,
                true,
            )
        });
        let err = closure.err.as_ref().and_then(|err| {
            self.lower_authored_error_type(radix_hir::HirOwnerRef::Hir(owner), err)
        });
        self.resolver.record_clausura_qualifiers(
            owner,
            crate::scope::CallableQualifiers {
                is_capturing: closure.is_capturing,
                is_pure: closure.is_pure,
                is_readonly: closure.is_readonly,
                is_static: closure.is_static,
            },
        );
        HirExpressionKind::Closure(params, ret, err, Box::new(body))
    }

    /// Lower a range literal (`a .. b`, `a ..= b`, with an optional step) to
    /// an `Intervallum` node. Both bounds and the step are ordinary
    /// expressions; the range's kind — exclusive or inclusive — is syntactic
    /// and travels on the node.
    fn lower_intervallum(&mut self, range: &radix_syntax::RangeExpr) -> HirExpressionKind {
        HirExpressionKind::Range {
            start: Box::new(lower_expr(self, &range.start)),
            end: Box::new(lower_expr(self, &range.end)),
            step: range
                .step
                .as_ref()
                .map(|step| Box::new(lower_expr(self, step))),
            // An authored step starts `Unknown`; the typecheck dispatcher
            // reclassifies it with the shared const-int evaluator.
            step_fact: if range.step.is_some() {
                radix_hir::HirRangeStepFact::Unknown
            } else {
                radix_hir::HirRangeStepFact::Absent
            },
            implied_start: range.implied_start,
            descending: range.descending,
            kind: match range.kind {
                radix_syntax::RangeKind::Exclusive => radix_hir::HirRangeKind::Exclusive,
                radix_syntax::RangeKind::Inclusive => radix_hir::HirRangeKind::Inclusive,
            },
        }
    }

    /// Lower explicit conversion syntax and collect target-shape hints.
    ///
    /// Conversion hints are symbols, not resolved types. They preserve user
    /// intent for downstream conversion analysis without forcing expression
    /// lowering to know every target-specific coercion rule. `route: None`
    /// leaves non-primitive route selection to typecheck; it can remain absent
    /// for scalar/structural routes. `implicit: None` marks authored conversion,
    /// not a typecheck-inserted store conversion. `recovery: None` means no
    /// authored fallback. A rejected `via` hint diagnoses and is omitted from
    /// `params`, but the conversion node remains.
    fn lower_conversion(
        &mut self,
        conversion: &radix_syntax::ConversionExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        let source = lower_expr(self, &conversion.expr);
        self.lower_conversion_parts(
            source,
            Some(owner),
            &conversion.target,
            conversion.via.as_ref(),
            conversion.recovery.as_deref(),
        )
    }

    /// Lower the target, hint, and recovery clauses of a conversion over an
    /// already-lowered source expression. Shared by the `↦` postfix expression
    /// form and the `itera` head-binder conversion tail.
    pub(super) fn lower_conversion_parts(
        &mut self,
        source: HirExpression,
        owner: Option<HirId>,
        target: &radix_syntax::ConversionTarget,
        via: Option<&radix_syntax::PolicyClause>,
        recovery: Option<&radix_syntax::Expr>,
    ) -> HirExpressionKind {
        let mut params = Vec::new();
        let radix_syntax::ConversionTarget::Explicit(ty) = target;
        let target = HirConversionTarget::Type(
            if let Some(owner) = owner
                && !matches!(&ty.kind, radix_syntax::TypeExprKind::Named(..))
            {
                self.lower_authored_type(
                    radix_hir::HirTypeSite {
                        owner: radix_hir::HirOwnerRef::Hir(owner),
                        slot: radix_hir::HirTypeSlot::ConversionTarget,
                    },
                    ty,
                    false,
                    false,
                )
            } else {
                lower_conversion_target_type(self, ty, &mut params)
            },
        );
        if let Some(via) = via {
            self.lower_via_hint(via, &target, &mut params);
        }
        let recovery = recovery.map(|fb| Box::new(lower_expr(self, fb)));
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target,
            params,
            recovery,
            implicit: None,
        }
    }

    /// Fold a `via HINT` clause into the conversion's hint slot.
    ///
    /// Lowering decides from the parser's pack-claimed [`radix_syntax::ConversionPolicy`]
    /// rather than string-matching the raw word: an accepted claim interns the
    /// canonical policy key into `params`; a retired `Bits` word, an unclaimed
    /// word, or a policy the target family cannot take is rejected and
    /// contributes no hint.
    fn lower_via_hint(
        &mut self,
        via: &radix_syntax::PolicyClause,
        target: &HirConversionTarget,
        params: &mut Vec<radix_lexer::Symbol>,
    ) {
        let authored = self.interner.resolve(via.word.name).to_owned();
        let id = match via.policy {
            // `via Bits` is retired: a bit pattern is a `bN` value, and `↦ bN`
            // reads or writes it. This arm exists to name the retirement in the
            // diagnostic.
            None => self.unclaimed_via_hint_issue(via, &authored),
            Some(policy) if policy.is_rounding() => {
                // A rounding hint belongs to an integer-family target; whether
                // the source (float or decimal) may round into it is the
                // checker's rule.
                (!via_target_takes_rounding_hint(self, target))
                    .then_some(radix_diagnostics::DiagnosticId::ConversionViaUnknownHint)
            }
            Some(_) if !via_target_takes_hint(self, target) => {
                Some(radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint)
            }
            Some(_) => None,
        };
        self.apply_via_hint_verdict(id, authored, via, params);
    }

    /// Name an unclaimed conversion hint consistently for both operators.
    ///
    /// An enclosing `<via V>` policy parameter is admitted and lowered as a
    /// marked policy symbol for specialization to bind and validate; any other
    /// unclaimed word is refused here.
    fn unclaimed_via_hint_issue(
        &self,
        via: &radix_syntax::PolicyClause,
        authored: &str,
    ) -> Option<radix_diagnostics::DiagnosticId> {
        if via.policy.is_some() {
            None
        } else if authored == "Bits" {
            Some(radix_diagnostics::DiagnosticId::ConversionViaBitsRetired)
        } else if call_arg_names_caller_policy_param(self, via.word.name) {
            None
        } else {
            Some(radix_diagnostics::DiagnosticId::ConversionViaUnknownHint)
        }
    }

    /// Apply a `via`-hint verdict: a rejected hint reports against its own
    /// span and contributes nothing; an accepted hint interns its canonical
    /// policy key (or a marked explicit policy parameter) into `params`.
    fn apply_via_hint_verdict(
        &mut self,
        id: Option<radix_diagnostics::DiagnosticId>,
        authored: String,
        via: &radix_syntax::PolicyClause,
        params: &mut Vec<radix_lexer::Symbol>,
    ) {
        match id {
            Some(id) => self.push_error(
                id,
                SemanticErrorKind::ConversionInvalid,
                vec![DiagnosticArg::new("hint", authored)],
                via.word.span,
            ),
            None => {
                if let Some(policy) = via.policy {
                    params.push(self.interner.intern(policy.keyword_key()));
                } else if call_arg_names_caller_policy_param(self, via.word.name) {
                    let marked = radix_types::spell_explicit_policy(&authored);
                    params.push(self.interner.intern(&marked));
                }
            }
        }
    }

    /// Lower `expr est <type>` / `expr non est <type>` into a `TypeCheck` HIR node.
    /// The target type is resolved here; typecheck and codegen decide whether
    /// it maps to a value variant tag check.
    fn lower_type_check(
        &mut self,
        tc: &radix_syntax::TypeCheckExpr,
        owner: HirId,
    ) -> HirExpressionKind {
        if tc.used_glyph {
            self.presentation
                .exprs
                .mark(owner, radix_hir::HirExprMarkKind::Glyph);
        }
        let expr = lower_expr(self, &tc.expr);
        let ty = self.lower_est_target_type(tc, owner);
        HirExpressionKind::TypeCheck {
            positive: tc.positive,
            expr: Box::new(expr),
            ty,
        }
    }

    /// Lower the right-hand side of a `⊨`/`⊭` (or legacy `est`) test.
    ///
    /// An enum-variant name targets its member type, represented as
    /// `Type::Struct(variant_def)`, without looking it up as an ordinary type.
    /// A union RHS that mentions enum variants lowers each constituent with the
    /// same variant rule and interns the resulting union; other targets use
    /// authored-type lowering at `owner`'s type-check target site. This chooses
    /// target identity, not whether the test is meaningful for the operand.
    fn lower_est_target_type(&mut self, tc: &radix_syntax::TypeCheckExpr, owner: HirId) -> TypeId {
        if let Some(variant_def) = crate::passes::resolve::est_target_variant(self.resolver, &tc.ty)
        {
            if let TypeExprKind::Qualified(path, _) = &tc.ty.kind {
                let path = path.iter().map(|segment| segment.name).collect::<Vec<_>>();
                self.record_variant_path(variant_def, &path);
            }
            return self.types.intern(crate::Type::Struct(variant_def));
        }
        if let TypeExprKind::Union(members) = &tc.ty.kind
            && members
                .iter()
                .any(|m| crate::passes::resolve::est_target_variant(self.resolver, m).is_some())
        {
            let mut lowered_members = Vec::with_capacity(members.len());
            let mut had_none = false;
            for member in members {
                if let Some(variant_def) =
                    crate::passes::resolve::est_target_variant(self.resolver, member)
                {
                    if let TypeExprKind::Qualified(path, _) = &member.kind {
                        let path = path.iter().map(|segment| segment.name).collect::<Vec<_>>();
                        self.record_variant_path(variant_def, &path);
                    }
                    lowered_members.push(self.types.intern(crate::Type::Struct(variant_def)));
                } else {
                    let ty = self.lower_nested_type(member);
                    if matches!(self.types.get(ty), crate::Type::Primitive(Primitive::None)) {
                        had_none = true;
                    } else {
                        lowered_members.push(ty);
                    }
                }
            }
            lowered_members.sort_by_key(|id| (self.types.union_member_sort_key(*id).0, id.0));
            lowered_members.dedup_by(|a, b| self.types.equals(*a, *b));
            let base = match lowered_members.as_slice() {
                [] => return self.types.primitive(Primitive::None),
                [only] => *only,
                many => self.types.intern(crate::Type::Union(many.to_vec())),
            };
            return if had_none {
                self.types.option(base)
            } else {
                base
            };
        }
        self.lower_authored_type(
            radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Hir(owner),
                slot: radix_hir::HirTypeSlot::TypeCheckTarget,
            },
            &tc.ty,
            false,
            false,
        )
    }

    /// Lower backtick template capture into builtin `forma` genus construction.
    ///
    /// Backtick application captures template text and positional parameters;
    /// it never routes through `scriptum` rendering. Empty `args` is the bare
    /// capture form. The builtin definition and both field symbols must be
    /// registered in the resolver; missing metadata diagnoses and returns
    /// `Error` rather than guessing a user-visible field spelling. Construction
    /// uses `Verte` entries and the same placeholder convention as `lower_verte`.
    fn lower_forma_capture(
        &mut self,
        template: radix_lexer::Symbol,
        args: Vec<HirExpression>,
    ) -> HirExpressionKind {
        let Some(forma_def) = crate::builtins::forma_def_id(self.resolver) else {
            self.error(radix_diagnostics::DiagnosticId::ShapeBuiltinMissing);
            return HirExpressionKind::Error;
        };

        let target = builtin_forma::type_id(self.types, forma_def);
        let template_expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::String(template)),
            ty: None,
            span: self.current_span,
        };
        let Some(template_field) = builtin_forma::template_field(self.resolver) else {
            self.error(radix_diagnostics::DiagnosticId::ShapeTemplateFieldMissing);
            return HirExpressionKind::Error;
        };
        let Some(params_field) = builtin_forma::params_field(self.resolver) else {
            self.error(radix_diagnostics::DiagnosticId::ShapeParamsFieldMissing);
            return HirExpressionKind::Error;
        };

        let params_expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Array(args.into_iter().map(HirArrayElement::Expr).collect()),
            ty: None,
            span: self.current_span,
        };
        let entries = vec![
            HirObjectField {
                key: HirObjectKey::Ident(template_field),
                value: Some(template_expr),
            },
            HirObjectField {
                key: HirObjectKey::Ident(params_field),
                value: Some(params_expr),
            },
        ];
        let placeholder = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Tuple(Vec::new(), None),
            ty: None,
            span: self.current_span,
        };
        HirExpressionKind::Ascribe {
            source: Box::new(placeholder),
            target,
            entries: Some(entries),
        }
    }

    /// Lower an unshadowed script/template invocation: the builtin keeps the
    /// template symbol and its lowered arguments. Rendering is not a behavior
    /// of the node — typecheck checks the arguments and gives the form its
    /// text result, and the backends lower the builtin call.
    fn lower_scriptum(&mut self, scriptum: &radix_syntax::FormatCallExpr) -> HirExpressionKind {
        let span = self.current_span;
        let text = self.interner.resolve(scriptum.template).to_owned();
        let analysis = analyze_template(&text);
        let args: Vec<_> = scriptum
            .args
            .iter()
            .map(|arg| lower_expr(self, arg))
            .collect();
        // Latin scriptum retains its historic unchecked keyword behavior.
        if Some(self.interner.resolve(scriptum.symbol))
            != radix_lexer::keyword_spelling_for_token(&radix_lexer::TokenKind::Scriptum)
            && !self.check_template_arity(&analysis, &text, args.len(), span)
        {
            return HirExpressionKind::Error;
        }
        HirExpressionKind::FormatCall(scriptum.template, args)
    }

    /// When resolution records a user binding for a builtin-claimed word,
    /// perform a fresh lookup through lowering's local scopes and the resolver.
    /// Resolver IDs for locals are not the synthetic HIR bindings used here.
    ///
    /// `None` means the builtin was not shadowed. `Some(Path)` names the user
    /// binding; `Some(Error)` means shadowing was recorded but lookup failed,
    /// with `undefined_name` already diagnosed. That failure must not reactivate
    /// the builtin as a fallback.
    fn lower_shadowed_builtin(
        &mut self,
        node: radix_syntax::NodeId,
        name: radix_lexer::Symbol,
    ) -> Option<HirExpressionKind> {
        self.resolver.shadowed_builtin(node)?;
        Some(if let Some(def_id) = self.lookup_name(name) {
            HirExpressionKind::Path(def_id)
        } else {
            self.error(radix_diagnostics::DiagnosticId::UndefinedName);
            HirExpressionKind::Error
        })
    }

    /// Lower a script/template invocation whose builtin spelling the user
    /// shadowed with a binding.
    ///
    /// The builtin word was only claimed by the parser; if resolve recorded
    /// a user binding for it, the form is an ordinary call on that binding
    /// with the template text as the first argument, so the user's function
    /// receives exactly what it would from any other call syntax.
    fn lower_scriptum_or_binding(
        &mut self,
        node: radix_syntax::NodeId,
        scriptum: &radix_syntax::FormatCallExpr,
    ) -> HirExpressionKind {
        let Some(kind) = self.lower_shadowed_builtin(node, scriptum.symbol) else {
            return self.lower_scriptum(scriptum);
        };
        let span = self.current_span;
        let callee = HirExpression {
            id: self.next_hir_id(),
            kind,
            ty: None,
            span,
        };
        let mut args = Vec::with_capacity(scriptum.args.len() + 1);
        args.push(HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Literal(HirLiteral::String(scriptum.template)),
                ty: None,
                span,
            },
            span,
        });
        for arg in &scriptum.args {
            let expr = lower_expr(self, arg);
            args.push(HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr,
                span: arg.span,
            });
        }
        HirExpressionKind::Call(Box::new(callee), Vec::new(), args, None)
    }

    /// Build the `Praefixum(Block)` kind for a whole compile-time initializer.
    ///
    /// Called by `lower_compile_time_initializer` in `lower/insere.rs`, after it
    /// establishes initializer depth and allocates the outer expression ID.
    /// `span` is the whole initializer's source byte range; the block retains
    /// its own span and structural end, with a fresh local scope. The inner
    /// block expression remains untyped. This helper neither checks admission
    /// nor evaluates the body: ordinary `lower_expr` rejects this syntax, and
    /// build-time evaluation belongs to later phases. Nested lowering errors
    /// accumulate on the same lowerer without replacing this wrapper kind.
    pub(super) fn lower_praefixum(
        &mut self,
        praefixum: &radix_syntax::ComptimeExpr,
        span: radix_lexer::Span,
    ) -> HirExpressionKind {
        let inner = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Block(self.lower_block(&praefixum.body)),
            ty: None,
            span,
        };
        HirExpressionKind::Comptime(Box::new(inner))
    }

    /// Lower the `ego` self reference to a path over the enclosing genus's
    /// definition, which declaration lowering records as the current self
    /// type while a method body lowers. Outside a method body there is no
    /// current self type: the reference is a diagnostic plus `Error`.
    fn lower_ego(&mut self, span: radix_lexer::Span) -> HirExpressionKind {
        self.current_span = span;
        if let Some(def_id) = self.current_ego_struct {
            HirExpressionKind::Path(def_id)
        } else {
            self.error(radix_diagnostics::DiagnosticId::SelfOutsideMethod);
            HirExpressionKind::Error
        }
    }

    /// Lower the expression-form, blockless `ad` stream reference: the
    /// authored route symbol and the optional opener expression, neither of
    /// which has been opened or validated here. The opener becomes the
    /// request's `data` as a `valor` in later phases; this node only carries
    /// the authored pieces.
    fn lower_ad_expr(
        &mut self,
        id: radix_hir::HirId,
        ad_expr: &radix_syntax::RouteExpr,
    ) -> HirExpressionKind {
        let opener = ad_expr
            .opener
            .as_ref()
            .map(|expr| Box::new(lower_expr(self, expr)));
        if ad_expr.is_open {
            self.presentation
                .exprs
                .mark(id, radix_hir::HirExprMarkKind::Glyph);
        }
        let canonical = self.canonicalize_route_symbol(ad_expr.path);
        if canonical != ad_expr.path {
            self.presentation
                .exprs
                .push_route_text(radix_hir::HirRouteText {
                    expr: id,
                    text: ad_expr.path,
                });
        }
        HirExpressionKind::Route {
            route: canonical,
            opener,
        }
    }
}

/// The authored variant path as bare symbols, for the qualified lookup and
/// for the presentation path recorded against the resolved variant.
fn variant_path_symbols(variant: &[radix_syntax::Ident]) -> Vec<radix_lexer::Symbol> {
    variant.iter().map(|ident| ident.name).collect()
}

/// Lower one explicit generic argument of a call.
///
/// A call site may pass types, sizes, or whole size shapes, and the spelling
/// rules are stricter than type positions: every size carries the `size`
/// marker (a bare size spelling is refused here with the marker named as the
/// fix, without needing to know the callee), a whole shape travels as one
/// marked param, and a bare name that denotes a runtime value is refused in
/// a size slot with the spelled lift as the did-you-mean. Sizes that survive
/// become the marked `Type::Param` carrier built by `call_size_arg`;
/// everything else lowers through the ordinary applied-argument path, whose
/// `Size` results are converted here because a call's generic list is flat.
fn lower_call_generic_arg(
    lowerer: &mut Lowerer<'_>,
    arg: &GenericArgExpr,
    callee_params: Option<&[super::CallableGenericParamMeta]>,
    unmarked_index: usize,
    marked_policy_count: usize,
) -> TypeId {
    if let Some(meta) = callee_params.and_then(|params| {
        params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Type)
            .nth(unmarked_index)
    }) && let Some(space_kind) = meta.space_kind
    {
        return lowerer.retain_single_space_witness_arg(space_kind, arg, true);
    }
    // The `size` marker is required on every explicit size argument, as the
    // `axis` marker is on an axis argument: a natural, a bare shape, a
    // dimension term, or the bare name of a caller size param says what it
    // is only by position, so it is refused with the fix named.
    if let Some(span) = call_arg_unmarked_size_span(lowerer, arg) {
        lowerer.push_error(
            radix_diagnostics::DiagnosticId::SizeMarkerRequired,
            crate::SemanticErrorKind::ModeMismatch,
            Vec::new(),
            span,
        );
        return lowerer.types.intern(crate::Type::Error);
    }
    // Mirror the `size` marker rule for forwarding an enclosing `via V`
    // policy parameter: writing `<V>` without `via` is refused with the fix named.
    if let Some((name, span)) = call_arg_unmarked_policy_param(lowerer, arg) {
        lowerer.push_error(
            radix_diagnostics::DiagnosticId::ViaMarkerRequired,
            crate::SemanticErrorKind::ModeMismatch,
            via_marker_suggestion_args(lowerer, name),
            span,
        );
        return lowerer.types.intern(crate::Type::Error);
    }
    if let GenericArgExpr::Policy { name, .. } = arg {
        let operand = lowerer.interner.resolve(name.name).to_owned();
        // Type checking selects the intrinsic before installing this canonical carrier.
        if let Some(canonical) =
            super::policy_domain::canonical_builtin_policy_word(&operand, lowerer.locale_pack)
                .or_else(|| {
                    super::policy_domain::canonical_direction_policy_word(
                        &operand,
                        lowerer.locale_pack,
                    )
                })
        {
            lowerer.interner.intern(canonical);
            lowerer
                .interner
                .intern(&radix_types::spell_explicit_policy(canonical));
            lowerer
                .interner
                .intern(&radix_types::spell_resolved_policy(canonical));
        }
        return call_policy_arg(lowerer, &operand);
    }
    // `via _` travels the call path as the marked policy operand `_`, decoded
    // back to an inference hole by the typechecker before specialization.
    if let GenericArgExpr::PolicyInfer { .. } = arg {
        return call_policy_arg(lowerer, "_");
    }
    if let GenericArgExpr::Size(radix_syntax::ShapeExpr::Lift(lift)) = arg
        && let radix_syntax::LiftExtent::Shape(dims) = lift.as_ref()
    {
        return lower_call_shape_arg(lowerer, dims);
    }
    // An unmarked concrete policy name at a callee policy slot (e.g. `tag<Fast>(7)`
    // for `fn tag<via P ∈ Mode>`) reports `ViaMarkerRequired` (`E1575`) rather than
    // falling through to unknown-type `E0779`.
    if let Some((name, span)) = call_arg_unmarked_concrete_policy(
        lowerer,
        arg,
        callee_params,
        unmarked_index,
        marked_policy_count,
    ) {
        lowerer.push_error(
            radix_diagnostics::DiagnosticId::ViaMarkerRequired,
            crate::SemanticErrorKind::ModeMismatch,
            via_marker_suggestion_args(lowerer, name),
            span,
        );
        return lowerer.types.intern(crate::Type::Error);
    }
    // A bare name spelling a scalar value is the invisible int to size
    // crossing; the spelled `size n` lift is the did-you-mean.
    if let Some(name) = call_arg_bare_name(arg)
        && matches!(arg, GenericArgExpr::Type(_))
        && call_arg_names_scalar_value(lowerer, name)
    {
        lowerer.error(radix_diagnostics::DiagnosticId::SizeSlotBareValueName);
        return lowerer.types.intern(crate::Type::Error);
    }
    let spelled_runtime_lift = match arg {
        GenericArgExpr::Size(radix_syntax::ShapeExpr::Lift(lift)) => match lift.as_ref() {
            radix_syntax::LiftExtent::Name(ident) => Some(ident.name),
            _ => None,
        },
        _ => None,
    };
    // The applied-argument path lowers sizes as index expressions; a call
    // travels them as marked params instead. Only the forms that can be
    // spelled back into a marked param convert — a literal, a parameter
    // name, or a scalar binding named by a spelled lift. Everything else
    // (a run-time extent, an affine term, a hole) has no param spelling and
    // is refused by name.
    match lowerer.lower_applied_arg(arg) {
        radix_types::AppliedArg::Type(id) => id,
        radix_types::AppliedArg::Policy(policy) => {
            let sym = match policy {
                radix_types::GenericPolicyArg::Policy(sym)
                | radix_types::GenericPolicyArg::Param(sym) => sym,
                // An inference hole keeps its `_` operand spelling.
                radix_types::GenericPolicyArg::Infer(_) => {
                    return call_policy_arg(lowerer, "_");
                }
            };
            let operand = lowerer.interner.resolve(sym).to_owned();
            call_policy_arg(lowerer, &operand)
        }
        radix_types::AppliedArg::Size(id) => {
            match (lowerer.types.get_index(id).clone(), spelled_runtime_lift) {
                (crate::IndexExpr::Literal(value), _) => call_size_arg(lowerer, &value.to_string()),
                (crate::IndexExpr::Param(symbol), _) => {
                    let name = lowerer.interner.resolve(symbol).to_owned();
                    call_size_arg(lowerer, &name)
                }
                (
                    crate::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(_)),
                    Some(lift),
                ) => {
                    let name = lowerer.interner.resolve(lift).to_owned();
                    call_size_arg(lowerer, &name)
                }
                (
                    crate::IndexExpr::Runtime(_)
                    | crate::IndexExpr::LengthRange { .. }
                    | crate::IndexExpr::Affine { .. }
                    | crate::IndexExpr::Divide { .. }
                    | crate::IndexExpr::Add { .. }
                    | crate::IndexExpr::Subtract { .. }
                    | crate::IndexExpr::Scale { .. }
                    | crate::IndexExpr::Infer(_)
                    | crate::IndexExpr::Unspecified
                    | crate::IndexExpr::Tuple(_),
                    _,
                ) => {
                    lowerer.error(radix_diagnostics::DiagnosticId::GenericCallSizeShapeUnsupported);
                    lowerer.types.intern(crate::Type::Error)
                }
            }
        }
    }
}

/// One marked explicit size argument as the `Type::Param` it travels as: the
/// size marker's spelling prefix, then the operand (a natural, a shape of
/// naturals, or a name). A plain `Param` in the same list is a type.
fn call_size_arg(lowerer: &mut Lowerer<'_>, operand: &str) -> TypeId {
    let symbol = lowerer
        .interner
        .intern(&radix_types::spell_explicit_size(operand));
    lowerer.types.intern(crate::Type::Param(symbol))
}

/// One marked explicit policy argument as the `Type::Param` it travels as: the
/// `via ` prefix followed by the policy or parameter name.
fn call_policy_arg(lowerer: &mut Lowerer<'_>, operand: &str) -> TypeId {
    let symbol = lowerer
        .interner
        .intern(&radix_types::spell_explicit_policy(operand));
    lowerer.types.intern(crate::Type::Param(symbol))
}

/// Detect an enclosing `via V` policy parameter passed to a call without the `via` marker.
fn call_arg_unmarked_policy_param(
    lowerer: &Lowerer<'_>,
    arg: &GenericArgExpr,
) -> Option<(radix_lexer::Symbol, radix_lexer::Span)> {
    match arg {
        GenericArgExpr::Type(ty) => {
            let name = call_arg_bare_name(arg)?;
            call_arg_names_caller_policy_param(lowerer, name).then_some((name, ty.span))
        }
        GenericArgExpr::Name(ident) => call_arg_names_caller_policy_param(lowerer, ident.name)
            .then_some((ident.name, ident.span)),
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Detect an unmarked concrete policy name at a callee policy slot (e.g.
/// `tag<Fast>(7)` for `fn tag<via P ∈ Mode>`). Known type names stay on the
/// type-argument path so typecheck reports `CalleeTypeArgsUnsupported` or
/// `GenericTypeArgSort` when a concrete type or type param is passed.
fn call_arg_unmarked_concrete_policy(
    lowerer: &Lowerer<'_>,
    arg: &GenericArgExpr,
    callee_params: Option<&[super::CallableGenericParamMeta]>,
    unmarked_index: usize,
    marked_policy_count: usize,
) -> Option<(radix_lexer::Symbol, radix_lexer::Span)> {
    let params = callee_params?;
    let (name, span, has_builtin_head) = match arg {
        GenericArgExpr::Type(radix_syntax::TypeExpr {
            kind: radix_syntax::TypeExprKind::Named(ident, nested),
            builtin_head,
            span,
            ..
        }) if nested.is_empty() => (ident.name, *span, builtin_head.is_some()),
        GenericArgExpr::Name(ident) => (ident.name, ident.span, false),
        _ => return None,
    };
    if lowerer.is_known_bare_type_name(name, has_builtin_head) {
        return None;
    }
    let type_param_count = params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Type)
        .count();
    let policy_params: Vec<&super::CallableGenericParamMeta> = params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
        .collect();
    if policy_params.is_empty() {
        return None;
    }
    if marked_policy_count >= policy_params.len() {
        return None;
    }
    if unmarked_index >= type_param_count
        && (unmarked_index - type_param_count) < policy_params.len()
    {
        return Some((name, span));
    }
    if unmarked_index < type_param_count
        && policy_params.iter().any(|param| {
            concrete_name_matches_policy_param(lowerer, name, param.policy_domain.as_ref())
        })
    {
        return Some((name, span));
    }
    None
}

/// True when `name` matches a member of `domain`, or a concrete builtin/direction
/// policy word when the parameter is unrestricted.
fn concrete_name_matches_policy_param(
    lowerer: &Lowerer<'_>,
    name: radix_lexer::Symbol,
    domain: Option<&radix_types::PolicyDomain>,
) -> bool {
    let word = lowerer.interner.resolve(name);
    if let Some(domain) = domain {
        if domain.contains(name) {
            return true;
        }
        if domain.kind != radix_types::PolicyDomainKind::Listed {
            return false;
        }
        let canonical =
            super::policy_domain::canonical_direction_policy_word(word, lowerer.locale_pack)
                .or_else(|| {
                    super::policy_domain::canonical_builtin_policy_word(word, lowerer.locale_pack)
                });
        return canonical
            .and_then(|key| lowerer.interner.lookup(key))
            .is_some_and(|sym| domain.contains(sym));
    }
    super::policy_domain::canonical_builtin_policy_word(word, lowerer.locale_pack).is_some()
        || super::policy_domain::canonical_direction_policy_word(word, lowerer.locale_pack)
            .is_some()
}

/// Build the `suggestion` diagnostic argument (`<via> <name>`) for `E1575`.
fn via_marker_suggestion_args(
    lowerer: &Lowerer<'_>,
    name: radix_lexer::Symbol,
) -> Vec<DiagnosticArg> {
    let via_key = radix_lexer::KeywordId::Via.canonical_key();
    let via_surface = lowerer
        .locale_pack
        .map_or(via_key, |pack| pack.contextual_keyword_surface(via_key));
    let arg_name = lowerer.interner.resolve(name);
    vec![DiagnosticArg::new(
        "suggestion",
        format!("{via_surface} {arg_name}"),
    )]
}

fn callable_generic_params_from_sig(sig: &crate::FuncSig) -> Vec<super::CallableGenericParamMeta> {
    sig.type_params
        .iter()
        .map(|param| super::CallableGenericParamMeta {
            kind: match param.sort {
                radix_types::GenericParamSort::Type => radix_syntax::GenericParamKind::Type,
                radix_types::GenericParamSort::Size => radix_syntax::GenericParamKind::Size,
                radix_types::GenericParamSort::Policy => radix_syntax::GenericParamKind::Policy,
            },
            policy_domain: param.domain.clone(),
            space_kind: None,
        })
        .collect()
}

impl Lowerer<'_> {
    /// Resolve the callee's generic parameter metadata when statically known at
    /// HIR lowering time (local/imported functions, qualified module functions,
    /// static class methods, `ego` methods, or typed local receivers).
    fn resolve_call_generic_params(
        &self,
        callee: &radix_syntax::Expr,
    ) -> Option<Vec<super::CallableGenericParamMeta>> {
        match &callee.kind {
            ExprKind::Ident(ident) => {
                let def_id = self.lookup_name(ident.name)?;
                if let Some(params) = self.callable_generic_params.get(&def_id) {
                    return Some(params.clone());
                }
                let (path, member) = self.resolver.selective_function_import(def_id)?;
                let sig = self.resolver.namespace_file_function(path, member)?;
                Some(callable_generic_params_from_sig(sig))
            }
            ExprKind::Member(member) => match &member.object.kind {
                ExprKind::Ident(base) => {
                    let def_id = self.lookup_name(base.name)?;
                    if let Some(&ty) = self.local_types.get(&def_id) {
                        let peeled = self.types.peel_access_marker(ty).1;
                        let base_ty = match self.types.get(peeled) {
                            crate::Type::Applied(inner, _) => *inner,
                            _ => peeled,
                        };
                        if let crate::Type::Struct(class_def_id) = self.types.get(base_ty) {
                            return self
                                .method_generic_params
                                .get(&(*class_def_id, member.member.name))
                                .cloned();
                        }
                    }
                    let symbol = self.resolver.get_symbol(def_id)?;
                    match symbol.kind {
                        crate::SymbolKind::Module => {
                            let canonical = self
                                .resolver
                                .imported_export_canonical_name(symbol.name, member.member.name);
                            let sig = self
                                .resolver
                                .namespace_file_function(symbol.name, member.member.name)
                                .or_else(|| {
                                    self.resolver
                                        .namespace_file_function_canonical(symbol.name, canonical)
                                })?;
                            Some(callable_generic_params_from_sig(sig))
                        }
                        crate::SymbolKind::Struct => self
                            .method_generic_params
                            .get(&(def_id, member.member.name))
                            .cloned(),
                        _ => None,
                    }
                }
                ExprKind::Self_(_) => {
                    let class_def_id = self.current_ego_struct?;
                    self.method_generic_params
                        .get(&(class_def_id, member.member.name))
                        .cloned()
                }
                _ => None,
            },
            _ => None,
        }
    }
}

/// Localized comma-separated choice list for an operator or direction slot.
pub fn localized_policy_slot_choices(
    locale_pack: Option<&crate::locale::LocalePack>,
    keys: &[radix_lexer::KeywordId],
) -> String {
    keys.iter()
        .map(|&key| {
            let canonical = key.canonical_key();
            locale_pack.map_or(canonical, |pack| pack.contextual_keyword_surface(canonical))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Diagnostic choice argument and canonical keys for a policy slot.
pub fn policy_slot_choices(
    id: radix_diagnostics::DiagnosticId,
) -> (&'static str, &'static [radix_lexer::KeywordId]) {
    use radix_lexer::KeywordId;
    match id {
        radix_diagnostics::DiagnosticId::SortUnknownDirection => {
            ("directions", &[KeywordId::Ascendens, KeywordId::Descendens])
        }
        radix_diagnostics::DiagnosticId::ScanUnknownOperator => (
            "operators",
            &[
                KeywordId::Summa,
                KeywordId::Factum,
                KeywordId::Maxima,
                KeywordId::Minima,
                KeywordId::Omnia,
                KeywordId::Quilibet,
                KeywordId::Numeratio,
            ],
        ),
        _ => (
            "operators",
            &[
                KeywordId::Summa,
                KeywordId::Factum,
                KeywordId::Maxima,
                KeywordId::Minima,
                KeywordId::Argmaxima,
                KeywordId::Argminima,
                KeywordId::Omnia,
                KeywordId::Quilibet,
                KeywordId::Numeratio,
                KeywordId::Prima,
            ],
        ),
    }
}

/// Validate a symbolic operator before retaining its authored name in HIR.
fn validate_policy_slot(
    lowerer: &mut Lowerer<'_>,
    ident: &radix_syntax::Ident,
    id: radix_diagnostics::DiagnosticId,
) {
    if !call_arg_names_caller_policy_param(lowerer, ident.name) {
        let word = lowerer.interner.resolve(ident.name).to_owned();
        let (list_arg, keys) = policy_slot_choices(id);
        let choices = localized_policy_slot_choices(lowerer.locale_pack, keys);
        lowerer.push_error(
            id,
            SemanticErrorKind::TypeMismatch,
            vec![
                DiagnosticArg::new("word", word),
                DiagnosticArg::new(list_arg, choices),
            ],
            ident.span,
        );
    }
}

fn lower_policy_reduction_slot(
    lowerer: &mut Lowerer<'_>,
    ident: &radix_syntax::Ident,
    id: radix_diagnostics::DiagnosticId,
) -> radix_hir::HirReductionOp {
    validate_policy_slot(lowerer, ident, id);
    radix_hir::HirReductionOp::Param(ident.name)
}

/// True when `name` denotes a caller-owned compile-time policy parameter (`via V`).
fn call_arg_names_caller_policy_param(lowerer: &Lowerer<'_>, name: radix_lexer::Symbol) -> bool {
    if matches!(
        lowerer.lexical_generic_param_kind(name),
        Some(radix_syntax::GenericParamKind::Policy)
    ) {
        return true;
    }
    lowerer
        .resolver
        .lookup(name)
        .and_then(|def_id| lowerer.resolver.get_symbol(def_id))
        .is_some_and(|symbol| symbol.kind == crate::SymbolKind::PolicyParam)
}

/// Detect a size argument that can be rejected before the callee is known.
///
/// Non-lift/non-hole `Size` forms use the current span; a bare natural or caller
/// size parameter in `Type` syntax uses the type span, and a size parameter in
/// `Name` syntax uses the identifier span. `None` means no missing-marker
/// diagnostic from this check, not that the argument is valid: explicit lifts,
/// holes, ranges, and other type/name forms still need ordinary argument lowering.
fn call_arg_unmarked_size_span(
    lowerer: &Lowerer<'_>,
    arg: &GenericArgExpr,
) -> Option<radix_lexer::Span> {
    match arg {
        GenericArgExpr::Size(radix_syntax::ShapeExpr::Lift(_) | radix_syntax::ShapeExpr::Infer)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
        GenericArgExpr::Size(_) => Some(lowerer.current_span),
        GenericArgExpr::Type(ty) => {
            let name = call_arg_bare_name(arg)?;
            let is_natural =
                radix_types::parse_natural_capacity(lowerer.interner.resolve(name)).is_some();
            (is_natural || call_arg_names_caller_size_param(lowerer, name)).then_some(ty.span)
        }
        GenericArgExpr::Name(ident) => {
            call_arg_names_caller_size_param(lowerer, ident.name).then_some(ident.span)
        }
    }
}

/// A whole compile-time shape after the marker (`size [4]`, `size [2, 3]`).
/// It travels as one marked `Type::Param` (`magnitudo [2, 3]`), the same
/// carrier a natural size uses. Every dimension must be a natural literal; a `_` hole,
/// a name, a run-time lift or a nested term is refused by name.
fn lower_call_shape_arg(lowerer: &mut Lowerer<'_>, dims: &[radix_syntax::ShapeExpr]) -> TypeId {
    let mut naturals = Vec::with_capacity(dims.len());
    for dim in dims {
        let radix_syntax::ShapeExpr::Literal(value) = dim else {
            lowerer.error(radix_diagnostics::DiagnosticId::SizeShapeDimensionUnsupported);
            return lowerer.types.intern(crate::Type::Error);
        };
        naturals.push(*value);
    }
    call_size_arg(lowerer, &radix_types::spell_natural_shape(&naturals))
}

/// Symbol of a bare-name call argument (`sink<T>(x)` parses the name as a
/// nested `Type` at call sites; generic heads keep `Name`).
fn call_arg_bare_name(arg: &GenericArgExpr) -> Option<radix_lexer::Symbol> {
    match arg {
        GenericArgExpr::Type(radix_syntax::TypeExpr {
            kind: radix_syntax::TypeExprKind::Named(ident, nested),
            ..
        }) if nested.is_empty() => Some(ident.name),
        GenericArgExpr::Name(ident) => Some(ident.name),
        _ => None,
    }
}

/// Whether a bare generic-argument name denotes a value binding.
///
/// Any lowerer-local binding qualifies, as does a resolved `Local` or `Param`.
/// No scalar type is checked here despite the helper's name: this is the
/// value/type namespace guard for `lower_call_generic_arg`, not type inference.
fn call_arg_names_scalar_value(lowerer: &Lowerer<'_>, name: radix_lexer::Symbol) -> bool {
    // HIR-local and parameter bindings live in the lowerer's scope stack, not
    // the resolver (mirrors the figura Var arm's runtime-extent lookup);
    // module-scope values keep the resolver path.
    lowerer
        .local_scopes
        .iter()
        .rev()
        .any(|scope| scope.contains_key(&name))
        || lowerer
            .resolver
            .lookup(name)
            .and_then(|def_id| lowerer.resolver.get_symbol(def_id))
            .is_some_and(|symbol| {
                matches!(
                    symbol.kind,
                    crate::SymbolKind::Local | crate::SymbolKind::Param
                )
            })
}

/// True when `name` denotes a caller-owned compile-time size: a lexical
/// `magnitudo` parameter or a resolved index parameter. This complements
/// `call_arg_names_scalar_value`: a value name in a size slot is refused as a
/// wrong-kind crossing, while a size name spelled without the marker is
/// refused with the marker named as the fix.
fn call_arg_names_caller_size_param(lowerer: &Lowerer<'_>, name: radix_lexer::Symbol) -> bool {
    if matches!(
        lowerer.lexical_generic_param_kind(name),
        Some(radix_syntax::GenericParamKind::Size)
    ) {
        return true;
    }
    lowerer
        .resolver
        .lookup(name)
        .and_then(|def_id| lowerer.resolver.get_symbol(def_id))
        .is_some_and(|symbol| symbol.kind == crate::SymbolKind::IndexParam)
}

/// Lower the target type of an explicit `↦` conversion, harvesting hint
/// symbols the target spelling carries.
///
/// Four target spellings need care beyond ordinary type lowering: a lexical
/// type parameter (the hints travel, the type lowers normally); `instans`
/// with a precision marker (sized through the instans helper, whose messages
/// become diagnostics); bounded `ascii`/`octeti`/`textus` (real bounded
/// targets whose capacity is preserved rather than read as a hint); and the
/// other primitive families whose bracketed names are hints, not types —
/// those collapse to the bare primitive after the named arguments are
/// harvested into `params`. Everything else lowers as an ordinary type.
fn lower_conversion_target_type(
    lowerer: &mut Lowerer<'_>,
    ty: &radix_syntax::TypeExpr,
    params: &mut Vec<radix_lexer::Symbol>,
) -> TypeId {
    match &ty.kind {
        radix_syntax::TypeExprKind::Named(ident, target_params)
            if lowerer.is_lexical_type_param(ident.name) =>
        {
            params.extend(target_params.iter().filter_map(conversion_hint_symbol));
            lowerer.lower_type(ty)
        }
        radix_syntax::TypeExprKind::Named(_, target_params)
            if ty.builtin_head == Some(radix_syntax::SyntaxBuiltinTypeHead::Instant) =>
        {
            let Some(type_params) = generic_type_exprs(target_params) else {
                lowerer.error(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition);
                return lowerer.types.intern(crate::Type::Error);
            };
            let mut messages = Vec::new();
            let ty_id = crate::instant_precision::lower_sized_instans(
                &type_params,
                lowerer.interner,
                lowerer.types,
                &mut |message| messages.push(message.to_owned()),
            );
            emit_first_target_lowering_message(lowerer, &messages);
            apply_type_target_wrappers(lowerer, ty, ty_id)
        }
        radix_syntax::TypeExprKind::Named(_, target_params)
            if matches!(
                ty.builtin_head,
                Some(
                    radix_syntax::SyntaxBuiltinTypeHead::Ascii
                        | radix_syntax::SyntaxBuiltinTypeHead::Bytes
                        | radix_syntax::SyntaxBuiltinTypeHead::Text
                )
            ) && !target_params.is_empty() =>
        {
            // Bounded text/byte targets retain a real capacity rather than
            // treating their argument as a hint. Dropping it would prevent
            // downstream conversion checks from enforcing the bound.
            lowerer.lower_type(ty)
        }
        radix_syntax::TypeExprKind::Named(ident, target_params)
            if matches!(
                ty.builtin_head
                    .map(radix_types::BuiltinTypeHead::from_syntax),
                Some(radix_types::BuiltinTypeHead::Primitive(
                    Primitive::Ascii
                        | Primitive::Bool
                        | Primitive::Unknown
                        | Primitive::None
                        | Primitive::Never
                        | Primitive::Bytes
                        | Primitive::Regex
                        | Primitive::String
                        | Primitive::Void
                        | Primitive::Value
                ))
            ) =>
        {
            params.extend(target_params.iter().filter_map(conversion_hint_symbol));
            let bare = radix_syntax::TypeExpr {
                nullable: ty.nullable,
                mode: ty.mode,
                kind: radix_syntax::TypeExprKind::Named(
                    radix_syntax::Ident {
                        name: ident.name,
                        span: ident.span,
                    },
                    Vec::new(),
                ),
                builtin_head: ty.builtin_head,
                span: ty.span,
                form: radix_syntax::TypeFormLevel::LONG,
                iuncta_label: None,
            };
            lowerer.lower_type(&bare)
        }
        _ => lowerer.lower_type(ty),
    }
}

/// Report the first of a helper's collected messages. Helpers that lower a
/// compound target gather every message; one diagnostic per site is recorded
/// and the remaining messages are dropped.
fn emit_first_target_lowering_message(lowerer: &mut Lowerer<'_>, messages: &[String]) {
    if let Some(message) = messages.first() {
        lowerer.error_from_message(message);
    }
}

/// Apply the wrappers a conversion target's syntax carries: the access
/// marker first, then nullability. A scalar with an access marker is refused
/// here — the marker only means something on storage-bearing types — while
/// nullability wraps the target as `Option` so the conversion checks the
/// same shape typecheck will produce.
fn apply_type_target_wrappers(
    lowerer: &mut Lowerer<'_>,
    ty: &radix_syntax::TypeExpr,
    mut ty_id: TypeId,
) -> TypeId {
    if let Some(mode) = ty.mode {
        let marker = crate::access_marker_from_type_mode(mode);
        if lowerer.types.is_scalar_for_access_marker(ty_id) {
            lowerer.error(radix_diagnostics::DiagnosticId::ScalarAccessMarker);
            ty_id = lowerer.types.intern(crate::Type::Error);
        } else {
            ty_id = lowerer.types.access_marker(marker, ty_id);
        }
    }
    if ty.nullable {
        ty_id = lowerer.types.option(ty_id);
    }
    ty_id
}

/// View one generic argument as a type expression when it is one: a `Type`
/// passes through unchanged, a bare `Name` becomes a long-form named type.
/// Sizes and ranges are not types, so they yield `None`.
fn generic_type_expr(arg: &GenericArgExpr) -> Option<TypeExpr> {
    match arg {
        GenericArgExpr::Type(ty) => Some(ty.clone()),
        GenericArgExpr::Name(name) => Some(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name.clone(), Vec::new()),
            builtin_head: None,
            span: name.span,
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        }),
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// View a whole generic-argument list as type expressions, or `None` if any
/// argument is not a type. Callers use the `None` to reject a size in a
/// type-only slot with the size-specific diagnostic.
fn generic_type_exprs(args: &[GenericArgExpr]) -> Option<Vec<TypeExpr>> {
    args.iter().map(generic_type_expr).collect()
}

/// A conservative target-family filter for radix/endian conversion hints.
///
/// Unwraps `Option` and `Ref`, accepts the listed primitive/storage families
/// and numeric array elements (including bounded or ranged complex arrays),
/// and defers aliases, type parameters, and error types to typecheck. Range
/// targets return `false`. A `true` result does not
/// establish that the particular source, target, and hint have a valid route.
fn via_target_takes_hint(lowerer: &Lowerer<'_>, target: &HirConversionTarget) -> bool {
    let HirConversionTarget::Type(ty) = target;
    let mut ty = *ty;
    loop {
        match lowerer.types.get(ty) {
            crate::Type::Option(inner) | crate::Type::Ref(_, inner) => ty = *inner,
            // `Bytes` takes `be`/`le` for the `inf` encode row.
            crate::Type::Primitive(
                Primitive::Int
                | Primitive::Float
                | Primitive::Ascii
                | Primitive::Bytes,
            )
            | crate::Type::SizedNumeric(..)
            | crate::Type::ModularWord(_)
            | crate::Type::SaturatingWord(_)
            | crate::Type::PolicyFloat(..)
            | crate::Type::BoundedAscii { .. }
            | crate::Type::BoundedString { .. }
            | crate::Type::BoundedBytes { .. }
            | crate::Type::Vector(..)
            // `octeti ↦ tensor<E, [shape]> via be|le` (byte reinterpretation).
            | crate::Type::Tensor(..)
            | crate::Type::Param(_)
            | crate::Type::Alias(..)
            // `bN` / `wN` / `pN` conversions: the checker refuses the hint by name when
            // the width stays the same.
            | crate::Type::Bits(_)
            | crate::Type::SymbolicBits { .. }
            | crate::Type::Pages { .. }
            | crate::Type::Complex(_)
            | crate::Type::Error => return true,
            // `lista<bN> ↔ lista<number>` takes `via le|be` exactly when the
            // width changes; the checker owns that rule, since only it sees
            // the source type. Any other numeric list refuses there too.
            // Word/page conversions to bounded byte lists require endian hints.
            crate::Type::BoundedArray { element, .. } => {
                return matches!(
                    lowerer.types.get(lowerer.types.peel_access_marker(*element).1),
                    crate::Type::Bits(radix_types::BitsWidth::B8) | crate::Type::Complex(_)
                );
            }
            crate::Type::RangedArray { element, .. } => {
                return matches!(
                    lowerer.types.get(lowerer.types.peel_access_marker(*element).1),
                    crate::Type::Complex(_)
                );
            }
            crate::Type::Array(elem) => {
                // A `bits B` element (`list<B>`) is a `bN` list per instance.
                return matches!(
                    lowerer.types.get(*elem),
                    crate::Type::Bits(_)
                        | crate::Type::SymbolicBits { .. }
                        | crate::Type::Complex(_)
                        | crate::Type::Param(_)
                        | crate::Type::SizedNumeric(..)
                        | crate::Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                );
            }
            _ => return false,
        }
    }
}

/// Whether the immediate target type admits a rounding hint at this phase.
///
/// Accepts the integer families below, including nondecimal sized integers and
/// ranged integer cells (typecheck pairs the hint with a real source the same
/// way it does for their bare widths); aliases, parameters, and error types
/// defer the pairing decision to typecheck. Unlike `via_target_takes_hint`,
/// this does not unwrap `Option` or `Ref`. Range targets and all other type
/// shapes return `false`.
fn via_target_takes_rounding_hint(lowerer: &Lowerer<'_>, target: &HirConversionTarget) -> bool {
    let HirConversionTarget::Type(ty) = target;
    match lowerer.types.get(*ty) {
        crate::Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Decimal,
        )
        | crate::Type::ModularWord(_)
        | crate::Type::SaturatingWord(_)
        | crate::Type::RangedInt { .. }
        | crate::Type::WitnessRangedInt { .. }
        | crate::Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | crate::Type::Alias(..)
        | crate::Type::Param(_)
        | crate::Type::Error => true,
        _ => false,
    }
}

/// Extract a candidate hint symbol without resolving it as a type.
///
/// `Name` syntax and the head identifier of `TypeExprKind::Named` contribute
/// symbols; nested arguments and wrappers on a named type are not inspected.
/// Other type shapes, sizes, and ranges yield `None`. Callers use `filter_map`,
/// so this helper silently omits those forms rather than diagnosing them.
fn conversion_hint_symbol(arg: &GenericArgExpr) -> Option<radix_lexer::Symbol> {
    match arg {
        GenericArgExpr::Name(ident) => Some(ident.name),
        GenericArgExpr::Type(ty) => match &ty.kind {
            TypeExprKind::Named(ident, _) => Some(ident.name),
            _ => None,
        },
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}
