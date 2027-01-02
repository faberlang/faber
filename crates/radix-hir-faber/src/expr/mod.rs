//! Precedence-aware expression re-emission from analyzed HIR to Faber source.
//!
//! `write_expr` and `write_expr_prec` append to a caller-owned `CodeWriter`; they
//! borrow HIR without rewriting it. The generator supplies the matching type table,
//! interner, import spellings, and installed `HirPresentation` indexes. The supplied
//! `DefId`-to-`Symbol` map comes from module name collection. Node, definition, type,
//! and symbol identities must all describe that same analysis; this is neither a
//! resolver nor a typechecker. Missing expression types disable selected recognition
//! paths, not all emission, and missing definition names can become `def_N` text.
//!
//! Presentation witnesses distinguish authored constructors, calls, glyphs, and
//! control forms from look-alike HIR. Recognition relies on both a witness and its
//! expected normalized shape where implemented; it is not a presentation validator.
//! Implicit store conversions and widenings are transparent. Other unwitnessed forms
//! normally use structural/canonical spelling, not the original source tokens.
//!
//! Submodules partition expression emission by concern:
//! - [`calls`] owns calls, method calls, glyph re-sugaring, postfix chains, numeric twins,
//!   axis sugar, and `finge` variant constructions.
//! - [`constructors`] owns `Verte` constructors/ascriptions, `forma` captures, typed zeros,
//!   collection/struct/tuple literals, `Scriptum`, `Conversio`, and `TypeCheck`.
//! - [`control`] owns blocks, `Si`, `Handled`/`Trap`/`CallDefault`, `Discerne`, closures,
//!   `Scribe`, `Ad`, and legacy `Cede` rejection.
//! - [`loops`] owns `Loop`, `Dum`, `Itera` families, ranges, and field-walk fact projection.
//! - [`reduction`] owns `Reduction`, `CarriedReduce`, `Scan`, and `Sort`.
//!
//! `ops.rs` owns binding strengths and consults the same sugar probes as this writer
//! so grouping follows the printed form rather than the desugared node kind.
//! Equal-strength children normally group, with a lower threshold for left-associative
//! binary left operands. `stmt.rs` owns block contents and conditional compaction,
//! `pattern.rs` match arms, `literal.rs` payloads/fields, and `types.rs` authored type
//! occurrences. `module.rs` installs the context and assembles the final source;
//! semantic analysis and the HIR-to-MIR execution route remain separate.
//!
//! Writers mutate the buffer and deferred emission-error state; explicit conversions
//! also append thread-local observations in `radix-codegen-shared`. Type-rendering
//! failures and legacy `Cede` record errors for whole-module generation to return
//! instead of buffered output. The `Error` arm prints fallback text if reached, but
//! `FaberCodegen::generate` rejects recovery nodes before traversal. Shape probes
//! generally decline without diagnostics; success is not a reparse/typecheck proof.
//! No files are read, processes launched, or program expressions executed here.

mod calls;
mod constructors;
mod control;
mod loops;
mod reduction;

use crate::ops::binop_left_associative;
use crate::state::ExprWitnessFlags;
use crate::surface::KeywordSurface;
use constructors::{ConversioSpec, TypeCheckSpec, VerteSpec};
use control::{ClausuraSpec, SiSpec};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral, HirOwnerRef, HirTypeSite,
    HirTypeSlot,
};
use radix_lexer::{Symbol, TokenKind};
use reduction::CarriedReduceSpec;

/// Shared read-only emission environment threaded through expression submodules.
#[derive(Clone, Copy)]
pub(super) struct EmitEnv<'a, S> {
    pub(super) names: &'a FxHashMap<DefId, Symbol>,
    pub(super) surface: &'a S,
}

impl super::FaberCodegen<'_> {
    /// Append an expression, grouping children according to the printer's precedence rules.
    ///
    /// `parent_prec` is the surrounding form's binding threshold from `ops.rs`:
    /// zero disables outer grouping, otherwise a child at or below the threshold
    /// is parenthesized. Left-associative binary left operands lower the threshold
    /// by one. This reconstructs grouping from HIR, not redundant source parens.
    ///
    /// `names`, semantic IDs, and installed witnesses must describe the same
    /// analyzed module. Implicit conversions/widenings are transparent; recorded
    /// authored forms take priority over canonical node spellings when recognized.
    /// A recognition miss is not an error. This writes an expression only: callers
    /// retain responsibility for enclosing statement trivia and final newlines.
    ///
    /// There is no `Result` here. Rendering can append internal `<error>` text and
    /// record the first deferred error; the enclosing generation must check that
    /// state before returning output. Recovery and legacy nodes require generation's
    /// preflight rejection. No HIR or presentation facts are repaired or validated.
    ///
    /// # Panics
    ///
    /// Out-of-range symbol, type, or index IDs can panic in arena lookups. Recursive
    /// HIR and traversed type/index edges must be acyclic; cycles are not detected.
    pub(super) fn write_expr_prec(
        &self,
        expr: &HirExpression,
        parent_prec: u8,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let env = EmitEnv { names, surface };
        self.write_expr_prec_env(expr, parent_prec, &env, writer);
    }

    /// Append an expression with no surrounding precedence constraint.
    ///
    /// This is the block/statement/argument entry point for `write_expr_prec`;
    /// it inherits that writer's coherent-input and deferred-error contract and
    /// does not itself add a newline, terminator, or trailing trivia.
    pub(super) fn write_expr(
        &self,
        expr: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec(expr, 0, names, surface, writer);
    }

    /// Internal precedence-aware writer taking [`EmitEnv`].
    pub(super) fn write_expr_prec_env<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        parent_prec: u8,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        // An implicit store conversion is the checker's, not the author's:
        // retaining it would expose a conversion absent from the source.
        if let HirExpressionKind::Conversion {
            implicit: Some(_),
            source,
            ..
        } = &expr.kind
        {
            self.write_expr_prec_env(source, parent_prec, env, writer);
            return;
        }
        // Implicit bounded-to-unbounded widening is likewise not authored syntax.
        if let HirExpressionKind::Widen { operand, .. } = &expr.kind {
            self.write_expr_prec_env(operand, parent_prec, env, writer);
            return;
        }
        if self.write_inferred_constructor_prefix(expr, parent_prec, env, writer) {
            return;
        }
        // An `empty` the checker rewrote into the typed zero prints as the
        // authored literal, not as the `Type {}` it became.
        if self
            .presentation
            .expr_surface
            .has_flag(expr.id, ExprWitnessFlags::EMPTY_DENSE)
        {
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Vacua),
            );
            return;
        }

        let expr_prec = self.expr_precedence(expr);
        let needs_parens = expr_prec <= parent_prec && parent_prec != 0;
        if needs_parens {
            writer.write("(");
        }

        self.write_expr_kind(expr, parent_prec, env, writer);

        if needs_parens {
            writer.write(")");
        }
    }

    /// Whether [`Self::write_expr_prec_env`] will group `expr` under `parent_prec`.
    pub(super) fn operand_needs_parens(&self, expr: &HirExpression, parent_prec: u8) -> bool {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => self.operand_needs_parens(source, parent_prec),
            HirExpressionKind::Widen { operand, .. } => {
                self.operand_needs_parens(operand, parent_prec)
            }
            _ => self.expr_precedence(expr) <= parent_prec && parent_prec != 0,
        }
    }

    /// Internal root-precedence writer taking [`EmitEnv`].
    pub(super) fn write_expr_env<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(expr, 0, env, writer);
    }

    /// Handle an inferred-constructor witness `_ { … }` / `_ [ … ]` before grouping.
    ///
    /// Returns `true` when the entire expression has been written (empty tensor zero
    /// `_ {}` or a rewritten `array ↦ set` conversion); returns `false` after writing
    /// any leading `_ ` prefix so normal expression dispatch continues.
    fn write_inferred_constructor_prefix<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        parent_prec: u8,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        if !self
            .presentation
            .expr_surface
            .has_flag(expr.id, ExprWitnessFlags::INFERRED_CONSTRUCTOR)
        {
            return false;
        }
        let has_ascription_site = || {
            self.presentation
                .authored_type_forms
                .contains_key(&HirTypeSite {
                    owner: HirOwnerRef::Hir(expr.id),
                    slot: HirTypeSlot::AscriptionTarget,
                })
        };
        match &expr.kind {
            HirExpressionKind::MethodCall(..) | HirExpressionKind::Empty => {
                writer.write("_ {}");
                true
            }
            HirExpressionKind::Literal(HirLiteral::JsonValue(_)) => {
                writer.write("_ ");
                false
            }
            // `_ [ … ]` the checker rewrote to an array or tuple: the
            // hole's type form still sits under the node id. A bare
            // `[ … ]` into a tuple cell has no such form and prints bare.
            HirExpressionKind::Array(_) | HirExpressionKind::Tuple(..) if has_ascription_site() => {
                writer.write("_ ");
                false
            }
            // A bracket literal the checker rewrote into the
            // `array ↦ set` conversion: print the authored bracket form —
            // `_ [ … ]` when the hole's type form sits under this node id,
            // the bare `[ … ]` otherwise — never the conversion spelling.
            HirExpressionKind::Conversion { source, .. } => {
                if has_ascription_site() {
                    writer.write("_ ");
                }
                self.write_expr_prec_env(source, parent_prec, env, writer);
                true
            }
            _ => false,
        }
    }

    /// Route each `HirExpressionKind` variant to its dedicated writer.
    fn write_expr_kind<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        parent_prec: u8,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.write_path_expr(*def_id, env, writer),
            HirExpressionKind::Literal(lit) => self.write_literal_expr(expr, lit, env, writer),
            HirExpressionKind::Embed(path) => self.write_insere(*path, env.surface, writer),
            // Handled before the match (transparent); kept total.
            HirExpressionKind::Widen { operand, .. } => {
                self.write_expr_prec_env(operand, parent_prec, env, writer);
            }
            HirExpressionKind::ReadLine => {
                writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Lege));
            }
            HirExpressionKind::Assign(..)
            | HirExpressionKind::Binary(..)
            | HirExpressionKind::Unary(..)
                if let Some((receiver, canonical, argument)) = self.numeric_twin_call(expr) =>
            {
                // Witnessed twin call must reach this arm before ordinary operator spelling.
                self.write_twin_call(receiver, canonical, argument, env, writer);
            }
            HirExpressionKind::Binary(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::Scan { .. }
                if let Some((source, sugar)) = self.axis_sugar_call(expr) =>
            {
                self.write_axis_sugar_call(source, &sugar, env, writer);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if let Some((template_decoded, args)) = self.string_concat_template(expr) {
                    self.write_decoded_text_literal(&template_decoded, writer);
                    self.write_template_actuals(&args, None, env, writer);
                } else {
                    self.write_binary_expr(expr.id, *op, lhs, rhs, env, writer);
                }
            }
            HirExpressionKind::Unary(op, operand) => {
                writer.write(&self.unop_to_faber(*op, env.surface));
                self.write_expr_prec_env(operand, 12, env, writer);
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                self.write_call_expr(callee, type_args, args, env, writer);
            }
            HirExpressionKind::MethodCall(..) => {
                if !self.write_deprecated_read_line(expr, env, writer) {
                    self.write_method_call_expr(expr, env, writer);
                }
            }
            HirExpressionKind::Field(object, name) => {
                self.write_field_expr(object, *name, env, writer);
            }
            HirExpressionKind::Index(object, index) => {
                self.write_index_expr(expr.id, object, index, env, writer);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => self.write_gradient_expr(call, selected_arguments, env, writer),
            HirExpressionKind::OptionalChain(object, chain) => {
                self.write_optional_chain_expr(object, chain, env, writer);
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.write_non_null_expr(object, chain, env, writer);
            }
            HirExpressionKind::Block(..)
                if let Some((receiver, canonical, argument)) = self.hoisted_numeric_twin(expr) =>
            {
                self.write_twin_call(&receiver, canonical, argument.as_ref(), env, writer);
            }
            HirExpressionKind::Block(block) => self.write_block_expr(block, env, writer),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.write_si_expr(
                SiSpec {
                    expr_id: expr.id,
                    cond,
                    then_block,
                    then_catch: then_catch.as_deref(),
                    else_block: else_block.as_ref(),
                },
                env,
                writer,
            ),
            HirExpressionKind::Handled { body, catch } => {
                self.write_handled_expr(body, catch, env, writer);
            }
            HirExpressionKind::Trap(body) => self.write_trap_expr(body, env, writer),
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.write_call_default_expr(body, default, env, writer);
            }
            HirExpressionKind::Match {
                scrutinees,
                arms,
                exhaustive,
            } => self.write_discerne_expr(expr.id, scrutinees, arms, *exhaustive, env, writer),
            HirExpressionKind::PolicyDispatch {
                param,
                arms,
                exhaustive,
                ..
            } => self.write_policy_dispatch_expr(*param, arms, *exhaustive, env, writer),
            HirExpressionKind::PolicyTest {
                param,
                member,
                negated,
                ..
            } => self.write_policy_test_expr(*param, *member, *negated, writer),
            HirExpressionKind::For { .. } => self.write_itera_expr(expr, env, writer),
            HirExpressionKind::ForLockstep { .. } => {
                self.write_itera_lockstep_expr(expr, env, writer);
            }
            HirExpressionKind::ForFields { .. } => self.write_itera_campi_expr(expr, env, writer),
            HirExpressionKind::MapFields { .. } => self.write_mapa_expr(expr, env, writer),
            HirExpressionKind::ForRange { .. } => self.write_itera_range_expr(expr, env, writer),
            HirExpressionKind::Range { .. } => self.write_intervallum_expr(expr, env, writer),
            HirExpressionKind::Marked {
                marker,
                expr: inner,
            } => {
                self.write_arg_marker(*marker, env.surface, writer);
                self.write_expr_prec_env(inner, 12, env, writer);
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                if !self.format_style.is_preserve()
                    && !self.is_lane_protected(expr.id)
                    && let HirExpressionKind::Conversion {
                        implicit: None,
                        source,
                        target: radix_hir::HirConversionTarget::Type(conv_ty),
                        params,
                        recovery,
                        route,
                    } = &rhs.kind
                    && self.can_collapse_conversion_assign(rhs.id, source, params, route.as_ref())
                    && lhs.ty.is_some_and(|lt| {
                        self.types
                            .equals(self.types.peel_access_marker(lt).1, *conv_ty)
                    })
                {
                    self.write_conversio_assign_expr(
                        lhs,
                        source,
                        recovery.as_deref(),
                        params,
                        env,
                        writer,
                    );
                } else {
                    self.write_expr_prec_env(lhs, 1, env, writer);
                    writer.write(" ← ");
                    self.write_expr_prec_env(rhs, 1, env, writer);
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => self.write_conversio_assign_expr(
                target,
                source,
                recovery.as_deref(),
                params,
                env,
                writer,
            ),
            HirExpressionKind::Array(elements) => self.write_array_expr(elements, env, writer),
            HirExpressionKind::Empty => writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Vacua),
            ),
            HirExpressionKind::Struct(def_id, fields) => {
                self.write_struct_expr(*def_id, fields, env, writer);
            }
            HirExpressionKind::Tuple(items, type_args) => {
                self.write_tuple_expr(expr, items, type_args.as_deref(), env, writer);
            }
            HirExpressionKind::FormatCall(template, args) => {
                self.write_scriptum_expr(expr.id, *template, args, env, writer);
            }
            HirExpressionKind::Assert(cond, message) => {
                self.write_adfirma_expr(cond, message.as_deref(), env, writer);
            }
            HirExpressionKind::Panic(value) => {
                writer.write(env.surface.keyword(TokenKind::Mori));
                writer.write(" ");
                self.write_expr_env(value, env, writer);
            }
            HirExpressionKind::Throw(value) => {
                writer.write(env.surface.keyword(TokenKind::Iace));
                writer.write(" ");
                self.write_expr_env(value, env, writer);
            }
            HirExpressionKind::Closure(params, ret, err, body) => self.write_clausura_expr(
                ClausuraSpec {
                    expr,
                    params,
                    ret: *ret,
                    err: *err,
                    body,
                },
                env,
                writer,
            ),
            HirExpressionKind::LegacySuspend(_) => self.write_legacy_cede_error(writer),
            HirExpressionKind::Yield(inner) => {
                writer.write(env.surface.keyword(TokenKind::Cede));
                writer.write(" ");
                self.write_expr_env(inner, env, writer);
            }
            HirExpressionKind::ReturnAwait(inner) => {
                writer.write(
                    env.surface
                        .contextual_keyword(radix_lexer::KeywordId::Redde),
                );
                writer.write(" ");
                writer.write(
                    env.surface
                        .contextual_keyword(radix_lexer::KeywordId::Exspecta),
                );
                writer.write(" ");
                self.write_expr_prec_env(inner, 13, env, writer);
            }
            HirExpressionKind::Await(inner) => {
                writer.write(
                    env.surface
                        .contextual_keyword(radix_lexer::KeywordId::Exspecta),
                );
                writer.write(" ");
                self.write_expr_prec_env(inner, 13, env, writer);
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } if self.is_typed_zero_register(expr.id, source, *target)
                || matches!(source.kind, HirExpressionKind::Empty)
                    && matches!(self.types.get(*target), radix_types::Type::Heap { .. }) =>
            {
                self.write_typed_zero(expr.id, *target, env, writer);
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => self.write_verte_expr(
                VerteSpec {
                    owner: expr.id,
                    source,
                    target: *target,
                    entries: entries.as_deref(),
                },
                env,
                writer,
            ),
            HirExpressionKind::Conversion {
                source,
                target,
                params,
                recovery,
                ..
            } => self.write_conversio_expr(
                ConversioSpec {
                    owner: expr.id,
                    source,
                    target,
                    params,
                    recovery: recovery.as_deref(),
                },
                env,
                writer,
            ),
            HirExpressionKind::Ref(kind, inner) => {
                let token = match kind {
                    radix_hir::HirRefKind::Shared => TokenKind::De,
                    radix_hir::HirRefKind::Mutable => TokenKind::In,
                };
                writer.write(env.surface.keyword(token));
                writer.write(" ");
                self.write_expr_prec_env(inner, 12, env, writer);
            }
            HirExpressionKind::Deref(inner) => {
                writer.write("*");
                self.write_expr_prec_env(inner, 12, env, writer);
            }
            HirExpressionKind::Route { route, opener } => {
                let display_route = self
                    .presentation
                    .expr_surface
                    .route_text(expr.id)
                    .unwrap_or(*route);
                let is_open = self
                    .presentation
                    .expr_surface
                    .has_flag(expr.id, ExprWitnessFlags::GLYPH);
                self.write_ad_expr(is_open, display_route, opener.as_deref(), env, writer);
            }
            HirExpressionKind::TypeCheck {
                positive,
                expr: operand,
                ty,
                ..
            } => self.write_type_check_expr(
                TypeCheckSpec {
                    owner: expr.id,
                    positive: *positive,
                    operand,
                    ty: *ty,
                },
                env,
                writer,
            ),
            // Keep the compile-time evaluation marker, not just its body expression.
            HirExpressionKind::Comptime(inner) => {
                writer.write(env.surface.keyword(TokenKind::Praefixum));
                writer.write(" ");
                self.write_expr_env(inner, env, writer);
            }
            HirExpressionKind::Reduction { .. } => self.write_reduction_expr(expr, env, writer),
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                levels,
                nest,
                ..
            } => self.write_carried_reduce_expr(
                CarriedReduceSpec {
                    init,
                    carry: *carry,
                    levels: *levels,
                    nest,
                },
                env,
                writer,
            ),
            HirExpressionKind::Scan { .. } => self.write_scan_expr(expr, env, writer),
            HirExpressionKind::Sort { .. } => self.write_sort_expr(expr, env, writer),
            HirExpressionKind::SortKeys { .. } => self.write_sort_keys_expr(expr, env, writer),
            HirExpressionKind::CopyInto { target, value } => {
                if !self.write_deprecated_output(expr, target, value, env, writer) {
                    // `target ⇇ value` — locale-invariant operator between assignment and ternary.
                    self.write_expr_prec_env(target, 2, env, writer);
                    writer.write(" ⇇ ");
                    self.write_expr_prec_env(value, 3, env, writer);
                }
            }
            HirExpressionKind::Format { value, spec } => {
                // `value ¶ "spec"`: the glyph is locale-invariant, and its
                // value binds tighter than the format tier.
                self.write_expr_prec_env(value, 5, env, writer);
                writer.write(" ¶ ");
                self.write_text_literal(*spec, writer);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                if !self.write_deprecated_output(expr, sink, item, env, writer) {
                    // `sink ⇇ item` — the one into-operator, written with the same
                    // glyph as copy-into; both operands are complete ternaries.
                    self.write_expr_prec_env(sink, 2, env, writer);
                    writer.write(" ⇇ ");
                    self.write_expr_prec_env(item, 3, env, writer);
                }
            }
            HirExpressionKind::CarriedReduction { .. } => {
                self.record_type_emission_error(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("faber"),
                );
            }
            HirExpressionKind::ShapedConversion(conversion) => {
                self.write_expr_prec_env(&conversion.source, 10, env, writer);
                writer.write(" ↠ ");
                self.write_conversion_target_tail(
                    expr.id,
                    &radix_hir::HirConversionTarget::Type(conversion.target_element),
                    &conversion.params,
                    conversion.recovery.as_deref(),
                    env,
                    writer,
                );
            }
            HirExpressionKind::ShapedConversionAssign(assignment) => {
                self.write_expr_prec_env(&assignment.target, 1, env, writer);
                self.write_shaped_assignment_tail(assignment, env.names, env.surface, writer);
            }
            HirExpressionKind::ShapedCompare(compare) => {
                let emit_glyph = !self.format_style.is_preserve()
                    || self
                        .presentation
                        .expr_surface
                        .has_flag(expr.id, ExprWitnessFlags::GLYPH)
                    || matches!(
                        compare.operands,
                        radix_types::shaped_compare::ShapedCompareOperands::ScalarShape { .. }
                    );
                if emit_glyph {
                    // Comparison tier (prec 5), left-associative with `≺`/`≻`/`≼`/`≽`.
                    self.write_expr_prec_env(compare.operands.left(), 4, env, writer);
                    let glyph = match compare.op {
                        radix_types::shaped_compare::ShapedCompareOp::Below => " ⊏ ",
                        radix_types::shaped_compare::ShapedCompareOp::BelowEq => " ⊑ ",
                        radix_types::shaped_compare::ShapedCompareOp::Above => " ⊐ ",
                        radix_types::shaped_compare::ShapedCompareOp::AboveEq => " ⊒ ",
                    };
                    writer.write(glyph);
                    self.write_expr_prec_env(compare.operands.right(), 5, env, writer);
                } else {
                    self.write_expr_prec_env(compare.operands.left(), 13, env, writer);
                    writer.write(".");
                    let canonical = compare.op.name();
                    let localized = env.surface.intrinsic_surface(canonical);
                    writer.write(localized.as_deref().unwrap_or(canonical));
                    writer.write("(");
                    self.write_expr_env(compare.operands.right(), env, writer);
                    writer.write(")");
                }
            }
            HirExpressionKind::PointConstruct { space, fields, .. } => {
                let inferred = self
                    .presentation
                    .expr_surface
                    .has_flag(expr.id, ExprWitnessFlags::INFERRED_CONSTRUCTOR);
                if inferred {
                    writer.write("_");
                } else {
                    writer.write(
                        env.surface
                            .contextual_keyword(radix_lexer::KeywordId::Punctum),
                    );
                    writer.write("<");
                    self.write_space_expr(space, env.names, env.surface, writer);
                    writer.write(">");
                }
                self.write_braced_constructor_entries(fields, env, writer);
            }
            HirExpressionKind::SpaceSpecialize { space } => {
                self.write_space_expr(space, env.names, env.surface, writer);
            }
            HirExpressionKind::Error => writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Nulla),
            ),
        }
    }

    /// Emit a resolved `Path` expression, restoring `ego` and authored variant spellings.
    fn write_path_expr<S: KeywordSurface>(
        &self,
        def_id: DefId,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some((_, index)) = self.types.assoc_size_value_indices.get(&def_id) {
            writer.write(env.surface.keyword(TokenKind::Magnitudo));
            writer.write(" ");
            writer.write(&self.format_figura_term(*index, env.surface));
            return;
        }
        if self.module_defs.is_self(def_id) {
            // A `Path` to a struct/enum def in value position can only
            // come from `ego` (self): a bare type name is not a value.
            // Print the localized self keyword instead of the type name.
            writer.write(env.surface.keyword(TokenKind::Ego));
            return;
        }
        if self.module_defs.is_variant(def_id)
            || self
                .presentation
                .decls
                .authored_variant_spellings
                .contains_key(&def_id)
            || self
                .module_defs
                .qualified_local_variants
                .contains_key(&def_id)
        {
            // Lowering keeps only the resolved variant `DefId`; use the
            // captured source path when present, the necessary union qualifier
            // when ambiguous, or the bare imported variant name when authored bare.
            writer.write(&self.resolve_variant_spelling_for(def_id, false, env.names, env.surface));
            return;
        }
        writer.write(&self.name_for_def_imported(def_id, env.names));
    }

    /// Whether `def_id` is the hidden deprecated-I/O console namespace.
    ///
    /// Deprecated output forms lower through this compiler-only module, which
    /// has no authored binding a reader could write; an authored console
    /// import binds its own name instead, so its sinks keep the sink spelling.
    fn is_deprecated_console_def(&self, def_id: DefId) -> bool {
        self.imported_library
            .module_bindings
            .get(&def_id)
            .is_some_and(|sym| {
                self.interner.resolve(*sym) == radix_types::DEPRECATED_IO_CONSOLE_NAMESPACE
            })
    }

    /// Spell a deprecated output sink with its authored keyword (`print`/`write`/
    /// `warn`/`debug` and their localizations) instead of the hidden console sink.
    ///
    /// Lowering rewrites each output statement to a sink write whose item is a
    /// format call with one `§` slot per argument; the channel and trailing
    /// newline select the keyword, and the debug witness mark separates the
    /// two stderr forms. Returns `false` (writing nothing) for any shape that
    /// is not exactly that rewrite, so authored console sinks print normally.
    fn write_deprecated_output<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        sink: &HirExpression,
        item: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        let HirExpressionKind::Field(receiver, member) = &sink.kind else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = &receiver.kind else {
            return false;
        };
        if !self.is_deprecated_console_def(*def_id) {
            return false;
        }
        let HirExpressionKind::FormatCall(template, args) = &item.kind else {
            return false;
        };
        let template_text = self.interner.resolve(*template);
        let (slots, newline) = match template_text.strip_suffix('\n') {
            Some(head) => (head, true),
            None => (template_text, false),
        };
        let slot_count = if slots.is_empty() {
            0
        } else {
            let parts: Vec<&str> = slots.split(' ').collect();
            if parts.iter().any(|part| *part != "§") {
                return false;
            }
            parts.len()
        };
        if slot_count != args.len() {
            return false;
        }
        let keyword = match (self.interner.resolve(*member), newline) {
            ("out", true) => TokenKind::Nota,
            ("out", false) => TokenKind::Scribe,
            ("err", true)
                if self
                    .presentation
                    .expr_surface
                    .has_flag(expr.id, ExprWitnessFlags::DEPRECATED_DEBUG_OUTPUT) =>
            {
                TokenKind::Vide
            }
            ("err", true) => TokenKind::Mone,
            _ => return false,
        };
        writer.write(env.surface.keyword(keyword));
        for (index, arg) in args.iter().enumerate() {
            writer.write(if index == 0 { " " } else { ", " });
            // Grouped multi-argument output wraps each argument in its own
            // one-slot format call at checking time; the keyword form takes
            // the arguments themselves.
            let mut arg = arg;
            while let HirExpressionKind::FormatCall(wrapped_template, wrapped_args) = &arg.kind
                && wrapped_args.len() == 1
                && self.interner.resolve(*wrapped_template) == "§"
            {
                arg = &wrapped_args[0];
            }
            self.write_expr_env(arg, env, writer);
        }
        true
    }

    /// Spell a deprecated `read line` call with its authored keywords.
    ///
    /// The unshadowed line read lowers to a `read_line` method call on the
    /// hidden console namespace, which has no writable spelling; the keyword
    /// pair is. Returns `false` (writing nothing) for any other method call.
    fn write_deprecated_read_line<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) = &expr.kind
        else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = &receiver.kind else {
            return false;
        };
        if !self.is_deprecated_console_def(*def_id)
            || self.interner.resolve(*name) != "read_line"
            || !type_args.is_empty()
            || !args.is_empty()
            || conversion.is_some()
        {
            return false;
        }
        writer.write(env.surface.keyword(TokenKind::Lege));
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Lineam));
        true
    }

    /// Emit a literal expression, recovering folded `insere` embeds, authored `π`,
    /// and authored non-plain integer spellings (`0x…`, `0b…`, `0o…`, `_`).
    fn write_literal_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        lit: &HirLiteral,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some(path) = self.presentation.expr_surface.insere_path(expr.id) {
            // A folded build-time embed must retain its authored path, not its payload.
            self.write_insere(path, env.surface, writer);
            return;
        }
        if let Some(sym) = self.presentation.expr_surface.int_literal_text(expr.id) {
            let text = self.interner.resolve(sym);
            let matches_value = match lit {
                HirLiteral::Int(value) => Self::parse_authored_u64(text) == Some(*value),
                HirLiteral::BigInt(digits) => radix_types::big_literal::parse_big_literal(text)
                    .is_some_and(|parsed| parsed.to_string() == digits.as_ref()),
                _ => false,
            };
            if matches_value {
                writer.write(text);
                return;
            }
        }
        if let HirLiteral::FloatText { text, .. } = lit
            && self
                .presentation
                .expr_surface
                .has_flag(expr.id, ExprWitnessFlags::GLYPH)
            && let Some(atom) = [radix_lexer::MathAtom::Pi]
                .into_iter()
                .find(|atom| atom.digits() == self.interner.resolve(*text))
        {
            // Authored `π`: lowering gave it the atom's digits and
            // recorded the node id; the glyph is the authored surface.
            writer.write(&atom.glyph().to_string());
            return;
        }
        self.write_literal(lit, env.surface, writer);
    }

    /// Parse an authored integer spelling (`0x…`, `0b…`, `0o…`, or `_`-separated decimal)
    /// to verify that a presentation spelling still matches the HIR literal's numeric value.
    pub(super) fn parse_authored_u64(text: &str) -> Option<u64> {
        let (radix, body) =
            if let Some(rest) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                (16, rest)
            } else if let Some(rest) = text.strip_prefix("0b").or_else(|| text.strip_prefix("0B")) {
                (2, rest)
            } else if let Some(rest) = text.strip_prefix("0o").or_else(|| text.strip_prefix("0O")) {
                (8, rest)
            } else {
                (10, text)
            };
        let clean: String = body.chars().filter(|&c| c != '_').collect();
        u64::from_str_radix(&clean, radix).ok()
    }

    /// Emit an infix binary expression with associativity and `coalesce each` recovery.
    fn write_binary_expr<S: KeywordSurface>(
        &self,
        expr_id: HirId,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let op_prec = self.binop_precedence(op);
        // Left operands of left-associative tiers re-parse identically
        // without parens (`a + b + c`); the parenthesized form after a
        // statement-head callee (`scribe (a + b) + c`) is call syntax.
        let lhs_prec = if self.binary_child_needs_clarity_parens(op, lhs) {
            u8::MAX
        } else if binop_left_associative(op) {
            op_prec.saturating_sub(1)
        } else {
            op_prec
        };
        let rhs_prec = if self.binary_child_needs_clarity_parens(op, rhs) {
            u8::MAX
        } else {
            op_prec
        };
        // A following logical AND is reserved for reduction sources.
        // Keep the result grouped, even when the reduction has no body.
        if op == HirBinOp::And
            && matches!(lhs.kind, HirExpressionKind::Reduction { .. })
            && self.axis_sugar_call(lhs).is_none()
        {
            writer.write("(");
            self.write_expr_env(lhs, env, writer);
            writer.write(")");
        } else {
            self.write_expr_prec_env(lhs, lhs_prec, env, writer);
        }
        writer.write(" ");
        writer.write(&self.binop_to_faber(op, env.surface));
        // An authored `coalesce each` / `⁇ each` keeps its modifier.
        if op == HirBinOp::Coalesce
            && self
                .presentation
                .expr_surface
                .has_flag(expr_id, ExprWitnessFlags::COALESCE_EACH)
        {
            writer.write(" ");
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Singula),
            );
        }
        writer.write(" ");
        self.write_expr_prec_env(rhs, rhs_prec, env, writer);
    }

    /// Whether a binary operand should stay parenthesized for human readability even when the
    /// parser's raw precedence table would bind it the same way without parens.
    ///
    /// Covers notoriously error-prone combinations:
    /// - bitwise/shift (`∧`, `∨`, `⊻`, `⇐`, `⇒`) mixed with other bitwise/shift ops, arithmetic,
    ///   coalesce, or explicit conversions (`↦`);
    /// - `coalesce` inside arithmetic (Faber binds `coalesce` tighter than `*`/`+`, opposite JS/TS);
    /// - `%` mixed with `*`/`/`/`÷`;
    /// - `and` nested inside `or`.
    fn binary_child_needs_clarity_parens(
        &self,
        parent_op: HirBinOp,
        mut child: &HirExpression,
    ) -> bool {
        loop {
            match &child.kind {
                HirExpressionKind::Conversion {
                    implicit: Some(_),
                    source,
                    ..
                } => child = source,
                HirExpressionKind::Widen { operand, .. } => child = operand,
                _ => break,
            }
        }
        if self.numeric_twin_call(child).is_some() || self.axis_sugar_call(child).is_some() {
            return false;
        }
        let parent_is_bit_or_shift = matches!(
            parent_op,
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor | HirBinOp::Shl | HirBinOp::Shr
        );
        let parent_is_arith = matches!(
            parent_op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod
        );
        match &child.kind {
            HirExpressionKind::Binary(child_op, _, _) => {
                let child_is_bit_or_shift = matches!(
                    child_op,
                    HirBinOp::BitAnd
                        | HirBinOp::BitOr
                        | HirBinOp::BitXor
                        | HirBinOp::Shl
                        | HirBinOp::Shr
                );
                let child_is_arith = matches!(
                    child_op,
                    HirBinOp::Add
                        | HirBinOp::Sub
                        | HirBinOp::Mul
                        | HirBinOp::Div
                        | HirBinOp::TrueDiv
                        | HirBinOp::Mod
                );
                if parent_is_bit_or_shift {
                    return (child_is_bit_or_shift && *child_op != parent_op)
                        || child_is_arith
                        || *child_op == HirBinOp::Coalesce;
                }
                if parent_is_arith && *child_op == HirBinOp::Coalesce {
                    return true;
                }
                if matches!(parent_op, HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv)
                    && *child_op == HirBinOp::Mod
                {
                    return true;
                }
                if parent_op == HirBinOp::Mod
                    && matches!(child_op, HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv)
                {
                    return true;
                }
                if parent_op == HirBinOp::Or && *child_op == HirBinOp::And {
                    return true;
                }
                false
            }
            HirExpressionKind::Conversion { implicit: None, .. } => parent_is_bit_or_shift,
            _ => false,
        }
    }

    /// Emit a gradient application `call ∇ [selectors...]`.
    fn write_gradient_expr<S: KeywordSurface>(
        &self,
        call: &HirExpression,
        selected_arguments: &[HirExpression],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(call, 12, env, writer);
        writer.write(" ∇");
        if selected_arguments.is_empty() {
            return;
        }
        writer.write(" [");
        for (index, selector) in selected_arguments.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            self.write_expr_env(selector, env, writer);
        }
        writer.write("]");
    }

    /// Emit a conversion-directed assignment `target ↤ source [via HINT] [⊥ recovery]`.
    fn write_conversio_assign_expr<S: KeywordSurface>(
        &self,
        target: &HirExpression,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        params: &[Symbol],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        // Conversion-directed assignment: re-emit the exact `↤`
        // spelling (never `←` or `↦`). The `⊥` default is
        // `inlineDefault := '⊥' unary`, so the default operand is
        // written at unary precedence to keep parens that let it
        // reparse attached to this `↤` (the nearest in a chain).
        self.write_expr_prec_env(target, 1, env, writer);
        writer.write(" ↤ ");
        self.write_conversion_assign_source_env(source, params, recovery.is_some(), env, writer);
        self.write_conversion_assign_via(params, env.surface, writer);
        if let Some(recovery) = recovery {
            writer.write(" ⊥ ");
            self.write_expr_prec_env(recovery, 11, env, writer);
        }
    }
}

#[cfg(test)]
mod mod_test;
