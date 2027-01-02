//! Constructor, ascription (`Verte`), `forma` capture, literal-composite, and conversion emission.
//!
//! Covers `Verte`, typed zeros, `Struct`, `Tuple`, `Array`, `Scriptum`, `Conversio`,
//! conversion-hint formatting (`write_conversion_assign_via`), and `TypeCheck`.

use super::EmitEnv;
use crate::state::ExprWitnessFlags;
use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirArrayElement, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirObjectField, HirObjectKey, HirOwnerRef, HirTemplateHoles, HirTypeSite,
    HirTypeSlot,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::{Primitive, Type, TypeId};

/// Borrowed payload of a `Verte` ascription or constructor expression.
#[derive(Clone, Copy)]
pub(super) struct VerteSpec<'a> {
    pub(super) owner: HirId,
    pub(super) source: &'a HirExpression,
    pub(super) target: TypeId,
    pub(super) entries: Option<&'a [HirObjectField]>,
}

/// Borrowed payload of an explicit `Conversio` expression.
#[derive(Clone, Copy)]
pub(super) struct ConversioSpec<'a> {
    pub(super) owner: HirId,
    pub(super) source: &'a HirExpression,
    pub(super) target: &'a HirConversionTarget,
    pub(super) params: &'a [Symbol],
    pub(super) recovery: Option<&'a HirExpression>,
}

/// Borrowed payload of a `TypeCheck` expression (`operand [non] est target`).
#[derive(Clone, Copy)]
pub(super) struct TypeCheckSpec<'a> {
    pub(super) owner: HirId,
    pub(super) positive: bool,
    pub(super) operand: &'a HirExpression,
    pub(super) ty: TypeId,
}

/// Parsed fields of a recognized backtick template capture.
struct TemplateCapture<'a> {
    template: Symbol,
    params: Option<Vec<&'a HirExpression>>,
}

impl crate::FaberCodegen<'_> {
    /// Write the ` via HINT` clause of a `↤` conversion-directed assignment.
    ///
    /// The clause sits after the source and before the `⊥` default, the same
    /// single-hint slot a `↦ T via HINT` conversion prints. An empty slice emits
    /// nothing; only the first hint is used, relying on the parser's single-hint
    /// contract rather than diagnosing extra entries here.
    pub(crate) fn write_conversion_assign_via(
        &self,
        params: &[Symbol],
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(hint) = params.first() {
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Via));
            writer.write(" ");
            writer.write(&self.conversion_hint_spelling(*hint, surface));
        }
    }

    /// Whether emitting `expr` directly before a `⊥` inline default (with no
    /// intervening `via` clause) would let the parser attach `⊥` to `expr`
    /// instead of to the enclosing `↤` / `↞` conversion assignment.
    ///
    /// The parser attaches a trailing `⊥` at the postfix tier to any call
    /// expression (`parse_call_default`) and to any un-defaulted conversion or
    /// conversion assignment. Walking the rightmost sub-expression handles
    /// compound operands whose trailing token is such an expression.
    pub(crate) fn expr_absorbs_trailing_uptack(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::FormatCall(..)
            | HirExpressionKind::Route { .. }
            | HirExpressionKind::Conversion {
                recovery: None,
                implicit: None,
                ..
            }
            | HirExpressionKind::ConversionAssign { recovery: None, .. } => true,
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => Self::expr_absorbs_trailing_uptack(source),
            HirExpressionKind::Conversion {
                recovery: Some(rec),
                ..
            }
            | HirExpressionKind::ConversionAssign {
                recovery: Some(rec),
                ..
            }
            | HirExpressionKind::CallDefault { default: rec, .. } => {
                Self::expr_absorbs_trailing_uptack(rec)
            }
            HirExpressionKind::ShapedConversion(conversion) => conversion
                .recovery
                .as_deref()
                .is_none_or(Self::expr_absorbs_trailing_uptack),
            HirExpressionKind::ShapedConversionAssign(assign) => assign
                .recovery
                .as_deref()
                .is_none_or(Self::expr_absorbs_trailing_uptack),
            HirExpressionKind::Range { end, step, .. } => {
                Self::expr_absorbs_trailing_uptack(step.as_deref().unwrap_or(end))
            }
            HirExpressionKind::Closure(_, _, _, body) => {
                !matches!(body.kind, HirExpressionKind::Block(_))
                    && Self::expr_absorbs_trailing_uptack(body)
            }
            HirExpressionKind::If {
                else_block: Some(else_block),
                ..
            } if else_block.statements.is_empty() => else_block
                .expr
                .as_deref()
                .is_some_and(Self::expr_absorbs_trailing_uptack),
            HirExpressionKind::Widen { operand: inner, .. }
            | HirExpressionKind::Binary(_, _, inner)
            | HirExpressionKind::Assign(_, inner)
            | HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Marked { expr: inner, .. }
            | HirExpressionKind::Comptime(inner)
            | HirExpressionKind::Await(inner)
            | HirExpressionKind::Yield(inner)
            | HirExpressionKind::ReturnAwait(inner)
            | HirExpressionKind::LegacySuspend(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::CopyInto { value: inner, .. }
            | HirExpressionKind::SinkInto { item: inner, .. } => {
                Self::expr_absorbs_trailing_uptack(inner)
            }
            _ => false,
        }
    }

    /// Emit the source operand of a `↤` / `↞` conversion assignment, parenthesizing
    /// it when a directly following `⊥` default would otherwise bind to `source`.
    pub(super) fn write_conversion_assign_source_env<S: KeywordSurface>(
        &self,
        source: &HirExpression,
        params: &[Symbol],
        has_recovery: bool,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let needs_parens = has_recovery
            && params.is_empty()
            && (Self::expr_absorbs_trailing_uptack(source)
                || self.string_concat_template(source).is_some());
        if needs_parens {
            writer.write("(");
            self.write_expr_prec_env(source, 1, env, writer);
            writer.write(")");
        } else {
            self.write_expr_prec_env(source, 1, env, writer);
        }
    }

    /// Non-env wrapper around [`Self::write_conversion_assign_source_env`].
    pub(crate) fn write_conversion_assign_source<S: KeywordSurface>(
        &self,
        source: &HirExpression,
        params: &[Symbol],
        has_recovery: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &S,
        writer: &mut CodeWriter,
    ) {
        let needs_parens = has_recovery
            && params.is_empty()
            && (Self::expr_absorbs_trailing_uptack(source)
                || self.string_concat_template(source).is_some());
        if needs_parens {
            writer.write("(");
            self.write_expr_prec(source, 1, names, surface, writer);
            writer.write(")");
        } else {
            self.write_expr_prec(source, 1, names, surface, writer);
        }
    }

    /// Emit the shared tail of a shaped assignment expression or initializer.
    pub(crate) fn write_shaped_assignment_tail<S: KeywordSurface>(
        &self,
        assignment: &radix_hir::HirShapedConversionAssign,
        names: &FxHashMap<DefId, Symbol>,
        surface: &S,
        writer: &mut CodeWriter,
    ) {
        writer.write(" ↞ ");
        self.write_conversion_assign_source(
            &assignment.source,
            &assignment.params,
            assignment.recovery.is_some(),
            names,
            surface,
            writer,
        );
        self.write_conversion_assign_via(&assignment.params, surface, writer);
        if let Some(recovery) = &assignment.recovery {
            writer.write(" ⊥ ");
            self.write_expr_prec(recovery, 11, names, surface, writer);
        }
    }

    /// Localize a conversion policy hint key when recognized, unwrap marked
    /// policy parameters to their authored word, else keep the interned text.
    pub(super) fn conversion_hint_spelling(
        &self,
        hint: Symbol,
        surface: &impl KeywordSurface,
    ) -> String {
        let hint_text = self.symbol_to_string(hint);
        if let Some(operand) = radix_types::parse_explicit_policy(&hint_text) {
            return operand.to_owned();
        }
        radix_syntax::ConversionPolicy::from_key(&hint_text).map_or(hint_text, |policy| {
            surface.contextual_keyword(policy.keyword_id()).to_owned()
        })
    }

    /// Emit an array literal `[elem, sparge rest, _]`.
    pub(super) fn write_array_expr<S: KeywordSurface>(
        &self,
        elements: &[HirArrayElement],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write("[");
        for (idx, elem) in elements.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            match elem {
                HirArrayElement::Expr(expr) => self.write_expr_env(expr, env, writer),
                HirArrayElement::Spread(expr) => {
                    let operand = if let HirExpressionKind::Marked {
                        marker,
                        expr: inner,
                    } = &expr.kind
                    {
                        self.write_arg_marker(*marker, env.surface, writer);
                        inner.as_ref()
                    } else {
                        expr
                    };
                    writer.write(env.surface.keyword(TokenKind::Sparge));
                    writer.write(" ");
                    self.write_expr_env(operand, env, writer);
                }
                HirArrayElement::Infer(_) => writer.write("_"),
            }
        }
        writer.write("]");
    }

    /// Emit a struct literal `Name { field ← value, ... }`.
    pub(super) fn write_struct_expr<S: KeywordSurface>(
        &self,
        def_id: DefId,
        fields: &[(Symbol, HirExpression)],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let name = self.name_for_def_imported(def_id, env.names);
        writer.write(&name);
        if fields.is_empty() {
            writer.write(" {}");
            return;
        }
        writer.write(" { ");
        for (idx, (field_name, value)) in fields.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(&self.symbol_to_string(*field_name));
            self.write_runtime_field_value(value, env.names, env.surface, writer);
        }
        writer.write(" }");
    }

    /// Emit a tuple literal, restoring its `iuncta<A, B>` type head unless inferred.
    pub(super) fn write_tuple_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        items: &[HirExpression],
        type_args: Option<&[TypeId]>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let prefix_tys: Vec<TypeId> = match type_args {
            Some(args) => args.to_vec(),
            // A checker-built tuple (`_ [ … ]` or a bare `[ … ]` at a tuple cell) stays headless.
            None if self
                .presentation
                .expr_surface
                .has_flag(expr.id, ExprWitnessFlags::INFERRED_CONSTRUCTOR) =>
            {
                Vec::new()
            }
            None => match expr.ty.map(|ty| self.types.get(ty)) {
                Some(Type::Tuple(elems)) => elems.clone(),
                _ => Vec::new(),
            },
        };
        if !prefix_tys.is_empty() {
            self.write_tuple_type_head(expr.id, &prefix_tys, env, writer);
        }
        writer.write("[");
        for (idx, item) in items.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            self.write_expr_env(item, env, writer);
        }
        writer.write("]");
    }

    /// Emit `iuncta<label: Type, ...> ` before a tuple bracket literal.
    fn write_tuple_type_head<S: KeywordSurface>(
        &self,
        expr_id: HirId,
        prefix_tys: &[TypeId],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Iuncta),
        );
        writer.write("<");
        for (idx, ty) in prefix_tys.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            let site = HirTypeSite {
                owner: HirOwnerRef::Hir(expr_id),
                slot: HirTypeSlot::TupleTypeArgument(
                    self.slot_ordinal(idx, "tuple argument count"),
                ),
            };
            let rendered = self.render_type_at(&site, *ty, env.names, env.surface);
            if let Some(label) = self.authored_element_label(&site) {
                writer.write(&self.symbol_to_string(label));
                writer.write(": ");
            }
            writer.write(&rendered);
        }
        writer.write("> ");
    }

    /// Rewrite an eligible `string` `+` concatenation chain (3+ operands with at
    /// least one foldable string literal and at least one remaining argument) into
    /// a `"…§…"(args)` template under `Canonical`, `Compact`, and `Common` styles.
    ///
    /// `Preserve` always returns `None` so authored `+` chains stay untouched.
    pub(crate) fn string_concat_template<'a>(
        &self,
        expr: &'a HirExpression,
    ) -> Option<(String, Vec<&'a HirExpression>)> {
        if self.format_style.is_preserve() {
            return None;
        }
        if !self.is_string_add_expr(expr) {
            return None;
        }
        let mut operands = Vec::new();
        self.collect_string_add_operands(expr, &mut operands);
        if operands.len() < 3 {
            return None;
        }
        let mut body = String::new();
        let mut args = Vec::new();
        let mut folded_literals = 0usize;
        for operand in operands {
            if let HirExpressionKind::Literal(HirLiteral::String(sym)) = &operand.kind {
                let decoded =
                    radix_lexer::string_literal::decode_textus_literal(self.interner.resolve(*sym));
                let safe_after_hole = !body.ends_with('§')
                    || !decoded.starts_with(|c: char| c == '{' || c.is_ascii_digit());
                if !decoded.contains('§') && safe_after_hole {
                    body.push_str(&decoded);
                    folded_literals += 1;
                    continue;
                }
            }
            body.push('§');
            args.push(operand);
        }
        if folded_literals == 0 || args.is_empty() {
            return None;
        }
        Some((body, args))
    }

    fn is_string_add_expr(&self, expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Binary(radix_hir::HirBinOp::Add, _, _)
        ) && expr.ty.is_some_and(|ty| {
            let mut current = self.types.peel_access_marker(ty).1;
            for _ in 0..16 {
                match self.types.get(current) {
                    radix_types::Type::Alias(_, inner) => current = *inner,
                    radix_types::Type::Primitive(radix_types::Primitive::String) => {
                        return true;
                    }
                    _ => return false,
                }
            }
            false
        })
    }

    fn collect_string_add_operands<'a>(
        &self,
        expr: &'a HirExpression,
        out: &mut Vec<&'a HirExpression>,
    ) {
        if self.is_string_add_expr(expr)
            && let HirExpressionKind::Binary(radix_hir::HirBinOp::Add, lhs, rhs) = &expr.kind
        {
            self.collect_string_add_operands(lhs, out);
            self.collect_string_add_operands(rhs, out);
        } else {
            out.push(expr);
        }
    }

    /// Emit a `Scriptum` template application in postfix sugar or canonical keyword form.
    pub(super) fn write_scriptum_expr<S: KeywordSurface>(
        &self,
        expr_id: HirId,
        template: Symbol,
        args: &[HirExpression],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let authored = self.presentation.expr_surface.template_holes(expr_id);
        let template = authored.map_or(template, |holes| holes.template);
        if !self.format_style.is_preserve() || env.surface.preserve_template_application_sugar() {
            self.write_text_literal(template, writer);
            let refs: Vec<&HirExpression> = args.iter().collect();
            self.write_template_actuals(&refs, authored, env, writer);
            return;
        }
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Scriptum),
        );
        writer.write("(");
        self.write_text_literal(template, writer);
        for arg in args {
            writer.write(", ");
            self.write_expr_env(arg, env, writer);
        }
        writer.write(")");
    }

    /// Whether a `Conversion` expression is a direct-return `call '<route>'`
    /// expression (whose HIR wraps `Route` in a `Conversion` carrying
    /// `ExprWitnessFlags::GLYPH`) rather than an explicit `↦` conversion.
    pub(crate) fn is_direct_return_route_conversion(
        &self,
        owner: HirId,
        source: &HirExpression,
        params: &[Symbol],
    ) -> bool {
        params.is_empty()
            && matches!(source.kind, HirExpressionKind::Route { .. })
            && self
                .presentation
                .expr_surface
                .has_flag(owner, crate::state::ExprWitnessFlags::GLYPH)
    }

    /// Whether an explicit `Conversion` node may collapse from `← e ↦ T` to `↤ e`
    /// in non-preserve formatting styles.
    ///
    /// Rejects lane-protected expressions (threaded bodies and pure AIR functions),
    /// direct-return route conversions, inferred constructors (which were never
    /// authored `↦` conversions and need the target's element type), and enum
    /// conversion routes (`E1355` rejects `↤` for `HirConversionRoute::Enum`).
    pub(crate) fn can_collapse_conversion_assign(
        &self,
        conv_id: HirId,
        source: &HirExpression,
        params: &[Symbol],
        route: Option<&radix_hir::HirConversionRoute>,
    ) -> bool {
        !self.is_lane_protected(conv_id)
            && !self.is_direct_return_route_conversion(conv_id, source, params)
            && !self.presentation.expr_surface.has_flag(
                conv_id,
                crate::state::ExprWitnessFlags::INFERRED_CONSTRUCTOR,
            )
            && !matches!(route, Some(radix_hir::HirConversionRoute::Enum { .. }))
    }

    /// Emit an explicit conversion `source ↦ Target [via HINT] [⊥ recovery]`.
    pub(super) fn write_conversio_expr<S: KeywordSurface>(
        &self,
        spec: ConversioSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirConversionTarget::Type(ty) = *spec.target;
        // Record this explicit conversion as a dedicated emission arm.
        // The guard stays alive across nested emission so child records complete first.
        let _arm_frame =
            radix_codegen_shared::conversio_arm::conversio_arm_begin(spec.source.ty, Some(ty));

        if self.is_direct_return_route_conversion(spec.owner, spec.source, spec.params) {
            self.write_expr_prec_env(spec.source, 10, env, writer);
            if let Some(recovery) = spec.recovery {
                writer.write(" ⊥ ");
                self.write_expr_prec_env(recovery, 11, env, writer);
            }
            return;
        }

        // Operand precedence matches the parser: `↦` binds tighter than shift/bitwise/comparison
        // but looser than additive; `⊥` default binds at unary strength.
        self.write_expr_prec_env(spec.source, 10, env, writer);
        writer.write(" ↦ ");
        self.write_conversion_target_tail(
            spec.owner,
            spec.target,
            spec.params,
            spec.recovery,
            env,
            writer,
        );
    }

    /// Emit the target and optional policy of a conversion without its source or arrow.
    pub(super) fn write_conversion_target_tail<S: KeywordSurface>(
        &self,
        owner: HirId,
        target: &HirConversionTarget,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirConversionTarget::Type(ty) = *target;
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(owner),
            slot: HirTypeSlot::ConversionTarget,
        };
        let mut target_str = self.render_type_at(&site, ty, env.names, env.surface);
        if let Some(hint) = params.first() {
            target_str.push(' ');
            target_str.push_str(env.surface.keyword(TokenKind::Via));
            target_str.push(' ');
            target_str.push_str(&self.conversion_hint_spelling(*hint, env.surface));
        }
        writer.write(&target_str);
        if let Some(recovery) = recovery {
            writer.write(" ⊥ ");
            self.write_expr_prec_env(recovery, 11, env, writer);
        }
    }

    /// Emit a runtime type check (`operand ⊨ target` / `operand ⊭ target`, or legacy
    /// `operand [non] est target` when not marked as a glyph expression).
    pub(super) fn write_type_check_expr<S: KeywordSurface>(
        &self,
        spec: TypeCheckSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(spec.operand, 4, env, writer);
        writer.write(if spec.positive { " ⊨ " } else { " ⊭ " });
        if matches!(self.types.get(spec.ty), Type::Primitive(Primitive::None)) {
            writer.write(
                env.surface
                    .type_surface(TypeBindingKind::Primitive(Primitive::None)),
            );
            return;
        }
        if let Type::Struct(def_id) = self.types.get(spec.ty)
            && self.module_defs.is_variant(*def_id)
        {
            writer.write(&self.resolve_variant_spelling_for(
                *def_id,
                false,
                env.names,
                env.surface,
            ));
            return;
        }
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(spec.owner),
            slot: HirTypeSlot::TypeCheckTarget,
        };
        let rendered = self.render_type_at(&site, spec.ty, env.names, env.surface);
        writer.write(&rendered);
    }

    /// Render an ascription or reconstruct a constructor from retained entries.
    ///
    /// The target type is rendered before trying constructor recovery paths so any
    /// malformed authored type error remains recorded even when a branch ignores the text.
    pub(super) fn write_verte_expr<S: KeywordSurface>(
        &self,
        spec: VerteSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(spec.owner),
            slot: HirTypeSlot::AscriptionTarget,
        };
        let rendered_target = self.render_type_at(&site, spec.target, env.names, env.surface);
        if let Some(entries) = spec.entries
            && self.try_write_verte_entries(
                spec.owner,
                spec.target,
                entries,
                &rendered_target,
                env,
                writer,
            )
        {
            return;
        }
        // `∷` is a postfix cast, so its source must be emitted at unary strength.
        self.write_expr_prec_env(spec.source, 12, env, writer);
        writer.write(" ∷ ");
        writer.write(&rendered_target);
    }

    /// Try to emit a `Verte` node carrying retained object entries as a constructor.
    fn try_write_verte_entries<S: KeywordSurface>(
        &self,
        owner: HirId,
        target: TypeId,
        entries: &[HirObjectField],
        rendered_target: &str,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        if self.write_forma_capture(owner, entries, target, env, writer) {
            return true;
        }
        if let Some(head_name) = self.struct_constructor_head(owner, target, rendered_target, env) {
            self.write_braced_constructor(owner, &head_name, entries, env, writer);
            return true;
        }
        match self.types.get(target) {
            Type::Record(_) | Type::Complex(_) => {
                self.write_braced_constructor(owner, rendered_target, entries, env, writer);
                true
            }
            Type::Map(_, _) | Type::Array(_) | Type::Set(_) => {
                self.write_json_object_entries(entries, env, writer);
                writer.write(" ∷ ");
                writer.write(rendered_target);
                true
            }
            Type::Primitive(Primitive::Value) => {
                self.write_json_object_entries(entries, env, writer);
                true
            }
            _ => false,
        }
    }

    /// Return the nominal constructor head for a `Type::Struct` or applied struct target.
    fn struct_constructor_head<S: KeywordSurface>(
        &self,
        owner: HirId,
        target: TypeId,
        rendered_target: &str,
        env: &EmitEnv<'_, S>,
    ) -> Option<String> {
        match self.types.get(target) {
            Type::Struct(def_id) => {
                let site = HirTypeSite {
                    owner: HirOwnerRef::Hir(owner),
                    slot: HirTypeSlot::AscriptionTarget,
                };
                if self.presentation.authored_type_forms.contains_key(&site) {
                    return Some(rendered_target.to_owned());
                }
                Some(
                    self.imported
                        .types
                        .get(&target)
                        .cloned()
                        .unwrap_or_else(|| self.name_for_def_imported(*def_id, env.names)),
                )
            }
            Type::Applied(base, _) if matches!(self.types.get(*base), Type::Struct(_)) => {
                Some(rendered_target.to_owned())
            }
            _ => None,
        }
    }

    /// Emit `Head { fields... } [ex spread...]` for struct, record, and complex constructors.
    pub(super) fn write_braced_constructor<S: KeywordSurface>(
        &self,
        owner: HirId,
        head_name: &str,
        entries: &[HirObjectField],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let inferred = self
            .presentation
            .expr_surface
            .has_flag(owner, ExprWitnessFlags::INFERRED_CONSTRUCTOR);
        writer.write(if inferred { "_" } else { head_name });
        self.write_braced_constructor_entries(entries, env, writer);
    }

    /// Emit `{ fields... } [ex spread...]` after a constructor head has been written.
    pub(super) fn write_braced_constructor_entries<S: KeywordSurface>(
        &self,
        entries: &[HirObjectField],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        // A copy-with-changes source is stored as a `Spread` entry,
        // but source grammar places it after the braces as `ex source`.
        let (sources, fields): (Vec<_>, Vec<_>) = entries
            .iter()
            .partition(|field| matches!(field.key, HirObjectKey::Spread(_)));
        if fields.is_empty() {
            writer.write(" {}");
        } else {
            // Construction entries stay in source order for round trips.
            writer.write(" { ");
            for (idx, field) in fields.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_genus_field(field, env.names, env.surface, writer);
            }
            writer.write(" }");
        }
        for source in sources {
            if let HirObjectKey::Spread(expr) = &source.key {
                writer.write(" ");
                writer.write(env.surface.keyword(TokenKind::Ex));
                writer.write(" ");
                self.write_expr_prec_env(expr, 12, env, writer);
            }
        }
    }

    /// Emit JSON-style entries with colon separators, preserving input order.
    fn write_json_object_entries<S: KeywordSurface>(
        &self,
        entries: &[HirObjectField],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write("{");
        if !entries.is_empty() {
            writer.write(" ");
            for (idx, field) in entries.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_json_field(field, env.names, env.surface, writer);
            }
            writer.write(" ");
        }
        writer.write("}");
    }

    /// Recover a `forma` template capture as backtick syntax if its shape matches.
    fn write_forma_capture<S: KeywordSurface>(
        &self,
        owner: HirId,
        entries: &[HirObjectField],
        target: TypeId,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        let Type::Struct(def_id) = self.types.get(target) else {
            return false;
        };
        if self.name_for_def(*def_id, env.names) != "forma" {
            return false;
        }
        let Some(capture) = self.parse_template_capture(entries) else {
            return false;
        };

        let authored = self.presentation.expr_surface.template_holes(owner);
        let sym = authored.map_or(capture.template, |holes| holes.template);
        writer.write("`");
        // Raw payload: `writer.write` would re-indent every content line by the
        // enclosing block level, and the re-indented text is part of the raw
        // string on the next round — the emit would never stabilize.
        writer.write_raw(self.interner.resolve(sym));
        writer.write("`");
        if let Some(param_exprs) = capture.params
            && !param_exprs.is_empty()
        {
            self.write_template_actuals(&param_exprs, authored, env, writer);
        }
        true
    }

    /// Extract the `template` symbol and optional `params` expressions of a template capture.
    fn parse_template_capture<'a>(
        &self,
        entries: &'a [HirObjectField],
    ) -> Option<TemplateCapture<'a>> {
        let mut template = None;
        let mut params = None;
        for field in entries {
            let key_sym = match &field.key {
                HirObjectKey::Ident(sym) | HirObjectKey::String(sym) => *sym,
                _ => return None,
            };
            match self.interner.resolve(key_sym) {
                "template" => template = field.value.as_ref(),
                "params" => params = field.value.as_ref(),
                _ => return None,
            }
        }
        let HirExpressionKind::Literal(HirLiteral::String(template_sym)) = &template?.kind else {
            return None;
        };
        let param_exprs = match params {
            Some(expr) => Some(extract_template_param_exprs(expr)?),
            None => None,
        };
        Some(TemplateCapture {
            template: *template_sym,
            params: param_exprs,
        })
    }

    /// Emit template actuals positionally or in the sidecar's authored label order.
    pub(super) fn write_template_actuals<S: KeywordSurface>(
        &self,
        args: &[&HirExpression],
        authored: Option<&HirTemplateHoles>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write("(");
        if let Some(holes) = authored
            && !holes.labeled_actuals.is_empty()
        {
            for (idx, (label, position)) in holes.labeled_actuals.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&self.symbol_to_string(*label));
                writer.write(": ");
                if let Some(arg) = args.get(*position as usize).copied() {
                    self.write_expr_env(arg, env, writer);
                }
            }
        } else {
            for (idx, arg) in args.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_expr_env(arg, env, writer);
            }
        }
        writer.write(")");
    }

    /// Recognize the synthesized tensor-zero call and return its receiver type.
    pub(super) fn typed_zero_tensor(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Option<TypeId> {
        if !matches!(receiver.kind, HirExpressionKind::Empty)
            || !type_args.is_empty()
            || args.len() != 2
        {
            return None;
        }
        let ty = receiver.ty?;
        if !matches!(self.types.get(ty), Type::Tensor(..)) {
            return None;
        }
        (self.interner.resolve(name) == "crea").then_some(ty)
    }

    /// Recognize an unwitnessed vector/matrix zero-array as a typed-zero constructor.
    pub(super) fn is_typed_zero_register(
        &self,
        id: HirId,
        source: &HirExpression,
        target: TypeId,
    ) -> bool {
        if !matches!(self.types.get(target), Type::Vector(..) | Type::Matrix(..)) {
            return false;
        }
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(id),
            slot: HirTypeSlot::AscriptionTarget,
        };
        if self.presentation.authored_type_forms.contains_key(&site) {
            return false;
        }
        matches!(source.kind, HirExpressionKind::Array(_)) && array_has_zero_leaves(source)
    }

    /// Emit a typed zero using `owner`'s authored type form, or canonical `ty`.
    pub(super) fn write_typed_zero<S: KeywordSurface>(
        &self,
        owner: HirId,
        ty: TypeId,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(owner),
            slot: HirTypeSlot::TypedZero,
        };
        let rendered = self.render_type_at(&site, ty, env.names, env.surface);
        writer.write(&rendered);
        writer.write(" {}");
    }
}

/// Extract ordinary expression elements from a template capture `params` array literal.
fn extract_template_param_exprs(params: &HirExpression) -> Option<Vec<&HirExpression>> {
    let HirExpressionKind::Array(elements) = &params.kind else {
        return None;
    };
    let mut exprs = Vec::with_capacity(elements.len());
    for element in elements {
        let HirArrayElement::Expr(expr) = element else {
            return None;
        };
        exprs.push(expr);
    }
    Some(exprs)
}

/// Check nested array leaves without interpreting or evaluating expressions.
fn array_has_zero_leaves(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Array(items) => items.iter().all(|item| match item {
            HirArrayElement::Expr(inner) => array_has_zero_leaves(inner),
            _ => false,
        }),
        HirExpressionKind::Literal(HirLiteral::Int(0)) => true,
        HirExpressionKind::Literal(HirLiteral::Float(value)) => *value == 0.0,
        _ => false,
    }
}
