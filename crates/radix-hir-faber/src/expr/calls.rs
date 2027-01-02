//! Call, method, glyph-sugar, postfix-chain, numeric-twin, and axis-sugar emission.
//!
//! Covers `Call`, `MethodCall`, `Field`, `Index`, `OptionalChain`, `NonNull`, `finge`
//! variant constructions, and the read-only presentation probes shared with `ops.rs`
//! (`numeric_twin_call`, `hoisted_numeric_twin`, `axis_sugar_call`).

use super::EmitEnv;
use crate::state::ExprWitnessFlags;
use crate::surface::{FrameFamily, KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, FormatStyle};
use radix_hir::{
    DefId, HirArgMarker, HirCallArg, HirExpression, HirExpressionKind, HirId, HirNonNullKind,
    HirOptionalChainKind, HirStatementKind,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::{Primitive, Type, TypeId};

/// Opening punctuation for one family of member, index, and call chain tails.
///
/// Sharing the tail writer keeps argument/receiver handling identical between
/// optional and asserting chains; the family changes only these openers.
#[derive(Clone, Copy)]
struct PostfixChainPrefixes {
    /// Member separator, including the optional/assertion marker.
    member: &'static str,
    /// Index opener; the tail writer supplies the closing bracket.
    index_open: &'static str,
    /// Call opener; the tail writer supplies arguments and the closing parenthesis.
    call_open: &'static str,
}

/// Null-safe tail openers, which retain the authored optional boundary.
const OPTIONAL_CHAIN: PostfixChainPrefixes = PostfixChainPrefixes {
    member: "?",
    index_open: "?[",
    call_open: "?(",
};

/// Asserting tail openers; the assertion is part of the access/call boundary.
const NON_NULL_CHAIN: PostfixChainPrefixes = PostfixChainPrefixes {
    member: "!",
    index_open: "![",
    call_open: "!(",
};

/// Borrowed tail data shared by optional and non-null chain emission.
#[derive(Clone, Copy)]
enum PostfixChainTail<'a> {
    /// Member symbol resolved by the generator's interner.
    Member(Symbol),
    /// Index expression, rendered independently of the receiver's precedence.
    Index(&'a HirExpression),
    /// Ordered call arguments; an empty slice produces empty call parentheses.
    Call(&'a [HirCallArg]),
}

impl<'a> From<&'a HirOptionalChainKind> for PostfixChainTail<'a> {
    /// Borrow optional-chain payloads without cloning their expression subtrees.
    fn from(kind: &'a HirOptionalChainKind) -> Self {
        match kind {
            HirOptionalChainKind::Member(name) => Self::Member(*name),
            HirOptionalChainKind::Index(index) => Self::Index(index),
            HirOptionalChainKind::Call(args) => Self::Call(args),
        }
    }
}

impl<'a> PostfixChainTail<'a> {
    /// Borrow the access/call tail of a non-null boundary without cloning children.
    ///
    /// `None` is the synthetic `Value` receiver introduced for `base!method(...)`,
    /// not a failed lookup. That enclosing method-call arm writes `!` itself;
    /// the ordinary `NonNull` arm emits no punctuation for a standalone `Value`.
    fn after_assertion(kind: &'a HirNonNullKind) -> Option<Self> {
        match kind {
            HirNonNullKind::Value => None,
            HirNonNullKind::Member(name) => Some(Self::Member(*name)),
            HirNonNullKind::Index(index) => Some(Self::Index(index)),
            HirNonNullKind::Call(args) => Some(Self::Call(args)),
        }
    }
}

impl crate::FaberCodegen<'_> {
    /// Emit a call expression, redirecting union variant callees to `write_finge_construction`.
    pub(super) fn write_call_expr<S: KeywordSurface>(
        &self,
        callee: &HirExpression,
        type_args: &[TypeId],
        args: &[HirCallArg],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let HirExpressionKind::Path(def_id) = &callee.kind
            && self.module_defs.is_variant(*def_id)
        {
            self.write_finge_construction(*def_id, type_args, args, env, writer);
            return;
        }
        self.write_expr_prec_env(callee, 13, env, writer);
        self.write_call_type_args(type_args, env, writer);
        writer.write("(");
        self.write_call_args(args, env, writer);
        writer.write(")");
    }

    /// Emit a method call, recovering glyph forms and synthesized typed zeros before ordinary calls.
    pub(super) fn write_method_call_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, _) = &expr.kind else {
            return;
        };
        if self.try_write_glyph_method_call(expr, env, writer) {
            return;
        }
        if let Some(ty) = self.typed_zero_tensor(receiver, *name, type_args, args) {
            // The typed zero `Type {}`: lowering synthesizes a `crea`
            // call on a pre-typed `vacua` receiver; restore the authored
            // empty-braces spelling.
            self.write_typed_zero(expr.id, ty, env, writer);
            return;
        }
        // `base!method(..)`: the receiver is the bare assertion, so
        // the authored `!` boundary is written in place of `.`.
        if let HirExpressionKind::NonNull(base, HirNonNullKind::Value) = &receiver.kind {
            self.write_expr_prec_env(base, 13, env, writer);
            writer.write("!");
        } else {
            self.write_expr_prec_env(receiver, 13, env, writer);
            writer.write(".");
        }
        let method_name = self.method_spelling(receiver, *name, env.names, env.surface);
        writer.write(&method_name);
        self.write_call_type_args(type_args, env, writer);
        writer.write("(");
        self.write_call_args(args, env, writer);
        writer.write(")");
    }

    /// Recover authored glyph method calls (`⊔`/`⊓`, `⊂`/`⊆`/`⊃`/`⊇`, `x²`/`r⁻¹`, `⌊⌋`/`⌈⌉`/`⌊⌉`, `∜`, `√`/`∛`, `sin`, `⊺`).
    fn try_write_glyph_method_call<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> bool {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, _) = &expr.kind else {
            return false;
        };
        let expr_id = expr.id;
        let name = *name;
        if !type_args.is_empty() {
            return false;
        }
        let is_glyph = self
            .presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::GLYPH);
        let is_radical_quarta = self
            .presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::RADICAL_QUARTA);
        let prefer_glyph = !self.format_style.is_preserve();

        if self.emits_extrema_glyph(expr_id, receiver, name, type_args, args) {
            self.write_expr_prec_env(receiver, 9, env, writer);
            let op = if self.interner.resolve(name) == "maximus" {
                " ⊔ "
            } else {
                " ⊓ "
            };
            writer.write(op);
            self.write_expr_prec_env(&args[0].expr, 10, env, writer);
            return true;
        }
        if self.emits_inclusion_glyph(expr_id, receiver, name, type_args, args)
            && let Some(op) = self.inclusion_glyph_op(name)
        {
            self.write_expr_prec_env(receiver, 5, env, writer);
            writer.write(op);
            self.write_expr_prec_env(&args[0].expr, 5, env, writer);
            return true;
        }
        if let Some((negative, value)) = self.superscript_power_exponent(name, type_args, args) {
            // Parenthesize chained superscript powers (`(x²)³`) so emitting two
            // adjacent superscript tokens never collapses into one multi-digit exponent (`x²³`).
            if self.is_superscript_power_call(receiver) {
                writer.write("(");
                self.write_expr_env(receiver, env, writer);
                writer.write(")");
            } else {
                self.write_expr_prec_env(receiver, 13, env, writer);
            }
            write_superscript_exponent(negative, value, writer);
            return true;
        }
        if !args.is_empty() {
            return false;
        }
        if (is_glyph || (prefer_glyph && self.is_rounding_glyph_receiver(receiver)))
            && let Some((open, close)) = self.rounding_delimiters(name, env.surface)
        {
            writer.write(open);
            self.write_expr_env(receiver, env, writer);
            writer.write(close);
            return true;
        }
        if let Some(operand) =
            self.radical_quarta_operand_for_style(expr_id, receiver, name, is_radical_quarta)
        {
            // Authored or style-promoted `∜ x`: nested `sqrt(sqrt(x))`.
            writer.write("∜ ");
            self.write_expr_prec_env(operand, 12, env, writer);
            return true;
        }
        if !is_radical_quarta
            && let Some(prefix) = self.radical_prefix(name, env.surface)
            && (is_glyph
                || (prefer_glyph && self.is_radical_glyph_receiver(receiver, prefix == "√")))
        {
            writer.write(prefix);
            writer.write(" ");
            self.write_expr_prec_env(receiver, 12, env, writer);
            return true;
        }
        if self.emits_math_prefix(expr_id, receiver, name, type_args, args)
            && let Some(word) = self.math_prefix_word(name, env.surface)
        {
            writer.write(&word);
            // TeX style: `sin x` and nested prefixes (`sin cos x`, `tan √ y`)
            // stay bare; grouped operands (`sin(x + y)`, `sin(-x)`) or operands
            // starting with keywords/brackets (`sin(ego.x)`) are parenthesized.
            if matches!(
                self.format_style,
                FormatStyle::Preserve | FormatStyle::Common
            ) && self
                .presentation
                .expr_surface
                .has_flag(expr_id, ExprWitnessFlags::PARENTHESIZED_CALL)
            {
                writer.write("(");
                self.write_expr_env(receiver, env, writer);
                writer.write(")");
            } else if matches!(
                self.format_style,
                FormatStyle::Preserve | FormatStyle::Common
            ) && self.receiver_starts_with_math_prefix_atom(
                receiver,
                env.names,
                env.surface,
            ) && !self.operand_needs_parens(receiver, 11)
            {
                writer.write(" ");
                self.write_expr_prec_env(receiver, 11, env, writer);
            } else if self.is_bare_prefix_operand(receiver, env.surface) {
                writer.write(" ");
                self.write_expr_prec_env(receiver, 11, env, writer);
            } else if !self.operand_needs_parens(receiver, 12)
                && !self.receiver_starts_with_math_prefix_atom(receiver, env.names, env.surface)
            {
                writer.write("(");
                self.write_expr_env(receiver, env, writer);
                writer.write(")");
            } else {
                if !self.operand_needs_parens(receiver, 12) {
                    writer.write(" ");
                }
                self.write_expr_prec_env(receiver, 12, env, writer);
            }
            return true;
        }
        if is_glyph && self.interner.resolve(name) == "__faber_glyph_imaginary" {
            self.write_expr_prec_env(receiver, 13, env, writer);
            writer.write(" ⅈ");
            return true;
        }
        let is_transpose_name = matches!(
            self.interner.resolve(name),
            "transpose" | "__faber_glyph_transpose"
        );
        if (is_glyph && is_transpose_name)
            || (prefer_glyph && is_transpose_name && self.is_transpose_glyph_receiver(receiver))
        {
            // Authored or style-promoted `x ⊺`: transpose glyph.
            self.write_expr_prec_env(receiver, 13, env, writer);
            writer.write(" ⊺");
            return true;
        }
        false
    }

    /// Emit a field access expression, preserving static-field type qualification.
    pub(super) fn write_field_expr<S: KeywordSurface>(
        &self,
        object: &HirExpression,
        name: Symbol,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        match &object.kind {
            // `ego` and the type name both lower to `Path(genus)`; a
            // read of a static field through it is the authored
            // type-qualified read, so the type name is the receiver.
            HirExpressionKind::Path(def_id)
                if self.module_defs.static_fields.contains(&(*def_id, name)) =>
            {
                writer.write(&self.name_for_def_imported(*def_id, env.names));
            }
            _ => self.write_expr_prec_env(object, 13, env, writer),
        }
        writer.write(".");
        let field_name = self
            .project_module_receiver_member(object, name, env.surface)
            .unwrap_or_else(|| self.symbol_to_string(name));
        writer.write(&field_name);
    }

    /// Emit an index expression, recovering labeled tuple reads and composite map keys.
    pub(super) fn write_index_expr<S: KeywordSurface>(
        &self,
        expr_id: HirId,
        object: &HirExpression,
        index: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(object, 13, env, writer);
        // A by-label read on a labeled tuple was lowered to the same
        // constant-index node as `p[1]`; the recorded label restores
        // the authored `.gw`. Index reads keep their bracket form.
        if let Some(label) = self.presentation.expr_surface.tuple_label(expr_id) {
            writer.write(".");
            writer.write(&self.symbol_to_string(label));
            return;
        }
        if let HirExpressionKind::Tuple(parts, None) = &index.kind
            && self.is_tuple_keyed_map(object)
        {
            // Composite-key lookup `m[[k1, k2]]`: restore the bracket list, not `iuncta<…>`.
            writer.write("[[");
            for (idx, part) in parts.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_expr_env(part, env, writer);
            }
            writer.write("]]");
            return;
        }
        writer.write("[");
        self.write_expr_env(index, env, writer);
        writer.write("]");
    }

    /// Whether an indexed receiver is a map with a tuple key.
    fn is_tuple_keyed_map(&self, object: &HirExpression) -> bool {
        let Some(mut ty) = object.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Map(key, _) => {
                    let mut key = *key;
                    while let Type::Alias(_, inner) = self.types.get(key) {
                        key = *inner;
                    }
                    return matches!(self.types.get(key), Type::Tuple(_));
                }
                _ => return false,
            }
        }
    }

    /// Emit an optional-chaining expression (`object?member`, `object?[idx]`, `object?(args)`).
    pub(super) fn write_optional_chain_expr<S: KeywordSurface>(
        &self,
        object: &HirExpression,
        chain: &HirOptionalChainKind,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(object, 13, env, writer);
        self.write_postfix_chain_tail(OPTIONAL_CHAIN, chain.into(), object, env, writer);
    }

    /// Emit a non-null assertion chain (`object!member`, `object![idx]`, `object!(args)`).
    pub(super) fn write_non_null_expr<S: KeywordSurface>(
        &self,
        object: &HirExpression,
        chain: &HirNonNullKind,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(object, 13, env, writer);
        if let Some(tail) = PostfixChainTail::after_assertion(chain) {
            self.write_postfix_chain_tail(NON_NULL_CHAIN, tail, object, env, writer);
        }
    }

    /// Emit one optional/asserting tail after the caller has rendered its receiver.
    fn write_postfix_chain_tail<S: KeywordSurface>(
        &self,
        prefixes: PostfixChainPrefixes,
        tail: PostfixChainTail<'_>,
        object: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        match tail {
            PostfixChainTail::Member(name) => {
                writer.write(prefixes.member);
                let spelling = if let Some(projected) =
                    self.project_nominal_method(object, name, env.surface)
                {
                    projected
                } else if self.receiver_projects_intrinsic(object, name) {
                    self.method_name_to_surface(name, env.surface)
                } else {
                    self.symbol_to_string(name)
                };
                writer.write(&spelling);
            }
            PostfixChainTail::Index(index) => {
                writer.write(prefixes.index_open);
                self.write_expr_env(index, env, writer);
                writer.write("]");
            }
            PostfixChainTail::Call(args) => {
                writer.write(prefixes.call_open);
                self.write_call_args(args, env, writer);
                writer.write(")");
            }
        }
    }

    /// Emit explicit call type arguments, omitting angle brackets for an empty slice.
    fn write_call_type_args<S: KeywordSurface>(
        &self,
        type_args: &[TypeId],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if type_args.is_empty() {
            return;
        }
        writer.write("<");
        for (idx, ty) in type_args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if let Type::Param(sym) = self.types.get(*ty) {
                let raw = self.interner.resolve(*sym);
                if let Some(operand) = raw.strip_prefix(radix_types::EXPLICIT_SIZE_MARKER) {
                    writer.write(env.surface.keyword(TokenKind::Magnitudo));
                    writer.write(" ");
                    writer.write(&crate::figura::source_size_name(operand));
                    continue;
                }
                if let Some(operand) = radix_types::parse_explicit_policy(raw) {
                    writer.write(env.surface.keyword(TokenKind::Via));
                    writer.write(" ");
                    if raw.starts_with(radix_types::RESOLVED_POLICY_MARKER)
                        && let Some(symbol) = self.interner.lookup(operand)
                    {
                        writer.write(&self.scoped_policy_word(symbol, env.surface));
                    } else {
                        writer.write(operand);
                    }
                    continue;
                }
            }
            writer.write(&self.type_to_faber(*ty, env.names, env.surface));
        }
        writer.write(">");
    }

    /// Emit one argument-mode marker keyword followed by a trailing space.
    pub(super) fn write_arg_marker(
        &self,
        marker: HirArgMarker,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.keyword(match marker {
            HirArgMarker::Ref => TokenKind::De,
            HirArgMarker::Mut => TokenKind::In,
            HirArgMarker::Own => TokenKind::Own,
            HirArgMarker::Copy => TokenKind::Copy,
            HirArgMarker::Axis => TokenKind::Axis,
        }));
        writer.write(" ");
    }

    /// Emit ordered arguments, including access markers and spread, without delimiters.
    fn write_call_args<S: KeywordSurface>(
        &self,
        args: &[HirCallArg],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        for (idx, arg) in args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if let Some(marker) = arg.marker {
                self.write_arg_marker(marker, env.surface, writer);
            }
            if arg.spread {
                writer.write(env.surface.keyword(TokenKind::Sparge));
                writer.write(" ");
            }
            self.write_expr_env(&arg.expr, env, writer);
        }
    }

    /// Resolve a variant constructor's spelling: authored path, qualified local, bare safe
    /// imported, or imported/def name.
    fn resolve_variant_spelling<S: KeywordSurface>(
        &self,
        variant_def: DefId,
        env: &EmitEnv<'_, S>,
    ) -> String {
        self.resolve_variant_spelling_for(variant_def, false, env.names, env.surface)
    }

    /// Re-emit a `finge` variant construction or positional call-form variant construction.
    fn write_finge_construction<S: KeywordSurface>(
        &self,
        variant_def: DefId,
        type_args: &[TypeId],
        fields: &[HirCallArg],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let spelling = self.resolve_variant_spelling(variant_def, env);
        // A call-form construction (`Variant(value)`) lowers with unnamed
        // arguments. `finge` takes named fields only, so preserve the authored
        // call shape (including applied type arguments).
        if fields.iter().any(|field| field.name.is_none()) {
            writer.write(&spelling);
            self.write_call_type_args(type_args, env, writer);
            writer.write("(");
            self.write_call_args(fields, env, writer);
            writer.write(")");
            return;
        }
        writer.write(env.surface.keyword(TokenKind::Finge));
        writer.write(" ");
        writer.write(&spelling);
        if fields.is_empty() {
            return;
        }
        writer.write(" { ");
        for (idx, field) in fields.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if let Some(name) = field.name {
                writer.write(&self.symbol_to_string(name));
                self.write_runtime_field_value(&field.expr, env.names, env.surface, writer);
            } else {
                self.write_expr_env(&field.expr, env, writer);
            }
        }
        writer.write(" }");
    }

    /// The `(receiver, canonical method, argument)` of an authored numeric
    /// twin call whose desugar left the call's node id on the node itself.
    pub(crate) fn numeric_twin_call<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(&'e HirExpression, &'static str, Option<&'e HirExpression>)> {
        if !self
            .presentation
            .expr_surface
            .has_flag(expr.id, ExprWitnessFlags::NUMERIC_TWIN)
        {
            return None;
        }
        match &expr.kind {
            HirExpressionKind::Assign(place, value) => {
                let value = strip_store_wrappers(value);
                match &value.kind {
                    HirExpressionKind::Binary(op, _, argument) => Some((
                        place,
                        radix_locale::numeric_twins::in_place_binary_twin_name(*op)?,
                        Some(argument),
                    )),
                    HirExpressionKind::Unary(op, _) => Some((
                        place,
                        radix_locale::numeric_twins::in_place_unary_twin_name(*op)?,
                        None,
                    )),
                    _ => None,
                }
            }
            HirExpressionKind::Binary(op, receiver, argument) => Some((
                receiver,
                radix_locale::numeric_twins::binary_twin_name(*op)?,
                Some(argument),
            )),
            HirExpressionKind::Unary(op, receiver) => Some((
                receiver,
                radix_locale::numeric_twins::unary_twin_name(*op)?,
                None,
            )),
            _ => None,
        }
    }

    /// Recover one axis-method witness and borrow its expanded reduction's source.
    pub(crate) fn axis_sugar_call<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(&'e HirExpression, radix_hir::HirAxisSugar)> {
        let sugar = self.presentation.loops.axis_sugar.get(&expr.id)?.clone();
        let reduction = match sugar.method {
            radix_hir::HirAxisMethod::Mean => mean_sugar_reduction_node(expr)?,
            radix_hir::HirAxisMethod::Sum
            | radix_hir::HirAxisMethod::Max
            | radix_hir::HirAxisMethod::Min
            | radix_hir::HirAxisMethod::ArgMax
            | radix_hir::HirAxisMethod::ArgMin => expr,
        };
        let HirExpressionKind::Reduction { source, .. } = &reduction.kind else {
            return None;
        };
        // A runtime mean binds an arbitrary receiver once so its sum and grouped
        // count cannot repeat an effectful call. Inline that compiler-created
        // local for presentation, restoring the authored `receiver.mean(axis n)`.
        if let (HirExpressionKind::Block(block), HirExpressionKind::Path(def_id)) =
            (&expr.kind, &source.kind)
            && let Some(receiver) = find_block_local_init(block, *def_id)
        {
            return Some((receiver, sugar));
        }
        Some((source, sugar))
    }

    /// Emit `receiver.method(axis n)` for the single axis in the retained witness.
    pub(super) fn write_axis_sugar_call<S: KeywordSurface>(
        &self,
        source: &HirExpression,
        sugar: &radix_hir::HirAxisSugar,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(source, 13, env, writer);
        writer.write(".");
        let canonical = match sugar.method {
            radix_hir::HirAxisMethod::Sum => "summa",
            radix_hir::HirAxisMethod::Mean => "mean",
            radix_hir::HirAxisMethod::Max => "maxima",
            radix_hir::HirAxisMethod::Min => "minima",
            radix_hir::HirAxisMethod::ArgMax => "argmaxima",
            radix_hir::HirAxisMethod::ArgMin => "argminima",
        };
        writer.write(
            &env.surface
                .intrinsic_surface(canonical)
                .unwrap_or_else(|| canonical.to_owned()),
        );
        writer.write("(");
        writer.write(env.surface.keyword(TokenKind::Axis));
        writer.write(" ");
        writer.write(&sugar.axis.to_string());
        writer.write(")");
    }

    /// The authored in-place twin call an effect-hoisted desugar wrapped in a block.
    pub(crate) fn hoisted_numeric_twin(
        &self,
        expr: &HirExpression,
    ) -> Option<(HirExpression, &'static str, Option<HirExpression>)> {
        if !self
            .presentation
            .expr_surface
            .has_flag(expr.id, ExprWitnessFlags::NUMERIC_TWIN)
        {
            return None;
        }
        let HirExpressionKind::Block(block) = &expr.kind else {
            return None;
        };
        if block.expr.is_some() || block.statements.len() < 2 {
            return None;
        }
        let (assign_stmt, local_stmts) = block.statements.split_last()?;
        let HirStatementKind::Expr(assign) = &assign_stmt.kind else {
            return None;
        };
        let HirExpressionKind::Assign(place, value) = &assign.kind else {
            return None;
        };
        let mut temps = FxHashMap::default();
        for stmt in local_stmts {
            let HirStatementKind::Local(local) = &stmt.kind else {
                return None;
            };
            let init = local.init.as_ref()?;
            temps.insert(local.def_id, init.clone());
        }
        let inlined_value = inline_place_temps(value, &temps);
        let value = strip_store_wrappers(&inlined_value);
        let (name, argument) = match &value.kind {
            HirExpressionKind::Binary(op, _, argument) => (
                radix_locale::numeric_twins::in_place_binary_twin_name(*op)?,
                Some((**argument).clone()),
            ),
            HirExpressionKind::Unary(op, _) => (
                radix_locale::numeric_twins::in_place_unary_twin_name(*op)?,
                None,
            ),
            _ => return None,
        };
        Some((inline_place_temps(place, &temps), name, argument))
    }

    /// Infix glyph spelling for an authored set-inclusion method twin.
    fn inclusion_glyph_op(&self, name: Symbol) -> Option<&'static str> {
        let raw = self.interner.resolve(name);
        let canonical = raw.strip_prefix("__faber_glyph_inclusion:").unwrap_or(raw);
        match canonical {
            "subset" => Some(" ⊂ "),
            "subseteq" => Some(" ⊆ "),
            "supset" => Some(" ⊃ "),
            "supseteq" => Some(" ⊇ "),
            _ => None,
        }
    }

    /// Extract `(negative, magnitude)` when a `__faber_glyph_power:direct` `MethodCall` represents a
    /// superscript integer power (`x²`, `x⁰`, `x⁻¹²`).
    ///
    /// On float/decimal receivers, typechecking converts integer literal exponents into
    /// `FloatText` carrying exact integer digit text (e.g. `"2"`), so both `Int` and
    /// integer-spelled `FloatText` are accepted here while checking `"__faber_glyph_power:direct"`
    /// ensures explicit `.power(2)` / `.power(2.0)` calls and ordinary user methods named
    /// `__faber_glyph_power` stay in method form regardless of presentation flags or formatting style.
    fn superscript_power_exponent(
        &self,
        name: Symbol,
        type_args: &[TypeId],
        args: &[HirCallArg],
    ) -> Option<(bool, u64)> {
        if !type_args.is_empty()
            || self.interner.resolve(name) != "__faber_glyph_power:direct"
            || args.len() != 1
        {
            return None;
        }
        let arg = &args[0];
        if arg.name.is_some() || arg.spread || arg.marker.is_some() {
            return None;
        }
        let expr = strip_store_wrappers(&arg.expr);
        if let HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) = &expr.kind {
            return self
                .superscript_power_magnitude(inner)
                .map(|value| (true, value));
        }
        self.superscript_power_magnitude(expr)
            .map(|value| (false, value))
    }

    /// Parse an unsigned integer magnitude from an `Int` literal or an integer-spelled
    /// `FloatText` literal produced by float/decimal literal coercion.
    fn superscript_power_magnitude(&self, expr: &HirExpression) -> Option<u64> {
        match &strip_store_wrappers(expr).kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(*value),
            HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText { text, .. }) => {
                self.interner.resolve(*text).parse::<u64>().ok()
            }
            _ => None,
        }
    }

    /// Whether `expr` (after stripping implicit wrappers) itself formats as a superscript power.
    fn is_superscript_power_call(&self, expr: &HirExpression) -> bool {
        let inner = strip_store_wrappers(expr);
        let HirExpressionKind::MethodCall(_, name, type_args, args, _) = &inner.kind else {
            return false;
        };
        self.superscript_power_exponent(*name, type_args, args)
            .is_some()
    }

    /// The glyph delimiters of a rounding twin (`floor`, `ceiling`, `round`).
    fn rounding_delimiters(
        &self,
        name: Symbol,
        surface: &impl KeywordSurface,
    ) -> Option<(&'static str, &'static str)> {
        let spelling = self.symbol_to_string(name);
        let spelling = spelling
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(&spelling);
        let delimiters = [
            ("floor", "⌊", "⌋"),
            ("ceiling", "⌈", "⌉"),
            ("round", "⌊", "⌉"),
        ];
        delimiters.into_iter().find_map(|(canonical, open, close)| {
            let localized = surface.intrinsic_surface(canonical);
            (spelling == canonical || localized.as_deref() == Some(spelling))
                .then_some((open, close))
        })
    }

    /// Peel access markers and type aliases so receiver-type glyph checks see the underlying type.
    fn peel_underlying_type(&self, mut ty: TypeId) -> TypeId {
        for _ in 0..16 {
            match self.types.get(ty) {
                Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
                _ => break,
            }
        }
        ty
    }

    fn is_float_scalar_type(&self, ty: TypeId) -> bool {
        let peeled = self.peel_underlying_type(ty);
        matches!(
            self.types.get(peeled),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SymbolicFloat { .. }
        )
    }

    fn is_numeric_scalar_type(&self, ty: TypeId) -> bool {
        if self.is_float_scalar_type(ty) {
            return true;
        }
        let peeled = self.peel_underlying_type(ty);
        matches!(
            self.types.get(peeled),
            Type::Primitive(Primitive::Int | Primitive::Decimal)
                | Type::SizedNumeric(Primitive::Int | Primitive::Decimal, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicDecimal { .. }
                | Type::Rational
        )
    }

    pub(crate) fn is_extrema_glyph_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            let peeled = self.peel_underlying_type(ty);
            self.is_numeric_scalar_type(peeled)
                || matches!(
                    self.types.get(peeled),
                    Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _)
                        if self.is_numeric_scalar_type(*elem)
                )
        })
    }

    pub(crate) fn is_inclusion_glyph_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.peel_underlying_type(ty)),
                Type::Set(_) | Type::Range(_, _)
            )
        })
    }

    fn is_rounding_glyph_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            let peeled = self.peel_underlying_type(ty);
            self.is_float_scalar_type(peeled)
                || matches!(
                    self.types.get(peeled),
                    Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _)
                        if self.is_float_scalar_type(*elem)
                )
        })
    }

    pub(crate) fn is_radical_glyph_receiver(
        &self,
        receiver: &HirExpression,
        is_sqrt: bool,
    ) -> bool {
        receiver.ty.is_some_and(|ty| {
            let peeled = self.peel_underlying_type(ty);
            self.is_float_scalar_type(peeled)
                || (is_sqrt
                    && matches!(
                        self.types.get(peeled),
                        Type::Primitive(Primitive::Decimal)
                            | Type::SizedNumeric(Primitive::Decimal, _)
                            | Type::Complex(_)
                    ))
                || matches!(
                    self.types.get(peeled),
                    Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _)
                        if self.is_float_scalar_type(*elem)
                )
        })
    }

    fn is_transpose_glyph_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.peel_underlying_type(ty)),
                Type::Tensor(_, _) | Type::Matrix(_, _)
            )
        })
    }

    /// Whether this `MethodCall` prints as an infix extrema glyph (`⊔` / `⊓`).
    pub(crate) fn emits_extrema_glyph(
        &self,
        expr_id: HirId,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[HirCallArg],
    ) -> bool {
        if !type_args.is_empty()
            || args.len() != 1
            || !matches!(self.interner.resolve(name), "maximus" | "minimus")
        {
            return false;
        }
        self.presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::GLYPH)
            || (!self.format_style.is_preserve() && self.is_extrema_glyph_receiver(receiver))
    }

    /// Whether this `MethodCall` prints as an infix inclusion glyph (`⊂` / `⊆` / `⊃` / `⊇`).
    pub(crate) fn emits_inclusion_glyph(
        &self,
        expr_id: HirId,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[HirCallArg],
    ) -> bool {
        if !type_args.is_empty() || args.len() != 1 || self.inclusion_glyph_op(name).is_none() {
            return false;
        }
        self.presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::GLYPH)
            || (!self.format_style.is_preserve() && self.is_inclusion_glyph_receiver(receiver))
    }

    /// Whether this `MethodCall` prints as a prefix radical glyph (`√` / `∛` / `∜`).
    pub(crate) fn emits_radical_glyph(
        &self,
        expr_id: HirId,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[HirCallArg],
    ) -> bool {
        if !type_args.is_empty() || !args.is_empty() {
            return false;
        }
        let is_quarta = self
            .presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::RADICAL_QUARTA);
        if self
            .radical_quarta_operand_for_style(expr_id, receiver, name, is_quarta)
            .is_some()
        {
            return true;
        }
        let spelling = self.interner.resolve(name);
        let is_sqrt = match spelling {
            "sqrt" => true,
            "cbrt" => false,
            _ => return false,
        };
        self.presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::GLYPH)
            || (!self.format_style.is_preserve()
                && self.is_radical_glyph_receiver(receiver, is_sqrt))
    }

    /// Borrow the operand nested under a fourth-root `∜` witness or style-promoted `sqrt(sqrt(x))`.
    fn radical_quarta_operand_for_style<'e>(
        &self,
        _expr_id: HirId,
        receiver: &'e HirExpression,
        name: Symbol,
        is_radical_quarta: bool,
    ) -> Option<&'e HirExpression> {
        if is_radical_quarta {
            return Self::radical_quarta_operand(receiver);
        }
        if self.format_style.is_preserve() || self.interner.resolve(name) != "sqrt" {
            return None;
        }
        if let HirExpressionKind::MethodCall(operand, inner_name, type_args, args, _) =
            &receiver.kind
            && type_args.is_empty()
            && args.is_empty()
            && self.interner.resolve(*inner_name) == "sqrt"
            && self.is_radical_glyph_receiver(operand, true)
        {
            return Some(operand);
        }
        None
    }

    /// Borrow the operand nested under an authored fourth-root witness.
    fn radical_quarta_operand(inner: &HirExpression) -> Option<&HirExpression> {
        match &inner.kind {
            HirExpressionKind::MethodCall(operand, _, type_args, args, _)
                if type_args.is_empty() && args.is_empty() =>
            {
                Some(operand)
            }
            _ => None,
        }
    }

    /// The glyph prefix of a radical twin (`sqrt` square root, `cbrt` cube root).
    fn radical_prefix(&self, name: Symbol, surface: &impl KeywordSurface) -> Option<&'static str> {
        let spelling = self.symbol_to_string(name);
        let glyphs = [("sqrt", "√"), ("cbrt", "∛")];
        glyphs.into_iter().find_map(|(canonical, glyph)| {
            let localized = surface.intrinsic_surface(canonical);
            (spelling == canonical || localized.as_deref() == Some(spelling.as_str()))
                .then_some(glyph)
        })
    }

    /// Whether this `MethodCall` prints as a prefix math word (`sin x`, `cos x`, ...).
    pub(crate) fn emits_math_prefix(
        &self,
        expr_id: HirId,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[HirCallArg],
    ) -> bool {
        if self.format_style.is_canonical() || !type_args.is_empty() || !args.is_empty() {
            return false;
        }
        let spelling = self.interner.resolve(name);
        let Some(&canonical) = radix_lexer::MATH_PREFIX_KEYS
            .iter()
            .find(|&&key| key == spelling)
        else {
            return false;
        };
        if self
            .presentation
            .expr_surface
            .has_flag(expr_id, ExprWitnessFlags::GLYPH)
        {
            return true;
        }
        self.format_style.is_compact()
            && !self.module_defs.shadowed_math_keys.contains(canonical)
            && self.is_math_prefix_receiver(receiver, canonical)
    }

    fn is_math_prefix_receiver(&self, receiver: &HirExpression, canonical: &str) -> bool {
        receiver.ty.is_some_and(|ty| {
            let peeled = self.peel_underlying_type(ty);
            // `abs` is defined for integers, floats, complex numbers, and shaped numerics;
            // transcendental math words (`sin`, `cos`, `exp`, `ln`, `sigmoid`, `rsqrt`, ...)
            // apply to float scalars and float tensors/vectors/matrices.
            if canonical == radix_lexer::MATH_PREFIX_KEYS[14] {
                self.is_numeric_scalar_type(peeled)
                    || matches!(self.types.get(peeled), Type::Complex(_))
                    || matches!(
                        self.types.get(peeled),
                        Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _)
                            if self.is_numeric_scalar_type(*elem)
                    )
            } else {
                self.is_float_scalar_type(peeled)
                    || matches!(
                        self.types.get(peeled),
                        Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _)
                            if self.is_float_scalar_type(*elem)
                    )
            }
        })
    }

    /// Whether `expr` starts with a token accepted bare after a math prefix word (`sin x`).
    ///
    /// Mirrors `radix_parser::Parser::math_prefix_word`: non-keyword identifiers, non-negative
    /// numbers, math atoms (`π`), rounding openers (`⌊`/`⌈`), or parenthesized subexpressions.
    fn receiver_starts_with_math_prefix_atom<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &S,
    ) -> bool {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => self.receiver_starts_with_math_prefix_atom(source, names, surface),
            HirExpressionKind::Widen { operand, .. } => {
                self.receiver_starts_with_math_prefix_atom(operand, names, surface)
            }
            HirExpressionKind::Path(def_id) => {
                if self.module_defs.is_self(*def_id) {
                    return false;
                }
                let spelling = self.name_for_def_imported(*def_id, names);
                let head = spelling.split('.').next().unwrap_or(&spelling);
                radix_lexer::lookup_keyword_spec(head).is_none()
            }
            HirExpressionKind::Literal(lit) => match lit {
                radix_hir::HirLiteral::Int(_) => true,
                radix_hir::HirLiteral::Float(v) => !v.is_sign_negative() && v.is_finite(),
                radix_hir::HirLiteral::BigInt(raw) => !raw.starts_with('-'),
                _ => false,
            },
            HirExpressionKind::Field(base, _)
            | HirExpressionKind::Index(base, _)
            | HirExpressionKind::OptionalChain(base, _)
            | HirExpressionKind::NonNull(base, _) => {
                self.operand_needs_parens(base, 13)
                    || self.receiver_starts_with_math_prefix_atom(base, names, surface)
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if let HirExpressionKind::Path(def_id) = &callee.kind
                    && self.module_defs.is_variant(*def_id)
                {
                    return false;
                }
                self.operand_needs_parens(callee, 13)
                    || self.receiver_starts_with_math_prefix_atom(callee, names, surface)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _) => {
                if self
                    .typed_zero_tensor(receiver, *name, type_args, args)
                    .is_some()
                {
                    return false;
                }
                if type_args.is_empty()
                    && args.is_empty()
                    && (self
                        .presentation
                        .expr_surface
                        .has_flag(expr.id, ExprWitnessFlags::GLYPH)
                        || (!self.format_style.is_preserve()
                            && self.is_rounding_glyph_receiver(receiver)))
                    && self.rounding_delimiters(*name, surface).is_some()
                {
                    return true;
                }
                if self.emits_radical_glyph(expr.id, receiver, *name, type_args, args)
                    || self.emits_math_prefix(expr.id, receiver, *name, type_args, args)
                {
                    return true;
                }
                self.operand_needs_parens(receiver, 13)
                    || self.receiver_starts_with_math_prefix_atom(receiver, names, surface)
            }
            _ => false,
        }
    }

    /// Whether `expr` is a glyph-authored or compact-promoted math-word or radical prefix, which
    /// formats bare (`sin cos x`, `tan √ y`) without grouping parens.
    fn is_bare_prefix_operand<S: KeywordSurface>(&self, expr: &HirExpression, surface: &S) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText {
                atom: Some(_), ..
            }) => true,
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => self.is_bare_prefix_operand(source, surface),
            HirExpressionKind::Widen { operand, .. } => {
                self.is_bare_prefix_operand(operand, surface)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.emits_math_prefix(expr.id, receiver, *name, type_args, args)
                    || self.emits_radical_glyph(expr.id, receiver, *name, type_args, args) =>
            {
                self.math_prefix_word(*name, surface).is_some()
                    || self.radical_prefix(*name, surface).is_some()
                    || self
                        .presentation
                        .expr_surface
                        .has_flag(expr.id, ExprWitnessFlags::RADICAL_QUARTA)
            }
            _ => false,
        }
    }

    /// The output spelling of a math prefix word (`sin`, `atanh`, ...).
    fn math_prefix_word(&self, name: Symbol, surface: &impl KeywordSurface) -> Option<String> {
        let spelling = self.symbol_to_string(name);
        radix_lexer::MATH_PREFIX_KEYS
            .into_iter()
            .find_map(|canonical| {
                let localized = surface.intrinsic_surface(canonical);
                (spelling == canonical || localized.as_deref() == Some(spelling.as_str()))
                    .then(|| localized.unwrap_or_else(|| canonical.to_owned()))
            })
    }

    /// `receiver.method(argument)` for an authored numeric twin call.
    pub(super) fn write_twin_call<S: KeywordSurface>(
        &self,
        receiver: &HirExpression,
        canonical: &'static str,
        argument: Option<&HirExpression>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(receiver, 13, env, writer);
        writer.write(".");
        writer.write(
            &env.surface
                .intrinsic_surface(canonical)
                .unwrap_or_else(|| canonical.to_owned()),
        );
        writer.write("(");
        if let Some(argument) = argument {
            self.write_expr_env(argument, env, writer);
        }
        writer.write(")");
    }

    /// Localize a canonical intrinsic method name through the target surface.
    fn method_name_to_surface(&self, name: Symbol, surface: &impl KeywordSurface) -> String {
        let raw = self.symbol_to_string(name);
        let canonical = raw.strip_prefix("__faber_glyph_round:").unwrap_or(&raw);
        surface
            .intrinsic_surface(canonical)
            .unwrap_or_else(|| canonical.to_owned())
    }

    /// Spelling for a method call on the given receiver.
    fn method_spelling(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        if let Some(projected) = self.project_module_receiver_member(receiver, name, surface) {
            projected
        } else if let Some(projected) = self.project_nominal_method(receiver, name, surface) {
            projected
        } else if self.receiver_projects_intrinsic(receiver, name)
            || self.directional_view_projects_method(receiver, name, names)
        {
            self.method_name_to_surface(name, surface)
        } else if let Some(view) = self.sermo_view_method(receiver, name, names) {
            surface
                .type_surface(TypeBindingKind::Frame(view))
                .to_owned()
        } else {
            self.symbol_to_string(name)
        }
    }

    /// Whether `name` is a locale-projected method called on a `meus`/`tuus` view receiver.
    fn directional_view_projects_method(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        names: &FxHashMap<DefId, Symbol>,
    ) -> bool {
        let spelling = self.interner.resolve(name);
        if !radix_intrinsics::SERMO_VIEW_METHODS
            .iter()
            .any(|entry| entry.faber_name == spelling)
        {
            return false;
        }
        let Some(mut ty) = receiver.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Ref(_, inner) | Type::Option(inner) | Type::Alias(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Struct(def_id) => {
                    return matches!(
                        self.builtin_frame_family(*def_id, names),
                        Some(FrameFamily::Meus | FrameFamily::Tuus)
                    );
                }
                _ => return false,
            }
        }
    }

    /// Identify a directional-view constructor method on a builtin `sermo` receiver.
    fn sermo_view_method(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        names: &FxHashMap<DefId, Symbol>,
    ) -> Option<FrameFamily> {
        let view = match FrameFamily::from_latin(self.interner.resolve(name))? {
            view @ (FrameFamily::Meus | FrameFamily::Tuus) => view,
            FrameFamily::Sermo | FrameFamily::Scrinium => return None,
        };
        let mut ty = receiver.ty?;
        loop {
            match self.types.get(ty) {
                Type::Ref(_, inner) | Type::Option(inner) | Type::Alias(_, inner) => ty = *inner,
                Type::Struct(def_id)
                    if self.builtin_frame_family(*def_id, names) == Some(FrameFamily::Sermo) =>
                {
                    return Some(view);
                }
                _ => return None,
            }
        }
    }

    /// Whether a method-call receiver and method name project through the
    /// intrinsic catalog's locale table rather than keeping their raw symbol.
    ///
    /// Delegates receiver-family membership to `radix_intrinsics::receivers_for_type`
    /// so new intrinsic receivers (`Heap`, `PolicyFloat`, `RangedFloat`, `Bits`, …)
    /// cannot drift out of sync with Faber re-emission. `Type::Space` admits both
    /// catalog intrinsics and user-defined methods, so only cataloged space
    /// intrinsics project there. Internal `__faber_glyph_round:` markers always
    /// project so float-constrained type parameters strip the sentinel too.
    fn receiver_projects_intrinsic(&self, receiver: &HirExpression, name: Symbol) -> bool {
        let raw = self.interner.resolve(name);
        if raw.starts_with("__faber_glyph_round:") {
            return true;
        }
        let Some(mut ty) = receiver.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Ref(_, inner) | Type::Option(inner) | Type::Alias(_, inner) => ty = *inner,
                Type::Union(members) if members.len() == 2 => {
                    let has_none = members.iter().any(|member| {
                        matches!(self.types.get(*member), Type::Primitive(Primitive::None))
                    });
                    let payload = members.iter().find(|member| {
                        !matches!(self.types.get(**member), Type::Primitive(Primitive::None))
                    });
                    if has_none && let Some(inner) = payload {
                        ty = *inner;
                    } else {
                        return false;
                    }
                }
                Type::Applied(base, _) => ty = *base,
                Type::Space(_) => {
                    return radix_intrinsics::lookup_method_named(
                        radix_intrinsics::IntrinsicReceiver::Space,
                        raw,
                    )
                    .is_some();
                }
                Type::Point(_) => {
                    return radix_intrinsics::lookup_method_named(
                        radix_intrinsics::IntrinsicReceiver::Point,
                        raw,
                    )
                    .is_some();
                }
                other => return !radix_intrinsics::receivers_for_type(other).is_empty(),
            }
        }
    }
}

/// Extract the numerator reduction node of an expanded axis `Mean` expression.
fn mean_sugar_reduction_node(expr: &HirExpression) -> Option<&HirExpression> {
    let div_expr = match &expr.kind {
        HirExpressionKind::Binary(..) => expr,
        HirExpressionKind::Block(block) => strip_conversion_wrappers(block.expr.as_deref()?),
        _ => return None,
    };
    let HirExpressionKind::Binary(
        radix_hir::HirBinOp::Div | radix_hir::HirBinOp::HadamardDiv | radix_hir::HirBinOp::TrueDiv,
        numerator,
        _,
    ) = &div_expr.kind
    else {
        return None;
    };
    Some(strip_conversion_wrappers(numerator))
}

/// Look up the initializer of a compiler-hoisted local binding inside `block`.
fn find_block_local_init(block: &radix_hir::HirBlock, def_id: DefId) -> Option<&HirExpression> {
    block.statements.iter().find_map(|statement| {
        let HirStatementKind::Local(local) = &statement.kind else {
            return None;
        };
        (local.def_id == def_id)
            .then_some(local.init.as_ref())
            .flatten()
    })
}

/// The stored value with the checker's implicit conversion and widening nodes stripped.
fn strip_store_wrappers(mut value: &HirExpression) -> &HirExpression {
    loop {
        match &value.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => value = source,
            HirExpressionKind::Widen { operand, .. } => value = operand,
            _ => return value,
        }
    }
}

/// Write a signed/unsigned `u64` integer as Unicode superscript glyphs (`⁻`, `⁰`–`⁹`).
fn write_superscript_exponent(negative: bool, value: u64, writer: &mut CodeWriter) {
    if negative {
        writer.write("⁻");
    }
    for ch in value.to_string().chars() {
        let sup = match ch {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            _ => continue,
        };
        let mut buf = [0u8; 4];
        writer.write(sup.encode_utf8(&mut buf));
    }
}

/// Peel consecutive conversion, shaped-conversion, and widening nodes from an axis-sugar numerator.
fn strip_conversion_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Conversion { source, .. } => expr = source,
            HirExpressionKind::ShapedConversion(shaped) => expr = &shaped.source,
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            _ => return expr,
        }
    }
}

/// Clone a supported place/twin subtree and substitute its hoisted temporary paths.
fn inline_place_temps(
    expr: &HirExpression,
    temps: &FxHashMap<DefId, HirExpression>,
) -> HirExpression {
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && let Some(init) = temps.get(def_id)
    {
        return init.clone();
    }
    let kind = match &expr.kind {
        HirExpressionKind::Field(base, name) => {
            HirExpressionKind::Field(Box::new(inline_place_temps(base, temps)), *name)
        }
        HirExpressionKind::Deref(base) => {
            HirExpressionKind::Deref(Box::new(inline_place_temps(base, temps)))
        }
        HirExpressionKind::Index(base, index) => HirExpressionKind::Index(
            Box::new(inline_place_temps(base, temps)),
            Box::new(inline_place_temps(index, temps)),
        ),
        HirExpressionKind::Binary(op, lhs, rhs) => HirExpressionKind::Binary(
            *op,
            Box::new(inline_place_temps(lhs, temps)),
            Box::new(inline_place_temps(rhs, temps)),
        ),
        HirExpressionKind::Unary(op, operand) => {
            HirExpressionKind::Unary(*op, Box::new(inline_place_temps(operand, temps)))
        }
        other => other.clone(),
    };
    HirExpression {
        id: expr.id,
        kind,
        ty: expr.ty,
        span: expr.span,
    }
}
