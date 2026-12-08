//! Call, method, glyph-sugar, postfix-chain, numeric-twin, and axis-sugar emission.
//!
//! Covers `Call`, `MethodCall`, `Field`, `Index`, `OptionalChain`, `NonNull`, `finge`
//! variant constructions, and the read-only presentation probes shared with `ops.rs`
//! (`numeric_twin_call`, `hoisted_numeric_twin`, `axis_sugar_call`).

use super::EmitEnv;
use crate::state::ExprWitnessFlags;
use crate::surface::{FrameFamily, KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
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
    member: "?.",
    index_open: "?[",
    call_open: "?(",
};

/// Asserting tail openers; the assertion is part of the access/call boundary.
const NON_NULL_CHAIN: PostfixChainPrefixes = PostfixChainPrefixes {
    member: "!.",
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
    /// `None` is the synthetic `Value` receiver introduced for `base!.method(...)`,
    /// not a failed lookup. That enclosing method-call arm writes `!.` itself;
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
        // `base!.method(..)`: the receiver is the bare assertion, so
        // the authored `!.` boundary is written in place of `.`.
        if let HirExpressionKind::NonNull(base, HirNonNullKind::Value) = &receiver.kind {
            self.write_expr_prec_env(base, 13, env, writer);
            writer.write("!.");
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

    /// Recover authored glyph method calls (`⊔`/`⊓`, `⊂`/`⊆`/`⊃`/`⊇`, `⌊⌋`/`⌈⌉`/`⌊⌉`, `∜`, `√`/`∛`, `sin`, `⊺`).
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

        if is_glyph
            && args.len() == 1
            && matches!(self.interner.resolve(name), "maximus" | "minimus")
        {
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
        if is_glyph
            && args.len() == 1
            && let Some(op) = self.inclusion_glyph_op(name)
        {
            self.write_expr_prec_env(receiver, 5, env, writer);
            writer.write(op);
            self.write_expr_prec_env(&args[0].expr, 5, env, writer);
            return true;
        }
        if !args.is_empty() {
            return false;
        }
        if is_glyph && let Some((open, close)) = self.rounding_delimiters(name, env.surface) {
            writer.write(open);
            self.write_expr_env(receiver, env, writer);
            writer.write(close);
            return true;
        }
        if is_radical_quarta && let Some(operand) = Self::radical_quarta_operand(receiver) {
            // Authored `∜ x`: lowering nested two `radix` calls and recorded only the outer id.
            writer.write("∜ ");
            self.write_expr_prec_env(operand, 12, env, writer);
            return true;
        }
        if !is_glyph {
            return false;
        }
        if !is_radical_quarta && let Some(prefix) = self.radical_prefix(name, env.surface) {
            writer.write(prefix);
            writer.write(" ");
            self.write_expr_prec_env(receiver, 12, env, writer);
            return true;
        }
        if let Some(word) = self.math_prefix_word(name, env.surface) {
            writer.write(&word);
            // TeX style: `sin x` and nested prefixes (`sin cos x`, `tan √ y`)
            // stay bare; grouped operands (`sin(x + y)`, `sin(-x)`) are tight (#5707).
            if self.is_bare_prefix_operand(receiver, env.surface) {
                writer.write(" ");
                self.write_expr_prec_env(receiver, 11, env, writer);
            } else {
                if !self.operand_needs_parens(receiver, 12) {
                    writer.write(" ");
                }
                self.write_expr_prec_env(receiver, 12, env, writer);
            }
            return true;
        }
        if self.interner.resolve(name) == "__faber_glyph_imaginary" {
            self.write_expr_prec_env(receiver, 13, env, writer);
            writer.write(" ⅈ");
            return true;
        }
        // Authored `x ⊺`: typecheck rewrote the glyph marker to the transpose intrinsic.
        self.write_expr_prec_env(receiver, 13, env, writer);
        writer.write(" ⊺");
        true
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

    /// Emit an optional-chaining expression (`object?.member`, `object?[idx]`, `object?(args)`).
    pub(super) fn write_optional_chain_expr<S: KeywordSurface>(
        &self,
        object: &HirExpression,
        chain: &HirOptionalChainKind,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(object, 13, env, writer);
        self.write_postfix_chain_tail(
            OPTIONAL_CHAIN,
            chain.into(),
            object,
            self.receiver_projects_intrinsic(object),
            env,
            writer,
        );
    }

    /// Emit a non-null assertion chain (`object!.member`, `object![idx]`, `object!(args)`).
    pub(super) fn write_non_null_expr<S: KeywordSurface>(
        &self,
        object: &HirExpression,
        chain: &HirNonNullKind,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec_env(object, 13, env, writer);
        if let Some(tail) = PostfixChainTail::after_assertion(chain) {
            self.write_postfix_chain_tail(
                NON_NULL_CHAIN,
                tail,
                object,
                self.receiver_projects_intrinsic(object),
                env,
                writer,
            );
        }
    }

    /// Emit one optional/asserting tail after the caller has rendered its receiver.
    fn write_postfix_chain_tail<S: KeywordSurface>(
        &self,
        prefixes: PostfixChainPrefixes,
        tail: PostfixChainTail<'_>,
        object: &HirExpression,
        receiver_projects_intrinsic: bool,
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
                } else if receiver_projects_intrinsic {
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
                    writer.write(operand);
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

    /// Resolve a variant constructor's spelling: authored path, qualified local, or imported/def name.
    fn resolve_variant_spelling<S: KeywordSurface>(
        &self,
        variant_def: DefId,
        env: &EmitEnv<'_, S>,
    ) -> String {
        self.presentation
            .decls
            .authored_variant_spellings
            .get(&variant_def)
            .and_then(|spelling| {
                self.localize_fault_variant_path(spelling, env.names, env.surface)
                    .or_else(|| Some(spelling.clone()))
            })
            .or_else(|| {
                self.module_defs
                    .qualified_local_variants
                    .get(&variant_def)
                    .cloned()
            })
            .unwrap_or_else(|| self.name_for_def_imported(variant_def, env.names))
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
                        radix_semantic::passes::in_place_binary_twin_name(*op)?,
                        Some(argument),
                    )),
                    HirExpressionKind::Unary(op, _) => Some((
                        place,
                        radix_semantic::passes::in_place_unary_twin_name(*op)?,
                        None,
                    )),
                    _ => None,
                }
            }
            HirExpressionKind::Binary(op, receiver, argument) => Some((
                receiver,
                radix_semantic::passes::binary_twin_name(*op)?,
                Some(argument),
            )),
            HirExpressionKind::Unary(op, receiver) => Some((
                receiver,
                radix_semantic::passes::unary_twin_name(*op)?,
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
                radix_semantic::passes::in_place_binary_twin_name(*op)?,
                Some((**argument).clone()),
            ),
            HirExpressionKind::Unary(op, _) => {
                (radix_semantic::passes::in_place_unary_twin_name(*op)?, None)
            }
            _ => return None,
        };
        Some((inline_place_temps(place, &temps), name, argument))
    }

    /// A rounding method call (`floor`, `ceil`, `round` twins) whose receiver
    /// binds looser than the postfix chain, with its glyph delimiters.
    pub(super) fn parenthesized_rounding_receiver<'e>(
        &self,
        expr: &'e HirExpression,
        surface: &impl KeywordSurface,
    ) -> Option<(&'e HirExpression, &'static str, &'static str)> {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, _) = &expr.kind else {
            return None;
        };
        if !type_args.is_empty()
            || !args.is_empty()
            || self
                .presentation
                .expr_surface
                .has_flag(expr.id, ExprWitnessFlags::GLYPH)
        {
            return None;
        }
        if self.expr_precedence(receiver) > 13 {
            return None;
        }
        let (open, close) = self.rounding_delimiters(*name, surface)?;
        Some((&**receiver, open, close))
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

    /// Whether `expr` is a glyph-authored math-word or radical prefix, which
    /// formats bare (`sin cos x`, `tan √ y`) without grouping parens (#5707).
    fn is_bare_prefix_operand<S: KeywordSurface>(&self, expr: &HirExpression, surface: &S) -> bool {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => self.is_bare_prefix_operand(source, surface),
            HirExpressionKind::Widen { operand, .. } => {
                self.is_bare_prefix_operand(operand, surface)
            }
            HirExpressionKind::MethodCall(_, name, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && self
                        .presentation
                        .expr_surface
                        .has_flag(expr.id, ExprWitnessFlags::GLYPH) =>
            {
                self.math_prefix_word(*name, surface).is_some()
                    || self.radical_prefix(*name, surface).is_some()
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
        } else if self.receiver_projects_intrinsic(receiver)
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

    /// Whether a method-call receiver expression denotes an intrinsic-capable receiver.
    fn receiver_projects_intrinsic(&self, receiver: &HirExpression) -> bool {
        let Some(mut ty) = receiver.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Ref(_, inner) | Type::Option(inner) | Type::Alias(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                ty => {
                    return matches!(
                        ty,
                        Type::Array(_)
                            | Type::BoundedArray { .. }
                            | Type::RangedArray { .. }
                            | Type::Queue(_)
                            | Type::BoundedQueue { .. }
                            | Type::Stack(_)
                            | Type::BoundedStack { .. }
                            | Type::BoundedString { .. }
                            | Type::BoundedAscii { .. }
                            | Type::BoundedBytes { .. }
                            | Type::Map(_, _)
                            | Type::Ledger(_, _)
                            | Type::Set(_)
                            | Type::Tensor(_, _)
                            | Type::Matrix(_, _)
                            | Type::Vector(_, _)
                            | Type::Sparse(_, _)
                            | Type::Range(..)
                            | Type::Atomic(_)
                            | Type::Complex(_)
                            | Type::SizedNumeric(_, _)
                            | Type::ModularWord(_)
                            | Type::Primitive(
                                Primitive::Bytes
                                    | Primitive::Ascii
                                    | Primitive::String
                                    | Primitive::Regex
                                    | Primitive::Match
                                    | Primitive::Int
                                    | Primitive::Float
                            )
                    );
                }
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

/// Peel consecutive conversion nodes from an axis-sugar numerator.
fn strip_conversion_wrappers(mut expr: &HirExpression) -> &HirExpression {
    while let HirExpressionKind::Conversion { source, .. } = &expr.kind {
        expr = source;
    }
    expr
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
