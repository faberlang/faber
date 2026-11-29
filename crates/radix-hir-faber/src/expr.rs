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

use crate::surface::{FrameFamily, KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut,
};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirCallArg, HirCape, HirConversioTarget, HirExpression,
    HirExpressionKind, HirFieldStep, HirLiteral, HirNonNullKind, HirObjectField, HirObjectKey,
    HirOptionalChainKind, HirOwnerRef, HirStatement, HirStatementKind, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Span, Symbol, TokenKind};
use radix_types::{Primitive, Type, TypeId};

use crate::ops::binop_left_associative;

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

fn loop_binder_keyword(mutable: bool, surface: &impl KeywordSurface) -> &str {
    surface.contextual_keyword(if mutable { "varia" } else { "sit" })
}

/// Emit immutable or mutable loop-binder markers in the selected reader surface.
///
/// English composes mutability as `let mut`; Latin has the single `sit` / `varia`
/// marker pair. Other localized surfaces follow their `sit` and `varia` rows.
fn write_loop_binder_marker(writer: &mut CodeWriter, mutable: bool, surface: &impl KeywordSurface) {
    if mutable {
        let immutable = surface.contextual_keyword("sit");
        if immutable != "sit" {
            writer.write(immutable);
            writer.write(" ");
        }
        writer.write(surface.contextual_keyword("varia"));
    } else {
        writer.write(surface.contextual_keyword("sit"));
    }
}

/// Source clause extracted from one level of a carried-state reduction nest.
enum CarriedLevelSource<'a> {
    /// Ordinary single-source `from` / `ref` / `range` (or implied-range) clause.
    Single {
        mode: radix_hir::HirIteraMode,
        iter: &'a HirExpression,
    },
    /// Lockstep `from s0 and s1 ...` series.
    Lockstep(&'a [HirExpression]),
    /// Legacy comma-separated range product.
    Ranges(&'a [HirExpression]),
}

/// Binder shape extracted from one level of a carried-state reduction nest.
enum CarriedLevelBinder<'a> {
    /// Single element binder (possibly synthetic when authored as `?` or omitted).
    Single(Symbol),
    /// Authored array/object destructuring pattern re-sugared from leading locals.
    Destructure(&'a radix_hir::HirDestructurePattern),
    /// Lockstep binder series joined with `et`.
    Lockstep(&'a [(DefId, Symbol)]),
    /// Range-product binder series joined with `,`.
    Ranges(&'a [(DefId, Symbol)]),
}

/// One level of a carried-state reduction head rebuilt from `levels`/`nest`.
struct CarriedReduceLevel<'a> {
    source: CarriedLevelSource<'a>,
    coordinates: Vec<(DefId, Symbol)>,
    binder: CarriedLevelBinder<'a>,
    mutable: bool,
}

/// Leaf body of a carried-state reduction together with the statement offset
/// past any re-sugared destructuring locals.
enum CarriedLeafBody<'a> {
    Borrowed(&'a HirBlock, usize),
    Owned(HirBlock, usize),
}

impl CarriedLeafBody<'_> {
    fn as_parts(&self) -> (&HirBlock, usize) {
        match self {
            Self::Borrowed(block, start) => (block, *start),
            Self::Owned(block, start) => (block, *start),
        }
    }
}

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

impl super::FaberCodegen<'_> {
    /// Whether an indexed receiver is a map with a tuple key.
    ///
    /// Peel receiver aliases/references and key aliases only. Missing expression
    /// type or any other shape returns false; the caller then keeps normal index
    /// syntax instead of guessing that a tuple came from a composite-key list.
    fn is_tuple_keyed_map(&self, object: &HirExpression) -> bool {
        let Some(mut ty) = object.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => {
                    ty = *inner;
                }
                radix_types::Type::Map(key, _) => {
                    let mut key = *key;
                    while let radix_types::Type::Alias(_, inner) = self.types.get(key) {
                        key = *inner;
                    }
                    return matches!(self.types.get(key), radix_types::Type::Tuple(_));
                }
                _ => return false,
            }
        }
    }

    /// Write the ` via HINT` clause of a `↤` conversion-directed assignment.
    ///
    /// The clause sits after the source and before the `⊥` default, the same
    /// single-hint slot a `↦ T via HINT` conversion prints. An empty slice emits
    /// nothing; only the first hint is used, relying on the parser's single-hint
    /// contract rather than diagnosing extra entries here. Recognized policy
    /// keys localize through the output pack surface; unknown symbols fall back
    /// to their interned text.
    pub(super) fn write_conversion_assign_via(
        &self,
        params: &[Symbol],
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(hint) = params.first() {
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Via));
            writer.write(" ");
            let hint_text = self.symbol_to_string(*hint);
            if let Some(policy) = radix_syntax::ConversioPolicy::from_key(&hint_text) {
                writer.write(surface.contextual_keyword(policy.keyword_key()));
            } else {
                writer.write(&hint_text);
            }
        }
    }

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
        // An implicit store conversion is the checker's, not the author's:
        // retaining it would expose a conversion absent from the source.
        if let HirExpressionKind::Conversio {
            implicit: Some(_),
            source,
            ..
        } = &expr.kind
        {
            self.write_expr_prec(source, parent_prec, names, surface, writer);
            return;
        }
        // Implicit bounded-to-unbounded widening is likewise not authored syntax.
        if let HirExpressionKind::Widen { operand, .. } = &expr.kind {
            self.write_expr_prec(operand, parent_prec, names, surface, writer);
            return;
        }
        // An inferred-constructor hole `_ { … }` the checker rewrote prints as
        // the hole: the tensor zero is `_ {}`, a map or `json` literal is the
        // literal behind a leading `_`, and a genus or record constructor
        // writes `_` for its type name (see `write_verte_expr`).
        if self.inferred_constructor_ids.contains(&expr.id) {
            match &expr.kind {
                HirExpressionKind::MethodCall(..) | HirExpressionKind::Vacua => {
                    writer.write("_ {}");
                    return;
                }
                HirExpressionKind::Literal(HirLiteral::JsonValor(_)) => writer.write("_ "),
                // `_ [ … ]` the checker rewrote to an array or tuple: the
                // hole's type form still sits under the node id. A bare
                // `[ … ]` into a tuple cell has no such form and prints bare.
                HirExpressionKind::Array(_) | HirExpressionKind::Tuple(..)
                    if self.authored_type_forms.contains_key(&HirTypeSite {
                        owner: HirOwnerRef::Hir(expr.id),
                        slot: HirTypeSlot::AscriptionTarget,
                    }) =>
                {
                    writer.write("_ ");
                }
                // A bracket literal the checker rewrote into the
                // `array ↦ set` conversion: print the authored bracket form —
                // `_ [ … ]` when the hole's type form sits under this node id,
                // the bare `[ … ]` otherwise — never the conversion spelling.
                HirExpressionKind::Conversio { source, .. } => {
                    if self.authored_type_forms.contains_key(&HirTypeSite {
                        owner: HirOwnerRef::Hir(expr.id),
                        slot: HirTypeSlot::AscriptionTarget,
                    }) {
                        writer.write("_ ");
                    }
                    self.write_expr_prec(source, parent_prec, names, surface, writer);
                    return;
                }
                _ => {}
            }
        }
        // An `empty` the checker rewrote into the typed zero prints as the
        // authored literal, not as the `Type {}` it became.
        if self.empty_dense_ids.contains(&expr.id) {
            writer.write(surface.contextual_keyword("vacua"));
            return;
        }
        let expr_prec = self.expr_precedence(expr);
        let needs_parens = expr_prec <= parent_prec && parent_prec != 0;
        if needs_parens {
            writer.write("(");
        }

        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if self.self_def_ids.contains(def_id) {
                    // A `Path` to a struct/enum def in value position can only
                    // come from `ego` (self): a bare type name is not a value.
                    // Print the localized self keyword instead of the type name.
                    writer.write(surface.keyword(TokenKind::Ego));
                } else if let Some(spelling) = self
                    .authored_variant_spellings
                    .get(def_id)
                    .or_else(|| self.qualified_local_variants.get(def_id))
                {
                    // Lowering keeps only the resolved variant `DefId`; use the
                    // captured source path when present, or the necessary union
                    // qualifier when a local variant name is ambiguous.
                    writer.write(
                        &self
                            .localize_fault_variant_path(spelling, names, surface)
                            .unwrap_or_else(|| spelling.clone()),
                    );
                } else {
                    writer.write(&self.name_for_def_imported(*def_id, names));
                }
            }
            HirExpressionKind::Literal(_) if let Some(path) = self.insere_exprs.get(&expr.id) => {
                // A folded build-time embed must retain its authored path, not its payload.
                self.write_insere(*path, surface, writer);
            }
            HirExpressionKind::Insere(path) => self.write_insere(*path, surface, writer),
            // Handled before the match (transparent); kept total.
            HirExpressionKind::Widen { operand, .. } => {
                self.write_expr_prec(operand, parent_prec, names, surface, writer);
            }
            HirExpressionKind::Literal(HirLiteral::FloatText { text, .. })
                if self.glyph_ids.contains(&expr.id)
                    && let Some(atom) = [radix_lexer::MathAtom::Pi]
                        .into_iter()
                        .find(|atom| atom.digits() == self.interner.resolve(*text)) =>
            {
                // Authored `π`: lowering gave it the atom's digits and
                // recorded the node id; the glyph is the authored surface.
                writer.write(&atom.glyph().to_string());
            }
            HirExpressionKind::Literal(lit) => self.write_literal(lit, surface, writer),
            // `lege`/`lineam` are two distinct reads: bare whole-input `lege`
            // versus the line-oriented `lineam`. The lowered flag carries the
            // authored mode, so emission must restore the matching word or the
            // re-emitted source silently changes meaning.
            HirExpressionKind::ReadLine(is_line) => {
                let key = if *is_line { "lineam" } else { "lege" };
                writer.write(surface.contextual_keyword(key));
            }
            HirExpressionKind::Assign(..)
            | HirExpressionKind::Binary(..)
            | HirExpressionKind::Unary(..)
                if let Some((receiver, canonical, argument)) = self.numeric_twin_call(expr) =>
            {
                // A witnessed call must reach this arm before ordinary operator
                // spelling; otherwise its presentation would be lost despite the
                // call-like precedence selected by `ops.rs`.
                // Authored numeric twin (`a.add(2)`, `x.added(y)`,
                // `x.negated()`): typecheck desugared the call to the
                // assignment or operator and kept the node id; restore the
                // method spelling in the reader locale.
                self.write_twin_call(receiver, canonical, argument, names, surface, writer);
            }
            HirExpressionKind::Binary(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::Scan { .. }
                if let Some((source, sugar)) = self.axis_sugar_call(expr) =>
            {
                // Authored axis reduction (`t.sum(axis n)` /
                // `t.media(axis n)`): typecheck kept the authored call's id on
                // the expansion node; print the call, not the reduction.
                self.write_axis_sugar_call(source, &sugar, names, surface, writer);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let op_prec = self.binop_precedence(*op);
                // Left operands of left-associative tiers re-parse identically
                // without parens (`a + b + c`); the parenthesized form after a
                // statement-head callee (`scribe (a + b) + c`) is call syntax.
                let lhs_prec = if binop_left_associative(*op) {
                    op_prec.saturating_sub(1)
                } else {
                    op_prec
                };
                // A following logical AND is reserved for reduction sources.
                // Keep the result grouped, even when the reduction has no body.
                if *op == radix_hir::HirBinOp::And
                    && matches!(lhs.kind, HirExpressionKind::Reduction { .. })
                    && self.axis_sugar_call(lhs).is_none()
                {
                    writer.write("(");
                    self.write_expr(lhs, names, surface, writer);
                    writer.write(")");
                } else {
                    self.write_expr_prec(lhs, lhs_prec, names, surface, writer);
                }
                writer.write(" ");
                writer.write(&self.binop_to_faber(*op, surface));
                // An authored `coalesce each` keeps its modifier.
                if *op == radix_hir::HirBinOp::Coalesce && self.coalesce_each_ids.contains(&expr.id)
                {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("singula"));
                }
                writer.write(" ");
                self.write_expr_prec(rhs, op_prec, names, surface, writer);
            }
            HirExpressionKind::Unary(op, operand) => {
                writer.write(&self.unop_to_faber(*op, surface));
                self.write_expr_prec(operand, 12, names, surface, writer);
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                // Postfix expression forms bind tighter than every infix form
                // currently emitted by this backend.
                if let HirExpressionKind::Path(def_id) = &callee.kind
                    && self.variant_def_ids.contains(def_id)
                {
                    self.write_finge_construction(*def_id, type_args, args, names, surface, writer);
                } else {
                    self.write_expr_prec(callee, 13, names, surface, writer);
                    self.write_call_type_args(type_args, names, surface, writer);
                    writer.write("(");
                    self.write_call_args(args, names, surface, writer);
                    writer.write(")");
                }
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.glyph_ids.contains(&expr.id)
                    && type_args.is_empty()
                    && args.len() == 1
                    && matches!(self.interner.resolve(*name), "maximus" | "minimus") =>
            {
                self.write_expr_prec(receiver, 9, names, surface, writer);
                writer.write(if self.interner.resolve(*name) == "maximus" {
                    " ⊔ "
                } else {
                    " ⊓ "
                });
                self.write_expr_prec(&args[0].expr, 10, names, surface, writer);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && self.glyph_ids.contains(&expr.id)
                    && let Some((open, close)) = self.rounding_delimiters(*name, surface) =>
            {
                // Authored `⌊x⌋` / `⌈x⌉` / `⌊x⌉`: lowering recorded the node
                // id, typecheck rewrote the marker to the rounding twin and
                // kept the id; the delimiters are the authored surface.
                writer.write(open);
                self.write_expr(receiver, names, surface, writer);
                writer.write(close);
            }
            HirExpressionKind::MethodCall(receiver, _, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && self.radical_quarta_ids.contains(&expr.id)
                    && let Some(operand) = Self::radical_quarta_operand(receiver) =>
            {
                // Authored `∜ x`: lowering nested two `radix` calls and
                // recorded only the outer id. The operand sits under the
                // inner call, and the glyph is the authored surface. A
                // radical binds like unary `-`.
                writer.write("∜ ");
                self.write_expr_prec(operand, 12, names, surface, writer);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && self.glyph_ids.contains(&expr.id)
                    && !self.radical_quarta_ids.contains(&expr.id)
                    && let Some(prefix) = self.radical_prefix(*name, surface) =>
            {
                // Authored `√ x` / `∛ x`: lowering recorded the node id and
                // typecheck rewrote the marker to the radical twin; the prefix
                // glyph is the authored surface. The `radical_quarta_ids`
                // exclusion keeps an authored `∜` (nested `.sqrt().sqrt()`
                // under the same `radix` name) out of this arm so it never
                // prints as `√ √`. A radical binds like unary `-`, so a looser
                // operand keeps its parentheses.
                writer.write(prefix);
                writer.write(" ");
                self.write_expr_prec(receiver, 12, names, surface, writer);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && self.glyph_ids.contains(&expr.id)
                    && let Some(word) = self.math_prefix_word(*name, surface) =>
            {
                // Authored `sin x`: lowering recorded the node id with the
                // glyph ids; the word is the output pack's method spelling.
                // It binds like a radical, so a looser operand keeps its
                // parentheses.
                writer.write(&word);
                writer.write(" ");
                self.write_expr_prec(receiver, 12, names, surface, writer);
            }
            HirExpressionKind::MethodCall(receiver, _, type_args, args, _)
                if type_args.is_empty() && args.is_empty() && self.glyph_ids.contains(&expr.id) =>
            {
                // Authored `x ⊺`: typecheck rewrote the glyph marker to the
                // transpose intrinsic and kept the node id; a compound
                // receiver parenthesizes through the postfix precedence.
                self.write_expr_prec(receiver, 13, names, surface, writer);
                writer.write(" ⊺");
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if let Some(ty) = self.typed_zero_tensor(receiver, *name, type_args, args) =>
            {
                // The typed zero `Type {}`: lowering synthesizes a `crea`
                // call on a pre-typed `vacua` receiver; restore the authored
                // empty-braces spelling.
                self.write_typed_zero(expr.id, ty, names, surface, writer);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _) => {
                // `base!.method(..)`: the receiver is the bare assertion, so
                // the authored `!.` boundary is written in place of `.`.
                if let HirExpressionKind::NonNull(base, HirNonNullKind::Value) = &receiver.kind {
                    self.write_expr_prec(base, 13, names, surface, writer);
                    writer.write("!.");
                } else {
                    self.write_expr_prec(receiver, 13, names, surface, writer);
                    writer.write(".");
                }
                let method_name = self.method_spelling(receiver, *name, names, surface);
                writer.write(&method_name);
                self.write_call_type_args(type_args, names, surface, writer);
                writer.write("(");
                self.write_call_args(args, names, surface, writer);
                writer.write(")");
            }
            HirExpressionKind::Field(object, name) => {
                match &object.kind {
                    // `ego` and the type name both lower to `Path(genus)`; a
                    // read of a static field through it is the authored
                    // type-qualified read, so the type name is the receiver.
                    HirExpressionKind::Path(def_id)
                        if self.static_fields.contains(&(*def_id, *name)) =>
                    {
                        writer.write(&self.name_for_def_imported(*def_id, names));
                    }
                    _ => self.write_expr_prec(object, 13, names, surface, writer),
                }
                writer.write(".");
                writer.write(&self.symbol_to_string(*name));
            }
            HirExpressionKind::Index(object, index) => {
                self.write_expr_prec(object, 13, names, surface, writer);
                // A by-label read on a labeled tuple was lowered to the same
                // constant-index node as `p[1]`; the recorded label restores
                // the authored `.gw`. Index reads keep their bracket form.
                if let Some(label) = self.tuple_label_accesses.get(&expr.id) {
                    writer.write(".");
                    writer.write(&self.symbol_to_string(*label));
                } else if let HirExpressionKind::Tuple(parts, None) = &index.kind
                    && self.is_tuple_keyed_map(object)
                {
                    // Composite-key lookup `m[[k1, k2]]`: the checker
                    // rewrote the authored bracket list into the key tuple;
                    // restore the bracket list, not an `iuncta<…>` prefix.
                    writer.write("[[");
                    for (idx, part) in parts.iter().enumerate() {
                        if idx > 0 {
                            writer.write(", ");
                        }
                        self.write_expr(part, names, surface, writer);
                    }
                    writer.write("]]");
                } else {
                    writer.write("[");
                    self.write_expr(index, names, surface, writer);
                    writer.write("]");
                }
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                self.write_expr_prec(call, 12, names, surface, writer);
                writer.write(" ∇");
                if !selected_arguments.is_empty() {
                    writer.write(" [");
                    for (index, selector) in selected_arguments.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        self.write_expr(selector, names, surface, writer);
                    }
                    writer.write("]");
                }
            }
            HirExpressionKind::OptionalChain(object, chain) => {
                self.write_expr_prec(object, 13, names, surface, writer);
                self.write_postfix_chain_tail(
                    OPTIONAL_CHAIN,
                    chain.into(),
                    self.receiver_projects_intrinsic(object),
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.write_expr_prec(object, 13, names, surface, writer);
                if let Some(tail) = PostfixChainTail::after_assertion(chain) {
                    self.write_postfix_chain_tail(
                        NON_NULL_CHAIN,
                        tail,
                        self.receiver_projects_intrinsic(object),
                        names,
                        surface,
                        writer,
                    );
                }
            }
            HirExpressionKind::Block(..)
                if let Some((receiver, canonical, argument)) = self.hoisted_numeric_twin(expr) =>
            {
                // Authored effect-hoisted in-place twin (`xs[f()].add(2)`):
                // typecheck pinned the place's effects to temporaries inside
                // a block; inline them back and restore the method spelling.
                self.write_twin_call(
                    &receiver,
                    canonical,
                    argument.as_ref(),
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::Block(block) => {
                // A plain `fac { }` body is a breakable scope: `rumpe` exits
                // the block, not the enclosing loop. Dropping the keyword
                // would change what `rumpe`/`perge` target.
                if let Some(kind) = block.breakable
                    && kind.is_scope()
                {
                    writer.write(surface.contextual_keyword("fac"));
                    if let Some(modifier) = kind.fac_modifier_key() {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword(modifier));
                    }
                    writer.write(" ");
                }
                writer.writeln("{");
                writer.indented(|writer| {
                    self.write_block(block, names, surface, writer);
                    self.write_block_end_trivia(block, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch: None,
                else_block,
            } => {
                // Guard statements (`requirit`/`reice`) lower to this exact
                // shape; the presentation id set marks which `Si` nodes came
                // from a guard so authored look-alikes stay braced.
                if else_block.is_none()
                    && self.guard_si_ids.contains(&expr.id)
                    && self.write_guard_stmt(cond, then_block, names, surface, writer)
                {
                    if needs_parens {
                        writer.write(")");
                    }
                    return;
                }
                if self.write_check_ballot(
                    cond,
                    then_block,
                    else_block.as_ref(),
                    names,
                    surface,
                    writer,
                ) {
                    if needs_parens {
                        writer.write(")");
                    }
                    return;
                }
                self.write_si_chain(
                    cond,
                    then_block,
                    None,
                    else_block.as_ref(),
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch: Some(catch),
                else_block,
            } => {
                self.write_si_chain(
                    cond,
                    then_block,
                    Some(catch.as_ref()),
                    else_block.as_ref(),
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::Handled { body, catch } => {
                self.write_handled_expr(body, catch, names, surface, writer);
            }
            // A capture boundary needs its own `capta` form, not an ordinary
            // block: the block tail is the captured success value.
            HirExpressionKind::Trap(body) => {
                writer.write(surface.keyword(TokenKind::Trap));
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(body, names, surface, writer);
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
            }
            // Lowering supplies a statement-free trap body with the call as its
            // tail. Only that tail is printed; this arm does not validate or emit
            // other body contents. The default is a unary-level operand, as for
            // a conversion default, so a looser expression must stay grouped.
            HirExpressionKind::CallDefault { body, default, .. } => {
                if let Some(call) = body.expr.as_deref() {
                    self.write_expr_prec(call, 13, names, surface, writer);
                }
                writer.write(" ⊥ ");
                self.write_expr_prec(default, 12, names, surface, writer);
            }
            HirExpressionKind::Discerne {
                scrutinees,
                arms,
                exhaustive,
            } => {
                // Authored `elige` (en `switch`) lowers to this shape; the
                // presentation id set marks which `Discerne` nodes came from
                // one so authored vocabulary re-emits instead of `discerne`.
                let authored_elige =
                    !*exhaustive && scrutinees.len() == 1 && self.elige_expr_ids.contains(&expr.id);
                writer.write(if authored_elige {
                    surface.contextual_keyword("elige")
                } else {
                    surface.contextual_keyword("discerne")
                });
                if *exhaustive {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("omnia"));
                }
                writer.write(" ");
                for (idx, scrutinee) in scrutinees.iter().enumerate() {
                    if idx > 0 {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("cum"));
                        writer.write(" ");
                    }
                    self.write_expr(scrutinee, names, surface, writer);
                }
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_match_arms(arms, authored_elige, names, surface, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::Loop(block) => {
                if let Some((body_stmts, cond)) = self.as_fac_loop(block) {
                    writer.write(surface.contextual_keyword("fac"));
                    self.write_fac_omnia_marker(block, surface, writer);
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        self.write_stmts(body_stmts, names, surface, writer);
                        self.write_block_end_trivia(block, writer);
                    });
                    writer.write("}");
                    if self.trivia.for_continuation(cond.id).is_some() {
                        writer.newline();
                        writer.newline();
                        self.write_hir_continuation_trivia(cond.id, writer);
                    } else {
                        writer.write(" ");
                    }
                    writer.write(surface.contextual_keyword("dum"));
                    writer.write(" ");
                    self.write_expr(cond, names, surface, writer);
                } else {
                    writer.write(surface.contextual_keyword("dum"));
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("verum"));
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        self.write_block(block, names, surface, writer);
                        self.write_block_end_trivia(block, writer);
                    });
                    writer.write("}");
                }
            }
            HirExpressionKind::Dum(cond, block) => {
                writer.write(surface.contextual_keyword("dum"));
                writer.write(" ");
                self.write_expr(cond, names, surface, writer);
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(block, names, surface, writer);
                    self.write_block_end_trivia(block, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::Itera {
                mode,
                coordinates,
                filum: thread_clause,
                binding_name,
                iter,
                body: block,
                mutable,
                ..
            } => {
                if let Some((chain, final_body)) = self.filum_comma_chain(expr) {
                    writer.write(surface.keyword(TokenKind::Itera));
                    writer.write(" ");
                    for (index, nested) in chain.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        let HirExpressionKind::Itera { mode, iter, .. } = &nested.kind else {
                            continue;
                        };
                        self.write_itera_clause_source(*mode, iter, names, surface, writer);
                    }
                    let Some(first) = chain.first() else {
                        return;
                    };
                    let mut chain_coords = Vec::new();
                    for nested in &chain {
                        if let HirExpressionKind::Itera { coordinates, .. } = &nested.kind {
                            chain_coords.extend(coordinates.iter().copied());
                        }
                        if let Some(witness) = self.range_coord_for(nested) {
                            chain_coords.push((witness.local, witness.name));
                        }
                    }
                    self.write_apud_coordinates(&chain_coords, surface, writer);
                    let (thread_clause, mutable) = match &first.kind {
                        HirExpressionKind::Itera {
                            filum: thread_clause,
                            mutable,
                            ..
                        } => (*thread_clause, *mutable),
                        _ => return,
                    };
                    self.write_thread_clause(thread_clause.is_some(), surface, writer);
                    writer.write(" ");
                    write_loop_binder_marker(writer, mutable, surface);
                    writer.write(" ");
                    for (index, nested) in chain.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        if let HirExpressionKind::Itera { binding_name, .. } = &nested.kind {
                            writer.write(&self.symbol_to_string(*binding_name));
                        }
                    }
                    writer.writeln(" {");
                    let range_skip = usize::from(
                        chain
                            .last()
                            .is_some_and(|last| self.range_coord_for(last).is_some()),
                    );
                    let pattern = self.destructure_run(&final_body.statements[range_skip..]);
                    let start =
                        range_skip + pattern.map_or(0, |(binding, _)| binding.stmt_ids.len());
                    writer.indented(|writer| {
                        self.write_block_from(final_body, start, names, surface, writer);
                        self.write_block_end_trivia(final_body, writer);
                    });
                    writer.write("}");
                } else {
                    writer.write(surface.keyword(TokenKind::Itera));
                    writer.write(" ");
                    self.write_itera_clause_source(*mode, iter, names, surface, writer);
                    let range_witness = self.range_coord_for(expr);
                    let range_skip = usize::from(range_witness.is_some());
                    if let Some(witness) = range_witness {
                        let mut combined = coordinates.clone();
                        combined.push((witness.local, witness.name));
                        self.write_apud_coordinates(&combined, surface, writer);
                    } else {
                        self.write_apud_coordinates(coordinates, surface, writer);
                    }
                    self.write_thread_clause(thread_clause.is_some(), surface, writer);
                    // A destructuring binder lowers to a synthetic element local
                    // plus a leading run of pattern locals; re-sugar that run.
                    let pattern = self.destructure_run(&block.statements[range_skip..]);
                    let start =
                        range_skip + pattern.map_or(0, |(binding, _)| binding.stmt_ids.len());
                    // The header separator is written only when a binder follows:
                    // a synthetic binder prints nothing and the `{` closes the head
                    // with its own leading space (`for range 0 ‥ 3 {`).
                    if let Some((binding, _)) = pattern {
                        writer.write(" ");
                        write_loop_binder_marker(writer, *mutable, surface);
                        writer.write(" ");
                        self.write_destructure_pattern(&binding.pattern, surface, writer);
                    } else if !self.is_synthetic_itera_binder(*binding_name) {
                        writer.write(" ");
                        write_loop_binder_marker(writer, *mutable, surface);
                        writer.write(" ");
                        writer.write(&self.symbol_to_string(*binding_name));
                    }
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        self.write_block_from(block, start, names, surface, writer);
                        self.write_block_end_trivia(block, writer);
                    });
                    writer.write("}");
                }
            }
            HirExpressionKind::IteraLockstep {
                sources,
                coordinates,
                bindings,
                body,
                mutable,
                ..
            } => {
                // Lockstep series use `cum` for both sources and their binders.
                writer.write(surface.keyword(TokenKind::Itera));
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Ex));
                writer.write(" ");
                for (index, source) in sources.iter().enumerate() {
                    if index > 0 {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("cum"));
                        writer.write(" ");
                    }
                    self.write_expr(source, names, surface, writer);
                }
                if let Some((_, coordinate_name)) = coordinates.first() {
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Apud));
                    writer.write(" [");
                    writer.write(&self.symbol_to_string(*coordinate_name));
                    writer.write("]");
                }
                if bindings
                    .iter()
                    .any(|(_, name)| !self.is_synthetic_itera_binder(*name))
                {
                    writer.write(" ");
                    write_loop_binder_marker(writer, *mutable, surface);
                    writer.write(" ");
                    for (index, (_, binding_name)) in bindings.iter().enumerate() {
                        if index > 0 {
                            writer.write(" ");
                            writer.write(surface.contextual_keyword("cum"));
                            writer.write(" ");
                        }
                        if self.is_synthetic_itera_binder(*binding_name) {
                            writer.write("?");
                        } else {
                            writer.write(&self.symbol_to_string(*binding_name));
                        }
                    }
                }
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(body, names, surface, writer);
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::IteraCampi {
                source,
                name_binding_name,
                value_binding_name,
                authored_body,
                steps,
                ..
            } => {
                // Emit the full authored body (retaining all `match` arms even when
                // per-step bodies are pruned), with resolved types and canonical
                // intrinsic method names projected from the checked steps by span.
                let projected_body;
                let body = if steps.is_empty() {
                    &**authored_body
                } else {
                    projected_body = project_step_facts_onto_authored_body(authored_body, steps);
                    &projected_body
                };
                writer.write(surface.keyword(TokenKind::Itera));
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Ex));
                writer.write(" ");
                self.write_expr(source, names, surface, writer);
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Apud));
                writer.write(" [");
                writer.write(&self.symbol_to_string(*name_binding_name));
                writer.write("] ");
                write_loop_binder_marker(writer, false, surface);
                writer.write(" ");
                writer.write(&self.symbol_to_string(*value_binding_name));
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(body, names, surface, writer);
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
            }
            // A legacy range-product HIR node prints the equivalent explicit
            // nested clauses; the parser and lowering no longer use an implicit
            // comma-separated range series.
            HirExpressionKind::IteraRange {
                ranges,
                bindings,
                body,
                mutable,
                ..
            } => {
                writer.write(surface.keyword(TokenKind::Itera));
                writer.write(" ");
                for (index, range) in ranges.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    writer.write(surface.contextual_keyword("ab"));
                    writer.write(" ");
                    self.write_expr(range, names, surface, writer);
                }
                let authored_binding = bindings
                    .iter()
                    .any(|(_, name)| !self.is_synthetic_itera_binder(*name));
                if authored_binding {
                    writer.write(" ");
                    write_loop_binder_marker(writer, *mutable, surface);
                    writer.write(" ");
                    for (index, (_, binding_name)) in bindings.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        if self.is_synthetic_itera_binder(*binding_name) {
                            writer.write("?");
                        } else {
                            writer.write(&self.symbol_to_string(*binding_name));
                        }
                    }
                }
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(body, names, surface, writer);
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::Intervallum {
                start,
                end,
                step,
                kind,
                ..
            } => {
                self.write_expr(start, names, surface, writer);
                // Range glyphs use the same space padding as other infix glyphs,
                // regardless of whether their endpoints are literals.
                let glyph = match kind {
                    radix_hir::HirRangeKind::Exclusive => "‥",
                    radix_hir::HirRangeKind::Inclusive => "…",
                };
                writer.write(" ");
                writer.write(glyph);
                writer.write(" ");
                self.write_expr(end, names, surface, writer);
                if let Some(step) = step {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("per"));
                    writer.write(" ");
                    self.write_expr(step, names, surface, writer);
                }
            }
            HirExpressionKind::Marked {
                marker,
                expr: inner,
            } => {
                writer.write(surface.keyword(match marker {
                    radix_hir::HirArgMarker::Ref => TokenKind::De,
                    radix_hir::HirArgMarker::Mut => TokenKind::In,
                    radix_hir::HirArgMarker::Own => TokenKind::Own,
                    radix_hir::HirArgMarker::Copy => TokenKind::Copy,
                    radix_hir::HirArgMarker::Axis => TokenKind::Axis,
                }));
                writer.write(" ");
                self.write_expr_prec(inner, 12, names, surface, writer);
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                self.write_expr_prec(lhs, 1, names, surface, writer);
                writer.write(" ← ");
                self.write_expr_prec(rhs, 1, names, surface, writer);
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                params,
            } => {
                // Conversion-directed assignment: re-emit the exact `↤`
                // spelling (never `←` or `↦`). The `⊥` default is
                // `inlineDefault := '⊥' unary`, so the default operand is
                // written at unary precedence to keep parens that let it
                // reparse attached to this `↤` (the nearest in a chain).
                self.write_expr_prec(target, 1, names, surface, writer);
                writer.write(" ↤ ");
                self.write_expr_prec(source, 1, names, surface, writer);
                self.write_conversion_assign_via(params, surface, writer);
                if let Some(recovery) = recovery {
                    writer.write(" ⊥ ");
                    self.write_expr_prec(recovery, 12, names, surface, writer);
                }
            }

            HirExpressionKind::Array(elements) => {
                writer.write("[");
                for (idx, elem) in elements.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    match elem {
                        HirArrayElement::Expr(expr) => {
                            self.write_expr(expr, names, surface, writer);
                        }
                        HirArrayElement::Spread(expr) => {
                            writer.write(surface.keyword(TokenKind::Sparge));
                            writer.write(" ");
                            self.write_expr(expr, names, surface, writer);
                        }
                        HirArrayElement::Infer(_) => writer.write("_"),
                    }
                }
                writer.write("]");
            }
            HirExpressionKind::Vacua => {
                writer.write(surface.contextual_keyword("vacua"));
            }
            HirExpressionKind::Struct(def_id, fields) => {
                let name = self
                    .imported_def_spellings
                    .get(def_id)
                    .cloned()
                    .unwrap_or_else(|| self.name_for_def(*def_id, names));
                writer.write(&name);
                if fields.is_empty() {
                    writer.write(" {");
                } else {
                    writer.write(" { ");
                }
                for (idx, (name, value)) in fields.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    writer.write(&self.symbol_to_string(*name));
                    writer.write(" = ");
                    self.write_expr(value, names, surface, writer);
                }
                if !fields.is_empty() {
                    writer.write(" ");
                }
                writer.write("}");
            }
            HirExpressionKind::Tuple(items, type_args) => {
                // Without the `iuncta<A, B>` head a bracket literal parses as
                // an array. Explicit type arguments therefore supply the head;
                // otherwise use the analyzed tuple type when available. A
                // witnessed bracket constructor deliberately stays headless,
                // and missing/empty type facts also leave bare brackets. This
                // fallback is spelling, not validation of a hand-built tuple.
                let prefix_tys: Vec<_> = match type_args {
                    Some(args) => args.clone(),
                    // A checker-built tuple (`_ [ … ]` or a bare `[ … ]` at a
                    // tuple cell) re-emits as authored, with no type prefix.
                    None if self.inferred_constructor_ids.contains(&expr.id) => Vec::new(),
                    None => match expr.ty.map(|ty| self.types.get(ty)) {
                        Some(radix_types::Type::Tuple(elems)) => elems.clone(),
                        _ => Vec::new(),
                    },
                };
                if !prefix_tys.is_empty() {
                    writer.write(surface.contextual_keyword("iuncta"));
                    writer.write("<");
                    for (idx, ty) in prefix_tys.iter().enumerate() {
                        if idx > 0 {
                            writer.write(", ");
                        }
                        let site = HirTypeSite {
                            owner: HirOwnerRef::Hir(expr.id),
                            slot: HirTypeSlot::TupleTypeArgument(
                                self.slot_ordinal(idx, "tuple argument count"),
                            ),
                        };
                        let rendered = self
                            .type_to_faber_at(&site, *ty, names, surface)
                            .unwrap_or_else(|error| self.record_type_emission_error(error));
                        // Each construction type argument is its own authored
                        // root, so the element label rides that root.
                        if let Some(label) = self.authored_element_label(&site) {
                            writer.write(&self.symbol_to_string(label));
                            writer.write(": ");
                        }
                        writer.write(&rendered);
                    }
                    writer.write("> ");
                }
                writer.write("[");
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    self.write_expr(item, names, surface, writer);
                }
                writer.write("]");
            }
            HirExpressionKind::Scribe(kind, args) => {
                writer.write(match kind {
                    radix_hir::HirScribeKind::Vide => surface.contextual_keyword("vide"),
                    radix_hir::HirScribeKind::Mone => surface.contextual_keyword("mone"),
                    // `scribe` is an alias of `nota`; both canonicalize to nota.
                    radix_hir::HirScribeKind::Nota | radix_hir::HirScribeKind::Scribe => {
                        surface.contextual_keyword("nota")
                    }
                });
                writer.write(" ");
                for (idx, arg) in args.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    // A statement-head output keyword followed by `(` reads as
                    // a user call, so a first argument whose receiver needs
                    // parentheses cannot print as `(recv).method()`.
                    if idx == 0
                        && let Some((receiver, open, close)) =
                            self.parenthesized_rounding_receiver(arg, surface)
                    {
                        writer.write(open);
                        self.write_expr(receiver, names, surface, writer);
                        writer.write(close);
                        continue;
                    }
                    self.write_expr(arg, names, surface, writer);
                }
            }
            HirExpressionKind::Scriptum(template, args) => {
                // Named holes: the authored text (with its `§{label}` holes)
                // and the authored actual labels replace the erased form.
                let authored = self.template_holes.get(&expr.id);
                let template = authored.map_or(*template, |holes| holes.template);
                if surface.preserve_template_application_sugar() {
                    // Reader-locale emit keeps the author postfix glyph
                    // `"template"(arg, …)`: keyword spellings localize but the
                    // template-application shape must survive so the semantic
                    // program re-renders with only its spellings changed.
                    // The template keeps `«…»` when its text holds `"` or a
                    // newline, exactly like a plain `text` literal.
                    self.write_text_literal(template, writer);
                    let refs: Vec<&HirExpression> = args.iter().collect();
                    self.write_template_actuals(&refs, authored, names, surface, writer);
                } else {
                    writer.write(surface.contextual_keyword("scriptum"));
                    writer.write("(");
                    self.write_text_literal(template, writer);
                    for arg in args {
                        writer.write(", ");
                        self.write_expr(arg, names, surface, writer);
                    }
                    writer.write(")");
                }
            }
            HirExpressionKind::Adfirma(cond, message) => {
                writer.write(surface.keyword(TokenKind::Adfirma));
                writer.write(" ");
                self.write_expr(cond, names, surface, writer);
                if let Some(message) = message {
                    // The message particle is `mori` (`panic`), not `secus`.
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Mori));
                    writer.write(" ");
                    self.write_expr(message, names, surface, writer);
                }
            }
            HirExpressionKind::Panic(value) => {
                writer.write(surface.keyword(TokenKind::Mori));
                writer.write(" ");
                self.write_expr(value, names, surface, writer);
            }
            HirExpressionKind::Throw(value) => {
                writer.write(surface.keyword(TokenKind::Iace));
                writer.write(" ");
                self.write_expr(value, names, surface, writer);
            }
            HirExpressionKind::Clausura(params, ret, err, body) => {
                // Compact block bodies require `fac`, which adds a break
                // target. Preserve a plain lexical body via the live keyword
                // grammar instead of changing its HIR meaning.
                let lexical_body = matches!(&body.kind, HirExpressionKind::Block(block) if block.breakable.is_none());
                if lexical_body {
                    writer.write(surface.keyword(TokenKind::Clausura));
                    if !params.is_empty() {
                        writer.write(" ");
                    }
                }
                let rendered_params: Vec<_> = params
                    .iter()
                    .enumerate()
                    .map(|(idx, param)| {
                        let site = HirTypeSite {
                            owner: HirOwnerRef::Def(param.def_id),
                            slot: HirTypeSlot::ClosureParameter(
                                self.slot_ordinal(idx, "closure parameter count"),
                            ),
                        };
                        self.type_to_faber_at(&site, param.ty, names, surface)
                            .unwrap_or_else(|error| self.record_type_emission_error(error))
                    })
                    .collect();
                // WHY: the parser's compact-closure lookahead cannot distinguish an
                // unparenthesized union annotation from the enclosing argument
                // expression. A parenthesized signature makes the closure claim
                // explicit before `∪` is reached.
                let union_typed = rendered_params.iter().any(|ty| ty.contains('∪'));
                let parenthesized = !lexical_body && (params.len() != 1 || union_typed);
                if parenthesized {
                    writer.write("(");
                }
                for (idx, (param, rendered)) in params.iter().zip(&rendered_params).enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    writer.write(rendered);
                    writer.write(" ");
                    writer.write(&self.symbol_to_string(param.name));
                    self.write_sponte_marker(param.sponte, surface, writer);
                    if let Some(default) = &param.default {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("vel"));
                        writer.write(" ");
                        self.write_expr(default, names, surface, writer);
                    }
                }
                if parenthesized {
                    writer.write(")");
                }
                let (is_free, is_pure) =
                    expr.ty
                        .map_or((false, false), |ty| match self.types.get(ty) {
                            Type::Func(sig) => (sig.is_free, sig.is_pure),
                            _ => (false, false),
                        });
                self.write_callable_purity_modifiers(is_free, is_pure, surface, writer);
                if let Some(ret) = ret {
                    writer.write(" → ");
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Hir(expr.id),
                        slot: HirTypeSlot::Return,
                    };
                    let rendered = self
                        .type_to_faber_at(&site, *ret, names, surface)
                        .unwrap_or_else(|error| self.record_type_emission_error(error));
                    writer.write(&rendered);
                }
                if let Some(err) = err {
                    writer.write(" ⇥ ");
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Hir(expr.id),
                        slot: HirTypeSlot::Error,
                    };
                    let rendered = self
                        .type_to_faber_at(&site, *err, names, surface)
                        .unwrap_or_else(|error| self.record_type_emission_error(error));
                    writer.write(&rendered);
                }
                writer.write(if lexical_body { " " } else { " ∴ " });
                self.write_expr(body, names, surface, writer);
            }
            HirExpressionKind::Cede(_) => {
                // Rejected up front by `reject_unsupported_legacy_hir`; if a
                // caller bypasses that gate, fail closed through the recorded
                // emission error instead of emitting bad source.
                // Error, not a refusal: retired legacy cede HIR must never reach codegen.
                let placeholder = self.record_type_emission_error(CodegenError {
                    message: "cannot emit legacy context-dependent cede HIR".into(),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "legacy_cede_reached_faber_codegen",
                    )],
                });
                writer.write(&placeholder);
            }
            HirExpressionKind::Yield(inner) => {
                writer.write(surface.keyword(TokenKind::Cede));
                writer.write(" ");
                self.write_expr(inner, names, surface, writer);
            }
            HirExpressionKind::ReturnAwait(inner) => {
                writer.write(surface.contextual_keyword("redde"));
                writer.write(" ");
                writer.write(surface.contextual_keyword("tacebit"));
                writer.write(" ");
                self.write_expr(inner, names, surface, writer);
            }
            HirExpressionKind::Await(inner) => {
                writer.write(surface.contextual_keyword("tacebit"));
                writer.write(" ");
                self.write_expr(inner, names, surface, writer);
            }
            HirExpressionKind::Verte {
                source,
                target,
                entries: None,
            } if self.is_typed_zero_register(expr.id, source, *target) => {
                // The typed zero of a vector or matrix: lowering builds the
                // zero array and converts it to the claimed type; no authored
                // ascription site exists for the synthesized node.
                self.write_typed_zero(expr.id, *target, names, surface, writer);
            }
            HirExpressionKind::Verte {
                source,
                target,
                entries,
            } => {
                self.write_verte_expr(
                    expr.id,
                    source,
                    *target,
                    entries.as_deref(),
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::Conversio {
                route: _,
                source,
                target,
                params,
                recovery,
                implicit: _,
            } => {
                // Record this explicit conversion as a dedicated emission arm.
                // The guard stays alive across nested emission, so child records
                // complete first. Recording is unconditional thread-local state;
                // it does not assert that the generated source is valid.
                let HirConversioTarget::Type(ty) = target;
                let _arm_frame =
                    radix_codegen_shared::conversio_arm::conversio_arm_begin(source.ty, Some(*ty));
                // A target-type failure is recorded for generation to reject;
                // this layer still preserves source/recovery expression structure.
                //
                // Operand precedence matches the parser: `↦` binds at the
                // range level, tighter than shift/bitwise/comparison but
                // looser than additive. Writing the operand at additive
                // strength regroups shift-or-looser children (`n ⇒ 24 ↦ T`
                // reparses as `n ⇒ (24 ↦ T)` without the parens), and the
                // `⊥` default is a unary-level operand.
                self.write_expr_prec(source, 10, names, surface, writer);
                writer.write(" ↦ ");
                let site = HirTypeSite {
                    owner: HirOwnerRef::Hir(expr.id),
                    slot: HirTypeSlot::ConversionTarget,
                };
                let mut target_str = self
                    .type_to_faber_at(&site, *ty, names, surface)
                    .unwrap_or_else(|error| self.record_type_emission_error(error));
                if let Some(hint) = params.first() {
                    // A conversion hint is a `via` clause after the
                    // target, never a type argument. The parser admits
                    // at most one hint, so one clause covers the slot.
                    target_str.push(' ');
                    target_str.push_str(surface.keyword(TokenKind::Via));
                    target_str.push(' ');
                    let hint_text = self.symbol_to_string(*hint);
                    if let Some(policy) = radix_syntax::ConversioPolicy::from_key(&hint_text) {
                        target_str.push_str(surface.contextual_keyword(policy.keyword_key()));
                    } else {
                        target_str.push_str(&hint_text);
                    }
                }
                writer.write(&target_str);
                if let Some(recovery) = recovery {
                    writer.write(" ⊥ ");
                    self.write_expr_prec(recovery, 12, names, surface, writer);
                }
            }
            HirExpressionKind::Ref(kind, inner) => {
                match kind {
                    radix_hir::HirRefKind::Shared => {
                        writer.write(surface.keyword(TokenKind::De));
                        writer.write(" ");
                    }
                    radix_hir::HirRefKind::Mutable => {
                        writer.write(surface.keyword(TokenKind::In));
                        writer.write(" ");
                    }
                }
                self.write_expr_prec(inner, 12, names, surface, writer);
            }
            HirExpressionKind::Deref(inner) => {
                writer.write("*");
                self.write_expr_prec(inner, 12, names, surface, writer);
            }
            HirExpressionKind::Ad { route, opener } => {
                writer.write(surface.contextual_keyword("ad"));
                writer.write(" '");
                writer.write(self.interner.resolve(*route));
                writer.write("'");
                if let Some(opener) = opener {
                    writer.write(" (");
                    self.write_expr(opener, names, surface, writer);
                    writer.write(")");
                }
            }
            HirExpressionKind::TypeCheck {
                positive,
                expr: operand,
                ty,
                ..
            } => {
                // Precedence matches `HirBinOp::Is` (4) — both spell `est`
                // and bind at the same relational level. Negation is the
                // infix `<expr> non est <ty>` spelling; a prefix `non`
                // re-parses as `(non expr) est ty` and fails the boolean
                // operand gate.
                self.write_expr_prec(operand, 4, names, surface, writer);
                writer.write(" ");
                if !*positive {
                    writer.write(surface.contextual_keyword("non"));
                    writer.write(" ");
                }
                writer.write(surface.contextual_keyword("est"));
                writer.write(" ");
                if matches!(self.types.get(*ty), Type::Primitive(Primitive::Nihil)) {
                    // A null-type test is the null-presence probe. Use the
                    // type surface (`none` in English, `nihil` in Latin), not
                    // the potentially different null-value literal spelling.
                    writer
                        .write(surface.type_surface(TypeBindingKind::Primitive(Primitive::Nihil)));
                } else if let Type::Struct(def_id) = self.types.get(*ty)
                    && self.variant_def_ids.contains(def_id)
                    && let Some(spelling) = self.authored_variant_spellings.get(def_id)
                {
                    writer.write(
                        &self
                            .localize_fault_variant_path(spelling, names, surface)
                            .unwrap_or_else(|| spelling.clone()),
                    );
                } else {
                    // The target type occurrence belongs to this TypeCheck
                    // node, rather than the operand's expression site.
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Hir(expr.id),
                        slot: HirTypeSlot::TypeCheckTarget,
                    };
                    let rendered = self
                        .type_to_faber_at(&site, *ty, names, surface)
                        .unwrap_or_else(|error| self.record_type_emission_error(error));
                    writer.write(&rendered);
                }
            }
            // Keep the compile-time evaluation marker, not just its body expression.
            HirExpressionKind::Praefixum(inner) => {
                writer.write(surface.keyword(TokenKind::Praefixum));
                writer.write(" ");
                self.write_expr(inner, names, surface, writer);
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                group,
                filum: thread_clause,
                binding,
                filter,
                body,
                identity,
                mutable,
                ..
            } => {
                let glyph_head = if body.is_some() || filter.is_some() {
                    match op {
                        radix_hir::HirReductionOp::Sum => Some("∑"),
                        radix_hir::HirReductionOp::Product => Some("∏"),
                        radix_hir::HirReductionOp::All => Some("∀"),
                        radix_hir::HirReductionOp::Any => Some("∃"),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(glyph) = glyph_head {
                    writer.write(glyph);
                } else {
                    writer.write(surface.contextual_keyword("reducta"));
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Via));
                    writer.write(" ");
                    writer.write(surface.contextual_keyword(op.keyword_key()));
                }
                writer.write(" ");
                let implied_range = match &source.kind {
                    HirExpressionKind::Intervallum {
                        implied_start: true,
                        kind,
                        end,
                        step,
                        ..
                    } => Some((*kind, end.as_ref(), step.as_deref())),
                    _ => None,
                };
                if let Some((kind, end, step)) = implied_range {
                    writer.write(surface.contextual_keyword(match kind {
                        radix_hir::HirRangeKind::Exclusive => "ante",
                        radix_hir::HirRangeKind::Inclusive => "usque",
                    }));
                    writer.write(" ");
                    // Reduction heads admit unary expressions, not bare binary bounds.
                    self.write_expr_prec(end, 12, names, surface, writer);
                    if let Some(step) = step {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("per"));
                        writer.write(" ");
                        self.write_expr_prec(step, 12, names, surface, writer);
                    }
                } else {
                    writer.write(surface.keyword(TokenKind::Ex));
                    writer.write(" ");
                    self.write_expr_prec(source, 12, names, surface, writer);
                }
                for extra in lockstep {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("cum"));
                    writer.write(" ");
                    if let HirExpressionKind::Intervallum {
                        implied_start: true,
                        kind,
                        end,
                        step,
                        ..
                    } = &extra.source.kind
                    {
                        writer.write(surface.contextual_keyword(match kind {
                            radix_hir::HirRangeKind::Exclusive => "ante",
                            radix_hir::HirRangeKind::Inclusive => "usque",
                        }));
                        writer.write(" ");
                        self.write_expr_prec(end, 12, names, surface, writer);
                        if let Some(step) = step {
                            writer.write(" ");
                            writer.write(surface.contextual_keyword("per"));
                            writer.write(" ");
                            self.write_expr_prec(step, 12, names, surface, writer);
                        }
                    } else {
                        self.write_expr_prec(&extra.source, 12, names, surface, writer);
                    }
                }
                self.write_apud_coordinates(coordinates, surface, writer);
                if let Some(group) = group {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("pro"));
                    writer.write(" ");
                    self.write_expr_prec(group, 12, names, surface, writer);
                }
                self.write_thread_clause(*thread_clause, surface, writer);
                let extra_binders: Vec<(DefId, Symbol)> =
                    lockstep.iter().map(|item| item.binding).collect();
                self.write_binder_body_clause(
                    *binding,
                    &extra_binders,
                    filter.as_deref(),
                    body.as_ref(),
                    *mutable,
                    identity.is_none(),
                    names,
                    surface,
                    writer,
                );
                if let Some(identity) = identity {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("vel"));
                    // A grouped extremum's fill was authored as `coalesce each`.
                    if self.coalesce_each_ids.contains(&expr.id) {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("singula"));
                    }
                    writer.write(" ");
                    self.write_expr(identity, names, surface, writer);
                }
            }
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                levels,
                nest,
                ..
            } => {
                self.write_carried_reduce_expr(init, *carry, *levels, nest, names, surface, writer);
            }
            HirExpressionKind::Scan {
                op,
                total,
                source,
                coordinates,
                group,
                order,
                binding,
                body,
                ..
            } => {
                let conversion = self
                    .scan_binder_conversions
                    .get(&expr.id)
                    .and_then(|local_id| {
                        body.statements.iter().find_map(|statement| {
                            let radix_hir::HirStatementKind::Local(local) = &statement.kind else {
                                return None;
                            };
                            if local.def_id != *local_id {
                                return None;
                            }
                            local.init.as_ref().and_then(|init| {
                                matches!(init.kind, HirExpressionKind::Conversio { .. })
                                    .then_some((local, init))
                            })
                        })
                    });
                writer.write(surface.contextual_keyword("scan"));
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Via));
                writer.write(" ");
                writer.write(surface.contextual_keyword(op.keyword_key()));
                if !matches!(total, radix_hir::HirScanTotal::Inclusive) {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("scan_total"));
                    writer.write(" ");
                    writer.write(surface.contextual_keyword(total.keyword_key()));
                }
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Ex));
                writer.write(" ");
                self.write_expr_prec(source, 12, names, surface, writer);
                self.write_apud_coordinates(coordinates, surface, writer);
                if let Some(group) = group {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword("pro"));
                    writer.write(" ");
                    self.write_expr_prec(group, 12, names, surface, writer);
                }
                writer.write(" ");
                writer.write(surface.contextual_keyword("scan_order"));
                writer.write(" ");
                writer.write(surface.contextual_keyword(order.keyword_key()));
                // The grammar requires `thread lane` on every scan, so the
                // clause is emitted unconditionally.
                self.write_thread_clause(true, surface, writer);
                writer.write(" ");
                writer.write(loop_binder_keyword(false, surface));
                writer.write(" ");
                writer.write(
                    &self.symbol_to_string(conversion.map_or(binding.1, |(local, _)| local.name)),
                );
                if let Some((_, conversion_expr)) = conversion {
                    writer.write(" ↦ ");
                    self.write_scan_conversion_tail(conversion_expr, names, surface, writer);
                }
                writer.writeln(" {");
                writer.indented(|writer| {
                    if let Some((local, _)) = conversion {
                        let mut authored_body = body.clone();
                        authored_body.statements.retain(|statement| {
                            !matches!(
                                &statement.kind,
                                radix_hir::HirStatementKind::Local(candidate)
                                    if candidate.def_id == local.def_id
                            )
                        });
                        self.write_block(&authored_body, names, surface, writer);
                    } else {
                        self.write_block(body, names, surface, writer);
                    }
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
            }
            HirExpressionKind::Sort {
                direction,
                source_mode,
                source,
                binding,
                body,
                mutable,
            } => {
                writer.write(surface.contextual_keyword("ordinata"));
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Via));
                writer.write(" ");
                writer.write(surface.contextual_keyword(direction.keyword_key()));
                writer.write(" ");
                writer.write(surface.keyword(match source_mode {
                    radix_hir::HirSortSource::Values => TokenKind::Ex,
                    radix_hir::HirSortSource::Keys => TokenKind::De,
                }));
                writer.write(" ");
                self.write_expr_prec(source, 12, names, surface, writer);
                self.write_binder_body_clause(
                    *binding,
                    &[],
                    None,
                    body.as_ref(),
                    *mutable,
                    false,
                    names,
                    surface,
                    writer,
                );
            }
            HirExpressionKind::CopyInto { target, value } => {
                // `target ⇇ value` — the glyph is an operator token, never a
                // keyword, so it is locale-invariant. It binds between
                // assignment and the ternary level: the target and the value
                // are complete ternaries (emitted at precedence 2 / 3), so
                // looser operands parenthesize and re-parse to the same form.
                self.write_expr_prec(target, 2, names, surface, writer);
                writer.write(" ⇇ ");
                self.write_expr_prec(value, 3, names, surface, writer);
            }
            HirExpressionKind::Format { value, spec } => {
                // `value ¶ "spec"`: the glyph is locale-invariant, and its
                // value binds tighter than the format tier.
                self.write_expr_prec(value, 5, names, surface, writer);
                writer.write(" ¶ ");
                self.write_text_literal(*spec, writer);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                // `sink ⇇ item` — the one into-operator, written with the same
                // glyph as copy-into; both operands are complete ternaries.
                self.write_expr_prec(sink, 2, names, surface, writer);
                writer.write(" ⇇ ");
                self.write_expr_prec(item, 3, names, surface, writer);
            }
            HirExpressionKind::CarriedReduction { .. } => {
                self.record_type_emission_error(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirFaber"),
                );
            }
            HirExpressionKind::Error => writer.write(surface.contextual_keyword("nulla")),
        }

        if needs_parens {
            writer.write(")");
        }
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

    /// Emit a coordinate-binding clause in declaration order, or nothing if empty.
    ///
    /// Coordinate names come from this module's interner; their `DefId`s carry
    /// identity for analysis but do not appear in source. Dropping the clause
    /// would leave references in the construct's body unbound.
    fn write_apud_coordinates(
        &self,
        coordinates: &[(DefId, Symbol)],
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if !coordinates.is_empty() {
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Apud));
            writer.write(" [");
            for (index, (_, name)) in coordinates.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(&self.symbol_to_string(*name));
            }
            writer.write("]");
        }
    }

    /// Recognize the private element binding synthesized for a loop with no authored binder.
    fn is_synthetic_itera_binder(&self, symbol: Symbol) -> bool {
        let name = self.interner.resolve(symbol);
        name.strip_prefix("__itera_element_").is_some_and(|suffix| {
            !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
        })
    }

    /// Return the materialized range `apud` witness for `expr` when its leading
    /// body statement still matches the recorded statement id.
    fn range_coord_for(&self, expr: &HirExpression) -> Option<radix_hir::HirRangeCoordinate> {
        let witness = *self.range_coordinates.get(&expr.id)?;
        let HirExpressionKind::Itera { body, .. } = &expr.kind else {
            return None;
        };
        let first = body.statements.first()?;
        (first.id == witness.stmt_id).then_some(witness)
    }

    /// Collect a comma-head chain only when every nested node represents the
    /// same lane domain and its containing block consists solely of that next loop
    /// (after any synthesized range `apud` coordinate local).
    fn filum_comma_chain<'a>(
        &self,
        expression: &'a HirExpression,
    ) -> Option<(Vec<&'a HirExpression>, &'a HirBlock)> {
        let HirExpressionKind::Itera {
            filum: Some(lane),
            mutable,
            binding_name,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if self.is_synthetic_itera_binder(*binding_name) {
            return None;
        }
        let lane = *lane;
        let mutable = *mutable;
        let mut current = expression;
        let mut chain = Vec::new();
        let mut final_body = None;
        loop {
            let HirExpressionKind::Itera {
                filum: Some(current_lane),
                mutable: current_mutable,
                binding_name,
                body,
                ..
            } = &current.kind
            else {
                break;
            };
            if *current_lane != lane
                || *current_mutable != mutable
                || self.is_synthetic_itera_binder(*binding_name)
            {
                break;
            }
            chain.push(current);
            final_body = Some(body);
            if body.expr.is_some() || body.breakable.is_some() {
                break;
            }
            let skip = usize::from(self.range_coord_for(current).is_some());
            let [statement] = body.statements.get(skip..).unwrap_or(&[]) else {
                break;
            };
            let HirStatementKind::Expr(nested) = &statement.kind else {
                break;
            };
            let HirExpressionKind::Itera {
                filum: Some(nested_lane),
                mutable: nested_mutable,
                binding_name: nested_binding,
                ..
            } = &nested.kind
            else {
                break;
            };
            if *nested_lane != lane
                || *nested_mutable != mutable
                || self.is_synthetic_itera_binder(*nested_binding)
            {
                break;
            }
            current = nested;
        }
        if chain.len() > 1 {
            final_body.map(|body| (chain, body))
        } else {
            None
        }
    }

    /// Emit one source clause of an `itera` head, preserving authored implied ranges.
    fn write_itera_clause_source(
        &self,
        mode: radix_hir::HirIteraMode,
        iter: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let implied_range = if mode == radix_hir::HirIteraMode::Ab {
            match &iter.kind {
                HirExpressionKind::Intervallum {
                    implied_start: true,
                    kind,
                    end,
                    step,
                    ..
                } => Some((*kind, end.as_ref(), step.as_deref())),
                _ => None,
            }
        } else {
            None
        };
        if let Some((kind, end, step)) = implied_range {
            writer.write(surface.contextual_keyword(match kind {
                radix_hir::HirRangeKind::Exclusive => "ante",
                radix_hir::HirRangeKind::Inclusive => "usque",
            }));
            writer.write(" ");
            // Loop heads admit additive expressions; weaker operators need grouping.
            self.write_expr_prec(end, 9, names, surface, writer);
            if let Some(step) = step {
                writer.write(" ");
                writer.write(surface.contextual_keyword("per"));
                writer.write(" ");
                self.write_expr_prec(step, 9, names, surface, writer);
            }
        } else {
            writer.write(match mode {
                radix_hir::HirIteraMode::Ex => surface.keyword(TokenKind::Ex),
                radix_hir::HirIteraMode::De => surface.keyword(TokenKind::De),
                radix_hir::HirIteraMode::Ab => surface.contextual_keyword("ab"),
            });
            writer.write(" ");
            if let HirExpressionKind::Path(def_id) = &iter.kind
                && self.ordo_enums.contains_key(def_id)
            {
                writer.write(&self.name_for_def_imported(*def_id, names));
            } else {
                self.write_expr(iter, names, surface, writer);
            }
        }
    }

    /// Emit the required `thread lane` directive clause; `false` omits it.
    ///
    /// The directive binds no name, so nothing after `filum` is authored
    /// data: the word is always the literal `lane`, which every reader
    /// locale accepts in this slot (the parser claims it only here). Taking
    /// it from a keyword row would localize it (vi `làn`) and the parser
    /// would refuse the re-emitted source.
    fn write_thread_clause(
        &self,
        authored: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if authored {
            writer.write(" ");
            writer.write(surface.contextual_keyword("filum"));
            writer.write(" lane");
        }
    }

    /// Emit only the target and policy tail of a scan binder's lowered conversion.
    fn write_scan_conversion_tail(
        &self,
        expr: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Conversio {
            target,
            params,
            recovery,
            ..
        } = &expr.kind
        else {
            return;
        };
        let HirConversioTarget::Type(ty) = target;
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(expr.id),
            slot: HirTypeSlot::ConversionTarget,
        };
        let mut target = self
            .type_to_faber_at(&site, *ty, names, surface)
            .unwrap_or_else(|error| self.record_type_emission_error(error));
        if let Some(hint) = params.first() {
            target.push(' ');
            target.push_str(surface.keyword(TokenKind::Via));
            target.push(' ');
            let hint = self.symbol_to_string(*hint);
            if let Some(policy) = radix_syntax::ConversioPolicy::from_key(&hint) {
                target.push_str(surface.contextual_keyword(policy.keyword_key()));
            } else {
                target.push_str(&hint);
            }
        }
        writer.write(&target);
        if let Some(recovery) = recovery {
            writer.write(" ⊥ ");
            self.write_expr_prec(recovery, 12, names, surface, writer);
        }
    }

    /// Emit the paired binder/body tail of a reduction or sort.
    ///
    /// Valid HIR supplies both options or neither. Both present emits a localized
    /// mutable/immutable binder plus the body and its end trivia; either missing
    /// emits nothing, without diagnosing a mismatched pair. Callers must not use
    /// this omission as validation of malformed HIR.
    #[allow(clippy::too_many_arguments)]
    fn write_binder_body_clause(
        &self,
        binding: Option<(DefId, Symbol)>,
        extra_binders: &[(DefId, Symbol)],
        filter: Option<&HirExpression>,
        body: Option<&HirBlock>,
        mutable: bool,
        allow_compact_therefore: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let (Some((_, binder)), Some(body)) = (binding, body) {
            writer.write(" ");
            writer.write(loop_binder_keyword(mutable, surface));
            writer.write(" ");
            writer.write(&self.symbol_to_string(binder));
            for &(_, extra) in extra_binders {
                writer.write(" ");
                writer.write(surface.contextual_keyword("cum"));
                writer.write(" ");
                writer.write(&self.symbol_to_string(extra));
            }
            if let Some(filter) = filter {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Si));
                writer.write(" ");
                self.write_expr(filter, names, surface, writer);
            }
            if allow_compact_therefore && let Some(compact_expr) = self.ergo_return_expr(body) {
                writer.write(" ∴ ");
                self.write_expr(compact_expr, names, surface, writer);
                return;
            }
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_block(body, names, surface, writer);
                self.write_block_end_trivia(body, writer);
            });
            writer.write("}");
        }
    }

    /// Walk `levels` nested loop nodes of a `CarriedReduce` to recover each
    /// head clause, its `apud` coordinates, its binder shape, and the leaf body.
    fn collect_carried_reduce_levels<'a>(
        &'a self,
        nest: &'a HirExpression,
        levels: usize,
    ) -> Option<(Vec<CarriedReduceLevel<'a>>, CarriedLeafBody<'a>)> {
        if levels == 0 {
            return None;
        }
        let mut collected = Vec::with_capacity(levels);
        let mut current = nest;
        for depth in 0..levels {
            let is_leaf = depth + 1 == levels;
            match &current.kind {
                HirExpressionKind::Itera {
                    mode,
                    coordinates,
                    binding,
                    binding_name,
                    iter,
                    body,
                    mutable,
                    ..
                } => {
                    let range_witness = self.range_coord_for(current);
                    let range_skip = usize::from(range_witness.is_some());
                    let destructure = if self.is_synthetic_itera_binder(*binding_name) {
                        self.destructure_run(&body.statements[range_skip..])
                            .filter(|(_, subject)| {
                                matches!(subject.kind, HirExpressionKind::Path(def_id) if def_id == *binding)
                            })
                    } else {
                        None
                    };
                    let start =
                        range_skip + destructure.map_or(0, |(binding, _)| binding.stmt_ids.len());
                    let binder = match destructure {
                        Some((binding, _)) => CarriedLevelBinder::Destructure(&binding.pattern),
                        None => CarriedLevelBinder::Single(*binding_name),
                    };
                    let mut level_coordinates = coordinates.clone();
                    if let Some(witness) = range_witness {
                        level_coordinates.push((witness.local, witness.name));
                    }
                    collected.push(CarriedReduceLevel {
                        source: CarriedLevelSource::Single { mode: *mode, iter },
                        coordinates: level_coordinates,
                        binder,
                        mutable: *mutable,
                    });
                    if is_leaf {
                        return Some((collected, CarriedLeafBody::Borrowed(body, start)));
                    }
                    current = single_nested_loop_expr(body, start)?;
                }
                HirExpressionKind::IteraLockstep {
                    sources,
                    coordinates,
                    bindings,
                    body,
                    mutable,
                    ..
                } => {
                    collected.push(CarriedReduceLevel {
                        source: CarriedLevelSource::Lockstep(sources),
                        coordinates: coordinates.clone(),
                        binder: CarriedLevelBinder::Lockstep(bindings),
                        mutable: *mutable,
                    });
                    if is_leaf {
                        return Some((collected, CarriedLeafBody::Borrowed(body, 0)));
                    }
                    current = single_nested_loop_expr(body, 0)?;
                }
                HirExpressionKind::IteraRange {
                    ranges,
                    bindings,
                    body,
                    mutable,
                    ..
                } => {
                    collected.push(CarriedReduceLevel {
                        source: CarriedLevelSource::Ranges(ranges),
                        coordinates: Vec::new(),
                        binder: CarriedLevelBinder::Ranges(bindings),
                        mutable: *mutable,
                    });
                    if is_leaf {
                        return Some((collected, CarriedLeafBody::Borrowed(body, 0)));
                    }
                    current = single_nested_loop_expr(body, 0)?;
                }
                HirExpressionKind::IteraCampi {
                    source,
                    name_binding,
                    name_binding_name,
                    value_binding_name,
                    authored_body,
                    steps,
                    ..
                } => {
                    collected.push(CarriedReduceLevel {
                        source: CarriedLevelSource::Single {
                            mode: radix_hir::HirIteraMode::Ex,
                            iter: source,
                        },
                        coordinates: vec![(*name_binding, *name_binding_name)],
                        binder: CarriedLevelBinder::Single(*value_binding_name),
                        mutable: false,
                    });
                    if is_leaf {
                        let leaf = if steps.is_empty() {
                            CarriedLeafBody::Borrowed(authored_body, 0)
                        } else {
                            CarriedLeafBody::Owned(
                                project_step_facts_onto_authored_body(authored_body, steps),
                                0,
                            )
                        };
                        return Some((collected, leaf));
                    }
                    current = single_nested_loop_expr(authored_body, 0)?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Re-emit `reduce <clauses> [at [...]] carry <init> as <carry> [let <binders>] { <body> }`.
    #[allow(clippy::too_many_arguments)]
    fn write_carried_reduce_expr(
        &self,
        init: &HirExpression,
        carry: (DefId, Symbol),
        levels: usize,
        nest: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let Some((collected, leaf)) = self.collect_carried_reduce_levels(nest, levels) else {
            self.record_type_emission_error(CodegenError::impossible(
                "carried-state reduction nest does not match declared head depth",
                vec![DiagnosticArg::new("issue", "carried_reduce_malformed_nest")],
            ));
            return;
        };

        writer.write(surface.contextual_keyword("reducta"));
        writer.write(" ");
        for (index, level) in collected.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            self.write_carried_level_source(&level.source, names, surface, writer);
        }

        let coordinates: Vec<(DefId, Symbol)> = collected
            .iter()
            .flat_map(|level| level.coordinates.iter().copied())
            .collect();
        self.write_apud_coordinates(&coordinates, surface, writer);

        writer.write(" ");
        writer.write(surface.contextual_keyword("fer"));
        writer.write(" ");
        self.write_expr(init, names, surface, writer);
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Ut));
        writer.write(" ");
        let carry_sym = Self::resolved_binding_symbol(carry.0, carry.1, names);
        writer.write(&self.symbol_to_string(carry_sym));

        let has_authored_binder = collected.iter().any(|level| match &level.binder {
            CarriedLevelBinder::Single(name) => !self.is_synthetic_itera_binder(*name),
            CarriedLevelBinder::Destructure(_) => true,
            CarriedLevelBinder::Lockstep(bindings) | CarriedLevelBinder::Ranges(bindings) => {
                bindings
                    .iter()
                    .any(|(_, name)| !self.is_synthetic_itera_binder(*name))
            }
        });
        if has_authored_binder {
            let mutable = collected.iter().any(|level| level.mutable);
            writer.write(" ");
            write_loop_binder_marker(writer, mutable, surface);
            writer.write(" ");
            for (index, level) in collected.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                self.write_carried_level_binder(&level.binder, surface, writer);
            }
        }

        let (leaf_body, leaf_start) = leaf.as_parts();
        writer.writeln(" {");
        writer.indented(|writer| {
            self.write_block_from(leaf_body, leaf_start, names, surface, writer);
            self.write_block_end_trivia(leaf_body, writer);
        });
        writer.write("}");
    }

    /// Emit one clause's source head for a carried-state reduction.
    fn write_carried_level_source(
        &self,
        source: &CarriedLevelSource<'_>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match source {
            CarriedLevelSource::Single { mode, iter } => {
                self.write_itera_clause_source(*mode, iter, names, surface, writer);
            }
            CarriedLevelSource::Lockstep(sources) => {
                writer.write(surface.keyword(TokenKind::Ex));
                writer.write(" ");
                for (index, item) in sources.iter().enumerate() {
                    if index > 0 {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("cum"));
                        writer.write(" ");
                    }
                    self.write_expr(item, names, surface, writer);
                }
            }
            CarriedLevelSource::Ranges(ranges) => {
                for (index, range) in ranges.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    writer.write(surface.contextual_keyword("ab"));
                    writer.write(" ");
                    self.write_expr(range, names, surface, writer);
                }
            }
        }
    }

    /// Emit one clause's binder group for a carried-state reduction.
    fn write_carried_level_binder(
        &self,
        binder: &CarriedLevelBinder<'_>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match binder {
            CarriedLevelBinder::Single(name) => {
                if self.is_synthetic_itera_binder(*name) {
                    writer.write("?");
                } else {
                    writer.write(&self.symbol_to_string(*name));
                }
            }
            CarriedLevelBinder::Destructure(pattern) => {
                self.write_destructure_pattern(pattern, surface, writer);
            }
            CarriedLevelBinder::Lockstep(bindings) => {
                for (index, (_, binding_name)) in bindings.iter().enumerate() {
                    if index > 0 {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword("cum"));
                        writer.write(" ");
                    }
                    if self.is_synthetic_itera_binder(*binding_name) {
                        writer.write("?");
                    } else {
                        writer.write(&self.symbol_to_string(*binding_name));
                    }
                }
            }
            CarriedLevelBinder::Ranges(bindings) => {
                for (index, (_, binding_name)) in bindings.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    if self.is_synthetic_itera_binder(*binding_name) {
                        writer.write("?");
                    } else {
                        writer.write(&self.symbol_to_string(*binding_name));
                    }
                }
            }
        }
    }

    /// Render an ascription or reconstruct a constructor from retained entries.
    ///
    /// `owner` identifies the target's authored type site and inferred-constructor
    /// witness. `entries == None` takes the ordinary `source ∷ target` path;
    /// `Some`, including an empty slice, permits template/nominal/record/collection
    /// constructor recovery according to the target type. Record and nominal constructor fields
    /// retain their HIR/source order; record type declarations are independently rendered in
    /// canonical label order. Nominal spread sources follow `ex`. The target type is rendered
    /// before trying those recovery paths, so its failure remains recorded even when a
    /// constructor branch does not use that text. Type-rendering errors are deferred to
    /// generation, not returned here.
    #[allow(clippy::too_many_arguments)]
    fn write_verte_expr(
        &self,
        owner: radix_hir::HirId,
        source: &HirExpression,
        target: TypeId,
        entries: Option<&[HirObjectField]>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(owner),
            slot: HirTypeSlot::AscriptionTarget,
        };
        let rendered_target = self
            .type_to_faber_at(&site, target, names, surface)
            .unwrap_or_else(|error| self.record_type_emission_error(error));
        if let Some(entries) = entries {
            if self.write_forma_capture(owner, entries, target, names, surface, writer) {
                return;
            }

            let struct_def = match self.types.get(target) {
                Type::Struct(def_id) => Some(*def_id),
                Type::Applied(base, _) => match self.types.get(*base) {
                    Type::Struct(def_id) => Some(*def_id),
                    _ => None,
                },
                _ => None,
            };
            if let Some(def_id) = struct_def {
                let name = if matches!(self.types.get(target), Type::Applied(..)) {
                    rendered_target
                } else {
                    self.imported_type_spellings
                        .get(&target)
                        .cloned()
                        .unwrap_or_else(|| self.name_for_def(def_id, names))
                };
                // A copy-with-changes source is stored as a `Spread` entry,
                // but source grammar places it after the braces as `ex source`.
                let (sources, fields): (Vec<_>, Vec<_>) = entries
                    .iter()
                    .partition(|field| matches!(field.key, HirObjectKey::Spread(_)));
                if self.inferred_constructor_ids.contains(&owner) {
                    writer.write("_");
                } else {
                    writer.write(&name);
                }
                writer.write(" {");
                if !fields.is_empty() {
                    writer.write(" ");
                }
                for (idx, field) in fields.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    self.write_genus_field(field, names, surface, writer);
                }
                if !fields.is_empty() {
                    writer.write(" ");
                }
                writer.write("}");
                for source in sources {
                    if let HirObjectKey::Spread(expr) = &source.key {
                        writer.write(" ");
                        writer.write(surface.keyword(TokenKind::Ex));
                        writer.write(" ");
                        self.write_expr_prec(expr, 12, names, surface, writer);
                    }
                }
                return;
            }

            match self.types.get(target) {
                Type::Record(_) | Type::Complex(_) => {
                    if self.inferred_constructor_ids.contains(&owner) {
                        writer.write("_");
                    } else {
                        writer.write(&rendered_target);
                    }
                    // A copy-with-changes source is stored as a `Spread` entry,
                    // but source grammar places it after the braces as `from source`.
                    let (sources, fields): (Vec<_>, Vec<_>) = entries
                        .iter()
                        .partition(|field| matches!(field.key, HirObjectKey::Spread(_)));
                    if fields.is_empty() {
                        writer.write(" {}");
                    } else {
                        // Construction entries are source-ordered HIR, unlike the canonical
                        // label order used to render the record type itself. Preserve that order
                        // for re-emission and round trips, whether or not a type-form witness exists.
                        writer.write(" { ");
                        for (idx, field) in fields.iter().enumerate() {
                            if idx > 0 {
                                writer.write(", ");
                            }
                            self.write_genus_field(field, names, surface, writer);
                        }
                        writer.write(" }");
                    }
                    for source in sources {
                        if let HirObjectKey::Spread(expr) = &source.key {
                            writer.write(" ");
                            writer.write(surface.keyword(TokenKind::Ex));
                            writer.write(" ");
                            self.write_expr_prec(expr, 12, names, surface, writer);
                        }
                    }
                    return;
                }
                Type::Map(_, _) | Type::Array(_) | Type::Set(_) => {
                    self.write_json_object_entries(entries, names, surface, writer);
                    writer.write(" ∷ ");
                    writer.write(&rendered_target);
                    return;
                }
                Type::Primitive(Primitive::Valor) => {
                    self.write_json_object_entries(entries, names, surface, writer);
                    return;
                }
                _ => {}
            }
        }

        if matches!(self.types.get(target), Type::Complex(_))
            && let HirExpressionKind::Tuple(items, None) = &source.kind
        {
            writer.write(&rendered_target);
            writer.write("(");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_expr(item, names, surface, writer);
            }
            writer.write(")");
            return;
        }

        // `∷` is a postfix cast, so its source must be emitted at unary
        // strength. This keeps compound list elements such as `n % 256`
        // grouped as `(n % 256) ∷ T` instead of letting the cast bind to the
        // trailing arithmetic operand after a reparse.
        self.write_expr_prec(source, 12, names, surface, writer);
        writer.write(" ∷ ");
        writer.write(&rendered_target);
    }

    /// Emit JSON-style entries with colon separators, preserving input order.
    ///
    /// An empty slice emits `{}`; target type/ascription syntax belongs to the
    /// caller. Field-key and spread rules are shared with `literal.rs` so this
    /// path agrees with literal and pattern emission.
    fn write_json_object_entries(
        &self,
        entries: &[HirObjectField],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write("{");
        if !entries.is_empty() {
            writer.write(" ");
            for (idx, field) in entries.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                self.write_json_field(field, names, surface, writer);
            }
            writer.write(" ");
        }
        writer.write("}");
    }

    /// Recover a `forma` template capture as backtick syntax if its shape matches.
    ///
    /// Recognition uses the resolved target name `forma`, a literal `template`
    /// field, and an optional `params` array containing ordinary expressions only.
    /// Extra/unsupported fields or array elements return false without writing,
    /// letting the caller emit an ordinary constructor. On success, `owner` may
    /// restore authored template text/labels; absent or empty params omit actuals.
    /// This is shape recognition, not a separate builtin-identity validation:
    /// a non-builtin struct with the collected name `forma` can also match.
    /// Duplicate recognized fields replace earlier ones during the probe; unique
    /// fields are an upstream obligation. Refusal writes no text, but the caller
    /// may already have recorded an error while rendering the target type.
    fn write_forma_capture(
        &self,
        owner: radix_hir::HirId,
        entries: &[HirObjectField],
        target: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let Type::Struct(def_id) = self.types.get(target) else {
            return false;
        };
        if self.name_for_def(*def_id, names) != "forma" {
            return false;
        }

        let mut template = None;
        let mut params = None;
        for field in entries {
            let name = match &field.key {
                HirObjectKey::Ident(sym) | HirObjectKey::String(sym) => self.symbol_to_string(*sym),
                _ => return false,
            };
            match name.as_str() {
                "template" => template = field.value.as_ref(),
                "params" => params = field.value.as_ref(),
                _ => return false,
            }
        }

        let Some(template) = template else {
            return false;
        };
        let HirExpressionKind::Literal(radix_hir::HirLiteral::String(sym)) = &template.kind else {
            return false;
        };

        let param_exprs = match params {
            Some(params) => match &params.kind {
                HirExpressionKind::Array(elements) => {
                    let mut exprs = Vec::with_capacity(elements.len());
                    for element in elements {
                        let HirArrayElement::Expr(expr) = element else {
                            return false;
                        };
                        exprs.push(expr);
                    }
                    Some(exprs)
                }
                _ => return false,
            },
            None => None,
        };

        let authored = self.template_holes.get(&owner);
        let sym = authored.map_or(sym, |holes| &holes.template);
        writer.write("`");
        // Raw payload: `writer.write` would re-indent every content line by the
        // enclosing block level, and the re-indented text is part of the raw
        // string on the next round — the emit would never stabilize.
        writer.write_raw(self.interner.resolve(*sym));
        writer.write("`");
        if let Some(param_exprs) = param_exprs
            && !param_exprs.is_empty()
        {
            self.write_template_actuals(&param_exprs, authored, names, surface, writer);
        }
        true
    }

    /// Emit template actuals positionally or in the sidecar's authored label order.
    ///
    /// Missing presentation or an empty label list uses argument order. Recorded
    /// positions must index `args`; an out-of-range position currently leaves its
    /// `label: ` without an expression rather than recording an error. An empty
    /// argument list with no labels emits `()`. The caller owns delimiters around
    /// the template payload itself.
    fn write_template_actuals(
        &self,
        args: &[&HirExpression],
        authored: Option<&radix_hir::HirTemplateHoles>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write("(");
        match authored {
            Some(holes) if !holes.labeled_actuals.is_empty() => {
                for (idx, (label, position)) in holes.labeled_actuals.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    writer.write(&self.symbol_to_string(*label));
                    writer.write(": ");
                    if let Some(arg) = args.get(*position as usize).copied() {
                        self.write_expr(arg, names, surface, writer);
                    }
                }
            }
            _ => {
                for (idx, arg) in args.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    self.write_expr(arg, names, surface, writer);
                }
            }
        }
        writer.write(")");
    }

    /// Reconstruct a handled body while retaining its grammar-level attachment.
    ///
    /// A recognized post-test loop places the handler before `dum`; a sole tail
    /// accepting an attached handler keeps that form. Other bodies use `fac`,
    /// preserving a synthetic block's breakable modifier when present. The catch
    /// binding name is required by HIR and rendered with the shared catch writer.
    fn write_handled_expr(
        &self,
        body: &HirBlock,
        catch: &HirCape,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(expr) = &body.expr
            && let HirExpressionKind::Loop(loop_block) = &expr.kind
            && let Some((body_stmts, cond)) = self.as_fac_loop(loop_block)
        {
            writer.write(surface.contextual_keyword("fac"));
            self.write_fac_omnia_marker(loop_block, surface, writer);
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_stmts(body_stmts, names, surface, writer);
                self.write_block_end_trivia(loop_block, writer);
            });
            // Grammar order is `fac block cape_clause? (dum expression)?`:
            // the handler precedes the loop condition. Writing `cape` after
            // `dum cond` is rejected on re-parse (PARSE020 `fac_cape_after_dum`).
            writer.write("}");
            writer.newline();
            if self
                .trivia
                .for_continuation_def(catch.binding_def_id)
                .is_some()
            {
                writer.newline();
                self.write_cape_continuation_trivia(catch, writer);
            }
            writer.write(surface.keyword(TokenKind::Cape));
            writer.write(" ");
            self.write_cape_block_named(
                &catch.body,
                Some(catch.binding_name),
                names,
                surface,
                writer,
            );
            if self.trivia.for_continuation(cond.id).is_some() {
                writer.newline();
                writer.newline();
                self.write_hir_continuation_trivia(cond.id, writer);
            } else {
                writer.write(" ");
            }
            writer.write(surface.contextual_keyword("dum"));
            writer.write(" ");
            self.write_expr(cond, names, surface, writer);
            return;
        }

        // Attached handlers (`elige … cape`, `dum … cape`, `itera … cape`):
        // the handled body's tail is the construct itself. Re-emitting it as
        // `fac { … } cape` would demote that tail to a statement.
        if body.statements.is_empty()
            && let Some(expr) = &body.expr
            && self.accepts_attached_cape(expr)
        {
            self.write_expr(expr, names, surface, writer);
            if self
                .trivia
                .for_continuation_def(catch.binding_def_id)
                .is_some()
            {
                writer.newline();
                writer.newline();
                self.write_cape_continuation_trivia(catch, writer);
            } else {
                writer.write(" ");
            }
            writer.write(surface.keyword(TokenKind::Cape));
            writer.write(" ");
            self.write_cape_block_named(
                &catch.body,
                Some(catch.binding_name),
                names,
                surface,
                writer,
            );
            return;
        }

        // `fac omnia` rides the synthetic `Block` tail the same way
        // `write_fac_body` unwraps it; the handler keyword follows the body.
        let modifier = if body.statements.is_empty() {
            match body.expr.as_deref().map(|expr| &expr.kind) {
                Some(HirExpressionKind::Block(inner)) => inner
                    .breakable
                    .and_then(radix_hir::HirBreakableKind::fac_modifier_key),
                _ => None,
            }
        } else {
            None
        };
        writer.write(surface.contextual_keyword("fac"));
        if let Some(modifier) = modifier {
            writer.write(" ");
            writer.write(surface.contextual_keyword(modifier));
        }
        writer.writeln(" {");
        writer.indented(|writer| {
            self.write_fac_body(body, names, surface, writer);
            self.write_block_end_trivia(body, writer);
        });
        writer.write("}");
        writer.newline();
        if self
            .trivia
            .for_continuation_def(catch.binding_def_id)
            .is_some()
        {
            writer.newline();
            self.write_cape_continuation_trivia(catch, writer);
        }
        writer.write(surface.keyword(TokenKind::Cape));
        writer.write(" ");
        self.write_cape_block_named(
            &catch.body,
            Some(catch.binding_name),
            names,
            surface,
            writer,
        );
    }

    /// Whether the rendered form accepts an attached handler without a `fac` wrapper.
    ///
    /// Match-shaped HIR needs an `elige` witness; an ordinary authored `discerne`
    /// must not be treated as a switch merely because its semantic shape matches.
    fn accepts_attached_cape(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Discerne { .. } => self.elige_expr_ids.contains(&expr.id),
            HirExpressionKind::Dum(..)
            | HirExpressionKind::Itera { .. }
            | HirExpressionKind::IteraRange { .. }
            | HirExpressionKind::IteraLockstep { .. } => true,
            _ => false,
        }
    }

    /// Render a handled body, unwrapping a sole block tail when present.
    ///
    /// Lowering uses that shape for a synthetic wrapper, but this probe does not
    /// check origin or the inner block's breakable marker. Statements or any other
    /// tail keep the ordinary block path. The outer handler writer owns braces,
    /// modifiers, and end-trivia placement, including which block supplies trivia.
    fn write_fac_body(
        &self,
        body: &HirBlock,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if body.statements.is_empty()
            && let Some(expr) = &body.expr
            && let HirExpressionKind::Block(inner) = &expr.kind
        {
            self.write_block(inner, names, surface, writer);
            return;
        }
        self.write_block(body, names, surface, writer);
    }

    /// Emit one optional/asserting tail after the caller has rendered its receiver.
    ///
    /// `prefixes` supplies the entire access boundary. Member symbols project to
    /// the intrinsic locale surface only when the caller has classified the
    /// receiver accordingly; index expressions and calls share ordinary writers.
    fn write_postfix_chain_tail(
        &self,
        prefixes: PostfixChainPrefixes,
        tail: PostfixChainTail<'_>,
        receiver_projects_intrinsic: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match tail {
            PostfixChainTail::Member(name) => {
                writer.write(prefixes.member);
                let spelling = if receiver_projects_intrinsic {
                    self.method_name_to_surface(name, surface)
                } else {
                    self.symbol_to_string(name)
                };
                writer.write(&spelling);
            }
            PostfixChainTail::Index(index) => {
                writer.write(prefixes.index_open);
                self.write_expr(index, names, surface, writer);
                writer.write("]");
            }
            PostfixChainTail::Call(args) => {
                writer.write(prefixes.call_open);
                self.write_call_args(args, names, surface, writer);
                writer.write(")");
            }
        }
    }

    /// Emit explicit call type arguments, omitting angle brackets for an empty slice.
    ///
    /// Arguments retain HIR order. Semantic parameter symbols carrying the explicit
    /// size marker are rendered as localized size arguments; all other entries use
    /// canonical type emission, not an authored occurrence-site lookup. Size
    /// operands are retained symbol text rather than recursively localized terms;
    /// callers must supply an explicit-size encoding with a source-ready operand.
    fn write_call_type_args(
        &self,
        type_args: &[TypeId],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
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
            // A marked size argument travels as a `Param` spelled with the
            // size marker (`radix_types::parse_explicit_size`): re-emit the
            // marker in the reader surface, then its operand.
            if let Type::Param(sym) = self.types.get(*ty) {
                let raw = self.interner.resolve(*sym);
                if let Some(operand) = raw.strip_prefix(radix_types::EXPLICIT_SIZE_MARKER) {
                    writer.write(surface.keyword(TokenKind::Magnitudo));
                    writer.write(" ");
                    writer.write(operand);
                    continue;
                }
                if let Some(operand) = radix_types::parse_explicit_policy(raw) {
                    writer.write(surface.keyword(TokenKind::Via));
                    writer.write(" ");
                    writer.write(operand);
                    continue;
                }
            }
            writer.write(&self.type_to_faber(*ty, names, surface));
        }
        writer.write(">");
    }

    /// Emit ordered arguments, including access markers and spread, without delimiters.
    ///
    /// Direct, method, optional, and non-null calls share the argument grammar;
    /// keeping markers here prevents their spellings from drifting. An empty
    /// slice emits nothing. Ordinary calls must be positional: argument names
    /// are ignored here. Named variant fields are handled separately by
    /// `write_finge_construction`, not by this writer. Marker and spread syntax
    /// retain HIR order and do not perform access checking or evaluate arguments.
    fn write_call_args(
        &self,
        args: &[HirCallArg],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (idx, arg) in args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if let Some(marker) = arg.marker {
                writer.write(surface.keyword(match marker {
                    radix_hir::HirArgMarker::Ref => TokenKind::De,
                    radix_hir::HirArgMarker::Mut => TokenKind::In,
                    radix_hir::HirArgMarker::Own => TokenKind::Own,
                    radix_hir::HirArgMarker::Copy => TokenKind::Copy,
                    radix_hir::HirArgMarker::Axis => TokenKind::Axis,
                }));
                writer.write(" ");
            }
            if arg.spread {
                writer.write(surface.keyword(TokenKind::Sparge));
                writer.write(" ");
            }
            self.write_expr(&arg.expr, names, surface, writer);
        }
    }

    /// Recognize the synthesized tensor-zero call and return its receiver type.
    ///
    /// Requires a typed tensor `Vacua` receiver, canonical `crea` name, no type
    /// arguments, and exactly two value arguments. Missing type or a shape/name
    /// mismatch returns `None`. Argument contents are not checked: analyzed HIR
    /// must already establish the synthesized fill/extents contract.
    fn typed_zero_tensor(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        type_args: &[TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Option<TypeId> {
        if !matches!(receiver.kind, HirExpressionKind::Vacua)
            || !type_args.is_empty()
            || args.len() != 2
        {
            return None;
        }
        let ty = receiver.ty?;
        if !matches!(self.types.get(ty), Type::Tensor(..)) {
            return None;
        }
        // Typecheck rewrites the synthesized call to the canonical spelling.
        (self.interner.resolve(name) == "crea").then_some(ty)
    }

    /// Recognize an unwitnessed vector/matrix zero-array as a typed-zero constructor.
    ///
    /// An authored ascription at `id` prevents this recovery, even for all-zero
    /// contents. Array leaves must be numeric zeros, with no spreads or holes;
    /// this does not validate the array's dimensions against `target`.
    fn is_typed_zero_register(
        &self,
        id: radix_hir::HirId,
        source: &HirExpression,
        target: TypeId,
    ) -> bool {
        /// Check nested array leaves without interpreting or evaluating expressions.
        /// Empty arrays satisfy this structural test; shape validity belongs upstream.
        fn zero_leaves(expr: &HirExpression) -> bool {
            match &expr.kind {
                HirExpressionKind::Array(items) => items.iter().all(|item| match item {
                    HirArrayElement::Expr(inner) => zero_leaves(inner),
                    _ => false,
                }),
                HirExpressionKind::Literal(HirLiteral::Int(0)) => true,
                HirExpressionKind::Literal(HirLiteral::Float(value)) => *value == 0.0,
                _ => false,
            }
        }
        if !matches!(self.types.get(target), Type::Vector(..) | Type::Matrix(..)) {
            return false;
        }
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(id),
            slot: HirTypeSlot::AscriptionTarget,
        };
        if self.authored_type_forms.contains_key(&site) {
            return false;
        }
        matches!(source.kind, HirExpressionKind::Array(_)) && zero_leaves(source)
    }

    /// Emit a typed zero using `owner`'s authored type form, or canonical `ty`.
    ///
    /// The `TypedZero` occurrence site is distinct from an ascription target;
    /// looking up the wrong slot would lose the authored head. Type errors record
    /// deferred failure before the empty braces are appended.
    fn write_typed_zero(
        &self,
        owner: radix_hir::HirId,
        ty: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let site = HirTypeSite {
            owner: HirOwnerRef::Hir(owner),
            slot: HirTypeSlot::TypedZero,
        };
        let rendered = self
            .type_to_faber_at(&site, ty, names, surface)
            .unwrap_or_else(|error| self.record_type_emission_error(error));
        writer.write(&rendered);
        writer.write(" {}");
    }

    /// Re-emit a `finge` variant construction.
    ///
    /// `variant_def` must be a variant identified by generation's local/imported
    /// variant set. Fields retain order and use optional names with `=`. With no
    /// fields, the localized `finge` form has no field braces. Import and ambiguity
    /// spellings take priority over the fallback name table. Bare variant value
    /// paths are emitted separately by the `Path` expression arm.
    ///
    /// `finge` construction lowers to a plain call shape
    /// (`Call(Path(variant_def), [], fields)`), so the callee being a variant
    /// def is the recoverable signal. A bare `<variant>()` re-emit is not
    /// valid source: the type-call constructor spelling is retired.
    fn write_finge_construction(
        &self,
        variant_def: DefId,
        type_args: &[TypeId],
        fields: &[HirCallArg],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // A call-form construction (`Variant(value)`) lowers with unnamed
        // arguments. `finge` takes named fields only, so preserve the authored
        // call shape (including applied type arguments) instead of inventing
        // names or writing a positional braced form that cannot parse.
        if fields.iter().any(|field| field.name.is_none()) {
            let spelling = self
                .authored_variant_spellings
                .get(&variant_def)
                .and_then(|spelling| {
                    self.localize_fault_variant_path(spelling, names, surface)
                        .or_else(|| Some(spelling.clone()))
                })
                .or_else(|| self.qualified_local_variants.get(&variant_def).cloned())
                .unwrap_or_else(|| self.name_for_def_imported(variant_def, names));
            writer.write(&spelling);
            self.write_call_type_args(type_args, names, surface, writer);
            writer.write("(");
            self.write_call_args(fields, names, surface, writer);
            writer.write(")");
            return;
        }
        // A fieldless construction still needs the localized `finge` keyword;
        // its retained qualified spelling supplies only the variant path.
        if fields.is_empty()
            && let Some(spelling) = self.authored_variant_spellings.get(&variant_def)
        {
            writer.write(surface.keyword(TokenKind::Finge));
            writer.write(" ");
            writer.write(
                &self
                    .localize_fault_variant_path(spelling, names, surface)
                    .unwrap_or_else(|| spelling.clone()),
            );
            return;
        }
        writer.write(surface.keyword(TokenKind::Finge));
        writer.write(" ");
        // Bare local names that two local unions share (or that collide with
        // an imported variant) re-parse ambiguously; use the union-qualified
        // two-part spelling exactly where the source needed it.
        let spelling = self
            .authored_variant_spellings
            .get(&variant_def)
            .and_then(|spelling| {
                self.localize_fault_variant_path(spelling, names, surface)
                    .or_else(|| Some(spelling.clone()))
            })
            .or_else(|| self.qualified_local_variants.get(&variant_def).cloned())
            .unwrap_or_else(|| self.name_for_def_imported(variant_def, names));
        writer.write(&spelling);
        if !fields.is_empty() {
            writer.write(" { ");
            for (idx, field) in fields.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                if let Some(name) = field.name {
                    writer.write(&self.symbol_to_string(name));
                    writer.write(" = ");
                }
                self.write_expr(&field.expr, names, surface, writer);
            }
            writer.write(" }");
        }
    }

    /// The `(receiver, canonical method, argument)` of an authored numeric
    /// twin call whose desugar left the call's node id on the node itself: an
    /// in-place `Assign` (`place ← place op arg`, `place ← op place`) or a
    /// value twin `Binary` / `Unary` (`x.added(y)`, `x.negated()`). `None`
    /// when `expr` is not a recorded twin or no longer has the desugared
    /// shape or no operator-to-method mapping exists. The returned argument is
    /// `None` for a unary twin, not a failed lookup. The effect-hoisted `Block`
    /// spelling is handled by `hoisted_numeric_twin`.
    ///
    /// Assignment recovery trusts analysis to make the stored place and the
    /// operator's receiver denote the same place; it does not compare them. The
    /// returned canonical name still needs output-locale projection. `ops.rs`
    /// shares this read-only probe so a recovered call receives postfix precedence.
    pub(super) fn numeric_twin_call<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(&'e HirExpression, &'static str, Option<&'e HirExpression>)> {
        if !self.numeric_twin_ids.contains(&expr.id) {
            return None;
        }
        match &expr.kind {
            // The store's implicit conversion and widening nodes are the
            // checker's, not part of the authored call; the stored place is
            // the authored receiver.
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
            // A value twin is the operator node the rewrite left at the
            // call's id; the operator's operand is the authored receiver.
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
    ///
    /// Non-mean axis reductions require a `Reduction` node; `Mean` requires an outer
    /// division whose numerator becomes a reduction after peeling conversion nodes.
    /// Missing presentation or a shape mismatch returns `None`, allowing ordinary
    /// expression dispatch. Success clones the small sugar record, borrows the
    /// receiver, and leaves HIR and deferred-error state unchanged.
    ///
    /// This does not compare the reduction operator, group, or mean divisor to
    /// the witness. Their coherence and axis validity belong to analysis. `ops.rs`
    /// uses the same probe to give a recovered method call postfix precedence.
    pub(super) fn axis_sugar_call<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(&'e HirExpression, radix_hir::HirAxisSugar)> {
        let sugar = self.axis_sugar.get(&expr.id)?.clone();
        let reduction = match sugar.method {
            radix_hir::HirAxisMethod::Mean => match &expr.kind {
                radix_hir::HirExpressionKind::Binary(
                    radix_hir::HirBinOp::Div
                    | radix_hir::HirBinOp::HadamardDiv
                    | radix_hir::HirBinOp::TrueDiv,
                    numerator,
                    _,
                ) => strip_conversion_wrappers(numerator),
                radix_hir::HirExpressionKind::Block(block) => {
                    let tail = block.expr.as_deref()?;
                    let radix_hir::HirExpressionKind::Binary(
                        radix_hir::HirBinOp::Div
                        | radix_hir::HirBinOp::HadamardDiv
                        | radix_hir::HirBinOp::TrueDiv,
                        numerator,
                        _,
                    ) = &strip_conversion_wrappers(tail).kind
                    else {
                        return None;
                    };
                    strip_conversion_wrappers(numerator)
                }
                _ => return None,
            },
            radix_hir::HirAxisMethod::Sum
            | radix_hir::HirAxisMethod::Max
            | radix_hir::HirAxisMethod::Min
            | radix_hir::HirAxisMethod::ArgMax
            | radix_hir::HirAxisMethod::ArgMin => expr,
        };
        let radix_hir::HirExpressionKind::Reduction { source, .. } = &reduction.kind else {
            return None;
        };
        // A runtime mean binds an arbitrary receiver once so its sum and grouped
        // count cannot repeat an effectful call. Inline that compiler-created
        // local for presentation, restoring the authored `receiver.mean(axis n)`.
        if let (
            radix_hir::HirExpressionKind::Block(block),
            radix_hir::HirExpressionKind::Path(def_id),
        ) = (&expr.kind, &source.kind)
            && let Some(radix_hir::HirStatement {
                kind: radix_hir::HirStatementKind::Local(local),
                ..
            }) = block
                .statements
                .iter()
                .find(|statement| matches!(&statement.kind, radix_hir::HirStatementKind::Local(local) if local.def_id == *def_id))
            && let Some(receiver) = local.init.as_ref()
        {
            return Some((receiver, sugar));
        }
        Some((source, sugar))
    }

    /// Emit `receiver.method(axis n)` for the single axis in the retained witness.
    ///
    /// Method and axis-marker spellings project through the output surface, with
    /// a canonical method fallback if no intrinsic row exists. The generator's
    /// lookup retains one record per expression ID; this writer does not rebuild
    /// an axis list from multiple presentation records or the expanded group.
    fn write_axis_sugar_call(
        &self,
        source: &HirExpression,
        sugar: &radix_hir::HirAxisSugar,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec(source, 13, names, surface, writer);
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
            &surface
                .intrinsic_surface(canonical)
                .unwrap_or_else(|| canonical.to_owned()),
        );
        writer.write("(");
        writer.write(surface.keyword(TokenKind::Axis));
        writer.write(" ");
        writer.write(&sugar.axis.to_string());
        writer.write(")");
    }

    /// The authored in-place twin call an effect-hoisted desugar wrapped in a
    /// block (`xs[f()].add(2)` desugars to a `__place` temporary plus the
    /// store): each temporary is inlined back into the store so re-emission
    /// prints `place.method(arg)`, not the checker's temporaries. `None` when
    /// `expr` is not a recorded twin, the block/initializer/store shape differs,
    /// or no canonical twin name exists. The optional argument is absent for a
    /// unary twin; returned expressions are owned clones, leaving HIR untouched.
    /// Only the compiler-produced temporary pattern is supported; this is not
    /// general-purpose local substitution or an effect analysis. Every prefix
    /// statement must be an initialized local and the last statement an assignment;
    /// unused locals and agreement between the read/store places are not checked.
    /// `ops.rs` calls this probe too, so temporary substitution must remain local
    /// to returned clones and must not alter the generator's presentation indexes.
    pub(super) fn hoisted_numeric_twin(
        &self,
        expr: &HirExpression,
    ) -> Option<(HirExpression, &'static str, Option<HirExpression>)> {
        if !self.numeric_twin_ids.contains(&expr.id) {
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
            let Some(init) = &local.init else {
                return None;
            };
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
    /// binds looser than the postfix chain, with its glyph delimiters. The
    /// method form would print `(receiver).round()`, which cannot follow a
    /// statement-head output keyword; the glyph form `⌊receiver⌉` is the same
    /// operation and starts with its own delimiter.
    /// `None` covers an ineligible shape, arguments/type arguments, an existing
    /// glyph witness, or a name without rounding delimiters. The receiver is
    /// borrowed; this recognition does not rewrite HIR.
    fn parenthesized_rounding_receiver<'e>(
        &self,
        expr: &'e HirExpression,
        surface: &impl KeywordSurface,
    ) -> Option<(&'e HirExpression, &'static str, &'static str)> {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, _) = &expr.kind else {
            return None;
        };
        if !type_args.is_empty() || !args.is_empty() || self.glyph_ids.contains(&expr.id) {
            return None;
        }
        if self.expr_precedence(receiver) > 13 {
            return None;
        }
        let (open, close) = self.rounding_delimiters(*name, surface)?;
        Some((&**receiver, open, close))
    }

    /// The glyph delimiters of a rounding twin (`floor`, `ceiling`, `round`),
    /// matched by canonical or localized name.
    /// An unrelated name returns `None`, leaving ordinary method-call emission.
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
    ///
    /// Accepts any inner method call with no value or type arguments; it does not
    /// verify that the method is `radix`. `None` means the inner shape is unsuitable.
    /// The caller must supply a coherent outer witness: later glyph dispatch is
    /// not a general recovery path for stale or mismatched presentation.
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

    /// The glyph prefix of a radical twin (`sqrt` square root, `cbrt`
    /// cube root), matched by canonical or localized name; other names return `None`.
    fn radical_prefix(&self, name: Symbol, surface: &impl KeywordSurface) -> Option<&'static str> {
        let spelling = self.symbol_to_string(name);
        let glyphs = [("sqrt", "√"), ("cbrt", "∛")];
        glyphs.into_iter().find_map(|(canonical, glyph)| {
            let localized = surface.intrinsic_surface(canonical);
            (spelling == canonical || localized.as_deref() == Some(spelling.as_str()))
                .then_some(glyph)
        })
    }

    /// The output spelling of a math prefix word (`sin`, `atanh`) when
    /// `name` is one of `radix_lexer::MATH_PREFIX_KEYS`, as authored canonical
    /// or in the output pack's spelling; a pack without a row keeps the key.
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

    /// `receiver.method(argument)` for an authored numeric twin call, in the
    /// output locale's surface spelling. `None` emits no argument for a unary
    /// twin. A missing intrinsic surface row retains the canonical method name.
    fn write_twin_call(
        &self,
        receiver: &HirExpression,
        canonical: &'static str,
        argument: Option<&HirExpression>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_expr_prec(receiver, 13, names, surface, writer);
        writer.write(".");
        writer.write(
            &surface
                .intrinsic_surface(canonical)
                .unwrap_or_else(|| canonical.to_owned()),
        );
        writer.write("(");
        if let Some(argument) = argument {
            self.write_expr(argument, names, surface, writer);
        }
        writer.write(")");
    }

    /// Localize a canonical intrinsic method name through the target surface.
    ///
    /// Checked HIR uses canonical intrinsic method symbols: typechecking rewrites
    /// localized spellings after HIR lowering. Emission projects those symbols
    /// through the output pack, since a canonical Latin name can be invalid in
    /// another reader locale. A missing surface row keeps the canonical spelling.
    fn method_name_to_surface(&self, name: Symbol, surface: &impl KeywordSurface) -> String {
        let canonical = self.symbol_to_string(name);
        surface.intrinsic_surface(&canonical).unwrap_or(canonical)
    }

    /// Spelling for a method call on the given receiver.
    ///
    /// Intrinsic-capable receivers project canonical method symbols through the
    /// output pack. Builtin directional views also project their catalog methods;
    /// a builtin `sermo` receiver's `meus`/`tuus` methods instead use the corresponding
    /// view type's surface row. These exceptions require builtin definition identity,
    /// not merely a user struct with a familiar name.
    ///
    /// Other nominal and module-import receivers retain their symbol spelling:
    /// translating a user method named `longitudo` to `length`, for example, would
    /// break the link to its unchanged declaration. Missing type information falls
    /// through to that symbol spelling rather than inferring a receiver family.
    fn method_spelling(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        if self.receiver_projects_intrinsic(receiver) {
            self.method_name_to_surface(name, surface)
        } else if self.directional_view_projects_method(receiver, name, names) {
            // `t.accipe()` / `t.fini()` on a directional view re-emit as the
            // pack's `[intrinsics]` row (en: `t.get()` / `t.finish()`).
            self.method_name_to_surface(name, surface)
        } else if let Some(view) = self.sermo_view_method(receiver, name, names) {
            // `s.meus<T>()` / `s.tuus<T>()` use the view type's pack row;
            // English therefore emits `s.send<T>()` / `s.receive<T>()`.
            surface
                .type_surface(TypeBindingKind::Frame(view))
                .to_owned()
        } else {
            self.symbol_to_string(name)
        }
    }

    /// Whether `name` is a locale-projected method (`radix_intrinsics::SERMO_VIEW_METHODS`)
    /// called on a `meus`/`tuus` directional view receiver.
    ///
    /// Missing type information or a non-catalog name returns false. Reference,
    /// optional, alias, and applied wrappers are peeled before requiring a builtin
    /// view identity from the name map; matching a user-defined name is insufficient.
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
    ///
    /// Returns the view family only for a canonical `meus`/`tuus` name and a
    /// builtin receiver, peeling reference/optional/alias wrappers. Missing types,
    /// other method names, or unmatched receiver shapes return `None`, so the
    /// ordinary symbol spelling remains in use.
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

    /// Whether a method-call receiver expression denotes an intrinsic-capable
    /// receiver (a collection, a tensor, or a primitive value) whose method
    /// name must project through the target surface.
    ///
    /// This is an explicit set of receiver types, not a test for arbitrary
    /// primitive or nominal methods. Nominals and module-import bindings (whose
    /// receiver type is `ignotum`) return false. Missing expression type also
    /// returns false rather than guessing from the method name. Reference,
    /// optional, alias, and applied wrappers are peeled before classification;
    /// the reachable wrapper chain must terminate in the matching type arena.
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
                            | Type::BoundedTextus { .. }
                            | Type::BoundedAscii { .. }
                            | Type::BoundedOcteti { .. }
                            | Type::Map(_, _)
                            | Type::Set(_)
                            | Type::Tensor(_, _)
                            | Type::Matrix(_, _)
                            | Type::Vector(_, _)
                            | Type::Sparsa(_, _)
                            | Type::Intervallum(..)
                            | Type::Atomic(_)
                            | Type::Complex(_)
                            | Type::SizedNumeric(_, _)
                            | Type::ModularWord(_)
                            | Type::Primitive(
                                Primitive::Octeti
                                    | Primitive::Textus
                                    | Primitive::Regex
                                    | Primitive::Match
                                    | Primitive::Numerus
                                    | Primitive::Fractus
                            )
                    );
                }
            }
        }
    }
}

/// The stored value with the checker's implicit conversion and widening
/// nodes stripped: those wrap the desugared twin, not the authored call.
fn strip_store_wrappers(mut value: &HirExpression) -> &HirExpression {
    loop {
        match &value.kind {
            HirExpressionKind::Conversio {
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
///
/// Integer-element mean expansion converts the exact sum before dividing. This
/// probe strips explicit as well as implicit `Conversio` nodes, but not `Widen`;
/// the enclosing witness authorizes recovering the call instead of those nodes.
fn strip_conversion_wrappers(mut expr: &HirExpression) -> &HirExpression {
    while let HirExpressionKind::Conversio { source, .. } = &expr.kind {
        expr = source;
    }
    expr
}

/// Clone a supported place/twin subtree and substitute its hoisted temporary paths.
///
/// Only field/deref/index/binary/unary nodes recurse; other shapes are cloned
/// unchanged. A matching path returns its initializer clone without recursively
/// substituting inside that initializer. IDs, spans, and types are retained for
/// immediate spelling, not as fresh analyzed HIR. Callers must supply the compiler's
/// hoisted-place pattern rather than an arbitrary graph of dependent locals.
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

/// Project resolved expression/local types and canonical `MethodCall` names from
/// checked field-walk `steps` onto a clone of `authored_body` keyed by span.
///
/// `authored_body` stays untyped during semantic checking so all authored
/// `match` arms survive per-step pruning, while checked steps carry the types
/// and canonicalized intrinsic method symbols needed for locale projection.
/// Extract the sole nested loop expression after `start` leading statements in a block.
fn single_nested_loop_expr(block: &HirBlock, start: usize) -> Option<&HirExpression> {
    if block.expr.is_some() {
        return None;
    }
    let [statement] = block.statements.get(start..)? else {
        return None;
    };
    let HirStatementKind::Expr(nested) = &statement.kind else {
        return None;
    };
    Some(nested)
}

fn project_step_facts_onto_authored_body(
    authored_body: &HirBlock,
    steps: &[HirFieldStep],
) -> HirBlock {
    let mut collector = StepFactCollector::default();
    for step in steps {
        collector.visit_block(&step.body);
    }
    let mut body = authored_body.clone();
    let mut projector = AuthoredBodyFactProjector { facts: &collector };
    projector.visit_block_mut(&mut body);
    body
}

#[inline]
fn span_key(span: Span) -> (u32, u32) {
    (span.start, span.end)
}

#[derive(Default)]
struct StepFactCollector {
    expr_types: FxHashMap<(u32, u32), TypeId>,
    local_types: FxHashMap<(u32, u32), TypeId>,
    method_names: FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitor for StepFactCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        let key = span_key(expr.span);
        if let Some(ty) = expr.ty {
            self.expr_types.entry(key).or_insert(ty);
        }
        if let HirExpressionKind::MethodCall(_, name, ..) = &expr.kind {
            self.method_names.entry(key).or_insert(*name);
        }
        if let HirExpressionKind::IteraCampi { source, steps, .. } = &expr.kind {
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

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(ty) = local.ty
        {
            self.local_types.entry(span_key(stmt.span)).or_insert(ty);
        }
        walk_stmt(self, stmt);
    }
}

struct AuthoredBodyFactProjector<'a> {
    facts: &'a StepFactCollector,
}

impl HirVisitorMut for AuthoredBodyFactProjector<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        let key = span_key(expr.span);
        if expr.ty.is_none()
            && let Some(&ty) = self.facts.expr_types.get(&key)
        {
            expr.ty = Some(ty);
        }
        if let HirExpressionKind::MethodCall(_, name, ..) = &mut expr.kind
            && let Some(&resolved) = self.facts.method_names.get(&key)
        {
            *name = resolved;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        walk_stmt_mut(self, stmt);
        if let HirStatementKind::Local(local) = &mut stmt.kind
            && local.ty.is_none()
            && let Some(&ty) = self.facts.local_types.get(&span_key(stmt.span))
        {
            local.ty = Some(ty);
        }
    }
}
