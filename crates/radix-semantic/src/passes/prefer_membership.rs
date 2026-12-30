//! Recommend collection membership (`∈` / `∉`) for repeated comparisons
//! against the same stable operand.
//!
//! Runs after HIR typechecking when lint is enabled, independently of `W0046`
//! (complexity budgets) and the formatter. A positive chain joins exact
//! equalities (`≡`) with `or` (`aut`) and suggests `∈`; a negative chain joins
//! exact inequalities (`≢`) with `and` (`et`) and suggests `∉`.
//!
//! Collection membership lowers by evaluating the candidate list before the
//! tested value and evaluating the tested value once. To preserve evaluation
//! order and short-circuiting, this pass starts conservatively:
//!
//! - The tested subject must be a stable local or parameter binding (`Path`
//!   resolved to `SymbolKind::Local | SymbolKind::Param`, excluding constants).
//! - Every candidate must be side-effect-free and non-throwing: a plain
//!   literal (or negated numeric literal), a compile-time constant, or a unit
//!   enum variant.
//! - The subject and every candidate must share the exact same resolved,
//!   concrete, membership-compatible type, and bare literals must keep that
//!   same type when written inside an unannotated list literal `[…]`. A
//!   chain whose candidates are all one-scalar `string` literals (or
//!   one-byte `ascii` literals) against an unbounded subject is therefore
//!   silent: the list would infer `string[1]`/`ascii[1]` and fail `∈`/`∉`
//!   membership (`E0962`). One widening candidate (a multi-scalar literal or
//!   an unbounded `string`/`ascii` constant) keeps the chain eligible.
//! - Targets without collection membership lowering (such as C and Wasm
//!   pending #216) and kernel/device bodies stay silent.
//!
//! One warning (`W0073`) is emitted per maximal contiguous eligible chain,
//! preserving source order. A `MachineApplicable` [`DiagnosticFix`] is attached
//! only when verified against the original source slice so surrounding syntax,
//! delimiters, and comments are never damaged.

use crate::locale::LocalePack;
use crate::{
    AccessMarker, Primitive, Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeId,
    TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::{DiagnosticFix, DiagnosticId, FixApplicability};
use radix_hir::visit::{
    HirVisitor, walk_block, walk_expr, walk_field, walk_function, walk_item, walk_method,
    walk_program,
};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirBreakableKind, HirDefMarkKind, HirExpression, HirExpressionKind,
    HirField, HirFunction, HirImportItem, HirItem, HirItemKind, HirLiteral, HirMethod, HirModule,
    HirPresentation, HirTypeParam, HirUnOp, HirVariant,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;

/// Maximum alias-peeling hops before treating a type as unresolved.
const MAX_ALIAS_DEPTH: usize = 32;

/// Membership polarity paired with its logical connective and comparison op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChainKind {
    /// Positive membership (`∈`): `x ≡ a or x ≡ b`.
    Positive,
    /// Negative membership (`∉`): `x ≢ a and x ≢ b`.
    Negative,
}

impl ChainKind {
    const fn from_logical_op(op: HirBinOp) -> Option<Self> {
        match op {
            HirBinOp::Or => Some(Self::Positive),
            HirBinOp::And => Some(Self::Negative),
            _ => None,
        }
    }

    const fn logical_op(self) -> HirBinOp {
        match self {
            Self::Positive => HirBinOp::Or,
            Self::Negative => HirBinOp::And,
        }
    }

    const fn compare_op(self) -> HirBinOp {
        match self {
            Self::Positive => HirBinOp::Eq,
            Self::Negative => HirBinOp::NotEq,
        }
    }

    const fn membership_glyph(self) -> &'static str {
        match self {
            Self::Positive => "∈",
            Self::Negative => "∉",
        }
    }
}

/// One validated comparison term inside a logical chain.
#[derive(Clone, Copy)]
struct ComparisonTerm<'a> {
    subject_def: DefId,
    subject_expr: &'a HirExpression,
    candidate_expr: &'a HirExpression,
    resolved_ty: TypeId,
}

/// Entry produced when flattening unparenthesized links of a logical chain.
enum ChainEntry<'a> {
    /// Unparenthesized leaf eligible to merge with adjacent matching terms.
    Unwrapped(&'a HirExpression),
    /// Parenthesized subexpression that acts as a syntactic boundary.
    Boundary(&'a HirExpression),
}

/// Return whether `target` supports collection membership (`∈` / `∉` over list literals).
///
/// TARGET: C (`E1765`), Wasm (#216), and device/GPU targets do not lower
/// collection membership over list literals, so recommending `∈`/`∉` there
/// would direct the author to an unsupported construct.
#[must_use]
pub const fn target_supports_collection_membership(target: Target) -> bool {
    !matches!(
        target,
        Target::MirWasm | Target::HirC | Target::MirAmd | Target::MirMetal
    )
}

/// Scan typed HIR and warn where repeated comparisons against the same stable
/// operand can be replaced by `∈` or `∉`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn check(
    hir: &HirModule,
    presentation: &HirPresentation,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    source_text: Option<&str>,
    target: Target,
) -> Vec<SemanticError> {
    if !target_supports_collection_membership(target) {
        return Vec::new();
    }
    if module_imports_unsupported_target(hir, interner) {
        return Vec::new();
    }

    let bindings = collect_module_bindings(hir, presentation);
    let mut visitor = PreferMembershipVisitor {
        resolver,
        types,
        interner,
        locale_pack,
        source_text,
        bindings,
        parent_needs_parens: false,
        warnings: Vec::new(),
    };
    walk_program(&mut visitor, hir);
    visitor.warnings
}

/// Return true if a target-native import binds this module to a target that
/// does not support collection membership.
fn module_imports_unsupported_target(hir: &HirModule, interner: &Interner) -> bool {
    hir.items.iter().any(|item| {
        let HirItemKind::Import(import) = &item.kind else {
            return false;
        };
        let Some(target_sym) = import.target else {
            return false;
        };
        Target::from_import_word(interner.resolve(target_sym))
            .is_some_and(|bound| !target_supports_collection_membership(bound))
    })
}

/// HIR-level definition classification collected in one pre-pass.
///
/// HIR lowering allocates fresh `DefId`s for locals, parameters, loop binders,
/// catch binders, and pattern bindings that are not stored in `Resolver`'s
/// top-level symbol map. Collecting them directly from the HIR tree keeps
/// subject and candidate classification independent of resolver scope eviction.
struct ModuleBindings {
    /// Stable local/parameter/loop/pattern bindings eligible as membership subjects.
    subject_bindings: FxHashMap<DefId, Symbol>,
    /// Compile-time constants (module `const` and local `const`) eligible as candidates.
    const_defs: FxHashMap<DefId, Symbol>,
    /// Same-module enum/union variant definitions eligible as candidates.
    variant_defs: FxHashSet<DefId>,
}

struct BindingCollector {
    all_defs: FxHashMap<DefId, Symbol>,
    non_subject_defs: FxHashSet<DefId>,
    const_defs: FxHashMap<DefId, Symbol>,
    variant_defs: FxHashSet<DefId>,
}

impl HirVisitor for BindingCollector {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.all_defs.insert(def_id, name);
    }

    fn visit_item(&mut self, item: &HirItem) {
        self.non_subject_defs.insert(item.def_id);
        match &item.kind {
            HirItemKind::Constant(konst) if konst.statica.is_some() => {
                self.const_defs.insert(item.def_id, konst.name);
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    self.non_subject_defs.insert(method.def_id);
                }
            }
            _ => {}
        }
        walk_item(self, item);
    }

    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        self.non_subject_defs.insert(type_param.def_id);
        self.visit_def(type_param.def_id, type_param.name);
    }

    fn visit_variant(&mut self, variant: &HirVariant) {
        self.non_subject_defs.insert(variant.def_id);
        self.variant_defs.insert(variant.def_id);
        self.visit_def(variant.def_id, variant.name);
    }

    fn visit_import_item(&mut self, item: &HirImportItem) {
        self.non_subject_defs.insert(item.def_id);
        self.visit_def(item.def_id, item.alias.unwrap_or(item.name));
    }

    fn visit_field(&mut self, field: &HirField) {
        self.non_subject_defs.insert(field.def_id);
        walk_field(self, field);
    }

    fn visit_method(&mut self, method: &HirMethod) {
        self.non_subject_defs.insert(method.def_id);
        walk_method(self, method);
    }
}

fn collect_module_bindings(hir: &HirModule, presentation: &HirPresentation) -> ModuleBindings {
    let mut collector = BindingCollector {
        all_defs: FxHashMap::default(),
        non_subject_defs: FxHashSet::default(),
        const_defs: FxHashMap::default(),
        variant_defs: FxHashSet::default(),
    };
    walk_program(&mut collector, hir);

    for def_id in presentation
        .decls
        .ids_with_mark(HirDefMarkKind::CompileTimeLocal)
    {
        collector.non_subject_defs.insert(def_id);
        if let Some(&name) = collector.all_defs.get(&def_id) {
            collector.const_defs.insert(def_id, name);
        }
    }

    let subject_bindings = collector
        .all_defs
        .into_iter()
        .filter(|(def_id, _)| !collector.non_subject_defs.contains(def_id))
        .collect();

    ModuleBindings {
        subject_bindings,
        const_defs: collector.const_defs,
        variant_defs: collector.variant_defs,
    }
}

struct PreferMembershipVisitor<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    source_text: Option<&'a str>,
    bindings: ModuleBindings,
    /// True when the immediate parent expression binds tighter than (or at the
    /// same tier as) `∈`/`∉`, so replacing a parenthesized chain must retain
    /// surrounding parentheses.
    parent_needs_parens: bool,
    warnings: Vec<SemanticError>,
}

impl HirVisitor for PreferMembershipVisitor<'_> {
    fn visit_function(&mut self, func: &HirFunction) {
        // TARGET: kernel bodies cannot allocate host list literals for `∈`/`∉`.
        if func.is_kernel {
            return;
        }
        walk_function(self, func);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        // TARGET: `do device` regions follow kernel legality and reject host lists.
        if block
            .breakable
            .is_some_and(HirBreakableKind::is_device_region)
        {
            return;
        }
        let saved = self.parent_needs_parens;
        self.parent_needs_parens = false;
        walk_block(self, block);
        self.parent_needs_parens = saved;
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(op, _, _) = expr.kind
            && let Some(kind) = ChainKind::from_logical_op(op)
        {
            self.check_logical_chain(expr, kind);
            return;
        }

        let saved = self.parent_needs_parens;
        match &expr.kind {
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Format { value: inner, .. }
            | HirExpressionKind::TypeCheck { expr: inner, .. }
            | HirExpressionKind::Ascribe { source: inner, .. } => {
                self.parent_needs_parens = true;
                self.visit_expr(inner);
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let child_needs_parens = !matches!(
                    op,
                    HirBinOp::Or
                        | HirBinOp::And
                        | HirBinOp::Eq
                        | HirBinOp::NotEq
                        | HirBinOp::ApproxEq
                        | HirBinOp::ApproxNotEq
                        | HirBinOp::FuzzyEq
                        | HirBinOp::FuzzyNotEq
                );
                self.parent_needs_parens = child_needs_parens;
                self.visit_expr(lhs);
                self.visit_expr(rhs);
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            } => {
                self.parent_needs_parens = true;
                self.visit_expr(source);
                self.parent_needs_parens = false;
                if let Some(fallback) = recovery {
                    self.visit_expr(fallback);
                }
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.parent_needs_parens = true;
                self.visit_expr(callee);
                self.parent_needs_parens = false;
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::MethodCall(recv, _, _, args, _) => {
                self.parent_needs_parens = true;
                self.visit_expr(recv);
                self.parent_needs_parens = false;
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::Index(base, idx) => {
                self.parent_needs_parens = true;
                self.visit_expr(base);
                self.parent_needs_parens = false;
                self.visit_expr(idx);
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::OptionalChain(base, chain_kind) => {
                self.parent_needs_parens = true;
                self.visit_expr(base);
                self.parent_needs_parens = false;
                match chain_kind {
                    radix_hir::HirOptionalChainKind::Member(_) => {}
                    radix_hir::HirOptionalChainKind::Index(idx) => self.visit_expr(idx),
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            self.visit_expr(&arg.expr);
                        }
                    }
                }
                self.parent_needs_parens = saved;
            }
            HirExpressionKind::NonNull(base, non_null_kind) => {
                self.parent_needs_parens = true;
                self.visit_expr(base);
                self.parent_needs_parens = false;
                match non_null_kind {
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                    radix_hir::HirNonNullKind::Index(idx) => self.visit_expr(idx),
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            self.visit_expr(&arg.expr);
                        }
                    }
                }
                self.parent_needs_parens = saved;
            }
            _ => {
                self.parent_needs_parens = false;
                walk_expr(self, expr);
                self.parent_needs_parens = saved;
            }
        }
    }
}

impl PreferMembershipVisitor<'_> {
    /// Analyze one maximal logical (`or` / `and`) expression subtree once.
    ///
    /// First checks whether the entire subtree (including parenthesized same-op
    /// subchains like `(x ≡ 1 or x ≡ 2) or x ≡ 3`) is one uniform eligible chain;
    /// if so, emits one warning at `root.span` and stops. Otherwise flattens only
    /// unparenthesized same-op links, diagnoses maximal contiguous eligible runs,
    /// and recurses into every remaining term so nested eligible chains (such as
    /// `enabled and (kind ≡ "review" or kind ≡ "audit")`) are found cleanly.
    fn check_logical_chain(&mut self, root: &HirExpression, kind: ChainKind) {
        let mut all_leaves = Vec::new();
        collect_all_same_op_leaves(root, kind.logical_op(), &mut all_leaves);
        if all_leaves.len() >= 2
            && let Some(terms) = self.match_uniform_chain(&all_leaves, kind)
        {
            self.emit_chain_warning(kind, root.span, &terms, self.parent_needs_parens);
            return;
        }

        let saved = self.parent_needs_parens;
        self.parent_needs_parens = false;
        let mut entries = Vec::new();
        flatten_unparenthesized_chain(root, kind.logical_op(), &mut entries);

        let mut index = 0;
        while index < entries.len() {
            let ChainEntry::Unwrapped(first_expr) = entries[index] else {
                if let ChainEntry::Boundary(inner) = entries[index] {
                    self.visit_expr(inner);
                }
                index += 1;
                continue;
            };

            let Some(first_term) = self.extract_comparison(first_expr, kind) else {
                self.visit_expr(first_expr);
                index += 1;
                continue;
            };

            let mut run = vec![first_term];
            let mut last_expr = first_expr;
            let mut next = index + 1;
            while next < entries.len() {
                let ChainEntry::Unwrapped(candidate_expr) = entries[next] else {
                    break;
                };
                let Some(next_term) = self.extract_comparison(candidate_expr, kind) else {
                    break;
                };
                if next_term.subject_def != first_term.subject_def
                    || !self
                        .types
                        .equals(next_term.resolved_ty, first_term.resolved_ty)
                {
                    break;
                }
                if last_expr.span.end > candidate_expr.span.start {
                    break;
                }
                run.push(next_term);
                last_expr = candidate_expr;
                next += 1;
            }

            if run.len() >= 2 && first_expr.span.start < last_expr.span.end {
                let span = Span::new(first_expr.span.start, last_expr.span.end);
                self.emit_chain_warning(kind, span, &run, false);
            } else {
                self.visit_expr(first_expr);
            }
            index = next;
        }
        self.parent_needs_parens = saved;
    }

    /// Match every leaf in `leaves` as an eligible comparison against the same
    /// stable subject binding and resolved type.
    fn match_uniform_chain<'e>(
        &self,
        leaves: &[&'e HirExpression],
        kind: ChainKind,
    ) -> Option<Vec<ComparisonTerm<'e>>> {
        let mut terms = Vec::with_capacity(leaves.len());
        let mut expected_subject: Option<(DefId, TypeId)> = None;
        for &leaf in leaves {
            let term = self.extract_comparison(leaf, kind)?;
            if let Some((subject_def, resolved_ty)) = expected_subject {
                if term.subject_def != subject_def
                    || !self.types.equals(term.resolved_ty, resolved_ty)
                {
                    return None;
                }
            } else {
                expected_subject = Some((term.subject_def, term.resolved_ty));
            }
            terms.push(term);
        }
        Some(terms)
    }

    /// Extract `(subject, candidate)` from a single `≡` or `≢` comparison if
    /// one side is a stable local/parameter, the other side is a safe
    /// side-effect-free candidate, and both share an exact, membership-supported
    /// resolved type.
    fn extract_comparison<'e>(
        &self,
        expr: &'e HirExpression,
        kind: ChainKind,
    ) -> Option<ComparisonTerm<'e>> {
        let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
            return None;
        };
        if *op != kind.compare_op() {
            return None;
        }
        if expr.span.start >= expr.span.end {
            return None;
        }

        let left_match = self.match_oriented_pair(lhs, rhs);
        let right_match = self.match_oriented_pair(rhs, lhs);
        match (left_match, right_match) {
            (Some(term), None) | (None, Some(term)) => Some(term),
            // Ambiguous orientation (both sides could be subject and candidate):
            // prefer the authored left-hand side only when both are valid, though
            // subjects exclude `const_defs` while candidates require literals/consts/variants,
            // so the two roles are disjoint.
            (Some(term), Some(_)) => Some(term),
            (None, None) => None,
        }
    }

    fn match_oriented_pair<'e>(
        &self,
        subject: &'e HirExpression,
        candidate: &'e HirExpression,
    ) -> Option<ComparisonTerm<'e>> {
        let subject_def = self.stable_subject_def(subject)?;
        let subject_ty = self.resolved_concrete_type(subject.ty?)?;
        let candidate_ty = self.resolved_concrete_type(candidate.ty?)?;
        if !self.types.equals(subject_ty, candidate_ty) {
            return None;
        }
        if !self.is_supported_membership_type(subject_ty) {
            return None;
        }
        if !self.is_safe_candidate(candidate, subject_ty) {
            return None;
        }
        Some(ComparisonTerm {
            subject_def,
            subject_expr: subject,
            candidate_expr: candidate,
            resolved_ty: subject_ty,
        })
    }

    /// Return the resolved `DefId` when `expr` is a stable local or parameter
    /// binding (never a call, field projection, index, or compile-time constant).
    fn stable_subject_def(&self, expr: &HirExpression) -> Option<DefId> {
        let HirExpressionKind::Path(def_id) = expr.kind else {
            return None;
        };
        if self.bindings.subject_bindings.contains_key(&def_id) {
            return Some(def_id);
        }
        if self.bindings.const_defs.contains_key(&def_id) {
            return None;
        }
        let symbol = self.resolver.get_symbol(def_id)?;
        match symbol.kind {
            SymbolKind::Local | SymbolKind::Param => Some(def_id),
            _ => None,
        }
    }

    /// Resolve aliases and value-side `copy`/`own` markers, rejecting any
    /// unresolved, error, generic, or non-concrete type.
    fn resolved_concrete_type(&self, mut ty: TypeId) -> Option<TypeId> {
        for _ in 0..MAX_ALIAS_DEPTH {
            let (marker, inner) = self.types.peel_access_marker(ty);
            match marker {
                None | Some(AccessMarker::Copy | AccessMarker::Own) => ty = inner,
                // Keep direct `ref`/`mut` views out of conservative membership advice.
                Some(AccessMarker::Ref | AccessMarker::Mut) => return None,
            }
            match self.types.get(ty) {
                Type::Alias(_, target) => ty = *target,
                Type::Error
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Param(_) => return None,
                _ => return Some(ty),
            }
        }
        None
    }

    /// Return whether `ty` has unambiguous, cross-target `≡` collection
    /// membership semantics when placed in a list literal `[…]`.
    fn is_supported_membership_type(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::Primitive(
                Primitive::String
                | Primitive::Ascii
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Float
                | Primitive::Bool,
            )
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::Enum(_) => true,
            _ => false,
        }
    }

    /// Return whether `expr` is a side-effect-free, non-throwing candidate
    /// whose standalone type inside an unannotated list literal `[…]` matches
    /// `subject_ty` without contextual widening or narrowing.
    fn is_safe_candidate(&self, expr: &HirExpression, subject_ty: TypeId) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(lit) => self.is_safe_literal(lit, subject_ty, false),
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(lit) => self.is_safe_literal(lit, subject_ty, true),
                _ => false,
            },
            HirExpressionKind::Path(def_id) => {
                if self.bindings.const_defs.contains_key(def_id)
                    || self.bindings.variant_defs.contains(def_id)
                {
                    return true;
                }
                self.resolver
                    .get_symbol(*def_id)
                    .is_some_and(|symbol| symbol.kind == SymbolKind::Variant)
            }
            _ => false,
        }
    }

    /// Check that a bare literal is pure, non-NaN, and keeps the exact same
    /// type as `subject_ty` when written inside an unannotated list literal.
    fn is_safe_literal(&self, lit: &HirLiteral, subject_ty: TypeId, negated: bool) -> bool {
        let target = self.types.get(subject_ty);
        match lit {
            HirLiteral::Int(magnitude)
            | HirLiteral::IntText {
                value: magnitude, ..
            } => {
                if !matches!(target, Type::Primitive(Primitive::Int | Primitive::Signed)) {
                    return false;
                }
                if negated {
                    *magnitude <= (1u64 << 63)
                } else {
                    i64::try_from(*magnitude).is_ok()
                }
            }
            HirLiteral::Float(_) | HirLiteral::FloatText { .. } | HirLiteral::Infinity => {
                matches!(target, Type::Primitive(Primitive::Float))
            }
            HirLiteral::String(_) if !negated => {
                matches!(target, Type::Primitive(Primitive::String))
            }
            HirLiteral::Ascii(_) if !negated => {
                matches!(target, Type::Primitive(Primitive::Ascii))
            }
            HirLiteral::Bool(_) if !negated => matches!(target, Type::Primitive(Primitive::Bool)),
            _ => false,
        }
    }

    /// Return whether every candidate is a one-scalar `string` literal (or
    /// one-byte `ascii` literal) against an unbounded `string`/`ascii`
    /// subject. Such literals type as `string[1]`/`ascii[1]` inside an
    /// unannotated list literal, so the joined list element type would
    /// mismatch the subject (`E0962`) and the suggestion must stay silent.
    /// Any widening candidate — a multi-scalar (or empty) literal, a
    /// constant, or a variant — makes this return `false` because the list
    /// element then joins to the unbounded subject type.
    fn chain_would_narrow_list_element(&self, terms: &[ComparisonTerm<'_>]) -> bool {
        let Some(first) = terms.first() else {
            return false;
        };
        match self.types.get(first.resolved_ty) {
            Type::Primitive(Primitive::String) => terms.iter().all(|term| {
                matches!(
                    &term.candidate_expr.kind,
                    HirExpressionKind::Literal(HirLiteral::String(sym))
                        if radix_lexer::string_literal::decode_textus_literal(
                            self.interner.resolve(*sym),
                        )
                        .chars()
                        .count()
                        == 1
                )
            }),
            Type::Primitive(Primitive::Ascii) => terms.iter().all(|term| {
                matches!(
                    &term.candidate_expr.kind,
                    HirExpressionKind::Literal(HirLiteral::Ascii(sym))
                        if radix_lexer::ascii_literal::decode_ascii_literal(
                            self.interner.resolve(*sym),
                        )
                        .is_ok_and(|decoded| decoded.len() == 1)
                )
            }),
            _ => false,
        }
    }

    fn emit_chain_warning(
        &mut self,
        kind: ChainKind,
        span: Span,
        terms: &[ComparisonTerm<'_>],
        wrap_fix_in_parens: bool,
    ) {
        if span.start >= span.end || self.chain_would_narrow_list_element(terms) {
            return;
        }
        let Some(first) = terms.first() else {
            return;
        };
        let (subject_text, subject_from_source) = match self.render_expr(first.subject_expr) {
            Some(pair) => pair,
            None => return,
        };

        let mut candidates = Vec::with_capacity(terms.len());
        let mut all_from_source = subject_from_source;
        for term in terms {
            let Some((rendered, from_source)) = self.render_expr(term.candidate_expr) else {
                return;
            };
            all_from_source &= from_source;
            candidates.push(rendered);
        }

        let operator = kind.membership_glyph();
        let suggestion = format!("{subject_text} {operator} [{}]", candidates.join(", "));
        let replacement = if wrap_fix_in_parens {
            format!("({suggestion})")
        } else {
            suggestion.clone()
        };

        let mut warning = SemanticError::from_id(
            DiagnosticId::PreferMembership,
            SemanticErrorKind::Warning(WarningKind::PreferMembership),
            span,
        )
        .with_arg("operator", operator)
        .with_arg("suggestion", suggestion);

        if all_from_source
            && let Some(source) = self.source_text
            && is_safe_machine_applicable_span(source, span)
        {
            warning = warning.with_fix(DiagnosticFix::single(
                FixApplicability::MachineApplicable,
                span,
                replacement,
            ));
        }

        self.warnings.push(warning);
    }

    /// Render an operand expression, preferring the exact authored source slice
    /// and falling back to HIR rendering when `source_text` is unavailable.
    fn render_expr(&self, expr: &HirExpression) -> Option<(String, bool)> {
        if let Some(source) = self.source_text
            && let Some(slice) = slice_span(source, expr.span)
        {
            let trimmed = slice.trim();
            if !trimmed.is_empty() {
                return Some((trimmed.to_owned(), true));
            }
        }
        self.render_hir_fallback(expr).map(|text| (text, false))
    }

    fn render_hir_fallback(&self, expr: &HirExpression) -> Option<String> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(&sym) = self
                    .bindings
                    .subject_bindings
                    .get(def_id)
                    .or_else(|| self.bindings.const_defs.get(def_id))
                {
                    return Some(self.interner.resolve(sym).to_owned());
                }
                let symbol = self.resolver.get_symbol(*def_id)?;
                // Enum variants need their type qualifier (`Color.Red`), which
                // bare `Symbol::name` does not carry without `source_text`.
                if symbol.kind == SymbolKind::Variant {
                    return None;
                }
                Some(self.interner.resolve(symbol.name).to_owned())
            }
            HirExpressionKind::Literal(lit) => self.render_literal_fallback(lit),
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                let inner_text = self.render_hir_fallback(inner)?;
                Some(format!("-{inner_text}"))
            }
            _ => None,
        }
    }

    fn render_literal_fallback(&self, lit: &HirLiteral) -> Option<String> {
        match lit {
            HirLiteral::Int(value) => Some(value.to_string()),
            HirLiteral::IntText { text, .. } | HirLiteral::FloatText { text, .. } => {
                Some(self.interner.resolve(*text).to_owned())
            }
            HirLiteral::Float(value) => {
                let rendered = value.to_string();
                if rendered.contains('.') || rendered.contains('e') || rendered.contains('E') {
                    Some(rendered)
                } else {
                    Some(format!("{rendered}.0"))
                }
            }
            HirLiteral::Infinity => Some("∞".to_owned()),
            HirLiteral::String(sym) => Some(format!("\"{}\"", self.interner.resolve(*sym))),
            HirLiteral::Ascii(sym) => Some(format!("'{}'", self.interner.resolve(*sym))),
            HirLiteral::Bool(value) => {
                let latin_key = if *value { "verum" } else { "falsum" };
                let surface = self
                    .locale_pack
                    .map_or(latin_key, |pack| pack.contextual_keyword_surface(latin_key));
                Some(surface.to_owned())
            }
            _ => None,
        }
    }
}

/// Collect all leaf operands of a same-operator logical subtree in source order,
/// descending across parenthesized same-op children.
fn collect_all_same_op_leaves<'a>(
    expr: &'a HirExpression,
    logical_op: HirBinOp,
    out: &mut Vec<&'a HirExpression>,
) {
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
        && *op == logical_op
    {
        collect_all_same_op_leaves(lhs, logical_op, out);
        collect_all_same_op_leaves(rhs, logical_op, out);
    } else {
        out.push(expr);
    }
}

/// Return true when a binary node's own span wraps parentheses around its
/// operands (`lower_expr` keeps the outer paren extent on the lowered child).
fn is_parenthesized_binary(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Binary(_, lhs, rhs)
            if expr.span.start < lhs.span.start && rhs.span.end < expr.span.end
    )
}

/// Flatten only unparenthesized same-operator links in source order.
///
/// EDGE: HIR lowering strips `ExprKind::Paren` while keeping the outer paren
/// span on the inner node. Checking `is_parenthesized_binary` on each child
/// prevents a partial chain edit from merging across `(` or `)`.
fn flatten_unparenthesized_chain<'a>(
    expr: &'a HirExpression,
    logical_op: HirBinOp,
    out: &mut Vec<ChainEntry<'a>>,
) {
    let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
        out.push(ChainEntry::Unwrapped(expr));
        return;
    };
    if *op != logical_op {
        out.push(ChainEntry::Unwrapped(expr));
        return;
    }

    if matches!(lhs.kind, HirExpressionKind::Binary(child_op, _, _) if child_op == logical_op) {
        if is_parenthesized_binary(lhs) {
            out.push(ChainEntry::Boundary(lhs));
        } else {
            flatten_unparenthesized_chain(lhs, logical_op, out);
        }
    } else {
        out.push(ChainEntry::Unwrapped(lhs));
    }

    if matches!(rhs.kind, HirExpressionKind::Binary(child_op, _, _) if child_op == logical_op) {
        if is_parenthesized_binary(rhs) {
            out.push(ChainEntry::Boundary(rhs));
        } else {
            flatten_unparenthesized_chain(rhs, logical_op, out);
        }
    } else {
        out.push(ChainEntry::Unwrapped(rhs));
    }
}

/// Safely slice `span` from `source`, checking bounds and UTF-8 boundaries.
fn slice_span(source: &str, span: Span) -> Option<&str> {
    if span.start >= span.end {
        return None;
    }
    let start = usize::try_from(span.start).ok()?;
    let end = usize::try_from(span.end).ok()?;
    if end > source.len() || !source.is_char_boundary(start) || !source.is_char_boundary(end) {
        return None;
    }
    Some(&source[start..end])
}

/// Verify that replacing `span` in `source` preserves surrounding delimiters
/// and will not discard inline comments.
fn is_safe_machine_applicable_span(source: &str, span: Span) -> bool {
    let Some(slice) = slice_span(source, span) else {
        return false;
    };
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut brace_depth: usize = 0;
    let mut guillemet_depth: usize = 0;
    let mut in_string = false;
    let mut in_ascii = false;
    let mut escaped = false;

    for ch in slice.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if in_ascii {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '\'' {
                in_ascii = false;
            }
            continue;
        }
        if guillemet_depth > 0 {
            if ch == '«' {
                guillemet_depth += 1;
            } else if ch == '»' {
                guillemet_depth -= 1;
            }
            continue;
        }

        match ch {
            '"' => in_string = true,
            '\'' => in_ascii = true,
            '«' => guillemet_depth = 1,
            '»' | '#' => return false,
            '(' => paren_depth += 1,
            ')' => {
                let Some(next) = paren_depth.checked_sub(1) else {
                    return false;
                };
                paren_depth = next;
            }
            '[' => bracket_depth += 1,
            ']' => {
                let Some(next) = bracket_depth.checked_sub(1) else {
                    return false;
                };
                bracket_depth = next;
            }
            '{' => brace_depth += 1,
            '}' => {
                let Some(next) = brace_depth.checked_sub(1) else {
                    return false;
                };
                brace_depth = next;
            }
            _ => {}
        }
    }

    !in_string
        && !in_ascii
        && guillemet_depth == 0
        && paren_depth == 0
        && bracket_depth == 0
        && brace_depth == 0
}

#[cfg(test)]
#[path = "prefer_membership_test.rs"]
mod tests;
