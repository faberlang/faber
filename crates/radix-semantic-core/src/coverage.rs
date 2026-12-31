//! Lightweight target-policy classification over analyzed HIR and its semantic type arena.
//!
//! Coverage consumers select a `HirCoverageTarget` and supply HIR and types from the same analysis.
//! This module returns `Lowerability` with named `CapabilityGap`s for its implemented checks; it
//! does not lower HIR, test backend availability, emit source, or invoke external toolchains.
//! Target identity belongs to `radix-target`; actual admission and emission belong to codegen.
//!
//! `Capable` means no implemented check found a gap, not that a backend can compile or execute the
//! program. TypeScript and Faber currently return it unconditionally. Rust scans the entire type
//! arena; Go combines an arena-wide modular-word check with selected expression and referenced
//! type scans.
//!
//! Missing expression types are skipped, not diagnosed here, so callers must establish semantic
//! success before interpreting a verdict. `analyzed_application::qualify_for_target` combines
//! these policy gaps with other qualification facts; the gaps alone carry neither source spans
//! nor proof of emitter availability. No resolver, interner, or presentation side table is read.
//! Inputs are not mutated, no diagnostics are printed, and no files or processes are used. MIR
//! consumers use a separate classification boundary after lowering.

use std::collections::VecDeque;

use crate::{NumericWidth, Type, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local};
use radix_hir::{HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal, HirModule};
use radix_target::Target;
use radix_types::{CapabilityGap, Lowerability};

/// The four target identities with policies in this HIR coverage classifier.
///
/// This is a coverage domain, not an inventory of built or usable backends. Other HIR targets and
/// all MIR targets are outside it. Variants may be classified without their emitter compiled in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HirCoverageTarget {
    /// Rust policy: arena-wide rejection of half-width policy-float cells; bare
    /// f16/bf16 use f32 carriers.
    Rust,
    /// TypeScript policy: currently no checks, so always classified as capable.
    TypeScript,
    /// Go policy: modular words of any width, selected `ad` expressions, and referenced
    /// matrix/vector types. The modular-word gap's display shape names `u32` for every width.
    Go,
    /// Faber re-emission policy: currently no checks; this does not prove round-trip fidelity.
    Faber,
}

impl HirCoverageTarget {
    /// Return the stable coverage-row label: `rust`, `ts`, `go`, or `faber`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "ts",
            Self::Go => "go",
            Self::Faber => "faber",
        }
    }

    /// Coverage iteration order: Rust, Go, TypeScript, then Faber.
    ///
    /// The order is explicit rather than derived from enum declaration order.
    pub const ALL: &[Self] = &[Self::Rust, Self::Go, Self::TypeScript, Self::Faber];

    /// Return a spelling through an exhaustive match independent of [`Self::ALL`].
    ///
    /// This gives coverage-domain tests a second anchor: adding a variant requires reviewing this
    /// match as well as the iteration list. A length assertion alone cannot detect a new variant
    /// omitted from the list. Spellings are intended to agree with [`Self::name`].
    #[must_use]
    pub fn universe_spelling(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "ts",
            Self::Go => "go",
            Self::Faber => "faber",
        }
    }
}

/// Map target identity into this classifier's four-target coverage domain.
///
/// Returns `Some` only for Rust, TypeScript, Go, and Faber HIR targets. `None` includes all MIR
/// targets, artifact targets, and unlisted HIR targets such as C; it does not mean unsupported or
/// unavailable. No Cargo feature or product capability check is performed.
#[must_use]
pub fn from_target(target: Target) -> Option<HirCoverageTarget> {
    match target {
        Target::MirStepper
        | Target::HirSwift
        | Target::HirPython
        | Target::HirC
        | Target::MirWasm
        | Target::MirClif
        | Target::MirAmd
        | Target::MirMetal
        | Target::MirScena
        | Target::HirFhir => None,
        Target::HirRust => Some(HirCoverageTarget::Rust),
        Target::HirTypeScript => Some(HirCoverageTarget::TypeScript),
        Target::HirGo => Some(HirCoverageTarget::Go),
        Target::HirFaber => Some(HirCoverageTarget::Faber),
    }
}

/// Classify a successfully analyzed module against the implemented checks for one target.
///
/// `hir` and `types` must be from the same analysis. Returns [`Lowerability::Rejected`] with
/// named gaps when a check matches; [`Lowerability::Capable`] means only that these checks found
/// none. This is not a semantic validator or an exhaustive model of emission preconditions.
/// TypeScript and Faber do not inspect either input at present. A rejection contains only
/// `TargetPolicyRejection` gaps: `slug` identifies the policy and `shape` describes its subject,
/// not necessarily a distinct source occurrence. A rejected verdict always has at least one gap.
///
/// The function performs no I/O and mutates neither input. Gaps are not deduplicated: Rust can
/// report multiple offending arena entries. Go's referenced-type set has no promised iteration
/// order, so callers should not rely on gap ordering as a stable presentation contract.
///
/// # Panics
/// Panics if a type ID visited by the selected policy is out of bounds in `types`.
#[must_use]
pub fn classify_hir_coverage(
    target: HirCoverageTarget,
    hir: &HirModule,
    types: &TypeTable,
) -> Lowerability {
    match target {
        HirCoverageTarget::Rust => classify_rust(hir, types),
        HirCoverageTarget::Go => classify_go(hir, types),
        HirCoverageTarget::TypeScript => classify_typescript(hir, types),
        HirCoverageTarget::Faber => classify_faber(hir, types),
    }
}

// ---------------------------------------------------------------------------
// Rust classifier
// ---------------------------------------------------------------------------

/// Report every half-width policy-float entry in the supplied type arena.
///
/// Bare f16/bf16 values use exact f32 carriers. Policy cells retain a narrower
/// store boundary that the Rust target cannot represent. This policy
/// intentionally ignores HIR reachability: even unused interned entries
/// contribute gaps. It is a local coverage rule, not a proof that all other
/// Rust emission checks will pass.
fn classify_rust(_hir: &HirModule, types: &TypeTable) -> Lowerability {
    let mut gaps = Vec::new();
    // Arena entries have no source-use span here. Keep one gap per matching entry instead of
    // implying that the classifier has identified every source occurrence of that type.
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        match types.get(ty) {
            Type::PolicyFloat(_, NumericWidth::F16) => {
                gaps.push(CapabilityGap::TargetPolicyRejection {
                    shape: "trapping<f16> / saturating<f16>".to_owned(),
                    slug: "rust_target_fractus_f16_unsupported",
                });
            }
            Type::PolicyFloat(_, NumericWidth::BF16) => {
                gaps.push(CapabilityGap::TargetPolicyRejection {
                    shape: "trapping<bf16> / saturating<bf16>".to_owned(),
                    slug: "rust_target_fractus_bf16_unsupported",
                });
            }
            _ => {}
        }
    }
    if gaps.is_empty() {
        Lowerability::Capable
    } else {
        Lowerability::Rejected(gaps)
    }
}

// ---------------------------------------------------------------------------
// Go classifier
// ---------------------------------------------------------------------------

/// Combine Go's arena-wide modular-word rule with expression and referenced-type rules.
///
/// Emits at most one modular-word gap and one aggregate `ad` gap, followed by one gap per
/// referenced matrix/vector type ID. Tensor and sparse types have no direct rejection here;
/// their element types are still followed by the referenced-type closure.
fn classify_go(hir: &HirModule, types: &TypeTable) -> Lowerability {
    let mut gaps = Vec::new();

    // Unlike matrix/vector checks below, this rule examines the whole arena. Its fixed display
    // shape names u32, but the predicate matches every modular-word width.
    if has_modular_word(types) {
        gaps.push(CapabilityGap::TargetPolicyRejection {
            shape: "modulus<u32> type".to_owned(),
            slug: "go_target_modular_word_unsupported",
        });
    }

    // Aggregate expression occurrences into a single named gap so a coverage row can distinguish
    // this structural policy from a type-family refusal without invoking the emitter.
    let ad_count = count_ad_expressions(hir);
    if ad_count > 0 {
        gaps.push(CapabilityGap::TargetPolicyRejection {
            shape: format!("{ad_count} ad expression(s)"),
            slug: "go_target_ad_unsupported",
        });
    }

    // Only referenced matrix/vector families count: the arena can also contain compiler-owned
    // builtin types that no declaration or expression uses. An arena-wide check here would turn
    // those registrations into false source-program refusals.
    for ty in collect_referenced_types(hir, types) {
        match types.get(ty) {
            Type::Matrix(_, _) => {
                gaps.push(CapabilityGap::TargetPolicyRejection {
                    shape: "matrix type".to_owned(),
                    slug: "go_target_matrix_unsupported",
                });
            }
            Type::Vector(_, _) => {
                gaps.push(CapabilityGap::TargetPolicyRejection {
                    shape: "vector type".to_owned(),
                    slug: "go_target_vector_unsupported",
                });
            }
            _ => {}
        }
    }

    if gaps.is_empty() {
        Lowerability::Capable
    } else {
        Lowerability::Rejected(gaps)
    }
}

/// Close the explicitly collected HIR type roots over child IDs in the interned type graph.
///
/// Roots include function/method signatures and bodies, declaration field and column types,
/// aliases, constants, and the entry block. Body walks collect expression and local types when
/// present. This is not a whole-module visitor: field initializers and parameter defaults are
/// not independently walked. Explicit type operands such as a `TypeCheck` target are not roots
/// unless also present in a collected type field. Nominal members enter as declaration roots,
/// not type-graph edges. Even unused top-level declarations contribute their signature roots.
///
/// The queue's visited set both deduplicates roots and terminates on repeated type edges. Following
/// children catches a vector nested inside a collection without rejecting unused builtin vector
/// entries that merely happen to be interned in the same arena.
fn collect_referenced_types(hir: &HirModule, types: &TypeTable) -> FxHashSet<TypeId> {
    let mut roots = FxHashSet::default();

    if let Some(entry) = &hir.entry {
        walk_block(&mut TypeRefCollector { roots: &mut roots }, entry);
    }
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => collect_function_types(func, &mut roots),
            HirItemKind::Struct(strukt) => {
                for field in &strukt.fields {
                    roots.insert(field.ty);
                }
                for method in &strukt.methods {
                    collect_function_types(&method.func, &mut roots);
                }
            }
            HirItemKind::Enum(enumeratio) => {
                for variant in &enumeratio.variants {
                    for field in &variant.fields {
                        roots.insert(field.ty);
                    }
                }
            }
            HirItemKind::Interface(interfacium) => {
                for method in &interfacium.methods {
                    for param in &method.params {
                        roots.insert(param.ty);
                    }
                    if let Some(ret) = method.ret_ty {
                        roots.insert(ret);
                    }
                    if let Some(err) = method.err_ty {
                        roots.insert(err);
                    }
                }
            }
            HirItemKind::TypeAlias(alias) => {
                roots.insert(alias.ty);
            }
            HirItemKind::Schema(schema) => {
                for column in &schema.columns {
                    roots.insert(column.ty);
                }
            }
            HirItemKind::Constant(constant) => {
                if let Some(ty) = constant.ty {
                    roots.insert(ty);
                }
                walk_expr(&mut TypeRefCollector { roots: &mut roots }, &constant.value);
            }
            HirItemKind::Space(space) => {
                for axis in &space.axes {
                    roots.insert(axis.ty);
                    walk_expr(&mut TypeRefCollector { roots: &mut roots }, &axis.domain);
                }
                for constraint in &space.constraints {
                    walk_expr(
                        &mut TypeRefCollector { roots: &mut roots },
                        &constraint.predicate,
                    );
                }
                for method in &space.methods {
                    roots.insert(method.ret_ty);
                    walk_expr(&mut TypeRefCollector { roots: &mut roots }, &method.body);
                }
            }
            HirItemKind::Import(_) => {}
        }
    }

    // Mark roots before expanding edges: aliases and shared children must terminate even if an
    // arena graph revisits an earlier ID. The set records type reachability, not source liveness.
    let mut seen = roots.clone();
    let mut queue: VecDeque<TypeId> = roots.into_iter().collect();
    while let Some(id) = queue.pop_front() {
        for child in type_children(types.get(id)) {
            if seen.insert(child) {
                queue.push_back(child);
            }
        }
    }
    seen
}

/// Add explicit parameter/CLI argument/return/error types and walk a function's body if present.
///
/// Missing optional types add no roots. Parameter default expressions are not walked here.
fn collect_function_types(func: &HirFunction, roots: &mut FxHashSet<TypeId>) {
    for param in &func.params {
        roots.insert(param.ty);
    }
    if let Some(cli) = &func.cli_args {
        roots.insert(cli.ty);
    }
    if let Some(ret) = func.ret_ty {
        roots.insert(ret);
    }
    if let Some(err) = func.err_ty {
        roots.insert(err);
    }
    if let Some(ref body) = func.body {
        walk_block(&mut TypeRefCollector { roots }, body);
    }
}

/// Visitor collecting expression and local binding types into the root set.
///
/// The generic walkers recurse through HIR children, not type operands or type-arena edges;
/// `collect_referenced_types` performs the separate graph closure after all roots are gathered.
struct TypeRefCollector<'a> {
    /// Shared root accumulator; absent expression/local types add no entry.
    roots: &'a mut FxHashSet<TypeId>,
}

impl HirVisitor for TypeRefCollector<'_> {
    /// Record the attached result type, then keep scanning child expressions for other types.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.roots.insert(ty);
        }
        walk_expr(self, expr);
    }

    /// Include the local's type because a binding annotation need not match an initializer type.
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.roots.insert(ty);
        }
        // `walk_local` descends into the initializer, so types referenced by
        // initializer expressions are collected through `visit_expr`.
        walk_local(self, local);
    }
}

/// Enumerate immediate semantic type edges, excluding size/index arguments and nominal members.
///
/// Aliases retain their inner type, applied types retain base and type arguments, and functions
/// retain parameter, return, and error types. Struct/enum/interface fields come from HIR roots
/// instead. New type forms must be reviewed here to keep nested unsupported families visible.
fn type_children(ty: &Type) -> Vec<TypeId> {
    match ty {
        Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::TensorEdgePolicy(_)
        | Type::SizedInstant(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Rational
        | Type::Error
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_) => Vec::new(),
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn collect_space_children(space: &radix_types::SpaceRef, out: &mut Vec<TypeId>) {
                match space {
                    radix_types::SpaceRef::Named(_) => {}
                    radix_types::SpaceRef::Specialize { base, args } => {
                        collect_space_children(base, out);
                        for arg in args {
                            if let radix_types::AppliedArg::Type(id) = arg {
                                out.push(*id);
                            }
                        }
                    }
                    radix_types::SpaceRef::Refine { base, .. }
                    | radix_types::SpaceRef::Apply { base, .. } => {
                        collect_space_children(base, out);
                    }
                    radix_types::SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | radix_types::SpaceRef::Binder {
                        domain: left,
                        body: right,
                        ..
                    }
                    | radix_types::SpaceRef::Binary { left, right, .. }
                    | radix_types::SpaceRef::Relation { left, right } => {
                        collect_space_children(left, out);
                        collect_space_children(right, out);
                    }
                }
            }
            let mut out = Vec::new();
            collect_space_children(space, &mut out);
            if let Type::Field { element, .. } = ty {
                out.push(*element);
            }
            out
        }
        Type::Array(element)
        | Type::Set(element)
        | Type::Promise(element)
        | Type::Cursor(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::Atomic(element)
        | Type::Complex(element)
        | Type::Range(element, _)
        | Type::Option(element)
        | Type::Ref(_, element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. }
        | Type::Heap { element, .. } => vec![*element],
        Type::PromiseFailable(first, alternate) | Type::AsyncCursor(first, alternate) => {
            vec![*first, *alternate]
        }
        Type::Map(key, value) | Type::Ledger(key, value) => vec![*key, *value],
        Type::Record(fields) => fields.values().copied().collect(),
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparse(element, _) => {
            vec![*element]
        }
        Type::Alias(_, inner) => vec![*inner],
        Type::Func(signature) => {
            let mut children = signature
                .params
                .iter()
                .map(|param| param.ty)
                .collect::<Vec<_>>();
            children.push(signature.ret);
            if let Some(err) = signature.err {
                children.push(err);
            }
            children
        }
        Type::Applied(base, args) => {
            let mut children = vec![*base];
            children.extend(args.iter().filter_map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            }));
            children
        }
        Type::Union(members) | Type::Intersection(members) => members.clone(),
        Type::Tuple(elements) => elements.clone(),
        Type::BoundedString { .. } | Type::BoundedAscii { .. } | Type::BoundedBytes { .. } => {
            Vec::new()
        }
    }
}

// ---------------------------------------------------------------------------
// TypeScript classifier
// ---------------------------------------------------------------------------

/// Leave TypeScript rows capable without inspecting HIR or types.
///
/// No TypeScript rejection policy is implemented here; actual emitter acceptance is separate.
fn classify_typescript(_hir: &HirModule, _types: &TypeTable) -> Lowerability {
    Lowerability::Capable
}

/// Check all interned entries, including unused ones, for any modular-word type.
fn has_modular_word(types: &TypeTable) -> bool {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
    )]
    (0..types.type_count())
        .any(|index| matches!(types.get(TypeId(index as u32)), Type::ModularWord(_)))
}

// ---------------------------------------------------------------------------
// Faber classifier
// ---------------------------------------------------------------------------

/// Leave Faber rows capable without checking recovery nodes or presentation facts.
///
/// Callers must establish semantic success; round-trip fidelity requires a separate emission proof.
fn classify_faber(_hir: &HirModule, _types: &TypeTable) -> Lowerability {
    Lowerability::Capable
}

// ---------------------------------------------------------------------------
// Expression counting helpers
// ---------------------------------------------------------------------------

/// Count `Ad` nodes reachable through top-level function bodies, constants, and the entry block.
///
/// Standard expression/block walkers include nested expressions in those roots, including local
/// initializers and block tails. Struct methods, field initializers, and signature defaults are
/// not roots of this scan, so zero is not proof that the whole module contains no `Ad` node.
fn count_ad_expressions(hir: &HirModule) -> usize {
    let mut counter = AdCounter { count: 0 };
    if let Some(entry) = &hir.entry {
        walk_block(&mut counter, entry);
    }
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if let Some(ref body) = func.body {
                    walk_block(&mut counter, body);
                }
            }
            HirItemKind::Constant(c) => {
                walk_expr(&mut counter, &c.value);
            }
            _ => {}
        }
    }
    counter.count
}

/// Occurrence counter that keeps descending through an `Ad` node's children.
struct AdCounter {
    /// Number of visited occurrences, without deduplication by HIR identity or route.
    count: usize,
}

impl HirVisitor for AdCounter {
    /// Count an outer `Ad` and its opener independently; one may contain another.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(&expr.kind, HirExpressionKind::Route { .. }) {
            self.count += 1;
        }
        walk_expr(self, expr);
    }
}
