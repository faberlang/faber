//! Infer portable-device numeric requirements beside one module's typed HIR.
//!
//! This pass owns width and store-policy rows, integer interval propagation,
//! launch-time range conditions, and per-target refusals for kernel functions,
//! kernel methods, and outermost `fac machina` (`do device`) regions. It does
//! not rewrite HIR, implement arithmetic, lower guards, or establish host-free
//! legality. `kernel_legality` supplies the local kernel call graph and cycle
//! set; `device_region` owns region discovery and capture classification.
//!
//! `check` expects typechecked HIR with folded module constants, its matching
//! resolver, type/index arenas and interner, and the tensor edge-policy table
//! from that analysis. All `DefId`, `TypeId`, `IndexId`, `HirId`, and `Symbol`
//! values remain local to those inputs. Custom `limes` callbacks are analyzed
//! with call-site coordinate ranges; private helpers may be reanalyzed with
//! constant arguments before call-graph requirements are propagated.
//!
//! The output is a side table, including rows for refused bodies. Each body
//! gets one row per `DEVICE_TARGETS` entry in that order, with `admitted` equal
//! to `failures.is_empty()`. Admission is only this pass's numeric/call-graph
//! verdict, conditional on recorded extent obligations: it proves neither
//! backend availability, complete device lowerability, nor a successful launch.
//! Unknown ranges are not guessed. Checks record a launch condition or refusal
//! where a bound is required; `language_errors` separately projects selected
//! failures into structured semantic errors, including unproven exact stores.
//!
//! The semantic coordinator in `crate::analyze_with_cli` runs this after
//! typechecking, constant folding, and the legality walk, before execution-
//! oriented HIR transforms. Analyzed-HIR artifact assembly in `radix-module`
//! carries kernel rows but not region rows. `radix-mir-lower` copies denied
//! backend verdicts into MIR device metadata; later consumers still own their
//! own validation and capability checks. This pass borrows inputs read-only,
//! constructs local data, and performs no file I/O, process launch, or device
//! execution. Invalid arena handles are compiler contract violations, not
//! recoverable source diagnostics.

mod body;
mod body_checks;
mod body_eval;
mod call_graph;
mod diagnostics;
#[doc(hidden)]
pub mod range;
pub use radix_semantic_core::passes::kernel_requirements_report as report;
mod types;

pub use diagnostics::{
    ISSUE_EXTENT_UNPROVEN, ISSUE_TRAPPING_STORE, ISSUE_WIDE_INTERMEDIATE, declared_kernel_tiers,
    language_errors, performance_warnings,
};
pub use report::{
    DEVICE_TARGETS, DeviceRegionRequirement, KernelExtentCondition, KernelNarrowingGuard,
    KernelNeutralFacts, KernelNumericPolicy, KernelRangeExpr, KernelRequirement,
    KernelRequirementFailure, KernelRequirementsReport, KernelTargetRequirement,
    KernelTrappingStore, KernelValueRange, KernelWideIntermediate, KernelWidthRequirement,
    derive_device_target_reports, derive_kernel_target_report, derive_module_device_target_reports,
    extract_kernel_neutral_facts, is_target_independent_failure,
};

#[doc(hidden)]
pub use call_graph::merge_seeded_target_report;

use crate::{ResolvedTensorEdgePolicy, Resolver, TensorEdgePolicyTable, TypeTable};
use body::{KernelSeed, analyze_kernel, analyze_region};
use call_graph::{
    AnalysisContext, analyze_limes_callbacks, is_public_kernel, propagate_callee_requirements,
    seed_constant_kernel_arguments,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirFunction, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use types::TypeFacts;

/// Infer the requirement report for one typechecked module without rewriting it.
///
/// Supply coherent HIR, resolver, type/index arenas, interner, and tensor
/// edge-policy facts from the same analysis. Module constants should already
/// be folded. `recursive_kernels` and `kernel_calls` are the legality pass's
/// cycle set and complete local kernel call graph. Type and alias projections
/// followed here must terminate. Missing expression types are tolerated but
/// may lose a range proof; they are not permission to bypass typechecking.
///
/// Every top-level kernel function, struct kernel method, and outermost
/// device region gets a row for every [`DEVICE_TARGETS`] entry, including
/// refusals. Nested regions receive no separate row. With neither kernels
/// nor regions the result is empty. Kernel rows retain module item/method
/// order, and regions retain discovery order. Tiers are read from the HIR
/// annotations after numeric analysis; this function does not apply safe-mode
/// tier policy itself.
///
/// Refusals are returned as data, not a `Result` or emitted diagnostics;
/// call `language_errors` to obtain the semantic-error subset. Inputs are
/// read-only and no external tools or files are used. Bodies can be walked
/// again for constant-argument specializations and custom policy callbacks;
/// call-graph propagation computes reachability separately for each kernel.
///
/// # Panics
///
/// Invalid type/index handles or symbols can panic in their accompanying
/// arenas. Region reporting uses unsaturated `u32` counts, which can panic
/// on overflow when overflow checks are enabled. These are not recovered
/// into requirement failures.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    recursive_kernels: &FxHashSet<DefId>,
    kernel_calls: &FxHashMap<DefId, Vec<DefId>>,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> KernelRequirementsReport {
    let facts = TypeFacts::from_hir(hir);
    let (callables, private_kernels) = collect_callables(hir, interner);
    let const_values = collect_folded_int_constants(hir);
    let ctx = AnalysisContext {
        facts: &facts,
        callables: &callables,
        const_values: &const_values,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        recursive_kernels,
    };

    let mut kernels = analyze_module_kernels(&ctx, hir);
    seed_constant_kernel_arguments(&ctx, hir, &private_kernels, &mut kernels);
    // Call-site callback analysis has already contributed coordinate-seeded
    // facts. Callback identities are excluded from the published callee list;
    // the propagation step also receives them to classify missing summaries.
    let callback_defs = collect_callback_defs(tensor_edge_policies);
    propagate_callee_requirements(
        &mut kernels,
        kernel_calls,
        recursive_kernels,
        &callback_defs,
    );

    let mut regions = Vec::new();
    super::device_region::for_each_region(hir, &mut |body, depth, outer| {
        // A nested region is refused by the legality pass; the outer row
        // already covers its statements.
        if depth == 0 {
            regions.push(analyze_region(&ctx, body, outer));
        }
    });

    let mut report = KernelRequirementsReport { kernels, regions };
    report.apply_tiers(&declared_kernel_tiers(hir, interner));
    report
}

fn register_callable<'hir>(
    callables: &mut FxHashMap<DefId, (&'hir HirFunction, Span)>,
    private_kernels: &mut FxHashSet<DefId>,
    def_id: DefId,
    function: &'hir HirFunction,
    span: Span,
    annotations: &[radix_hir::HirAnnotation],
    interner: &Interner,
) {
    callables.insert(def_id, (function, span));
    if function.is_kernel && !is_public_kernel(annotations, interner) {
        private_kernels.insert(def_id);
    }
}

fn collect_callables<'hir>(
    hir: &'hir HirModule,
    interner: &Interner,
) -> (
    FxHashMap<DefId, (&'hir HirFunction, Span)>,
    FxHashSet<DefId>,
) {
    let mut callables = FxHashMap::default();
    let mut private_kernels = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                register_callable(
                    &mut callables,
                    &mut private_kernels,
                    item.def_id,
                    function.as_ref(),
                    item.span,
                    &item.annotations,
                    interner,
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    register_callable(
                        &mut callables,
                        &mut private_kernels,
                        method.def_id,
                        &method.func,
                        method.span,
                        &method.annotations,
                        interner,
                    );
                }
            }
            _ => {}
        }
    }
    (callables, private_kernels)
}

/// Folded values of the module's immutable constants, by definition: they
/// seed exact ranges for paths and constant call arguments.
fn collect_folded_int_constants(hir: &HirModule) -> FxHashMap<DefId, i128> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Constant(konst) = &item.kind else {
                return None;
            };
            if konst.statica.is_none() || konst.mutable {
                return None;
            }
            crate::passes::const_int_value(&konst.value).map(|value| (item.def_id, value))
        })
        .collect()
}

fn analyze_module_kernels(
    ctx: &AnalysisContext<'_, '_>,
    hir: &HirModule,
) -> Vec<KernelRequirement> {
    let mut kernels = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                let mut kernel = analyze_kernel(ctx, item.def_id, function, KernelSeed::default());
                analyze_limes_callbacks(ctx, &mut kernel, function);
                kernels.push(kernel);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        let mut kernel =
                            analyze_kernel(ctx, method.def_id, &method.func, KernelSeed::default());
                        analyze_limes_callbacks(ctx, &mut kernel, &method.func);
                        kernels.push(kernel);
                    }
                }
            }
            _ => {}
        }
    }
    kernels
}

fn collect_callback_defs(tensor_edge_policies: &TensorEdgePolicyTable) -> FxHashSet<DefId> {
    tensor_edge_policies
        .calls
        .values()
        .filter_map(|policy| match policy {
            ResolvedTensorEdgePolicy::Custom {
                remap, transform, ..
            } => Some(std::iter::once(*remap).chain(transform.iter().copied())),
            ResolvedTensorEdgePolicy::Builtin(_) | ResolvedTensorEdgePolicy::Deferred { .. } => {
                None
            }
        })
        .flatten()
        .collect()
}

#[cfg(test)]
use crate::Primitive;
#[cfg(test)]
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirStatement, HirStatementKind};
#[cfg(test)]
use types::{is_prelaunch_scalar_param_ty, single_prelaunch_error_expr};

#[cfg(test)]
#[path = "kernel_requirements_prefix_test.rs"]
mod prefix_tests;
