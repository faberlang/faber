//! Compile-time loop expansion within HIR for functions assigned to the AIR lane.
//!
//! This pass rewrites eligible single-source `Itera` statements and block tails: literal ranges,
//! bounded collections with a statically known full length, and tensors with literal shapes.
//! Tensor coordinates enumerate in row-major order. Accumulator writes become immutable binding
//! chains; per-iteration conditionals can remain. The output is still HIR, not AIR or MIR.
//! General loop lowering and final AIR subset admission belong to later consumers. The
//! static-source prerequisite used by `air_purity` for first-match reductions also lives here.
//!
//! Input is typechecked HIR with its matching type table, interner, presentation sidecar, and
//! function-lane metadata. The semantic coordinator skips this pass after prior errors and runs
//! `air_specialize` first on executable routes. Generic templates, non-AIR functions, methods,
//! and the module entry are not rewritten. Generated node and definition IDs are module-local;
//! allocation assumes valid, acyclic arena references and available synthetic ID space.
//!
//! Output is mutated HIR and presentation, plus any structured `AirPurityViolation` diagnostics
//! (`SEM059`, issue `itera_loop`, lane `air`, and a `causa`). Existing types and source spans are
//! retained on copied expressions; synthesized literal/index nodes can lack types. This pass
//! neither re-typechecks the result nor updates resolver or other semantic side tables. The
//! coordinator builds access and region facts from the retained tree after the AIR passes.
//!
//! A shared per-function budget charges nested expansion by its enclosing copy count; it is
//! not a bound on temporary allocation. Statement-loop nests are rewritten speculatively and
//! keep their source HIR on refusal, but independent successful rewrites are not rolled back.
//! Block-tail traversal has a different ordering, described in `rewrite_block`. Presentation
//! records for removed nodes are pruned; authored type forms on copied direct body locals are
//! carried to their replacements, not consulted to decide admission.
//!
//! Mask admission is structural: it checks selected uses and reductions, not that operands
//! actually contain only zeroes and ones. No files are read, no processes are started, and no
//! source program is executed; generated names are interned in the caller's interner.
//!
//! `run_air_passes` in `crate` runs `air_purity` only if unrolling succeeds; other callers can
//! collect both sets of diagnostics. See `air_tensor_intrinsics` for their shared method-name
//! policy and `air_unroll_test` for focused HIR-shape and diagnostic coverage. Successful
//! unrolling alone proves neither final AIR admission nor backend or derivative support.

use super::air_tensor_intrinsics::is_allowed_tensor_intrinsic;
use crate::tensor_type_directed::is_tensor_type;
use crate::{
    IndexExpr, RadixLane, RadixLaneMetadata, SemanticError, SemanticErrorKind, Type, TypeId,
    TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_expr, walk_expr_mut, walk_item, walk_program,
    walk_stmt, walk_stmt_mut,
};
use radix_hir::{
    DefId, HirArrayElement, HirAuthoredTypeUse, HirBinOp, HirBlock, HirConversionTarget,
    HirExpression, HirExpressionKind, HirForMode, HirFunction, HirId, HirItemKind, HirLiteral,
    HirLocal, HirModule, HirOwnerRef, HirParam, HirPresentation, HirRangeKind, HirStatement,
    HirStatementKind, HirTypeSite, HirTypeSlot, HirUnOp,
};
use std::cell::RefCell;
use std::rc::Rc;

use radix_lexer::{Interner, Span, Symbol};
use radix_types::AirForwardOriginFacts;
use radix_types::HIR_SYNTHETIC_DEF_ID_BASE;

/// Maximum cumulative expansion charge for one concrete AIR function.
///
/// Each admitted loop charges its iteration count times its enclosing copy count, including
/// the outer loop's own charge. For example, four outer iterations containing five inner
/// iterations charge `4 + 4 * 5`, not just `4 * 5`. Sequential loops share the limit; coordinate
/// and element bindings do not add separate charges. Here a "lane" is one expanded iteration,
/// not another function's semantic lane assignment.
///
/// This limits neither total statements nor allocated bytes. In particular, tensor coordinate
/// tuples are currently constructed before the tensor recipe's budget check.
pub const UNROLL_BUDGET: usize = 64;

// Diagnostic cause values are shared by classification and nested-error propagation. Keep the
// first refusal stable rather than replacing it with a generic failure of the enclosing loop.
const REASON_BUDGET: &str = "budget";
const REASON_IMPURE: &str = "impure";
const REASON_UNSUPPORTED_CONTROL: &str = "unsupported_control";
const REASON_NOT_CONCRETE: &str = "not_concrete";
const REASON_IN_REGION_MASK: &str = "in_region_mask";
const REASON_NAN_UNSAFE: &str = "nan_unsafe";
const REASON_UNMASKED_EXIT: &str = "unmasked_exit";
const REASON_DEFER_COORDINATES: &str = "defer_coordinates";

/// Expand eligible loops in concrete, top-level AIR functions in place.
///
/// The caller must provide typechecked HIR without prior semantic errors and companion state
/// from the same analysis. Type/index references must be valid and acyclic; symbols must belong
/// to `interner`. There must be room above observed node IDs and within the synthetic definition
/// namespace for generated identities. The allocator scans HIR declarations, not resolver or
/// presentation tables. `lanes` selects functions by module-local `DefId`; absent entries,
/// non-AIR entries, generic templates, and declarations without bodies are skipped. Module entry
/// code and methods nested in other items are not visited for rewriting.
///
/// Mutates `hir`, carries copied local type spellings in `presentation`, removes presentation
/// records owned by deleted nodes, and interns synthetic local names. `types` and `lanes` are
/// read-only; expression types already present are retained, but new literal/index nodes can
/// have `ty == None`. Success means no classified loop was declined, not that every loop was
/// removed or that AIR purity, reverse differentiation, or backend lowering will succeed.
///
/// # Errors
///
/// Returns [`SemanticError`]s with kind `AirPurityViolation`, issue `itera_loop`, lane `air`,
/// and a `causa` identifying a budget, source, control-flow, body, or mask refusal. Successful
/// independent rewrites are not rolled back. A failed speculative statement-loop nest retains
/// its original HIR and presentation; speculative ID allocation and interning are not undone.
/// Tail-loop children are visited before tail classification, so that rollback guarantee does
/// not extend to the entire tail subtree. Callers must not pass error-bearing output to later
/// executable phases. Forms with no recipe, such as `IteraRange` and `IteraLockstep`, are left
/// for `air_purity` to reject, not diagnosed here.
///
/// # Panics
///
/// Arena and interner access can panic if traversed type, index, or symbol IDs do not belong to
/// the supplied companion state. Such malformed inputs are not converted into loop diagnostics.
/// The expansion budget is not an allocation-failure guard.
/// Shared AIR-lane call admission view threaded through loop analysis and body screening.
#[derive(Clone, Copy)]
struct AirCallContext<'a> {
    lanes: &'a RadixLaneMetadata,
    resolver: Option<&'a crate::Resolver>,
}

pub fn unroll(
    hir: &mut HirModule,
    presentation: &mut HirPresentation,
    lanes: &RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
) -> Result<AirForwardOriginFacts, Vec<SemanticError>> {
    unroll_with_resolver(hir, presentation, lanes, interner, types, None)
}

/// [`unroll`] with optional resolver context for imported `RadixLane::Air` callables.
///
/// On success, returns forward-origin facts for every synthetic local minted by
/// this expansion so HIR→AIR lowering can attach unroll origin roles.
///
/// # Errors
///
/// Returns every AIR loop-unrolling violation found in `hir`.
pub fn unroll_with_resolver(
    hir: &mut HirModule,
    presentation: &mut HirPresentation,
    lanes: &RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
    resolver: Option<&crate::Resolver>,
) -> Result<AirForwardOriginFacts, Vec<SemanticError>> {
    let origins = Rc::new(RefCell::new(AirForwardOriginFacts::new()));
    let mut ids = IdGen::from_module(hir).with_origins(Rc::clone(&origins));
    let mut errors = Vec::new();
    let before = LiveNodes::of(hir);
    let call_ctx = AirCallContext { lanes, resolver };

    for item in &mut hir.items {
        if lanes.lane_for(item.def_id) != Some(RadixLane::Air) {
            continue;
        }
        let HirItemKind::Function(function) = &mut item.kind else {
            continue;
        };
        // Generic templates are retained for source/FHIR and are not an
        // executable AIR body. Reachable concrete clones have already been
        // appended by `air_specialize` and carry no type parameters.
        if !function.type_params.is_empty() {
            continue;
        }
        unroll_function(
            function,
            presentation,
            call_ctx,
            interner,
            types,
            &mut ids,
            &mut errors,
        );
    }

    // An unrolled loop's statements, its binder and its body block leave the
    // HIR; the presentation records they owned would dangle on the finalized
    // unit (and fail FHIR validation at load).
    let after = LiveNodes::of(hir);
    forget_removed_nodes(presentation, &before.removed_by(&after));

    if errors.is_empty() {
        let facts = origins.borrow().clone();
        ids.clear_origins();
        Ok(facts)
    } else {
        Err(errors)
    }
}

/// Identities needed to detect removals: statements, expressions, declarations, and block ends.
///
/// Item node IDs are not collected because expansion never removes an item.
#[derive(Default)]
struct LiveNodes {
    /// Statement and expression node IDs, distinct from definition IDs.
    hirs: FxHashSet<HirId>,
    /// Introduced definitions, including loop binders and locals.
    defs: FxHashSet<DefId>,
    /// Authored structural ends used as trivia-owner anchors.
    block_ends: FxHashSet<radix_hir::HirSourceAnchorId>,
}

impl LiveNodes {
    /// Collect identities relevant to removal, including block-end anchors, with the shared walker.
    fn of(hir: &HirModule) -> Self {
        let mut nodes = Self::default();
        walk_program(&mut nodes, hir);
        nodes
    }

    /// Return identities present before rewriting but absent from the retained tree.
    ///
    /// Cloned expressions receive new IDs; sharing a source span does not make an old
    /// presentation witness valid for a generated node.
    fn removed_by(&self, after: &Self) -> Self {
        Self {
            hirs: self.hirs.difference(&after.hirs).copied().collect(),
            defs: self.defs.difference(&after.defs).copied().collect(),
            block_ends: self
                .block_ends
                .difference(&after.block_ends)
                .cloned()
                .collect(),
        }
    }
}

impl HirVisitor for LiveNodes {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.defs.insert(def_id);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        if let Some(end) = &block.end {
            self.block_ends.insert(end.id.clone());
        }
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.hirs.insert(stmt.id);
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.hirs.insert(expr.id);
        walk_expr(self, expr);
    }
}

/// Drop every presentation record keyed by a node the pass removed.
///
/// A trivia owner whose statement was unrolled away goes with its attachment:
/// the lanes that replace the loop are synthesized, not authored. Trivia payloads themselves
/// are not rewritten or replicated. Owners must be filtered before attachments, since the
/// remaining owner anchors determine which attachments can still be resolved.
fn forget_removed_nodes(presentation: &mut HirPresentation, removed: &LiveNodes) {
    presentation.prune_removed_nodes(&removed.hirs, &removed.defs, &removed.block_ends);
}

/// Gather function-wide admission facts once, then rewrite with a fresh expansion budget.
///
/// Fullness and mask facts describe the original body. They are not recomputed after each
/// splice; accumulator remapping, rather than a second fact analysis, connects generated lanes.
/// Root locals are captured once because multiply copied inner loops defer their accumulator
/// conversion to the outer recipe, whose permitted writes must still target the function body.
/// A missing body is a declaration, not an admission error.
fn unroll_function(
    function: &mut HirFunction,
    presentation: &mut HirPresentation,
    lanes: AirCallContext<'_>,
    interner: &mut Interner,
    types: &TypeTable,
    ids: &mut IdGen,
    errors: &mut Vec<SemanticError>,
) {
    let Some(body) = &mut function.body else {
        return;
    };
    let root_locals = block_local_defs(body);
    let mask = MaskAnalysis::analyze(&function.params, body, types, interner);
    let fullness = fullness_facts(body, interner, types);
    let mut emitted_lanes = 0;
    rewrite_block(
        presentation,
        body,
        &root_locals,
        lanes,
        interner,
        ids,
        errors,
        &mask,
        types,
        &fullness,
        &mut emitted_lanes,
        1,
    );
}

/// Splice statement loops and replace eligible block tails while preserving source order.
///
/// `multiplicity` is the number of copies enclosing expansions will emit. `emitted_lanes` is
/// shared across the whole function; only a failed speculative nest restores its earlier charge.
/// Statement-loop classification precedes descent, so nested recipes are validated on a clone
/// at their multiplied cost. Tail handling first descends through the live tail expression, then
/// classifies it; earlier tail-subtree changes and charges are outside the subsequent snapshot.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn rewrite_block(
    presentation: &mut HirPresentation,
    block: &mut HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &mut Interner,
    ids: &mut IdGen,
    errors: &mut Vec<SemanticError>,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) {
    let mut index = 0;
    while index < block.statements.len() {
        // Classify `itera` before walking into it so a nested range loop is
        // still visible to the outer decline check. The counter snapshot
        // backs the whole-nest rollback when a nested recipe fails.
        let lanes_before = *emitted_lanes;
        let plan = classify_itera_stmt(
            &block.statements[index],
            block,
            root_locals,
            lanes,
            interner,
            mask,
            types,
            fullness,
            emitted_lanes,
            multiplicity,
        );
        let Some(plan) = plan else {
            rewrite_nested_stmt(
                presentation,
                &mut block.statements[index],
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            index += 1;
            continue;
        };
        match plan {
            UnrollPlan::Decline { span, causa } => {
                errors.push(decline(span, causa));
                index += 1;
            }
            UnrollPlan::Ready(mut ready) => {
                // Nested bodies charge multiplicatively because each enclosing lane emits a
                // copy. The body is cloned by classification; presentation changes in this
                // region only append authored types. Roll those back on refusal while
                // interning and ID counters remain monotonic.
                let body_multiplicity = ready.lanes.len().saturating_mul(multiplicity);
                let mut nested_errors = Vec::new();
                let authored_types_before = presentation.authored_types.len();
                rewrite_block(
                    presentation,
                    &mut ready.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    &mut nested_errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    body_multiplicity,
                );
                if let Some(causa) = first_decline_reason(&nested_errors) {
                    *emitted_lanes = lanes_before;
                    presentation.authored_types.truncate(authored_types_before);
                    errors.push(decline(ready.span, causa));
                    index += 1;
                    continue;
                }
                let index_ty = types.primitive(crate::Primitive::Int);
                let (unrolled, acc_final) =
                    emit_unrolled_lanes(presentation, &ready, interner, ids, index_ty);
                freeze_accumulators(block, &acc_final);
                // Only code after the splice may read the last generated binding. Earlier
                // reads still refer to the original accumulator and precede all lane updates.
                let mut rest = block.statements.split_off(index + 1);
                block.statements.pop();
                remap_acc_paths_in_stmts(&mut rest, &acc_final);
                if let Some(tail) = &mut block.expr {
                    remap_acc_paths_in_expr(tail, &acc_final);
                }
                let inserted = unrolled.len();
                block.statements.extend(unrolled);
                block.statements.extend(rest);
                index += inserted;
            }
        }
    }

    if let Some(mut expr) = block.expr.take() {
        rewrite_nested_expr(
            presentation,
            &mut expr,
            root_locals,
            lanes,
            interner,
            ids,
            errors,
            mask,
            types,
            fullness,
            emitted_lanes,
            multiplicity,
        );
        let lanes_before = *emitted_lanes;
        match classify_itera_expr(
            &expr,
            block,
            root_locals,
            lanes,
            interner,
            mask,
            types,
            fullness,
            emitted_lanes,
            multiplicity,
        ) {
            Some(UnrollPlan::Decline { span, causa }) => {
                errors.push(decline(span, causa));
                block.expr = Some(expr);
            }
            Some(UnrollPlan::Ready(mut ready)) => {
                let span = expr.span;
                let ty = expr.ty;
                let body_multiplicity = ready.lanes.len().saturating_mul(multiplicity);
                let mut nested_errors = Vec::new();
                let authored_types_before = presentation.authored_types.len();
                rewrite_block(
                    presentation,
                    &mut ready.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    &mut nested_errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    body_multiplicity,
                );
                if let Some(causa) = first_decline_reason(&nested_errors) {
                    *emitted_lanes = lanes_before;
                    presentation.authored_types.truncate(authored_types_before);
                    block.expr = Some(expr);
                    errors.push(decline(ready.span, causa));
                } else {
                    let index_ty = types.primitive(crate::Primitive::Int);
                    let (unrolled, acc_final) =
                        emit_unrolled_lanes(presentation, &ready, interner, ids, index_ty);
                    // WHY: the loop is the tail, so every statement precedes it
                    // and keeps reading the accumulator's own definition; the
                    // lane-final defs exist only inside the unrolled block.
                    freeze_accumulators(block, &acc_final);
                    block.expr = Some(Box::new(HirExpression {
                        id: ids.next_hir(),
                        kind: HirExpressionKind::Block(HirBlock::simple(unrolled, None, span)),
                        ty,
                        span,
                    }));
                }
            }
            None => block.expr = Some(expr),
        }
    }
}

/// Find the first structured refusal cause to report against the enclosing loop's span.
///
/// `None` means no diagnostic has a `causa` argument, not necessarily that `errors` is empty.
/// All diagnostics produced by this module's `decline` helper carry that argument.
fn first_decline_reason(errors: &[SemanticError]) -> Option<&str> {
    errors.iter().find_map(|error| {
        error
            .args
            .iter()
            .find(|arg| arg.name == "causa")
            .map(|arg| arg.value.as_str())
    })
}

/// Search statement-owned expressions and guard bodies when the statement is not a loop splice.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn rewrite_nested_stmt(
    presentation: &mut HirPresentation,
    stmt: &mut HirStatement,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &mut Interner,
    ids: &mut IdGen,
    errors: &mut Vec<SemanticError>,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) {
    match &mut stmt.kind {
        HirStatementKind::Local(local) => {
            if let Some(init) = &mut local.init {
                rewrite_nested_expr(
                    presentation,
                    init,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            rewrite_nested_expr(
                presentation,
                expr,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirStatementKind::Guard(custodi) => {
            for clause in &mut custodi.clauses {
                rewrite_nested_expr(
                    presentation,
                    &mut clause.cond,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
                rewrite_block(
                    presentation,
                    &mut clause.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::IncDec(_) => {}
    }
}

/// Recurse through the explicitly supported expression containers without classifying `expr`.
///
/// An `Itera` here has only its body rewritten. The expression itself is classified by the
/// enclosing block's statement or tail handling; unlisted variants are not traversed here.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn rewrite_nested_expr(
    presentation: &mut HirPresentation,
    expr: &mut HirExpression,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &mut Interner,
    ids: &mut IdGen,
    errors: &mut Vec<SemanticError>,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) {
    match &mut expr.kind {
        HirExpressionKind::Block(block) => rewrite_block(
            presentation,
            block,
            root_locals,
            lanes,
            interner,
            ids,
            errors,
            mask,
            types,
            fullness,
            emitted_lanes,
            multiplicity,
        ),
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            rewrite_nested_expr(
                presentation,
                cond,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            rewrite_block(
                presentation,
                then_block,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            if let Some(catch) = then_catch {
                rewrite_block(
                    presentation,
                    &mut catch.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
            if let Some(else_block) = else_block {
                rewrite_block(
                    presentation,
                    else_block,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for scrutinee in scrutinees {
                rewrite_nested_expr(
                    presentation,
                    scrutinee,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
            for arm in arms {
                rewrite_nested_expr(
                    presentation,
                    &mut arm.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                rewrite_nested_expr(
                    presentation,
                    &mut arm.body,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirExpressionKind::For { body: block, .. } => {
            rewrite_block(
                presentation,
                block,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            rewrite_nested_expr(
                presentation,
                lhs,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            rewrite_nested_expr(
                presentation,
                rhs,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirExpressionKind::ShapedCompare(compare) => {
            let (lhs, rhs) = compare.operands.both_mut();
            rewrite_nested_expr(
                presentation,
                lhs,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            rewrite_nested_expr(
                presentation,
                rhs,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Field(operand, _)
        | HirExpressionKind::Comptime(operand)
        | HirExpressionKind::Ref(_, operand)
        | HirExpressionKind::Deref(operand)
        | HirExpressionKind::LegacySuspend(operand)
        | HirExpressionKind::ReturnAwait(operand)
        | HirExpressionKind::Await(operand)
        | HirExpressionKind::Yield(operand)
        | HirExpressionKind::TypeCheck { expr: operand, .. } => {
            rewrite_nested_expr(
                presentation,
                operand,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirExpressionKind::Index(object, index) => {
            rewrite_nested_expr(
                presentation,
                object,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            rewrite_nested_expr(
                presentation,
                index,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
        }
        HirExpressionKind::Call(callee, _, args, _) => {
            rewrite_nested_expr(
                presentation,
                callee,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            for arg in args {
                rewrite_nested_expr(
                    presentation,
                    &mut arg.expr,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            rewrite_nested_expr(
                presentation,
                receiver,
                root_locals,
                lanes,
                interner,
                ids,
                errors,
                mask,
                types,
                fullness,
                emitted_lanes,
                multiplicity,
            );
            for arg in args {
                rewrite_nested_expr(
                    presentation,
                    &mut arg.expr,
                    root_locals,
                    lanes,
                    interner,
                    ids,
                    errors,
                    mask,
                    types,
                    fullness,
                    emitted_lanes,
                    multiplicity,
                );
            }
        }
        _ => {}
    }
}

/// Static collection lengths inferred from immutable construction sites.
///
/// A bounded carrier's capacity alone is not an iteration count. This table records syntactic
/// literal/conversion lengths for immutable locals and aliases; parameters, mutable locals, and
/// spread arrays stay unknown. Bounded-source admission separately requires length == capacity.
/// The shared visitor reaches nested declarations too, but this is a definition-keyed syntax
/// scan, not a control-flow proof or a measurement of a value's runtime live prefix.
fn fullness_facts(
    block: &HirBlock,
    interner: &Interner,
    types: &TypeTable,
) -> FxHashMap<DefId, usize> {
    let mut facts = FxHashMap::default();
    let mut collector = Collector {
        facts: &mut facts,
        interner,
        types,
    };
    collector.visit_block(block);
    facts
}

/// Visit initializers in HIR order so an immutable alias can use an earlier local's length.
struct Collector<'a> {
    /// Known lengths keyed by the original immutable local definition.
    facts: &'a mut FxHashMap<DefId, usize>,
    /// Matching symbol table for literal payloads; no new spellings are interned here.
    interner: &'a Interner,
    /// Read-only arena used to compare a conversion target's capacity with source length.
    types: &'a TypeTable,
}

impl HirVisitor for Collector<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if local.mutable {
            self.facts.remove(&local.def_id);
        } else if let Some(init) = &local.init
            && let Some(length) = static_length(init, self.interner, self.facts, self.types)
        {
            self.facts.insert(local.def_id, length);
        }
        radix_hir::visit::walk_local(self, local);
    }
}

/// Infer array element counts or scalar-buffer byte lengths from the supported syntax.
///
/// `Some(0)` is a known empty source; `None` means no fact, not an empty collection. Strings and
/// ASCII use the interned spelling's byte length, not a decoded character count. Octets use decoded
/// bytes, and arrays must have no spreads. A bounded conversion preserves a fact only when its
/// capacity equals the source length; casts and other type-targeted conversions forward it.
/// This is not general constant evaluation.
fn static_length(
    expr: &HirExpression,
    interner: &Interner,
    facts: &FxHashMap<DefId, usize>,
    types: &TypeTable,
) -> Option<usize> {
    match &expr.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_))) =>
        {
            Some(elements.len())
        }
        // Scalar-buffer capacity comparisons use the literal's byte representation here,
        // whereas array literals above count elements. Decode octets before counting them.
        HirExpressionKind::Literal(HirLiteral::String(sym) | HirLiteral::Ascii(sym)) => {
            Some(interner.resolve(*sym).len())
        }
        HirExpressionKind::Literal(HirLiteral::Bytes(sym)) => {
            radix_lexer::byte_literal::decode_hex_bytes(interner.resolve(*sym))
                .ok()
                .map(|bytes| bytes.len())
        }
        HirExpressionKind::Path(def_id) => facts.get(def_id).copied(),
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            ..
        } => {
            let length = static_length(source, interner, facts, types)?;
            if let Some(capacity) = bounded_capacity(*target, types) {
                (capacity == length).then_some(length)
            } else {
                Some(length)
            }
        }
        HirExpressionKind::Ascribe { source, .. } => static_length(source, interner, facts, types),
        _ => None,
    }
}

/// Read a bounded array or scalar buffer's literal capacity after peeling access markers.
///
/// Symbolic capacities, other types, and literals not representable as `usize` return `None`.
fn bounded_capacity(ty: TypeId, types: &TypeTable) -> Option<usize> {
    let (_, ty) = types.peel_access_marker(ty);
    let capacity = match types.get(ty) {
        Type::BoundedArray { capacity, .. }
        | Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => *capacity,
        _ => return None,
    };
    let IndexExpr::Literal(value) = types.get_index(capacity) else {
        return None;
    };
    usize::try_from(*value).ok()
}

/// Find the element type for a bounded scalar buffer without extending the type arena.
///
/// Octet lanes use `numerus<u8>`, which typechecking interns for octet iteration. Text and ASCII
/// lanes use `textus[1]` and `ascii[1]`. Missing element types or non-buffer inputs return `None`;
/// the caller then declines rather than inventing a type or mutating the shared table.
fn scalar_bounded_element(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match types.get(ty) {
        Type::BoundedBytes { .. } => {
            types.find_sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::U8)
        }
        Type::BoundedAscii { .. } => types.find_bounded_ascii_one(),
        Type::BoundedString { .. } => types.find_bounded_string_one(),
        _ => None,
    }
}

/// Classification result for one recognized single-source loop.
enum UnrollPlan {
    /// Admission has charged the budget; nested-loop validation is still required.
    Ready(Box<ReadyUnroll>),
    /// Keep the loop and report this cause at its source span.
    Decline { span: Span, causa: &'static str },
}

/// Owned emission recipe; the cloned body permits speculative rewriting before a splice.
struct ReadyUnroll {
    /// Loop span used when a nested refusal is attributed to the enclosing loop.
    span: Span,
    /// Original range-index or collection-element binding to substitute in each lane.
    index_def: DefId,
    /// Range values for `ab`, flat zero-based positions for `ex`; empty emits no iterations.
    lanes: Vec<i64>,
    /// Body clone to validate recursively and then copy once per lane.
    body: HirBlock,
    /// Enclosing-block locals whose writes form binding chains; empty at multiplicity > 1.
    accumulators: FxHashMap<DefId, AccInfo>,
    /// `Some` for element iteration: cloned into each lane's index expression; `None` for ranges.
    tensor_source: Option<HirExpression>,
    /// Element type of a collection source; `None` accompanies range iteration.
    tensor_binding_ty: Option<TypeId>,
    /// Original `apud` binders in axis order; empty for coordinate-free iteration.
    coordinate_defs: Vec<DefId>,
    /// One tuple per lane when coordinates exist, with the first axis varying slowest.
    /// The vector is empty for coordinate-free iteration, even if `lanes` is nonempty.
    lane_coordinates: Vec<Vec<i64>>,
}

/// Type carried from an accumulator declaration into each replacement binding.
#[derive(Clone, Copy)]
struct AccInfo {
    /// Original local type; `None` makes emission fall back to the initializer's type.
    ty: Option<crate::TypeId>,
}

/// Classify only expression statements; other statements have no direct splice recipe.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn classify_itera_stmt(
    stmt: &HirStatement,
    block: &HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &Interner,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) -> Option<UnrollPlan> {
    let HirStatementKind::Expr(expr) = &stmt.kind else {
        return None;
    };
    classify_itera_expr(
        expr,
        block,
        root_locals,
        lanes,
        interner,
        mask,
        types,
        fullness,
        emitted_lanes,
        multiplicity,
    )
}

/// Dispatch a single-source `Itera`, returning `None` for forms owned by later rejection gates.
///
/// `Some(Ready)` has already charged the shared budget. `Some(Decline)` has not. In particular,
/// `None` is not proof of admissibility: product and lockstep iteration have no recipe here.
/// `De` is a recognized but unsupported source mode and returns `not_concrete`, rather than
/// being mistaken for an element or integer-range traversal.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn classify_itera_expr(
    expr: &HirExpression,
    block: &HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &Interner,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) -> Option<UnrollPlan> {
    // Only the single-source `Itera` admits an unroll plan. The Cartesian
    // `IteraRange` product (like `IteraLockstep`) has no AIR recipe: it
    // returns `None` here and stays fail-closed — the product never
    // unrolls, whatever its body shape.
    let HirExpressionKind::For {
        mode,
        coordinates,
        binding: index_def,
        iter: source,
        guard,
        filter,
        body,
        ..
    } = &expr.kind
    else {
        return None;
    };
    if guard.is_some() || filter.is_some() {
        return Some(UnrollPlan::Decline {
            span: expr.span,
            causa: REASON_UNSUPPORTED_CONTROL,
        });
    }
    match mode {
        HirForMode::Range => Some(classify_ab_loop(
            expr.span,
            *index_def,
            source,
            body,
            block,
            root_locals,
            lanes,
            interner,
            mask,
            emitted_lanes,
            multiplicity,
        )),
        HirForMode::From => Some(classify_ex_loop(
            expr.span,
            *index_def,
            coordinates,
            source,
            body,
            block,
            root_locals,
            lanes,
            interner,
            mask,
            types,
            fullness,
            emitted_lanes,
            multiplicity,
        )),
        HirForMode::Ref => Some(UnrollPlan::Decline {
            span: expr.span,
            causa: REASON_NOT_CONCRETE,
        }),
    }
}

/// Admit a literal range only after budget, guard, function-mask, and body checks succeed.
///
/// At enclosing multiplicity greater than one, defer accumulator chaining to the outer recipe
/// and validate writes against function-root locals instead of the immediate block's locals.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn classify_ab_loop(
    span: Span,
    index_def: DefId,
    source: &HirExpression,
    body: &HirBlock,
    block: &HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &Interner,
    mask: &MaskAnalysis,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) -> UnrollPlan {
    let Some(values) = concrete_range_values(source) else {
        return UnrollPlan::Decline {
            span,
            causa: REASON_NOT_CONCRETE,
        };
    };
    let lane_count = values.len();
    let charge = lane_count.saturating_mul(multiplicity);
    if charge > UNROLL_BUDGET.saturating_sub(*emitted_lanes) {
        return UnrollPlan::Decline {
            span,
            causa: REASON_BUDGET,
        };
    }
    if has_runtime_len_guard(body, index_def) {
        return UnrollPlan::Decline {
            span,
            causa: REASON_IN_REGION_MASK,
        };
    }
    if let Some(causa) = mask.decline() {
        return UnrollPlan::Decline { span, causa };
    }
    let block_locals = block_local_defs(block);
    let decline_locals = if multiplicity > 1 {
        root_locals
    } else {
        &block_locals
    };
    if let Some(causa) = body_decline(body, decline_locals, index_def, lanes, interner) {
        return UnrollPlan::Decline { span, causa };
    }
    let accumulators = if multiplicity > 1 {
        FxHashMap::default()
    } else {
        block_accumulators(block, body)
    };
    *emitted_lanes += lane_count.saturating_mul(multiplicity);
    UnrollPlan::Ready(Box::new(ReadyUnroll {
        span,
        index_def,
        lanes: values,
        body: body.clone(),
        accumulators,
        tensor_source: None,
        tensor_binding_ty: None,
        coordinate_defs: Vec::new(),
        lane_coordinates: Vec::new(),
    }))
}

/// Classify element iteration using bounded-source length facts or concrete tensor dimensions.
///
/// Access markers are peeled before inspection. Coordinate-free tensors must be rank one;
/// coordinate-bearing tensors must match rank exactly. Dimension-product overflow is a budget
/// refusal. The source expression is retained for per-lane gathers, not evaluated by this pass.
/// It is cloned rather than hoisted into a single temporary, and is not screened by `body_decline`;
/// final AIR purity must still check the expressions that emission introduces.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn classify_ex_loop(
    span: Span,
    index_def: DefId,
    coordinates: &[(DefId, Symbol)],
    source: &HirExpression,
    body: &HirBlock,
    block: &HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &Interner,
    mask: &MaskAnalysis,
    types: &TypeTable,
    fullness: &FxHashMap<DefId, usize>,
    emitted_lanes: &mut usize,
    multiplicity: usize,
) -> UnrollPlan {
    let Some(source_ty) = source.ty else {
        return UnrollPlan::Decline {
            span,
            causa: REASON_NOT_CONCRETE,
        };
    };
    let (_, source_ty) = types.peel_access_marker(source_ty);
    // A bounded carrier can have a shorter live prefix. Admit it only when immutable
    // construction facts match capacity; a bounded parameter's type is insufficient.
    let bounded_element = match types.get(source_ty) {
        Type::BoundedArray { element, .. } => Some(*element),
        Type::BoundedBytes { .. } | Type::BoundedAscii { .. } | Type::BoundedString { .. } => {
            scalar_bounded_element(source_ty, types)
        }
        _ => None,
    };
    if let Some(element) = bounded_element {
        let Some(lane_count) = bounded_capacity(source_ty, types) else {
            return UnrollPlan::Decline {
                span,
                causa: REASON_NOT_CONCRETE,
            };
        };
        if static_length(source, interner, fullness, types) != Some(lane_count) {
            return UnrollPlan::Decline {
                span,
                causa: REASON_NOT_CONCRETE,
            };
        }
        let charge = lane_count.saturating_mul(multiplicity);
        if charge > UNROLL_BUDGET.saturating_sub(*emitted_lanes) {
            return UnrollPlan::Decline {
                span,
                causa: REASON_BUDGET,
            };
        }
        if let Some(causa) = mask.decline() {
            return UnrollPlan::Decline { span, causa };
        }
        let block_locals = block_local_defs(block);
        let decline_locals = if multiplicity > 1 {
            root_locals
        } else {
            &block_locals
        };
        if let Some(causa) = body_decline(body, decline_locals, index_def, lanes, interner) {
            return UnrollPlan::Decline { span, causa };
        }

        let accumulators = if multiplicity > 1 {
            FxHashMap::default()
        } else {
            block_accumulators(block, body)
        };
        *emitted_lanes += charge;
        #[allow(clippy::cast_possible_wrap)]
        let values = (0..lane_count).map(|lane| lane as i64).collect();
        return UnrollPlan::Ready(Box::new(ReadyUnroll {
            span,
            index_def,
            lanes: values,
            body: body.clone(),
            accumulators,
            tensor_source: Some(source.clone()),
            tensor_binding_ty: Some(element),
            coordinate_defs: Vec::new(),
            lane_coordinates: Vec::new(),
        }));
    }
    let Type::Tensor(element_ty, shape) = types.get(source_ty) else {
        return UnrollPlan::Decline {
            span,
            causa: REASON_NOT_CONCRETE,
        };
    };

    // Coordinates make each axis explicit. Without them, higher-rank shapes have no
    // element-gather recipe here, even though their total extent could be computed.
    if coordinates.is_empty() && !matches!(types.get_index(*shape), IndexExpr::Literal(_)) {
        let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
            return UnrollPlan::Decline {
                span,
                causa: REASON_NOT_CONCRETE,
            };
        };
        if dims.len() > 1 {
            return UnrollPlan::Decline {
                span,
                causa: REASON_DEFER_COORDINATES,
            };
        }
    }

    let concrete_dims = |types: &TypeTable| -> Option<Vec<usize>> {
        let dims: Vec<crate::IndexId> = match types.get_index(*shape) {
            IndexExpr::Literal(_) => vec![*shape],
            IndexExpr::Tuple(dims) => dims.clone(),
            _ => return None,
        };
        dims.iter()
            .map(|dim| match types.get_index(*dim) {
                IndexExpr::Literal(value) => usize::try_from(*value).ok(),
                _ => None,
            })
            .collect()
    };

    let dims = if coordinates.is_empty() {
        // Rank-one shapes can be represented by either a literal or a one-element tuple.
        let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
            let IndexExpr::Literal(value) = types.get_index(*shape) else {
                return UnrollPlan::Decline {
                    span,
                    causa: REASON_NOT_CONCRETE,
                };
            };
            return match usize::try_from(*value) {
                Ok(count) => classify_ex_tensor_ready(
                    span,
                    index_def,
                    source,
                    body,
                    block,
                    root_locals,
                    lanes,
                    interner,
                    mask,
                    emitted_lanes,
                    multiplicity,
                    count,
                    Vec::new(),
                    Vec::new(),
                    *element_ty,
                ),
                Err(_) => UnrollPlan::Decline {
                    span,
                    causa: REASON_BUDGET,
                },
            };
        };
        if dims.len() != 1 || !matches!(types.get_index(dims[0]), IndexExpr::Literal(_)) {
            return UnrollPlan::Decline {
                span,
                causa: REASON_NOT_CONCRETE,
            };
        }
        match concrete_dims(types) {
            Some(dims) => dims,
            None => {
                return UnrollPlan::Decline {
                    span,
                    causa: REASON_BUDGET,
                };
            }
        }
    } else {
        // Typechecking enforces coordinate arity; repeat the check at the rewrite boundary.
        if coordinates.len() != rank_of(types.get_index(*shape)) {
            return UnrollPlan::Decline {
                span,
                causa: REASON_NOT_CONCRETE,
            };
        }
        match concrete_dims(types) {
            Some(dims) => dims,
            None => {
                return UnrollPlan::Decline {
                    span,
                    causa: REASON_NOT_CONCRETE,
                };
            }
        }
    };

    let Some(lane_count) = dims
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
    else {
        return UnrollPlan::Decline {
            span,
            causa: REASON_BUDGET,
        };
    };

    if coordinates.is_empty() {
        return classify_ex_tensor_ready(
            span,
            index_def,
            source,
            body,
            block,
            root_locals,
            lanes,
            interner,
            mask,
            emitted_lanes,
            multiplicity,
            lane_count,
            Vec::new(),
            Vec::new(),
            *element_ty,
        );
    }

    // Reject oversized coordinate grids before allocating their per-lane tuples. The ready
    // helper repeats this check, but coordinate recipes must not materialize a huge table first.
    let charge = lane_count.saturating_mul(multiplicity);
    if charge > UNROLL_BUDGET.saturating_sub(*emitted_lanes) {
        return UnrollPlan::Decline {
            span,
            causa: REASON_BUDGET,
        };
    }

    // Flat positions enumerate the Cartesian grid; decomposing from the final axis makes
    // the first coordinate vary slowest. A zero extent makes lane_count zero, so the
    // remainder/division operations are never reached with a zero divisor. The budget check
    // above bounds this table to at most `UNROLL_BUDGET` entries.
    let coordinate_defs = coordinates.iter().map(|(def, _)| *def).collect();
    let mut lane_coordinates = Vec::with_capacity(lane_count);
    for lane in 0..lane_count {
        let mut rest = lane;
        let mut tuple = vec![0i64; dims.len()];
        for (slot, dim) in dims.iter().enumerate().rev() {
            tuple[slot] = i64::try_from(rest % dim).unwrap_or(i64::MAX);
            rest /= dim;
        }
        lane_coordinates.push(tuple);
    }
    classify_ex_tensor_ready(
        span,
        index_def,
        source,
        body,
        block,
        root_locals,
        lanes,
        interner,
        mask,
        emitted_lanes,
        multiplicity,
        lane_count,
        coordinate_defs,
        lane_coordinates,
        *element_ty,
    )
}

/// Shape rank recognized here: a scalar literal is rank one, a tuple uses its arity.
///
/// Other index forms return zero rather than attempting symbolic rank inference.
fn rank_of(shape: &IndexExpr) -> usize {
    match shape {
        IndexExpr::Literal(_) => 1,
        IndexExpr::Tuple(dims) => dims.len(),
        _ => 0,
    }
}

/// Finish tensor admission and charge the function budget after mask and body checks.
///
/// Coordinate tuples, when supplied, must align with `lane_count` and `coordinate_defs`;
/// emission indexes them directly. As with range admission, only the outer recipe builds
/// accumulator chains when enclosing multiplicity exceeds one.
#[allow(clippy::too_many_arguments)]
fn classify_ex_tensor_ready(
    span: Span,
    index_def: DefId,
    source: &HirExpression,
    body: &HirBlock,
    block: &HirBlock,
    root_locals: &FxHashSet<DefId>,
    lanes: AirCallContext<'_>,
    interner: &Interner,
    mask: &MaskAnalysis,
    emitted_lanes: &mut usize,
    multiplicity: usize,
    lane_count: usize,
    coordinate_defs: Vec<DefId>,
    lane_coordinates: Vec<Vec<i64>>,
    element_ty: TypeId,
) -> UnrollPlan {
    let charge = lane_count.saturating_mul(multiplicity);
    if charge > UNROLL_BUDGET.saturating_sub(*emitted_lanes) {
        return UnrollPlan::Decline {
            span,
            causa: REASON_BUDGET,
        };
    }
    if let Some(causa) = mask.decline() {
        return UnrollPlan::Decline { span, causa };
    }
    let block_locals = block_local_defs(block);
    let decline_locals = if multiplicity > 1 {
        root_locals
    } else {
        &block_locals
    };
    if let Some(causa) = body_decline(body, decline_locals, index_def, lanes, interner) {
        return UnrollPlan::Decline { span, causa };
    }

    let accumulators = if multiplicity > 1 {
        FxHashMap::default()
    } else {
        block_accumulators(block, body)
    };
    *emitted_lanes += charge;
    #[allow(clippy::cast_possible_wrap)]
    let values = (0..lane_count).map(|lane| lane as i64).collect();
    UnrollPlan::Ready(Box::new(ReadyUnroll {
        span,
        index_def,
        lanes: values,
        body: body.clone(),
        accumulators,
        tensor_source: Some(source.clone()),
        tensor_binding_ty: Some(element_ty),
        coordinate_defs,
        lane_coordinates,
    }))
}

// ── First-reduction bounded-source admission ──────────────────────────

/// Test the static-shape prerequisite for AIR admission of a `reducta via prima` source.
///
/// `source.ty` must refer to the supplied type table, with valid, acyclic type/index references.
/// Access markers are peeled; tensors use `complete_tensor_type`, while matrices require a
/// nonempty vector from `i64s_from_literal_index`. Unlike loop shape classification, those
/// helpers can evaluate fully concrete index arithmetic, not just direct literals. Missing
/// types, unevaluable dimensions, and other source types return `false` without diagnostics.
/// Zero extents are allowed; an empty tensor shape is accepted but an empty matrix shape is not.
///
/// This check does not apply the unroll budget, inspect the predicate, or prove
/// reverse-differentiation support: `air_purity` checks the remaining expression and leaves
/// forward traversal to later lowering. Neither the HIR nor the arena is changed.
///
/// # Panics
///
/// Panics if a type or index ID reached through `source.ty` is outside the supplied arena.
pub(crate) fn first_source_is_bounded(source: &HirExpression, types: &TypeTable) -> bool {
    let Some(ty) = source.ty else {
        return false;
    };
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Tensor(_, _) => {
            crate::tensor_type_directed::complete_tensor_type(ty, types).is_some()
        }
        Type::Matrix(_, shape) => {
            crate::i64s_from_literal_index(*shape, types).is_some_and(|dims| !dims.is_empty())
        }
        _ => false,
    }
}

/// Enumerate a literal signed ascending range with a positive stride.
///
/// `None` covers unsupported syntax, nonpositive strides, and unrepresentable literals.
/// A checked stepping overflow ends the walk. An empty vector is a
/// valid empty interval. Oversized intervals return a bounded over-budget prefix (at most
/// `UNROLL_BUDGET + 2` values), enough for classification to decline without allocating in
/// proportion to an arbitrary source range. No general constant folder is consulted.
fn concrete_range_values(source: &HirExpression) -> Option<Vec<i64>> {
    let HirExpressionKind::Range {
        descending,
        start,
        end,
        step,
        kind,
        ..
    } = &source.kind
    else {
        return None;
    };
    let start = as_i64(start)?;
    let end = as_i64(end)?;
    let stride = match step {
        Some(step) => as_i64(step)?,
        None => 1,
    };
    if stride <= 0 {
        return None;
    }
    if *descending {
        let mut current = match kind {
            HirRangeKind::Exclusive if start < end => end.checked_sub(1)?,
            HirRangeKind::Inclusive if start <= end => end,
            _ => return Some(Vec::new()),
        };
        let mut values = Vec::new();
        loop {
            if values.len() > UNROLL_BUDGET {
                values.push(current);
                break;
            }
            values.push(current);
            if i128::from(current) - i128::from(start) < i128::from(stride) {
                break;
            }
            current = current.checked_sub(stride)?;
        }
        return Some(values);
    }
    let step = stride;
    let mut values = Vec::new();
    let mut current = start;
    while range_holds(current, end, *kind) {
        if values.len() > UNROLL_BUDGET {
            values.push(current);
            break;
        }
        values.push(current);
        let Some(next) = current.checked_add(step) else {
            break;
        };
        current = next;
    }
    Some(values)
}

/// Apply the ascending interval's inclusive/exclusive endpoint rule.
fn range_holds(current: i64, end: i64, kind: HirRangeKind) -> bool {
    match kind {
        HirRangeKind::Exclusive => current < end,
        HirRangeKind::Inclusive => current <= end,
    }
}

/// Recognize an integer literal or one direct negation, not a folded arithmetic expression.
///
/// The unsigned literal payload must first fit `i64`, including under negation, so a spelling
/// of the minimum signed value is not recognized through this path.
fn as_i64(expr: &HirExpression) -> Option<i64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i64::try_from(*value).ok(),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => {
                i64::try_from(*value).ok().map(|n| -n)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Return the first syntactic body refusal, or `None` when the local expansion rules admit it.
///
/// `same_block_locals` is the permitted write set, not a set of all definitions in scope.
/// Named AIR callees and shared tensor intrinsics have their own admission rules; final purity
/// checking remains separate from this scan.
fn body_decline(
    body: &HirBlock,
    same_block_locals: &FxHashSet<DefId>,
    index_def: DefId,
    lanes: AirCallContext<'_>,
    interner: &Interner,
) -> Option<&'static str> {
    let mut walker = BodyDecline {
        index_def,
        same_block_locals,
        lanes,
        interner,
        at_loop_body_root: false,
        causa: None,
    };
    walker.scan_loop_body(body);
    walker.causa
}

/// Collect only direct local declarations, excluding nested blocks and function parameters.
fn block_local_defs(block: &HirBlock) -> FxHashSet<DefId> {
    block
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local.def_id),
            _ => None,
        })
        .collect()
}

/// Select enclosing-block declarations written by the body's straight-line expression statements.
///
/// The scan follows directly nested `Itera` bodies because their lanes will splice into the
/// outer body. It does not gather writes under conditionals, ordinary nested blocks, or tails.
fn block_accumulators(block: &HirBlock, body: &HirBlock) -> FxHashMap<DefId, AccInfo> {
    let locals: FxHashMap<DefId, AccInfo> = block
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some((local.def_id, AccInfo { ty: local.ty })),
            _ => None,
        })
        .collect();
    let mut assigned = FxHashSet::default();
    collect_straight_assigns(body, &mut assigned);
    locals
        .into_iter()
        .filter(|(def, _)| assigned.contains(def))
        .collect()
}

/// Gather path assignment targets that outer-loop emission can turn into a binding chain.
fn collect_straight_assigns(block: &HirBlock, assigned: &mut FxHashSet<DefId>) {
    for stmt in &block.statements {
        if let HirStatementKind::Expr(expr) = &stmt.kind {
            if let HirExpressionKind::Assign(lhs, _) = &expr.kind
                && let HirExpressionKind::Path(def) = lhs.kind
            {
                assigned.insert(def);
            }
            // A directly nested loop splices straight-line lanes into this block, so its
            // assignments must join the outer accumulator chain rather than stay mutable.
            if let HirExpressionKind::For { body, .. } = &expr.kind {
                collect_straight_assigns(body, assigned);
            }
        }
    }
}

/// Context-sensitive body check for effects and writes that expansion cannot represent.
///
/// Root-block assignment context permits writes only to the supplied enclosing locals. Branch
/// blocks clear that context: their writes would need a merge of old and new accumulator values.
/// This is a syntactic screen, not an effect summary of callees or a full AIR allowlist.
struct BodyDecline<'a> {
    /// Iteration binder, which must never be treated as a writable accumulator.
    index_def: DefId,
    /// Allowed assignment targets: immediate-block or function-root locals, chosen by the caller.
    same_block_locals: &'a FxHashSet<DefId>,
    /// Lane assignments used for direct named-call permission, not callee-body inspection.
    lanes: AirCallContext<'a>,
    /// Canonical method names must be resolved with this function's symbol table.
    interner: &'a Interner,
    /// Root-block context, reset at explicit nested blocks and before a body tail.
    /// Descending through an expression does not by itself clear this flag.
    at_loop_body_root: bool,
    /// First refusal wins; `None` means this scan has not rejected the body.
    causa: Option<&'static str>,
}

impl BodyDecline<'_> {
    /// Retain the earliest cause even when traversal continues into other children.
    fn reject(&mut self, causa: &'static str) {
        if self.causa.is_none() {
            self.causa = Some(causa);
        }
    }

    /// Enter the one block whose direct assignments can be linearized as accumulators.
    fn scan_loop_body(&mut self, body: &HirBlock) {
        self.at_loop_body_root = true;
        self.scan_block(body);
    }

    /// Reject breakable scopes and ensure tails are not mistaken for root statements.
    fn scan_block(&mut self, block: &HirBlock) {
        let root = self.at_loop_body_root;
        self.at_loop_body_root = false;
        if block.breakable.is_some() {
            self.reject(REASON_UNSUPPORTED_CONTROL);
        }
        for stmt in &block.statements {
            self.at_loop_body_root = root;
            self.scan_stmt(stmt);
        }
        self.at_loop_body_root = false;
        if let Some(expr) = &block.expr {
            self.scan_expr(expr, false);
        }
    }

    /// Refuse escaping control and effect statements before inspecting expression-level rules.
    fn scan_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.scan_expr(init, false);
                }
            }
            HirStatementKind::Return(_)
            | HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Guard(_) => self.reject(REASON_UNSUPPORTED_CONTROL),
            HirStatementKind::Pass | HirStatementKind::IncDec(_) => self.reject(REASON_IMPURE),
            HirStatementKind::Expr(expr) => self.scan_expr(expr, true),
        }
    }

    /// Check calls and effects with separate block-root and expression-statement contexts.
    ///
    /// `as_statement` distinguishes an effect-only expression from a value used by a parent;
    /// it does not govern `scan_assign`. Unlisted expression kinds recurse with the shared
    /// walker; this is not the final AIR allowlist. Explicit terminal panic/throw forms also
    /// recurse rather than being refused here, preserving their order within emitted copies.
    fn scan_expr(&mut self, expr: &HirExpression, as_statement: bool) {
        match &expr.kind {
            HirExpressionKind::Assign(lhs, rhs) => self.scan_assign(lhs, rhs),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                if then_catch.is_some() {
                    self.reject(REASON_UNSUPPORTED_CONTROL);
                }
                self.scan_expr(cond, false);
                let saved = self.at_loop_body_root;
                self.at_loop_body_root = false;
                self.scan_block(then_block);
                if let Some(else_block) = else_block {
                    self.scan_block(else_block);
                }
                self.at_loop_body_root = saved;
            }
            HirExpressionKind::Block(block) => {
                let saved = self.at_loop_body_root;
                self.at_loop_body_root = false;
                self.scan_block(block);
                self.at_loop_body_root = saved;
            }
            // A directly nested root-statement loop is validated by recursive rewriting, which
            // accounts for its enclosing copy count and can refuse the whole nest. A nested
            // loop under control flow cannot join a straight-line accumulator chain. Product
            // and lockstep forms have no recipe and receive no exemption here.
            HirExpressionKind::For { .. } if self.at_loop_body_root && as_statement => {}
            HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::For { .. } => self.reject(REASON_UNSUPPORTED_CONTROL),
            HirExpressionKind::Call(callee, _, args, _) => {
                if !super::air_purity::is_air_callable_expr(
                    callee,
                    self.lanes.lanes,
                    self.lanes.resolver,
                ) {
                    self.reject(REASON_IMPURE);
                }
                self.scan_expr(callee, false);
                for arg in args {
                    if arg.name.is_some() || arg.spread {
                        self.reject(REASON_IMPURE);
                    }
                    self.scan_expr(&arg.expr, false);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if let Some(is_air) = super::air_purity::namespace_method_air_status(
                    receiver,
                    *method,
                    self.lanes.resolver,
                ) {
                    if !is_air {
                        self.reject(REASON_IMPURE);
                    }
                    for arg in args {
                        if arg.name.is_some() || arg.spread {
                            self.reject(REASON_IMPURE);
                        }
                        self.scan_expr(&arg.expr, false);
                    }
                    return;
                }
                // Rounding glyphs and `.round()` carry the glyph marker; admission uses the
                // canonical twin — same strip as `air_purity` and `air/lower`.
                let name = self.interner.resolve(*method);
                let name = name.strip_prefix("__faber_glyph_round:").unwrap_or(name);
                if !is_allowed_tensor_intrinsic(name) {
                    self.reject(REASON_IMPURE);
                }
                self.scan_expr(receiver, false);
                for arg in args {
                    if arg.name.is_some() || arg.spread {
                        self.reject(REASON_IMPURE);
                    }
                    self.scan_expr(&arg.expr, false);
                }
            }
            HirExpressionKind::ReadLine
            | HirExpressionKind::Assert(_, _)
            | HirExpressionKind::Closure(..)
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::ConversionAssign { .. }
            | HirExpressionKind::ShapedConversion(_)
            | HirExpressionKind::ShapedConversionAssign(_)
            | HirExpressionKind::Ref(_, _)
            | HirExpressionKind::Deref(_)
            | HirExpressionKind::Route { .. }
            | HirExpressionKind::TypeCheck { .. }
            | HirExpressionKind::LegacySuspend(_)
            | HirExpressionKind::ReturnAwait(_)
            | HirExpressionKind::Await(_)
            | HirExpressionKind::Yield(_)
            | HirExpressionKind::Gradient { .. }
            | HirExpressionKind::OptionalChain(_, _)
            | HirExpressionKind::NonNull(_, _)
            | HirExpressionKind::Handled { .. } => self.reject(REASON_IMPURE),
            HirExpressionKind::Panic(_) | HirExpressionKind::Throw(_) => {
                walk_expr(self, expr);
            }
            _ if as_statement
                && !matches!(
                    expr.kind,
                    HirExpressionKind::If { .. }
                        | HirExpressionKind::Block(_)
                        | HirExpressionKind::Assign(_, _)
                ) =>
            {
                self.reject(REASON_IMPURE);
            }
            _ => walk_expr(self, expr),
        }
    }

    /// Require a permitted path target in root-block context, never a binder or projection.
    ///
    /// This checks neither declaration mutability nor the target's semantic type: typechecking
    /// must already have checked the authored assignment. The right-hand side is still inspected
    /// after a target refusal so traversal retains its normal ordering and first-cause policy.
    fn scan_assign(&mut self, lhs: &HirExpression, rhs: &HirExpression) {
        match &lhs.kind {
            HirExpressionKind::Path(def) => {
                if *def == self.index_def || !self.same_block_locals.contains(def) {
                    self.reject(REASON_IMPURE);
                } else if !self.at_loop_body_root {
                    self.reject(REASON_UNSUPPORTED_CONTROL);
                }
            }
            _ => self.reject(REASON_IMPURE),
        }
        self.scan_expr(rhs, false);
    }
}

impl HirVisitor for BodyDecline<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.scan_expr(expr, false);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.scan_stmt(stmt);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.scan_block(block);
    }
}

/// Emit each lane in source order, threading the latest accumulator definition between copies.
///
/// Returns replacement statements and a map from original accumulators to their final bindings.
/// A zero-lane recipe emits nothing and maps each accumulator to itself. Collection sources are
/// copied into each lane's gather expression, with coordinates emitted before the element binding.
/// Each iteration has a fresh direct-local substitution map, but inherits the preceding
/// accumulator map; reversing that lifetime choice would either leak locals between copies or
/// discard the accumulated value. No runtime loop or accumulator merge is synthesized.
fn emit_unrolled_lanes(
    presentation: &mut HirPresentation,
    ready: &ReadyUnroll,
    interner: &mut Interner,
    ids: &mut IdGen,
    index_ty: TypeId,
) -> (Vec<HirStatement>, FxHashMap<DefId, DefId>) {
    let mut acc_current: FxHashMap<DefId, DefId> = ready
        .accumulators
        .keys()
        .copied()
        .map(|def| (def, def))
        .collect();
    let mut out = Vec::new();
    for (lane_index, value) in ready.lanes.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "unroll lane count is bounded by UNROLL_BUDGET"
        )]
        let iter = lane_index as u32;
        ids.begin_unroll_lane(ready.span.start, iter);
        let coordinate_bindings =
            emit_coordinate_bindings(ready, lane_index, interner, ids, &mut out);
        let mut remap = Remap {
            index_def: ready.index_def,
            index_value: *value,
            binding_value: None,
            coordinate_bindings,
            acc_current: acc_current.clone(),
            local_map: FxHashMap::default(),
        };
        if let Some(source) = &ready.tensor_source {
            let mut source = source.clone();
            remap_fresh_expr(&mut source, &remap, ids);
            let binding_def = ids.next_def();
            let index_kind = if ready.coordinate_defs.is_empty() {
                int_literal(*value, ids)
            } else {
                HirExpressionKind::Array(
                    ready.lane_coordinates[lane_index]
                        .iter()
                        .map(|coord| {
                            HirArrayElement::Expr(HirExpression {
                                id: ids.next_hir(),
                                kind: int_literal(*coord, ids),
                                ty: None,
                                span: source.span,
                            })
                        })
                        .collect(),
                )
            };
            let index = HirExpression {
                id: ids.next_hir(),
                kind: index_kind,
                // MIR tensor reads need the scalar coordinate type to construct their list ABI.
                // Keep this generated rank-1 index typed even though its literal child is synthetic.
                ty: ready.coordinate_defs.is_empty().then_some(index_ty),
                span: source.span,
            };
            let element = HirExpression {
                id: ids.next_hir(),
                kind: HirExpressionKind::Index(Box::new(source), Box::new(index)),
                ty: ready.tensor_binding_ty,
                span: ready.body.span,
            };
            let binding = HirLocal {
                def_id: binding_def,
                name: interner.intern(&format!("__unroll_{}", binding_def.0)),
                ty: ready.tensor_binding_ty,
                init: Some(element),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            };
            out.push(HirStatement {
                id: ids.next_hir(),
                kind: HirStatementKind::Local(binding),
                span: ready.body.span,
            });
            remap.binding_value = Some(binding_def);
        }
        let stmts = emit_iteration(
            presentation,
            &ready.body,
            &ready.accumulators,
            &mut remap,
            interner,
            ids,
        );
        acc_current = remap.acc_current;
        out.extend(stmts);
        ids.end_unroll_lane();
    }
    (out, acc_current)
}

/// Append immutable coordinate locals and return original-to-generated binder substitutions.
///
/// Coordinate-free recipes return an empty map. Coordinate recipes must contain the requested
/// lane tuple, in axis order, before this helper is called. These locals give coordinate reads a
/// definition identity even when repeated within an expression; the element gather separately
/// embeds the same coordinate values. Neither local nor literal types are inferred here.
///
/// # Panics
///
/// Panics if coordinates are requested for a lane absent from `ready.lane_coordinates`.
/// Tuple arity is assumed rather than checked: `zip` would silently omit unmatched entries.
fn emit_coordinate_bindings(
    ready: &ReadyUnroll,
    lane_index: usize,
    interner: &mut Interner,
    ids: &mut IdGen,
    out: &mut Vec<HirStatement>,
) -> FxHashMap<DefId, DefId> {
    let mut coordinate_bindings = FxHashMap::default();
    if !ready.coordinate_defs.is_empty() {
        let tuple = &ready.lane_coordinates[lane_index];
        for (def, coord) in ready.coordinate_defs.iter().zip(tuple) {
            let binding_def = ids.next_def();
            let binding = HirLocal {
                def_id: binding_def,
                name: interner.intern(&format!("__unroll_{}", binding_def.0)),
                ty: None,
                init: Some(HirExpression {
                    id: ids.next_hir(),
                    kind: int_literal(*coord, ids),
                    ty: None,
                    span: ready.body.span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            };
            out.push(HirStatement {
                id: ids.next_hir(),
                kind: HirStatementKind::Local(binding),
                span: ready.body.span,
            });
            coordinate_bindings.insert(*def, binding_def);
        }
    }
    coordinate_bindings
}

/// Copy one body, replacing tracked assignments with new immutable locals in evaluation order.
///
/// `remap.acc_current` is updated after each right-hand side is rewritten, so self-references
/// read the preceding binding. Direct local declarations receive new definitions and names;
/// their authored type spelling is copied independently of semantic type information. A body
/// tail becomes a statement because a loop iteration does not contribute a block result.
/// Fresh definition allocation is limited to direct locals and accumulator versions. Declarations
/// inside copied expression subtrees keep their definitions; `FreshRemap` only freshens node IDs.
/// Other presentation witnesses are not duplicated onto generated expression IDs.
fn emit_iteration(
    presentation: &mut HirPresentation,
    body: &HirBlock,
    accumulators: &FxHashMap<DefId, AccInfo>,
    remap: &mut Remap,
    interner: &mut Interner,
    ids: &mut IdGen,
) -> Vec<HirStatement> {
    let mut out = Vec::new();
    for stmt in &body.statements {
        match &stmt.kind {
            HirStatementKind::Expr(expr) => {
                if let HirExpressionKind::Assign(lhs, rhs) = &expr.kind
                    && let HirExpressionKind::Path(acc) = lhs.kind
                    && let Some(info) = accumulators.get(&acc)
                {
                    let mut rhs = rhs.as_ref().clone();
                    // Rewrite before advancing the chain: `acc = f(acc)` reads the old value.
                    remap_fresh_expr(&mut rhs, remap, ids);
                    let new_def = ids.next_def();
                    out.push(ssa_local(new_def, *info, rhs, stmt.span, interner, ids));
                    remap.acc_current.insert(acc, new_def);
                    continue;
                }
                let mut stmt = stmt.clone();
                remap_fresh_stmt(&mut stmt, remap, ids);
                out.push(stmt);
            }
            HirStatementKind::Local(local) => {
                let new_def = ids.next_def();
                remap.local_map.insert(local.def_id, new_def);
                let authored_form = presentation
                    .authored_type_at(&HirTypeSite {
                        owner: HirOwnerRef::Def(local.def_id),
                        slot: HirTypeSlot::Declared,
                    })
                    .cloned();
                let mut local = local.clone();
                local.def_id = new_def;
                local.name = interner.intern(&format!("__unroll_{}", new_def.0));
                local.mutable = false;
                if let Some(init) = &mut local.init {
                    remap_fresh_expr(init, remap, ids);
                }
                if let Some(form) = authored_form {
                    // Authored spelling must follow the new definition independently of its
                    // semantic TypeId. Presentation is only a rewrite carrier here: it never
                    // participates in type or AIR admission decisions.
                    presentation.authored_types.push(HirAuthoredTypeUse {
                        site: HirTypeSite {
                            owner: HirOwnerRef::Def(new_def),
                            slot: HirTypeSlot::Declared,
                        },
                        form,
                    });
                }
                out.push(HirStatement {
                    id: ids.next_hir(),
                    kind: HirStatementKind::Local(local),
                    span: stmt.span,
                });
            }
            _ => {
                let mut stmt = stmt.clone();
                remap_fresh_stmt(&mut stmt, remap, ids);
                out.push(stmt);
            }
        }
    }
    if let Some(expr) = &body.expr {
        let mut expr = expr.clone();
        if let HirExpressionKind::Assign(lhs, rhs) = &expr.kind
            && let HirExpressionKind::Path(acc) = lhs.kind
            && let Some(info) = accumulators.get(&acc)
        {
            let mut rhs = rhs.as_ref().clone();
            remap_fresh_expr(&mut rhs, remap, ids);
            let new_def = ids.next_def();
            out.push(ssa_local(new_def, *info, rhs, expr.span, interner, ids));
            remap.acc_current.insert(acc, new_def);
            return out;
        }
        remap_fresh_expr(&mut expr, remap, ids);
        out.push(HirStatement {
            id: ids.next_hir(),
            kind: HirStatementKind::Expr(*expr),
            span: body.span,
        });
    }
    out
}

/// Build one accumulator version, preferring its declared type to the initializer's type.
///
/// If neither type is present, leave the local untyped rather than inventing an arena entry.
fn ssa_local(
    def_id: DefId,
    info: AccInfo,
    init: HirExpression,
    span: Span,
    interner: &mut Interner,
    ids: &mut IdGen,
) -> HirStatement {
    let name = interner.intern(&format!("__unroll_{}", def_id.0));
    HirStatement {
        id: ids.next_hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: info.ty.or(init.ty),
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    }
}

/// Substitution environment for one emitted lane; all maps use module-local definition IDs.
struct Remap {
    /// Original range-index or element binder, handled before the general definition maps.
    index_def: DefId,
    /// Range value, or flat position used to gather the collection element.
    index_value: i64,
    /// Gathered element local for `ex`; `None` substitutes `index_value` as a literal for `ab`.
    binding_value: Option<DefId>,
    /// Original coordinate binders mapped to this lane's generated coordinate locals.
    coordinate_bindings: FxHashMap<DefId, DefId>,
    /// Latest immutable version of each tracked accumulator, carried into the next lane.
    acc_current: FxHashMap<DefId, DefId>,
    /// Fresh direct body-local definitions, reset for every lane.
    local_map: FxHashMap<DefId, DefId>,
}

impl Remap {
    /// Prefer a lane-local replacement to an accumulator version; `None` keeps the original path.
    fn mapped(&self, def: DefId) -> Option<DefId> {
        self.local_map
            .get(&def)
            .copied()
            .or_else(|| self.acc_current.get(&def).copied())
    }
}

/// Refresh statement/expression IDs in a clone and apply path substitutions without new binders.
fn remap_fresh_stmt(stmt: &mut HirStatement, remap: &Remap, ids: &mut IdGen) {
    stmt.id = ids.next_hir();
    let mut visitor = FreshRemap { remap, ids };
    walk_stmt_mut(&mut visitor, stmt);
}

/// Refresh expression and nested statement IDs while retaining spans and existing type IDs.
fn remap_fresh_expr(expr: &mut HirExpression, remap: &Remap, ids: &mut IdGen) {
    let mut visitor = FreshRemap { remap, ids };
    visitor.visit_expr_mut(expr);
}

/// Mutable visitor for cloned node IDs and coordinate, index, local, and accumulator paths.
///
/// Binder definitions are not freshened by this visitor; direct local declarations are handled
/// by `emit_iteration`. Substituted paths return immediately to avoid remapping them a second time.
/// Coordinate binders take precedence over the iteration binder, then direct-local and accumulator
/// maps are consulted. `HirBlock` source-end anchors and spans are not regenerated by this visitor.
struct FreshRemap<'a> {
    remap: &'a Remap,
    ids: &'a mut IdGen,
}

impl HirVisitorMut for FreshRemap<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        stmt.id = self.ids.next_hir();
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        expr.id = self.ids.next_hir();
        if let HirExpressionKind::Path(def) = expr.kind {
            if let Some(binding) = self.remap.coordinate_bindings.get(&def) {
                expr.kind = HirExpressionKind::Path(*binding);
                return;
            }
            if def == self.remap.index_def {
                if let Some(binding) = self.remap.binding_value {
                    expr.kind = HirExpressionKind::Path(binding);
                } else {
                    expr.kind = int_literal(self.remap.index_value, self.ids);
                }
                return;
            }
            if let Some(mapped) = self.remap.mapped(def) {
                expr.kind = HirExpressionKind::Path(mapped);
                return;
            }
        }
        walk_expr_mut(self, expr);
    }
}

/// Retarget only statements following a successful splice to the last accumulator versions.
fn remap_acc_paths_in_stmts(stmts: &mut [HirStatement], acc_final: &FxHashMap<DefId, DefId>) {
    if acc_final.is_empty() {
        return;
    }
    let mut visitor = AccRemap { acc_final };
    for stmt in stmts {
        walk_stmt_mut(&mut visitor, stmt);
    }
}

/// Retarget a following tail expression without allocating new nodes or changing its types.
fn remap_acc_paths_in_expr(expr: &mut HirExpression, acc_final: &FxHashMap<DefId, DefId>) {
    if acc_final.is_empty() {
        return;
    }
    let mut visitor = AccRemap { acc_final };
    visitor.visit_expr_mut(expr);
}

/// Path-only rewrite for already-live HIR; unlike cloned nodes, these nodes keep their IDs.
///
/// The shared walker reaches both reads and assignment targets. It does not distinguish lvalues:
/// subsequent accumulator updates must follow the same version that later reads observe.
#[cfg(test)]
std::thread_local! {
    pub(super) static ACC_REMAP_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct AccRemap<'a> {
    acc_final: &'a FxHashMap<DefId, DefId>,
}

impl HirVisitorMut for AccRemap<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        #[cfg(test)]
        ACC_REMAP_VISITS.with(|count| count.set(count.get() + 1));
        if let HirExpressionKind::Path(def) = &mut expr.kind
            && let Some(mapped) = self.acc_final.get(def)
        {
            *def = *mapped;
            return;
        }
        walk_expr_mut(self, expr);
    }
}

/// Mark direct accumulator declarations immutable once their loop updates become new bindings.
///
/// Membership, not a changed mapping value, controls freezing: even a zero-lane loop retains
/// an identity entry for each tracked accumulator. Definitions in other blocks are not searched.
fn freeze_accumulators(block: &mut HirBlock, acc_final: &FxHashMap<DefId, DefId>) {
    for stmt in &mut block.statements {
        if let HirStatementKind::Local(local) = &mut stmt.kind
            && acc_final.contains_key(&local.def_id)
        {
            local.mutable = false;
        }
    }
}

/// Encode a signed lane value using HIR's unsigned integer literal payload and unary negation.
///
/// Negative values need an extra untyped inner node with a default span; the caller supplies
/// the outer expression's identity, type, and source span. `unsigned_abs` also handles `i64::MIN`.
fn int_literal(value: i64, ids: &mut IdGen) -> HirExpressionKind {
    if value < 0 {
        HirExpressionKind::Unary(
            HirUnOp::Neg,
            Box::new(HirExpression {
                id: ids.next_hir(),
                kind: HirExpressionKind::Literal(HirLiteral::Int(value.unsigned_abs())),
                ty: None,
                span: Span::default(),
            }),
        )
    } else {
        HirExpressionKind::Literal(HirLiteral::Int(value.unsigned_abs()))
    }
}

/// Construct the shared structured loop refusal; localization is left to diagnostic rendering.
fn decline(span: Span, causa: &str) -> SemanticError {
    SemanticError::from_id(
        radix_diagnostics::DiagnosticId::ForLoopLoop,
        SemanticErrorKind::AirPurityViolation,
        span,
    )
    .with_arg("lane", "air")
    .with_arg("causa", causa)
}

/// Function-wide syntactic evidence for caller-supplied mask operands.
///
/// Tensor parameters absent from the collector's data uses are candidates; this includes unused
/// parameters. When candidates exist, selected reductions must consume a recognized multiplication
/// by a candidate. The analysis checks neither mask values nor general numerical safety.
struct MaskAnalysis {
    /// Candidate parameter IDs after all recognized data uses have been excluded.
    mask_defs: FxHashSet<DefId>,
    /// A fill method, or multiplication with a recognized fill/comparison operand, was seen.
    in_region_mask: bool,
    /// A recognized division lacked a syntactically nonzero literal denominator.
    nan_unsafe: bool,
    /// At least one selected reduction's receiver was not immediately masked through known aliases.
    unmasked_exit: bool,
}

impl MaskAnalysis {
    /// Scan the original function body and classify tensor parameters absent from data uses.
    ///
    /// Unused tensor parameters are candidates too. Masked reductions are checked only after
    /// the full scan, so later data uses can disqualify an earlier candidate.
    fn analyze(
        params: &[HirParam],
        body: &HirBlock,
        types: &TypeTable,
        interner: &Interner,
    ) -> Self {
        let tensor_params: FxHashSet<DefId> = params
            .iter()
            .filter(|param| is_tensor_type(param.ty, types))
            .map(|param| param.def_id)
            .collect();
        let mut analysis = MaskCollector {
            interner,
            tensor_params: tensor_params.clone(),
            aliases: FxHashMap::default(),
            local_inits: FxHashMap::default(),
            fill_defs: FxHashSet::default(),
            data_use: FxHashSet::default(),
            reductions: Vec::new(),
            in_region_mask: false,
            nan_unsafe: false,
        };
        analysis.scan_block(body);
        let mask_defs: FxHashSet<DefId> = tensor_params
            .iter()
            .copied()
            .filter(|def| !analysis.data_use.contains(def))
            .collect();
        let unmasked_exit = !mask_defs.is_empty()
            && analysis.reductions.iter().any(|operand| {
                !is_masked_exit(operand, &mask_defs, &analysis.local_inits, interner)
            });
        Self {
            mask_defs,
            in_region_mask: analysis.in_region_mask,
            nan_unsafe: analysis.nan_unsafe,
            unmasked_exit,
        }
    }

    /// Prioritize construction, then unsafe division, then unmasked selected reductions.
    ///
    /// Without candidate mask parameters, only in-region construction triggers a refusal.
    fn decline(&self) -> Option<&'static str> {
        if self.in_region_mask {
            return Some(REASON_IN_REGION_MASK);
        }
        if self.mask_defs.is_empty() {
            return None;
        }
        if self.nan_unsafe {
            return Some(REASON_NAN_UNSAFE);
        }
        if self.unmasked_exit {
            return Some(REASON_UNMASKED_EXIT);
        }
        None
    }
}

/// Original-body scan that separates candidate mask parameters from recognized data uses.
///
/// Alias and initializer maps are syntactic facts, not a flow-sensitive value analysis. The
/// custom traversal intentionally spells out which operations participate in this policy.
/// Assignments are inspected for uses but never revise initializer/alias facts. Loop sources,
/// unlisted expression variants, and catch bodies are not implicitly traversed by a shared walker.
struct MaskCollector<'a> {
    /// Symbol table for the canonical method spellings inspected by this scan.
    interner: &'a Interner,
    /// Function parameter definitions whose types normalize to tensor carriers.
    tensor_params: FxHashSet<DefId>,
    /// Direct local aliases flattened to their known origin at initialization.
    aliases: FxHashMap<DefId, DefId>,
    /// Initializer clones used to recognize fill and masked-reduction patterns through locals.
    local_inits: FxHashMap<DefId, HirExpression>,
    /// Locals constructed from fill-derived expressions.
    fill_defs: FxHashSet<DefId>,
    /// Tensor parameters excluded from mask candidates by selected data operations.
    data_use: FxHashSet<DefId>,
    /// Receiver expressions of the selected reduction methods, not a list of actual return sites.
    reductions: Vec<HirExpression>,
    /// Sticky evidence of fill/comparison-based mask construction anywhere the scan reaches.
    in_region_mask: bool,
    /// Sticky evidence of selected division by a denominator not recognized as a nonzero literal.
    nan_unsafe: bool,
}

impl MaskCollector<'_> {
    /// Use the flattened alias recorded at local initialization, or keep the original definition.
    fn resolve(&self, def: DefId) -> DefId {
        self.aliases.get(&def).copied().unwrap_or(def)
    }

    /// Mark a direct tensor-parameter path as data; compound expressions are scanned elsewhere.
    fn note_data(&mut self, expr: &HirExpression) {
        if let Some(def) = path_def(expr) {
            let resolved = self.resolve(def);
            if self.tensor_params.contains(&resolved) {
                self.data_use.insert(resolved);
            }
        }
    }

    /// Trace receiver chains and local initializers for fill-derived values, not arbitrary calls.
    fn is_fill_built(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::MethodCall(recv, method, _, _, _) => {
                is_fill_method(self.interner.resolve(*method)) || self.is_fill_built(recv)
            }
            HirExpressionKind::Path(def) => {
                self.fill_defs.contains(def)
                    || self
                        .local_inits
                        .get(def)
                        .is_some_and(|init| self.is_fill_built(init))
            }
            _ => false,
        }
    }

    /// Accumulate facts through statements and the tail in HIR order, without branch merging.
    fn scan_block(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.scan_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            self.scan_expr(expr);
        }
    }

    /// Record initializers and flattened aliases before later uses inspect their definitions.
    ///
    /// A direct alias of a tensor parameter counts as a data use, even if later multiplied.
    fn scan_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.scan_expr(init);
                    self.local_inits.insert(local.def_id, init.clone());
                    if let Some(def) = path_def(init) {
                        let resolved = self.resolve(def);
                        self.aliases.insert(local.def_id, resolved);
                        if self.fill_defs.contains(&def) || self.is_fill_built(init) {
                            self.fill_defs.insert(local.def_id);
                        }
                        if self.tensor_params.contains(&resolved) {
                            self.data_use.insert(resolved);
                        }
                    } else if self.is_fill_built(init) {
                        self.fill_defs.insert(local.def_id);
                    }
                }
            }
            HirStatementKind::Expr(expr) | HirStatementKind::Return(Some(expr)) => {
                self.scan_expr(expr);
            }
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.scan_expr(&clause.cond);
                    self.scan_block(&clause.body);
                }
            }
            _ => {}
        }
    }

    /// Recognize mask-sensitive operations while following only the listed expression containers.
    ///
    /// Multiplication leaves direct tensor operands eligible as masks. Other selected uses mark
    /// them as data; reductions retain their receiver for the later masked-operand check.
    /// Detection is name-based, not receiver-type-based. Tensor parameters have already been
    /// identified from types, but an unrelated receiver using a recognized spelling is still
    /// inspected by these syntactic rules.
    fn scan_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::MethodCall(recv, method, _, args, _) => {
                let name = self.interner.resolve(*method);
                self.scan_expr(recv);
                for arg in args {
                    self.scan_expr(&arg.expr);
                }
                if is_fill_method(name) {
                    self.in_region_mask = true;
                }
                if radix_intrinsics::IntrinsicId::from_canonical_key(name)
                    == Some(radix_intrinsics::IntrinsicId::Multiplied)
                {
                    if let Some(arg) = args.first() {
                        if self.is_fill_built(recv)
                            || self.is_fill_built(&arg.expr)
                            || is_comparison(&arg.expr)
                            || is_comparison(recv)
                        {
                            self.in_region_mask = true;
                        }
                    } else if self.is_fill_built(recv) || is_comparison(recv) {
                        self.in_region_mask = true;
                    }
                } else if radix_intrinsics::IntrinsicId::from_canonical_key(name)
                    == Some(radix_intrinsics::IntrinsicId::Divided)
                {
                    self.note_data(recv);
                    let denom_ok = args
                        .first()
                        .is_some_and(|arg| is_nonzero_literal(&arg.expr));
                    if !denom_ok {
                        self.nan_unsafe = true;
                    }
                } else if is_reduction_method(name) {
                    self.reductions.push(recv.as_ref().clone());
                    self.note_data(recv);
                } else {
                    self.note_data(recv);
                    for arg in args {
                        self.note_data(&arg.expr);
                    }
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => self.scan_binary(*op, lhs, rhs),
            HirExpressionKind::Assign(lhs, rhs) => {
                self.scan_expr(rhs);
                self.note_data(lhs);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                self.scan_expr(cond);
                self.scan_block(then_block);
                if let Some(else_block) = else_block {
                    self.scan_block(else_block);
                }
            }
            HirExpressionKind::Block(block) => self.scan_block(block),
            HirExpressionKind::For { body: block, .. } => {
                self.scan_block(block);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.scan_expr(callee);
                for arg in args {
                    self.scan_expr(&arg.expr);
                    self.note_data(&arg.expr);
                }
            }
            HirExpressionKind::Unary(_, operand)
            | HirExpressionKind::Field(operand, _)
            | HirExpressionKind::Comptime(operand) => self.scan_expr(operand),
            HirExpressionKind::Index(operand, index) => {
                self.scan_expr(operand);
                self.scan_expr(index);
            }
            // WHY: `air_purity` descends through casts and conversions, so a
            // `divisa` or fill hidden under one still reaches the lane.
            HirExpressionKind::Ascribe { source, .. } => self.scan_expr(source),
            HirExpressionKind::Conversion {
                source, recovery, ..
            }
            | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                source,
                recovery,
                ..
            }) => {
                self.scan_expr(source);
                if let Some(recovery) = recovery {
                    self.scan_expr(recovery);
                }
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                self.scan_expr(call);
                for argument in selected_arguments {
                    self.scan_expr(argument);
                }
            }
            HirExpressionKind::Route {
                opener: Some(opener),
                ..
            } => self.scan_expr(opener),
            _ => {}
        }
    }

    /// Apply the method-call mask rules to binary forms while keeping comparison operands neutral.
    fn scan_binary(&mut self, op: HirBinOp, lhs: &HirExpression, rhs: &HirExpression) {
        self.scan_expr(lhs);
        self.scan_expr(rhs);
        if matches!(
            op,
            HirBinOp::Mul | HirBinOp::Hadamard | HirBinOp::HadamardDiv
        ) {
            if self.is_fill_built(lhs)
                || self.is_fill_built(rhs)
                || is_comparison(lhs)
                || is_comparison(rhs)
            {
                self.in_region_mask = true;
            }
        } else if op == HirBinOp::Div {
            if !is_nonzero_literal(rhs) {
                self.nan_unsafe = true;
            }
            self.note_data(lhs);
            self.note_data(rhs);
        } else if !is_cmp(op) {
            self.note_data(lhs);
            self.note_data(rhs);
        }
    }
}

/// Recognize a selected reduction operand whose immediate multiplication includes a mask path.
///
/// Follows local initializers, method `multiplicata`, and binary multiply-like forms. It does
/// not prove numeric mask contents or propagate a mask through arbitrary arithmetic.
fn is_masked_exit(
    expr: &HirExpression,
    mask_defs: &FxHashSet<DefId>,
    local_inits: &FxHashMap<DefId, HirExpression>,
    interner: &Interner,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def) => local_inits
            .get(def)
            .is_some_and(|init| is_masked_exit(init, mask_defs, local_inits, interner)),
        HirExpressionKind::MethodCall(recv, method, _, args, _)
            if radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(*method))
                == Some(radix_intrinsics::IntrinsicId::Multiplied) =>
        {
            is_mask_ref(recv, mask_defs, local_inits)
                || args
                    .first()
                    .is_some_and(|arg| is_mask_ref(&arg.expr, mask_defs, local_inits))
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                *op,
                HirBinOp::Mul | HirBinOp::Hadamard | HirBinOp::HadamardDiv
            ) =>
        {
            is_mask_ref(lhs, mask_defs, local_inits) || is_mask_ref(rhs, mask_defs, local_inits)
        }
        _ => false,
    }
}

/// Follow only local path aliases to a candidate mask parameter; other expressions are not masks.
fn is_mask_ref(
    expr: &HirExpression,
    mask_defs: &FxHashSet<DefId>,
    local_inits: &FxHashMap<DefId, HirExpression>,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def) => {
            mask_defs.contains(def)
                || local_inits
                    .get(def)
                    .is_some_and(|init| is_mask_ref(init, mask_defs, local_inits))
        }
        _ => false,
    }
}

/// Extract a direct path identity without peeling casts, fields, or other wrappers.
fn path_def(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def) => Some(*def),
        _ => None,
    }
}

/// Spellings treated as mask construction by this structural scan, not a general intrinsic query.
fn is_fill_method(name: &str) -> bool {
    name == "fill"
        || radix_intrinsics::IntrinsicId::from_canonical_key(name)
            == Some(radix_intrinsics::IntrinsicId::Fill)
}

/// Reduction receiver forms on which mask analysis requires an immediately masked operand.
///
/// This selected set is narrower than the tensor intrinsic allowlist.
fn is_reduction_method(name: &str) -> bool {
    matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        Some(
            radix_intrinsics::IntrinsicId::Mean
                | radix_intrinsics::IntrinsicId::Sum
                | radix_intrinsics::IntrinsicId::CrossEntropy
                | radix_intrinsics::IntrinsicId::SumAxis
        )
    )
}

/// Comparisons recognized by both mask-construction and runtime-guard heuristics.
fn is_cmp(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::NotEq
    )
}

/// Recognize a direct binary comparison, without tracing aliases or constant-folding.
fn is_comparison(expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::Binary(op, _, _) if is_cmp(*op))
}

/// Syntactic nonzero-denominator check for integers, floats, and recursive negation.
///
/// This is not a finiteness test: any stored floating value unequal to zero satisfies it.
fn is_nonzero_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity | HirLiteral::NaN) => true,
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => *value != 0.0,
        HirExpressionKind::Literal(HirLiteral::Int(value)) => *value != 0,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => is_nonzero_literal(inner),
        _ => false,
    }
}

/// Search supported body containers for a comparison mixing index-foldable and unknown operands.
///
/// Despite the name, no length method or binding name is inspected. This conservative shape
/// check rejects such range-body guards rather than removing them or synthesizing a mask.
fn has_runtime_len_guard(body: &HirBlock, index_def: DefId) -> bool {
    let mut found = RuntimeLenGuard {
        index_def,
        hit: false,
    };
    found.scan_block(body);
    found.hit
}

/// Read-only syntactic guard search; `hit` remains set once any inspected condition matches.
struct RuntimeLenGuard {
    /// Only path definition considered constant after per-iteration substitution.
    index_def: DefId,
    /// Once found, later traversal cannot clear the refusal evidence.
    hit: bool,
}

impl RuntimeLenGuard {
    /// Inspect expression/return statements and tails, but not local initializers.
    fn scan_block(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            if let HirStatementKind::Expr(expr) | HirStatementKind::Return(Some(expr)) = &stmt.kind
            {
                self.scan_expr(expr);
            }
        }
        if let Some(expr) = &block.expr {
            self.scan_expr(expr);
        }
    }

    /// Search the listed containers for `Si` conditions matching the mixed-foldability heuristic.
    fn scan_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                if is_runtime_len_guard(cond, self.index_def) {
                    self.hit = true;
                }
                self.scan_expr(cond);
                self.scan_block(then_block);
                if let Some(else_block) = else_block {
                    self.scan_block(else_block);
                }
            }
            HirExpressionKind::Block(block) => self.scan_block(block),
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            HirExpressionKind::MethodCall(recv, _, _, args, _) => {
                self.scan_expr(recv);
                for arg in args {
                    self.scan_expr(&arg.expr);
                }
            }
            HirExpressionKind::Unary(_, operand) | HirExpressionKind::Field(operand, _) => {
                self.scan_expr(operand);
            }
            _ => {}
        }
    }
}

/// Treat a comparison as a runtime guard when exactly one side folds after index substitution.
fn is_runtime_len_guard(cond: &HirExpression, index_def: DefId) -> bool {
    match &cond.kind {
        HirExpressionKind::Binary(op, lhs, rhs) if is_cmp(*op) => {
            foldable_after_index(lhs, index_def) != foldable_after_index(rhs, index_def)
        }
        _ => false,
    }
}

/// Accept literals and unary/binary trees whose only paths are the iteration index.
///
/// This classifies syntax without evaluating operators or checking arithmetic failure.
fn foldable_after_index(expr: &HirExpression, index_def: DefId) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Path(def) => *def == index_def,
        HirExpressionKind::Unary(_, inner) => foldable_after_index(inner, index_def),
        HirExpressionKind::Binary(_, lhs, rhs) => {
            foldable_after_index(lhs, index_def) && foldable_after_index(rhs, index_def)
        }
        _ => false,
    }
}

/// Module-local allocation cursors for synthesized node IDs and HIR definition IDs.
///
/// Initialization scans declarations, not external side tables or path references. Allocation
/// saturates rather than returning an exhaustion error, so uniqueness relies on available space.
/// When an unroll lane is active, every minted definition is recorded into the shared
/// [`AirForwardOriginFacts`] table with that lane's loop span and iteration index.
struct IdGen {
    /// Next node identity above the largest item, statement, or expression ID observed.
    next_hir: u32,
    /// Next definition identity, starting no lower than `HIR_SYNTHETIC_DEF_ID_BASE`.
    next_def: u32,
    /// Shared forward-origin table filled while an unroll lane is active.
    origins: Option<Rc<RefCell<AirForwardOriginFacts>>>,
    /// Active unroll lane: `(loop_span_start, iter)`.
    active_unroll: Option<(u32, u32)>,
}

impl IdGen {
    /// Start above observed IDs and at least at the HIR synthetic-definition base.
    ///
    /// Companion definitions have a separate reserved encoding and are excluded from this maximum.
    fn from_module(hir: &HirModule) -> Self {
        let mut census = IdCensus {
            max_hir: 0,
            max_def: 0,
        };
        walk_program(&mut census, hir);
        Self {
            next_hir: census.max_hir.saturating_add(1),
            next_def: census
                .max_def
                .saturating_add(1)
                .max(HIR_SYNTHETIC_DEF_ID_BASE),
            origins: None,
            active_unroll: None,
        }
    }

    /// Attach the shared origins table used while emitting unrolled locals.
    fn with_origins(mut self, origins: Rc<RefCell<AirForwardOriginFacts>>) -> Self {
        self.origins = Some(origins);
        self
    }

    /// Drop the shared origins handle so the caller can unwrap the `Rc`.
    fn clear_origins(&mut self) {
        self.origins = None;
        self.active_unroll = None;
    }

    /// Begin recording synthetic defs as unroll bindings for one lane.
    fn begin_unroll_lane(&mut self, loop_span_start: u32, iter: u32) {
        self.active_unroll = Some((loop_span_start, iter));
    }

    /// Stop recording until the next [`Self::begin_unroll_lane`].
    fn end_unroll_lane(&mut self) {
        self.active_unroll = None;
    }

    /// Consume a node ID; the saturating counter assumes the module never exhausts `u32` space.
    fn next_hir(&mut self) -> HirId {
        let id = self.next_hir;
        self.next_hir = self.next_hir.saturating_add(1);
        HirId(id)
    }

    /// Consume a definition ID under the same available-space assumption as node allocation.
    ///
    /// When an unroll lane is active, the new definition is recorded as an unroll origin.
    fn next_def(&mut self) -> DefId {
        let id = self.next_def;
        self.next_def = self.next_def.saturating_add(1);
        let def = DefId(id);
        if let (Some(origins), Some((loop_span_start, iter))) =
            (self.origins.as_ref(), self.active_unroll)
        {
            origins
                .borrow_mut()
                .record_unroll(def, loop_span_start, iter);
        }
        def
    }
}

/// Maximum observed item/statement/expression ID and non-companion introduced definition ID.
///
/// The shared walker supplies declaration hooks; spans and presentation anchor IDs do not
/// participate in these two allocation namespaces.
struct IdCensus {
    /// Largest observed annotatable-node number, or zero when no node hook was reached.
    max_hir: u32,
    /// Largest observed non-companion declaration number, or zero when none was reached.
    max_def: u32,
}

impl HirVisitor for IdCensus {
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        self.max_hir = self.max_hir.max(item.id.0);
        walk_item(self, item);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.max_hir = self.max_hir.max(stmt.id.0);
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.max_hir = self.max_hir.max(expr.id.0);
        walk_expr(self, expr);
    }

    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        if !def_id.is_companion() {
            self.max_def = self.max_def.max(def_id.0);
        }
    }

    fn visit_block(&mut self, block: &HirBlock) {
        walk_block(self, block);
    }
}

#[cfg(test)]
#[path = "air_unroll_implied_range_test.rs"]
mod implied_range_tests;
