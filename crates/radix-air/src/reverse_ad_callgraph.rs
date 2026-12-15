//! Call-graph construction and bottom-up companion generation for
//! interprocedural reverse-mode AD.
//!
//! When a `@ radix backward`-annotated function calls other pure-AIR functions
//! in the same [`super::AirProgram`], this module:
//!
//! 1. Builds a call DAG over functions reachable from annotated primals.
//! 2. Topologically sorts the DAG (Kahn's algorithm), detecting cycles via
//!    Tarjan's SCC fallback.
//! 3. Allocates companion [`DefId`]s for unannotated callees on demand using
//!    the `0x8000_0000` high-bit scheme.
//! 4. Drives bottom-up companion generation: leaves first, passing a growing
//!    map of callee companion info to each caller's transform.
//!
//! # Companion ABI
//!
//! The backward sub-companion call ABI is:
//!   `callee_vjp(primal_params..., residual, upstream) → (grad_a, grad_b, ...)`
//!
//! The caller destructures the gradient tuple via [`super::AirExpr::Field`] and
//! accumulates each gradient into its cotangent map.

use crate::reverse_ad::{CalleeCompanionInfo, CalleeSavesInfo};
use crate::{AirCompanionLink, AirExpr, AirFunction, AirFunctionId, AirProgram};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Type, TypeTable, companion_abi::gradient_slot_type_existing};

// ── Cycle detection ──────────────────────────────────────────────────────

/// Diagnostics for a detected mutual-recursion cycle in the call graph.
///
/// Each entry pairs a function `DefId` with its source span for actionable
/// diagnostics.
#[derive(Debug, Clone)]
pub struct CallGraphCycleError {
    /// Functions involved in the cycle.
    pub functions: Vec<(DefId, Span)>,
    /// Structured identity of the failure; tests and filters assert on this.
    pub issue: String,
    /// Human-readable diagnostic message.
    pub message: String,
}

// ── Call-graph construction ──────────────────────────────────────────────

/// Build a call graph over AIR-lane functions reachable from
/// `@ radix backward`-annotated entry points.
///
/// # Returns
///
/// - `Ok(ordered)` — topological generation order (leaves first).
/// - `Err(errors)` — one error per strongly connected component.
///
/// # Errors
///
/// Returns one [`CallGraphCycleError`] per strongly connected component found
/// among the reachable AIR-lane functions.
pub fn build_call_graph(
    air_program: &AirProgram,
    backward_def_ids: &[DefId],
) -> Result<Vec<DefId>, Vec<CallGraphCycleError>> {
    // ── 1. Collect all function DefIds in the program ──────────────
    let all_def_ids: Vec<DefId> = air_program.functions.iter().map(|f| f.source).collect();
    let all_set: FxHashMap<DefId, &AirFunction> = air_program
        .functions
        .iter()
        .map(|f| (f.source, f))
        .collect();

    // ── 2. Build adjacency (callee → callers) + in-degree ────────
    // Edge direction: callee → its callers.  This way Kahn's topological
    // sort produces leaf-first order (callees before their callers).
    let mut reverse_edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    let mut cross_package_edges = Vec::new();

    for func in &air_program.functions {
        for binding in &func.body.bindings {
            if let AirExpr::Call { callee, .. } = &binding.expr {
                if all_set.contains_key(callee) {
                    // Edge: callee → caller (reverse).  When a caller is processed,
                    // the callee is a dependency that must be generated first.
                    reverse_edges.entry(*callee).or_default().push(func.source);
                } else {
                    cross_package_edges.push((func.source, *callee, binding.span));
                }
            }
        }
    }

    // ── 3. BFS for forward reachability (caller → callees) ──────
    // Build forward edges for reachability traversal.
    let mut edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    for (&callee, callers) in &reverse_edges {
        for &caller in callers {
            edges.entry(caller).or_default().push(callee);
        }
    }
    let mut reachable: FxHashMap<DefId, bool> = FxHashMap::default();
    let mut queue: Vec<DefId> = backward_def_ids.to_vec();

    for &entry in backward_def_ids {
        if all_set.contains_key(&entry) {
            reachable.insert(entry, true);
        }
    }

    while let Some(current) = queue.pop() {
        if let Some(callees) = edges.get(&current) {
            for &callee in callees {
                if !reachable.contains_key(&callee) && all_set.contains_key(&callee) {
                    reachable.insert(callee, true);
                    queue.push(callee);
                }
            }
        }
    }

    // Calls outside the AIR program matter only when their caller is reachable
    // from a backward entry point; unrelated functions do not participate in
    // this pass.
    if let Some((_, callee, span)) = cross_package_edges
        .into_iter()
        .find(|(caller, _, _)| reachable.contains_key(caller))
    {
        return Err(vec![CallGraphCycleError {
            functions: vec![(callee, span)],
            issue: "air_call_graph_cross_package_edge".to_owned(),
            message: format!(
                "cross-package call to function DefId({}) is not supported in this stage",
                callee.0
            ),
        }]);
    }

    // ── 4. Compute in-degree for reachable functions only ────────
    // Use reverse_edges (callee → callers): in_deg[caller] = count of callees it calls.
    let mut in_deg: FxHashMap<DefId, usize> = FxHashMap::default();
    for &def_id in &all_def_ids {
        if reachable.contains_key(&def_id) {
            in_deg.insert(def_id, 0);
        }
    }
    for (&callee, callers) in &reverse_edges {
        for &caller in callers {
            if reachable.contains_key(&caller) && reachable.contains_key(&callee) {
                *in_deg.entry(caller).or_insert(0) += 1;
            }
        }
    }

    // ── 5. Kahn's topological sort ────────────────────────────────
    let mut generation_order: Vec<DefId> = Vec::new();
    let mut zero_queue: Vec<DefId> = in_deg
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(&id, _)| id)
        .collect();

    while let Some(current) = zero_queue.pop() {
        generation_order.push(current);
        if let Some(callers) = reverse_edges.get(&current) {
            for &caller in callers {
                if let Some(deg) = in_deg.get_mut(&caller) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        zero_queue.push(caller);
                    }
                }
            }
        }
    }

    // ── 6. Cycle detection (Tarjan's SCC fallback) ───────────────
    if generation_order.len() < reachable.len() {
        let (remaining, sccs) = remaining_sccs(&all_def_ids, &reachable, &generation_order, &edges);
        return Err(cycle_errors(air_program, &remaining, &sccs, &edges));
    }

    Ok(generation_order)
}

/// Tarjan's SCC over the reachable functions Kahn's sort left unordered.
///
/// Returns the `remaining` functions (reachable but not generated) and the
/// strongly connected components found among them.
fn remaining_sccs(
    all_def_ids: &[DefId],
    reachable: &FxHashMap<DefId, bool>,
    generation_order: &[DefId],
    edges: &FxHashMap<DefId, Vec<DefId>>,
) -> (Vec<DefId>, Vec<Vec<usize>>) {
    // Tarjan's SCC.
    struct TarjanState {
        index_counter: usize,
        stack: Vec<usize>,
        on_stack: Vec<bool>,
        indexes: Vec<Option<usize>>,
        lowlinks: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    fn strongconnect(
        v: usize,
        remaining: &[DefId],
        edges: &FxHashMap<DefId, Vec<DefId>>,
        index_of: &FxHashMap<DefId, usize>,
        state: &mut TarjanState,
    ) {
        let v_index = state.index_counter;
        state.indexes[v] = Some(v_index);
        state.lowlinks[v] = v_index;
        state.index_counter += 1;
        state.stack.push(v);
        state.on_stack[v] = true;

        let def_id = remaining[v];
        if let Some(callees) = edges.get(&def_id) {
            for &w_def_id in callees {
                if let Some(&w) = index_of.get(&w_def_id) {
                    match state.indexes[w] {
                        None => {
                            strongconnect(w, remaining, edges, index_of, state);
                            state.lowlinks[v] = state.lowlinks[v].min(state.lowlinks[w]);
                        }
                        Some(w_index) if state.on_stack[w] => {
                            state.lowlinks[v] = state.lowlinks[v].min(w_index);
                        }
                        Some(_) => {}
                    }
                }
            }
        }

        if state.lowlinks[v] == v_index {
            let mut scc = Vec::new();
            while let Some(w) = state.stack.pop() {
                state.on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            state.sccs.push(scc);
        }
    }

    // Index generation order for O(1) membership in the cycle-detection
    // branch below (avoids an O(F×G) scan per remaining function).
    let generation_set: FxHashSet<DefId> = generation_order.iter().copied().collect();

    // Remaining functions form one or more cycles.  Run Tarjan's SCC.
    let remaining: Vec<DefId> = all_def_ids
        .iter()
        .copied()
        .filter(|id| reachable.contains_key(id) && !generation_set.contains(id))
        .collect();

    // Build reverse index: DefId → index into remaining.
    let index_of: FxHashMap<DefId, usize> = remaining
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();

    let n = remaining.len();
    let mut state = TarjanState {
        index_counter: 0,
        stack: Vec::new(),
        on_stack: vec![false; n],
        indexes: vec![None; n],
        lowlinks: vec![0; n],
        sccs: Vec::new(),
    };

    for i in 0..n {
        if state.indexes[i].is_none() {
            strongconnect(i, &remaining, edges, &index_of, &mut state);
        }
    }

    (remaining, state.sccs)
}

/// Build a `CallGraphCycleError` for each SCC that is a cycle.
///
/// Every function that had remaining in-degree must be in a cycle; a
/// single-node SCC counts only when it calls itself.
fn cycle_errors(
    air_program: &AirProgram,
    remaining: &[DefId],
    sccs: &[Vec<usize>],
    edges: &FxHashMap<DefId, Vec<DefId>>,
) -> Vec<CallGraphCycleError> {
    let all_set_clone: FxHashMap<DefId, Span> = air_program
        .functions
        .iter()
        .map(|f| (f.source, f.span))
        .collect();

    let mut errors: Vec<CallGraphCycleError> = Vec::new();
    for scc in sccs {
        if scc.len() > 1 || {
            // Check for self-loop: a single-node SCC that calls itself.
            let idx = scc[0];
            let def_id = remaining[idx];
            edges.get(&def_id).is_some_and(|cs| cs.contains(&def_id))
        } {
            let functions: Vec<(DefId, Span)> = scc
                .iter()
                .map(|&idx| {
                    let def_id = remaining[idx];
                    let span = all_set_clone.get(&def_id).copied().unwrap_or_default();
                    (def_id, span)
                })
                .collect();
            let names: Vec<String> = functions
                .iter()
                .map(|(id, _)| format!("DefId({})", id.0))
                .collect();
            errors.push(CallGraphCycleError {
                functions,
                issue: "air_call_graph_cycle".to_owned(),
                message: format!(
                    "mutual recursion cycle detected in call graph: {}",
                    names.join(" → ")
                ),
            });
        }
    }

    if errors.is_empty() {
        // Shouldn't happen: Kahn found fewer than reachable, but no SCCs >1.
        // Include remaining as a defensive error.
        errors.push(CallGraphCycleError {
            functions: remaining
                .iter()
                .map(|&id| (id, all_set_clone.get(&id).copied().unwrap_or_default()))
                .collect(),
            issue: "air_call_graph_unresolved_functions".to_owned(),
            message: "unreachable functions in call graph (possible cycle)".to_owned(),
        });
    }

    errors
}

// ── Companion DefId allocation ──────────────────────────────────────────

/// Monotonic allocator for companion [`DefId`]s used for unannotated callees.
///
/// Uses the same `0x8000_0000` high-bit scheme as
/// [`radix_types::passes::companion_predeclare`].
pub struct CompanionDefIdAllocator {
    next_id: u32,
}

impl CompanionDefIdAllocator {
    /// Create an allocator seeded with the next available index after all
    /// pre-declared companion `DefIds`.
    #[must_use]
    pub fn new(max_predeclared_index: u32) -> Self {
        Self {
            next_id: (max_predeclared_index + 1) | 0x8000_0000,
        }
    }

    /// Allocate a fresh companion `DefId`.
    pub fn allocate(&mut self) -> DefId {
        let id = DefId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        id
    }
}

// ── Driver: bottom-up companion generation ──────────────────────────────

/// Result of bottom-up companion generation.
pub struct GeneratedCompanions {
    /// The companion for each annotated primal, keyed by primal `DefId`.
    pub annotated_companions: Vec<AirFunction>,
    /// Paired `forward_saved(primals...) -> (Y, Saves)` companions for saved-intermediates requests.
    pub forward_saved_companions: Vec<AirFunction>,
    /// Field schemas `(name, type)` for each generated `Saves` nominal struct.
    pub saves_schemas: FxHashMap<DefId, Vec<(Symbol, radix_types::TypeId)>>,
    /// Companions for unannotated callees (generated on demand).
    pub unannotated_companions: Vec<AirFunction>,
    /// Companion info for every callee in the DAG (annotated + unannotated).
    pub callee_info: FxHashMap<DefId, CalleeCompanionInfo>,
    /// Explicit primal ↔ backward links retaining all five companion identity fields.
    ///
    /// Built for annotated primals (and unannotated callees that received a
    /// companion) so later codec work can round-trip without
    /// recovering identity from names or spans.
    pub companion_links: Vec<AirCompanionLink>,
}

/// Generate companions bottom-up over the call DAG.
///
/// Returns companions for annotated primals plus companion info for all
/// callees.  Unannotated callees get companions generated on demand; their
/// companion `DefIds` are allocated via `allocator`.
///
/// # Errors
///
/// Returns the call-graph cycle errors when the reachable graph cannot be
/// ordered for bottom-up generation.
///
/// # Panics
///
/// Panics if the generation order contains a `DefId` not present in
/// `air_program`, which cannot happen for an order produced by
/// [`build_call_graph`].
pub fn generate_companions_bottom_up(
    air_program: &AirProgram,
    backward_def_ids: &[DefId],
    companion_names: &FxHashMap<DefId, Symbol>,
    predeclared_companions: &FxHashMap<DefId, DefId>,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<radix_types::TypeId, radix_types::TypeId>,
    interner: &mut Interner,
) -> Result<GeneratedCompanions, Vec<CallGraphCycleError>> {
    generate_companions_bottom_up_selected(
        air_program,
        backward_def_ids,
        companion_names,
        predeclared_companions,
        names,
        types,
        matmul_transpose_types,
        interner,
        &FxHashMap::default(),
    )
}

/// [`generate_companions_bottom_up`] with an explicit trainable-parameter selection.
///
/// `selected_params` maps an annotated primal to the parameter sources its `wrt` lists,
/// in written order. Such a companion returns one gradient slot per listed parameter in
/// that order, computes no cotangent for an unlisted tensor parameter, and replays no
/// forward binding a live VJP fails to read. A primal absent from the map keeps every
/// differentiable parameter, as the plain entry point does.
///
/// # Errors
///
/// Returns the call-graph cycle errors, and a companion's generation error when a
/// listed parameter is not a tensor parameter of its primal.
///
/// # Panics
///
/// Panics under the same conditions as [`generate_companions_bottom_up`].
#[allow(clippy::too_many_arguments)]
pub fn generate_companions_bottom_up_selected(
    air_program: &AirProgram,
    backward_def_ids: &[DefId],
    companion_names: &FxHashMap<DefId, Symbol>,
    predeclared_companions: &FxHashMap<DefId, DefId>,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<radix_types::TypeId, radix_types::TypeId>,
    interner: &mut Interner,
    selected_params: &FxHashMap<DefId, Vec<DefId>>,
) -> Result<GeneratedCompanions, Vec<CallGraphCycleError>> {
    generate_companions_bottom_up_with_saved(
        air_program,
        backward_def_ids,
        companion_names,
        predeclared_companions,
        names,
        types,
        matmul_transpose_types,
        interner,
        selected_params,
        &FxHashMap::default(),
    )
}

/// [`generate_companions_bottom_up_selected`] with staged `forward_saved` + `Saves` requests.
///
/// # Errors
///
/// Returns the call-graph cycle errors or companion generation errors.
///
/// # Panics
///
/// Panics under the same conditions as [`generate_companions_bottom_up`].
#[allow(clippy::too_many_arguments)]
pub fn generate_companions_bottom_up_with_saved(
    air_program: &AirProgram,
    backward_def_ids: &[DefId],
    companion_names: &FxHashMap<DefId, Symbol>,
    predeclared_companions: &FxHashMap<DefId, DefId>,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<radix_types::TypeId, radix_types::TypeId>,
    interner: &mut Interner,
    selected_params: &FxHashMap<DefId, Vec<DefId>>,
    saved_requests: &FxHashMap<DefId, crate::reverse_ad::SavedCompanionSpec>,
) -> Result<GeneratedCompanions, Vec<CallGraphCycleError>> {
    generate_companions_bottom_up_with_record_selections(
        air_program,
        backward_def_ids,
        companion_names,
        predeclared_companions,
        names,
        types,
        matmul_transpose_types,
        interner,
        selected_params,
        saved_requests,
        &FxHashMap::default(),
    )
}

/// Generate companions with explicit record leaf selections for annotated primals.
///
/// The caller must intern each selected record's gradient type and result tuple before
/// generation. Unmentioned records retain the default all-floating-leaf selection.
/// Record selections cannot be combined with an explicit tensor-parameter selection.
/// The selected projection is retained in `callee_info`, so consumers can derive the
/// same `GradientPlan` as the transform. A differentiated caller of a selected
/// companion is refused until leaf selections propagate through call edges.
///
/// # Errors
/// Refuses unknown primals, invalid paths, incompatible selections, and generation errors.
///
/// # Panics
/// Panics under the same conditions as [`generate_companions_bottom_up`].
#[allow(clippy::too_many_arguments)]
pub fn generate_companions_bottom_up_with_record_selections(
    air_program: &AirProgram,
    backward_def_ids: &[DefId],
    companion_names: &FxHashMap<DefId, Symbol>,
    predeclared_companions: &FxHashMap<DefId, DefId>,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<radix_types::TypeId, radix_types::TypeId>,
    interner: &mut Interner,
    selected_params: &FxHashMap<DefId, Vec<DefId>>,
    saved_requests: &FxHashMap<DefId, crate::reverse_ad::SavedCompanionSpec>,
    record_selections: &FxHashMap<DefId, Vec<radix_types::record_projection::FieldPath>>,
) -> Result<GeneratedCompanions, Vec<CallGraphCycleError>> {
    let generation_order = build_call_graph(air_program, backward_def_ids)?;
    for def_id in record_selections.keys() {
        if !backward_def_ids.contains(def_id)
            || !generation_order.contains(def_id)
            || selected_params.contains_key(def_id)
        {
            return Err(vec![CallGraphCycleError {
                functions: vec![],
                issue: "air_call_graph_record_selection_invalid".to_owned(),
                message: format!(
                    "record selection for DefId({}) is not an independently selected annotated primal",
                    def_id.0
                ),
            }]);
        }
    }

    // Index functions by DefId and annotated primals as a set: without these,
    // the generation loop below degrades to O(F×G) and O(F×B) scans (F =
    // functions, G = generation order, B = backward primals).
    let func_map: FxHashMap<DefId, &AirFunction> = air_program
        .functions
        .iter()
        .map(|f| (f.source, f))
        .collect();
    let backward_set: FxHashSet<DefId> = backward_def_ids.iter().copied().collect();
    // A caller may need cotangents for leaves frozen by a callee's independent
    // selection. Until selections are propagated through call edges, refuse
    // such graphs rather than silently discard the caller's gradients.
    for function in &air_program.functions {
        if generation_order.contains(&function.source)
            && function.body.bindings.iter().any(|binding| {
                matches!(&binding.expr, AirExpr::Call { callee, .. } if record_selections.contains_key(callee))
            })
        {
            return Err(vec![CallGraphCycleError {
                functions: vec![(function.source, function.span)],
                issue: "air_call_graph_record_selection_called".to_owned(),
                message: "an explicitly selected record companion cannot be called by another differentiated function".to_owned(),
            }]);
        }
    }

    // Compute max_predeclared_index: the highest low-bits index among
    // pre-declared or existing companion DefIds (see `DefId::companion_index`).
    let max_predeclared_index = predeclared_companions
        .values()
        .chain(backward_def_ids.iter())
        .chain(func_map.keys())
        .filter(|id| id.is_companion())
        .map(|id| id.companion_index())
        .chain(
            predeclared_companions
                .values()
                .map(|id| id.companion_index()),
        )
        .chain(saved_requests.values().flat_map(|spec| {
            [
                spec.forward_saved_def_id.companion_index(),
                spec.saves_def_id.companion_index(),
            ]
        }))
        .max()
        .unwrap_or(0);

    let mut allocator = CompanionDefIdAllocator::new(max_predeclared_index);
    let mut used_companion_names: handroll::FxHashSet<Symbol> = func_map
        .values()
        .map(|function| function.name)
        .chain(companion_names.values().copied())
        .chain(saved_requests.values().map(|spec| spec.forward_saved_name))
        .collect();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();
    let mut annotated_companions: Vec<AirFunction> = Vec::new();
    let mut forward_saved_companions: Vec<AirFunction> = Vec::new();
    let mut saves_schemas: FxHashMap<DefId, Vec<(Symbol, radix_types::TypeId)>> =
        FxHashMap::default();
    let mut unannotated_companions: Vec<AirFunction> = Vec::new();
    let mut companion_links: Vec<AirCompanionLink> = Vec::new();
    // Next free function handle for generated companions (primals keep theirs).
    let mut next_companion_fn_id = air_program
        .functions
        .iter()
        .map(|function| function.id.0)
        .max()
        .map_or(0, |id| id.saturating_add(1));

    for &def_id in &generation_order {
        let primal = func_map
            .get(&def_id)
            .expect("generation order contains unknown DefId");

        // Record slots are part of the shared companion ABI. The AIR transform lays one
        // record parameter's slot out in declaration order, so select exactly one; a second
        // record parameter has no transform support and is refused by name rather than
        // mis-linked at a slot position the companion does not return.
        let record_params: Vec<(usize, &crate::AirParam)> = primal
            .params
            .iter()
            .enumerate()
            .filter(|(_, param)| {
                let (_, payload) = types.peel_access_marker(param.ty);
                matches!(types.get(payload), Type::Record(_))
            })
            .collect();
        if let Some((_, param)) = record_params.get(1) {
            return Err(vec![CallGraphCycleError {
                functions: vec![(def_id, param.span)],
                issue: "air_call_graph_record_gradient_slot_not_yet".to_owned(),
                message: format!(
                    "record gradient slot for parameter DefId({}) is not yet supported: only one record parameter has an AIR transform",
                    param.source.0
                ),
            }]);
        }
        if record_params.is_empty() && record_selections.contains_key(&def_id) {
            return Err(vec![CallGraphCycleError {
                functions: vec![(def_id, primal.span)],
                issue: "air_call_graph_record_selection_invalid".to_owned(),
                message: format!(
                    "record selection for DefId({}) has no record parameter",
                    def_id.0
                ),
            }]);
        }
        let record_param_index = record_params.first().map(|(index, _)| *index);
        let record_projection = match record_params.first() {
            Some((_, param)) => {
                let (_, payload) = types.peel_access_marker(param.ty);
                let schema = match radix_types::record_projection::RecordLeafSchema::extract(
                    param.source,
                    payload,
                    types,
                    interner,
                ) {
                    Ok(schema) => schema,
                    Err(error) => {
                        return Err(vec![CallGraphCycleError {
                            functions: vec![(def_id, param.span)],
                            issue: "air_call_graph_record_gradient_slot_not_yet".to_owned(),
                            message: format!(
                                "record gradient slot for parameter DefId({}) could not be planned: {error:?}",
                                param.source.0
                            ),
                        }]);
                    }
                };
                let selected = match record_selections.get(&def_id) {
                    Some(paths) => schema.select(paths, types),
                    None => match schema.select(&[Vec::new()], types) {
                        Ok(all) => Ok(all),
                        // A record with no floating leaf selects nothing at all.
                        Err(
                            radix_types::record_projection::ProjectionError::NonDifferentiable {
                                ..
                            },
                        ) => schema.select(&[], types),
                        Err(other) => Err(other),
                    },
                };
                match selected {
                    Ok(selected) => Some(selected),
                    Err(error) => {
                        return Err(vec![CallGraphCycleError {
                            functions: vec![(def_id, param.span)],
                            issue: "air_call_graph_record_gradient_slot_not_yet".to_owned(),
                            message: format!(
                                "record gradient slot for parameter DefId({}) could not be selected: {error:?}",
                                param.source.0
                            ),
                        }]);
                    }
                }
            }
            None => None,
        };

        // Determine companion DefId and name.
        let (companion_def_id, companion_name) = if backward_set.contains(&def_id) {
            // Annotated primal: use the pre-declared companion DefId from the
            // caller.  This preserves the identity established by the
            // pre-declaration pass so validation/installation can thread it
            // through.
            let cid = predeclared_companions
                .get(&def_id)
                .copied()
                .unwrap_or_else(|| allocator.allocate());
            let name = companion_names.get(&def_id).copied().unwrap_or(Symbol(0));
            (cid, name)
        } else {
            // Unannotated callee: allocate on demand, skipping any index whose generated name
            // already collides with an existing AIR function or predeclared companion name.
            loop {
                let cid = allocator.allocate();
                let candidate = format!("__backward_callee_{}", cid.companion_index());
                if interner
                    .lookup(&candidate)
                    .is_some_and(|sym| used_companion_names.contains(&sym))
                {
                    continue;
                }
                let name = interner.intern(&candidate);
                used_companion_names.insert(name);
                break (cid, name);
            }
        };

        // Set only when this def was generated in staged saved form; consumed
        // by the callee-info registration below.
        let mut forward_saved_pair_ret: Option<radix_types::TypeId> = None;
        let companion = if let Some(&saved_spec) = saved_requests.get(&def_id) {
            let pair_res = match selected_params
                .get(&def_id)
                .filter(|selected| !selected.is_empty())
            {
                Some(selected) => super::reverse_ad::transform_reverse_ad_saved_selected_ordered(
                    primal,
                    names,
                    types,
                    matmul_transpose_types,
                    companion_def_id,
                    companion_name,
                    &callee_companions,
                    &func_map,
                    selected,
                    None,
                    saved_spec,
                    interner,
                ),
                None => super::reverse_ad::transform_reverse_ad_saved_with_combines_and_record(
                    primal,
                    names,
                    types,
                    matmul_transpose_types,
                    companion_def_id,
                    companion_name,
                    &callee_companions,
                    &func_map,
                    record_projection.as_ref(),
                    saved_spec,
                    interner,
                ),
            };
            let mut pair = pair_res.map_err(|errors| {
                let issue = errors
                    .first()
                    .map_or("air_call_graph_companion_generation_failed", |e| e.issue())
                    .to_owned();
                let messages: Vec<String> = errors.iter().map(|e| format!("{e:?}")).collect();
                vec![CallGraphCycleError {
                    functions: vec![(def_id, primal.span)],
                    issue,
                    message: format!(
                        "saved companion generation failed for DefId({}): {}",
                        def_id.0,
                        messages.join("; ")
                    ),
                }]
            })?;
            // Recorded for the callee-info registration below: callers
            // materialize this exact `(Y, Saves)` identity instead of
            // re-deriving a tuple whose element spellings may differ.
            pair.forward_saved.id = AirFunctionId(next_companion_fn_id);
            next_companion_fn_id = next_companion_fn_id.saturating_add(1);
            forward_saved_pair_ret = Some(pair.forward_saved.return_ty);
            forward_saved_companions.push(pair.forward_saved);
            saves_schemas.insert(pair.saves_def_id, pair.saves_fields);
            pair.backward
        } else {
            let generate =
                |primal: &AirFunction,
                 names: &mut crate::AirNameAllocator,
                 callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>| {
                    match selected_params
                        .get(&def_id)
                        .filter(|selected| !selected.is_empty())
                    {
                        Some(selected) => super::reverse_ad::transform_reverse_ad_selected_ordered(
                            primal,
                            names,
                            types,
                            matmul_transpose_types,
                            companion_def_id,
                            companion_name,
                            callee_companions,
                            // ARC-5: `func_map` covers every in-program function, so it also
                            // serves as the `cumulata` combine-primal map (the scan adjoint
                            // replays the combine body per element).
                            &func_map,
                            selected,
                            None,
                        ),
                        None => super::reverse_ad::transform_reverse_ad_with_combines_and_record(
                            primal,
                            names,
                            types,
                            matmul_transpose_types,
                            companion_def_id,
                            companion_name,
                            callee_companions,
                            // ARC-5: `func_map` covers every in-program function, so it also
                            // serves as the `cumulata` combine-primal map (the scan adjoint
                            // replays the combine body per element).
                            &func_map,
                            record_projection.as_ref(),
                        ),
                    }
                };
            generate(primal, names, &callee_companions).map_err(|errors| {
                let issue = errors
                    .first()
                    .map_or("air_call_graph_companion_generation_failed", |e| e.issue())
                    .to_owned();
                let messages: Vec<String> = errors.iter().map(|e| format!("{e:?}")).collect();
                vec![CallGraphCycleError {
                    functions: vec![(def_id, primal.span)],
                    issue,
                    message: format!(
                        "companion generation failed for DefId({}): {}",
                        def_id.0,
                        messages.join("; ")
                    ),
                }]
            })?
        };

        // Register companion info.
        // F-088: param_count is the number of gradient slots, laid out by the
        // same shared companion-ABI plan the semantic signature uses, so a
        // record parameter contributes its record slot after the tensor
        // slots exactly as the AIR transform's tuple does. A refused plan
        // contributes no slot rather than shifting later positions.
        let selected_param_indices = selected_params.get(&def_id).map(|sources| {
            sources
                .iter()
                .filter_map(|src| primal.params.iter().position(|p| p.source == *src))
                .collect::<Vec<usize>>()
        });
        let param_count = if let Some(indices) = &selected_param_indices {
            indices.len()
        } else {
            primal
                .params
                .iter()
                .enumerate()
                .filter(|(index, p)| {
                    record_projection.is_some() && record_param_index == Some(*index)
                        || gradient_slot_type_existing(p.ty, types, interner)
                            .is_ok_and(|slot| slot.is_some())
                })
                .count()
        };
        // A staged saved callee's backward companion takes its nominal `Saves`
        // bundle before the upstream cotangent; record what callers need to
        // supply it. The bundle type was pre-interned for every saved primal
        // before generation, so its absence here is a contract failure.
        let saves = match (saved_requests.get(&def_id), forward_saved_pair_ret) {
            (Some(spec), Some(pair_ty)) => {
                let saves_ty = types
                    .find_struct(spec.saves_def_id)
                    .ok_or_else(|| CallGraphCycleError {
                        functions: vec![(def_id, primal.span)],
                        issue: "air_call_graph_saves_type_absent".to_owned(),
                        message: format!(
                            "no interned nominal struct type for saves DefId({})",
                            spec.saves_def_id.0
                        ),
                    })
                    .map_err(|error| vec![error])?;
                Some(CalleeSavesInfo {
                    saves_ty,
                    forward_saved_def_id: spec.forward_saved_def_id,
                    pair_ty,
                })
            }
            (Some(spec), None) => {
                return Err(vec![CallGraphCycleError {
                    functions: vec![(def_id, primal.span)],
                    issue: "air_call_graph_saved_pair_absent".to_owned(),
                    message: format!(
                        "saved request for DefId({}) names forward_saved {:?} but no saved pair was generated",
                        def_id.0, spec.forward_saved_name
                    ),
                }]);
            }
            (None, _) => None,
        };
        callee_companions.insert(
            def_id,
            CalleeCompanionInfo {
                companion_def_id,
                func_sig_ret: companion.return_ty,
                param_count,
                record_projection: if selected_param_indices.is_some() {
                    None
                } else {
                    record_param_index.zip(record_projection.clone())
                },
                selected_param_indices,
                saves,
            },
        );

        // Assign a distinct AirFunctionId so companion links resolve by handle.
        let mut companion = companion;
        companion.id = AirFunctionId(next_companion_fn_id);
        next_companion_fn_id = next_companion_fn_id.saturating_add(1);

        // Retain the five companion identity fields. Explicit `wrt` resolves
        // selected DefIds to primal parameter value IDs (written order);
        // inferred walks differentiable params in declaration order by value
        // handle so duplicate fixture DefIds cannot collapse the list. Device
        // residency is filled by the driver when it has HIR kernel facts;
        // callgraph defaults to host (`false`).
        let link = match selected_params.get(&def_id) {
            Some(selected) if !selected.is_empty() => {
                AirCompanionLink::from_selected_params(primal, &companion, selected, true, false)
            }
            _ => {
                let wrt: Vec<crate::AirValueId> = primal
                    .params
                    .iter()
                    .enumerate()
                    .filter(|(index, param)| {
                        record_projection.is_some() && record_param_index == Some(*index)
                            || gradient_slot_type_existing(param.ty, types, interner)
                                .is_ok_and(|slot| slot.is_some())
                    })
                    .map(|(_, param)| param.value)
                    .collect();
                AirCompanionLink {
                    primal: primal.id,
                    backward: companion.id,
                    wrt,
                    explicit_wrt: false,
                    device: false,
                }
            }
        };
        companion_links.push(link);

        if backward_set.contains(&def_id) {
            annotated_companions.push(companion);
        } else {
            unannotated_companions.push(companion);
        }
    }

    Ok(GeneratedCompanions {
        annotated_companions,
        forward_saved_companions,
        saves_schemas,
        unannotated_companions,
        callee_info: callee_companions,
        companion_links,
    })
}
