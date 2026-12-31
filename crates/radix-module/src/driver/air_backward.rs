//! AIR reverse-derivative bundles: preparing AIR replacements and companions before HIR-to-MIR
//! lowering, then installing, rewriting, instantiating and finalizing them in the lowered program.

use super::{
    AnalyzedModule, DiagnosticArg, FreshMirFunctionIds, RadixLane, SpannedCodegenError,
    air_mir_from_analysis_with_imports, generate_air_lane_backward_with_companion, replace_air_lane_mir,
};
use crate::semantic::{Primitive, Type};

#[cfg(test)]
#[cfg(feature = "device")]
#[path = "air_backward_test.rs"]
mod tests;

/// AIR replacements and reverse-derivative inputs prepared before HIR-to-MIR lowering.
///
/// [`prepare_air_backward_bundle`] extends the analyzed type arena before the
/// HIR lowerer clones it. [`apply_air_backward_bundle`] then installs functions
/// and companion relations into the lowered program and revalidates it. The
/// bundle, analyzed carrier, and lowering result must come from the same run;
/// type IDs and source definitions are not portable between unrelated bundles.
#[cfg(feature = "device")]
pub struct AirBackwardBundle {
    /// AIR-derived MIR functions to replace by source definition or append.
    /// This bare program is validated in the destination context at installation.
    pub air_mir: crate::mir::MirProgram,
    /// Concrete definitions whose indexed-scatter bodies require AIR before MIR traversal.
    pub forward_sources: handroll::FxHashSet<crate::hir::DefId>,
    /// Validated AIR primals and callees used for bottom-up companion generation.
    pub air_program: crate::air::AirProgram,
    /// Global `(operand_ty → transposed_ty)` map for `MatMul` VJP operand
    /// types, merged from every AIR function (annotated primals + unannotated
    /// callees). Keys and values belong to the AIR program's analyzed type arena.
    /// The reverse-AD transform uses direct lookup rather than scanning that
    /// arena; empty means no transpose types were required during preparation.
    pub matmul_transpose_types: handroll::FxHashMap<crate::semantic::TypeId, crate::semantic::TypeId>,
}

#[cfg(feature = "device")]
impl AirBackwardBundle {
    /// Bridge-produced bodies in the same source-identity and type arenas as the analysis.
    #[must_use]
    pub fn forward_bodies(&self) -> std::sync::Arc<handroll::FxHashMap<crate::hir::DefId, crate::mir::MirFunction>> {
        std::sync::Arc::new(
            self.air_mir
                .functions
                .iter()
                .filter_map(|f| {
                    f.source
                        .filter(|source| self.forward_sources.contains(source))
                        .map(|source| (source, f.clone()))
                })
                .collect(),
        )
    }
}

pub(super) struct AirForwardSavedInfo {
    pub(super) companion_def_id: crate::hir::DefId,
    pub(super) companion_name: crate::lexer::Symbol,
    pub(super) saves_def_id: crate::hir::DefId,
}

/// Backward-annotated primal metadata derived live from the analyzed unit at
/// the phase that needs it (pre-interning in [`prepare_air_backward_bundle`],
/// companion installation in [`apply_air_backward_bundle`]).
#[cfg(feature = "device")]
pub(super) struct AirBackwardPrimal {
    pub(super) primal_def_id: crate::hir::DefId,
    pub(super) companion_def_id: crate::hir::DefId,
    /// Gradient slot types, in selected parameter order.
    pub(super) selected_input_types: Vec<crate::semantic::TypeId>,
    /// Primal types corresponding to the selected gradient slots.
    pub(super) selected_primal_types: Vec<crate::semantic::TypeId>,
    /// `DefIds` of selected differentiable input parameters, in declaration order
    /// or — see `explicit_wrt` — in written `wrt` order.
    pub(super) selected_param_sources: Vec<crate::hir::DefId>,
    pub(super) ret_ty: crate::semantic::TypeId,
    /// Whether the annotation selected parameters with an explicit `wrt`.
    ///
    /// Only then do unselected parameters lose their cotangent and unreplayed
    /// forward bindings get pruned; an unselected primal keeps its full companion.
    pub(super) explicit_wrt: bool,
    /// Annotated companion name from @ radix backward "name".
    pub(super) companion_name: crate::lexer::Symbol,
    /// Paired `forward_saved` + nominal `Saves` info when requested.
    pub(super) forward_saved: Option<AirForwardSavedInfo>,
    /// Whether the primal's HIR marks it as a device kernel. Its companion
    /// must join the same device program rather than execute as a host helper.
    pub(super) device_resident: bool,
}

/// Derive top-level backward-primal metadata from HIR and the lowered AIR program.
///
/// Requires an AIR function, a HIR return type, and differentiable parameters.
/// Empty means no annotated function passed those filters; selection alone does
/// not prove the derivative's shape or result contract.
#[cfg(feature = "device")]
pub(super) fn backward_primal_metadata(
    analysis: &AnalyzedModule,
    air_program: &crate::air::AirProgram,
) -> Result<Vec<AirBackwardPrimal>, SpannedCodegenError> {
    use crate::hir::HirItemKind;

    let mut primals = Vec::new();

    // Build a lookup from DefId to AirFunction from the already-lowered AIR.
    let air_functions: handroll::FxHashMap<crate::hir::DefId, &crate::air::AirFunction> = air_program
        .functions
        .iter()
        .map(|f| (f.source, f))
        .collect();

    for (primal_def_id, backward) in analysis.radix_lanes.iter_backward() {
        // The primal must have an AIR-lowered function (generic declarations
        // that never specialized have none).
        if !air_functions.contains_key(&primal_def_id) {
            continue;
        }

        // Get the HIR function for this backward-annotated def.
        let hir_function = analysis
            .hir
            .items
            .iter()
            .find(|item| item.def_id == primal_def_id)
            .and_then(|item| match &item.kind {
                HirItemKind::Function(f) => Some(f),
                _ => None,
            });

        let Some(hir_function) = hir_function else {
            continue;
        };

        // Companion relation metadata needs a return type and selected inputs;
        // the shared ABI predicate below chooses differentiable parameters.
        let Some(ret_ty) = hir_function.ret_ty else {
            continue;
        };
        if hir_function.params.is_empty() {
            continue;
        }

        // Collect differentiable params dynamically. The plan is the shared
        // companion-ABI `gradient_slot`, the one the semantic signature and
        // the AIR transform lay gradient slots out with, so a record
        // parameter's slot type is its planned `gradient_type`. A refused
        // plan (e.g. a sparse record leaf) contributes no slot.
        let mut selected_input_types = Vec::new();
        let mut selected_primal_types = Vec::new();
        let mut selected_param_sources = Vec::new();
        for param in &hir_function.params {
            let slot = crate::semantic::companion_abi::gradient_slot_type_existing(
                param.ty,
                &analysis.types,
                &analysis.interner,
            );
            match slot {
                Ok(Some(slot_ty)) => {
                    selected_input_types.push(slot_ty);
                    selected_primal_types.push(param.ty);
                    selected_param_sources.push(param.def_id);
                }
                Ok(None) => {}
                Err(radix_types::record_projection::ProjectionError::SparseGradientUnsettled { .. }) => {
                    return Err(SpannedCodegenError {
                        message: format!(
                            "PKG001:record_gradient_sparse_unsettled: record gradient slot for parameter DefId({}) has a sparse leaf, whose gradient shape is unsettled",
                            param.def_id.0
                        ),
                        args: vec![DiagnosticArg::new("issue", "record_gradient_sparse_unsettled")],
                        span: Some(param.span),
                    });
                }
                Err(_) => {}
            }
        }
        // An explicit `wrt` narrows the slots to the parameters it names and returns
        // them in written order. Names without a planned gradient were rejected by
        // the semantic `wrt` check and contribute no slot here.
        if let Some(selected) = &backward.selected_params {
            selected_input_types.clear();
            selected_primal_types.clear();
            selected_param_sources.clear();
            for &name in selected {
                let Some(param) = hir_function.params.iter().find(|param| param.name == name) else {
                    continue;
                };
                if let Ok(Some(slot_ty)) = crate::semantic::companion_abi::gradient_slot_type_existing(
                    param.ty,
                    &analysis.types,
                    &analysis.interner,
                ) {
                    selected_input_types.push(slot_ty);
                    selected_primal_types.push(param.ty);
                    selected_param_sources.push(param.def_id);
                }
            }
        }
        if selected_input_types.is_empty() {
            continue;
        }

        primals.push(AirBackwardPrimal {
            primal_def_id,
            companion_def_id: backward.companion_def_id,
            selected_input_types,
            selected_primal_types,
            selected_param_sources,
            explicit_wrt: backward.selected_params.is_some(),
            ret_ty,
            companion_name: backward.companion_name,
            forward_saved: backward
                .forward_saved
                .as_ref()
                .map(|saved| AirForwardSavedInfo {
                    companion_def_id: saved.companion_def_id,
                    companion_name: saved.companion_name,
                    saves_def_id: saved.saves_def_id,
                }),
            device_resident: hir_function.is_kernel,
        });
    }

    Ok(primals)
}

/// A forward indexed scatter has no ordinary HIR-to-MIR implementation. Other
/// forward-only AIR annotations retain their existing MIR path; they need not
/// belong to the smaller AIR bridge subset just to use ordinary MIR.
#[cfg(feature = "device")]
fn indexed_scatter_forward_sources(analysis: &AnalyzedModule) -> handroll::FxHashSet<crate::hir::DefId> {
    use crate::hir::visit::{HirVisitor, walk_expr};
    use crate::hir::{HirExpression, HirExpressionKind, HirItemKind};

    struct ScatterFinder<'a> {
        analysis: &'a AnalyzedModule,
        found: bool,
    }
    impl HirVisitor for ScatterFinder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(receiver, name, ..) = &expr.kind
                && self.analysis.interner.resolve(*name) == "scatter"
                && receiver
                    .ty
                    .is_some_and(|ty| crate::semantic::tensor_type_directed::is_tensor_type(ty, &self.analysis.types))
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = ScatterFinder { analysis, found: false };
    let mut sources = handroll::FxHashSet::default();
    for item in &analysis.hir.items {
        finder.found = false;
        if analysis.radix_lanes.lane_for(item.def_id) == Some(RadixLane::Air)
            && let HirItemKind::Function(function) = &item.kind
            && function.type_params.is_empty()
        {
            finder.visit_function(function);
            if finder.found {
                sources.insert(item.def_id);
            }
        }
    }
    sources
}

/// Prepare AIR backward companion data *before* HIR→MIR lowering.
///
/// Call this before the HIR lowerer clones `analysis.types`. It interns gradient
/// tuples, transpose types, and intermediate reduced tensor shapes needed by
/// the later immutable reverse-derivative walk. Mutations are not rolled back
/// on failure.
///
/// Returns `None` when no AIR replacement is required or AIR lowering yields no
/// concrete functions. Generic declarations can remain non-executable templates.
/// `Some` must be paired with MIR lowered from this same analysis; skipping a
/// required bundle does not install its forward bodies or derivative companions.
///
/// # Errors
///
/// Returns a [`SpannedCodegenError`] when AIR lowering or backward companion
/// preparation fails.
#[cfg(feature = "device")]
pub fn prepare_air_backward_bundle(
    analysis: &mut AnalyzedModule,
) -> Result<Option<AirBackwardBundle>, SpannedCodegenError> {
    prepare_air_backward_bundle_with_imports(analysis, &[])
}

/// [`prepare_air_backward_bundle`] carrying rehomed imported `RadixLane::Air` callee
/// functions into the unit's AIR program so reverse AD generates sub-companions across packages.
///
/// # Errors
///
/// Returns spanned codegen errors if AIR lowering, AIR structural validation, or AIR-to-MIR
/// forward lowering rejects the unit's local or imported AIR functions.
pub fn prepare_air_backward_bundle_with_imports(
    analysis: &mut AnalyzedModule,
    imported: &[crate::air::ImportedAirFunction],
) -> Result<Option<AirBackwardBundle>, SpannedCodegenError> {
    prepare_air_backward_bundle_with_roots(analysis, imported, &Default::default())
}

/// Prepare AIR bodies for forward callees required by another unit's backward graph.
///
/// # Errors
/// Returns an error if AIR lowering or backward preparation fails.
pub fn prepare_air_backward_bundle_with_roots(
    analysis: &mut AnalyzedModule,
    imported: &[crate::air::ImportedAirFunction],
    roots: &handroll::FxHashSet<crate::hir::DefId>,
) -> Result<Option<AirBackwardBundle>, SpannedCodegenError> {
    let has_air = analysis
        .radix_lanes
        .iter()
        .any(|(_, lane)| lane == RadixLane::Air);

    let has_backward = analysis.radix_lanes.has_backward();

    let mut forward_sources = indexed_scatter_forward_sources(analysis);
    forward_sources.extend(roots.iter().copied());
    if !has_air || (!has_backward && forward_sources.is_empty()) {
        return Ok(None);
    }

    // Forward-only preparation must not impose AIR bridge restrictions on
    // unrelated annotations. Follow referenced definitions, including scan
    // combiners as well as direct callees, from scatter bodies instead.
    let (air_program, air_mir) = if has_backward {
        air_mir_from_analysis_with_imports(analysis, &analysis.hir, imported)?
    } else {
        use crate::hir::visit::{HirVisitor, walk_expr};
        use crate::hir::{HirExpression, HirExpressionKind, HirItemKind};
        struct Calls(handroll::FxHashSet<crate::hir::DefId>);
        impl HirVisitor for Calls {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Path(def) = expr.kind {
                    self.0.insert(def);
                }
                walk_expr(self, expr);
            }
        }
        let mut required = forward_sources.clone();
        loop {
            let mut calls = Calls(required.clone());
            for item in &analysis.hir.items {
                if required.contains(&item.def_id)
                    && let HirItemKind::Function(function) = &item.kind
                {
                    calls.visit_function(function);
                }
            }
            for entry in imported {
                if required.contains(&entry.def_id) {
                    calls.visit_function(&entry.function);
                }
            }
            if calls.0 == required {
                break;
            }
            required = calls.0;
        }
        let mut selected = analysis.hir.clone();
        selected
            .items
            .retain(|item| required.contains(&item.def_id));
        let selected_imports: Vec<_> = imported
            .iter()
            .filter(|entry| required.contains(&entry.def_id))
            .cloned()
            .collect();
        air_mir_from_analysis_with_imports(analysis, &selected, &selected_imports)?
    };
    if air_program.functions.is_empty() {
        // Generic AIR declarations are source/FHIR templates.  The semantic
        // specialization pass only admits concrete, reachable instances, so
        // an annotated template with no concrete call site has no executable
        // backward bundle to prepare.
        return Ok(None);
    }

    if !has_backward {
        return Ok(Some(AirBackwardBundle {
            air_mir,
            air_program,
            forward_sources,
            matmul_transpose_types: Default::default(),
        }));
    }

    let matmul_transpose_types = preintern_air_backward_types(analysis, &air_program)?;

    Ok(Some(AirBackwardBundle {
        air_mir,
        air_program,
        forward_sources,
        matmul_transpose_types,
    }))
}

/// Pre-intern every composite, transpose, broadcast-reduction, mask, and saved-state type
/// that immutable reverse-AD companion generation may look up in `analysis.types`.
fn preintern_air_backward_types(
    analysis: &mut AnalyzedModule,
    air_program: &crate::air::AirProgram,
) -> Result<handroll::FxHashMap<crate::semantic::TypeId, crate::semantic::TypeId>, SpannedCodegenError> {
    // Pre-intern gradient-tuple types for every AIR function so that
    // `transform_reverse_ad` can find them via `find_tuple` when it runs
    // inside `generate_companions_bottom_up` (which receives an immutable
    // `&TypeTable` that cannot intern new tuples itself).
    //
    // Without this, `find_tuple` returns None for interprocedural callees
    // whose parameter-type combinations have never been interned, and the
    // sentinel `TypeId(u32::MAX)` stored in `CalleeCompanionInfo::func_sig_ret`
    // later panics in `walk_block_reverse` when `types.get(sentinel)` is
    // called.
    for function in &air_program.functions {
        let tensor_param_tys: Vec<crate::semantic::TypeId> = function
            .params
            .iter()
            .filter(|p| crate::semantic::tensor_type_directed::is_tensor_type(p.ty, &analysis.types))
            .map(|p| p.ty)
            .collect();
        if !tensor_param_tys.is_empty() {
            analysis.types.tuple(tensor_param_tys);
        }
    }

    // Pre-intern transposed tensor types for MatMul operands across ALL
    // functions (annotated primals + unannotated callees) so the reverse-AD
    // transform can resolve them during bottom-up companion generation
    // rather than scanning the type table. Covering every function
    // makes MatMul VJP coverage deterministic for unannotated callees that
    // today only succeed when a whole-table scan finds the type by accident.
    // Each function's map merges into one global (operand_ty → transposed_ty)
    // map carried on the bundle; TypeIds are globally interned in the shared
    // TypeTable, so a single keyed map is valid across the whole call DAG.
    let mut matmul_transpose_types: handroll::FxHashMap<crate::semantic::TypeId, crate::semantic::TypeId> =
        handroll::FxHashMap::default();
    for function in &air_program.functions {
        matmul_transpose_types.extend(crate::air::reverse_ad::ensure_matmul_transpose_types(
            function,
            &mut analysis.types,
        ));
        // Pre-intern the intermediate tensor types produced by broadcast
        // cotangent reductions (SumAxis chains and the Fill re-broadcast)
        // for the same reason as the matmul transpose types above: the
        // reverse-AD walk holds only `&TypeTable` and must resolve every
        // intermediate reduced shape already interned. A broadcast-using
        // primal (bias-broadcast body) otherwise hits
        // `reverse_ad_broadcast_reduction_missing_type` during companion
        // generation despite a valid broadcast derivative.
        crate::air::reverse_ad::ensure_broadcast_reduction_types(function, &mut analysis.types);
        // Pre-intern boolean mask tensor types (`tensor<bool, shape>`) for
        // ReLU, Max/Min, and non-sum IndexedScatter VJPs so the immutable
        // reverse-AD walk can resolve every mask binding's type.
        crate::air::reverse_ad::ensure_vjp_mask_types(function, &mut analysis.types);
        // Pre-intern intermediate tensor and mask types for BatchedAttention VJPs.
        crate::air::reverse_ad::ensure_batched_attention_types(function, &mut analysis.types);
    }

    // Tensor constants generated by VJPs lower through flat data and shape
    // lists. Intern those carriers before lowering clones the analysis table;
    // their availability must not depend on lists declared by the source.
    let shape_element = analysis.types.primitive(Primitive::Int);
    analysis.types.array(shape_element);

    // Pre-intern axis-reduced tensor shapes for every interned tensor type so
    // reduction-style VJPs (RmsNorm, Laminatio) resolve their intermediate
    // reduced tensors during the immutable walk: `reduced_tensor_type_after_axis`
    // can only find shapes that are already interned, and a rank-2 `rms_norm`
    // primal otherwise fails companion generation with
    // `reverse_ad_rms_norm_missing_reduced_type` even though the VJP is
    // well-formed. Same invariant as the matmul/broadcast pre-interning above;
    // the cursor runs to a fixpoint over the growing table so reduced shapes
    // of freshly interned shapes are covered too. Rank-1 shapes reduce to the
    // scalar element type, which is always interned, so only rank ≽ 2 needs
    // the pass.
    let mut cursor = 0;
    while cursor < analysis.types.type_count() {
        #[expect(clippy::cast_possible_truncation)]
        let ty = radix_types::TypeId(cursor as u32);
        cursor += 1;
        let Type::Tensor(elem, shape) = analysis.types.get(ty) else {
            continue;
        };
        let (elem, shape) = (*elem, *shape);
        analysis.types.array(elem);
        let dims = match analysis.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) if dims.len() >= 2 => dims.clone(),
            _ => continue,
        };
        for axis in 0..dims.len() {
            let mut reduced = dims.clone();
            reduced.remove(axis);
            let reduced_shape = analysis
                .types
                .intern_index(radix_types::IndexExpr::Tuple(reduced));
            analysis.types.tensor_with_shape(elem, reduced_shape);
        }
    }

    // Pre-intern types needed by the reverse AD transform: the unit type
    // and the gradient tuple for each backward-annotated primal. Empty residuals
    // use the already-interned none primitive. `transform_reverse_ad` runs
    // against `&TypeTable` views that cannot intern, so every shape it may
    // look up must already be in the analyzed table here — lowering then
    // clones this table into its lowering-owned extension arena, keeping the
    // interned shapes visible along the whole lowering path.
    analysis.types.unit();
    for primal in backward_primal_metadata(analysis, air_program)? {
        analysis.types.tuple(primal.selected_input_types.clone());
        if let Some(saved) = &primal.forward_saved {
            let saves_ty = analysis.types.intern(Type::Struct(saved.saves_def_id));
            analysis.types.tuple(vec![primal.ret_ty, saves_ty]);
        }
    }

    Ok(matmul_transpose_types)
}

/// Post-transform AIR graph prepared for inspection or schema-1 document emit.
///
/// Owns the lowered/validated primals, synthesized companion functions, and
/// stamped companion links. Callers may dump or encode without re-running AD.
#[cfg(feature = "device")]
#[doc(hidden)]
pub struct PreparedAirInspection {
    /// Validated primal AIR functions.
    pub primals: crate::air::AirProgram,
    /// Annotated reverse companions.
    pub annotated_companions: Vec<crate::air::AirFunction>,
    /// Forward-saved companions.
    pub forward_saved_companions: Vec<crate::air::AirFunction>,
    /// Unannotated callee companions.
    pub unannotated_companions: Vec<crate::air::AirFunction>,
    /// Explicit primal ↔ backward links with device residency stamped.
    pub companion_links: Vec<crate::air::AirCompanionLink>,
}

#[cfg(feature = "device")]
impl PreparedAirInspection {
    /// Merge primals and all companion functions into one wire program.
    #[must_use]
    pub fn merged_program(&self) -> crate::air::AirProgram {
        let mut program = self.primals.clone();
        program
            .functions
            .extend(self.annotated_companions.iter().cloned());
        program
            .functions
            .extend(self.forward_saved_companions.iter().cloned());
        program
            .functions
            .extend(self.unannotated_companions.iter().cloned());
        program.functions.sort_by_key(|function| function.id.0);
        program
    }
}

/// Lower and validate AIR primal graphs and any synthesized backward companions
/// for inspection or portable emit, without bridging to MIR or executing code.
///
/// # Errors
///
/// Returns a [`SpannedCodegenError`] if AIR lowering, AIR structural validation,
/// or backward companion synthesis fails.
#[cfg(feature = "device")]
#[doc(hidden)]
pub fn prepare_air_for_analysis(analysis: &mut AnalyzedModule) -> Result<PreparedAirInspection, SpannedCodegenError> {
    use handroll::FxHashMap;

    let air_program = crate::air::lower_program_with_origins(
        &analysis.hir,
        &analysis.radix_lanes,
        &analysis.interner,
        &analysis.types,
        &analysis.air_forward_origins,
    )
    .map_err(|errors| super::air_lower_errors_to_spanned(&errors))?;
    crate::air::validate_program(&air_program).map_err(|errors| super::air_validation_errors_to_spanned(&errors))?;

    if air_program.functions.is_empty() || !analysis.radix_lanes.has_backward() {
        return Ok(PreparedAirInspection {
            primals: air_program,
            annotated_companions: Vec::new(),
            forward_saved_companions: Vec::new(),
            unannotated_companions: Vec::new(),
            companion_links: Vec::new(),
        });
    }

    let matmul_transpose_types = preintern_air_backward_types(analysis, &air_program)?;
    let primals = backward_primal_metadata(analysis, &air_program)?;
    if primals.is_empty() {
        return Ok(PreparedAirInspection {
            primals: air_program,
            annotated_companions: Vec::new(),
            forward_saved_companions: Vec::new(),
            unannotated_companions: Vec::new(),
            companion_links: Vec::new(),
        });
    }

    let backward_def_ids: Vec<crate::hir::DefId> = primals.iter().map(|s| s.primal_def_id).collect();
    let companion_names: FxHashMap<crate::hir::DefId, crate::lexer::Symbol> = primals
        .iter()
        .map(|s| (s.primal_def_id, s.companion_name))
        .collect();
    let predeclared_companions: FxHashMap<crate::hir::DefId, crate::hir::DefId> = primals
        .iter()
        .map(|s| (s.primal_def_id, s.companion_def_id))
        .collect();
    let selected_params: FxHashMap<crate::hir::DefId, Vec<crate::hir::DefId>> = primals
        .iter()
        .filter(|primal| primal.explicit_wrt)
        .map(|primal| (primal.primal_def_id, primal.selected_param_sources.clone()))
        .collect();
    let saved_requests: FxHashMap<crate::hir::DefId, crate::air::reverse_ad::SavedCompanionSpec> = primals
        .iter()
        .filter_map(|primal| {
            primal.forward_saved.as_ref().map(|saved| {
                (
                    primal.primal_def_id,
                    crate::air::reverse_ad::SavedCompanionSpec {
                        forward_saved_def_id: saved.companion_def_id,
                        forward_saved_name: saved.companion_name,
                        saves_def_id: saved.saves_def_id,
                    },
                )
            })
        })
        .collect();

    let mut names = crate::air::AirNameAllocator::new();
    let mut generated = crate::air::reverse_ad_callgraph::generate_companions_bottom_up_with_saved(
        &air_program,
        &backward_def_ids,
        &companion_names,
        &predeclared_companions,
        &mut names,
        &analysis.types,
        &matmul_transpose_types,
        &mut analysis.interner,
        &selected_params,
        &saved_requests,
    )
    .map_err(|errors| {
        let messages: Vec<String> = errors.iter().map(|e| e.message.clone()).collect();
        let issue = call_graph_generation_issue(&errors);
        SpannedCodegenError {
            message: format!("call-graph companion generation failed: {}", messages.join("; ")),
            args: vec![DiagnosticArg::new("issue", issue)],
            span: None,
        }
    })?;
    stamp_companion_link_device(&mut generated.companion_links, &primals, &air_program);

    let mut companion_program = crate::air::AirProgram::new();
    companion_program
        .functions
        .extend(generated.annotated_companions.iter().cloned());
    companion_program
        .functions
        .extend(generated.forward_saved_companions.iter().cloned());
    companion_program
        .functions
        .extend(generated.unannotated_companions.iter().cloned());
    crate::air::validate_program(&companion_program)
        .map_err(|errors| super::air_validation_errors_to_spanned(&errors))?;

    Ok(PreparedAirInspection {
        primals: air_program,
        annotated_companions: generated.annotated_companions,
        forward_saved_companions: generated.forward_saved_companions,
        unannotated_companions: generated.unannotated_companions,
        companion_links: generated.companion_links,
    })
}

/// Lower and validate AIR primal graphs and any synthesized backward companions
/// for inspection (`faber debug air`), without bridging to MIR or executing code.
///
/// # Errors
///
/// Returns a [`SpannedCodegenError`] if AIR lowering, AIR structural validation,
/// or backward companion synthesis fails.
#[doc(hidden)]
pub fn dump_air_for_analysis(analysis: &mut AnalyzedModule) -> Result<String, SpannedCodegenError> {
    let prepared = prepare_air_for_analysis(analysis)?;
    let dump = crate::air::AirInspectionDump {
        primals: &prepared.primals.functions,
        annotated_companions: &prepared.annotated_companions,
        forward_saved_companions: &prepared.forward_saved_companions,
        unannotated_companions: &prepared.unannotated_companions,
    };
    Ok(crate::air::dump_inspection(&dump, &analysis.interner))
}

/// Fill the `device` field on companion links from HIR kernel residency.
///
/// Callgraph construction defaults `device` to false; annotated primals carry
/// the authoritative bit on [`AirBackwardPrimal::device_resident`]. Matching is
/// by primal [`AirFunctionId`], never by name or span. Unannotated callees have
/// no `AirBackwardPrimal` entry, so they inherit the bit transitively: a
/// function reached from a device-resident primal joins that primal's device
/// backward pass, so its link carries `device = true`; callees reached only
/// from host primals stay `device = false`.
#[cfg(feature = "device")]
fn stamp_companion_link_device(
    links: &mut [crate::air::AirCompanionLink],
    primals: &[AirBackwardPrimal],
    air_program: &crate::air::AirProgram,
) {
    use handroll::FxHashMap;

    let device_by_fn: FxHashMap<crate::air::AirFunctionId, bool> = primals
        .iter()
        .filter_map(|primal| {
            air_program
                .functions
                .iter()
                .find(|function| function.source == primal.primal_def_id)
                .map(|function| (function.id, primal.device_resident))
        })
        .collect();
    let def_by_fn: FxHashMap<crate::air::AirFunctionId, crate::hir::DefId> = air_program
        .functions
        .iter()
        .map(|function| (function.id, function.source))
        .collect();
    let mut call_edges: FxHashMap<crate::hir::DefId, Vec<crate::hir::DefId>> = FxHashMap::default();
    for function in &air_program.functions {
        collect_air_call_callees(&function.body, function.source, &mut call_edges);
    }
    let mut device_defs: handroll::FxHashSet<crate::hir::DefId> = primals
        .iter()
        .filter(|primal| primal.device_resident)
        .map(|primal| primal.primal_def_id)
        .collect();
    let mut reached: Vec<crate::hir::DefId> = device_defs.iter().copied().collect();
    while let Some(def_id) = reached.pop() {
        let Some(callees) = call_edges.get(&def_id) else {
            continue;
        };
        for &callee in callees {
            if device_defs.insert(callee) {
                reached.push(callee);
            }
        }
    }
    for link in links.iter_mut() {
        if let Some(&device) = device_by_fn.get(&link.primal) {
            link.device = device;
        } else if def_by_fn
            .get(&link.primal)
            .is_some_and(|def_id| device_defs.contains(def_id))
        {
            link.device = true;
        }
    }
}

/// Collect every callee of one AIR body into the caller → callee edge table,
/// descending into nested blocks so calls under `if`/`match`/inner blocks
/// count toward device-residency inheritance.
#[cfg(feature = "device")]
fn collect_air_call_callees(
    block: &crate::air::AirBlock,
    caller: crate::hir::DefId,
    call_edges: &mut handroll::FxHashMap<crate::hir::DefId, Vec<crate::hir::DefId>>,
) {
    use crate::air::AirExpr;

    for binding in &block.bindings {
        match &binding.expr {
            AirExpr::Call { callee, .. } => call_edges.entry(caller).or_default().push(*callee),
            AirExpr::Block(nested) => collect_air_call_callees(nested, caller, call_edges),
            AirExpr::If { then_block, else_block, .. } => {
                collect_air_call_callees(then_block, caller, call_edges);
                if let Some(else_block) = else_block {
                    collect_air_call_callees(else_block, caller, call_edges);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    collect_air_call_callees(&arm.body, caller, call_edges);
                }
            }
            _ => {}
        }
    }
}

/// Keep the record-slot refusal identifiable across the driver boundary.
pub(super) fn call_graph_generation_issue(
    errors: &[crate::air::reverse_ad_callgraph::CallGraphCycleError],
) -> &'static str {
    if errors
        .iter()
        .any(|error| error.issue == "air_call_graph_record_gradient_slot_not_yet")
    {
        "air_call_graph_record_gradient_slot_not_yet"
    } else {
        "air_companion_generation_failed"
    }
}

/// Install AIR replacements and backward companions into a lowered MIR carrier.
///
/// Consume a bundle from [`prepare_air_backward_bundle`] only after
/// `crate::mir::lower_analyzed_unit` has lowered the same prepared analysis.
/// The arenas, source identities, and lane metadata must still agree. This
/// replaces AIR primals, generates companions bottom-up, records lossless
/// primal/companion relations, and finalizes available shape instances.
///
/// Program mutations consume and rebuild the validation token; success returns
/// a validated carrier with updated companion/template side tables, not a bare
/// mutated program. `no_fuse` disables annotated-companion fusion. Companion
/// relation construction currently retains selected-input/output slices for
/// the process lifetime.
///
/// # Errors
///
/// Returns a [`SpannedCodegenError`] for replacement, generation, relation,
/// shape-finalization, ID-exhaustion, or MIR-validation failures. Consumed MIR
/// and bundle state are not returned on error.
#[cfg(feature = "device")]
pub fn apply_air_backward_bundle<'a>(
    lowered: crate::mir::LoweredMirUnit<'a>,
    bundle: AirBackwardBundle,
    analysis: &AnalyzedModule,
    no_fuse: bool,
) -> Result<crate::mir::LoweredMirUnit<'a>, SpannedCodegenError> {
    use handroll::FxHashMap;

    let mut lowered = replace_air_lane_mir(lowered, bundle.air_mir)?;
    if !analysis.radix_lanes.has_backward() {
        return Ok(lowered);
    }
    let mut fresh_ids = FreshMirFunctionIds::after(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .map(|function| function.id),
    );

    // Build maps for bottom-up companion generation from the derived primals.
    let primals = backward_primal_metadata(analysis, &bundle.air_program)?;
    let backward_def_ids: Vec<crate::hir::DefId> = primals.iter().map(|s| s.primal_def_id).collect();

    let companion_names: FxHashMap<crate::hir::DefId, crate::lexer::Symbol> = primals
        .iter()
        .map(|s| (s.primal_def_id, s.companion_name))
        .collect();

    let predeclared_companions: FxHashMap<crate::hir::DefId, crate::hir::DefId> = primals
        .iter()
        .map(|s| (s.primal_def_id, s.companion_def_id))
        .collect();

    // An annotated primal's `wrt` selection reaches its companion in written order.
    let selected_params: FxHashMap<crate::hir::DefId, Vec<crate::hir::DefId>> = primals
        .iter()
        .filter(|primal| primal.explicit_wrt)
        .map(|primal| (primal.primal_def_id, primal.selected_param_sources.clone()))
        .collect();

    let saved_requests: FxHashMap<crate::hir::DefId, crate::air::reverse_ad::SavedCompanionSpec> = primals
        .iter()
        .filter_map(|primal| {
            primal.forward_saved.as_ref().map(|saved| {
                (
                    primal.primal_def_id,
                    crate::air::reverse_ad::SavedCompanionSpec {
                        forward_saved_def_id: saved.companion_def_id,
                        forward_saved_name: saved.companion_name,
                        saves_def_id: saved.saves_def_id,
                    },
                )
            })
        })
        .collect();

    // Run bottom-up companion generation.  This produces companions for all
    // functions in the call DAG (annotated primals + unannotated callees) and
    // a populated callee_info map so Call bindings are resolved.
    let mut names = crate::air::AirNameAllocator::new();
    let generated = crate::air::reverse_ad_callgraph::generate_companions_bottom_up_with_saved(
        &bundle.air_program,
        &backward_def_ids,
        &companion_names,
        &predeclared_companions,
        &mut names,
        lowered.validated.validation().types.as_table(),
        &bundle.matmul_transpose_types,
        &mut lowered.interner,
        &selected_params,
        &saved_requests,
    )
    .map_err(|errors| {
        let messages: Vec<String> = errors.iter().map(|e| e.message.clone()).collect();
        let issue = call_graph_generation_issue(&errors);
        SpannedCodegenError {
            message: format!("call-graph companion generation failed: {}", messages.join("; ")),
            args: vec![DiagnosticArg::new("issue", issue)],
            span: None,
        }
    })?;
    // `generated.companion_links` stays unconsumed here: the carrier retains
    // device residency per annotated primal through its companion relation
    // entries, and link stamping belongs to `prepare_air_for_analysis`, whose
    // retained links the schema-1 codec consumes.

    // Companion generation interns generated names (`__backward_callee_N`, `__save_N`)
    // into `lowered.interner` after `build_lowering_validation` cloned it into
    // the validated context, and synthesizes nominal `Saves` structs. Register
    // those schemas and refresh the interner before MIR validation.
    let (program, mut context) = lowered.validated.into_parts();
    context.interner = crate::mir::MirInterner::Owned(std::sync::Arc::new(lowered.interner.clone()));
    for (&saves_def_id, fields) in &generated.saves_schemas {
        let mut field_map = FxHashMap::default();
        let mut order = Vec::with_capacity(fields.len());
        for &(name, ty) in fields {
            field_map.insert(name, crate::mir::MirType::semantic(ty));
            order.push(name);
        }
        context.struct_fields.insert(saves_def_id, field_map);
        context.struct_field_order.insert(saves_def_id, order);
    }
    lowered.validated = crate::mir::ValidatedMir::new(program, context).map_err(|errors| {
        let messages: Vec<String> = errors.iter().map(|e| e.message.clone()).collect();
        SpannedCodegenError {
            message: format!(
                "MIR validation after backward companion addition failed: {}",
                messages.join("; ")
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                "mir_validation_after_companion_addition_failed",
            )],
            span: None,
        }
    })?;

    // Index annotated companions by primal DefId for primal matching.
    let annotated_by_primal: FxHashMap<crate::hir::DefId, &crate::air::AirFunction> = {
        // Companions use their own DefId as `source`, not the primal's. Build
        // a source-to-companion map once, then resolve each primal by identity.
        let companions_by_source: FxHashMap<crate::hir::DefId, &crate::air::AirFunction> = generated
            .annotated_companions
            .iter()
            .map(|companion| (companion.source, companion))
            .collect();
        let mut map = FxHashMap::default();
        for primal in &primals {
            let companion_def_id = primal.companion_def_id;
            if let Some(&companion) = companions_by_source.get(&companion_def_id) {
                map.insert(primal.primal_def_id, companion);
            }
        }
        map
    };

    // For each annotated primal, run the validation/installation chain using the
    // generated companion and the populated callee_info map.
    for primal in &primals {
        let Some(companion) = annotated_by_primal.get(&primal.primal_def_id) else {
            return Err(SpannedCodegenError {
                message: format!("companion not found for annotated primal DefId({})", primal.primal_def_id.0),
                args: vec![DiagnosticArg::new("issue", "air_companion_missing_for_primal")],
                span: None,
            });
        };
        let companion = (*companion).clone();
        let saves_schema = primal.forward_saved.as_ref().and_then(|saved| {
            generated
                .saves_schemas
                .get(&saved.saves_def_id)
                .map(|fields| (saved.saves_def_id, fields.as_slice()))
        });
        // The returned entry carries the primal-to-companion facts onto
        // the lowered unit (the owned carrier), so the device-program
        // constructor can materialize the companion as device kernels.
        let (next, entry) = generate_air_lane_backward_with_companion(
            primal,
            companion,
            lowered,
            &mut fresh_ids,
            no_fuse,
            saves_schema,
            generated
                .callee_info
                .get(&primal.primal_def_id)
                .and_then(|info| {
                    info.record_projection
                        .as_ref()
                        .map(|(_, projection)| projection)
                }),
        )?;
        lowered = next;
        // Fail-closed carrier insertion: duplicate or
        // contradictory relation rows for one primal are a hard error, never
        // a silent overwrite.
        lowered
            .companions
            .try_insert(entry)
            .map_err(|error| SpannedCodegenError {
                message: format!("companion relation carrier rejected: {error}"),
                args: vec![DiagnosticArg::new("issue", "air_companion_carrier_rejected")],
                span: None,
            })?;
    }

    lowered = install_unannotated_companions(lowered, &generated.forward_saved_companions, &mut fresh_ids)?;
    lowered = install_unannotated_companions(lowered, &generated.unannotated_companions, &mut fresh_ids)?;

    let forward_saved_sources: handroll::FxHashSet<crate::hir::DefId> = primals
        .iter()
        .filter_map(|primal| primal.forward_saved.as_ref().map(|s| s.companion_def_id))
        .collect();
    finalize_air_backward_shapes(lowered, &forward_saved_sources)
}

/// Validate and append generated callee companions with collision-free function IDs.
///
/// Their source definitions already connect interprocedural calls. Patching
/// consumes the prior token and returns only revalidated MIR.
#[cfg(feature = "device")]
pub(super) fn install_unannotated_companions<'a>(
    mut lowered: crate::mir::LoweredMirUnit<'a>,
    companions: &[crate::air::AirFunction],
    fresh_ids: &mut FreshMirFunctionIds,
) -> Result<crate::mir::LoweredMirUnit<'a>, SpannedCodegenError> {
    // Emit unannotated callee companions into the MIR program.  These are
    // companions for functions that are called but not themselves annotated
    // with @ radix backward.  They must be lowered to MIR so the backward
    // sub-companion Call targets are available at link time.
    let mut unannotated_functions = Vec::new();
    for companion in companions {
        let companion_program = crate::air::AirProgram { functions: vec![companion.clone()] };
        crate::air::validate_program(&companion_program).map_err(|errors| {
            let messages: Vec<String> = errors.iter().map(|e| format!("{e:?}")).collect();
            SpannedCodegenError {
                message: format!("unannotated callee companion AIR validation failed: {}", messages.join("; ")),
                args: vec![DiagnosticArg::new("issue", "air_companion_validation_failed")],
                span: None,
            }
        })?;
        let companion_mir = radix_air_bridge::to_mir_program(
            &companion_program,
            &radix_air_bridge::AirToMirContext::with_interner_and_types(
                &lowered.interner,
                lowered.validated.validation().types.as_table(),
            ),
        )
        .map_err(|errors| {
            let messages: Vec<String> = errors.iter().map(|e| format!("{e:?}")).collect();
            SpannedCodegenError {
                message: format!("unannotated callee companion MIR lowering failed: {}", messages.join("; ")),
                args: vec![DiagnosticArg::new("issue", "air_companion_mir_lowering_failed")],
                span: None,
            }
        })?;
        for mut function in companion_mir.functions {
            function.id = fresh_ids.next()?;
            unannotated_functions.push(function);
        }
    }
    lowered = lowered
        .patch_program(|program| {
            program.functions.extend(unannotated_functions);
            Ok::<(), std::convert::Infallible>(())
        })
        .map_err(|error| match error {
            radix_mir::validate::PatchProgramError::Patch(never) => match never {},
            radix_mir::validate::PatchProgramError::Validation(errors) => {
                let messages = errors
                    .iter()
                    .map(|error| error.message.clone())
                    .collect::<Vec<_>>();
                SpannedCodegenError {
                    message: format!(
                        "MIR validation after backward companion addition failed: {}",
                        messages.join("; ")
                    ),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "mir_validation_after_companion_addition_failed",
                    )],
                    span: None,
                }
            }
        })?;
    Ok(lowered)
}

/// Apply concrete shape bindings from existing call-site monomorphizations to
/// AIR-generated backward MIR after the bundle has been installed.
///
/// AIR companions are generated after ordinary HIR-to-MIR monomorphization, so
/// they cannot participate in that earlier pass. Candidate shape tuples come
/// from all existing shape-bearing monomorphizations: each companion is tried
/// against tuples matching its shape-symbol count, and failed instantiations
/// are skipped. Call rewriting then infers actual bindings and requires a
/// corresponding concrete instance. Symbolic templates are retained separately
/// for package linking; executable shape-size survivors fail closed.
#[cfg(feature = "device")]
pub(super) fn finalize_air_backward_shapes<'a>(
    mut lowered: crate::mir::LoweredMirUnit<'a>,
    extra_companion_sources: &handroll::FxHashSet<crate::hir::DefId>,
) -> Result<crate::mir::LoweredMirUnit<'a>, SpannedCodegenError> {
    use crate::mir::MirMonomorphizationKey;
    use crate::mir::generic::MirShapeBindings;

    const UNRESOLVED_SHAPE_SIZE_SURVIVOR: &str = "unresolved shape-size constant survives monomorphization";

    let mut companion_sources = lowered
        .companions
        .iter()
        .map(|entry| entry.companion)
        .collect::<handroll::FxHashSet<_>>();
    companion_sources.extend(extra_companion_sources.iter().copied());
    let mut companion_templates = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter(|function| {
            function
                .source
                .is_some_and(|source| companion_sources.contains(&source))
        })
        .cloned()
        .collect::<Vec<_>>();
    lowered = carry_air_backward_templates(lowered, &companion_templates);
    if companion_templates.is_empty() {
        reject_shape_size_survivors(&lowered.validated.program().functions, UNRESOLVED_SHAPE_SIZE_SURVIVOR)?;
        return Ok(lowered);
    }

    let concrete_shapes = lowered
        .monomorphizations
        .iter()
        .filter(|monomorphization| !monomorphization.key.shape_args.is_empty())
        .map(|monomorphization| monomorphization.key.shape_args.clone())
        .collect::<handroll::FxHashSet<_>>();
    if concrete_shapes.is_empty() {
        // A symbolic companion with no concrete call-site instance is a
        // template, not executable MIR. It stays available for later package
        // linking and is outside the whole-executable-program survivor net.
        return Ok(lowered);
    }

    // Clone the token's table once: AIR shape finalization interns the
    // concrete tuple/index carriers the generated companion instances carry,
    // and that extension must not write the table the current token still
    // validates against. The clone is handed back to the re-validated token
    // as its owned table below, so its lifetime is bounded by the token —
    // no compilation-lifetime leak.
    let mut types =
        radix_types::TypeTable::from_snapshot(lowered.validated.validation().types.snapshot()).map_err(|message| {
            SpannedCodegenError {
                message: format!("MIR type metadata clone failed: {message}"),
                args: vec![DiagnosticArg::new("issue", "mir_type_metadata_clone_failed")],
                span: None,
            }
        })?;
    let mut next_ids = FreshMirFunctionIds::after(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .map(|function| function.id),
    );
    let mut instances = Vec::new();
    let mut monomorphizations = Vec::new();
    let mut instance_ids = handroll::FxHashMap::default();
    let mut instance_return_types = handroll::FxHashMap::default();

    for template in &mut companion_templates {
        let symbols = companion_shape_symbols(&types, template);
        for shape_args in &concrete_shapes {
            if symbols.len() != shape_args.len() {
                continue;
            }
            let bindings = symbols
                .iter()
                .copied()
                .zip(shape_args.iter().copied())
                .collect::<MirShapeBindings>();
            let Some(mut instance) = finalize_air_backward_instance(&mut types, template, &bindings) else {
                continue;
            };
            instance.id = next_ids.next()?;
            let Some(source) = instance.source else {
                return Err(SpannedCodegenError {
                    message: "AIR companion instance has no source identity".to_owned(),
                    args: vec![DiagnosticArg::new("issue", "air_companion_missing_source")],
                    span: None,
                });
            };
            let key = MirMonomorphizationKey {
                source,
                type_args: Vec::new(),
                shape_args: shape_args.clone(),
                policy_args: Vec::new(),
            };
            instance_ids.insert(key.clone(), instance.id);
            instance_return_types.insert(key.clone(), instance.return_ty);
            monomorphizations.push(crate::mir::MirMonomorphization { key, function: instance.id });
            instances.push(instance);
        }
    }

    if instances.is_empty() {
        reject_shape_size_survivors(&lowered.validated.program().functions, UNRESOLVED_SHAPE_SIZE_SURVIVOR)?;
        return Ok(lowered);
    }

    let template_ids = companion_templates
        .iter()
        .map(|function| function.id)
        .collect::<handroll::FxHashSet<_>>();
    let (mut program, validation) = lowered.validated.into_parts();
    rewrite_air_backward_calls(
        &mut program.functions,
        &types,
        &companion_sources,
        &instance_ids,
        &instance_return_types,
    )?;
    program
        .functions
        .retain(|function| !template_ids.contains(&function.id));
    program.functions.extend(instances);
    reject_shape_size_survivors(&program.functions, UNRESOLVED_SHAPE_SIZE_SURVIVOR)?;
    let concrete_validation = validation.with_owned_types(types);
    lowered.validated = crate::mir::ValidatedMir::new(program, concrete_validation).map_err(|errors| {
        let messages = errors
            .iter()
            .map(|error| error.message.clone())
            .collect::<Vec<_>>();
        SpannedCodegenError {
            message: format!(
                "MIR validation after backward shape finalization failed: {}",
                messages.join("; ")
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                "mir_validation_after_shape_finalization_failed",
            )],
            span: errors.first().map(|error| error.span),
        }
    })?;
    lowered.monomorphizations.extend(monomorphizations);
    Ok(lowered)
}

/// Resolve definition-based companion calls to concrete shape instances in place.
///
/// Infers shape bindings from argument types and retypes destination locals or
/// temps so later calls see concrete results. Values are tracked per block.
/// Missing instances, incompatible arguments, and companion `TryCall` forms
/// return errors; partial mutations belong to an unvalidated program only.
#[cfg(feature = "device")]
pub(super) fn rewrite_air_backward_calls(
    functions: &mut [crate::mir::MirFunction],
    types: &crate::semantic::TypeTable,
    companion_sources: &handroll::FxHashSet<crate::hir::DefId>,
    instances: &handroll::FxHashMap<crate::mir::MirMonomorphizationKey, crate::mir::MirFunctionId>,
    instance_return_types: &handroll::FxHashMap<crate::mir::MirMonomorphizationKey, crate::mir::MirType>,
) -> Result<(), SpannedCodegenError> {
    use crate::mir::generic::{MirShapeBindings, bind_generic_type_witness_with_shapes, canonical_index};
    use crate::mir::{
        MirCallee, MirMonomorphizationKey, MirOperand, MirPlaceBase, MirStatementKind, MirTerminatorKind,
    };
    use radix_mir::MirGenericBindings;

    // Shape binding reads slot/value types, not full projection typing or
    // constant inference; an unavailable witness contributes no bindings.
    fn operand_ty(
        locals: &[crate::mir::MirLocal],
        temps: &[crate::mir::MirTemp],
        values: &handroll::FxHashMap<crate::mir::MirValueId, crate::mir::MirType>,
        operand: &MirOperand,
    ) -> Option<crate::mir::MirType> {
        match operand {
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Local(id) => locals
                    .iter()
                    .find(|local| local.id == id)
                    .map(|local| local.ty),
                MirPlaceBase::Temp(id) => temps.iter().find(|temp| temp.id == id).map(|temp| temp.ty),
            },
            MirOperand::Temp(id) => temps.iter().find(|temp| temp.id == *id).map(|temp| temp.ty),
            MirOperand::Value(id) => values.get(id).copied(),
            MirOperand::Constant(_) => None,
        }
    }

    let templates = functions
        .iter()
        .filter_map(|function| function.source.map(|source| (source, function.clone())))
        .filter(|(source, _)| companion_sources.contains(source))
        .collect::<handroll::FxHashMap<_, _>>();

    for function in functions {
        // Operand types are read from the live locals and temps: an earlier
        // companion call in this function has already retyped its destination,
        // and a later call consuming it must bind against that concrete type.
        for block in &mut function.blocks {
            let mut values = handroll::FxHashMap::default();
            for statement in &mut block.statements {
                if let MirStatementKind::Assign { value, .. } = &statement.kind {
                    values.insert(value.id, value.ty);
                }
                let MirStatementKind::Call { destination, callee, args } = &mut statement.kind else {
                    continue;
                };
                let MirCallee::Definition { source, .. } = callee else {
                    continue;
                };
                let Some(template) = templates.get(source) else {
                    continue;
                };
                let mut bindings = MirShapeBindings::default();
                let mut type_bindings = MirGenericBindings::default();
                for (expected, argument) in template.params.iter().zip(args.iter()) {
                    let Some(actual) = operand_ty(&function.locals, &function.temps, &values, argument) else {
                        continue;
                    };
                    if !bind_generic_type_witness_with_shapes(
                        types,
                        expected.ty,
                        actual,
                        &mut type_bindings,
                        &mut bindings,
                    ) {
                        return Err(SpannedCodegenError {
                            message: "call argument type mismatch".to_owned(),
                            args: vec![DiagnosticArg::new("issue", "air_companion_call_argument_type_mismatch")],
                            span: Some(statement.span),
                        });
                    }
                }
                let symbols = companion_shape_symbols(types, template);
                let shape_args = symbols
                    .iter()
                    .filter_map(|symbol| {
                        bindings
                            .get(symbol)
                            .copied()
                            .map(|shape| canonical_index(types, shape))
                    })
                    .collect::<Vec<_>>();
                let key = MirMonomorphizationKey {
                    source: *source,
                    type_args: Vec::new(),
                    shape_args,
                    policy_args: Vec::new(),
                };
                let Some(&target) = instances.get(&key) else {
                    return Err(SpannedCodegenError {
                        message: "generic call signature has unresolved type parameter".to_owned(),
                        args: vec![DiagnosticArg::new("issue", "air_companion_unresolved_type_parameter")],
                        span: Some(statement.span),
                    });
                };
                if let Some(destination) = destination {
                    let Some(&concrete_return) = instance_return_types.get(&key) else {
                        return Err(SpannedCodegenError {
                            message: "generic companion instance is missing".to_owned(),
                            args: vec![DiagnosticArg::new("issue", "air_companion_instance_missing")],
                            span: Some(statement.span),
                        });
                    };
                    match destination.base {
                        MirPlaceBase::Local(id) => {
                            if let Some(local) = function.locals.iter_mut().find(|local| local.id == id) {
                                local.ty = concrete_return;
                            }
                        }
                        MirPlaceBase::Temp(id) => {
                            if let Some(temp) = function.temps.iter_mut().find(|temp| temp.id == id) {
                                temp.ty = concrete_return;
                            }
                        }
                    }
                }
                *callee = MirCallee::Function(target);
            }

            if let MirTerminatorKind::TryCall { callee: MirCallee::Definition { source, .. }, .. } =
                &block.terminator.kind
                && templates.contains_key(source)
            {
                return Err(SpannedCodegenError {
                    message: "generic call signature has unresolved type parameter".to_owned(),
                    args: vec![DiagnosticArg::new("issue", "air_companion_unresolved_type_parameter")],
                    span: Some(block.terminator.span),
                });
            }
        }
    }
    Ok(())
}

/// Retain symbolic companion bodies and ordered shape parameters for package linking.
///
/// Existing generic parameter entries win; templates with no shape symbols
/// need no sidecar row. The standalone program body is not removed here.
#[cfg(feature = "device")]
pub(super) fn carry_air_backward_templates<'a>(
    mut lowered: crate::mir::LoweredMirUnit<'a>,
    templates: &[crate::mir::MirFunction],
) -> crate::mir::LoweredMirUnit<'a> {
    // AIR companions are generated after ordinary unit monomorphization, so
    // the lowerer cannot place them in `generic_templates` itself. Package
    // linking sees only that sidecar when it must instantiate a companion for
    // a caller in another unit. Carry the generated body and its shape-key
    // declaration into the same sidecar before the package merge. The body
    // stays in `program` for the standalone route; package instantiation uses
    // this copy as the template and its canonical key discipline.
    let carried = {
        let types = lowered.validated.validation().types.as_table();
        templates
            .iter()
            .filter_map(|template| {
                let source = template.source?;
                let symbols = companion_shape_symbols(types, template);
                (!symbols.is_empty()).then_some((source, template.clone(), symbols))
            })
            .collect::<Vec<_>>()
    };
    for (source, template, symbols) in carried {
        if lowered
            .generic_params
            .iter()
            .any(|(existing, _)| *existing == source)
        {
            continue;
        }
        lowered.generic_templates.push(template);
        lowered.generic_params.push((
            source,
            symbols
                .into_iter()
                .map(|name| crate::mir::MirGenericParam {
                    name,
                    kind: crate::syntax::GenericParamKind::Size,
                    runtime_witness: None,
                })
                .collect(),
        ));
    }
    lowered
}

/// Collect unique shape symbols in first-encounter order from parameters, then return type.
///
/// Recurses through tensor-like carriers, tuples, affine bases, and divisions.
/// This order defines companion shape-argument keys; it is not alphabetical.
#[cfg(feature = "device")]
pub(super) fn companion_shape_symbols(
    types: &crate::semantic::TypeTable,
    function: &crate::mir::MirFunction,
) -> Vec<crate::lexer::Symbol> {
    fn collect_index(
        types: &crate::semantic::TypeTable,
        index: crate::semantic::IndexId,
        symbols: &mut Vec<crate::lexer::Symbol>,
    ) {
        match types.get_index(index) {
            crate::semantic::IndexExpr::Param(symbol) => {
                if !symbols.contains(symbol) {
                    symbols.push(*symbol);
                }
            }
            crate::semantic::IndexExpr::Tuple(dims) => {
                for dim in dims {
                    collect_index(types, *dim, symbols);
                }
            }
            crate::semantic::IndexExpr::Affine { base, .. } | crate::semantic::IndexExpr::Scale { base, .. } => {
                collect_index(types, *base, symbols)
            }
            crate::semantic::IndexExpr::Add { lhs, rhs } | crate::semantic::IndexExpr::Subtract { lhs, rhs } => {
                collect_index(types, *lhs, symbols);
                collect_index(types, *rhs, symbols);
            }
            crate::semantic::IndexExpr::Divide { numerator, .. } => collect_index(types, *numerator, symbols),
            crate::semantic::IndexExpr::Literal(_)
            | crate::semantic::IndexExpr::Runtime(_)
            | crate::semantic::IndexExpr::LengthRange { .. }
            | crate::semantic::IndexExpr::Infer(_)
            | crate::semantic::IndexExpr::Unspecified => {}
        }
    }

    fn collect_type(
        types: &crate::semantic::TypeTable,
        ty: crate::semantic::TypeId,
        symbols: &mut Vec<crate::lexer::Symbol>,
    ) {
        match types.get(ty) {
            crate::semantic::Type::Tensor(inner, shape)
            | crate::semantic::Type::Vector(inner, shape)
            | crate::semantic::Type::Matrix(inner, shape)
            | crate::semantic::Type::Sparse(inner, shape) => {
                collect_type(types, *inner, symbols);
                collect_index(types, *shape, symbols);
            }
            crate::semantic::Type::Tuple(elements) => {
                for element in elements {
                    collect_type(types, *element, symbols);
                }
            }
            _ => {}
        }
    }

    let mut symbols = Vec::new();
    for param in &function.params {
        collect_type(types, param.ty.semantic_id(), &mut symbols);
    }
    collect_type(types, function.return_ty.semantic_id(), &mut symbols);
    symbols
}

/// Clone a companion template and substitute shape-dependent types and constants.
///
/// Extends `types` as needed and expands deferred vector operations. `None`
/// means instantiation, constant substitution, or vector expansion failed;
/// already-interned types are not rolled back.
#[cfg(feature = "device")]
pub(super) fn finalize_air_backward_instance(
    types: &mut crate::semantic::TypeTable,
    template: &crate::mir::MirFunction,
    bindings: &crate::mir::generic::MirShapeBindings,
) -> Option<crate::mir::MirFunction> {
    use crate::mir::generic::substitute_shape_size_constants;

    let mut function = template.clone();
    let span = function.span;
    for param in &mut function.params {
        param.ty = instantiate_air_backward_type(types, param.ty, bindings, span)?;
    }
    for local in &mut function.locals {
        local.ty = instantiate_air_backward_type(types, local.ty, bindings, span)?;
    }
    for temp in &mut function.temps {
        temp.ty = instantiate_air_backward_type(types, temp.ty, bindings, span)?;
    }
    function.return_ty = instantiate_air_backward_type(types, function.return_ty, bindings, span)?;
    function.error_ty = match function.error_ty {
        Some(ty) => Some(instantiate_air_backward_type(types, ty, bindings, span)?),
        None => None,
    };
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            match &mut statement.kind {
                crate::mir::MirStatementKind::Assign { value, .. } => {
                    value.ty = instantiate_air_backward_type(types, value.ty, bindings, span)?;
                }
                crate::mir::MirStatementKind::RuntimeCall { call, .. } => {
                    call.return_ty = instantiate_air_backward_type(types, call.return_ty, bindings, span)?;
                    if let crate::mir::MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                        conversion.source_ty =
                            instantiate_air_backward_type(types, conversion.source_ty, bindings, span)?;
                        conversion.target_ty =
                            instantiate_air_backward_type(types, conversion.target_ty, bindings, span)?;
                    }
                }
                crate::mir::MirStatementKind::Construct { aggregate, .. } => {
                    aggregate.ty = instantiate_air_backward_type(types, aggregate.ty, bindings, span)?;
                }
                crate::mir::MirStatementKind::Call { .. } => {}
            }
        }
    }
    if !substitute_shape_size_constants(types, &mut function, bindings) {
        return None;
    }
    // The instance is executable: expand its deferred vector ops now, and
    // refuse an instance whose ops cannot expand.
    let mut errors = Vec::new();
    crate::mir::expand_deferred_vector_ops(types, &mut function, &mut errors);
    errors.is_empty().then_some(function)
}

/// Substitute shape bindings, including nested tuple elements, into a MIR type.
///
/// Newly interned types belong to `types`; `None` discards the instantiator's
/// detailed error for this candidate so another shape combination may be tried.
#[cfg(feature = "device")]
pub(super) fn instantiate_air_backward_type(
    types: &mut crate::semantic::TypeTable,
    ty: crate::mir::MirType,
    bindings: &crate::mir::generic::MirShapeBindings,
    span: crate::lexer::Span,
) -> Option<crate::mir::MirType> {
    if let crate::semantic::Type::Tuple(elements) = types.get(ty.semantic_id()).clone() {
        let elements = elements
            .into_iter()
            .map(|element| {
                instantiate_air_backward_type(types, crate::mir::MirType::semantic(element), bindings, span)
                    .map(crate::mir::MirType::semantic_id)
            })
            .collect::<Option<Vec<_>>>()?;
        return Some(crate::mir::MirType::semantic(
            types.intern(crate::semantic::Type::Tuple(elements)),
        ));
    }
    crate::mir::generic::instantiate_generic_type_with_shapes(
        types,
        ty,
        &radix_mir::MirGenericBindings::default(),
        bindings,
        span,
    )
    .ok()
}

/// Refuse the first executable function retaining a symbolic shape-size constant.
#[cfg(feature = "device")]
pub(super) fn reject_shape_size_survivors(
    functions: &[crate::mir::MirFunction],
    message: &str,
) -> Result<(), SpannedCodegenError> {
    for function in functions {
        let mut function = function.clone();
        if crate::mir::generic::function_contains_shape_size(&mut function) {
            return Err(SpannedCodegenError {
                message: message.to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "unresolved_shape_size_constant_survives_monomorphization",
                )],
                span: Some(function.span),
            });
        }
    }
    Ok(())
}
