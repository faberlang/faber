//! Shared cross-module specialization helpers for package MIR and Rust routes.
//!
//! Both the package MIR instance planner (`mir/air_specialize.rs`) and the package Rust
//! numeric-generic specialization pass (`rust_numeric_specialize.rs`) need the same core
//! operations: recognizing numeric-generic templates, inferring concrete call witnesses when
//! cloned bodies retain template spans, rehoming witnesses across module type arenas, running
//! post-specialization concrete gates (`check_instance_constant_stores`, `kernel_legality`,
//! `float_literal_fold`, `float_widen`, and `function_facts` refresh), and emitting the
//! structured `SEM011 numeric_param_cross_module_unspecialized` refusal for unspecialized calls.
//!
//! This module depends only on `radix-module`, `radix-semantic`, and `radix-types`, so it
//! compiles in builds that enable `hir-rust` without `package-mir` and vice versa.

use std::collections::HashMap;
use std::path::Path;

use radix_module::DiagnosticConvert;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::AnalyzedModule;
use radix_module::hir::{DefId, HirFunction, HirItem, HirItemKind, HirModule, HirTypeParam};
use radix_module::lexer::{Interner, Span, Symbol};
use radix_module::semantic::passes::air_specialize::AirSpecializationReport;
use radix_module::semantic::{
    GenericBindingSource, GenericWitness, IndexExpr, IndexId, RadixLane, RadixLaneMetadata,
    ResolvedGenericBinding, ResolvedGenericCall, SemanticError, SemanticErrorKind,
    TensorEdgePolicyTable, Type, TypeId, TypeTable, analyze_function_facts,
};
use radix_module::syntax::GenericParamKind;
use radix_types::{
    AppliedArg, DeviceMode, ExplicitSize, GenericPolicyArg, TypeTableSnapshot,
    parse_explicit_policy, parse_explicit_size,
};

/// Whether `param_name` on `def_id` is a deferred tensor-edge policy parameter.
///
/// Tensor-edge `<via P>` templates can be instantiated with caller-defined custom policy
/// classes that do not exist in the defining module's HIR scope; MIR package instantiation
/// resolves those sites from the merged policy catalog instead of HIR numeric specialization.
fn is_tensor_edge_policy_param(
    types: &TypeTable,
    tensor_edge_policies: &TensorEdgePolicyTable,
    def_id: DefId,
    param_name: Symbol,
) -> bool {
    tensor_edge_policies
        .function_requirements
        .get(&def_id)
        .is_some_and(|rows| {
            rows.iter().any(
                |row| matches!(types.get(row.policy_type), Type::Param(sym) if *sym == param_name),
            )
        })
}

/// Return the declared generic parameters of `def_id` when it names a non-AIR
/// numeric-generic or non-tensor-edge policy-generic function template matching `include_kernels`.
pub(crate) fn generic_numeric_params(
    hir: &HirModule,
    lanes: &RadixLaneMetadata,
    types: &TypeTable,
    tensor_edge_policies: &TensorEdgePolicyTable,
    def_id: DefId,
    include_kernels: bool,
) -> Option<Vec<HirTypeParam>> {
    if lanes.lane_for(def_id) == Some(RadixLane::Air) {
        return None;
    }
    let function = find_hir_function(hir, def_id)?;
    if !include_kernels
        && function.is_kernel
        && !function.type_params.iter().any(|param| {
            param.kind == GenericParamKind::Policy
                && !is_tensor_edge_policy_param(types, tensor_edge_policies, def_id, param.name)
        })
    {
        return None;
    }
    function
        .type_params
        .iter()
        .any(|param| {
            param.constraint.numeric_family().is_some()
                || (param.kind == GenericParamKind::Policy
                    && !is_tensor_edge_policy_param(
                        types,
                        tensor_edge_policies,
                        def_id,
                        param.name,
                    ))
        })
        .then(|| function.type_params.clone())
}

/// Whether `item` is an uninstantiated numeric-generic or non-tensor-edge policy-generic
/// function template that should be skipped while scanning callers for concrete cross-module
/// requests.
pub(crate) fn is_uninstantiated_numeric_template(
    item: &HirItem,
    lanes: &RadixLaneMetadata,
    types: &TypeTable,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> bool {
    let HirItemKind::Function(function) = &item.kind else {
        return false;
    };
    if lanes.lane_for(item.def_id) == Some(RadixLane::Air) {
        return false;
    }
    function.type_params.iter().any(|param| {
        param.constraint.numeric_family().is_some()
            || (param.kind == GenericParamKind::Policy
                && !is_tensor_edge_policy_param(
                    types,
                    tensor_edge_policies,
                    item.def_id,
                    param.name,
                ))
    })
}

/// Look up a top-level `HirFunction` by `DefId`.
pub(crate) fn find_hir_function(hir: &HirModule, def_id: DefId) -> Option<&HirFunction> {
    hir.items.iter().find_map(|item| {
        if item.def_id != def_id {
            return None;
        }
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        Some(&**function)
    })
}

/// Return `true` when every required witness in `bindings` is free of type/size parameters and
/// solver inference holes. When `require_concrete_sizes` is `false`, symbolic `Magnitudo`
/// witnesses are permitted so runtime-sized numeric-generic host functions can still specialize
/// their concrete numeric width parameters.
pub(crate) fn bindings_are_concrete(
    bindings: &[ResolvedGenericBinding],
    types: &TypeTable,
    require_concrete_sizes: bool,
) -> bool {
    bindings.iter().all(|binding| match binding.witness {
        GenericWitness::Type(ty) => !type_contains_symbolic(ty, types, require_concrete_sizes),
        GenericWitness::Size(index) => {
            !require_concrete_sizes || !index_contains_symbolic(index, types)
        }
        GenericWitness::Policy(policy) => matches!(policy, GenericPolicyArg::Policy(_)),
    })
}

/// Attempt to infer concrete `ResolvedGenericCall` bindings for one cross-unit generic call
/// from explicit generic arguments and substituted caller argument/return types.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_concrete_call(
    target_def: DefId,
    target_params: &[HirTypeParam],
    target_fn: &HirFunction,
    target_types: &TypeTable,
    target_interner: &Interner,
    explicit_args: &[TypeId],
    arg_types: &[Option<TypeId>],
    ret_type: Option<TypeId>,
    caller_types: &mut TypeTable,
    caller_interner: &mut Interner,
    call_span: Span,
    call_id: radix_module::hir::HirId,
    require_concrete_sizes: bool,
) -> Option<ResolvedGenericCall> {
    let mut formal_index = HashMap::new();
    for (index, param) in target_params.iter().enumerate() {
        formal_index.insert(
            target_interner.resolve(param.name).to_owned(),
            (index, param.kind),
        );
    }

    let mut bound: Vec<Option<(GenericBindingSource, GenericWitness)>> =
        vec![None; target_params.len()];

    if !explicit_args.is_empty() && explicit_args.len() <= target_params.len() {
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        let mut type_args = Vec::new();
        for &ty in explicit_args {
            if let Type::Param(sym) = caller_types.get(ty) {
                let raw = caller_interner.resolve(*sym);
                if parse_explicit_size(raw).is_some() {
                    size_args.push(ty);
                    continue;
                }
                if parse_explicit_policy(raw).is_some() {
                    policy_args.push(ty);
                    continue;
                }
            }
            type_args.push(ty);
        }
        let mut size_iter = size_args.into_iter();
        let mut policy_iter = policy_args.into_iter();
        let mut type_iter = type_args.into_iter();
        for (idx, param) in target_params.iter().enumerate() {
            match param.kind {
                GenericParamKind::Size => {
                    if let Some(ty) = size_iter.next()
                        && let Type::Param(sym) = caller_types.get(ty)
                    {
                        let raw_size = caller_interner.resolve(*sym).to_owned();
                        if let Some(parsed) = parse_explicit_size(&raw_size) {
                            match parsed {
                                ExplicitSize::Natural(value) => {
                                    let resolved_index = find_literal_index(caller_types, value)
                                        .unwrap_or_else(|| {
                                            caller_types.intern_index(IndexExpr::Literal(value))
                                        });
                                    bound[idx] = Some((
                                        GenericBindingSource::Explicit,
                                        GenericWitness::Size(resolved_index),
                                    ));
                                }
                                ExplicitSize::Shape(dims) => {
                                    let elem_indices: Vec<_> =
                                        dims.into_iter()
                                            .map(|value| {
                                                find_literal_index(caller_types, value)
                                                    .unwrap_or_else(|| {
                                                        caller_types
                                                            .intern_index(IndexExpr::Literal(value))
                                                    })
                                            })
                                            .collect();
                                    let resolved_index =
                                        caller_types.intern_index(IndexExpr::Tuple(elem_indices));
                                    bound[idx] = Some((
                                        GenericBindingSource::Explicit,
                                        GenericWitness::Size(resolved_index),
                                    ));
                                }
                                ExplicitSize::Name(name) if !require_concrete_sizes => {
                                    let name_sym = caller_interner.intern(name);
                                    let resolved_index =
                                        caller_types.intern_index(IndexExpr::Param(name_sym));
                                    bound[idx] = Some((
                                        GenericBindingSource::Explicit,
                                        GenericWitness::Size(resolved_index),
                                    ));
                                }
                                ExplicitSize::Name(_) => {}
                            }
                        }
                    }
                }
                GenericParamKind::Type => {
                    if let Some(ty) = type_iter.next()
                        && !type_contains_symbolic(ty, caller_types, require_concrete_sizes)
                    {
                        bound[idx] =
                            Some((GenericBindingSource::Explicit, GenericWitness::Type(ty)));
                    }
                }
                GenericParamKind::Policy => {
                    if let Some(ty) = policy_iter.next()
                        && let Type::Param(sym) = caller_types.get(ty)
                    {
                        let raw_policy = caller_interner.resolve(*sym).to_owned();
                        if let Some(name) = parse_explicit_policy(&raw_policy) {
                            let sym = caller_interner.intern(name);
                            bound[idx] = Some((
                                GenericBindingSource::Explicit,
                                GenericWitness::Policy(GenericPolicyArg::Policy(sym)),
                            ));
                        }
                    }
                }
            }
        }
    }

    let mut unifier = CallTypeUnifier {
        target_types,
        target_interner,
        caller_types,
        formal_index: &formal_index,
        bound: &mut bound,
        require_concrete_sizes,
    };
    for (formal, actual) in target_fn.params.iter().zip(arg_types.iter()) {
        if let Some(actual_ty) = *actual {
            unifier.unify_type(formal.ty, actual_ty);
        }
    }
    if let (Some(formal_ret), Some(actual_ret)) = (target_fn.ret_ty, ret_type) {
        unifier.unify_type(formal_ret, actual_ret);
    }

    let mut bindings = Vec::with_capacity(target_params.len());
    for (param, entry) in target_params.iter().zip(bound) {
        let (source, witness) = match entry {
            Some(pair) => pair,
            None if !require_concrete_sizes && param.kind == GenericParamKind::Size => {
                // Leave uninferred runtime size parameters symbolic on numeric-generic templates.
                let sym = caller_interner.intern(target_interner.resolve(param.name));
                (
                    GenericBindingSource::Inferred,
                    GenericWitness::Size(caller_types.intern_index(IndexExpr::Param(sym))),
                )
            }
            None => return None,
        };
        let name = caller_interner.intern(target_interner.resolve(param.name));
        bindings.push(ResolvedGenericBinding {
            name,
            source,
            witness,
        });
    }
    if !bindings_are_concrete(&bindings, caller_types, require_concrete_sizes) {
        return None;
    }
    Some(ResolvedGenericCall {
        call_span,
        call_id: Some(call_id),
        callee: Some(target_def),
        bindings,
    })
}

/// Build one call's specialization bindings in the provider's `TypeTable`.
///
/// Prefers `resolved` when present (without falling back to explicit args on mismatch).
/// When `require_concrete_sizes` is `false`, symbolic `Magnitudo` witnesses are rehomed as
/// `IndexExpr::Param(param.name)` in `target_types` so the provider keeps those size parameters
/// unspecialized while materializing concrete numeric width clones.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rehome_bindings_for_target(
    target_params: &[HirTypeParam],
    resolved: Option<&ResolvedGenericCall>,
    explicit_args: &[TypeId],
    caller_types_snapshot: &TypeTableSnapshot,
    caller_interner: &Interner,
    target_types: &mut TypeTable,
    target_interner: &mut Interner,
    require_concrete_sizes: bool,
) -> Option<Vec<ResolvedGenericBinding>> {
    let source_types = TypeTable::from_snapshot(caller_types_snapshot.clone()).ok()?;
    let mut imported = HashMap::new();
    if let Some(row) = resolved {
        if row.bindings.len() != target_params.len() {
            return None;
        }
        return row
            .bindings
            .iter()
            .zip(target_params)
            .map(|(binding, param)| {
                let witness = match binding.witness {
                    GenericWitness::Size(index)
                        if !require_concrete_sizes
                            && index_contains_symbolic(index, &source_types) =>
                    {
                        GenericWitness::Size(intern_index_canonical(
                            target_types,
                            IndexExpr::Param(param.name),
                        ))
                    }
                    other => rehome_witness(
                        other,
                        &source_types,
                        caller_interner,
                        target_types,
                        target_interner,
                        &mut imported,
                    ),
                };
                (param.kind == witness_sort(witness)).then_some(ResolvedGenericBinding {
                    name: param.name,
                    source: binding.source,
                    witness,
                })
            })
            .collect();
    }

    if explicit_args.len() != target_params.len() {
        return None;
    }
    let mut size_args = Vec::new();
    let mut policy_args = Vec::new();
    let mut type_args = Vec::new();
    for &ty in explicit_args {
        if let Type::Param(symbol) = source_types.get(ty) {
            let raw = caller_interner.resolve(*symbol);
            if parse_explicit_size(raw).is_some() {
                size_args.push(ty);
                continue;
            }
            if parse_explicit_policy(raw).is_some() {
                policy_args.push(ty);
                continue;
            }
        }
        type_args.push(ty);
    }
    let mut size_args = size_args.into_iter();
    let mut policy_args = policy_args.into_iter();
    let mut type_args = type_args.into_iter();
    target_params
        .iter()
        .map(|param| {
            let witness = match param.kind {
                GenericParamKind::Size => {
                    let ty = size_args.next()?;
                    let Type::Param(symbol) = source_types.get(ty) else {
                        return None;
                    };
                    match parse_explicit_size(caller_interner.resolve(*symbol))? {
                        ExplicitSize::Natural(value) => GenericWitness::Size(
                            intern_index_canonical(target_types, IndexExpr::Literal(value)),
                        ),
                        ExplicitSize::Name(_) if !require_concrete_sizes => GenericWitness::Size(
                            intern_index_canonical(target_types, IndexExpr::Param(param.name)),
                        ),
                        ExplicitSize::Shape(_) | ExplicitSize::Name(_) => return None,
                    }
                }
                GenericParamKind::Type => {
                    let ty = type_args.next()?;
                    GenericWitness::Type(import_semantic_type_basic(
                        &source_types,
                        target_types,
                        ty,
                        &mut imported,
                    ))
                }
                GenericParamKind::Policy => {
                    let ty = policy_args.next()?;
                    let Type::Param(symbol) = source_types.get(ty) else {
                        return None;
                    };
                    let policy_name = parse_explicit_policy(caller_interner.resolve(*symbol))?;
                    let rehomed = target_interner.intern(policy_name);
                    GenericWitness::Policy(GenericPolicyArg::Policy(rehomed))
                }
            };
            Some(ResolvedGenericBinding {
                name: param.name,
                source: GenericBindingSource::Explicit,
                witness,
            })
        })
        .collect()
}

/// Check kernel legality and refresh host floating-point lowering and function facts
/// after the shared semantic materialization gate has accepted the instances.
pub(crate) fn run_numeric_concrete_gates(
    target_path: &Path,
    analysis: &mut AnalyzedModule,
    report: &AirSpecializationReport,
    device_mode: DeviceMode,
    keep_authored_constants: bool,
    errors: &mut Vec<Diagnostic>,
) {
    let file = target_path.display().to_string();
    let mut helpers = if device_mode.infers_local_kernel_helpers() {
        analysis.kernel_eligibility.device_helpers(
            &analysis.hir,
            &analysis.types,
            &analysis.resolver,
        )
    } else {
        handroll::FxHashSet::default()
    };
    for (key, instance) in &report.instance_defs {
        if helpers.contains(&key.template) {
            helpers.insert(*instance);
        }
    }
    let legality = radix_module::semantic::passes::kernel_legality::check_with_eligible_helpers(
        &analysis.hir,
        &analysis.resolver,
        &analysis.types,
        &analysis.interner,
        &analysis.tensor_edge_policies,
        &helpers,
    );
    if !legality.errors.is_empty() {
        errors.extend(
            legality
                .errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(&file, "", error)),
        );
        return;
    }

    if !keep_authored_constants {
        radix_module::semantic::passes::float_literal_fold::fold(
            &mut analysis.hir,
            &analysis.types,
            &analysis.interner,
        );
        // Proven helpers are device callables only where a device body demands them; a helper
        // called plainly from host code never gets a device variant. A unit with no entry has no
        // host-scope root to tell a plain call from a consumer's device call, so its proved
        // helpers keep per-operation rounding.
        let mut device_roots: handroll::FxHashSet<_> = analysis
            .radix_lanes
            .iter()
            .filter(|(_, lane)| *lane == RadixLane::Air)
            .map(|(def_id, _)| def_id)
            .collect();
        device_roots.extend(analysis.graphics_stage_roots.iter().copied());
        for (key, instance) in &report.instance_defs {
            if analysis.graphics_stage_roots.contains(&key.template) {
                device_roots.insert(*instance);
            }
        }
        let empty = handroll::FxHashSet::default();
        let spec =
            radix_module::semantic::passes::device_helper_specialize::specialize_for_host_widen(
                &mut radix_module::semantic::passes::device_helper_specialize::SpecializeTables {
                    hir: &mut analysis.hir,
                    types: &analysis.types,
                    interner: &mut analysis.interner,
                    kernel_eligibility: &mut analysis.kernel_eligibility,
                    shape_obligations: Some(&mut analysis.shape_obligations),
                    tensor_edge_policies: Some(&mut analysis.tensor_edge_policies),
                    provenance: Some(&mut analysis.provenance),
                },
                &radix_module::semantic::passes::device_helper_specialize::SpecializeContext {
                    device_roots: &device_roots,
                    external_device_helpers: &empty,
                    eligible_helpers: &helpers,
                    external_host_roots: &empty,
                    force_clone_seeds: &empty,
                    preserve_entryless_helpers: true,
                },
            );
        radix_module::semantic::passes::float_widen::widen(
            &mut analysis.hir,
            &mut analysis.types,
            &analysis.interner,
            &spec.device_callables,
        );
    }

    analysis.function_facts = analyze_function_facts(&analysis.hir, &analysis.types);
}

/// Construct the structured `SEM011 numeric_param_cross_module_unspecialized` diagnostic for a
/// cross-module numeric-generic call that lacks concrete specialization witnesses.
pub(crate) fn cross_module_unspecialized_diagnostic(
    caller_path: &Path,
    span: Span,
    callee: String,
) -> Diagnostic {
    let error = SemanticError::from_id(
        radix_module::diagnostics::DiagnosticId::NumericParamCrossModuleUnspecialized,
        SemanticErrorKind::OperandTypesInvalid,
        span,
    )
    .with_arg("callee", callee);
    Diagnostic::from_semantic_error(&caller_path.display().to_string(), "", &error)
}

/// Filter explicit call-site generic arguments after retargeting to a specialized instance.
///
/// Clears all arguments when the instance has no residual size parameters; otherwise retains
/// only explicit size arguments so remaining `size N` parameters keep their call-site witnesses.
pub(crate) fn filter_call_type_args_for_instance(
    type_args: &mut Vec<TypeId>,
    has_residual_size_params: bool,
    types: &TypeTable,
    interner: &Interner,
) {
    if !has_residual_size_params {
        type_args.clear();
        return;
    }
    type_args.retain(|ty| {
        matches!(types.get(*ty), Type::Param(sym) if parse_explicit_size(interner.resolve(*sym)).is_some())
    });
}

/// Rebuild a witness's arena entries in the provider's type table and interner.
pub(crate) fn rehome_witness(
    witness: GenericWitness,
    source: &TypeTable,
    source_interner: &Interner,
    target: &mut TypeTable,
    target_interner: &mut Interner,
    imported: &mut HashMap<TypeId, TypeId>,
) -> GenericWitness {
    match witness {
        GenericWitness::Type(ty) => {
            GenericWitness::Type(import_semantic_type_basic(source, target, ty, imported))
        }
        GenericWitness::Size(index) => {
            GenericWitness::Size(import_index_canonical(source, target, index))
        }
        GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => GenericWitness::Policy(
            GenericPolicyArg::Policy(target_interner.intern(source_interner.resolve(sym))),
        ),
        GenericWitness::Policy(GenericPolicyArg::Param(sym)) => GenericWitness::Policy(
            GenericPolicyArg::Param(target_interner.intern(source_interner.resolve(sym))),
        ),
        // A hole witness carries no interner spelling; it stays unsolved and
        // the import-side refusals handle it.
        GenericWitness::Policy(GenericPolicyArg::Infer(var)) => {
            GenericWitness::Policy(GenericPolicyArg::Infer(var))
        }
    }
}

/// Give imported literal/tuple shape indices a content-stable provider representative.
pub(crate) fn import_index_canonical(
    source: &TypeTable,
    target: &mut TypeTable,
    index: IndexId,
) -> IndexId {
    let imported = import_index_expr_basic(source, target, index);
    canonicalize_index(target, imported)
}

/// Reuse an already-interned equal index expression before interning a fresh one.
pub(crate) fn intern_index_canonical(target: &mut TypeTable, expr: IndexExpr) -> IndexId {
    (0..target.index_count())
        .filter_map(|raw| u32::try_from(raw).ok().map(IndexId))
        .find(|id| target.get_index(*id) == &expr)
        .unwrap_or_else(|| target.intern_index(expr))
}

fn canonicalize_index(target: &mut TypeTable, index: IndexId) -> IndexId {
    let expr = target.get_index(index).clone();
    match expr {
        IndexExpr::Tuple(items) => {
            let items = items
                .into_iter()
                .map(|item| canonicalize_index(target, item))
                .collect();
            intern_index_canonical(target, IndexExpr::Tuple(items))
        }
        expr => intern_index_canonical(target, expr),
    }
}

fn import_index_expr_basic(source: &TypeTable, target: &mut TypeTable, index: IndexId) -> IndexId {
    match source.get_index(index).clone() {
        IndexExpr::Tuple(items) => {
            let items = items
                .into_iter()
                .map(|item| import_index_expr_basic(source, target, item))
                .collect();
            target.intern_index(IndexExpr::Tuple(items))
        }
        IndexExpr::Affine { base, offset } => {
            let base = import_index_expr_basic(source, target, base);
            target.intern_index(IndexExpr::Affine { base, offset })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = import_index_expr_basic(source, target, lhs);
            let rhs = import_index_expr_basic(source, target, rhs);
            target.intern_index(IndexExpr::Add { lhs, rhs })
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = import_index_expr_basic(source, target, lhs);
            let rhs = import_index_expr_basic(source, target, rhs);
            target.intern_index(IndexExpr::Subtract { lhs, rhs })
        }
        IndexExpr::Scale { base, factor } => {
            let base = import_index_expr_basic(source, target, base);
            target.intern_index(IndexExpr::Scale { base, factor })
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numerator = import_index_expr_basic(source, target, numerator);
            target.intern_index(IndexExpr::Divide { numerator, divisor })
        }
        other => target.intern_index(other),
    }
}

/// Import a semantic type from `source` into `target` without nominal-definition remapping.
#[allow(clippy::too_many_lines)]
pub(crate) fn import_semantic_type_basic(
    source: &TypeTable,
    target: &mut TypeTable,
    ty: TypeId,
    imported: &mut HashMap<TypeId, TypeId>,
) -> TypeId {
    if let Some(existing) = imported.get(&ty).copied() {
        return existing;
    }
    if source.contains_family_application(ty) {
        let error = target.intern(Type::Error);
        imported.insert(ty, error);
        return error;
    }
    let imported_ty = match source.get(ty).clone() {
        Type::Field {
            domain,
            element,
            layout,
        } => {
            fn import_domain(
                source: &TypeTable,
                target: &mut TypeTable,
                domain: radix_types::SpaceRef,
                imported: &mut HashMap<TypeId, TypeId>,
            ) -> radix_types::SpaceRef {
                use radix_types::SpaceRef;
                match domain {
                    apply @ SpaceRef::Apply { .. } => apply,
                    SpaceRef::Named(id) => SpaceRef::Named(id),
                    SpaceRef::Specialize { base, args } => SpaceRef::Specialize {
                        base: Box::new(import_domain(source, target, *base, imported)),
                        args: args
                            .into_iter()
                            .map(|arg| match arg {
                                AppliedArg::Type(ty) => AppliedArg::Type(
                                    import_semantic_type_basic(source, target, ty, imported),
                                ),
                                AppliedArg::Size(index) => {
                                    AppliedArg::Size(import_index_expr_basic(source, target, index))
                                }
                                AppliedArg::Policy(policy) => AppliedArg::Policy(policy),
                            })
                            .collect(),
                    },
                    SpaceRef::Refine { base, span } => SpaceRef::Refine {
                        base: Box::new(import_domain(source, target, *base, imported)),
                        span,
                    },
                    SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
                        domain: Box::new(import_domain(source, target, *domain, imported)),
                        codomain: Box::new(import_domain(source, target, *codomain, imported)),
                    },
                    SpaceRef::Relation { left, right } => SpaceRef::Relation {
                        left: Box::new(import_domain(source, target, *left, imported)),
                        right: Box::new(import_domain(source, target, *right, imported)),
                    },
                    SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
                        left: Box::new(import_domain(source, target, *left, imported)),
                        op,
                        right: Box::new(import_domain(source, target, *right, imported)),
                    },
                }
            }
            let domain = import_domain(source, target, domain, imported);
            let element = import_semantic_type_basic(source, target, element, imported);
            target.intern(Type::Field {
                domain,
                element,
                layout,
            })
        }
        Type::Rational => target.intern(Type::Rational),
        Type::Primitive(primitive) => target.primitive(primitive),
        Type::TensorEdgePolicy(policy) => target.tensor_edge_policy(policy),
        Type::Array(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.ensure_array(inner)
        }
        Type::Complex(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.complex(inner)
        }
        Type::BoundedArray { element, capacity } => {
            let element = import_semantic_type_basic(source, target, element, imported);
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_array(element, capacity)
        }
        Type::RangedArray { element, min, max } => {
            let element = import_semantic_type_basic(source, target, element, imported);
            target.ranged_array(element, min, max)
        }
        Type::BoundedQueue { element, capacity } => {
            let element = import_semantic_type_basic(source, target, element, imported);
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_queue(element, capacity)
        }
        Type::BoundedStack { element, capacity } => {
            let element = import_semantic_type_basic(source, target, element, imported);
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_stack(element, capacity)
        }
        Type::BoundedString { capacity } => {
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_textus(capacity)
        }
        Type::BoundedAscii { capacity } => {
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_ascii(capacity)
        }
        Type::BoundedBytes { capacity } => {
            let capacity = import_index_expr_basic(source, target, capacity);
            target.bounded_octeti(capacity)
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            let sign = import_index_expr_basic(source, target, sign);
            let exp = import_index_expr_basic(source, target, exp);
            let mant = import_index_expr_basic(source, target, mant);
            target.symbolic_float(sign, exp, mant)
        }
        Type::SymbolicSigned { width } => {
            let width = import_index_expr_basic(source, target, width);
            target.symbolic_signed(width)
        }
        Type::SymbolicUnsigned { width } => {
            let width = import_index_expr_basic(source, target, width);
            target.symbolic_unsigned(width)
        }
        Type::SymbolicBits { width } => {
            let width = import_index_expr_basic(source, target, width);
            target.symbolic_bits(width)
        }
        Type::SymbolicDecimal { width, scale } => {
            let width = import_index_expr_basic(source, target, width);
            let scale = import_index_expr_basic(source, target, scale);
            target.symbolic_decimal(width, scale)
        }
        Type::Map(key, value) => {
            let key = import_semantic_type_basic(source, target, key, imported);
            let value = import_semantic_type_basic(source, target, value, imported);
            target.map(key, value)
        }
        Type::Ledger(key, value) => {
            let key = import_semantic_type_basic(source, target, key, imported);
            let value = import_semantic_type_basic(source, target, value, imported);
            target.ledger(key, value)
        }
        Type::Record(fields) => {
            let fields = fields
                .into_iter()
                .map(|(name, field_ty)| {
                    (
                        name,
                        import_semantic_type_basic(source, target, field_ty, imported),
                    )
                })
                .collect();
            target.intern(Type::Record(fields))
        }
        Type::Set(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.set(inner)
        }
        Type::Promise(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.promissum(inner)
        }
        Type::PromiseFailable(success, alternate) => {
            let success = import_semantic_type_basic(source, target, success, imported);
            let alternate = import_semantic_type_basic(source, target, alternate, imported);
            target.promissum_failable(success, alternate)
        }
        Type::Cursor(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.cursor(inner)
        }
        Type::Queue(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.queue(inner)
        }
        Type::Stack(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.stack(inner)
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element = import_semantic_type_basic(source, target, element, imported);
            let capacity =
                capacity.map(|capacity| import_index_expr_basic(source, target, capacity));
            target.heap(element, capacity, direction)
        }
        Type::AsyncCursor(item, alternate) => {
            let item = import_semantic_type_basic(source, target, item, imported);
            let alternate = import_semantic_type_basic(source, target, alternate, imported);
            target.async_cursor(item, alternate)
        }
        Type::Tensor(inner, shape) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            let shape = import_index_expr_basic(source, target, shape);
            target.tensor_with_shape(inner, shape)
        }
        Type::Vector(inner, width) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            let width = import_index_expr_basic(source, target, width);
            target.vector_with_width(inner, width)
        }
        Type::Matrix(inner, shape) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            let shape = import_index_expr_basic(source, target, shape);
            target.matrix_with_shape(inner, shape)
        }
        Type::Sparse(inner, shape) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            let shape = import_index_expr_basic(source, target, shape);
            target.sparsa_with_shape(inner, shape)
        }
        Type::Atomic(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.atomic(inner)
        }
        Type::Range(inner, _) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.intervallum(inner)
        }
        Type::SizedNumeric(primitive, width) => target.sized_numeric(primitive, width),
        Type::ModularWord(width) => target.intern(Type::ModularWord(width)),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => target.ranged_int(policy, width, lo, hi),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            let lo = import_index_expr_basic(source, target, lo);
            let hi = import_index_expr_basic(source, target, hi);
            target.witness_ranged_int(policy, width, lo, hi)
        }
        Type::Bits(width) => target.bits(width),
        Type::Pages { count } => {
            let count = import_index_canonical(source, target, count);
            target.pages(count)
        }
        Type::SaturatingWord(width) => target.intern(Type::SaturatingWord(width)),
        Type::PolicyFloat(policy, width) => target.intern(Type::PolicyFloat(policy, width)),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => target.intern(Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        }),
        Type::SizedInstant(precision) => target.sized_instans(precision),
        Type::Option(inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.option(inner)
        }
        Type::Ref(mutability, inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.reference(mutability, inner)
        }
        Type::Alias(def_id, inner) => {
            let inner = import_semantic_type_basic(source, target, inner, imported);
            target.intern(Type::Alias(def_id, inner))
        }
        Type::Func(mut sig) => {
            for param in &mut sig.params {
                param.ty = import_semantic_type_basic(source, target, param.ty, imported);
            }
            sig.ret = import_semantic_type_basic(source, target, sig.ret, imported);
            if let Some(error_ty) = sig.err {
                sig.err = Some(import_semantic_type_basic(
                    source, target, error_ty, imported,
                ));
            }
            target.function(sig)
        }
        Type::Applied(base, args) => {
            let base = import_semantic_type_basic(source, target, base, imported);
            let args = args
                .into_iter()
                .map(|arg| match arg {
                    AppliedArg::Type(id) => {
                        AppliedArg::Type(import_semantic_type_basic(source, target, id, imported))
                    }
                    AppliedArg::Size(id) => {
                        AppliedArg::Size(import_index_expr_basic(source, target, id))
                    }
                    AppliedArg::Policy(policy) => AppliedArg::Policy(policy),
                })
                .collect();
            target.intern(Type::Applied(base, args))
        }
        Type::Union(members) => {
            let members = members
                .into_iter()
                .map(|member| import_semantic_type_basic(source, target, member, imported))
                .collect();
            target.intern(Type::Union(members))
        }
        Type::Intersection(members) => {
            let members = members
                .into_iter()
                .map(|member| import_semantic_type_basic(source, target, member, imported))
                .collect();
            target.intern(Type::Intersection(members))
        }
        Type::Tuple(members) => {
            let members = members
                .into_iter()
                .map(|member| import_semantic_type_basic(source, target, member, imported))
                .collect();
            target.tuple(members)
        }
        other @ (Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Point(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error) => target.intern(other),
    };
    imported.insert(ty, imported_ty);
    imported_ty
}

fn witness_sort(witness: GenericWitness) -> GenericParamKind {
    match witness {
        GenericWitness::Type(_) => GenericParamKind::Type,
        GenericWitness::Size(_) => GenericParamKind::Size,
        GenericWitness::Policy(_) => GenericParamKind::Policy,
    }
}

fn find_literal_index(types: &TypeTable, value: u64) -> Option<IndexId> {
    (0..types.index_count())
        .filter_map(|raw| u32::try_from(raw).ok().map(IndexId))
        .find(|id| types.get_index(*id) == &IndexExpr::Literal(value))
}

struct CallTypeUnifier<'a> {
    target_types: &'a TypeTable,
    target_interner: &'a Interner,
    caller_types: &'a TypeTable,
    formal_index: &'a HashMap<String, (usize, GenericParamKind)>,
    bound: &'a mut [Option<(GenericBindingSource, GenericWitness)>],
    require_concrete_sizes: bool,
}

impl CallTypeUnifier<'_> {
    fn unify_type(&mut self, formal: TypeId, actual: TypeId) {
        let (_, formal) = self.target_types.peel_access_marker(formal);
        let (_, actual) = self.caller_types.peel_access_marker(actual);
        match (self.target_types.get(formal), self.caller_types.get(actual)) {
            (Type::Param(sym), _) => {
                let name = self.target_interner.resolve(*sym);
                if let Some(&(idx, GenericParamKind::Type)) = self.formal_index.get(name)
                    && !type_contains_symbolic(
                        actual,
                        self.caller_types,
                        self.require_concrete_sizes,
                    )
                {
                    self.bound[idx].get_or_insert((
                        GenericBindingSource::Inferred,
                        GenericWitness::Type(actual),
                    ));
                }
            }
            (Type::Tensor(fe, fs), Type::Tensor(ae, as_))
            | (Type::Vector(fe, fs), Type::Vector(ae, as_))
            | (Type::Matrix(fe, fs), Type::Matrix(ae, as_))
            | (Type::Sparse(fe, fs), Type::Sparse(ae, as_))
            | (Type::Range(fe, fs), Type::Range(ae, as_)) => {
                self.unify_type(*fe, *ae);
                self.unify_index(*fs, *as_);
            }
            (
                Type::Heap {
                    element: fe,
                    capacity: fc,
                    direction: fd,
                },
                Type::Heap {
                    element: ae,
                    capacity: ac,
                    direction: ad,
                },
            ) if fd == ad && fc.is_some() == ac.is_some() => {
                self.unify_type(*fe, *ae);
                if let (Some(fc), Some(ac)) = (fc, ac) {
                    self.unify_index(*fc, *ac);
                }
            }
            (Type::Array(fe), Type::Array(ae))
            | (Type::Queue(fe), Type::Queue(ae))
            | (Type::Stack(fe), Type::Stack(ae))
            | (Type::Set(fe), Type::Set(ae))
            | (Type::Option(fe), Type::Option(ae))
            | (Type::Promise(fe), Type::Promise(ae))
            | (Type::Cursor(fe), Type::Cursor(ae))
            | (Type::Atomic(fe), Type::Atomic(ae)) => self.unify_type(*fe, *ae),
            (
                Type::BoundedArray {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedArray {
                    element: ae,
                    capacity: ac,
                },
            )
            | (
                Type::BoundedQueue {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedQueue {
                    element: ae,
                    capacity: ac,
                },
            )
            | (
                Type::BoundedStack {
                    element: fe,
                    capacity: fc,
                },
                Type::BoundedStack {
                    element: ae,
                    capacity: ac,
                },
            ) => {
                self.unify_type(*fe, *ae);
                self.unify_index(*fc, *ac);
            }
            (Type::BoundedString { capacity: fc }, Type::BoundedString { capacity: ac })
            | (Type::BoundedAscii { capacity: fc }, Type::BoundedAscii { capacity: ac })
            | (Type::BoundedBytes { capacity: fc }, Type::BoundedBytes { capacity: ac })
            | (Type::Pages { count: fc }, Type::Pages { count: ac }) => {
                self.unify_index(*fc, *ac);
            }
            (Type::Tuple(fs), Type::Tuple(as_)) if fs.len() == as_.len() => {
                for (ft, at) in fs.iter().zip(as_.iter()) {
                    self.unify_type(*ft, *at);
                }
            }
            (Type::Applied(fb, fa), Type::Applied(ab, aa)) if fa.len() == aa.len() => {
                self.unify_type(*fb, *ab);
                for (f_arg, a_arg) in fa.iter().zip(aa.iter()) {
                    match (f_arg, a_arg) {
                        (AppliedArg::Type(ft), AppliedArg::Type(at)) => {
                            self.unify_type(*ft, *at);
                        }
                        (AppliedArg::Size(fs), AppliedArg::Size(as_)) => {
                            self.unify_index(*fs, *as_);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn unify_index(&mut self, formal: IndexId, actual: IndexId) {
        match (
            self.target_types.get_index(formal),
            self.caller_types.get_index(actual),
        ) {
            (IndexExpr::Param(sym), _) => {
                let name = self.target_interner.resolve(*sym);
                if let Some(&(idx, GenericParamKind::Size)) = self.formal_index.get(name)
                    && (!self.require_concrete_sizes
                        || !index_contains_symbolic(actual, self.caller_types))
                {
                    self.bound[idx].get_or_insert((
                        GenericBindingSource::Inferred,
                        GenericWitness::Size(actual),
                    ));
                }
            }
            (IndexExpr::Tuple(fs), IndexExpr::Tuple(as_)) if fs.len() == as_.len() => {
                for (fi, ai) in fs.iter().zip(as_.iter()) {
                    self.unify_index(*fi, *ai);
                }
            }
            _ => {}
        }
    }
}

fn type_contains_symbolic(ty: TypeId, types: &TypeTable, require_concrete_sizes: bool) -> bool {
    fn domain_contains_symbolic(
        domain: &radix_types::SpaceRef,
        types: &TypeTable,
        require_concrete_sizes: bool,
    ) -> bool {
        use radix_types::SpaceRef;
        match domain {
            SpaceRef::Apply { .. } => true,
            SpaceRef::Named(_) => false,
            SpaceRef::Specialize { base, args } => {
                domain_contains_symbolic(base, types, require_concrete_sizes)
                    || args.iter().any(|arg| match arg {
                        AppliedArg::Type(ty) => {
                            type_contains_symbolic(*ty, types, require_concrete_sizes)
                        }
                        AppliedArg::Size(index) => {
                            require_concrete_sizes && index_contains_symbolic(*index, types)
                        }
                        AppliedArg::Policy(policy) => matches!(
                            policy,
                            GenericPolicyArg::Param(_) | GenericPolicyArg::Infer(_)
                        ),
                    })
            }
            SpaceRef::Refine { base, .. } => {
                domain_contains_symbolic(base, types, require_concrete_sizes)
            }
            SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | SpaceRef::Binary { left, right, .. }
            | SpaceRef::Relation { left, right } => {
                domain_contains_symbolic(left, types, require_concrete_sizes)
                    || domain_contains_symbolic(right, types, require_concrete_sizes)
            }
        }
    }
    match types.get(ty) {
        Type::Field {
            element, domain, ..
        } => {
            type_contains_symbolic(*element, types, require_concrete_sizes)
                || domain_contains_symbolic(domain, types, require_concrete_sizes)
        }
        Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => type_contains_symbolic(*inner, types, require_concrete_sizes),
        Type::Heap {
            element, capacity, ..
        } => {
            type_contains_symbolic(*element, types, require_concrete_sizes)
                || capacity.is_some_and(|capacity| {
                    require_concrete_sizes && index_contains_symbolic(capacity, types)
                })
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            type_contains_symbolic(*element, types, require_concrete_sizes)
                || (require_concrete_sizes && index_contains_symbolic(*capacity, types))
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => {
            require_concrete_sizes && index_contains_symbolic(*capacity, types)
        }
        Type::Pages { count: capacity } => index_contains_symbolic(*capacity, types),
        Type::SymbolicFloat { sign, exp, mant } => {
            index_contains_symbolic(*sign, types)
                || index_contains_symbolic(*exp, types)
                || index_contains_symbolic(*mant, types)
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => index_contains_symbolic(*width, types),
        Type::WitnessRangedInt { lo, hi, .. } => {
            require_concrete_sizes
                && (index_contains_symbolic(*lo, types) || index_contains_symbolic(*hi, types))
        }
        Type::SymbolicDecimal { width, scale } => {
            require_concrete_sizes
                && (index_contains_symbolic(*width, types)
                    || index_contains_symbolic(*scale, types))
        }
        Type::RangedArray { element, .. } => {
            type_contains_symbolic(*element, types, require_concrete_sizes)
        }
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => {
            type_contains_symbolic(*k, types, require_concrete_sizes)
                || type_contains_symbolic(*v, types, require_concrete_sizes)
        }
        Type::Tensor(elem, shape)
        | Type::Vector(elem, shape)
        | Type::Matrix(elem, shape)
        | Type::Sparse(elem, shape)
        | Type::Range(elem, shape) => {
            type_contains_symbolic(*elem, types, require_concrete_sizes)
                || (require_concrete_sizes && index_contains_symbolic(*shape, types))
        }
        Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => items
            .iter()
            .any(|item| type_contains_symbolic(*item, types, require_concrete_sizes)),
        Type::Record(fields) => fields
            .values()
            .any(|ty| type_contains_symbolic(*ty, types, require_concrete_sizes)),
        Type::Applied(base, args) => {
            type_contains_symbolic(*base, types, require_concrete_sizes)
                || args.iter().any(|arg| match arg {
                    AppliedArg::Type(t) => {
                        type_contains_symbolic(*t, types, require_concrete_sizes)
                    }
                    AppliedArg::Size(i) => {
                        require_concrete_sizes && index_contains_symbolic(*i, types)
                    }
                    AppliedArg::Policy(policy) => {
                        matches!(
                            policy,
                            GenericPolicyArg::Param(_) | GenericPolicyArg::Infer(_)
                        )
                    }
                })
        }
        Type::Func(sig) => {
            sig.params
                .iter()
                .any(|p| type_contains_symbolic(p.ty, types, require_concrete_sizes))
                || type_contains_symbolic(sig.ret, types, require_concrete_sizes)
                || sig
                    .err
                    .is_some_and(|e| type_contains_symbolic(e, types, require_concrete_sizes))
        }
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Point(_)
        | Type::Rational
        | Type::Error => false,
    }
}

pub(crate) fn index_contains_symbolic(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_symbolic(*base, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_symbolic(*lhs, types) || index_contains_symbolic(*rhs, types)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_symbolic(*numerator, types),
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_contains_symbolic(*item, types)),
        IndexExpr::Literal(_) | IndexExpr::LengthRange { .. } => false,
    }
}

#[cfg(test)]
#[path = "specialize_support_test.rs"]
mod tests;
