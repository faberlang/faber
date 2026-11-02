//! Rewrite selected unit-local definition references into package synthetic source identities.
//!
//! `SourceRewrites` is keyed by the exact `(unit path, DefId)` used during linking; the path
//! disambiguates independently allocated definitions. A missing key means preserve the original
//! identity, not failure. This module covers function sources, definition callees, and visited
//! closure-capture projections, with separate entry points for templates and capture metadata.
//!
//! It is not a general DefId visitor: nominal variants, MIR function IDs, type IDs, and text
//! symbols have other remaps in `lower` and `remap`. Statement destinations, closure-callee
//! environments, and intrinsic-owned payloads are not traversed by the source walker here.
//! `lower` must also rewrite validation maps and revalidate the combined result; these in-place
//! helpers do neither. No I/O or diagnostics occur. Extending the map assumes the synthetic
//! counter is unused and has sufficient space; overflow is not checked explicitly.

use super::{
    DefId, HashSet, MirAggregate, MirAggregateFields, MirAggregateItem, MirCallee,
    MirClosureEnvironment, MirConstant, MirFunction, MirOperand, MirOptionChainLink, MirOptionOp,
    MirPlace, MirProgram, MirProjection, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirValue, MirValueKind, Path, SourceRewrites,
};

/// Apply the function-source traversal to generic templates in their original unit namespace.
///
/// Empty templates or maps are no-ops. Call before treating templates as package-identified;
/// unmapped references remain unchanged, and companion generic-parameter rows need their own pass.
pub(super) fn rewrite_templates_sources(
    templates: &mut [MirFunction],
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    if source_rewrites.is_empty() || templates.is_empty() {
        return;
    }
    for template in templates {
        rewrite_function_sources(template, unit_path, source_rewrites);
    }
}

/// Rewrite only the owning function key of each generic-parameter row.
///
/// Parameter names, types, and bounds are not changed. Missing map entries retain their unit
/// identity; the caller must keep these keys consistent with rewritten template sources.
pub(super) fn rewrite_generic_param_sources(
    generic_params: &mut [(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)],
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    if source_rewrites.is_empty() {
        return;
    }
    for (source, _) in generic_params {
        if let Some(rewritten) = rewritten_source(unit_path, *source, source_rewrites) {
            *source = rewritten;
        }
    }
}

/// Rewrite each function and the source-bearing body positions visited by this module.
///
/// Uses the exact linking path, without filesystem normalization. An empty map is a no-op;
/// validation metadata, generic templates, and destination projections require separate work.
/// This mutation alone does not establish that the program is valid in the merged namespace.
pub(super) fn rewrite_program_sources(
    program: &mut MirProgram,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    if source_rewrites.is_empty() {
        return;
    }
    for function in &mut program.functions {
        rewrite_function_sources(function, unit_path, source_rewrites);
    }
}

/// Rewrite one function's own source id, its statement operands, and its
/// terminators through the unit's source map. An absent function source stays absent; this pass
/// does not give synthetic MIR-only bodies a source identity.
fn rewrite_function_sources(
    function: &mut MirFunction,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    if let Some(source) = function.source
        && let Some(rewritten) = rewritten_source(unit_path, source, source_rewrites)
    {
        function.source = Some(rewritten);
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            rewrite_statement_sources(statement, unit_path, source_rewrites);
        }
        rewrite_terminator_sources(&mut block.terminator, unit_path, source_rewrites);
    }
}

/// Rewrite the unit's closure-environment capture sources under the same map
/// as `rewrite_program_sources`. The closure body's
/// `MirProjection::ClosureCapture { source }` and the environment row's
/// `captures[].source` name the same definition; rewriting only the body
/// desyncs body and metadata ("closure capture projection is missing
/// metadata"). Only each capture row's `source` is visited, not its `source_place`;
/// environment IDs and capture order stay unchanged.
pub(super) fn rewrite_closure_environment_sources(
    environments: &mut [MirClosureEnvironment],
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    if source_rewrites.is_empty() {
        return;
    }
    for environment in environments {
        for capture in &mut environment.captures {
            if let Some(rewritten) = rewritten_source(unit_path, capture.source, source_rewrites) {
                capture.source = rewritten;
            }
        }
    }
}

/// Look up a unit-local source without allocating a replacement.
///
/// `None` means no explicit rewrite; callers retain the existing ID. The path must match the
/// linker's map key exactly, even when another path spelling would name the same file.
pub(super) fn rewritten_source(
    unit_path: &Path,
    source: DefId,
    source_rewrites: &SourceRewrites,
) -> Option<DefId> {
    source_rewrites
        .get(&(unit_path.to_path_buf(), source))
        .copied()
}

/// Assign fresh synthetic sources to library functions whose source ids were
/// not known at link time — the auto-generated `__backward_callee_N`
/// companions for unannotated AIR callees. Separate library analyses reuse
/// their own companion-id allocators, so their raw sources would collide in
/// the merged program.
///
/// Preserves existing keys and any source already present among the map's synthetic values.
/// Allocates in function-vector order, once per previously unseen source; functions without a
/// source are ignored. Call before rewriting this library's program and templates. The caller
/// must reserve a collision-free counter range; plain `u32` increment may panic on overflow
/// when overflow checks are enabled, or wrap otherwise.
pub(super) fn extend_unmapped_library_sources(
    program: &MirProgram,
    library_path: &Path,
    source_rewrites: &mut SourceRewrites,
    next_synthetic: &mut u32,
) {
    let key = |source: DefId| (library_path.to_path_buf(), source);
    // Sources already rewritten to a synthetic id are the map's *values*, not
    // its keys; skip both so already-rewritten functions are never re-mapped.
    let synthetic_values: HashSet<DefId> = source_rewrites.values().copied().collect();
    let mut pending = Vec::new();
    for function in &program.functions {
        let Some(source) = function.source else {
            continue;
        };
        if source_rewrites.contains_key(&key(source)) || synthetic_values.contains(&source) {
            continue;
        }
        pending.push(source);
    }
    for source in pending {
        if source_rewrites.contains_key(&key(source)) {
            continue;
        }
        let synthetic = DefId(*next_synthetic);
        *next_synthetic += 1;
        source_rewrites.insert(key(source), synthetic);
    }
}

/// Rewrite source references in statement inputs, not destination places.
///
/// Runtime calls visit their argument operands only, not intrinsic-specific embedded MIR or
/// recovery/default operands. This is the current traversal boundary, not an exhaustive visitor.
pub(super) fn rewrite_statement_sources(
    statement: &mut MirStatement,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => {
            rewrite_value_sources(value, unit_path, source_rewrites);
        }
        MirStatementKind::Call { callee, args, .. } => {
            rewrite_callee_sources(callee, unit_path, source_rewrites);
            for arg in args {
                rewrite_operand_sources(arg, unit_path, source_rewrites);
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            for arg in &mut call.args {
                rewrite_operand_sources(arg, unit_path, source_rewrites);
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            rewrite_aggregate_sources(aggregate, unit_path, source_rewrites);
        }
    }
}

/// Rewrite return/branch/switch inputs and failable-call callee, arguments, and error place.
///
/// Does not visit a `TryCall` success destination. Block IDs and control-flow edges are unchanged.
pub(super) fn rewrite_terminator_sources(
    terminator: &mut MirTerminator,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            rewrite_operand_sources(operand, unit_path, source_rewrites);
        }
        MirTerminatorKind::TryCall {
            callee,
            args,
            error_place,
            ..
        } => {
            rewrite_callee_sources(callee, unit_path, source_rewrites);
            for arg in args {
                rewrite_operand_sources(arg, unit_path, source_rewrites);
            }
            rewrite_place_sources(error_place, unit_path, source_rewrites);
        }
        MirTerminatorKind::Branch { condition, .. } => {
            rewrite_operand_sources(condition, unit_path, source_rewrites);
        }
        MirTerminatorKind::Switch { value, cases, .. } => {
            rewrite_operand_sources(value, unit_path, source_rewrites);
            for case in cases {
                rewrite_constant_sources(&mut case.value, unit_path, source_rewrites);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Rewrite source references in value operands, including closure values' environment operands.
///
/// Closure function IDs, value IDs, and semantic types are not source definitions.
pub(super) fn rewrite_value_sources(
    value: &mut MirValue,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match &mut value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            rewrite_operand_sources(operand, unit_path, source_rewrites);
        }
        MirValueKind::Closure(closure) => {
            rewrite_operand_sources(&mut closure.environment, unit_path, source_rewrites);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            rewrite_operand_sources(lhs, unit_path, source_rewrites);
            rewrite_operand_sources(rhs, unit_path, source_rewrites);
        }
        MirValueKind::Option(op) => rewrite_option_sources(op, unit_path, source_rewrites),
        MirValueKind::TensorExtent { tensor, .. } => {
            rewrite_operand_sources(tensor, unit_path, source_rewrites);
        }
    }
}

/// Visit place projections or constants; local temporary/value IDs require no source lookup.
pub(super) fn rewrite_operand_sources(
    operand: &mut MirOperand,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match operand {
        MirOperand::Place(place) => rewrite_place_sources(place, unit_path, source_rewrites),
        MirOperand::Constant(constant) => {
            rewrite_constant_sources(constant, unit_path, source_rewrites);
        }
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Rewrite visited closure-capture sources and recurse into indexed projection operands.
///
/// Keeps the place base and nominal variant IDs intact. The same map must update the matching
/// closure-environment capture rows before revalidation.
pub(super) fn rewrite_place_sources(
    place: &mut MirPlace,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    for projection in &mut place.projections {
        match projection {
            // Variant DefIds are not function sources: they ride the nominal
            // variant remap (`rewrite_lowered_variant_defs`), never the
            // function-source rewrite — a colliding source id in the rewrite
            // map would corrupt the variant identity with a synthetic id.
            MirProjection::VariantField { .. }
            | MirProjection::Field(_)
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::SharedCell => {}
            MirProjection::ClosureCapture { source, .. } => {
                if let Some(rewritten) = rewritten_source(unit_path, *source, source_rewrites) {
                    *source = rewritten;
                }
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                rewrite_operand_sources(operand, unit_path, source_rewrites);
            }
        }
    }
}

/// Leave constants unchanged: function constants contain MIR function IDs, not source `DefIds`.
///
/// Kept as a traversal hook so callers need not distinguish constant payload shapes themselves.
pub(super) fn rewrite_constant_sources(
    _constant: &mut MirConstant,
    _unit_path: &Path,
    _source_rewrites: &SourceRewrites,
) {
}

/// Rewrite definition-call sources or value-callee operands, preserving unmapped definitions.
///
/// Direct MIR function IDs are unaffected. Closure callees, including their environment operand,
/// are not traversed here; closure values are handled separately by the value walker.
pub(super) fn rewrite_callee_sources(
    callee: &mut MirCallee,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match callee {
        MirCallee::Definition { source, .. } => {
            if let Some(rewritten) = rewritten_source(unit_path, *source, source_rewrites) {
                *source = rewritten;
            }
        }
        MirCallee::Value(operand) => rewrite_operand_sources(operand, unit_path, source_rewrites),
        MirCallee::Function(_) | MirCallee::Closure(_) => {}
    }
}

/// Rewrite aggregate operands in order, including spread items and keyed keys.
///
/// Named labels and nominal aggregate identities belong to text/nominal remapping, not this map.
pub(super) fn rewrite_aggregate_sources(
    aggregate: &mut MirAggregate,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        rewrite_operand_sources(operand, unit_path, source_rewrites);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                rewrite_operand_sources(&mut item.value, unit_path, source_rewrites);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                rewrite_operand_sources(&mut item.key, unit_path, source_rewrites);
                rewrite_operand_sources(&mut item.value, unit_path, source_rewrites);
            }
        }
    }
}

/// Rewrite option inputs and chain operands without changing option/unwrap policy.
pub(super) fn rewrite_option_sources(
    op: &mut MirOptionOp,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => {
            rewrite_operand_sources(operand, unit_path, source_rewrites);
        }
        MirOptionOp::Coalesce { value, fallback } => {
            rewrite_operand_sources(value, unit_path, source_rewrites);
            rewrite_operand_sources(fallback, unit_path, source_rewrites);
        }
        MirOptionOp::Chain { base, link } => {
            rewrite_operand_sources(base, unit_path, source_rewrites);
            rewrite_option_chain_sources(link, unit_path, source_rewrites);
        }
        MirOptionOp::None => {}
    }
}

/// Rewrite index and call operands; preserve field labels and nominal variant identities.
pub(super) fn rewrite_option_chain_sources(
    link: &mut MirOptionChainLink,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) {
    match link {
        // Variant DefIds are not function sources (see
        // `rewrite_place_sources`); the option-chain variant field stays
        // identity-mapped like a plain field.
        MirOptionChainLink::VariantField { .. } | MirOptionChainLink::Field(_) => {}
        MirOptionChainLink::Index(operand) => {
            rewrite_operand_sources(operand, unit_path, source_rewrites);
        }
        MirOptionChainLink::Call { callee, args } => {
            rewrite_callee_sources(callee, unit_path, source_rewrites);
            for arg in args {
                rewrite_operand_sources(arg, unit_path, source_rewrites);
            }
        }
    }
}
