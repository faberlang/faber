//! Fuse straight-line chains of pure tensor-returning device kernels at host call sites.
//!
//! A host body that feeds one kernel's returned tensor straight into the next kernel's
//! argument launches one kernel per link and materializes every intermediate between
//! them. This pass rewrites each proved chain into one call of a private synthetic
//! kernel closure whose body is the unexpanded link sequence; fragment composition
//! then expands that closure like any device caller, so the fused body lowers through
//! the same whole-function elementwise route a hand-composed kernel body takes. The
//! closure is a [`MirFunctionOrigin::SyntheticKernelClosure`] with a direct host call,
//! which is already the constructor's admission shape for such closures.
//!
//! The proof is deliberately narrow, and every gate refuses to a shape the unfused
//! program already lowers:
//! - each link is an authored compute-stage kernel with a single-block body of
//!   whole-tensor elementwise statements only, no error channel, no lane or `mut`
//!   parameters, and one returned tensor; the links agree on tier and carry no
//!   backend refusals, and every chained tensor is `f32` with literal extents;
//! - each intermediate is read exactly once, by the next link's argument, and no
//!   statement or terminator outside the chain window references it;
//! - the chain's calls are adjacent up to result-binding copies, whole-tensor shape
//!   checks, and constant copies. A binding or shape check that serves a dropped
//!   intermediate is removed with it; a constant copy or shape check for an argument
//!   that stays moves ahead of the fused call in the same order. Any other statement
//!   between the calls refuses the chain, so no host effect, fault delivery, or
//!   control flow can move with the launches.
//!
//! Fused and unfused forms compute the same per-operation-rounded values; only the
//! launch count and the eliminated intermediate buffer differ. A chain whose fused
//! ABI does not fit falls back to the constructor's ordinary decomposition, which
//! reproduces the unfused launches under the closure's entry.

use std::collections::BTreeMap;
use std::ops::Range;

use radix_lexer::Span;
use radix_mir::device::{
    KernelTier, MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, MirDeviceRole,
    MirRefusedBackends,
};
use radix_mir::visit::{MirVisitor, walk_operand};
use radix_mir::{
    MirBlock, MirBlockId, MirCallee, MirFunction, MirFunctionId, MirFunctionOrigin,
    MirFunctionVisibility, MirIntrinsic, MirKernelShaderStage, MirLocal, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatement, MirStatementKind,
    MirSyntheticFunctionIdentity, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValueKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

/// One proved chain rewrite in a host function's block.
struct ChainRewrite {
    host: MirFunctionId,
    block: MirBlockId,
    /// Statements the fused call replaces, `start..end` (exclusive end).
    window: Range<usize>,
    /// Absorbed window statements that stay, in order: constant copies and shape
    /// checks for arguments the fused call still passes.
    survivors: Vec<MirStatement>,
    spec: ChainSpec,
}

/// The synthetic closure's construction facts, before a function ID is allocated.
struct ChainSpec {
    /// The host body the chain lives in.
    host: MirFunctionId,
    /// The link bodies the closure calls, in chain order.
    links: Vec<MirFunctionId>,
    /// Each link's raw call arguments, in argument order.
    link_args: Vec<Vec<MirOperand>>,
    /// Each link's call span, in chain order.
    call_spans: Vec<Span>,
    /// For each link after the first, the argument position reading the previous
    /// link's result.
    consumed: Vec<usize>,
    /// The last link's destination, which the fused call keeps.
    result_place: MirPlace,
    /// The links' common tier, which the closure inherits.
    tier: KernelTier,
    /// The last link's call span, which the fused call and closure carry.
    span: Span,
    /// The first link's function ID, the synthetic identity's parent.
    parent: MirFunctionId,
    /// The closure's return type: the last link's return type.
    return_ty: MirType,
}

/// Function-local storage identity of a chain value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StorageKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl StorageKey {
    /// The key of a bare place; `None` for projections.
    fn of_place(place: &MirPlace) -> Option<Self> {
        if !place.projections.is_empty() {
            return None;
        }
        match &place.base {
            MirPlaceBase::Local(local) => Some(Self::Local(*local)),
            MirPlaceBase::Temp(temp) => Some(Self::Temp(*temp)),
        }
    }

    /// Whether a place's base is this key, projections notwithstanding: a projected
    /// read or write of a chain value is still a reference to it.
    fn place_matches_base(&self, place: &MirPlace) -> bool {
        match &place.base {
            MirPlaceBase::Local(local) => matches!(self, Self::Local(that) if that == local),
            MirPlaceBase::Temp(temp) => matches!(self, Self::Temp(that) if that == temp),
        }
    }
}

/// Whether an operand reads `key` through a bare place or a bare temporary.
fn operand_reads(operand: &MirOperand, key: StorageKey) -> bool {
    match operand {
        MirOperand::Place(place) => StorageKey::of_place(place) == Some(key),
        MirOperand::Temp(temp) => StorageKey::Temp(*temp) == key,
        _ => false,
    }
}

/// Whether any operand or place in the statement references `key` at all.
fn statement_references(statement: &MirStatement, key: StorageKey) -> bool {
    let mut scan = ReferenceScan { key, found: false };
    scan.visit_stmt(statement);
    scan.found
}

/// Whether any terminator operand references `key`.
fn terminator_references(terminator: &MirTerminator, key: StorageKey) -> bool {
    let mut scan = ReferenceScan { key, found: false };
    scan.visit_terminator(terminator);
    scan.found
}

/// Marks whether any visited place base or temporary equals the scan's key.
struct ReferenceScan {
    key: StorageKey,
    found: bool,
}

impl MirVisitor for ReferenceScan {
    fn visit_place(&mut self, place: &MirPlace) {
        if self.key.place_matches_base(place) {
            self.found = true;
        }
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if operand_reads(operand, self.key) {
            self.found = true;
        }
        walk_operand(self, operand);
    }
}

/// Fuse every proved chain in every host body. Returns the number of fused chains.
///
/// Refusals are silent: an unfusible chain keeps the launches it already lowers to,
/// and the pass never reports diagnostics. Synthesis overflow (no fresh function ID)
/// skips the chain the same way.
pub fn fuse_pure_device_chains(
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
    types: &TypeTable,
) -> usize {
    let host_ids: Vec<MirFunctionId> = program
        .functions
        .iter()
        .filter(|function| {
            function.shader_stage.is_none()
                && !function.is_async
                && !function.is_generator
                && function.error_ty.is_none()
        })
        .map(|function| function.id)
        .collect();
    let mut fused = 0;
    for host_id in host_ids {
        let rewrites = detect_chain_rewrites(program, metadata, types, host_id);
        if rewrites.is_empty() {
            continue;
        }
        fused += apply_chain_rewrites(program, metadata, rewrites);
    }
    fused
}

/// Detect every proved chain rewrite in `host_id`'s blocks.
fn detect_chain_rewrites(
    program: &MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
    types: &TypeTable,
    host_id: MirFunctionId,
) -> Vec<ChainRewrite> {
    let mut rewrites = Vec::new();
    let Some(host) = program.functions.iter().find(|f| f.id == host_id) else {
        return rewrites;
    };
    for block in &host.blocks {
        let statements = &block.statements;
        let mut start = 0;
        while start < statements.len() {
            if chain_link(program, metadata, types, &statements[start]).is_none() {
                start += 1;
                continue;
            }
            match walk_chain(program, metadata, types, host, block.id, statements, start) {
                Some(rewrite) => {
                    start = rewrite.window.end.max(start + 1);
                    rewrites.push(rewrite);
                }
                // Restart one statement past the rejected first link: the window may
                // still hold a shorter chain led by the second call.
                None => start += 1,
            }
        }
    }
    rewrites
}

/// The authored compute-stage kernel a call invokes, when it passes the link gates.
///
/// `None` leaves the call unlinked: not a kernel, not compositional, failable, lane
/// or `mut` parameters, a body with anything but whole-tensor elementwise statements
/// and constant copies, or a return that is not an `f32` tensor with literal extents.
fn chain_link(
    program: &MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
    types: &TypeTable,
    statement: &MirStatement,
) -> Option<MirFunctionId> {
    let MirStatementKind::Call {
        callee,
        destination: Some(destination),
        ..
    } = &statement.kind
    else {
        return None;
    };
    if StorageKey::of_place(destination).is_none() {
        return None;
    }
    let function = resolve_callee(program, callee)?;
    let row = metadata.get(&function.id)?;
    // Authored kernels only: a second lowering or inferred variant has no host call
    // contract of its own, and provenance stays with the source body.
    if row.origin != MirFunctionOrigin::Source || row.shader_stage != MirKernelShaderStage::Compute
    {
        return None;
    }
    // A backend-refused or width-refused link keeps its own launch, whose refusal
    // fact belongs to its own entry; a fused union would need its own admission proof.
    if row.refused_backends != MirRefusedBackends::default() || row.width_refusal.is_some() {
        return None;
    }
    if function.error_ty.is_some()
        || function.is_async
        || function.is_generator
        || function.blocks.len() != 1
    {
        return None;
    }
    // Read-only value parameters: the closure's writes are exactly each link's
    // returned tensor, so dropping an intermediate launch drops no write a program
    // could observe.
    if !function
        .params
        .iter()
        .all(|param| matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref))
    {
        return None;
    }
    let block = function.blocks.first()?;
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))) {
        return None;
    }
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::RuntimeCall { destination, call } => {
                if !matches!(call.intrinsic, MirIntrinsic::TensorLift(_)) {
                    return None;
                }
                let Some(place) = destination else {
                    return None;
                };
                if StorageKey::of_place(place).is_none() {
                    return None;
                }
            }
            MirStatementKind::Assign { place, value } => {
                if StorageKey::of_place(place).is_none() {
                    return None;
                }
                match &value.kind {
                    MirValueKind::Operand(
                        MirOperand::Place(_) | MirOperand::Temp(_) | MirOperand::Constant(_),
                    ) => {}
                    _ => return None,
                }
            }
            // A link body's own device calls were already composed away; anything
            // left here is a shape the fusion proof does not cover.
            _ => return None,
        }
    }
    static_f32_tensor_dims(function.return_ty, types)?;
    Some(function.id)
}

fn resolve_callee<'a>(program: &'a MirProgram, callee: &MirCallee) -> Option<&'a MirFunction> {
    match callee {
        MirCallee::Function(id) => program.functions.iter().find(|f| f.id == *id),
        MirCallee::Definition { source, .. } => program
            .functions
            .iter()
            .find(|function| function.source == Some(*source)),
        MirCallee::Closure(_) | MirCallee::Value(_) => None,
    }
}

/// The `f32` literal extents of a tensor type, or `None` for anything else.
fn static_f32_tensor_dims(ty: MirType, types: &TypeTable) -> Option<Vec<u64>> {
    let Type::Tensor(element, shape) = types.get(ty.semantic_id()) else {
        return None;
    };
    if !matches!(
        types.get(*element),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ) {
        return None;
    }
    let literal = |expr: &IndexExpr| match expr {
        IndexExpr::Literal(count) => Some(*count),
        _ => None,
    };
    match types.get_index(*shape) {
        IndexExpr::Literal(count) => Some(vec![*count]),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|&dim| literal(types.get_index(dim)))
            .collect(),
        _ => None,
    }
}

/// Whether every argument is a bare place, a bare temporary, or a constant.
fn args_are_chain_operands(args: &[MirOperand]) -> bool {
    args.iter().all(|arg| match arg {
        MirOperand::Place(place) => StorageKey::of_place(place).is_some(),
        MirOperand::Temp(_) | MirOperand::Constant(_) => true,
        _ => false,
    })
}

/// One absorbed statement's window position and clone.
struct Absorbed {
    index: usize,
    statement: MirStatement,
}

/// One step's verdict for a statement met inside a chain window.
enum Step {
    /// The statement extends the chain with this gated link.
    Extend(MirFunctionId),
    /// The statement copies the current result into bare storage at this key.
    Binding(StorageKey),
    /// The statement is a fact of the fused call's arguments; it survives unless
    /// it references a dropped intermediate.
    Absorb,
    /// The statement refuses the chain outright.
    Refuse,
}

/// Flow state carried into [`step_verdict`] while walking a candidate chain.
struct StepState<'a> {
    flow_key: StorageKey,
    last_dest_key: StorageKey,
    pendings: &'a [(usize, StorageKey)],
    dropped: &'a [StorageKey],
    read_keys: &'a [StorageKey],
}

impl StepState<'_> {
    /// Whether `arg` reads any storage identity that will be eliminated when the
    /// chain extends past the current link: already-dropped intermediates, the
    /// current link's raw destination, or any pending binding copy of it.
    fn reads_eliminated(&self, arg: &MirOperand) -> bool {
        self.dropped.iter().any(|key| operand_reads(arg, *key))
            || operand_reads(arg, self.last_dest_key)
            || self
                .pendings
                .iter()
                .any(|(_, key)| operand_reads(arg, *key))
    }

    /// Whether `statement` references any intermediate or pending result storage.
    fn statement_touches_chain(&self, statement: &MirStatement) -> bool {
        statement_references(statement, self.flow_key)
            || statement_references(statement, self.last_dest_key)
            || self
                .pendings
                .iter()
                .any(|(_, key)| statement_references(statement, *key))
            || self
                .dropped
                .iter()
                .any(|key| statement_references(statement, *key))
    }
}

/// Classify `statement` against the chain's current flow state.
fn step_verdict(
    program: &MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
    types: &TypeTable,
    statement: &MirStatement,
    state: &StepState<'_>,
) -> Step {
    match &statement.kind {
        MirStatementKind::Call { args, .. } => {
            // Exactly one argument reads the flow result, every argument is a
            // chain operand the closure can take, and no non-consumed argument
            // reads an eliminated result or binding alias (already dropped or
            // pending on the current link).
            let mut consumed_pos = None;
            let mut consumed_count = 0usize;
            for (index, arg) in args.iter().enumerate() {
                if operand_reads(arg, state.flow_key) {
                    consumed_pos = Some(index);
                    consumed_count += 1;
                }
            }
            let rereads_eliminated = consumed_pos.is_some_and(|pos| {
                args.iter()
                    .enumerate()
                    .any(|(index, arg)| index != pos && state.reads_eliminated(arg))
            });
            let link =
                if consumed_count == 1 && !rereads_eliminated && args_are_chain_operands(args) {
                    chain_link(program, metadata, types, statement)
                } else {
                    None
                };
            match link {
                Some(link) => Step::Extend(link),
                // Any other call between launches refuses: it may be a launch whose
                // ordering or effects the fusion would move.
                None => Step::Refuse,
            }
        }
        MirStatementKind::Assign { place, value }
            if matches!(
                &value.kind,
                MirValueKind::Operand(operand) if operand_reads(operand, state.flow_key)
            ) =>
        {
            match StorageKey::of_place(place) {
                Some(key) => Step::Binding(key),
                None => Step::Refuse,
            }
        }
        _ => {
            // A whole-tensor shape check or a constant copy survives as a fact of
            // the fused call's arguments unless it touches a dropped intermediate,
            // or it is a copy into storage a walked link reads: hoisting that copy
            // ahead of the fused call would change what the link reads. Anything
            // unmodeled refuses.
            let recognized = match &statement.kind {
                MirStatementKind::Assign {
                    value:
                        radix_mir::MirValue {
                            kind: MirValueKind::Operand(MirOperand::Constant(_)),
                            ..
                        },
                    ..
                } => true,
                MirStatementKind::RuntimeCall {
                    destination: None,
                    call,
                } => {
                    matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_))
                }
                _ => false,
            };
            let writes_read_storage = match &statement.kind {
                MirStatementKind::Assign { place, .. } => state
                    .read_keys
                    .iter()
                    .any(|key| key.place_matches_base(place)),
                _ => false,
            };
            if recognized && !writes_read_storage && !state.statement_touches_chain(statement) {
                Step::Absorb
            } else {
                Step::Refuse
            }
        }
    }
}

/// The chain led by the gated link at `start`, or `None` when the walk refuses.
fn walk_chain(
    program: &MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
    types: &TypeTable,
    host: &MirFunction,
    block_id: MirBlockId,
    statements: &[MirStatement],
    start: usize,
) -> Option<ChainRewrite> {
    let first_link = chain_link(program, metadata, types, &statements[start])?;
    let first_tier = metadata.get(&first_link)?.tier;
    if !args_are_chain_operands(&call_args(&statements[start])?) {
        return None;
    }
    let mut links = vec![first_link];
    let mut link_args = vec![call_args(&statements[start])?];
    let mut call_spans = vec![statements[start].span];
    // Storage identities of the intermediates fused away: each consumed link's
    // destination and every binding copy that carried the value onward.
    let mut dropped: Vec<StorageKey> = Vec::new();
    // Storage every walked link reads as an argument, so a survivor that writes
    // one of them refuses instead of changing a link's input.
    let mut read_keys: Vec<StorageKey> = args_read_keys(&link_args[0]);
    let mut consumed: Vec<usize> = Vec::new();
    let mut absorbed: Vec<Absorbed> = Vec::new();
    // Binding copies since the last link: consumed intermediates when a link
    // extends, or the chain's final bindings, which stay outside the window.
    let mut pendings: Vec<(usize, StorageKey)> = Vec::new();
    let mut flow_key = StorageKey::of_place(&link_destination(&statements[start])?)?;
    let mut last_dest_key = flow_key;
    let mut cursor = start + 1;

    let window_end = loop {
        let Some(statement) = statements.get(cursor) else {
            // End of block: pending bindings are final bindings, outside the window.
            break pendings.first().map_or(cursor, |(index, _)| *index);
        };
        let state = StepState {
            flow_key,
            last_dest_key,
            pendings: &pendings,
            dropped: &dropped,
            read_keys: &read_keys,
        };
        match step_verdict(program, metadata, types, statement, &state) {
            Step::Extend(link) => {
                let row = metadata.get(&link)?;
                if row.tier != first_tier {
                    return None;
                }
                let args = call_args(statement)?;
                let position = args.iter().position(|arg| operand_reads(arg, flow_key))?;
                let destination = link_destination(statement)?;
                // The consumed link's result becomes an intermediate: its raw
                // destination and every binding copy that carried the value onward
                // disappear with the pair.
                dropped.push(last_dest_key);
                dropped.extend(pendings.iter().map(|(_, key)| *key));
                pendings.clear();
                consumed.push(position);
                links.push(link);
                link_args.push(args.clone());
                call_spans.push(statement.span);
                read_keys.extend(args_read_keys(&args));
                flow_key = StorageKey::of_place(&destination)?;
                last_dest_key = flow_key;
                cursor += 1;
            }
            Step::Binding(key) => {
                pendings.push((cursor, key));
                flow_key = key;
                cursor += 1;
            }
            Step::Absorb => {
                absorbed.push(Absorbed {
                    index: cursor,
                    statement: statement.clone(),
                });
                cursor += 1;
            }
            Step::Refuse => return None,
        }
    };

    if links.len() < 2 || window_end <= start {
        return None;
    }
    let window = start..window_end;
    let last_index = window_end - 1;
    let span = statements[last_index].span;
    let Some(MirStatementKind::Call {
        destination: Some(result_place),
        ..
    }) = Some(&statements[last_index].kind)
    else {
        return None;
    };

    // Every dropped intermediate must be dead outside the window: any statement in
    // another block, or outside the window in this block, that reads or writes it
    // keeps the chain unfused.
    for key in &dropped {
        for block in &host.blocks {
            let window = (block.id == block_id).then_some(&window);
            for (index, statement) in block.statements.iter().enumerate() {
                if window.is_some_and(|chain_window| chain_window.contains(&index)) {
                    continue;
                }
                if statement_references(statement, *key) {
                    return None;
                }
            }
            if terminator_references(&block.terminator, *key) {
                return None;
            }
        }
    }

    // Survivors are the absorbed statements inside the window that reference no
    // dropped intermediate: a binding or shape check serving a dropped intermediate
    // is removed with it, and absorbed statements past the window stay untouched.
    let survivors: Vec<MirStatement> = absorbed
        .iter()
        .filter(|absorbed| window.contains(&absorbed.index))
        .filter(|absorbed| {
            dropped
                .iter()
                .all(|key| !statement_references(&absorbed.statement, *key))
        })
        .map(|absorbed| absorbed.statement.clone())
        .collect();

    let last_link = links[links.len() - 1];
    let return_ty = resolve_callee(program, &MirCallee::Function(last_link))?.return_ty;
    Some(ChainRewrite {
        host: host.id,
        block: block_id,
        window,
        survivors,
        spec: ChainSpec {
            host: host.id,
            links,
            link_args,
            call_spans,
            consumed,
            result_place: result_place.clone(),
            tier: first_tier,
            span,
            parent: first_link,
            return_ty,
        },
    })
}

/// The arguments of a call statement.
fn call_args(statement: &MirStatement) -> Option<Vec<MirOperand>> {
    match &statement.kind {
        MirStatementKind::Call { args, .. } => Some(args.clone()),
        _ => None,
    }
}

/// The storage identities a link call reads: every bare place and temporary among
/// its arguments. Constants read nothing.
fn args_read_keys(args: &[MirOperand]) -> Vec<StorageKey> {
    args.iter()
        .filter_map(|arg| match arg {
            MirOperand::Place(place) => StorageKey::of_place(place),
            MirOperand::Temp(temp) => Some(StorageKey::Temp(*temp)),
            _ => None,
        })
        .collect()
}

/// The destination place of a chain link's call.
fn link_destination(statement: &MirStatement) -> Option<MirPlace> {
    match &statement.kind {
        MirStatementKind::Call {
            destination: Some(place),
            ..
        } => Some(place.clone()),
        _ => None,
    }
}

/// Apply `rewrites`, synthesizing one closure per rewrite. Returns the applied count.
fn apply_chain_rewrites(
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
    mut rewrites: Vec<ChainRewrite>,
) -> usize {
    // Apply each block's rewrites from the last window to the first: splicing an
    // earlier window would shift the statements a later window still indexes.
    rewrites.sort_by(|left, right| {
        (left.host, left.block, left.window.start).cmp(&(
            right.host,
            right.block,
            right.window.start,
        ))
    });
    let mut fused = 0;
    while let Some(rewrite) = rewrites.pop() {
        // One fresh function ID per rewrite, allocated in apply order.
        let Ok(id) = MirProgram::allocate_function_id(&program.functions) else {
            break;
        };
        let Some(closure) = realize_closure(program, id, &rewrite.spec) else {
            break;
        };
        let (function, fused_args) = closure;
        let Some(host) = program
            .functions
            .iter_mut()
            .find(|function| function.id == rewrite.host)
        else {
            break;
        };
        let Some(block) = host
            .blocks
            .iter_mut()
            .find(|block| block.id == rewrite.block)
        else {
            break;
        };
        let fused_call = MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(rewrite.spec.result_place.clone()),
                callee: MirCallee::Function(id),
                args: fused_args,
            },
            span: rewrite.spec.span,
        };
        let mut replacement = rewrite.survivors.clone();
        replacement.push(fused_call);
        block.statements.splice(rewrite.window.clone(), replacement);
        program.functions.push(function);
        metadata.insert(
            id,
            closure_metadata(id, rewrite.spec.parent, rewrite.spec.tier),
        );
        fused += 1;
    }
    fused
}

/// Realize the synthetic closure for `spec`: parameter slots for the host storage
/// the links pass, one result temp per link, and the unexpanded link-call sequence.
/// Returns the closure function and the fused call's host arguments, one per
/// parameter slot in slot order.
fn realize_closure(
    program: &MirProgram,
    id: MirFunctionId,
    spec: &ChainSpec,
) -> Option<(MirFunction, Vec<MirOperand>)> {
    let host = program
        .functions
        .iter()
        .find(|candidate| candidate.id == spec.host)?;
    let span = spec.span;
    // Parameter slots for the distinct host storage the links pass, in first-use
    // order; constants ride inline in the closure body and need no slot. The fused
    // call's arguments follow the slot order, so each slot's host operand is kept
    // beside the slot as it is created.
    let mut slots = ClosureSlots::default();
    let mut mapped: Vec<Vec<MirOperand>> = Vec::with_capacity(spec.links.len());
    for (link_index, args) in spec.link_args.iter().enumerate() {
        let mut row = Vec::with_capacity(args.len());
        for (position, arg) in args.iter().enumerate() {
            if link_index > 0 && spec.consumed.get(link_index - 1) == Some(&position) {
                // The consumed intermediate is the previous link's result temp.
                row.push(MirOperand::Temp(MirTempId(link_index as u32 - 1)));
                continue;
            }
            match arg {
                MirOperand::Constant(_) => row.push(arg.clone()),
                MirOperand::Temp(temp) => {
                    let key = StorageKey::Temp(*temp);
                    let ty = host_storage_type(host, key)?;
                    let slot = slots.slot_for(key, &ty, arg, span);
                    row.push(MirOperand::Place(MirPlace::local(slot)));
                }
                MirOperand::Place(place) => {
                    let key = StorageKey::of_place(place)?;
                    let ty = host_storage_type(host, key)?;
                    let slot = slots.slot_for(key, &ty, arg, span);
                    row.push(MirOperand::Place(MirPlace::local(slot)));
                }
                _ => return None,
            }
        }
        mapped.push(row);
    }
    // One result temp per link; link k's result is `Temp(k)`.
    let temps: Vec<MirTemp> = spec
        .links
        .iter()
        .enumerate()
        .map(|(index, link)| {
            let ty = resolve_callee(program, &MirCallee::Function(*link))?.return_ty;
            Some(MirTemp {
                id: MirTempId(index as u32),
                ty,
                span,
            })
        })
        .collect::<Option<_>>()?;
    let statements: Vec<MirStatement> = spec
        .links
        .iter()
        .enumerate()
        .map(|(index, link)| MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(MirPlace::temp(MirTempId(index as u32))),
                callee: MirCallee::Function(*link),
                args: mapped[index].clone(),
            },
            span: spec.call_spans[index],
        })
        .collect();
    let terminator = MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::temp(MirTempId(
            (spec.links.len() as u32).saturating_sub(1),
        ))))),
        span,
    };
    let function = MirFunction {
        id,
        source: None,
        name: None,
        params: slots.params,
        locals: slots.locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator,
            span,
        }],
        return_ty: spec.return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span,
    };
    Some((function, slots.param_args))
}

/// Distinct host-argument parameter slots for a synthesized chain closure.
/// Keeps `slots`, `params`, `locals`, and `param_args` aligned one-to-one.
#[derive(Default)]
struct ClosureSlots {
    slots: BTreeMap<StorageKey, MirLocalId>,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    param_args: Vec<MirOperand>,
}

impl ClosureSlots {
    /// The parameter slot for `key`, creating it and recording its host argument on first use.
    fn slot_for(
        &mut self,
        key: StorageKey,
        ty: &MirType,
        arg: &MirOperand,
        span: Span,
    ) -> MirLocalId {
        if let Some(slot) = self.slots.get(&key) {
            return *slot;
        }
        let slot = MirLocalId(u32::try_from(self.slots.len()).unwrap_or(u32::MAX));
        self.slots.insert(key, slot);
        self.params.push(MirParam {
            local: slot,
            name: None,
            ty: *ty,
            mode: MirParamMode::Owned,
            span,
        });
        // A parameter slot recurs in the locals row with the same semantic type.
        self.locals.push(MirLocal {
            id: slot,
            name: None,
            ty: *ty,
            mutable: false,
            span,
        });
        self.param_args.push(arg.clone());
        slot
    }
}

/// The declared type of `key` in `host`, across parameters, locals, and temps.
fn host_storage_type(host: &MirFunction, key: StorageKey) -> Option<MirType> {
    match key {
        StorageKey::Local(local) => host
            .params
            .iter()
            .find(|param| param.local == local)
            .map(|param| param.ty)
            .or_else(|| {
                host.locals
                    .iter()
                    .find(|candidate| candidate.id == local)
                    .map(|candidate| candidate.ty)
            }),
        StorageKey::Temp(temp) => host
            .temps
            .iter()
            .find(|candidate| candidate.id == temp)
            .map(|candidate| candidate.ty),
    }
}

/// The synthetic closure's metadata row, mirroring the scan closure's shape.
fn closure_metadata(
    id: MirFunctionId,
    parent: MirFunctionId,
    tier: KernelTier,
) -> MirDeviceFunctionMetadata {
    MirDeviceFunctionMetadata {
        identity: MirSyntheticFunctionIdentity {
            parent,
            ordinal: id.0.saturating_sub(parent.0),
        },
        role: MirDeviceRole::Kernel,
        shader_stage: MirKernelShaderStage::Compute,
        visibility: MirFunctionVisibility::Private,
        origin: MirFunctionOrigin::SyntheticKernelClosure,
        lane_domain_local: None,
        lane_domain_field: None,
        lane_region_mode: Default::default(),
        group_outer_axes: None,
        refused_backends: MirRefusedBackends::default(),
        width_refusal: None,
        tier,
        prelaunch: None,
        symbol_suffix: None,
        hidden_size_start: None,
    }
}

#[cfg(test)]
#[path = "device_chain_fusion_test.rs"]
mod tests;
