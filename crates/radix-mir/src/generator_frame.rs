//! Target-neutral lowering of a lazy generator to a frame state machine.
//!
//! A lazy generator suspends at `cede`, and a target emitter cannot run such a
//! body directly because the suspension point is a statement, not a CFG exit.
//! This module owns the shared rewrite: [`analyze_generator`] records the frame
//! slots and yield states, and [`lower_generator`] replaces the generator body
//! with an initializer plus a resumable function:
//!
//! * `G_init(args) -> frame` stores the parameters, state zero and a layout
//!   default for every other frame slot in a caller-described record value.
//! * `G_resume(frame, out) -> status` dispatches on the frame's state slot,
//!   restores the locals definitely assigned at that yield, writes a yielded
//!   value to `out`, stores the continuation state and those same locals back
//!   into the frame, and returns a status: yielded, done or error.
//!
//! Yield states are numbered in cede source order: state `0` is the entry and
//! each cede continuation follows as `1..=n`. The reserved done state is `-1`;
//! every normal or alternate return stores it before returning, and it is the
//! dispatch default so an exhausted generator stays exhausted. Parameters and
//! every local retained by the plan live in the frame; the `i32` state slot is
//! part of the same record.
//!
//! Slot save and restore are limited to slots definitely assigned on every path
//! to the yield. A slot first assigned after a yield, or only on one branch, is
//! never read from uninitialized storage; its frame field keeps the caller's
//! layout default until a later yield saves it. The initializer likewise reads
//! only its parameters, state zero and the caller's defaults, never an
//! unassigned local or temporary.
//!
//! The frame record type is supplied by the caller as a [`GeneratorFrameLayout`]
//! because the MIR type arena belongs to the surrounding phase. This module
//! reads and writes existing typed slots; it never invents a semantic type
//! handle, mutates an interner, or depends on a target emitter.

use crate::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirConstant,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand,
    MirParam, MirParamMode, MirPlace, MirProjection, MirStatement, MirStatementKind, MirSwitchCase,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_lexer::Symbol;
use std::collections::{HashMap, HashSet};

/// A field retained in a generator frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorFrameField {
    /// Existing local whose value is retained.
    pub local: MirLocalId,
    /// Whether this local is a formal parameter (parameters are always retained).
    pub parameter: bool,
}

/// One yield point, numbered in deterministic MIR source storage order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorYieldState {
    /// State value to dispatch to after this yield.
    pub state: i32,
    /// Block containing the yield call.
    pub block: crate::MirBlockId,
    /// Statement index containing the yield call.
    pub statement: usize,
}

/// Frame-layout and dispatch analysis for a generator function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratorFramePlan {
    /// All frame-retained parameter/local slots, in declaration order.
    pub fields: Vec<GeneratorFrameField>,
    /// Temporaries retained across a suspension, in declaration order.
    pub temps: Vec<MirTempId>,
    /// State zero is the initial entry state; yield continuations start at one.
    pub yields: Vec<GeneratorYieldState>,
    /// Reserved terminal state.
    pub done_state: i32,
}

/// Record layout the caller supplies for the frame value.
///
/// `fields` is parallel to [`GeneratorFramePlan::fields`]; entry `i` names the
/// record field that carries the type of `plan.fields[i].local`.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorFrameLayout {
    /// Semantic record type of the frame value.
    pub frame_ty: MirType,
    /// Record field carrying the `i32` dispatch state.
    pub state_field: Symbol,
    /// Semantic type of the state field.
    pub state_ty: MirType,
    /// Record fields parallel to the plan's retained slots.
    pub fields: Vec<Symbol>,
    /// Record fields parallel to the plan's retained temporaries.
    pub temp_fields: Vec<Symbol>,
    /// Initial value of each retained slot, parallel to `fields`.
    ///
    /// A parameter field is initialized from the parameter itself; every other
    /// field starts at this caller-supplied layout default. The value must be
    /// assignable to the slot type. The machine never reads a default that a
    /// yield has not replaced, because save and restore cover only definitely
    /// assigned slots.
    pub defaults: Vec<MirOperand>,
    /// Initial value of each retained temporary, parallel to `temp_fields`.
    pub temp_defaults: Vec<MirOperand>,
    /// Status type returned by the resume function.
    pub status_ty: MirType,
    /// Status value stored when a resume call yields.
    pub yielded: i64,
    /// Status value stored when the body reaches its normal exit.
    pub done: i64,
    /// Status value stored when the body reaches its alternate exit.
    pub error: i64,
    /// Identity allocated for the resume function.
    pub resume_id: MirFunctionId,
}

/// The two functions produced by [`lower_generator`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorFrameMachine {
    /// Planning facts used to build the machine.
    pub plan: GeneratorFramePlan,
    /// Initializer: parameters to frame.
    pub init: MirFunction,
    /// Resumable body: frame plus yielded slot to status.
    pub resume: MirFunction,
    /// State dispatch entry value.
    pub entry_state: i32,
    /// State dispatch default value.
    pub done_state: i32,
}

/// A caller layout that does not describe the analyzed plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeneratorFrameError {
    /// Field names and planned retained slots differ in length.
    FieldCount {
        /// Retained slots in the plan.
        planned: usize,
        /// Field names supplied by the caller.
        named: usize,
    },
    /// Retained temporary names and planned temporaries differ in length.
    TempFieldCount {
        /// Retained temporaries in the plan.
        planned: usize,
        /// Field names supplied by the caller.
        named: usize,
    },
    /// Retained slot defaults and named fields differ in length.
    DefaultCount {
        /// Named retained slots.
        fields: usize,
        /// Defaults supplied by the caller.
        defaults: usize,
    },
    /// Retained temporary defaults and named fields differ in length.
    TempDefaultCount {
        /// Named retained temporaries.
        fields: usize,
        /// Defaults supplied by the caller.
        defaults: usize,
    },
    /// A retained local has no declared parameter or local type.
    MissingLocalType(MirLocalId),
    /// The generator has no entry block to resume.
    EmptyFunction,
}

impl std::fmt::Display for GeneratorFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FieldCount { planned, named } => write!(
                f,
                "generator frame layout names {named} fields for {planned} retained slots"
            ),
            Self::TempFieldCount { planned, named } => write!(
                f,
                "generator frame layout names {named} fields for {planned} retained temporaries"
            ),
            Self::DefaultCount { fields, defaults } => write!(
                f,
                "generator frame layout supplies {defaults} defaults for {fields} retained slots"
            ),
            Self::TempDefaultCount { fields, defaults } => write!(
                f,
                "generator frame layout supplies {defaults} defaults for {fields} retained temporaries"
            ),
            Self::MissingLocalType(local) => {
                write!(f, "generator retained local {} has no type", local.0)
            }
            Self::EmptyFunction => write!(f, "generator has no entry block"),
        }
    }
}

impl std::error::Error for GeneratorFrameError {}

/// Analyze the frame requirements of a generator.
///
/// The conservative liveness rule retains every declared local and temporary
/// when at least one yield exists. This is safe in the presence of CFG joins and
/// loops; a later refinement may omit slots proven dead across every yield.
/// Parameters remain in the frame even in a no-yield function because they are
/// part of its input state.
#[must_use]
pub fn analyze_generator(function: &MirFunction) -> GeneratorFramePlan {
    let mut fields = Vec::new();
    for param in &function.params {
        if !fields
            .iter()
            .any(|field: &GeneratorFrameField| field.local == param.local)
        {
            fields.push(GeneratorFrameField {
                local: param.local,
                parameter: true,
            });
        }
    }

    let mut yields = Vec::new();
    for block in &function.blocks {
        for (statement, stmt) in block.statements.iter().enumerate() {
            if matches!(&stmt.kind, crate::MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Suspend))
            {
                let state = i32::try_from(yields.len() + 1).unwrap_or(i32::MAX);
                yields.push(GeneratorYieldState {
                    state,
                    block: block.id,
                    statement,
                });
            }
        }
    }

    let temps = if yields.is_empty() {
        Vec::new()
    } else {
        function.temps.iter().map(|temp| temp.id).collect()
    };

    if !yields.is_empty() {
        for local in &function.locals {
            if !fields.iter().any(|field| field.local == local.id) {
                fields.push(GeneratorFrameField {
                    local: local.id,
                    parameter: false,
                });
            }
        }
    }

    GeneratorFramePlan {
        fields,
        temps,
        yields,
        done_state: -1,
    }
}

/// Rewrite a lazy generator into an initializer and a resume state machine.
///
/// The input is cloned, never mutated. `G_init` keeps the original function
/// identity and parameters, returns the caller's frame record, and stores state
/// zero plus every retained parameter slot. `G_resume` takes the frame and the
/// yielded-value slot, restores retained slots, and dispatches on the frame
/// state. Each cede becomes a yield exit that writes its argument to the yielded
/// slot, stores the continuation state and all retained slots into the frame,
/// and returns the yielded status. Normal returns carry the done status and
/// alternate returns carry the error status; state `-1` is the done default.
///
/// Returns an error when the caller's field names do not match the analyzed
/// plan or a retained slot has no type. No I/O or target decision occurs here.
///
/// # Errors
///
/// Returns a [`GeneratorFrameError`] for a field-count, field-name, or
/// untyped-slot mismatch between the function and its frame layout.
pub fn lower_generator(
    function: &MirFunction,
    layout: &GeneratorFrameLayout,
) -> Result<GeneratorFrameMachine, GeneratorFrameError> {
    let plan = analyze_generator(function);
    if layout.fields.len() != plan.fields.len() {
        return Err(GeneratorFrameError::FieldCount {
            planned: plan.fields.len(),
            named: layout.fields.len(),
        });
    }
    if layout.temp_fields.len() != plan.temps.len() {
        return Err(GeneratorFrameError::TempFieldCount {
            planned: plan.temps.len(),
            named: layout.temp_fields.len(),
        });
    }
    if layout.defaults.len() != plan.fields.len() {
        return Err(GeneratorFrameError::DefaultCount {
            fields: plan.fields.len(),
            defaults: layout.defaults.len(),
        });
    }
    if layout.temp_defaults.len() != plan.temps.len() {
        return Err(GeneratorFrameError::TempDefaultCount {
            fields: plan.temps.len(),
            defaults: layout.temp_defaults.len(),
        });
    }
    if function.blocks.is_empty() {
        return Err(GeneratorFrameError::EmptyFunction);
    }

    // Which slots are definitely assigned on every path to each yield. Save and
    // restore use only this set, so neither the initializer nor a continuation
    // reads a slot the current path has not written.
    let yielded_slots = definitely_assigned_at_yields(function);

    // Inserted assignments define their own values; keep them out of the ID
    // namespace the preserved statements use for cross-statement references.
    let mut next_value = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. } => Some(value.id.0),
            _ => None,
        })
        .max()
        .map_or(0, |id| id.saturating_add(1));
    let mut assign = |place: MirPlace,
                      value: MirOperand,
                      ty: MirType,
                      span: radix_lexer::Span|
     -> MirStatement {
        let id = MirValueId(next_value);
        next_value = next_value.saturating_add(1);
        assign_statement(id, place, value, ty, span)
    };

    let mut next_local = function
        .params
        .iter()
        .map(|param| param.local.0)
        .chain(function.locals.iter().map(|local| local.id.0))
        .max()
        .map_or(0, |id| id.saturating_add(1));
    let mut take_local = || {
        let id = MirLocalId(next_local);
        next_local = next_local.saturating_add(1);
        id
    };

    let yielded_ty = first_cede_return_ty(function).unwrap_or(function.return_ty);

    let mut init = function.clone();
    init.is_generator = false;
    init.is_async = false;
    init.error_ty = None;
    init.return_ty = layout.frame_ty;
    let init_frame = take_local();
    init.locals.push(MirLocal {
        id: init_frame,
        name: None,
        ty: layout.frame_ty,
        mutable: true,
        span: function.span,
    });
    let mut init_fields = Vec::with_capacity(plan.fields.len() + 1);
    init_fields.push(MirNamedOperand {
        name: layout.state_field,
        value: MirOperand::Constant(MirConstant::Int(0)),
    });
    for ((field, name), default) in plan.fields.iter().zip(&layout.fields).zip(&layout.defaults) {
        let value = if field.parameter {
            MirOperand::Place(MirPlace::local(field.local))
        } else {
            default.clone()
        };
        init_fields.push(MirNamedOperand { name: *name, value });
    }
    for (name, default) in layout.temp_fields.iter().zip(&layout.temp_defaults) {
        init_fields.push(MirNamedOperand {
            name: *name,
            value: default.clone(),
        });
    }
    init.blocks = vec![MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(init_frame),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: layout.frame_ty,
                    fields: MirAggregateFields::Named(init_fields),
                },
            },
            span: function.span,
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(init_frame)))),
            span: function.span,
        },
        span: function.span,
    }];

    let mut resume = function.clone();
    resume.id = layout.resume_id;
    resume.name = None;
    resume.is_generator = false;
    resume.is_async = false;
    resume.return_ty = layout.status_ty;
    resume.error_ty = None;
    resume.params.clear();
    let frame_local = take_local();
    let yielded_local = take_local();
    resume.params.push(MirParam {
        local: frame_local,
        name: None,
        ty: layout.frame_ty,
        mode: MirParamMode::MutRef,
        span: function.span,
    });
    resume.params.push(MirParam {
        local: yielded_local,
        name: None,
        ty: yielded_ty,
        mode: MirParamMode::MutRef,
        span: function.span,
    });
    for (id, ty) in [(frame_local, layout.frame_ty), (yielded_local, yielded_ty)] {
        resume.locals.push(MirLocal {
            id,
            name: None,
            ty,
            mutable: true,
            span: function.span,
        });
    }

    // Every block ID is fresh so a loop edge back to the original entry never
    // re-enters the state-zero parameter restore.
    let mut next_block = function
        .blocks
        .iter()
        .map(|block| block.id.0)
        .max()
        .map_or(1, |id| id.saturating_add(1))
        .max(1);
    let mut take_block = || {
        let id = MirBlockId(next_block);
        next_block = next_block.saturating_add(1);
        id
    };

    let entry_original = function
        .blocks
        .iter()
        .find(|block| block.id == MirBlockId(0))
        .or_else(|| function.blocks.first())
        .map(|block| block.id);

    // Allocate each original block's first segment before any terminator is
    // rewritten, so forward edges resolve through the same map as back edges.
    let mut first_segment: HashMap<MirBlockId, MirBlockId> = HashMap::new();
    for block in &function.blocks {
        first_segment
            .entry(block.id)
            .or_insert_with(&mut take_block);
    }
    let mut blocks: Vec<MirBlock> = Vec::new();
    let mut dispatch: Vec<MirSwitchCase> = Vec::new();
    let mut state = 0_i32;

    for block in &function.blocks {
        let mut segment = first_segment[&block.id];
        let mut statements: Vec<MirStatement> = Vec::new();

        for (statement_index, stmt) in block.statements.iter().enumerate() {
            let is_cede = matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Suspend)
            );
            if !is_cede {
                statements.push(stmt.clone());
                continue;
            }
            let (yield_arg, cede_destination, cede_ty) = match &stmt.kind {
                MirStatementKind::RuntimeCall { destination, call }
                    if matches!(call.intrinsic, MirIntrinsic::Suspend) =>
                {
                    (
                        call.args.first().cloned(),
                        destination.clone(),
                        call.return_ty,
                    )
                }
                _ => (None, None, yielded_ty),
            };

            state = state.saturating_add(1);
            if let Some(arg) = yield_arg {
                statements.push(assign(
                    MirPlace::local(yielded_local),
                    arg,
                    yielded_ty,
                    stmt.span,
                ));
            }
            statements.push(assign(
                frame_place(frame_local, layout.state_field),
                MirOperand::Constant(MirConstant::Int(i64::from(state))),
                layout.state_ty,
                stmt.span,
            ));
            let assigned = yielded_slots
                .get(&(block.id, statement_index))
                .cloned()
                .unwrap_or_default();
            for (field, name) in plan.fields.iter().zip(&layout.fields) {
                if !assigned.contains(&FrameSlot::Local(field.local)) {
                    continue;
                }
                let ty = local_ty(function, field.local)?;
                statements.push(assign(
                    frame_place(frame_local, *name),
                    MirOperand::Place(MirPlace::local(field.local)),
                    ty,
                    stmt.span,
                ));
            }
            for (temp, name) in plan.temps.iter().zip(&layout.temp_fields) {
                if !assigned.contains(&FrameSlot::Temp(*temp)) {
                    continue;
                }
                let ty = temp_ty(function, *temp)?;
                statements.push(assign(
                    frame_place(frame_local, *name),
                    MirOperand::Temp(*temp),
                    ty,
                    stmt.span,
                ));
            }
            blocks.push(MirBlock {
                id: segment,
                statements: std::mem::take(&mut statements),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        layout.yielded,
                    )))),
                    span: stmt.span,
                },
                span: block.span,
            });

            segment = take_block();
            dispatch.push(MirSwitchCase {
                value: MirConstant::Int(i64::from(state)),
                target: segment,
            });
            // A resumed segment restores every slot definitely assigned at
            // this yield, using the same set the yield exit saved.
            let assigned = yielded_slots
                .get(&(block.id, statement_index))
                .cloned()
                .unwrap_or_default();
            for (field, name) in plan.fields.iter().zip(&layout.fields) {
                if !assigned.contains(&FrameSlot::Local(field.local)) {
                    continue;
                }
                let ty = local_ty(function, field.local)?;
                statements.push(assign(
                    MirPlace::local(field.local),
                    MirOperand::Place(frame_place(frame_local, *name)),
                    ty,
                    stmt.span,
                ));
            }
            for (temp, name) in plan.temps.iter().zip(&layout.temp_fields) {
                if !assigned.contains(&FrameSlot::Temp(*temp)) {
                    continue;
                }
                let ty = temp_ty(function, *temp)?;
                statements.push(assign(
                    MirPlace::temp(*temp),
                    MirOperand::Place(frame_place(frame_local, *name)),
                    ty,
                    stmt.span,
                ));
            }
            // The suspended cede returns the vacuum carrier when it resumes; its
            // destination temp must exist for the continuation that reads it.
            if let Some(destination) = cede_destination {
                statements.push(assign(
                    destination,
                    MirOperand::Constant(MirConstant::Unit),
                    cede_ty,
                    stmt.span,
                ));
            }
        }

        // An exhausted cursor must stay exhausted: store the reserved done
        // state before every normal or alternate return so a later resume
        // dispatches to the done default instead of re-entering the body.
        if matches!(
            block.terminator.kind,
            MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_)
        ) {
            statements.push(assign(
                frame_place(frame_local, layout.state_field),
                MirOperand::Constant(MirConstant::Int(i64::from(plan.done_state))),
                layout.state_ty,
                block.terminator.span,
            ));
        }
        blocks.push(MirBlock {
            id: segment,
            statements,
            terminator: map_terminator(&block.terminator, &first_segment, layout),
            span: block.span,
        });
    }
    // State zero restores the parameters from the initializer's frame, then
    // enters the original entry. Normal edges to the entry skip this restore.
    let entry_target = entry_original
        .and_then(|id| first_segment.get(&id).copied())
        .unwrap_or_else(&mut take_block);
    let prologue = take_block();
    let mut prologue_statements = Vec::new();
    for param in &function.params {
        let name = plan
            .fields
            .iter()
            .position(|field| field.local == param.local)
            .and_then(|index| layout.fields.get(index).copied());
        if let Some(name) = name {
            prologue_statements.push(assign(
                MirPlace::local(param.local),
                MirOperand::Place(frame_place(frame_local, name)),
                param.ty,
                function.span,
            ));
        }
    }
    blocks.push(MirBlock {
        id: prologue,
        statements: prologue_statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Goto(entry_target),
            span: function.span,
        },
        span: function.span,
    });

    let done_block = take_block();
    blocks.push(MirBlock {
        id: done_block,
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                layout.done,
            )))),
            span: function.span,
        },
        span: function.span,
    });

    let mut entry_cases = Vec::with_capacity(dispatch.len() + 1);
    entry_cases.push(MirSwitchCase {
        value: MirConstant::Int(0),
        target: prologue,
    });
    entry_cases.extend(dispatch);
    blocks.insert(
        0,
        MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Switch {
                    value: MirOperand::Place(frame_place(frame_local, layout.state_field)),
                    cases: entry_cases,
                    default: done_block,
                },
                span: function.span,
            },
            span: function.span,
        },
    );
    resume.blocks = blocks;

    Ok(GeneratorFrameMachine {
        plan,
        init,
        resume,
        entry_state: 0,
        done_state: -1,
    })
}

/// A frame-retained storage slot keyed independently of its record field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FrameSlot {
    Local(MirLocalId),
    Temp(MirTempId),
}

/// Slots definitely assigned on every path to each cede, keyed by block and
/// statement index. Save and restore use these sets so an undefined slot is
/// never read; a slot first assigned after a yield is saved by a later yield.
fn definitely_assigned_at_yields(
    function: &MirFunction,
) -> HashMap<(MirBlockId, usize), HashSet<FrameSlot>> {
    let entry = function
        .blocks
        .iter()
        .find(|block| block.id == MirBlockId(0))
        .or_else(|| function.blocks.first())
        .map(|block| block.id);

    let parameters: HashSet<FrameSlot> = function
        .params
        .iter()
        .map(|param| FrameSlot::Local(param.local))
        .collect();
    let mut universe = parameters.clone();
    universe.extend(
        function
            .locals
            .iter()
            .map(|local| FrameSlot::Local(local.id)),
    );
    universe.extend(function.temps.iter().map(|temp| FrameSlot::Temp(temp.id)));

    let successors = block_successors(function);
    let mut reachable: HashSet<MirBlockId> = HashSet::new();
    if let Some(entry) = entry {
        let mut work = vec![entry];
        while let Some(block) = work.pop() {
            if reachable.insert(block) {
                work.extend(successors.get(&block).into_iter().flatten().copied());
            }
        }
    }
    let mut predecessors: HashMap<MirBlockId, Vec<MirBlockId>> = HashMap::new();
    for block in &function.blocks {
        if !reachable.contains(&block.id) {
            continue;
        }
        for target in successors.get(&block.id).into_iter().flatten() {
            predecessors.entry(*target).or_default().push(block.id);
        }
    }

    let mut incoming: HashMap<MirBlockId, HashSet<FrameSlot>> = HashMap::new();
    for block in &function.blocks {
        let state = if Some(block.id) == entry {
            parameters.clone()
        } else if reachable.contains(&block.id) {
            universe.clone()
        } else {
            HashSet::new()
        };
        incoming.insert(block.id, state);
    }

    let mut outgoing: HashMap<MirBlockId, HashSet<FrameSlot>> = HashMap::new();
    for block in &function.blocks {
        let initial = incoming.get(&block.id).cloned().unwrap_or_default();
        outgoing.insert(block.id, transfer_assigned(&initial, block));
    }

    loop {
        let mut changed = false;
        for block in &function.blocks {
            let next = if Some(block.id) == entry {
                parameters.clone()
            } else {
                let mut preds = predecessors
                    .get(&block.id)
                    .into_iter()
                    .flatten()
                    .filter_map(|pred| outgoing.get(pred));
                match preds.next() {
                    None => HashSet::new(),
                    Some(first) => {
                        let mut intersection = first.clone();
                        for other in preds {
                            intersection.retain(|slot| other.contains(slot));
                        }
                        intersection
                    }
                }
            };
            if incoming.get(&block.id) != Some(&next) {
                incoming.insert(block.id, next.clone());
                outgoing.insert(block.id, transfer_assigned(&next, block));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut yields = HashMap::new();
    for block in &function.blocks {
        let state = incoming.get(&block.id).cloned().unwrap_or_default();
        let mut assigned = state;
        for (index, statement) in block.statements.iter().enumerate() {
            if matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Suspend)
            ) {
                yields.insert((block.id, index), assigned.clone());
            }
            if let Some(slot) = written_slot(statement) {
                assigned.insert(slot);
            }
        }
    }
    yields
}

/// Run one block's transfer function, adding each destination it writes.
fn transfer_assigned(incoming: &HashSet<FrameSlot>, block: &MirBlock) -> HashSet<FrameSlot> {
    let mut assigned = incoming.clone();
    for statement in &block.statements {
        if let Some(slot) = written_slot(statement) {
            assigned.insert(slot);
        }
    }
    assigned
}

fn written_slot(statement: &MirStatement) -> Option<FrameSlot> {
    let destination = match &statement.kind {
        MirStatementKind::Assign { place, .. }
        | MirStatementKind::Construct {
            destination: place, ..
        } => place,
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref()?,
    };
    if !destination.projections.is_empty() {
        return None;
    }
    match destination.base {
        crate::MirPlaceBase::Local(id) => Some(FrameSlot::Local(id)),
        crate::MirPlaceBase::Temp(id) => Some(FrameSlot::Temp(id)),
    }
}

fn block_successors(function: &MirFunction) -> HashMap<MirBlockId, Vec<MirBlockId>> {
    function
        .blocks
        .iter()
        .map(|block| {
            let targets = match &block.terminator.kind {
                MirTerminatorKind::Goto(target) => vec![*target],
                MirTerminatorKind::Branch {
                    then_block,
                    else_block,
                    ..
                } => vec![*then_block, *else_block],
                MirTerminatorKind::Switch { cases, default, .. } => cases
                    .iter()
                    .map(|case| case.target)
                    .chain(std::iter::once(*default))
                    .collect(),
                MirTerminatorKind::TryCall {
                    ok_block,
                    error_block,
                    ..
                } => vec![*ok_block, *error_block],
                MirTerminatorKind::Return(_)
                | MirTerminatorKind::ReturnError(_)
                | MirTerminatorKind::ReturnThread
                | MirTerminatorKind::Unreachable => Vec::new(),
            };
            (block.id, targets)
        })
        .collect()
}

fn first_cede_return_ty(function: &MirFunction) -> Option<MirType> {
    function.blocks.iter().find_map(|block| {
        block.statements.iter().find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Suspend) =>
            {
                Some(call.return_ty)
            }
            _ => None,
        })
    })
}

fn local_ty(function: &MirFunction, local: MirLocalId) -> Result<MirType, GeneratorFrameError> {
    function
        .params
        .iter()
        .find(|param| param.local == local)
        .map(|param| param.ty)
        .or_else(|| {
            function
                .locals
                .iter()
                .find(|candidate| candidate.id == local)
                .map(|candidate| candidate.ty)
        })
        .ok_or(GeneratorFrameError::MissingLocalType(local))
}

fn temp_ty(function: &MirFunction, id: MirTempId) -> Result<MirType, GeneratorFrameError> {
    function
        .temps
        .iter()
        .find(|temp| temp.id == id)
        .map(|temp| temp.ty)
        .ok_or(GeneratorFrameError::MissingLocalType(MirLocalId(id.0)))
}

fn frame_place(frame: MirLocalId, field: Symbol) -> MirPlace {
    let mut place = MirPlace::local(frame);
    place.projections.push(MirProjection::Field(field));
    place
}

fn assign_statement(
    id: MirValueId,
    place: MirPlace,
    value: MirOperand,
    ty: MirType,
    span: radix_lexer::Span,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id,
                kind: MirValueKind::Operand(value),
                ty,
                span,
            },
        },
        span,
    }
}

fn map_terminator(
    terminator: &MirTerminator,
    first_segment: &HashMap<MirBlockId, MirBlockId>,
    layout: &GeneratorFrameLayout,
) -> MirTerminator {
    let map = |id: MirBlockId| first_segment.get(&id).copied().unwrap_or(id);
    let kind = match &terminator.kind {
        MirTerminatorKind::Return(_) => {
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(layout.done))))
        }
        MirTerminatorKind::ReturnError(_) => {
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(layout.error))))
        }
        MirTerminatorKind::ReturnThread => MirTerminatorKind::ReturnThread,
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            ok_block,
            error_place,
            error_block,
        } => MirTerminatorKind::TryCall {
            destination: destination.clone(),
            callee: callee.clone(),
            args: args.clone(),
            ok_block: map(*ok_block),
            error_place: error_place.clone(),
            error_block: map(*error_block),
        },
        MirTerminatorKind::Goto(target) => MirTerminatorKind::Goto(map(*target)),
        MirTerminatorKind::Branch {
            condition,
            then_block,
            else_block,
        } => MirTerminatorKind::Branch {
            condition: condition.clone(),
            then_block: map(*then_block),
            else_block: map(*else_block),
        },
        MirTerminatorKind::Switch {
            value,
            cases,
            default,
        } => MirTerminatorKind::Switch {
            value: value.clone(),
            cases: cases
                .iter()
                .map(|case| MirSwitchCase {
                    value: case.value.clone(),
                    target: map(case.target),
                })
                .collect(),
            default: map(*default),
        },
        MirTerminatorKind::Unreachable => MirTerminatorKind::Unreachable,
    };
    MirTerminator {
        kind,
        span: terminator.span,
    }
}
