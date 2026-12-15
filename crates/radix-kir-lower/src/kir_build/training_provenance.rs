//! Reaching tuple-origin analysis for training recognition.
//!
//! `training` supplies entry-function MIR and queries the origins visible at each statement;
//! this module owns the dataflow state, transfer functions, join, and CFG traversal. The pass is
//! a may-analysis: an origin survives a join only while every incoming path agrees on it, so an
//! ambiguous gradient is refused rather than attributed to one arm. All analysis is read-only.

use radix_mir::{
    MirConstant, MirFunction, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirStatementKind,
    MirTempId, MirTerminatorKind, MirValueKind,
};
use std::collections::{BTreeMap, BTreeSet};

/// Read a sole `Index` or `ProvenIndex` projection with a nonnegative `i64` constant fitting `u32`.
///
/// No projection, multiple projections, other projection kinds, dynamic indices, negative values,
/// and out-of-range indices return `None`. The helper does not check tuple type or arity.
fn place_tuple_index(place: &MirPlace) -> Option<u32> {
    if place.projections.len() != 1 {
        return None;
    }
    let (MirProjection::Index(MirOperand::Constant(MirConstant::Int(n)))
    | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(n)))) =
        &place.projections[0]
    else {
        return None;
    };
    u32::try_from(*n).ok()
}

/// One reaching value category for a local or temp.
///
/// A may-analysis: `Unknown` is a real incoming value, not the absence of a path. Keeping it at
/// joins prevents a gradient from one arm being attributed to both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Origin {
    /// A value with no recognized tuple origin.
    Unknown,
    /// The whole result tuple produced by a call destination temp.
    Tuple(MirTempId),
    /// One constant-indexed element of a call result tuple.
    Element(MirTempId, u32),
}

/// Every origin that may reach one storage location.
pub(super) type Origins = BTreeSet<Origin>;

type Storage = (bool, u32); // false: local, true: temp

/// Reaching origins for one block entry or one point inside a block.
#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct FlowTrace(BTreeMap<Storage, Origins>);

fn storage(base: &MirPlaceBase) -> Storage {
    match base {
        MirPlaceBase::Local(id) => (false, id.0),
        MirPlaceBase::Temp(id) => (true, id.0),
    }
}

fn unknown() -> Origins {
    [Origin::Unknown].into()
}

impl FlowTrace {
    fn read(&self, key: Storage) -> Origins {
        self.0.get(&key).cloned().unwrap_or_else(unknown)
    }

    /// Origins of an operand at the current point, projecting a constant tuple index if present.
    pub(super) fn operand(&self, operand: &MirOperand) -> Origins {
        match operand {
            MirOperand::Temp(temp) => self.read((true, temp.0)),
            MirOperand::Place(place) => {
                let origins = self.read(storage(&place.base));
                if place.projections.is_empty() {
                    return origins;
                }
                let Some(index) = place_tuple_index(place) else {
                    return unknown();
                };
                origins
                    .into_iter()
                    .map(|origin| match origin {
                        Origin::Tuple(temp) => Origin::Element(temp, index),
                        _ => Origin::Unknown,
                    })
                    .collect()
            }
            _ => unknown(),
        }
    }

    fn write(&mut self, place: &MirPlace, origins: Origins) {
        let key = storage(&place.base);
        if !place.projections.is_empty() || origins == unknown() {
            self.0.remove(&key);
        } else {
            self.0.insert(key, origins);
        }
    }

    /// Advance this trace over one statement, invalidating overwritten storage.
    pub(super) fn statement(&mut self, statement: &radix_mir::MirStatement) {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let origins = match &value.kind {
                    MirValueKind::Operand(operand) => self.operand(operand),
                    _ => unknown(),
                };
                self.write(place, origins);
            }
            MirStatementKind::Call {
                destination: Some(place),
                ..
            } => {
                let origins = match place.base {
                    MirPlaceBase::Temp(temp) if place.projections.is_empty() => {
                        [Origin::Tuple(temp)].into()
                    }
                    _ => unknown(),
                };
                self.write(place, origins);
            }
            MirStatementKind::RuntimeCall {
                destination: Some(place),
                ..
            } => self.write(place, unknown()),
            MirStatementKind::Construct { destination, .. } => self.write(destination, unknown()),
            _ => {}
        }
    }

    fn merge(&mut self, other: &Self) -> bool {
        let keys: BTreeSet<_> = self.0.keys().chain(other.0.keys()).copied().collect();
        let mut changed = false;
        for key in keys {
            let mut combined = self.read(key);
            combined.extend(other.read(key));
            if combined != self.read(key) {
                self.0.insert(key, combined);
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
impl FlowTrace {
    /// Seed the origins of a whole temp for transfer-function tests.
    pub(super) fn set_temp(&mut self, temp: MirTempId, origins: Origins) {
        self.0.insert((true, temp.0), origins);
    }

    /// Origins recorded for a whole local at this point.
    pub(super) fn local(&self, local: radix_mir::MirLocalId) -> Origins {
        self.read((false, local.0))
    }
}

/// Forward reaching origins, joining all reachable predecessors, including loop backedges.
///
/// The returned map holds the trace at each reachable block entry; unreachable blocks are absent.
pub(super) fn tuple_flow(entry: &MirFunction) -> BTreeMap<radix_mir::MirBlockId, FlowTrace> {
    let mut incoming = BTreeMap::new();
    incoming.insert(radix_mir::MirBlockId(0), FlowTrace::default());
    let mut pending = vec![radix_mir::MirBlockId(0)];
    while let Some(id) = pending.pop() {
        let Some(block) = entry.blocks.iter().find(|block| block.id == id) else {
            continue;
        };
        let mut state = incoming[&id].clone();
        for statement in &block.statements {
            state.statement(statement);
        }
        let successors: Vec<_> = match &block.terminator.kind {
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
                destination,
                error_place,
                ok_block,
                error_block,
                ..
            } => {
                if let Some(place) = destination {
                    state.write(place, unknown());
                }
                state.write(error_place, unknown());
                vec![*ok_block, *error_block]
            }
            _ => Vec::new(),
        };
        for successor in successors {
            let changed = match incoming.get_mut(&successor) {
                Some(existing) => existing.merge(&state),
                None => {
                    incoming.insert(successor, state.clone());
                    true
                }
            };
            if changed {
                pending.push(successor);
            }
        }
    }
    incoming
}
