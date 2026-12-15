//! Dispatch records: what a dispatcher needs to launch a printed program,
//! without its body.
//!
//! A kernel unit compiles to an ordered list of class programs per target.
//! Each printed class becomes one [`DispatchRecord`]: its selection
//! predicate, its stages (entry symbol, launch, bindings, span), its extent
//! map and its scratch. The record is plain data with serialization, so the
//! in-process image, the device run plan wire and a remote worker carry the
//! same thing; no receiver re-prints or replays planner logic.
//!
//! # Class order
//!
//! Classes are tried in list order and the first whose predicate holds is
//! launched ([`select_resolved`]). [`check_classes`] requires the last class
//! to be [`ClassPredicate::Always`], so selection is total by construction; no
//! disjointness is proven, and order decides overlaps.

use crate::param::ExtentMap;
use crate::printer::{Binding, BindingSource, Printed};
use crate::program::{
    ClassPredicate, Launch, OwnedWrite, Program, Scratch, SlotLaunch, SlotPredicate, StageSpan,
};
use crate::size::{ExtentBindings, SizeError, SlotSize};
use crate::target::TargetId;
use serde::{Deserialize, Serialize};
use std::fmt;

/// One printed class program, as the dispatcher launches it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchRecord {
    /// The program's name.
    pub program: String,
    pub target: TargetId,
    /// When this class is launched; [`ClassPredicate::Always`] when the
    /// program states none.
    pub selection: ClassPredicate,
    /// The stages, launched in order.
    pub stages: Vec<StageRecord>,
    pub extent_map: ExtentMap,
    pub scratch: Vec<Scratch>,
}

/// One stage of a [`DispatchRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageRecord {
    /// The entry symbol in the class's printed module.
    pub entry: String,
    pub launch: Launch,
    /// Every argument and its slot, in slot order.
    pub bindings: Vec<Binding>,
    pub span: StageSpan,
    /// Buffers whose flat element indices do not narrow to 32 bits.
    #[serde(default)]
    pub wide_buffers: Vec<String>,
    /// True only when the kernel body proves it has no buffer reads.
    #[serde(default)]
    pub no_buffer_reads: bool,
}

/// A [`DispatchRecord`] with every extent resolved to a binding slot: the
/// dispatcher's form, which evaluates against [`ExtentBindings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRecord {
    pub program: String,
    pub target: TargetId,
    /// The resolved selection predicate.
    pub selection: SlotPredicate,
    pub stages: Vec<ResolvedStage>,
    /// The resolved scratch lengths, in `scratch` order.
    pub scratch: Vec<SlotSize>,
}

/// One stage of a [`ResolvedRecord`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedStage {
    pub entry: String,
    pub launch: SlotLaunch,
    /// One resolved size per `Param::Extent` binding, in binding order.
    pub extents: Vec<SlotSize>,
    /// The stage's owned writes, resolved.
    pub owned: Vec<ResolvedOwnedWrite>,
    /// The `Size` a lane split divides into lanes, when the span splits lanes.
    pub lanes: Option<SlotSize>,
    /// Evaluated against buffer slots for a tiled split.
    pub tile_stride: Option<SlotSize>,
    /// Every buffer the stage binds, with the slot its extents are keyed by.
    pub buffers: Vec<(String, Option<u32>)>,
    /// Wide buffer limits, resolved from the element widths.
    pub wide_limits: std::collections::BTreeMap<String, u64>,
}

/// A [`crate::program::OwnedWrite`] with its byte counts resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOwnedWrite {
    pub target: crate::program::WriteTarget,
    pub order: crate::program::UnitOrder,
    pub bytes_per_unit: SlotSize,
    pub total_bytes: SlotSize,
}

/// Why a record could not be made or a class list is malformed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// The printed artifact does not match the program it came from: its
    /// stage count, a launch, the extent map or the scratch.
    Mismatch(&'static str),
    /// A class list is empty.
    NoClasses,
    /// A class list mixes targets.
    MixedTargets,
    /// The last class is not `Always`, so some shapes would select nothing.
    NotTotal { last: String },
    /// A class other than the last is `Always`, so the classes after it can
    /// never be selected.
    Unreachable { class: String },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch(what) => {
                write!(f, "printed artifact does not match its program: {what}")
            }
            Self::NoClasses => f.write_str("a kernel has no class programs"),
            Self::MixedTargets => f.write_str("a class list mixes targets"),
            Self::NotTotal { last } => write!(
                f,
                "the last class `{last}` is not `always`, so some shapes select no class"
            ),
            Self::Unreachable { class } => write!(
                f,
                "class `{class}` is `always` but is not last, so later classes are unreachable"
            ),
        }
    }
}

impl std::error::Error for RecordError {}

impl DispatchRecord {
    /// The record of `program` as `printed` printed it.
    ///
    /// # Errors
    ///
    /// [`RecordError::Mismatch`] when the printed stages, launches, extent
    /// map or scratch are not the program's.
    pub fn new(program: &Program, printed: &Printed) -> Result<Self, RecordError> {
        if printed.stages.len() != program.stages.len() {
            return Err(RecordError::Mismatch("stage count"));
        }
        if printed.extent_map != program.extent_map {
            return Err(RecordError::Mismatch("extent map"));
        }
        if printed.scratch != program.scratch {
            return Err(RecordError::Mismatch("scratch"));
        }
        let stages = program
            .stages
            .iter()
            .zip(&printed.stages)
            .map(|(stage, printed)| {
                if printed.launch != stage.launch {
                    return Err(RecordError::Mismatch("launch"));
                }
                Ok(StageRecord {
                    entry: printed.entry.clone(),
                    launch: printed.launch.clone(),
                    bindings: printed.bindings.clone(),
                    span: stage.span.clone(),
                    wide_buffers: stage.wide_buffers.clone(),
                    no_buffer_reads: stage_has_no_buffer_reads(stage),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            program: program.name.clone(),
            target: program.target.clone(),
            selection: program.selection.clone().unwrap_or(ClassPredicate::Always),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

impl DispatchRecord {
    /// Resolve every extent name in this record to the binding slot `slot_of`
    /// gives it. A name that resolves to no slot is kept and fails only when
    /// the resolved form is evaluated.
    pub fn resolve(&self, slot_of: &mut impl FnMut(&str) -> Option<u32>) -> ResolvedRecord {
        let stages = self
            .stages
            .iter()
            .map(|stage| stage.resolve(slot_of))
            .collect();
        ResolvedRecord {
            program: self.program.clone(),
            target: self.target.clone(),
            selection: self.selection.resolve(slot_of),
            stages,
            scratch: self
                .scratch
                .iter()
                .map(|s| s.len.resolve(slot_of))
                .collect(),
        }
    }
}

fn stage_has_no_buffer_reads(stage: &crate::program::Stage) -> bool {
    use crate::ir::{Expr, Stmt};
    let Some(kernel) = stage.kernel() else {
        return false;
    };
    let mut safe = true;
    crate::walk::for_each_stmt(&kernel.body, &mut |stmt| {
        // These operations read implicitly, beyond ordinary expression loads.
        if matches!(
            stmt,
            Stmt::Atomic { .. } | Stmt::FragLoad { .. } | Stmt::Fold(_) | Stmt::Scan(_)
        ) {
            safe = false;
        }
    });
    crate::walk::for_each_expr_in_block(&kernel.body, &mut |expr| {
        if matches!(expr, Expr::Load { .. } | Expr::PackedLoad { .. }) {
            safe = false;
        }
    });
    safe
}

impl StageRecord {
    /// Resolve every extent name in this stage to the binding slot `slot_of`
    /// gives it.
    pub fn resolve(&self, slot_of: &mut impl FnMut(&str) -> Option<u32>) -> ResolvedStage {
        ResolvedStage {
            entry: self.entry.clone(),
            launch: self.launch.resolve(slot_of),
            extents: self
                .bindings
                .iter()
                .flat_map(|binding| {
                    let extents: Vec<(&str, u8)> = match &binding.source {
                        BindingSource::Constants(block) => block
                            .entries
                            .iter()
                            .filter_map(|entry| match &entry.value {
                                crate::constants_block::ConstantValue::Extent { buffer, axis } => {
                                    Some((buffer.as_str(), *axis))
                                }
                                _ => None,
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    extents
                        .into_iter()
                        .map(|(buffer, axis)| SlotSize::Extent {
                            slot: slot_of(buffer),
                            axis,
                            buffer: buffer.to_owned(),
                        })
                        .collect::<Vec<_>>()
                })
                .collect(),
            owned: owned_writes(&self.span)
                .iter()
                .map(|write| ResolvedOwnedWrite {
                    target: write.target.clone(),
                    order: write.order,
                    bytes_per_unit: write.bytes_per_unit.resolve(slot_of),
                    total_bytes: write.total_bytes.resolve(slot_of),
                })
                .collect(),
            lanes: match &self.span {
                StageSpan::SplitLanes { lanes, .. } => Some(lanes.resolve(slot_of)),
                _ => None,
            },
            tile_stride: match &self.span {
                StageSpan::SplitWorkgroupsTiled { tile, .. } => {
                    Some(tile.stride_bytes.resolve(slot_of))
                }
                _ => None,
            },
            wide_limits: self
                .bindings
                .iter()
                .filter_map(|binding| match &binding.source {
                    BindingSource::Param(crate::param::BoundParam::Buffer {
                        name, elem, ..
                    }) if self.wide_buffers.contains(name) => {
                        Some((name.clone(), crate::program::wide_index_limit(elem)))
                    }
                    _ => None,
                })
                .collect(),
            buffers: self
                .bindings
                .iter()
                .filter_map(|binding| match &binding.source {
                    BindingSource::Param(crate::param::BoundParam::Buffer { name, .. }) => {
                        Some((name.clone(), slot_of(name)))
                    }
                    _ => None,
                })
                .collect(),
        }
    }
}

/// The owned writes of a span, whichever split states them.
fn owned_writes(span: &StageSpan) -> &[OwnedWrite] {
    match span {
        StageSpan::SplitLanes { owned, .. }
        | StageSpan::SplitWorkgroups { owned, .. }
        | StageSpan::SplitWorkgroupsTiled { owned, .. } => owned,
        StageSpan::Replicate | StageSpan::First { .. } => &[],
    }
}

impl ResolvedRecord {
    /// The index-domain check over slot-keyed extents.
    ///
    /// # Errors
    ///
    /// The first tensor outside the domain.
    pub fn check_index_domain(
        &self,
        extents: &ExtentBindings,
    ) -> Result<(), crate::program::IndexDomainError> {
        crate::program::check_buffer_index_domains(
            self.stages.iter().flat_map(|stage| {
                stage.buffers.iter().map(|(name, slot)| {
                    (
                        name.as_str(),
                        *slot,
                        stage
                            .wide_limits
                            .get(name)
                            .copied()
                            .unwrap_or(crate::program::INDEX_LIMIT),
                    )
                })
            }),
            |_, slot, axis| extents.get(slot?, axis),
        )
    }
}

/// Check an ordered class list: non-empty, one target, `Always` last and
/// nowhere else.
///
/// # Errors
///
/// The first [`RecordError`] found.
pub fn check_classes(classes: &[DispatchRecord]) -> Result<(), RecordError> {
    let (last, rest) = classes.split_last().ok_or(RecordError::NoClasses)?;
    if rest.iter().any(|class| class.target != last.target) {
        return Err(RecordError::MixedTargets);
    }
    if last.selection != ClassPredicate::Always {
        return Err(RecordError::NotTotal {
            last: last.program.clone(),
        });
    }
    if let Some(class) = rest
        .iter()
        .find(|class| class.selection == ClassPredicate::Always)
    {
        return Err(RecordError::Unreachable {
            class: class.program.clone(),
        });
    }
    Ok(())
}

/// The index of the first class whose resolved predicate holds over the
/// slot-keyed `extents`.
///
/// # Errors
///
/// A [`SizeError`] from evaluating a predicate. An unchecked class list that
/// selects nothing returns `Ok(None)`.
pub fn select_resolved<'a>(
    classes: impl IntoIterator<Item = &'a ResolvedRecord>,
    extents: &ExtentBindings,
) -> Result<Option<usize>, SizeError> {
    for (index, class) in classes.into_iter().enumerate() {
        if class.selection.eval(extents)? {
            return Ok(Some(index));
        }
    }
    Ok(None)
}
