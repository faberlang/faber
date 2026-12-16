//! Class programs on the CPU device: the Cranelift target's programs, printed, recorded and
//! compiled to native chunk executors.
//!
//! The CPU device launches kernels only through KIR. Every recipe lowers a kernel for the
//! Cranelift target the way it does for a GPU (a CPU class where the recipe needs one: a lane
//! owns what a workgroup owns on a GPU, and every fold is serial in its defined order), and the
//! session's sink ([`super::ModuleSink::cpu`]) prints each class with [`print_cpu_class`]. A
//! kernel no recipe takes is refused by name before the run launches; nothing falls back to
//! another executor.

use super::native_clif::KirChunk;
use radix_device_cpu::{NativeSignature, WriteExtents};
use radix_kir::ir::{Block, MemorySpace, Place, Stmt};
use radix_kir::param::{BoundParam, ConstantSlot};
use radix_kir::printer::{BindingSource, PrintedStage, Printer};
use radix_kir::{
    Access, DispatchRecord, ElemType, KernelDomain, Param, Program, StageSpan, Target, Type,
    WriteTarget,
};
use radix_kir_clif::kir::{ClifPrinter, compile_lane_stage};

/// The element ranges of every proven write target a chunk's lanes own, as
/// binding slots and strides in elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirWriteStripes {
    pub targets: Vec<(usize, u64)>,
}

impl KirWriteStripes {
    #[cfg(feature = "test-device")]
    pub fn targets(&self) -> &[(usize, u64)] {
        &self.targets
    }

    /// The binding slots the plan covers, in target order: the launch
    /// bindings a chunk may take the live buffer of.
    pub fn slots(&self) -> Vec<usize> {
        self.targets.iter().map(|(slot, _)| *slot).collect()
    }

    /// Resolve the plan to `positions`' element ranges, one range per slot.
    /// A slot whose byte offset overflows is omitted; an end past the view's
    /// cell count is clipped so the final padded chunk still gets a bounded
    /// window instead of falling back to the whole view.
    pub fn resolve(
        &self,
        positions: std::ops::Range<u64>,
        view_cells: impl Fn(usize) -> Option<usize>,
    ) -> WriteExtents {
        let mut extents = WriteExtents::new();
        for &(slot, stride) in &self.targets {
            let Some(width) = usize::try_from(stride).ok() else {
                continue;
            };
            let Some(start) = usize::try_from(positions.start)
                .ok()
                .and_then(|position| position.checked_mul(width))
            else {
                continue;
            };
            let Some(end) = usize::try_from(positions.end)
                .ok()
                .and_then(|position| position.checked_mul(width))
            else {
                continue;
            };
            let end = view_cells(slot).map_or(end, |cells| end.min(cells));
            let start = start.min(end);
            extents.insert(slot, vec![start..end]);
        }
        extents
    }
}

/// The lane-write stripe plan of one printed stage, when the stage is a
/// linear lane launch whose stores are a proven disjoint stripe per lane.
///
/// On a linear launch a lane is its linear position: the Cranelift lowering
/// derives `ThreadId`/`GroupId` from the chunk's linear position
/// (`radix-mir-clif`'s expression lowering), and the ownership proof accepts
/// exactly that position (`radix_kir::lane_expr`). A store's stripe therefore
/// bounds what lane `p` writes to `p * stride .. (p + 1) * stride`, and a
/// chunk's lanes bound it to `start * stride .. end * stride`.
///
/// The extents are trusted: they are not checked against the body's stores,
/// and a store outside them is silently never published (the native boundary
/// seeds and diffs only the proven windows). A target that is also loaded is
/// omitted because reads outside the lane's stripe would otherwise observe
/// unseeded data. That is why every exclusion here is required: a split-lane
/// span numbers lanes from the window's `first`, a `Range` or `SlabOrigin`
/// parameter rebases the index, a `Window` or `SlabOrigin` constants slot does
/// the same through a constants block, an atomic on a write target is not
/// covered by the ownership proof's plain-store walk, and loads are not
/// covered by its store-ownership proof.
///
/// WHY: the CPU runtime's direct-write fast path now trusts this proof for
/// memory safety, not only for cost. A launch whose slot is listed here and
/// bound exactly once lends its whole buffer, and the chunks store through
/// the live bytes with no snapshot, no diff and no overlap check able to
/// see them; the disjointness of those stores is exactly what this plan
/// asserts. Every exclusion above is therefore load-bearing for memory
/// safety, and a stage that keeps a fault record is excluded by the engine
/// (`CpuLaneEngine::direct_write_slots`) because a direct store cannot be
/// dropped the way a fatal launch drops its scratch writes.
pub fn write_stripes_of(
    program: &Program,
    index: usize,
    printed: &PrintedStage,
) -> Option<KirWriteStripes> {
    let stage = program.stages.get(index)?;
    let kernel = stage.kernel()?;
    if kernel.domain != KernelDomain::Lane || matches!(stage.span, StageSpan::SplitLanes { .. }) {
        return None;
    }
    let rebased = kernel
        .params
        .iter()
        .chain(&kernel.signature)
        .any(|param| match param {
            Param::Range { .. } | Param::SlabOrigin { .. } => true,
            Param::Constants { slots, .. } => slots.iter().any(|slot| {
                matches!(
                    slot,
                    ConstantSlot::Window(_) | ConstantSlot::SlabOrigin { .. }
                )
            }),
            _ => false,
        });
    if rebased {
        return None;
    }
    let stripes = radix_kir::lane_stripes(stage).ok()?;
    let mut targets = Vec::with_capacity(stripes.len());
    for (target, stride) in stripes {
        let mut slots = printed.bindings.iter().filter_map(|binding| {
            let matches = match (&target, &binding.source) {
                (
                    WriteTarget::Buffer(name),
                    BindingSource::Param(BoundParam::Buffer {
                        name: bound,
                        access,
                        ..
                    }),
                ) => bound == name && *access != Access::Read,
                (WriteTarget::Scratch(name), BindingSource::Scratch(bound)) => bound == name,
                _ => false,
            };
            matches
                .then(|| usize::try_from(binding.slot).ok())
                .flatten()
        });
        let Some(slot) = slots.next() else {
            continue;
        };
        if slots.next().is_some() {
            continue;
        }
        if has_atomic_on(&kernel.body, &target) || has_load_on(&kernel.body, &target) {
            continue;
        }
        targets.push((slot, stride));
    }
    (!targets.is_empty()).then_some(KirWriteStripes { targets })
}

fn has_load_on(block: &Block, target: &WriteTarget) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
            expr_loads_target(value, target)
        }
        Stmt::Store {
            target: place,
            value,
            ..
        } => expr_loads_target(place.index(), target) || expr_loads_target(value, target),
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            expr_loads_target(cond, target)
                || has_load_on(then_block, target)
                || has_load_on(else_block, target)
        }
        Stmt::For { from, to, body, .. } => {
            expr_loads_target(from, target)
                || expr_loads_target(to, target)
                || has_load_on(body, target)
        }
        Stmt::Loop { body } => has_load_on(body, target),
        Stmt::Atomic {
            target: place,
            value,
            expected,
            ..
        } => {
            expr_loads_target(place.index(), target)
                || expr_loads_target(value, target)
                || expected
                    .as_ref()
                    .is_some_and(|expr| expr_loads_target(expr, target))
        }
        Stmt::Fold(fold) => expr_loads_target(&fold.domain.elem, target),
        Stmt::Scan(scan) => {
            expr_loads_target(&scan.domain.elem, target)
                || expr_loads_target(scan.output.index(), target)
        }
        Stmt::FragLoad { from, pitch, .. } => {
            place_is_target(from, target)
                || expr_loads_target(from.index(), target)
                || expr_loads_target(pitch, target)
        }
        Stmt::FragStore { to, pitch, .. } => {
            expr_loads_target(to.index(), target) || expr_loads_target(pitch, target)
        }
        Stmt::Matmul2d {
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
            ..
        } => {
            place_is_target(a, target)
                || place_is_target(b, target)
                || [a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col]
                    .into_iter()
                    .any(|expr| expr_loads_target(expr, target))
        }
        Stmt::Fault(record) => record
            .detail
            .as_ref()
            .is_some_and(|expr| expr_loads_target(expr, target)),
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => false,
    })
}

/// Whether an expression (including any nested expression) loads `target`.
fn expr_loads_target(expr: &radix_kir::ir::Expr, target: &WriteTarget) -> bool {
    match expr {
        radix_kir::ir::Expr::Load { from, .. } | radix_kir::ir::Expr::PackedLoad { from, .. }
            if place_is_target(from, target) =>
        {
            true
        }
        _ => expr
            .children()
            .into_iter()
            .any(|child| expr_loads_target(child, target)),
    }
}

/// Whether `block` (or a nested `If`, `For` or `Loop` body) atomically writes
/// `target`. The ownership proof ignores atomics, so a target they touch is
/// not covered by its plain-store stripe.
fn has_atomic_on(block: &Block, target: &WriteTarget) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Atomic { target: place, .. } => place_is_target(place, target),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_atomic_on(then_block, target) || has_atomic_on(else_block, target),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_atomic_on(body, target),
        _ => false,
    })
}

fn place_is_target(place: &Place, target: &WriteTarget) -> bool {
    match target {
        WriteTarget::Buffer(name) => place.space() == MemorySpace::Global && place.name() == name,
        WriteTarget::Scratch(name) => place.space() == MemorySpace::Scratch && place.name() == name,
    }
}

/// The native-boundary signature of one printed stage: which launch bindings are write targets,
/// and the cell width each publishes. Bindings are in slot order, as the dispatcher binds them.
fn signature_of(
    program: &Program,
    stage: &radix_kir::printer::PrintedStage,
) -> Result<NativeSignature, String> {
    let mut element_of = Vec::with_capacity(stage.bindings.len());
    let mut fault_record = None;
    for (index, binding) in stage.bindings.iter().enumerate() {
        if usize::try_from(binding.slot).ok() != Some(index) {
            return Err(format!(
                "stage `{}` binds slot {} at position {index}",
                stage.entry, binding.slot
            ));
        }
        element_of.push(match &binding.source {
            BindingSource::Param(BoundParam::Buffer {
                elem, access, name, ..
            }) if *access != Access::Read => match elem {
                ElemType::Value(Type::Scalar(scalar)) => Some(scalar.size_bytes()),
                _ => return Err(format!("write target `{name}` is not a scalar cell")),
            },
            BindingSource::Scratch(name) => {
                let declaration = program
                    .scratch
                    .iter()
                    .find(|scratch| &scratch.name == name)
                    .ok_or_else(|| format!("scratch `{name}` is not declared"))?;
                match declaration.elem {
                    Type::Scalar(scalar) => Some(scalar.size_bytes()),
                    _ => return Err(format!("scratch `{name}` is not a scalar cell")),
                }
            }
            BindingSource::Constants(_) => None,
            BindingSource::Param(_) => None,
            // A stage that reports a fault site binds the device record last; its status
            // names the site and the native boundary writes the KIR record the session reads.
            BindingSource::FaultRecord => {
                if fault_record.replace(index).is_some() {
                    return Err(format!("stage `{}` binds two fault records", stage.entry));
                }
                None
            }
        });
    }
    Ok(NativeSignature {
        element_of,
        fault_record,
        kir_record: fault_record.is_some(),
        gather: Vec::new(),
    })
}

/// Print and compile one class program for the Cranelift `target`: its dispatch record and the
/// compiled stages by printed entry. The stages carry no kernel name yet: the session's sink
/// names them once it knows which kernel owns which stage ([`super::ModuleSink::finish_cpu`]).
#[allow(dead_code)]
pub fn print_cpu_class(
    program: &Program,
    target: &Target,
) -> Result<(DispatchRecord, Vec<(String, KirChunk)>), String> {
    let printed = ClifPrinter
        .print(program, target)
        .map_err(|error| error.to_string())?;
    print_cpu_class_from_printed(program, target, &printed)
}

/// Compile a class from its already-printed representation, so the session sink can retain the
/// printer's structured refusal class without printing the same program twice.
pub(super) fn print_cpu_class_from_printed(
    program: &Program,
    target: &Target,
    printed: &radix_kir::Printed,
) -> Result<(DispatchRecord, Vec<(String, KirChunk)>), String> {
    let record = DispatchRecord::new(program, printed).map_err(|error| error.to_string())?;
    let mut chunks = Vec::with_capacity(printed.stages.len());
    for (index, stage) in printed.stages.iter().enumerate() {
        let compiled =
            compile_lane_stage(program, target, index).map_err(|error| error.to_string())?;
        if compiled.stage.entry != stage.entry {
            return Err(format!(
                "stage {index} compiled as `{}` but printed as `{}`",
                compiled.stage.entry, stage.entry
            ));
        }
        let signature = signature_of(program, &compiled.stage)?;
        let stripes = write_stripes_of(program, index, &compiled.stage);
        let windowed = program
            .stages
            .get(index)
            .is_some_and(|stage| matches!(stage.span, StageSpan::SplitLanes { .. }));
        report_printed_stripes(&stage.entry, stripes.as_ref());
        #[cfg(feature = "test-device")]
        record_printed_stripes(&stage.entry, stripes.as_ref());
        chunks.push((
            stage.entry.clone(),
            KirChunk::new(compiled, signature, "", stripes, windowed),
        ));
    }
    Ok((record, chunks))
}

/// Write the accumulated stripe plans only when explicitly requested.
fn report_printed_stripes(entry: &str, stripes: Option<&KirWriteStripes>) {
    static REPORT: std::sync::Mutex<
        std::collections::BTreeMap<String, std::collections::BTreeSet<u64>>,
    > = std::sync::Mutex::new(std::collections::BTreeMap::new());
    let Some(path) = std::env::var_os("A2_CPU_KIR_STRIPE_REPORT") else {
        return;
    };
    let mut report = REPORT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    write_stripe_report(std::path::Path::new(&path), &mut report, entry, stripes);
}

pub fn write_stripe_report(
    path: &std::path::Path,
    report: &mut std::collections::BTreeMap<String, std::collections::BTreeSet<u64>>,
    entry: &str,
    stripes: Option<&KirWriteStripes>,
) {
    if let Some(stripes) = stripes {
        report
            .entry(entry.to_owned())
            .or_default()
            .extend(stripes.targets.iter().map(|(_, stride)| *stride));
    }
    // Observability must not change compilation or execution on an I/O error.
    if let Ok(json) = serde_json::to_vec(report) {
        drop(std::fs::write(path, json));
    }
}

/// The stripe plans of the stages this process printed, by printed entry symbol: what the real
/// chunks of a session carry, recorded where they are built.
#[cfg(feature = "test-device")]
pub static PRINTED_STRIPES: std::sync::Mutex<
    std::collections::BTreeMap<String, std::collections::BTreeSet<u64>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "test-device")]
fn record_printed_stripes(entry: &str, stripes: Option<&KirWriteStripes>) {
    let Some(stripes) = stripes else {
        return;
    };
    PRINTED_STRIPES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(entry.to_owned())
        .or_default()
        .extend(stripes.targets.iter().map(|(_, stride)| *stride));
}
