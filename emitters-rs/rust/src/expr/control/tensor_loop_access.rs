//! Eligibility and lowering for generated dense tensor lane-loop access.
//!
//! This is a compiler-owned access binding. It is admitted only when the
//! loop's tensor roots and scalar body are explicit enough to keep the runtime
//! storage guards from escaping into arbitrary user code.

use handroll::FxHashSet;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCatch, HirConversionTarget, HirExpression,
    HirExpressionKind, HirForMode, HirLiteral, HirStatement, HirStatementKind, HirStoreKind,
    HirStoreSite,
};
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId};

use super::super::{CodeWriter, CodegenError, ExprEmitter, HirForMode as ForMode, TypeTable};
use super::iteration;

#[path = "tensor_loop_access/ranges.rs"]
mod ranges;
pub(super) use ranges::{try_emit_nested_range_access, try_emit_plain_range_access};

/// Per-index certificate installed only inside a shape-proven range body.
#[derive(Clone, Debug)]
pub(crate) struct TensorLoopIndexProof {
    pub(crate) coordinates: Vec<DefId>,
    pub(crate) offset: Option<(usize, i64)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TensorLoopAccessRole {
    Source,
    Destination,
}

/// Temporary root-to-access override used only while emitting an admitted
/// callback body. Direct place aliases resolve to their underlying root.
///
/// WHY: `source_root` is `None` on the destination-only path (n2-5), so a body
/// reference to the iteration root can only ever resolve to the destination
/// role — the emitted fast loop has no `source_get` to mis-target.
#[derive(Clone, Debug)]
pub(crate) struct TensorLoopAccessBindings {
    access_name: String,
    source_root: Option<DefId>,
    destination_root: DefId,
    proven_indices: Vec<(radix_hir::HirId, TensorLoopIndexProof)>,
    /// The many-tensor form (`TensorLaneSet`): one handle per tensor root,
    /// each with its own name. Empty for the pair and destination-only forms,
    /// whose single `access_name` serves every root.
    lane_slots: Vec<LaneSlot>,
    /// How a proven body access addresses its slot's storage. The frame is
    /// installed and restored whole by `replace_tensor_loop_access_bindings`,
    /// so an inner install never inherits an outer frame's addressing: every
    /// constructor names exactly the addressing its emission installs, and a
    /// restore puts back the previous frame verbatim.
    addressing: SliceAddressing,
}

/// How a proven body access addresses its slot's storage.
#[derive(Clone, Debug)]
pub(crate) enum SliceAddressing {
    /// Coordinate-array accessors on the shared access handle
    /// (`source_get_lane` / `destination_set_lane` / …).
    Accessor,
    /// The kernel plain-slice form (§5.1): one row-major linear binding per
    /// iteration (`lane_at` / `set_lane_at`).
    PlainLinear(String),
    /// The admitted rank-two range form: per-row plain slices indexed by the
    /// column coordinate, borrowed once per row before the column loop.
    Rows(RowSlices),
}

/// The per-row slices of the [`SliceAddressing::Rows`] form. Each source row
/// slice exists only when a body read uses that row offset; `out` is the
/// mutable destination row slice every store goes through.
#[derive(Clone, Debug)]
pub(crate) struct RowSlices {
    /// Source row `r - 1`, when a body read uses row offset -1.
    pub(crate) up: Option<String>,
    /// Source row `r`, when a body read uses row offset 0.
    pub(crate) mid: Option<String>,
    /// Source row `r + 1`, when a body read uses row offset +1.
    pub(crate) down: Option<String>,
    /// The destination row `r`, mutable, for every own-cell store.
    pub(crate) out: String,
    /// The resolved column coordinate name the slices are indexed by.
    pub(crate) column: String,
}

/// One tensor root of the many-tensor form and the closure binding that
/// carries its slot.
#[derive(Clone, Debug)]
struct LaneSlot {
    root: DefId,
    role: TensorLoopAccessRole,
    name: String,
}

impl TensorLoopAccessBindings {
    fn new_pair(access_name: String, source_root: DefId, destination_root: DefId) -> Self {
        Self {
            access_name,
            source_root: Some(source_root),
            destination_root,
            proven_indices: Vec::new(),
            lane_slots: Vec::new(),
            addressing: SliceAddressing::Accessor,
        }
    }

    fn new_destination(access_name: String, destination_root: DefId) -> Self {
        Self {
            access_name,
            source_root: None,
            destination_root,
            proven_indices: Vec::new(),
            lane_slots: Vec::new(),
            addressing: SliceAddressing::Accessor,
        }
    }

    /// The many-tensor form: `slots` lists the iteration root first, then the
    /// other read-only roots, then the written roots; the iteration root's
    /// handle names the loop's shape.
    fn new_lane_set(
        slots: Vec<LaneSlot>,
        proven_indices: Vec<(radix_hir::HirId, TensorLoopIndexProof)>,
    ) -> Self {
        let first = &slots[0];
        let destination_root = slots
            .iter()
            .find(|slot| slot.role == TensorLoopAccessRole::Destination)
            .map_or(first.root, |slot| slot.root);
        Self {
            access_name: first.name.clone(),
            source_root: Some(first.root),
            destination_root,
            proven_indices,
            lane_slots: slots,
            addressing: SliceAddressing::Accessor,
        }
    }

    /// The kernel plain-slice form: the same lane set with the per-iteration
    /// linear binding installed, so proven accesses address the slots as
    /// plain slices.
    fn new_lane_set_plain(
        slots: Vec<LaneSlot>,
        proven_indices: Vec<(radix_hir::HirId, TensorLoopIndexProof)>,
        linear: String,
    ) -> Self {
        let mut bindings = Self::new_lane_set(slots, proven_indices);
        bindings.addressing = SliceAddressing::PlainLinear(linear);
        bindings
    }

    /// The slot handle names in runtime array order (reads, then writes).
    fn lane_slot_names(&self) -> Vec<String> {
        self.lane_slots
            .iter()
            .map(|slot| slot.name.clone())
            .collect()
    }

    /// Whether the iteration is one of the single-destination forms whose
    /// body can be boundary-peeled (the peel reasons about one written root).
    fn admits_boundary_peel(&self) -> bool {
        self.lane_slots.is_empty()
    }

    /// The handle name an access to `object` goes through: its own slot in
    /// the many-tensor form, the one shared access otherwise.
    pub(crate) fn access_for(
        &self,
        codegen: &super::super::RustCodegen<'_>,
        object: &HirExpression,
    ) -> String {
        if self.lane_slots.is_empty() {
            return self.access_name.clone();
        }
        let root = match &object.kind {
            HirExpressionKind::Path(def_id) => codegen.alias_bind_root(*def_id),
            _ => return self.access_name.clone(),
        };
        self.lane_slots
            .iter()
            .find(|slot| slot.root == root)
            .map_or_else(|| self.access_name.clone(), |slot| slot.name.clone())
    }

    pub(crate) fn index_proof(&self, index: &HirExpression) -> Option<TensorLoopIndexProof> {
        self.proven_indices
            .iter()
            .find(|(id, _)| *id == index.id)
            .map(|(_, proof)| proof.clone())
    }

    pub(crate) fn access_name(&self) -> &str {
        &self.access_name
    }

    /// The plain-slice form's per-iteration linear binding, when installed.
    pub(crate) fn plain_linear(&self) -> Option<&str> {
        match &self.addressing {
            SliceAddressing::PlainLinear(linear) => Some(linear.as_str()),
            _ => None,
        }
    }

    /// The rank-two range form's per-row slices, when installed.
    pub(crate) fn rows(&self) -> Option<&RowSlices> {
        match &self.addressing {
            SliceAddressing::Rows(rows) => Some(rows),
            _ => None,
        }
    }

    /// The destination root, used by the boundary-peel admission to exclude
    /// bodies that read the destination (iteration reordering would be
    /// observable there).
    pub(crate) fn destination_root(&self) -> DefId {
        self.destination_root
    }

    pub(crate) fn role_for(
        &self,
        codegen: &super::super::RustCodegen<'_>,
        object: &HirExpression,
    ) -> Option<TensorLoopAccessRole> {
        let HirExpressionKind::Path(def_id) = &object.kind else {
            return None;
        };
        if codegen.alias_bind_has_projected_source(*def_id) {
            return None;
        }
        let root = codegen.alias_bind_root(*def_id);
        if !self.lane_slots.is_empty() {
            return self
                .lane_slots
                .iter()
                .find(|slot| slot.root == root)
                .map(|slot| slot.role);
        }
        // Destination first: the pair path admits only distinct roots, and the
        // destination-only path has no source root at all.
        if root == self.destination_root {
            Some(TensorLoopAccessRole::Destination)
        } else if self.source_root == Some(root) {
            Some(TensorLoopAccessRole::Source)
        } else {
            None
        }
    }
}

/// A loop whose direct tensor reads and stores can use one checked storage pair
/// (`source` set), or whose unused binder and single written root admit the
/// destination-only guard (`source` unset, n2-5).
pub(super) struct TensorLoopAccessPlan {
    source: Option<HirExpression>,
    destination: HirExpression,
    axes: Vec<Option<i64>>,
    /// The shape dimension term of each axis, carried so the boundary peel
    /// can tie an `i ≡ N − 1` operand to the axis's own size parameter.
    axis_dims: Vec<IndexId>,
    bindings: TensorLoopAccessBindings,
    /// The many-tensor form: the read places (iteration root first) and the
    /// written places, in slot order. `None` for the pair and
    /// destination-only forms.
    lane_set: Option<LaneSetPlaces>,
}

struct LaneSetPlaces {
    reads: Vec<HirExpression>,
    writes: Vec<HirExpression>,
}

pub(super) fn try_emit_kernel_lane_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if !thread_lane || catch.is_some() {
        return Ok(false);
    }
    let Some(plan) = plan_loop_access(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        block,
        catch,
    ) else {
        return Ok(false);
    };
    // The first worker-pool lowering admits one input (the iteration tensor)
    // and exactly one output of the same shape. Multi-output lane sets and
    // cross-shape destinations (such as a comma-head inner clause writing a
    // higher-rank output) remain declined here.
    if plan.lane_set.is_some() || coordinates.is_empty() {
        return Ok(false);
    }
    if let Some(source) = plan.source.as_ref()
        && !same_static_shape(emitter.types, source.ty, plan.destination.ty)
    {
        return Ok(false);
    }

    let source = plan.source.as_ref();
    let destination = &plan.destination;
    let snapshot_source = emitter.codegen.temp_name('s', iter.id.0);
    let snapshot_destination = emitter.codegen.temp_name('d', iter.id.0);
    let shape = emitter.codegen.temp_name('h', iter.id.0);
    let snapshots = emitter.codegen.temp_name('v', iter.id.0);
    let lanes = emitter.codegen.temp_name('n', iter.id.0);
    let workers = emitter.codegen.temp_name('w', iter.id.0);
    let result = emitter.codegen.temp_name('r', iter.id.0);
    let linear = emitter.codegen.temp_name('l', iter.id.0);
    let writes = emitter.codegen.temp_name('o', iter.id.0);
    let fault = emitter.codegen.temp_name('f', iter.id.0);
    let access = plan.bindings.access_name().to_owned();
    if tensor_parts(iter.ty, emitter.types).is_none() {
        return Ok(false);
    }

    emitter.writer.write("{ let ");
    emitter.writer.write(&snapshot_destination);
    emitter.writer.write(" = (");
    emitter.expr_unwrapped(destination)?;
    emitter
        .writer
        .write(").snapshot_flat().expect(\"lane launch requires a dense destination\"); ");
    if let Some(source) = source {
        emitter.writer.write("let ");
        emitter.writer.write(&snapshot_source);
        emitter.writer.write(" = (");
        emitter.expr_unwrapped(source)?;
        emitter
            .writer
            .write(").snapshot_flat().expect(\"lane launch requires a dense source\"); ");
        emitter.writer.write("let ");
        emitter.writer.write(&shape);
        emitter.writer.write(" = (");
        emitter.expr_unwrapped(source)?;
        emitter.writer.write(").magnitudines().into_iter().map(|d| usize::try_from(d).expect(\"negative lane extent\")).collect::<Vec<_>>(); ");
        emitter.writer.write("let ");
        emitter.writer.write(&snapshots);
        emitter.writer.write(" = (&");
        emitter.writer.write(&snapshot_source);
        emitter.writer.write("[..], &");
        emitter.writer.write(&snapshot_destination);
        emitter.writer.write("[..]); ");
    } else {
        emitter.writer.write("let ");
        emitter.writer.write(&shape);
        emitter.writer.write(" = (");
        emitter.expr_unwrapped(destination)?;
        emitter.writer.write(").magnitudines().into_iter().map(|d| usize::try_from(d).expect(\"negative lane extent\")).collect::<Vec<_>>(); ");
        emitter.writer.write("let ");
        emitter.writer.write(&snapshots);
        emitter.writer.write(" = (&");
        emitter.writer.write(&snapshot_destination);
        emitter.writer.write("[..], &");
        emitter.writer.write(&snapshot_destination);
        emitter.writer.write("[..]); ");
    }
    emitter.writer.write("let ");
    emitter.writer.write(&lanes);
    emitter.writer.write(" = ");
    emitter.writer.write(&snapshot_destination);
    emitter.writer.write(".len(); let ");
    emitter.writer.write(&workers);
    emitter.writer.write(" = ");
    emitter
        .writer
        .write(&emitter.codegen.host_worker_count_expr());
    emitter.writer.write("; let ");
    emitter.writer.write(&result);
    emitter.writer.write(" = faber::lane_launch::run_typed(");
    emitter.writer.write(&lanes);
    emitter.writer.write(", ");
    emitter.writer.write(&workers);
    emitter.writer.write(", &");
    emitter.writer.write(&snapshots);
    emitter.writer.write(", | ");
    emitter.writer.write(&linear);
    emitter.writer.write(", (__source, __destination), ");
    emitter.writer.write(&writes);
    emitter.writer.write("| { let ");
    emitter.writer.write(&fault);
    emitter
        .writer
        .write(" = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let mut ");
    emitter.writer.write(&access);
    emitter
        .writer
        .write(" = faber::lane_launch::LaneAccess::new(__source, __destination, &");
    emitter.writer.write(&shape);
    emitter.writer.write(", ");
    emitter.writer.write(&writes);
    emitter.writer.write(", 0u64); ");

    let remainder = emitter.codegen.temp_name('q', iter.id.0);
    emitter.writer.write("let mut ");
    emitter.writer.write(&remainder);
    emitter.writer.write(" = ");
    emitter.writer.write(&linear);
    emitter.writer.write("; ");
    for axis in (0..coordinates.len()).rev() {
        let (coordinate_def, _) = coordinates[axis];
        let coordinate = emitter.codegen.resolve_def(coordinate_def);
        let carrier = iteration::coordinate_carrier(emitter, coordinate_def);
        emitter.writer.write("let ");
        emitter.writer.write(coordinate);
        emitter.writer.write(" = ");
        emitter.writer.write(carrier);
        emitter.writer.write("::try_from(");
        emitter.writer.write(&remainder);
        emitter.writer.write(" % ");
        emitter.writer.write(&shape);
        emitter.writer.write("[");
        emitter.writer.write(&axis.to_string());
        emitter.writer.write("]).expect(\"lane coordinate exceeds ");
        emitter.writer.write(carrier);
        emitter.writer.write("\"); ");
        emitter.writer.write(&remainder);
        emitter.writer.write(" /= ");
        emitter.writer.write(&shape);
        emitter.writer.write("[");
        emitter.writer.write(&axis.to_string());
        emitter.writer.write("]; ");
    }
    if source.is_some() {
        write_source_binder_read(
            emitter,
            binding,
            &access,
            &coordinates
                .iter()
                .map(|(coordinate, _)| iteration::coordinate_i64_expression(emitter, *coordinate))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    let context = FastLaneContext {
        access: &access,
        coordinates,
        bindings: &plan.bindings,
        interior_axis: None,
    };
    let previous = emitter
        .codegen
        .replace_tensor_loop_access_bindings(Some(plan.bindings.clone()));
    let body_result = emit_lane_statements(emitter, &block.statements, &context);
    emitter
        .codegen
        .replace_tensor_loop_access_bindings(previous);
    body_result?;
    emitter.writer.write("})); match ");
    emitter.writer.write(&fault);
    emitter
        .writer
        .write(" { Ok(()) => faber::lane_launch::TensorLaneResult::Complete, Err(error) => faber::lane_launch::TensorLaneResult::Fault { error }, } }); match ");
    emitter.writer.write(&result);
    emitter.writer.write(" { Ok(chunks) => (");
    emitter.expr_unwrapped(destination)?;
    emitter.writer.write(").apply_lane_writes(chunks.into_iter().flatten().map(|write| (write.index, write.value))), Err(faber::lane_launch::TensorLaneLaunchError::Fault { writes, error, .. }) => { (");
    emitter.expr_unwrapped(destination)?;
    emitter.writer.write(").apply_lane_writes(writes.into_iter().flatten().map(|write| (write.index, write.value))); std::panic::resume_unwind(error); }, Err(faber::lane_launch::TensorLaneLaunchError::Overlap { message }) => panic!(\"{message}\"), } }");
    Ok(true)
}

/// PERF (§5.1): the kernel plain-slice lane set. After the worker pool
/// declines a multi-tensor lane loop, the scoped `TensorLaneSet` form still
/// carries per-element coordinate-array accessors (`source_get_lane(&[i64…])`
/// folds the shape and widens every coordinate per access). This form binds
/// the row-major linear index once per iteration and addresses every slot's
/// slice through it (`lane_at` / `set_lane_at`), so the hot loop carries no
/// per-access coordinate fold, carrier widening or checked boundary. Proven
/// own-coordinate accesses take the plain form; computed reads keep the
/// checked accessor; the checked sequential loop remains the runtime-decline
/// fallback.
///
/// WHY kernels only: the scoped accessor form is the pinned emission for
/// plain-function lane loops; this body shape changes their pinned tests for
/// no measured beneficiary.
pub(super) fn try_emit_kernel_plain_lane_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if !thread_lane || catch.is_some() || coordinates.is_empty() {
        return Ok(false);
    }
    let Some(plan) = plan_lane_set_access(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        block,
        catch,
    ) else {
        return Ok(false);
    };
    // A plan without a lane set is not this form: decline like the plan check above,
    // so a later lowering (or the named refusal) takes the loop.
    let Some(lane_set) = plan.lane_set.as_ref() else {
        return Ok(false);
    };
    let access = plan.bindings.access_name().to_owned();
    let linear = emitter.codegen.temp_name('x', iter.id.0);
    let bindings = TensorLoopAccessBindings::new_lane_set_plain(
        plan.bindings.lane_slots.clone(),
        plan.bindings.proven_indices.clone(),
        linear.clone(),
    );
    write_lane_set_entry(emitter, lane_set, &bindings)?;

    for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
        let carrier = iteration::coordinate_carrier(emitter, *coordinate);
        emitter.writer.write("for ");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(*coordinate));
        emitter.writer.write(" in 0");
        emitter.writer.write(carrier);
        emitter.writer.write("..");
        write_access_extent_as(emitter, &access, axis, plan.axes[axis], carrier);
        emitter.writer.write(" { ");
    }
    write_plain_linear_binding(emitter, &access, coordinates, &plan.axes, &linear);
    // The binder read stays inside the plain-bindings scope: an unused binder
    // still costs one plain read, exactly like the accessor form.
    emitter
        .writer
        .write(iteration::binder_let_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&access);
    emitter.writer.write(".lane_at(");
    emitter.writer.write(&linear);
    emitter.writer.write("); ");
    let context = FastLaneContext {
        access: &access,
        coordinates,
        bindings: &bindings,
        interior_axis: None,
    };
    let previous = emitter
        .codegen
        .replace_tensor_loop_access_bindings(Some(bindings.clone()));
    let body_result = emit_lane_statements(emitter, &block.statements, &context);
    emitter
        .codegen
        .replace_tensor_loop_access_bindings(previous);
    body_result?;
    for _ in coordinates {
        emitter.writer.write(" }");
    }
    emitter.writer.write("}) { ");
    let fallback = iteration::try_emit_coordinate_for_loop(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        block,
        catch,
    )?;
    if !fallback {
        return Err(CodegenError {
            message: "admitted tensor loop has no baseline emitter".to_owned(),
            args: Vec::new(),
        });
    }
    emitter.writer.write("} }");
    Ok(true)
}

/// Bind the row-major linear index once per iteration by folding the
/// coordinates left to right: `(((c0) as usize) * e1 + ((c1) as usize)) * e2 +
/// ((c2) as usize) …`, with literal extents inlined and symbolic extents read
/// from the loop's common shape (the same shape every slot was admitted
/// against). The fold is required at every rank: summing the coordinate
/// products without folding multiplies an outer coordinate by only the next
/// axis, which is the rank-two offset by coincidence.
fn write_plain_linear_binding(
    emitter: &mut ExprEmitter<'_, '_>,
    access: &str,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    axes: &[Option<i64>],
    linear: &str,
) {
    let mut expression = String::new();
    for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
        let coordinate = format!("(({}) as usize)", emitter.codegen.resolve_def(*coordinate));
        if axis == 0 {
            expression = coordinate;
            continue;
        }
        let stride = match axes[axis] {
            Some(extent) => format!("{extent}usize"),
            None => format!("({access}.shape()[{axis}])"),
        };
        expression = format!("({expression}) * {stride} + {coordinate}");
    }
    emitter.writer.write("let ");
    emitter.writer.write(linear);
    emitter.writer.write(" = ");
    emitter.writer.write(&expression);
    emitter.writer.write("; ");
}

/// Attempt the dense pair (or destination-only) path, emitting the existing
/// scalar-index loop as the fallback. The runtime declines before calling the
/// closure for aliases, views, shape mismatch, or destination-lock contention.
pub(super) fn try_emit_loop_access(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    let Some(plan) = plan_loop_access(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        block,
        catch,
    )
    .or_else(|| {
        plan_lane_set_access(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )
    }) else {
        return Ok(false);
    };

    let access = plan.bindings.access_name().to_owned();
    let binder = if plan.source.is_some() {
        FastBinder::SourceRead(binding)
    } else {
        FastBinder::Unused
    };
    match &plan.lane_set {
        Some(places) => write_lane_set_entry(emitter, places, &plan.bindings)?,
        None => write_fast_entry(emitter, plan.source.as_ref(), &plan.destination, &access)?,
    }

    let previous = emitter
        .codegen
        .replace_tensor_loop_access_bindings(Some(plan.bindings.clone()));
    let fast_result = emit_fast_loop(
        emitter,
        &access,
        coordinates,
        binder,
        &plan.axes,
        &plan.axis_dims,
        block,
        &plan.bindings,
    );
    emitter
        .codegen
        .replace_tensor_loop_access_bindings(previous);
    fast_result?;

    emitter.writer.write("}) { ");
    let fallback = if coordinates.is_empty() {
        iteration::generate_flat_tensor_for_expr_with_emitter(
            emitter,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )
        .map(|()| true)
    } else {
        iteration::try_emit_coordinate_for_loop(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )
    };
    if !fallback? {
        return Err(CodegenError {
            message: "admitted tensor loop has no baseline emitter".to_owned(),
            args: Vec::new(),
        });
    }
    emitter.writer.write("} }");
    Ok(true)
}

pub(super) fn plan_loop_access(
    emitter: &ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Option<TensorLoopAccessPlan> {
    let LoopHead {
        iter_root,
        iter_element,
        axes,
        axis_dims,
    } = loop_head(emitter, mode, coordinates, thread_lane, iter, block, catch)?;

    let mut facts = LoopAccessFacts {
        iter_element,
        binder: binding,
        binder_used: false,
        local_scalars: FxHashSet::default(),
        tensor_roots: FxHashSet::default(),
        written_roots: FxHashSet::default(),
        tensor_access_count: 0,
        destination: None,
        lane_set: None,
    };
    facts.tensor_roots.insert(iter_root);
    collect_local_scalars(emitter, block, &mut facts.local_scalars);
    if !supported_block(emitter, block, &mut facts) {
        return None;
    }
    let mut written = facts.written_roots.iter().copied();
    let destination_root = written.next()?;
    if written.next().is_some() {
        return None;
    }
    // Route before moving the destination expression out of the facts: both
    // admission predicates read the facts wholesale.
    let destination_only = admits_destination_only_shape(&facts, destination_root, iter_root);
    let pair_roots = admits_pair_roots(&facts, destination_root, iter_root);
    let destination = facts.destination?;
    let (destination_element, destination_shape) = tensor_parts(destination.ty, emitter.types)?;
    if destination_element != iter_element {
        return None;
    }
    let destination_axes = iteration::index_axes(destination_shape, emitter.types)?;
    if !shapes_compatible(&axes, &destination_axes) {
        return None;
    }

    // PERF (n2-5): an unused lane binder over the very tensor being written
    // needs no element read at all, so the pair's alias guard is unnecessary —
    // one destination guard covers it. The read-write-same-tensor shape
    // (`for from field at [i] thread lane let old { … field[[i]] ← … }` with
    // `old` unused) lands here because the pair path must decline it.
    if destination_only {
        return Some(TensorLoopAccessPlan {
            source: None,
            destination,
            axes,
            axis_dims,
            bindings: TensorLoopAccessBindings::new_destination(
                emitter.codegen.temp_name('a', iter.id.0),
                iter_root,
            ),
            lane_set: None,
        });
    }

    if !pair_roots || !mutable_tensor_reference(destination.ty, emitter.types) {
        return None;
    }

    Some(TensorLoopAccessPlan {
        source: Some(iter.clone()),
        destination,
        axes,
        axis_dims,
        bindings: TensorLoopAccessBindings::new_pair(
            emitter.codegen.temp_name('a', iter.id.0),
            iter_root,
            destination_root,
        ),
        lane_set: None,
    })
}

/// What every dense lane-loop admission shares: a threaded `ex` loop over one
/// directly named tensor of scalar elements, with a plain body.
struct LoopHead {
    iter_root: DefId,
    iter_element: TypeId,
    axes: Vec<Option<i64>>,
    axis_dims: Vec<IndexId>,
}

fn loop_head(
    emitter: &ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Option<LoopHead> {
    if !thread_lane || !matches!(mode, HirForMode::From) || catch.is_some() {
        return None;
    }
    let iter_root = direct_tensor_root(emitter, iter)?;
    let (iter_element, shape) = tensor_parts(iter.ty, emitter.types)?;
    let axes = iteration::index_axes(shape, emitter.types)?;
    let axis_dims = match emitter.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    };
    if !axes_admit_rank(&axes, coordinates) {
        return None;
    }
    if !scalar_type(emitter.types, Some(iter_element)) {
        return None;
    }
    if block.breakable.is_some() || block.expr.is_some() {
        return None;
    }
    Some(LoopHead {
        iter_root,
        iter_element,
        axes,
        axis_dims,
    })
}

/// PERF: the many-tensor admission. A lane loop that reads several tensors
/// and writes one or more (every tensor of the loop's one shape) takes every
/// storage lock once for the whole loop instead of one lock per element
/// access — the shape the pair and destination-only forms cannot admit, as in
/// a stencil that reads a field and its four neighbour planes into two
/// outputs. The runtime still declines (aliased storage, non-dense writes,
/// mismatched shapes, lock contention) into the checked loop emitted as the
/// fallback, so admission here only promises the body is a plain scalar
/// lane body.
///
/// WHY a separate planner: the pair planner's two-root contract is pinned by
/// its own tests and by the peel, whose reordering argument reasons about one
/// written root; this planner runs after it declines and never peels.
pub(super) fn plan_lane_set_access(
    emitter: &ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Option<TensorLoopAccessPlan> {
    let LoopHead {
        iter_root,
        iter_element,
        axes,
        axis_dims,
    } = loop_head(emitter, mode, coordinates, thread_lane, iter, block, catch)?;

    let mut facts = LoopAccessFacts {
        iter_element,
        binder: binding,
        binder_used: false,
        local_scalars: FxHashSet::default(),
        tensor_roots: FxHashSet::default(),
        written_roots: FxHashSet::default(),
        tensor_access_count: 0,
        destination: None,
        lane_set: Some(LaneSetFacts {
            coordinates: coordinates.to_vec(),
            places: Vec::new(),
            indices: Vec::new(),
        }),
    };
    facts.tensor_roots.insert(iter_root);
    collect_local_scalars(emitter, block, &mut facts.local_scalars);
    if !supported_block(emitter, block, &mut facts) {
        return None;
    }
    // The iteration root is the shape and the binder's source: a loop that
    // also writes it keeps the checked path, where each lane's read sees the
    // earlier lanes' stores exactly as the sequential body does.
    if facts.written_roots.is_empty() || facts.written_roots.contains(&iter_root) {
        return None;
    }
    let lane_set = facts.lane_set.take()?;
    for (_, place) in &lane_set.places {
        let (_, place_shape) = tensor_parts(place.ty, emitter.types)?;
        let place_axes = iteration::index_axes(place_shape, emitter.types)?;
        if !shapes_compatible(&axes, &place_axes) {
            return None;
        }
    }
    let mut reads = vec![iter.clone()];
    let mut slots = vec![(iter_root, TensorLoopAccessRole::Source)];
    let mut writes = Vec::new();
    for (root, place) in &lane_set.places {
        if *root == iter_root {
            continue;
        }
        if facts.written_roots.contains(root) {
            writes.push(place.clone());
            slots.push((*root, TensorLoopAccessRole::Destination));
        } else {
            reads.push(place.clone());
            slots.push((*root, TensorLoopAccessRole::Source));
        }
    }
    if writes.is_empty() {
        return None;
    }
    // Slot order is the runtime array order: reads first (iteration root
    // leading), then writes, each in first-appearance order.
    slots.sort_by_key(|(_, role)| *role == TensorLoopAccessRole::Destination);
    let base = emitter.codegen.temp_name('a', iter.id.0);
    let (mut read_index, mut write_index) = (0, 0);
    let slots = slots
        .into_iter()
        .map(|(root, role)| {
            let name = match role {
                TensorLoopAccessRole::Source => {
                    read_index += 1;
                    format!("{base}_r{}", read_index - 1)
                }
                TensorLoopAccessRole::Destination => {
                    write_index += 1;
                    format!("{base}_w{}", write_index - 1)
                }
            };
            LaneSlot { root, role, name }
        })
        .collect();
    Some(TensorLoopAccessPlan {
        source: Some(iter.clone()),
        destination: writes[0].clone(),
        axes,
        axis_dims,
        bindings: TensorLoopAccessBindings::new_lane_set(slots, lane_set.indices),
        lane_set: Some(LaneSetPlaces { reads, writes }),
    })
}

pub(super) fn direct_tensor_root(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
) -> Option<DefId> {
    let HirExpressionKind::Path(def_id) = &expression.kind else {
        return None;
    };
    tensor_parts(expression.ty, emitter.types)?;
    if emitter.codegen.alias_bind_has_projected_source(*def_id) {
        return None;
    }
    Some(emitter.codegen.alias_bind_root(*def_id))
}

/// The admission's rank law: at least one axis exists, a flat lane loop (no
/// bound coordinates) iterates exactly one axis, and a coordinate loop binds
/// one coordinate per axis.
fn axes_admit_rank(axes: &[Option<i64>], coordinates: &[(DefId, radix_lexer::Symbol)]) -> bool {
    if axes.is_empty() {
        return false;
    }
    if coordinates.is_empty() {
        return axes.len() == 1;
    }
    axes.len() == coordinates.len()
}

/// Whether the walk's facts select the destination-only admission (n2-5): the
/// binder is never read, and the loop's one tensor root is the written
/// destination itself, so no source read and no alias guard exist at all.
fn admits_destination_only_shape(
    facts: &LoopAccessFacts,
    destination_root: DefId,
    iter_root: DefId,
) -> bool {
    !facts.binder_used
        && destination_root == iter_root
        && facts.tensor_roots.len() == 1
        && facts.tensor_roots.contains(&iter_root)
}

/// Whether the walk's facts select the pair admission: the iteration root and
/// the written root are distinct, and every tensor the body touches is one of
/// the two, so the runtime's two guards cover exactly the loop's roots.
fn admits_pair_roots(facts: &LoopAccessFacts, destination_root: DefId, iter_root: DefId) -> bool {
    destination_root != iter_root
        && facts.tensor_roots.contains(&iter_root)
        && facts.tensor_roots.contains(&destination_root)
        && facts
            .tensor_roots
            .iter()
            .all(|root| *root == iter_root || *root == destination_root)
}

/// Resolve a type through its access marker, aliases and refs to the
/// underlying entry, or `None` when no type is attached.
fn underlying_type(types: &TypeTable, ty: Option<TypeId>) -> Option<&radix_types::Type> {
    let mut resolved = types.peel_access_marker(ty?).1;
    loop {
        match types.get(resolved) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => resolved = *inner,
            underlying => return Some(underlying),
        }
    }
}

fn shapes_compatible(source: &[Option<i64>], destination: &[Option<i64>]) -> bool {
    source.len() == destination.len()
        && source
            .iter()
            .zip(destination)
            .all(|(a, b)| !matches!((a, b), (Some(x), Some(y)) if x != y))
}

fn same_static_shape(
    types: &TypeTable,
    source: Option<TypeId>,
    destination: Option<TypeId>,
) -> bool {
    let Some((_, source_shape)) = tensor_parts(source, types) else {
        return false;
    };
    let Some((_, dest_shape)) = tensor_parts(destination, types) else {
        return false;
    };
    if source_shape == dest_shape {
        return true;
    }
    let Some(source_axes) = iteration::index_axes(source_shape, types) else {
        return false;
    };
    let Some(dest_axes) = iteration::index_axes(dest_shape, types) else {
        return false;
    };
    source_axes.len() == dest_axes.len()
        && source_axes
            .iter()
            .zip(&dest_axes)
            .all(|(a, b)| matches!((a, b), (Some(x), Some(y)) if x == y))
}

fn tensor_parts(ty: Option<TypeId>, types: &TypeTable) -> Option<(TypeId, radix_types::IndexId)> {
    match underlying_type(types, ty) {
        Some(Type::Tensor(element, shape)) => Some((*element, *shape)),
        _ => None,
    }
}

fn mutable_tensor_reference(ty: Option<TypeId>, types: &TypeTable) -> bool {
    let Some(ty) = ty else {
        return false;
    };
    let (marker, payload) = types.peel_access_marker(ty);
    matches!(marker, Some(radix_types::AccessMarker::Mut))
        && tensor_parts(Some(payload), types).is_some()
}

struct LoopAccessFacts {
    iter_element: TypeId,
    binder: DefId,
    binder_used: bool,
    local_scalars: FxHashSet<DefId>,
    tensor_roots: FxHashSet<DefId>,
    written_roots: FxHashSet<DefId>,
    tensor_access_count: usize,
    destination: Option<HirExpression>,
    /// The many-tensor admission's extra facts; `None` for the pair and
    /// destination-only walks, which keep their narrower grammar.
    lane_set: Option<LaneSetFacts>,
}

/// What the many-tensor walk records beyond the pair walk: one place per
/// tensor root in first-appearance order, and a lane-index certificate for
/// every access whose index is exactly the loop's coordinates.
struct LaneSetFacts {
    coordinates: Vec<(DefId, radix_lexer::Symbol)>,
    places: Vec<(DefId, HirExpression)>,
    indices: Vec<(radix_hir::HirId, TensorLoopIndexProof)>,
}

impl LoopAccessFacts {
    /// Record a tensor access in the many-tensor walk: remember the root's
    /// first place and certify an index that is exactly the loop coordinates.
    fn note_lane_set_access(
        &mut self,
        emitter: &ExprEmitter<'_, '_>,
        root: DefId,
        object: &HirExpression,
        index: &HirExpression,
    ) {
        let Some(lane_set) = self.lane_set.as_mut() else {
            return;
        };
        if !lane_set.places.iter().any(|(known, _)| *known == root) {
            lane_set.places.push((root, object.clone()));
        }
        if exact_coordinate_index(emitter, index, &lane_set.coordinates) {
            lane_set.indices.push((
                index.id,
                TensorLoopIndexProof {
                    coordinates: lane_set.coordinates.iter().map(|(def, _)| *def).collect(),
                    offset: None,
                },
            ));
        }
    }
}

fn collect_local_scalars(
    emitter: &ExprEmitter<'_, '_>,
    block: &HirBlock,
    locals: &mut FxHashSet<DefId>,
) {
    for statement in &block.statements {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                if scalar_type(
                    emitter.types,
                    local
                        .ty
                        .or_else(|| local.init.as_ref().and_then(|init| init.ty)),
                ) {
                    locals.insert(local.def_id);
                }
            }
            HirStatementKind::Expr(expression) => match &expression.kind {
                HirExpressionKind::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_local_scalars(emitter, then_block, locals);
                    if let Some(block) = else_block {
                        collect_local_scalars(emitter, block, locals);
                    }
                }
                HirExpressionKind::Block(block) => collect_local_scalars(emitter, block, locals),
                _ => {}
            },
            _ => {}
        }
    }
}

fn supported_block(
    emitter: &ExprEmitter<'_, '_>,
    block: &HirBlock,
    facts: &mut LoopAccessFacts,
) -> bool {
    if block.breakable.is_some() || block.expr.is_some() {
        return false;
    }
    block
        .statements
        .iter()
        .all(|statement| supported_statement(emitter, statement, facts))
}

fn supported_statement(
    emitter: &ExprEmitter<'_, '_>,
    statement: &HirStatement,
    facts: &mut LoopAccessFacts,
) -> bool {
    match &statement.kind {
        HirStatementKind::Local(local) => {
            if local.is_await
                || local.runtime_provided
                || local.await_store.is_some()
                || !scalar_type(
                    emitter.types,
                    local
                        .ty
                        .or_else(|| local.init.as_ref().and_then(|init| init.ty)),
                )
            {
                return false;
            }
            let Some(init) = local.init.as_ref() else {
                return false;
            };
            let before = facts.tensor_access_count;
            let supported = supported_value(emitter, init, facts);
            // The pair walk keeps locals free of tensor reads; the
            // many-tensor walk binds scalars from several tensors.
            supported && (facts.lane_set.is_some() || facts.tensor_access_count == before)
        }
        HirStatementKind::Expr(expression) => match &expression.kind {
            HirExpressionKind::If { .. } => supported_if(emitter, expression, facts),
            HirExpressionKind::For {
                mode: HirForMode::Range,
                coordinates,
                filum: None,
                iter,
                body,
                ..
            } if coordinates.is_empty()
                && matches!(iter.kind, HirExpressionKind::Range { .. })
                && supported_nested_range(emitter, iter, body, facts) =>
            {
                true
            }
            _ => supported_value(emitter, expression, facts),
        },
        HirStatementKind::IncDec(inc_dec) => {
            matches!(&inc_dec.target.kind, HirExpressionKind::Path(def_id) if facts.local_scalars.contains(def_id))
                && scalar_type(emitter.types, inc_dec.target.ty)
        }
        HirStatementKind::Pass => true,
        HirStatementKind::Return(_)
        | HirStatementKind::ReturnThread(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Guard(_) => false,
    }
}

fn supported_nested_range(
    emitter: &ExprEmitter<'_, '_>,
    iter: &HirExpression,
    body: &HirBlock,
    facts: &mut LoopAccessFacts,
) -> bool {
    let accesses_before = facts.tensor_access_count;
    supported_range_iter(emitter, iter, facts)
        && supported_block(emitter, body, facts)
        && facts.tensor_access_count == accesses_before
}

fn supported_range_iter(
    emitter: &ExprEmitter<'_, '_>,
    iter: &HirExpression,
    facts: &mut LoopAccessFacts,
) -> bool {
    let HirExpressionKind::Range {
        start, end, step, ..
    } = &iter.kind
    else {
        return false;
    };
    supported_value(emitter, start, facts)
        && supported_value(emitter, end, facts)
        && step
            .as_ref()
            .is_none_or(|step| supported_value(emitter, step, facts))
}

fn supported_value(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    facts: &mut LoopAccessFacts,
) -> bool {
    match &expression.kind {
        HirExpressionKind::Literal(_) => {
            scalar_type(emitter.types, expression.ty) || expression.ty.is_none()
        }
        HirExpressionKind::Path(def_id) => {
            if *def_id == facts.binder {
                facts.binder_used = true;
            }
            scalar_type(emitter.types, expression.ty)
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            scalar_type(emitter.types, expression.ty)
                && supported_value(emitter, lhs, facts)
                && supported_value(emitter, rhs, facts)
        }
        HirExpressionKind::Unary(_, operand) => {
            scalar_type(emitter.types, expression.ty) && supported_value(emitter, operand, facts)
        }
        HirExpressionKind::Index(object, index) => {
            let Some(root) = direct_tensor_root(emitter, object) else {
                return false;
            };
            let Some((element, _)) = tensor_parts(object.ty, emitter.types) else {
                return false;
            };
            if element != facts.iter_element || !scalar_type(emitter.types, expression.ty) {
                return false;
            }
            facts.tensor_access_count += 1;
            facts.tensor_roots.insert(root);
            facts.note_lane_set_access(emitter, root, object, index);
            supported_index(emitter, index, facts)
        }
        HirExpressionKind::Assign(target, value) => {
            supported_assignment(emitter, target, value, facts)
        }
        _ => false,
    }
}

fn supported_if(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    facts: &mut LoopAccessFacts,
) -> bool {
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch,
        else_block,
    } = &expression.kind
    else {
        return false;
    };
    then_catch.is_none()
        && supported_value(emitter, cond, facts)
        && supported_block(emitter, then_block, facts)
        && else_block
            .as_ref()
            .is_none_or(|block| supported_block(emitter, block, facts))
}

fn supported_assignment(
    emitter: &ExprEmitter<'_, '_>,
    target: &HirExpression,
    value: &HirExpression,
    facts: &mut LoopAccessFacts,
) -> bool {
    match &target.kind {
        HirExpressionKind::Index(object, index) => {
            let Some(root) = direct_tensor_root(emitter, object) else {
                return false;
            };
            let Some((element, _)) = tensor_parts(object.ty, emitter.types) else {
                return false;
            };
            // WHY: a store whose root is the iteration root is the
            // destination-only shape (n2-5): the walk admits it and the
            // planner routes it — the pair branch declines a same-root
            // destination, the destination-only branch requires it. Stores to
            // any other single root remain the pair shape.
            if element != facts.iter_element || !mutable_tensor_reference(object.ty, emitter.types)
            {
                return false;
            }
            facts.tensor_access_count += 1;
            facts.tensor_roots.insert(root);
            facts.written_roots.insert(root);
            facts.destination.get_or_insert_with(|| (**object).clone());
            facts.note_lane_set_access(emitter, root, object, index);
            supported_index(emitter, index, facts)
                && supported_store_value(emitter, value, element, facts)
        }
        HirExpressionKind::Path(def_id) => {
            facts.local_scalars.contains(def_id)
                && scalar_type(emitter.types, target.ty)
                && supported_value(emitter, value, facts)
        }
        _ => false,
    }
}

/// Admit only the non-recoverable numeric store conversions that the Rust
/// emitter already lowers through its exact store helpers: both the
/// compiler-inserted implicit store and an authored explicit `↦` (n2-5: the
/// benchmark's `initialize` writes `((17 * i + 3) % 256) ↦ i32`). Authored
/// conversion routes and recovery expressions remain outside the guard
/// callback.
fn supported_store_value(
    emitter: &ExprEmitter<'_, '_>,
    value: &HirExpression,
    destination_element: TypeId,
    facts: &mut LoopAccessFacts,
) -> bool {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route,
        implicit: _,
    } = &value.kind
    else {
        return supported_value(emitter, value, facts);
    };

    *target == destination_element
        && params.is_empty()
        && recovery.is_none()
        && route.is_none()
        && scalar_numeric_type(emitter.types, Some(*target))
        && (super::super::exact_int::store_applies(emitter, source, *target)
            || super::super::exact_int::float_store_applies(emitter, source, *target)
            || super::super::exact_int::decimal_store_applies(emitter, source, *target))
        && supported_value(emitter, source, facts)
}

fn supported_index(
    emitter: &ExprEmitter<'_, '_>,
    index: &HirExpression,
    facts: &mut LoopAccessFacts,
) -> bool {
    match &index.kind {
        HirExpressionKind::Array(elements) => elements.iter().all(|element| match element {
            HirArrayElement::Expr(expression) => supported_value(emitter, expression, facts),
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
        }),
        _ => supported_value(emitter, index, facts),
    }
}

/// Every scalar type a loop body can compute over: the numeric leaves plus
/// `bivalens`.
fn scalar_type(types: &TypeTable, ty: Option<TypeId>) -> bool {
    scalar_numeric_type(types, ty)
        || matches!(
            underlying_type(types, ty),
            Some(Type::Primitive(Primitive::Bool))
        )
}

/// The numeric scalar leaves a store conversion can target: every scalar type
/// except `bivalens` (n2-5: an explicit `↦` must land in a numeric cell).
fn scalar_numeric_type(types: &TypeTable, ty: Option<TypeId>) -> bool {
    matches!(
        underlying_type(types, ty),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        )
    )
}

/// How the fast loop establishes the lane binder before the body.
#[derive(Clone, Copy)]
enum FastBinder {
    /// Pair path: the binder is element-read from the guarded source.
    SourceRead(DefId),
    /// Destination-only path (n2-5): admission proved the binder unused in the
    /// body, so no element read happens at all — the dead `index_get` the
    /// fallback still carries (kept for view receivers) is simply never
    /// emitted here.
    Unused,
}

/// What the fast-body walker needs per access expression: the access
/// receiver, the loop's coordinate bindings in rank order, the root bindings
/// that resolve a tensor place to its role, and the axis whose interior
/// bounds establish a relational fact for literal neighbor offsets.
#[derive(Clone, Copy)]
struct FastLaneContext<'a> {
    access: &'a str,
    coordinates: &'a [(DefId, radix_lexer::Symbol)],
    bindings: &'a TensorLoopAccessBindings,
    interior_axis: Option<usize>,
}

/// The admitted boundary peel (n2 readout: LLVM leaves the dead
/// `i == 0 || i == N-1` test in the loop). When the body's first statement is
/// an `si` whose condition is exactly `coordinate ≡ 0 or coordinate ≡
/// <extent − 1>`, the two edge iterations run before the loop and the
/// interior loop drops the condition.
struct BoundaryPeel<'a> {
    then_block: &'a HirBlock,
    else_block: Option<&'a HirBlock>,
    rest: &'a [HirStatement],
}

/// Emit the admitted fast loop: the flat lane loop over the one axis when no
/// coordinates are bound, otherwise a coordinate loop — peeled at rank one
/// when the boundary admission holds.
fn emit_fast_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    access: &str,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binder: FastBinder,
    axes: &[Option<i64>],
    axis_dims: &[IndexId],
    block: &HirBlock,
    bindings: &TensorLoopAccessBindings,
) -> Result<(), CodegenError> {
    if coordinates.is_empty() {
        return emit_flat_lane_loop(emitter, access, binder, axes[0], block);
    }

    let context = FastLaneContext {
        access,
        coordinates,
        bindings,
        interior_axis: None,
    };
    if coordinates.len() == 1
        && bindings.admits_boundary_peel()
        && let Some(peel) = admit_boundary_peel(
            emitter,
            block,
            coordinates[0].0,
            axes[0],
            axis_dims[0],
            bindings.destination_root(),
        )
    {
        return emit_peeled_loop(emitter, &context, coordinates[0].0, binder, axes[0], &peel);
    }

    for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
        let carrier = iteration::coordinate_carrier(emitter, *coordinate);
        emitter.writer.write("for ");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(*coordinate));
        emitter.writer.write(" in 0");
        emitter.writer.write(carrier);
        emitter.writer.write("..");
        write_access_extent_as(emitter, access, axis, axes[axis], carrier);
        emitter.writer.write(" { ");
    }
    if let FastBinder::SourceRead(binding) = binder {
        let index = coordinates
            .iter()
            .map(|(coordinate, _)| iteration::coordinate_i64_expression(emitter, *coordinate))
            .collect::<Vec<_>>()
            .join(", ");
        write_source_binder_read(emitter, binding, access, &index);
    }
    emitter.writer.write("{ ");
    emit_lane_statements(emitter, &block.statements, &context)?;
    emitter.writer.write(" }");
    for _ in coordinates {
        emitter.writer.write(" }");
    }
    Ok(())
}

fn write_access_extent_as(
    emitter: &mut ExprEmitter<'_, '_>,
    access: &str,
    axis: usize,
    extent: Option<i64>,
    carrier: &str,
) {
    if carrier == "i64" {
        write_access_extent(emitter, access, axis, extent);
    } else {
        emitter.writer.write("(");
        write_access_extent(emitter, access, axis, extent);
        emitter.writer.write(" as ");
        emitter.writer.write(carrier);
        emitter.writer.write(")");
    }
}

/// names, the shape an admitted loop with no bound coordinates takes.
fn emit_flat_lane_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    access: &str,
    binder: FastBinder,
    extent: Option<i64>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    // WHY: the flat destination-only lane is never referenced (there is no
    // binder read), so it binds `_` and the emitted code stays warning-clean.
    let lane = match binder {
        FastBinder::SourceRead(binding) => emitter.codegen.temp_name('i', binding.0),
        FastBinder::Unused => "_".to_owned(),
    };
    emitter.writer.write("for ");
    emitter.writer.write(&lane);
    emitter.writer.write(" in 0i64..");
    write_access_extent(emitter, access, 0, extent);
    emitter.writer.write(" { ");
    if let FastBinder::SourceRead(binding) = binder {
        write_source_binder_read(emitter, binding, access, &lane);
    }
    emit_fast_block(emitter, block)?;
    emitter.writer.write(" }");
    Ok(())
}

/// Whether the body admits the boundary peel for `coordinate`'s axis.
///
/// WHY conservative: rank one only, the `si` must be the first statement, the
/// condition must name the literal edges of exactly that axis (a literal
/// extent matches `k − 1` as a literal or a subtraction; a symbolic extent
/// matches `N − 1` only when `N` resolves to the axis's size parameter), and
/// the body must never read the destination — peeling runs both edges before
/// the interior, which is observable only when a later iteration reads an
/// earlier iteration's destination write. Anything else leaves the loop
/// unchanged (the fallback loop is never peeled; it is the semantic
/// reference).
fn admit_boundary_peel<'a>(
    emitter: &ExprEmitter<'_, '_>,
    block: &'a HirBlock,
    coordinate: DefId,
    axis_extent: Option<i64>,
    axis_dim: IndexId,
    destination_root: DefId,
) -> Option<BoundaryPeel<'a>> {
    if body_reads_destination_root(emitter, &block.statements, destination_root) {
        return None;
    }
    let [first, rest @ ..] = &block.statements[..] else {
        return None;
    };
    let HirStatementKind::Expr(expression) = &first.kind else {
        return None;
    };
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block,
    } = &expression.kind
    else {
        return None;
    };
    let HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) = &cond.kind else {
        return None;
    };
    let lhs_is_zero = comparison_edge_is_zero(emitter, lhs, coordinate, axis_extent, axis_dim)?;
    let rhs_is_zero = comparison_edge_is_zero(emitter, rhs, coordinate, axis_extent, axis_dim)?;
    if lhs_is_zero == rhs_is_zero {
        // Both comparisons name the same edge (or neither is an edge), so the
        // condition does not select exactly the two boundary lanes.
        return None;
    }
    Some(BoundaryPeel {
        then_block,
        else_block: else_block.as_ref(),
        rest,
    })
}

/// One `≡` comparison of a peel condition: `Some(true)` when it is
/// `coordinate ≡ 0`, `Some(false)` when it is `coordinate ≡ <extent> − 1`,
/// `None` when it has any other shape.
fn comparison_edge_is_zero(
    emitter: &ExprEmitter<'_, '_>,
    comparison: &HirExpression,
    coordinate: DefId,
    axis_extent: Option<i64>,
    axis_dim: IndexId,
) -> Option<bool> {
    // `≡` lowers as `Eq` from real source; `StrictEq` is the same `==`
    // comparison in hand-built HIR, so both spellings name an edge here.
    let HirExpressionKind::Binary(HirBinOp::Eq | HirBinOp::StrictEq, lhs, rhs) = &comparison.kind
    else {
        return None;
    };
    let coordinate_first = is_coordinate_path(lhs, emitter.codegen, coordinate);
    let coordinate_last = is_coordinate_path(rhs, emitter.codegen, coordinate);
    let operand = match (coordinate_first, coordinate_last) {
        (true, false) => rhs,
        (false, true) => lhs,
        _ => return None,
    };
    if int_literal_value(operand) == Some(0) {
        return Some(true);
    }
    operand_is_extent_minus_one(emitter, operand, axis_extent, axis_dim).then_some(false)
}

fn is_coordinate_path(
    expression: &HirExpression,
    codegen: &super::super::RustCodegen<'_>,
    coordinate: DefId,
) -> bool {
    matches!(&expression.kind, HirExpressionKind::Path(def_id) if codegen.alias_bind_root(*def_id) == coordinate)
}

fn int_literal_value(expression: &HirExpression) -> Option<u64> {
    match &expression.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        _ => None,
    }
}

/// Whether an operand of a peel comparison denotes the axis extent minus one.
/// A literal axis matches its own `k − 1` (as a literal or a subtraction of
/// literals); a symbolic axis matches `N − 1` only when `N` resolves to the
/// axis's size parameter — the `let N: i64 = t.magnitudines()[axis]` local the
/// function entry materializes, so the emitted operand is the extent itself.
fn operand_is_extent_minus_one(
    emitter: &ExprEmitter<'_, '_>,
    operand: &HirExpression,
    axis_extent: Option<i64>,
    axis_dim: IndexId,
) -> bool {
    if let Some(extent) = axis_extent {
        let last = u64::try_from(extent)
            .ok()
            .and_then(|extent| extent.checked_sub(1));
        match &operand.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value) == last,
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
                int_literal_value(lhs) == u64::try_from(extent).ok()
                    && int_literal_value(rhs) == Some(1)
            }
            _ => false,
        }
    } else {
        let IndexExpr::Param(symbol) = emitter.types.get_index(axis_dim) else {
            return false;
        };
        let HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) = &operand.kind else {
            return false;
        };
        int_literal_value(rhs) == Some(1)
            && matches!(&lhs.kind, HirExpressionKind::Path(def_id) if emitter
                .codegen
                .resolve_def(*def_id)
                == emitter.codegen.resolve_symbol(*symbol))
    }
}

/// Whether any value position in the admitted body reads the destination
/// root. WHY: with destination reads excluded, the loop's only cross-iteration
/// state is the destination itself written per lane, so reordering iterations
/// (both edges before the interior) is unobservable.
fn body_reads_destination_root(
    emitter: &ExprEmitter<'_, '_>,
    statements: &[HirStatement],
    root: DefId,
) -> bool {
    statements.iter().any(|statement| match &statement.kind {
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .is_some_and(|init| value_reads_destination_root(emitter, init, root)),
        HirStatementKind::Expr(expression) => match &expression.kind {
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                value_reads_destination_root(emitter, cond, root)
                    || body_reads_destination_root(emitter, &then_block.statements, root)
                    || else_block.as_ref().is_some_and(|block| {
                        body_reads_destination_root(emitter, &block.statements, root)
                    })
            }
            _ => value_reads_destination_root(emitter, expression, root),
        },
        // IncDec targets local scalars and Tacet reads nothing.
        _ => false,
    })
}

fn value_reads_destination_root(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    root: DefId,
) -> bool {
    match &expression.kind {
        HirExpressionKind::Index(object, index) => {
            direct_tensor_root(emitter, object) == Some(root)
                || value_reads_destination_root(emitter, index, root)
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            value_reads_destination_root(emitter, lhs, root)
                || value_reads_destination_root(emitter, rhs, root)
        }
        HirExpressionKind::Unary(_, operand) => {
            value_reads_destination_root(emitter, operand, root)
        }
        HirExpressionKind::Assign(target, value) => {
            // A store target is a write, not a read; its index arguments are
            // still values.
            let target_index_reads = match &target.kind {
                HirExpressionKind::Index(_, index) => {
                    value_reads_destination_root(emitter, index, root)
                }
                _ => false,
            };
            target_index_reads || value_reads_destination_root(emitter, value, root)
        }
        // An admitted store conversion wraps its value expression (`↦ i32`),
        // which may itself read the destination.
        HirExpressionKind::Conversion {
            source, recovery, ..
        } => {
            value_reads_destination_root(emitter, source, root)
                || recovery
                    .as_ref()
                    .is_some_and(|recovery| value_reads_destination_root(emitter, recovery, root))
        }
        _ => false,
    }
}

/// Whether any value position mentions the lane binder — used to skip the
/// binder read in peel copies whose statements cannot reference it.
fn statements_reference_binder(statements: &[HirStatement], binder: DefId) -> bool {
    statements.iter().any(|statement| match &statement.kind {
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .is_some_and(|init| value_references_binder(init, binder)),
        HirStatementKind::Expr(expression) => match &expression.kind {
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                value_references_binder(cond, binder)
                    || statements_reference_binder(&then_block.statements, binder)
                    || else_block
                        .as_ref()
                        .is_some_and(|block| statements_reference_binder(&block.statements, binder))
            }
            _ => value_references_binder(expression, binder),
        },
        _ => false,
    })
}

fn value_references_binder(expression: &HirExpression, binder: DefId) -> bool {
    match &expression.kind {
        HirExpressionKind::Path(def_id) => *def_id == binder,
        HirExpressionKind::Index(object, index) => {
            value_references_binder(object, binder) || value_references_binder(index, binder)
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            value_references_binder(lhs, binder) || value_references_binder(rhs, binder)
        }
        HirExpressionKind::Unary(_, operand) => value_references_binder(operand, binder),
        HirExpressionKind::Assign(target, value) => {
            value_references_binder(target, binder) || value_references_binder(value, binder)
        }
        // An admitted store conversion wraps its value expression, which may
        // reference the binder.
        HirExpressionKind::Conversion {
            source, recovery, ..
        } => {
            value_references_binder(source, binder)
                || recovery
                    .as_ref()
                    .is_some_and(|recovery| value_references_binder(recovery, binder))
        }
        _ => false,
    }
}

/// Emit the peeled loop: the two edge iterations before an interior loop over
/// `1 .. extent − 1` with the condition removed. A literal extent decides the
/// guards at compile time; a symbolic extent guards each edge copy and bounds
/// the interior with `saturating_sub` so a zero- or one-lane tensor runs the
/// original zero or one edge iteration and no interior.
fn emit_peeled_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    coordinate: DefId,
    binder: FastBinder,
    axis_extent: Option<i64>,
    peel: &BoundaryPeel<'_>,
) -> Result<(), CodegenError> {
    let access = context.access;
    let name = emitter.codegen.resolve_def(coordinate).to_owned();
    let carrier = iteration::coordinate_carrier(emitter, coordinate);
    let zero = format!("0{carrier}");
    let binder_edge = match binder {
        FastBinder::SourceRead(binding) => {
            statements_reference_binder(&peel.then_block.statements, binding)
                || statements_reference_binder(peel.rest, binding)
        }
        FastBinder::Unused => false,
    };
    let binder_interior = match binder {
        FastBinder::SourceRead(binding) => {
            peel.else_block
                .as_ref()
                .is_some_and(|block| statements_reference_binder(&block.statements, binding))
                || statements_reference_binder(peel.rest, binding)
        }
        FastBinder::Unused => false,
    };

    if let Some(extent) = axis_extent {
        if extent >= 1 {
            emit_peel_edge_copy(
                emitter,
                context,
                binder,
                &name,
                &zero,
                carrier,
                binder_edge,
                peel,
            )?;
        }
        if extent >= 2 {
            let last = format!("{}{carrier}", extent - 1);
            emit_peel_edge_copy(
                emitter,
                context,
                binder,
                &name,
                &last,
                carrier,
                binder_edge,
                peel,
            )?;
        }
        if extent >= 3 {
            emitter.writer.write("for ");
            emitter.writer.write(&name);
            emitter.writer.write(" in 1");
            emitter.writer.write(carrier);
            emitter.writer.write("..");
            emitter.writer.write(&(extent - 1).to_string());
            emitter.writer.write(" { ");
            if binder_interior && let FastBinder::SourceRead(binding) = binder {
                let index = coordinate_as_i64(&name, carrier);
                write_source_binder_read(emitter, binding, access, &index);
            }
            emit_peel_interior_statements(emitter, context, peel)?;
            emitter.writer.write(" }");
        }
    } else {
        emitter.writer.write("if 0i64 < ");
        write_access_extent(emitter, access, 0, None);
        emitter.writer.write(" { ");
        emit_peel_edge_body(
            emitter,
            context,
            binder,
            &name,
            &zero,
            carrier,
            binder_edge,
            peel,
        )?;
        emitter.writer.write(" } if 1i64 < ");
        write_access_extent(emitter, access, 0, None);
        emitter.writer.write(" { ");
        emit_peel_edge_body(
            emitter,
            context,
            binder,
            &name,
            "",
            carrier,
            binder_edge,
            peel,
        )?;
        emitter.writer.write(" } for ");
        emitter.writer.write(&name);
        emitter.writer.write(" in 1");
        emitter.writer.write(carrier);
        emitter.writer.write("..(");
        write_access_extent_as(emitter, access, 0, None, carrier);
        emitter.writer.write(").saturating_sub(1");
        emitter.writer.write(carrier);
        emitter.writer.write(") { ");
        if binder_interior && let FastBinder::SourceRead(binding) = binder {
            let index = coordinate_as_i64(&name, carrier);
            write_source_binder_read(emitter, binding, access, &index);
        }
        emit_peel_interior_statements(emitter, context, peel)?;
        emitter.writer.write(" }");
    }
    Ok(())
}

/// One edge iteration: `{ let i = <value>; <binder?> <then-statements>
/// <rest-statements> }`. An empty `value` writes the runtime extent minus
/// one inline (the guarded symbolic case).
fn coordinate_as_i64(name: &str, carrier: &str) -> String {
    if carrier == "i64" {
        name.to_owned()
    } else {
        format!("({name} as i64)")
    }
}

fn emit_peel_edge_copy(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    binder: FastBinder,
    name: &str,
    value: &str,
    carrier: &str,
    read_binder: bool,
    peel: &BoundaryPeel<'_>,
) -> Result<(), CodegenError> {
    emitter.writer.write("{ ");
    emit_peel_edge_body(
        emitter,
        context,
        binder,
        name,
        value,
        carrier,
        read_binder,
        peel,
    )?;
    emitter.writer.write(" }");
    Ok(())
}

fn emit_peel_edge_body(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    binder: FastBinder,
    name: &str,
    value: &str,
    carrier: &str,
    read_binder: bool,
    peel: &BoundaryPeel<'_>,
) -> Result<(), CodegenError> {
    emitter.writer.write("let ");
    emitter.writer.write(name);
    emitter.writer.write(" = ");
    if value.is_empty() {
        write_access_extent_as(emitter, context.access, 0, None, carrier);
        emitter.writer.write(" - 1");
        emitter.writer.write(carrier);
    } else {
        emitter.writer.write(value);
    }
    emitter.writer.write("; ");
    if read_binder && let FastBinder::SourceRead(binding) = binder {
        let index = coordinate_as_i64(name, carrier);
        write_source_binder_read(emitter, binding, context.access, &index);
    }
    emit_lane_statements(emitter, &peel.then_block.statements, context)?;
    emit_lane_statements(emitter, peel.rest, context)?;
    Ok(())
}

fn emit_peel_interior_statements(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    peel: &BoundaryPeel<'_>,
) -> Result<(), CodegenError> {
    // PERF (p2-e): only the interior carries the relational offset fact, so
    // only it gets the interior context — the edge copies above still run at
    // `i = 0` and `i = E − 1`, where `i − 1` and `i + 1` leave the shape.
    let interior = FastLaneContext {
        interior_axis: Some(0),
        ..*context
    };
    if let Some(else_block) = peel.else_block {
        emit_lane_statements(emitter, &else_block.statements, &interior)?;
    }
    emit_lane_statements(emitter, peel.rest, &interior)?;
    Ok(())
}

/// Emit the admitted fast body with lane accessors for the structurally
/// coordinate-shaped tensor accesses.
///
/// WHY a walker: the checked `.source_get`/`.destination_get`/
/// `.destination_set` spellings are written by the shared expression emitters
/// (access.rs and ops.rs), which cannot see the loop's coordinates, and the
/// lane decision is per access expression. This walk re-owns statement layout
/// for exactly the grammar admission allows and delegates every scalar
/// subtree, every condition, and every non-lane access to those shared
/// emitters unchanged — so a user-computed index keeps today's checked
/// accessor and fault mapping inside the same body.
fn emit_lane_statements(
    emitter: &mut ExprEmitter<'_, '_>,
    statements: &[HirStatement],
    context: &FastLaneContext<'_>,
) -> Result<(), CodegenError> {
    let hygiene = crate::stmt::LocalUseFacts::collect(statements, None, emitter.types);
    for statement in statements {
        if context.interior_axis.is_some() {
            emit_interior_statement_with_lane_offsets(emitter, statement, context, &hygiene)?;
        } else {
            emit_lane_statement(emitter, statement, context, &hygiene)?;
        }
    }
    Ok(())
}

/// PERF (p2-e): the peeled interior's neighbor reads (`source[[i−1]]`,
/// `source[[i+1]]`) must not pay the checked accessor's per-element length
/// reloads — the n2 readout counted them among the eight in-loop early
/// exits. The interior bound `1 .. E−1` this same file emits makes both
/// shifted indices in-range by the local relational fact (see
/// [`lane_offset_read_index`]), so each offset read hoists once as
/// `let t = access.source_get_lane_offset(&[i], ±1i64)` and the statement's
/// checked read is replaced by that binding.
///
/// WHY text-splice: the reads sit inside value expressions (e.g.
/// `(source[[i-1]] + 2*center + source[[i+1]]) / 4`) whose operators,
/// carriers and store conversions must keep flowing through the shared
/// expression emitters — the numeric law's ether arithmetic lives there, and
/// this file must not fork it. The shared emitters resolve names from HIR
/// `DefId`s, so a synthetic local cannot be referenced from a rewritten tree;
/// instead the statement is emitted exactly as today, the checked read's
/// call text is re-derived with the same emission helper on the same HIR
/// node (deterministic, so the texts are identical), and that exact text is
/// spliced to the hoisted binding. WHY re-deriving the text beats a second
/// emission path: threading an offset-read rewrite mode through the shared
/// emitters would split their one spelling of every expression into a
/// fast-path and a fallback variant that can drift apart, while re-deriving
/// the needle from the same helper leaves exactly one emission of the
/// statement — the splice either matches it byte-for-byte or declines. The
/// splice is confined to reads of the source root at `i±1`, which the peel
/// admission already proved pure and loop-invariant (the destination is the
/// only written root, storage is guarded, and destination reads exclude the
/// peel), so hoisting them ahead of the statement is unobservable. A matched
/// read the shared emitters did not emit textually is simply not spliced —
/// the statement keeps today's emission byte-for-byte.
fn emit_interior_statement_with_lane_offsets(
    emitter: &mut ExprEmitter<'_, '_>,
    statement: &HirStatement,
    context: &FastLaneContext<'_>,
    hygiene: &crate::stmt::LocalUseFacts,
) -> Result<(), CodegenError> {
    let mut reads = Vec::new();
    collect_statement_offset_reads(emitter, statement, context, &mut reads);
    if reads.is_empty() {
        return emit_lane_statement(emitter, statement, context, hygiene);
    }

    let mark = emitter.writer.mark();
    // `WriterMark` is opaque, so the span start is taken from the buffer
    // length instead (O(1); `mark` still owns the rewind state).
    let start = emitter.writer.as_str().len();
    emit_lane_statement(emitter, statement, context, hygiene)?;
    let rendered_text = emitter.writer.as_str()[start..].to_owned();

    let hoists = hoistable_offset_reads(emitter, context, &reads, &rendered_text)?;
    if hoists.is_empty() {
        return Ok(());
    }
    emitter.writer.rewind(mark);
    write_hoisted_lane_reads(emitter, context, &hoists);
    let mut spliced = rendered_text;
    for LaneReadHoist { needle, temp, .. } in &hoists {
        spliced = spliced.replace(needle.as_str(), temp.as_str());
    }
    emitter.writer.write_raw(&spliced);
    Ok(())
}

/// binding that replaces it, and the axis/offset it reads at.
struct LaneReadHoist {
    /// The re-derived `<access>.source_get(&[<index>])` call text.
    needle: String,
    /// The `let`-bound lane-offset read that takes its place.
    temp: String,
    /// The coordinate axis and literal lane offset (`±1`).
    axis: usize,
    offset: i64,
}

/// Which of the statement's offset reads hoist: a read makes the cut only
/// when its re-derived checked call text actually appears in the emitted
/// statement text, and no equal read hoisted before it. Every other read is
/// left alone — the statement keeps today's emission for it.
fn hoistable_offset_reads(
    emitter: &ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    reads: &[(&HirExpression, (usize, i64))],
    statement_text: &str,
) -> Result<Vec<LaneReadHoist>, CodegenError> {
    let mut hoists: Vec<LaneReadHoist> = Vec::new();
    for (index, (axis, offset)) in reads {
        let needle = render_checked_lane_read(emitter, context, index)?;
        if !statement_text.contains(&needle)
            || hoists.iter().any(|existing| existing.needle == needle)
        {
            continue;
        }
        hoists.push(LaneReadHoist {
            needle,
            temp: emitter.codegen.temp_name('g', index.id.0),
            axis: *axis,
            offset: *offset,
        });
    }
    Ok(hoists)
}

/// Write the hoisted bindings ahead of the spliced statement.
fn write_hoisted_lane_reads(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    hoists: &[LaneReadHoist],
) {
    for LaneReadHoist {
        temp, axis, offset, ..
    } in hoists
    {
        if context.coordinates.len() == 1 {
            let coordinate =
                iteration::coordinate_i64_expression(emitter, context.coordinates[0].0);
            emitter.writer.write(&format!(
                "let {temp} = {}.source_get_lane_offset(&[{coordinate}], {offset}i64); ",
                context.access,
            ));
        } else {
            emitter.writer.write(&format!(
                "let {temp} = {}.source_get_lane_axis_offset(&[",
                context.access
            ));
            for (position, (coordinate, _)) in context.coordinates.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                let coordinate = iteration::coordinate_i64_expression(emitter, *coordinate);
                emitter.writer.write(&coordinate);
            }
            emitter
                .writer
                .write(&format!("], {axis}usize, {offset}i64); "));
        }
    }
}

/// Collect every offset-lane read at the source root in the statement's value
/// positions, as `(index node, (axis, offset))` pairs.
fn collect_statement_offset_reads<'e>(
    emitter: &ExprEmitter<'_, '_>,
    statement: &'e HirStatement,
    context: &FastLaneContext<'_>,
    found: &mut Vec<(&'e HirExpression, (usize, i64))>,
) {
    match &statement.kind {
        HirStatementKind::Local(local) => {
            if let Some(init) = &local.init {
                collect_value_offset_reads(emitter, init, context, found);
            }
        }
        HirStatementKind::Expr(expression) => match &expression.kind {
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                collect_value_offset_reads(emitter, cond, context, found);
                collect_block_offset_reads(emitter, &then_block.statements, context, found);
                if let Some(block) = else_block {
                    collect_block_offset_reads(emitter, &block.statements, context, found);
                }
            }
            _ => collect_value_offset_reads(emitter, expression, context, found),
        },
        // IncDec targets local scalars and Tacet reads nothing.
        _ => {}
    }
}

fn collect_block_offset_reads<'e>(
    emitter: &ExprEmitter<'_, '_>,
    statements: &'e [HirStatement],
    context: &FastLaneContext<'_>,
    found: &mut Vec<(&'e HirExpression, (usize, i64))>,
) {
    for statement in statements {
        collect_statement_offset_reads(emitter, statement, context, found);
    }
}

fn collect_value_offset_reads<'e>(
    emitter: &ExprEmitter<'_, '_>,
    expression: &'e HirExpression,
    context: &FastLaneContext<'_>,
    found: &mut Vec<(&'e HirExpression, (usize, i64))>,
) {
    match &expression.kind {
        HirExpressionKind::Index(object, index) => {
            if context.bindings.role_for(emitter.codegen, object)
                == Some(TensorLoopAccessRole::Source)
                && let Some(offset) = lane_offset_read_index(emitter, index, context)
            {
                found.push((index, offset));
            }
            // An offset-lane index is `coordinate ± 1`, but a foreign index
            // expression may itself read a tensor; keep walking values.
            collect_value_offset_reads(emitter, index, context, found);
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            collect_value_offset_reads(emitter, lhs, context, found);
            collect_value_offset_reads(emitter, rhs, context, found);
        }
        HirExpressionKind::Unary(_, operand) => {
            collect_value_offset_reads(emitter, operand, context, found);
        }
        HirExpressionKind::Assign(target, value) => {
            // A store target is a write; its index arguments are values.
            collect_value_offset_reads(emitter, target, context, found);
            collect_value_offset_reads(emitter, value, context, found);
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        } => {
            collect_value_offset_reads(emitter, source, context, found);
            if let Some(recovery) = recovery {
                collect_value_offset_reads(emitter, recovery, context, found);
            }
        }
        _ => {}
    }
}

/// Re-derive the exact call text the shared emitters produce for one checked
/// lane read (`<access>.source_get(&[<index>])`), through the same emission
/// helper on the same HIR node — deterministic, so the text equals what the
/// statement emission wrote. Rendered into a scratch writer (the
/// `write_tensor_range_scalar` pattern) so the real writer is untouched.
fn render_checked_lane_read(
    emitter: &ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    index: &HirExpression,
) -> Result<String, CodegenError> {
    let mut scratch = CodeWriter::new();
    let mut scratch_emitter = ExprEmitter {
        codegen: emitter.codegen,
        types: emitter.types,
        writer: &mut scratch,
        expected_ty: emitter.expected_ty,
        policy: emitter.policy,
        counted_list_reservation: None,
        counted_list_fill: None,
        expr_overrides: Vec::new(),
        peeled_witness_args: Vec::new(),
        in_wrapping_store_value: false,
    };
    scratch_emitter.writer.write_raw(context.access);
    scratch_emitter.writer.write_raw(".source_get(&");
    super::super::access::write_tensor_bracket_index_list(&mut scratch_emitter, index)?;
    scratch_emitter.writer.write_raw(")");
    Ok(scratch.finish())
}

fn emit_lane_statement(
    emitter: &mut ExprEmitter<'_, '_>,
    statement: &HirStatement,
    context: &FastLaneContext<'_>,
    hygiene: &crate::stmt::LocalUseFacts,
) -> Result<(), CodegenError> {
    if let HirStatementKind::Expr(expression) = &statement.kind {
        match &expression.kind {
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch: None,
                else_block,
            } => {
                emitter.writer.write("if ");
                emitter.expr_unwrapped(cond)?;
                emitter.writer.write(" { ");
                emit_lane_statements(emitter, &then_block.statements, context)?;
                emitter.writer.write(" }");
                if let Some(else_block) = else_block {
                    emitter.writer.write(" else { ");
                    emit_lane_statements(emitter, &else_block.statements, context)?;
                    emitter.writer.write(" }");
                }
                return Ok(());
            }
            HirExpressionKind::Assign(target, value)
                if let HirExpressionKind::Index(object, index) = &target.kind
                    && context
                        .bindings
                        .role_for(emitter.codegen, object)
                        .is_some_and(|role| role == TensorLoopAccessRole::Destination)
                    && lane_coordinate_index(emitter, index, context) =>
            {
                return write_lane_store(emitter, context, object, index, value);
            }
            _ => {}
        }
    }
    delegate_lane_statement(emitter, statement, hygiene)
}

fn delegate_lane_statement(
    emitter: &mut ExprEmitter<'_, '_>,
    statement: &HirStatement,
    hygiene: &crate::stmt::LocalUseFacts,
) -> Result<(), CodegenError> {
    crate::stmt::generate_stmt_with_policy_and_hygiene(
        emitter.codegen,
        statement,
        emitter.types,
        emitter.writer,
        emitter.policy,
        hygiene,
    )
}

/// The fast path's coordinate store: `access.destination_set_lane(&idx, v)`,
/// with the value lowered exactly as the shared assignment emitter lowers a
/// tensor element store. The plain-slice body (§5.1) stores a proven
/// own-coordinate element through the per-iteration linear binding instead
/// (`access.set_lane_at(lin, v)`).
fn write_lane_store(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    object: &HirExpression,
    index: &HirExpression,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    let (element, _) = tensor_parts(object.ty, emitter.types).ok_or_else(|| CodegenError {
        message: "lane store target has no resolved tensor element".to_owned(),
        args: Vec::new(),
    })?;
    let access = context.bindings.access_for(emitter.codegen, object);
    if let Some(linear) = context
        .bindings
        .plain_linear()
        .filter(|_| emitter.codegen.tensor_loop_index_proof(index).is_some())
    {
        emitter.writer.write(&access);
        emitter.writer.write(".set_lane_at(");
        emitter.writer.write(linear);
        emitter.writer.write(", ");
        if write_lane_read(emitter, context, value)? {
            emitter.writer.write(");");
            return Ok(());
        }
        if !matches!(
            value.kind,
            HirExpressionKind::Conversion {
                implicit: Some(_),
                ..
            }
        ) && super::super::exact_int::store_applies(emitter, value, element)
        {
            let site = HirStoreSite {
                kind: HirStoreKind::Element,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            };
            super::super::exact_int::generate_implicit_store(emitter, value, element, &site)?;
        } else {
            emitter.expr_as_type(value, element)?;
        }
        emitter.writer.write(");");
        return Ok(());
    }
    emitter.writer.write(&access);
    emitter.writer.write(".destination_set_lane(&");
    super::super::access::write_tensor_bracket_index_list(emitter, index)?;
    emitter.writer.write(", ");
    if write_lane_read(emitter, context, value)? {
        emitter.writer.write(");");
        return Ok(());
    }
    if !matches!(
        value.kind,
        HirExpressionKind::Conversion {
            implicit: Some(_),
            ..
        }
    ) && super::super::exact_int::store_applies(emitter, value, element)
    {
        let site = HirStoreSite {
            kind: HirStoreKind::Element,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        super::super::exact_int::generate_implicit_store(emitter, value, element, &site)?;
    } else {
        emitter.expr_as_type(value, element)?;
    }
    emitter.writer.write(");");
    Ok(())
}

/// If `expression` is one coordinate-shaped tensor read, emit its lane
/// accessor (`source_get_lane`/`destination_get_lane`), or — inside an admitted
/// coordinate interior — its axis-offset lane accessor for a literal `±1`, and
/// return `true`; otherwise emit nothing and return `false` so the caller delegates.
fn write_lane_read(
    emitter: &mut ExprEmitter<'_, '_>,
    context: &FastLaneContext<'_>,
    expression: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Index(object, index) = &expression.kind else {
        return Ok(false);
    };
    let Some(role) = context.bindings.role_for(emitter.codegen, object) else {
        return Ok(false);
    };
    if lane_coordinate_index(emitter, index, context) {
        let access = context.bindings.access_for(emitter.codegen, object);
        emitter.writer.write(&access);
        match role {
            TensorLoopAccessRole::Source => emitter.writer.write(".source_get_lane(&"),
            TensorLoopAccessRole::Destination => emitter.writer.write(".destination_get_lane(&"),
        }
        super::super::access::write_tensor_bracket_index_list(emitter, index)?;
        emitter.writer.write(")");
        return Ok(true);
    }
    let offset = match role {
        // WHY source-only: destination reads stay on the checked path unless
        // a separate proof explicitly allows them.
        TensorLoopAccessRole::Source => lane_offset_read_index(emitter, index, context),
        TensorLoopAccessRole::Destination => None,
    };
    if let Some((axis, offset)) = offset {
        emitter.writer.write(context.access);
        if context.coordinates.len() == 1 {
            let coordinate =
                iteration::coordinate_i64_expression(emitter, context.coordinates[0].0);
            emitter.writer.write(".source_get_lane_offset(&[");
            emitter.writer.write(&coordinate);
            emitter.writer.write("], ");
            emitter.writer.write(&format!("{offset}i64"));
            emitter.writer.write(")");
        } else {
            emitter.writer.write(".source_get_lane_axis_offset(&[");
            for (position, (coordinate, _)) in context.coordinates.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                let coordinate = iteration::coordinate_i64_expression(emitter, *coordinate);
                emitter.writer.write(&coordinate);
            }
            emitter
                .writer
                .write(&format!("], {axis}usize, {offset}i64)"));
        }
    }
    Ok(offset.is_some())
}

/// Recognize a coordinate-shaped index with one coordinate shifted by exactly
/// one lane. This is only a syntactic affine match; the caller must separately
/// establish that the shifted coordinate remains in bounds.
fn lane_offset_read_index(
    emitter: &ExprEmitter<'_, '_>,
    index: &HirExpression,
    context: &FastLaneContext<'_>,
) -> Option<(usize, i64)> {
    let proven_axis = context.interior_axis?;
    affine_neighbor_axis(emitter.codegen, index, context.coordinates)
        .filter(|(axis, _)| *axis == proven_axis)
}

/// Identify a single literal `±1` coordinate offset in an otherwise exact
/// coordinate index, returning its axis and signed displacement. Rank-one
/// scalar and one-element array indices are both accepted. This helper does
/// not establish bounds; only a scoped interior-loop proof may use its result.
pub(super) fn affine_neighbor_axis(
    codegen: &super::super::RustCodegen<'_>,
    index: &HirExpression,
    coordinates: &[(DefId, radix_lexer::Symbol)],
) -> Option<(usize, i64)> {
    if coordinates.is_empty() {
        return None;
    }
    let expressions: Vec<&HirExpression> = match &index.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .map(|element| match element {
                HirArrayElement::Expr(expression) => Some(expression),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        _ if coordinates.len() == 1 => vec![index],
        _ => return None,
    };
    if expressions.len() != coordinates.len() {
        return None;
    }
    let mut shifted = None;
    for (axis, (expression, (coordinate, _))) in expressions.iter().zip(coordinates).enumerate() {
        if is_coordinate_path(expression, codegen, *coordinate) {
            continue;
        }
        let HirExpressionKind::Binary(operator, lhs, rhs) = &expression.kind else {
            return None;
        };
        let offset = match operator {
            HirBinOp::Sub => -1_i64,
            HirBinOp::Add => 1_i64,
            _ => return None,
        };
        if !is_coordinate_path(lhs, codegen, *coordinate) || int_literal_value(rhs) != Some(1) {
            return None;
        }
        if shifted.replace((axis, offset)).is_some() {
            return None;
        }
    }
    shifted
}

/// The conservative structural lane match: the index expression is exactly
/// the loop's coordinates in rank order — a bare coordinate path (the rank-1
/// scalar index form) or an all-expression array of coordinate paths. Any
/// other shape (computed offsets, literals, non-coordinate names) is not a
/// lane index and keeps the checked accessor; no arithmetic is interpreted.
fn lane_coordinate_index(
    emitter: &ExprEmitter<'_, '_>,
    index: &HirExpression,
    context: &FastLaneContext<'_>,
) -> bool {
    exact_coordinate_index(emitter, index, context.coordinates)
}

/// Whether `index` is exactly the loop's coordinates in rank order (see
/// [`lane_coordinate_index`]).
fn exact_coordinate_index(
    emitter: &ExprEmitter<'_, '_>,
    index: &HirExpression,
    coordinates: &[(DefId, radix_lexer::Symbol)],
) -> bool {
    let coordinate_roots = |expression: &HirExpression| -> Option<DefId> {
        let HirExpressionKind::Path(def_id) = &expression.kind else {
            return None;
        };
        Some(emitter.codegen.alias_bind_root(*def_id))
    };
    match &index.kind {
        HirExpressionKind::Path(_) => {
            coordinates.len() == 1 && coordinate_roots(index) == Some(coordinates[0].0)
        }
        HirExpressionKind::Array(elements) => {
            elements.len() == coordinates.len()
                && elements.iter().zip(coordinates).all(|(element, (root, _))| {
                    matches!(element, HirArrayElement::Expr(expression) if coordinate_roots(expression) == Some(*root))
                })
        }
        _ => false,
    }
}

/// Write the guard head of the fast path: the pair call
/// `if !TensorLoopAccess::try_with(source, destination, |access| {`, or the
/// destination-only `try_with_destination(destination, |access| {` (n2-5)
/// when the plan has no source half.
fn write_fast_entry(
    emitter: &mut ExprEmitter<'_, '_>,
    source: Option<&HirExpression>,
    destination: &HirExpression,
    access: &str,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write("{ if !faber::tensor::TensorLoopAccess::");
    match source {
        Some(source) => {
            emitter.writer.write("try_with(");
            write_source_borrow(emitter, source)?;
            emitter.writer.write(", ");
        }
        None => emitter.writer.write("try_with_destination("),
    }
    write_destination_borrow(emitter, destination)?;
    emitter.writer.write(", |");
    emitter.writer.write(access);
    emitter.writer.write("| { ");
    Ok(())
}

/// Write the guard head of the many-tensor path:
/// `if !TensorLaneSet::try_with([&reads…], [&mut writes…], |[r0, …], [mut w0, …]| {`.
fn write_lane_set_entry(
    emitter: &mut ExprEmitter<'_, '_>,
    places: &LaneSetPlaces,
    bindings: &TensorLoopAccessBindings,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write("{ if !faber::tensor::TensorLaneSet::try_with([");
    for (position, read) in places.reads.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        write_source_borrow(emitter, read)?;
    }
    emitter.writer.write("], [");
    for (position, write) in places.writes.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        write_destination_borrow(emitter, write)?;
    }
    emitter.writer.write("], |[");
    let names = bindings.lane_slot_names();
    let read_count = places.reads.len();
    emitter.writer.write(&names[..read_count].join(", "));
    emitter.writer.write("], [");
    let writes = names[read_count..]
        .iter()
        .map(|name| format!("mut {name}"))
        .collect::<Vec<_>>();
    emitter.writer.write(&writes.join(", "));
    emitter.writer.write("]| { ");
    Ok(())
}

/// Write the pair path's binder read: the element at the loop's current
/// position (`index`, the flat lane or the joined coordinates) becomes the
/// lane binder's value for this iteration.
///
/// PERF (n2): the position is this loop's own coordinate (or flat lane
/// variable) by construction, so the read uses the admission-only lane
/// accessor — no per-element coordinate validation inside the loop.
fn write_source_binder_read(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    access: &str,
    index: &str,
) {
    emitter
        .writer
        .write(iteration::binder_let_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(access);
    emitter.writer.write(".source_get_lane(&[");
    emitter.writer.write(index);
    emitter.writer.write("]); ");
}

fn write_access_extent(
    emitter: &mut ExprEmitter<'_, '_>,
    access: &str,
    axis: usize,
    literal: Option<i64>,
) {
    match literal {
        Some(extent) => emitter.writer.write(&extent.to_string()),
        None => emitter
            .writer
            .write(&format!("({access}.shape()[{axis}] as i64)")),
    }
}

fn emit_fast_block(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    super::super::generate_block_with_emitter(emitter, block)
}

fn write_source_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    super::super::ops::write_alias_place_borrow(emitter, source, false)
}

fn write_destination_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    destination: &HirExpression,
) -> Result<(), CodegenError> {
    super::super::ops::write_alias_place_borrow(emitter, destination, true)
}
