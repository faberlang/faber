// Kernel lane-loop emission onto the `FaberLaneLaunch` chunk executor.
//
// A `thread lane` tensor loop inside a kernel body executes every lane
// against the launch-start snapshot of its tensor roots, logs the writes per
// output buffer, and publishes them in chunk order after the launch returns.
// On a fault the kernel's `⇥` error is rethrown once the prefix is published,
// so the fault is delivered at the next host read exactly as on the runner.
// A lane body this lowering does not cover refuses with the kernel admission
// issue; a kernel lane loop never falls back to sequential emission.

use crate::SwiftCodegen;
use crate::types::type_to_swift;
use handroll::FxHashSet;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirLocal,
    HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Type, TypeId};

/// One tensor root of an active lane launch.
#[derive(Clone, Debug)]
pub(crate) struct LaneLaunchRoot {
    /// The directly named tensor handle the root reads and writes through.
    def: DefId,
    /// Position in the launch's root list; the per-chunk log's buffer id.
    buffer: u64,
    /// Resolved tensor element type.
    element: TypeId,
    /// Number of tensor axes.
    axes: usize,
    /// Whether any lane body statement stores into this root.
    written: bool,
}

/// The lane launch active while its closure body is emitted.
#[derive(Clone, Debug)]
pub(crate) struct LaneLaunchState {
    /// Launch site identity (the iter expression's id); keeps generated
    /// snapshot names distinct for two launches in one kernel.
    site: u32,
    /// Roots in launch order; root 0 is the lanes source.
    roots: Vec<LaneLaunchRoot>,
    /// Locals declared inside the lane body: per-lane values that may be
    /// read, stored, and tensor-indexed sequentially.
    body_locals: FxHashSet<DefId>,
}

impl LaneLaunchState {
    fn root_for(&self, def: DefId) -> Option<&LaneLaunchRoot> {
        self.roots.iter().find(|root| root.def == def)
    }

    fn is_body_local(&self, def: DefId) -> bool {
        self.body_locals.contains(&def)
    }
}

/// The launch-start flat snapshot (`let _fabsnapD_S`) of one root.
fn snapshot_name(def: DefId, site: u32) -> String {
    format!("_fabsnap{}_{}", def.0, site)
}

/// The launch-start extent list (`let _fabshapeD_S`) of one root.
fn shape_name(def: DefId, site: u32) -> String {
    format!("_fabshape{}_{}", def.0, site)
}

fn lane_launch_refusal(codegen: &SwiftCodegen<'_>, detail: &str) -> CodegenError {
    let function = codegen
        .current_kernel()
        .map(|kernel| codegen.resolve_symbol(kernel).to_owned())
        .unwrap_or_default();
    CodegenError::not_yet(
        format!("Swift cannot schedule this kernel thread lane loop: {detail}"),
        vec![
            DiagnosticArg::new("issue", "emitted_kernel_parallel_lowering_unavailable"),
            DiagnosticArg::new("target", "swift"),
            DiagnosticArg::new("function", function),
            DiagnosticArg::new("role", "kernel"),
        ],
    )
}

/// Whether the expression's type is a tensor, through reference wrappers.
fn is_tensor_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty
        .is_some_and(|ty| crate::expr::collection::tensor_type_parts(codegen, ty).is_some())
}

/// A root's tensor element and axis count from the tensor's own type.
fn root_shape(
    codegen: &SwiftCodegen<'_>,
    tensor_ty: Option<TypeId>,
) -> Result<(TypeId, usize), CodegenError> {
    let Some((element, shape)) =
        tensor_ty.and_then(|ty| crate::expr::collection::tensor_type_parts(codegen, ty))
    else {
        return Err(CodegenError {
            message: "lane launch root is not a tensor".to_owned(),
            args: Vec::new(),
        });
    };
    let axes = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes.len(),
        IndexExpr::Literal(_) => 1,
        _ => {
            return Err(lane_launch_refusal(
                codegen,
                "the tensor shape is not a fixed axis list",
            ));
        }
    };
    Ok((element, axes))
}

/// Whether the expression's index carrier is a dynamic coordinate list.
fn is_array_index(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(codegen.types.peel_access_marker(ty).1),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    })
}

/// The coordinate expressions of a tensor index. A bracket list (`[[i, j]]`)
/// unrolls to its authored coordinates; a dynamic coordinate list (an index
/// carried in a variable) is refused, because its coordinates are not
/// unrollable.
fn index_coordinates<'a>(
    codegen: &SwiftCodegen<'_>,
    indices: &'a HirExpression,
) -> Result<Vec<&'a HirExpression>, CodegenError> {
    match &indices.kind {
        HirExpressionKind::Tuple(elements, _) => {
            if let [only] = elements.as_slice()
                && is_array_index(codegen, only)
            {
                // The checker carries a one-coordinate list inside a
                // one-element tuple (the method-call ABI).
                return index_coordinates(codegen, only);
            }
            Ok(elements.iter().collect())
        }
        HirExpressionKind::Array(elements) => {
            let mut coordinates = Vec::new();
            for element in elements {
                match element {
                    HirArrayElement::Expr(expr) | HirArrayElement::Spread(expr) => {
                        coordinates.push(expr)
                    }
                    HirArrayElement::Infer(_) => {
                        return Err(lane_launch_refusal(
                            codegen,
                            "a tensor index carries an inferred coordinate hole",
                        ));
                    }
                }
            }
            Ok(coordinates)
        }
        _ => {
            if is_array_index(codegen, indices) {
                return Err(lane_launch_refusal(
                    codegen,
                    "a tensor index is a dynamic coordinate list",
                ));
            }
            Ok(vec![indices])
        }
    }
}

/// The scan decides which kernel lane bodies the lowering admits.
struct LaneBodyScan<'a> {
    codegen: &'a SwiftCodegen<'a>,
    roots: Vec<LaneLaunchRoot>,
    body_locals: FxHashSet<DefId>,
    valid: bool,
}

impl LaneBodyScan<'_> {
    fn add_root(&mut self, def: DefId, ty: Option<TypeId>, written: bool) {
        if let Some(root) = self.roots.iter_mut().find(|root| root.def == def) {
            root.written |= written;
            return;
        }
        let Ok((element, axes)) = root_shape(self.codegen, ty) else {
            self.valid = false;
            return;
        };
        let buffer = self.roots.len() as u64;
        self.roots.push(LaneLaunchRoot {
            def,
            buffer,
            element,
            axes,
            written,
        });
    }

    fn is_root(&self, def: DefId) -> bool {
        self.roots.iter().any(|root| root.def == def)
    }

    fn check_store(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Index(object, _) if is_tensor_expr(self.codegen, object) => {
                match &object.kind {
                    HirExpressionKind::Path(def) if self.body_locals.contains(def) => {}
                    HirExpressionKind::Path(def) => self.add_root(*def, object.ty, true),
                    _ => self.valid = false,
                }
            }
            // A local declared inside the lane body is per-lane state.
            HirExpressionKind::Path(def) if self.body_locals.contains(def) => {}
            HirExpressionKind::Index(object, _) if matches!(&object.kind, HirExpressionKind::Path(def) if self.body_locals.contains(def)) =>
                {}
            // A store into a captured non-tensor value is shared across lanes.
            _ => self.valid = false,
        }
    }
}

impl HirVisitor for LaneBodyScan<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if !self.valid {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Handled { .. }
            | HirExpressionKind::If {
                then_catch: Some(_),
                ..
            }
            // A nested `thread lane` loop is never scheduled inside a lane.
            | HirExpressionKind::For {
                filum: Some(_),
                ..
            } => self.valid = false,
            HirExpressionKind::Index(object, index) if is_tensor_expr(self.codegen, object) => {
                match &object.kind {
                    // A per-lane local tensor keeps its sequential emission.
                    HirExpressionKind::Path(def) if self.body_locals.contains(def) => {}
                    HirExpressionKind::Path(def) => self.add_root(*def, object.ty, false),
                    _ => self.valid = false,
                }
                if self.valid {
                    walk_expr(self, index);
                }
            }
            // Any non-index use of a launch root would carry the non-Sendable
            // tensor handle into the lane closure.
            HirExpressionKind::Path(def) if self.is_root(*def) => self.valid = false,
            HirExpressionKind::Assign(target, _) => {
                self.check_store(target);
                if self.valid {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::ConversionAssign { target, .. } => {
                self.check_store(target);
                if self.valid {
                    walk_expr(self, expr);
                }
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if local.mutable {
            self.body_locals.insert(local.def_id);
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            // `perge`, `rumpe` and `redde filum` target the lane walk itself,
            // which the chunk executor's per-lane closure does not model.
            HirStatementKind::Continue(_)
            | HirStatementKind::Break(_)
            | HirStatementKind::ReturnThread(_) => self.valid = false,
            HirStatementKind::IncDec(inc_dec) => self.check_store(&inc_dec.target),
            _ => {}
        }
        if self.valid {
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
}

/// Emit a kernel `thread lane` tensor loop onto `FaberLaneLaunch.run`.
///
/// Entered only when the kernel context and `thread lane` are present; every
/// exit is either the launch or a named refusal, never sequential emission.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_kernel_lane_loop(
    codegen: &SwiftCodegen<'_>,
    mode: HirForMode,
    coordinates: &[(DefId, Symbol)],
    binding_name: Symbol,
    mutable: bool,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(iter_root) = &iter.kind else {
        return Err(lane_launch_refusal(
            codegen,
            "the lane source is not a directly named tensor",
        ));
    };
    if mode != HirForMode::From {
        return Err(lane_launch_refusal(
            codegen,
            "the lane source is not walked element-wise",
        ));
    }
    if coordinates.is_empty() {
        return Err(lane_launch_refusal(
            codegen,
            "the loop declares no coordinate",
        ));
    }
    let (iter_element, axes) = root_shape(codegen, iter.ty)?;
    if coordinates.len() != axes {
        return Err(lane_launch_refusal(
            codegen,
            "the coordinate list does not name every tensor axis",
        ));
    }

    let mut scan = LaneBodyScan {
        codegen,
        roots: vec![LaneLaunchRoot {
            def: *iter_root,
            buffer: 0,
            element: iter_element,
            axes,
            written: false,
        }],
        body_locals: FxHashSet::default(),
        valid: true,
    };
    scan.visit_block(block);
    if !scan.valid {
        return Err(lane_launch_refusal(
            codegen,
            "the lane body uses a value the chunk executor cannot carry",
        ));
    }
    // Every written root logs the launch's one value type.
    let written: Vec<LaneLaunchRoot> = scan
        .roots
        .iter()
        .filter(|root| root.written)
        .cloned()
        .collect();
    let value_element = written
        .first()
        .map(|root| root.element)
        .unwrap_or(iter_element);
    let value_ty = type_to_swift(codegen, value_element)?;
    for root in &written {
        if type_to_swift(codegen, root.element)? != value_ty {
            return Err(lane_launch_refusal(
                codegen,
                "the written outputs do not share one element type",
            ));
        }
    }
    let site = iter.id.0;
    let lanes_root = scan.roots[0].clone();
    let lanes_snap = snapshot_name(lanes_root.def, site);
    let lanes_shape = shape_name(lanes_root.def, site);

    codegen.uses_trap_helpers.set(true);
    codegen.uses_runtime_error.set(true);

    // Launch-start snapshots: one handle copy per root, then its flat element
    // copy and extent list. They sit outside the `do` so the fault path can
    // publish from them.
    for (position, root) in scan.roots.iter().enumerate() {
        let handle = format!("_fabroot{position}_{site}");
        let snap = snapshot_name(root.def, site);
        let shape = shape_name(root.def, site);
        writer.write("let ");
        writer.write(&handle);
        writer.write(" = ");
        if root.def == *iter_root {
            super::generate_expr(codegen, iter, writer)?;
        } else {
            writer.write(codegen.resolve_def(root.def).as_ref());
        }
        writer.newline();
        writer.write("let ");
        writer.write(&snap);
        writer.write(" = ");
        writer.write(&handle);
        writer.writeln(".data");
        writer.write("let ");
        writer.write(&shape);
        writer.write(" = ");
        writer.write(&handle);
        writer.writeln(".shape");
    }

    writer.writeln("do {");
    let mut emitted = Ok(());
    writer.indented(|writer| {
        writer.write("let _fabchunks");
        writer.write(&site.to_string());
        writer.write(" = try FaberLaneLaunch.run(lanes: ");
        writer.write(&lanes_snap);
        writer.write(".count, workers: FaberGeneratedWorkerBudget.count) { (_fablane");
        writer.write(&site.to_string());
        writer.write(": Int, _fabwrites");
        writer.write(&site.to_string());
        writer.write(": inout FaberLaneWrites<");
        writer.write(&value_ty);
        if codegen.in_failable_fn.get() {
            writer.write(">) throws -> Void in");
        } else {
            writer.write(">) -> Void in");
        }
        let state = LaneLaunchState {
            site,
            roots: scan.roots.clone(),
            body_locals: scan.body_locals.clone(),
        };
        let previous = codegen.replace_lane_launch(Some(state));
        writer.indented(|writer| {
            // Row-major coordinate decode. Axis 0 takes the remaining
            // quotient, so a lane beyond the tensor can never wrap into a
            // wrong cell.
            writer.newline();
            writer.write("var _fabq");
            writer.write(&site.to_string());
            writer.write(" = _fablane");
            writer.write(&site.to_string());
            writer.newline();
            for axis in (1..axes).rev() {
                let (coordinate, _) = coordinates[axis];
                write_coordinate_decode(codegen, coordinate, axis, &lanes_shape, site, writer);
            }
            let (first_coordinate, _) = coordinates[0];
            writer.write("let ");
            writer.write(codegen.resolve_def(first_coordinate).as_ref());
            writer.write(" = _fabq");
            writer.write(&site.to_string());
            writer.newline();
            // The loop binder reads its source coordinate from the snapshot,
            // with every coordinate checked against its extent before the
            // row-major fold.
            for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
                let name = codegen.resolve_def(*coordinate);
                writer.write("guard ");
                writer.write(name.as_ref());
                writer.write(" >= 0, ");
                writer.write(name.as_ref());
                writer.write(" < ");
                writer.write(&lanes_shape);
                writer.write(&format!("[{axis}]"));
                writer.write(" else { ");
                write_failure(codegen, "FaberTensorErrorText.accipeInvalidIndex", writer);
                writer.writeln(" }");
            }
            let binder =
                prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
            writer.write(if mutable { "var " } else { "let " });
            writer.write(&binder);
            writer.write(" = ");
            writer.write(&lanes_snap);
            writer.write("[");
            for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
                if axis > 0 {
                    writer.write(" + ");
                }
                writer.write(codegen.resolve_def(*coordinate).as_ref());
                for inner in (axis + 1)..axes {
                    writer.write(" * ");
                    writer.write(&lanes_shape);
                    writer.write(&format!("[{inner}]"));
                }
            }
            writer.writeln("]");
            emitted = crate::stmt::generate_block_stmts(codegen, block, writer);
        });
        codegen.replace_lane_launch(previous);
        writer.writeln("}");
        // Successful launches must publish their complete log just as faulted
        // launches publish the completed prefix.
        for root in &written {
            if let Err(error) =
                emit_publication(codegen, root, site, &format!("_fabchunks{site}"), writer)
            {
                emitted = Err(error);
            }
        }
    });
    if let Err(error) = emitted {
        return Err(error);
    }
    writer.write("} catch let _fablaunch");
    writer.write(&site.to_string());
    writer.write(" as FaberLaneLaunchError<");
    writer.write(&value_ty);
    writer.writeln("> {");
    writer.indented(|writer| {
        writer.write("switch _fablaunch");
        writer.write(&site.to_string());
        writer.writeln(" {");
        writer.indented(|writer| {
            writer.write("case .fault(_, let _fabfault");
            writer.write(&site.to_string());
            writer.write(", let _fabprefix");
            writer.write(&site.to_string());
            writer.writeln("):");
            writer.indented(|writer| {
                // Publish the launch-order prefix, then deliver the fault.
                for root in &written {
                    if let Err(error) =
                        emit_publication(codegen, root, site, &format!("_fabprefix{site}"), writer)
                    {
                        emitted = Err(error);
                    }
                }
                if codegen.in_failable_fn.get() {
                    writer.write("throw _fabfault");
                    writer.write(&site.to_string());
                    writer.newline();
                } else {
                    writer.write("faberFail(FaberRuntimeError.message(from: _fabfault");
                    writer.write(&site.to_string());
                    writer.writeln("), 70)");
                }
            });
            writer.write("case .overlap(let _faboverlap");
            writer.write(&site.to_string());
            writer.writeln("):");
            writer.indented(|writer| {
                writer.write("faberFail(_faboverlap");
                writer.write(&site.to_string());
                writer.writeln(", 70)");
            });
        });
        writer.writeln("}");
    });
    writer.writeln("} catch {");
    writer.indented(|writer| {
        if codegen.in_failable_fn.get() {
            writer.writeln("throw error");
        } else {
            writer.writeln("faberFail(FaberRuntimeError.message(from: error), 70)");
        }
    });
    writer.writeln("}");
    Ok(())
}

/// One reverse-axis coordinate decode step (`c = q % extent; q /= extent`).
fn write_coordinate_decode(
    codegen: &SwiftCodegen<'_>,
    coordinate: DefId,
    axis: usize,
    shape: &str,
    site: u32,
    writer: &mut CodeWriter,
) {
    let name = codegen.resolve_def(coordinate);
    writer.write("let ");
    writer.write(name.as_ref());
    writer.write(" = _fabq");
    writer.write(&site.to_string());
    writer.write(" % ");
    writer.write(shape);
    writer.write(&format!("[{axis}]"));
    writer.newline();
    writer.write("_fabq");
    writer.write(&site.to_string());
    writer.write(" /= ");
    writer.write(shape);
    writer.write(&format!("[{axis}]"));
    writer.newline();
}

/// Evaluate one coordinate expression once into a checked `Int` temp.
fn write_checked_coordinate(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    axis: usize,
    shape: &str,
    fail_text: &str,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    // A bracket range (`src[[i, 0 ‥ 8]]`) is a slice read, not a scalar
    // coordinate; the lowering covers element addressing only.
    if matches!(expr.kind, HirExpressionKind::Range { .. }) {
        return Err(lane_launch_refusal(
            codegen,
            "a lane coordinate carries a range slice instead of a scalar",
        ));
    }
    let temp = format!("_fabx{}_{}", expr.id.0, axis);
    writer.write("let ");
    writer.write(&temp);
    writer.write(": Int = Int(");
    super::generate_expr(codegen, expr, writer)?;
    writer.writeln(")");
    writer.write("guard ");
    writer.write(&temp);
    writer.write(" >= 0, ");
    writer.write(&temp);
    writer.write(" < ");
    writer.write(shape);
    writer.write(&format!("[{axis}]"));
    writer.write(" else { ");
    write_failure(codegen, fail_text, writer);
    writer.writeln(" }");
    Ok(temp)
}

/// The trap or throw channel for an out-of-range coordinate or fold.
fn write_failure(codegen: &SwiftCodegen<'_>, text: &str, writer: &mut CodeWriter) {
    if codegen.in_failable_fn.get() {
        writer.write("throw FaberRuntimeError.error(");
        writer.write(text);
        writer.write(")");
    } else {
        writer.write("faberFail(");
        writer.write(text);
        writer.write(", 70)");
    }
}

/// The row-major flat fold of checked coordinate temps: temp[axis] times the
/// product of every inner extent. The coordinates are extent-checked by the
/// caller, so the fold cannot address past the tensor.
fn write_flat_fold(root: &LaneLaunchRoot, site: u32, writer: &mut CodeWriter) {
    let shape = shape_name(root.def, site);
    for axis in 0..root.axes {
        if axis > 0 {
            writer.write(" + ");
        }
        writer.write(&format!("_fabc{axis}_{site}"));
        for inner in (axis + 1)..root.axes {
            writer.write(" * ");
            writer.write(&shape);
            writer.write(&format!("[{inner}]"));
        }
    }
}

/// Publish one written output: apply the logged entries in chunk order
/// against a checked coordinate decode, then copy the buffer into the handle.
fn emit_publication(
    codegen: &SwiftCodegen<'_>,
    root: &LaneLaunchRoot,
    site: u32,
    chunks: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let snap = snapshot_name(root.def, site);
    let shape = shape_name(root.def, site);
    let buffer = format!("_fabbuf{}_{}", root.buffer, site);
    writer.write("var ");
    writer.write(&buffer);
    writer.write(" = ");
    writer.write(&snap);
    writer.newline();
    writer.write("for _fabc");
    writer.write(&site.to_string());
    writer.write(" in ");
    writer.write(chunks);
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.write("for _fabe");
        writer.write(&site.to_string());
        writer.write(" in _fabc");
        writer.write(&site.to_string());
        writer.write(".entries(for: ");
        writer.write(&root.buffer.to_string());
        writer.writeln(") {");
        writer.indented(|writer| {
            // Row-major decode with the remaining quotient on axis 0; every
            // coordinate is checked before the fold, so a logged index past
            // the tensor faults instead of wrapping into a wrong cell.
            writer.write("var _fabq");
            writer.write(&site.to_string());
            writer.write(" = _fabe");
            writer.write(&site.to_string());
            writer.writeln(".index");
            for axis in (1..root.axes).rev() {
                writer.write("let _fabc");
                writer.write(&axis.to_string());
                writer.write("_");
                writer.write(&site.to_string());
                writer.write(" = _fabq");
                writer.write(&site.to_string());
                writer.write(" % ");
                writer.write(&shape);
                writer.write(&format!("[{axis}]"));
                writer.newline();
                writer.write("_fabq");
                writer.write(&site.to_string());
                writer.write(" /= ");
                writer.write(&shape);
                writer.write(&format!("[{axis}]"));
                writer.newline();
            }
            writer.write("let _fabc0_");
            writer.write(&site.to_string());
            writer.write(" = _fabq");
            writer.write(&site.to_string());
            writer.newline();
            writer.write("guard ");
            let mut guards: Vec<String> = Vec::new();
            for axis in 0..root.axes {
                guards.push(format!("_fabc{axis}_{site} >= 0"));
                guards.push(format!("_fabc{axis}_{site} < {shape}[{axis}]"));
            }
            writer.write(&guards.join(", "));
            writer.write(" else { ");
            write_failure(codegen, "FaberTensorErrorText.pondeInvalidIndex", writer);
            writer.writeln(" }");
            writer.write(&buffer);
            writer.write("[");
            write_flat_fold(root, site, writer);
            writer.write("] = _fabe");
            writer.write(&site.to_string());
            writer.writeln(".value");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.write(codegen.resolve_def(root.def).as_ref());
    writer.write(".writeValues(FaberTensor(data: ");
    writer.write(&buffer);
    writer.write(", shape: ");
    writer.write(&shape);
    writer.writeln("))");
    Ok(())
}

/// Emit a checked snapshot read as a value expression. Returns `false` when
/// the read does not target a launch root (per-lane locals emit sequentially).
pub(super) fn write_lane_launch_read(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    indices: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(state) = codegen.lane_launch() else {
        return Ok(false);
    };
    let HirExpressionKind::Path(def) = &object.kind else {
        return Ok(false);
    };
    if state.is_body_local(*def) {
        return Ok(false);
    }
    let Some(root) = state.root_for(*def) else {
        return Err(lane_launch_refusal(
            codegen,
            "a tensor read inside the lane body is not a launch root",
        ));
    };
    let coordinates = index_coordinates(codegen, indices)?;
    if coordinates.len() != root.axes {
        return Err(lane_launch_refusal(
            codegen,
            "a lane read coordinate list does not name every tensor axis",
        ));
    }
    let shape = shape_name(root.def, state.site);
    let element = type_to_swift(codegen, root.element)?;
    let fallible = codegen.in_failable_fn.get();
    if fallible {
        writer.write("try ");
    }
    writer.write("({ ()");
    if fallible {
        writer.write(" throws");
    }
    writer.write(" -> ");
    writer.write(&element);
    writer.writeln(" in");
    let mut emitted = Ok(());
    writer.indented(|writer| {
        let mut temps = Vec::new();
        for (axis, coordinate) in coordinates.iter().enumerate() {
            match write_checked_coordinate(
                codegen,
                coordinate,
                axis,
                &shape,
                "FaberTensorErrorText.accipeInvalidIndex",
                writer,
            ) {
                Ok(temp) => temps.push(temp),
                Err(error) => {
                    emitted = Err(error);
                    return;
                }
            }
        }
        write_checked_fold_and_subscript(root, state.site, indices.id.0, &shape, &temps, writer);
    });
    emitted?;
    writer.write("})()");
    Ok(true)
}

/// Emit a checked lane write log append. Returns `false` when the store does
/// not target a launch root (a per-lane local store emits sequentially).
pub(super) fn write_lane_launch_store(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    indices: &HirExpression,
    element: TypeId,
    write_value: &mut Option<impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(state) = codegen.lane_launch() else {
        return Ok(false);
    };
    let HirExpressionKind::Path(def) = &object.kind else {
        return Ok(false);
    };
    if state.is_body_local(*def) {
        return Ok(false);
    }
    let Some(root) = state.root_for(*def) else {
        return Err(lane_launch_refusal(
            codegen,
            "a tensor store inside the lane body is not a launch root",
        ));
    };
    if type_to_swift(codegen, element)? != type_to_swift(codegen, root.element)? {
        return Err(lane_launch_refusal(
            codegen,
            "a lane store does not match its output element type",
        ));
    }
    let coordinates = index_coordinates(codegen, indices)?;
    if coordinates.len() != root.axes {
        return Err(lane_launch_refusal(
            codegen,
            "a lane store coordinate list does not name every tensor axis",
        ));
    }
    let shape = shape_name(root.def, state.site);
    let mut temps = Vec::new();
    for (axis, coordinate) in coordinates.iter().enumerate() {
        temps.push(write_checked_coordinate(
            codegen,
            coordinate,
            axis,
            &shape,
            "FaberTensorErrorText.pondeInvalidIndex",
            writer,
        )?);
    }
    let offset = format!("_faboff{}", object.id.0);
    writer.write("let ");
    writer.write(&offset);
    writer.write(" = ");
    let fold_shape = shape.clone();
    for (axis, temp) in temps.iter().enumerate().take(root.axes) {
        if axis > 0 {
            writer.write(" + ");
        }
        writer.write(temp);
        for inner in (axis + 1)..root.axes {
            writer.write(" * ");
            writer.write(&fold_shape);
            writer.write(&format!("[{inner}]"));
        }
    }
    writer.newline();
    writer.write("_fabwrites");
    writer.write(&state.site.to_string());
    writer.write(".append(buffer: ");
    writer.write(&root.buffer.to_string());
    writer.write(", index: ");
    writer.write(&offset);
    writer.write(", value: ");
    let Some(write_value) = write_value.take() else {
        return Err(CodegenError {
            message: "lane store value emitter already consumed".to_owned(),
            args: Vec::new(),
        });
    };
    write_value(writer)?;
    writer.writeln(")");
    Ok(true)
}

/// The checked fold and snapshot subscript of guard-checked coordinate temps.
fn write_checked_fold_and_subscript(
    root: &LaneLaunchRoot,
    site: u32,
    key: u32,
    shape: &str,
    temps: &[String],
    writer: &mut CodeWriter,
) {
    let offset = format!("_faboff{key}");
    writer.write("let ");
    writer.write(&offset);
    writer.write(" = ");
    for (axis, temp) in temps.iter().enumerate().take(root.axes) {
        if axis > 0 {
            writer.write(" + ");
        }
        writer.write(temp);
        for inner in (axis + 1)..root.axes {
            writer.write(" * ");
            writer.write(shape);
            writer.write(&format!("[{inner}]"));
        }
    }
    writer.newline();
    writer.write("return ");
    writer.write(&snapshot_name(root.def, site));
    writer.write("[");
    writer.write(&offset);
    writer.writeln("]");
}
