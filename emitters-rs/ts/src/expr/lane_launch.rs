// Kernel lane-loop emission through the TypeScript `lane_launch` runtime.
//
// A `thread lane` loop inside a kernel executes every lane against the
// launch-start snapshot of its tensor roots, then publishes the collected
// writes in chunk order. The facade keeps a lane from observing another
// lane's writes (including its own chunk's), which is the behaviour the Rust
// and C lane launches establish. Loops outside this narrow admission keep
// their existing sequential emission.

use radix_codegen_shared::runtime_api::{
    LANE_LAUNCH_MODULE_SPEC, LANE_LAUNCH_PUBLISH, LANE_LAUNCH_REGISTER, LANE_LAUNCH_RUN,
    LANE_LAUNCH_RUN_NODE,
};

/// One tensor root of an active lane launch and the facade key that names it.
#[derive(Clone, Debug)]
pub(crate) struct LaneLaunchRoot {
    def: DefId,
    key: String,
}

/// The lane launch active while its closure body is emitted.
#[derive(Clone, Debug)]
pub(crate) struct LaneLaunchState {
    roots: Vec<LaneLaunchRoot>,
    launch: String,
}

impl LaneLaunchState {
    fn key_for(&self, def: DefId) -> Option<&str> {
        self.roots
            .iter()
            .find(|root| root.def == def)
            .map(|root| root.key.as_str())
    }
}

/// Whether `hir` contains a kernel loop that the lane-launch route admits.
///
/// Package and project emission use this before installing a worker budget, so
/// a module that never names `faberGeneratedWorkerCount` carries no declaration
/// and merged package modules cannot redeclare it.
#[must_use]
pub fn module_has_lane_launch(hir: &HirModule) -> bool {
    struct Finder {
        in_kernel: bool,
        found: bool,
    }

    impl HirVisitor for Finder {
        fn visit_function(&mut self, function: &HirFunction) {
            let previous = self.in_kernel;
            self.in_kernel = function.is_kernel;
            radix_hir::visit::walk_function(self, function);
            self.in_kernel = previous;
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if self.in_kernel && matches!(&expr.kind, HirExpressionKind::For { filum: Some(_), .. })
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut finder = Finder {
        in_kernel: false,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// A tensor element read through the active lane facade, if the receiver is
/// one of the launch roots.
///
/// A bracket read with slot ranges (`src[[i, 0 ‥ 8]]`) lowers to the facade's
/// `slice`, which builds the window from the launch-start snapshot exactly as
/// the plain carrier's `slice` does; the returned view is per-lane private
/// state, so it needs no root of its own.
pub(crate) fn write_lane_launch_read(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(state) = codegen.lane_launch() else {
        return Ok(false);
    };
    let HirExpressionKind::Path(def) = &object.kind else {
        return Ok(false);
    };
    let Some(key) = state.key_for(*def) else {
        return Ok(false);
    };
    if index_has_slot_range(index) {
        writer.write("((");
        writer.write(&state.launch);
        writer.write("[");
        writer.write(&format!("{key:?}"));
        writer.write("].slice(");
        write_slot_range_index(codegen, index, writer)?;
        writer.write(")) as unknown as ");
        if matches!(index.kind, HirExpressionKind::Range { .. }) {
            writer.write(&tensor_range_result_type(codegen, object)?);
        } else {
            writer.write(&bracket_result_type(codegen, expr)?);
        }
        writer.write(")");
        return Ok(true);
    }
    writer.write(&state.launch);
    writer.write("[");
    writer.write(&format!("{key:?}"));
    writer.write("].get(");
    write_tensor_index_arg(codegen, index, writer)?;
    writer.write(")");
    Ok(true)
}

/// A tensor element store through the active lane facade, if the receiver is
/// one of the launch roots.
pub(crate) fn write_lane_launch_store(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(state) = codegen.lane_launch() else {
        return Ok(false);
    };
    let HirExpressionKind::Path(def) = &object.kind else {
        return Ok(false);
    };
    let Some(key) = state.key_for(*def) else {
        return Ok(false);
    };
    writer.write(&state.launch);
    writer.write("[");
    writer.write(&format!("{key:?}"));
    writer.write("].set(");
    write_tensor_index_arg(codegen, index, writer)?;
    writer.write(", ");
    write_stored_value(codegen, value, writer)?;
    writer.write(")");
    Ok(true)
}

fn block_contains_thread_lane_loop(block: &HirBlock) -> bool {
    struct Finder {
        found: bool,
    }

    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(&expr.kind, HirExpressionKind::For { filum: Some(_), .. }) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut finder = Finder { found: false };
    finder.visit_block(block);
    finder.found
}

struct LaneBodyScan<'a> {
    codegen: &'a TsCodegen<'a>,
    roots: Vec<(DefId, Option<usize>, Option<&'static str>)>,
    locals: Vec<DefId>,
    inner_defs: Vec<DefId>,
    captures: Vec<DefId>,
    valid: bool,
}

fn unscheduled_lane_loop() -> CodegenError {
    CodegenError {
        message: "TypeScript cannot schedule this kernel thread lane loop".to_owned(),
        args: vec![DiagnosticArg::new("issue", "ts_kernel_lane_unscheduled")],
    }
}

/// Refuse a caught lane loop before generic `Handled` emission can put one
/// handler around the whole scheduled launch.
pub(crate) fn refuse_caught_kernel_lane_loop(
    codegen: &TsCodegen<'_>,
    body: &HirBlock,
) -> Result<(), CodegenError> {
    if codegen.current_kernel().is_none() {
        return Ok(());
    }
    let body = handled_effective_body(body);
    let loop_expr = match body.statements.as_slice() {
        [] => body.expr.as_deref(),
        [stmt] if body.expr.is_none() => match &stmt.kind {
            radix_hir::HirStatementKind::Expr(expr) => Some(expr),
            _ => None,
        },
        _ => None,
    };
    if loop_expr
        .is_some_and(|expr| matches!(&expr.kind, HirExpressionKind::For { filum: Some(_), .. }))
    {
        return Err(unscheduled_lane_loop());
    }
    Ok(())
}

pub(crate) fn tensor_element_info(
    codegen: &TsCodegen<'_>,
    tensor_ty: Option<TypeId>,
) -> (Option<usize>, Option<&'static str>) {
    let Some(Type::Tensor(element, _)) = tensor_ty.map(|ty| codegen.types.get(ty)) else {
        return (None, None);
    };
    match codegen.types.get(*element) {
        Type::Primitive(Primitive::Bool) => (Some(1), Some("bool")),
        Type::Primitive(Primitive::Bytes) => (Some(1), Some("u8")),
        Type::Primitive(Primitive::Int) => (Some(8), Some("num")),
        Type::Primitive(Primitive::Signed) => (Some(8), Some("i64")),
        Type::Primitive(Primitive::Unsigned) => (Some(8), Some("u64")),
        Type::Primitive(Primitive::Float) => (Some(8), Some("f64")),
        Type::Bits(width) => {
            let bytes = (width.bits() / 8) as usize;
            let kind = match bytes {
                1 => Some("u8"),
                2 => Some("u16"),
                4 => Some("u32"),
                8 => Some("u64"),
                _ => None,
            };
            (Some(bytes), kind)
        }
        Type::SizedNumeric(_, width) | Type::ModularWord(width) | Type::SaturatingWord(width) => {
            match width {
                NumericWidth::I8 => (Some(1), Some("i8")),
                NumericWidth::U8 => (Some(1), Some("u8")),
                NumericWidth::I16 => (Some(2), Some("i16")),
                NumericWidth::U16 => (Some(2), Some("u16")),
                NumericWidth::F16 | NumericWidth::BF16 => (Some(2), None),
                NumericWidth::I32 => (Some(4), Some("i32")),
                NumericWidth::U32 => (Some(4), Some("u32")),
                NumericWidth::F32 => (Some(4), Some("f32")),
                NumericWidth::I64 => (Some(8), Some("i64")),
                NumericWidth::U64 => (Some(8), Some("u64")),
                NumericWidth::F64 | NumericWidth::D64 => (Some(8), Some("f64")),
                NumericWidth::SignedBits(_)
                | NumericWidth::UnsignedBits(_)
                | NumericWidth::FloatBits(_)
                | NumericWidth::DecimalBits(_)
                | NumericWidth::Inf => (None, None),
            }
        }
        _ => (None, None),
    }
}

impl LaneBodyScan<'_> {
    fn add_root(&mut self, def: DefId, tensor_ty: Option<TypeId>) {
        // A tensor declared inside the lane body is per-lane private state:
        // the lane body declares and accesses it by its own local name, so it
        // is neither shared through the launch roots nor published.
        if self.inner_defs.contains(&def) {
            return;
        }
        let (width, kind) = tensor_element_info(self.codegen, tensor_ty);
        if let Some((_, existing_width, existing_kind)) =
            self.roots.iter_mut().find(|(root, _, _)| *root == def)
        {
            if existing_width.is_none() {
                *existing_width = width;
            }
            if existing_kind.is_none() {
                *existing_kind = kind;
            }
        } else {
            self.roots.push((def, width, kind));
            self.captures.retain(|capture| *capture != def);
        }
    }

    fn record_inner(&mut self, def: DefId) {
        if !self.inner_defs.contains(&def) {
            self.inner_defs.push(def);
        }
        self.captures.retain(|capture| *capture != def);
    }

    fn check_store(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Index(object, _) if is_tensor_expr(object, self.codegen) => {
                match &object.kind {
                    HirExpressionKind::Path(def) => self.add_root(*def, object.ty),
                    _ => self.valid = false,
                }
            }
            HirExpressionKind::Path(def) if self.locals.contains(def) => {}
            HirExpressionKind::Index(object, _) if matches!(&object.kind, HirExpressionKind::Path(def) if self.locals.contains(def)) =>
                {}
            // A captured non-tensor `mut` is shared across lanes.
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
            } => self.valid = false,
            HirExpressionKind::Index(object, _) if is_tensor_expr(object, self.codegen) => {
                match &object.kind {
                    HirExpressionKind::Path(def) => self.add_root(*def, object.ty),
                    _ => self.valid = false,
                }
            }
            HirExpressionKind::Assign(target, _) => self.check_store(target),
            HirExpressionKind::ConversionAssign { target, .. } => self.check_store(target),
            HirExpressionKind::For {
                coordinates,
                binding,
                ..
            } => {
                for (coord, _) in coordinates {
                    self.record_inner(*coord);
                }
                self.record_inner(*binding);
            }
            // A reduction declares its own binders (the element `sit k` and its
            // authored and synthetic coordinates), so paths inside its term body
            // are inner names, not launch captures. The `thread lane` directive
            // binds nothing.
            HirExpressionKind::Reduction {
                coordinates,
                walk_coordinates,
                binding,
                ..
            } => {
                for (coord, _) in coordinates.iter().chain(walk_coordinates.iter()) {
                    self.record_inner(*coord);
                }
                if let Some((binding, _)) = binding {
                    self.record_inner(*binding);
                }
            }
            HirExpressionKind::Path(def) => {
                if !self.roots.iter().any(|(root, _, _)| root == def)
                    && !self.inner_defs.contains(def)
                    && !self.codegen.is_module_item_def(*def)
                    && !self.captures.contains(def)
                {
                    self.captures.push(*def);
                }
            }
            _ => {}
        }
        if self.valid {
            walk_expr(self, expr);
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.record_inner(local.def_id);
        if local.mutable && !self.locals.contains(&local.def_id) {
            self.locals.push(local.def_id);
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let radix_hir::HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.check_store(&inc_dec.target);
        }
        if self.valid {
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_lane_body(
    codegen: &TsCodegen<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: DefId,
    first_root_key: &str,
    shape: &str,
    lane: &str,
    launch: &str,
    remainder: &str,
    body_result: Option<&str>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("let ");
    writer.write(remainder);
    writer.write(" = ");
    writer.write(lane);
    writer.writeln(";");
    for (axis, (coordinate, _)) in coordinates.iter().enumerate().rev() {
        let coordinate = codegen.resolve_def(*coordinate);
        writer.write("const ");
        writer.write(coordinate);
        writer.write(" = ");
        writer.write(remainder);
        writer.write(" % ");
        writer.write(shape);
        writer.write(&format!("[{axis}]; "));
        writer.write(remainder);
        writer.write(" = Math.floor(");
        writer.write(remainder);
        writer.write(" / ");
        writer.write(shape);
        writer.write(&format!("[{axis}]);"));
        writer.newline();
    }
    writer.write("const ");
    writer.write(codegen.resolve_def(binding));
    writer.write(" = ");
    writer.write(launch);
    writer.write("[");
    writer.write(&format!("{first_root_key:?}"));
    writer.write("].get([");
    for (axis, (coordinate, _)) in coordinates.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(*coordinate));
    }
    writer.writeln("]);");
    if let Some(body_result) = body_result {
        writer.write("const ");
        writer.write(body_result);
        writer.writeln(" = (() => {");
        let mut emitted = Ok(());
        writer.indented(|writer| {
            emitted = crate::stmt::generate_function_block(codegen, block, writer);
            writer.writeln("return { ok: true as const, value: undefined };");
        });
        emitted?;
        writer.writeln("})();");
        writer.write("if (!");
        writer.write(body_result);
        writer.writeln(".ok) { throw { __faberFail: true, error: ");
        // The body IIFE's success return can poison `body_result` to `ok: true`.
        // Assert the full result union so the helper's parameter still infers `E`.
        crate::failable::write_result_error_of(
            codegen,
            &format!("{body_result} as result.Result<any, any>"),
            writer,
        );
        writer.writeln(" }; }");
    } else {
        crate::stmt::generate_function_block(codegen, block, writer)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_emit_kernel_lane_loop(
    codegen: &TsCodegen<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: DefId,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.current_kernel().is_none()
        || coordinates.is_empty()
        || !is_tensor_expr(iter, codegen)
    {
        return Ok(false);
    }
    // A nested `thread lane` loop is not a second launch inside this one: its
    // registration is module-scoped, so a roots object naming the enclosing
    // kernel parameters would refer to names that are not in scope there. Keep
    // the outer loop on sequential emission; the inner loop then reaches this
    // route at kernel scope, where its own launch can name those parameters.
    if block_contains_thread_lane_loop(block) {
        return Ok(false);
    }
    let HirExpressionKind::Path(iter_root) = &iter.kind else {
        return Ok(false);
    };
    let (iter_width, iter_kind) = tensor_element_info(codegen, iter.ty);
    let mut inner_defs = Vec::with_capacity(coordinates.len() + 1);
    for (coord, _) in coordinates {
        inner_defs.push(*coord);
    }
    inner_defs.push(binding);
    let mut scan = LaneBodyScan {
        codegen,
        roots: vec![(*iter_root, iter_width, iter_kind)],
        locals: Vec::new(),
        inner_defs,
        captures: Vec::new(),
        valid: true,
    };
    scan.visit_block(block);
    if !scan.valid {
        return Err(unscheduled_lane_loop());
    }
    let captures = scan.captures;
    let roots: Vec<(DefId, String, Option<usize>, Option<&'static str>)> = scan
        .roots
        .into_iter()
        .map(|(def, width, kind)| (def, format!("faber_lane_{}", def.0), width, kind))
        .collect();

    let source = codegen.temp_name('s', iter.id.0);
    let shape = codegen.temp_name('h', iter.id.0);
    let roots_name = codegen.temp_name('o', iter.id.0);
    let result = codegen.temp_name('r', iter.id.0);
    let lane = codegen.temp_name('l', iter.id.0);
    let launch = codegen.temp_name('a', iter.id.0);
    // WHY: in a failable kernel, a lane throw is emitted as a Result return;
    // capture it inside the lane callback so the scheduler can publish its prefix.
    let body_result = codegen
        .current_err_ty()
        .map(|_| codegen.temp_name('f', iter.id.0));
    let remainder = codegen.temp_name('q', iter.id.0);
    let publish = codegen.runtime_helper(&LANE_LAUNCH_PUBLISH);

    writer.write("const ");
    writer.write(&source);
    writer.write(" = ");
    generate_expr(codegen, iter, writer)?;
    writer.writeln(";");
    if codegen.host_environment() == radix_codegen_shared::HostEnvironment::Browser {
        writer.write("const ");
        writer.write(&shape);
        writer.write(" = ");
        writer.write(&source);
        writer.writeln(".shape;");
    }
    writer.write("const ");
    writer.write(&roots_name);
    writer.write(" = { ");
    for (position, (def, key, width, kind)) in roots.iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        writer.write(&format!("{key:?}: {{ tensor: "));
        if def == iter_root {
            writer.write(&source);
        } else {
            writer.write(codegen.resolve_def(*def));
        }
        if let Some(width) = width {
            writer.write(&format!(", elementBytes: {width}"));
        }
        if let Some(kind) = kind {
            // `as const` keeps the literal's type: a plain literal widens to
            // `string` once the roots object lands in a `const`, and the
            // runtime's `LaneRoot.elementKind` accepts only `ElementKind`.
            writer.write(&format!(", elementKind: {kind:?} as const"));
        }
        writer.write(" }");
    }
    writer.write(" };");
    writer.newline();

    let previous = codegen.replace_lane_launch(Some(LaneLaunchState {
        roots: roots
            .iter()
            .map(|(def, key, _, _)| LaneLaunchRoot {
                def: *def,
                key: key.clone(),
            })
            .collect(),
        launch: launch.clone(),
    }));

    if codegen.host_environment() == radix_codegen_shared::HostEnvironment::Browser {
        let run = codegen.runtime_helper(&LANE_LAUNCH_RUN);
        writer.write("const ");
        writer.write(&result);
        writer.write(" = ");
        writer.write(&run);
        writer.write("(");
        writer.write(&source);
        writer.write(".data.length, faberGeneratedWorkerCount, ");
        writer.write(&roots_name);
        writer.write(", (");
        writer.write(&lane);
        writer.write(", ");
        writer.write(&launch);
        writer.write(") => {");
        writer.newline();
        let mut emitted = Ok(());
        writer.indented(|writer| {
            emitted = write_lane_body(
                codegen,
                coordinates,
                binding,
                &roots[0].1,
                &shape,
                &lane,
                &launch,
                &remainder,
                body_result.as_deref(),
                block,
                writer,
            );
        });
        codegen.replace_lane_launch(previous);
        emitted?;
        writer.writeln("});");
    } else {
        let register = codegen.runtime_helper(&LANE_LAUNCH_REGISTER);
        let run_node = codegen.runtime_helper(&LANE_LAUNCH_RUN_NODE);
        let module_spec = codegen.runtime_helper(&LANE_LAUNCH_MODULE_SPEC);
        let Some(kernel_def) = codegen.current_kernel() else {
            return Ok(false);
        };
        let kernel_id = format!("{}_{}", codegen.resolve_def(kernel_def), iter.id.0);
        let captures_param = codegen.temp_name('c', iter.id.0);

        let mut reg_writer = CodeWriter::new();
        reg_writer.write(&register);
        reg_writer.write(&format!("({kernel_id:?}, ("));
        reg_writer.write(&lane);
        reg_writer.write(": number, ");
        reg_writer.write(&launch);
        reg_writer.write(": Record<string, any>, ");
        reg_writer.write(&captures_param);
        reg_writer.writeln(": any[]) => {");
        let mut emitted = Ok(());
        reg_writer.indented(|reg_writer| {
            reg_writer.write("const ");
            reg_writer.write(&shape);
            reg_writer.write(" = ");
            reg_writer.write(&launch);
            reg_writer.write("[");
            reg_writer.write(&format!("{:?}", roots[0].1));
            reg_writer.writeln("].shape;");
            if !captures.is_empty() {
                reg_writer.write("const [");
                for (index, cap) in captures.iter().enumerate() {
                    if index > 0 {
                        reg_writer.write(", ");
                    }
                    reg_writer.write(codegen.resolve_def(*cap));
                }
                reg_writer.write("] = ");
                reg_writer.write(&captures_param);
                reg_writer.writeln(";");
            }
            emitted = write_lane_body(
                codegen,
                coordinates,
                binding,
                &roots[0].1,
                &shape,
                &lane,
                &launch,
                &remainder,
                body_result.as_deref(),
                block,
                reg_writer,
            );
        });
        codegen.replace_lane_launch(previous);
        emitted?;
        reg_writer.write("});");
        codegen.push_lane_registration(reg_writer.finish());

        writer.write("const ");
        writer.write(&result);
        writer.write(" = ");
        writer.write(&run_node);
        writer.writeln("(");
        writer.indented(|writer| {
            writer.writeln("// @ts-ignore TS2304: __filename exists in CommonJS output without @types/node.");
            writer.write(&module_spec);
            writer.writeln("(typeof __filename === \"string\" ? __filename : new Error().stack),");
            writer.writeln(&format!("{kernel_id:?},"));
            writer.write("[");
            for (index, cap) in captures.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(*cap));
            }
            writer.writeln("],");
            writer.write(&source);
            writer.writeln(".data.length,");
            writer.writeln("faberGeneratedWorkerCount,");
            writer.write(&roots_name);
            writer.writeln(",");
            writer.writeln("{ Worker: FaberWorker, MessageChannel: FaberMessageChannel, receiveMessageOnPort: faberReceiveMessageOnPort },");
        });
        writer.writeln(");");
    }

    writer.write("if (\"chunks\" in ");
    writer.write(&result);
    writer.write(") { ");
    writer.write(&publish);
    writer.write("(");
    writer.write(&roots_name);
    writer.write(", ");
    writer.write(&result);
    writer.writeln(".chunks); }");
    writer.write("else if (\"fault\" in ");
    writer.write(&result);
    writer.write(") { ");
    writer.write(&publish);
    writer.write("(");
    writer.write(&roots_name);
    writer.write(", ");
    writer.write(&result);
    writer.write(".fault.writes); throw ");
    writer.write(&result);
    writer.writeln(".fault.error; }");
    writer.write("else { throw __faberRaise(");
    writer.write(&result);
    writer.writeln(".overlap,70,false); }");
    Ok(true)
}
