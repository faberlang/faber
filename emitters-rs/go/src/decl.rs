//! Declaration emission for the Go backend.
//!
//! Maps top-level HIR declarations to Go. Backend catalogs live in `lib.rs`;
//! type spelling lives in `types.rs`. Function and method bodies add unused-
//! parameter preludes and tail returns on already-analyzed HIR. Struct and enum
//! fields are exported because generated expressions and pattern bindings may
//! cross declaration boundaries. Methods use pointer receivers so mutating and
//! read-only methods share one Go representation. Compiler-consumed Faber
//! imports (`norma:*`, package-local paths, `§` templates) are not emitted as
//! Go packages.

use crate::GoCodegen;
use crate::expr::{generate_expr, generate_expr_for_go_type};
use crate::go_binding_name;
use crate::stmt::{block_can_fall_through, generate_stmt};
use crate::types::{
    failable_error_type_to_go, type_to_go, unresolved_defid_error, zero_value_to_go,
};
use crate::{ImportedConst, ImportedSelectiveBinding, StdioWriteShim};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::kernel_admission::reject_kernel_role_function;
use radix_codegen_shared::runtime_api::SERMO_CONVERSATION;
use radix_codegen_shared::{CodeWriter, CodegenError, hygiene};
use radix_diagnostics::DiagnosticArg;
#[allow(clippy::wildcard_imports)]
use radix_hir::*;
use radix_lexer::Symbol;
use radix_types::{Primitive, TypeId};
use std::fmt::Write as _;

use crate::expr::literal::{go_float_literal, go_source_text_literal};

/// Emit a Go function declaration for a Faber function.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
pub fn generate_function(
    codegen: &GoCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = go_function_name(codegen.resolve_symbol(func.name));
    generate_function_as(codegen, def_id, func, &name, None, writer)
}

/// Emit the streaming serving twin of an `@ ad` cursor handler (A4/U7).
///
/// WHY: Go generators materialize eagerly into a slice. A served cursor must
/// stream, so its twin takes the conversation first and every `cede` pushes
/// one item frame onto the conversation queue instead of appending. The
/// eager original stays for ordinary callers.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
pub(crate) fn generate_cursor_serve_twin(
    codegen: &GoCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    twin_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let previous = codegen.replace_yield_sink(Some(crate::frame_shim::SERVE_CONV));
    let result = generate_function_as(
        codegen,
        def_id,
        func,
        twin_name,
        Some(crate::frame_shim::SERVE_CONV),
        writer,
    );
    codegen.replace_yield_sink(previous);
    result
}

/// Admit a function by its declared role.
///
/// A kernel goes through the Go launch admission, which names the bodies this
/// target can schedule; every other device or shader role keeps the shared
/// refusal.
fn admit_role(codegen: &GoCodegen<'_>, func: &HirFunction) -> Result<(), CodegenError> {
    let name = codegen.resolve_symbol(func.name);
    if func.is_kernel {
        return crate::kernel::admit_kernel("go", name, func, codegen.types);
    }
    reject_kernel_role_function("go", name, func)
}

fn generate_function_as(
    codegen: &GoCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    name: &str,
    leading_conv_param: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    admit_role(codegen, func)?;
    // Bindings must be available before writing the signature when a size is
    // supplied as a runtime parameter. The cursor serving twin is not called
    // through the ordinary call emitter, so it keeps the fail-closed decline.
    let allow_runtime_params = !func.is_kernel && leading_conv_param.is_none();
    let bindings = if func.body.is_some() {
        Some(crate::size_binding::size_binding_lines(
            codegen,
            func,
            allow_runtime_params,
        )?)
    } else {
        None
    };
    writer.write("func ");
    writer.write(name);
    let comparable_params = comparable_params_for_def(codegen, def_id, &func.type_params);
    write_type_params(codegen, &func.type_params, &comparable_params, writer)?;
    let cli_args = func.cli_args.as_ref().and_then(|param| {
        codegen
            .cli_command_args_type(func.name)
            .map(|go_type| (codegen.resolve_def(param.def_id), go_type))
    });
    write_params_with_leading(
        codegen,
        leading_conv_param,
        bindings.as_ref().map_or(&[], |bindings| &bindings.params),
        &func.params,
        cli_args,
        writer,
    )?;
    let is_failable = codegen.is_failable_def(def_id);
    // Failable generators defer execution into an error-returning callback so
    // yields and consumer work interleave; the serving twin stays eager.
    let failable_lazy = func.is_generator && leading_conv_param.is_none() && is_failable;
    let lazy = func.is_generator
        && leading_conv_param.is_none()
        && (codegen.is_lazy_generator(def_id) || failable_lazy);
    let body_return_ty = if failable_lazy {
        None
    } else {
        generator_body_return_ty(codegen, func, lazy)
    };
    let generator = if failable_lazy {
        GeneratorShape::FailableLazy
    } else {
        GeneratorShape::of(func.is_generator, lazy)
    };
    let shared_list_return =
        leading_conv_param.is_none() && codegen.is_shared_list_return_fn(def_id);
    write_return_signature(
        codegen,
        func.ret_ty,
        codegen.function_err_ty(def_id),
        is_failable,
        generator,
        shared_list_return,
        writer,
    )?;

    if let (Some(body), Some(bindings)) = (&func.body, bindings) {
        let prelude_params: Vec<(Option<DefId>, &str)> = func
            .params
            .iter()
            .map(|param| (Some(param.def_id), codegen.resolve_def(param.def_id)))
            .collect();
        // A kernel body's lane loop must refuse by name if it ever reaches the
        // serial `Itera` emission rather than the launch.
        let previous_kernel_name = if func.is_kernel {
            codegen.replace_kernel_name(Some(codegen.resolve_symbol(func.name).to_owned()))
        } else {
            None
        };
        let previous_bounded_acc = codegen
            .replace_bounded_acc_updates(crate::expr::exact_acc::analyze_block(codegen, body));
        let result = write_function_body_scoped(
            codegen,
            func,
            bindings,
            is_failable,
            codegen.function_err_ty(def_id),
            body_return_ty,
            shared_list_return,
            writer,
            |codegen, size_lines, writer| {
                if func.is_generator {
                    write_generator_block(
                        codegen,
                        body,
                        func.ret_ty,
                        writer,
                        &prelude_params,
                        size_lines,
                        lazy,
                    )
                } else if func.is_kernel && crate::kernel::has_lane_loop(func, codegen.types) {
                    crate::kernel::write_kernel_body(
                        codegen,
                        codegen.resolve_symbol(func.name),
                        crate::kernel::KernelBody {
                            function: func,
                            body,
                            prelude: &prelude_params,
                            size_lines,
                            return_type: func.ret_ty,
                        },
                        writer,
                    )
                } else {
                    write_block_with_prelude(
                        codegen,
                        body,
                        writer,
                        &func.params,
                        size_lines,
                        func.ret_ty,
                    )
                }
            },
        );
        codegen.replace_bounded_acc_updates(previous_bounded_acc);
        if func.is_kernel {
            codegen.replace_kernel_name(previous_kernel_name);
        }
        result?;
    }
    writer.newline();
    Ok(())
}

/// Emit a Faber `genus` as a Go struct plus pointer-receiver methods.
///
/// Fields are capitalized for package-local export. `sponte` fields are written
/// as pointers so nil can represent absence without adding a runtime option
/// wrapper that Go code would not naturally expect.
///
/// # Errors
///
/// Returns `CodegenError` when a field type cannot be represented in Go.
pub fn generate_struct(
    codegen: &GoCodegen<'_>,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_struct_inner(codegen, None, strukt, None, writer)
}

/// Emit a class using its DefId-resolved name, which may be package-qualified.
pub(crate) fn generate_struct_for_def(
    codegen: &GoCodegen<'_>,
    def_id: DefId,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_struct_inner(
        codegen,
        Some(def_id),
        strukt,
        Some(codegen.resolve_def(def_id)),
        writer,
    )
}

#[allow(clippy::too_many_lines)]
fn generate_struct_inner(
    codegen: &GoCodegen<'_>,
    def_id: Option<DefId>,
    strukt: &HirStruct,
    resolved_name: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        codegen.resolve_symbol(strukt.name),
        "sermo" | "meus" | "tuus"
    ) {
        return Ok(());
    }
    for method in &strukt.methods {
        admit_role(codegen, &method.func)?;
    }
    let struct_name = resolved_name.map_or_else(
        || go_function_name(codegen.resolve_symbol(strukt.name)),
        str::to_owned,
    );
    let struct_comparable = match def_id {
        Some(def_id) => comparable_params_for_def(codegen, def_id, &strukt.type_params),
        None => comparable_params_for_struct(codegen, strukt),
    };
    writer.write("type ");
    writer.write(&struct_name);
    if def_id.is_some_and(|def| codegen.is_size_phantom_struct(def)) {
        writer.write("[");
        for (i, param) in strukt.type_params.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            writer.write(codegen.resolve_def(param.def_id));
            writer.write(" any");
        }
        writer.write("]");
    } else {
        write_type_params(codegen, &strukt.type_params, &struct_comparable, writer)?;
    }
    let has_fields = strukt.fields.iter().any(|field| !field.is_static());
    writer.writeln(if has_fields { " struct {" } else { " struct{}" });
    let mut field_result = Ok(());
    writer.indented(|writer| {
        for field in strukt.fields.iter().filter(|field| !field.is_static()) {
            // WHY: Go exports fields via uppercase. Generated constructors,
            // conversions, and pattern helpers all assume this field spelling.
            let ty = match type_to_go(codegen, field.ty) {
                Ok(ty) => ty,
                Err(err) => {
                    field_result = Err(err);
                    return;
                }
            };
            writer.write(&capitalize(codegen.resolve_symbol(field.name)));
            writer.write(" ");
            // A genus is already `*T`: `sponte` adds no second pointer.
            if field.sponte && !crate::types::is_genus_pointer(codegen, field.ty) {
                writer.write("*");
            }
            writer.writeln(&ty);
        }
    });
    field_result?;
    if has_fields {
        writer.writeln("}");
    }

    // Like enum variants, class pointers can cross a Go `error` channel.
    // Emit this in the declaring module even when only an importer throws the
    // class. Do not collide with an explicitly declared field or method.
    if needs_struct_error_method(codegen, strukt) {
        writer.write("func (self *");
        writer.write(&struct_name);
        if def_id.is_some_and(|def| codegen.is_size_phantom_struct(def)) {
            writer.write("[");
            for (i, param) in strukt.type_params.iter().enumerate() {
                if i > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(param.def_id));
            }
            writer.write("]");
        } else {
            write_receiver_type_params(codegen, &strukt.type_params, writer);
        }
        // Preserve Go's default pointer rendering at existing fmt.Sprint
        // sites; formatting the value avoids calling this method recursively.
        writer.writeln(") Error() string {");
        writer.indented(|writer| {
            writer.writeln("if self == nil { return \"<nil>\" }");
            writer.writeln("return fmt.Sprintf(\"&%v\", *self)");
        });
        writer.writeln("}");
    }

    generate_static_fields(codegen, strukt, &struct_name, writer)?;

    for method in &strukt.methods {
        writer.newline();
        writer.write("func (self *");
        writer.write(&struct_name);
        write_receiver_type_params(codegen, &strukt.type_params, writer);
        writer.write(") ");
        writer.write(&capitalize(codegen.resolve_symbol(method.func.name)));
        let method_comparable =
            comparable_params_for_def(codegen, method.def_id, &method.func.type_params);
        write_type_params(
            codegen,
            &method.func.type_params,
            &method_comparable,
            writer,
        )?;
        write_params(codegen, &method.func.params, writer)?;
        let is_failable = codegen.is_failable_def(method.def_id);
        let failable_lazy = method.func.is_generator && is_failable;
        let lazy =
            method.func.is_generator && (codegen.is_lazy_generator(method.def_id) || failable_lazy);
        let body_return_ty = if failable_lazy {
            None
        } else {
            generator_body_return_ty(codegen, &method.func, lazy)
        };
        let generator = if failable_lazy {
            GeneratorShape::FailableLazy
        } else {
            GeneratorShape::of(method.func.is_generator, lazy)
        };
        write_return_signature(
            codegen,
            method.func.ret_ty,
            codegen.function_err_ty(method.def_id),
            is_failable,
            generator,
            false,
            writer,
        )?;

        if method.func.is_kernel {
            codegen.replace_kernel_name(Some(codegen.resolve_symbol(method.func.name).to_owned()));
        }
        if let Some(body) = &method.func.body {
            let mut prelude_params = Vec::with_capacity(method.func.params.len() + 1);
            if !body_uses_receiver(codegen, body) {
                prelude_params.push((None, "self"));
            }
            prelude_params.extend(
                method
                    .func
                    .params
                    .iter()
                    .map(|param| (Some(param.def_id), codegen.resolve_def(param.def_id))),
            );
            write_function_body_scoped(
                codegen,
                &method.func,
                crate::size_binding::size_binding_lines(codegen, &method.func, false)?,
                is_failable,
                codegen.function_err_ty(method.def_id),
                body_return_ty,
                false,
                writer,
                |codegen, size_lines, writer| {
                    if method.func.is_generator {
                        write_generator_block(
                            codegen,
                            body,
                            method.func.ret_ty,
                            writer,
                            &prelude_params,
                            size_lines,
                            lazy,
                        )
                    } else if method.func.is_kernel
                        && crate::kernel::has_lane_loop(&method.func, codegen.types)
                    {
                        crate::kernel::write_kernel_body(
                            codegen,
                            codegen.resolve_symbol(method.func.name),
                            crate::kernel::KernelBody {
                                function: &method.func,
                                body,
                                prelude: &prelude_params,
                                size_lines,
                                return_type: method.func.ret_ty,
                            },
                            writer,
                        )
                    } else {
                        write_block_with_custom_prelude(
                            codegen,
                            body,
                            writer,
                            &prelude_params,
                            size_lines,
                            method.func.ret_ty,
                        )
                    }
                },
            )?;
        }
        if method.func.is_kernel {
            codegen.replace_kernel_name(None);
        }
        writer.newline();
    }

    Ok(())
}

/// Whether this class needs the synthesized Go error implementation.
/// Runtime frame classes keep their existing surface.
pub(crate) fn needs_struct_error_method(codegen: &GoCodegen<'_>, strukt: &HirStruct) -> bool {
    !matches!(
        codegen.resolve_symbol(strukt.name),
        "sermo" | "meus" | "tuus"
    )
}

/// Go package-level variable that holds a static (`generis`) field.
///
/// One variable per type and field: `Tab.LIMIT` is `Tab_LIMIT`. The type name
/// is the spelling [`go_function_name`] gives the struct.
pub(crate) fn static_field_var_name(struct_name: &str, field_name: &str) -> String {
    format!("{}_{}", go_function_name(struct_name), field_name)
}

/// Declare each static field of a genus once, as a package-level variable.
///
/// The per-instance struct has no slot for it; a type-qualified read names the
/// variable (`expr/access.rs`). The initializer is the field's value, already
/// folded by earlier phases for `comptime` and `embed`.
fn generate_static_fields(
    codegen: &GoCodegen<'_>,
    strukt: &HirStruct,
    struct_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let statics: Vec<&HirField> = strukt.fields.iter().filter(|f| f.is_static()).collect();
    if statics.is_empty() {
        return Ok(());
    }
    if !strukt.type_params.is_empty() {
        return Err(CodegenError {
            message: format!(
                "Go cannot declare a static field once for generic type `{struct_name}`"
            ),
            args: Vec::new(),
        });
    }
    writer.newline();
    for field in statics {
        let ty = type_to_go(codegen, field.ty)?;
        writer.write("var ");
        writer.write(&static_field_var_name(
            struct_name,
            codegen.resolve_symbol(field.name),
        ));
        writer.write(" ");
        writer.write(&ty);
        if let Some(init) = &field.init {
            writer.write(" = ");
            generate_expr_for_go_type(codegen, init, field.ty, writer)?;
        }
        writer.newline();
    }
    Ok(())
}

/// Go-facing shape of a function's result.
#[derive(Clone, Copy)]
enum GeneratorShape {
    /// Not a generator.
    None,
    /// Eager slice: a generator adapter that cannot stream (for example, the
    /// `@ ad` serving twin).
    Eager,
    /// Lazy `func(func(T) bool)` iterator (Go 1.23 range-over-func).
    Lazy,
    /// Lazy generator whose drain returns its failable error.
    FailableLazy,
}

impl GeneratorShape {
    fn of(is_generator: bool, lazy: bool) -> Self {
        match (is_generator, lazy) {
            (false, _) => Self::None,
            (true, false) => Self::Eager,
            (true, true) => Self::Lazy,
        }
    }
}

/// True when a `cede` sits under a `fac`/`cape` handled block, where the lazy
/// yield callback is in scope: the yield streams through the callback and the
/// closure reports a consumer stop through the generator's stop flag.
fn yields_inside_handled(body: &HirBlock) -> bool {
    yields_under_closure(body, |kind| {
        matches!(kind, HirExpressionKind::Handled { .. })
    })
}

/// True when a `cede` sits under a closure with no stop channel (traps, call
/// defaults): a bare `return` cannot stop the generator, so the body keeps its
/// buffered replay.
fn yields_inside_opaque_closure(body: &HirBlock) -> bool {
    yields_under_closure(body, |kind| {
        matches!(
            kind,
            HirExpressionKind::Trap(_) | HirExpressionKind::CallDefault { .. }
        )
    })
}

/// True when a `cede` sits under a construct Go emits as a closure of the
/// shape `is_closure` selects, where a bare `return` cannot stop the generator.
fn yields_under_closure(body: &HirBlock, is_closure: impl Fn(&HirExpressionKind) -> bool) -> bool {
    struct Finder<F> {
        closure_depth: u32,
        found: bool,
        is_closure: F,
    }
    impl<F> radix_hir::visit::HirVisitor for Finder<F>
    where
        F: Fn(&HirExpressionKind) -> bool,
    {
        fn visit_expr(&mut self, expr: &HirExpression) {
            let closure = (self.is_closure)(&expr.kind);
            if matches!(expr.kind, HirExpressionKind::Yield(_)) && self.closure_depth > 0 {
                self.found = true;
            }
            self.closure_depth += u32::from(closure);
            radix_hir::visit::walk_expr(self, expr);
            self.closure_depth -= u32::from(closure);
        }
    }
    let mut finder = Finder {
        closure_depth: 0,
        found: false,
        is_closure,
    };
    radix_hir::visit::HirVisitor::visit_block(&mut finder, body);
    finder.found
}

/// True when the body names the Go receiver: inside a method, a path to a
/// struct definition denotes `self`.
fn body_uses_receiver(codegen: &GoCodegen<'_>, body: &HirBlock) -> bool {
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && self.codegen.is_struct_def(*def_id)
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    radix_hir::visit::HirVisitor::visit_block(&mut finder, body);
    finder.found
}

/// The body return type of a generator. `cede` is typed by the yielded
/// element type, but an eagerly emitted generator's error returns take the
/// `[]T` result carrier's zero value, so the result type is the active return
/// type while that body emits.
fn generator_body_return_ty(
    codegen: &GoCodegen<'_>,
    func: &HirFunction,
    lazy: bool,
) -> Option<TypeId> {
    if func.is_generator && !lazy {
        func.ret_ty
            .and_then(|elem| codegen.eager_generator_result_ty(elem))
            .or(func.ret_ty)
    } else {
        func.ret_ty
    }
}

/// Emit one function body between the backend's scoped emission state: the
/// temp scope and the current return/failable/err/yield settings wrap every
/// body emitter, so the save/restore pairs live in one place and cannot
/// drift out of order.
fn write_function_body_scoped(
    codegen: &GoCodegen<'_>,
    func: &HirFunction,
    bindings: crate::size_binding::SizeBindings,
    is_failable: bool,
    err_ty: Option<TypeId>,
    return_ty: Option<TypeId>,
    shared_list_return: bool,
    writer: &mut CodeWriter,
    emit: impl FnOnce(&GoCodegen<'_>, &[String], &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write(" ");
    let previous_sizes = codegen.size_bindings.replace(bindings.names);
    let previous_witnesses = codegen.replace_size_witness_locals(FxHashMap::default());
    let previous_temps = codegen.begin_temp_scope(codegen.function_temp_scope(func));
    let previous_return_ty = codegen.replace_current_return_ty(return_ty);
    let previous_shared_list_return =
        codegen.replace_current_shared_list_return(shared_list_return);
    let previous_failable = codegen.replace_current_failable(is_failable);
    let previous_err_ty = codegen.replace_current_err_ty(err_ty);
    let previous_generator_yield_ty = codegen.replace_current_generator_yield_ty(
        func.is_generator.then_some(
            func.ret_ty
                .unwrap_or_else(|| codegen.types.primitive(Primitive::Void)),
        ),
    );
    let previous_binding_types = codegen
        .replace_local_binding_types(crate::collect_function_binding_types(func, codegen.types));
    let result = emit(codegen, &bindings.lines, writer);
    codegen.replace_local_binding_types(previous_binding_types);
    codegen.replace_size_witness_locals(previous_witnesses);
    codegen.size_bindings.replace(previous_sizes);
    codegen.replace_current_generator_yield_ty(previous_generator_yield_ty);
    codegen.replace_current_err_ty(previous_err_ty);
    codegen.replace_current_failable(previous_failable);
    codegen.replace_current_shared_list_return(previous_shared_list_return);
    codegen.replace_current_return_ty(previous_return_ty);
    codegen.end_temp_scope(previous_temps);
    result
}

/// The shared body prelude: static size bindings, then a blank assignment
/// per unused parameter.
///
/// WHY: Go rejects unused parameters and locals. The blank records
/// intentional non-use after the backend's simple path-use pass; it does not
/// prove semantic liveness.
pub(crate) fn write_body_prelude(
    codegen: &GoCodegen<'_>,
    params: &[(Option<DefId>, &str)],
    size_lines: &[String],
    writer: &mut CodeWriter,
) {
    for line in size_lines {
        writer.writeln(line);
    }
    for (def_id, name) in params {
        if def_id.is_some_and(|def_id| codegen.is_used(def_id)) {
            continue;
        }
        writer.write("_ = ");
        writer.writeln(name);
    }
}

fn write_generator_block(
    codegen: &GoCodegen<'_>,
    body: &HirBlock,
    yield_ty: Option<TypeId>,
    writer: &mut CodeWriter,
    params: &[(Option<DefId>, &str)],
    size_lines: &[String],
    lazy: bool,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    // A `cede` under `capta`/call-default keeps the whole body's buffered
    // replay; a `cede` under `fac`/`cape` streams through the lazy yield
    // callback and flags the consumer stop for the handled statement.
    let buffered = lazy && yields_inside_opaque_closure(body);
    let streamed = lazy && !buffered && yields_inside_handled(body);
    let stop = streamed.then(|| codegen.temp_name('s', codegen.next_site_key()));
    let previous_buffered = codegen.replace_buffered_yield(buffered);
    let previous_lazy = codegen.replace_lazy_yield(lazy);
    let previous_stop = codegen.replace_lazy_yield_stop(stop);
    writer.indented(|writer| {
        write_body_prelude(codegen, params, size_lines, writer);
        let elem_go = match yield_ty {
            Some(yield_ty) => match type_to_go(codegen, yield_ty) {
                Ok(ty) if !ty.is_empty() => ty,
                Ok(_) => "struct{}".to_owned(),
                Err(err) => {
                    result = Err(err);
                    return;
                }
            },
            None => "struct{}".to_owned(),
        };
        if lazy {
            writer.write(&format!(
                "return func({} func({elem_go}) bool)",
                hygiene::YIELD_FN
            ));
            if codegen.in_failable_context() {
                writer.write(" error");
            }
            writer.writeln(" {");
        }
        let mut inner = |writer: &mut CodeWriter| {
            if !lazy || buffered {
                writer.write(hygiene::YIELDED);
                writer.write(" := []");
                writer.write(&elem_go);
                writer.writeln("{}");
            }
            if let Some(stop) = codegen.lazy_yield_stop() {
                writer.write(&stop);
                writer.writeln(" := false");
            }
            for stmt in &body.statements {
                if result.is_err() {
                    return;
                }
                let statement_return_ty = if lazy && codegen.in_failable_context() {
                    None
                } else {
                    codegen.current_return_ty().or(yield_ty)
                };
                result = generate_stmt(codegen, stmt, writer, statement_return_ty);
            }
            if let Some(expr) = &body.expr {
                if result.is_err() {
                    return;
                }
                result = generate_expr(codegen, expr, writer);
                if result.is_ok() {
                    writer.newline();
                }
            }
            if result.is_ok() && buffered {
                writer.writeln(&format!(
                    "for _, v0 := range {} {{ if !{}(v0) {{ return }} }}",
                    hygiene::YIELDED,
                    hygiene::YIELD_FN
                ));
            } else if result.is_ok() && lazy && codegen.in_failable_context() {
                writer.writeln("return nil");
            } else if result.is_ok() && !lazy {
                writer.write("return ");
                writer.write(hygiene::YIELDED);
                if codegen.in_failable_context() {
                    writer.write(", nil");
                }
                writer.newline();
            }
        };
        if lazy {
            writer.indented(&mut inner);
            writer.writeln("}");
        } else {
            inner(writer);
        }
    });
    codegen.replace_lazy_yield_stop(previous_stop);
    codegen.replace_buffered_yield(previous_buffered);
    codegen.replace_lazy_yield(previous_lazy);
    result?;
    writer.write("}");
    Ok(())
}

fn write_block_with_prelude(
    codegen: &GoCodegen<'_>,
    body: &HirBlock,
    writer: &mut CodeWriter,
    params: &[HirParam],
    size_lines: &[String],
    ret_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let prelude_params: Vec<(Option<DefId>, &str)> = params
        .iter()
        .map(|param| (Some(param.def_id), codegen.resolve_def(param.def_id)))
        .collect();
    write_block_with_custom_prelude(codegen, body, writer, &prelude_params, size_lines, ret_ty)
}

fn write_block_with_custom_prelude(
    codegen: &GoCodegen<'_>,
    body: &HirBlock,
    writer: &mut CodeWriter,
    params: &[(Option<DefId>, &str)],
    size_lines: &[String],
    ret_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let needs_nil_return = ret_ty.is_some_and(|ret_ty| {
        matches!(
            codegen.types.get(ret_ty),
            radix_types::Type::Primitive(Primitive::None)
        )
    });
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        write_body_prelude(codegen, params, size_lines, writer);
        for stmt in &body.statements {
            if result.is_err() {
                return;
            }
            result = generate_stmt(codegen, stmt, writer, ret_ty);
        }
        if result.is_ok() {
            if let Some(expr) = &body.expr {
                // Faber block tail expressions become Go returns at function
                // and method boundaries. Statement-position blocks use the
                // statement emitter instead.
                writer.write("return ");
                if let Some(ret_ty) = ret_ty {
                    result = generate_expr_for_go_type(codegen, expr, ret_ty, writer);
                } else {
                    result = generate_expr(codegen, expr, writer);
                }
                if codegen.in_failable_context() {
                    writer.write(", nil");
                }
                writer.newline();
            } else if codegen.in_failable_context() && block_can_fall_through(body) {
                result = write_failable_default_return(codegen, ret_ty, writer);
            } else if needs_nil_return {
                // `nihil` returns are represented as `any` in Go, so an empty
                // Faber body needs an explicit nil return.
                writer.writeln("return nil");
            }
        }
    });
    result?;
    writer.write("}");
    Ok(())
}

pub(crate) fn write_failable_default_return(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("return ");
    if let Some(ret_ty) = ret_ty {
        let ret = type_to_go(codegen, ret_ty)?;
        if !ret.is_empty() {
            writer.write(&zero_value_to_go(codegen, ret_ty)?);
            writer.write(", ");
        }
    }
    writer.writeln("nil");
    Ok(())
}

fn write_return_signature(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    is_failable: bool,
    generator: GeneratorShape,
    shared_list_return: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ret = if matches!(generator, GeneratorShape::None) {
        ret_ty
            .map(|ret_ty| {
                let mut go_ty = type_to_go(codegen, ret_ty)?;
                if shared_list_return && !go_ty.is_empty() && !go_ty.starts_with('*') {
                    go_ty.insert(0, '*');
                }
                Ok::<_, CodegenError>(go_ty)
            })
            .transpose()?
            .filter(|ret| !ret.is_empty())
    } else {
        Some(generator_return_type_to_go(codegen, ret_ty, generator)?)
    };

    if matches!(generator, GeneratorShape::FailableLazy) {
        failable_error_type_to_go(codegen, err_ty)?;
        writer.write(" ");
        writer.write(ret.as_deref().unwrap_or(""));
        return Ok(());
    }
    if is_failable {
        let err = failable_error_type_to_go(codegen, err_ty)?;
        if let Some(ret) = ret {
            writer.write(" (");
            writer.write(&ret);
            writer.write(", ");
            writer.write(&err);
            writer.write(")");
        } else {
            writer.write(" ");
            writer.write(&err);
        }
        return Ok(());
    }

    if let Some(ret) = ret {
        writer.write(" ");
        writer.write(&ret);
    }
    Ok(())
}

fn generator_return_type_to_go(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<TypeId>,
    generator: GeneratorShape,
) -> Result<String, CodegenError> {
    let elem = if let Some(ret_ty) = ret_ty {
        let elem = type_to_go(codegen, ret_ty)?;
        if elem.is_empty() {
            "struct{}".to_owned()
        } else {
            elem
        }
    } else {
        "struct{}".to_owned()
    };
    match generator {
        GeneratorShape::Lazy => Ok(format!("func(func({elem}) bool)")),
        GeneratorShape::FailableLazy => Ok(format!("func(func({elem}) bool) error")),
        GeneratorShape::None | GeneratorShape::Eager => Ok(format!("[]{elem}")),
    }
}

/// Emit a Faber trait/interface as a Go interface method set.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
///
/// Method names are exported for the same reason struct fields are exported:
/// generated package-local values should satisfy and call the interface without
/// depending on unexported names from another generated declaration.
pub fn generate_interface(
    codegen: &GoCodegen<'_>,
    interface: &HirInterface,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("type ");
    writer.write(&go_function_name(codegen.resolve_symbol(interface.name)));
    let comparable_params = comparable_params_for_interface(codegen, interface);
    write_type_params(codegen, &interface.type_params, &comparable_params, writer)?;
    writer.writeln(" interface {");
    let mut method_result = Ok(());
    writer.indented(|writer| {
        for method in &interface.methods {
            if method_result.is_err() {
                return;
            }
            writer.write(&capitalize(codegen.resolve_symbol(method.name)));
            writer.write("(");
            for (idx, param) in method.params.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(param.def_id));
                writer.write(" ");
                match param_type_to_go(codegen, param) {
                    Ok(ty) => writer.write(&ty),
                    Err(err) => {
                        method_result = Err(err);
                        return;
                    }
                }
            }
            writer.write(")");
            if let Some(ret_ty) = method.ret_ty {
                let ret = match type_to_go(codegen, ret_ty) {
                    Ok(ty) => ty,
                    Err(err) => {
                        method_result = Err(err);
                        return;
                    }
                };
                if !ret.is_empty() {
                    writer.write(" ");
                    writer.write(&ret);
                }
            }
            writer.newline();
        }
    });
    method_result?;
    writer.writeln("}");
    Ok(())
}

/// Emit an enum as a Go interface + variant structs.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
///
/// WHY: Go lacks algebraic data types. The idiomatic pattern is an unexported
/// marker-method interface with one struct per variant, matching how the Go
/// standard library models sum types (e.g., ast.Expr, ast.Stmt). Variant fields
/// are exported so constructors and `discerne` bindings can read them after a
/// type switch.
pub fn generate_enum(
    codegen: &GoCodegen<'_>,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let enum_name = go_function_name(codegen.resolve_symbol(enum_item.name));

    let comparable_params = comparable_params_for_enum(codegen, enum_item);

    // The marker method keeps unrelated structs from satisfying the enum
    // interface accidentally within generated code.
    writer.write("type ");
    writer.write(&enum_name);
    write_type_params(codegen, &enum_item.type_params, &comparable_params, writer)?;
    writer.writeln(" interface {");
    writer.indented(|writer| {
        writer.write("is");
        writer.write(&enum_name);
        writer.writeln("()");
    });
    writer.writeln("}");

    for variant in &enum_item.variants {
        let variant_name = codegen.variant_type_name(variant.def_id, variant.name);
        let variant_text = go_function_name(codegen.resolve_symbol(variant.name));
        writer.newline();
        writer.write("type ");
        writer.write(&variant_name);
        write_type_params(codegen, &enum_item.type_params, &comparable_params, writer)?;
        let has_fields = !enum_item.commune_fields.is_empty() || !variant.fields.is_empty();
        writer.writeln(if has_fields { " struct {" } else { " struct{}" });
        let mut variant_result = Ok(());
        writer.indented(|writer| {
            for field in enum_item.commune_fields.iter().chain(variant.fields.iter()) {
                let ty = match type_to_go(codegen, field.ty) {
                    Ok(ty) => ty,
                    Err(err) => {
                        variant_result = Err(err);
                        return;
                    }
                };
                writer.write(&capitalize(codegen.resolve_symbol(field.name)));
                writer.write(" ");
                writer.writeln(&ty);
            }
        });
        variant_result?;
        if has_fields {
            writer.writeln("}");
        }

        writer.write("func (");
        writer.write(&variant_name);
        write_type_args(codegen, &enum_item.type_params, writer);
        writer.write(") is");
        writer.write(&enum_name);
        writer.writeln("() {}");

        // Variants implement `error` so a `⇥ Enum` throw can return the
        // constructor value on the Go error channel without stringifying.
        writer.write("func (");
        writer.write(&variant_name);
        write_type_args(codegen, &enum_item.type_params, writer);
        writer.write(") Error() string { return ");
        writer.write(&format!("{variant_text:?}"));
        writer.writeln(" }");
    }

    Ok(())
}

/// Emit a Faber type alias as a Go alias declaration.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
///
/// The alias preserves the named surface for downstream generated code; it does
/// not introduce additional runtime validation.
pub fn generate_type_alias(
    codegen: &GoCodegen<'_>,
    alias: &HirTypeAlias,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: a generic alias is expanded at every use site (`Pairs<int>` is
    // already `[]int` in HIR), and its body names parameters that no Go scope
    // declares, so the declaration itself has nothing to emit.
    if !alias.type_params.is_empty() {
        return Ok(());
    }
    writer.write("type ");
    writer.write(&go_function_name(codegen.resolve_symbol(alias.name)));
    writer.write(" = ");
    writer.writeln(&type_to_go(codegen, alias.ty)?);
    Ok(())
}

/// Emit a Faber constant declaration.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
///
/// The backend currently writes `var` rather than Go `const` because Faber
/// constant initializers can lower to expressions that are not Go compile-time
/// constants.
pub fn generate_const(
    codegen: &GoCodegen<'_>,
    constant: &HirConst,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("var ");
    writer.write(&go_function_name(codegen.resolve_symbol(constant.name)));
    if let Some(ty) = constant.ty {
        writer.write(" ");
        writer.write(&type_to_go(codegen, ty)?);
    }
    writer.write(" = ");
    // The declared type drives the value's Go shape: an optional constant needs
    // the payload wrap (`*bool` from `false`), exactly as a local does.
    if let Some(ty) = constant.ty {
        generate_expr_for_go_type(codegen, &constant.value, ty, writer)?;
    } else {
        generate_expr(codegen, &constant.value, writer)?;
    }
    writer.newline();
    Ok(())
}

/// Emit source-level imports that map directly to Go packages.
///
/// # Errors
///
/// Returns `CodegenError` when emission fails.
///
/// Compiler-consumed imports (`norma:*`, package-local paths, `§` templates)
/// are elided: the package compiler has already loaded those interfaces as
/// source-level contracts, and this backend does not emit one Go package per
/// Faber module.
///
/// EOT-2W: selective imports emit bound identities. Go has no per-value
/// import form, and eliding the declaration would silently drop the binding
/// while its references keep emitting the caller-owned alias. Each member
/// therefore emits the package-level Go declaration that binds its alias to
/// the imported value's single-file identity (a folded const, or a stdio
/// write shim); a member the seam resolved to no identity is refused by name.
pub fn generate_import(
    codegen: &GoCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A target-native import (`import go "math" let m`) emits nothing in the
    // body: the header carries the aliased import line and references emit
    // verbatim Go under the alias.
    if import.target.is_some() {
        return generate_target_import(codegen, import);
    }
    // D1.4: a selective import that binds only compiler-supplied contracts
    // (ordering D1.4, sinking 0c4d3dc1) imports nothing; the compiler
    // supplies the contract.
    if import.selective
        && import.items.iter().all(|item| {
            codegen
                .types
                .ordering_contract_bindings
                .contains(&item.def_id)
                || codegen
                    .types
                    .sinking_contract_bindings
                    .contains(&item.def_id)
        })
    {
        return Ok(());
    }
    if import.selective {
        return generate_selective_import(codegen, import, writer);
    }
    let path = codegen.resolve_symbol(import.path);
    if path == "norma:json" {
        let Some(binding) = import
            .items
            .first()
            .map(|item| codegen.resolve_def(item.def_id))
        else {
            return Ok(());
        };
        writer.writeln("func faberJsonValue(decoder *json.Decoder) (any, error) {");
        writer.indented(|writer| {
            writer.writeln("token, err := decoder.Token()");
            writer.writeln("if err != nil { return nil, err }");
            writer.writeln("delimiter, isDelimiter := token.(json.Delim)");
            writer.writeln("if !isDelimiter { return token, nil }");
            writer.writeln("switch delimiter {");
            writer.writeln("case '{':");
            writer.indented(|writer| {
                writer.writeln("object := make(map[string]any)");
                writer.writeln("for decoder.More() {");
                writer.indented(|writer| {
                    writer.writeln("keyToken, err := decoder.Token()");
                    writer.writeln("if err != nil { return nil, err }");
                    writer.writeln("key, ok := keyToken.(string)");
                    writer.writeln("if !ok { return nil, errors.New(\"JSON object key is not a string\") }");
                    writer.writeln("if _, exists := object[key]; exists { return nil, errors.New(\"duplicate JSON object key\") }");
                    writer.writeln("value, err := faberJsonValue(decoder)");
                    writer.writeln("if err != nil { return nil, err }");
                    writer.writeln("object[key] = value");
                });
                writer.writeln("}");
                writer.writeln("end, err := decoder.Token()");
                writer.writeln("if err != nil { return nil, err }");
                writer.writeln("if end != json.Delim('}') { return nil, errors.New(\"unterminated JSON object\") }");
                writer.writeln("return object, nil");
            });
            writer.writeln("case '[':");
            writer.indented(|writer| {
                writer.writeln("array := make([]any, 0)");
                writer.writeln("for decoder.More() {");
                writer.indented(|writer| {
                    writer.writeln("value, err := faberJsonValue(decoder)");
                    writer.writeln("if err != nil { return nil, err }");
                    writer.writeln("array = append(array, value)");
                });
                writer.writeln("}");
                writer.writeln("end, err := decoder.Token()");
                writer.writeln("if err != nil { return nil, err }");
                writer.writeln("if end != json.Delim(']') { return nil, errors.New(\"unterminated JSON array\") }");
                writer.writeln("return array, nil");
            });
            writer.writeln("default:");
            writer.indented(|writer| {
                writer.writeln("return nil, errors.New(\"unexpected JSON delimiter\")");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        writer.writeln("func faberJsonParse(wire string) (map[string]any, error) {");
        writer.indented(|writer| {
            writer.writeln("decoder := json.NewDecoder(strings.NewReader(wire))");
            writer.writeln("decoder.UseNumber()");
            writer.writeln("value, err := faberJsonValue(decoder)");
            writer.writeln("if err != nil { return nil, err }");
            writer.writeln("var document map[string]any");
            writer.writeln("if value != nil {");
            writer.indented(|writer| {
                writer.writeln("var ok bool");
                writer.writeln("document, ok = value.(map[string]any)");
                writer.writeln(
                    "if !ok { return nil, errors.New(\"JSON document must be an object\") }",
                );
            });
            writer.writeln("}");
            writer.writeln("var trailing any");
            writer.writeln("if err := decoder.Decode(&trailing); err != io.EOF {");
            writer.indented(|writer| {
                writer.writeln("if err != nil { return nil, err }");
                writer.writeln("return nil, errors.New(\"multiple JSON values\")");
            });
            writer.writeln("}");
            writer.writeln("return document, nil");
        });
        writer.writeln("}");
        writer.writeln("func faberJsonStringify(document map[string]any) string {");
        writer.indented(|writer| {
            writer.writeln("encoded, err := json.Marshal(document)");
            writer.writeln("if err != nil { panic(err) }");
            writer.writeln("return string(encoded)");
        });
        writer.writeln("}");
        writer.writeln("func faberJsonTryParse(wire string) *map[string]any {");
        writer.indented(|writer| {
            writer.writeln("document, err := faberJsonParse(wire)");
            writer.writeln("if err != nil { return nil }");
            writer.writeln("return &document");
        });
        writer.writeln("}");
        writer.writeln("var ");
        writer.write(binding);
        writer.writeln(" = struct {");
        writer.indented(|writer| {
            writer.writeln("Parse func(string) (map[string]any, error)");
            writer.writeln("Stringify func(map[string]any) string");
            writer.writeln("TryParse func(string) *map[string]any");
        });
        writer.writeln(
            "}{Parse: faberJsonParse, Stringify: faberJsonStringify, TryParse: faberJsonTryParse}",
        );
        writer.newline();
        return Ok(());
    }
    if is_compiler_consumed_import(path) {
        return Ok(());
    }

    writer.write("import ");
    writer.write(&format!("{path:?}"));
    writer.newline();
    Ok(())
}

/// Validate a target-native import (`import go "math" let m`) and emit
/// nothing: the header carries the aliased line (`m "math"`) and the binding's
/// references emit verbatim Go. Go's compiler statically checks the verbatim
/// use under the same trust law the other targets' runtimes apply at theirs.
/// A selective target import has no Go form (Go imports whole packages, never
/// members) and a specifier that could not be a quoted import line is not an
/// identity; both are refused by name.
fn generate_target_import(codegen: &GoCodegen<'_>, import: &HirImport) -> Result<(), CodegenError> {
    if import.selective {
        return Err(CodegenError {
            message: "Go target-native imports bind the whole package; a selective form has no Go import syntax".to_owned(),
            args: vec![
                DiagnosticArg::new("issue", "go_target_import_selection_unsupported"),
                DiagnosticArg::new("import", codegen.resolve_symbol(import.path)),
            ],
        });
    }
    let path = codegen.resolve_symbol(import.path);
    if path.is_empty() || path.contains('"') || path.contains(char::is_whitespace) {
        return Err(CodegenError {
            message: format!("target import specifier `{path}` is not a Go import identity"),
            args: vec![
                DiagnosticArg::new("issue", "go_target_import_identity_missing"),
                DiagnosticArg::new("import", path),
            ],
        });
    }
    Ok(())
}

/// Emit one package-level Go declaration per selectively imported member.
///
/// The declaration binds the caller-owned alias (the exact spelling every
/// reference site emits) to the imported value's single-file identity. The
/// dispatch seam installs the identity per member; a member without one has
/// no Go emission on this target and is refused by name — its references
/// would otherwise reach Go source as an undefined identifier.
///
/// # Errors
///
/// Returns `CodegenError` when a member's type cannot be spelled in Go or a
/// member has no installed identity.
fn generate_selective_import(
    codegen: &GoCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for item in &import.items {
        let name = codegen.resolve_def(item.def_id);
        let Some(binding) = codegen.imported_selective_binding(item.def_id) else {
            return Err(CodegenError::not_yet(
                format!(
                    "selective import `{}` member `{}` is not supported by the Go backend",
                    codegen.resolve_symbol(import.path),
                    codegen.resolve_symbol(item.name),
                ),
                vec![
                    DiagnosticArg::new("issue", "go_selective_import_unsupported"),
                    DiagnosticArg::new("import", codegen.resolve_symbol(import.path)),
                    DiagnosticArg::new("member", codegen.resolve_symbol(item.name)),
                ],
            ));
        };
        match binding {
            ImportedSelectiveBinding::Const { value, ty } => {
                write_selective_const(codegen, name, value, *ty, writer)?;
            }
            // The provider's own Go file, flattened into the same package by
            // assembly, already declares this member under `name`; a second
            // declaration here is a duplicate `go build` rejects.
            ImportedSelectiveBinding::ProviderConst => {}
            ImportedSelectiveBinding::StdioWrite(shim) => {
                write_stdio_write_shim(name, *shim, writer);
            }
            // A type member needs no Go declaration: references spell the
            // underlying type through its TypeId.
            ImportedSelectiveBinding::TypeMember => {}
            // The provider's own Go file in `package main` already declares
            // this function under `symbol`, and references resolve directly to
            // that symbol.
            ImportedSelectiveBinding::Function { .. } => {}
        }
    }
    Ok(())
}

/// Emit a selectively imported const as a package-level `var` holding the
/// folded interface value. `var`, not `const`: the folded float spelling can
/// be a `math` expression (`math.NaN()`), which a Go const cannot carry.
fn write_selective_const(
    codegen: &GoCodegen<'_>,
    name: &str,
    value: &ImportedConst,
    ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("var ");
    writer.write(name);
    writer.write(" ");
    writer.write(&type_to_go(codegen, ty)?);
    writer.write(" = ");
    match value {
        ImportedConst::Int(v) => writer.write(&v.to_string()),
        ImportedConst::Float(v) => writer.write(&go_float_literal(*v)),
        ImportedConst::Bool(v) => writer.write(if *v { "true" } else { "false" }),
        ImportedConst::Text(v) => writer.write(&go_source_text_literal(v)),
    }
    writer.newline();
    Ok(())
}

/// Emit a selectively imported console write member as a Go function shim
/// with the signature its call sites assume: one parameter, the declared
/// alternate-exit channel as the Go error return.
///
/// WHY: the write's own I/O failure is the member's alternate-exit value, so
/// the shim returns the error the write call reports instead of discarding
/// it — a failed write reaches the Faber program's `do`/`catch`, never a
/// silent `nil`.
fn write_stdio_write_shim(name: &str, shim: StdioWriteShim, writer: &mut CodeWriter) {
    writer.write("func ");
    writer.write(name);
    match shim {
        StdioWriteShim::Line | StdioWriteShim::Partial => writer.writeln("(msg string) error {"),
        StdioWriteShim::Bytes => writer.writeln("(data []uint8) error {"),
    }
    writer.indented(|writer| match shim {
        StdioWriteShim::Line => {
            writer.writeln("_, err := fmt.Println(msg)");
            writer.writeln("return err");
        }
        StdioWriteShim::Partial => {
            writer.writeln("_, err := fmt.Print(msg)");
            writer.writeln("return err");
        }
        StdioWriteShim::Bytes => {
            writer.writeln("_, err := os.Stdout.Write(data)");
            writer.writeln("return err");
        }
    });
    writer.writeln("}");
}

fn is_compiler_consumed_import(path: &str) -> bool {
    radix_codegen_shared::library_module::strip_stdlib_module_prefix(path).is_some()
        || path.starts_with("norma/")
        || path.starts_with("./")
        || path.starts_with("../")
        // Package import templates (`§gnu/…`) resolve to local package units
        // assembled as same-package namespace vars — never Go import paths.
        || path.starts_with('§')
}

fn write_type_params(
    codegen: &GoCodegen<'_>,
    params: &[HirTypeParam],
    comparable_params: &FxHashSet<Symbol>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let typus_params: Vec<_> = HirTypeParam::typus_params(params).collect();
    if typus_params.is_empty() {
        return Ok(());
    }
    writer.write("[");
    for (idx, param) in typus_params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(param.def_id));
        // A genus argument is carried as `*Name` and its methods have pointer
        // receivers, so the contract bound sits on the parameter itself:
        // `T Orderable[T]` (no paired pointer parameter, which would
        // instantiate as `**Name`).
        let bounds = pointer_bounds(codegen, param);
        let needs_comparable = comparable_params.contains(&param.name);
        match (needs_comparable, bounds.as_slice()) {
            (false, []) => writer.write(" any"),
            (true, []) => writer.write(" comparable"),
            (false, [bound]) => {
                writer.write(" ");
                writer.write(&contract_ref_to_go(codegen, bound)?);
            }
            (true, _) | (false, _) => {
                writer.write(" interface{ ");
                let mut wrote_any = false;
                if needs_comparable {
                    writer.write("comparable");
                    wrote_any = true;
                }
                for bound in &bounds {
                    if wrote_any {
                        writer.write("; ");
                    }
                    writer.write(&contract_ref_to_go(codegen, bound)?);
                    wrote_any = true;
                }
                writer.write(" }");
            }
        }
    }
    writer.write("]");
    Ok(())
}

fn comparable_params_for_def(
    codegen: &GoCodegen<'_>,
    def_id: DefId,
    params: &[HirTypeParam],
) -> FxHashSet<Symbol> {
    let map = codegen.comparable_type_param_map();
    let Some(flags) = map.get(&def_id) else {
        return FxHashSet::default();
    };
    HirTypeParam::typus_params(params)
        .enumerate()
        .filter_map(|(idx, param)| {
            flags
                .get(idx)
                .copied()
                .unwrap_or(false)
                .then_some(param.name)
        })
        .collect()
}

fn comparable_params_for_struct(codegen: &GoCodegen<'_>, strukt: &HirStruct) -> FxHashSet<Symbol> {
    let map = codegen.comparable_type_param_map();
    radix_hir::comparable_keys::collect_comparable_for_struct(
        codegen.types,
        strukt,
        &map,
        codegen.genus_methods_map(),
        codegen.imported_comparable_funcs_map(),
    )
}

fn comparable_params_for_interface(
    codegen: &GoCodegen<'_>,
    interface: &HirInterface,
) -> FxHashSet<Symbol> {
    let map = codegen.comparable_type_param_map();
    radix_hir::comparable_keys::collect_comparable_for_interface(
        codegen.types,
        interface,
        &map,
        codegen.genus_methods_map(),
        codegen.imported_comparable_funcs_map(),
    )
}

fn comparable_params_for_enum(codegen: &GoCodegen<'_>, enum_item: &HirEnum) -> FxHashSet<Symbol> {
    let map = codegen.comparable_type_param_map();
    radix_hir::comparable_keys::collect_comparable_for_enum(
        codegen.types,
        enum_item,
        &map,
        codegen.genus_methods_map(),
        codegen.imported_comparable_funcs_map(),
    )
}

/// The receiver's type-argument list of a generic genus: `[T, U]`.
///
/// Go requires every receiver of a generic type to name the type's
/// parameters (`func (self *Box[T]) Add(x T)`); the method body and signature
/// then see `T`. A bounded parameter's paired pointer parameter is declared
/// by the struct but never used by a method, so the receiver blanks it.
fn write_receiver_type_params(
    codegen: &GoCodegen<'_>,
    params: &[HirTypeParam],
    writer: &mut CodeWriter,
) {
    let typus_params: Vec<_> = HirTypeParam::typus_params(params).collect();
    if typus_params.is_empty() {
        return;
    }
    writer.write("[");
    for (idx, param) in typus_params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(param.def_id));
        if !pointer_bounds(codegen, param).is_empty() {
            writer.write(", _");
        }
    }
    writer.write("]");
}

/// The bounds a type parameter carries through its paired pointer
/// parameter. The ordering contract (D1.4) is erased: built-in witnesses
/// have no methods, so bound calls go through `rt.OrderOrder` instead.
fn pointer_bounds<'p>(
    codegen: &GoCodegen<'_>,
    param: &'p HirTypeParam,
) -> Vec<&'p radix_types::ContractRef> {
    match &param.constraint {
        radix_hir::HirTypeParamConstraint::Implements(bounds) => bounds
            .iter()
            .filter(|bound| codegen.types.ordering_contract != Some(bound.contract))
            .collect(),
        _ => Vec::new(),
    }
}

/// `Contract` or `Contract[A, B]` in Go constraint syntax.
///
/// # Errors
///
/// Returns `CodegenError` when a contract argument has no Go carrier: an
/// `any` stand-in would loosen the bound instead of failing closed.
fn contract_ref_to_go(
    codegen: &GoCodegen<'_>,
    contract: &radix_types::ContractRef,
) -> Result<String, CodegenError> {
    let mut out = codegen
        .known_def_name(contract.contract)
        .ok_or_else(|| unresolved_defid_error(contract.contract))?;
    if !contract.args.is_empty() {
        let args = contract
            .args
            .iter()
            .map(|arg| crate::types::type_to_go(codegen, *arg))
            .collect::<Result<Vec<_>, _>>()?;
        out.push('[');
        out.push_str(&args.join(", "));
        out.push(']');
    }
    Ok(out)
}

fn write_type_args(codegen: &GoCodegen<'_>, params: &[HirTypeParam], writer: &mut CodeWriter) {
    if params.is_empty() {
        return;
    }
    writer.write("[");
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(param.def_id));
    }
    writer.write("]");
}

fn write_params(
    codegen: &GoCodegen<'_>,
    params: &[HirParam],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_params_with_leading(codegen, None, &[], params, None, writer)
}

/// The parameter list. `size_params` are leading run-time `int` (or `[]int`
/// for a whole shape) slots for a witness-less size on a free function;
/// `cli_args` is the `argumenta` parameter of an `@ command` function (its
/// name and Go record type), appended after the declared parameters.
fn write_params_with_leading(
    codegen: &GoCodegen<'_>,
    leading_conv_param: Option<&str>,
    size_params: &[(String, bool)],
    params: &[HirParam],
    cli_args: Option<(&str, String)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    let mut first = true;
    for (name, whole) in size_params {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(name);
        writer.write(if *whole { " []int" } else { " int" });
    }
    if let Some(conv) = leading_conv_param {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(conv);
        writer.write(" *");
        writer.write(&codegen.rt_helper(&SERMO_CONVERSATION)?);
    }
    for param in params {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(codegen.resolve_def(param.def_id));
        writer.write(" ");
        writer.write(&param_type_to_go(codegen, param)?);
    }
    if let Some((name, go_type)) = cli_args {
        if !first {
            writer.write(", ");
        }
        writer.write(name);
        writer.write(" ");
        writer.write(&go_type);
    }
    writer.write(")");
    Ok(())
}

/// Go spelling of one parameter slot, including the pointer carrier for
/// optional and mutable-pointer parameters.
pub(crate) fn param_type_to_go(
    codegen: &GoCodegen<'_>,
    param: &HirParam,
) -> Result<String, CodegenError> {
    let ty = type_to_go(codegen, param.ty)?;
    // A genus is already `*T`, so an optional genus param adds no pointer;
    // a `mut` genus param is `**T` (rebind through the caller's cell).
    let optional_pointer = param.optional
        && param.default.is_none()
        && !crate::types::is_genus_pointer(codegen, param.ty);
    if optional_pointer || codegen.is_mut_pointer_param(param.def_id) {
        Ok(format!("*{ty}"))
    } else {
        Ok(ty)
    }
}

/// Capitalize the first character of a string for Go export convention.
///
/// A member that would be spelled `Error` takes a trailing `_`: a Go value is an
/// `error` only through its `Error() string` method, and a class thrown as a
/// failure payload carries that method, so a field of the same name could not
/// coexist with it.
#[must_use]
pub fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    let spelled = match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().to_string() + chars.as_str(),
    };
    if spelled == "Error" {
        return "Error_".to_owned();
    }
    spelled
}

/// Sanitize top-level Faber declaration names into valid Go identifiers.
///
/// Top-level item names (functions, structs, enums, interfaces, type aliases,
/// constants, enum variants) pass through this deterministic
/// declaration-side fallback. Operators and symbolic helper names can reach
/// codegen as function names, and any declaration may collide with a Go
/// reserved word or predeclared identifier. Rather than guessing semantic
/// meaning, the backend appends `_` to reserved spellings and normalizes
/// non-identifier characters. Ordinary identifier names pass through
/// unchanged.
pub fn go_function_name(name: &str) -> String {
    if name.chars().enumerate().all(|(idx, ch)| {
        (ch == '_' || ch.is_ascii_alphanumeric()) && (idx > 0 || !ch.is_ascii_digit())
    }) {
        return go_binding_name(name);
    }

    let mut out = String::with_capacity(name.len());
    for (idx, ch) in name.chars().enumerate() {
        if ch == '_' || ch.is_ascii_alphanumeric() {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }

    let trimmed = out.trim_matches('_');
    let mut normalized = if trimmed.is_empty() {
        "proba".to_owned()
    } else {
        trimmed.to_owned()
    };
    if !name.is_ascii() {
        // Distinct non-ASCII spellings may normalize to one ASCII stem (a
        // Thai or Chinese name keeps no ASCII character at all). Suffix a
        // stable hash of the original spelling so each source identifier
        // keeps its own Go identifier; the function is pure, so declarations
        // and references agree.
        write!(normalized, "_{:016x}", fnv1a_64(name)).ok();
    }
    go_binding_name(&normalized)
}

/// 64-bit FNV-1a hash of a string's UTF-8 bytes (deterministic across runs).
fn fnv1a_64(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}
