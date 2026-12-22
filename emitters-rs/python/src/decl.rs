//! Declaration emission for the Python HIR floor.
//!
//! E3 lane inventory: unsupported-with-diagnostic for declared enum error
//! conversions; declarations use Python's untyped exception channel.

use crate::PythonCodegen;
use crate::error::{import_identity_missing, not_yet, unsupported};
use crate::names::sanitize_python_identifier;
use crate::stmt::generate_block;
use crate::types::type_to_python;
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirConst, HirEnum, HirField, HirFunction, HirImport, HirParam, HirStruct};
use radix_types::{Primitive, Type};

/// Python spelling of a deep duplicate (`copy` marker, D-6). The import is
/// inline so no module-level name can be shadowed by a Faber identifier.
pub(crate) const DEEP_COPY: &str = "__import__(\"copy\").deepcopy";

/// Emit a `def` from a HIR function.
///
/// # Errors
///
/// Returns [`CodegenError`] when the function is outside the frozen floor.
pub fn generate_function(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
    receiver: bool,
) -> Result<(), CodegenError> {
    generate_function_with_cli_args_type(codegen, def_id, func, writer, receiver, None)
}

/// Emit a `def` from a HIR function, typing its synthesized CLI argument
/// bundle when the function is a `@ imperium` command entrypoint.
///
/// # Errors
///
/// Returns [`CodegenError`] when the function is outside the frozen floor, or
/// when a function carrying a CLI argument bundle is emitted without the
/// command's args class (`cli_args_type`): the bundle is meaningful only where
/// the dispatcher supplies the parsed record.
pub fn generate_function_with_cli_args_type(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
    receiver: bool,
    cli_args_type: Option<&str>,
) -> Result<(), CodegenError> {
    if func.cli_args.is_some() && cli_args_type.is_none() {
        return Err(unsupported("cli_args", "CLI argument bundle"));
    }
    let is_async = func.is_async || func.posture.is_async();
    let is_stream = func.is_generator || func.posture.is_stream();
    if is_stream && !is_async {
        // A sync stream is emitted twice: the lazy generator a loop pulls from,
        // and the collecting function a plain call sees (its value is the list).
        write_function(
            codegen,
            def_id,
            func,
            writer,
            receiver,
            FnShape::Lazy,
            cli_args_type,
        )?;
        writer.newline();
        let name = codegen.resolve_ident(func.name);
        writer.write(&format!("def {name}"));
        write_type_params(codegen, &func.type_params, writer);
        writer.write("(");
        if receiver {
            writer.write("self, ");
        }
        writer.write("*args, **kwargs)");
        if let Some(ret_ty) = func.ret_ty {
            writer.write(&format!(" -> list[{}]", type_to_python(codegen, ret_ty)?));
        }
        writer.writeln(":");
        writer.indent();
        if receiver {
            writer.writeln(&format!(
                "return list(self.{name}{LAZY_SUFFIX}(*args, **kwargs))"
            ));
        } else {
            writer.writeln(&format!(
                "return list({name}{LAZY_SUFFIX}(*args, **kwargs))"
            ));
        }
        writer.dedent();
        return Ok(());
    }
    let shape = match (is_async, is_stream) {
        (true, true) => FnShape::AsyncStream,
        (true, false) => FnShape::Async,
        _ => FnShape::Plain,
    };
    write_function(
        codegen,
        def_id,
        func,
        writer,
        receiver,
        shape,
        cli_args_type,
    )
}

/// The suffix of the lazy generator behind a sync stream function.
pub(crate) const LAZY_SUFFIX: &str = "__faber_lazy";

/// How a function header is spelled.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FnShape {
    Plain,
    Async,
    /// The lazy generator behind a sync stream function.
    Lazy,
    AsyncStream,
}

fn write_function(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
    receiver: bool,
    shape: FnShape,
    cli_args_type: Option<&str>,
) -> Result<(), CodegenError> {
    if matches!(shape, FnShape::Async | FnShape::AsyncStream) {
        writer.write("async ");
    }
    writer.write("def ");
    writer.write(&codegen.resolve_ident(func.name));
    if shape == FnShape::Lazy {
        writer.write(LAZY_SUFFIX);
    }
    write_type_params(codegen, &func.type_params, writer);
    // A `mut` parameter is a mutable reference: a rebind inside the body
    // must reach the caller, so the parameter arrives in a one-element box
    // the body copies out of and every assignment syncs back into.
    let mut_boxes: std::collections::HashMap<radix_hir::DefId, String> = func
        .params
        .iter()
        .filter(|param| param.mode == radix_hir::HirParamMode::Mut)
        .map(|param| {
            let name = codegen.resolve_def(param.def_id)?;
            Ok((param.def_id, format!("__faber_box_{name}")))
        })
        .collect::<Result<_, CodegenError>>()?;
    writer.write("(");
    let mut first = true;
    if receiver {
        writer.write("self");
        first = false;
    }
    for param in &func.params {
        if !first {
            writer.write(", ");
        }
        first = false;
        if let Some(box_name) = mut_boxes.get(&param.def_id) {
            writer.write(box_name);
            continue;
        }
        write_param(codegen, param, writer)?;
    }
    if let (Some(cli_args_type), Some(param)) = (cli_args_type, &func.cli_args) {
        if receiver || !func.params.is_empty() {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(param.def_id)?);
        writer.write(": ");
        writer.write(cli_args_type);
        first = false;
    }
    // A free function that reads a scalar size parameter with only nullable
    // tensor witnesses accepts a keyword-only fallback filled from explicit
    // call sites when every tensor witness is absent.
    if !receiver {
        let fallback_sizes = codegen.fallback_size_params(def_id);
        if !fallback_sizes.is_empty() {
            if !first {
                writer.write(", ");
            }
            writer.write("*");
            first = false;
            for fallback in fallback_sizes {
                writer.write(", ");
                writer.write(&crate::size_binding::fallback_param_name(
                    codegen,
                    fallback.def_id,
                )?);
                writer.write(": int | None = None");
            }
        }
    }
    // A generic function receives the concrete tensor edge policies its body
    // forwards from the call site; Python has no runtime type argument.
    if func
        .type_params
        .iter()
        .any(radix_hir::HirTypeParam::is_typus)
    {
        if !first {
            writer.write(", ");
        }
        writer.write("**");
        writer.write(crate::expr::EDGE_POLICY_BUNDLE);
    }
    writer.write(")");
    if let Some(ret_ty) = func.ret_ty
        && !matches!(
            codegen.types.get(ret_ty),
            Type::Primitive(Primitive::Never | Primitive::Void)
        )
    {
        let ret = type_to_python(codegen, ret_ty)?;
        writer.write(" -> ");
        match shape {
            FnShape::Lazy => writer.write(&format!(
                "__import__(\"collections.abc\").abc.Iterator[{ret}]"
            )),
            FnShape::AsyncStream => writer.write(&format!(
                "__import__(\"collections.abc\").abc.AsyncIterator[{ret}]"
            )),
            _ => writer.write(&ret),
        }
    }
    writer.writeln(":");
    writer.indent();
    let body_result = if let Some(body) = &func.body {
        write_function_parameters(codegen, func, writer, &mut_boxes)?;
        let bound_sizes = crate::size_binding::write_function_size_bindings(
            codegen, def_id, func, !receiver, writer,
        )?;
        let previous_bound_sizes = codegen.replace_bound_size_params(bound_sizes);
        codegen.set_mut_boxes(
            mut_boxes
                .iter()
                .map(|(boxed, name)| (*boxed, name.clone()))
                .collect(),
        );
        let previous_lane_kernel = codegen.lane_kernel();
        let lane_kernel = if func.is_kernel {
            let mut writable = Vec::new();
            for param in func
                .params
                .iter()
                .filter(|param| param.mode == radix_hir::HirParamMode::Mut)
            {
                if let Type::Tensor(element, shape) =
                    codegen.types.get(crate::arith::peel(codegen, param.ty))
                {
                    let bytes = crate::lane_launch::element_bytes(codegen, *element)
                        .ok_or_else(|| not_yet("kernel", "lane region writable element type"))?;
                    let rank_one = matches!(
                        codegen.types.get_index(*shape),
                        radix_types::IndexExpr::Tuple(axes) if axes.len() == 1
                    );
                    writable.push(crate::lane_launch::LaneWritable {
                        def_id: param.def_id,
                        bytes,
                        element: *element,
                        rank_one,
                    });
                }
            }
            Some(crate::lane_launch::LaneKernel { writable })
        } else {
            None
        };
        codegen.set_lane_kernel(lane_kernel);
        // A failable body recovers failures through its `⇥` channel, so a
        // failed conversion stays a `FaberError` there; a non-failable body
        // cannot recover one, so the conversion raises the trap class.
        let result = codegen.with_err_context(codegen.is_failable(def_id), |codegen| {
            generate_block(codegen, body, writer)
        });
        codegen.replace_bound_size_params(previous_bound_sizes);
        codegen.set_mut_boxes(FxHashMap::default());
        codegen.set_lane_kernel(previous_lane_kernel);
        result
    } else {
        writer.writeln("pass");
        Ok(())
    };
    writer.dedent();
    body_result
}

/// The module-level sentinel a per-call default parameter holds until the
/// body or constructor builds the value.
pub(crate) const FRESH_DEFAULT: &str = "_faber_default";

/// Whether a declared default must be evaluated per call: anything but a
/// written scalar constant builds an object Python would otherwise share
/// between every call or instance.
fn default_needs_fresh_value(default: &radix_hir::HirExpression) -> bool {
    use radix_hir::{HirExpressionKind, HirLiteral, HirUnOp};
    match &default.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::IntText { .. }
            | HirLiteral::BigInt(_)
            | HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. }
            | HirLiteral::String(_)
            | HirLiteral::Ascii(_)
            | HirLiteral::Bytes(_)
            | HirLiteral::Regex(..)
            | HirLiteral::Bool(_)
            | HirLiteral::Nil,
        ) => false,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => default_needs_fresh_value(inner),
        _ => true,
    }
}

/// Whether any parameter or field default in the module is built per call.
pub(crate) fn module_uses_fresh_default(hir: &radix_hir::HirModule) -> bool {
    use radix_hir::HirItemKind;
    let func_uses = |func: &HirFunction| {
        func.params
            .iter()
            .filter_map(|param| param.default.as_ref())
            .any(default_needs_fresh_value)
    };
    hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(func) => func_uses(func),
        HirItemKind::Struct(strukt) => {
            strukt
                .fields
                .iter()
                .filter(|field| !field.is_static() && !field.sponte)
                .filter_map(|field| field.init.as_ref())
                .any(default_needs_fresh_value)
                || strukt.methods.iter().any(|method| func_uses(&method.func))
        }
        _ => false,
    })
}

/// The PEP 695 parameter list `[T, U]` of a generic `def` or `class`. Python
/// erases the arguments at run time, so only the names are emitted; a
/// compile-time size parameter has no Python spelling and is erased (every
/// use that needs its value refuses by name on its own).
fn write_type_params(
    codegen: &PythonCodegen<'_>,
    params: &[radix_hir::HirTypeParam],
    writer: &mut CodeWriter,
) {
    let names: Vec<String> = params
        .iter()
        .filter(|param| param.is_typus())
        .map(|param| codegen.resolve_ident(param.name))
        .collect();
    if !names.is_empty() {
        writer.write(&format!("[{}]", names.join(", ")));
    }
}

fn write_param(
    codegen: &PythonCodegen<'_>,
    param: &HirParam,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(codegen.resolve_def(param.def_id)?);
    writer.write(": ");
    if param.optional {
        writer.write(&type_to_python(codegen, param.ty)?);
        if !matches!(codegen.types.get(param.ty), Type::Option(_)) {
            writer.write(" | None");
        }
        writer.write(" = ");
        if let Some(default) = &param.default {
            if default_needs_fresh_value(default) {
                writer.write(FRESH_DEFAULT);
            } else {
                crate::expr::generate_expr(codegen, default, writer)?;
            }
        } else {
            writer.write("None");
        }
    } else {
        writer.write(&type_to_python(codegen, param.ty)?);
    }
    Ok(())
}

/// Emit variant classes plus a union alias from a HIR enum.
///
/// Each variant becomes a class whose `__init__` prepends `@ commune` fields
/// so every payload carries the shared contract. Member access `e.message`
/// then reads the attribute directly.
///
/// # Errors
///
/// Returns [`CodegenError`] when a field type is outside the frozen floor.
pub fn generate_enum(
    codegen: &PythonCodegen<'_>,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut variant_names = Vec::with_capacity(enum_item.variants.len());
    for variant in &enum_item.variants {
        // The class carries the target name: a variant that collides with
        // another module-level name (a same-named variant of a different
        // union, or a same-named struct) is mangled apart by the name
        // catalog, and every reference site already spells the mangled name.
        let name = match codegen.resolve_def(variant.def_id) {
            Ok(resolved) => resolved.to_owned(),
            Err(_) => codegen.resolve_ident(variant.name),
        };
        variant_names.push(name.clone());
        let fields: Vec<_> = enum_item
            .commune_fields
            .iter()
            .chain(variant.fields.iter())
            .collect();
        writer.write("class ");
        writer.write(&name);
        write_type_params(codegen, &enum_item.type_params, writer);
        // A payload-free member is also used as a class-valued constant
        // (`Color.Red`), so its class object prints like an instance does.
        if fields.is_empty() {
            writer.write("(metaclass=__FaberUnit)");
        }
        writer.writeln(":");
        writer.indent();
        writer.write("def __init__(self");
        for field in &fields {
            writer.write(", ");
            writer.write(&codegen.resolve_ident(field.name));
            writer.write(": ");
            writer.write(&type_to_python(codegen, field.ty)?);
        }
        writer.writeln(") -> None:");
        writer.indent();
        if fields.is_empty() {
            writer.writeln("pass");
        } else {
            for field in &fields {
                writer.write("self.");
                writer.write(&codegen.resolve_ident(field.name));
                writer.write(" = ");
                writer.write(&codegen.resolve_ident(field.name));
                writer.newline();
            }
        }
        writer.dedent();
        if !fields.is_empty() {
            writer.writeln("def __eq__(self, other: object) -> bool:");
            writer.indent();
            writer.write("return type(self) is type(other) and ");
            for (index, field) in fields.iter().enumerate() {
                if index > 0 {
                    writer.write(" and ");
                }
                let field_name = codegen.resolve_ident(field.name);
                writer.write(&format!("self.{field_name} == other.{field_name}"));
            }
            writer.newline();
            writer.dedent();
            writer.writeln("def __hash__(self) -> int:");
            writer.indent();
            writer.write("return hash((type(self)");
            for field in &fields {
                writer.write(&format!(", self.{}", codegen.resolve_ident(field.name)));
            }
            writer.writeln("))");
            writer.dedent();
        }
        writer.dedent();
        // D2.8: a variant prints qualified, `Node.Variant { x = 1 }` — under
        // its source name, never the mangled class name.
        let field_names: Vec<String> = fields
            .iter()
            .map(|field| codegen.resolve_ident(field.name))
            .collect();
        let shown = format!(
            "{}.{}",
            codegen.resolve_ident(enum_item.name),
            codegen.resolve_symbol(variant.name)
        );
        let hints: Vec<Option<String>> = fields
            .iter()
            .map(|field| crate::show::display_hint(codegen, field.ty))
            .collect();
        let labels: Vec<String> = fields
            .iter()
            .map(|field| codegen.resolve_symbol(field.name).to_owned())
            .collect();
        crate::show::write_class_repr(
            writer,
            &name,
            &shown,
            &field_names,
            &labels,
            &hints,
            fields.is_empty(),
        );
        writer.newline();
    }
    let alias = codegen.resolve_ident(enum_item.name);
    let params: Vec<String> = enum_item
        .type_params
        .iter()
        .filter(|param| param.is_typus())
        .map(|param| codegen.resolve_ident(param.name))
        .collect();
    if params.is_empty() {
        writer.write(&alias);
        writer.write(" = ");
        if variant_names.is_empty() {
            writer.writeln("object");
        } else {
            writer.writeln(&variant_names.join(" | "));
        }
        return Ok(());
    }
    // A generic union is a PEP 695 alias so `Name[int]` subscripts lazily.
    let applied: Vec<String> = variant_names
        .iter()
        .map(|variant| format!("{variant}[{}]", params.join(", ")))
        .collect();
    writer.write(&format!("type {alias}"));
    write_type_params(codegen, &enum_item.type_params, writer);
    writer.write(" = ");
    writer.writeln(&if applied.is_empty() {
        "object".to_owned()
    } else {
        applied.join(" | ")
    });
    Ok(())
}

/// Emit a contract as a structural `Protocol`: a class that declares each
/// required method signature. Python checks no conformance, so a type that
/// `implet`s it needs nothing further; the signatures document the contract.
///
/// # Errors
///
/// Returns [`CodegenError`] when a signature uses a type with no Python spelling.
pub fn generate_interface(
    codegen: &PythonCodegen<'_>,
    interface: &radix_hir::HirInterface,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("class ");
    writer.write(&codegen.resolve_ident(interface.name));
    write_type_params(codegen, &interface.type_params, writer);
    writer.writeln("(__import__(\"typing\").Protocol):");
    writer.indent();
    if interface.methods.is_empty() {
        writer.writeln("pass");
    }
    for method in &interface.methods {
        if method.posture.is_async() || method.posture.is_stream() {
            return Err(not_yet("interface", "async or stream contract method"));
        }
        writer.write("def ");
        writer.write(&codegen.resolve_ident(method.name));
        writer.write("(self");
        for param in &method.params {
            writer.write(", ");
            write_param(codegen, param, writer)?;
        }
        writer.write(")");
        if let Some(ret_ty) = method.ret_ty
            && !matches!(
                codegen.types.get(ret_ty),
                Type::Primitive(Primitive::Never | Primitive::Void)
            )
        {
            writer.write(" -> ");
            writer.write(&type_to_python(codegen, ret_ty)?);
        }
        writer.writeln(": ...");
    }
    writer.dedent();
    Ok(())
}

/// Emit a class from a HIR struct.
///
/// # Errors
///
/// Returns [`CodegenError`] when the struct is outside the frozen floor.
pub fn generate_struct(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The class carries the target name, so a struct whose name collides
    // with another module-level name (a variant class, another struct in a
    // different scope) is mangled apart from its references.
    let name = match codegen.resolve_def(def_id) {
        Ok(resolved) => resolved.to_owned(),
        Err(_) => codegen.resolve_ident(strukt.name),
    };
    writer.write("class ");
    writer.write(&name);
    write_type_params(codegen, &strukt.type_params, writer);
    writer.writeln(":");
    writer.indent();
    codegen.set_receiver_struct(Some(def_id));
    let result = write_struct_body(codegen, strukt, writer);
    codegen.set_receiver_struct(None);
    writer.dedent();
    result?;
    // D2.8: `print` shows the construction literal, declaration order.
    let shown_fields: Vec<_> = strukt
        .fields
        .iter()
        .filter(|field| !field.is_static())
        .collect();
    let fields: Vec<String> = shown_fields
        .iter()
        .map(|field| codegen.resolve_ident(field.name))
        .collect();
    let hints: Vec<Option<String>> = shown_fields
        .iter()
        .map(|field| crate::show::display_hint(codegen, field.ty))
        .collect();
    let labels: Vec<String> = shown_fields
        .iter()
        .map(|field| codegen.resolve_symbol(field.name).to_owned())
        .collect();
    crate::show::write_class_repr(writer, &name, &name, &fields, &labels, &hints, false);
    Ok(())
}

fn write_struct_body(
    codegen: &PythonCodegen<'_>,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let instance_fields: Vec<_> = strukt
        .fields
        .iter()
        .filter(|field| !field.is_static())
        .collect();
    for field in &strukt.fields {
        if field.is_static() {
            if let Some(init) = &field.init {
                writer.write(&codegen.resolve_ident(field.name));
                writer.write(" = ");
                crate::expr::generate_expr(codegen, init, writer)?;
                writer.newline();
            } else {
                return Err(not_yet("static_field", "static field without initializer"));
            }
        }
    }
    // Python requires a parameter without a default to precede one with a
    // default, but Faber lets an `optional` or defaulted field stand before a
    // mandatory one. Construction is always by keyword, so the signature is
    // reordered mandatory-first (declaration order within each group) and the
    // body still assigns in declaration order.
    let defaulted = |field: &&HirField| field.sponte || field.init.is_some();
    let mut param_fields: Vec<&HirField> = instance_fields
        .iter()
        .copied()
        .filter(|f| !defaulted(f))
        .collect();
    param_fields.extend(instance_fields.iter().copied().filter(defaulted));
    writer.write("def __init__(self");
    for field in &param_fields {
        writer.write(", ");
        writer.write(&codegen.resolve_ident(field.name));
        writer.write(": ");
        if field.sponte {
            writer.write(&type_to_python(codegen, field.ty)?);
            if !matches!(codegen.types.get(field.ty), Type::Option(_)) {
                writer.write(" | None");
            }
            writer.write(" = None");
        } else {
            writer.write(&type_to_python(codegen, field.ty)?);
            if let Some(init) = field.init.as_ref() {
                writer.write(" = ");
                if default_needs_fresh_value(init) {
                    writer.write(FRESH_DEFAULT);
                } else {
                    crate::expr::generate_expr(codegen, init, writer)?;
                }
            }
        }
    }
    writer.writeln(") -> None:");
    writer.indent();
    if instance_fields.is_empty() {
        writer.writeln("pass");
    } else {
        for field in &instance_fields {
            let name = codegen.resolve_ident(field.name);
            if let Some(init) = field
                .init
                .as_ref()
                .filter(|init| !field.sponte && default_needs_fresh_value(init))
            {
                writer.writeln(&format!("if {name} is {FRESH_DEFAULT}:"));
                writer.indent();
                writer.write(&format!("{name} = "));
                let result = crate::expr::generate_expr(codegen, init, writer);
                writer.newline();
                writer.dedent();
                result?;
            }
            writer.write("self.");
            writer.write(&name);
            writer.write(" = ");
            writer.write(&name);
            writer.newline();
        }
    }
    writer.dedent();
    for method in &strukt.methods {
        generate_function(codegen, method.def_id, &method.func, writer, true)?;
    }
    Ok(())
}

/// Emit a module-level constant.
///
/// # Errors
///
/// Returns [`CodegenError`] when the initializer cannot be emitted.
pub fn generate_const(
    codegen: &PythonCodegen<'_>,
    constant: &HirConst,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if constant.is_await {
        return Err(not_yet("const_await", "awaited constant"));
    }
    writer.write(&codegen.resolve_ident(constant.name));
    writer.write(" = ");
    crate::expr::generate_expr(codegen, &constant.value, writer)?;
    writer.newline();
    Ok(())
}

/// Emit a Python import from the resolved module path. Namespace imports use
/// Python's `import module as name` form; selective imports use
/// `from module import name`.
///
/// # Errors
///
/// Returns [`CodegenError`] when the path cannot be represented as a Python
/// module path or the import has no named items.
pub fn generate_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.target.is_some() {
        return generate_target_import(codegen, import, writer);
    }
    let path = codegen.resolve_symbol(import.path);
    // Resolved Norma console namespace imports (both authored `import from
    // "norma:console"` and the compiler-created deprecated-I/O binding) lower
    // onto Python's local `sys` streams instead of importing `norma.console`.
    if crate::console::is_replaced_import(codegen, import) {
        crate::console::write_import(codegen, import, writer);
        return Ok(());
    }
    // The Python target uses the host's arbitrary-precision integer and JSON
    // implementations for the public Norma JSON wire facade. This is a small
    // self-contained bridge, so a single-file program needs no separately
    // installed Norma Python package.
    if path == "norma:json" && codegen.package_import_module(path).is_none() {
        return generate_norma_json_import(codegen, import, writer);
    }
    // The native tensor bridge has a Python list carrier for rank-one tensor
    // values. Emit that small supported surface locally instead of requiring a
    // separately installed `norma` Python package for a single-file corpus
    // program. Other provider modules retain their normal package import.
    if path == "norma:tensor" && !import.selective && codegen.package_import_module(path).is_none()
    {
        return generate_norma_tensor_import(codegen, import, writer);
    }
    // The ordering contract is type-level: a conforming class emits its own
    // `compare`, and generic bounds are erased. Single-file output therefore
    // supplies the protocol locally instead of requiring the Norma package.
    if path == "norma:order" && codegen.package_import_module(path).is_none() {
        return generate_norma_order_import(codegen, import, writer);
    }
    // Single-file Python output has no assembled Norma package on sys.path.
    // Python's hashlib produces the same SHA-2 digest bytes as the analyzed
    // module a package build imports, so the digest corpus exemplars run
    // self-contained and agree with the other targets.
    if path == "norma:crypto" && codegen.package_import_module(path).is_none() {
        return generate_norma_crypto_import(codegen, import, writer);
    }
    // Package assembly spells a sibling import from the target unit's
    // analyzed identity (the emitted file stem, dotted); the textual path
    // transform is the single-file fallback.
    let module = match codegen.package_import_module(path) {
        Some(module) => module.to_owned(),
        None => python_module_from_import_path(path)?,
    };
    if import.items.is_empty() {
        return Err(import_identity_missing("import has no named items"));
    }
    if !import.selective {
        for item in &import.items {
            writer.write("import ");
            writer.write(&module);
            writer.write(" as ");
            writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
            writer.newline();
        }
        return Ok(());
    }
    writer.write("from ");
    writer.write(&module);
    writer.write(" import ");
    for (idx, item) in import.items.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.resolve_ident(item.name));
        if let Some(alias) = item.alias {
            writer.write(" as ");
            writer.write(&codegen.resolve_ident(alias));
        }
    }
    writer.newline();
    Ok(())
}

/// Emit a self-contained Python bridge for Norma's JSON wire facade. Python's
/// JSON parser retains arbitrary-precision integers, while an object-pairs
/// hook preserves duplicate keys long enough to reject them as Norma does.
fn generate_norma_json_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.items.is_empty() {
        return Err(import_identity_missing("import has no named items"));
    }
    // The bridge's parse failures stay native `ValueError`s, not `FaberTrap`s:
    // the runner recovers a JSON parse failure into the error channel, and
    // `try_parse` (below) catches the native types to answer `None`. No clause
    // here names a Faber trap.
    for line in [
        "import json as _faber_norma_json_stdlib",
        "import sys as _faber_norma_json_sys",
        "if hasattr(_faber_norma_json_sys, 'set_int_max_str_digits'):",
        "    _faber_norma_json_sys.set_int_max_str_digits(0)",
        "",
        "def _faber_norma_json_object(pairs):",
        "    result = {}",
        "    for key, value in pairs:",
        "        if key in result:",
        "            raise ValueError(\"duplicate JSON object key: \" + key)",
        "        result[key] = value",
        "    return result",
        "",
        "class _FaberNormaJson:",
        "    @staticmethod",
        "    def parse(wire):",
        "        document = _faber_norma_json_stdlib.loads(wire, object_pairs_hook=_faber_norma_json_object)",
        "        if not isinstance(document, dict):",
        "            raise ValueError(\"JSON root must be an object\")",
        "        return document",
        "    @staticmethod",
        "    def stringify(document):",
        "        return _faber_norma_json_stdlib.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(\",\", \":\"))",
        "    @staticmethod",
        "    def try_parse(wire):",
        "        try:",
        "            return _FaberNormaJson.parse(wire)",
        "        except (TypeError, ValueError, RecursionError):",
        "            return None",
        "",
    ] {
        writer.writeln(line);
    }
    if import.selective {
        for item in &import.items {
            writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
            writer.write(" = _FaberNormaJson.");
            writer.write(codegen.resolve_symbol(item.name));
            writer.newline();
        }
    } else {
        for item in &import.items {
            writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
            writer.writeln(" = _FaberNormaJson");
        }
    }
    writer.newline();
    Ok(())
}

/// Emit the single-file Python floor of `norma:order`: the `Orderable`
/// protocol its importers annotate against. A conforming class emits its own
/// `compare`, and comparison glyphs lower directly, so no runtime dispatch is
/// needed. Package assembly imports its actual compiled module instead.
fn generate_norma_order_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.items.is_empty() {
        return Err(import_identity_missing("import has no named items"));
    }
    for line in [
        "import typing as _faber_norma_order_typing",
        "",
        "class _FaberNormaOrder[T](_faber_norma_order_typing.Protocol):",
        "    def compare(self, other: T) -> int: ...",
        "",
    ] {
        writer.writeln(line);
    }
    for item in &import.items {
        writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
        writer.write(" = _FaberNormaOrder");
        writer.newline();
    }
    writer.newline();
    Ok(())
}

/// Emit the single-file Python floor of `norma:crypto` used by the digest
/// corpus exemplars. The rows mirror the analyzed module's specialized
/// `digest<via Alg ∈ DigestAlg>` bodies (`digest__sha256`, `digest__sha384`,
/// `digest__sha512`), checking the 64 MiB boundary before invoking `hashlib`.
/// Package assembly imports its actual compiled module instead.
fn generate_norma_crypto_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.items.is_empty() {
        return Err(import_identity_missing("import has no named items"));
    }
    for line in [
        "import hashlib as _faber_norma_crypto_hashlib",
        "",
        "class _FaberNormaCrypto:",
        "    @staticmethod",
        "    def _check_len(data):",
        "        if len(data) > 67108864:",
        "            raise FaberError(\"norma:crypto.digest: input exceeds 67108864-byte limit\")",
        "    @staticmethod",
        "    def digest__sha256(data):",
        "        _FaberNormaCrypto._check_len(data)",
        "        return list(_faber_norma_crypto_hashlib.sha256(bytes(data)).digest())",
        "    @staticmethod",
        "    def digest__sha384(data):",
        "        _FaberNormaCrypto._check_len(data)",
        "        return list(_faber_norma_crypto_hashlib.sha384(bytes(data)).digest())",
        "    @staticmethod",
        "    def digest__sha512(data):",
        "        _FaberNormaCrypto._check_len(data)",
        "        return list(_faber_norma_crypto_hashlib.sha512(bytes(data)).digest())",
        "",
    ] {
        writer.writeln(line);
    }
    if import.selective {
        for item in &import.items {
            writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
            writer.write(" = _FaberNormaCrypto.");
            writer.write(codegen.resolve_symbol(item.name));
            writer.newline();
        }
    } else {
        for item in &import.items {
            writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
            writer.writeln(" = _FaberNormaCrypto");
        }
    }
    writer.newline();
    Ok(())
}

/// Emit the Python floor of the public `norma:tensor` bridge. Rank-one tensor
/// values are lists in this backend; flatten and reduction preserve that
/// carrier, and `construct` snapshots its input after checking the requested
/// element count. A shaped runtime tensor also supplies its own flattening/data
/// methods, so the two read operations work for the runtime carrier without
/// importing an external package.
fn generate_norma_tensor_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.items.is_empty() {
        return Err(import_identity_missing("import has no named items"));
    }
    for line in [
        "class _FaberNormaTensor:",
        "    @staticmethod",
        "    def construct(values, expected_size):",
        "        copied = list(values)",
        "        if len(copied) != expected_size:",
        "            raise FaberError(\"tensor construction element count does not match shape\")",
        "        return copied",
        "    @staticmethod",
        "    def flatten(value):",
        "        return value.flatten() if hasattr(value, \"flatten\") else list(value)",
        "    @staticmethod",
        "    def sum(value):",
        "        return sum(value.data if hasattr(value, \"data\") else value)",
        "",
    ] {
        writer.writeln(line);
    }
    for item in &import.items {
        writer.write(&codegen.resolve_ident(item.alias.unwrap_or(item.name)));
        writer.write(" = _FaberNormaTensor");
        writer.newline();
    }
    writer.newline();
    Ok(())
}

/// Emit a target-native import (`import python \"math\" m`) in Python's own
/// form, with the specifier copied verbatim.
///
/// The binding shape picks the form: a namespace binding (`m`, `* as m`) is
/// `import math as m`; a selection (`const sqrt, pi as p`) or a renamed
/// single name is `from math import sqrt, pi as p`.
fn generate_target_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let module = codegen.resolve_symbol(import.path);
    if !is_python_module_specifier(module) {
        return Err(import_identity_missing(format!(
            "`{module}` is not a Python module specifier"
        )));
    }
    if import.items.is_empty() {
        return Err(import_identity_missing("target import has no bindings"));
    }
    let namespace_binding = !import.selective
        && import
            .items
            .iter()
            .all(|item| item.alias.is_none_or(|alias| alias == item.name));
    if namespace_binding {
        for item in &import.items {
            writer.write("import ");
            writer.write(module);
            writer.write(" as ");
            writer.write(codegen.resolve_def(item.def_id)?);
            writer.newline();
        }
        return Ok(());
    }
    writer.write("from ");
    writer.write(module);
    writer.write(" import ");
    for (idx, item) in import.items.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(item.name));
        writer.write(" as ");
        writer.write(codegen.resolve_def(item.def_id)?);
    }
    writer.newline();
    Ok(())
}

/// A Python module specifier: a dotted name, optionally with leading dots for
/// a relative import. Anything else would not be an import statement.
fn is_python_module_specifier(spec: &str) -> bool {
    let rest = spec.trim_start_matches('.');
    !rest.is_empty()
        && rest.split('.').all(|part| {
            let mut chars = part.chars();
            chars
                .next()
                .is_some_and(|first| first.is_alphabetic() || first == '_')
                && chars.all(|c| c.is_alphanumeric() || c == '_')
        })
}

fn python_module_from_import_path(path: &str) -> Result<String, CodegenError> {
    let trimmed = if let Some((provider, module)) = path.split_once(':') {
        if provider.is_empty() || module.is_empty() || module.contains(':') {
            return Err(import_identity_missing(format!(
                "malformed library path `{path}`"
            )));
        }
        format!("{provider}.{module}")
    } else {
        path.trim_start_matches("./")
            .trim_start_matches('/')
            .trim_end_matches(".fab")
            .trim_end_matches(".py")
            .to_owned()
    };
    if trimmed.is_empty() {
        return Err(import_identity_missing("empty import path"));
    }
    let module = trimmed.replace(['/', '\\'], ".");
    if module.split('.').any(str::is_empty) {
        return Err(import_identity_missing(format!("malformed path `{path}`")));
    }
    // Python import statements place every dotted segment in identifier
    // position, so sanitize each segment before emitting either form; the
    // spelling also escapes a standard-library top-level name.
    let segments = module
        .split('.')
        .map(sanitize_python_identifier)
        .collect::<Vec<_>>();
    Ok(crate::names::python_module_spelling(&segments))
}

/// The `creo` post-construction hook wrapper: run the hook, then yield the
/// constructed value, so a construction stays one expression.
pub(crate) fn write_creo_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_creo(value):",
        "    value.creo()",
        "    return value",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

/// Initialize mutable-reference, fresh-default and copy parameters at entry.
fn write_function_parameters(
    codegen: &PythonCodegen<'_>,
    func: &HirFunction,
    writer: &mut CodeWriter,
    mut_boxes: &std::collections::HashMap<radix_hir::DefId, String>,
) -> Result<(), CodegenError> {
    for param in &func.params {
        if let Some(box_name) = mut_boxes.get(&param.def_id) {
            let name = codegen.resolve_def(param.def_id)?;
            writer.writeln(&format!("{name} = {box_name}[0]"));
        }
    }
    // `copy` parameters (D-6): the body sees a deep duplicate taken at
    // entry, so the caller's value is never shared.
    for param in &func.params {
        if let Some(default) = param
            .default
            .as_ref()
            .filter(|d| default_needs_fresh_value(d))
        {
            // A default that builds an object is evaluated per call, not
            // once at definition (Python shares a mutable default).
            let name = codegen.resolve_def(param.def_id)?;
            writer.writeln(&format!("if {name} is {FRESH_DEFAULT}:"));
            writer.indent();
            writer.write(&format!("{name} = "));
            let result = crate::expr::generate_expr(codegen, default, writer);
            writer.newline();
            writer.dedent();
            result?;
        }
        if codegen.types.is_copy_view(param.ty) {
            let name = codegen.resolve_def(param.def_id)?;
            writer.writeln(&format!("{name} = {DEEP_COPY}({name})"));
        }
    }
    Ok(())
}
