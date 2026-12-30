//! Swift declaration emission.
//!
//! Owns HIR item → Swift declaration lowering: function, struct, enum,
//! and interface declarations. Type annotations, import emission, and
//! expression-level details belong to sibling modules (`types`, `expr`).
//!
//! E3 lane inventory: unsupported-with-diagnostic for declared enum error
//! conversions; Swift declarations use the untyped `throws` carrier.

use crate::SwiftCodegen;
use crate::expr::generate_expr;
use crate::types::{param_type_to_swift_mode, type_to_swift};
use handroll::FxHashSet;
use radix_codegen_shared::kernel_admission;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirField,
    HirFunction, HirId, HirInterface, HirParam, HirStruct, HirTypeAlias, HirTypeParam,
    HirTypeParamConstraint,
};
use radix_types::{AccessMarker, SemanticMutability, Type, TypeId};

/// Write the `<T, U>` generic-parameter list of a declaration; nothing when it
/// declares no type parameter (size and index parameters are not types).
///
/// A parameter bounded by contracts (`T implements C<T>`) is written
/// `T: C<T>` so the contract's members are callable on `T`. `signature`
/// lists the rendered parameter and result types of a function: Swift
/// rejects a generic parameter that never appears there, so such a
/// parameter is left out. `None` keeps every parameter (types, protocols).
fn write_type_params(
    codegen: &SwiftCodegen<'_>,
    params: &[HirTypeParam],
    signature: Option<&[String]>,
    writer: &mut CodeWriter,
) {
    let rendered: Vec<String> = HirTypeParam::typus_params(params)
        .filter(|param| {
            signature.is_none_or(|types| {
                let name = codegen.resolve_ident(param.name);
                types.iter().any(|ty| mentions_ident(ty, &name))
            })
        })
        .map(|param| {
            let name = codegen.resolve_ident(param.name).into_owned();
            match param_bounds(codegen, param, signature.is_some()) {
                Some(bounds) => format!("{name}: {bounds}"),
                None => name,
            }
        })
        .collect();
    if rendered.is_empty() {
        return;
    }
    writer.write("<");
    writer.write(&rendered.join(", "));
    writer.write(">");
}

/// `C<A>` or `C<A> & D<B>` for a parameter's contract bounds that name a
/// protocol declared in this module; `None` when it has none to spell.
fn param_bounds(codegen: &SwiftCodegen<'_>, param: &HirTypeParam, enabled: bool) -> Option<String> {
    if !enabled {
        return None;
    }
    let HirTypeParamConstraint::Implements(bounds) = &param.constraint else {
        return None;
    };
    let rendered = bounds
        .iter()
        .filter(|bound| codegen.is_interface_def(bound.contract))
        .map(|bound| {
            let mut out = codegen.resolve_def(bound.contract).into_owned();
            if !bound.args.is_empty() {
                let args = bound
                    .args
                    .iter()
                    .map(|arg| type_to_swift(codegen, *arg).ok())
                    .collect::<Option<Vec<_>>>()?;
                out.push('<');
                out.push_str(&args.join(", "));
                out.push('>');
            }
            Some(out)
        })
        .collect::<Option<Vec<_>>>()?;
    (!rendered.is_empty()).then(|| rendered.join(" & "))
}

/// Whether `ident` appears in `text` as a whole identifier.
fn mentions_ident(text: &str, ident: &str) -> bool {
    text.match_indices(ident).any(|(start, _)| {
        let before = text[..start].chars().next_back();
        let after = text[start + ident.len()..].chars().next();
        let boundary = |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        boundary(before) && boundary(after)
    })
}

/// Rendered parameter and result types of a function signature.
fn signature_types(
    codegen: &SwiftCodegen<'_>,
    func: &HirFunction,
) -> Result<Vec<String>, CodegenError> {
    let mut types = Vec::new();
    for param in &func.params {
        types.push(param_type_to_swift_mode(
            codegen,
            param.ty,
            matches!(param.mode, radix_hir::HirParamMode::Mut),
        )?);
    }
    if let Some(ret_ty) = func.ret_ty {
        types.push(type_to_swift(codegen, ret_ty)?);
    }
    Ok(types)
}

/// Write the parameter list of a declared callable. Its external labels come
/// from the callable-label catalog, the same metadata used by call sites.
fn write_function_parameters(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    params: &[HirParam],
    omit_labels: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let labels = codegen.callable_labels(def_id);
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        // A genuinely unnamed parameter emits `_ `, matching the call-site
        // label metadata for this same callable. A package member's free
        // functions carry no external labels: sibling calls reach them
        // through their namespace, where the call site has no signature
        // metadata for the callee.
        let unlabeled = omit_labels
            || labels
                .and_then(|labels| labels.get(idx))
                .is_some_and(Option::is_none);
        write_function_parameter(codegen, param, unlabeled, writer)?;
    }
    Ok(())
}

/// Write one Swift parameter in the two-name form: the external label then
/// the binding.
///
/// The label keeps the original source spelling and is written without
/// backticks (argument labels may be keywords); an unnamed slot writes
/// Swift's `_` external name instead. A name-hole omits its local name too
/// and emits the wildcard parameter form `_: Type`; ordinary bindings use
/// [`SwiftCodegen::resolve_def`] for their `p_<name>` spelling.
fn write_function_parameter(
    codegen: &SwiftCodegen<'_>,
    param: &HirParam,
    unlabeled: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_name_hole = codegen.resolve_symbol(param.name) == "?";
    if is_name_hole
        && crate::nominal_size::applied_fields(codegen, param.ty)
            .next()
            .is_none()
    {
        writer.write("_: ");
    } else {
        if unlabeled || is_name_hole {
            writer.write("_ ");
        } else {
            writer.write(codegen.resolve_symbol(param.name));
            writer.write(" ");
        }
        if codegen.boxed_inout_rebind_params.contains(&param.def_id) {
            codegen.uses_ref_box.set(true);
            writer.write(&super::stmt::shared_collection_box_name(
                &codegen.resolve_def(param.def_id),
            ));
            writer.write(": inout FaberRef<");
            let (_, payload) = codegen.types.peel_access_marker(param.ty);
            writer.write(&type_to_swift(codegen, payload)?);
            writer.write(">");
            return Ok(());
        }
        if codegen.boxed_value_params.contains(&param.def_id) {
            codegen.uses_ref_box.set(true);
            writer.write(&super::stmt::shared_collection_box_name(
                &codegen.resolve_def(param.def_id),
            ));
            writer.write(": FaberRef<");
            let (_, payload) = codegen.types.peel_access_marker(param.ty);
            writer.write(&type_to_swift(codegen, payload)?);
            writer.write(">");
            return Ok(());
        }
        if codegen.boxed_collection_locals.contains(&param.def_id) {
            writer.write(&format!("_fabparam_{}", codegen.resolve_def(param.def_id)));
        } else {
            writer.write(&codegen.resolve_def(param.def_id));
        }
        writer.write(": ");
    }
    writer.write(&param_type_to_swift_mode(
        codegen,
        param.ty,
        matches!(param.mode, radix_hir::HirParamMode::Mut),
    )?);
    if let Some(default) = &param.default {
        writer.write(" = ");
        crate::expr::bounded_string::write_typed_value(codegen, default, Some(param.ty), writer)?;
    } else if param.sponte {
        // A `sponte` slot may be omitted: the Swift parameter is optional
        // and defaults to nil, so an optional argument fits the slot.
        writer.write("? = nil");
    }
    Ok(())
}

/// The class-holding cell behind a parameter whose declared type carries an
/// access marker that requires a fresh deep copy on entry: `copy`/`own` over a
/// genus carrier (`func f(copy Counter c)`), or `copy` over any container
/// holding class instances (`func f(copy list<Counter> xs)`). Boxed collection
/// parameters handle their own entry copy inside [`boxed_param_prelude`].
fn copied_value_param(codegen: &SwiftCodegen<'_>, param: &HirParam) -> Option<TypeId> {
    if codegen.boxed_collection_locals.contains(&param.def_id) {
        return None;
    }
    let mut bare = param.ty;
    while let Type::Alias(_, inner) = codegen.types.get(bare) {
        bare = *inner;
    }
    let Type::Ref(marker, inner) = codegen.types.get(bare) else {
        return None;
    };
    let needs_copy = match marker {
        SemanticMutability::Copy => {
            crate::stmt::is_genus_carrier(codegen, *inner)
                || crate::expr::collection::type_holds_class_instance(codegen, *inner, 0)
        }
        SemanticMutability::Own => crate::stmt::is_genus_carrier(codegen, *inner),
        SemanticMutability::Immutable | SemanticMutability::Mutable => false,
    };
    needs_copy.then_some(*inner)
}

/// `var NAME = <fresh copy>` for every genus or class-holding container
/// parameter of `func` that must be deep-copied on entry, in parameter order.
/// The initializer rebuilds the parameter's value through the value-side `copy`
/// marker, which shadows the parameter binding in Swift. Shared by free
/// functions and class methods.
///
/// WHY: `Result` matches the surrounding declaration helpers, so both call
/// sites `?` a single prologue builder even when it cannot fail today.
#[allow(clippy::unnecessary_wraps)]
fn param_copy_prologue(
    codegen: &SwiftCodegen<'_>,
    func: &HirFunction,
) -> Result<Vec<(String, HirExpression)>, CodegenError> {
    let prologue: Vec<(String, HirExpression)> = func
        .params
        .iter()
        .filter_map(|param| {
            let inner = copied_value_param(codegen, param)?;
            let name = codegen.resolve_def(param.def_id).into_owned();
            let source = HirExpression {
                id: HirId(u32::MAX),
                kind: HirExpressionKind::Path(param.def_id),
                ty: Some(inner),
                span: param.span,
            };
            let init = HirExpression {
                id: HirId(u32::MAX),
                kind: HirExpressionKind::Marked {
                    marker: HirArgMarker::Copy,
                    expr: Box::new(source),
                },
                ty: Some(inner),
                span: param.span,
            };
            Some((name, init))
        })
        .collect();
    Ok(prologue)
}

/// `var NAME = NAME` for every `own`/`copy` collection parameter of `func`
/// not already rebuilt by [`param_copy_prologue`], in parameter order.
///
/// A Swift function parameter is an immutable binding, so a body that mutates
/// a list/map/set parameter through a mutating member or an element store does
/// not compile. Re-declaring the parameter binding as a `var` inside the body
/// shadows the immutable parameter with a writable carrier. The carrier name
/// comes from [`SwiftCodegen::resolve_def`], the same `p_<name>` binding the
/// signature and the body's paths use. `ref`/`immutable`
/// and unmarked parameters keep the read-only binding; a genus or class-holding
/// `copy` parameter takes the [`param_copy_prologue`] carrier instead.
fn writable_param_prelude(codegen: &SwiftCodegen<'_>, func: &HirFunction) -> Vec<String> {
    let repointed = func
        .body
        .as_ref()
        .map(|body| repointed_params(func, body))
        .unwrap_or_default();
    func.params
        .iter()
        .filter_map(|param| {
            if codegen.boxed_collection_locals.contains(&param.def_id)
                || copied_value_param(codegen, param).is_some()
            {
                return None;
            }
            let (marker, payload) = codegen.types.peel_access_marker(param.ty);
            if matches!(param.mode, radix_hir::HirParamMode::Mut)
                || matches!(marker, Some(AccessMarker::Mut))
            {
                // `inout` is itself the writable place; shadowing it would
                // sever writes from the caller's storage.
                return None;
            }
            if !matches!(marker, Some(AccessMarker::Own | AccessMarker::Copy)) {
                // A bare or `ref` parameter name may be re-pointed at another
                // value; Swift parameters are constants, so shadow the name
                // with a writable binding. A genus parameter taken by
                // `copy`/`own` already gets one from the copy prologue.
                if repointed.contains(&param.def_id) {
                    let name = codegen.resolve_def(param.def_id);
                    return Some(format!("var {name} = {name}"));
                }
                return None;
            }
            if !crate::stmt::is_value_collection(codegen, payload) {
                return None;
            }
            let name = codegen.resolve_def(param.def_id);
            Some(format!("var {name} = {name}"))
        })
        .collect()
}

/// Parameters whose own name is the target of an assignment in `body`: the
/// bare-parameter re-point (`p ← q`), never a write through the parameter.
fn repointed_params(func: &HirFunction, body: &HirBlock) -> FxHashSet<DefId> {
    struct Finder<'a> {
        params: FxHashSet<DefId>,
        found: &'a mut FxHashSet<DefId>,
    }
    impl HirVisitor for Finder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, _) = &expr.kind
                && let HirExpressionKind::Path(def_id) = &target.kind
                && self.params.contains(def_id)
            {
                self.found.insert(*def_id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut found = FxHashSet::default();
    let mut finder = Finder {
        params: func.params.iter().map(|param| param.def_id).collect(),
        found: &mut found,
    };
    finder.visit_block(body);
    found
}

/// Construct a target-specific unsupported-shape diagnostic.
/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
fn impossible(issue: &'static str, reason: &'static str) -> CodegenError {
    CodegenError::impossible(reason, vec![DiagnosticArg::new("issue", issue)])
}

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str, reason: &'static str) -> CodegenError {
    CodegenError::not_yet(reason, vec![DiagnosticArg::new("issue", issue)])
}

/// Swift's synchronous iterator protocol cannot model asynchronous pulls.
/// Also reject `inout` captures: a lazy producer outlives the call frame that
/// owns an `inout` parameter.
fn validate_generator_support(func: &HirFunction) -> Result<(), CodegenError> {
    if !func.is_generator {
        return Ok(());
    }
    if func.is_async {
        return Err(not_yet(
            "swift_async_generator_unsupported",
            "Swift async generators are unsupported; AsyncStream is not a lazy synchronous iterator",
        ));
    }
    if func
        .params
        .iter()
        .any(|param| matches!(param.mode, radix_hir::HirParamMode::Mut))
    {
        // target: Swift cannot capture an inout parameter in a lazy generator
        return Err(impossible(
            "swift_generator_inout_unsupported",
            "a lazy Swift generator cannot capture an inout parameter",
        ));
    }
    Ok(())
}

/// Emit a callable result type, replacing a generator's element result with
/// the lazy sequence carrier returned by the Swift adapter. A failable
/// generator uses the throwing carrier, whose pull rethrows the producer's
/// error at the point the stream fails.
fn write_callable_result_type(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if func.is_generator {
        let item = func
            .ret_ty
            .map(|ty| type_to_swift(codegen, ty))
            .transpose()?
            .unwrap_or_else(|| "Void".to_owned());
        writer.write(if codegen.is_failable_def(def_id) {
            " -> FaberSyncThrowingGenerator<"
        } else {
            " -> FaberSyncGenerator<"
        });
        writer.write(&item);
        writer.write(">");
    } else if let Some(ret_ty) = func.ret_ty {
        let ret = type_to_swift(codegen, ret_ty)?;
        if ret != "Void" {
            writer.write(" -> ");
            if codegen.boxed_return_fns.contains(&def_id) {
                codegen.uses_ref_box.set(true);
                writer.write("FaberRef<");
                writer.write(&ret);
                writer.write(">");
            } else {
                writer.write(&ret);
            }
        }
    }
    Ok(())
}

/// Emit a regular callable body or a lazy synchronous producer closure.
///
/// `return_only_abi` is set only for a free function that emitted trailing
/// `Int` parameters for its return-only size parameters, so the matching
/// `let <name> = p_<name>` witnesses are bound here too.
fn write_callable_body(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    body: &radix_hir::HirBlock,
    return_only_abi: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let prologue = param_copy_prologue(codegen, func)?;
    let mut prelude = boxed_param_prelude(codegen, func)?;
    prelude.extend(writable_param_prelude(codegen, func));
    let shape_bindings = shape_size_binding_lines(codegen, def_id, func, return_only_abi)?;
    let nominal_checks = nominal_parameter_checks(codegen, func, &shape_bindings)?;
    let generator_item = if func.is_generator {
        Some(
            func.ret_ty
                .map(|ty| type_to_swift(codegen, ty))
                .transpose()?
                .unwrap_or_else(|| "Void".to_owned()),
        )
    } else {
        None
    };
    if !shape_bindings.is_empty() {
        codegen.uses_trap_helpers.set(true);
    }
    let witness_names = shape_bindings
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    prelude.extend(shape_bindings.into_iter().map(|(_, line)| line));
    prelude.extend(nominal_checks);
    let was_witness_names = codegen.replace_current_size_witness_names(witness_names);
    let was_failable = codegen.replace_in_failable_fn(codegen.is_failable_def(def_id));
    let was_err_ty = codegen.replace_current_err_ty(codegen.function_err_type(def_id));
    let was_params = codegen.replace_current_function_params(&func.params);
    let was_return_type = codegen.replace_current_return_type(func.ret_ty);
    let was_callable_def = codegen.replace_current_callable_def(Some(def_id));
    let was_kernel = codegen.replace_current_kernel(func.is_kernel.then_some(func.name));
    let result = if func.is_generator {
        let item = generator_item.as_deref().unwrap_or("Void");
        writer.write(if codegen.is_failable_def(def_id) {
            " { return FaberSyncThrowingGenerator<"
        } else {
            " { return FaberSyncGenerator<"
        });
        writer.write(item);
        writer.writeln("> { __faberYield in");
        let was_generator = codegen.replace_in_sync_generator(true);
        let mut emitted = Ok(());
        writer.indented(|writer| {
            for line in &prelude {
                writer.writeln(line);
            }
            for (name, init) in &prologue {
                if emitted.is_err() {
                    return;
                }
                writer.write("var ");
                writer.write(name);
                writer.write(" = ");
                emitted = generate_expr(codegen, init, writer);
                if emitted.is_ok() {
                    writer.newline();
                }
            }
            for stmt in &body.statements {
                if emitted.is_err() {
                    return;
                }
                emitted = super::stmt::generate_stmt(codegen, stmt, writer);
            }
            if emitted.is_ok()
                && let Some(expr) = &body.expr
            {
                emitted = super::expr::generate_slot_expr(codegen, expr, writer);
                if emitted.is_ok() {
                    writer.newline();
                }
            }
        });
        codegen.replace_in_sync_generator(was_generator);
        writer.writeln("} }");
        emitted
    } else {
        writer.write(" ");
        write_block(codegen, body, &prologue, &prelude, writer)
    };
    codegen.restore_current_function_params(was_params);
    codegen.replace_current_return_type(was_return_type);
    codegen.replace_current_callable_def(was_callable_def);
    codegen.restore_current_size_witness_names(was_witness_names);
    codegen.replace_current_kernel(was_kernel);
    codegen.replace_current_err_ty(was_err_ty);
    codegen.replace_in_failable_fn(was_failable);
    result
}

fn boxed_param_prelude(
    codegen: &SwiftCodegen<'_>,
    func: &HirFunction,
) -> Result<Vec<String>, CodegenError> {
    let mut lines = Vec::new();
    for param in &func.params {
        if codegen.boxed_inout_rebind_params.contains(&param.def_id)
            || codegen.boxed_value_params.contains(&param.def_id)
        {
            codegen.uses_ref_box.set(true);
            let name = codegen.resolve_def(param.def_id);
            let box_name = super::stmt::shared_collection_box_name(&name);
            let (_, payload) = codegen.types.peel_access_marker(param.ty);
            let swift_ty = type_to_swift(codegen, payload)?;
            lines.push(format!(
                "var {name}: {swift_ty} {{ get {{ {box_name}.value }} set {{ {box_name}.value = newValue }} }}"
            ));
            continue;
        }
        if !codegen.boxed_collection_locals.contains(&param.def_id) {
            continue;
        }
        codegen.uses_ref_box.set(true);
        let name = codegen.resolve_def(param.def_id);
        let box_name = super::stmt::shared_collection_box_name(&name);
        let param_name = format!("_fabparam_{name}");
        let (marker, payload) = codegen.types.peel_access_marker(param.ty);
        let swift_ty = type_to_swift(codegen, payload)?;
        let box_kw = if codegen.reassigned_boxed_locals.contains(&param.def_id) {
            "var"
        } else {
            "let"
        };
        if matches!(marker, Some(AccessMarker::Copy))
            && crate::expr::collection::type_holds_class_instance(codegen, payload, 0)
        {
            let mut copy_writer = CodeWriter::new();
            crate::expr::collection::write_value_duplicate_expr_str(
                codegen,
                payload,
                &param_name,
                &mut copy_writer,
            )?;
            let copied = copy_writer.finish();
            lines.push(format!(
                "{box_kw} {box_name}: FaberRef<{swift_ty}> = FaberRef({copied})"
            ));
        } else {
            lines.push(format!(
                "{box_kw} {box_name}: FaberRef<{swift_ty}> = FaberRef({param_name})"
            ));
        }
        if matches!(param.mode, radix_hir::HirParamMode::Mut)
            || matches!(marker, Some(AccessMarker::Mut))
        {
            lines.push(format!("defer {{ {param_name} = {box_name}.value }}"));
        }
        lines.push(format!(
            "var {name}: {swift_ty} {{ get {{ {box_name}.value }} set {{ {box_name}.value = newValue }} }}"
        ));
    }
    Ok(lines)
}

fn shape_size_binding_lines(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    return_only_abi: bool,
) -> Result<Vec<(String, String)>, CodegenError> {
    let mut lines = Vec::new();
    for binding in codegen.shape_function_size_bindings(def_id) {
        let Some(param) = codegen.function_size_parameter(def_id, binding.parameter) else {
            return Err(CodegenError::not_yet(
                "Swift function size witness has no generic descriptor".to_owned(),
                Vec::new(),
            ));
        };
        if param.kind != radix_syntax::GenericParamKind::Size {
            return Err(CodegenError::not_yet(
                "Swift function size witness refers to a type parameter".to_owned(),
                Vec::new(),
            ));
        }
        let name = codegen.resolve_ident(param.name).into_owned();
        let (witness, is_opt) = super::shape_boundary::function_witness_optional(
            codegen,
            codegen.types,
            binding.witness,
            &func.params,
        )?;
        let witness_expr = if is_opt {
            let mut candidates = vec![witness];
            for formal in &func.params {
                let mut current = codegen.types.peel_access_marker(formal.ty).1;
                let mut formal_opt = false;
                loop {
                    match codegen.types.get(current) {
                        Type::Alias(_, inner) | Type::Ref(_, inner) => current = *inner,
                        Type::Option(inner) => {
                            formal_opt = true;
                            current = *inner;
                        }
                        Type::Tensor(_, shape)
                        | Type::Matrix(_, shape)
                        | Type::Sparse(_, shape) => {
                            if let radix_types::IndexExpr::Tuple(axes) =
                                codegen.types.get_index(*shape)
                                && let Some(axis) = axes.iter().position(|&ax| {
                                    matches!(
                                        codegen.types.get_index(ax),
                                        radix_types::IndexExpr::Param(p) if *p == param.name
                                    )
                                })
                            {
                                let dot = if formal_opt { "?." } else { "." };
                                let expr = format!(
                                    "{}{dot}shape[{axis}]",
                                    codegen.resolve_def(formal.def_id)
                                );
                                if !candidates.contains(&expr) {
                                    candidates.push(expr);
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
            format!("({} ?? 0)", candidates.join(" ?? "))
        } else {
            witness
        };
        let witness_line = format!("let {name} = {witness_expr}");
        let guard_line = format!(
            "guard {name} >= 0 else {{ faberFail(\"tensor shape scalar is negative\", 70) }}"
        );
        lines.push((name.clone(), witness_line));
        lines.push((name, guard_line));
    }
    for param in &func.type_params {
        if param.kind != radix_syntax::GenericParamKind::Size {
            continue;
        }
        let name = codegen.resolve_ident(param.name).into_owned();
        if lines.iter().any(|(bound, _)| *bound == name) {
            continue;
        }
        if let Some((formal, field)) = func
            .params
            .iter()
            .filter(|formal| !formal.sponte || formal.default.is_some())
            .find_map(|formal| {
                crate::nominal_size::parameter_witness(codegen, formal.ty, param.name)
                    .map(|field| (formal, field))
            })
        {
            let formal = codegen.resolve_def(formal.def_id);
            lines.push((name.clone(), format!("let {name} = {formal}.{field}")));
        }
    }
    if return_only_abi {
        for param in codegen.return_only_size_params(def_id) {
            let name = codegen.resolve_ident(param).into_owned();
            let binding = prefixed_binding_name(BindingKind::Param, &name);
            lines.push((name.clone(), format!("let {name} = {binding}")));
            lines.push((
                name.clone(),
                format!(
                    "guard {name} >= 0 else {{ faberFail(\"tensor shape scalar is negative\", 70) }}"
                ),
            ));
        }
    }
    Ok(lines)
}

/// Verify the sizes carried by erased class arguments. Other arguments can
/// constrain the same size (including a tensor supplying the entry witness),
/// so projecting just the first class argument is not sufficient.
fn nominal_parameter_checks(
    codegen: &SwiftCodegen<'_>,
    func: &HirFunction,
    bindings: &[(String, String)],
) -> Result<Vec<String>, CodegenError> {
    let mut checks = Vec::new();
    for param in &func.params {
        let optional = param.sponte && param.default.is_none();
        for (field, size) in crate::nominal_size::applied_fields(codegen, param.ty) {
            let expected = match codegen.types.get_index(size) {
                radix_types::IndexExpr::Param(name) => {
                    let name = codegen.resolve_ident(*name);
                    if !bindings.iter().any(|(bound, _)| *bound == name) {
                        if optional {
                            // An absent argument cannot bind a size used by no
                            // other parameter. The body cannot use that name.
                            continue;
                        }
                        return Err(crate::nominal_size::unsupported(
                            "the class parameter has no size witness",
                        ));
                    }
                    name.into_owned()
                }
                radix_types::IndexExpr::Literal(value) => value.to_string(),
                radix_types::IndexExpr::Runtime(_) => crate::shape_boundary::function_witness(
                    codegen,
                    codegen.types,
                    size,
                    &func.params,
                )?,
                _ => {
                    return Err(crate::nominal_size::unsupported(
                        "the class parameter has no scalar size",
                    ));
                }
            };
            let name = codegen.resolve_def(param.def_id);
            let direct = format!("{name}.{field}");
            let projection = format!("let {expected} = {direct}");
            if bindings.iter().any(|(_, line)| *line == projection) {
                continue;
            }
            let check = if optional {
                format!("{name} == nil || {name}!.{field} == {expected}")
            } else {
                format!("{direct} == {expected}")
            };
            codegen.uses_trap_helpers.set(true);
            checks.push(format!("guard {check} else {{ faberFail(\"tensor runtime shape boundary check failed\", 70) }}"));
        }
    }
    Ok(checks)
}

/// Emit the public `inout T` ABI wrapper for a `@ public` free function whose
/// rebinding `mut` collection parameters are lowered in an internal
/// `_fabboxfn_` twin carrying `inout FaberRef<T>`.
fn write_public_boxed_rebind_shim(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.is_library_mode() {
        writer.write("public ");
    }
    if codegen.is_package_member_mode() {
        writer.write("static ");
    }
    writer.write("func ");
    writer.write(&codegen.resolve_ident(func.name));
    let signature = signature_types(codegen, func)?;
    write_type_params(codegen, &func.type_params, Some(&signature), writer);
    writer.write("(");
    let omit_labels = codegen.is_package_member_mode();
    let labels = codegen.callable_labels(def_id);
    for (idx, param) in func.params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let is_name_hole = codegen.resolve_symbol(param.name) == "?";
        let unlabeled = omit_labels
            || is_name_hole
            || labels
                .and_then(|ls| ls.get(idx))
                .is_some_and(Option::is_none);
        if is_name_hole
            && crate::nominal_size::applied_fields(codegen, param.ty)
                .next()
                .is_none()
        {
            writer.write("_: ");
        } else {
            if unlabeled {
                writer.write("_ ");
            } else {
                writer.write(codegen.resolve_symbol(param.name));
                writer.write(" ");
            }
            if codegen.boxed_inout_rebind_params.contains(&param.def_id)
                || codegen.boxed_collection_locals.contains(&param.def_id)
            {
                writer.write(&format!("_fabparam_{}", codegen.resolve_def(param.def_id)));
            } else {
                writer.write(&codegen.resolve_def(param.def_id));
            }
            writer.write(": ");
        }
        writer.write(&param_type_to_swift_mode(
            codegen,
            param.ty,
            matches!(param.mode, radix_hir::HirParamMode::Mut),
        )?);
        if let Some(default) = &param.default {
            writer.write(" = ");
            crate::expr::bounded_string::write_typed_value(
                codegen,
                default,
                Some(param.ty),
                writer,
            )?;
        } else if param.sponte {
            writer.write("? = nil");
        }
    }
    writer.write(")");
    if func.is_async {
        writer.write(" async");
    }
    if codegen.is_failable_def(def_id) {
        writer.write(" throws");
    }
    write_callable_result_type(codegen, def_id, func, writer)?;
    writer.writeln(" {");
    let mut body_result = Ok(());
    writer.indented(|writer| {
        for param in &func.params {
            if !codegen.boxed_inout_rebind_params.contains(&param.def_id) {
                continue;
            }
            codegen.uses_ref_box.set(true);
            let name = codegen.resolve_def(param.def_id);
            let box_name = super::stmt::shared_collection_box_name(&name);
            let param_name = format!("_fabparam_{name}");
            let (_, payload) = codegen.types.peel_access_marker(param.ty);
            let swift_ty = match type_to_swift(codegen, payload) {
                Ok(ty) => ty,
                Err(err) => {
                    body_result = Err(err);
                    return;
                }
            };
            writer.writeln(&format!(
                "var {box_name}: FaberRef<{swift_ty}> = FaberRef({param_name})"
            ));
            writer.writeln(&format!("defer {{ {param_name} = {box_name}.value }}"));
        }
        let returns_value = func
            .ret_ty
            .is_some_and(|ret_ty| type_to_swift(codegen, ret_ty).is_ok_and(|s| s != "Void"));
        if returns_value {
            writer.write("return ");
        }
        if codegen.is_failable_def(def_id) {
            writer.write("try ");
        }
        if func.is_async {
            writer.write("await ");
        }
        writer.write(&codegen.boxed_inout_rebind_helper_name(def_id));
        writer.write("(");
        for (idx, param) in func.params.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            let is_name_hole = codegen.resolve_symbol(param.name) == "?";
            let unlabeled = omit_labels
                || is_name_hole
                || labels
                    .and_then(|ls| ls.get(idx))
                    .is_some_and(Option::is_none);
            if !unlabeled {
                writer.write(codegen.resolve_symbol(param.name));
                writer.write(": ");
            }
            let name = codegen.resolve_def(param.def_id);
            if codegen.boxed_inout_rebind_params.contains(&param.def_id) {
                writer.write("&");
                writer.write(&super::stmt::shared_collection_box_name(&name));
            } else {
                let (marker, _) = codegen.types.peel_access_marker(param.ty);
                let is_inout = (matches!(param.mode, radix_hir::HirParamMode::Mut)
                    || matches!(marker, Some(AccessMarker::Mut)))
                    && crate::types::payload_needs_inout(codegen, param.ty);
                if is_inout {
                    writer.write("&");
                }
                if codegen.boxed_collection_locals.contains(&param.def_id) {
                    writer.write(&format!("_fabparam_{name}"));
                } else {
                    writer.write(&name);
                }
            }
        }
        writer.writeln(")");
    });
    body_result?;
    writer.writeln("}");
    Ok(())
}

/// Emit a Swift function declaration.
///
/// # Errors
///
/// Returns `CodegenError` if the function shape is not yet supported.
pub fn generate_function(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    kernel_admission::reject_non_kernel_device_role(
        "swift",
        codegen.resolve_symbol(func.name),
        func,
    )?;
    validate_generator_support(func)?;
    if func.is_async && func.cli_args.is_some() {
        return Err(crate::expr::async_call::unsupported());
    }
    if codegen.public_boxed_rebind_shims.contains(&def_id) {
        write_public_boxed_rebind_shim(codegen, def_id, func, writer)?;
    }
    let is_boxed_shim_impl = codegen.public_boxed_rebind_shims.contains(&def_id);
    if codegen.is_library_mode() && !is_boxed_shim_impl {
        writer.write("public ");
    }
    if codegen.is_package_member_mode() {
        writer.write("static ");
    }
    writer.write("func ");
    if func.test.is_some() {
        writer.write(&format!("proba_{}", def_id.0));
    } else if is_boxed_shim_impl {
        writer.write(&codegen.boxed_inout_rebind_helper_name(def_id));
    } else {
        writer.write(&codegen.resolve_ident(func.name));
    }
    let signature = signature_types(codegen, func)?;
    write_type_params(codegen, &func.type_params, Some(&signature), writer);

    // A `magnitudo` parameter that only the tensor return shape mentions has
    // no call witness in the ordinary signature, so the free function carries
    // it as a trailing unlabeled `Int`. The CLI dispatcher and its parse call
    // agree on the `argumenta` carrier and cannot append this argument, so a
    // command entrypoint with such a parameter refuses instead.
    let return_only = codegen.return_only_size_params(def_id);
    if !return_only.is_empty() && func.cli_args.is_some() {
        return Err(CodegenError::not_yet(
            "a return-only size parameter on a command entrypoint has no dispatcher argument"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_return_only_size_cli_args_unsupported",
            )],
        ));
    }

    writer.write("(");
    write_function_parameters(
        codegen,
        def_id,
        &func.params,
        codegen.is_package_member_mode(),
        writer,
    )?;
    // An `@ command` function's `argumenta` parameter carries its registered
    // record carrier; the dispatcher's parse call and this signature agree.
    if let Some(param) = &func.cli_args
        && let Some(record) = codegen.cli_command_args_type(func.name)
    {
        if !func.params.is_empty() {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(param.name));
        writer.write(" ");
        if codegen.boxed_collection_locals.contains(&param.def_id) {
            writer.write(&format!("_fabparam_{}", codegen.resolve_def(param.def_id)));
        } else {
            writer.write(&codegen.resolve_def(param.def_id));
        }
        writer.write(": ");
        writer.write(&type_to_swift(codegen, record)?);
    }
    for (index, name) in return_only.iter().enumerate() {
        if index > 0 || !func.params.is_empty() {
            writer.write(", ");
        }
        writer.write("_ ");
        writer.write(&prefixed_binding_name(
            BindingKind::Param,
            codegen.resolve_symbol(*name),
        ));
        writer.write(": Int");
    }
    writer.write(")");
    if func.is_async {
        writer.write(" async");
    }

    if codegen.is_failable_def(def_id) {
        writer.write(" throws");
    }

    write_callable_result_type(codegen, def_id, func, writer)?;

    if let Some(body) = &func.body {
        write_callable_body(codegen, def_id, func, body, !return_only.is_empty(), writer)?;
    }
    writer.newline();
    Ok(())
}

/// Emit a block body including surrounding braces. `prelude` lines
/// (`var NAME = NAME`) and `prologue` statements (`var NAME = <init>`) are
/// written first inside the indented body, in that order.
fn write_block(
    codegen: &SwiftCodegen<'_>,
    block: &radix_hir::HirBlock,
    prologue: &[(String, HirExpression)],
    prelude: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        for line in prelude {
            writer.writeln(line);
        }
        for (name, init) in prologue {
            if result.is_err() {
                return;
            }
            writer.write("var ");
            writer.write(name);
            writer.write(" = ");
            result = generate_expr(codegen, init, writer);
            if result.is_ok() {
                writer.newline();
            }
        }
        for stmt in &block.statements {
            if result.is_err() {
                return;
            }
            result = super::stmt::generate_stmt(codegen, stmt, writer);
        }
        if result.is_ok()
            && let Some(expr) = &block.expr
        {
            writer.write("return ");
            if codegen
                .current_callable_def()
                .is_some_and(|def_id| codegen.boxed_return_fns.contains(&def_id))
            {
                result = crate::expr::write_collection_box_expr(
                    codegen,
                    expr,
                    codegen.current_return_type(),
                    writer,
                );
            } else {
                result = crate::expr::bounded_string::write_typed_value(
                    codegen,
                    expr,
                    codegen.current_return_type(),
                    writer,
                );
            }
            if result.is_ok() {
                writer.newline();
            }
        }
    });
    result?;
    writer.write("}");
    Ok(())
}

/// Emit struct initializer and remaining methods inside the class body.
fn emit_struct_initializers(
    writer: &mut CodeWriter,
    def_id: DefId,
    strukt: &HirStruct,
    codegen: &SwiftCodegen<'_>,
    size_fields: &[(usize, String)],
) -> Result<(), CodegenError> {
    // Emit init first. If there's an explicit creo, emit an init that
    // accepts all struct fields (memberwise), assigns them to self, then
    // runs the creo body. If there is no explicit creo, emit a plain
    // memberwise init.
    if !size_fields.is_empty() || strukt.fields.iter().any(|field| !field.is_static()) {
        let creo_body = strukt
            .methods
            .iter()
            .find(|m| codegen.resolve_symbol(m.func.name) == "creo")
            .map(|m| &m.func.body);

        writer.newline();
        if codegen.is_library_mode() {
            writer.write("public ");
        }
        writer.write("init(");
        let mut first_param = true;
        for field in strukt.fields.iter().filter(|field| !field.is_static()) {
            if !first_param {
                writer.write(", ");
            }
            first_param = false;
            // Swift's two-name parameter form: the field label, then the
            // prefixed initializer binding, `width p_width: T`.
            writer.write(&codegen.resolve_ident(field.name));
            writer.write(" ");
            writer.write(&prefixed_binding_name(
                BindingKind::Param,
                codegen.resolve_symbol(field.name),
            ));
            writer.write(": ");
            let is_boxed = codegen.is_boxed_field(def_id, field.name);
            if is_boxed {
                codegen.uses_ref_box.set(true);
                let ty = type_to_swift(codegen, field.ty)?;
                writer.write("FaberRef<");
                writer.write(&ty);
                writer.write(">");
                if field.sponte {
                    writer.write("?");
                }
                if let Some(init) = &field.init {
                    writer.write(" = FaberRef(");
                    crate::expr::bounded_string::write_typed_value(
                        codegen,
                        init,
                        Some(field.ty),
                        writer,
                    )?;
                    writer.write(")");
                } else if field.sponte {
                    writer.write(" = nil");
                }
                continue;
            }
            let ty = param_type_to_swift_mode(codegen, field.ty, false)?;
            if field.sponte && ty.contains("->") {
                // Swift binds `?` to the return of an arrow type: a
                // callable slot parenthesizes before the `?` (which makes
                // the closure escaping already, so the attribute drops).
                writer.write("(");
                writer.write(&ty.replace("@escaping ", ""));
                writer.write(")?");
            } else {
                writer.write(&ty);
                if field.sponte {
                    writer.write("?");
                }
            }
            if let Some(init) = &field.init {
                writer.write(" = ");
                crate::expr::bounded_string::write_typed_value(
                    codegen,
                    init,
                    Some(field.ty),
                    writer,
                )?;
            } else if field.sponte {
                writer.write(" = nil");
            }
        }
        for (_, name) in size_fields {
            if !first_param {
                writer.write(", ");
            }
            first_param = false;
            writer.write(&format!("{name}: Int"));
        }
        writer.writeln(") {");
        let mut inner_result = Ok(());
        writer.indented(|writer| {
            for (_, name) in size_fields {
                codegen.uses_trap_helpers.set(true);
                writer.writeln(&format!("guard {name} >= 0 else {{ faberFail(\"tensor shape scalar is negative\", 70) }}"));
                writer.writeln(&format!("self.{name} = {name}"));
            }
            for field in strukt.fields.iter().filter(|field| !field.is_static()) {
                if codegen.is_boxed_field(def_id, field.name) {
                    writer.write("self._fabbox_");
                    writer.write(&codegen.resolve_ident(field.name));
                } else {
                    writer.write("self.");
                    writer.write(&codegen.resolve_ident(field.name));
                }
                writer.write(" = ");
                writer.write(&prefixed_binding_name(
                    BindingKind::Param,
                    codegen.resolve_symbol(field.name),
                ));
                writer.newline();
            }
            if let Some(Some(body)) = creo_body {
                for stmt in &body.statements {
                    if inner_result.is_err() {
                        return;
                    }
                    inner_result = super::stmt::generate_stmt(codegen, stmt, writer);
                }
                if inner_result.is_ok()
                    && let Some(expr) = &body.expr
                {
                    // creo body tail expression becomes a return
                    // when the init has a non-vacuum return type;
                    // for now, emit it as a plain expression statement.
                    inner_result = generate_expr(codegen, expr, writer);
                    if inner_result.is_ok() {
                        writer.newline();
                    }
                }
            }
        });
        inner_result?;
        writer.writeln("}");

        let has_boxed_fields = strukt
            .fields
            .iter()
            .filter(|field| !field.is_static())
            .any(|field| codegen.is_boxed_field(def_id, field.name));
        if has_boxed_fields {
            writer.newline();
            if codegen.is_library_mode() {
                writer.write("public ");
            }
            writer.write("convenience init(");
            let mut first_param = true;
            for field in strukt.fields.iter().filter(|field| !field.is_static()) {
                if !first_param {
                    writer.write(", ");
                }
                first_param = false;
                writer.write(&codegen.resolve_ident(field.name));
                writer.write(" ");
                writer.write(&prefixed_binding_name(
                    BindingKind::Param,
                    codegen.resolve_symbol(field.name),
                ));
                writer.write(": ");
                let ty = param_type_to_swift_mode(codegen, field.ty, false)?;
                if field.sponte && ty.contains("->") {
                    writer.write("(");
                    writer.write(&ty.replace("@escaping ", ""));
                    writer.write(")?");
                } else {
                    writer.write(&ty);
                    if field.sponte {
                        writer.write("?");
                    }
                }
            }
            for (_, name) in size_fields {
                if !first_param {
                    writer.write(", ");
                }
                first_param = false;
                writer.write(&format!("{name}: Int"));
            }
            writer.writeln(") {");
            writer.indented(|writer| {
                writer.write("self.init(");
                let mut first_arg = true;
                for field in strukt.fields.iter().filter(|field| !field.is_static()) {
                    if !first_arg {
                        writer.write(", ");
                    }
                    first_arg = false;
                    let label = codegen.resolve_ident(field.name);
                    let param_name = prefixed_binding_name(
                        BindingKind::Param,
                        codegen.resolve_symbol(field.name),
                    );
                    writer.write(&label);
                    writer.write(": ");
                    if codegen.is_boxed_field(def_id, field.name) {
                        if field.sponte {
                            writer.write(&format!("{param_name}.map {{ FaberRef($0) }}"));
                        } else {
                            writer.write(&format!("FaberRef({param_name})"));
                        }
                    } else {
                        writer.write(&param_name);
                    }
                }
                for (_, name) in size_fields {
                    if !first_arg {
                        writer.write(", ");
                    }
                    first_arg = false;
                    writer.write(&format!("{name}: {name}"));
                }
                writer.writeln(")");
            });
            writer.writeln("}");
        }
    }

    for method in &strukt.methods {
        if codegen.resolve_symbol(method.func.name) == "creo" {
            continue;
        }
        writer.newline();
        write_class_method(codegen, method.def_id, &method.func, writer)?;
    }

    Ok(())
}

/// Emit the Swift type aliases whose carriers preserve the source type's
/// usable operations. A generic alias emits no declaration at all: every
/// applied use site carries its already-substituted body (see the
/// `Type::Alias` arm in `type_to_swift`), so the alias name is never spelled
/// in Swift output. Bounded lists use native arrays; a closed union of
/// classes sharing an unparameterized protocol uses that protocol
/// existential. Other aliases are refused by `type_to_swift` itself.
///
/// # Errors
///
/// Returns `CodegenError` when the aliased type cannot be represented.
pub fn generate_type_alias(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    alias: &HirTypeAlias,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: a generic alias is transparent in Faber — each application renders
    // as its substituted body at the use site, so there is no Swift
    // declaration to emit (and none to export in library mode).
    if codegen.is_generic_alias(def_id) {
        return Ok(());
    }
    let rendered_type = type_to_swift(codegen, alias.ty)?;
    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("typealias ");
    writer.write(&codegen.resolve_ident(alias.name));
    write_type_params(codegen, &alias.type_params, None, writer);
    writer.write(" = ");
    writer.write(&rendered_type);
    writer.newline();
    Ok(())
}

/// Emit every synthesized value-union carrier discovered while rendering the
/// module's declarations and bodies. Rendering one payload type may discover a
/// nested carrier, so continue until the registry stops growing.
pub(crate) fn generate_union_carriers(
    codegen: &SwiftCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut emitted = FxHashSet::default();
    loop {
        let mut pending: Vec<_> = codegen
            .union_carrier_entries()
            .into_iter()
            .filter(|(members, _)| !emitted.contains(members))
            .collect();
        if pending.is_empty() {
            break;
        }
        pending.sort_by(|left, right| left.1.cmp(&right.1));
        for (members, name) in pending {
            write_union_carrier(codegen, &members, &name, writer)?;
            emitted.insert(members);
        }
    }
    Ok(())
}

fn write_union_carrier(
    codegen: &SwiftCodegen<'_>,
    members: &[TypeId],
    name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rows = members
        .iter()
        .map(|member| {
            Ok((
                codegen
                    .union_member_case_name(members, *member)
                    .unwrap_or_else(|| "unsupported".to_owned()),
                type_to_swift(codegen, *member)?,
                *member,
            ))
        })
        .collect::<Result<Vec<_>, CodegenError>>()?;
    let is_sendable = crate::sendable::union_is_sendable(codegen, members);
    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("enum ");
    writer.write(name);
    if is_sendable {
        writer.writeln(": CustomStringConvertible, Sendable {");
    } else {
        writer.writeln(": CustomStringConvertible {");
    }
    writer.indented(|writer| {
        for (case_name, payload, _) in &rows {
            writer.write("case ");
            writer.write(&crate::ident::swift_ident(case_name));
            writer.write("(");
            writer.write(payload);
            writer.writeln(")");
        }
        writer.newline();
        if codegen.is_library_mode() {
            writer.write("public ");
        }
        writer.writeln("var description: String {");
        writer.indented(|writer| {
            writer.writeln("switch self {");
            for (index, (case_name, _, member)) in rows.iter().enumerate() {
                let binding = format!("_faberUnionPayload{index}");
                writer.write("case .");
                writer.write(&crate::ident::swift_ident(case_name));
                writer.write("(let ");
                writer.write(&binding);
                writer.write("): return ");
                writer.write(&crate::show::union_payload_description(
                    codegen, &binding, *member,
                ));
                writer.newline();
            }
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    Ok(())
}

/// Emit a Faber `genus` declaration as a Swift `class`.
///
/// # Errors
///
/// Returns `CodegenError` when a field type or method cannot be represented.
pub fn generate_struct(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if crate::sermo::is_frame_type_name(codegen.resolve_symbol(strukt.name)) {
        return Ok(());
    }
    for method in &strukt.methods {
        kernel_admission::reject_non_kernel_device_role(
            "swift",
            codegen.resolve_symbol(method.func.name),
            &method.func,
        )?;
    }
    let name = codegen.resolve_symbol(strukt.name);

    // A package member nests its private nominals in a namespace enum and must
    // declare their synthesized conformances with them: Swift accepts an
    // `extension` only at file scope, where the nominal can only be named
    // through the namespace, and a file-scope name would make one member's
    // output mention another's namespace. The conformance and its members
    // therefore go in the class declaration itself.
    let inline_members = codegen.is_package_member_mode();
    let equatable = inline_members && crate::equality::genus_is_equatable(codegen, def_id);
    let describable = inline_members && crate::show::genus_shows(codegen, strukt);

    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("class ");
    writer.write(&codegen.resolve_ident(strukt.name));
    write_type_params(codegen, &strukt.type_params, None, writer);

    let has_implements = !strukt.implements.is_empty();
    let has_error = codegen.is_error_type(def_id);
    if has_implements || has_error || describable || equatable {
        // Protocols fill the inheritance clause, then the synthesized Error
        // conformance when needed. Faber has no class inheritance (D8.1).
        writer.write(": ");
        let mut first = true;
        for contract in &strukt.implements {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&codegen.resolve_def(contract.contract));
        }
        for (present, conformance) in [
            (has_error, "Error"),
            (describable, "CustomStringConvertible"),
            (equatable, "Equatable"),
        ] {
            if !present {
                continue;
            }
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(conformance);
        }
    }

    writer.writeln(" {");

    let statics: Vec<&HirField> = strukt.fields.iter().filter(|f| f.is_static()).collect();
    if !statics.is_empty() && !strukt.type_params.is_empty() {
        return Err(CodegenError {
            message: format!("Swift cannot declare a static field once for generic type `{name}`"),
            args: vec![
                DiagnosticArg::new("issue", "swift_static_field_generic_type"),
                DiagnosticArg::new("type", name.to_owned()),
            ],
        });
    }

    write_struct_fields(codegen, def_id, strukt, &statics, writer)?;
    let size_fields = codegen.nominal_size_fields(def_id);
    writer.indented(|writer| {
        for (_, name) in size_fields {
            writer.writeln(&format!("let {name}: Int"));
        }
    });

    let mut method_result = Ok(());

    writer.indented(|writer| {
        if let Err(err) = emit_struct_initializers(writer, def_id, strukt, codegen, size_fields) {
            method_result = Err(err);
        }
    });
    method_result?;

    if describable || equatable {
        writer.indented(|writer| {
            writer.writeln("");
            if describable {
                writer.writeln(&crate::show::genus_description_member(codegen, strukt));
            }
            if equatable {
                writer.writeln(&crate::equality::genus_equality_member(
                    codegen,
                    strukt,
                    &codegen.resolve_ident(strukt.name),
                ));
            }
        });
    }

    writer.writeln("}");
    if !inline_members {
        crate::show::write_genus_description(codegen, strukt, writer);
        crate::equality::write_genus_equality(codegen, def_id, strukt, writer);
    }
    Ok(())
}

/// Emit the stored field declarations (statics first, then instance fields).
fn write_struct_fields(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    strukt: &HirStruct,
    statics: &[&HirField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut result = Ok(());
    writer.indented(|writer| {
        for field in statics {
            let ty = match type_to_swift(codegen, field.ty) {
                Ok(ty) => ty,
                Err(err) => {
                    result = Err(err);
                    return;
                }
            };
            if codegen.is_library_mode() {
                writer.write("public ");
            }
            writer.write("static let ");
            writer.write(&codegen.resolve_ident(field.name));
            writer.write(": ");
            writer.write(&ty);
            if let Some(init) = &field.init {
                writer.write(" = ");
                result = crate::expr::bounded_string::write_typed_value(
                    codegen,
                    init,
                    Some(field.ty),
                    writer,
                );
                if result.is_err() {
                    return;
                }
            }
            writer.newline();
        }
        for field in strukt.fields.iter().filter(|field| !field.is_static()) {
            let ty = match type_to_swift(codegen, field.ty) {
                Ok(ty) => ty,
                Err(err) => {
                    result = Err(err);
                    return;
                }
            };
            let ident = codegen.resolve_ident(field.name);
            if codegen.is_boxed_field(def_id, field.name) {
                codegen.uses_ref_box.set(true);
                if codegen.is_library_mode() {
                    writer.write("public ");
                }
                writer.write("var _fabbox_");
                writer.write(&ident);
                writer.write(": FaberRef<");
                writer.write(&ty);
                writer.write(">");
                if field.sponte {
                    writer.write("?");
                }
                writer.newline();
                if codegen.is_library_mode() {
                    writer.write("public ");
                }
                writer.write("var ");
                writer.write(&ident);
                writer.write(": ");
                writer.write(&ty);
                if field.sponte {
                    writer.write("? { get { _fabbox_");
                    writer.write(&ident);
                    writer.write("?.value } set { _fabbox_");
                    writer.write(&ident);
                    writer.write(" = newValue.map { FaberRef($0) } } }");
                } else {
                    writer.write(" { get { _fabbox_");
                    writer.write(&ident);
                    writer.write(".value } set { _fabbox_");
                    writer.write(&ident);
                    writer.write(".value = newValue } }");
                }
                writer.newline();
                continue;
            }
            if codegen.is_library_mode() {
                writer.write("public ");
            }
            writer.write("var ");
            writer.write(&ident);
            writer.write(": ");
            if field.sponte && ty.contains("->") {
                // Swift binds `?` to the return of an arrow type: a
                // callable slot parenthesizes before the `?` (which makes
                // the closure escaping already, so the attribute drops).
                writer.write("(");
                writer.write(&ty.replace("@escaping ", ""));
                writer.write(")?");
            } else {
                writer.write(&ty);
                if field.sponte {
                    writer.write("?");
                }
            }
            if let Some(init) = &field.init {
                writer.write(" = ");
                result = crate::expr::bounded_string::write_typed_value(
                    codegen,
                    init,
                    Some(field.ty),
                    writer,
                );
                if result.is_err() {
                    return;
                }
            }
            writer.newline();
        }
    });
    result
}

/// Emit a Faber `value` declaration as a Swift `enum` with associated values.
///
/// Unit variants become `case variantName`. Payload variants become
/// `case variantName(field: Type, ...)`. Recursive value types (variants
/// that reference the enum itself) are marked `indirect` so Swift does not
/// reject the inline layout.
///
/// # Errors
///
/// Returns `CodegenError` when a variant field type cannot be represented.
pub fn generate_enum(
    codegen: &SwiftCodegen<'_>,
    enum_item: &HirEnum,
    enum_def_id: DefId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = codegen.resolve_ident(enum_item.name);
    if crate::sermo::is_frame_type_name(codegen.resolve_symbol(enum_item.name)) {
        return Ok(());
    }

    // Detect recursive value: any variant field whose type resolves to
    // the enum itself needs `indirect`.
    let is_recursive = enum_item
        .commune_fields
        .iter()
        .chain(
            enum_item
                .variants
                .iter()
                .flat_map(|variant| variant.fields.iter()),
        )
        .any(|field| crate::types::enum_def_of_type(codegen, field.ty) == Some(enum_def_id));

    let is_sendable = crate::sendable::enum_is_sendable(codegen, enum_def_id, enum_item);

    if is_recursive {
        writer.write("indirect ");
    }
    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("enum ");
    writer.write(&name);
    write_type_params(codegen, &enum_item.type_params, None, writer);

    let mut conformances = Vec::new();
    if codegen.is_error_type(enum_def_id) {
        conformances.push("Error");
    }
    if is_sendable {
        conformances.push("Sendable");
    }
    if !conformances.is_empty() {
        writer.write(": ");
        writer.write(&conformances.join(", "));
    }

    writer.writeln(" {");

    let mut result = Ok(());
    writer.indented(|writer| {
        if let Err(err) = emit_enum_cases(writer, enum_item, codegen) {
            result = Err(err);
        }
    });
    result?;
    writer.writeln("}");
    crate::show::write_discretio_description(codegen, enum_item, writer);
    crate::equality::write_discretio_hashable(codegen, enum_def_id, enum_item, writer);
    Ok(())
}

/// Emit `case` declarations for each enum variant.
fn emit_enum_cases(
    writer: &mut CodeWriter,
    enum_item: &HirEnum,
    codegen: &SwiftCodegen<'_>,
) -> Result<(), CodegenError> {
    for variant in &enum_item.variants {
        let variant_name = codegen.resolve_ident(variant.name);
        writer.write("case ");
        writer.write(&variant_name);

        let fields: Vec<_> = enum_item
            .commune_fields
            .iter()
            .chain(variant.fields.iter())
            .collect();
        if fields.is_empty() {
            writer.newline();
            continue;
        }

        writer.write("(");
        for (idx, field) in fields.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(&codegen.resolve_ident(field.name));
            writer.write(": ");
            writer.write(&type_to_swift(codegen, field.ty)?);
        }
        writer.write(")");
        writer.newline();
    }
    Ok(())
}

/// Emit a Swift protocol declaration.
///
/// # Errors
///
/// Returns `CodegenError` if the protocol shape is not yet supported.
pub fn generate_interface(
    codegen: &SwiftCodegen<'_>,
    interface: &HirInterface,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = codegen.resolve_ident(interface.name);

    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("protocol ");
    writer.write(&name);
    // A generic interface is a protocol with primary associated types, so
    // `Reponens<Int>` is spelled the same at use sites.
    write_type_params(codegen, &interface.type_params, None, writer);
    writer.writeln(" {");

    let mut result = Ok(());
    writer.indented(|writer| {
        for param in HirTypeParam::typus_params(&interface.type_params) {
            writer.writeln(&format!(
                "associatedtype {}",
                codegen.resolve_ident(param.name)
            ));
        }
        if let Err(err) = emit_protocol_methods(writer, interface, codegen) {
            result = Err(err);
        }
    });
    result?;

    writer.writeln("}");
    Ok(())
}

/// Emit protocol method signatures.
fn emit_protocol_methods(
    writer: &mut CodeWriter,
    interface: &HirInterface,
    codegen: &SwiftCodegen<'_>,
) -> Result<(), CodegenError> {
    for method in &interface.methods {
        writer.write("func ");
        writer.write(&codegen.resolve_ident(method.name));
        writer.write("(");
        write_function_parameters(codegen, method.def_id, &method.params, false, writer)?;
        writer.write(")");
        if method.err_ty.is_some() {
            writer.write(" throws");
        }
        if let Some(ret_ty) = method.ret_ty {
            let ret = type_to_swift(codegen, ret_ty)?;
            if ret != "Void" {
                writer.write(" -> ");
                writer.write(&ret);
            }
        }
        writer.newline();
    }
    Ok(())
}

/// Emit a single method inside a class body.
fn write_class_method(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    validate_generator_support(func)?;
    // A method's Swift signature is fixed by its protocol requirement, and the
    // call site reaches it through a receiver, so the free-function trailing
    // size ABI cannot apply here. Refuse instead of emitting a body that
    // references an unbound size witness.
    if !codegen.return_only_size_params(def_id).is_empty() {
        return Err(CodegenError::not_yet(
            "a method with a return-only size parameter has no Swift argument to carry it"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_return_only_size_method_unsupported",
            )],
        ));
    }
    if codegen.is_library_mode() {
        writer.write("public ");
    }
    writer.write("func ");
    writer.write(&codegen.resolve_ident(func.name));
    let signature = signature_types(codegen, func)?;
    write_type_params(codegen, &func.type_params, Some(&signature), writer);
    writer.write("(");
    write_function_parameters(codegen, def_id, &func.params, false, writer)?;
    writer.write(")");

    if codegen.is_failable_def(def_id) {
        writer.write(" throws");
    }

    write_callable_result_type(codegen, def_id, func, writer)?;

    if let Some(body) = &func.body {
        write_callable_body(codegen, def_id, func, body, false, writer)?;
    }
    writer.newline();
    Ok(())
}

#[cfg(test)]
#[path = "decl_test.rs"]
mod tests;
