//! TypeScript declaration emission for top-level and member HIR items.
//!
//! Owns the shape of generated TypeScript declarations: functions, classes,
//! interfaces, discriminated-union enums, aliases, constants, and imports.
//! Expression and statement bodies are delegated to sibling modules so
//! declaration code can concentrate on signatures, member layout, and the
//! target-level compromises needed to represent Faber constructs in TypeScript.
//!
//! E3 lane inventory: unsupported-with-diagnostic for declared enum error
//! conversions; declarations keep the current untyped result channel.
//!
//! The backend emits readable, direct TypeScript rather than a runtime-heavy
//! encoding. Faber enum variants lower to tagged object unions, optional
//! parameters use TypeScript's `?` syntax, and imports are printed as ES
//! module bindings when they still matter after stdlib lowering. These
//! choices preserve the checked program's shape without pretending TypeScript
//! can enforce every semantic guarantee Radix already verified.
//!
//! `TypeTable` entries come from semantic typechecking; this module translates
//! those types but does not repair missing information. Name spelling goes
//! through `TsCodegen` so declarations and references use one target name
//! policy. Built-in stdlib imports that lower to native TypeScript facilities
//! are elided here instead of becoming unresolved module imports.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use crate::stmt::generate_function_block;
use crate::types::{register_class_param_copies, type_to_ts};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::kernel_admission::reject_kernel_role_function;
use radix_codegen_shared::library_module::library_specifier_to_relative;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::runtime_api::{DUP_DUPLICATE, VARIANT_VALUE};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirConst, HirEnum, HirFunction, HirImport, HirInterface, HirParam, HirParamMode,
    HirStruct, HirTypeAlias, HirTypeParam, HirTypeParamConstraint, HirVariant,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{ContractRef, Primitive, Type, TypeId};
use std::fmt::Write as _;

/// Default tagged-union discriminant property name for emitted enums.
pub(super) const DEFAULT_DISCRIMINANT: &str = "tag";
/// Collision-free discriminant fallback when a variant field already uses
/// the default name (TS2300/TS2717).
const FALLBACK_DISCRIMINANT: &str = "__tag";

/// Discriminant property name for a Faber enum's emitted tagged union.
///
/// Defaults to `tag`. When any variant of the enum carries a field with that
/// name, the emitted union member would repeat the property, which TypeScript
/// rejects (TS2300 duplicate identifier / TS2717). Only then does the whole
/// enum fall back to `__tag`, so every member stays keyed on the same
/// discriminant for narrowing. Callers outside this module use
/// [`TsCodegen::enum_discriminant_name`], which precomputes this decision per
/// enum so declarations and pattern reads agree.
pub(super) fn enum_discriminant_name(
    commune_fields: &[radix_hir::HirVariantField],
    variants: &[HirVariant],
    interner: &Interner,
) -> &'static str {
    let collides = commune_fields
        .iter()
        .chain(variants.iter().flat_map(|variant| variant.fields.iter()))
        .any(|field| interner.resolve(field.name) == DEFAULT_DISCRIMINANT);
    if collides {
        FALLBACK_DISCRIMINANT
    } else {
        DEFAULT_DISCRIMINANT
    }
}

fn reject_non_kernel_parallel_role(
    function_name: &str,
    function: &radix_hir::HirFunction,
) -> Result<(), CodegenError> {
    // TS can execute emitted kernel bodies on its host carrier. Shader roles
    // still need graphics-stage parallel lowering and remain a named refusal.
    if function.is_kernel {
        return Ok(());
    }
    reject_kernel_role_function("ts", function_name, function)
}

/// Emits a TypeScript function declaration or signature from a HIR function.
///
/// # Errors
///
/// Returns [`CodegenError`] when a referenced semantic type cannot be
/// represented in TypeScript.
pub fn generate_function(
    codegen: &TsCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_function_with_cli_args_type(codegen, def_id, func, writer, None)
}

/// Emits a TypeScript function declaration or signature, typing an `@ imperium`
/// command function's `argumenta` parameter as its generated args interface.
///
/// # Errors
///
/// Returns [`CodegenError`] when a referenced semantic type cannot be
/// represented in TypeScript.
pub fn generate_function_with_cli_args_type(
    codegen: &TsCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    writer: &mut CodeWriter,
    cli_args_type: Option<&str>,
) -> Result<(), CodegenError> {
    reject_non_kernel_parallel_role(codegen.resolve_symbol(func.name), func)?;
    if func.is_async {
        writer.write("async ");
    }
    writer.write("function");
    if func.is_generator {
        writer.write("*");
    }
    writer.write(" ");
    if func.test.is_some() {
        writer.write(&format!("proba_{}", def_id.0));
    } else {
        writer.write(&codegen.resolve_ident(func.name));
    }
    // A witness-less size or a forwarded edge policy the body needs is a
    // leading run-time parameter the call site fills from its explicit type
    // argument. Computed before the signature so the declaration, the `<...>`
    // list, and the body agree on the bindings.
    let size_bindings = crate::size_binding::size_binding_lines(codegen, func, true, Some(def_id))?;
    write_type_params_excluding(
        codegen,
        &func.type_params,
        &size_bindings.policy_symbols,
        writer,
    );
    write_params(
        codegen,
        &func.params,
        &size_bindings.params,
        &size_bindings.policy_params,
        &size_bindings.word_policy_params,
        func.cli_args
            .as_ref()
            .map(|param| (param, cli_args_type.unwrap_or("CliArgs"))),
        writer,
    )?;
    if let Some(ret_ty) = func.ret_ty {
        writer.write(": ");
        writer.write(&return_type_to_ts(
            codegen,
            ret_ty,
            codegen.effective_err_ty(def_id),
            func.is_async,
            func.is_generator,
        )?);
    }

    if let Some(body) = &func.body {
        writer.write(" ");
        let previous_temps = codegen.begin_temp_scope(codegen.function_temp_scope(func));
        let previous_err_ty = codegen.replace_current_err_ty(codegen.effective_err_ty(def_id));
        let previous_generator_yield_ty = codegen.replace_current_generator_yield_ty(
            func.is_generator.then_some(
                func.ret_ty
                    .unwrap_or_else(|| codegen.types.primitive(Primitive::Void)),
            ),
        );
        // `copy` parameters (D-6): the body sees a deep duplicate taken at
        // entry, so the caller's value is never shared. An owned
        // register-class `vector`/`matrix` parameter is the same shape of
        // store: the value it receives is its own (operator ruling 7b25889f
        // R1), so a lane write through the parameter never reaches the
        // caller's binding. `de`/`in` parameters are references and stay
        // shared.
        let copy_params: Vec<&HirParam> = func
            .params
            .iter()
            .filter(|param| {
                codegen.types.is_copy_view(param.ty) || register_class_param_copies(codegen, param)
            })
            .collect();
        let previous_size_bindings = codegen.replace_size_bindings(size_bindings.names);
        let previous_kernel = codegen.replace_current_kernel(func.is_kernel.then_some(def_id));
        let size_lines = size_bindings.lines;
        let mut_boxes = mut_param_boxes(codegen, &func.params);
        let previous_mut_boxes = codegen.replace_mut_boxes(mut_boxes.clone());
        let result = crate::failable::with_unwrap_region(codegen, body, writer, |writer| {
            if copy_params.is_empty() && size_lines.is_empty() && mut_boxes.is_empty() {
                generate_function_block(codegen, body, writer)
            } else {
                writer.writeln("{");
                let mut result = Ok(());
                writer.indented(|writer| {
                    // The mut-parameter boxes come first: a size-binding line
                    // may read a boxed tensor parameter's shape, and the box
                    // `let` must have bound the name before that.
                    result = write_mut_box_prologue(codegen, &func.params, &mut_boxes, writer);
                    if result.is_err() {
                        return;
                    }
                    for line in &size_lines {
                        writer.writeln(line);
                    }
                    for param in &copy_params {
                        let name = codegen.binding_ident(param.def_id, param.name);
                        writer.writeln(&format!(
                            "{name} = {}({name});",
                            codegen.runtime_helper(&DUP_DUPLICATE)
                        ));
                    }
                    result = generate_function_block(codegen, body, writer);
                    writer.newline();
                });
                writer.writeln("}");
                result
            }
        });
        codegen.replace_mut_boxes(previous_mut_boxes);
        codegen.replace_current_kernel(previous_kernel);
        codegen.replace_size_bindings(previous_size_bindings);
        codegen.replace_current_generator_yield_ty(previous_generator_yield_ty);
        codegen.replace_current_err_ty(previous_err_ty);
        codegen.end_temp_scope(previous_temps);
        result?;
    } else {
        writer.writeln(";");
    }
    Ok(())
}

/// Emits a HIR struct as a TypeScript class declaration.
///
/// Faber receiver analysis has already decided whether methods are instance or
/// static members. This emitter reflects that decision directly and leaves
/// object-layout validity to earlier semantic passes.
///
/// # Errors
///
/// Returns [`CodegenError`] when a field or return type cannot be represented
/// in TypeScript.
pub fn generate_class(
    codegen: &TsCodegen<'_>,
    struct_def: DefId,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for method in &strukt.methods {
        reject_non_kernel_parallel_role(codegen.resolve_symbol(method.func.name), &method.func)?;
    }
    writer.write("class ");
    writer.write(codegen.resolve_def(struct_def));
    write_type_params(codegen, &strukt.type_params, writer);
    // D1.4: the compiler supplies the ordering contract, so no class names
    // it; `compare` stays an ordinary method.
    let implements: Vec<&ContractRef> = strukt
        .implements
        .iter()
        .filter(|contract| {
            !codegen.is_ordering_contract(contract.contract)
                && !codegen.is_sinking_contract(contract.contract)
        })
        .collect();
    if !implements.is_empty() {
        writer.write(" implements ");
        for (idx, contract) in implements.into_iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            match contract_ref_to_ts(codegen, contract) {
                Some(rendered) => writer.write(&rendered),
                None => writer.write(&codegen.type_ref(contract.contract)),
            }
        }
    }
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_class_fields(codegen, strukt, writer);
        if result.is_err() {
            return;
        }

        write_class_construction_display(codegen, strukt, writer);

        for method in &strukt.methods {
            if result.is_err() {
                return;
            }
            // Interfaces dispatch through the separate method slot. Preserve the
            // ordinary class spelling as well when there is no field collision.
            if !codegen.is_colliding_method(struct_def, method.func.name) {
                let name = codegen.resolve_symbol(method.func.name);
                writer.writeln(&format!("get {name}$m() {{ return this.{name}; }}"));
            }
            if method.func.is_async {
                writer.write("async ");
            }
            if method.func.is_generator {
                writer.write("*");
            }
            writer.write(&codegen.class_method_name(struct_def, method.func.name));
            write_type_params(codegen, &method.func.type_params, writer);
            match write_params(codegen, &method.func.params, &[], &[], &[], None, writer) {
                Ok(()) => {}
                Err(err) => {
                    result = Err(err);
                    return;
                }
            }
            if let Some(ret_ty) = method.func.ret_ty {
                writer.write(": ");
                match return_type_to_ts(
                    codegen,
                    ret_ty,
                    codegen.effective_err_ty(method.def_id),
                    method.func.is_async,
                    method.func.is_generator,
                ) {
                    Ok(ty) => writer.write(&ty),
                    Err(err) => {
                        result = Err(err);
                        return;
                    }
                }
            }
            if let Some(body) = &method.func.body {
                result = write_class_method_body(codegen, struct_def, method, body, writer);
            } else {
                writer.writeln(";");
            }
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn write_class_fields(
    codegen: &TsCodegen<'_>,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for field in &strukt.fields {
        if field.is_static() {
            writer.write("static ");
        }
        writer.write(codegen.resolve_symbol(field.name));
        if field.init.is_none() {
            writer.write("!");
        }
        writer.write(": ");
        writer.write(&type_to_ts(codegen, field.ty)?);
        if let Some(init) = &field.init {
            writer.write(" = ");
            generate_expr(codegen, init, writer)?;
        }
        writer.writeln(";");
    }
    Ok(())
}

fn write_class_method_body(
    codegen: &TsCodegen<'_>,
    struct_def: DefId,
    method: &radix_hir::HirMethod,
    body: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(" ");
    let previous_temps = codegen.begin_temp_scope(codegen.function_temp_scope(&method.func));
    let previous_self = codegen.replace_current_self_def(Some(struct_def));
    let previous_err_ty = codegen.replace_current_err_ty(codegen.effective_err_ty(method.def_id));
    // The implicit tail return keys on the declared return type, exactly as a
    // free function's body does; without it a failable void method falls off
    // its end and TypeScript rejects the declared `Result` (TS2355).
    let previous_ret_ty = codegen.replace_current_ret_ty(method.func.ret_ty);
    let previous_generator_yield_ty = codegen.replace_current_generator_yield_ty(
        method.func.is_generator.then_some(
            method
                .func
                .ret_ty
                .unwrap_or_else(|| codegen.types.primitive(Primitive::Void)),
        ),
    );
    let result = crate::size_binding::size_binding_lines(codegen, &method.func, false, None)
        .and_then(|size_bindings| {
            let previous_size_bindings = codegen.replace_size_bindings(size_bindings.names);
            let previous_kernel =
                codegen.replace_current_kernel(method.func.is_kernel.then_some(method.def_id));
            let mut_boxes = mut_param_boxes(codegen, &method.func.params);
            let previous_mut_boxes = codegen.replace_mut_boxes(mut_boxes.clone());
            let inner = crate::failable::with_unwrap_region(codegen, body, writer, |writer| {
                if size_bindings.lines.is_empty() && mut_boxes.is_empty() {
                    return generate_function_block(codegen, body, writer);
                }
                writer.writeln("{");
                let mut result = Ok(());
                writer.indented(|writer| {
                    // The mut-parameter boxes come first: a size-binding line
                    // may read a boxed tensor parameter's shape, and the box
                    // `let` must have bound the name before that.
                    result =
                        write_mut_box_prologue(codegen, &method.func.params, &mut_boxes, writer);
                    if result.is_err() {
                        return;
                    }
                    for line in &size_bindings.lines {
                        writer.writeln(line);
                    }
                    result = generate_function_block(codegen, body, writer);
                    writer.newline();
                });
                writer.writeln("}");
                result
            });
            codegen.replace_mut_boxes(previous_mut_boxes);
            codegen.replace_current_kernel(previous_kernel);
            codegen.replace_size_bindings(previous_size_bindings);
            inner
        });
    codegen.replace_current_generator_yield_ty(previous_generator_yield_ty);
    codegen.replace_current_err_ty(previous_err_ty);
    codegen.replace_current_ret_ty(previous_ret_ty);
    codegen.replace_current_self_def(previous_self);
    codegen.end_temp_scope(previous_temps);
    writer.newline();
    result
}

/// Emits a structural interface with method signatures.
///
/// Interfaces carry only contracts, so method bodies are deliberately absent
/// and optional parameters are translated into TypeScript's parameter syntax.
///
/// # Errors
///
/// Returns [`CodegenError`] when a method parameter or return type cannot be
/// represented in TypeScript.
pub fn generate_interface(
    codegen: &TsCodegen<'_>,
    interface: &HirInterface,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("interface ");
    writer.write(&codegen.resolve_ident(interface.name));
    write_type_params(codegen, &interface.type_params, writer);
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        for method in &interface.methods {
            if result.is_err() {
                return;
            }
            writer.write(&format!("{}$m", codegen.resolve_symbol(method.name)));
            writer.write("(");
            for (idx, param) in method.params.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&codegen.binding_ident(param.def_id, param.name));
                if param.optional {
                    writer.write("?");
                }
                writer.write(": ");
                match type_to_ts(codegen, param.ty) {
                    Ok(ty) => writer.write(&ty),
                    Err(err) => {
                        result = Err(err);
                        return;
                    }
                }
            }
            writer.write(")");
            if let Some(ret_ty) = method.ret_ty {
                writer.write(": ");
                match return_type_to_ts(codegen, ret_ty, method.err_ty, false, false) {
                    Ok(ty) => writer.write(&ty),
                    Err(err) => {
                        result = Err(err);
                        return;
                    }
                }
            }
            writer.writeln(";");
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// Emits a Faber enum as a tagged TypeScript object union.
///
/// TypeScript has native `enum`, but tagged unions preserve payload shape and
/// line up with the exhaustiveness information Radix computes before codegen.
///
/// # Errors
///
/// Returns [`CodegenError`] when a variant field type cannot be represented in
/// TypeScript.
pub fn generate_enum(
    codegen: &TsCodegen<'_>,
    enum_def_id: DefId,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let enum_name = codegen.resolve_ident(enum_item.name);
    let discriminant = codegen.enum_discriminant_name(enum_def_id);
    writer.write("type ");
    writer.write(&enum_name);
    write_type_params(codegen, &enum_item.type_params, writer);
    writer.write(" = ");
    for (idx, variant) in enum_item.variants.iter().enumerate() {
        if idx > 0 {
            writer.write(" | ");
        }
        writer.write("{ ");
        writer.write(discriminant);
        writer.write(": ");
        writer.write(&format!("{:?}", codegen.resolve_symbol(variant.name)));
        let fields = enum_item
            .commune_fields
            .iter()
            .chain(variant.fields.iter())
            .collect::<Vec<_>>();
        for field in &fields {
            writer.write(", ");
            writer.write(codegen.resolve_symbol(field.name));
            writer.write(": ");
            writer.write(&type_to_ts(codegen, field.ty)?);
        }
        writer.write(" }");
    }
    writer.writeln(";");
    write_enum_variants(codegen, enum_def_id, enum_item, writer)?;
    Ok(())
}

fn write_enum_variants(
    codegen: &TsCodegen<'_>,
    enum_def_id: DefId,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let enum_name = codegen.resolve_ident(enum_item.name);
    let discriminant = codegen.enum_discriminant_name(enum_def_id);
    for variant in &enum_item.variants {
        let variant_name = codegen.resolve_symbol(variant.name);
        let variant_ident = codegen.binding_ident(variant.def_id, variant.name);
        let fields = enum_item
            .commune_fields
            .iter()
            .chain(variant.fields.iter())
            .collect::<Vec<_>>();
        if fields.is_empty() {
            let variant_type = enum_type_to_ts_with_args(
                codegen,
                enum_def_id,
                &enum_item.type_params,
                UnitVariantTypeArgs::Any,
            );
            writer.write("const ");
            writer.write(&variant_ident);
            writer.write(": ");
            writer.write(&variant_type);
            writer.write(&format!(
                " = {}<{variant_type}>({{ ",
                codegen.runtime_helper(&VARIANT_VALUE)
            ));
            writer.write(discriminant);
            writer.write(": ");
            writer.write(&format!("{variant_name:?}"));
            writer.write(" }, () => ");
            writer.write(&format!("{:?}", format!("{enum_name}.{variant_name}")));
            writer.write(&format!(", {:?}", codegen.enum_marker_id(enum_def_id)));
            writer.writeln(");");
            continue;
        }

        write_enum_variant_function(
            codegen,
            enum_def_id,
            enum_item,
            variant,
            discriminant,
            writer,
        )?;
    }
    Ok(())
}

fn write_enum_variant_function(
    codegen: &TsCodegen<'_>,
    enum_def_id: DefId,
    enum_item: &HirEnum,
    variant: &HirVariant,
    discriminant: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let variant_name = codegen.resolve_symbol(variant.name);
    let variant_ident = codegen.binding_ident(variant.def_id, variant.name);
    let enum_name = codegen.resolve_ident(enum_item.name);
    let fields = enum_item
        .commune_fields
        .iter()
        .chain(variant.fields.iter())
        .collect::<Vec<_>>();
    writer.write("function ");
    writer.write(&variant_ident);
    write_type_params(codegen, &enum_item.type_params, writer);
    writer.write("(");
    for (idx, field) in fields.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&prefixed_binding_name(
            BindingKind::Param,
            codegen.resolve_symbol(field.name),
        ));
        writer.write(": ");
        writer.write(&type_to_ts(codegen, field.ty)?);
    }
    writer.write("): ");
    let variant_type = enum_type_to_ts_with_args(
        codegen,
        enum_def_id,
        &enum_item.type_params,
        UnitVariantTypeArgs::ParamNames,
    );
    writer.write(&variant_type);
    writer.write(&format!(
        " {{ return {}<{variant_type}>({{ ",
        codegen.runtime_helper(&VARIANT_VALUE)
    ));
    writer.write(discriminant);
    writer.write(": ");
    writer.write(&format!("{variant_name:?}"));
    for field in &fields {
        writer.write(", ");
        // The key is the property name (verbatim); the value is the prefixed
        // constructor parameter of the same field.
        let key = codegen.resolve_symbol(field.name);
        let param = prefixed_binding_name(BindingKind::Param, key);
        writer.write(&format!("{key}: {param}"));
    }
    writer.write(" }, () => ");
    let labelled = fields
        .iter()
        .map(|field| ConstructionField {
            label: codegen.resolve_symbol(field.name),
            access: prefixed_binding_name(BindingKind::Param, codegen.resolve_symbol(field.name)),
            ty: field.ty,
        })
        .collect::<Vec<_>>();
    write_construction_display(
        codegen,
        &format!("{enum_name}.{variant_name}"),
        &labelled,
        writer,
    );
    writer.write(&format!(", {:?}", codegen.enum_marker_id(enum_def_id)));
    writer.writeln("); }");
    Ok(())
}

/// `toString()` on a genus class: the construction literal `Name { field =
/// value, ... }` in declaration order (D2.8). The runtime display falls back
/// to `toString` for any object that defines one, so `print`, lists of genus
/// and nested genus fields all render through it.
fn write_class_construction_display(
    codegen: &TsCodegen<'_>,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) {
    let fields = strukt
        .fields
        .iter()
        .filter(|field| !field.is_static())
        .map(|field| ConstructionField {
            label: codegen.resolve_symbol(field.name),
            access: format!("this.{}", codegen.resolve_symbol(field.name)),
            ty: field.ty,
        })
        .collect::<Vec<_>>();
    writer.writeln("toString(): string {");
    writer.indented(|writer| {
        writer.write("return ");
        write_construction_display(
            codegen,
            codegen.resolve_symbol(strukt.name),
            &fields,
            writer,
        );
        writer.writeln(";");
    });
    writer.writeln("}");
}

/// One field of a construction literal: its source label, the TS expression
/// that reads it, and its type.
struct ConstructionField<'a> {
    label: &'a str,
    access: String,
    ty: TypeId,
}

/// A string-concatenation expression rendering `Name { a = .., b = .. }`;
/// `Name {}` when there are no fields.
fn write_construction_display(
    codegen: &TsCodegen<'_>,
    name: &str,
    fields: &[ConstructionField<'_>],
    writer: &mut CodeWriter,
) {
    if fields.is_empty() {
        writer.write(&format!("{:?}", format!("{name} {{}}")));
        return;
    }
    for (idx, field) in fields.iter().enumerate() {
        let lead = if idx == 0 {
            format!("{name} {{ {} = ", field.label)
        } else {
            format!(", {} = ", field.label)
        };
        writer.write(&format!("{lead:?} + "));
        write_field_display(codegen, &field.access, field.ty, writer);
        writer.write(" + ");
    }
    writer.write("\" }\"");
}

/// One field value inside a construction literal: text, chars and ascii are
/// quoted as in source, everything else displays through the runtime under
/// its type hint.
fn write_field_display(codegen: &TsCodegen<'_>, access: &str, ty: TypeId, writer: &mut CodeWriter) {
    crate::show::write_member_show(codegen, access, ty, 0, writer);
}

#[derive(Clone, Copy)]
enum UnitVariantTypeArgs {
    Any,
    ParamNames,
}

fn enum_type_to_ts_with_args(
    codegen: &TsCodegen<'_>,
    enum_def_id: DefId,
    type_params: &[HirTypeParam],
    arg_style: UnitVariantTypeArgs,
) -> String {
    let typus_params: Vec<_> = HirTypeParam::typus_params(type_params).collect();
    if typus_params.is_empty() {
        return codegen.type_ref(enum_def_id).into_owned();
    }

    let args = match arg_style {
        UnitVariantTypeArgs::Any => vec!["any"; typus_params.len()].join(", "),
        UnitVariantTypeArgs::ParamNames => typus_params
            .iter()
            .map(|param| codegen.resolve_ident(param.name))
            .collect::<Vec<_>>()
            .join(", "),
    };
    let base = codegen.type_ref(enum_def_id);
    if base == "any" {
        "any".to_owned()
    } else {
        format!("{base}<{args}>")
    }
}

/// Emits a named TypeScript alias for a checked HIR type alias.
///
/// # Errors
///
/// Returns [`CodegenError`] when the aliased type cannot be represented in
/// TypeScript.
pub fn generate_type_alias(
    codegen: &TsCodegen<'_>,
    alias: &HirTypeAlias,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("type ");
    writer.write(&codegen.resolve_ident(alias.name));
    write_type_params(codegen, &alias.type_params, writer);
    writer.write(" = ");
    writer.write(&type_to_ts(codegen, alias.ty)?);
    writer.writeln(";");
    Ok(())
}

/// Emits a top-level constant declaration.
///
/// The initializer is generated through expression codegen so target-specific
/// intrinsics and collection forms stay centralized with expression policy.
///
/// # Errors
///
/// Returns [`CodegenError`] when the constant's type or initializer expression
/// cannot be represented in TypeScript.
pub fn generate_const(
    codegen: &TsCodegen<'_>,
    constant: &HirConst,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("const ");
    writer.write(&codegen.resolve_ident(constant.name));
    if let Some(ty) = constant.ty {
        writer.write(": ");
        writer.write(&type_to_ts(codegen, ty)?);
    }
    writer.write(" = ");
    generate_expr(codegen, &constant.value, writer)?;
    writer.writeln(";");
    Ok(())
}

/// Emits an ES module import when the import still has a TypeScript artifact.
///
/// Some `norma` modules are source-level contracts whose operations lower to
/// native JavaScript/TypeScript constructs. Those imports are elided here so the
/// generated file does not reference modules that the target runtime does not
/// need to load.
///
/// # Errors
///
/// Returns [`CodegenError`] when the path or import items cannot be resolved.
pub fn generate_import(
    codegen: &TsCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if import.target.is_some() {
        generate_target_import(codegen, import, writer);
        return Ok(());
    }
    if generate_norma_console_selective_import(codegen, import, writer) {
        return Ok(());
    }
    let path = codegen.resolve_symbol(import.path);
    // A standalone file has no provider files. Keep package imports intact, and
    // bind the standalone console operations to the runtime instead.
    if !codegen.provider_imports_carried() && !import.selective && import.items.len() == 1 {
        let binding = codegen.resolve_ident(import.items[0].alias.unwrap_or(import.items[0].name));
        if matches!(path, "norma:fault" | "faber:fault") {
            // IoFault is a type-only runtime export; unsupported fault values still
            // fail type checking rather than becoming fabricated constructors.
            writer.writeln(&format!(
                "import type * as {binding} from \"@faber/runtime\";"
            ));
            return Ok(());
        }
        if matches!(path, "norma:console" | "faber:console") {
            let runtime = format!("__faber_console_{}", import.items[0].def_id.0);
            writer.writeln(&format!(
                "import {{ console as {runtime} }} from \"@faber/runtime\";"
            ));
            writer.writeln(&format!("namespace {binding} {{"));
            for (name, member, takes_argument, fallible) in [
                ("read_bytes", "readBytes", true, false),
                ("read_bytes_async", "readBytes", true, false),
                ("read_line", "readLine", false, false),
                ("read_line_async", "readLine", false, false),
                ("write_bytes", "writeBytes", true, true),
                ("write_bytes_async", "writeBytes", true, true),
                ("print", "writeLine", true, true),
                ("write_line", "writeLine", true, true),
                ("write_line_async", "writeLine", true, true),
                ("write_partial", "writePartial", true, true),
                ("write_partial_async", "writePartial", true, true),
                ("warn_line", "warnLine", true, true),
                ("warn_line_async", "warnLine", true, true),
                ("debug_line", "debugLine", true, true),
                ("debug_line_async", "debugLine", true, true),
                ("stdin_is_tty", "stdinIsTty", false, false),
                ("stdout_is_tty", "stdoutIsTty", false, false),
                ("stderr_is_tty", "stderrIsTty", false, false),
                ("tty_size", "terminalSize", false, false),
                ("tty_key", "readTtyKey", false, false),
                ("tty_raw", "setRawMode", true, true),
            ] {
                let argument = if takes_argument { "arg" } else { "" };
                if fallible {
                    writer.writeln(&format!("export const {name} = (arg?: any) => {{ try {{ return {{ ok: true as const, value: {runtime}.{member}({argument}) }}; }} catch (__e) {{ return {{ ok: false as const, error: __e }}; }} }};"));
                } else if member == "readBytes" {
                    writer.writeln(&format!("export const {name} = (arg?: any) => {{ const bytes = {runtime}.readBytes(arg); return bytes === null ? null : Array.from(bytes); }};"));
                } else {
                    writer.writeln(&format!(
                        "export const {name} = (arg?: any) => {runtime}.{member}({argument});"
                    ));
                }
            }
            for (class, member) in [("ConsoleOut", "writePartial"), ("ConsoleErr", "writeErr")] {
                writer.writeln(&format!("export class {class} {{ sink(arg: string) {{ try {{ return {{ ok: true as const, value: {runtime}.{member}(arg) }}; }} catch (__e) {{ return {{ ok: false as const, error: __e }}; }} }} flush() {{ return {{ ok: true as const, value: undefined }}; }} }}"));
            }
            writer.writeln("export const out = new ConsoleOut();");
            writer.writeln("export const err = new ConsoleErr();");
            writer.writeln("}");
            return Ok(());
        }
    }
    if matches!(path, "norma:text" | "faber:text")
        && !import.selective
        && import.items.len() == 1
        && !codegen.import_binding_is_used(import.items[0].def_id)
    {
        // Single-file TS emission has no project builder to carry the provider
        // module; a dead namespace binding needs no import or runtime module.
        return Ok(());
    }

    // WHY: HIR import paths keep the `norma:` colon form, so the elision
    // matches `norma:time` / `norma:json`; a slash spelling never reaches here.
    // A built Node project emits the provider module each namespace binding
    // calls into, so those imports are kept there.
    if !codegen.provider_imports_carried()
        && matches!(
            path,
            "norma:time" | "faber:time" | "norma:json" | "faber:json"
        )
    {
        return Ok(());
    }

    // Library module imports (`tela:dom`, `triga:graph/object`) emit as
    // namespace imports with a deterministic relative ESM path
    // (`./tela-dom.js`, `./triga-graph-object.js`) so CLI-emitted library
    // TypeScript resolves under `tsc`. Bare `tela:dom` specifiers do not.
    // Qualified references from `TsCodegen::type_ref` then resolve through
    // the namespace binding.
    // EOT-2W: selective items are value bindings, never namespaces — they
    // keep the named-import form below even when the specifier is a library
    // module and the list has a single member.
    if !import.selective && import.items.len() == 1 {
        let binding = import.items[0].alias.unwrap_or(import.items[0].name);
        if let Some(relative) = library_specifier_to_relative(path) {
            writer.write("import * as ");
            writer.write(&codegen.resolve_ident(binding));
            writer.write(" from ");
            writer.write(&format!("{relative:?}"));
            writer.writeln(";");
            return Ok(());
        }
    }

    // Sibling units and Norma modules are separate ES modules of a built Node
    // project: the specifier carries the `.js` extension NodeNext resolution
    // requires (tsc maps it to the `.ts` source), and a namespace import binds
    // the module so `shapes.Circle` resolves as both a value and a type.
    let specifier = module_specifier(path);
    if !import.selective && import.items.len() == 1 && specifier != path {
        let binding = import.items[0].alias.unwrap_or(import.items[0].name);
        writer.write("import * as ");
        writer.write(&codegen.resolve_ident(binding));
        writer.write(" from ");
        writer.write(&format!("{specifier:?}"));
        writer.writeln(";");
        return Ok(());
    }

    // D1.4: a selective binding of a compiler-supplied contract (ordering
    // D1.4, sinking 0c4d3dc1) imports nothing; the compiler supplies it.
    let items: Vec<_> = import
        .items
        .iter()
        .filter(|item| {
            !codegen
                .types
                .ordering_contract_bindings
                .contains(&item.def_id)
                && !codegen
                    .types
                    .sinking_contract_bindings
                    .contains(&item.def_id)
        })
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    writer.write("import { ");
    for (idx, item) in items.into_iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        // A name the target reserves is exported under its source spelling and
        // bound here under the sanitized one.
        let exported = codegen.resolve_symbol(item.name);
        let local = codegen.resolve_ident(item.alias.unwrap_or(item.name));
        if codegen.is_type_only_import(item.def_id) {
            writer.write("type ");
        }
        if exported == local {
            writer.write(&local);
        } else {
            writer.write(&format!("{exported} as {local}"));
        }
    }
    writer.write(" } from ");
    writer.write(&format!("{specifier:?}"));
    writer.writeln(";");
    Ok(())
}

/// Inline the TypeScript runtime's native console operations for selective
/// `norma:console` imports. The corpus and single-file emitter do not carry a
/// separately compiled Norma provider module, so these imports must bind to
/// the runtime surface rather than a missing `./norma-console.js` artifact.
fn generate_norma_console_selective_import(
    codegen: &TsCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) -> bool {
    if !import.selective
        || !matches!(
            codegen.resolve_symbol(import.path),
            "norma:console" | "faber:console"
        )
    {
        return false;
    }
    let Some(first) = import.items.first() else {
        return false;
    };
    let Some(members) = import
        .items
        .iter()
        .map(|item| {
            let runtime_member = match codegen.resolve_symbol(item.name) {
                "read_bytes" | "read_bytes_async" => ("readBytes", true),
                "read_line" | "read_line_async" => ("readLine", false),
                "write_bytes" | "write_bytes_async" => ("writeBytes", true),
                "write_line" | "write_line_async" | "print" => ("writeLine", true),
                "write_partial" | "write_partial_async" => ("writePartial", true),
                "warn_line" | "warn_line_async" => ("warnLine", true),
                "debug_line" | "debug_line_async" => ("debugLine", true),
                "stdin_is_tty" => ("stdinIsTty", false),
                "stdout_is_tty" => ("stdoutIsTty", false),
                "stderr_is_tty" => ("stderrIsTty", false),
                _ => return None,
            };
            Some((item, runtime_member))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let console = format!("__faber_console_{}", first.def_id.0);
    writer.writeln(&format!(
        "import {{ console as {console} }} from \"@faber/runtime\";"
    ));
    // The shim's failure position names `IoFault`; no compiled Norma module
    // declares it here, so the runtime supplies the type.
    writer.writeln("import type { IoFault } from \"@faber/runtime\";");
    for (item, (runtime_member, takes_argument)) in members {
        let binding = codegen.resolve_def(item.def_id);
        let invocation = if takes_argument {
            format!("{console}.{runtime_member}(args[0])")
        } else {
            format!("{console}.{runtime_member}()")
        };
        writer.writeln(&format!(
            "const {binding}: (...args: any[]) => any = (...args: any[]) => {{ try {{ return {{ ok: true as const, value: {invocation} }}; }} catch (__e) {{ return {{ ok: false as const, error: __e }}; }} }};"
        ));
    }
    true
}

/// The ES module specifier a source import path emits as.
///
/// A relative sibling path gains `.js`; a Norma module (`norma:text`,
/// `norma:fs/path`) becomes the project-relative `./norma-text.js` /
/// `./norma-fs-path.js` module the built project carries. Any other path is
/// copied unchanged.
fn module_specifier(path: &str) -> String {
    if path.starts_with("./") || path.starts_with("../") {
        let has_extension = [".js", ".mjs", ".cjs", ".ts", ".json"]
            .iter()
            .any(|extension| path.ends_with(extension));
        return if has_extension {
            path.to_owned()
        } else {
            format!("{path}.js")
        };
    }
    if let Some(module) = path
        .strip_prefix("norma:")
        .or_else(|| path.strip_prefix("faber:"))
    {
        return format!("./norma-{}.js", module.replace('/', "-"));
    }
    path.to_owned()
}

/// Emit a target-native import (`import ts "node:fs" let fs`) in ES module
/// form, with the specifier copied verbatim.
///
/// A one-item, nonselective target import binds its specifier as a namespace
/// (`import * as fs from "node:fs"`), including when the binding has no alias.
/// A selection or a renamed single item emits a named import
/// (`import { a, b as c } from "x"`).
fn generate_target_import(codegen: &TsCodegen<'_>, import: &HirImport, writer: &mut CodeWriter) {
    let path = codegen.resolve_symbol(import.path);
    let spec = js_string_literal(path);
    if path.starts_with("node:") {
        writer.writeln(
            "// @ts-ignore TS2307: the corpus build does not install Node's type declarations.",
        );
    }
    let plain = !import.selective && import.items.len() == 1;
    if plain {
        let item = &import.items[0];
        let binding = codegen.resolve_def(item.def_id);
        match item.alias {
            None => {
                writer.write(&format!("import * as {binding} from {spec};"));
                writer.newline();
                return;
            }
            Some(alias) if alias == item.name => {
                writer.write(&format!("import * as {binding} from {spec};"));
                writer.newline();
                return;
            }
            Some(_) => {}
        }
    }
    writer.write("import { ");
    for (idx, item) in import.items.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(item.name));
        writer.write(" as ");
        writer.write(codegen.resolve_def(item.def_id));
    }
    writer.write(&format!(" }} from {spec};"));
    writer.newline();
}

/// A JavaScript string literal for a verbatim specifier: quotes, backslashes
/// and control characters are escaped so the module specifier cannot end the
/// literal early.
fn js_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            ch if ch.is_control() => {
                write!(out, "\\u{:04x}", ch as u32).ok();
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn write_type_params(codegen: &TsCodegen<'_>, params: &[HirTypeParam], writer: &mut CodeWriter) {
    write_type_params_excluding(codegen, params, &FxHashSet::default(), writer);
}

/// Write the TypeScript `<...>` list for `params`, omitting the type parameters
/// that travel as run-time edge-policy parameters.
fn write_type_params_excluding(
    codegen: &TsCodegen<'_>,
    params: &[HirTypeParam],
    exclude: &FxHashSet<Symbol>,
    writer: &mut CodeWriter,
) {
    let typus_params: Vec<_> = HirTypeParam::typus_params(params)
        .filter(|param| !exclude.contains(&param.name))
        .collect();
    if typus_params.is_empty() {
        return;
    }
    writer.write("<");
    for (idx, param) in typus_params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.resolve_ident(param.name));
        // D1.1 bound: `T extends A<T> & B`, so bound members type-check on
        // `T` under tsc. A bound whose argument has no TS spelling erases.
        // The ordering bound (D1.4) erases: built-ins conform without a
        // `compare` member, and bound calls go through the compare helper.
        if let HirTypeParamConstraint::Implements(bounds) = &param.constraint
            && let Some(rendered) = bounds
                .iter()
                .filter(|bound| {
                    !codegen.is_ordering_contract(bound.contract)
                        && !codegen.is_sinking_contract(bound.contract)
                })
                .map(|bound| contract_ref_to_ts(codegen, bound))
                .collect::<Option<Vec<_>>>()
            && !rendered.is_empty()
        {
            writer.write(" extends ");
            writer.write(&rendered.join(" & "));
        }
    }
    writer.write(">");
}

/// `Contract` or `Contract<A, B>` in TS type syntax (D1.2).
fn contract_ref_to_ts(codegen: &TsCodegen<'_>, contract: &ContractRef) -> Option<String> {
    let mut out = codegen.type_ref(contract.contract).into_owned();
    if !contract.args.is_empty() {
        let args = contract
            .args
            .iter()
            .map(|arg| type_to_ts(codegen, *arg).ok())
            .collect::<Option<Vec<_>>>()?;
        out.push('<');
        out.push_str(&args.join(", "));
        out.push('>');
    }
    Some(out)
}

/// The emitted name of the one-element box that carries a `mut` parameter, or
/// `None` for an ordinary parameter.
///
/// Every non-optional `mut` parameter needs the box: a rebind inside the body
/// must publish the new value to the caller, and a TypeScript parameter is a
/// binding, not a reference. A reference carrier (array, tensor, map, struct)
/// already shares its object, but `fn f(mut xs list<int>) { xs ← [9] }` still
/// needs the box to hand the new list back.
pub(crate) fn mut_box_name(codegen: &TsCodegen<'_>, param: &HirParam) -> Option<String> {
    (param.mode == HirParamMode::Mut && !param.optional).then(|| {
        format!(
            "__faber_box_{}",
            codegen.binding_ident(param.def_id, param.name)
        )
    })
}

/// The `mut` parameters of `func` and their emitted box names.
pub(crate) fn mut_param_boxes(
    codegen: &TsCodegen<'_>,
    params: &[HirParam],
) -> FxHashMap<DefId, String> {
    params
        .iter()
        .filter_map(|param| mut_box_name(codegen, param).map(|name| (param.def_id, name)))
        .collect()
}

/// Emit the body-entry `let name: T = box[0];` lines for boxed `mut`
/// parameters, so the body reads and writes the plain local while the box
/// stays in sync through the statement emitters.
pub(crate) fn write_mut_box_prologue(
    codegen: &TsCodegen<'_>,
    params: &[HirParam],
    boxes: &FxHashMap<DefId, String>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for param in params {
        let Some(box_name) = boxes.get(&param.def_id) else {
            continue;
        };
        let name = codegen.binding_ident(param.def_id, param.name);
        writer.write(&format!("let {name}: "));
        writer.write(&type_to_ts(codegen, param.ty)?);
        writer.write(&format!(" = {box_name}[0];"));
        writer.newline();
    }
    Ok(())
}

fn write_params(
    codegen: &TsCodegen<'_>,
    params: &[HirParam],
    size_params: &[(String, &'static str)],
    policy_params: &[String],
    word_params: &[String],
    cli_args: Option<(&HirParam, &str)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    let mut first = true;
    for (name, ts_ty) in size_params {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(name);
        writer.write(": ");
        writer.write(ts_ty);
    }
    for name in policy_params {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(name);
        writer.write(": tensor.TensorEdgePolicy");
    }
    for name in word_params {
        if !first {
            writer.write(", ");
        }
        first = false;
        writer.write(name);
        writer.write(": string");
    }
    for param in params {
        if !first {
            writer.write(", ");
        }
        first = false;
        // A scalar `mut` parameter arrives in a one-element box so a rebind in
        // the body reaches the caller (TypeScript passes a scalar by value).
        if let Some(box_name) = mut_box_name(codegen, param) {
            writer.write(&box_name);
            writer.write(": Array<");
            writer.write(&type_to_ts(codegen, param.ty)?);
            writer.write(">");
            continue;
        }
        writer.write(&codegen.binding_ident(param.def_id, param.name));
        writer.write(": ");
        writer.write(&type_to_ts(codegen, param.ty)?);
        if param.optional {
            if let Some(default) = &param.default {
                writer.write(" = ");
                generate_expr(codegen, default, writer)?;
            } else {
                writer.write(" | null = null");
            }
        }
    }
    if let Some((param, cli_args_type)) = cli_args {
        if !first {
            writer.write(", ");
        }
        writer.write(&codegen.binding_ident(param.def_id, param.name));
        writer.write(": ");
        writer.write(cli_args_type);
    }
    writer.write(")");
    Ok(())
}

fn return_type_to_ts(
    codegen: &TsCodegen<'_>,
    ret_ty: TypeId,
    err_ty: Option<TypeId>,
    is_async: bool,
    is_generator: bool,
) -> Result<String, CodegenError> {
    if is_generator {
        let generator = if is_async {
            "AsyncGenerator"
        } else {
            "Generator"
        };
        let yield_ty = type_to_ts(codegen, ret_ty)?;
        if let Some(err_ty) = err_ty {
            codegen.note_result_namespace();
            return Ok(format!(
                "{generator}<{yield_ty}, result.Result<void, {}>, unknown>",
                type_to_ts(codegen, err_ty)?
            ));
        }
        return Ok(format!("{generator}<{yield_ty}, void, unknown>"));
    }
    let rendered = if let Some(err_ty) = err_ty {
        codegen.note_result_namespace();
        format!(
            "result.Result<{}, {}>",
            type_to_ts(codegen, ret_ty)?,
            type_to_ts(codegen, err_ty)?
        )
    } else {
        type_to_ts(codegen, ret_ty)?
    };
    if !is_async || matches!(codegen.types.get(ret_ty), Type::Promise(_)) {
        return Ok(rendered);
    }
    Ok(format!("Promise<{rendered}>"))
}

#[cfg(test)]
#[path = "decl_test.rs"]
mod tests;
