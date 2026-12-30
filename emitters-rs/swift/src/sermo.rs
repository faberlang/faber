//! Conversation (`sermo` / `call` / `answer`) emission and Swift host bridge.
//!
//! Emits:
//! - `HirExpressionKind::Route` as `FaberSermo.open("<route>"[, opener: <expr>])`.
//! - `sermo ↦ T [⊥ recovery]` materialization calls through `FaberSermo`.
//! - `faberInstallRoutes()` registering every Faber-served `answer '<route>' (...)`
//!   handler into `FaberSermo.installRoutes(_:)`.
//! - `protocol FaberHost` + `installFaberHost(_:)` for every bodiless
//!   `answer '<route>' (...) external` contract so Swift hosts get typed,
//!   compile-time checked dispatch alongside `FaberSermo.hostDispatch`.

use crate::SwiftCodegen;
use crate::expr::generate_expr;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirModule,
};
use radix_types::{AppliedArg, Primitive, Type, TypeId};
use std::collections::{BTreeMap, BTreeSet};

/// A compiled Faber-served `answer` route entry, ready to register in `faberInstallRoutes()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServedRouteInfo {
    /// Canonical route string (`@owner/pkg:name` or `prefix:name`).
    pub route: String,
    /// Swift callable expression (e.g. `__answer_0` or `Module.__answer_0`).
    pub swift_callee: String,
    /// Optional Swift argument label (`Some("name")` or `None` for unlabeled/package-member).
    pub param_label: Option<String>,
    /// Optional opener Swift type (`None` for zero-arg handlers).
    pub param_swift_ty: Option<String>,
    /// Whether the opener type is Swift optional (`T?`), requiring `decodeOptionalOpener`.
    pub param_is_optional: bool,
    /// Inner non-optional Swift type when `param_is_optional` is true.
    pub param_inner_swift_ty: Option<String>,
    /// Whether the opener parameter uses Swift `inout` (`mut` non-boxed param).
    pub param_is_inout: bool,
    /// Whether the Swift handler is `throws`.
    pub is_failable: bool,
    /// Whether the Swift handler returns a non-`Void` value.
    pub returns_value: bool,
}

/// A compiled bodiless `answer ... external` host contract entry, ready for `protocol FaberHost`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalRouteInfo {
    /// Canonical route string (`@owner/pkg:name` or `prefix:name`).
    pub route: String,
    /// Optional parameter label for readability in the generated Swift protocol.
    pub param_name: Option<String>,
    /// Optional opener Swift type (`None` for zero-arg routes).
    pub param_swift_ty: Option<String>,
    /// Whether the opener type is Swift optional (`T?`).
    pub param_is_optional: bool,
    /// Inner non-optional Swift type when `param_is_optional` is true.
    pub param_inner_swift_ty: Option<String>,
    /// Return Swift type (`Void` when omitted or void).
    pub return_swift_ty: String,
    /// Whether the route returns a non-`Void` value.
    pub returns_value: bool,
}

/// Compiler-injected conversation frame nominal names.
#[must_use]
pub fn is_frame_type_name(name: &str) -> bool {
    matches!(name, "sermo" | "meus" | "tuus" | "scrinium" | "status")
}

/// Map a compiler-injected conversation frame nominal (or its generic application)
/// to its `FaberRuntime` Swift type, returning `Ok(None)` for ordinary user types.
///
/// # Errors
///
/// Returns `CodegenError` if a generic type argument cannot be lowered to Swift.
pub fn frame_type_to_swift(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    applied_args: Option<&[AppliedArg]>,
) -> Result<Option<String>, CodegenError> {
    let raw = codegen.resolve_def_raw(def_id);
    if !is_frame_type_name(raw) {
        return Ok(None);
    }
    codegen.uses_sermo_runtime.set(true);
    match raw {
        "sermo" | "meus" | "tuus" => Ok(Some("FaberSermo".to_owned())),
        "status" => Ok(Some("FaberSermoStatus".to_owned())),
        "scrinium" => {
            let elem = applied_args
                .and_then(|args| {
                    args.iter().find_map(|arg| match arg {
                        AppliedArg::Type(ty) => Some(*ty),
                        AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                    })
                })
                .map(|ty| type_to_swift(codegen, ty))
                .transpose()?;
            let inner = elem.unwrap_or_else(|| "Any".to_owned());
            Ok(Some(format!("FaberSermoScrinium<{inner}>")))
        }
        _ => Ok(None),
    }
}

/// Whether `expr` evaluates to a `sermo` conversation handle.
#[must_use]
pub fn is_sermo_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if matches!(expr.kind, HirExpressionKind::Route { .. }) {
        return true;
    }
    let Some(ty) = expr.ty else {
        return false;
    };
    is_sermo_type(codegen, ty)
}

fn is_sermo_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Struct(def_id) => return codegen.resolve_def_raw(*def_id) == "sermo",
            Type::Applied(base, _) => ty = *base,
            _ => return false,
        }
    }
}

/// Emit `call '<route>' [(opener)]` as `FaberSermo.open("<route>"[, opener: <expr>])`.
///
/// # Errors
///
/// Returns `CodegenError` if the opener expression fails to emit.
pub fn generate_route_expr(
    codegen: &SwiftCodegen<'_>,
    route: radix_lexer::Symbol,
    opener: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_sermo_runtime.set(true);
    let route_str = codegen.resolve_symbol(route);
    writer.write("FaberSermo.open(");
    writer.write(&swift_string_literal(route_str));
    if let Some(arg) = opener {
        writer.write(", opener: ");
        generate_expr(codegen, arg, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// One registered `@ conversion` row declared in this unit.
#[derive(Clone, Copy)]
pub(crate) struct ConversionRow {
    pub(crate) def_id: DefId,
    pub(crate) source: TypeId,
    pub(crate) destination: TypeId,
}

#[derive(Clone, Copy)]
enum FrameFaultRoute {
    Direct,
    Row(DefId),
}

/// Collect one-parameter `@ conversion` functions declared in `hir`.
pub(crate) fn collect_conversion_rows(
    hir: &HirModule,
    interner: &radix_lexer::Interner,
) -> Vec<ConversionRow> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            if func.params.len() != 1
                || !item
                    .annotations
                    .iter()
                    .any(|annotation| interner.resolve(annotation.family) == "conversio")
            {
                return None;
            }
            Some(ConversionRow {
                def_id: item.def_id,
                source: func.params[0].ty,
                destination: func.ret_ty?,
            })
        })
        .collect()
}

const SERMO_FAULT_RECORD_EXPR: &str = "(error as? FaberSermoFault).map { _faberSermoFault in FaberValor.tabula([\"kind\": .textus(_faberSermoFault.kind), \"path\": .textus(_faberSermoFault.path ?? \"\")]) } ?? FaberValor.tabula([\"kind\": .textus(\"\"), \"path\": .textus(\"\")])";

fn frame_fault_route(codegen: &SwiftCodegen<'_>) -> Option<(FrameFaultRoute, TypeId)> {
    let err_ty = codegen.current_err_ty()?;
    let peeled = peel_alias_ref(codegen, err_ty);
    match codegen.types.get(peeled) {
        // Preserve Swift's existing textus/ignotum handling via FaberRuntimeError.message(from:).
        Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Unknown)
        | Type::BoundedAscii { .. } => return None,
        Type::Primitive(Primitive::Value) => return Some((FrameFaultRoute::Direct, err_ty)),
        _ => {}
    }
    let valor = codegen.types.primitive(Primitive::Value);
    codegen
        .conversion_rows
        .iter()
        .find(|row| {
            codegen.types.equals(row.source, valor) && codegen.types.equals(row.destination, err_ty)
        })
        .map(|row| (FrameFaultRoute::Row(row.def_id), err_ty))
}

fn sermo_read_return_swift(
    codegen: &SwiftCodegen<'_>,
    target_ty: TypeId,
) -> Result<String, CodegenError> {
    match codegen.types.get(target_ty) {
        Type::Primitive(Primitive::Void) => Ok("Void".to_owned()),
        Type::Primitive(Primitive::String | Primitive::Ascii) => Ok("String".to_owned()),
        Type::Primitive(Primitive::Bool) => Ok("Bool".to_owned()),
        Type::Primitive(Primitive::Int | Primitive::Signed) => Ok("Int".to_owned()),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64) => {
            Ok("Double".to_owned())
        }
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
            Ok("Float".to_owned())
        }
        _ => {
            if let Some(inner_ty) = optional_inner_type(codegen, target_ty) {
                let inner_swift = type_to_swift(codegen, inner_ty)?;
                Ok(format!("{inner_swift}?"))
            } else {
                type_to_swift(codegen, target_ty)
            }
        }
    }
}

fn write_mapped_sermo_read(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    route: FrameFaultRoute,
    err_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_void = matches!(
        codegen.types.get(target_ty),
        Type::Primitive(Primitive::Void)
    );
    let ret_swift = sermo_read_return_swift(codegen, target_ty)?;
    let peeled_err = peel_alias_ref(codegen, err_ty);
    let err_is_nominal = matches!(
        codegen.types.get(peeled_err),
        Type::Struct(_) | Type::Enum(_) | Type::Interface(_)
    );
    writer.write(&format!("try ({{ () throws -> {ret_swift} in do {{ "));
    if !is_void {
        writer.write("return ");
    }
    writer.write("try ");
    write_sermo_read_inner(codegen, source, target_ty, writer)?;
    writer.write(" } ");
    match route {
        FrameFaultRoute::Direct => {
            writer.write("catch { if let _faberFault = error as? FaberRuntimeError, case .value(let _faberPayload) = _faberFault, _faberPayload is FaberValor { throw _faberFault }; throw FaberRuntimeError.value(");
            writer.write(SERMO_FAULT_RECORD_EXPR);
            writer.write(") }");
        }
        FrameFaultRoute::Row(row_def_id) => {
            let err_swift = type_to_swift(codegen, err_ty)?;
            let row_name = codegen.resolve_def(row_def_id);
            let row_arg_label = if codegen.is_package_member_mode() {
                String::new()
            } else {
                codegen
                    .callable_labels(row_def_id)
                    .and_then(|labels| labels.first())
                    .and_then(|label| *label)
                    .map_or_else(String::new, |sym| {
                        let raw = codegen.resolve_symbol(sym);
                        if raw == "?" {
                            String::new()
                        } else {
                            format!("{raw}: ")
                        }
                    })
            };
            let row_try = if codegen.is_failable_def(row_def_id) {
                "try "
            } else {
                ""
            };
            if err_is_nominal {
                writer.write(&format!(
                    "catch let _faberFault as {err_swift} {{ throw _faberFault }} catch {{ throw {row_try}{row_name}({row_arg_label}{SERMO_FAULT_RECORD_EXPR}) }}"
                ));
            } else {
                writer.write(&format!(
                    "catch {{ if FaberRuntimeError.tryUnwrap(error, as: {err_swift}.self) != nil {{ throw error }}; throw FaberRuntimeError.value({row_try}{row_name}({row_arg_label}{SERMO_FAULT_RECORD_EXPR})) }}"
                ));
            }
        }
    }
    writer.write(" }())");
    Ok(())
}

/// Emit `sermo ↦ T [⊥ recovery]` using `FaberSermo` materializers.
///
/// # Errors
///
/// Returns `CodegenError` if the source, target type, or recovery expression fails to emit.
pub fn generate_sermo_conversion(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_sermo_runtime.set(true);
    let HirConversionTarget::Type(target_ty) = target;

    let peeled = peel_alias_ref(codegen, *target_ty);
    let is_void = matches!(codegen.types.get(peeled), Type::Primitive(Primitive::Void));

    if let Some(rec) = recovery {
        if is_void {
            writer.write("({ do { try (");
            generate_expr(codegen, source, writer)?;
            writer.write(").readVoid() } catch { _ = ");
            generate_expr(codegen, rec, writer)?;
            writer.write(" } }())");
            return Ok(());
        }
        writer.write("((try? ");
        let prev = codegen.in_call_default.replace(true);
        let inner_result = write_sermo_read_inner(codegen, source, peeled, writer);
        codegen.in_call_default.set(prev);
        inner_result?;
        writer.write(") ?? (");
        generate_expr(codegen, rec, writer)?;
        writer.write("))");
        return Ok(());
    }

    if codegen.in_call_default.get() {
        write_sermo_read_inner(codegen, source, peeled, writer)?;
    } else if codegen.can_throw() {
        if let Some((route, err_ty)) = frame_fault_route(codegen) {
            write_mapped_sermo_read(codegen, source, peeled, route, err_ty, writer)?;
        } else {
            writer.write("try ");
            write_sermo_read_inner(codegen, source, peeled, writer)?;
        }
    } else {
        codegen.uses_try_bang.set(true);
        writer.write("faberTryBang { try ");
        write_sermo_read_inner(codegen, source, peeled, writer)?;
        writer.write(" }");
    }
    Ok(())
}

fn write_sermo_read_inner(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.types.get(target_ty) {
        Type::Primitive(Primitive::Void) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").readVoid()");
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").readText()");
        }
        Type::Primitive(Primitive::Bool) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").readBool()");
        }
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").readInt()");
        }
        Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, _)
        | Type::Primitive(Primitive::Unsigned) => {
            let swift_ty = type_to_swift(codegen, target_ty)?;
            writer.write(&format!("{swift_ty}(("));
            generate_expr(codegen, source, writer)?;
            writer.write(").readInt())");
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").readFloat()");
        }
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
            writer.write("Float((");
            generate_expr(codegen, source, writer)?;
            writer.write(").readFloat())");
        }
        _ => {
            if let Some(inner_ty) = optional_inner_type(codegen, target_ty) {
                let inner_swift = type_to_swift(codegen, inner_ty)?;
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(&format!(").readOptional({inner_swift}.self)"));
            } else {
                let swift_ty = type_to_swift(codegen, target_ty)?;
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(&format!(").readValue({swift_ty}.self)"));
            }
        }
    }
    Ok(())
}

/// Collect every Faber-served `answer '<route>' (...) { … }` declaration in `hir`.
///
/// # Errors
///
/// Returns `CodegenError` if a handler's parameter type cannot be rendered in Swift.
pub fn collect_served_routes(
    codegen: &SwiftCodegen<'_>,
    hir: &HirModule,
    namespace: Option<&str>,
) -> Result<Vec<ServedRouteInfo>, CodegenError> {
    let mut routes = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if func.body.is_none() || item.is_external_route(codegen.names.interner()) {
            continue;
        }
        let Some(route_sym) = item
            .annotations
            .iter()
            .find_map(|ann| ann.ad_route(codegen.names.interner()))
        else {
            continue;
        };
        let route = codegen.resolve_symbol(route_sym).to_owned();
        let ident = codegen.resolve_ident(func.name);
        let swift_callee = match namespace {
            Some(ns) => format!("{ns}.{ident}"),
            None => ident.into_owned(),
        };
        let (param_label, param_swift_ty, param_is_optional, param_inner_swift_ty) =
            describe_opener_param(codegen, item.def_id, func, namespace)?;
        let param_is_inout = func.params.first().is_some_and(|param| {
            let (marker, _) = codegen.types.peel_access_marker(param.ty);
            (matches!(param.mode, radix_hir::HirParamMode::Mut)
                || matches!(marker, Some(radix_types::AccessMarker::Mut)))
                && !codegen.boxed_collection_locals.contains(&param.def_id)
                && crate::types::payload_needs_inout(codegen, param.ty)
        });
        let returns_value = func_returns_value(codegen, func);
        routes.push(ServedRouteInfo {
            route,
            swift_callee,
            param_label,
            param_swift_ty,
            param_is_optional,
            param_inner_swift_ty,
            param_is_inout,
            is_failable: codegen.is_failable_def(item.def_id),
            returns_value,
        });
    }
    routes.sort_by(|a, b| a.route.cmp(&b.route));
    Ok(routes)
}

/// Collect every bodiless `answer '<route>' (...) external` host contract in `hir`.
///
/// # Errors
///
/// Returns `CodegenError` if a route's opener or return type cannot be rendered in Swift.
pub fn collect_external_routes(
    codegen: &SwiftCodegen<'_>,
    hir: &HirModule,
    namespace: Option<&str>,
) -> Result<Vec<ExternalRouteInfo>, CodegenError> {
    let mut routes = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if !item.is_external_route(codegen.names.interner()) {
            continue;
        }
        let Some(route_sym) = item
            .annotations
            .iter()
            .find_map(|ann| ann.ad_route(codegen.names.interner()))
        else {
            continue;
        };
        let route = codegen.resolve_symbol(route_sym).to_owned();
        let (param_name, param_swift_ty, param_is_optional, param_inner_swift_ty) =
            describe_opener_param(codegen, item.def_id, func, namespace)?;
        let returns_value = func_returns_value(codegen, func);
        let return_swift_ty = if returns_value {
            match func.ret_ty {
                Some(ty) => qualify_member_type(codegen, ty, namespace)?,
                None => "Void".to_owned(),
            }
        } else {
            "Void".to_owned()
        };
        routes.push(ExternalRouteInfo {
            route,
            param_name,
            param_swift_ty,
            param_is_optional,
            param_inner_swift_ty,
            return_swift_ty,
            returns_value,
        });
    }
    routes.sort_by(|a, b| a.route.cmp(&b.route));
    Ok(routes)
}

/// Emit `faberInstallRoutes()`, `protocol FaberHost`, and `installFaberHost(_:)`
/// when the module/package has served or external routes.
///
/// Returns `(has_served_routes, has_external_routes)`.
pub fn generate_route_support(
    codegen: &SwiftCodegen<'_>,
    served: &[ServedRouteInfo],
    external: &[ExternalRouteInfo],
    writer: &mut CodeWriter,
) -> (bool, bool) {
    let access = if codegen.is_library_mode() {
        "public "
    } else {
        ""
    };

    let mut merged_served: BTreeMap<&str, &ServedRouteInfo> = BTreeMap::new();
    for entry in served {
        merged_served.insert(entry.route.as_str(), entry);
    }

    let has_served = !merged_served.is_empty();
    if has_served {
        codegen.uses_sermo_runtime.set(true);
        writer.writeln(&format!("{access}func faberInstallRoutes() {{"));
        writer.indented(|writer| {
            writer.writeln("FaberSermo.installRoutes([");
            writer.indented(|writer| {
                for entry in merged_served.values() {
                    let route_lit = swift_string_literal(&entry.route);
                    writer.writeln(&format!("{route_lit}: {{ _opener in"));
                    writer.indented(|writer| {
                        let call_arg = if let Some(swift_ty) = &entry.param_swift_ty {
                            let binding_kw = if entry.param_is_inout { "var" } else { "let" };
                            if entry.param_is_optional
                                && let Some(inner_ty) = &entry.param_inner_swift_ty
                            {
                                writer.writeln(&format!(
                                    "{binding_kw} _arg: {swift_ty} = try FaberSermo.decodeOptionalOpener(_opener, as: {inner_ty}.self, route: {route_lit})"
                                ));
                            } else {
                                writer.writeln(&format!(
                                    "{binding_kw} _arg: {swift_ty} = try FaberSermo.decodeOpener(_opener, as: {swift_ty}.self, route: {route_lit})"
                                ));
                            }
                            let arg_ref = if entry.param_is_inout { "&_arg" } else { "_arg" };
                            match &entry.param_label {
                                Some(label) => format!("{label}: {arg_ref}"),
                                None => arg_ref.to_owned(),
                            }
                        } else {
                            String::new()
                        };
                        let try_prefix = if entry.is_failable { "try " } else { "" };
                        let call = format!("{try_prefix}{}({call_arg})", entry.swift_callee);
                        if entry.returns_value {
                            writer.writeln(&format!("return {call}"));
                        } else {
                            writer.writeln(&call);
                            writer.writeln("return nil");
                        }
                    });
                    writer.writeln("},");
                }
            });
            writer.writeln("])");
        });
        writer.writeln("}");
        writer.newline();
    }

    let mut merged_external: BTreeMap<&str, &ExternalRouteInfo> = BTreeMap::new();
    for entry in external {
        merged_external.entry(entry.route.as_str()).or_insert(entry);
    }

    let has_external = !merged_external.is_empty();
    if has_external {
        codegen.uses_sermo_runtime.set(true);
        let methods = assign_host_method_names(&merged_external);

        writer.writeln(&format!("{access}protocol FaberHost {{"));
        writer.indented(|writer| {
            for (entry, method_name) in &methods {
                let param_sig = match (&entry.param_name, &entry.param_swift_ty) {
                    (Some(name), Some(ty)) => {
                        format!("_ {}: {ty}", crate::ident::swift_ident(name))
                    }
                    (None, Some(ty)) => format!("_ arg: {ty}"),
                    _ => String::new(),
                };
                let ret_sig = if entry.returns_value {
                    format!(" -> {}", entry.return_swift_ty)
                } else {
                    String::new()
                };
                writer.writeln(&format!("func {method_name}({param_sig}) throws{ret_sig}"));
            }
        });
        writer.writeln("}");
        writer.newline();

        writer.writeln(&format!(
            "{access}func installFaberHost(_ host: any FaberHost) {{"
        ));
        writer.indented(|writer| {
            writer.writeln("FaberSermo.installHost { route, _opener in");
            writer.indented(|writer| {
                writer.writeln("switch route {");
                for (entry, method_name) in &methods {
                    let route_lit = swift_string_literal(&entry.route);
                    writer.writeln(&format!("case {route_lit}:"));
                    writer.indented(|writer| {
                        let call_arg = if let Some(swift_ty) = &entry.param_swift_ty {
                            if entry.param_is_optional
                                && let Some(inner_ty) = &entry.param_inner_swift_ty
                            {
                                writer.writeln(&format!(
                                    "let _arg: {swift_ty} = try FaberSermo.decodeOptionalOpener(_opener, as: {inner_ty}.self, route: {route_lit})"
                                ));
                            } else {
                                writer.writeln(&format!(
                                    "let _arg: {swift_ty} = try FaberSermo.decodeOpener(_opener, as: {swift_ty}.self, route: {route_lit})"
                                ));
                            }
                            "_arg"
                        } else {
                            ""
                        };
                        if entry.returns_value {
                            writer.writeln(&format!("return try host.{method_name}({call_arg})"));
                        } else {
                            writer.writeln(&format!("try host.{method_name}({call_arg})"));
                            writer.writeln("return nil");
                        }
                    });
                }
                writer.writeln("default:");
                writer.indented(|writer| {
                    writer.writeln("throw FaberSermoFault(kind: \"unavailable\", message: \"unsupported ad route: \\(route)\")");
                });
                writer.writeln("}");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        writer.newline();
    }

    (has_served, has_external)
}

fn describe_opener_param(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    namespace: Option<&str>,
) -> Result<(Option<String>, Option<String>, bool, Option<String>), CodegenError> {
    let Some(param) = func.params.first() else {
        return Ok((None, None, false, None));
    };
    let raw_name = codegen.resolve_symbol(param.name);
    let is_name_hole = raw_name == "?";
    let omit_label = namespace.is_some()
        || is_name_hole
        || codegen
            .callable_labels(def_id)
            .and_then(|labels| labels.first())
            .is_some_and(Option::is_none);
    let label = (!omit_label).then(|| raw_name.to_owned());
    let param_ty = peel_alias_ref(codegen, param.ty);
    if let Some(inner_ty) = optional_inner_type(codegen, param_ty) {
        let inner_swift = qualify_member_type(codegen, inner_ty, namespace)?;
        let full_swift = if inner_swift.contains("->") {
            format!("({inner_swift})?")
        } else {
            format!("{inner_swift}?")
        };
        Ok((label, Some(full_swift), true, Some(inner_swift)))
    } else {
        let full_swift = qualify_member_type(codegen, param_ty, namespace)?;
        Ok((label, Some(full_swift), false, None))
    }
}

fn qualify_member_type(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
    namespace: Option<&str>,
) -> Result<String, CodegenError> {
    let rendered = type_to_swift(codegen, ty)?;
    let Some(ns) = namespace else {
        return Ok(rendered);
    };
    let peeled = peel_alias_ref(codegen, ty);
    match codegen.types.get(peeled) {
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id)
            if !is_frame_type_name(codegen.resolve_def_raw(*def_id)) && !rendered.contains('.') =>
        {
            Ok(format!("{ns}.{rendered}"))
        }
        Type::Array(elem) => Ok(format!(
            "[{}]",
            qualify_member_type(codegen, *elem, namespace)?
        )),
        Type::Option(inner) => {
            let inner_rendered = qualify_member_type(codegen, *inner, namespace)?;
            if inner_rendered.contains("->") {
                Ok(format!("({inner_rendered})?"))
            } else {
                Ok(format!("{inner_rendered}?"))
            }
        }
        Type::Map(key, val) => Ok(format!(
            "[{}: {}]",
            qualify_member_type(codegen, *key, namespace)?,
            qualify_member_type(codegen, *val, namespace)?
        )),
        _ => Ok(rendered),
    }
}

fn func_returns_value(codegen: &SwiftCodegen<'_>, func: &HirFunction) -> bool {
    let Some(ret_ty) = func.ret_ty else {
        return false;
    };
    !matches!(
        codegen.types.get(peel_alias_ref(codegen, ret_ty)),
        Type::Primitive(Primitive::Void)
    )
}

fn peel_alias_ref(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn optional_inner_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<TypeId> {
    match codegen.types.get(peel_alias_ref(codegen, ty)) {
        Type::Option(inner) => Some(*inner),
        Type::Union(members) if members.len() == 2 => {
            let none_count = members
                .iter()
                .filter(|m| matches!(codegen.types.get(**m), Type::Primitive(Primitive::None)))
                .count();
            if none_count == 1 {
                members
                    .iter()
                    .copied()
                    .find(|m| !matches!(codegen.types.get(*m), Type::Primitive(Primitive::None)))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn assign_host_method_names<'a>(
    routes: &BTreeMap<&'a str, &'a ExternalRouteInfo>,
) -> Vec<(&'a ExternalRouteInfo, String)> {
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(routes.len());
    for entry in routes.values() {
        let base = route_to_swift_method_name(&entry.route);
        let mut candidate = base.clone();
        let mut suffix = 2u32;
        while !used.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        out.push((*entry, candidate));
    }
    out
}

/// Convert a canonical route like `@faberlang/apple:macos/ax/set_frame` or
/// `host:time` into a readable Swift method identifier (`apple_macos_ax_set_frame`,
/// `host_time`).
#[must_use]
pub fn route_to_swift_method_name(route: &str) -> String {
    let stripped = if let Some(rest) = route.strip_prefix('@') {
        rest.split_once('/').map_or(rest, |(_, after)| after)
    } else {
        route
    };
    let mut ident = String::with_capacity(stripped.len());
    let mut prev_underscore = false;
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            if ident.is_empty() && ch.is_ascii_digit() {
                ident.push('_');
            }
            ident.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !ident.is_empty() {
            ident.push('_');
            prev_underscore = true;
        }
    }
    while ident.ends_with('_') {
        ident.pop();
    }
    if ident.is_empty() {
        "route".to_owned()
    } else {
        crate::ident::swift_ident(&ident).into_owned()
    }
}

fn swift_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Remove functions from `failable` that only became failable because of a
/// `Route` expression whose materialization recovers locally (`⊥ fallback` or
/// `do/catch`), so Swift never emits a spurious `throws` on non-throwing
/// wrappers like `fn home_dir() → string { return call 'apple:os/home_dir' ↦ string ⊥ "" }`.
pub fn strip_recovered_route_only_failables(
    failable: &mut handroll::FxHashSet<DefId>,
    hir: &HirModule,
) {
    use radix_hir::visit::{HirVisitor, walk_expr};

    struct UnsuppressedThrowCheck<'a> {
        failable: &'a handroll::FxHashSet<DefId>,
        failable_method_names: &'a handroll::FxHashSet<radix_lexer::Symbol>,
        suppressed: bool,
        saw_route: bool,
        has_unsuppressed: bool,
    }

    impl UnsuppressedThrowCheck<'_> {
        fn is_sermo(expr: &HirExpression) -> bool {
            matches!(expr.kind, HirExpressionKind::Route { .. })
        }
    }

    impl HirVisitor for UnsuppressedThrowCheck<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.has_unsuppressed {
                return;
            }
            match &expr.kind {
                HirExpressionKind::Throw(_) => {
                    if !self.suppressed {
                        self.has_unsuppressed = true;
                    }
                }
                HirExpressionKind::Conversion {
                    source, recovery, ..
                } => {
                    if recovery.is_some() && Self::is_sermo(source) {
                        // `call '...' ↦ T ⊥ fallback` catches its own error via `try? ... ?? fallback`.
                        self.saw_route = true;
                        let prev = self.suppressed;
                        self.suppressed = true;
                        self.visit_expr(source);
                        self.suppressed = prev;
                        if let Some(rec) = recovery {
                            self.visit_expr(rec);
                        }
                        return;
                    }
                    if !self.suppressed && Self::is_sermo(source) {
                        self.saw_route = true;
                        self.has_unsuppressed = true;
                        return;
                    }
                    walk_expr(self, expr);
                }
                HirExpressionKind::Call(callee, _, args, _) => {
                    if !self.suppressed
                        && let HirExpressionKind::Path(def_id) = callee.kind
                        && self.failable.contains(&def_id)
                    {
                        self.has_unsuppressed = true;
                        return;
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                }
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    if !self.suppressed && self.failable_method_names.contains(method) {
                        self.has_unsuppressed = true;
                        return;
                    }
                    self.visit_expr(receiver);
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                }
                HirExpressionKind::Handled { body, catch } => {
                    let prev = self.suppressed;
                    self.suppressed = true;
                    self.visit_block(body);
                    self.suppressed = prev;
                    self.visit_block(&catch.body);
                }
                HirExpressionKind::Trap(body) => {
                    let prev = self.suppressed;
                    self.suppressed = true;
                    self.visit_block(body);
                    self.suppressed = prev;
                }
                HirExpressionKind::Route { .. } => {
                    // `FaberSermo.open(...)` itself does not throw in Swift; only
                    // an unrecovered `Conversion` materialization does.
                    self.saw_route = true;
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut failable_method_names = handroll::FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            for method in &strukt.methods {
                if failable.contains(&method.def_id) {
                    failable_method_names.insert(method.func.name);
                }
            }
        }
    }

    let mut to_remove = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if !failable.contains(&item.def_id) || func.err_ty.is_some() {
            continue;
        }
        let Some(body) = &func.body else {
            continue;
        };
        let mut checker = UnsuppressedThrowCheck {
            failable,
            failable_method_names: &failable_method_names,
            suppressed: false,
            saw_route: false,
            has_unsuppressed: false,
        };
        checker.visit_block(body);
        if checker.saw_route && !checker.has_unsuppressed {
            to_remove.push(item.def_id);
        }
    }
    for def_id in to_remove {
        failable.remove(&def_id);
    }
}
