//! Static route table for `@ ad` handlers (Go backend).
//!
//! The conversation runtime itself (frame queue, router, deep copy, sermo
//! views and materializers) lives in the Go runtime package (`rt.Sermo*`,
//! `faber/runtime/go/{frame,sermo}.go`) and is spelled through the helper
//! table. What stays emitted is what names user code: the `radixStaticRoute`
//! table, one adapter per `@ ad` handler (and, for cursor handlers, one
//! streaming twin), and the `init` that installs the table with
//! `rt.SermoInstallRoutes`. A module that serves no route emits none of it.
//!
//! # Router order (A4/U7, D6.9)
//!
//! `rt.SermoDispatch` answers each opened conversation in a fixed order:
//!
//! 1. **Static Faber table** - the installed `radixStaticRoute`, generated from
//!    the `@ ad` handlers of the emitted module. The handler runs as its own
//!    goroutine (D6.13) and streams frames through the conversation queue.
//! 2. **Builtins** - `runtime:echo` echoes the opener as one item frame and a
//!    done frame.
//! 3. **Host hook** - `rt.SermoHostDispatch`, nil unless a Go host installs one.
//! 4. **Fail closed** - one `error` terminal carrying `unsupported ad route`.

use crate::GoCodegen;
use crate::decl::{generate_cursor_serve_twin, go_function_name, param_type_to_go};
use crate::types::type_to_go;
use radix_codegen_shared::runtime_api::{
    SERMO_CONV_ITEM, SERMO_CONVERSATION, SERMO_INSTALL_ROUTES,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{DefId, HirExpression, HirFunction, HirItemKind, HirModule};
use radix_types::{Primitive, Type, TypeId};

/// Conversation binding the streaming serving twin of a cursor handler takes
/// as its first parameter.
pub(crate) const SERVE_CONV: &str = "radixServeConv";

/// One `@ ad` handler of the emitted module.
struct ServedRoute<'h> {
    route: String,
    def_id: DefId,
    func: &'h HirFunction,
}

/// Whether the module emits adapters or an entry router for `@ ad` routes.
pub(crate) fn serves_routes(codegen: &GoCodegen<'_>, hir: &HirModule) -> bool {
    !served_routes(codegen, hir).is_empty()
        || (hir.entry.is_some() && !codegen.imported_ad_routes.is_empty())
}

fn served_routes<'h>(codegen: &GoCodegen<'_>, hir: &'h HirModule) -> Vec<ServedRoute<'h>> {
    let mut routes: Vec<ServedRoute<'h>> = hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            let route = item
                .annotations
                .iter()
                .find_map(|annotation| annotation.ad_route(codegen.interner))?;
            Some(ServedRoute {
                route: codegen.resolve_symbol(route).to_owned(),
                def_id: item.def_id,
                func,
            })
        })
        .collect();
    routes.sort_by(|a, b| a.route.cmp(&b.route));
    routes
}

/// Emit local adapters and cursor serving twins in their declaring module.
/// The entry additionally installs the package router, including routes whose
/// adapters live in imported sibling files. Modules without routes emit nothing.
///
/// # Errors
///
/// Returns `CodegenError` when a handler signature cannot be emitted in Go.
pub fn generate_go_static_routes(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let routes = served_routes(codegen, hir);
    if hir.entry.is_some() {
        let mut entries: Vec<_> = routes
            .iter()
            .map(|served| (served.route.clone(), adapter_name(codegen, served.func)))
            .chain(codegen.imported_ad_routes.iter().map(|(route, handler)| {
                (
                    route.clone(),
                    format!("radixServe_{}", go_function_name(handler)),
                )
            }))
            .collect();
        entries.sort();
        entries.dedup();
        if !entries.is_empty() {
            let conversation = codegen.rt_helper(&SERMO_CONVERSATION)?;
            writer.writeln(&format!(
                "func radixStaticRoute(route string) func(*{conversation}, interface{{}}) interface{{}} {{"
            ));
            writer.indented(|writer| {
                writer.writeln("switch route {");
                for (route, adapter) in &entries {
                    writer.writeln(&format!("case {route:?}:"));
                    writer.indented(|writer| writer.writeln(&format!("return {adapter}")));
                }
                writer.writeln("}");
                writer.writeln("return nil");
            });
            writer.writeln("}");
            writer.newline();
            writer.writeln(&format!(
                "func init() {{ {}(radixStaticRoute) }}",
                codegen.rt_helper(&SERMO_INSTALL_ROUTES)?
            ));
        }
    }
    for served in &routes {
        writer.newline();
        write_adapter(codegen, served, writer)?;
        if served.func.is_generator {
            writer.newline();
            let twin = twin_name(codegen, served.func);
            generate_cursor_serve_twin(codegen, served.def_id, served.func, &twin, writer)?;
        }
    }
    Ok(())
}

fn handler_go_name(codegen: &GoCodegen<'_>, func: &HirFunction) -> String {
    go_function_name(codegen.resolve_symbol(func.name))
}

fn adapter_name(codegen: &GoCodegen<'_>, func: &HirFunction) -> String {
    format!("radixServe_{}", handler_go_name(codegen, func))
}

fn twin_name(codegen: &GoCodegen<'_>, func: &HirFunction) -> String {
    format!("radixServeStream_{}", handler_go_name(codegen, func))
}

fn returns_value(codegen: &GoCodegen<'_>, ret_ty: Option<TypeId>) -> Result<bool, CodegenError> {
    let Some(ret_ty) = ret_ty else {
        return Ok(false);
    };
    if matches!(codegen.types.get(ret_ty), Type::Primitive(Primitive::Void)) {
        return Ok(false);
    }
    Ok(!type_to_go(codegen, ret_ty)?.is_empty())
}

/// Adapter shape: `func(conv, opener) interface{}` returning the failure
/// payload of an `error` terminal, or nil. The goroutine wrapper
/// (`rt.SermoDispatch`) deep-copies the opener and sends the terminal.
fn write_adapter(
    codegen: &GoCodegen<'_>,
    served: &ServedRoute<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let func = served.func;
    let param = func
        .params
        .first()
        .map(|p| param_type_to_go(codegen, p))
        .transpose()?;
    let failable = codegen.is_failable_def(served.def_id);
    let has_value = returns_value(codegen, func.ret_ty)?;
    let conversation = codegen.rt_helper(&SERMO_CONVERSATION)?;
    let conv_item = codegen.rt_helper(&SERMO_CONV_ITEM)?;
    writer.writeln(&format!(
        "func {}(conv *{conversation}, opener interface{{}}) interface{{}} {{",
        adapter_name(codegen, func)
    ));
    writer.indented(|writer| {
        let args = if let Some(go_ty) = &param {
            writer.writeln(&format!("arg, ok := opener.({go_ty})"));
            writer.writeln(&format!(
                "if !ok {{ return fmt.Sprintf(\"ad route `%s` opener is not a {go_ty}\", conv.Route()) }}"
            ));
            "arg"
        } else {
            writer.writeln("_ = opener");
            ""
        };
        if func.is_generator {
            let call = format!("{}(conv{}{args})", twin_name(codegen, func), sep(args));
            if failable {
                writer.writeln(&format!(
                    "if _, err := {call}; err != nil {{ return err.Error() }}"
                ));
            } else {
                writer.writeln(&format!("_ = {call}"));
            }
            writer.writeln("return nil");
            return;
        }
        let handler = handler_go_name(codegen, func);
        let call = format!("{handler}({args})");
        match (failable, has_value) {
            (false, true) => writer.writeln(&format!("{conv_item}(conv, {call})")),
            (false, false) => writer.writeln(&call),
            (true, true) => {
                writer.writeln(&format!("result, err := {call}"));
                writer.writeln("if err != nil { return err.Error() }");
                writer.writeln(&format!("{conv_item}(conv, result)"));
            }
            (true, false) => {
                writer.writeln(&format!("if err := {call}; err != nil {{ return err.Error() }}"));
            }
        }
        writer.writeln("return nil");
    });
    writer.writeln("}");
    Ok(())
}

fn sep(args: &str) -> &'static str {
    if args.is_empty() { "" } else { ", " }
}

/// `cede` inside a serving twin: push one item frame onto the conversation.
///
/// # Errors
///
/// Returns `CodegenError` when the yielded value cannot be emitted.
pub(crate) fn write_serve_yield(
    codegen: &GoCodegen<'_>,
    conv: &str,
    value: &HirExpression,
    yield_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.rt_helper(&SERMO_CONV_ITEM)?);
    writer.write("(");
    writer.write(conv);
    writer.write(", ");
    crate::expr::generate_expr_for_go_type(codegen, value, yield_ty, writer)?;
    writer.write(")");
    writer.newline();
    Ok(())
}

#[cfg(test)]
#[path = "frame_shim_test.rs"]
mod tests;
