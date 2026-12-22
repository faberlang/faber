//! Rust emission of `@ ad '<route>'` handlers (A4/U6, D6.9–D6.14).
//!
//! Each handler gets one adapter function next to it. The adapter is the
//! body of the handler's own task: the `faber` runtime router spawns a thread
//! per conversation (D6.13) and calls the adapter there with the request, the
//! response sender and the cancellation token. The adapter converts the
//! opener `Valor → O` through `FromValor`, calls the handler, and answers
//! `R → Valor` item frames followed by `done` (or an `error` terminal on the
//! `⇥` channel). Both conversions build fresh owned values, so the opener and
//! every item are deep copies across the conversation boundary (D6.14).
//!
//! The program entry emits the tier-1 table (`__FABER_AD_ROUTES`) and installs
//! it first thing in `main`. A single-file program serves its own handlers;
//! package emission passes the program-wide table with crate paths.
//!
//! RULES
//! =====
//! - Supported handler shapes: sync, sync cursor (`fiunt`), async (`fiet`),
//!   each optionally failable except the cursor. The cursor is materialized
//!   eagerly (its Rust carrier is a `Vec`) and streamed one item per element,
//!   checking cancellation between elements; a lazy cursor waits on F12/A6.
//! - Opener, reply and error types must round-trip through `faber::Valor`
//!   (`FromValor` in, `Valor::from` out). Anything else fails closed with
//!   `rust_ad_handler_type_unsupported` rather than emitting Rust that
//!   cannot compile.

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirFunction, HirItemKind, HirModule};
use radix_types::{Primitive, Type, TypeTable};

use crate::RustCodegen;
use crate::expr::trap_form::{self, TrapKind};

/// Prefix of the generated per-handler adapter function.
pub const ADAPTER_PREFIX: &str = "__faber_ad_serve_";

/// Generated static tier-1 table in the program entry.
pub const ROUTE_TABLE_STATIC: &str = "__FABER_AD_ROUTES";

/// One tier-1 table row: the route, whether the handler takes an opener, and
/// the Rust path of its adapter as seen from the crate root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticRouteEntry {
    pub route: String,
    pub takes_opener: bool,
    pub adapter_path: String,
}

/// Adapter function name for a handler's emitted Rust name.
#[must_use]
pub fn adapter_name(handler: &str) -> String {
    format!("{ADAPTER_PREFIX}{handler}")
}

/// The handler functions of one module, with their routes.
fn handlers<'h>(
    codegen: &RustCodegen<'_>,
    hir: &'h HirModule,
) -> impl Iterator<Item = (String, DefId, &'h HirFunction)> {
    let interner = codegen.interner();
    hir.items.iter().filter_map(move |item| {
        let HirItemKind::Function(func) = &item.kind else {
            return None;
        };
        let route = item
            .annotations
            .iter()
            .find_map(|annotation| annotation.ad_route(interner))?;
        Some((interner.resolve(route).to_owned(), item.def_id, &**func))
    })
}

/// Table rows for the handlers defined in `hir`, addressed from the module
/// that defines them (the crate root for a single-file program).
#[must_use]
pub fn local_route_entries(codegen: &RustCodegen<'_>, hir: &HirModule) -> Vec<StaticRouteEntry> {
    let mut entries: Vec<StaticRouteEntry> = handlers(codegen, hir)
        .map(|(route, _, func)| StaticRouteEntry {
            route,
            takes_opener: !func.params.is_empty(),
            adapter_path: adapter_name(codegen.resolve_symbol(func.name)),
        })
        .collect();
    entries.sort_by(|a, b| a.route.cmp(&b.route));
    entries
}

/// A valid feature this crate has not implemented yet.
fn not_yet(route: &str, detail: impl Into<String>) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "`@ ad '{route}'` handler cannot be served on the Rust target: {}",
            detail.into()
        ),
        vec![
            DiagnosticArg::new("issue", "rust_ad_handler_type_unsupported"),
            DiagnosticArg::new("route", route),
        ],
    )
}

/// Whether a rendered Rust type converts both ways through `faber::Valor`.
#[must_use]
pub fn value_convertible(rendered: &str) -> bool {
    match rendered {
        "String" | "i64" | "f64" | "bool" | "faber::Valor" | "faber::Ascii" => true,
        _ => rendered
            .strip_prefix("Vec<")
            .and_then(|inner| inner.strip_suffix('>'))
            .is_some_and(value_convertible),
    }
}

fn convertible_type(
    codegen: &RustCodegen<'_>,
    route: &str,
    role: &str,
    ty: radix_types::TypeId,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    let rendered = crate::types::owned_type_to_rust(codegen, ty, types);
    if value_convertible(&rendered) {
        Ok(rendered)
    } else {
        Err(not_yet(
            route,
            format!("{role} type `{rendered}` does not convert through faber::Valor"),
        ))
    }
}

/// Emit one adapter per `@ ad` handler in `hir`.
///
/// # Errors
///
/// Returns [`CodegenError`] (`rust_ad_handler_type_unsupported`) for a
/// handler shape or type the Rust target cannot serve yet.
pub fn generate_route_adapters(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (route, def_id, func) in handlers(codegen, hir) {
        generate_adapter(codegen, &route, def_id, func, types, writer)?;
        writer.newline();
    }
    Ok(())
}

/// The Rust-facing shape of one handler, validated before any text is emitted.
struct AdapterShape {
    handler: String,
    opener_ty: Option<String>,
    has_reply: bool,
    is_async: bool,
    answer: AnswerForm,
}

/// How the handler's result becomes frames.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AnswerForm {
    /// One item (or none for `vacuum`), then `done`.
    Plain,
    /// `Ok` answers as [`AnswerForm::Plain`]; `Err` is the `error` terminal.
    Failable,
    /// One item per cursor element, then `done`.
    Cursor,
}

fn adapter_shape(
    codegen: &RustCodegen<'_>,
    route: &str,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
) -> Result<AdapterShape, CodegenError> {
    let failable = codegen.is_failable_def(def_id);
    if func.is_async && func.is_generator {
        return Err(not_yet(route, "async cursor handlers are not served yet"));
    }
    if func.is_generator && failable {
        return Err(not_yet(
            route,
            "failable cursor handlers are not served yet",
        ));
    }
    let opener_ty = match func.params.first() {
        Some(param) => {
            let (marker, payload) = types.peel_access_marker(param.ty);
            if marker.is_some() || param.optional {
                return Err(not_yet(
                    route,
                    "the opener parameter must be a plain owned parameter",
                ));
            }
            Some(convertible_type(codegen, route, "opener", payload, types)?)
        }
        None => None,
    };
    let reply = func
        .ret_ty
        .filter(|ty| !matches!(types.get(*ty), Type::Primitive(Primitive::Void)))
        .map(|ty| convertible_type(codegen, route, "reply", ty, types))
        .transpose()?;
    if failable {
        let rendered = crate::types::failable_error_type_to_rust(codegen, func.err_ty, types)?;
        if !value_convertible(&rendered) {
            return Err(not_yet(
                route,
                format!("error type `{rendered}` does not convert through faber::Valor"),
            ));
        }
    }
    Ok(AdapterShape {
        handler: codegen.resolve_symbol(func.name).to_owned(),
        opener_ty,
        has_reply: reply.is_some(),
        is_async: func.is_async,
        answer: if func.is_generator {
            AnswerForm::Cursor
        } else if failable {
            AnswerForm::Failable
        } else {
            AnswerForm::Plain
        },
    })
}

fn generate_adapter(
    codegen: &RustCodegen<'_>,
    route: &str,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = adapter_shape(codegen, route, def_id, func, types)?;
    writer.write("pub(crate) fn ");
    writer.write(&adapter_name(&shape.handler));
    // A parameter the handler call never reads is spelled with a leading
    // underscore: the cancellation token is never read, the request only when
    // the handler takes an opener.
    writer.write(if shape.opener_ty.is_some() {
        "(request"
    } else {
        "(_request"
    });
    writer.writeln(": faber::SermoRequest, responses: faber::ResponseSender, _cancellation: faber::Cancellation) {");
    writer.indented(|writer| {
        let call = write_handler_call(codegen, route, &shape, writer);
        write_answer(&shape, &call, writer);
    });
    writer.writeln("}");
    Ok(())
}

/// Emit the opener conversion (and the async block-on helper) and return the
/// Rust expression that runs the handler.
fn write_handler_call(
    codegen: &RustCodegen<'_>,
    route: &str,
    shape: &AdapterShape,
    writer: &mut CodeWriter,
) -> String {
    // A cursor handler is pulled lazily through its `__faber_lazy` variant, so
    // each frame is produced as the conversation reads it.
    let handler = &if shape.answer == AnswerForm::Cursor {
        format!("{}__faber_lazy", shape.handler)
    } else {
        shape.handler.clone()
    };
    let call = if let Some(opener_ty) = &shape.opener_ty {
        writer.write("let Some(opener) = <");
        writer.write(opener_ty);
        writer.writeln(" as faber::FromValor>::from_valor(&request.opener) else {");
        writer.indented(|writer| {
            writer.write("responses.error_or_drop(");
            writer.write(&format!(
                "{:?}",
                format!("route `{route}` opener does not match the handler parameter type")
            ));
            writer.writeln(");");
            writer.writeln("return;");
        });
        writer.writeln("};");
        format!("{handler}(opener)")
    } else {
        format!("{handler}()")
    };
    if !shape.is_async {
        return call;
    }
    format!("{}({call})", codegen.block_on_spelling())
}

/// Emit the frames that answer the conversation: one item per cursor
/// element, the `⇥` channel as an `error` terminal, or one item then `done`.
fn write_answer(shape: &AdapterShape, call: &str, writer: &mut CodeWriter) {
    if shape.answer == AnswerForm::Cursor {
        writer.write("for item in ");
        writer.write(call);
        writer.writeln(" {");
        writer.indented(|writer| {
            writer.writeln("if responses.item(faber::Valor::from(item)).is_err() {");
            writer.indented(|writer| writer.writeln("return;"));
            writer.writeln("}");
        });
        writer.writeln("}");
        writer.writeln("responses.done_or_drop();");
    } else if shape.answer == AnswerForm::Failable {
        writer.write("match ");
        writer.write(call);
        writer.writeln(" {");
        writer.indented(|writer| {
            writer.write(if shape.has_reply { "Ok(reply) => { " } else { "Ok(_) => { " });
            write_reply(writer, shape.has_reply);
            writer.writeln(" }");
            writer.writeln("Err(error) => { responses.send_or_drop(faber::FrameStatus::Error, faber::Valor::from(error)); }");
        });
        writer.writeln("}");
    } else {
        if shape.has_reply {
            writer.write("let reply = ");
        }
        writer.write(call);
        writer.writeln(";");
        write_reply_lines(writer, shape.has_reply);
    }
}

fn write_reply(writer: &mut CodeWriter, has_reply: bool) {
    if has_reply {
        writer.write("responses.item_or_drop(faber::Valor::from(reply)); ");
    }
    writer.write("responses.done_or_drop();");
}

fn write_reply_lines(writer: &mut CodeWriter, has_reply: bool) {
    if has_reply {
        writer.writeln("responses.item_or_drop(faber::Valor::from(reply));");
    }
    writer.writeln("responses.done_or_drop();");
}

/// Emit the tier-1 static table for the program entry.
pub fn generate_static_route_table(entries: &[StaticRouteEntry], writer: &mut CodeWriter) {
    writer.write("static ");
    writer.write(ROUTE_TABLE_STATIC);
    writer.writeln(": &[faber::StaticRoute] = &[");
    writer.indented(|writer| {
        for entry in entries {
            writer.writeln(&format!(
                "faber::StaticRoute {{ route: {:?}, takes_opener: {}, start: {} }},",
                entry.route, entry.takes_opener, entry.adapter_path
            ));
        }
    });
    writer.writeln("];");
}

/// Entry-prologue statement installing the static table.
pub fn write_install_static_routes(writer: &mut CodeWriter) {
    writer.write(&trap_form::ok_open());
    writer.write("faber::install_static_routes(");
    writer.write(ROUTE_TABLE_STATIC);
    writer.write(")");
    writer.write(&trap_form::ok_close(TrapKind::Other(
        "static route table installed once",
    )));
    writer.writeln(";");
}
