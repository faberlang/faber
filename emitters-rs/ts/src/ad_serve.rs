//! Tier 1 of the TypeScript conversation router: `@ ad` route handlers.
//!
//! A top-level `functio` carrying `@ ad '<route>'` answers `ad '<route>'`
//! anywhere in the program (delivery spec `ad-serving-delivery.md` §2, U8).
//! TypeScript emits one module per source file, so the static table is a
//! shared `Map` on `globalThis`: every module that defines handlers
//! registers them when it loads, and every module's `sermo.open` reads the
//! same map before the builtins. Importing a module therefore links its
//! handlers (F11 module granularity), and cross-module duplicates were
//! already rejected by the program route table before emission.
//!
//! The registry entry carries the handler shape the router needs to turn a
//! call into frames: sync / async / cursor / async-cursor, whether it replies
//! with a value (`vacuum` handlers send `done` only), and whether its return
//! is a `FaberResult` whose failure becomes an `error` terminal.

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirItemKind, HirModule};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

use crate::module::TsCodegen;

/// One tier-1 handler defined in the module being emitted.
pub(crate) struct ServedRoute {
    pub(crate) route: String,
    def_id: DefId,
    name: Symbol,
    is_async: bool,
    is_generator: bool,
    replies: bool,
    reply_is_float: bool,
}

/// Mark a channel's number payload as a float only if its other possible
/// carriers are distinguishable from a JS `number`. Do not guess for an
/// erased union with an integer arm; boxed dynamic values carry their own tag.
pub(crate) fn is_channel_float(types: &TypeTable, ty: TypeId) -> bool {
    channel_float_carrier(types, ty) == Some(true)
}

// Some(true): float; Some(false): a known non-number; None: ambiguous.
fn channel_float_carrier(types: &TypeTable, ty: TypeId) -> Option<bool> {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => {
            channel_float_carrier(types, *inner)
        }
        Type::Union(members) => members.iter().try_fold(false, |float, member| {
            Some(float | channel_float_carrier(types, *member)?)
        }),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => Some(true),
        Type::Primitive(
            Primitive::None | Primitive::String | Primitive::Ascii | Primitive::Bool,
        )
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Some(false),
        _ => None,
    }
}

impl ServedRoute {
    fn kind(&self) -> &'static str {
        match (self.is_async, self.is_generator) {
            (false, false) => "sync",
            (true, false) => "async",
            (false, true) => "cursor",
            (true, true) => "async-cursor",
        }
    }
}

/// Collect the module's `@ ad` handlers in declaration order.
///
/// Legality (top-level, non-generic, bodied, one route, reserved routes) was
/// enforced by semantic analysis; a function carrying the annotation here is
/// a valid handler.
pub(crate) fn collect_served_routes(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<ServedRoute> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            let route = item
                .annotations
                .iter()
                .find_map(|annotation| annotation.ad_route(interner))?;
            Some(ServedRoute {
                route: interner.resolve(route).to_owned(),
                def_id: item.def_id,
                name: func.name,
                is_async: func.is_async,
                is_generator: func.is_generator,
                replies: func
                    .ret_ty
                    .is_some_and(|ty| !matches!(types.get(ty), Type::Primitive(Primitive::Void))),
                reply_is_float: func.ret_ty.is_some_and(|ty| is_channel_float(types, ty)),
            })
        })
        .collect()
}

/// Emit one registration per handler. Runs at module load, before the entry
/// block, so every `ad` in the program sees the complete table.
pub(crate) fn write_route_registrations(
    codegen: &TsCodegen<'_>,
    routes: &[ServedRoute],
    writer: &mut CodeWriter,
) {
    let table = codegen.runtime_helper(&radix_codegen_shared::runtime_api::ROUTES_TABLE);
    for served in routes {
        writer.writeln(&format!(
            "{table}().set({:?}, {{ kind: \"{}\", reply: {},{} failable: {}, run: {} }});",
            served.route,
            served.kind(),
            served.replies,
            if served.reply_is_float {
                " replyIsFloat: true,"
            } else {
                ""
            },
            codegen.effective_err_ty(served.def_id).is_some(),
            codegen.resolve_ident(served.name),
        ));
    }
}

/// Q3 default: the TypeScript event loop cannot block, and every current
/// `sermo` consumption surface (`↦ T`, `accipe`, sync `cursor`) reads
/// synchronously, so an `ad` answered by an async handler of this module
/// fails closed at emit. Handlers from other modules are not visible here;
/// the runtime refuses a synchronous read of those instead.
pub(crate) fn reject_sync_read_of_async_handler(
    codegen: &TsCodegen<'_>,
    route: &str,
) -> Result<(), CodegenError> {
    match codegen.served_route(route) {
        Some(served) if served.is_async => Err(CodegenError {
            message: format!(
                "TypeScript cannot synchronously read route '{route}': its handler is async"
            ),
            args: vec![
                DiagnosticArg::new("issue", "ts_ad_async_handler_sync_read"),
                DiagnosticArg::new("route", route),
            ],
        }),
        _ => Ok(()),
    }
}
