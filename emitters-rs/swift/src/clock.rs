//! Direct lowering for the resolved Norma timer wrappers. `tempus.sleep(ms)`
//! and `await tempus.sleep_async(ms)` materialize the same `tempus:dormiet`
//! route through the runtime's `FaberClock`; they do not depend on the native
//! `ad` route runtime.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};
use radix_lexer::Symbol;

/// A resolved Norma timer wrapper, by the caller's posture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockSleep {
    /// `tempus.sleep(ms)`: a synchronous call that blocks the thread.
    Sync,
    /// `tempus.sleep_async(ms)`: a suspension that must be awaited directly.
    Async,
}

pub(crate) fn unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Swift lowers the Norma timer wrappers only as a plain one-argument call",
        vec![DiagnosticArg::new("issue", "swift_clock_sleep_unsupported")],
    )
}

/// The timer wrapper a member call on an installed Norma time namespace resolves to.
pub(crate) fn operation(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    member: Symbol,
) -> Option<ClockSleep> {
    let HirExpressionKind::Path(module) = receiver.kind else {
        return None;
    };
    codegen.clock_sleeps.get(&(module, member)).copied()
}

/// Whether the awaited call is an async timer wrapper with one plain argument.
/// Namespace member calls and selectively imported bindings both qualify.
pub(crate) fn directly_awaitable(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::MethodCall(receiver, member, type_args, args, conversion) => {
            operation(codegen, receiver, *member) == Some(ClockSleep::Async)
                && admitted(type_args, args, conversion)
        }
        HirExpressionKind::Call(callee, type_args, args, conversion) => {
            let HirExpressionKind::Path(def_id) = callee.kind else {
                return false;
            };
            matches!(
                codegen.selective_binding(def_id),
                Some(crate::SelectiveBinding::Clock(ClockSleep::Async))
            ) && admitted(type_args, args, conversion)
        }
        _ => false,
    }
}

fn admitted(
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    conversion: &Option<radix_hir::DefId>,
) -> bool {
    type_args.is_empty() && conversion.is_none() && matches!(args, [arg] if plain(arg))
}

fn plain(arg: &HirCallArg) -> bool {
    !arg.spread && arg.marker.is_none()
}

/// Write the runtime call for a resolved timer wrapper; `Ok(false)` leaves a
/// member that is not one to the caller.
pub(crate) fn write_sleep(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    member: Symbol,
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    conversion: Option<radix_hir::DefId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(sleep) = operation(codegen, receiver, member) else {
        return Ok(false);
    };
    write_resolved(codegen, sleep, type_args, args, conversion, writer)?;
    Ok(true)
}

/// Write a timer wrapper already resolved from a namespace member or a
/// selective import. The call shape is the same either way.
pub(crate) fn write_resolved(
    codegen: &SwiftCodegen<'_>,
    sleep: ClockSleep,
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    conversion: Option<radix_hir::DefId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let [arg] = args else {
        return Err(unsupported());
    };
    if !type_args.is_empty() || conversion.is_some() || !plain(arg) {
        return Err(unsupported());
    }
    writer.write("FaberClock.");
    writer.write(match sleep {
        ClockSleep::Sync => "sleep",
        ClockSleep::Async => "sleepAsync",
    });
    writer.write("(");
    crate::expr::generate_expr_for_dest(
        codegen,
        &arg.expr,
        Some(codegen.types.primitive(radix_types::Primitive::Int)),
        writer,
    )?;
    writer.write(")");
    codegen.uses_clock_runtime.set(true);
    Ok(())
}
