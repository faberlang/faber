//! Error conversions at a failure boundary of a Go failable function.
//!
//! A Go failable function returns `(T, error)`. Two failures cross into the
//! function's declared `⇥ E` channel through a registered `@ conversion` row:
//!
//! - **A leaf fault.** A bare failable `sermo ↦ T` that propagates into a
//!   non-text channel hands the `{kind, path}` crossing record
//!   (`rt.SermoFaultRecord`) to the `value ↦ E` row, or to the channel whole
//!   when it is `value` or `ignotum`. This is the Go twin of the Rust
//!   `FrameFaultRoute`.
//! - **A converted call.** A failable call whose own error type differs from the
//!   channel carries the row typecheck selected (`HirExpressionKind::Call`'s
//!   fourth field). The callee's error is read back as the row's source type and
//!   passed through the row.
//!
//! Both produce a Go `error` expression. Every union variant implements `error`,
//! so a row's declared result converts with `any(..).(error)`.

use crate::GoCodegen;
use crate::types::type_to_go;
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirExpression, HirExpressionKind};
use radix_types::{Primitive, Type, TypeId};

/// How a leaf fault crosses into the active `⇥` channel.
#[derive(Clone, Copy)]
pub(crate) enum FrameFaultRoute {
    /// The channel is `value` or `ignotum`: the fault error is the channel value.
    Direct,
    /// A registered `value ↦ E` row builds the declared fault from the record.
    Row(DefId),
}

/// One registered `@ conversion` row declared in this unit.
#[derive(Clone, Copy)]
pub(crate) struct ConversionRow {
    pub(crate) def_id: DefId,
    pub(crate) source: TypeId,
    pub(crate) destination: TypeId,
}

/// The conversion row typecheck selected for a failable call, when it needs one.
pub(crate) fn call_conversion(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Call(_, _, _, conversion)
        | HirExpressionKind::MethodCall(_, _, _, _, conversion) => *conversion,
        _ => None,
    }
}

impl GoCodegen<'_> {
    /// The route a leaf fault takes into the active channel, when it crosses as
    /// the record. `None` keeps the trap: a `text` channel, a handler's own
    /// closure and a body with no declared channel never receive the record.
    pub(crate) fn frame_fault_route(&self) -> Option<FrameFaultRoute> {
        let err_ty = self.current_err_ty()?;
        let mut current = err_ty;
        loop {
            match self.types.get(current) {
                Type::Alias(_, resolved) => current = *resolved,
                Type::Primitive(Primitive::Value | Primitive::Unknown) => {
                    return Some(FrameFaultRoute::Direct);
                }
                _ => break,
            }
        }
        let value = self.types.primitive(Primitive::Value);
        self.conversion_rows
            .iter()
            .find(|row| {
                self.types.equals(row.source, value) && self.types.equals(row.destination, err_ty)
            })
            .map(|row| FrameFaultRoute::Row(row.def_id))
    }

    /// The Go `error` expression for a leaf fault under `route`; `err` is a Go
    /// expression of type `error` holding the failed read.
    pub(crate) fn frame_fault_error_expr(
        &self,
        route: FrameFaultRoute,
        err: &str,
    ) -> Result<String, CodegenError> {
        match route {
            FrameFaultRoute::Direct => Ok(err.to_owned()),
            FrameFaultRoute::Row(row) => {
                let record = format!("{}({err})", self.rt_helper(&SERMO_FAULT_RECORD)?);
                Ok(self.row_error_expr(row, &record))
            }
        }
    }

    /// The Go `error` expression for the error `err` of a failable call that
    /// carries the conversion `row`: `err` is read back as the row's source type
    /// and passed through the row.
    pub(crate) fn converted_call_error_expr(
        &self,
        row: DefId,
        err: &str,
    ) -> Result<String, CodegenError> {
        let Some(params) = self.function_params(row) else {
            return Err(row_unavailable());
        };
        let Some(source) = params.first().map(|param| param.ty) else {
            return Err(row_unavailable());
        };
        let argument = self.error_as_type(source, err)?;
        Ok(self.row_error_expr(row, &argument))
    }

    /// `row(argument)` as a Go `error`: a failable row's own error is the
    /// failure, otherwise the declared result is the error value.
    fn row_error_expr(&self, row: DefId, argument: &str) -> String {
        let name = self.resolve_def(row);
        if self.is_failable_def(row) {
            format!(
                "func() error {{ converted, failure := {name}({argument}); if failure != nil {{ return failure }}; return any(converted).(error) }}()"
            )
        } else {
            format!("any({name}({argument})).(error)")
        }
    }

    /// The error `err` read back as `ty`: a text channel holds its text, a
    /// union holds the variant value (a type assertion to the union).
    fn error_as_type(&self, ty: TypeId, err: &str) -> Result<String, CodegenError> {
        let mut peeled = ty;
        while let Type::Alias(_, resolved) = self.types.get(peeled) {
            peeled = *resolved;
        }
        Ok(match self.types.get(peeled) {
            Type::Primitive(Primitive::String | Primitive::Ascii) => format!("{err}.Error()"),
            Type::Primitive(Primitive::Value | Primitive::Unknown) => err.to_owned(),
            _ => format!("{err}.({})", type_to_go(self, ty)?),
        })
    }
}

use radix_codegen_shared::runtime_api::SERMO_FAULT_RECORD;

fn row_unavailable() -> CodegenError {
    CodegenError::not_yet(
        "declared error conversion row is not declared in this unit; the Go target \
                  calls only rows its own unit declares"
            .to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_error_conversion_row_unavailable",
        )],
    )
}
