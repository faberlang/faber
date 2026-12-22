//! Error conversions at TypeScript failable boundaries.
//!
//! A selected `@ conversion` row changes the error carried by a failable call;
//! a bare `sermo ↦ text` leaf failure instead crosses as the `{kind, path}`
//! record and uses the `value ↦ E` row for the active channel.

use crate::module::TsCodegen;
use crate::types::type_to_ts;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::SERMO_FAULT_RECORD;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind, HirModule};
use radix_lexer::Interner;
use radix_types::{Primitive, Type, TypeId};

#[derive(Clone, Copy)]
pub(crate) enum FrameFaultRoute {
    Direct,
    Row(DefId),
}

#[derive(Clone, Copy)]
pub(crate) struct ConversionRow {
    def_id: DefId,
    source: TypeId,
    destination: TypeId,
}

pub(crate) fn collect_rows(hir: &HirModule, interner: &Interner) -> Vec<ConversionRow> {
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

pub(crate) fn call_conversion(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Call(_, _, _, conversion)
        | HirExpressionKind::MethodCall(_, _, _, _, conversion) => *conversion,
        _ => None,
    }
}

impl TsCodegen<'_> {
    pub(crate) fn conversion_source(&self, row: DefId) -> Result<TypeId, CodegenError> {
        self.conversion_rows
            .iter()
            .find(|candidate| candidate.def_id == row)
            .map(|candidate| candidate.source)
            .ok_or_else(row_unavailable)
    }

    pub(crate) fn conversion_row_is_failable(&self, row: DefId) -> bool {
        self.effective_err_ty(row).is_some()
    }

    pub(crate) fn frame_fault_route(&self) -> Option<FrameFaultRoute> {
        let err_ty = self.current_err_ty()?;
        let mut peeled = err_ty;
        loop {
            match self.types.get(peeled) {
                Type::Alias(_, inner) => peeled = *inner,
                Type::Primitive(Primitive::Value | Primitive::Unknown) => {
                    return Some(FrameFaultRoute::Direct);
                }
                _ => break,
            }
        }
        let valor = self.types.primitive(Primitive::Value);
        self.conversion_rows
            .iter()
            .find(|row| {
                self.types.equals(row.source, valor) && self.types.equals(row.destination, err_ty)
            })
            .map(|row| FrameFaultRoute::Row(row.def_id))
    }

    /// Render the channel error for a failed leaf read. A failable conversion
    /// row's own failure is itself an error in the enclosing channel.
    pub(crate) fn frame_fault_error_expr(&self, route: FrameFaultRoute, err: &str) -> String {
        match route {
            FrameFaultRoute::Direct => {
                format!("{}({err})", self.runtime_helper(&SERMO_FAULT_RECORD))
            }
            FrameFaultRoute::Row(row) => {
                let record = format!("{}({err})", self.runtime_helper(&SERMO_FAULT_RECORD));
                self.row_error_expr(row, &record)
            }
        }
    }

    pub(crate) fn converted_call_error_expr(
        &self,
        row: DefId,
        err: &str,
    ) -> Result<String, CodegenError> {
        let source = self.conversion_source(row)?;
        let source_ty = type_to_ts(self, source)?;
        let argument = format!("({err} as {source_ty})");
        Ok(self.row_error_expr(row, &argument))
    }

    fn row_error_expr(&self, row: DefId, argument: &str) -> String {
        let call = format!("{}({argument})", self.resolve_def(row));
        if self.conversion_row_is_failable(row) {
            self.note_result_namespace();
            format!("((__c: result.Result<any, any>) => __c.ok ? __c.value : __c.error)({call})")
        } else {
            call
        }
    }
}

fn row_unavailable() -> CodegenError {
    CodegenError::not_yet("declared error conversion row is not declared in this unit; the TypeScript target can call only rows declared in its unit".to_owned(), vec![DiagnosticArg::new("issue", "ts_error_conversion_row_unavailable")])
}

pub(crate) fn is_sermo_conversion(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Conversion {
        source,
        target: radix_hir::HirConversionTarget::Type(_),
        recovery: None,
        ..
    } = &expr.kind
    else {
        return false;
    };
    // Any sermo conversion may fail while materializing a frame; the failure
    // crosses as the `{kind, path}` record and takes the active channel's
    // conversion row (`value ↦ E`), not the raw message. A channel whose error
    // type has no such row keeps the message.
    crate::expr::is_sermo_expr(source, codegen)
}

pub(crate) fn unsupported_error_conversion() -> CodegenError {
    CodegenError::not_yet("declared error conversion is supported only for failable TypeScript calls at a propagation boundary".to_owned(), vec![DiagnosticArg::new("issue", "ts_error_conversion_unsupported")])
}

pub(crate) fn conversion_failure_error_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
) -> Option<String> {
    if !is_sermo_conversion(codegen, expr) {
        return None;
    }
    let route = codegen.frame_fault_route()?;
    Some(codegen.frame_fault_error_expr(route, "__e"))
}
