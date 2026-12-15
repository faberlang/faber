//! Preflight refusal scanning of KIR programs before oracle execution.

use super::OracleError;
use radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{Expr, Scope, Stmt};
use radix_kir::param::Param;
use radix_kir::scan::{Scan, ScanOp, ScanTotal};
use radix_kir::semantics;
use radix_kir::types::{ElemType, ScalarType, Type};
use radix_kir::{Kernel, Program};

/// The constructs the oracle refuses up front, collected by name.
#[derive(Default)]
struct Refused {
    found: Vec<String>,
}

impl Refused {
    fn record(&mut self, name: &str) {
        if !self.found.iter().any(|existing| existing == name) {
            self.found.push(name.to_owned());
        }
    }

    /// A feature this crate will never support (language rule, target or ABI
    /// limit, or operator ruling).
    fn impossible(&mut self, name: &str) {
        self.record(name);
    }

    /// A valid feature this crate has not implemented yet.
    fn not_yet(&mut self, name: &str) {
        self.record(name);
    }

    /// An internal consistency error, not a feature refusal.
    fn internal(&mut self, name: &str) {
        self.record(name);
    }
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
pub(super) fn impossible(construct: impl Into<String>) -> OracleError {
    OracleError::Unsupported {
        constructs: vec![construct.into()],
    }
}

/// A valid feature this crate has not implemented yet.
pub(super) fn not_yet(construct: impl Into<String>) -> OracleError {
    OracleError::NotYet {
        constructs: vec![construct.into()],
    }
}

/// The constructs of `program` the oracle does not implement, by name (empty
/// when it can run the program). All stages are inspected before execution;
/// unsupported numeric domains and operations are refused, never approximated.
pub fn unsupported(program: &Program) -> Vec<String> {
    let mut note = Refused::default();
    if program.stages.is_empty() {
        note.internal("empty program");
    }
    for array in &program.scratch {
        if !matches!(array.elem, Type::Scalar(_)) {
            note.not_yet("non-scalar scratch arrays");
        }
    }
    for stage in &program.stages {
        let Some(kernel) = stage.kernel() else {
            continue; // refused as a routine stage before this matters
        };
        scan_kernel_decls(kernel, &mut note);
        scan_block(&kernel.body, &mut note);
    }
    note.found
}

fn scan_kernel_decls(kernel: &Kernel, note: &mut Refused) {
    let has_non_scalar_array = kernel
        .shared
        .iter()
        .map(|array| &array.elem)
        .chain(kernel.private.iter().map(|array| &array.elem))
        .any(|elem| !matches!(elem, Type::Scalar(_)));
    if has_non_scalar_array {
        note.not_yet("non-scalar arrays");
    }
    for param in &kernel.params {
        match param {
            Param::Buffer {
                elem: ElemType::Value(ty),
                ..
            } if !matches!(ty, Type::Scalar(_)) => note.not_yet("non-scalar buffer elements"),
            Param::Scalar { ty, .. } if !matches!(ty, Type::Scalar(_) | Type::Record(_)) => {
                note.not_yet("non-scalar scalar parameters");
            }
            _ => {}
        }
    }
}

fn scan_block(block: &[Stmt], note: &mut Refused) {
    for stmt in block {
        scan_stmt_construct(stmt, note);
        for expr in exprs_of(stmt) {
            scan_expr(expr, note);
        }
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_block(then_block, note);
                scan_block(else_block, note);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => scan_block(body, note),
            _ => {}
        }
    }
}

fn scan_stmt_construct(stmt: &Stmt, note: &mut Refused) {
    match stmt {
        Stmt::Var { ty, .. } if !matches!(ty, Type::Scalar(_) | Type::Decimal128) => {
            note.not_yet("non-scalar local variables");
        }
        Stmt::Var {
            ty: Type::Scalar(ScalarType::F16),
            ..
        } => {
            // language: f16 is storage only
            note.impossible("f16 local variables (f16 is storage only)");
        }
        Stmt::Var {
            ty: Type::Scalar(ScalarType::Bf16),
            ..
        } => {
            // language: bf16 is storage only
            note.impossible("bf16 local variables (bf16 is storage only)");
        }
        Stmt::Fence {
            scope: Scope::Device,
            ..
        } => {}
        Stmt::Fence { .. } => note.not_yet("fence"),
        Stmt::Scan(scan) => scan_scan(scan, note),
        Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. } => note.not_yet("matrix fragments"),
        Stmt::Matmul2d { .. } => note.not_yet("matmul2d"),
        Stmt::Fold(fold) => scan_fold(fold, note),
        _ => {}
    }
}

fn scan_scan(scan: &Scan, note: &mut Refused) {
    if matches!(scan.output, radix_kir::ir::Place::Private { .. }) {
        note.not_yet("private scan output");
    }
    if matches!(scan.op, ScanOp::Max | ScanOp::Min) && scan.total == ScanTotal::Exclusive {
        note.not_yet("exclusive extremum scan");
    }
}

fn scan_fold(fold: &Fold, note: &mut Refused) {
    match fold.scope {
        FoldScope::Serial | FoldScope::Subgroup | FoldScope::Workgroup => {}
        FoldScope::Grid => note.not_yet("grid fold"),
    }
    // A grid stage on a workgroup fold is the lower stage of a grid
    // fold: it computes its slot's value like any defined fold, and
    // the next stage combines the slots.
    if matches!(
        (&fold.order, fold.scope),
        (FoldOrder::Defined { grid: Some(_), .. }, FoldScope::Serial)
    ) {
        note.not_yet("fold grid stage");
    }
    let boolean_fold = fold.ty == ScalarType::Bool && matches!(fold.op, FoldOp::All | FoldOp::Any);
    if !boolean_fold
        && !matches!(
            fold.op,
            FoldOp::Sum
                | FoldOp::Product
                | FoldOp::Max
                | FoldOp::Min
                | FoldOp::ArgMax
                | FoldOp::ArgMin
        )
    {
        note.not_yet(&format!("fold `{}`", fold.op.name()));
    }
    if !boolean_fold
        && !matches!(fold.ty, ScalarType::F32 | ScalarType::F64)
        && semantics::integer_range(fold.ty).is_none()
        && !matches!(fold.op, FoldOp::ArgMax | FoldOp::ArgMin)
    {
        note.not_yet("non-numeric folds");
    }
}

/// The expressions a statement evaluates directly, including place indices.
fn exprs_of(stmt: &Stmt) -> Vec<&Expr> {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => vec![value],
        Stmt::Store { target, value, .. } => vec![target.index(), value],
        Stmt::If { cond, .. } => vec![cond],
        Stmt::For { from, to, .. } => vec![from, to],
        Stmt::Fold(fold) => vec![&fold.domain.elem],
        Stmt::Scan(scan) => vec![&scan.domain.elem, scan.output.index()],
        Stmt::Fault(record) => record.detail.iter().collect(),
        _ => Vec::new(),
    }
}

fn scan_expr(expr: &Expr, note: &mut Refused) {
    match expr {
        Expr::SubgroupLane => note.not_yet("subgroup lane"),
        Expr::SubgroupWidth => note.not_yet("subgroup width"),
        Expr::Convert {
            to: ScalarType::F16,
            ..
        } => {
            // language: f16 is storage only
            note.impossible("convert to f16 (f16 is storage only: store it)");
        }
        Expr::Convert {
            to: ScalarType::Bf16,
            ..
        } => {
            // language: bf16 is storage only
            note.impossible("convert to bf16 (bf16 is storage only: store it)");
        }
        Expr::Convert {
            to: ScalarType::Bool,
            ..
        } => {
            // language: bool is not a number, so nothing converts to it
            note.impossible("convert to bool");
        }
        _ => {}
    }
    for child in expr.children() {
        scan_expr(child, note);
    }
}
