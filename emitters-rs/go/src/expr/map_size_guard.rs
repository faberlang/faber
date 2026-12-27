//! A map loop whose body bracket-stores into the same map traps when the
//! store added a key (need b5ecd2a4, ruling O1(3)).
//!
//! Go's `range` over a map tolerates inserts, so the walk could visit a key
//! the loop itself added. The loop remembers the map length on entry and
//! compares it at the head of every step; one after the last body run catches
//! an insert on the final step. A `rumpe` leaves the loop without that last
//! comparison (the body may have stored a key and then stopped), so a body with
//! a `rumpe` keeps only the step-head comparison. A loop without a bracket
//! store into its own map pays nothing.

use crate::GoCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirForMode, HirNonNullKind, HirStatement,
    HirStatementKind,
};
use radix_types::Type;

const LEN_VAR: &str = "_mapLen";
const TRAP_TEXT: &str = "map changed size during iteration";

/// The size guard of one map loop: emitted around and inside the Go `for`.
pub(crate) struct MapSizeGuard<'a> {
    source: &'a HirExpression,
    /// The loop has no `rumpe`, so a comparison after the loop is exact.
    check_after_loop: bool,
}

impl<'a> MapSizeGuard<'a> {
    /// `Some` when `iter` is a map local or parameter and `body` bracket-stores
    /// into it.
    pub(crate) fn detect(
        codegen: &GoCodegen<'_>,
        mode: HirForMode,
        iter: &'a HirExpression,
        body: &HirBlock,
    ) -> Option<Self> {
        if mode == HirForMode::Range {
            return None;
        }
        let source = match &iter.kind {
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => inner,
            _ => iter,
        };
        let HirExpressionKind::Path(def) = &source.kind else {
            return None;
        };
        let is_map = iter
            .ty
            .map(|ty| super::normalize_receiver_type(codegen.types.get(ty), codegen.types))
            .is_some_and(|ty| matches!(ty, Type::Map(_, _)));
        if !is_map {
            return None;
        }
        let mut scan = BodyScan {
            def: *def,
            stores: false,
            breaks: false,
        };
        scan.visit_block(body);
        scan.stores.then_some(Self {
            source: iter,
            check_after_loop: !scan.breaks,
        })
    }

    /// `_mapLen := len(<map>)`, before the `for`.
    pub(crate) fn write_open(
        &self,
        codegen: &GoCodegen<'_>,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        writer.write(LEN_VAR);
        writer.write(" := len(");
        generate_expr(codegen, self.source, writer)?;
        writer.write("); ");
        Ok(())
    }

    /// The step-head comparison, the first thing in the loop body.
    pub(crate) fn head_check(
        &self,
        codegen: &GoCodegen<'_>,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        writer.write("if len(");
        generate_expr(codegen, self.source, writer)?;
        writer.write(&format!(
            ") != {LEN_VAR} {{ {} }}",
            crate::trap_form::fail(codegen, TRAP_TEXT)
        ));
        Ok(())
    }

    /// The comparison after the last body run, right after the `for`.
    pub(crate) fn write_after_loop(
        &self,
        codegen: &GoCodegen<'_>,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        if self.check_after_loop {
            writer.write("; ");
            self.head_check(codegen, writer)?;
        }
        Ok(())
    }
}

struct BodyScan {
    def: radix_hir::DefId,
    stores: bool,
    breaks: bool,
}

impl BodyScan {
    fn is_target(&self, target: &HirExpression) -> bool {
        let HirExpressionKind::Index(object, _) = &target.kind else {
            return false;
        };
        let object = match &object.kind {
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => inner,
            _ => object,
        };
        matches!(&object.kind, HirExpressionKind::Path(def) if *def == self.def)
    }
}

impl HirVisitor for BodyScan {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if matches!(stmt.kind, HirStatementKind::Break(_)) {
            self.breaks = true;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
                if self.is_target(target) =>
            {
                self.stores = true;
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}
