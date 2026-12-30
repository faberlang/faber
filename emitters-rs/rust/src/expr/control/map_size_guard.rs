//! Map size guard for loops whose body adds keys by bracket store.
//!
//! Need b5ecd2a4, ruling O1(3): a bracket store `m[k] ← v` that adds a key to
//! a map while a loop over that same map runs traps with one message on every
//! target. A bracket store can add a key but never remove one, so comparing
//! the map length with its length at loop entry, at the head of every step
//! (the exhausted test included), catches every insert. The check is emitted
//! only for a loop over a map local or parameter whose body holds such a
//! store; every other loop is unchanged.
//!
//! The walk of a guarded loop runs a snapshot of the map's entries (the
//! body writes the map, so a live borrow would not compile) through an
//! explicit `loop`, so the check sits where the MIR condition block puts it
//! and `perge` returns to it while `rumpe` skips it.

use super::super::trap_form::{self, TrapKind};
use super::{CodegenError, ExprEmitter, HirExpression, HirExpressionKind};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirNonNullKind};

/// The single failure text, identical on every target.
const SIZE_CHANGED: &str = "map changed size during iteration";

/// Temporaries of one guarded walk: the recorded size and the snapshot cursor.
pub(super) struct MapSizeGuard {
    size: String,
    cursor: String,
}

impl MapSizeGuard {
    /// The guard for a loop over `iter` with body `body`, or `None` when
    /// `iter` is not a map local or parameter that the body bracket-stores
    /// into.
    pub(super) fn detect_in_view(
        emitter: &ExprEmitter<'_, '_>,
        iter: &HirExpression,
        view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    ) -> Option<Self> {
        let source = match &iter.kind {
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => inner,
            _ => iter,
        };
        let HirExpressionKind::Path(def) = &source.kind else {
            return None;
        };
        if !view_bracket_stores_into(view, *def) {
            return None;
        }
        Some(Self {
            size: emitter.codegen.temp_name('z', iter.id.0),
            cursor: emitter.codegen.temp_name('u', iter.id.0),
        })
    }

    /// `{ let z = (m).len(); let mut u = `, ready for the snapshot expression.
    pub(super) fn write_open(
        &self,
        emitter: &mut ExprEmitter<'_, '_>,
        iter: &HirExpression,
    ) -> Result<(), CodegenError> {
        emitter.writer.write("{ let ");
        emitter.writer.write(&self.size);
        emitter.writer.write(" = (");
        emitter.generate_narrowed_use(iter)?;
        emitter.writer.write(").len(); let mut ");
        emitter.writer.write(&self.cursor);
        emitter.writer.write(" = ");
        Ok(())
    }

    /// `.into_iter(); `: ends the snapshot expression.
    pub(super) fn write_snapshot_end(emitter: &mut ExprEmitter<'_, '_>) {
        emitter.writer.write(".into_iter(); ");
    }

    /// `loop { <size check> let Some(<pattern>) = u.next() else { break; }; `.
    pub(super) fn write_step_head(
        &self,
        emitter: &mut ExprEmitter<'_, '_>,
        iter: &HirExpression,
        pattern: &str,
    ) -> Result<(), CodegenError> {
        emitter.writer.write("loop { ");
        emitter.writer.write(&trap_form::require_open());
        emitter.writer.write("(");
        emitter.generate_narrowed_use(iter)?;
        emitter.writer.write(").len() == ");
        emitter.writer.write(&self.size);
        emitter.writer.write(&format!(
            ", {}); ",
            trap_form::kind(TrapKind::Other(SIZE_CHANGED))
        ));
        emitter.writer.write("let Some(");
        emitter.writer.write(pattern);
        emitter.writer.write(") = ");
        emitter.writer.write(&self.cursor);
        emitter.writer.write(".next() else { break; }; ");
        Ok(())
    }

    /// ` } }`: closes the `loop` and the guard block.
    pub(super) fn write_close(emitter: &mut ExprEmitter<'_, '_>) {
        emitter.writer.write(" } }");
    }
}

/// Whether `view` holds a bracket store `place[k] ← v` whose `place` is the
/// local or parameter `def`. Same sameness rule as the MIR lowering
/// (`body_bracket_stores_into`) and the check-time loop shape.
fn view_bracket_stores_into(
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    def: DefId,
) -> bool {
    struct Stores {
        def: DefId,
        found: bool,
    }
    impl Stores {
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
    impl HirVisitor for Stores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                    if self.is_target(target) =>
                {
                    self.found = true;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut stores = Stores { def, found: false };
    view.visit_with(&mut stores);
    stores.found
}
