//! Qualification refusal for lockstep reductions that a target cannot lower.
//!
//! Authored `et` clauses can join sources onto a reduction head, and the analyzed HIR keeps
//! them as `lockstep` entries. Supported tensor heads are desugared before this scan;
//! remaining heads are refused by name except plain range forms supported by TypeScript,
//! Swift, Haskell and COBOL, the range-led heads C folds, the range-led heads Go folds over its
//! shared machine-index walk, and MIR range walks including tensor-first clif walks. Faber re-emission and
//! the FHIR artifact return before this check. The visitor
//! reads the module without mutation, loading, or I/O and reports the first offending
//! reduction in walk order.

use crate::codegen::Target;
use crate::hir::visit::{HirVisitor, walk_expr};
use crate::hir::{HirBlock, HirExpression, HirExpressionKind, HirModule, HirStatementKind};
use crate::semantic::{SemanticError, SemanticErrorKind};
use radix_types::{Primitive, Type, TypeId, TypeTable};

/// Visitor that reports the first reduction carrying lockstep sources no lowering accepts.
struct LockstepScan<'a> {
    target: Target,
    types: &'a TypeTable,
    found: Option<SemanticError>,
}

// Range lockstep cursors and their exact length checks require integer members.
fn ts_integer_range(types: &TypeTable, expr: &HirExpression) -> bool {
    let Some(ty) = expr.ty else { return false };
    let Type::Range(element, _) = types.get(types.peel_access_marker(ty).1) else {
        return false;
    };
    fn integer(types: &TypeTable, ty: TypeId) -> bool {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Alias(_, inner) => integer(types, *inner),
            Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _) => true,
            _ => false,
        }
    }
    integer(types, *element)
}

fn supported_tensor(types: &TypeTable, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        let ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Tensor(element, _) | Type::Matrix(element, _) => {
                let element = types.peel_access_marker(*element).1;
                !matches!(types.get(element), Type::Option(_) | Type::Union(_))
            }
            _ => false,
        }
    })
}

fn single_term(body: &HirBlock) -> bool {
    matches!((body.statements.as_slice(), body.expr.as_deref()), ([], Some(_)))
        || matches!((body.statements.as_slice(), body.expr.as_deref()), ([statement], None) if matches!(statement.kind, HirStatementKind::Return(Some(_))))
}

impl HirVisitor for LockstepScan<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found.is_some() {
            return;
        }
        if let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } = &expr.kind
            && !lockstep.is_empty()
        {
            let range_kinds = matches!(source.kind, HirExpressionKind::Range { .. })
                && lockstep
                    .iter()
                    .all(|joined| matches!(joined.source.kind, HirExpressionKind::Range { .. }));
            // The C emitter folds range-led heads over its reduction walk:
            // the supported identities with no coordinates, grouping,
            // thread, or custom identity. Mixed range/list and range/tensor
            // companions reach the emitter, which owns their carrier refusals.
            let range_led = matches!(source.kind, HirExpressionKind::Range { .. })
                || lockstep
                    .iter()
                    .any(|joined| matches!(joined.source.kind, HirExpressionKind::Range { .. }));
            // C, clif and TypeScript walks bind raw members and execute the ordered
            // conversion prelude; the other native walks still refuse it.
            let converted_survivor = lockstep.iter().any(|joined| {
                prelude.iter().any(
                    |stmt| matches!(&stmt.kind, HirStatementKind::Local(local) if local.def_id == joined.binding.0),
                )
            });
            let mut converted_supported = false;
            let supported = match self.target {
                // Tensor-primary walks use a written range companion as their driver.
                Target::MirClif | Target::MirStepper => {
                    let range_primary = matches!(source.kind, HirExpressionKind::Range { .. });
                    let tensor_primary = supported_tensor(self.types, source)
                        && lockstep
                            .iter()
                            .any(|joined| matches!(joined.source.kind, HirExpressionKind::Range { .. }));
                    (range_primary || tensor_primary)
                        && lockstep.iter().all(|joined| {
                            matches!(joined.source.kind, HirExpressionKind::Range { .. })
                                || supported_tensor(self.types, &joined.source)
                        })
                        && coordinates.is_empty()
                        && (tensor_primary || walk_coordinates.is_empty())
                        && group.is_none()
                        && filum.is_none()
                        && (matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        ) || (tensor_primary
                            && matches!(op, radix_hir::HirReductionOp::ArgMax | radix_hir::HirReductionOp::ArgMin)
                            && source
                                .ty
                                .is_some_and(|ty| match self.types.get(self.types.peel_access_marker(ty).1) {
                                    Type::Tensor(_, shape) | Type::Matrix(_, shape) => {
                                        radix_types::i64s_from_literal_index(*shape, self.types)
                                            .is_some_and(|dims| dims.len() == 1)
                                    }
                                    _ => false,
                                }))
                            || (self.target == Target::MirStepper && range_kinds))
                }
                target if target.is_mir_backed() => {
                    range_kinds
                        && coordinates.is_empty()
                        && walk_coordinates.is_empty()
                        && group.is_none()
                        && filum.is_none()
                }
                Target::HirC => {
                    range_led
                        && coordinates.is_empty()
                        && walk_coordinates.len() <= 1
                        && group.is_none()
                        && filum.is_none()
                        && identity.is_none()
                        && matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        )
                }
                target if target.supports_python_range_lockstep() => {
                    binding.is_some()
                        && body.as_ref().is_some_and(single_term)
                        && prelude.is_empty()
                        && raw_binding.is_none()
                        && lockstep.iter().all(|joined| joined.raw_binding.is_none())
                        && range_kinds
                        && coordinates.is_empty()
                        && walk_coordinates.is_empty()
                        && group.is_none()
                        && filum.is_none()
                        && filter.is_none()
                        && !*mutable
                        && matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        )
                }
                target if target.supports_swift_range_reduction_lockstep() => {
                    binding.is_some()
                        && body.is_some()
                        && prelude.is_empty()
                        && raw_binding.is_none()
                        && lockstep.iter().all(|joined| joined.raw_binding.is_none())
                        && range_kinds
                        && ts_integer_range(self.types, source)
                        && lockstep
                            .iter()
                            .all(|joined| ts_integer_range(self.types, &joined.source))
                        && coordinates.is_empty()
                        && walk_coordinates.is_empty()
                        && group.is_none()
                        && filum.is_none()
                        && filter.is_none()
                        && !*mutable
                }
                Target::HirTypeScript => {
                    converted_supported = true;
                    binding.is_some()
                        && range_kinds
                        && ts_integer_range(self.types, source)
                        && lockstep
                            .iter()
                            .all(|joined| ts_integer_range(self.types, &joined.source))
                        && coordinates.is_empty()
                        && walk_coordinates.is_empty()
                        && group.is_none()
                        && filum.is_none()
                        && !*mutable
                        && matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        )
                }
                Target::HirRust => {
                    // The Rust fold walks written integer ranges over one shared
                    // index after evaluating every axis: no coordinates beyond
                    // the synthetic rank one, grouping, thread, custom identity,
                    // mutable binder, or conversion prelude. The emitter owns the
                    // carrier refusals (an `inf` accumulator).
                    range_kinds
                        && ts_integer_range(self.types, source)
                        && lockstep
                            .iter()
                            .all(|joined| joined.raw_binding.is_none() && ts_integer_range(self.types, &joined.source))
                        && coordinates.is_empty()
                        && walk_coordinates.is_empty()
                        && group.is_none()
                        && filum.is_none()
                        && identity.is_none()
                        && prelude.is_empty()
                        && raw_binding.is_none()
                        && !*mutable
                        && matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        )
                }
                Target::HirGo => {
                    // The Go walk folds range-led heads over the shared
                    // machine-index `itera` lockstep walk: written integer
                    // ranges, no coordinates beyond the synthetic rank one,
                    // grouping, thread, custom identity, or conversion
                    // prelude. Mixed range/list and range/tensor companions,
                    // inf carriers, and nonportable machine widths reach the
                    // emitter, which owns their named refusals.
                    binding.is_some()
                        && range_kinds
                        && ts_integer_range(self.types, source)
                        && lockstep
                            .iter()
                            .all(|joined| joined.raw_binding.is_none() && ts_integer_range(self.types, &joined.source))
                        && coordinates.is_empty()
                        && walk_coordinates.len() <= 1
                        && group.is_none()
                        && filum.is_none()
                        && identity.is_none()
                        && prelude.is_empty()
                        && raw_binding.is_none()
                        && matches!(
                            op,
                            radix_hir::HirReductionOp::Sum
                                | radix_hir::HirReductionOp::Product
                                | radix_hir::HirReductionOp::Max
                                | radix_hir::HirReductionOp::Min
                                | radix_hir::HirReductionOp::Count
                                | radix_hir::HirReductionOp::All
                                | radix_hir::HirReductionOp::Any
                                | radix_hir::HirReductionOp::First
                        )
                }
                _ => false,
            } && (!converted_survivor
                || converted_supported
                || matches!(self.target, Target::MirClif | Target::HirC)
                || (self.target == Target::MirStepper && !range_kinds));
            if !supported {
                self.found = Some(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ReductionLockstepUnsupported,
                    SemanticErrorKind::LoweringError,
                    expr.span,
                ));
                return;
            }
        }
        // Accepted heads are still walked so nested unsupported lockstep refuses too.
        walk_expr(self, expr);
    }
}

/// The first lockstep reduction in the module that no lowering accepts, as a named refusal;
/// `None` when `target` lowers every lockstep head present.
///
/// The module and type table must be coherently analyzed. Walk order picks the reported site.
#[must_use]
pub fn find(hir: &HirModule, target: Target, types: &TypeTable) -> Option<SemanticError> {
    let mut scan = LockstepScan { target, types, found: None };
    scan.visit_program(hir);
    scan.found
}
#[cfg(test)]
#[path = "qualify_lockstep_test.rs"]
mod tests;
