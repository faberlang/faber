//! Typed, read-only floating grid terms and their explicit launch capture context.
//!
//! The analyzed HIR supplies the grid domain and term type. Admission is deliberately narrower
//! than ordinary host emission: no calls, allocation, captured writes or recoverable faults until
//! those have a verified launch protocol. Local declarations and structured control flow use the
//! ordinary statement/return emitter, not an expression-only approximation of the term body.

use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use crate::items::Returns;
use crate::names::Namer;
use crate::ty::{IntWidth, TensorElem, Ty, classify};
use crate::{Emitter, Local};
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirLiteral, HirLocal, HirReductionOp,
    HirStatement, HirStatementKind, TypeId,
};
use std::fmt::Write as _;

#[derive(Default)]
struct TermFacts {
    declared: FxHashSet<DefId>,
    referenced: FxHashSet<DefId>,
    written: FxHashSet<DefId>,
    unsupported: bool,
    local_types: Vec<TypeId>,
}

impl HirVisitor for TermFacts {
    fn visit_def(&mut self, id: DefId, _name: radix_lexer::Symbol) {
        self.declared.insert(id);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.declared.insert(local.def_id);
        if let Some(ty) = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
        {
            self.local_types.push(ty);
        } else {
            self.unsupported = true;
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        if let HirStatementKind::IncDec(inc) = &statement.kind {
            match inc.target.kind {
                HirExpressionKind::Path(id) => {
                    self.written.insert(id);
                }
                _ => self.unsupported = true,
            }
        }
        walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        use HirExpressionKind as E;
        match &expr.kind {
            E::Path(id) => {
                self.referenced.insert(*id);
            }
            E::Assign(place, _) => match place.kind {
                E::Path(id) => {
                    self.written.insert(id);
                }
                _ => self.unsupported = true,
            },
            E::Index(base, indices) => {
                self.visit_expr(base);
                // A tensor coordinate array is syntax for the checked accessor, not an
                // allocated list. Do not admit array expressions elsewhere in a worker.
                if let E::Array(elements) = &indices.kind {
                    for element in elements {
                        match element {
                            radix_hir::HirArrayElement::Expr(coordinate) => {
                                self.visit_expr(coordinate)
                            }
                            _ => self.unsupported = true,
                        }
                    }
                } else {
                    self.visit_expr(indices);
                }
                return;
            }
            E::Literal(
                HirLiteral::Int(_)
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. }
                | HirLiteral::Bool(_),
            )
            | E::Binary(..)
            | E::Unary(..)
            | E::Block(_)
            | E::Loop(_)
            | E::While(..)
            | E::If {
                then_catch: None, ..
            }
            | E::Tuple(..)
            | E::Range { .. } => {}
            E::For { filum: None, .. } | E::ForRange { .. } => {}
            _ => self.unsupported = true,
        }
        walk_expr(self, expr);
    }
}

impl Emitter<'_> {
    /// Lower an admitted grid reduction to one typed callback and one block dispatch.
    pub(crate) fn grid_float_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            ..
        } = &expression.kind
        else {
            return Err(not_yet("grid reduction outside the C floating subset"));
        };
        if *filum == Some(radix_hir::HirFilumDirective::Ordered) {
            return Err(crate::error::ordered_reduction());
        }
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        if !matches!(
            op,
            HirReductionOp::Sum
                | HirReductionOp::Product
                | HirReductionOp::Max
                | HirReductionOp::Min
                | HirReductionOp::ArgMax
                | HirReductionOp::ArgMin
        ) || group.is_some()
            || filum.is_none()
            || identity.is_some()
            || coordinates.is_empty()
        {
            return Err(not_yet("grid reduction outside the C floating subset"));
        }
        let (Some(binding), Some(body)) = (*binding, body.as_ref()) else {
            return Err(not_yet("grid reduction without an element body"));
        };
        let mut facts = TermFacts::default();
        facts.declared.insert(binding.0);
        facts.declared.extend(coordinates.iter().map(|(id, _)| *id));
        facts.visit_block(body);
        if facts.unsupported || !facts.written.is_subset(&facts.declared) {
            return Err(not_yet(
                "grid term without a verified read-only execution plan",
            ));
        }
        for ty in &facts.local_types {
            if !matches!(
                classify(self.type_view(), *ty)?,
                Ty::Float | Ty::Float32 | Ty::Int | Ty::Sized(_) | Ty::Bool
            ) {
                return Err(not_yet(
                    "grid term local without a non-allocating scalar carrier",
                ));
            }
        }
        let source_value = self.expr(source)?;
        let Value::Tensor(elem) = source_value.value else {
            return Err(not_yet("grid reduction source outside a numeric tensor"));
        };
        if !matches!(
            elem,
            TensorElem::Float | TensorElem::Float32 | TensorElem::Int | TensorElem::Sized(_)
        ) {
            return Err(not_yet("grid reduction source outside a numeric tensor"));
        }
        let elem_ty = elem.ty();
        let is_float = matches!(elem, TensorElem::Float | TensorElem::Float32);
        let ordered = matches!(
            op,
            HirReductionOp::Max
                | HirReductionOp::Min
                | HirReductionOp::ArgMax
                | HirReductionOp::ArgMin
        );
        let arg = matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin);
        if *op == HirReductionOp::Product && !is_float {
            return Err(not_yet("integer grid product outside the C exact fold"));
        }
        let result_ty = expression
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
            .ok_or_else(|| unsupported("grid reduction without a result type"))?;
        if arg {
            // An arg-extremum names a position: one integer index over a rank-one
            // source. A rank-two source's coordinate tuple keeps the named refusal.
            if !matches!(result_ty, Ty::Int | Ty::Sized(_)) {
                return Err(not_yet("grid arg-extremum result outside an integer index"));
            }
        } else if result_ty != elem_ty {
            return Err(unsupported(
                "grid reduction source and result type mismatch",
            ));
        }
        self.support.need(Helper::GridReduce);
        self.support.need(Helper::Trap);
        let id = self.grid_reduction_seq;
        self.grid_reduction_seq += 1;
        let helper_name = format!("faber_grid_term_{id}");
        let context_name = format!("faber_grid_context_{id}");
        let marker = elem.marker();
        let scalar = elem.c_type();
        let mut context_decl =
            format!("typedef struct {context_name} {{ faber_tensor_{marker} source;\n");
        let mut initializers = vec![format!("faber_grid_tensor_{id}")];
        let mut captures: Vec<_> = facts
            .referenced
            .difference(&facts.declared)
            .copied()
            .collect();
        captures.sort_by_key(|id| id.0);
        for def_id in &captures {
            let Some(local) = self.locals.get(def_id) else {
                continue;
            };
            if local.name.starts_with("k_") {
                continue;
            }
            let snapshot = self.ref_params.contains(def_id) && matches!(local.ty, Ty::Tensor(_));
            if (self.ref_params.contains(def_id) && !snapshot)
                || !matches!(
                    local.ty,
                    Ty::Float | Ty::Float32 | Ty::Int | Ty::Sized(_) | Ty::Bool | Ty::Tensor(_)
                )
            {
                return Err(not_yet("grid capture without a by-value read-only carrier"));
            }
        }
        let outer_locals = std::mem::take(&mut self.locals);
        let outer_scope = std::mem::replace(&mut self.scope, Namer::program_scope());
        let outer_returns = std::mem::replace(&mut self.returns, Returns::Value(elem_ty));
        let outer_current = self.current.take();
        let outer_loops = std::mem::take(&mut self.loops);
        let outer_depth = std::mem::take(&mut self.depth);
        let outer_exits = std::mem::take(&mut self.fac_exits);
        let mut lifted_ref_params = Vec::new();
        let mut helper = format!(
            "static {scalar} {helper_name}(void *opaque, size_t linear) {{\n    const {context_name} *ctx = opaque;\n    (void)ctx;\n"
        );
        for def_id in captures {
            let Some(local) = outer_locals.get(&def_id) else {
                continue;
            };
            if local.name.starts_with("k_") {
                self.locals.insert(
                    def_id,
                    Local {
                        name: local.name.clone(),
                        ty: local.ty,
                        constant: local.constant,
                    },
                );
                continue;
            }
            let snapshot = self.ref_params.contains(&def_id) && matches!(local.ty, Ty::Tensor(_));
            let field = format!("capture_{}", def_id.0);
            writeln!(
                context_decl,
                "    {};",
                self.declare(local.ty, &field, false)?
            )
            .ok();
            initializers.push(if snapshot {
                lifted_ref_params.push(def_id);
                format!("(*{})", local.name)
            } else {
                local.name.clone()
            });
            self.locals.insert(
                def_id,
                Local {
                    name: format!("ctx->{field}"),
                    ty: local.ty,
                    constant: local.constant,
                },
            );
        }
        context_decl.push_str(&format!("}} {context_name};\n"));
        for (axis, (def_id, name)) in coordinates.iter().enumerate() {
            let kind = self
                .names
                .binding_kind(*def_id)
                .ok_or_else(|| unsupported("unclassified grid coordinate"))?;
            let name = self.scope.claim(&prefixed_binding_name(
                kind,
                self.names.resolve_symbol(*name),
            ));
            let trailing =
                (axis + 1..coordinates.len()).fold("INT64_C(1)".to_owned(), |stride, axis| {
                    format!("({stride} * faber_tensor_{marker}_shape(ctx->source)[{axis}])")
                });
            writeln!(helper, "    int32_t {name} = (int32_t)(((int64_t)linear / {trailing}) % faber_tensor_{marker}_shape(ctx->source)[{axis}]);\n    (void){name};").ok();
            self.locals.insert(
                *def_id,
                Local {
                    name,
                    ty: Ty::Sized(IntWidth::I32),
                    constant: None,
                },
            );
        }
        let kind = self
            .names
            .binding_kind(binding.0)
            .ok_or_else(|| unsupported("unclassified grid element"))?;
        let name = self.scope.claim(&prefixed_binding_name(
            kind,
            self.names.resolve_symbol(binding.1),
        ));
        writeln!(helper, "    {scalar} {name} = faber_tensor_{marker}_flat_at(ctx->source, (int64_t)linear);\n    (void){name};").ok();
        self.locals.insert(
            binding.0,
            Local {
                name,
                ty: elem.ty(),
                constant: None,
            },
        );
        // Explicit returns, declarations, loops and branches all use the ordinary typed ABI.
        // Tensor reference parameters are copied into the launch context. In the helper the
        // context field is an ordinary handle, so lift its parameter identity while emitting it.
        for def_id in &lifted_ref_params {
            self.ref_params.remove(def_id);
        }
        let result = self.block(&mut helper, body);
        for def_id in &lifted_ref_params {
            self.ref_params.insert(*def_id);
        }
        self.locals = outer_locals;
        self.scope = outer_scope;
        self.returns = outer_returns;
        self.current = outer_current;
        self.loops = outer_loops;
        self.depth = outer_depth;
        self.fac_exits = outer_exits;
        result?;
        helper.push_str("    faber_trap(\"grid term ended without a return\");\n}\n");
        let mut support = String::new();
        let mut needs_store = false;
        let (reduce_name, term_name) = if ordered {
            // An ordered fold carries the value and the winning index. Strict value
            // comparison plus the lower-index tie rule makes the result independent of
            // the block count, and a number beats NaN exactly as the fold law says.
            let record = format!("faber_grid_ordered_{id}");
            let combine = format!("faber_grid_combine_{id}");
            writeln!(
                support,
                "typedef struct {record} {{\n    {scalar} value;\n    int64_t index;\n    bool seen;\n}} {record};"
            )
            .ok();
            let extremum = if matches!(op, HirReductionOp::Max | HirReductionOp::ArgMax) {
                ">"
            } else {
                "<"
            };
            writeln!(
                support,
                "static {record} {combine}({record} a, {record} b) {{\n    if (!a.seen) return b;\n    if (!b.seen) return a;"
            )
            .ok();
            if is_float {
                writeln!(
                    support,
                    "    bool a_nan = isnan(a.value);\n    bool b_nan = isnan(b.value);\n    if (a_nan != b_nan) return a_nan ? b : a;"
                )
                .ok();
            }
            writeln!(
                support,
                "    if (a.value == b.value) return a.index <= b.index ? a : b;\n    return a.value {extremum} b.value ? a : b;\n}}"
            )
            .ok();
            writeln!(
                support,
                "FABER_GRID_REDUCE(ordered_{id}, {record}, {combine}, (({record}){{0}}), true)"
            )
            .ok();
            writeln!(
                support,
                "static {record} faber_grid_ordered_term_{id}(void *opaque, size_t linear) {{\n    {record} out = {{ {helper_name}(opaque, linear), (int64_t)linear, true }};\n    return out;\n}}"
            )
            .ok();
            needs_store = true;
            (
                format!("ordered_{id}"),
                format!("faber_grid_ordered_term_{id}"),
            )
        } else if is_float {
            let kind = if *op == HirReductionOp::Product {
                "product"
            } else {
                "sum"
            };
            (format!("{marker}_{kind}"), helper_name.clone())
        } else {
            // An integer sum folds exactly in the checked exact carrier: a step that
            // leaves the integer envelope traps, and only the store narrows the result.
            writeln!(
                support,
                "static faber_i128 faber_grid_exact_term_{id}(void *opaque, size_t linear) {{\n    return (faber_i128){helper_name}(opaque, linear);\n}}"
            )
            .ok();
            needs_store = true;
            (
                "exact_sum".to_owned(),
                format!("faber_grid_exact_term_{id}"),
            )
        };
        let mut emitted = context_decl + &helper;
        emitted.push_str(&support);
        self.grid_reduction_helpers.push(emitted);
        let call = format!(
            "faber_grid_reduce_{reduce_name}({term_name}, &ctx_{id}, faber_tensor_{marker}_length(faber_grid_tensor_{id}), faber_generated_worker_count())"
        );
        let (result_text, result_value) = match op {
            HirReductionOp::ArgMax | HirReductionOp::ArgMin => (
                format!(
                    "(__extension__ ({{ faber_grid_ordered_{id} faber_grid_result_{id} = {call}; faber_grid_result_{id}.index; }}))"
                ),
                Value::Int,
            ),
            HirReductionOp::Max | HirReductionOp::Min => (
                format!(
                    "(__extension__ ({{ faber_grid_ordered_{id} faber_grid_result_{id} = {call}; faber_grid_result_{id}.value; }}))"
                ),
                Value::from(elem_ty),
            ),
            HirReductionOp::Sum | HirReductionOp::Product if is_float => {
                (call, Value::from(result_ty))
            }
            _ => (call, Value::Exact),
        };
        let text = format!(
            "(__extension__ ({{ faber_tensor_{marker} faber_grid_tensor_{id} = {}; {context_name} ctx_{id} = {{ {} }}; {result_text}; }}))",
            source_value.text,
            initializers.join(", ")
        );
        let operand = Operand::new(text, result_value).with_effect(true);
        if needs_store {
            return self.store_value(operand, result_ty);
        }
        Ok(operand)
    }
}

/// The verified execution plan a kernel function carries under this target.
///
/// `GridReduction` also covers non-kernel functions, which lower through the ordinary host
/// paths and need no launch protocol of their own.
pub(crate) enum KernelPlan {
    /// Not a kernel, or a kernel body that folds through the verified grid-reduction protocol.
    GridReduction,
    /// The body is exactly one lane loop over a tensor parameter, lowered onto the chunk pool.
    LaneLaunch,
    /// A scalar-only kernel body with no iterator, emitted as an ordinary C helper function.
    ScalarHelper,
    /// No verified execution plan; the reason names the nearest gap.
    Refused(&'static str),
}

/// Classify a function's verified execution plan.
///
/// A body that folds at least one grid reduction keeps the grid protocol and refuses the
/// protocols it never verified (faults, scans, lane loops beside the fold). A body without a
/// grid fold may still be a lane kernel, admitted by name through the chunk-pool checks.
pub(crate) fn classify_kernel(
    emitter: &Emitter,
    function: &HirFunction,
) -> Result<KernelPlan, CodegenError> {
    if !function.is_kernel {
        return Ok(KernelPlan::GridReduction);
    }
    #[derive(Default)]
    struct KernelFacts {
        grids: usize,
        ordered: bool,
        unverified: bool,
    }
    impl HirVisitor for KernelFacts {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Reduction {
                    filum: Some(radix_hir::HirFilumDirective::Lane),
                    ..
                } => self.grids += 1,
                HirExpressionKind::Reduction {
                    filum: Some(radix_hir::HirFilumDirective::Ordered),
                    ..
                } => self.ordered = true,
                HirExpressionKind::For { filum: Some(_), .. }
                | HirExpressionKind::Throw(_)
                | HirExpressionKind::Scan { .. } => self.unverified = true,
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut facts = KernelFacts::default();
    if let Some(body) = &function.body {
        facts.visit_block(body);
    }
    if facts.ordered {
        return Err(crate::error::ordered_reduction());
    }
    if facts.grids > 0 {
        return Ok(if function.err_ty.is_some() || facts.unverified {
            KernelPlan::Refused(crate::lane_kernel::GRID_PLAN_REFUSAL)
        } else {
            KernelPlan::GridReduction
        });
    }
    if crate::lane_kernel::scalar_helper_plan(emitter, function)? {
        return Ok(KernelPlan::ScalarHelper);
    }
    Ok(
        match crate::lane_kernel::lane_launch_plan(emitter, function)? {
            Ok(()) => KernelPlan::LaneLaunch,
            Err(reason) => KernelPlan::Refused(reason),
        },
    )
}
