//! Typed, read-only floating grid terms and their explicit launch capture context.
//!
//! The analyzed HIR supplies the grid domain and term type. Admission is deliberately narrower
//! than ordinary host emission: no calls, allocation, captured writes or recoverable faults until
//! those have a verified launch protocol. Local declarations and structured control flow use the
//! ordinary statement/return emitter, not an expression-only approximation of the term body.

use crate::error::unsupported;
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
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. }
                | HirLiteral::Bool(_),
            )
            | E::Binary(..)
            | E::Unary(..)
            | E::Block(_)
            | E::Loop(_)
            | E::Dum(..)
            | E::Si {
                then_catch: None, ..
            }
            | E::Tuple(..)
            | E::Intervallum { .. } => {}
            E::Itera { filum: None, .. } | E::IteraRange { .. } => {}
            _ => self.unsupported = true,
        }
        walk_expr(self, expr);
    }
}

impl Emitter<'_> {
    /// Lower an admitted float grid reduction to one typed callback and one block dispatch.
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
            return Err(unsupported("grid reduction outside the C floating subset"));
        };
        if !matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
            || group.is_some()
            || filum.is_none()
            || identity.is_some()
            || coordinates.is_empty()
        {
            return Err(unsupported("grid reduction outside the C floating subset"));
        }
        let (Some(binding), Some(body)) = (*binding, body.as_ref()) else {
            return Err(unsupported("grid reduction without an element body"));
        };
        let mut facts = TermFacts::default();
        facts.declared.insert(binding.0);
        facts.declared.extend(coordinates.iter().map(|(id, _)| *id));
        facts.visit_block(body);
        if facts.unsupported || !facts.written.is_subset(&facts.declared) {
            return Err(unsupported(
                "grid term without a verified read-only execution plan",
            ));
        }
        for ty in &facts.local_types {
            if !matches!(
                classify(self.types, *ty)?,
                Ty::Float | Ty::Float32 | Ty::Int | Ty::Sized(_) | Ty::Bool
            ) {
                return Err(unsupported(
                    "grid term local without a non-allocating scalar carrier",
                ));
            }
        }
        let source_value = self.expr(source)?;
        let Value::Tensor(elem @ (TensorElem::Float | TensorElem::Float32)) = source_value.value
        else {
            return Err(unsupported("grid reduction source outside f32/f64"));
        };
        let result_ty = expression
            .ty
            .map(|ty| classify(self.types, ty))
            .transpose()?
            .ok_or_else(|| unsupported("grid reduction without a result type"))?;
        if result_ty != elem.ty() {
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
        let outer_locals = std::mem::take(&mut self.locals);
        let outer_scope = std::mem::replace(&mut self.scope, Namer::program_scope());
        let outer_returns = std::mem::replace(&mut self.returns, Returns::Value(result_ty));
        let outer_current = self.current.take();
        let outer_loops = std::mem::take(&mut self.loops);
        let outer_depth = std::mem::take(&mut self.depth);
        let outer_exits = std::mem::take(&mut self.fac_exits);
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
            if self.ref_params.contains(&def_id)
                || !matches!(
                    local.ty,
                    Ty::Float | Ty::Float32 | Ty::Int | Ty::Sized(_) | Ty::Bool | Ty::Tensor(_)
                )
            {
                return Err(unsupported(
                    "grid capture without a by-value read-only carrier",
                ));
            }
            let field = format!("capture_{}", def_id.0);
            writeln!(
                context_decl,
                "    {};",
                self.declare(local.ty, &field, false)?
            )
            .ok();
            initializers.push(local.name.clone());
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
        let result = self.block(&mut helper, body);
        self.locals = outer_locals;
        self.scope = outer_scope;
        self.returns = outer_returns;
        self.current = outer_current;
        self.loops = outer_loops;
        self.depth = outer_depth;
        self.fac_exits = outer_exits;
        result?;
        helper.push_str("    faber_trap(\"grid term ended without a return\");\n}\n");
        self.grid_reduction_helpers.push(context_decl + &helper);
        let product = if *op == HirReductionOp::Product {
            "true"
        } else {
            "false"
        };
        let text = format!(
            "(__extension__ ({{ faber_tensor_{marker} faber_grid_tensor_{id} = {}; {context_name} ctx_{id} = {{ {} }}; faber_grid_reduce_{marker}({helper_name}, &ctx_{id}, faber_tensor_{marker}_length(faber_grid_tensor_{id}), {product}, faber_generated_worker_count()); }}))",
            source_value.text,
            initializers.join(", ")
        );
        Ok(Operand::new(text, Value::from(result_ty)).with_effect(true))
    }
}

/// HIR C has no general kernel-launch write log or fault record yet. In particular, an authored
/// lane loop must never silently become the ordinary serial host loop. This slice only admits
/// entries containing a grid fold and rejects all other device execution protocols.
pub(crate) fn admit_kernel(function: &HirFunction) -> Result<(), CodegenError> {
    if !function.is_kernel {
        return Ok(());
    }
    #[derive(Default)]
    struct KernelFacts {
        grids: usize,
        unverified: bool,
    }
    impl HirVisitor for KernelFacts {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Reduction { filum: Some(_), .. } => self.grids += 1,
                HirExpressionKind::Itera { filum: Some(_), .. }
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
    if function.err_ty.is_some() || facts.grids == 0 || facts.unverified {
        return Err(unsupported(
            "kernel without a verified C grid-reduction execution plan",
        ));
    }
    Ok(())
}
