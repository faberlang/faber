//! Desugar admitted tensor/matrix lockstep reduction heads at target qualification.
//!
//! This converts extra sources into indexed body locals and hoists effectful sources in
//! source order. Non-tensor/matrix heads remain untouched for the MIR lowering backstop.

use crate::{IndexExpr, NumericWidth, Type, TypeTable};
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr_mut};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::Primitive;

/// Rewrite lockstep reduction heads whose sources are tensors or matrices.
pub fn desugar(hir: &mut HirModule, types: &mut TypeTable, interner: &mut Interner) {
    let ids = Ids::from_module(hir);
    Rewriter {
        types,
        interner,
        ids,
        kernel: false,
        source_serial: 0,
    }
    .visit_program_mut(hir);
}

struct Rewriter<'a> {
    types: &'a mut TypeTable,
    interner: &'a mut Interner,
    ids: Ids,
    kernel: bool,
    source_serial: u32,
}

impl HirVisitorMut for Rewriter<'_> {
    fn visit_function_mut(&mut self, function: &mut HirFunction) {
        let was_kernel = self.kernel;
        self.kernel = function.is_kernel;
        radix_hir::visit::walk_function_mut(self, function);
        self.kernel = was_kernel;
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Rewrite nested reductions before deciding whether this enclosing head can be handled.
        walk_expr_mut(self, expr);
        let kind = std::mem::replace(&mut expr.kind, HirExpressionKind::Error);
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            mut coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            mut body,
            identity,
            mutable,
            mut prelude,
            raw_binding,
        } = kind
        else {
            expr.kind = kind;
            return;
        };

        // Lane reductions must remain visible to grid selection. Pure field reads can
        // be used directly; sources that need hoisting still require a statement scope.
        if lockstep.is_empty()
            || body.is_none()
            || group.is_some()
            || filum.is_some()
                && (!lane_source_read(&source)
                    || lockstep
                        .iter()
                        .any(|extra| !matches!(extra.source.kind, HirExpressionKind::Path(_))))
            || tensor_shape(source.ty, self.types).is_none()
        {
            expr.kind = HirExpressionKind::Reduction {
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
            };
            return;
        }
        let all_sources_supported = lockstep
            .iter()
            .all(|extra| tensor_shape(extra.source.ty, self.types).is_some());
        if !all_sources_supported {
            expr.kind = HirExpressionKind::Reduction {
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
            };
            return;
        }
        let coordinate_ty = if self.kernel {
            self.types.sized_numeric(Primitive::Int, NumericWidth::I32)
        } else {
            self.types.primitive(Primitive::Int)
        };

        let rank = tensor_shape(source.ty, self.types)
            .map(|(_, shape)| match self.types.get_index(shape) {
                IndexExpr::Tuple(dims) => dims.len(),
                _ => 1,
            })
            .unwrap_or(1);
        if coordinates.is_empty() && !walk_coordinates.is_empty() {
            // Typecheck allocates the identities without mutable access to the interner.
            // Give each hidden coordinate a distinct spelling before target lowering.
            coordinates = walk_coordinates
                .into_iter()
                .map(|(id, _)| {
                    let name = loop {
                        let serial = self.ids.next_coord;
                        self.ids.next_coord += 1;
                        let name = format!("__reducta_coord_{serial}");
                        if self.interner.lookup(&name).is_none() {
                            break self.interner.intern(&name);
                        }
                    };
                    (id, name)
                })
                .collect();
        } else if coordinates.is_empty() {
            coordinates = (0..rank)
                .map(|_| {
                    let def = self.ids.next_def();
                    let serial = self.ids.next_coord;
                    self.ids.next_coord = self.ids.next_coord.saturating_add(1);
                    let name = self.interner.intern(&format!("__reducta_coord_{serial}"));
                    (def, name)
                })
                .collect();
        }
        // WHY: tensor bracket coordinate lists carry a static bounded-list type
        // (`tensor_index::check_tensor_bracket_slot_list_index`) so post-qualification
        // `kernel_legality` does not reject the synthesized index list as a host heap `lista`.
        let index_capacity = self
            .types
            .intern_index(IndexExpr::Literal(coordinates.len() as u64));
        let index_ty = self.types.bounded_array(coordinate_ty, index_capacity);

        let mut statements = Vec::new();
        let mut sources = Vec::with_capacity(lockstep.len() + 1);
        sources.push(*source);
        sources.extend(lockstep.iter().map(|extra| extra.source.clone()));
        let rewritten_sources = sources
            .into_iter()
            .map(|source| {
                if filum.is_some() && lane_source_read(&source) {
                    source
                } else {
                    self.hoist_source(source, &mut statements)
                }
            })
            .collect::<Vec<_>>();
        let primary = rewritten_sources[0].clone();
        let mut extra_locals = Vec::with_capacity(lockstep.len());
        let mut filter_replacements = Vec::with_capacity(lockstep.len());
        for (extra, indexed_source) in lockstep
            .into_iter()
            .zip(rewritten_sources.into_iter().skip(1))
        {
            let element_ty = tensor_shape(extra.source.ty, self.types)
                .map(|(element, _)| self.types.peel_access_marker(element).1);
            let indexed = self.index_read(
                indexed_source.clone(),
                &coordinates,
                coordinate_ty,
                index_ty,
                element_ty,
                expr.span,
            );
            // A converted lockstep binder already owns a prelude local that converts
            // its raw member. The prelude runs once per element ahead of the filter,
            // so the conversion lands on the indexed member in that local and the
            // filter and term read the converted binder directly; no body local or
            // filter rewrite is needed.
            if replace_prelude_conversion_source(&mut prelude, extra.binding.0, indexed) {
                continue;
            }
            let indexed = self.index_read(
                indexed_source.clone(),
                &coordinates,
                coordinate_ty,
                index_ty,
                element_ty,
                expr.span,
            );
            filter_replacements.push(FilterReplacement {
                binder: extra.binding.0,
                source: indexed_source,
                coordinates: coordinates.clone(),
                coordinate_ty,
                index_ty,
                element_ty,
                span: expr.span,
            });
            extra_locals.push(HirStatement {
                id: self.ids.next_hir(),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: extra.binding.0,
                    name: extra.binding.1,
                    ty: element_ty,
                    init: Some(indexed),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: expr.span,
            });
        }
        if let Some(body) = &mut body {
            let mut prepended = extra_locals;
            prepended.append(&mut body.statements);
            body.statements = prepended;
        }

        let filter = filter.map(|mut condition| {
            replace_binders(&mut condition, &mut self.ids, &filter_replacements);
            condition
        });
        let reduction = HirExpression {
            id: expr.id,
            kind: HirExpressionKind::Reduction {
                op,
                source: Box::new(primary),
                lockstep: Vec::new(),
                coordinates,
                walk_coordinates: Vec::new(),
                group,
                filum,
                binding,
                filter,
                body,
                identity,
                mutable,
                prelude,
                raw_binding,
            },
            ty: expr.ty,
            span: expr.span,
        };
        // Do not wrap a lane reduction in an empty block: grid selection must see it.
        if statements.is_empty()
            && matches!(
                &reduction.kind,
                HirExpressionKind::Reduction { filum: Some(_), .. }
            )
        {
            *expr = reduction;
            return;
        }
        let wrapper_id = self.ids.next_hir();
        expr.id = wrapper_id;
        expr.kind = HirExpressionKind::Block(HirBlock::simple(
            statements,
            Some(Box::new(reduction)),
            expr.span,
        ));
    }
}

fn lane_source_read(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => matches!(base.kind, HirExpressionKind::Path(_)),
        _ => false,
    }
}

impl Rewriter<'_> {
    fn hoist_source(
        &mut self,
        source: HirExpression,
        statements: &mut Vec<HirStatement>,
    ) -> HirExpression {
        if matches!(source.kind, HirExpressionKind::Path(_)) {
            return source;
        }
        let serial = self.source_serial;
        self.source_serial = self.source_serial.saturating_add(1);
        let name = self.interner.intern(&format!("__reducta_src_{serial}"));
        let def_id = self.ids.next_def();
        let ty = source.ty;
        statements.push(HirStatement {
            id: self.ids.next_hir(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty,
                init: Some(source.clone()),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: source.span,
        });
        HirExpression {
            id: self.ids.next_hir(),
            kind: HirExpressionKind::Path(def_id),
            ty,
            span: source.span,
        }
    }

    fn index_read(
        &mut self,
        source: HirExpression,
        coordinates: &[(DefId, Symbol)],
        coordinate_ty: radix_types::TypeId,
        index_ty: radix_types::TypeId,
        element_ty: Option<radix_types::TypeId>,
        span: Span,
    ) -> HirExpression {
        make_index_read(
            &mut self.ids,
            source,
            coordinates,
            coordinate_ty,
            index_ty,
            element_ty,
            span,
        )
    }
}

/// Point a converted lockstep binder's prelude local at its indexed raw member.
///
/// The lowered prelude local initializes the authored binder with a conversion over
/// the hidden raw member (`Path(raw)`). After the head becomes an indexed body walk,
/// that member is an index read, so the conversion operand is replaced. Returns
/// `false` when no prelude local defines `authored`, which is the unconverted case.
fn replace_prelude_conversion_source(
    prelude: &mut [HirStatement],
    authored: DefId,
    indexed: HirExpression,
) -> bool {
    let Some(local) = prelude.iter_mut().find_map(|stmt| match &mut stmt.kind {
        HirStatementKind::Local(local) if local.def_id == authored => Some(local),
        _ => None,
    }) else {
        return false;
    };
    let Some(init) = &mut local.init else {
        return false;
    };
    let HirExpressionKind::Conversion { source, .. } = &mut init.kind else {
        return false;
    };
    **source = indexed;
    true
}

fn make_index_read(
    ids: &mut Ids,
    mut source: HirExpression,
    coordinates: &[(DefId, Symbol)],
    coordinate_ty: radix_types::TypeId,
    index_ty: radix_types::TypeId,
    element_ty: Option<radix_types::TypeId>,
    span: Span,
) -> HirExpression {
    source.id = ids.next_hir();
    let indices = coordinates
        .iter()
        .map(|(def, _)| {
            HirArrayElement::Expr(HirExpression {
                id: ids.next_hir(),
                kind: HirExpressionKind::Path(*def),
                ty: Some(coordinate_ty),
                span,
            })
        })
        .collect();
    let index = HirExpression {
        id: ids.next_hir(),
        kind: HirExpressionKind::Array(indices),
        ty: Some(index_ty),
        span,
    };
    HirExpression {
        id: ids.next_hir(),
        kind: HirExpressionKind::Index(Box::new(source), Box::new(index)),
        ty: element_ty,
        span,
    }
}

struct FilterReplacement {
    binder: DefId,
    source: HirExpression,
    coordinates: Vec<(DefId, Symbol)>,
    coordinate_ty: radix_types::TypeId,
    index_ty: radix_types::TypeId,
    element_ty: Option<radix_types::TypeId>,
    span: Span,
}

fn replace_binders(expr: &mut HirExpression, ids: &mut Ids, replacements: &[FilterReplacement]) {
    struct Replace<'a> {
        ids: &'a mut Ids,
        replacements: &'a [FilterReplacement],
    }
    impl HirVisitorMut for Replace<'_> {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Path(def) = expr.kind
                && let Some(replacement) = self.replacements.iter().find(|r| r.binder == def)
            {
                let mut indexed = make_index_read(
                    self.ids,
                    replacement.source.clone(),
                    &replacement.coordinates,
                    replacement.coordinate_ty,
                    replacement.index_ty,
                    replacement.element_ty,
                    replacement.span,
                );
                indexed.span = expr.span;
                *expr = indexed;
                return;
            }
            walk_expr_mut(self, expr);
        }
    }
    Replace { ids, replacements }.visit_expr_mut(expr);
}

/// Return an indexed source's peeled element and shape, rejecting other source types.
fn tensor_shape(
    ty: Option<radix_types::TypeId>,
    types: &TypeTable,
) -> Option<(radix_types::TypeId, radix_types::IndexId)> {
    let (_, ty) = types.peel_access_marker(ty?);
    match types.get(ty) {
        Type::Tensor(element, shape) | Type::Matrix(element, shape) => Some((*element, *shape)),
        _ => None,
    }
}

#[derive(Default)]
struct Ids {
    next_def_id: u32,
    next_hir_id: u32,
    next_coord: u32,
}
impl Ids {
    fn from_module(module: &HirModule) -> Self {
        let mut scan = IdScan::default();
        scan.visit_program(module);
        for item in &module.items {
            scan.max_hir = scan.max_hir.max(item.id.0);
            scan.max_def = scan.max_def.max(item.def_id.0);
        }
        Self {
            next_def_id: scan.max_def.saturating_add(1),
            next_hir_id: scan.max_hir.saturating_add(1),
            next_coord: 0,
        }
    }
    fn next_def(&mut self) -> DefId {
        let id = DefId(self.next_def_id);
        self.next_def_id = self.next_def_id.saturating_add(1);
        id
    }
    fn next_hir(&mut self) -> HirId {
        let id = HirId(self.next_hir_id);
        self.next_hir_id = self.next_hir_id.saturating_add(1);
        id
    }
}
#[derive(Default)]
struct IdScan {
    max_def: u32,
    max_hir: u32,
}
impl HirVisitor for IdScan {
    fn visit_def(&mut self, def: DefId, _name: Symbol) {
        self.max_def = self.max_def.max(def.0);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.max_hir = self.max_hir.max(expr.id.0);
        radix_hir::visit::walk_expr(self, expr);
    }
    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        self.max_hir = self.max_hir.max(stmt.id.0);
        radix_hir::visit::walk_stmt(self, stmt);
    }
}
