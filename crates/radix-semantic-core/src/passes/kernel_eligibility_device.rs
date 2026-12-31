//! Consumer-side KIR representation and inline-depth checks on the explicit proof domain.
//! These checks do not change the producer's portable proof whitelist.

use super::kernel_eligibility_report::{KernelEligibilityReport, pure_static_helpers, vacuum};
use crate::{DefId, IndexExpr, NumericWidth, Primitive, Resolver, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{
    HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLiteral, HirLocal, HirModule,
};

/// KIR reserves one frame for the lane itself (or its outer reduction term).
pub const MAX_SOURCE_HELPER_FRAMES: usize = 7;

pub fn inline_depths(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &Resolver,
    report: &KernelEligibilityReport,
) -> FxHashMap<DefId, usize> {
    let mut selected = pure_static_helpers(hir, types, report);
    if selected.is_empty() {
        return FxHashMap::default();
    }
    let fields = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Struct(record) => Some((
                item.def_id,
                record
                    .fields
                    .iter()
                    .filter(|field| !field.is_static())
                    .map(|field| field.ty)
                    .collect(),
            )),
            _ => None,
        })
        .chain(
            resolver
                .imported_file_structs()
                .into_iter()
                .map(|(id, fields, _, _)| {
                    (
                        id,
                        fields
                            .into_iter()
                            .filter(|field| {
                                field.modifier != Some(radix_syntax::FieldModifier::Const)
                            })
                            .map(|field| field.ty)
                            .collect(),
                    )
                }),
        )
        .collect();
    for item in &hir.items {
        if selected.contains(&item.def_id)
            && let HirItemKind::Function(function) = &item.kind
            && !(Shape {
                types,
                fields: &fields,
                supported: true,
            })
            .supports(function)
        {
            selected.remove(&item.def_id);
        }
    }
    let mut depths = FxHashMap::default();
    for &id in &selected {
        helper_depth(id, &selected, report, &mut depths, MAX_SOURCE_HELPER_FRAMES);
    }
    depths
}

fn helper_depth(
    id: DefId,
    selected: &FxHashSet<DefId>,
    report: &KernelEligibilityReport,
    memo: &mut FxHashMap<DefId, usize>,
    remaining: usize,
) -> Option<usize> {
    if remaining == 0 || !selected.contains(&id) {
        return None;
    }
    if let Some(&depth) = memo.get(&id) {
        return (depth <= remaining).then_some(depth);
    }
    let mut depth = 1;
    for &dependency in &report.get(id)?.dependencies {
        depth = depth.max(1 + helper_depth(dependency, selected, report, memo, remaining - 1)?);
    }
    memo.insert(id, depth);
    Some(depth)
}

struct Shape<'a> {
    types: &'a TypeTable,
    fields: &'a FxHashMap<DefId, Vec<TypeId>>,
    supported: bool,
}

impl Shape<'_> {
    fn supports(mut self, function: &HirFunction) -> bool {
        if !function
            .ret_ty
            .is_some_and(|ty| self.value(ty, 0) || vacuum(self.types, ty))
            || !function.params.iter().all(|param| self.value(param.ty, 0))
        {
            return false;
        }
        self.visit_function(function);
        self.supported
    }

    fn parameterized_float(&self, expr: &HirExpression) -> bool {
        let Some(mut ty) = expr.ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Vector(inner, _) => ty = *inner,
                Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(_)) => return true,
                _ => return false,
            }
        }
    }

    fn scalar(&self, ty: TypeId, record_field: bool) -> bool {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.scalar(*inner, record_field),
            Type::SizedNumeric(Primitive::Int, width) => match width {
                NumericWidth::SignedBits(bits) => (2..=63).contains(bits),
                NumericWidth::UnsignedBits(bits) => (1..=63).contains(bits),
                _ => width.integer_range().is_some(),
            },
            Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64,
            ) => true,
            Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format)) => matches!(
                (format.is_signed(), format.exp_bits(), format.mant_bits()),
                (false, 8, 0) | (true, 4, 3) | (true, 2, 1)
            ),
            Type::Bits(width) => (1..=64).contains(&width.bits()),
            // A flag is representable as a record field (the portable proof does not allow a
            // bare bool parameter, result, or expression).
            Type::Primitive(Primitive::Bool) => record_field,
            _ => false,
        }
    }

    fn value(&self, ty: TypeId, records: usize) -> bool {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.value(*inner, records),
            Type::Vector(element, index) => {
                let index = match self.types.get_index(*index) {
                    IndexExpr::Tuple(axes) if axes.len() == 1 => axes[0],
                    _ => *index,
                };
                // Every register lane needs a scalar KIR carrier; aggregate support
                // across a call boundary does not extend to aggregate vector elements.
                matches!(
                    radix_types::evaluate_index_dimension(index, self.types),
                    Ok(Some(1..=4))
                ) && self.scalar(*element, records != 0)
            }
            Type::Struct(def) if records < 8 => self.fields.get(def).is_some_and(|fields| {
                !fields.is_empty() && fields.iter().all(|&ty| self.value(ty, records + 1))
            }),
            _ => self.scalar(ty, records != 0),
        }
    }
}

impl HirVisitor for Shape<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        self.supported &= local.ty.is_some_and(|ty| self.value(ty, 0));
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.supported &= expr
            .ty
            .is_some_and(|ty| self.value(ty, 0) || vacuum(self.types, ty));
        // The lane inliner can transport supported parameterized floats, but its unary and
        // binary operators cannot compute on them. A portable structural row alone is not
        // a lowering proof for such an operation.
        self.supported &= match &expr.kind {
            HirExpressionKind::Unary(_, operand) => {
                !self.parameterized_float(expr) && !self.parameterized_float(operand)
            }
            HirExpressionKind::Binary(_, left, right) => {
                !self.parameterized_float(expr)
                    && !self.parameterized_float(left)
                    && !self.parameterized_float(right)
            }
            _ => true,
        };
        if !self.supported {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Call(_, _, args, _) => {
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
            }
            HirExpressionKind::Index(object, index) => {
                self.visit_expr(object);
                if !matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
                    self.visit_expr(index);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}
