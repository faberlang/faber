//! Hidden scalar formals and stable type-arena indices for runtime size carriers.
//!
//! Generic size values that have no source-level tensor-axis witness are carried through explicit
//! size arguments as compiler-owned scalar parameters. The arena indices are reserved before MIR
//! body lowering borrows the type table; function builders then append matching hidden formals.

use radix_hir::{HirTypeParam, visit::HirVisitor};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirLocal as MirLocalDecl, MirParam, MirParamMode, MirType};
use radix_semantic_core::{IndexExpr, IndexId, Primitive, TypeId, TypeTable};

/// Pre-intern runtime scalar parameter terms used as hidden size carriers during monomorphization.
/// The arena is immutable once the body lowerer borrows it, so reserve positions from authored
/// callable signatures before generic instances add their compiler-owned formals.
pub(super) fn ensure_runtime_scalar_parameter_indices(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct CarrierIndexBound(usize);
    impl HirVisitor for CarrierIndexBound {
        fn visit_function(&mut self, function: &radix_hir::HirFunction) {
            let size_params = function
                .type_params
                .iter()
                .filter(|parameter| parameter.kind == radix_syntax::GenericParamKind::Size)
                .count();
            self.0 = self.0.max(
                function
                    .params
                    .len()
                    .saturating_add(size_params)
                    .saturating_add(2),
            );
            radix_hir::visit::walk_function(self, function);
        }
    }
    let owner_sizes = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(strukt) => Some(
                strukt
                    .type_params
                    .iter()
                    .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                    .count(),
            ),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let mut bound = CarrierIndexBound(0);
    bound.visit_program(hir);
    for parameter in 0..bound.0.saturating_add(owner_sizes) {
        let Ok(parameter) = u32::try_from(parameter) else {
            break;
        };
        types.intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter { parameter }));
    }
}

impl super::FunctionBuilder<'_> {
    /// Append hidden scalar formals for generic size parameters that have no source-level
    /// parameter witness. Calls may supply these only through explicit size arguments; generic
    /// inference without a declared carrier remains fail-closed.
    pub(super) fn add_missing_size_carrier_params(&mut self, params: &[&HirTypeParam], span: Span) {
        for parameter in params
            .iter()
            .filter(|parameter| parameter.kind == radix_syntax::GenericParamKind::Size)
        {
            if self
                .signature
                .size_param_sources
                .contains_key(&parameter.def_id)
            {
                continue;
            }
            let Ok(ordinal) = u32::try_from(self.storage.params.len()) else {
                self.errors.push(super::MirError::validation(
                    span,
                    "generic size carrier parameter ordinal overflow",
                ));
                return;
            };
            self.signature.hidden_size_start.get_or_insert(ordinal);
            let shape = (0..self.types.index_count()).find_map(|index| {
                let Ok(index) = u32::try_from(index) else {
                    return None;
                };
                let index = IndexId(index);
                matches!(
                    self.types.get_index(index),
                    IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter { parameter: found })
                        if *found == ordinal
                )
                .then_some(index)
            });
            let Some(shape) = shape else {
                self.errors.push(super::MirError::validation(
                    span,
                    "generic size carrier index was not pre-interned",
                ));
                return;
            };
            let local = self.next_local_id();
            let ty = MirType::semantic(self.types.primitive(Primitive::Int));
            self.storage.params.push(MirParam {
                local,
                name: Some(parameter.name),
                ty,
                mode: MirParamMode::Owned,
                span,
            });
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: Some(parameter.name), ty, mutable: false, span });
            self.bindings
                .insert(parameter.def_id, super::LocalBinding { local, ty });
            self.signature
                .size_param_sources
                .insert(parameter.def_id, shape);
        }
    }
}

#[cfg(test)]
#[path = "runtime_size_carrier_test.rs"]
mod tests;

/// A return-only runtime scalar must retain the caller witness in the result
/// type. Its separate hidden formal still carries the value into the body.
pub(super) fn return_tensor_carries_size(types: &TypeTable, ty: TypeId, name: Symbol) -> bool {
    fn contains(types: &TypeTable, index: IndexId, name: Symbol) -> bool {
        match types.get_index(index) {
            IndexExpr::Param(symbol) => *symbol == name,
            IndexExpr::Tuple(items) => items.iter().any(|item| contains(types, *item, name)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => contains(types, *base, name),
            IndexExpr::Divide { numerator, .. } => contains(types, *numerator, name),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                contains(types, *lhs, name) || contains(types, *rhs, name)
            }
            _ => false,
        }
    }
    match types.get(ty) {
        radix_semantic_core::Type::Tensor(_, shape) => contains(types, *shape, name),
        radix_semantic_core::Type::Alias(_, inner) => return_tensor_carries_size(types, *inner, name),
        _ => false,
    }
}
