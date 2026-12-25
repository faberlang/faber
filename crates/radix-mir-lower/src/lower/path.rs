//! Path expressions, including imported constants and scalars.

use super::{
    DefId, FunctionBuilder, FxHashSet, HirExpression, HirLiteral, InterfaceConstValue, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirConstant, MirConversion, MirConversionFlavor, MirError, MirIntrinsic,
    MirOperand, MirPlace, MirShapeExpr, MirType, MirValueKind, Primitive, ShapeRelationBoundary, Span, Type, TypeId,
    index_contains_runtime_extent, symbolic_size_index,
};

impl FunctionBuilder<'_> {
    /// Resolve captures/locals before imported constants, variants, cached constants, size
    /// witnesses, and function values.
    pub(super) fn lower_path(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        if let Some((_, shape)) = self.types.assoc_size_value_indices.get(&def_id) {
            let shape = *shape;
            let ty = self.expr_ty(expr)?;
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None })),
                ty,
                expr.span,
            ));
        }
        if let Some((temp, _)) = self.lazy_cursor_temps.get(&def_id) {
            return Some(MirOperand::Temp(*temp));
        }
        if let Some(place) = self.closures.captured_bindings.get(&def_id).cloned() {
            let storage_ty = self
                .closures
                .captured_binding_metadata
                .get(&def_id)
                .map(|(_, ty)| *ty);
            let place = self.adapt_narrowed_place(place, storage_ty, expr);
            return Some(MirOperand::Place(place));
        }
        let Some(binding) = self.bindings.get(&def_id).copied() else {
            if let Some(value) = self.lower_unbound_path(def_id, expr) {
                return Some(value);
            }
            // A call argument may name a parameter the provider signature supplies.
            if !self
                .context
                .body_tables
                .function_params
                .contains_key(&def_id)
            {
                self.errors
                    .push(MirError::not_yet(expr.span, "path that does not resolve to a local value"));
            }
            return None;
        };

        let place = self.adapt_narrowed_place(MirPlace::local(binding.local), Some(binding.ty), expr);
        Some(self.maybe_materialize_refined_path(place, expr))
    }

    /// Resolve a path with no local binding, in one order for every reader: a selective-import
    /// constant, a variant constructor, a top-level constant, a size parameter, then a function
    /// value.
    ///
    /// Shared by `lower_path` and `lower_projectable_place` so a projection base is resolved
    /// exactly like a value read; callers own the refusal when no case matches.
    pub(super) fn lower_unbound_path(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        if let Some(value) = self
            .context
            .frozen
            .consts
            .imported_constant_bindings
            .get(&def_id)
            .cloned()
        {
            return self.lower_imported_constant(&value, expr);
        }
        if self
            .context
            .frozen
            .enums
            .variant_parents
            .contains_key(&def_id)
        {
            let Some(field_names) = self.context.variant_fields.get(&def_id) else {
                self.errors
                    .push(MirError::unsupported(expr.span, "enum variant path is missing field metadata"));
                return None;
            };
            if !field_names.is_empty() {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "payload enum variant path without constructor call",
                ));
                return None;
            }
            let ty = self.variant_value_ty(expr)?;
            return Some(self.construct_temp(
                MirAggregateKind::EnumVariant(def_id),
                MirAggregateFields::Ordered(Vec::new()),
                ty,
                expr.span,
            ));
        }
        if let Some(konst) = self
            .context
            .frozen
            .consts
            .top_level_consts
            .get(&def_id)
            .copied()
        {
            let binding = self.lower_top_level_const_binding(def_id, konst, expr.span)?;
            return Some(MirOperand::Place(MirPlace::local(binding.local)));
        }
        // Size parameters carry symbolic shape operands until instantiation, unless a
        // runtime-axis witness supplies their value.
        if let Some(name) = self.signature.size_params.get(&def_id).copied()
            && let Some(shape) = self
                .signature
                .size_param_sources
                .get(&def_id)
                .copied()
                .or_else(|| symbolic_size_index(self.types, name))
        {
            if index_contains_runtime_extent(self.types, shape, &mut FxHashSet::default()) {
                let mut arguments = Vec::new();
                let expression =
                    match self.lower_shape_expr(shape, &mut arguments, None, ShapeRelationBoundary::FunctionEntry, 0) {
                        Ok(expression) => expression,
                        Err(message) => {
                            self.errors.push(MirError::not_yet(expr.span, message));
                            return None;
                        }
                    };
                // A device body reads the axis extent the launch already carries, as the loop
                // bounds do: no `f64` shape-size call.
                if self.is_device_lowering()
                    && let MirShapeExpr::TensorAxis { argument, axis } = &expression
                    && let Some(MirOperand::Place(tensor)) = usize::try_from(*argument)
                        .ok()
                        .and_then(|index| arguments.get(index))
                {
                    let ty = self.expr_ty(expr)?;
                    return Some(self.assign_temp(
                        MirValueKind::TensorExtent { tensor: MirOperand::Place(tensor.clone()), axis: *axis },
                        ty,
                        expr.span,
                    ));
                }
                let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                let scalar =
                    self.runtime_call_value(MirIntrinsic::TensorShapeSize(expression), arguments, int_ty, expr.span);
                let numerus = self.expr_ty(expr)?;
                if numerus == int_ty {
                    return Some(scalar);
                }
                return Some(self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: int_ty,
                        target_ty: numerus,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![scalar],
                    numerus,
                    expr.span,
                ));
            }
            return Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }));
        }
        if let Some(value) = self.lower_function_value(def_id, expr) {
            return Some(value);
        }
        None
    }

    /// Lower a folded imported constant to the constant its interface carries. Text values use
    /// the raw payload symbol installed with the interface; list constants are rebuilt in the
    /// importing function from their element values, the way a same-module list literal lowers.
    pub(super) fn lower_imported_constant(
        &mut self,
        value: &InterfaceConstValue,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let InterfaceConstValue::List(items) = value {
            let Type::Array(element) = *self.normalized_type(expr.ty?) else {
                return None;
            };
            let span = expr.span;
            let mut operands = Vec::with_capacity(items.len());
            for item in items {
                operands.push(self.lower_imported_value(item, element, span)?);
            }
            return self.construct_array_from_operands(operands, expr);
        }
        self.lower_imported_scalar(value, expr.ty, expr.span)
    }

    /// Lower one folded interface value at `ty`, recursing into nested lists.
    ///
    /// A flat element goes through `lower_imported_scalar`; a list element rebuilds an
    /// array at the element type its parent's array carries, the way a nested list
    /// literal lowers in the importing function.
    pub(super) fn lower_imported_value(
        &mut self,
        value: &InterfaceConstValue,
        ty: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        let InterfaceConstValue::List(items) = value else {
            return self.lower_imported_scalar(value, Some(ty), span);
        };
        let Type::Array(element) = *self.normalized_type(ty) else {
            return None;
        };
        let mut operands = Vec::with_capacity(items.len());
        for item in items {
            operands.push(self.lower_imported_value(item, element, span)?);
        }
        let fields = operands
            .into_iter()
            .map(MirAggregateItem::Operand)
            .collect::<Vec<_>>();
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(fields),
            MirType::semantic(ty),
            span,
        ))
    }

    /// Lower supported interface scalars; text requires its exact payload in the consumer interner,
    /// while lists and out-of-range signed values return `None`.
    pub(super) fn lower_imported_scalar(
        &mut self,
        value: &InterfaceConstValue,
        ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirOperand> {
        match value {
            InterfaceConstValue::Int(value) => {
                if let Ok(unsigned) = u64::try_from(*value) {
                    return self.lower_literal(&HirLiteral::Int(unsigned), ty, span);
                }
                let signed = i64::try_from(*value).ok()?;
                Some(MirOperand::Constant(MirConstant::Int(signed)))
            }
            InterfaceConstValue::Float(value) => self.lower_literal(&HirLiteral::Float(*value), ty, span),
            InterfaceConstValue::Bool(value) => Some(MirOperand::Constant(MirConstant::Bool(*value))),
            InterfaceConstValue::Text(value) => {
                let symbol = self.context.interner?.lookup(value)?;
                Some(MirOperand::Constant(MirConstant::String(symbol)))
            }
            InterfaceConstValue::List(_) => None,
        }
    }
}

#[cfg(test)]
#[path = "path_test.rs"]
mod path_test;
