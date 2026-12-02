//! Zero values for types, structs and enums, and omitted optional operands.

use super::{
    DefId, FunctionBuilder, MirAggregateFields, MirAggregateKind, MirConstant, MirError, MirNamedOperand, MirOperand,
    MirType, MirValueKind, Primitive, Span, Type, TypeId, aggregate,
};

impl FunctionBuilder<'_> {
    /// Type omitted nil as the declared payload for MIR-ID callees lacking optional flags; absent
    /// imported types retain bare nil.
    pub(super) fn omitted_optional_operand(&mut self, ty: Option<TypeId>, span: Span) -> MirOperand {
        // Imported parameter metadata omits types; its optional signature flag admits bare nil.
        let Some(ty) = ty else {
            return MirOperand::Constant(MirConstant::Nil);
        };
        // A `ref`/`mut` parameter's MIR slot is the referent, not the view.
        let (_, ty) = self.types.peel_access_marker(ty);
        let ty = MirType::semantic(ty);
        self.assign_temp(MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)), ty, span)
    }

    /// Construct all fields with type zeros rather than authored defaults for an uninitialized
    /// mutable local.
    pub(super) fn type_zero_struct_operand(
        &mut self,
        def_id: DefId,
        mir_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let fields =
            self.materialize_struct_fields(def_id, Some(mir_ty), &[], &aggregate::StructFieldFill::AllZero, span)?;
        Some(self.construct_temp(
            MirAggregateKind::Struct(def_id),
            MirAggregateFields::Named(fields),
            mir_ty,
            span,
        ))
    }

    /// Use the first declared variant and zero each payload field for deterministic initialization.
    /// Missing variants or payload metadata are diagnosed instead of inventing an enum
    /// representation.
    pub(super) fn type_zero_enum_operand(&mut self, def_id: DefId, mir_ty: MirType, span: Span) -> Option<MirOperand> {
        let variants = self
            .context
            .frozen
            .enums
            .enum_variants
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let Some(&first) = variants.first() else {
            self.errors.push(MirError::unsupported(
                span,
                "enum type zero-init before MIR lowering completed: enum has no variants",
            ));
            return None;
        };
        let Some(field_names) = self.context.variant_fields.get(&first).cloned() else {
            self.errors.push(MirError::unsupported(
                span,
                "enum type zero-init before MIR lowering completed: variant payload metadata missing",
            ));
            return None;
        };
        let mut fields = Vec::with_capacity(field_names.len());
        for name in field_names {
            let Some(field_ty) = self
                .context
                .frozen
                .enums
                .variant_field_tys
                .get(&first)
                .and_then(|tys| tys.get(&name))
                .copied()
            else {
                self.errors.push(MirError::unsupported(
                    span,
                    "enum type zero-init before MIR lowering completed: variant payload type metadata missing",
                ));
                return None;
            };
            let value = self.type_zero_operand(field_ty.semantic_id(), span)?;
            fields.push(MirNamedOperand { name, value });
        }
        Some(self.construct_temp(
            MirAggregateKind::EnumVariant(first),
            MirAggregateFields::Named(fields),
            mir_ty,
            span,
        ))
    }

    /// Construct a type-shaped zero without applying authored defaults.
    ///
    /// Options and nil-containing unions use nil; other unions choose their first member, and enums
    /// choose their first variant. Supported collections use empty aggregates. Unsupported types,
    /// empty unions/enums, or missing payload metadata record errors and return `None`. Recursive
    /// field initialization has no cycle guard; do not request an infinitely nested value.
    pub(crate) fn type_zero_operand(&mut self, ty: TypeId, span: Span) -> Option<MirOperand> {
        let mir_ty = MirType::semantic(ty);
        match self.normalized_type(ty) {
            Type::Primitive(Primitive::Float) => Some(MirOperand::Constant(MirConstant::Float(0.0))),
            Type::Primitive(Primitive::Bool) => Some(MirOperand::Constant(MirConstant::Bool(false))),
            Type::Primitive(Primitive::None | Primitive::Unknown) | Type::Option(_) => {
                Some(MirOperand::Constant(MirConstant::Nil))
            }
            Type::Primitive(Primitive::Void) => Some(MirOperand::Constant(MirConstant::Unit)),
            Type::Primitive(Primitive::Int) => Some(MirOperand::Constant(MirConstant::Int(0))),
            // Bare zeros have primitive types; typed temps retain sized slot types for field/local
            // validation.
            Type::Primitive(Primitive::Signed | Primitive::Unsigned) | Type::SizedNumeric(Primitive::Int, _) => {
                Some(self.assign_temp(MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), mir_ty, span))
            }
            // An unranged policy-float cell zero-inits as the bare float of its width.
            // Ranged floats refuse zero-init (matching `Type::RangedInt`) so an out-of-range
            // `0.0` is never silently materialized without a store check.
            Type::SizedNumeric(Primitive::Float, _) | Type::PolicyFloat(_, _) => Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                mir_ty,
                span,
            )),
            Type::Primitive(Primitive::String | Primitive::Ascii) => {
                Some(MirOperand::Constant(MirConstant::String(self.context.empty_textus)))
            }
            Type::Primitive(Primitive::Bytes) => Some(MirOperand::Constant(MirConstant::Bytes(Vec::new()))),
            Type::Primitive(Primitive::Regex) => {
                self.errors
                    .push(MirError::not_yet(span, "regex type zero-init before MIR lowering completed"));
                None
            }
            Type::Primitive(Primitive::Match) => {
                self.errors
                    .push(MirError::not_yet(span, "regex match type zero-init"));
                None
            }
            Type::Union(members) => {
                let nihil = self.types.primitive(Primitive::None);
                if members.contains(&nihil) {
                    Some(MirOperand::Constant(MirConstant::Nil))
                } else {
                    // Without nil, choose the first member's zero and type it as the union for
                    // destination validation.
                    let Some(&first) = members.first() else {
                        self.errors.push(MirError::unsupported(
                            span,
                            "union type zero-init before MIR lowering completed: union has no members",
                        ));
                        return None;
                    };
                    let member_zero = self.type_zero_operand(first, span)?;
                    Some(self.assign_temp(MirValueKind::Operand(member_zero), mir_ty, span))
                }
            }
            Type::Array(_) => Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Map(_, _) | Type::Ledger(_, _) => {
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(Vec::new()), mir_ty, span))
            }
            Type::Set(_) => {
                Some(self.construct_temp(MirAggregateKind::Set, MirAggregateFields::Ordered(Vec::new()), mir_ty, span))
            }
            Type::Sparse(_, _) => Some(self.construct_temp(
                MirAggregateKind::SparseTensor,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Words { .. } => Some(self.construct_temp(
                MirAggregateKind::Words,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Pages { .. } => Some(self.construct_temp(
                MirAggregateKind::Pages,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Complex(component) => {
                let comp_ty = MirType::semantic(*component);
                let zero = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                    comp_ty,
                    span,
                );
                Some(self.construct_temp(
                    MirAggregateKind::Complex,
                    MirAggregateFields::Ordered(vec![
                        radix_mir::MirAggregateItem::Operand(zero.clone()),
                        radix_mir::MirAggregateItem::Operand(zero),
                    ]),
                    mir_ty,
                    span,
                ))
            }
            Type::Struct(def_id) => self.type_zero_struct_operand(*def_id, mir_ty, span),
            Type::Enum(def_id) => self.type_zero_enum_operand(*def_id, mir_ty, span),
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "type zero-init before MIR lowering completed"));
                None
            }
        }
    }
}
