//! Preserve generic list element reads when specialization selects the byte-buffer carrier.
//!
//! A source `list<T, N>` index has type `T`, whereas a direct bounded byte-buffer index
//! has type `u8`. Substituting `T = b8` must therefore retain a bit-preserving scalar
//! conversion at that read, not change the indexing contract of every byte buffer.
//! Run before declaration substitution, while the original list element types are available.

use super::{
    FxHashMap, MirAggregateFields, MirAggregateItem, MirCallee, MirConversion, MirConversionFlavor,
    MirError, MirFunction, MirGenericBindings, MirIntrinsic, MirLocalId, MirOperand,
    MirOptionChainLink, MirOptionOp, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValueKind, NumericWidth, Primitive, Span, Type, TypeId, TypeTable,
};
use radix_types::BitsWidth;

pub fn ensure_byte_index_type(types: &mut TypeTable) {
    if types
        .types()
        .iter()
        .any(|ty| matches!(ty, Type::Bits(BitsWidth::B8)))
    {
        types.sized_numeric(Primitive::Int, NumericWidth::U8);
    }
}

pub fn preserve_index_results(
    types: &TypeTable,
    function: &mut MirFunction,
    bindings: &MirGenericBindings,
) -> Result<(), MirError> {
    if !bindings
        .values()
        .any(|ty| matches!(types.get(ty.semantic_id()), Type::Bits(BitsWidth::B8)))
    {
        return Ok(());
    }
    let locals = function
        .locals
        .iter()
        .map(|local| (local.id, local.ty))
        .chain(function.params.iter().map(|param| (param.local, param.ty)))
        .collect();
    let temps = function
        .temps
        .iter()
        .map(|temp| (temp.id, temp.ty))
        .collect();
    let mut reads = ByteReads {
        types,
        bindings,
        locals,
        temps,
        declarations: &mut function.temps,
        prefix: Vec::new(),
    };
    for block in &mut function.blocks {
        let mut statements = Vec::with_capacity(block.statements.len());
        for mut statement in std::mem::take(&mut block.statements) {
            reads.statement(&mut statement)?;
            statements.append(&mut reads.prefix);
            statements.push(statement);
        }
        reads.terminator(&mut block.terminator)?;
        statements.append(&mut reads.prefix);
        block.statements = statements;
    }
    Ok(())
}

struct ByteReads<'a> {
    types: &'a TypeTable,
    bindings: &'a MirGenericBindings,
    locals: FxHashMap<MirLocalId, MirType>,
    temps: FxHashMap<MirTempId, MirType>,
    declarations: &'a mut Vec<MirTemp>,
    prefix: Vec<MirStatement>,
}

impl ByteReads<'_> {
    fn payload(&self, mut ty: TypeId) -> TypeId {
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        ty
    }

    fn byte_element(&self, element: TypeId) -> bool {
        let element = self.payload(element);
        let Type::Param(name) = self.types.get(element) else {
            return false;
        };
        self.bindings.get(name).is_some_and(|ty| {
            matches!(
                self.types.get(self.payload(ty.semantic_id())),
                Type::Bits(BitsWidth::B8)
            )
        })
    }

    /// Inspect original storage types, not the specialized `BoundedOcteti` declaration.
    fn is_generic_byte_read(&self, place: &MirPlace) -> bool {
        let ty = match place.base {
            MirPlaceBase::Local(id) => self.locals.get(&id),
            MirPlaceBase::Temp(id) => self.temps.get(&id),
        };
        let Some(mut ty) = ty.map(|ty| ty.semantic_id()) else {
            return false;
        };
        for (position, projection) in place.projections.iter().enumerate() {
            ty = self.payload(ty);
            match (projection, self.types.get(ty)) {
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    Type::BoundedArray { element, .. },
                ) => {
                    if position + 1 == place.projections.len() && self.byte_element(*element) {
                        return true;
                    }
                    ty = *element;
                }
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    Type::Array(element)
                    | Type::RangedArray { element, .. }
                    | Type::Tensor(element, _)
                    | Type::Vector(element, _),
                ) => ty = *element,
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    Type::Map(_, value) | Type::Ledger(_, value),
                ) => ty = *value,
                (MirProjection::SharedCell, _) => {}
                _ => return false,
            }
        }
        false
    }

    fn operand(&mut self, operand: &mut MirOperand, span: Span) -> Result<(), MirError> {
        let MirOperand::Place(place) = operand else {
            return Ok(());
        };
        self.place_indexes(place, span)?;
        if !self.is_generic_byte_read(place) {
            return Ok(());
        }
        let source_ty = self
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::U8)
            .map(MirType::semantic)
            .ok_or_else(|| MirError::missing_type(span, "bounded byte index source"))?;
        let target_ty = self
            .types
            .find_equal(&Type::Bits(BitsWidth::B8))
            .map(MirType::semantic)
            .ok_or_else(|| MirError::missing_type(span, "bounded byte index result"))?;
        let id = self
            .declarations
            .iter()
            .map(|temp| temp.id.0)
            .max()
            .map_or(Some(0), |id| id.checked_add(1))
            .map(MirTempId)
            .ok_or_else(|| MirError::validation(span, "bounded byte index temporary overflow"))?;
        self.declarations.push(MirTemp {
            id,
            ty: target_ty,
            span,
        });
        let source = std::mem::replace(operand, MirOperand::Temp(id));
        self.prefix.push(MirStatement {
            span,
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(id)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![source],
                    return_ty: target_ty,
                },
            },
        });
        Ok(())
    }

    fn place_indexes(&mut self, place: &mut MirPlace, span: Span) -> Result<(), MirError> {
        for projection in &mut place.projections {
            if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
                self.operand(index, span)?;
            }
        }
        Ok(())
    }

    fn operands(&mut self, operands: &mut [MirOperand], span: Span) -> Result<(), MirError> {
        for operand in operands {
            self.operand(operand, span)?;
        }
        Ok(())
    }

    fn callee(&mut self, callee: &mut MirCallee, span: Span) -> Result<(), MirError> {
        match callee {
            MirCallee::Value(operand) => self.operand(operand, span),
            MirCallee::Closure(closure) => self.operand(&mut closure.environment, span),
            MirCallee::Function(_) | MirCallee::Definition { .. } => Ok(()),
        }
    }

    fn option(&mut self, op: &mut MirOptionOp, span: Span) -> Result<(), MirError> {
        match op {
            MirOptionOp::None => Ok(()),
            MirOptionOp::Some(value)
            | MirOptionOp::IsNil(value)
            | MirOptionOp::IsNotNil(value)
            | MirOptionOp::Unwrap { value, .. } => self.operand(value, span),
            MirOptionOp::Coalesce { value, fallback } => {
                self.operand(value, span)?;
                self.operand(fallback, span)
            }
            MirOptionOp::Chain { base, link } => {
                self.operand(base, span)?;
                match link {
                    MirOptionChainLink::Index(index) => self.operand(index, span),
                    MirOptionChainLink::Call { callee, args } => {
                        self.callee(callee, span)?;
                        self.operands(args, span)
                    }
                    MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {
                        Ok(())
                    }
                }
            }
        }
    }

    fn statement(&mut self, statement: &mut MirStatement) -> Result<(), MirError> {
        let span = statement.span;
        match &mut statement.kind {
            MirStatementKind::Assign { place, value } => {
                self.place_indexes(place, span)?;
                match &mut value.kind {
                    MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                        self.operand(operand, span)
                    }
                    MirValueKind::Binary { lhs, rhs, .. } => {
                        self.operand(lhs, span)?;
                        self.operand(rhs, span)
                    }
                    MirValueKind::Closure(closure) => self.operand(&mut closure.environment, span),
                    MirValueKind::Option(op) => self.option(op, span),
                    MirValueKind::TensorExtent { tensor, .. } => self.operand(tensor, span),
                }
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(place) = destination {
                    self.place_indexes(place, span)?;
                }
                self.callee(callee, span)?;
                self.operands(args, span)
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(place) = destination {
                    self.place_indexes(place, span)?;
                }
                self.operands(&mut call.args, span)?;
                if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                    if let Some(recovery) = &mut conversion.recovery {
                        self.operand(recovery, span)?;
                    }
                    for defaults in &mut conversion.struct_defaults {
                        for field in &mut defaults.fields {
                            self.operand(&mut field.value, span)?;
                        }
                    }
                }
                Ok(())
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.place_indexes(destination, span)?;
                match &mut aggregate.fields {
                    MirAggregateFields::Ordered(items) => {
                        for item in items {
                            let (MirAggregateItem::Operand(operand)
                            | MirAggregateItem::Spread(operand)) = item;
                            self.operand(operand, span)?;
                        }
                    }
                    MirAggregateFields::Named(fields) => {
                        for field in fields {
                            self.operand(&mut field.value, span)?;
                        }
                    }
                    MirAggregateFields::Keyed(entries) => {
                        for entry in entries {
                            self.operand(&mut entry.key, span)?;
                            self.operand(&mut entry.value, span)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn terminator(&mut self, terminator: &mut MirTerminator) -> Result<(), MirError> {
        let span = terminator.span;
        match &mut terminator.kind {
            MirTerminatorKind::Return(Some(value))
            | MirTerminatorKind::ReturnError(value)
            | MirTerminatorKind::Branch {
                condition: value, ..
            }
            | MirTerminatorKind::Switch { value, .. } => self.operand(value, span),
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(place) = destination {
                    self.place_indexes(place, span)?;
                }
                self.callee(callee, span)?;
                self.operands(args, span)?;
                self.place_indexes(error_place, span)
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "bounded_byte_instantiation_test.rs"]
mod tests;
