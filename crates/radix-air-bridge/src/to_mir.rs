//! AIR to MIR re-lowering.
//!
//! AIR stays expression-shaped and immutable; this bridge materializes each AIR
//! value into a synthetic MIR local so the existing MIR validator and backends
//! can consume the detour without learning an AIR value model.

use crate::to_mir_bridge::{AirToMirContext, AirToMirError};
use handroll::FxHashMap;
use radix_air::nodes::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirLiteral, AirProgram,
    AirSymConst, AirTensorOp, AirUnOp, AirValueId,
};
use radix_hir::HirParamMode;
use radix_lexer::{MathAtom, Span, Symbol};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirIntrinsic, MirLiftOp, MirLocal, MirLocalId, MirNamedOperand,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirRuntimeCall, MirShapeExpr, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_types::exact_rational::ExactRational;
use radix_types::{
    IndexExpr, IndexId, Magnus, NumericWidth, Primitive, RuntimeExtentId, Type, TypeId, TypeTable,
    i64s_from_literal_index,
};

// Remove only dead literal/copy/negation definitions feeding an inlined scale.
// Other uses can occur both before and after attention, including in the return.
fn remove_dead_attention_scales(
    statements: &mut Vec<MirStatement>,
    terminator: &MirTerminator,
    scales: &[MirLocalId],
) {
    use radix_mir_core::visit::{MirVisitor, walk_place};

    struct Uses {
        local: MirLocalId,
        found: bool,
    }
    impl MirVisitor for Uses {
        fn visit_place(&mut self, place: &MirPlace) {
            if place.base == MirPlaceBase::Local(self.local) {
                self.found = true;
            }
            walk_place(self, place);
        }
    }

    let mut pending = scales.to_vec();
    while let Some(local) = pending.pop() {
        let Some(index) = statements.iter().position(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign { place, value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(_))) | MirValueKind::Operand(MirOperand::Place(_)) | MirValueKind::Unary { op: MirUnOp::Neg, operand: MirOperand::Place(_) }, .. } }
                if place.base == MirPlaceBase::Local(local) && place.projections.is_empty()
        )) else { continue };
        let mut uses = Uses {
            local,
            found: false,
        };
        for (other, statement) in statements.iter().enumerate() {
            if other != index {
                uses.visit_stmt(statement);
            }
        }
        uses.visit_terminator(terminator);
        if uses.found {
            continue;
        }
        let statement = statements.remove(index);
        if let MirStatementKind::Assign { value, .. } = statement.kind {
            let operand = match value.kind {
                MirValueKind::Operand(MirOperand::Place(place))
                | MirValueKind::Unary {
                    operand: MirOperand::Place(place),
                    ..
                } => Some(place),
                _ => None,
            };
            if let Some(MirPlace {
                base: MirPlaceBase::Local(parent),
                projections,
            }) = operand
                && projections.is_empty()
            {
                pending.push(parent);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------

/// Re-lower a validated AIR program into MIR.
///
/// # Errors
///
/// Returns [`AirToMirError`] values for unsupported expressions, missing value
/// references, or control-flow constructs that cannot be lowered to MIR CFG.
pub fn to_mir_program(
    program: &AirProgram,
    context: &AirToMirContext<'_>,
) -> Result<MirProgram, Vec<AirToMirError>> {
    let mut lowerer = AirProgramToMir {
        context,
        errors: Vec::new(),
        functions: Vec::new(),
    };
    lowerer.lower_program(program);

    if lowerer.errors.is_empty() {
        Ok(MirProgram {
            functions: lowerer.functions,
        })
    } else {
        Err(lowerer.errors)
    }
}

/// Re-lower one AIR function and retain the exact local assigned to each AIR value.
///
/// Unlike deriving local ids from binding positions, this mapping accounts for
/// temporary MIR locals introduced while lowering individual expressions.
///
/// # Errors
///
/// Returns [`AirToMirError`] values for unsupported expressions, missing value
/// references, or control-flow constructs that cannot be lowered to MIR CFG.
pub(super) fn to_mir_function_with_value_locals(
    function: &AirFunction,
    context: &AirToMirContext<'_>,
) -> Result<(MirFunction, FxHashMap<AirValueId, MirLocalId>), Vec<AirToMirError>> {
    // A standalone companion validation contains one function, so its local
    // function id is the first slot just as in `to_mir_program`.
    AirFunctionToMir::new(context).lower_function(MirFunctionId(0), function)
}

struct AirProgramToMir<'a, 'ctx> {
    context: &'ctx AirToMirContext<'a>,
    errors: Vec<AirToMirError>,
    functions: Vec<MirFunction>,
}

impl AirProgramToMir<'_, '_> {
    fn lower_program(&mut self, program: &AirProgram) {
        for function in &program.functions {
            // MirFunctionId is a u32-by-design id; the count of lowered
            // functions is bounded far below u32::MAX.
            #[expect(clippy::cast_possible_truncation)]
            let id = MirFunctionId(self.functions.len() as u32);
            match AirFunctionToMir::new(self.context).lower_function(id, function) {
                Ok((function, _value_locals)) => self.functions.push(function),
                Err(errors) => self.errors.extend(errors),
            }
        }
    }
}

struct AirFunctionToMir<'a, 'ctx> {
    context: &'ctx AirToMirContext<'a>,
    locals: Vec<MirLocal>,
    statements: Vec<MirStatement>,
    value_locals: FxHashMap<AirValueId, MirLocalId>,
    value_types: FxHashMap<AirValueId, MirType>,
    literal_ints: FxHashMap<AirValueId, i64>,
    literal_floats: FxHashMap<AirValueId, f64>,
    exact_decimal_text: FxHashMap<AirValueId, String>,
    exact_decimals: FxHashMap<AirValueId, String>,
    // The flag records a binary operation: lone leaves retain their existing
    // materialization path, including signed zero handling.
    exact_values: FxHashMap<AirValueId, (ExactRational, bool)>,
    attention_scales: Vec<MirLocalId>,
    literal_int_lists: FxHashMap<AirValueId, Vec<i64>>,
    literal_id_tensors: FxHashMap<AirValueId, MirLocalId>,
    formal_locals: Vec<MirLocalId>,
    next_local: u32,
    next_value: u32,
    errors: Vec<AirToMirError>,
}

impl<'a, 'ctx> AirFunctionToMir<'a, 'ctx> {
    fn new(context: &'ctx AirToMirContext<'a>) -> Self {
        Self {
            context,
            locals: Vec::new(),
            statements: Vec::new(),
            value_locals: FxHashMap::default(),
            value_types: FxHashMap::default(),
            literal_ints: FxHashMap::default(),
            literal_floats: FxHashMap::default(),
            exact_decimal_text: FxHashMap::default(),
            exact_decimals: FxHashMap::default(),
            exact_values: FxHashMap::default(),
            attention_scales: Vec::new(),
            literal_int_lists: FxHashMap::default(),
            literal_id_tensors: FxHashMap::default(),
            formal_locals: Vec::new(),
            next_local: 0,
            next_value: 0,
            errors: Vec::new(),
        }
    }

    fn lower_function(
        mut self,
        id: MirFunctionId,
        function: &AirFunction,
    ) -> Result<(MirFunction, FxHashMap<AirValueId, MirLocalId>), Vec<AirToMirError>> {
        let mut params = Vec::new();
        for param in &function.params {
            let local = self.push_value_local(
                param.value,
                param.name,
                MirType::semantic(param.ty),
                param.span,
            );
            self.formal_locals.push(local);
            params.push(MirParam {
                local,
                name: param.name,
                ty: MirType::semantic(param.ty),
                mode: match param.mode {
                    HirParamMode::Owned | HirParamMode::Axis => MirParamMode::Owned,
                    HirParamMode::Ref => MirParamMode::Ref,
                    HirParamMode::Mut => MirParamMode::MutRef,
                    HirParamMode::From => MirParamMode::Move,
                },
                span: param.span,
            });
        }

        let result = self.lower_block(&function.body);
        let terminator = MirTerminator {
            kind: MirTerminatorKind::Return(result),
            span: function.body.span,
        };

        remove_dead_attention_scales(&mut self.statements, &terminator, &self.attention_scales);

        let mir = MirFunction {
            id,
            source: Some(function.source),
            name: Some(function.name),
            params,
            locals: self.locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: self.statements,
                terminator,
                span: function.body.span,
            }],
            return_ty: MirType::semantic(function.return_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: function.span,
        };

        if self.errors.is_empty() {
            Ok((mir, self.value_locals))
        } else {
            Err(self.errors)
        }
    }

    // -----------------------------------------------------------------------
    // Bindings and expressions
    // -----------------------------------------------------------------------

    fn lower_block(&mut self, block: &AirBlock) -> Option<MirOperand> {
        for binding in &block.bindings {
            // Fusion metadata does not contain an executable fused operation.
            // Keep every producer until device planning can safely absorb it.
            self.lower_binding(binding);
            self.record_literal_binding(binding);
        }
        match block.result {
            Some(value) => self.operand(value, block.span),
            None => None,
        }
    }

    fn lower_binding(&mut self, binding: &AirBinding) {
        let ty = MirType::semantic(binding.ty);
        let local = self.push_value_local(binding.value, None, ty, binding.span);
        let destination = MirPlace::local(local);

        // Compiler-generated tensor constants (for example, inverse-rotation
        // masks) use Array elements with an explicit tensor binding type.
        if let AirExpr::Array(elements) = &binding.expr
            && let Some(types) = self.context.types
            && matches!(types.get(binding.ty), Type::Tensor(_, _))
        {
            match self.lower_tensor_array(binding, elements, destination) {
                Some(()) | None => {}
            }
            return;
        }

        match self.lower_expr(&binding.expr, binding.ty, binding.span) {
            Some(LoweredExpr::Value(kind)) => {
                if matches!(binding.expr, AirExpr::Materialize { .. })
                    && let MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))) =
                        &kind
                {
                    self.literal_floats.insert(binding.value, *value);
                }
                let value = self.new_value(kind, ty, binding.span);
                self.statements.push(MirStatement {
                    kind: MirStatementKind::Assign {
                        place: destination,
                        value,
                    },
                    span: binding.span,
                });
            }
            Some(LoweredExpr::Call { callee, args }) => {
                self.statements.push(MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(destination),
                        callee,
                        args,
                    },
                    span: binding.span,
                });
            }
            Some(LoweredExpr::RuntimeCall { intrinsic, args }) => {
                self.statements.push(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(destination),
                        call: MirRuntimeCall {
                            intrinsic,
                            args,
                            return_ty: ty,
                        },
                    },
                    span: binding.span,
                });
            }
            Some(LoweredExpr::Construct { kind, fields }) => {
                self.statements.push(MirStatement {
                    kind: MirStatementKind::Construct {
                        destination,
                        aggregate: MirAggregate { kind, ty, fields },
                    },
                    span: binding.span,
                });
            }
            None => {}
        }
    }

    /// Materialize a compiler-owned flat constant with its declared tensor shape.
    /// MIR tensor aggregates only construct empty seeds; data must enter through
    /// the existing exact list-to-tensor conversion instead.
    fn lower_tensor_array(
        &mut self,
        binding: &AirBinding,
        elements: &[AirValueId],
        destination: MirPlace,
    ) -> Option<()> {
        let types = self.context.types?;
        let Type::Tensor(element, shape) = types.get(binding.ty) else {
            return None;
        };
        let dimensions = i64s_from_literal_index(*shape, types);
        let count = dimensions.as_ref().and_then(|dims| {
            dims.iter().try_fold(1_usize, |count, dim| {
                count.checked_mul(usize::try_from(*dim).ok()?)
            })
        });
        if count != Some(elements.len()) {
            self.errors.push(AirToMirError::unsupported(
                binding.span,
                "tensor constant requires literal dimensions matching its element count",
            ));
            return None;
        }
        let Some(list_ty) = types.find_array(*element) else {
            self.errors.push(AirToMirError::unsupported(
                binding.span,
                "tensor constant requires an interned scalar array type",
            ));
            return None;
        };
        let Some(shape_list_ty) = types.find_array(types.primitive(Primitive::Int)) else {
            self.errors.push(AirToMirError::unsupported(
                binding.span,
                "tensor constant requires an interned shape array type",
            ));
            return None;
        };
        let list_ty = MirType::semantic(list_ty);
        let shape_list_ty = MirType::semantic(shape_list_ty);
        let fields = self.ordered_values(elements, binding.span)?;
        let flat = self.push_temporary_local(list_ty, binding.span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(flat),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_ty,
                    fields: MirAggregateFields::Ordered(fields),
                },
            },
            span: binding.span,
        });
        let shape = self.push_temporary_local(shape_list_ty, binding.span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(shape),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: shape_list_ty,
                    fields: MirAggregateFields::Ordered(
                        dimensions?
                            .into_iter()
                            .map(|dim| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    dim,
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span: binding.span,
        });
        let tensor_ty = MirType::semantic(binding.ty);
        let seed = self.push_temporary_local(tensor_ty, binding.span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(seed),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    ty: tensor_ty,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span: binding.span,
        });
        self.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    args: vec![
                        MirOperand::Place(MirPlace::local(seed)),
                        MirOperand::Place(MirPlace::local(flat)),
                        MirOperand::Place(MirPlace::local(shape)),
                    ],
                    return_ty: tensor_ty,
                },
            },
            span: binding.span,
        });
        Some(())
    }

    fn lower_expr(&mut self, expr: &AirExpr, result_ty: TypeId, span: Span) -> Option<LoweredExpr> {
        Some(match expr {
            AirExpr::Copy(value) => {
                LoweredExpr::Value(MirValueKind::Operand(self.operand(*value, span)?))
            }
            AirExpr::Literal(literal) => {
                LoweredExpr::Value(MirValueKind::Operand(self.literal(literal, span)?))
            }
            AirExpr::Unit => LoweredExpr::Value(MirValueKind::Operand(MirOperand::Constant(
                MirConstant::Unit,
            ))),
            AirExpr::Materialize { width, value } if width.is_decimal() => {
                let carrier = self.exact_decimal_text.get(value).and_then(|text| {
                    radix_codegen_shared::decimal::decimal_text_to_carrier(text, *width)
                });
                let Some(carrier) = carrier else {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "decimal materialization requires a supported exact leaf within the declared width",
                    ));
                    return None;
                };
                let constant = match width {
                    NumericWidth::DecimalBits(fmt) => MirConstant::Decimal {
                        carrier,
                        bits: fmt.bits(),
                        scale: fmt.scale(),
                    },
                    NumericWidth::D64 => MirConstant::Int(carrier),
                    _ => {
                        self.errors.push(AirToMirError::unsupported(
                            span,
                            "unsupported decimal width",
                        ));
                        return None;
                    }
                };
                LoweredExpr::Value(MirValueKind::Operand(MirOperand::Constant(constant)))
            }
            AirExpr::Materialize { width, value } => {
                // Collapse the exact→machine boundary to the same MirConstant::Float
                // bits today's pre-rounded AirLiteral::Float path emitted.
                if let Some((rational, true)) = self.exact_values.get(value)
                    && let Some(rounded) = rational.round_to_width(*width)
                    && rounded.is_finite()
                {
                    return Some(LoweredExpr::Value(MirValueKind::Operand(
                        MirOperand::Constant(MirConstant::Float(rounded)),
                    )));
                }
                let Some(exact) = self.literal_floats.get(value).copied() else {
                    return Some(LoweredExpr::Value(MirValueKind::Operand(
                        self.operand(*value, span)?,
                    )));
                };
                let rounded = if let Some(text) = self.exact_decimals.get(value)
                    && width.float_format().is_some()
                {
                    let Some(rounded) = ExactRational::from_decimal_text(text)
                        .and_then(|rational| rational.round_to_width(*width))
                    else {
                        self.errors.push(AirToMirError::unsupported(
                            span,
                            "exact_dec literal exceeds exact rounding limits",
                        ));
                        return None;
                    };
                    if rounded == 0.0 && text.starts_with('-') {
                        -0.0
                    } else {
                        rounded
                    }
                } else {
                    width
                        .float_format()
                        .map(|format| format.round_f64(exact))
                        .unwrap_or(exact)
                };
                LoweredExpr::Value(MirValueKind::Operand(MirOperand::Constant(
                    MirConstant::Float(rounded),
                )))
            }
            AirExpr::Unary { op, operand } => LoweredExpr::Value(MirValueKind::Unary {
                op: mir_un_op(*op),
                operand: self.operand(*operand, span)?,
            }),
            AirExpr::Binary { op, lhs, rhs }
                if matches!(op, AirBinOp::FuzzyEq | AirBinOp::FuzzyNotEq) =>
            {
                return Self::lower_fuzzy_binary(self, *op, *lhs, *rhs, span);
            }
            AirExpr::Binary { op, lhs, rhs } => {
                return Self::lower_binary(self, *op, *lhs, *rhs, span);
            }
            AirExpr::Field { object, field } => {
                // The field key carries its own meaning: a tuple position is
                // a numeric index (the VJP gradient-tuple slots), a name is
                // interner text (record/struct field access).
                let projection = match field {
                    AirFieldKey::Position(index) => MirProjection::Index(MirOperand::Constant(
                        MirConstant::Int(i64::from(*index)),
                    )),
                    AirFieldKey::Name(name) => MirProjection::Field(*name),
                };
                let place = self.projected_place(*object, span, projection)?;
                LoweredExpr::Value(MirValueKind::Operand(MirOperand::Place(place)))
            }
            AirExpr::Index { object, index } => {
                let index = self.operand(*index, span)?;
                let place = self.projected_place(*object, span, MirProjection::Index(index))?;
                LoweredExpr::Value(MirValueKind::Operand(MirOperand::Place(place)))
            }
            AirExpr::Array(values) => LoweredExpr::Construct {
                kind: MirAggregateKind::Array,
                fields: MirAggregateFields::Ordered(self.ordered_values(values, span)?),
            },
            AirExpr::Struct { def_id, fields } => LoweredExpr::Construct {
                kind: MirAggregateKind::Struct(*def_id),
                fields: MirAggregateFields::Named(
                    fields
                        .iter()
                        .map(|field| {
                            Some(MirNamedOperand {
                                name: field.name,
                                value: self.operand(field.value, span)?,
                            })
                        })
                        .collect::<Option<Vec<_>>>()?,
                ),
            },
            AirExpr::Record { fields } => LoweredExpr::Construct {
                kind: MirAggregateKind::Record,
                fields: MirAggregateFields::Named(
                    fields
                        .iter()
                        .map(|field| {
                            Some(MirNamedOperand {
                                name: field.name,
                                value: self.operand(field.value, span)?,
                            })
                        })
                        .collect::<Option<Vec<_>>>()?,
                ),
            },
            AirExpr::Tuple(values) => LoweredExpr::Construct {
                kind: MirAggregateKind::Tuple,
                fields: MirAggregateFields::Ordered(self.ordered_values(values, span)?),
            },
            AirExpr::Call { callee, args } => LoweredExpr::Call {
                callee: MirCallee::definition(*callee),
                args: self.operands(args, span)?,
            },
            AirExpr::TensorOp { op, args } => {
                return Self::lower_tensor_op(self, op, args, result_ty, span);
            }
            AirExpr::ScaledContraction { contract, args } => {
                let operands = self.operands(args, span)?;
                let actual = args
                    .iter()
                    .map(|id| self.value_types.get(id).map(|ty| ty.semantic_id()));
                if !actual.eq(contract.argument_types().map(Some)) {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "scaled contraction operands do not match the validated types",
                    ));
                    return None;
                }
                LoweredExpr::RuntimeCall {
                    intrinsic: MirIntrinsic::ScaledContraction(contract.clone()),
                    args: operands,
                }
            }
            AirExpr::RoutedContraction { contract, args } => {
                let operands = self.operands(args, span)?;
                let actual = args
                    .iter()
                    .map(|id| self.value_types.get(id).map(|ty| ty.semantic_id()));
                if !actual.eq(contract.argument_types().map(Some)) || result_ty != contract.result {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "routed contraction operands or result do not match the validated types",
                    ));
                    return None;
                }
                LoweredExpr::RuntimeCall {
                    intrinsic: MirIntrinsic::RoutedContraction(contract.clone()),
                    args: operands,
                }
            }
            AirExpr::ShapeSize { shape, axis } => {
                match self.runtime_shape_size(*shape, *axis, span)? {
                    RuntimeShapeSize::Runtime(expression, args) => LoweredExpr::RuntimeCall {
                        intrinsic: MirIntrinsic::TensorShapeSize(expression),
                        args,
                    },
                    RuntimeShapeSize::NoRuntimeExtent => {
                        // Literal companions retain the byte-identical constant
                        // path; non-runtime generic terms remain symbolic for the
                        // existing instantiation pass.
                        LoweredExpr::Value(MirValueKind::Operand(MirOperand::Constant(
                            self.shape_size_constant(*shape, *axis, span)?,
                        )))
                    }
                }
            }
            AirExpr::Range { .. } => {
                self.errors.push(AirToMirError::not_yet(
                    span,
                    "range expression needs dedicated MIR collection lowering",
                ));
                return None;
            }
            AirExpr::Block(block) => {
                // A straight-line block is a scoped binding group: AIR values
                // are immutable and definition-ordered, so its bindings
                // flatten into the enclosing statement stream and its result
                // is the block's value. Only branching forms need MIR CFG.
                for binding in &block.bindings {
                    self.lower_binding(binding);
                    self.record_literal_binding(binding);
                }
                // The AIR lowerer refuses a result-less block in value
                // position; fail closed if one arrives anyway.
                let Some(result) = block.result else {
                    self.errors.push(AirToMirError::not_yet(
                        span,
                        "a result-less block in value position has no operand to lower",
                    ));
                    return None;
                };
                LoweredExpr::Value(MirValueKind::Operand(self.operand(result, span)?))
            }
            AirExpr::If { .. } | AirExpr::Match { .. } => {
                self.errors.push(AirToMirError::not_yet(
                    span,
                    "expression-shaped control flow needs MIR CFG lowering",
                ));
                return None;
            }
        })
    }

    fn lower_tensor_op(
        lowerer: &mut Self,
        op: &AirTensorOp,
        args: &[AirValueId],
        result_ty: TypeId,
        span: Span,
    ) -> Option<LoweredExpr> {
        if let AirTensorOp::Expand = op {
            let valid = match (args, lowerer.context.types) {
                ([input, shape], Some(types)) => lowerer
                    .value_types
                    .get(input)
                    .zip(lowerer.literal_int_lists.get(shape))
                    .is_some_and(|(source, dims)| {
                        radix_air::valid_expansion(source.semantic_id(), result_ty, dims, types)
                    }),
                _ => false,
            };
            if !valid {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "unresolved or incompatible expansion shape",
                ));
                return None;
            }
        }
        if let AirTensorOp::Cast = op {
            use radix_types::shaped_conversion::plain_float_tensor_cast;
            let [value] = args else {
                lowerer.errors.push(AirToMirError::not_yet(
                    span,
                    "shaped cast requires one operand",
                ));
                return None;
            };
            let source = lowerer.operand(*value, span)?;
            let source_ty = lowerer.value_types[value];
            if !lowerer.context.types.is_some_and(|types| {
                plain_float_tensor_cast(types, source_ty.semantic_id(), result_ty)
            }) {
                lowerer.errors.push(AirToMirError::not_yet(
                    span,
                    "shaped cast requires plain floats and identical tensor axes",
                ));
                return None;
            }
            return Some(LoweredExpr::RuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    flavor: MirConversionFlavor::Shaped,
                    source_ty,
                    target_ty: MirType::semantic(result_ty),
                    params: Vec::new(),
                    store: None,
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![source],
            });
        }
        // Reverse-AD companions replay their primal Gather before emitting
        // ScatterAdd, so both indexed ops share literal-id materialization.
        if let AirTensorOp::Gather = op {
            return lowerer.lower_gather(args, span);
        }
        // Stop-gradient is a forward identity: the binding reads its operand, so no
        // runtime call is emitted and the type and shape are the operand's.
        if let AirTensorOp::Detach = op {
            let [value] = args else {
                lowerer
                    .errors
                    .push(AirToMirError::not_yet(span, "detach requires one operand"));
                return None;
            };
            return Some(LoweredExpr::Value(MirValueKind::Operand(
                lowerer.operand(*value, span)?,
            )));
        }
        if let AirTensorOp::ScatterAdd = op {
            return lowerer.lower_scatter_add(args, span);
        }
        // `cumulata` carries an AIR-lane combine DefId; MIR has no
        // higher-order scan intrinsic yet, so lowering fails closed
        // (the ARC-5 deliverable is the reverse-ad companion, not a
        // MIR scan kernel).
        let rejected = match op {
            AirTensorOp::Scan { .. } => Some(AirToMirError::not_yet(
                span,
                "cumulata scan lowering to MIR is not supported (AIR companion only)",
            )),
            _ => None,
        };
        if let Some(error) = rejected {
            lowerer.errors.push(error);
            return None;
        }
        // These ops are MirUnOp variants, not MirCollectionOp.
        let unary_op = match op {
            AirTensorOp::Exp => Some(MirUnOp::Exp),
            AirTensorOp::Log => Some(MirUnOp::Log),
            AirTensorOp::Relu => Some(MirUnOp::Relu),
            AirTensorOp::Sqrt => Some(MirUnOp::Sqrt),
            AirTensorOp::Gelu => Some(MirUnOp::Gelu),
            _ => None,
        };
        if let Some(mir_op) = unary_op {
            if args.is_empty() {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "Exp/Log requires an operand",
                ));
                return None;
            }
            let operand = lowerer.operand(args[0], span)?;
            return Some(LoweredExpr::Value(MirValueKind::Unary {
                op: mir_op,
                operand,
            }));
        }
        let mut mir_args = lowerer.operands(args, span)?;
        // A float literal peer crosses as its exact value. Reading it back from the scalar
        // binding's `f32` local would round the constant before the elementwise lift, while the
        // reference route broadcasts the literal itself and rounds only where the tensor lands.
        for (argument, value) in mir_args.iter_mut().zip(args) {
            if !matches!(op, AirTensorOp::CrossEntropyIntegerVjp)
                && let Some(exact) = lowerer.literal_floats.get(value).copied()
            {
                *argument = MirOperand::Constant(MirConstant::Float(exact));
            }
        }
        // The lifted mask family (comparisons, boolean logic, select) has no
        // shaped collection op: it lowers to MIR `TensorLift`, which keeps the
        // source operand order and broadcasts scalar peers. The select layout
        // is [mask, then_value, else_value], all three evaluated.
        if let Some(lift_op) = mir_lift_op(*op) {
            return Some(LoweredExpr::RuntimeCall {
                intrinsic: MirIntrinsic::TensorLift(lift_op),
                args: mir_args,
            });
        }
        // The Forma VJP carries only the cotangent in AIR; its result type is
        // the original input shape. MIR's TensorReshape ABI also requires a
        // `lista<numerus>` target shape, so materialize that static shape at
        // this bridge boundary. Ordinary primal Forma keeps its explicit
        // second AIR operand unchanged.
        if matches!(op, AirTensorOp::Reshape)
            && args.len() == 1
            && let Some(types) = lowerer.context.types
        {
            // A preceding transpose can make the cotangent a non-contiguous
            // view. Forma consumes logical row-major order, so materialize
            // that view before asking the runner to create a reshape view.
            let source_value = args.first().copied()?;
            let source_local = *lowerer.value_locals.get(&source_value)?;
            let source_ty = lowerer
                .locals
                .iter()
                .find(|local| local.id == source_local)?
                .ty;
            let materialized_local = lowerer.push_temporary_local(source_ty, span);
            let source_operand = lowerer.operand(source_value, span)?;
            lowerer.statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(materialized_local)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMaterialize),
                        args: vec![source_operand],
                        return_ty: source_ty,
                    },
                },
                span,
            });
            mir_args[0] = MirOperand::Place(MirPlace::local(materialized_local));

            let target_dims = match types.get(result_ty) {
                Type::Tensor(_, shape) => i64s_from_literal_index(*shape, types),
                _ => None,
            };
            let Some(target_dims) = target_dims else {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "one-operand Forma requires a statically shaped tensor result",
                ));
                return None;
            };
            let number_type = types.primitive(Primitive::Int);
            let Some(shape_list_ty) = types.find_array(number_type) else {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "one-operand Forma requires an interned lista<signatus> shape carrier",
                ));
                return None;
            };
            let shape_ty = MirType::semantic(shape_list_ty);
            let shape_local = lowerer.push_temporary_local(shape_ty, span);
            let fields = target_dims
                .into_iter()
                .map(|dimension| {
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(dimension)))
                })
                .collect();
            lowerer.statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(shape_local),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: shape_ty,
                        fields: MirAggregateFields::Ordered(fields),
                    },
                },
                span,
            });
            mir_args.push(MirOperand::Place(MirPlace::local(shape_local)));
        }
        // Canonical AIR args are [x, gamma?, beta?]; axis and epsilon
        // live on the node. Insert them after the input to produce
        // MIR [x, axis, eps, gamma?, beta?] (3–5 args). No arg-count
        // inference.
        if let AirTensorOp::LayerNorm {
            axis,
            epsilon_bits,
            has_gamma: _,
            has_beta: _,
        } = op
        {
            let axis_op = MirOperand::Constant(MirConstant::Int(*axis));
            let eps_op = MirOperand::Constant(MirConstant::Float(f64::from_bits(*epsilon_bits)));
            mir_args.insert(1, eps_op);
            mir_args.insert(1, axis_op);
        }
        // RmsNorm mirrors LayerNorm's const layout. Literal epsilon
        // is specialized from the node payload; a dynamic epsilon
        // remains the canonical AIR operand. Both paths produce the
        // same MIR layout [x, axis, eps, gamma] (4 args).
        if let AirTensorOp::RmsNorm { axis, epsilon_bits } = op {
            let axis_op = MirOperand::Constant(MirConstant::Int(*axis));
            mir_args.insert(1, axis_op);
            if let Some(epsilon_bits) = epsilon_bits {
                let eps_op =
                    MirOperand::Constant(MirConstant::Float(f64::from_bits(*epsilon_bits)));
                mir_args.insert(2, eps_op);
            }
        }
        // Rope: keep the caller-owned table explicit after the
        // trailing const operands — MIR layout is
        // [x, pos, dim, rope_table].
        if let AirTensorOp::Rope { pos, dim } = op {
            let Some(rope_table) = mir_args.pop() else {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "Rope requires the canonical [x, rope_table] AIR operands",
                ));
                return None;
            };
            mir_args.push(MirOperand::Constant(MirConstant::Int(*pos)));
            mir_args.push(MirOperand::Constant(MirConstant::Int(*dim)));
            mir_args.push(rope_table);
        }
        match op {
            AirTensorOp::IndexedGather { axis } => {
                mir_args.push(MirOperand::Constant(MirConstant::Int(i64::from(*axis))));
            }
            AirTensorOp::IndexedScatter { axis, policy } => {
                use radix_air::IndexedScatterPolicy;
                let policy = match policy {
                    IndexedScatterPolicy::Overwrite => 0,
                    IndexedScatterPolicy::Sum => 1,
                    IndexedScatterPolicy::Product => 2,
                    IndexedScatterPolicy::Max => 3,
                    IndexedScatterPolicy::Min => 4,
                };
                mir_args.push(MirOperand::Constant(MirConstant::Int(i64::from(*axis))));
                mir_args.push(MirOperand::Constant(MirConstant::Int(policy)));
            }
            _ => {}
        }
        // Axis reductions carry a trailing constant after the data operands.
        if let AirTensorOp::SumAxis { axis }
        | AirTensorOp::LogSumExp { axis }
        | AirTensorOp::LogSumExpVjp { axis } = op
        {
            mir_args.push(MirOperand::Constant(MirConstant::Int(*axis)));
        }
        // Batched attention: the explicit scale is the canonical AIR operand;
        // the fused context-sequence-major kind and the five explicit axes are
        // trailing MIR constants. `Full` has no kernel yet, so it fails closed
        // by name before the collection lookup can name a generic absence.
        if let AirTensorOp::BatchedAttention {
            policy,
            kv_heads,
            q_per_kv,
            seq,
            head_dim,
            hidden,
        } = op
        {
            if *policy == radix_types::BuiltinAttentionPolicy::Full {
                lowerer.errors.push(AirToMirError {
                    message: "attention_policy_full_unsupported".to_owned(),
                    issue: "attention_policy_full_unsupported".to_owned(),
                    span,
                });
                return None;
            }
            // The fused consumer reads the fourth operand as the score scale:
            // a float constant, or a scalar place it binds as a kernel resource.
            // A literal crosses as its exact value; a run-time scale keeps the
            // caller's f32 place, so attention is not limited to literals.
            let Some(scale_value) = args.get(3).copied() else {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "attention requires the canonical [q, k, v, scale] AIR operands",
                ));
                return None;
            };
            if let Some(exact) = lowerer.literal_floats.get(&scale_value).copied() {
                mir_args[3] = MirOperand::Constant(MirConstant::Float(exact));
                // Defer cleanup until all uses, including the return, have been lowered.
                if let Some(local) = lowerer.value_locals.get(&scale_value) {
                    lowerer.attention_scales.push(*local);
                }
            }
            mir_args.push(MirOperand::Constant(MirConstant::Int(5)));
            for axis in [*kv_heads, *q_per_kv, *seq, *head_dim, *hidden] {
                mir_args.push(MirOperand::Constant(MirConstant::Int(axis)));
            }
        }
        if let AirTensorOp::Permute(map) = op {
            if args.len() != 1 {
                lowerer.errors.push(AirToMirError::unsupported(
                    span,
                    "permute requires one operand",
                ));
                return None;
            }
            let Ok(map) = radix_mir_core::MirTensorPermute::try_from(map.as_slice().to_vec())
            else {
                lowerer
                    .errors
                    .push(AirToMirError::unsupported(span, "invalid permutation map"));
                return None;
            };
            return Some(LoweredExpr::RuntimeCall {
                intrinsic: MirIntrinsic::TensorPermute(map),
                args: mir_args,
            });
        }
        match op {
            AirTensorOp::Concat { axis } => {
                let mut concat_args = vec![MirOperand::Constant(MirConstant::Int(
                    i64::try_from(*axis).unwrap_or(i64::MAX),
                ))];
                concat_args.extend(mir_args);
                return Some(LoweredExpr::RuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
                    args: concat_args,
                });
            }
            AirTensorOp::SliceAxis { axis, index } => {
                let constant = |value: usize| {
                    MirOperand::Constant(MirConstant::Int(i64::try_from(value).unwrap_or(i64::MAX)))
                };
                let mut slice_args = vec![constant(*axis), constant(*index)];
                slice_args.extend(mir_args);
                return Some(LoweredExpr::RuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceAxis),
                    args: slice_args,
                });
            }
            _ => {}
        }
        let Some(collection_op) = mir_tensor_op(*op) else {
            lowerer.errors.push(AirToMirError::not_yet(
                span,
                "tensor op has no MIR collection lowering",
            ));
            return None;
        };
        Some(LoweredExpr::RuntimeCall {
            intrinsic: MirIntrinsic::Collection(collection_op),
            args: mir_args,
        })
    }

    fn lower_gather(&mut self, args: &[AirValueId], span: Span) -> Option<LoweredExpr> {
        if args.len() != 2 {
            self.errors.push(gather_ids_unresolved(span));
            return None;
        }
        let table = self.operand(args[0], span)?;
        let ids = self.materialize_tensor_ids(args[1], span, false)?;
        Some(LoweredExpr::RuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
            args: vec![table, ids],
        })
    }

    fn lower_scatter_add(&mut self, args: &[AirValueId], span: Span) -> Option<LoweredExpr> {
        if args.len() != 2 {
            self.errors.push(scatter_add_ids_unresolved(span));
            return None;
        }
        let ids = self.materialize_tensor_ids(args[0], span, true)?;
        let updates = self.operand(args[1], span)?;
        Some(LoweredExpr::RuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd),
            args: vec![ids, updates],
        })
    }

    /// Whether an AIR value already carries a `tensor<i32 | u32, [n]>` ids
    /// type, so it can feed the indexed intrinsic without literal-id
    /// materialization.
    fn is_runtime_ids_tensor(&self, value: AirValueId) -> bool {
        let Some(types) = self.context.types else {
            return false;
        };
        let Some(ty) = self.value_types.get(&value) else {
            return false;
        };
        is_integer_ids_tensor(ty.semantic_id(), types)
    }

    /// Materialize AIR's static `lista<numerus>` ids as the MIR
    /// `tensor<u32, [n]>` carrier required by indexed collection intrinsics.
    fn materialize_tensor_ids(
        &mut self,
        value: AirValueId,
        span: Span,
        scatter_add: bool,
    ) -> Option<MirOperand> {
        let failure = || {
            if scatter_add {
                scatter_add_ids_unresolved(span)
            } else {
                gather_ids_unresolved(span)
            }
        };
        if let Some(local) = self.literal_id_tensors.get(&value).copied() {
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        // A run-time `tensor<i32 | u32, [n]>` ids operand is already a MIR
        // local of the carrier type the indexed intrinsic expects: pass it
        // through instead of materializing a literal list.
        if self.is_runtime_ids_tensor(value) {
            return self.operand(value, span);
        }
        let Some(ids) = self.literal_int_lists.get(&value).cloned() else {
            self.errors.push(failure());
            return None;
        };
        let Some(count) = i64::try_from(ids.len()).ok() else {
            self.errors.push(failure());
            return None;
        };
        let Some(uint_ids) = ids
            .iter()
            .map(|id| u64::try_from(*id).ok())
            .collect::<Option<Vec<_>>>()
        else {
            self.errors.push(failure());
            return None;
        };
        let Some(types) = self.context.types else {
            self.errors.push(failure());
            return None;
        };
        let Some(u32_type) =
            types.find_equal(&Type::SizedNumeric(Primitive::Int, NumericWidth::U32))
        else {
            self.errors.push(failure());
            return None;
        };
        let Some(uint_list_type) = types.find_array(u32_type) else {
            self.errors.push(failure());
            return None;
        };
        let numerus_type = types.primitive(Primitive::Int);
        let Some(shape_list_type) = types.find_array(numerus_type) else {
            self.errors.push(failure());
            return None;
        };
        let tensor_ids_type = (0..types.type_count()).find_map(|index| {
            let id = TypeId(u32::try_from(index).ok()?);
            match types.get(id) {
                Type::Tensor(element, shape) if *element == u32_type => {
                    let dims = i64s_from_literal_index(*shape, types)?;
                    (dims.as_slice() == [count]).then_some(id)
                }
                _ => None,
            }
        });
        let Some(tensor_ids_type) = tensor_ids_type else {
            self.errors.push(failure());
            return None;
        };

        let span_ty = MirType::semantic(shape_list_type);
        let uint_list_ty = MirType::semantic(uint_list_type);
        let tensor_ids_ty = MirType::semantic(tensor_ids_type);
        let uint_list_local = self.push_temporary_local(uint_list_ty, span);
        let uint_fields = uint_ids
            .into_iter()
            .map(|id| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(id))))
            .collect();
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(uint_list_local),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: uint_list_ty,
                    fields: MirAggregateFields::Ordered(uint_fields),
                },
            },
            span,
        });

        let shape_local = self.push_temporary_local(span_ty, span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(shape_local),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: span_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(count)),
                    )]),
                },
            },
            span,
        });

        let seed_local = self.push_temporary_local(tensor_ids_ty, span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(seed_local),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    ty: tensor_ids_ty,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span,
        });

        let ids_local = self.push_temporary_local(tensor_ids_ty, span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(ids_local)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    args: vec![
                        MirOperand::Place(MirPlace::local(seed_local)),
                        MirOperand::Place(MirPlace::local(uint_list_local)),
                        MirOperand::Place(MirPlace::local(shape_local)),
                    ],
                    return_ty: tensor_ids_ty,
                },
            },
            span,
        });
        self.literal_id_tensors.insert(value, ids_local);
        Some(MirOperand::Place(MirPlace::local(ids_local)))
    }

    fn record_literal_binding(&mut self, binding: &AirBinding) {
        let exact = match &binding.expr {
            AirExpr::Literal(AirLiteral::Int(value)) => Some((
                ExactRational::from_integer(Magnus::from_i128(i128::from(*value))),
                false,
            )),
            AirExpr::Literal(AirLiteral::Float(value)) => {
                ExactRational::from_f64(*value).map(|v| (v, false))
            }
            AirExpr::Literal(AirLiteral::ExactDec(text)) => self
                .context
                .interner
                .and_then(|i| ExactRational::from_decimal_text(i.resolve(*text)))
                .map(|v| (v, false)),
            AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Pi)) => {
                ExactRational::from_decimal_text(MathAtom::Pi.digits()).map(|v| (v, false))
            }
            AirExpr::Copy(source) => self.exact_values.get(source).cloned(),
            AirExpr::Block(block) => block
                .result
                .and_then(|id| self.exact_values.get(&id).cloned()),
            AirExpr::Unary {
                op: AirUnOp::Neg,
                operand,
            } => self
                .exact_values
                .get(operand)
                .map(|(v, compound)| (v.neg(), *compound)),
            AirExpr::Binary { op, lhs, rhs } => self
                .exact_values
                .get(lhs)
                .zip(self.exact_values.get(rhs))
                .and_then(|((lhs, _), (rhs, _))| {
                    match op {
                        AirBinOp::Add => lhs.add(rhs),
                        AirBinOp::Sub => lhs.sub(rhs),
                        AirBinOp::Mul => lhs.mul(rhs),
                        AirBinOp::Div => lhs.div(rhs),
                        AirBinOp::Mod => lhs.rem_floor(rhs),
                        _ => None,
                    }
                    .map(|v| (v, true))
                }),
            _ => None,
        };
        if let Some(exact) = exact {
            self.exact_values.insert(binding.value, exact);
        }
        match &binding.expr {
            AirExpr::Literal(AirLiteral::Int(value)) => {
                self.literal_ints.insert(binding.value, *value);
            }
            AirExpr::Literal(AirLiteral::Float(value)) => {
                self.literal_floats.insert(binding.value, *value);
            }
            AirExpr::Literal(AirLiteral::SymConst(symbol)) => {
                if *symbol == AirSymConst::Pi {
                    self.exact_decimal_text
                        .insert(binding.value, radix_lexer::MathAtom::Pi.digits().to_owned());
                }
                self.literal_floats.insert(binding.value, symbol.host_f64());
            }
            AirExpr::Literal(AirLiteral::ExactDec(text)) => {
                if let Some(interner) = self.context.interner {
                    let raw = interner.resolve(*text);
                    self.exact_decimal_text
                        .insert(binding.value, raw.to_owned());
                    if let Ok(value) = raw.parse::<f64>() {
                        self.literal_floats.insert(binding.value, value);
                        self.exact_decimals.insert(binding.value, raw.to_owned());
                    }
                }
            }
            AirExpr::Copy(source) => {
                if let Some(text) = self.exact_decimal_text.get(source).cloned() {
                    self.exact_decimal_text.insert(binding.value, text);
                }
                if let Some(text) = self.exact_decimals.get(source).cloned() {
                    self.exact_decimals.insert(binding.value, text);
                }
                if let Some(value) = self.literal_ints.get(source).copied() {
                    self.literal_ints.insert(binding.value, value);
                }
                if let Some(value) = self.literal_floats.get(source).copied() {
                    self.literal_floats.insert(binding.value, value);
                }
                if let Some(values) = self.literal_int_lists.get(source).cloned() {
                    self.literal_int_lists.insert(binding.value, values);
                }
            }
            AirExpr::Unary {
                op: AirUnOp::Neg,
                operand,
            } => {
                if let Some(text) = self.exact_decimal_text.get(operand).cloned() {
                    let negated = text.strip_prefix('-').map_or_else(
                        || format!("-{}", text.strip_prefix('+').unwrap_or(&text)),
                        str::to_owned,
                    );
                    self.exact_decimal_text.insert(binding.value, negated);
                }
                if let Some(value) = self
                    .literal_ints
                    .get(operand)
                    .and_then(|value| value.checked_neg())
                {
                    self.literal_ints.insert(binding.value, value);
                }
                if let Some(value) = self.literal_floats.get(operand).copied() {
                    self.literal_floats.insert(binding.value, -value);
                }
                if let Some(text) = self.exact_decimals.get(operand) {
                    let negated = if let Some(unsigned) = text.strip_prefix('-') {
                        unsigned.to_owned()
                    } else if let Some(unsigned) = text.strip_prefix('+') {
                        format!("-{unsigned}")
                    } else {
                        format!("-{text}")
                    };
                    self.exact_decimals.insert(binding.value, negated);
                }
            }
            AirExpr::Array(elements) => {
                if let Some(values) = elements
                    .iter()
                    .map(|element| self.literal_ints.get(element).copied())
                    .collect::<Option<Vec<_>>>()
                {
                    self.literal_int_lists.insert(binding.value, values);
                }
            }
            AirExpr::Block(block) => {
                // A flattened block's literals were recorded per binding; a
                // block result that traces to one stays a literal for the
                // binding, so a scale computed inside a block still folds.
                let Some(result) = block.result else {
                    return;
                };
                if let Some(text) = self.exact_decimal_text.get(&result).cloned() {
                    self.exact_decimal_text.insert(binding.value, text);
                }
                if let Some(text) = self.exact_decimals.get(&result).cloned() {
                    self.exact_decimals.insert(binding.value, text);
                }
                if let Some(value) = self.literal_ints.get(&result).copied() {
                    self.literal_ints.insert(binding.value, value);
                }
                if let Some(value) = self.literal_floats.get(&result).copied() {
                    self.literal_floats.insert(binding.value, value);
                }
                if let Some(values) = self.literal_int_lists.get(&result).cloned() {
                    self.literal_int_lists.insert(binding.value, values);
                }
            }
            _ => {}
        }
    }

    fn push_temporary_local(&mut self, ty: MirType, span: Span) -> MirLocalId {
        let id = MirLocalId(self.next_local);
        self.next_local += 1;
        self.locals.push(MirLocal {
            id,
            name: None,
            ty,
            mutable: false,
            span,
        });
        id
    }

    fn lower_fuzzy_binary(
        lowerer: &mut Self,
        op: AirBinOp,
        lhs: AirValueId,
        rhs: AirValueId,
        span: Span,
    ) -> Option<LoweredExpr> {
        let lhs = lowerer.operand(lhs, span)?;
        let rhs = lowerer.operand(rhs, span)?;
        let compare = MirIntrinsic::Collection(MirCollectionOp::Approximate);
        let args = vec![
            lhs,
            rhs,
            MirOperand::Constant(MirConstant::Float(1e-9)),
            MirOperand::Constant(MirConstant::Float(0.0)),
            MirOperand::Constant(MirConstant::Bool(matches!(op, AirBinOp::FuzzyNotEq))),
        ];
        Some(LoweredExpr::RuntimeCall {
            intrinsic: compare,
            args,
        })
    }

    fn lower_binary(
        lowerer: &mut Self,
        op: AirBinOp,
        lhs: AirValueId,
        rhs: AirValueId,
        span: Span,
    ) -> Option<LoweredExpr> {
        Some(LoweredExpr::Value(MirValueKind::Binary {
            op: mir_bin_op(op, span, &mut lowerer.errors)?,
            lhs: lowerer.operand(lhs, span)?,
            rhs: lowerer.operand(rhs, span)?,
        }))
    }

    // -----------------------------------------------------------------------
    // Operands
    // -----------------------------------------------------------------------

    fn ordered_values(
        &mut self,
        values: &[AirValueId],
        span: Span,
    ) -> Option<Vec<MirAggregateItem>> {
        values
            .iter()
            .map(|value| Some(MirAggregateItem::Operand(self.operand(*value, span)?)))
            .collect()
    }

    fn operands(&mut self, values: &[AirValueId], span: Span) -> Option<Vec<MirOperand>> {
        values
            .iter()
            .map(|value| self.operand(*value, span))
            .collect()
    }

    fn operand(&mut self, value: AirValueId, span: Span) -> Option<MirOperand> {
        let Some(local) = self.value_locals.get(&value).copied() else {
            self.errors.push(AirToMirError::missing_value(span, value));
            return None;
        };
        Some(MirOperand::Place(MirPlace::local(local)))
    }

    fn projected_place(
        &mut self,
        value: AirValueId,
        span: Span,
        projection: MirProjection,
    ) -> Option<MirPlace> {
        let Some(local) = self.value_locals.get(&value).copied() else {
            self.errors.push(AirToMirError::missing_value(span, value));
            return None;
        };
        Some(MirPlace {
            base: MirPlaceBase::Local(local),
            projections: vec![projection],
        })
    }

    fn literal(&mut self, literal: &AirLiteral, span: Span) -> Option<MirOperand> {
        Some(MirOperand::Constant(match literal {
            AirLiteral::Int(value) => MirConstant::Int(*value),
            AirLiteral::Float(value) => MirConstant::Float(*value),
            // Exact/symbolic forms should already be Materialize'd at float
            // stores; collapsing here keeps pattern literals and any residual
            // exact leaves MIR-compatible with today's Float path.
            AirLiteral::ExactDec(text) => {
                let Some(interner) = self.context.interner else {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "exact_dec literal needs an interner to materialize",
                    ));
                    return None;
                };
                let raw = interner.resolve(*text);
                let Ok(value) = raw.parse::<f64>() else {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "exact_dec literal is not a finite decimal",
                    ));
                    return None;
                };
                MirConstant::Float(value)
            }
            AirLiteral::SymConst(symbol) => MirConstant::Float(symbol.host_f64()),
            AirLiteral::String(value) => MirConstant::String(*value),
            AirLiteral::Ascii(value) => MirConstant::Ascii(*value),
            AirLiteral::Bytes(symbol) => MirConstant::Bytes(self.bytes_for_literal(*symbol, span)?),
            AirLiteral::Regex { pattern, flags } => MirConstant::Regex {
                pattern: *pattern,
                flags: *flags,
            },
            AirLiteral::Bool(value) => MirConstant::Bool(*value),
            AirLiteral::Nil => MirConstant::Nil,
        }))
    }

    /// Lower an `AirExpr::ShapeSize` term to a MIR scalar constant:
    /// constant-fold to `MirConstant::Float` when every dim is literal,
    /// otherwise carry the symbolic shape-size scalar form. Missing type
    /// context or an out-of-range axis is fail-closed (no silent fold).
    fn shape_size_constant(
        &mut self,
        shape: IndexId,
        axis: Option<i64>,
        span: Span,
    ) -> Option<MirConstant> {
        let Some(types) = self.context.types else {
            // No type table: cannot fold; carry the symbolic form.
            return Some(MirConstant::ShapeSize { shape, axis });
        };
        let Some(dims) = i64s_from_literal_index(shape, types) else {
            return Some(MirConstant::ShapeSize { shape, axis });
        };
        let value = match axis {
            None => dims
                .iter()
                .try_fold(1_i64, |product, dim| product.checked_mul(*dim)),
            Some(a) => {
                let a_usize = if a >= 0 {
                    usize::try_from(a).ok()
                } else {
                    a.checked_abs()
                        .and_then(|negative| usize::try_from(negative).ok())
                        .and_then(|negative| dims.len().checked_sub(negative))
                };
                a_usize.and_then(|index| dims.get(index).copied())
            }
        };
        let Some(value) = value else {
            self.errors.push(AirToMirError::unsupported(
                span,
                "literal shape size overflows or selects an invalid axis",
            ));
            return None;
        };
        // Semantic: the folded size as f64 (the same value the literal VJP
        // path always emitted); precision loss only above 2^53.
        #[expect(clippy::cast_precision_loss)]
        Some(MirConstant::Float(value as f64))
    }

    /// Lower AIR's runtime-backed shape size through explicit MIR operands.
    /// Only formal parameter carriers are portable at this phase; an origin
    /// that AIR cannot name is rejected instead of becoming a guessed size.
    fn runtime_shape_size(
        &mut self,
        shape: IndexId,
        axis: Option<i64>,
        span: Span,
    ) -> Option<RuntimeShapeSize> {
        let Some(types) = self.context.types else {
            // No type table: cannot find runtime extents; carry the symbolic form.
            return Some(RuntimeShapeSize::NoRuntimeExtent);
        };
        let dimensions = match types.get_index(shape) {
            IndexExpr::Tuple(dimensions) => dimensions.clone(),
            _ => vec![shape],
        };
        let selected = if let Some(axis) = axis {
            let index = if axis >= 0 {
                usize::try_from(axis).ok()
            } else {
                axis.checked_abs()
                    .and_then(|magnitude| usize::try_from(magnitude).ok())
                    .and_then(|magnitude| dimensions.len().checked_sub(magnitude))
            };
            let Some(dimension) = index.and_then(|index| dimensions.get(index)).copied() else {
                self.errors.push(AirToMirError::unsupported(
                    span,
                    "runtime shape size selects an invalid axis",
                ));
                return None;
            };
            vec![dimension]
        } else {
            dimensions
        };
        if !selected
            .iter()
            .any(|dimension| index_has_runtime_extent(types, *dimension))
        {
            return Some(RuntimeShapeSize::NoRuntimeExtent);
        }

        let mut args = Vec::new();
        let mut factors = Vec::with_capacity(selected.len());
        for dimension in selected {
            factors.push(self.runtime_shape_dimension(types, dimension, &mut args, span)?);
        }
        let expression = if axis.is_some() {
            factors.into_iter().next()?
        } else {
            MirShapeExpr::Product(factors)
        };
        Some(RuntimeShapeSize::Runtime(expression, args))
    }

    fn runtime_shape_dimension(
        &mut self,
        types: &TypeTable,
        dimension: IndexId,
        args: &mut Vec<MirOperand>,
        span: Span,
    ) -> Option<MirShapeExpr> {
        Some(match types.get_index(dimension).clone() {
            IndexExpr::Literal(value) => MirShapeExpr::Literal(value),
            IndexExpr::Runtime(source) => {
                let (parameter, kind) = match source {
                    RuntimeExtentId::ScalarParameter { parameter } => (parameter, None),
                    RuntimeExtentId::FunctionParameterAxis { parameter, axis } => {
                        (parameter, Some((Vec::new(), axis)))
                    }
                    RuntimeExtentId::FunctionParameterFieldAxis {
                        parameter,
                        fields,
                        axis,
                    } => (parameter, Some((fields, axis))),
                    other => {
                        self.errors.push(AirToMirError::unsupported(
                            span,
                            format!(
                                "AIR shape-size source is not a formal parameter carrier: {other:?}"
                            ),
                        ));
                        return None;
                    }
                };
                let Some(local) = usize::try_from(parameter)
                    .ok()
                    .and_then(|parameter| self.formal_locals.get(parameter))
                    .copied()
                else {
                    self.errors.push(AirToMirError::unsupported(
                        span,
                        "AIR shape-size source refers to a missing formal parameter",
                    ));
                    return None;
                };
                let argument = u32::try_from(args.len()).ok()?;
                args.push(MirOperand::Place(MirPlace::local(local)));
                match kind {
                    None => MirShapeExpr::ScalarArgument { argument },
                    Some((fields, axis)) if fields.is_empty() => {
                        MirShapeExpr::TensorAxis { argument, axis }
                    }
                    Some((fields, axis)) => MirShapeExpr::TensorFieldAxis {
                        argument,
                        fields,
                        axis,
                    },
                }
            }
            IndexExpr::Affine { base, offset } => MirShapeExpr::Affine {
                base: Box::new(self.runtime_shape_dimension(types, base, args, span)?),
                offset,
            },
            IndexExpr::Divide { numerator, divisor } if divisor != 0 => MirShapeExpr::Divide {
                numerator: Box::new(self.runtime_shape_dimension(types, numerator, args, span)?),
                divisor,
            },
            IndexExpr::Divide { .. } => {
                self.errors.push(AirToMirError::unsupported(
                    span,
                    "AIR shape-size division has a zero divisor",
                ));
                return None;
            }
            other => {
                self.errors.push(AirToMirError::not_yet(
                    span,
                    format!("AIR runtime shape-size dimension is unsupported: {other:?}"),
                ));
                return None;
            }
        })
    }

    fn bytes_for_literal(&mut self, symbol: Symbol, span: Span) -> Option<Vec<u8>> {
        let Some(interner) = self.context.interner else {
            self.errors.push(AirToMirError::unsupported(
                span,
                "octeti literal lowering without an interner",
            ));
            return None;
        };
        let raw = interner.resolve(symbol);
        let Ok(bytes) = radix_lexer::byte_literal::decode_hex_bytes(raw) else {
            self.errors.push(AirToMirError::unsupported(
                span,
                "octeti literal failed decode before MIR lowering",
            ));
            return None;
        };
        Some(bytes)
    }

    fn push_value_local(
        &mut self,
        value: AirValueId,
        name: Option<Symbol>,
        ty: MirType,
        span: Span,
    ) -> MirLocalId {
        let id = MirLocalId(self.next_local);
        self.next_local += 1;
        self.value_locals.insert(value, id);
        self.value_types.insert(value, ty);
        self.locals.push(MirLocal {
            id,
            name,
            ty,
            mutable: false,
            span,
        });
        id
    }

    fn new_value(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirValue {
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        MirValue { id, kind, ty, span }
    }
}

/// Result of resolving whether a shape size needs a runtime-backed MIR call.
enum RuntimeShapeSize {
    NoRuntimeExtent,
    Runtime(MirShapeExpr, Vec<MirOperand>),
}

enum LoweredExpr {
    Value(MirValueKind),
    Call {
        callee: MirCallee,
        args: Vec<MirOperand>,
    },
    RuntimeCall {
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
    },
    Construct {
        kind: MirAggregateKind,
        fields: MirAggregateFields,
    },
}

fn index_has_runtime_extent(types: &TypeTable, index: IndexId) -> bool {
    match types.get_index(index) {
        IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_has_runtime_extent(types, *item)),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_has_runtime_extent(types, *base)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_has_runtime_extent(types, *lhs) || index_has_runtime_extent(types, *rhs)
        }
        IndexExpr::Divide { numerator, .. } => index_has_runtime_extent(types, *numerator),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

// ---------------------------------------------------------------------------
// Op maps
// ---------------------------------------------------------------------------

fn mir_un_op(op: AirUnOp) -> MirUnOp {
    match op {
        AirUnOp::Tanh => MirUnOp::Tanh,
        AirUnOp::Neg => MirUnOp::Neg,
        AirUnOp::Not => MirUnOp::Not,
        AirUnOp::BitNot => MirUnOp::BitNot,
    }
}

fn mir_bin_op(op: AirBinOp, span: Span, errors: &mut Vec<AirToMirError>) -> Option<MirBinOp> {
    Some(match op {
        AirBinOp::Add => MirBinOp::Add,
        AirBinOp::Sub => MirBinOp::Sub,
        AirBinOp::Mul => MirBinOp::Mul,
        AirBinOp::Div => MirBinOp::Div,
        AirBinOp::Mod => MirBinOp::Mod,
        AirBinOp::Eq | AirBinOp::ApproxEq | AirBinOp::StrictEq | AirBinOp::Is => MirBinOp::Eq,
        AirBinOp::FuzzyEq | AirBinOp::FuzzyNotEq => {
            errors.push(AirToMirError::unsupported(
                span,
                "fuzzy equality must lower through the Approximate collection intrinsic",
            ));
            return None;
        }
        AirBinOp::NotEq | AirBinOp::ApproxNotEq | AirBinOp::StrictNotEq | AirBinOp::IsNot => {
            MirBinOp::NotEq
        }
        AirBinOp::Lt => MirBinOp::Lt,
        AirBinOp::Gt => MirBinOp::Gt,
        AirBinOp::LtEq => MirBinOp::LtEq,
        AirBinOp::GtEq => MirBinOp::GtEq,
        AirBinOp::And => MirBinOp::And,
        AirBinOp::Or => MirBinOp::Or,
        AirBinOp::Coalesce => MirBinOp::Coalesce,
        AirBinOp::BitAnd => MirBinOp::BitAnd,
        AirBinOp::BitOr => MirBinOp::BitOr,
        AirBinOp::BitXor => MirBinOp::BitXor,
        AirBinOp::Shl => MirBinOp::Shl,
        AirBinOp::Shr => MirBinOp::Shr,
        AirBinOp::InRange | AirBinOp::Between | AirBinOp::NotInRange | AirBinOp::NotBetween => {
            errors.push(AirToMirError::not_yet(
                span,
                "range comparison needs expanded MIR predicate lowering",
            ));
            return None;
        }
    })
}

fn gather_ids_unresolved(span: Span) -> AirToMirError {
    AirToMirError {
        message:
            "Gather ids must resolve to literal integer values and pre-interned u32 tensor types"
                .to_owned(),
        issue: "air_to_mir_gather_ids_unresolved".to_owned(),
        span,
    }
}

fn scatter_add_ids_unresolved(span: Span) -> AirToMirError {
    AirToMirError {
        message: "ScatterAdd ids must resolve to literal integer values and pre-interned u32 tensor types"
            .to_owned(),
        issue: "air_to_mir_scatter_add_ids_unresolved".to_owned(),
        span,
    }
}

/// Whether `ty` is a `tensor<i32 | u32, [n]>` (aliases resolved), the ids
/// carrier the indexed collection intrinsics take from source.
fn is_integer_ids_tensor(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(element, _) => matches!(
            types.get(*element),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32 | NumericWidth::I32)
        ),
        Type::Alias(_, target) => is_integer_ids_tensor(*target, types),
        _ => false,
    }
}

/// Map tensor operations represented directly by MIR collection intrinsics.
/// Gather and `ScatterAdd` lower earlier with materialized ids; Cumulata remains
/// fail-closed because MIR has no higher-order scan intrinsic.
fn mir_tensor_op(op: AirTensorOp) -> Option<MirCollectionOp> {
    Some(match op {
        AirTensorOp::IndexedGather { .. } => MirCollectionOp::TensorIndexedGather,
        AirTensorOp::IndexedScatter { .. } => MirCollectionOp::TensorIndexedScatter,
        // `addita_bias` is the same Add node; TensorAdd broadcasts the
        // rank-extension pair.
        AirTensorOp::Add => MirCollectionOp::TensorAdd,
        AirTensorOp::Sub => MirCollectionOp::TensorSub,
        AirTensorOp::Mul => MirCollectionOp::TensorMul,
        AirTensorOp::Div => MirCollectionOp::TensorDiv,
        AirTensorOp::Neg => MirCollectionOp::TensorNeg,
        // Elementwise `abs` is the catalog tensor-math lift, not a `MirUnOp`.
        AirTensorOp::Abs => MirCollectionOp::TensorMath(radix_types::MirMathFunction::Abs),
        AirTensorOp::Round => MirCollectionOp::TensorMath(radix_types::MirMathFunction::Round),
        // AIR tanh represents the typed tensor method: round each result to its
        // element width before subsequent operations and reverse-AD replay.
        AirTensorOp::Tanh => MirCollectionOp::TensorMath(radix_types::MirMathFunction::Tanh),
        AirTensorOp::Sum => MirCollectionOp::Sum,
        AirTensorOp::Mean => MirCollectionOp::TensorMean,
        AirTensorOp::Max => MirCollectionOp::TensorMax,
        AirTensorOp::Min => MirCollectionOp::TensorMin,
        AirTensorOp::MatMul => MirCollectionOp::TensorMatMul,
        AirTensorOp::Transpose => MirCollectionOp::TensorTranspose,
        AirTensorOp::Fill => MirCollectionOp::TensorFill,
        AirTensorOp::Expand => MirCollectionOp::TensorExpand,
        AirTensorOp::Reshape => MirCollectionOp::TensorReshape,
        AirTensorOp::Permute(_)
        | AirTensorOp::Concat { .. }
        | AirTensorOp::SliceAxis { .. }
        | AirTensorOp::Exp
        | AirTensorOp::Log
        | AirTensorOp::Relu
        | AirTensorOp::Sqrt
        | AirTensorOp::Gelu => return None,
        AirTensorOp::LayerNorm { .. } => MirCollectionOp::TensorLayerNorm,
        AirTensorOp::SumAxis { .. } => MirCollectionOp::TensorSumAxis,
        AirTensorOp::Softmax => MirCollectionOp::TensorSoftmax,
        AirTensorOp::LogSumExp { .. } => MirCollectionOp::TensorLogSumExp,
        AirTensorOp::LogSumExpVjp { .. } => MirCollectionOp::TensorLogSumExpVjp,
        AirTensorOp::CrossEntropy => MirCollectionOp::TensorCruxEntropia,
        AirTensorOp::CrossEntropyInteger => MirCollectionOp::TensorCruxEntropiaInteger,
        AirTensorOp::CrossEntropyIntegerVjp => MirCollectionOp::TensorCruxEntropiaIntegerVjp,
        AirTensorOp::RmsNorm { .. } => MirCollectionOp::TensorRmsNorm,
        AirTensorOp::Rope { .. } => MirCollectionOp::TensorRope,
        // Only the causal recipe has a fused kernel; `Full` is refused above.
        AirTensorOp::BatchedAttention { policy, .. } => match policy {
            radix_types::BuiltinAttentionPolicy::Causal => MirCollectionOp::TensorBatchedAttention,
            radix_types::BuiltinAttentionPolicy::Full => return None,
        },
        AirTensorOp::Cast
        | AirTensorOp::Gather
        | AirTensorOp::ScatterAdd
        | AirTensorOp::Scan { .. } => {
            return None;
        }
        // The lifted mask family never reaches `mir_tensor_op`: `lower_tensor_op`
        // routes it to `TensorLift` first (see `mir_lift_op`).
        AirTensorOp::Lt
        | AirTensorOp::Gt
        | AirTensorOp::LtEq
        | AirTensorOp::GtEq
        | AirTensorOp::Eq
        | AirTensorOp::NotEq
        | AirTensorOp::And
        | AirTensorOp::Or
        | AirTensorOp::Not
        | AirTensorOp::Select => return None,
        // Never reaches `mir_tensor_op`: `lower_tensor_op` reads the operand first.
        AirTensorOp::Detach => return None,
    })
}

/// The MIR `TensorLift` operator for the lifted mask family. `None` for every
/// op with a shaped collection or unary lowering.
fn mir_lift_op(op: AirTensorOp) -> Option<MirLiftOp> {
    match op {
        AirTensorOp::Lt => Some(MirLiftOp::Lt),
        AirTensorOp::Gt => Some(MirLiftOp::Gt),
        AirTensorOp::LtEq => Some(MirLiftOp::LtEq),
        AirTensorOp::GtEq => Some(MirLiftOp::GtEq),
        AirTensorOp::Eq => Some(MirLiftOp::Eq),
        AirTensorOp::NotEq => Some(MirLiftOp::NotEq),
        AirTensorOp::And => Some(MirLiftOp::And),
        AirTensorOp::Or => Some(MirLiftOp::Or),
        AirTensorOp::Not => Some(MirLiftOp::Not),
        AirTensorOp::Select => Some(MirLiftOp::Select),
        _ => None,
    }
}
