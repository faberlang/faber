//! Straight-line dense tensor expressions, fused into their destination loop.
//!
//! Scalar broadcasts are captured when the MIR call executes; each DAG node retains its
//! declared element rounding, so fusion removes allocation, not intermediate stores' semantics.
//! Control-flow joins require tensor phi values and deliberately remain a named decline.

use std::rc::Rc;

use super::{
    InstBuilder, IntCC, KernelLowerer, MirBinOp, MirCollectionOp, MirIntrinsic, MirMathFunction,
    MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall, MirStatementKind, MirType, Scalar,
    SemanticType, SlotKey, TensorBinding, Value, carrier_of, cell_carrier, intrinsic_variant_name,
    owned_binding, rounds_f32, types,
};

pub(super) enum TensorExpression {
    Source(TensorBinding),
    Scalar(Scalar),
    Operation {
        intrinsic: MirIntrinsic,
        args: Vec<Rc<TensorExpression>>,
        element: MirType,
    },
}

impl TensorExpression {
    fn source(&self) -> Option<&TensorBinding> {
        match self {
            Self::Source(binding) => Some(binding),
            Self::Scalar(_) => None,
            Self::Operation { args, .. } => args.iter().find_map(|arg| arg.source()),
        }
    }
}

impl KernelLowerer<'_, '_> {
    /// New bulk reads must not silently observe an old launch snapshot after a body
    /// write. Scratch-read dominance and cross-lane dependencies are separate proofs.
    pub(super) fn require_unchanged_snapshot(&self, source: &TensorBinding) -> Result<(), String> {
        let written = self.function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
            let MirStatementKind::Assign { place, .. } = &statement.kind else { return false; };
            let writes_storage = !place.projections.is_empty()
                || matches!(place.base, MirPlaceBase::Local(local) if self.tensors.contains_key(&local));
            writes_storage && self.tensor_binding_of(place).is_some_and(|target| target.binding == source.binding)
        });
        if written {
            return Err("kernel bulk source is written by the body".to_owned());
        }
        Ok(())
    }

    pub(super) fn tensor_value_operand(&self, operand: &MirOperand) -> bool {
        match operand {
            MirOperand::Temp(temp) => self.tensor_values.contains_key(&SlotKey::Temp(*temp)),
            MirOperand::Place(place) if place.projections.is_empty() => {
                self.tensor_values.contains_key(&Self::slot_key(place))
            }
            _ => false,
        }
    }

    pub(super) fn tensor_operand(&self, operand: &MirOperand) -> Option<Rc<TensorExpression>> {
        let place = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            _ => return None,
        };
        if let Some(value) = self.tensor_values.get(&Self::slot_key(&place)) {
            return Some(value.clone());
        }
        self.tensor_binding_of(&place)
            .map(|binding| Rc::new(TensorExpression::Source(owned_binding(binding))))
    }

    pub(super) fn assign_tensor(
        &mut self,
        destination: &MirPlace,
        operand: &MirOperand,
    ) -> Result<(), String> {
        let expression = self.tensor_operand(operand).ok_or("kernel tensor source")?;
        if let MirPlaceBase::Local(local) = destination.base
            && let Some(target) = self.tensors.get(&local).map(owned_binding)
        {
            self.check_tensor_flow()?;
            // Until scratch reads have a dominance proof, a whole-buffer copy must end
            // the body: subsequent reads must not silently see the launch snapshot.
            let block = &self.function.blocks[self.current_statement.0];
            if self.current_statement.1 + 1 != block.statements.len() {
                return Err("kernel tensor copy must be the final statement".to_owned());
            }
            return self.emit_tensor_expression(&target, &expression);
        }
        self.check_tensor_flow()?;
        self.tensor_values
            .insert(Self::slot_key(destination), expression);
        Ok(())
    }

    fn check_tensor_flow(&self) -> Result<(), String> {
        if self.function.blocks.len() != 1 {
            return Err("kernel tensor expression requires straight-line control flow".to_owned());
        }
        if self
            .function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::Assign { place, .. }
                if !place.projections.is_empty() && self.tensor_binding_of(place).is_some())
            })
        {
            return Err("kernel tensor expression mixed with indexed writes".to_owned());
        }
        Ok(())
    }

    pub(super) fn lower_tensor_expression(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Result<(), String> {
        self.check_tensor_flow()?;
        let destination = destination.ok_or("kernel tensor expression without destination")?;
        if !destination.projections.is_empty() {
            return Err("kernel tensor expression destination projection".to_owned());
        }
        let SemanticType::Tensor(element, _) = self.types.get(call.return_ty.semantic_id()) else {
            return Err("kernel tensor expression result type".to_owned());
        };
        let element = MirType::semantic(*element);
        // The first lowering covers IEEE float arithmetic only. Integer tensors need the
        // exact, potentially wider intermediate carrier before their checked cell store.
        if !carrier_of(self.types, element)?.is_float() {
            return Err("kernel tensor expression requires float elements".to_owned());
        }
        let mut args = Vec::with_capacity(call.args.len());
        for operand in &call.args {
            args.push(if let Some(expression) = self.tensor_operand(operand) {
                expression
            } else {
                Rc::new(TensorExpression::Scalar(self.eval_operand(operand)?))
            });
        }
        let expression = Rc::new(TensorExpression::Operation {
            intrinsic: call.intrinsic.clone(),
            args,
            element,
        });
        let source = expression
            .source()
            .ok_or("kernel tensor expression has no tensor")?;
        self.check_expression_shapes(&expression, source)?;
        self.tensor_values
            .insert(Self::slot_key(destination), expression);
        Ok(())
    }

    fn check_expression_shapes(
        &mut self,
        expression: &TensorExpression,
        domain: &TensorBinding,
    ) -> Result<(), String> {
        match expression {
            TensorExpression::Scalar(_) => Ok(()),
            TensorExpression::Source(source) => {
                self.require_unchanged_snapshot(source)?;
                if source.extent_args.len() != domain.extent_args.len() {
                    return Err("kernel tensor operand rank mismatch".to_owned());
                }
                for (a, b) in source.extent_args.iter().zip(&domain.extent_args) {
                    let a = self.load_u32_binding(*a);
                    let b = self.load_u32_binding(*b);
                    let mismatch = self.builder.ins().icmp(IntCC::NotEqual, a, b);
                    self.branch_if(mismatch, self.fatal_bounds);
                }
                Ok(())
            }
            TensorExpression::Operation { args, .. } => {
                for arg in args {
                    self.check_expression_shapes(arg, domain)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn emit_tensor_expression(
        &mut self,
        target: &TensorBinding,
        expression: &TensorExpression,
    ) -> Result<(), String> {
        let source = expression.source().ok_or("kernel tensor copy source")?;
        self.check_expression_shapes(expression, source)?;
        let count = self.total_elements(source);
        let output_count = self.total_elements(target);
        let mismatch = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, count, output_count);
        self.branch_if(mismatch, self.fatal_bounds);
        if !target.extent_args.is_empty() {
            self.check_expression_shapes(expression, target)?;
        }
        let index = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index, zero);
        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(head);
        let i = self.builder.use_var(index);
        let more = self.builder.ins().icmp(IntCC::UnsignedLessThan, i, count);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let (value, carrier) = self.tensor_element(expression, i)?;
        let value = self.coerce(value, carrier, cell_carrier(target.codec))?;
        self.store_tensor_cell(target, i, value);
        let next = self.builder.ins().iadd_imm_u(i, 1);
        self.builder.def_var(index, next);
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(done);
        Ok(())
    }

    fn tensor_element(
        &mut self,
        expression: &TensorExpression,
        index: Value,
    ) -> Result<Scalar, String> {
        match expression {
            TensorExpression::Source(source) => Ok(self.load_tensor_cell(source, index)),
            TensorExpression::Scalar(scalar) => Ok(*scalar),
            TensorExpression::Operation {
                intrinsic,
                args,
                element,
            } => {
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    let (value, carrier) = self.tensor_element(arg, index)?;
                    let value = self.widen_to_f64(value, carrier)?;
                    // Lift arithmetic rounds operands at the declared element width; the
                    // older Collection operations compute in f64 and round only the store.
                    values.push(
                        if matches!(intrinsic, MirIntrinsic::TensorLift(_))
                            && rounds_f32(self.types, *element)
                        {
                            self.round_f32(value)
                        } else {
                            value
                        },
                    );
                }
                let binary = match intrinsic {
                    MirIntrinsic::Collection(MirCollectionOp::TensorAdd)
                    | MirIntrinsic::TensorLift(radix_mir::MirLiftOp::Add) => Some(MirBinOp::Add),
                    MirIntrinsic::Collection(MirCollectionOp::TensorSub)
                    | MirIntrinsic::TensorLift(radix_mir::MirLiftOp::Sub) => Some(MirBinOp::Sub),
                    MirIntrinsic::Collection(MirCollectionOp::TensorMul)
                    | MirIntrinsic::TensorLift(radix_mir::MirLiftOp::Mul) => Some(MirBinOp::Mul),
                    MirIntrinsic::Collection(MirCollectionOp::TensorDiv)
                    | MirIntrinsic::TensorLift(radix_mir::MirLiftOp::Div) => Some(MirBinOp::Div),
                    _ => None,
                };
                let value = if let Some(op) = binary {
                    let [a, b] = values.as_slice() else {
                        return Err("kernel tensor binary arity".to_owned());
                    };
                    match op {
                        MirBinOp::Add => self.builder.ins().fadd(*a, *b),
                        MirBinOp::Sub => self.builder.ins().fsub(*a, *b),
                        MirBinOp::Mul => self.builder.ins().fmul(*a, *b),
                        _ => self.builder.ins().fdiv(*a, *b),
                    }
                } else {
                    let [value] = values.as_slice() else {
                        return Err("kernel tensor unary arity".to_owned());
                    };
                    match intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorNeg) => {
                            self.builder.ins().fneg(*value)
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                            MirMathFunction::Exp,
                        )) => self.libm_unary(self.libm.exp, *value),
                        _ => {
                            return Err(format!(
                                "kernel tensor operation {}",
                                intrinsic_variant_name(intrinsic)
                            ));
                        }
                    }
                };
                Ok(self.round_result(value, *element))
            }
        }
    }
}
