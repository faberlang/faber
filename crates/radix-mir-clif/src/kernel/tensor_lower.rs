//! Straight-line dense tensor expressions, fused into their destination loop.
//!
//! Scalar broadcasts are captured when the MIR call executes. Typed lifts/math retain
//! element rounding; legacy collection arithmetic and unary exp keep f64 intermediates,
//! just like the runner. Fusion removes allocation, not semantic store boundaries.
//! Control-flow joins require tensor phi values and deliberately remain a named decline.

use radix_mir::MirLiftOp;
use radix_types::{NumericWidth, Primitive};
use std::rc::Rc;

use super::{
    FloatCC, GatherSite, InstBuilder, IntCC, KernelLowerer, MirBinOp, MirCollectionOp,
    MirIntrinsic, MirMathFunction, MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall,
    MirStatementKind, MirType, Scalar, SemanticType, SlotKey, TensorBinding, Value, carrier_of,
    cell_carrier, intrinsic_variant_name, owned_binding, rounds_f32, types,
};

pub(super) enum TensorExpression {
    Source(TensorBinding),
    Scalar(Scalar),
    Fill {
        shape: TensorBinding,
        value: FillValue,
        element: MirType,
    },
    /// MIR unary exp maps logical f64 values without a typed element store.
    Exp(Rc<TensorExpression>),
    Transpose {
        source: TensorBinding,
        rows: Value,
        cols: Value,
    },
    /// Rows of a rank-2 table picked by a rank-1 id vector. An id at or past the table's row
    /// count stops the chunk with the named gather-bounds fault, never clamped or wrapped.
    Gather {
        table: TensorBinding,
        ids: TensorBinding,
    },
    Operation {
        intrinsic: MirIntrinsic,
        args: Vec<Rc<TensorExpression>>,
        element: MirType,
    },
}

/// The value a `tensor fill` writes into every receiver cell: one scalar
/// broadcast, or a dense tensor whose cell `r` fills the receiver's row `r`
/// (the AIR row broadcast, whose shape is the receiver's shape without the
/// last axis).
pub(super) enum FillValue {
    Scalar(Scalar),
    Row(TensorBinding),
}

impl TensorExpression {
    /// Logical output axes, which may differ from the underlying snapshot's axes.
    fn extent_args(&self) -> Option<Vec<usize>> {
        match self {
            Self::Source(source) => Some(source.extent_args.clone()),
            Self::Transpose { source, .. } => {
                Some(source.extent_args.iter().rev().copied().collect())
            }
            Self::Gather { table, ids } => Some(vec![ids.extent_args[0], table.extent_args[1]]),
            Self::Fill { shape, .. } => Some(shape.extent_args.clone()),
            Self::Scalar(_) => None,
            Self::Exp(input) => input.extent_args(),
            // The expression's domain is its first nonzero-rank argument's
            // shape; every rank-zero argument broadcasts across it. Arguments
            // that are all rank-zero keep the rank-zero domain.
            Self::Operation { args, .. } => args
                .iter()
                .find_map(|arg| arg.extent_args().filter(|extents| !extents.is_empty()))
                .or_else(|| args.iter().find_map(|arg| arg.extent_args())),
        }
    }
}

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_tensor_exp(
        &mut self,
        destination: &MirPlace,
        operand: &MirOperand,
    ) -> Result<(), String> {
        self.check_tensor_flow()?;
        let input = self
            .tensor_operand(operand)
            .ok_or("kernel tensor exp source")?;
        self.tensor_values.insert(
            Self::slot_key(destination),
            Rc::new(TensorExpression::Exp(input)),
        );
        Ok(())
    }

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
        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather) {
            return self.lower_tensor_gather(destination, call);
        }
        let SemanticType::Tensor(element, _) = self.types.get(call.return_ty.semantic_id()) else {
            return Err("kernel tensor expression result type".to_owned());
        };
        let element = MirType::semantic(*element);
        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFill) {
            let [MirOperand::Place(receiver), fill] = call.args.as_slice() else {
                return Err("kernel tensor fill requires a dense receiver and scalar".to_owned());
            };
            let shape = self
                .tensor_binding_of(receiver)
                .filter(|_| receiver.projections.is_empty())
                .map(owned_binding)
                .ok_or("kernel tensor fill requires a dense receiver")?;
            // A tensor fill operand is the row broadcast: one fill cell spreads
            // across the receiver's last axis, so the fill's dense source holds
            // one cell per receiver row. A deeper tensor operand has no row
            // form here and declines, like the gather's non-binding operands.
            let fill_operand = self.tensor_operand(fill);
            let row_fill = match fill_operand.as_deref() {
                Some(TensorExpression::Source(binding)) => {
                    let fill = owned_binding(binding);
                    // The broadcast reads the fill's cells, so like every bulk
                    // source it must not observe a stale launch snapshot.
                    self.require_unchanged_snapshot(&fill)?;
                    Some(fill)
                }
                Some(_) => return Err("kernel tensor fill requires a dense fill source".to_owned()),
                None => None,
            };
            if !matches!(
                self.types.get(element.semantic_id()),
                SemanticType::Primitive(Primitive::Float)
                    | SemanticType::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F32 | NumericWidth::F64
                    )
            ) {
                return Err(if row_fill.is_some() {
                    "kernel tensor fill requires float elements".to_owned()
                } else {
                    "kernel tensor fill requires a float scalar".to_owned()
                });
            }
            let value = match row_fill {
                Some(fill) => FillValue::Row(fill),
                None => FillValue::Scalar(self.eval_operand(fill)?),
            };
            self.tensor_values.insert(
                Self::slot_key(destination),
                Rc::new(TensorExpression::Fill {
                    shape,
                    value,
                    element,
                }),
            );
            return Ok(());
        }
        if call.intrinsic == MirIntrinsic::TensorLift(MirLiftOp::Select)
            && !matches!(
                self.types.get(element.semantic_id()),
                SemanticType::Primitive(Primitive::Float)
                    | SemanticType::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F32 | NumericWidth::F64
                    )
            )
        {
            return Err("kernel tensor select requires f32 or f64 elements".to_owned());
        }
        // The first lowering covers IEEE float arithmetic only. Integer tensors need the
        // exact, potentially wider intermediate carrier before their checked cell store.
        if !carrier_of(self.types, element)?.is_float()
            && !(carrier_of(self.types, element)? == super::Carrier::Bool
                && matches!(
                    call.intrinsic,
                    MirIntrinsic::TensorLift(
                        MirLiftOp::Lt
                            | MirLiftOp::Gt
                            | MirLiftOp::LtEq
                            | MirLiftOp::GtEq
                            | MirLiftOp::Eq
                            | MirLiftOp::NotEq
                            | MirLiftOp::And
                            | MirLiftOp::Or
                            | MirLiftOp::Not
                    )
                ))
        {
            return Err("kernel tensor expression requires float elements".to_owned());
        }
        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTranspose) {
            let [MirOperand::Place(input)] = call.args.as_slice() else {
                return Err("kernel transpose requires a dense binding".to_owned());
            };
            let source = self
                .tensor_binding_of(input)
                .filter(|source| input.projections.is_empty() && source.extent_args.len() == 2)
                .map(owned_binding)
                .ok_or("kernel transpose requires a rank-2 dense binding")?;
            self.require_unchanged_snapshot(&source)?;
            let rows = self.load_u32_binding(source.extent_args[0]);
            let rows = self.builder.ins().uextend(types::I64, rows);
            let cols = self.load_u32_binding(source.extent_args[1]);
            let cols = self.builder.ins().uextend(types::I64, cols);
            let cells = self.builder.ins().imul(rows, cols);
            let width = self
                .builder
                .ins()
                .iconst(types::I64, i64::from(source.codec.width()));
            let (bytes, overflow) = self.builder.ins().umul_overflow(cells, width);
            self.branch_if(overflow, self.fatal_bounds);
            let len = self.binding_len(source.binding);
            let mismatch = self.builder.ins().icmp(IntCC::NotEqual, bytes, len);
            self.branch_if(mismatch, self.fatal_bounds);
            self.tensor_values.insert(
                Self::slot_key(destination),
                Rc::new(TensorExpression::Transpose { source, rows, cols }),
            );
            return Ok(());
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
        let axes = expression
            .extent_args()
            .ok_or("kernel tensor expression has no tensor")?;
        self.check_expression_shapes(&expression, &axes)?;
        self.tensor_values
            .insert(Self::slot_key(destination), expression);
        Ok(())
    }

    /// `table.gather(ids)`: a dense rank-2 table binding and a dense rank-1 id binding. The
    /// packed-layout form (a third argument) has no native form and declines.
    fn lower_tensor_gather(
        &mut self,
        destination: &MirPlace,
        call: &MirRuntimeCall,
    ) -> Result<(), String> {
        let [MirOperand::Place(table), MirOperand::Place(ids)] = call.args.as_slice() else {
            return Err("kernel gather requires a table and an id vector".to_owned());
        };
        if !table.projections.is_empty() || !ids.projections.is_empty() {
            return Err("kernel gather operands must be whole dense bindings".to_owned());
        }
        let table = self
            .tensor_binding_of(table)
            .filter(|binding| binding.extent_args.len() == 2)
            .map(owned_binding)
            .ok_or("kernel gather table must be a rank-2 dense binding")?;
        let ids = self
            .tensor_binding_of(ids)
            .filter(|binding| binding.extent_args.len() == 1)
            .map(owned_binding)
            .ok_or("kernel gather ids must be a rank-1 dense binding")?;
        if cell_carrier(ids.codec) != super::Carrier::Int {
            return Err("kernel gather ids must be integers".to_owned());
        }
        if cell_carrier(table.codec) == super::Carrier::Bool {
            return Err("kernel gather table must be numeric".to_owned());
        }
        self.require_unchanged_snapshot(&table)?;
        self.require_unchanged_snapshot(&ids)?;
        self.tensor_values.insert(
            Self::slot_key(destination),
            Rc::new(TensorExpression::Gather { table, ids }),
        );
        Ok(())
    }

    fn check_expression_shapes(
        &mut self,
        expression: &TensorExpression,
        domain: &[usize],
    ) -> Result<(), String> {
        match expression {
            TensorExpression::Scalar(_) => Ok(()),
            TensorExpression::Fill { shape, value, .. } => {
                if shape.extent_args.is_empty() {
                    // A rank-zero fill broadcasts across the domain: one cell
                    // read at index zero, no axis to compare.
                    return Ok(());
                }
                if shape.extent_args.len() != domain.len() {
                    return Err("kernel tensor operand rank mismatch".to_owned());
                }
                for (a, b) in shape.extent_args.iter().zip(domain) {
                    let a = self.load_u32_binding(*a);
                    let b = self.load_u32_binding(*b);
                    let mismatch = self.builder.ins().icmp(IntCC::NotEqual, a, b);
                    self.branch_if(mismatch, self.fatal_bounds);
                }
                if let FillValue::Row(fill) = value {
                    // The fill spreads one cell across the domain's last axis,
                    // so its shape must match the domain's prefix; the runtime
                    // broadcast refuses the same mismatch as a shape error.
                    if fill.extent_args.len() + 1 != domain.len() {
                        return Err("kernel tensor operand rank mismatch".to_owned());
                    }
                    for (a, b) in fill.extent_args.iter().zip(&domain[..domain.len() - 1]) {
                        let a = self.load_u32_binding(*a);
                        let b = self.load_u32_binding(*b);
                        let mismatch = self.builder.ins().icmp(IntCC::NotEqual, a, b);
                        self.branch_if(mismatch, self.fatal_bounds);
                    }
                }
                Ok(())
            }
            TensorExpression::Exp(input) => self.check_expression_shapes(input, domain),
            TensorExpression::Source(source) | TensorExpression::Transpose { source, .. } => {
                self.require_unchanged_snapshot(source)?;
                let axes = expression.extent_args().ok_or("kernel tensor axes")?;
                if axes.is_empty() {
                    // A rank-zero operand broadcasts across the domain: one
                    // cell read at index zero, no axis to compare.
                    return Ok(());
                }
                if axes.len() != domain.len() {
                    return Err("kernel tensor operand rank mismatch".to_owned());
                }
                for (a, b) in axes.iter().zip(domain) {
                    let a = self.load_u32_binding(*a);
                    let b = self.load_u32_binding(*b);
                    let mismatch = self.builder.ins().icmp(IntCC::NotEqual, a, b);
                    self.branch_if(mismatch, self.fatal_bounds);
                }
                Ok(())
            }
            TensorExpression::Gather { .. } => {
                let axes = expression.extent_args().ok_or("kernel tensor axes")?;
                if axes.len() != domain.len() {
                    return Err("kernel tensor operand rank mismatch".to_owned());
                }
                for (a, b) in axes.iter().zip(domain) {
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
        let axes = expression.extent_args().ok_or("kernel tensor copy axes")?;
        self.check_expression_shapes(expression, &axes)?;
        // The loop bound is the expression's logical domain, not any one
        // operand's cell count: a nested gather's table holds rows*cols cells
        // while its result holds ids*cols, and a rank-zero operand's binding
        // holds one cell however wide the domain it broadcasts across.
        let mut count = self.builder.ins().iconst(types::I64, 1);
        for extent in &axes {
            let cells = self.load_u32_binding(*extent);
            let cells = self.builder.ins().uextend(types::I64, cells);
            count = self.builder.ins().imul(count, cells);
        }
        let output_count = self.total_elements(target);
        let mismatch = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, count, output_count);
        self.branch_if(mismatch, self.fatal_bounds);
        if !target.extent_args.is_empty() {
            self.check_expression_shapes(expression, &target.extent_args)?;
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

    /// One elementwise math function over an f64 intermediate, the same libm routine the
    /// scalar and lane forms call; the caller rounds to the element width at the store.
    fn tensor_math(&mut self, function: MirMathFunction, value: Value) -> Value {
        let libm = &self.libm;
        let routine = match function {
            MirMathFunction::Abs => return self.builder.ins().fabs(value),
            MirMathFunction::Sqrt => return self.builder.ins().sqrt(value),
            MirMathFunction::Rsqrt => {
                let root = self.builder.ins().sqrt(value);
                let one = self.builder.ins().f64const(1.0);
                return self.builder.ins().fdiv(one, root);
            }
            MirMathFunction::Cbrt => libm.cbrt,
            MirMathFunction::Exp => libm.exp,
            MirMathFunction::Ln => libm.ln,
            MirMathFunction::Log10 => libm.log10,
            MirMathFunction::Sin => libm.sin,
            MirMathFunction::Cos => libm.cos,
            MirMathFunction::Tan => libm.tan,
            MirMathFunction::Asin => libm.asin,
            MirMathFunction::Acos => libm.acos,
            MirMathFunction::Atan => libm.atan,
            MirMathFunction::Sinh => libm.sinh,
            MirMathFunction::Cosh => libm.cosh,
            MirMathFunction::Tanh => libm.tanh,
            MirMathFunction::Asinh => libm.asinh,
            MirMathFunction::Acosh => libm.acosh,
            MirMathFunction::Atanh => libm.atanh,
            MirMathFunction::Exp2 => libm.exp2,
            MirMathFunction::Log2 => libm.log2,
            MirMathFunction::Expm1 => libm.expm1,
            MirMathFunction::Log1p => libm.log1p,
        };
        self.libm_unary(routine, value)
    }

    fn tensor_element(
        &mut self,
        expression: &TensorExpression,
        index: Value,
    ) -> Result<Scalar, String> {
        match expression {
            TensorExpression::Source(source) => {
                if source.extent_args.is_empty() {
                    // A rank-zero operand broadcasts: every domain index reads
                    // its one cell at index zero.
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    return Ok(self.load_tensor_cell(source, zero));
                }
                Ok(self.load_tensor_cell(source, index))
            }
            TensorExpression::Transpose { source, rows, cols } => {
                // The enclosing loop excludes empty tensors, so rows is nonzero here.
                let row = self.builder.ins().urem(index, *rows);
                let col = self.builder.ins().udiv(index, *rows);
                let offset = self.builder.ins().imul(row, *cols);
                let offset = self.builder.ins().iadd(offset, col);
                Ok(self.load_tensor_cell(source, offset))
            }
            TensorExpression::Gather { table, ids } => {
                // The enclosing loop excludes empty tensors, so cols is nonzero here.
                let rows = self.load_u32_binding(table.extent_args[0]);
                let rows = self.builder.ins().uextend(types::I64, rows);
                let cols = self.load_u32_binding(table.extent_args[1]);
                let cols = self.builder.ins().uextend(types::I64, cols);
                let token = self.builder.ins().udiv(index, cols);
                let col = self.builder.ins().urem(index, cols);
                let (id, _) = self.load_tensor_cell(ids, token);
                let site = GatherSite {
                    ids: ids.binding,
                    rows: table.extent_args[0],
                    id_codec: ids.codec,
                };
                if !self.gather_sites.contains(&site) {
                    self.gather_sites.push(site);
                }
                // A negative id reads as a huge unsigned one: out of range like any other.
                // The host stops the program with the named gather error rather than
                // reading a substitute row.
                let in_range = self.builder.ins().icmp(IntCC::UnsignedLessThan, id, rows);
                let present = self.builder.create_block();
                self.faults_possible = true;
                self.builder
                    .ins()
                    .brif(in_range, present, &[], self.fatal_gather_bounds, &[]);
                self.builder.switch_to_block(present);
                self.builder.seal_block(present);
                let offset = self.builder.ins().imul(id, cols);
                let at = self.builder.ins().iadd(offset, col);
                Ok(self.load_tensor_cell(table, at))
            }
            TensorExpression::Exp(input) => {
                let (value, carrier) = self.tensor_element(input, index)?;
                let value = self.widen_to_f64(value, carrier)?;
                // exp is finite exactly for ordered inputs at or below this
                // binary64 boundary (negative infinity maps to zero). Check the
                // input before the libm call, rather than serializing all users
                // behind a check of its result on the hot dependency chain.
                let limit = self.builder.ins().f64const(709.782_712_893_384);
                let invalid =
                    self.builder
                        .ins()
                        .fcmp(FloatCC::UnorderedOrGreaterThan, value, limit);
                self.branch_if(invalid, self.fatal_arithmetic);
                let value = self.libm_unary(self.libm.exp, value);
                Ok((value, super::Carrier::Float))
            }
            TensorExpression::Scalar(scalar) => Ok(*scalar),
            TensorExpression::Fill {
                shape,
                value,
                element,
            } => {
                let target = carrier_of(self.types, *element)?;
                match value {
                    FillValue::Scalar((value, carrier)) => {
                        Ok((self.coerce(*value, *carrier, target)?, target))
                    }
                    FillValue::Row(fill) => {
                        // One fill cell per receiver row: the output's last
                        // axis divides the linear index into rows, the way the
                        // runtime broadcast divides. The enclosing loop
                        // excludes empty tensors, so the divisor is nonzero.
                        let last = shape
                            .extent_args
                            .last()
                            .ok_or("kernel tensor fill without a last axis")?;
                        let last = self.load_u32_binding(*last);
                        let last = self.builder.ins().uextend(types::I64, last);
                        let row = self.builder.ins().udiv(index, last);
                        let (value, carrier) = self.load_tensor_cell(fill, row);
                        Ok((self.coerce(value, carrier, target)?, target))
                    }
                }
            }
            TensorExpression::Operation {
                intrinsic,
                args,
                element,
            } => {
                if let MirIntrinsic::TensorLift(op) = intrinsic {
                    match op {
                        MirLiftOp::Select => {
                            let [mask, yes, no] = args.as_slice() else {
                                return Err("kernel tensor select arity".to_owned());
                            };
                            let (mask, flag) = self.tensor_element(mask, index)?;
                            if flag != super::Carrier::Bool {
                                return Err("kernel tensor select mask".to_owned());
                            }
                            let (yes, yc) = self.tensor_element(yes, index)?;
                            let (no, nc) = self.tensor_element(no, index)?;
                            let target = carrier_of(self.types, *element)?;
                            if !target.is_float() || !yc.is_float() || !nc.is_float() {
                                return Err(
                                    "kernel tensor select requires float branches".to_owned()
                                );
                            }
                            let yes = self.coerce(yes, yc, target)?;
                            let no = self.coerce(no, nc, target)?;
                            return Ok((self.builder.ins().select(mask, yes, no), target));
                        }
                        MirLiftOp::And | MirLiftOp::Or | MirLiftOp::Not => {
                            let mut flags = Vec::new();
                            for arg in args {
                                let (value, carrier) = self.tensor_element(arg, index)?;
                                if carrier != super::Carrier::Bool {
                                    return Err(
                                        "kernel tensor logic requires boolean operands".to_owned()
                                    );
                                }
                                flags.push(value);
                            }
                            let value = match (op, flags.as_slice()) {
                                (MirLiftOp::And, [a, b]) => self.builder.ins().band(*a, *b),
                                (MirLiftOp::Or, [a, b]) => self.builder.ins().bor(*a, *b),
                                (MirLiftOp::Not, [a]) => self.builder.ins().bxor_imm_u(*a, 1),
                                _ => return Err("kernel tensor logic arity".to_owned()),
                            };
                            return Ok((value, super::Carrier::Bool));
                        }
                        MirLiftOp::Lt
                        | MirLiftOp::Gt
                        | MirLiftOp::LtEq
                        | MirLiftOp::GtEq
                        | MirLiftOp::Eq
                        | MirLiftOp::NotEq => {
                            let [a, b] = args.as_slice() else {
                                return Err("kernel tensor comparison arity".to_owned());
                            };
                            let (a, ac) = self.tensor_element(a, index)?;
                            let (b, bc) = self.tensor_element(b, index)?;
                            if !ac.is_float() || !bc.is_float() {
                                return Err(
                                    "kernel tensor comparison requires float operands".to_owned()
                                );
                            }
                            // Comparisons use the picked values as-is: unlike arithmetic,
                            // the boolean result has no float width at which to round a scalar.
                            let a = self.widen_to_f64(a, ac)?;
                            let b = self.widen_to_f64(b, bc)?;
                            let cc = match op {
                                MirLiftOp::Lt => FloatCC::LessThan,
                                MirLiftOp::Gt => FloatCC::GreaterThan,
                                MirLiftOp::LtEq => FloatCC::LessThanOrEqual,
                                MirLiftOp::GtEq => FloatCC::GreaterThanOrEqual,
                                MirLiftOp::Eq => FloatCC::Equal,
                                _ => FloatCC::NotEqual,
                            };
                            return Ok((self.builder.ins().fcmp(cc, a, b), super::Carrier::Bool));
                        }
                        _ => {}
                    }
                }
                // Native binary32 lift arithmetic: like `float_binary`, the
                // hardware f32 operation reproduces the interpreter's law
                // (operands rounded, the operation in f64, the result rounded
                // back) exactly for + - * /. Every other intrinsic keeps the
                // f64 path and the store-side rounding.
                let native_f32 = matches!(
                    intrinsic,
                    MirIntrinsic::TensorLift(
                        radix_mir::MirLiftOp::Add
                            | radix_mir::MirLiftOp::Sub
                            | radix_mir::MirLiftOp::Mul
                            | radix_mir::MirLiftOp::Div
                    )
                ) && rounds_f32(self.types, *element);
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    let (value, carrier) = self.tensor_element(arg, index)?;
                    let value = if native_f32 {
                        // Operands rounded to binary32: a binary32 cell as is,
                        // anything wider demoted the way the interpreter rounds
                        // an operand.
                        self.coerce(value, carrier, super::Carrier::F32)?
                    } else {
                        let value = self.widen_to_f64(value, carrier)?;
                        // Lift arithmetic rounds operands at the declared element
                        // width; the older Collection operations compute in f64
                        // and round only the store.
                        if matches!(intrinsic, MirIntrinsic::TensorLift(_))
                            && rounds_f32(self.types, *element)
                        {
                            self.round_f32(value)
                        } else {
                            value
                        }
                    };
                    values.push(value);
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
                        MirIntrinsic::Collection(MirCollectionOp::TensorMath(function)) => {
                            self.tensor_math(*function, *value)
                        }
                        // The binary tensor lifts have no kernel lane form: refuse
                        // by function name (`tensor hypot`), like the printer refusal.
                        MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
                            return Err(format!("tensor {}", function.name()));
                        }
                        _ => {
                            return Err(format!(
                                "kernel tensor operation {}",
                                intrinsic_variant_name(intrinsic)
                            ));
                        }
                    }
                };
                Ok(if native_f32 {
                    // Already binary32: the hardware operation rounded it, so
                    // no store-side rounding is needed.
                    (value, super::Carrier::F32)
                } else if matches!(
                    intrinsic,
                    MirIntrinsic::TensorLift(_)
                        | MirIntrinsic::Collection(MirCollectionOp::TensorMath(_))
                ) {
                    self.round_result(value, *element)
                } else {
                    (value, super::Carrier::Float)
                })
            }
        }
    }
}
