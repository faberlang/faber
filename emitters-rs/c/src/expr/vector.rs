//! Expression emission helpers for vector.

use super::*;

impl Emitter<'_> {
    /// Select a lane from a stable vector operand and expose its scalar C read carrier.
    pub(super) fn vector_lane(value: &Operand, lane: u8) -> Result<Operand, CodegenError> {
        let Value::Vector(element, width) = value.value else {
            return Err(not_yet("vector lane projection from a scalar"));
        };
        if lane >= width {
            return Err(not_yet("vector lane projection outside the fixed carrier"));
        }
        let text = format!("({}).lanes[{lane}]", value.text);
        let (text, carrier) = match element {
            TensorElem::Bool => (text, Value::Truth),
            TensorElem::Sized(IntWidth::U64)
            | TensorElem::Modular(IntWidth::U64)
            | TensorElem::Bits(BitsWidth::B64) => (format!("((faber_i128){text})"), Value::Exact),
            TensorElem::Int
            | TensorElem::Sized(_)
            | TensorElem::Modular(_)
            | TensorElem::Bits(_) => (format!("((int64_t){text})"), Value::Int),
            TensorElem::Float => (text, Value::Float),
            TensorElem::Float32 => (text, Value::Float32),
            TensorElem::Opt | TensorElem::Class(_) => return Err(not_yet("genus vector lane")),
        };
        Ok(Operand::new(text, carrier).with_effect(value.effect))
    }

    /// Require a concrete vector result carrier, retaining its element store policy.
    pub(super) fn vector_result_type(
        &self,
        ty: Option<radix_types::TypeId>,
    ) -> Result<(TensorElem, u8), CodegenError> {
        match classify(
            self.types,
            ty.ok_or_else(|| unsupported("vector result without a type"))?,
        )? {
            Ty::Vector(element, width) => Ok((element, width)),
            _ => Err(unsupported("vector lift with a non-vector result")),
        }
    }

    /// Assemble a lane sequence into its fixed-width by-value carrier.
    pub(super) fn vector_result(
        &mut self,
        element: TensorElem,
        width: u8,
        lanes: &[String],
        prelude: &str,
        effect: bool,
    ) -> Operand {
        self.need_class(Ty::Vector(element, width));
        let name = crate::vector::carrier_name(element, width);
        let values = lanes.join(", ");
        Operand::new(
            wrap(prelude, &format!("({name}){{ .lanes = {{{values}}} }}")),
            Value::Vector(element, width),
        )
        .with_effect(effect)
    }

    /// Apply the element-store contract used by register-lane operations.
    pub(super) fn vector_lane_store(
        &mut self,
        value: Operand,
        element: TensorElem,
    ) -> Result<Operand, CodegenError> {
        self.store(
            value,
            element.ty(),
            &HirStoreSite {
                kind: HirStoreKind::Element,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            },
        )
    }

    /// Emit one scalar operation from the already-analyzed lane types.
    pub(super) fn vector_lane_binary(
        &mut self,
        op: HirBinOp,
        left: Operand,
        right: Operand,
        modular_origin: bool,
    ) -> Result<Operand, CodegenError> {
        let op = match op {
            HirBinOp::Hadamard => HirBinOp::Mul,
            HirBinOp::HadamardDiv => HirBinOp::Div,
            other => other,
        };
        if matches!(left.value, Value::Float | Value::Float32)
            || matches!(right.value, Value::Float | Value::Float32)
            || op == HirBinOp::TrueDiv
        {
            return self.float_binary(op, left, right);
        }
        match op {
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod => {
                let wide = self.modular_mode == ModularMode::PreserveWide && modular_origin;
                self.arithmetic(op, left, right, wide)
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq => self.comparison(op, left, right),
            HirBinOp::And | HirBinOp::Or => Self::logical(op, &left, &right),
            _ => Err(not_yet("vector lane operator outside the C carrier subset")),
        }
    }

    /// Apply an elementwise operator to vector lanes, broadcasting a scalar where needed.
    pub(super) fn vector_binary(
        &mut self,
        op: HirBinOp,
        left_expr: &HirExpression,
        right_expr: &HirExpression,
        result_ty: Option<radix_types::TypeId>,
        mut left: Operand,
        mut right: Operand,
    ) -> Result<Operand, CodegenError> {
        let left_vector = matches!(left.value, Value::Vector(..));
        let right_vector = matches!(right.value, Value::Vector(..));
        let (left_element, left_width) = match left.value {
            Value::Vector(element, width) => (Some(element), Some(width)),
            _ => (None, None),
        };
        let (right_element, right_width) = match right.value {
            Value::Vector(element, width) => (Some(element), Some(width)),
            _ => (None, None),
        };
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
        ) {
            let (Some(width), Some(right_width)) = (left_width, right_width) else {
                return Err(not_yet("whole-vector equality with a scalar"));
            };
            if width != right_width {
                return Err(unsupported("whole-vector equality with mismatched widths"));
            }
            let mut prelude = self.bind(&mut left)?;
            prelude.push_str(&self.bind(&mut right)?);
            let equal_op = HirBinOp::Eq;
            let mut lanes = Vec::with_capacity(usize::from(width));
            for lane in 0..width {
                let left_lane = Self::vector_lane(&left, lane)?;
                let right_lane = Self::vector_lane(&right, lane)?;
                let equal = if matches!(
                    (left_lane.value, right_lane.value),
                    (Value::Float | Value::Float32, _) | (_, Value::Float | Value::Float32)
                ) {
                    self.float_binary(equal_op, left_lane, right_lane)?
                } else {
                    self.comparison(equal_op, left_lane, right_lane)?
                };
                lanes.push(equal.text);
            }
            let joined = lanes
                .into_iter()
                .map(|lane| format!("({lane})"))
                .collect::<Vec<_>>()
                .join(" && ");
            let text = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
                format!("(!({joined}))")
            } else {
                format!("({joined})")
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth)
                .with_effect(left.effect || right.effect));
        }

        if !matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::And
                | HirBinOp::Or
        ) {
            return Err(not_yet(binary_name(op)));
        }
        if matches!(left.value, Value::Tensor(_)) || matches!(right.value, Value::Tensor(_)) {
            return Err(not_yet("mixed tensor and vector lane lift"));
        }
        let (element, result_width) = self.vector_result_type(result_ty)?;
        let width = left_width.or(right_width).unwrap_or(result_width);
        if result_width != width
            || left_width.is_some_and(|source| source != width)
            || right_width.is_some_and(|source| source != width)
        {
            return Err(unsupported("vector lane lift with mismatched widths"));
        }
        let effect = left.effect || right.effect;
        let mut prelude = self.bind(&mut left)?;
        prelude.push_str(&self.bind(&mut right)?);
        let left_modular =
            left_element.is_some_and(|element| matches!(element, TensorElem::Modular(_)));
        let right_modular =
            right_element.is_some_and(|element| matches!(element, TensorElem::Modular(_)));
        let scalar_modular = |ty: Option<radix_types::TypeId>| {
            ty.is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
        };
        let modular_origin = left_modular
            || right_modular
            || scalar_modular(left_expr.ty)
            || scalar_modular(right_expr.ty);
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let left_lane = if left_vector {
                Self::vector_lane(&left, lane)?
            } else {
                left.clone()
            };
            let right_lane = if right_vector {
                Self::vector_lane(&right, lane)?
            } else {
                right.clone()
            };
            let value = self.vector_lane_binary(op, left_lane, right_lane, modular_origin)?;
            let value = self.vector_lane_store(value, element)?;
            if value.value != Value::from(element.ty()) {
                return Err(unsupported(
                    "vector lane result without an element store check",
                ));
            }
            lanes.push(value.text);
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Lift unary negation and boolean `not` over every register lane.
    pub(super) fn vector_unary(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        mut value: Operand,
    ) -> Result<Operand, CodegenError> {
        let Value::Vector(source_element, width) = value.value else {
            return Err(unsupported("unary vector lift on a non-vector"));
        };
        let (element, result_width) = self.vector_result_type(operand.ty)?;
        if width != result_width {
            return Err(unsupported("unary vector lift with mismatched widths"));
        }
        if !matches!(op, HirUnOp::Neg | HirUnOp::Not) {
            return Err(not_yet(
                "unary vector operator outside the C carrier subset",
            ));
        }
        let effect = value.effect;
        let prelude = self.bind(&mut value)?;
        let modular_origin = matches!(source_element, TensorElem::Modular(_))
            || matches!(element, TensorElem::Modular(_));
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let lane = Self::vector_lane(&value, lane)?;
            let result = match op {
                HirUnOp::Neg if matches!(lane.value, Value::Float | Value::Float32) => {
                    Self::float_negate(&lane)
                }
                HirUnOp::Neg => {
                    let zero = self.int(0)?;
                    let wide = self.modular_mode == ModularMode::PreserveWide && modular_origin;
                    self.arithmetic(HirBinOp::Sub, zero, lane, wide)?
                }
                HirUnOp::Not if lane.value == Value::Truth => {
                    Operand::new(format!("(!{})", lane.text), Value::Truth).with_effect(lane.effect)
                }
                HirUnOp::Not => return Err(unsupported("logical not of a non-boolean vector")),
                HirUnOp::BitNot => {
                    return Err(not_yet(
                        "unary vector operator outside the C carrier subset",
                    ));
                }
            };
            let result = self.vector_lane_store(result, element)?;
            if result.value != Value::from(element.ty()) {
                return Err(unsupported(
                    "unary vector lane without an element store check",
                ));
            }
            lanes.push(result.text);
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Emit a per-lane selection from a boolean vector mask and scalar/vector branches.
    pub(super) fn vector_conditional(
        &mut self,
        expr: &HirExpression,
        _cond: &HirExpression,
        then_block: &radix_hir::HirBlock,
        else_block: &radix_hir::HirBlock,
        mut condition: Operand,
    ) -> Result<Operand, CodegenError> {
        fn arm(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
            if block.statements.is_empty() {
                block.expr.as_deref()
            } else {
                None
            }
        }
        let (Some(then_expr), Some(else_expr)) = (arm(then_block), arm(else_block)) else {
            return Err(not_yet("vector conditional with statements in a branch"));
        };
        let Value::Vector(mask_element, width) = condition.value else {
            return Err(unsupported("vector selection with a scalar condition"));
        };
        if mask_element != TensorElem::Bool {
            return Err(unsupported(
                "vector selection condition is not a boolean vector",
            ));
        }
        let (element, result_width) = self.vector_result_type(expr.ty)?;
        if width != result_width {
            return Err(unsupported("vector selection with mismatched widths"));
        }
        let mut then_value = self.expr(then_expr)?;
        let mut else_value = self.expr(else_expr)?;
        for value in [&mut then_value, &mut else_value] {
            if !matches!(value.value, Value::Vector(..)) {
                let scalar = std::mem::replace(value, Operand::new(String::new(), Value::Void));
                *value = self.vector_lane_store(scalar, element)?;
            }
            match value.value {
                Value::Vector(_, source_width) if source_width == width => {}
                Value::Vector(..) => {
                    return Err(unsupported("vector selection branch carrier mismatch"));
                }
                carrier if carrier == Value::from(element.ty()) => {}
                _ => {
                    return Err(unsupported(
                        "vector selection scalar branch carrier mismatch",
                    ));
                }
            }
        }
        let effect = condition.effect || then_value.effect || else_value.effect;
        let mut prelude = self.bind(&mut condition)?;
        prelude.push_str(&self.bind(&mut then_value)?);
        prelude.push_str(&self.bind(&mut else_value)?);
        self.need_class(Ty::Vector(element, width));
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let test = Self::vector_lane(&condition, lane)?;
            let then_lane = if matches!(then_value.value, Value::Vector(..)) {
                Self::vector_lane(&then_value, lane)?
            } else {
                then_value.clone()
            };
            let else_lane = if matches!(else_value.value, Value::Vector(..)) {
                Self::vector_lane(&else_value, lane)?
            } else {
                else_value.clone()
            };
            let then_lane = self.vector_lane_store(then_lane, element)?;
            let else_lane = self.vector_lane_store(else_lane, element)?;
            lanes.push(format!(
                "({} ? {} : {})",
                test.text, then_lane.text, else_lane.text
            ));
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Lower vector `maximum`/`minimum` methods from their canonical method identities.
    pub(super) fn vector_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[radix_hir::HirCallArg],
        element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method);
        // Whole-vector reductions: `norm` squares the lanes into binary64 and takes
        // one square root in the element carrier, and `longitudo` is the fixed lane
        // count. Other zero-argument vector methods remain named refusals.
        if matches!(name, "norm" | "longitudo") {
            if !args.is_empty() {
                return Err(unsupported("vector norm or length method arity"));
            }
            let mut receiver_value = self.expr(receiver)?;
            if receiver_value.value != Value::Vector(element, width) {
                return Err(unsupported("vector norm receiver carrier mismatch"));
            }
            let effect = receiver_value.effect;
            let prelude = self.bind(&mut receiver_value)?;
            if name == "longitudo" {
                // The lane count is an `int64_t` value like every other
                // `Value::Int` operand, so `%" PRId64` consumers never see a
                // narrower argument.
                return Ok(
                    Operand::new(wrap(&prelude, &format!("(int64_t){width}")), Value::Int)
                        .with_effect(effect),
                );
            }
            self.support.need(Helper::Float);
            // Raw lane reads widen each element exactly; every numeric lane is a
            // scalar C type, so one cast reaches binary64 without a carrier detour.
            let mut terms = Vec::with_capacity(usize::from(width));
            for lane in 0..width {
                let term = format!("({}).lanes[{lane}]", receiver_value.text);
                terms.push(format!("((double){term}) * ((double){term})"));
            }
            let (text, class) =
                crate::tensor::reduction_carrier(element, format!("sqrt({})", terms.join(" + ")))?;
            return Ok(Operand::new(wrap(&prelude, &text), class).with_effect(effect));
        }
        let maximum = match name {
            "maximus" => true,
            "minimus" => false,
            _ => return Err(not_yet("vector method outside the C carrier subset")),
        };
        let [arg] = args else {
            return Err(unsupported("vector extremum method arity"));
        };
        let mut receiver_value = self.expr(receiver)?;
        let mut arg_value = self.expr(&arg.expr)?;
        if receiver_value.value != Value::Vector(element, width) {
            return Err(unsupported("vector extremum receiver carrier mismatch"));
        }
        let (result_element, result_width) = self.vector_result_type(expr.ty)?;
        if result_width != width {
            return Err(unsupported("vector extremum width mismatch"));
        }
        let effect = receiver_value.effect || arg_value.effect;
        let mut prelude = self.bind(&mut receiver_value)?;
        prelude.push_str(&self.bind(&mut arg_value)?);
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let left = Self::vector_lane(&receiver_value, lane)?;
            let right = if matches!(arg_value.value, Value::Vector(..)) {
                Self::vector_lane(&arg_value, lane)?
            } else {
                arg_value.clone()
            };
            let result = if matches!(left.value, Value::Float | Value::Float32) {
                self.support.need(Helper::Float);
                let suffix = if left.value == Value::Float32 {
                    "f32"
                } else {
                    "f64"
                };
                let helper = if maximum {
                    "faber_maximum"
                } else {
                    "faber_minimum"
                };
                let effect = left.effect || right.effect;
                let mut operands = [left, right];
                let prelude = self.sequence(&mut operands)?;
                let [left, right] = operands;
                Operand::new(
                    wrap(
                        &prelude,
                        &format!("{helper}_{suffix}({}, {})", left.text, right.text),
                    ),
                    left.value,
                )
                .with_effect(effect)
            } else {
                let comparison = self.comparison(
                    if maximum { HirBinOp::Gt } else { HirBinOp::Lt },
                    left.clone(),
                    right.clone(),
                )?;
                Operand::new(
                    format!("({} ? {} : {})", comparison.text, left.text, right.text),
                    left.value,
                )
                .with_effect(left.effect || right.effect)
            };
            let result = self.vector_lane_store(result, result_element)?;
            if result.value != Value::from(result_element.ty()) {
                return Err(unsupported(
                    "vector extremum lane without an element store check",
                ));
            }
            lanes.push(result.text);
        }
        Ok(self.vector_result(result_element, width, &lanes, &prelude, effect))
    }
}

#[cfg(test)]
#[path = "vector_test.rs"]
mod vector_test;
