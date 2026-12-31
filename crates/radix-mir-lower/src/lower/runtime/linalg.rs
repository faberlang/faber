//! Vector and matrix methods: dot and matrix products, application,
//! transpose, inverses, and elementwise operations.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Defer vector methods to `MirIntrinsic::VectorOp` at literal and symbolic widths alike.
    ///
    /// `radix_mir::vector_expand` owns concrete lane rules. Outer `None` means no match (including
    /// wrong arity or missing type); `Some(Err(_))` means a recognized operation could not be
    /// lowered.
    pub(super) fn lower_vector_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let receiver_ty = receiver.ty?;
        let Type::Vector(element_ty, _) = self.normalized_type(receiver_ty).clone() else {
            return None;
        };
        let vector_ty = MirType::semantic(receiver_ty);
        // A cataloged `RegisterMath` row names its per-lane function directly:
        // look it up by receiver type, not a name table, and map it here so it
        // never reaches the generic collection-method fallthrough, which has
        // no direct operation for it.
        let catalog_math = if args.is_empty() {
            self.receiver_register_math(receiver_ty, method_name, 0)
        } else {
            None
        };
        let (op, peer_args): (MirVectorOp, &[HirCallArg]) = if let Some(function) = catalog_math {
            (MirVectorOp::Math(function), &[])
        } else if method_name == "ldexp" && args.len() == 1 {
            (MirVectorOp::Ldexp, args)
        } else if method_name == "fma" && args.len() == 2 {
            (MirVectorOp::Fma, args)
        } else {
            let method = vector_method_kind(method_name)?;
            match method {
                VectorMethodKind::Crea
                | VectorMethodKind::Longitudo
                | VectorMethodKind::Norm
                | VectorMethodKind::Normalizata => {
                    if !args.is_empty() {
                        return None;
                    }
                    let op = match method {
                        VectorMethodKind::Crea => MirVectorOp::Create,
                        VectorMethodKind::Longitudo => MirVectorOp::Count,
                        VectorMethodKind::Norm => MirVectorOp::Norm,
                        _ => MirVectorOp::Normalized,
                    };
                    (op, &[])
                }
                VectorMethodKind::Elementwise(_)
                | VectorMethodKind::Cross
                | VectorMethodKind::Dot
                | VectorMethodKind::Dot4 => {
                    if args.len() != 1 {
                        return None;
                    }
                    let op = match method {
                        VectorMethodKind::Elementwise(op) => {
                            // Apply the store policy per lane, not once to the aggregate carrier.
                            let checked = self.register_lanes_are_checked(expr);
                            let peer_is_vector = args[0].expr.ty.is_some_and(|ty| {
                                matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Vector(..))
                            });
                            if peer_is_vector {
                                MirVectorOp::Elementwise { op, checked }
                            } else {
                                MirVectorOp::ElementwiseScalar { op, scalar_first: false, checked }
                            }
                        }
                        VectorMethodKind::Cross => MirVectorOp::Cross,
                        VectorMethodKind::Dot4 => {
                            let peer_ty = args[0].expr.ty?;
                            let (a, b) = radix_semantic_core::dot4::concrete_dot4_operands(
                                self.types,
                                self.method_receiver_payload_id(receiver_ty),
                                self.method_receiver_payload_id(peer_ty),
                            )?;
                            MirVectorOp::IntDot {
                                a_signed: a == radix_semantic_core::dot4::Dot4Sign::Signed,
                                b_signed: b == radix_semantic_core::dot4::Dot4Sign::Signed,
                            }
                        }
                        _ => MirVectorOp::Dot,
                    };
                    (op, args)
                }
            }
        };

        let mut operands = Vec::with_capacity(op.arity());
        let Some(lhs) = self.lower_expr_value(receiver) else {
            return Some(Err(LoweringFailure));
        };
        operands.push(self.vector_operand_place(lhs, vector_ty, receiver.span));
        for arg in peer_args {
            let Some(rhs) = self.lower_expr_value(&arg.expr) else {
                return Some(Err(LoweringFailure));
            };
            let rhs_ty = arg.expr.ty.map_or(vector_ty, MirType::semantic);
            operands.push(self.vector_operand_place(rhs, rhs_ty, arg.expr.span));
        }
        let result_ty = if op.returns_vector() {
            vector_ty
        } else if matches!(op, MirVectorOp::Count | MirVectorOp::Dot | MirVectorOp::IntDot { .. }) {
            self.expr_ty(expr)?
        } else {
            MirType::semantic(element_ty)
        };
        Some(Ok(self.runtime_call_value(
            MirIntrinsic::VectorOp(op),
            operands,
            result_ty,
            expr.span,
        )))
    }

    /// The cataloged lane-lift math function of a zero-argument register method,
    /// or `None` when the method has no `RegisterMath` row on this receiver.
    fn receiver_register_math(
        &self,
        receiver_ty: TypeId,
        method_name: &str,
        arg_count: usize,
    ) -> Option<MirMathFunction> {
        let method_name = method_name
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(method_name);
        let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
        let entry = radix_intrinsics::lookup_method_for_type(payload, method_name, arg_count)?;
        match entry.mir_kind {
            radix_intrinsics::IntrinsicMirKind::RegisterMath(function) => Some(function),
            _ => None,
        }
    }

    /// Provide an unprojected temp/local operand from which the vector expander can read lanes.
    ///
    /// Existing temps and unprojected places pass through; other operands are copied into a new
    /// `ty`-typed temp. The caller supplies a matching type and an open emission block.
    pub(in crate::lower) fn vector_operand_place(
        &mut self,
        operand: MirOperand,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        match operand {
            MirOperand::Temp(_) => operand,
            MirOperand::Place(ref place) if place.projections.is_empty() => operand,
            MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => {
                let temp = self.push_temp(ty, span);
                self.assign(MirPlace::temp(temp), operand, ty, span);
                MirOperand::Temp(temp)
            }
        }
    }

    /// Expand supported literal register-matrix methods, leaving coordinate/count methods to the
    /// registry.
    ///
    /// Requires shapes no larger than 4x4; matmul also checks the peer and result contraction.
    /// `None` covers both an unmatched method/arity and a diagnosed unsupported shape or child.
    pub(super) fn lower_matrix_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Generic coordinate/count intrinsics must bypass the literal <=4x4 register subset.
        if matches!(method_name, "accipe" | "apud" | "ponde" | "longitudo") {
            return None;
        }
        let receiver_ty = receiver.ty?;
        let Type::Matrix(element_ty, shape) = self.normalized_type(receiver_ty).clone() else {
            return None;
        };
        let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "matrix method with non-literal shape before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors
                .push(MirError::not_yet(expr.span, "matrix register method exceeds 4x4 CPU subset"));
            return None;
        }
        // A cataloged `RegisterMath` row names its per-cell function directly;
        // route it here before the scalar operand recipes below, which have no
        // direct operation for it.
        if let Some(function) = self.receiver_register_math(receiver_ty, method_name, args.len()) {
            return self.lower_matrix_math(function, receiver, expr);
        }
        if method_name == "ldexp"
            && let [arg] = args
        {
            return self.lower_matrix_ldexp(receiver, &arg.expr, expr);
        }
        if method_name == "fma"
            && let [mul, add] = args
        {
            return self.lower_matrix_fma(receiver, &mul.expr, &add.expr, expr);
        }
        let lhs = self.lower_expr_value(receiver)?;
        let matrix_ty = MirType::semantic(receiver_ty);
        let lhs = self.value_base_place(lhs, matrix_ty, receiver.span);
        let elem_ty = MirType::semantic(element_ty);

        if method_name == radix_intrinsics::IntrinsicId::Determinant.canonical_key() && args.is_empty() {
            return Some(self.lower_matrix_determinant(&lhs, rows, columns, elem_ty, expr));
        }
        if method_name == "inversa" {
            if !args.is_empty() {
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_inversa(&lhs, rows, columns, elem_ty, matrix_ty, result_ty, expr));
        }
        if method_name == "transpose" {
            if !args.is_empty() {
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_transpone(&lhs, rows, columns, result_ty, expr));
        }

        let [arg] = args else {
            return None;
        };
        let rhs = self.lower_expr_value(&arg.expr)?;
        let rhs_ty = arg.expr.ty.map_or(matrix_ty, MirType::semantic);
        let rhs = self.value_base_place(rhs, rhs_ty, arg.expr.span);
        if method_name == "matmul" {
            let Some(peer_ty) = arg.expr.ty else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix matmul peer without a type before MIR lowering",
                ));
                return None;
            };
            let Type::Matrix(peer_element_ty, peer_shape) = self.normalized_type(peer_ty).clone() else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix matmul peer must be a matrix before MIR lowering",
                ));
                return None;
            };
            let Some((rhs_rows, rhs_columns)) = radix_semantic_core::literal_matrix_shape(peer_shape, self.types)
            else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "matrix matmul peer with non-literal shape before MIR lowering",
                ));
                return None;
            };
            return Some(self.lower_matrix_matmul(
                &lhs,
                &rhs,
                rows,
                columns,
                rhs_rows,
                rhs_columns,
                (element_ty, peer_element_ty),
                expr,
            ));
        }
        if method_name == "applica" {
            let arg_ty = arg.expr.ty?;
            let Type::Vector(peer_element_ty, width) = self.normalized_type(arg_ty).clone() else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix apply requires vector peer before MIR lowering",
                ));
                return None;
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "matrix peer vector width literal is bounded to 1..=4 by the pattern"
            )]
            let peer_width = if let IndexExpr::Literal(w @ 1..=4) = self.types.get_index(width) {
                *w as u8
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "matrix apply vector width before MIR lowering"));
                return None;
            };
            if peer_width != columns {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix apply vector width must match matrix columns",
                ));
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_applica(
                &lhs,
                &rhs,
                rows,
                columns,
                (element_ty, peer_element_ty),
                result_ty,
                expr,
            ));
        }
        let op = matrix_method_kind(method_name)?;
        Some(self.lower_matrix_elementwise_op(lhs, rhs, (rows, columns), op, (elem_ty, matrix_ty), expr))
    }

    /// Compose linear interpolation over vector lanes or matrix cells.
    ///
    /// Each lane is `a + (b - a) * t` with the same scalar weight, evaluated once and reused,
    /// mirroring the scalar and tensor forms' composition. Elements are floats, so the lane
    /// arithmetic takes the unchecked store path.
    pub(super) fn lower_register_lerp(
        &mut self,
        receiver: &HirExpression,
        peer: &HirExpression,
        weight: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = receiver.ty?;
        let result_ty = self.expr_ty(expr)?;
        let a = self.lower_expr_value(receiver)?;
        let b = self.lower_expr_value(peer)?;
        let t = self.lower_expr_value(weight)?;
        let (element_ty, lanes, rows, columns, kind) = match self.normalized_type(receiver_ty).clone() {
            Type::Vector(element_ty, width) => {
                let lanes = radix_semantic_core::literal_vector_width(width, self.types)?;
                (element_ty, Some(lanes), 0u8, 0u8, MirAggregateKind::Vector)
            }
            Type::Matrix(element_ty, shape) => {
                let (rows, columns) = radix_semantic_core::literal_matrix_shape(shape, self.types)?;
                (element_ty, None, rows, columns, MirAggregateKind::Matrix)
            }
            _ => return None,
        };
        let receiver_mir_ty = MirType::semantic(receiver_ty);
        let peer_mir_ty = peer.ty.map_or(receiver_mir_ty, MirType::semantic);
        let a = self.value_base_place(a, receiver_mir_ty, receiver.span);
        let b = self.value_base_place(b, peer_mir_ty, peer.span);
        let t_is_shaped = weight.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.types.peel_access_marker(ty).1),
                Type::Vector(..) | Type::Matrix(..)
            )
        });
        let t_place = t_is_shaped.then(|| {
            let t_mir_ty = weight.ty.map_or(receiver_mir_ty, MirType::semantic);
            self.value_base_place(t.clone(), t_mir_ty, weight.span)
        });
        let elem_ty = MirType::semantic(element_ty);
        let mut fields = Vec::new();
        if let Some(lanes) = lanes {
            fields.reserve(usize::from(lanes));
            for lane in 0..lanes {
                let t_lane = match &t_place {
                    Some(tp) => vector_lane_operand(tp, lane),
                    None => t.clone(),
                };
                fields.push(MirAggregateItem::Operand(self.lerp_lane(
                    vector_lane_operand(&a, lane),
                    vector_lane_operand(&b, lane),
                    t_lane,
                    elem_ty,
                    expr.span,
                )));
            }
        } else {
            fields.reserve(usize::from(rows) * usize::from(columns));
            for row in 0..rows {
                for column in 0..columns {
                    let t_cell = match &t_place {
                        Some(tp) => matrix_cell_operand(tp, row, column),
                        None => t.clone(),
                    };
                    fields.push(MirAggregateItem::Operand(self.lerp_lane(
                        matrix_cell_operand(&a, row, column),
                        matrix_cell_operand(&b, row, column),
                        t_cell,
                        elem_ty,
                        expr.span,
                    )));
                }
            }
        }
        Some(self.construct_temp(kind, MirAggregateFields::Ordered(fields), result_ty, expr.span))
    }

    /// Emit `a + (b - a) * t` for one lane, evaluating each operand once.
    fn lerp_lane(&mut self, a: MirOperand, b: MirOperand, t: MirOperand, elem_ty: MirType, span: Span) -> MirOperand {
        let difference = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Sub, lhs: b, rhs: a.clone() },
            elem_ty,
            span,
        );
        let scaled = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: difference, rhs: t },
            elem_ty,
            span,
        );
        self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: a, rhs: scaled }, elem_ty, span)
    }

    /// Flatten exactly `rows` by `columns` literal cells into a row-major matrix aggregate.
    ///
    /// Rejects spreads, non-array rows, mismatched counts, and dimensions above four; children are
    /// lowered in row-major source order and failures propagate as `None`.
    pub(in crate::lower) fn lower_matrix_from_nested_lista(
        &mut self,
        elements: &[HirArrayElement],
        rows: u8,
        columns: u8,
        ty: MirType,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if rows > 4 || columns > 4 {
            self.errors.push(MirError::not_yet(
                expr.span,
                "matrix register materialize exceeds 4x4 CPU subset",
            ));
            return None;
        }
        if elements.len() != usize::from(rows) {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix materialize row count mismatch before MIR lowering",
            ));
            return None;
        }
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in elements {
            let HirArrayElement::Expr(row_expr) = row else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "matrix materialize forbids spreads before MIR lowering",
                ));
                return None;
            };
            let HirExpressionKind::Array(cells) = &row_expr.kind else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix materialize requires nested lista rows before MIR lowering",
                ));
                return None;
            };
            if cells.len() != usize::from(columns) {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix materialize column count mismatch before MIR lowering",
                ));
                return None;
            }
            for cell in cells {
                let HirArrayElement::Expr(cell_expr) = cell else {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "matrix materialize forbids spreads before MIR lowering",
                    ));
                    return None;
                };
                fields.push(MirAggregateItem::Operand(self.lower_expr_value(cell_expr)?));
            }
        }
        Some(self.construct_temp(MirAggregateKind::Matrix, MirAggregateFields::Ordered(fields), ty, expr.span))
    }

    /// Lift one contraction operand lane/cell to `result_elem` iff its source element differs.
    fn promote_contraction_operand(
        &mut self,
        operand: MirOperand,
        src_elem: TypeId,
        result_elem: TypeId,
        span: Span,
    ) -> MirOperand {
        if self.types.equals(src_elem, result_elem) {
            operand
        } else {
            self.convert_operand_to(operand, MirType::semantic(src_elem), result_elem, span)
        }
    }

    /// Expand row-vector times matrix: result lane `j` is the sum of `v[k] * m[k,j]`.
    ///
    /// Literal vector width must equal matrix rows, with matrix dimensions at most four; otherwise
    /// diagnose. Each operand is evaluated once before repeated lane/cell projections.
    pub(super) fn lower_vector_matrix_dot(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (lhs_ty_id, rhs_ty_id) = (lhs.ty?, rhs.ty?);
        let Type::Vector(vector_element_ty, width) = self.normalized_type(lhs_ty_id).clone() else {
            self.errors
                .push(MirError::unsupported(expr.span, "vector⋅matrix requires a vector receiver"));
            return None;
        };
        let Type::Matrix(matrix_element_ty, shape) = self.normalized_type(rhs_ty_id).clone() else {
            self.errors
                .push(MirError::unsupported(expr.span, "vector⋅matrix requires a matrix peer"));
            return None;
        };
        let Some(lanes) = radix_semantic_core::literal_vector_width(width, self.types) else {
            self.errors
                .push(MirError::not_yet(expr.span, "vector⋅matrix vector width before MIR lowering"));
            return None;
        };
        let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "vector⋅matrix with non-literal matrix shape before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors
                .push(MirError::not_yet(expr.span, "vector⋅matrix exceeds 4x4 CPU subset"));
            return None;
        }
        if lanes != rows {
            self.errors.push(MirError::unsupported(
                expr.span,
                "vector⋅matrix vector width must match matrix rows",
            ));
            return None;
        }
        let vector = self.lower_expr_value(lhs)?;
        let vector = self.value_base_place(vector, MirType::semantic(lhs_ty_id), lhs.span);
        let matrix = self.lower_expr_value(rhs)?;
        let matrix = self.value_base_place(matrix, MirType::semantic(rhs_ty_id), rhs.span);
        let result_ty = self.expr_ty(expr)?;
        let result_elem_id = match self.normalized_type(result_ty.semantic_id()) {
            Type::Vector(elem, _) => *elem,
            _ => matrix_element_ty,
        };
        let elem_ty = MirType::semantic(result_elem_id);
        let mut fields = Vec::with_capacity(usize::from(columns));
        for column in 0..columns {
            let vec_lane = self.promote_contraction_operand(
                vector_lane_operand(&vector, 0),
                vector_element_ty,
                result_elem_id,
                expr.span,
            );
            let mat_cell = self.promote_contraction_operand(
                matrix_cell_operand(&matrix, 0, column),
                matrix_element_ty,
                result_elem_id,
                expr.span,
            );
            let mut acc = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::Mul, lhs: vec_lane, rhs: mat_cell },
                elem_ty,
                expr.span,
            );
            for row in 1..rows {
                let vec_lane = self.promote_contraction_operand(
                    vector_lane_operand(&vector, row),
                    vector_element_ty,
                    result_elem_id,
                    expr.span,
                );
                let mat_cell = self.promote_contraction_operand(
                    matrix_cell_operand(&matrix, row, column),
                    matrix_element_ty,
                    result_elem_id,
                    expr.span,
                );
                let product = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Mul, lhs: vec_lane, rhs: mat_cell },
                    elem_ty,
                    expr.span,
                );
                acc = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                    elem_ty,
                    expr.span,
                );
            }
            fields.push(MirAggregateItem::Operand(acc));
        }
        Some(self.construct_temp(
            MirAggregateKind::Vector,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Expand matrix times column-vector into row dot products and a vector aggregate.
    ///
    /// The caller supplies nonzero literal dimensions, matching vector width, and the result type;
    /// this emitter does not repeat those checks.
    pub(super) fn lower_matrix_applica(
        &mut self,
        matrix: &MirPlace,
        vector: &MirPlace,
        rows: u8,
        columns: u8,
        (matrix_elem_id, vector_elem_id): (TypeId, TypeId),
        vector_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let result_elem_id = match self.normalized_type(vector_ty.semantic_id()) {
            Type::Vector(elem, _) => *elem,
            _ => matrix_elem_id,
        };
        let elem_ty = MirType::semantic(result_elem_id);
        let mut fields = Vec::with_capacity(usize::from(rows));
        for row in 0..rows {
            let mat_cell = self.promote_contraction_operand(
                matrix_cell_operand(matrix, row, 0),
                matrix_elem_id,
                result_elem_id,
                expr.span,
            );
            let vec_lane = self.promote_contraction_operand(
                vector_lane_operand(vector, 0),
                vector_elem_id,
                result_elem_id,
                expr.span,
            );
            let mut acc = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::Mul, lhs: mat_cell, rhs: vec_lane },
                elem_ty,
                expr.span,
            );
            for column in 1..columns {
                let mat_cell = self.promote_contraction_operand(
                    matrix_cell_operand(matrix, row, column),
                    matrix_elem_id,
                    result_elem_id,
                    expr.span,
                );
                let vec_lane = self.promote_contraction_operand(
                    vector_lane_operand(vector, column),
                    vector_elem_id,
                    result_elem_id,
                    expr.span,
                );
                let product = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Mul, lhs: mat_cell, rhs: vec_lane },
                    elem_ty,
                    expr.span,
                );
                acc = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                    elem_ty,
                    expr.span,
                );
            }
            fields.push(MirAggregateItem::Operand(acc));
        }
        self.construct_temp(
            MirAggregateKind::Vector,
            MirAggregateFields::Ordered(fields),
            vector_ty,
            expr.span,
        )
    }

    /// Permute row-major `[R,C]` cells into `[C,R]` without arithmetic or re-evaluation.
    pub(super) fn lower_matrix_transpone(
        &mut self,
        matrix: &MirPlace,
        rows: u8,
        columns: u8,
        result_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for column in 0..columns {
            for row in 0..rows {
                fields.push(MirAggregateItem::Operand(matrix_cell_operand(matrix, row, column)));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        )
    }

    /// Build a nullable inverse for 2x2 or affine 4x4 matrices.
    ///
    /// Other or nonsquare shapes record an error and yield a placeholder `None` operand, not an
    /// accepted inverse. The 4x4 path assumes affine input; it does not inspect the bottom row.
    pub(super) fn lower_matrix_inversa(
        &mut self,
        matrix: &MirPlace,
        rows: u8,
        columns: u8,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        if rows != columns {
            self.errors
                .push(MirError::unsupported(expr.span, "matrix inversa requires square shape"));
            return self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span);
        }
        match rows {
            2 => self.lower_matrix_inversa_2x2(matrix, elem_ty, matrix_ty, option_ty, expr),
            4 => self.lower_matrix_inversa_affine_4x4(matrix, elem_ty, matrix_ty, option_ty, expr),
            _ => {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "matrix inversa CPU subset admits only 2x2 and affine 4x4",
                ));
                self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span)
            }
        }
    }

    /// Expand the determinant along the first remaining row, without a singularity threshold.
    fn lower_matrix_determinant(
        &mut self,
        matrix: &MirPlace,
        rows: u8,
        columns: u8,
        elem_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        debug_assert!(rows == columns && (2..=4).contains(&rows));
        let indices: Vec<u8> = (0..columns).collect();
        self.lower_determinant_minor(matrix, 0, &indices, elem_ty, expr)
    }

    fn lower_determinant_minor(
        &mut self,
        matrix: &MirPlace,
        row: u8,
        columns: &[u8],
        elem_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        if columns.len() == 1 {
            return matrix_cell_operand(matrix, row, columns[0]);
        }
        let first_minor = self.lower_determinant_minor(matrix, row + 1, &columns[1..], elem_ty, expr);
        let mut result = self.assign_temp(
            MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs: matrix_cell_operand(matrix, row, columns[0]),
                rhs: first_minor,
            },
            elem_ty,
            expr.span,
        );
        for (i, &column) in columns.iter().enumerate().skip(1) {
            let remaining: Vec<u8> = columns.iter().copied().filter(|&c| c != column).collect();
            let minor = self.lower_determinant_minor(matrix, row + 1, &remaining, elem_ty, expr);
            let term = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::Mul, lhs: matrix_cell_operand(matrix, row, column), rhs: minor },
                elem_ty,
                expr.span,
            );
            result = self.assign_temp(
                MirValueKind::Binary {
                    op: if i % 2 == 0 { MirBinOp::Add } else { MirBinOp::Sub },
                    lhs: result,
                    rhs: term,
                },
                elem_ty,
                expr.span,
            );
        }
        result
    }

    /// Compute `ad - bc` and build the adjugate only on the invertible branch.
    pub(super) fn lower_matrix_inversa_2x2(
        &mut self,
        matrix: &MirPlace,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let a = matrix_cell_operand(matrix, 0, 0);
        let b = matrix_cell_operand(matrix, 0, 1);
        let c = matrix_cell_operand(matrix, 1, 0);
        let d = matrix_cell_operand(matrix, 1, 1);
        let ad = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a.clone(), rhs: d.clone() },
            elem_ty,
            expr.span,
        );
        let bc = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: b.clone(), rhs: c.clone() },
            elem_ty,
            expr.span,
        );
        let det = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: ad, rhs: bc }, elem_ty, expr.span);
        self.lower_matrix_inversa_with_det(det, elem_ty, option_ty, expr, |this, inv_det| {
            this.lower_matrix_2x2_inverse_with_det(a, b, c, d, inv_det, elem_ty, matrix_ty, expr)
        })
    }

    /// Invert the upper-left 3x3 and last-column translation, assuming affine bottom row
    /// `[0,0,0,1]`.
    ///
    /// No affine-row check is emitted; callers must respect this supported subset.
    pub(super) fn lower_matrix_inversa_affine_4x4(
        &mut self,
        matrix: &MirPlace,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let a00 = matrix_cell_operand(matrix, 0, 0);
        let a01 = matrix_cell_operand(matrix, 0, 1);
        let a02 = matrix_cell_operand(matrix, 0, 2);
        let a10 = matrix_cell_operand(matrix, 1, 0);
        let a11 = matrix_cell_operand(matrix, 1, 1);
        let a12 = matrix_cell_operand(matrix, 1, 2);
        let a20 = matrix_cell_operand(matrix, 2, 0);
        let a21 = matrix_cell_operand(matrix, 2, 1);
        let a22 = matrix_cell_operand(matrix, 2, 2);
        let tx = matrix_cell_operand(matrix, 0, 3);
        let ty = matrix_cell_operand(matrix, 1, 3);
        let tz = matrix_cell_operand(matrix, 2, 3);

        let t0 = self.mul_sub_mul(&a11, &a22, &a12, &a21, elem_ty, expr.span);
        let t1 = self.mul_sub_mul(&a10, &a22, &a12, &a20, elem_ty, expr.span);
        let t2 = self.mul_sub_mul(&a10, &a21, &a11, &a20, elem_ty, expr.span);
        let p0 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a00.clone(), rhs: t0 },
            elem_ty,
            expr.span,
        );
        let p1 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a01.clone(), rhs: t1 },
            elem_ty,
            expr.span,
        );
        let p2 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a02.clone(), rhs: t2 },
            elem_ty,
            expr.span,
        );
        let det01 = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: p0, rhs: p1 }, elem_ty, expr.span);
        let det = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Add, lhs: det01, rhs: p2 },
            elem_ty,
            expr.span,
        );

        self.lower_matrix_inversa_with_det(det, elem_ty, option_ty, expr, |this, inv_det| {
            this.lower_matrix_3x3_inverse_with_det(
                &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &tx, &ty, &tz, &inv_det, elem_ty, matrix_ty, expr,
            )
        })
    }

    /// Branch on `det > 1e-6 || det < -1e-6` before taking its reciprocal.
    ///
    /// Only the true arm invokes `build`; the other stores `None`. Both write a temp for the join.
    pub(super) fn lower_matrix_inversa_with_det<F>(
        &mut self,
        det: MirOperand,
        elem_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
        build: F,
    ) -> MirOperand
    where
        F: FnOnce(&mut Self, MirOperand) -> MirOperand,
    {
        let eps = MirOperand::Constant(MirConstant::Float(0.000_001));
        let neg_eps = MirOperand::Constant(MirConstant::Float(-0.000_001));
        let gt = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Gt, lhs: det.clone(), rhs: eps },
            MirType::semantic(self.types.primitive(radix_semantic_core::Primitive::Bool)),
            expr.span,
        );
        let lt = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Lt, lhs: det.clone(), rhs: neg_eps },
            MirType::semantic(self.types.primitive(radix_semantic_core::Primitive::Bool)),
            expr.span,
        );
        let invertible = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Or, lhs: gt, rhs: lt },
            MirType::semantic(self.types.primitive(radix_semantic_core::Primitive::Bool)),
            expr.span,
        );

        let result = self.push_temp(option_ty, expr.span);
        let ok_id = self.fresh_block(expr.span);
        let nil_id = self.fresh_block(expr.span);
        let join_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: invertible, then_block: ok_id, else_block: nil_id },
            expr.span,
        );

        self.switch_to(ok_id);
        {
            let one = MirOperand::Constant(MirConstant::Float(1.0));
            let inv_det = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::Div, lhs: one, rhs: det },
                elem_ty,
                expr.span,
            );
            let inverse = build(self, inv_det);
            let some = self.assign_temp(MirValueKind::Option(MirOptionOp::Some(inverse)), option_ty, expr.span);
            let value = self.new_value(MirValueKind::Operand(some), option_ty, expr.span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), expr.span);
        }

        self.switch_to(nil_id);
        {
            let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span);
            let value = self.new_value(MirValueKind::Operand(none), option_ty, expr.span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), expr.span);
        }

        self.switch_to(join_id);
        MirOperand::Temp(result)
    }

    /// Build row-major `[[d,-b],[-c,a]] * inv_det` after the determinant check.
    pub(super) fn lower_matrix_2x2_inverse_with_det(
        &mut self,
        a: MirOperand,
        b: MirOperand,
        c: MirOperand,
        d: MirOperand,
        inv_det: MirOperand,
        elem_ty: MirType,
        matrix_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let d_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: d, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let neg_b = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: b }, elem_ty, expr.span);
        let neg_b_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: neg_b, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let neg_c = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: c }, elem_ty, expr.span);
        let neg_c_scaled = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: neg_c, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let a_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a, rhs: inv_det },
            elem_ty,
            expr.span,
        );
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(d_s),
                MirAggregateItem::Operand(neg_b_s),
                MirAggregateItem::Operand(neg_c_scaled),
                MirAggregateItem::Operand(a_s),
            ]),
            matrix_ty,
            expr.span,
        )
    }

    /// Assemble the affine 4x4 inverse from cofactors and translation `-R^-1 * t`.
    ///
    /// `inv_det` is already checked; the bottom row is synthesized as `[0,0,0,1]`.
    pub(super) fn lower_matrix_3x3_inverse_with_det(
        &mut self,
        a00: &MirOperand,
        a01: &MirOperand,
        a02: &MirOperand,
        a10: &MirOperand,
        a11: &MirOperand,
        a12: &MirOperand,
        a20: &MirOperand,
        a21: &MirOperand,
        a22: &MirOperand,
        tx: &MirOperand,
        ty: &MirOperand,
        tz: &MirOperand,
        inv_det: &MirOperand,
        elem_ty: MirType,
        matrix_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let i00 = self.scaled_mul_sub_mul(a11, a22, a12, a21, inv_det, elem_ty, expr.span);
        let i01 = self.scaled_mul_sub_mul(a02, a21, a01, a22, inv_det, elem_ty, expr.span);
        let i02 = self.scaled_mul_sub_mul(a01, a12, a02, a11, inv_det, elem_ty, expr.span);
        let i10 = self.scaled_mul_sub_mul(a12, a20, a10, a22, inv_det, elem_ty, expr.span);
        let i11 = self.scaled_mul_sub_mul(a00, a22, a02, a20, inv_det, elem_ty, expr.span);
        let i12 = self.scaled_mul_sub_mul(a02, a10, a00, a12, inv_det, elem_ty, expr.span);
        let i20 = self.scaled_mul_sub_mul(a10, a21, a11, a20, inv_det, elem_ty, expr.span);
        let i21 = self.scaled_mul_sub_mul(a01, a20, a00, a21, inv_det, elem_ty, expr.span);
        let i22 = self.scaled_mul_sub_mul(a00, a11, a01, a10, inv_det, elem_ty, expr.span);

        let ntx = self.neg_dot3(&i00, &i01, &i02, tx, ty, tz, elem_ty, expr.span);
        let nty = self.neg_dot3(&i10, &i11, &i12, tx, ty, tz, elem_ty, expr.span);
        let ntz = self.neg_dot3(&i20, &i21, &i22, tx, ty, tz, elem_ty, expr.span);
        let zero = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
            elem_ty,
            expr.span,
        );
        let one = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
            elem_ty,
            expr.span,
        );
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(i00),
                MirAggregateItem::Operand(i01),
                MirAggregateItem::Operand(i02),
                MirAggregateItem::Operand(ntx),
                MirAggregateItem::Operand(i10),
                MirAggregateItem::Operand(i11),
                MirAggregateItem::Operand(i12),
                MirAggregateItem::Operand(nty),
                MirAggregateItem::Operand(i20),
                MirAggregateItem::Operand(i21),
                MirAggregateItem::Operand(i22),
                MirAggregateItem::Operand(ntz),
                MirAggregateItem::Operand(zero.clone()),
                MirAggregateItem::Operand(zero.clone()),
                MirAggregateItem::Operand(zero),
                MirAggregateItem::Operand(one),
            ]),
            matrix_ty,
            expr.span,
        )
    }

    /// Emit the typed cofactor term `a*b - c*d` without host-side arithmetic.
    pub(super) fn mul_sub_mul(
        &mut self,
        a: &MirOperand,
        b: &MirOperand,
        c: &MirOperand,
        d: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let ab = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a.clone(), rhs: b.clone() },
            elem_ty,
            span,
        );
        let cd = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: c.clone(), rhs: d.clone() },
            elem_ty,
            span,
        );
        self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: ab, rhs: cd }, elem_ty, span)
    }

    /// Scale a typed cofactor term by the already computed reciprocal determinant.
    pub(super) fn scaled_mul_sub_mul(
        &mut self,
        a: &MirOperand,
        b: &MirOperand,
        c: &MirOperand,
        d: &MirOperand,
        scale: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let raw = self.mul_sub_mul(a, b, c, d, elem_ty, span);
        self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: raw, rhs: scale.clone() },
            elem_ty,
            span,
        )
    }

    /// Emit the negated three-term dot product used to transform affine translation.
    pub(super) fn neg_dot3(
        &mut self,
        r0: &MirOperand,
        r1: &MirOperand,
        r2: &MirOperand,
        x: &MirOperand,
        y: &MirOperand,
        z: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let p0 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r0.clone(), rhs: x.clone() },
            elem_ty,
            span,
        );
        let p1 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r1.clone(), rhs: y.clone() },
            elem_ty,
            span,
        );
        let p2 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r2.clone(), rhs: z.clone() },
            elem_ty,
            span,
        );
        let s01 = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: p0, rhs: p1 }, elem_ty, span);
        let sum = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: s01, rhs: p2 }, elem_ty, span);
        self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: sum }, elem_ty, span)
    }

    /// Contract `[M,K]` with `[K,N]` into all row-major `[M,N]` result cells.
    ///
    /// Rejects mismatched inner/result dimensions and results above 4x4. Error paths return a
    /// scalar placeholder solely to continue construction; accumulated errors prevent publication.
    /// Completed cells pass through `stored_lane` for the selected checked-store policy.
    pub(super) fn lower_matrix_matmul(
        &mut self,
        lhs: &MirPlace,
        rhs: &MirPlace,
        rows: u8,
        columns: u8,
        rhs_rows: u8,
        rhs_columns: u8,
        (lhs_elem_id, rhs_elem_id): (TypeId, TypeId),
        expr: &HirExpression,
    ) -> MirOperand {
        let fallback_ty = MirType::semantic(lhs_elem_id);
        let Some(result_ty) = self.expr_ty(expr) else {
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                fallback_ty,
                expr.span,
            );
        };
        if rhs_rows != columns {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix matmul inner dimension mismatch before MIR lowering",
            ));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                fallback_ty,
                expr.span,
            );
        }
        let (result_elem_id, declared) = match self.normalized_type(result_ty.semantic_id()) {
            Type::Matrix(elem, shape) => (Some(*elem), radix_semantic_core::literal_matrix_shape(*shape, self.types)),
            _ => (None, None),
        };
        if !matches!(declared, Some((r, c)) if r == rows && c == rhs_columns) {
            self.errors
                .push(MirError::not_yet(expr.span, "matrix matmul result shape before MIR lowering"));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                fallback_ty,
                expr.span,
            );
        }
        let result_elem_id = result_elem_id.unwrap_or(lhs_elem_id);
        let elem_ty = MirType::semantic(result_elem_id);
        if rows > 4 || rhs_columns > 4 {
            self.errors
                .push(MirError::not_yet(expr.span, "matrix matmul result exceeds 4x4 CPU subset"));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                elem_ty,
                expr.span,
            );
        }
        let checked = self.register_lanes_are_checked(expr);
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(rhs_columns));
        for row in 0..rows {
            for column in 0..rhs_columns {
                let lhs_cell = self.promote_contraction_operand(
                    matrix_cell_operand(lhs, row, 0),
                    lhs_elem_id,
                    result_elem_id,
                    expr.span,
                );
                let rhs_cell = self.promote_contraction_operand(
                    matrix_cell_operand(rhs, 0, column),
                    rhs_elem_id,
                    result_elem_id,
                    expr.span,
                );
                let mut acc = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Mul, lhs: lhs_cell, rhs: rhs_cell },
                    elem_ty,
                    expr.span,
                );
                for k in 1..columns {
                    let lhs_cell = self.promote_contraction_operand(
                        matrix_cell_operand(lhs, row, k),
                        lhs_elem_id,
                        result_elem_id,
                        expr.span,
                    );
                    let rhs_cell = self.promote_contraction_operand(
                        matrix_cell_operand(rhs, k, column),
                        rhs_elem_id,
                        result_elem_id,
                        expr.span,
                    );
                    let product = self.assign_temp(
                        MirValueKind::Binary { op: MirBinOp::Mul, lhs: lhs_cell, rhs: rhs_cell },
                        elem_ty,
                        expr.span,
                    );
                    acc = self.assign_temp(
                        MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                        elem_ty,
                        expr.span,
                    );
                }
                let mut lanes = super::register_lift::MatrixLanes { builder: self, span: expr.span };
                fields.push(MirAggregateItem::Operand(stored_lane(&mut lanes, acc, elem_ty, checked)));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        )
    }

    /// Apply shared lane arithmetic and store policy to matching row-major matrix cells.
    ///
    /// Dimensions and element/result types are supplied by the admitted method call.
    pub(super) fn lower_matrix_elementwise_op(
        &mut self,
        lhs: MirPlace,
        rhs: MirPlace,
        (rows, columns): (u8, u8),
        op: MirLaneOp,
        (elem_ty, matrix_ty): (MirType, MirType),
        expr: &HirExpression,
    ) -> MirOperand {
        let lane_op = LaneOp {
            op,
            checked: self.register_lanes_are_checked(expr),
            lane_tys: (elem_ty, elem_ty),
            element: elem_ty,
            types: self.types,
        };
        self.matrix_lane_cells(
            &lane_op,
            (rows, columns),
            (&LaneSource::Cells(lhs), &LaneSource::Cells(rhs)),
            matrix_ty,
            expr.span,
        )
    }
}
