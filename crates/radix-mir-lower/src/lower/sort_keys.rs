//! MIR lowering for triangle-keyed sort expressions (`sort from|ref <source> by [<key> <triangle>, ...] [range|exclusive|inclusive <expr>]`).
//!
//! Emits a non-mutating, stable, bottom-up iterative merge sort over a fresh
//! `list<T>` snapshot of the source collection. Each key applies its direction
//! (`▲`/`▼`/`△`/`▽`) and missing-value placement (`nulls_first` vs `nulls_last`)
//! independently, falling through to subsequent keys on ties (including when
//! both values on an earlier key are absent). Present nonempty orderable tuples
//! compare lexicographically component-by-component, falling through to the next
//! sort key only when the entire tuple ties. Present scalar values compare
//! directly with `<` / `>` (never negating signed integers, so `i64::MIN` cannot
//! overflow); booleans compare with `false < true` using logical ops because the
//! Cranelift backend does not lower ordering operators on `bool`; floating-point
//! values route through `MirCollectionOp::Compare` (IEEE 754 total order,
//! matching selector sort).
//!
//! Optional trailing observation ranges (`range`/`exclusive`/`inclusive`, #4983)
//! apply after sorting, intersecting the requested zero-based positions with
//! `[0, len)` without overflow or end-relative negative indexing.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

struct SortKeyPlan {
    name: radix_lexer::Symbol,
    direction: radix_hir::HirSortKeyDirection,
    field_ty: TypeId,
    option_inner: Option<TypeId>,
}

struct SortRangeBound {
    local: MirLocalId,
    cmp_ty: MirType,
    is_unsigned: bool,
    span: Span,
}

impl FunctionBuilder<'_> {
    fn push_sort_local(&mut self, ty: MirType, span: Span) -> MirLocalId {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty, mutable: true, span });
        id
    }

    fn peel_sort_value_type(&self, ty: TypeId) -> TypeId {
        let mut cursor = self.types.peel_access_marker(ty).1;
        for _ in 0..64 {
            let peeled = self.types.peel_access_marker(cursor).1;
            match self.types.get(peeled) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => cursor = *inner,
                _ => return peeled,
            }
        }
        cursor
    }

    fn peel_sort_key_plan(&self, key: &radix_hir::HirSortKey) -> Option<SortKeyPlan> {
        let raw_ty = key.ty?;
        let field_ty = self.types.peel_access_marker(raw_ty).1;
        let mut cursor = field_ty;
        let mut option_inner = None;
        for _ in 0..64 {
            let peeled = self.types.peel_access_marker(cursor).1;
            match self.types.get(peeled) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => cursor = *inner,
                Type::Option(inner) => {
                    option_inner = Some(*inner);
                    break;
                }
                _ => break,
            }
        }
        Some(SortKeyPlan { name: key.name, direction: key.direction, field_ty, option_inner })
    }

    /// Lower a triangle-keyed sort expression without mutating its source.
    ///
    /// When a trailing observation range (`range`/`exclusive`/`inclusive`) is
    /// present, restrict the sorted output to its intersection with `[0, len)`.
    pub(super) fn lower_sort_keys_expr(
        &mut self,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        keys: &[radix_hir::HirSortKey],
        range: Option<&radix_hir::HirSortRange>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(source_ty) = source.ty else {
            self.errors
                .push(MirError::missing_type(source.span, "sort expression source"));
            return None;
        };
        let list_ty = self.expr_ty(expr)?;
        let span = expr.span;
        let payload = {
            let mut cur = self.types.peel_access_marker(source_ty).1;
            while let Type::Ref(_, inner) = self.normalized_type(cur) {
                cur = self.types.peel_access_marker(*inner).1;
            }
            cur
        };
        let (is_set, is_map) = match self.normalized_type(payload) {
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => (false, false),
            Type::Set(_) => (true, false),
            Type::Map(_, _) | Type::Ledger(_, _) => (false, true),
            _ => {
                self.errors.push(MirError::not_yet(
                    source.span,
                    "sort expression source before collection MIR lowering",
                ));
                return None;
            }
        };
        let Type::Array(element) = self.normalized_type(list_ty.semantic_id()) else {
            self.errors
                .push(MirError::not_yet(span, "sort expression result before list MIR lowering"));
            return None;
        };
        let elem_ty = MirType::semantic(*element);
        // Never emit an unconditional `MirProjection::Field` on a `Type::Union` (#5236).
        let mut elem_payload = self.types.peel_access_marker(*element).1;
        for _ in 0..64 {
            match self.normalized_type(elem_payload) {
                Type::Ref(_, inner) => {
                    elem_payload = self.types.peel_access_marker(*inner).1;
                }
                _ => break,
            }
        }
        if matches!(self.normalized_type(elem_payload), Type::Union(_)) {
            self.errors
                .push(MirError::not_yet(span, "triangle sort over union element type"));
            return None;
        }

        let mut plans = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(plan) = self.peel_sort_key_plan(key) else {
                self.errors
                    .push(MirError::missing_type(key.span, "triangle sort key"));
                return None;
            };
            plans.push(plan);
        }

        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));

        let source_value = self.lower_expr_value(source)?;
        let source_mir_ty = MirType::semantic(payload);

        // Phase 1: materialize a fresh owned list copy so the source is never mutated.
        let cur_buf = self.push_sort_local(list_ty, span);
        if is_set {
            let converted = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source_mir_ty,
                    target_ty: list_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![source_value],
                list_ty,
                span,
            );
            self.assign(MirPlace::local(cur_buf), converted, list_ty, span);
        } else if is_map {
            let map = self.materialize_operand_place(source_value, source_mir_ty, span);
            let op = match source_mode {
                radix_hir::HirSortSource::Values => MirCollectionOp::Values,
                radix_hir::HirSortSource::Keys => MirCollectionOp::Keys,
            };
            let snapshot =
                self.runtime_call_value(MirIntrinsic::Collection(op), vec![MirOperand::Place(map)], list_ty, span);
            self.assign(MirPlace::local(cur_buf), snapshot, list_ty, span);
        } else {
            let src_place = self.materialize_operand_place(source_value, source_mir_ty, span);
            let fresh =
                self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(Vec::new()), list_ty, span);
            self.assign(MirPlace::local(cur_buf), fresh, list_ty, span);
            let src_len = self.push_sort_local(int_ty, span);
            let len_val = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(src_place.clone())],
                int_ty,
                span,
            );
            self.assign(MirPlace::local(src_len), len_val, int_ty, span);
            let copy_idx = self.push_sort_local(int_ty, span);
            self.assign(
                MirPlace::local(copy_idx),
                MirOperand::Constant(MirConstant::Int(0)),
                int_ty,
                span,
            );
            let copy_cond = self.fresh_block(span);
            let copy_body = self.fresh_block(span);
            let copy_done = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(copy_cond), span);

            self.switch_to(copy_cond);
            let more = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(copy_idx)),
                MirOperand::Place(MirPlace::local(src_len)),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: more, then_block: copy_body, else_block: copy_done },
                span,
            );

            self.switch_to(copy_body);
            let mut item_place = src_place;
            item_place
                .projections
                .push(MirProjection::Index(MirOperand::Place(MirPlace::local(copy_idx))));
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Append),
                vec![
                    MirOperand::Place(MirPlace::local(cur_buf)),
                    MirOperand::Place(item_place),
                ],
                void_ty,
                span,
            );
            let next_idx = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(copy_idx)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(copy_idx), next_idx, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(copy_cond), span);

            self.switch_to(copy_done);
        }
        if !self.current_is_open() {
            return None;
        }

        // Phase 2: bottom-up iterative stable merge sort over `cur_buf`.
        let n_local = self.push_sort_local(int_ty, span);
        let n_val = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(cur_buf))],
            int_ty,
            span,
        );
        self.assign(MirPlace::local(n_local), n_val, int_ty, span);

        let width_local = self.push_sort_local(int_ty, span);
        self.assign(
            MirPlace::local(width_local),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        let next_buf = self.push_sort_local(list_ty, span);
        let left_start = self.push_sort_local(int_ty, span);
        let mid_local = self.push_sort_local(int_ty, span);
        let right_end_local = self.push_sort_local(int_ty, span);
        let i_local = self.push_sort_local(int_ty, span);
        let j_local = self.push_sort_local(int_ty, span);
        let take_right = self.push_sort_local(bool_ty, span);
        let left_val = self.push_sort_local(elem_ty, span);
        let right_val = self.push_sort_local(elem_ty, span);

        let pass_cond = self.fresh_block(span);
        let pass_body = self.fresh_block(span);
        let run_cond = self.fresh_block(span);
        let run_body = self.fresh_block(span);
        let mid_clamp = self.fresh_block(span);
        let mid_ready = self.fresh_block(span);
        let end_clamp = self.fresh_block(span);
        let end_ready = self.fresh_block(span);
        let merge_cond = self.fresh_block(span);
        let merge_body = self.fresh_block(span);
        let check_right_empty = self.fresh_block(span);
        let compare_block = self.fresh_block(span);
        let decided_block = self.fresh_block(span);
        let append_right = self.fresh_block(span);
        let append_left = self.fresh_block(span);
        let run_done = self.fresh_block(span);
        let done_block = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(pass_cond), span);

        // while width < n
        self.switch_to(pass_cond);
        let more_passes = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(width_local)),
            MirOperand::Place(MirPlace::local(n_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more_passes, then_block: pass_body, else_block: done_block },
            span,
        );

        // next_buf = []; left_start = 0
        self.switch_to(pass_body);
        let empty_next =
            self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(Vec::new()), list_ty, span);
        self.assign(MirPlace::local(next_buf), empty_next, list_ty, span);
        self.assign(
            MirPlace::local(left_start),
            MirOperand::Constant(MirConstant::Int(0)),
            int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(run_cond), span);

        // while left_start < n
        self.switch_to(run_cond);
        let more_runs = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(left_start)),
            MirOperand::Place(MirPlace::local(n_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more_runs, then_block: run_body, else_block: run_done },
            span,
        );

        // mid = min(left_start + width, n)
        self.switch_to(run_body);
        let mid_raw = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(left_start)),
            MirOperand::Place(MirPlace::local(width_local)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(mid_local), mid_raw, int_ty, span);
        let mid_over = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(mid_local)),
            MirOperand::Place(MirPlace::local(n_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: mid_over, then_block: mid_clamp, else_block: mid_ready },
            span,
        );

        self.switch_to(mid_clamp);
        self.assign(
            MirPlace::local(mid_local),
            MirOperand::Place(MirPlace::local(n_local)),
            int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(mid_ready), span);

        // right_end = min(mid + width, n)
        self.switch_to(mid_ready);
        let end_raw = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(mid_local)),
            MirOperand::Place(MirPlace::local(width_local)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(right_end_local), end_raw, int_ty, span);
        let end_over = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(right_end_local)),
            MirOperand::Place(MirPlace::local(n_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: end_over, then_block: end_clamp, else_block: end_ready },
            span,
        );

        self.switch_to(end_clamp);
        self.assign(
            MirPlace::local(right_end_local),
            MirOperand::Place(MirPlace::local(n_local)),
            int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(end_ready), span);

        // i = left_start; j = mid
        self.switch_to(end_ready);
        self.assign(
            MirPlace::local(i_local),
            MirOperand::Place(MirPlace::local(left_start)),
            int_ty,
            span,
        );
        self.assign(
            MirPlace::local(j_local),
            MirOperand::Place(MirPlace::local(mid_local)),
            int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(merge_cond), span);

        // while i < mid || j < right_end
        self.switch_to(merge_cond);
        let i_in = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(i_local)),
            MirOperand::Place(MirPlace::local(mid_local)),
            bool_ty,
            span,
        );
        let j_in = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(j_local)),
            MirOperand::Place(MirPlace::local(right_end_local)),
            bool_ty,
            span,
        );
        let merge_more = self.binary_temp(MirBinOp::Or, i_in, j_in, bool_ty, span);
        let advance_run = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: merge_more, then_block: merge_body, else_block: advance_run },
            span,
        );

        // if i >= mid -> append_right
        self.switch_to(merge_body);
        let i_done = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(i_local)),
            MirOperand::Place(MirPlace::local(mid_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: i_done, then_block: append_right, else_block: check_right_empty },
            span,
        );

        // else if j >= right_end -> append_left
        self.switch_to(check_right_empty);
        let j_done = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(j_local)),
            MirOperand::Place(MirPlace::local(right_end_local)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: j_done, then_block: append_left, else_block: compare_block },
            span,
        );

        // Load left_val = cur_buf[i], right_val = cur_buf[j], then compare keys in order.
        self.switch_to(compare_block);
        let mut left_elem = MirPlace::local(cur_buf);
        left_elem
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(i_local))));
        let mut right_elem = MirPlace::local(cur_buf);
        right_elem
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(j_local))));
        self.assign(MirPlace::local(left_val), MirOperand::Place(left_elem), elem_ty, span);
        self.assign(MirPlace::local(right_val), MirOperand::Place(right_elem), elem_ty, span);

        for plan in &plans {
            let next_key_block = self.fresh_block(span);
            self.emit_sort_key_compare(
                plan,
                left_val,
                right_val,
                take_right,
                decided_block,
                next_key_block,
                int_ty,
                bool_ty,
                span,
            );
            self.switch_to(next_key_block);
        }

        // All keys tied (including multiple missing values on every key): preserve left order.
        self.assign(
            MirPlace::local(take_right),
            MirOperand::Constant(MirConstant::Bool(false)),
            bool_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(decided_block), span);

        self.switch_to(decided_block);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(take_right)),
                then_block: append_right,
                else_block: append_left,
            },
            span,
        );

        self.switch_to(append_right);
        let mut take_r_place = MirPlace::local(cur_buf);
        take_r_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(j_local))));
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(next_buf)),
                MirOperand::Place(take_r_place),
            ],
            void_ty,
            span,
        );
        let next_j = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(j_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(j_local), next_j, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(merge_cond), span);

        self.switch_to(append_left);
        let mut take_l_place = MirPlace::local(cur_buf);
        take_l_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(i_local))));
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(next_buf)),
                MirOperand::Place(take_l_place),
            ],
            void_ty,
            span,
        );
        let next_i = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(i_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(i_local), next_i, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(merge_cond), span);

        // left_start = right_end
        self.switch_to(advance_run);
        self.assign(
            MirPlace::local(left_start),
            MirOperand::Place(MirPlace::local(right_end_local)),
            int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(run_cond), span);

        // cur_buf = next_buf; width = width + width
        self.switch_to(run_done);
        self.assign(
            MirPlace::local(cur_buf),
            MirOperand::Place(MirPlace::local(next_buf)),
            list_ty,
            span,
        );
        let next_width = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(width_local)),
            MirOperand::Place(MirPlace::local(width_local)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(width_local), next_width, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(pass_cond), span);

        self.switch_to(done_block);
        if let Some(range) = range {
            return self.lower_sort_range_slice(cur_buf, n_local, range, list_ty, int_ty, bool_ty, void_ty, span);
        }
        Some(MirOperand::Place(MirPlace::local(cur_buf)))
    }

    /// Select a lossless comparison domain for a sort observation-range bound so
    /// clamping against `[0, n]` runs before narrowing to host `int_ty` (`i64`).
    fn sort_range_bound_cmp_type(&self, src_ty: MirType, int_ty: MirType) -> (MirType, bool) {
        let mut ty_id = self.types.peel_access_marker(src_ty.semantic_id()).1;
        for _ in 0..64 {
            let peeled = self.types.peel_access_marker(ty_id).1;
            match self.types.get(peeled) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty_id = *inner,
                _ => {
                    ty_id = peeled;
                    break;
                }
            }
        }
        let width_fits_i64 = |width: NumericWidth| {
            matches!(
                width,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::I64
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32
                    | NumericWidth::D64
                    | NumericWidth::DecimalBits(_)
            ) || matches!(width, NumericWidth::SignedBits(bits) if bits <= 64)
                || matches!(width, NumericWidth::UnsignedBits(bits) if bits <= 63)
        };
        let u64_cmp_ty = || {
            MirType::semantic(
                self.types
                    .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                    .unwrap_or_else(|| self.types.primitive(Primitive::Unsigned)),
            )
        };
        let wide_or_inf_cmp_ty = |width: NumericWidth, fallback: TypeId| {
            if matches!(width, NumericWidth::U64 | NumericWidth::UnsignedBits(64)) {
                (u64_cmp_ty(), true)
            } else if let Some(plain) = self.types.find_sized_numeric(Primitive::Int, width) {
                (MirType::semantic(plain), width.is_unsigned_int())
            } else if let Some(inf_id) = self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::Inf)
            {
                (MirType::semantic(inf_id), false)
            } else {
                (MirType::semantic(fallback), width.is_unsigned_int())
            }
        };
        match self.types.get(ty_id) {
            Type::Primitive(Primitive::Unsigned) => (MirType::semantic(ty_id), true),
            Type::SizedNumeric(Primitive::Int, width) if !width_fits_i64(*width) => {
                if *width == NumericWidth::U64 {
                    (MirType::semantic(ty_id), true)
                } else if *width == NumericWidth::UnsignedBits(64) {
                    (u64_cmp_ty(), true)
                } else if width.is_wide_int() {
                    (MirType::semantic(ty_id), width.is_unsigned_int())
                } else if *width == NumericWidth::Inf {
                    (MirType::semantic(ty_id), false)
                } else {
                    (int_ty, false)
                }
            }
            Type::ModularWord(width) | Type::SaturatingWord(width) if !width_fits_i64(*width) => {
                wide_or_inf_cmp_ty(*width, ty_id)
            }
            Type::RangedInt { width, lo, hi, .. }
                if !width_fits_i64(*width) && !(*lo >= i128::from(i64::MIN) && *hi <= i128::from(i64::MAX)) =>
            {
                wide_or_inf_cmp_ty(*width, int_ty.semantic_id())
            }
            Type::WitnessRangedInt { width, .. } if !width_fits_i64(*width) => {
                wide_or_inf_cmp_ty(*width, int_ty.semantic_id())
            }
            Type::Param(_) => {
                if let Some(inf_id) = self
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::Inf)
                {
                    (MirType::semantic(inf_id), false)
                } else {
                    (int_ty, false)
                }
            }
            _ => (int_ty, false),
        }
    }

    fn lower_sort_range_bound(&mut self, expr: &HirExpression, int_ty: MirType) -> Option<SortRangeBound> {
        let src_ty = self.expr_ty(expr)?;
        let (cmp_ty, is_unsigned) = self.sort_range_bound_cmp_type(src_ty, int_ty);
        let value = self.lower_expr_value(expr)?;
        if !self.current_is_open() {
            return None;
        }
        let value = if self
            .types
            .equals(src_ty.semantic_id(), cmp_ty.semantic_id())
        {
            value
        } else {
            let value = if matches!(value, MirOperand::Constant(MirConstant::UInt(_)))
                && self
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                    .is_none()
            {
                self.assign_temp(MirValueKind::Operand(value), src_ty, expr.span)
            } else {
                value
            };
            self.convert_operand_to(value, src_ty, cmp_ty.semantic_id(), expr.span)
        };
        let local = self.push_sort_local(cmp_ty, expr.span);
        self.assign(MirPlace::local(local), value, cmp_ty, expr.span);
        Some(SortRangeBound { local, cmp_ty, is_unsigned, span: expr.span })
    }

    /// Intersect `bound` with `[0, n_local]` in `bound.cmp_ty` before narrowing to `int_ty`.
    ///
    /// When `inclusive_upper` is true (`range lo ‥= hi` / `inclusive n`), any
    /// bound `>= n` clamps directly to `n` without computing `hi + 1`, and only
    /// bounds proven to satisfy `0 <= bound < n` narrow to `int_ty` and add `1`.
    fn clamp_sort_range_bound(
        &mut self,
        bound: SortRangeBound,
        n_local: MirLocalId,
        int_ty: MirType,
        bool_ty: MirType,
        inclusive_upper: bool,
    ) -> MirLocalId {
        let span = bound.span;
        let out = self.push_sort_local(int_ty, span);
        let int_id = int_ty.semantic_id();
        let same_as_int = self.types.equals(bound.cmp_ty.semantic_id(), int_id);
        let ready = self.fresh_block(span);

        if !bound.is_unsigned {
            let zero_cmp = if same_as_int {
                MirOperand::Constant(MirConstant::Int(0))
            } else {
                self.convert_operand_to(
                    MirOperand::Constant(MirConstant::Int(0)),
                    int_ty,
                    bound.cmp_ty.semantic_id(),
                    span,
                )
            };
            let is_neg = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(bound.local)),
                zero_cmp,
                bool_ty,
                span,
            );
            let neg_block = self.fresh_block(span);
            let nonneg_block = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_neg, then_block: neg_block, else_block: nonneg_block },
                span,
            );

            self.switch_to(neg_block);
            self.assign(MirPlace::local(out), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(ready), span);

            self.switch_to(nonneg_block);
        }

        let n_cmp = if same_as_int {
            MirOperand::Place(MirPlace::local(n_local))
        } else {
            self.convert_operand_to(
                MirOperand::Place(MirPlace::local(n_local)),
                int_ty,
                bound.cmp_ty.semantic_id(),
                span,
            )
        };
        let at_or_over_n = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(bound.local)),
            n_cmp,
            bool_ty,
            span,
        );
        let over_n_block = self.fresh_block(span);
        let in_range_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: at_or_over_n, then_block: over_n_block, else_block: in_range_block },
            span,
        );

        self.switch_to(over_n_block);
        self.assign(MirPlace::local(out), MirOperand::Place(MirPlace::local(n_local)), int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(ready), span);

        self.switch_to(in_range_block);
        let narrowed = if same_as_int {
            MirOperand::Place(MirPlace::local(bound.local))
        } else {
            self.convert_operand_to(MirOperand::Place(MirPlace::local(bound.local)), bound.cmp_ty, int_id, span)
        };
        if inclusive_upper {
            let plus_one =
                self.binary_temp(MirBinOp::Add, narrowed, MirOperand::Constant(MirConstant::Int(1)), int_ty, span);
            self.assign(MirPlace::local(out), plus_one, int_ty, span);
        } else {
            self.assign(MirPlace::local(out), narrowed, int_ty, span);
        }
        self.terminate_current(MirTerminatorKind::Goto(ready), span);

        self.switch_to(ready);
        out
    }

    /// Restrict the sorted `cur_buf` list to the requested zero-based positional
    /// range intersected with `[0, len)`.
    ///
    /// Negative bounds never count from the end: clamping directly against `0`
    /// and `n` in each bound's lossless comparison domain handles arbitrary signed
    /// and unsigned bounds (`u64::MAX`, `i64::MIN`, `i128`, `u128`, `inf`) before
    /// narrowing to `i64`, and never computes `hi + 1` unless `0 <= hi < n`.
    #[allow(clippy::too_many_arguments)]
    fn lower_sort_range_slice(
        &mut self,
        cur_buf: MirLocalId,
        n_local: MirLocalId,
        range: &radix_hir::HirSortRange,
        list_ty: MirType,
        int_ty: MirType,
        bool_ty: MirType,
        void_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let (lo_bound, hi_bound, inclusive) = match range.mode {
            radix_hir::HirSortRangeMode::Range => match &range.expr.kind {
                HirExpressionKind::Range { start, end, step: None, kind, .. } => {
                    let lo_bound = self.lower_sort_range_bound(start, int_ty)?;
                    let hi_bound = self.lower_sort_range_bound(end, int_ty)?;
                    (Some(lo_bound), hi_bound, matches!(kind, HirRangeKind::Inclusive))
                }
                HirExpressionKind::Range { step: Some(_), .. } => {
                    self.errors
                        .push(MirError::not_yet(range.span, "stepped observation range in sort expression"));
                    return None;
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(range.span, "invalid range operand in sort expression"));
                    return None;
                }
            },
            radix_hir::HirSortRangeMode::Exclusive | radix_hir::HirSortRangeMode::Inclusive => {
                let hi_bound = self.lower_sort_range_bound(&range.expr, int_ty)?;
                (None, hi_bound, matches!(range.mode, radix_hir::HirSortRangeMode::Inclusive))
            }
        };
        if !self.current_is_open() {
            return None;
        }

        let eff_start = match lo_bound {
            Some(lo_bound) => self.clamp_sort_range_bound(lo_bound, n_local, int_ty, bool_ty, false),
            None => {
                let start_local = self.push_sort_local(int_ty, range.span);
                self.assign(
                    MirPlace::local(start_local),
                    MirOperand::Constant(MirConstant::Int(0)),
                    int_ty,
                    range.span,
                );
                start_local
            }
        };
        let eff_end = self.clamp_sort_range_bound(hi_bound, n_local, int_ty, bool_ty, inclusive);

        // Build fresh output list containing cur_buf[eff_start .. eff_end].
        let out_buf = self.push_sort_local(list_ty, span);
        let empty_out =
            self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(Vec::new()), list_ty, span);
        self.assign(MirPlace::local(out_buf), empty_out, list_ty, span);

        let idx_local = self.push_sort_local(int_ty, span);
        self.assign(
            MirPlace::local(idx_local),
            MirOperand::Place(MirPlace::local(eff_start)),
            int_ty,
            span,
        );
        let slice_cond = self.fresh_block(span);
        let slice_body = self.fresh_block(span);
        let slice_done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(slice_cond), span);

        self.switch_to(slice_cond);
        let more = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(idx_local)),
            MirOperand::Place(MirPlace::local(eff_end)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: slice_body, else_block: slice_done },
            span,
        );

        self.switch_to(slice_body);
        let mut item_place = MirPlace::local(cur_buf);
        item_place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(idx_local))));
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(out_buf)),
                MirOperand::Place(item_place),
            ],
            void_ty,
            span,
        );
        let next_idx = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(idx_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(idx_local), next_idx, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(slice_cond), span);

        self.switch_to(slice_done);
        Some(MirOperand::Place(MirPlace::local(out_buf)))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sort_key_compare(
        &mut self,
        plan: &SortKeyPlan,
        left_val: MirLocalId,
        right_val: MirLocalId,
        take_right: MirLocalId,
        decided_block: MirBlockId,
        next_key_block: MirBlockId,
        int_ty: MirType,
        bool_ty: MirType,
        span: Span,
    ) {
        let field_mir_ty = MirType::semantic(plan.field_ty);
        let ka_local = self.push_sort_local(field_mir_ty, span);
        let kb_local = self.push_sort_local(field_mir_ty, span);
        let mut ka_place = MirPlace::local(left_val);
        ka_place.projections.push(MirProjection::Field(plan.name));
        let mut kb_place = MirPlace::local(right_val);
        kb_place.projections.push(MirProjection::Field(plan.name));
        self.assign(MirPlace::local(ka_local), MirOperand::Place(ka_place), field_mir_ty, span);
        self.assign(MirPlace::local(kb_local), MirOperand::Place(kb_place), field_mir_ty, span);

        let is_desc = plan.direction.is_descending();
        let nulls_first = plan.direction.nulls_first();

        let (value_ty, va_local, vb_local) = if let Some(inner_ty) = plan.option_inner {
            let b_nil_local = self.push_sort_local(bool_ty, span);
            let a_nil = self.assign_temp(
                MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(MirPlace::local(ka_local)))),
                bool_ty,
                span,
            );
            let b_nil = self.assign_temp(
                MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(MirPlace::local(kb_local)))),
                bool_ty,
                span,
            );
            self.assign(MirPlace::local(b_nil_local), b_nil, bool_ty, span);

            let a_nil_block = self.fresh_block(span);
            let a_some_block = self.fresh_block(span);
            let a_nil_b_some = self.fresh_block(span);
            let a_some_b_nil = self.fresh_block(span);
            let both_present = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: a_nil, then_block: a_nil_block, else_block: a_some_block },
                span,
            );

            self.switch_to(a_nil_block);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Place(MirPlace::local(b_nil_local)),
                    then_block: next_key_block,
                    else_block: a_nil_b_some,
                },
                span,
            );

            self.switch_to(a_nil_b_some);
            self.assign(
                MirPlace::local(take_right),
                MirOperand::Constant(MirConstant::Bool(!nulls_first)),
                bool_ty,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(decided_block), span);

            self.switch_to(a_some_block);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Place(MirPlace::local(b_nil_local)),
                    then_block: a_some_b_nil,
                    else_block: both_present,
                },
                span,
            );

            self.switch_to(a_some_b_nil);
            self.assign(
                MirPlace::local(take_right),
                MirOperand::Constant(MirConstant::Bool(nulls_first)),
                bool_ty,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(decided_block), span);

            self.switch_to(both_present);
            let inner_mir_ty = MirType::semantic(inner_ty);
            let va_local = self.push_sort_local(inner_mir_ty, span);
            let vb_local = self.push_sort_local(inner_mir_ty, span);
            let va = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap {
                    value: MirOperand::Place(MirPlace::local(ka_local)),
                    mode: MirOptionUnwrapMode::Assume,
                }),
                inner_mir_ty,
                span,
            );
            let vb = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap {
                    value: MirOperand::Place(MirPlace::local(kb_local)),
                    mode: MirOptionUnwrapMode::Assume,
                }),
                inner_mir_ty,
                span,
            );
            self.assign(MirPlace::local(va_local), va, inner_mir_ty, span);
            self.assign(MirPlace::local(vb_local), vb, inner_mir_ty, span);
            (inner_ty, va_local, vb_local)
        } else {
            (plan.field_ty, ka_local, kb_local)
        };

        self.emit_sort_value_compare(
            value_ty,
            va_local,
            vb_local,
            is_desc,
            take_right,
            decided_block,
            next_key_block,
            int_ty,
            bool_ty,
            span,
        );
    }

    /// Compare two present sort-key values (scalars or nonempty orderable tuples).
    ///
    /// Tuples compare lexicographically component-by-component, branching to
    /// `decided_block` at the first differing element and reaching `next_key_block`
    /// only when every element ties.
    #[allow(clippy::too_many_arguments)]
    fn emit_sort_value_compare(
        &mut self,
        value_ty: TypeId,
        va_local: MirLocalId,
        vb_local: MirLocalId,
        is_desc: bool,
        take_right: MirLocalId,
        decided_block: MirBlockId,
        next_key_block: MirBlockId,
        int_ty: MirType,
        bool_ty: MirType,
        span: Span,
    ) {
        let resolved_ty = self.peel_sort_value_type(value_ty);
        if let Type::Tuple(elements) = self.types.get(resolved_ty)
            && !elements.is_empty()
        {
            let elements = elements.clone();
            let last_idx = elements.len() - 1;
            for (idx, elem_ty) in elements.into_iter().enumerate() {
                let Ok(index_i64) = i64::try_from(idx) else {
                    self.errors
                        .push(MirError::not_yet(span, "tuple sort key arity exceeds i64"));
                    self.terminate_current(MirTerminatorKind::Goto(next_key_block), span);
                    return;
                };
                let elem_mir_ty = MirType::semantic(elem_ty);
                let ea_local = self.push_sort_local(elem_mir_ty, span);
                let eb_local = self.push_sort_local(elem_mir_ty, span);
                let mut ea_place = MirPlace::local(va_local);
                ea_place
                    .projections
                    .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(index_i64))));
                let mut eb_place = MirPlace::local(vb_local);
                eb_place
                    .projections
                    .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(index_i64))));
                self.assign(MirPlace::local(ea_local), MirOperand::Place(ea_place), elem_mir_ty, span);
                self.assign(MirPlace::local(eb_local), MirOperand::Place(eb_place), elem_mir_ty, span);

                let elem_next_block = if idx == last_idx {
                    next_key_block
                } else {
                    self.fresh_block(span)
                };
                self.emit_sort_value_compare(
                    elem_ty,
                    ea_local,
                    eb_local,
                    is_desc,
                    take_right,
                    decided_block,
                    elem_next_block,
                    int_ty,
                    bool_ty,
                    span,
                );
                if idx != last_idx {
                    self.switch_to(elem_next_block);
                }
            }
            return;
        }

        let is_bool = matches!(self.types.get(resolved_ty), Type::Primitive(Primitive::Bool));
        let is_float = matches!(
            self.types.get(resolved_ty),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        );

        // Compare present values directly (no negation, so i64::MIN descending cannot overflow).
        // Floating-point keys route through `MirCollectionOp::Compare` (IEEE 754 total order,
        // matching selector sort) rather than paired `Lt`/`Gt`, so `±NaN`, `±0.0`, infinities,
        // and ordinary floats order totally and only genuine ties (`cmp == 0`) fall through.
        let cmp_local = if is_float {
            let cmp = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Compare),
                vec![
                    MirOperand::Place(MirPlace::local(va_local)),
                    MirOperand::Place(MirPlace::local(vb_local)),
                ],
                int_ty,
                span,
            );
            let local = self.push_sort_local(int_ty, span);
            self.assign(MirPlace::local(local), cmp, int_ty, span);
            Some(local)
        } else {
            None
        };

        let right_wins = if let Some(cmp_local) = cmp_local {
            let op = if is_desc { MirBinOp::Lt } else { MirBinOp::Gt };
            self.binary_temp(
                op,
                MirOperand::Place(MirPlace::local(cmp_local)),
                MirOperand::Constant(MirConstant::Int(0)),
                bool_ty,
                span,
            )
        } else {
            self.emit_scalar_strictly_precedes(vb_local, va_local, is_desc, is_bool, bool_ty, span)
        };
        let right_wins_block = self.fresh_block(span);
        let check_left_wins = self.fresh_block(span);
        let left_wins_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: right_wins,
                then_block: right_wins_block,
                else_block: check_left_wins,
            },
            span,
        );

        self.switch_to(right_wins_block);
        self.assign(
            MirPlace::local(take_right),
            MirOperand::Constant(MirConstant::Bool(true)),
            bool_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(decided_block), span);

        self.switch_to(check_left_wins);
        let left_wins = if let Some(cmp_local) = cmp_local {
            let op = if is_desc { MirBinOp::Gt } else { MirBinOp::Lt };
            self.binary_temp(
                op,
                MirOperand::Place(MirPlace::local(cmp_local)),
                MirOperand::Constant(MirConstant::Int(0)),
                bool_ty,
                span,
            )
        } else {
            self.emit_scalar_strictly_precedes(va_local, vb_local, is_desc, is_bool, bool_ty, span)
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition: left_wins, then_block: left_wins_block, else_block: next_key_block },
            span,
        );

        self.switch_to(left_wins_block);
        self.assign(
            MirPlace::local(take_right),
            MirOperand::Constant(MirConstant::Bool(false)),
            bool_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(decided_block), span);
    }

    /// Return whether `candidate` strictly precedes `other` under `is_desc`.
    /// For `bool`, orders `false < true` via logical ops (`clif` has no `<`/`>` on `bool`).
    fn emit_scalar_strictly_precedes(
        &mut self,
        candidate: MirLocalId,
        other: MirLocalId,
        is_desc: bool,
        is_bool: bool,
        bool_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let lhs = MirOperand::Place(MirPlace::local(candidate));
        let rhs = MirOperand::Place(MirPlace::local(other));
        if is_bool {
            if is_desc {
                let not_other = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: rhs }, bool_ty, span);
                self.binary_temp(MirBinOp::And, lhs, not_other, bool_ty, span)
            } else {
                let not_candidate =
                    self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: lhs }, bool_ty, span);
                self.binary_temp(MirBinOp::And, not_candidate, rhs, bool_ty, span)
            }
        } else {
            let op = if is_desc { MirBinOp::Gt } else { MirBinOp::Lt };
            self.binary_temp(op, lhs, rhs, bool_ty, span)
        }
    }
}
