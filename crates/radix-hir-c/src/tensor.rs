//! C tensor carrier operations for indexing and row-major iteration.
//!
//! The carrier holds a shape-carrying buffer or a shared strided view. Empty construction, element count,
//! rank and shape queries, full-coordinate reads and writes, checked `accipe`/`ponde`,
//! `reple`, flatten, iteration, float-family elementwise arithmetic and rank-two matmul,
//! integer-element arithmetic under the store-time range rule, unary float math and integer
//! absolute value, elementwise extrema, materialized rank-two transpose and materialize, and
//! the whole-tensor reductions `summa`, `mean`, `norm`, and extrema use that carrier.
//! Reshape and axis-zero slice share storage through strided views; axis reductions and
//! unsupported optional scalar carriers remain named refusals.

use crate::Emitter;
use crate::Local;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::lane_kernel::{LaneSliceView, SliceAxis};
use crate::ty::{Elem, Inner, IntWidth, TensorElem, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::{DefId, HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::{BitsWidth, IndexExpr, IndexId, MirCollectionOp, RuntimeExtentId, Type, TypeId};
use std::fmt::Write as _;

/// A tensor coordinate source: either an inline tuple or a runtime integer list.
enum TensorCoordinates {
    Tuple(Vec<Operand>),
    List(Operand),
}

/// The read carrier for a whole-tensor reduction result typed as the tensor element.
/// Float families keep the binary64 fold and round once at the destination; integer
/// families saturate before conversion, matching the runner's float-to-integer casts.
pub(crate) fn reduction_carrier(
    elem: TensorElem,
    call: String,
) -> Result<(String, Value), CodegenError> {
    Ok(match elem {
        TensorElem::Float | TensorElem::Float32 => (call, Value::Float),
        TensorElem::Int
        | TensorElem::Sized(
            IntWidth::I8
            | IntWidth::I16
            | IntWidth::I32
            | IntWidth::U8
            | IntWidth::U16
            | IntWidth::U32,
        ) => (
            format!(
                "(__extension__ ({{ double faber_r = ({call}); faber_r != faber_r ? INT64_C(0) : faber_r >= 0x1p63 ? INT64_MAX : faber_r < -0x1p63 ? INT64_MIN : (int64_t)faber_r; }}))"
            ),
            Value::Int,
        ),
        TensorElem::Sized(IntWidth::U64) => (
            format!(
                "(__extension__ ({{ double faber_r = ({call}); (faber_i128)(faber_r != faber_r || faber_r <= 0.0 ? UINT64_C(0) : faber_r >= 0x1p64 ? UINT64_MAX : (uint64_t)faber_r); }}))"
            ),
            Value::Exact,
        ),
        _ => {
            return Err(not_yet(
                "tensor reduction outside the numeric element families",
            ));
        }
    })
}

impl Emitter<'_> {
    /// Resolve one C-representable tensor axis to a run-time `int64_t` expression.
    pub(crate) fn extent_text(&self, index: IndexId) -> Result<String, CodegenError> {
        self.extent_text_at(index, 0)
    }

    /// Recursive extent renderer with a bound against malformed cyclic index arenas.
    fn extent_text_at(&self, index: IndexId, depth: usize) -> Result<String, CodegenError> {
        if depth > self.types.index_count() {
            return Err(not_yet("tensor shape with cyclic extent"));
        }
        match self.types.get_index(index) {
            IndexExpr::Literal(value) => {
                let Ok(value) = i64::try_from(*value) else {
                    // target: C tensor extents are i64
                    return Err(impossible("tensor dimension outside the C shape range"));
                };
                Ok(format!("INT64_C({value})"))
            }
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
                let Some(local) = self.locals.get(binding) else {
                    return Err(not_yet("tensor extent scalar binding without a C local"));
                };
                if !matches!(local.ty, Ty::Int | Ty::Sized(_)) {
                    return Err(not_yet(
                        "tensor extent scalar binding without an integer C cell",
                    ));
                }
                let value = if self.ref_params.contains(binding) {
                    format!("(*{})", local.name)
                } else {
                    local.name.clone()
                };
                Ok(format!("(int64_t)({value})"))
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.extent_text_at(*base, depth + 1)?;
                match offset.cmp(&0) {
                    std::cmp::Ordering::Less => {
                        Ok(format!("(({base}) - INT64_C({}))", offset.unsigned_abs()))
                    }
                    std::cmp::Ordering::Equal => Ok(base),
                    std::cmp::Ordering::Greater => Ok(format!("(({base}) + INT64_C({offset}))")),
                }
            }
            IndexExpr::Add { lhs, rhs } => {
                let lhs = self.extent_text_at(*lhs, depth + 1)?;
                let rhs = self.extent_text_at(*rhs, depth + 1)?;
                Ok(format!("(({lhs}) + ({rhs}))"))
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let lhs = self.extent_text_at(*lhs, depth + 1)?;
                let rhs = self.extent_text_at(*rhs, depth + 1)?;
                Ok(format!("(({lhs}) - ({rhs}))"))
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.extent_text_at(*base, depth + 1)?;
                Ok(format!("(({base}) * INT64_C({factor}))"))
            }
            IndexExpr::Divide { numerator, divisor } => {
                if *divisor == 0 {
                    return Err(not_yet("tensor shape division with a zero divisor"));
                }
                let numerator = self.extent_text_at(*numerator, depth + 1)?;
                Ok(format!("(({numerator}) / INT64_C({divisor}))"))
            }
            IndexExpr::Runtime(_) => Err(not_yet(
                "tensor shape runtime extent without a scalar binding",
            )),
            IndexExpr::Param(name) => self
                .current
                .and_then(|id| self.creator_sizes.get(&id))
                .and_then(|sizes| sizes.iter().position(|size| size == name))
                .map(|index| format!("faber_size_{index}"))
                .ok_or_else(|| not_yet("tensor shape generic parameter without a C value")),
            IndexExpr::LengthRange { .. } => {
                Err(not_yet("tensor shape length range without a C value"))
            }
            IndexExpr::Tuple(_) => Err(not_yet("tensor axis with a tuple extent")),
            IndexExpr::Infer(_) => Err(not_yet("tensor shape inferred extent without a C value")),
            IndexExpr::Unspecified => Err(not_yet("tensor shape unspecified extent")),
        }
    }

    /// Route C tensor conversions by source and target carrier classes.
    ///
    /// A `None` result leaves ordinary non-tensor conversions to the general dispatcher.
    /// Every tensor-related pair either selects a concrete route or returns its own named
    /// refusal; matrix targets remain dispatched by `matrix_conversion` before this router.
    /// Tensor-to-vector checks the live rank and extent before copying its lanes. A byte-list
    /// source (unbounded or bounded octeti) is decoded, never copied element by element, so it
    /// takes its own arm before the general list copy.
    pub(crate) fn tensor_conversion(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Option<Operand>, CodegenError> {
        let source_class = source.ty.and_then(|ty| classify(self.types, ty).ok());
        let target_class = classify(self.types, target).ok();
        let nested_literal = matches!(
            &source.kind,
            HirExpressionKind::Array(elements)
                if elements.iter().any(|element| matches!(element,
                    HirArrayElement::Expr(row) if matches!(row.kind, HirExpressionKind::Array(_))))
        );
        match (source_class, target_class, nested_literal) {
            (Some(Ty::Matrix(element, rows, columns)), Some(Ty::Tensor(target_elem)), _) => self
                .matrix_to_tensor(source, target, element, rows, columns, target_elem)
                .map(Some),
            (_, Some(Ty::Tensor(element)), true) => self
                .tensor_from_array_literal(source, target, element)
                .map(Some),
            (Some(Ty::List(Elem::Bits(BitsWidth::B8))), Some(Ty::Tensor(element)), _) => self
                .tensor_from_byte_list(source, target, element, params, recovery)
                .map(Some),
            (Some(Ty::List(_)), Some(Ty::Tensor(element)), false) => self
                .tensor_from_list(source, target, element, recovery)
                .map(Some),
            (Some(Ty::Tensor(source_element)), Some(Ty::Tensor(target_element)), _) => self
                .tensor_to_tensor(source, target, source_element, target_element)
                .map(Some),
            (Some(Ty::Tensor(_)), Some(Ty::List(list_element)), _) => {
                self.tensor_to_list(source, list_element).map(Some)
            }
            (Some(Ty::Tensor(source_element)), Some(Ty::Vector(target_element, width)), _) => self
                .tensor_to_vector(source, source_element, target_element, width)
                .map(Some),
            (Some(Ty::Vector(source_element, width)), Some(Ty::Tensor(target_element)), _) => self
                .vector_to_tensor(source, target, source_element, width, target_element)
                .map(Some),
            (_, Some(Ty::Tensor(_)), false) => {
                Err(not_yet("tensor conversion from this source carrier"))
            }
            (Some(Ty::Tensor(_)), _, _) => Err(not_yet("tensor conversion to this target carrier")),
            _ => Ok(None),
        }
    }

    /// Flatten a rectangular array literal in row-major source order into a tensor.
    fn tensor_from_array_literal(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Array(elements) = &source.kind else {
            return Err(not_yet("array-to-tensor source is not a literal"));
        };
        let dimensions = literal_tensor_dimensions(self.types, target)?;
        if dimensions.is_empty() {
            return Err(not_yet("array-to-tensor target is rank zero"));
        }
        let mut cells = Vec::new();
        self.collect_array_literal_cells(elements, &dimensions, 0, elem, &mut cells)?;
        if cells.is_empty() {
            return Err(not_yet("empty array-to-tensor literal"));
        }
        let prelude = self.sequence(&mut cells)?;
        let values = cells
            .iter()
            .map(|cell| cell.text.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let shape = dimensions
            .iter()
            .map(|dimension| format!("INT64_C({dimension})"))
            .collect::<Vec<_>>()
            .join(", ");
        self.support.need(Helper::Tensor(elem.family()));
        self.need_class(Ty::Tensor(elem));
        let length = cells.len();
        let rank = dimensions.len();
        Ok(Operand::new(
            wrap(
                &prelude,
                &format!(
                    "faber_tensor_{}_from(INT64_C({length}), (const {}[]){{{values}}}, {rank}, (int64_t[]){{{shape}}})",
                    elem.marker(),
                    elem.c_type()
                ),
            ),
            Value::Tensor(elem),
        )
        .with_effect(cells.iter().any(|cell| cell.effect)))
    }

    /// Walk one literal array level, checking its extent and flattening leaves in row-major order.
    fn collect_array_literal_cells(
        &mut self,
        elements: &[HirArrayElement],
        dimensions: &[i64],
        depth: usize,
        elem: TensorElem,
        cells: &mut Vec<Operand>,
    ) -> Result<(), CodegenError> {
        let expected = usize::try_from(dimensions[depth])
            .map_err(|_| impossible("tensor dimension outside the C shape range"))?;
        if elements.len() != expected {
            return Err(unsupported("array-to-tensor extent mismatch"));
        }
        for element in elements {
            let HirArrayElement::Expr(expr) = element else {
                return Err(not_yet("array-to-tensor spread element"));
            };
            if depth + 1 == dimensions.len() {
                if matches!(expr.kind, HirExpressionKind::Array(_)) {
                    return Err(unsupported(
                        "array-to-tensor nesting deeper than the target rank",
                    ));
                }
                // WHY: the leaves take the tensor's element store rule, so a literal cell
                // is admitted exactly as a store into that tensor would be.
                cells.push(self.tensor_element(expr, elem)?);
            } else {
                let HirExpressionKind::Array(children) = &expr.kind else {
                    return Err(not_yet("array-to-tensor non-literal row"));
                };
                self.collect_array_literal_cells(children, dimensions, depth + 1, elem, cells)?;
            }
        }
        Ok(())
    }

    /// Materialize a fixed matrix's row-major cells in a tensor with the same static shape.
    fn matrix_to_tensor(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        source_elem: TensorElem,
        rows: u8,
        columns: u8,
        target_elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        if source_elem != target_elem {
            return Err(not_yet(
                "matrix-to-tensor conversion with element conversion",
            ));
        }
        let dimensions = literal_tensor_dimensions(self.types, target)?;
        if dimensions.as_slice() != [i64::from(rows), i64::from(columns)] {
            return Err(not_yet("matrix-to-tensor target shape differs from source"));
        }
        let mut matrix = self.expr(source)?;
        if matrix.value != Value::Matrix(source_elem, rows, columns) {
            return Err(unsupported("matrix-to-tensor source carrier mismatch"));
        }
        let effect = matrix.effect;
        let prelude = self.bind(&mut matrix)?;
        self.support.need(Helper::Tensor(target_elem.family()));
        self.need_class(Ty::Tensor(target_elem));
        let length = usize::from(rows) * usize::from(columns);
        let shape = format!("(int64_t[]){{INT64_C({rows}), INT64_C({columns})}}");
        let text = format!(
            "faber_tensor_{}_from(INT64_C({length}), ({}).cells, 2, {shape})",
            target_elem.marker(),
            matrix.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Tensor(target_elem)).with_effect(effect))
    }

    /// Copy a fixed vector's lanes into a rank-one tensor of the same element family.
    /// The crossing is exact: the semantic bridge admits equal elements and equal static
    /// extents only, and this route rechecks both facts against the target shape.
    fn vector_to_tensor(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        source_element: TensorElem,
        width: u8,
        target_element: TensorElem,
    ) -> Result<Operand, CodegenError> {
        if source_element != target_element {
            return Err(not_yet(
                "vector-to-tensor conversion with element conversion",
            ));
        }
        if source_element == TensorElem::Bool {
            // `tensor_element` refuses boolean cells; a bool lane tensor would need its
            // own store family first.
            return Err(not_yet("boolean vector-to-tensor conversion"));
        }
        let dimensions = literal_tensor_dimensions(self.types, target)?;
        if dimensions.as_slice() != [i64::from(width)] {
            return Err(not_yet(
                "vector-to-tensor target shape differs from the lane count",
            ));
        }
        let mut vector = self.expr(source)?;
        if vector.value != Value::Vector(source_element, width) {
            return Err(unsupported("vector-to-tensor source carrier mismatch"));
        }
        let effect = vector.effect;
        let prelude = self.bind(&mut vector)?;
        self.support.need(Helper::Tensor(target_element.family()));
        self.need_class(Ty::Tensor(target_element));
        let shape = format!("(int64_t[]){{INT64_C({width})}}");
        let text = format!(
            "faber_tensor_{}_from(INT64_C({width}), ({}).lanes, 1, {shape})",
            target_element.marker(),
            vector.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Tensor(target_element)).with_effect(effect))
    }

    /// Copy a rank-one tensor's cells into a fixed vector after checking its live extent.
    fn tensor_to_vector(
        &mut self,
        source: &HirExpression,
        source_element: TensorElem,
        target_element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        if source_element != target_element {
            return Err(not_yet(
                "tensor-to-vector conversion with element conversion",
            ));
        }
        if source_element == TensorElem::Bool {
            return Err(not_yet("boolean tensor-to-vector conversion"));
        }
        let mut tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(source_element) {
            return Err(unsupported("tensor-to-vector source carrier mismatch"));
        }
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        self.support.need(Helper::Tensor(source_element.family()));
        self.need_class(Ty::Tensor(source_element));
        let payload = self.text_literal("tensor to vector conversion failed")?;
        let route = self.fault_route(&payload);
        let carrier = crate::vector::carrier_name(target_element, width);
        let checked = format!(
            "(__extension__ ({{ if (({tensor}).storage == NULL || ({tensor}).storage->rank != 1 || ({tensor}).storage->shape[0] != INT64_C({width})) {{ {route} }} {carrier} result; for (int64_t i = 0; i < INT64_C({width}); ++i) result.lanes[i] = faber_tensor_{marker}_flat_at({tensor}, i); result; }}))",
            tensor = tensor.text,
            marker = source_element.marker()
        );
        Ok(Operand::new(
            wrap(&prelude, &checked),
            Value::Vector(target_element, width),
        )
        .with_effect(effect))
    }

    /// Allocate a list of the tensor's element class from its data and length.
    /// The row-major cell order is the list order, exactly as the `planata` method.
    fn tensor_to_list(
        &mut self,
        source: &HirExpression,
        list_element: Elem,
    ) -> Result<Operand, CodegenError> {
        let mut tensor = self.expr(source)?;
        let Value::Tensor(element) = tensor.value else {
            return Err(unsupported("tensor-to-list source carrier mismatch"));
        };
        if element.ty() != list_element.ty() {
            return Err(not_yet("tensor-to-list element class mismatch"));
        }
        let list_elem = list_element;
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::New));
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::Push));
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        let release = u8::from(is_fresh_tensor(source, self.names, self.types));
        let suffix = self.elem_suffix(list_elem)?;
        let marker = element.marker();
        let source_name = format!("faber_t{}", self.temps);
        self.temps += 1;
        let out = format!("faber_t{}", self.temps);
        self.temps += 1;
        let length = format!("faber_n{}", self.temps);
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let text = format!(
            "(__extension__ ({{ faber_tensor_{marker} {source_name} = {tensor_expr}; \
             int64_t {length} = faber_tensor_{marker}_length({source_name}); \
             faber_list_{suffix} *{out} = faber_list_{suffix}_new(faber_a, {length}); \
             for (int64_t {index} = 0; {index} < {length}; {index}++) {{ \
             faber_list_{suffix}_push(faber_a, {out}, faber_tensor_{marker}_flat_at({source_name}, {index})); }} \
             if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source_name}); }} \
             {out}; }}))",
            tensor_expr = tensor.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::List(list_elem)).with_effect(effect))
    }

    /// Copy a tensor into another element class, one cell at a time through the same store
    /// rule as `tensor_element`. Integer pairs whose source range can exceed a checked
    /// destination retain a named refusal until their per-cell failure can select recovery
    /// or the conversion's fault channel. A floating source has no store rule here without a
    /// rounding hint, so that pair also keeps a named refusal.
    fn tensor_to_tensor(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        source_element: TensorElem,
        target_element: TensorElem,
    ) -> Result<Operand, CodegenError> {
        if source_element == target_element {
            // Representation identity: the same family needs no copy.
            return self.expr(source);
        }
        // A non-tuple target shape has no literal extents to check against; an
        // integer-to-float copy needs none, because it keeps the source's shape.
        let non_tuple_target = tensor_shape_id(self.types, target)
            .is_some_and(|shape| !matches!(self.types.get_index(shape), IndexExpr::Tuple(_)));
        if non_tuple_target
            && matches!(
                source_element,
                TensorElem::Int
                    | TensorElem::Sized(_)
                    | TensorElem::Modular(_)
                    | TensorElem::Bits(_)
            )
            && matches!(target_element, TensorElem::Float | TensorElem::Float32)
        {
            return self.tensor_element_conversion(source, source_element, target_element, target);
        }
        if tensor_conversion_can_fail(source_element, target_element) {
            return Err(not_yet("tensor-to-tensor element conversion that can fail"));
        }
        let dimensions = literal_tensor_dimensions(self.types, target)?;
        let rank = dimensions.len();
        let mut tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(source_element) {
            return Err(unsupported("tensor-to-tensor source carrier mismatch"));
        }
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        self.support.need(Helper::Tensor(source_element.family()));
        self.support.need(Helper::Tensor(target_element.family()));
        self.need_class(Ty::Tensor(target_element));
        let payload = self.text_literal("tensor conversion failed")?;
        let route = self.fault_route(&payload);
        let source_name = format!("faber_t{}", self.temps);
        let cell = format!("faber_s{}", self.temps);
        self.temps += 1;
        let out = format!("faber_t{}", self.temps);
        self.temps += 1;
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let shape = if dimensions.is_empty() {
            "NULL".to_owned()
        } else {
            format!(
                "(int64_t[]){{{}}}",
                dimensions
                    .iter()
                    .map(|dimension| format!("INT64_C({dimension})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let stored = match tensor_element_store(source_element, target_element, &cell) {
            Some(text) => text,
            None => {
                return Err(not_yet(
                    "tensor-to-tensor element conversion without a rounding hint",
                ));
            }
        };
        let shape_checks = dimensions
            .iter()
            .enumerate()
            .map(|(axis, dimension)| {
                format!(" || {source_name}.storage->shape[{axis}] != INT64_C({dimension})")
            })
            .collect::<String>();
        let text = format!(
            "(__extension__ ({{ faber_tensor_{m} {source_name} = ({tensor}); \
             if ({source_name}.storage == NULL || {source_name}.storage->rank != INT64_C({rank}){shape_checks}) {{ {route} }} \
             faber_tensor_{n} {out} = faber_tensor_{n}_filled_shape(INT64_C({rank}), {shape}, ({c_type})0); \
             for (size_t {index} = 0; {index} < {out}.storage->data_length; {index}++) {{ \
             {source_c_type} {cell} = faber_tensor_{m}_flat_at({source_name}, {index}); \
             {out}.storage->data[{index}] = {stored}; }} {out}; }}))",
            m = source_element.marker(),
            n = target_element.marker(),
            c_type = target_element.c_type(),
            source_c_type = source_element.c_type(),
            tensor = tensor.text,
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Tensor(target_element)).with_effect(effect))
    }

    /// Convert an integer-family tensor to a binary64/binary32 tensor of the same
    /// static rank, cell by cell, from the source's run-time shape. The semantic
    /// element conversion has already proven the pair; this route checks the family
    /// classes and lets the carrier allocation verify the shape at runtime. It is
    /// the route for a target whose shape is not an axis tuple; every other pair
    /// keeps the primary conversion's shape checks and refusals.
    fn tensor_element_conversion(
        &mut self,
        source: &HirExpression,
        source_elem: TensorElem,
        target_elem: TensorElem,
        target: TypeId,
    ) -> Result<Operand, CodegenError> {
        let integer = matches!(
            source_elem,
            TensorElem::Int | TensorElem::Sized(_) | TensorElem::Modular(_) | TensorElem::Bits(_)
        );
        let float = matches!(target_elem, TensorElem::Float | TensorElem::Float32);
        if !(integer && float)
            || source.ty.and_then(|ty| tensor_shape_rank(self.types, ty))
                != tensor_shape_rank(self.types, target)
        {
            return Err(not_yet(
                "tensor-to-tensor conversion outside representation identity",
            ));
        }
        let mut tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(source_elem) {
            return Err(unsupported("tensor conversion source carrier mismatch"));
        }
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        let release = u8::from(is_fresh_tensor(source, self.names, self.types));
        self.support.need(Helper::Tensor(source_elem.family()));
        self.support.need(Helper::Tensor(target_elem.family()));
        self.need_class(Ty::Tensor(target_elem));
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let out = format!("faber_o{}", self.temps);
        self.temps += 1;
        let src = tensor.text.clone();
        let src_marker = source_elem.marker();
        let out_marker = target_elem.marker();
        let cast = if target_elem == TensorElem::Float32 {
            "(float)"
        } else {
            "(double)"
        };
        let text = wrap(
            &prelude,
            &format!(
                "(__extension__ ({{ faber_tensor_{out_marker} {out} = faber_tensor_{out_marker}_empty_shape(faber_tensor_{src_marker}_rank({src}), faber_tensor_{src_marker}_shape({src})); for (int64_t {index} = 0; {index} < faber_tensor_{src_marker}_length({src}); ++{index}) {{ {out}.storage->data[{index}] = {cast}faber_tensor_{src_marker}_flat_at({src}, {index}); }} if (({release}u) != 0u) {{ faber_tensor_{src_marker}_release(&{src}); }} {out}; }}))"
            ),
        );
        Ok(Operand::new(text, Value::Tensor(target_elem)).with_effect(effect))
    }

    /// Render a tensor for `print` as the flat row-major list the runner shows.
    ///
    /// The operand is always evaluated even when the rendering discards it: a
    /// rank-zero tensor shows as empty brackets, but a producer with observable
    /// effects still runs. `release` carries the caller's ownership fact and frees
    /// the carrier after the copy when nobody else holds it.
    pub(crate) fn tensor_show(
        &mut self,
        value: &Operand,
        type_id: Option<TypeId>,
        release: u8,
    ) -> Result<String, CodegenError> {
        let Value::Tensor(element) = value.value else {
            return Err(not_yet("showing a tensor outside the tensor carrier"));
        };
        let Some(type_id) = type_id else {
            return Err(not_yet("showing a tensor without a resolved shape"));
        };
        // The reference route prints a tensor as its flat row-major list at every
        // rank, so nested punctuation would diverge from the runner's text. A
        // rank-zero carrier keeps one default cell, but the runner shows it as
        // the empty brackets because there is no axis to walk.
        let list_elem = tensor_list_elem(element)?;
        if tensor_shape_rank(self.types, type_id) == Some(0) {
            self.support
                .need(Helper::List(list_elem, crate::helpers::ListOp::New));
            let suffix = self.elem_suffix(list_elem)?;
            let mut tensor = value.clone();
            let prelude = self.bind(&mut tensor)?;
            let marker = element.marker();
            let name = tensor.text;
            let evaluation = format!(
                "(__extension__ ({{ {prelude} if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{name}); }} faber_list_{suffix}_new(faber_a, 0); }}))"
            );
            let shown = self.show_list("{}", list_elem)?;
            return Ok(shown.replacen("{}", &evaluation, 1));
        }
        let list = self.tensor_flat_list(value, element, list_elem, release)?;
        let shown = self.show_list("{}", list_elem)?;
        Ok(shown.replacen("{}", &list.text, 1))
    }

    /// Copy a flat unbounded numeric list into a tensor with a literal shape.
    /// The semantic conversion has already proven equal element types; this route
    /// checks that carrier fact again and lets the tensor constructor verify the
    /// source length against the shape at runtime (or selects `recovery` / active
    /// error channel when the length mismatches).
    pub(crate) fn tensor_from_list(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        elem: TensorElem,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let Some(source_ty) = source.ty else {
            return Err(unsupported("list-to-tensor source without a resolved type"));
        };
        let (_, mut source_ty) = self.types.peel_access_marker(source_ty);
        while let Type::Alias(_, inner) = self.types.get(source_ty) {
            source_ty = *inner;
        }
        let list_type = self.types.get(source_ty);
        let bounded_literal = matches!(list_type, Type::BoundedArray { .. })
            && matches!(&source.kind, HirExpressionKind::Array(_));
        if !matches!(list_type, Type::Array(_)) && !bounded_literal {
            return Err(not_yet("list-to-tensor conversion outside list storage"));
        }
        if recovery.is_none() && matches!(&source.kind, HirExpressionKind::Array(_)) {
            let literal_elem = match self.types.get(source_ty) {
                Type::Array(inner) | Type::BoundedArray { element: inner, .. } => *inner,
                _ => return Err(not_yet("array-to-tensor literal outside list storage")),
            };
            if bounded_literal || classify(self.types, literal_elem)? != elem.ty() {
                return self.tensor_from_array_literal(source, target, elem);
            }
        }
        let flat = self.expr(source)?;
        let Value::List(source_elem) = flat.value else {
            return Err(not_yet("list-to-tensor source outside list storage"));
        };
        if source_elem.ty() != elem.ty() {
            return Err(unsupported("list-to-tensor element class mismatch"));
        }
        self.tensor_from_list_operand(flat, target, elem, recovery)
    }

    /// Build a 1-d tensor from an already-lowered list value of matching element class.
    ///
    /// Each shape extent renders through [`Self::extent_text`], so a `size n` extent is
    /// evaluated at run time, and the element count comes from the list, so a shape the
    /// analysis proved equal to the list's length is the caller's contract; when a
    /// `recovery` or active error channel is present, the length is checked before
    /// calling the tensor constructor so mismatches recover or route to the handler.
    /// Otherwise the tensor constructor re-checks the count against the shape and traps
    /// on a mismatch. This is the shared tail of list-to-tensor conversion and range
    /// materialization.
    ///
    /// # Errors
    /// Rejects a target without a tensor shape or a recovery of another class; extent
    /// and binding failures propagate.
    pub(crate) fn tensor_from_list_operand(
        &mut self,
        mut flat: Operand,
        target: TypeId,
        elem: TensorElem,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let Some(shape_id) = tensor_shape_id(self.types, target) else {
            return Err(not_yet("list-to-tensor target without a tensor shape"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet("list-to-tensor conversion with a non-tuple shape"));
        };
        let rank = axes.len();
        let mut dimensions = Vec::with_capacity(rank);
        for axis in axes {
            dimensions.push(self.extent_text(*axis)?);
        }
        let mut effect = flat.effect;
        let prelude = self.bind(&mut flat)?;
        self.support.need(Helper::Tensor(elem.family()));
        self.need_class(Ty::Tensor(elem));
        let has_handler = self.channels.last().is_some()
            || self
                .current
                .and_then(|current| self.functions.get(&current))
                .is_some_and(|current| current.err.is_some());
        if recovery.is_some() || has_handler {
            let n = self.temps;
            self.temps += 1;
            let count = format!("faber_tensor_count{n}");
            let shape = format!("faber_tensor_shape{n}");
            let marker = elem.marker();
            let shape_decl = if rank == 0 {
                String::new()
            } else {
                format!("const int64_t {shape}[] = {{{}}}; ", dimensions.join(", "))
            };
            let shape_arg = if rank == 0 { "NULL".to_owned() } else { shape };
            let build = format!(
                "faber_tensor_{marker}_from({source}->len, {source}->items, {rank}, {shape_arg})",
                source = flat.text,
            );
            let ok = format!(
                "(uint64_t)({source})->len == (uint64_t){count}",
                source = flat.text
            );
            let head = format!(
                "{prelude}{shape_decl}const size_t {count} = faber_tensor_{marker}_shape_count({rank}, {shape_arg}); "
            );
            let text = match recovery {
                Some(recovery) => {
                    let fallback = self.expr(recovery)?;
                    if fallback.value != Value::Tensor(elem) {
                        return Err(unsupported("recovery value of a different class"));
                    }
                    effect |= fallback.effect;
                    format!(
                        "(__extension__ ({{ {head}({ok}) ? {build} : {}; }}))",
                        fallback.text
                    )
                }
                None => {
                    let payload = self.text_literal(
                        radix_runtime_contract::trap::text::TENSOR_CONVERSION_COUNT,
                    )?;
                    let route = self.fault_route_kind(
                        &payload,
                        radix_runtime_contract::trap::TrapKind::Conversion,
                    );
                    format!("(__extension__ ({{ {head}if (!({ok})) {{ {route} }} {build}; }}))")
                }
            };
            return Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect));
        }
        let dimensions = if dimensions.is_empty() {
            "NULL".to_owned()
        } else {
            format!("(int64_t[]){{{}}}", dimensions.join(", "))
        };
        let text = format!(
            "faber_tensor_{}_from({}->len, {}->items, {}, {})",
            elem.marker(),
            flat.text,
            flat.text,
            rank,
            dimensions
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Tensor(elem)).with_effect(effect))
    }

    /// Decode a byte list into a tensor of the target element width and shape.
    ///
    /// A bounded octeti source widens through the ordinary byte-list copy first. Each
    /// extent renders through [`Self::extent_text`], so a `size n` shape is evaluated at
    /// run time. The byte length must equal the element count times the element width;
    /// a mismatch takes the shared conversion payload through the channel handler when
    /// one is active, a supplied `recovery` instead, or the runner's conversion trap.
    /// Only after that proof does the constructor run. A one-byte element has no byte
    /// order and copies the bytes as they are; a wider one needs a `le`/`be` hint and is
    /// decoded byte by byte in the requested order.
    ///
    /// # Errors
    /// Rejects a missing source type, an element outside the endian widths, a missing
    /// hint on a wider element, an unusable target shape, and a recovery of another
    /// class. Expression, binding and extent errors propagate.
    fn tensor_from_byte_list(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        elem: TensorElem,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        if matches!(elem, TensorElem::Class(_)) {
            return self.tensor_from_genus_bytes(source, target, elem, params, recovery);
        }
        let Some(source_ty) = source.ty else {
            return Err(unsupported(
                "byte-list-to-tensor source without a resolved type",
            ));
        };
        let Some(width) = tensor_element_byte_width(elem) else {
            return Err(not_yet(
                "byte-list-to-tensor element outside the endian widths",
            ));
        };
        let be = self.endian_hint(params);
        if width > 1 && be.is_none() {
            return Err(not_yet(
                "byte-list-to-tensor conversion without an endian hint",
            ));
        }
        let Some(shape_id) = tensor_shape_id(self.types, target) else {
            return Err(not_yet("byte-list-to-tensor target without a tensor shape"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet(
                "byte-list-to-tensor conversion with a non-tuple shape",
            ));
        };
        let rank = axes.len();
        let mut dimensions = Vec::with_capacity(rank);
        for axis in axes {
            dimensions.push(self.extent_text(*axis)?);
        }
        let mut value = self.expr(source)?;
        if value.value != Value::List(Elem::Bits(BitsWidth::B8)) {
            return Err(not_yet(
                "byte-list-to-tensor source outside byte-list storage",
            ));
        }
        if crate::conversio::is_bounded_byte_list_type(self.types, source_ty) {
            value = self.bounded_bytes_to_unbounded(&value);
        }
        let mut effect = value.effect;
        let prelude = self.bind(&mut value)?;
        self.support.need(Helper::Tensor(elem.family()));
        self.need_class(Ty::Tensor(elem));
        let n = self.temps;
        self.temps += 1;
        let count = format!("faber_bytes_count{n}");
        let length = format!("faber_bytes_length{n}");
        let shape = format!("faber_bytes_shape{n}");
        let endian_name = if be.unwrap_or(false) { "true" } else { "false" };
        let marker = elem.marker();
        let calls = format!("faber_tensor_{marker}_from");
        let c_type = elem.c_type();
        let shape_decl = if rank == 0 {
            String::new()
        } else {
            format!("const int64_t {shape}[] = {{{}}}; ", dimensions.join(", "))
        };
        let shape_arg = if rank == 0 {
            "NULL".to_owned()
        } else {
            shape.clone()
        };
        let build = if width == 1 {
            format!(
                "{calls}((int64_t){length}, (const {c_type} *)({source})->items, {rank}, {shape_arg})",
                source = value.text,
            )
        } else {
            let data = format!("faber_bytes_data{n}");
            let index = format!("faber_bytes_index{n}");
            let inner = format!("faber_bytes_inner{n}");
            let bits = format!("faber_bytes_bits{n}");
            let shift = format!("faber_bytes_shift{n}");
            let result = format!("faber_bytes_result{n}");
            let Some(decoded) = tensor_byte_decode(elem, &bits) else {
                return Err(not_yet(
                    "byte-list-to-tensor element outside the endian widths",
                ));
            };
            self.support.need(Helper::Trap);
            format!(
                "(__extension__ ({{ {c_type} *{data} = NULL; \
                 if ({count} > 0) {{ \
                 if ({count} > SIZE_MAX / sizeof *{data}) {{ faber_trap(\"tensor element count overflow\"); }} \
                 {data} = malloc((size_t){count} * sizeof *{data}); \
                 if ({data} == NULL) {{ faber_trap(\"out of memory\"); }} \
                 for (size_t {index} = 0; {index} < {count}; ++{index}) {{ \
                 uint64_t {bits} = 0; \
                 for (size_t {inner} = 0; {inner} < {width}; ++{inner}) {{ \
                 size_t {shift} = {endian_name} ? (size_t)({width} - 1 - {inner}) : {inner}; \
                 {bits} |= (uint64_t)({source})->items[{index} * {width} + {inner}] << ({shift} * 8); }} \
                 {data}[{index}] = ({c_type})({decoded}); }} }} \
                 faber_tensor_{marker} {result} = {calls}((int64_t){count}, {data}, {rank}, {shape_arg}); \
                 free({data}); {result}; }}))",
                source = value.text,
            )
        };
        let ok = if width == 1 {
            format!("(uint64_t){length} == (uint64_t){count}")
        } else {
            format!(
                "{length} % {width} == 0 && (uint64_t)({length} / {width}) == (uint64_t){count}"
            )
        };
        let head = format!(
            "{prelude}{shape_decl}const size_t {count} = faber_tensor_{marker}_shape_count({rank}, {shape_arg}); \
             const int64_t {length} = (int64_t)({source})->len; ",
            source = value.text,
        );
        let text = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Tensor(elem) {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!(
                    "(__extension__ ({{ {head} ({ok}) ? {build} : {}; }}))",
                    fallback.text
                )
            }
            None => {
                let payload = self.text_literal(
                    radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH,
                )?;
                let route = self
                    .fault_route_kind(&payload, radix_runtime_contract::trap::TrapKind::Conversion);
                format!("(__extension__ ({{ {head} if (!({ok})) {{ {route} }} {build}; }}))")
            }
        };
        Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
    }

    /// Construct a zero-initialized tensor with the resolved shape of its expression type.
    /// Axes backed by unsupported runtime origins remain named refusals.
    pub(crate) fn empty_tensor(
        &mut self,
        expr: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        if matches!(elem, TensorElem::Class(_)) {
            return Err(not_yet("empty tensor of fixed-layout genus elements"));
        }
        let Some(type_id) = expr.ty else {
            return Err(unsupported("tensor empty value without a resolved type"));
        };
        let Some(shape_id) = tensor_shape_id(self.types, type_id) else {
            return Err(not_yet("tensor empty value without a tensor type"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet("tensor empty value with a non-tuple shape"));
        };
        let mut dimensions = String::new();
        for axis in axes {
            let dimension = self.extent_text(*axis)?;
            write!(
                dimensions,
                "{}{dimension}",
                if dimensions.is_empty() { "" } else { ", " }
            )
            .ok();
        }
        self.support.need(Helper::Tensor(elem.family()));
        let shape = if axes.is_empty() {
            "NULL".to_owned()
        } else {
            format!("(int64_t[]){{{dimensions}}}")
        };
        Ok(Operand::new(
            format!(
                "faber_tensor_{}_empty_shape({}, {shape})",
                elem.marker(),
                axes.len()
            ),
            Value::Tensor(elem),
        ))
    }

    /// Lower the synthesized `vacua.crea(fill, extents)` tensor initializer. The claimed
    /// C carrier shape may contain resolved run-time values; the shape guard checks those
    /// values before allocation.
    fn tensor_construct(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        if matches!(elem, TensorElem::Class(_)) {
            return Err(not_yet("filled tensor of fixed-layout genus elements"));
        }
        let Some(type_id) = receiver.ty else {
            return Err(unsupported("tensor crea without a resolved result type"));
        };
        let Some(shape_id) = tensor_shape_id(self.types, type_id) else {
            return Err(not_yet("tensor crea without a tensor result type"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet("tensor crea with a non-tuple shape"));
        };
        let mut dimensions = Vec::with_capacity(axes.len());
        for axis in axes {
            dimensions.push(self.extent_text(*axis)?);
        }
        let fill = self.tensor_element(&args[0].expr, elem)?;
        let coordinates = self.tensor_coordinates(&args[1].expr)?;
        let (prelude, fill, rank, indices, effect) = match coordinates {
            TensorCoordinates::Tuple(mut coordinates) => {
                let mut operands = Vec::with_capacity(1 + coordinates.len());
                operands.push(fill);
                operands.append(&mut coordinates);
                let prelude = self.sequence(&mut operands)?;
                let fill = operands.remove(0);
                let rank = operands.len().to_string();
                let indices = if operands.is_empty() {
                    "NULL".to_owned()
                } else {
                    format!(
                        "(int64_t[]){{{}}}",
                        operands
                            .iter()
                            .map(|operand| operand.text.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                let effect = fill.effect || operands.iter().any(|operand| operand.effect);
                (prelude, fill.text, rank, indices, effect)
            }
            TensorCoordinates::List(coordinates) => {
                let mut operands = [fill, coordinates];
                let prelude = self.sequence(&mut operands)?;
                let [fill, coordinates] = operands;
                if coordinates.value != Value::List(Elem::Int) {
                    return Err(unsupported("tensor extents that are not an integer list"));
                }
                let rank = format!("({})->len", coordinates.text);
                let indices = format!("({})->items", coordinates.text);
                let effect = fill.effect || coordinates.effect;
                (prelude, fill.text, rank, indices, effect)
            }
        };
        let mismatches = dimensions
            .iter()
            .enumerate()
            .map(|(axis, dimension)| format!("({indices})[{axis}] != ({dimension})"))
            .collect::<Vec<_>>();
        let guard = std::iter::once(format!("({rank}) != {}", dimensions.len()))
            .chain(mismatches)
            .collect::<Vec<_>>()
            .join(" || ");
        self.support.need(Helper::Tensor(elem.family()));
        self.support.need(Helper::Trap);
        let shape = if dimensions.is_empty() {
            "NULL".to_owned()
        } else {
            format!("(int64_t[]){{{}}}", dimensions.join(", "))
        };
        let text = format!(
            "(__extension__ ({{ {prelude}if ({guard}) {trap}; \
             faber_tensor_{}_filled_shape({}, {shape}, {fill}); }}))",
            elem.marker(),
            dimensions.len(),
            trap = crate::trap::c_trap_lit(
                "tensor create invalid shape",
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            ),
        );
        Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
    }

    /// Lower the catalogued count, shape, `accipe`, `ponde`, `reple`, flatten, and rank-two transpose methods.
    /// Elementwise float math and integer absolute value are supported; the whole-tensor
    /// reductions `summa`, `mean`, `norm`, and extrema lower through per-family helpers.
    /// Extrema compare integers exactly and return none unless a cell is present; the checker
    /// selects a scalar result only for a statically non-empty shape.
    /// Reshape shares storage via a checked view; materialize copies logical cells.
    /// Axis-zero slice also creates a shared, strided view.
    pub(crate) fn tensor_method(
        &mut self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[HirCallArg],
        elem: TensorElem,
        result_dropped: bool,
        result_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "tensor method without a resolved receiver type",
            ));
        };
        let name = self.names.resolve_symbol(method);
        let name = name.strip_prefix("__faber_glyph_round:").unwrap_or(name);
        if name == "crea" && args.len() == 2 && matches!(receiver.kind, HirExpressionKind::Empty) {
            return self.tensor_construct(receiver, args, elem);
        }
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, name, args.len())
        else {
            return Err(not_yet("tensor method"));
        };
        if matches!(
            entry.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::TensorTranspose)
        ) && tensor_shape_rank(self.types, receiver_ty) != Some(2)
        {
            return Err(not_yet("tensor transpose outside the C rank-two subset"));
        }
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked tensor method argument"));
        }
        let tensor = self.expr(receiver)?;
        if tensor.value != Value::Tensor(elem) {
            return Err(unsupported("tensor receiver element family mismatch"));
        }
        self.support.need(Helper::Tensor(elem.family()));
        match entry.mir_kind {
            IntrinsicMirKind::Collection(MirCollectionOp::Length) => Ok(Operand::new(
                format!("faber_tensor_{}_length({})", elem.marker(), tensor.text),
                Value::Int,
            )
            .with_effect(tensor.effect)),
            // `rank`: the number of axes, read from the carrier's stored rank so
            // a run-time rank stays correct.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorRank) => Ok(Operand::new(
                format!("faber_tensor_{}_rank({})", elem.marker(), tensor.text),
                Value::Int,
            )
            .with_effect(tensor.effect)),
            IntrinsicMirKind::Collection(MirCollectionOp::TensorGet) => {
                if !entry.failable || args.len() != 1 {
                    return Err(not_yet(
                        "tensor accipe signature outside the C carrier subset",
                    ));
                }
                self.tensor_method_get(tensor, &args[0].expr, elem)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorSet) => {
                if !entry.failable || args.len() != 2 {
                    return Err(not_yet(
                        "tensor ponde signature outside the C carrier subset",
                    ));
                }
                self.tensor_method_set(tensor, &args[0].expr, &args[1].expr, elem)
            }
            // WHY: the intrinsic's value result is a fresh tensor, while its
            // dropped statement form mutates the receiver's shared storage.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorFill) if args.len() == 1 => {
                let fill = self.tensor_element(&args[0].expr, elem)?;
                let mut operands = vec![tensor, fill];
                let prelude = self.sequence(&mut operands)?;
                let tensor = operands.remove(0);
                let fill = operands.remove(0);
                let effect = tensor.effect || fill.effect;
                let tensor_text = tensor.text;
                let fill_text = fill.text;
                let marker = elem.marker();
                let source = format!("faber_t{}", self.temps);
                self.temps += 1;
                let value = format!("faber_t{}", self.temps);
                self.temps += 1;
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                if result_dropped {
                    let text = format!(
                        "(__extension__ ({{ {prelude} faber_tensor_{marker} {source} = ({tensor_text}); \
                         {} {value} = ({fill_text}); faber_tensor_{marker}_fill({source}, {value}); \
                         if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source}); }} \
                         (void)0; }}))",
                        elem.c_type()
                    );
                    Ok(Operand::new(text, Value::Void).with_effect(effect))
                } else {
                    let rank = format!("faber_n{}", self.temps);
                    self.temps += 1;
                    let shape = format!("faber_s{}", self.temps);
                    self.temps += 1;
                    let out = format!("faber_t{}", self.temps);
                    self.temps += 1;
                    let text = format!(
                        "(__extension__ ({{ {prelude} faber_tensor_{marker} {source} = ({tensor_text}); \
                         {} {value} = ({fill_text}); int64_t {rank} = faber_tensor_{marker}_rank({source}); \
                         const int64_t *{shape} = faber_tensor_{marker}_shape({source}); \
                         faber_tensor_{marker} {out} = faber_tensor_{marker}_filled_shape({rank}, {shape}, {value}); \
                         if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source}); }} \
                         {out}; }}))",
                        elem.c_type()
                    );
                    Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
                }
            }
            // The zero-argument type-directed reshape takes its extents from the
            // resolved result type, as the runner does, and shares storage.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorReshape) if args.is_empty() => {
                let Some(result_ty) = result_ty else {
                    return Err(unsupported(
                        "type-directed tensor reshape without a resolved result type",
                    ));
                };
                let Some(shape_id) = tensor_shape_id(self.types, result_ty) else {
                    return Err(not_yet(
                        "type-directed tensor reshape without a tensor result shape",
                    ));
                };
                let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
                    return Err(not_yet(
                        "type-directed tensor reshape with a non-tuple result shape",
                    ));
                };
                let mut dimensions = Vec::with_capacity(axes.len());
                for axis in axes {
                    dimensions.push(self.extent_text(*axis)?);
                }
                let rank = dimensions.len().to_string();
                let shape = if dimensions.is_empty() {
                    "NULL".to_owned()
                } else {
                    format!("(int64_t[]){{{}}}", dimensions.join(", "))
                };
                let effect = tensor.effect;
                self.tensor_reshape_view(
                    receiver,
                    tensor,
                    elem,
                    result_dropped,
                    "",
                    &rank,
                    &shape,
                    effect,
                )
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorReshape) if args.len() == 1 => {
                let shape = self.expr(&args[0].expr)?;
                if shape.value != Value::List(Elem::Int) {
                    return Err(unsupported("tensor extents that are not an integer list"));
                }
                let dims = format!("faber_t{}", self.temps);
                self.temps += 1;
                let prelude = format!("faber_list_i64 *{dims} = ({}); ", shape.text);
                let rank = format!("{dims}->len");
                let items = format!("{dims}->items");
                let effect = tensor.effect || shape.effect;
                self.tensor_reshape_view(
                    receiver,
                    tensor,
                    elem,
                    result_dropped,
                    &prelude,
                    &rank,
                    &items,
                    effect,
                )
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorReshape) => Err(not_yet(
                "tensor reshape signature outside the C carrier subset",
            )),
            IntrinsicMirKind::Collection(MirCollectionOp::TensorSlice)
                if (2..=3).contains(&args.len()) =>
            {
                let mut bounds = Vec::new();
                for arg in args {
                    let value = self.expr(&arg.expr)?;
                    if value.value == Value::Exact {
                        return Err(not_yet("tensor slice wide integer bounds"));
                    }
                    if value.value != Value::Int {
                        return Err(unsupported("tensor slice bound that is not an integer"));
                    }
                    bounds.push(value);
                }
                self.support.need(Helper::Join);
                self.support.need(Helper::IntText);
                let marker = elem.marker();
                let source = format!("faber_t{}", self.temps);
                self.temps += 1;
                let start = format!("faber_w{}", self.temps);
                self.temps += 1;
                let end = format!("faber_w{}", self.temps);
                self.temps += 1;
                let step = format!("faber_w{}", self.temps);
                self.temps += 1;
                let len = format!("faber_w{}", self.temps);
                self.temps += 1;
                let out = format!("faber_t{}", self.temps);
                self.temps += 1;
                let opening = self.text_literal("slice_out_of_range ")?;
                let space = self.text_literal(" ")?;
                let payload = format!(
                    "faber_join(faber_a, 6, {opening}, faber_int_text(faber_a, {start}), {space}, faber_int_text(faber_a, {end}), {space}, faber_int_text(faber_a, {len}))"
                );
                let route = self.fault_route(&payload);
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                let finish = if result_dropped {
                    format!("faber_tensor_{marker}_release(&{out}); (void)0;")
                } else {
                    format!("{out};")
                };
                let step_expr = bounds.get(2).map_or("1", |v| v.text.as_str());
                let negative_step = "expected non-negative integer index";
                let text = format!(
                    "(__extension__ ({{ faber_tensor_{marker} {source} = ({}); \
                     int64_t {start} = (int64_t)({}); int64_t {end} = (int64_t)({}); \
                     int64_t {step} = (int64_t)({step_expr}); \
                     if ({source}.storage == NULL) faber_trap(\"tensor slice missing storage\"); \
                     if ({step} < 0) faber_trap(\"{negative_step}\"); \
                     if ({step} == 0) faber_trap(\"tensor slice step must be positive\"); \
                     int64_t {len} = {source}.storage->rank == 0 ? 0 : {source}.storage->shape[0]; \
                     faber_tensor_{marker} {out} = {{ NULL }}; \
                     if (!({start} >= 0 && {start} <= {end} && {end} <= {len})) {{ \
                         if ({release}u) faber_tensor_{marker}_release(&{source}); {route} \
                     }} else {{ \
                         if ({source}.storage->rank == 0) faber_trap(\"tensor slice requires rank at least one\"); \
                         {out} = faber_tensor_{marker}_slice_view({source}, (size_t){start}, (size_t){end}, (size_t){step}); \
                         if ({release}u) faber_tensor_{marker}_release(&{source}); \
                     }} {finish} }}))",
                    tensor.text, bounds[0].text, bounds[1].text
                );
                Ok(Operand::new(
                    text,
                    if result_dropped {
                        Value::Void
                    } else {
                        Value::Tensor(elem)
                    },
                )
                .with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorSlice) => Err(not_yet(
                "tensor slice signature outside the C carrier subset",
            )),
            IntrinsicMirKind::Collection(MirCollectionOp::TensorMaterialize) if args.is_empty() => {
                let marker = elem.marker();
                let source = format!("faber_t{}", self.temps);
                self.temps += 1;
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                self.support.need(Helper::Trap);
                if result_dropped {
                    return Ok(Operand::new(
                        format!(
                            "(__extension__ ({{ faber_tensor_{marker} {source} = ({}); \
                             if ({source}.storage == NULL) faber_trap(\"tensor materialize missing storage\"); \
                             if ({release}u) {{ faber_tensor_{marker}_release(&{source}); }} (void)0; }}))",
                            tensor.text
                        ),
                        Value::Void,
                    ).with_effect(tensor.effect));
                }
                let out = format!("faber_t{}", self.temps);
                self.temps += 1;
                let text = format!(
                    "(__extension__ ({{ faber_tensor_{marker} {source} = ({}); \
                     if ({source}.storage == NULL) faber_trap(\"tensor materialize missing storage\"); \
                     faber_tensor_{marker} {out} = faber_tensor_{marker}_copy({source}); \
                     if ({release}u) {{ faber_tensor_{marker}_release(&{source}); }} {out}; }}))",
                    tensor.text
                );
                Ok(Operand::new(text, Value::Tensor(elem)).with_effect(tensor.effect))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorTranspose) if args.is_empty() => {
                self.support.need(Helper::TensorTranspose(elem.family()));
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                Ok(Operand::new(
                    format!(
                        "faber_tensor_{}_transpose({}, {release}u)",
                        elem.marker(),
                        tensor.text
                    ),
                    Value::Tensor(elem),
                )
                .with_effect(tensor.effect))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::TensorMath(function))
                if args.is_empty() =>
            {
                if !matches!(elem, TensorElem::Float | TensorElem::Float32) {
                    if function != radix_types::MirMathFunction::Abs {
                        return Err(not_yet("tensor math on non-float elements"));
                    }
                    let output = match elem {
                        TensorElem::Int => TensorElem::Sized(IntWidth::U64),
                        TensorElem::Sized(IntWidth::I8) => TensorElem::Sized(IntWidth::U8),
                        TensorElem::Sized(IntWidth::I16) => TensorElem::Sized(IntWidth::U16),
                        TensorElem::Sized(IntWidth::I32) => TensorElem::Sized(IntWidth::U32),
                        TensorElem::Sized(
                            IntWidth::U8 | IntWidth::U16 | IntWidth::U32 | IntWidth::U64,
                        ) => elem,
                        _ => return Err(not_yet("tensor integer abs element family")),
                    };
                    if !result_ty
                        .and_then(|ty| classify(self.types, ty).ok())
                        .is_some_and(|ty| ty == Ty::Tensor(output))
                    {
                        return Err(not_yet(
                            "tensor integer abs result type outside unsigned carrier",
                        ));
                    }
                    self.support.need(Helper::Tensor(output.family()));
                    self.support
                        .need(Helper::TensorAbsInt(elem.family(), output.family()));
                    let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                    return Ok(Operand::new(
                        format!(
                            "faber_tensor_{}_math_abs_int({}, {release}u)",
                            elem.marker(),
                            tensor.text
                        ),
                        Value::Tensor(output),
                    )
                    .with_effect(tensor.effect));
                }
                if function == radix_types::MirMathFunction::Rsqrt {
                    return Err(not_yet("tensor rsqrt element family"));
                }
                if function == radix_types::MirMathFunction::Sign {
                    return Err(not_yet("tensor signum element family"));
                }
                if function == radix_types::MirMathFunction::Round {
                    return Err(not_yet("tensor round element family"));
                }
                let name = crate::float::libm_name(function)
                    .ok_or_else(|| not_yet("tensor math element family"))?;
                self.support.need(Helper::TensorMath(elem.family(), name));
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                Ok(Operand::new(
                    format!(
                        "faber_tensor_{}_math_{name}({}, {release}u)",
                        elem.marker(),
                        tensor.text
                    ),
                    Value::Tensor(elem),
                )
                .with_effect(tensor.effect))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Sum) if args.is_empty() => {
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                match elem {
                    // Float families sum through the exact binary64 accumulator and round
                    // once at the destination, binary32 widening exactly on the way in.
                    TensorElem::Float | TensorElem::Float32 => {
                        self.support.need(Helper::TensorSum(elem.family()));
                        Ok(Operand::new(
                            format!(
                                "faber_tensor_{}_sum({}, {release}u)",
                                elem.marker(),
                                tensor.text
                            ),
                            Value::Float,
                        )
                        .with_effect(tensor.effect))
                    }
                    // Integer families mirror the list sums: the exact shared-window
                    // accumulator checks each addition, and the store applies the width.
                    TensorElem::Int | TensorElem::Sized(_) | TensorElem::Modular(_) => {
                        self.support.need(Helper::Types);
                        self.support.need(Helper::Add);
                        self.support.need(Helper::TensorExactSum(elem.family()));
                        Ok(Operand::new(
                            format!(
                                "faber_tensor_{}_exact_sum({}, {release}u)",
                                elem.marker(),
                                tensor.text
                            ),
                            Value::Exact,
                        )
                        .with_effect(tensor.effect))
                    }
                    _ => Err(not_yet("tensor sum outside the numeric element families")),
                }
            }
            // The mean accumulates in binary64 and divides by the logical count,
            // so an empty tensor yields NaN, as the runner does. The checker
            // already picks the float result width from the element.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorMean) if args.is_empty() => {
                if !matches!(
                    elem,
                    TensorElem::Float
                        | TensorElem::Float32
                        | TensorElem::Int
                        | TensorElem::Sized(_)
                ) {
                    return Err(not_yet("tensor media outside the numeric element families"));
                }
                self.support.need(Helper::TensorMean(elem.family()));
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                Ok(Operand::new(
                    format!(
                        "faber_tensor_{}_media({}, {release}u)",
                        elem.marker(),
                        tensor.text
                    ),
                    Value::Float,
                )
                .with_effect(tensor.effect))
            }
            // Extrema return an optional unless the checker proved the shape non-empty.
            // Integer folds compare the native cell type exactly; floats retain fmax/fmin.
            IntrinsicMirKind::Collection(
                op @ (MirCollectionOp::TensorMax | MirCollectionOp::TensorMin),
            ) if args.is_empty() => {
                let direction = if matches!(op, MirCollectionOp::TensorMax) {
                    "max"
                } else {
                    "min"
                };
                let result = result_ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                    .ok_or_else(|| unsupported("tensor extremum without a result type"))?;
                let optional = matches!(result, Ty::Opt(_));
                let integer = matches!(
                    elem,
                    TensorElem::Int | TensorElem::Sized(_) | TensorElem::Modular(_)
                );
                if integer {
                    self.support
                        .need(Helper::TensorIntegerExtremum(elem.family(), direction));
                } else if matches!(elem, TensorElem::Float | TensorElem::Float32) {
                    self.support
                        .need(Helper::TensorExtremum(elem.family(), direction));
                } else {
                    return Err(not_yet(
                        "whole-tensor extrema outside the numeric element families",
                    ));
                }
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                let suffix = if optional { "_opt" } else { "" };
                let call = format!(
                    "faber_tensor_{}_{direction}{suffix}({}, {release}u)",
                    elem.marker(),
                    tensor.text
                );
                let (text, class) = match result {
                    Ty::Opt(
                        inner @ (Inner::Float
                        | Inner::Float32
                        | Inner::Int
                        | Inner::Sized(_)
                        | Inner::Modular(_)),
                    ) => {
                        self.need_class(Ty::Opt(inner));
                        (call, Value::Opt(inner))
                    }
                    Ty::Float32 => (format!("(float){call}"), Value::Float32),
                    Ty::Float => (call, Value::Float),
                    // The plain helper returns the native cell type (`int8_t` … `uint64_t`);
                    // widen it to the value carrier that arithmetic and `print` take,
                    // as a sized element read does.
                    Ty::Int | Ty::Sized(_) | Ty::Modular(_) => {
                        if matches!(
                            elem,
                            TensorElem::Sized(IntWidth::U64) | TensorElem::Modular(IntWidth::U64)
                        ) {
                            (format!("((faber_i128){call})"), Value::Exact)
                        } else {
                            (format!("((int64_t){call})"), Value::Int)
                        }
                    }
                    _ => {
                        return Err(not_yet(
                            "tensor extremum result outside supported scalar classes",
                        ));
                    }
                };
                Ok(Operand::new(text, class).with_effect(tensor.effect))
            }
            // The norm squares into binary64 and takes one square root; integer
            // elements truncate the result in-expression, as the runner does.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorNorm) if args.is_empty() => {
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                let (text, class) = reduction_carrier(
                    elem,
                    format!(
                        "faber_tensor_{}_norm({}, {release}u)",
                        elem.marker(),
                        tensor.text
                    ),
                )?;
                self.support.need(Helper::TensorNorm(elem.family()));
                Ok(Operand::new(text, class).with_effect(tensor.effect))
            }
            // `magnitudines`/`shape`: a fresh `list<int>` of the live extents, read
            // from the carrier's rank and shape so run-time extents stay correct.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorShape) if args.is_empty() => {
                self.support
                    .need(Helper::List(Elem::Int, crate::helpers::ListOp::New));
                self.support
                    .need(Helper::List(Elem::Int, crate::helpers::ListOp::Push));
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                let source = format!("faber_t{}", self.temps);
                self.temps += 1;
                let out = format!("faber_t{}", self.temps);
                self.temps += 1;
                let rank = format!("faber_n{}", self.temps);
                self.temps += 1;
                let index = format!("faber_i{}", self.temps);
                self.temps += 1;
                let extents = format!("faber_s{}", self.temps);
                self.temps += 1;
                let marker = elem.marker();
                let expr = tensor.text.clone();
                let text = format!(
                    "(__extension__ ({{ faber_tensor_{marker} {source} = ({expr}); \
                     int64_t {rank} = faber_tensor_{marker}_rank({source}); \
                     const int64_t *{extents} = faber_tensor_{marker}_shape({source}); \
                     faber_list_i64 *{out} = faber_list_i64_new(faber_a, {rank}); \
                     for (int64_t {index} = 0; {index} < {rank}; {index}++) {{ \
                     faber_list_i64_push(faber_a, {out}, {extents}[{index}]); }} \
                     if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source}); }} \
                     {out}; }}))"
                );
                Ok(Operand::new(text, Value::List(Elem::Int)).with_effect(tensor.effect))
            }
            // `planata`/`flatten` gathers cells in logical row-major order.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorFlatten) if args.is_empty() => {
                let list_elem = match elem {
                    TensorElem::Bool => Elem::Bool,
                    TensorElem::Int => Elem::Int,
                    TensorElem::Float => Elem::Float,
                    TensorElem::Float32 => Elem::Float32,
                    TensorElem::Sized(width) => Elem::Sized(width),
                    TensorElem::Modular(width) => Elem::Modular(width),
                    TensorElem::Bits(width) => Elem::Bits(width),
                    TensorElem::Opt => Elem::OptionalInt,
                    TensorElem::Class(id) => Elem::Class(radix_hir::DefId(id)),
                };
                let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
                self.tensor_flat_list(&tensor, elem, list_elem, release)
            }
            _ => Err(not_yet("tensor method outside the C carrier subset")),
        }
    }

    /// Build a storage-sharing reshape view over `tensor`.
    ///
    /// `prelude` binds any shape expression evaluated once before the call;
    /// `rank` and `shape` address that bound value (or a compound literal).
    #[allow(clippy::too_many_arguments)]
    fn tensor_reshape_view(
        &mut self,
        receiver: &HirExpression,
        tensor: Operand,
        elem: TensorElem,
        result_dropped: bool,
        prelude: &str,
        rank: &str,
        shape: &str,
        effect: bool,
    ) -> Result<Operand, CodegenError> {
        let marker = elem.marker();
        let source = format!("faber_t{}", self.temps);
        self.temps += 1;
        let out = format!("faber_t{}", self.temps);
        self.temps += 1;
        let release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
        let finish = if result_dropped {
            format!("faber_tensor_{marker}_release(&{out}); (void)0;")
        } else {
            format!("{out};")
        };
        Ok(Operand::new(
            format!(
                "(__extension__ ({{ faber_tensor_{marker} {source} = ({}); \
                 {prelude}faber_tensor_{marker} {out} = faber_tensor_{marker}_reshape_view(\
                     {source}, {rank}, {shape}); \
                 if ({release}u) faber_tensor_{marker}_release(&{source}); {finish} }}))",
                tensor.text
            ),
            if result_dropped {
                Value::Void
            } else {
                Value::Tensor(elem)
            },
        )
        .with_effect(effect))
    }

    /// Copy a tensor's flat row-major cells into a new list of the same element
    /// family, releasing the source when the caller owns it. Used by rank-one
    /// display, which prints the same flat list the runner does.
    fn tensor_flat_list(
        &mut self,
        tensor: &Operand,
        elem: TensorElem,
        list_elem: Elem,
        release: u8,
    ) -> Result<Operand, CodegenError> {
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::New));
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::Push));
        let source = format!("faber_t{}", self.temps);
        self.temps += 1;
        let out = format!("faber_t{}", self.temps);
        self.temps += 1;
        let length = format!("faber_n{}", self.temps);
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        let marker = elem.marker();
        let suffix = self.elem_suffix(list_elem)?;
        let expr = tensor.text.clone();
        let text = format!(
            "(__extension__ ({{ faber_tensor_{marker} {source} = ({expr}); \
             int64_t {length} = faber_tensor_{marker}_length({source}); \
             faber_list_{suffix} *{out} = faber_list_{suffix}_new(faber_a, {length}); \
             for (int64_t {index} = 0; {index} < {length}; {index}++) {{ \
             faber_list_{suffix}_push(faber_a, {out}, faber_tensor_{marker}_flat_at({source}, {index})); }} \
             if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source}); }} \
             {out}; }}))"
        );
        Ok(Operand::new(text, Value::List(list_elem)).with_effect(tensor.effect))
    }

    /// Lower a grouped tensor reduction over coordinate or indexed keys.
    ///
    /// The emitter generates one loop per source axis over the carrier's run-time
    /// shape, binds each coordinate as an integer C local, and folds every element
    /// into the output cell its group keys address. The term is the element itself,
    /// or `body` with `binding` bound to it, through the ordinary expression
    /// emitter. Sum starts every cell at zero and folds integers through the
    /// checked exact helper before the cell's store rule; max/min start from the
    /// analyzed identity, seed from the bucket's first element, then use the
    /// runner's number-beats-NaN fold.
    ///
    /// # Errors
    /// Rejects by name: operators outside sum/count/max/min, a missing or non-tensor
    /// result type, boolean or optional cells, sources outside tensor storage,
    /// non-coordinate extremum keys, group ranks without a matching result shape,
    /// and term classes outside the output cell. Indexed sum/count keys require
    /// expressible result extents and are checked against them at runtime.
    pub(crate) fn tensor_axis_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            ..
        } = &expression.kind
        else {
            return Err(not_yet("tensor axis reduction outside its reduction"));
        };
        let extremum = matches!(
            op,
            radix_hir::HirReductionOp::Max | radix_hir::HirReductionOp::Min
        );
        if !matches!(
            op,
            radix_hir::HirReductionOp::Sum
                | radix_hir::HirReductionOp::Max
                | radix_hir::HirReductionOp::Min
                | radix_hir::HirReductionOp::Count
        ) || coordinates.is_empty()
            || filum.is_some()
        {
            return Err(not_yet(
                "tensor axis reduction outside the C grouped subset",
            ));
        }
        let Some(group) = group else {
            return Err(not_yet("tensor axis reduction without a group key"));
        };
        if let HirExpressionKind::Array(elements) = &group.kind
            && elements
                .iter()
                .any(|element| !matches!(element, HirArrayElement::Expr(_)))
        {
            return Err(not_yet("tensor axis reduction spread or inferred key"));
        }
        let mut kept = axis_key_positions(group, coordinates).ok();
        if kept.is_none() && extremum {
            return Err(not_yet("tensor axis extremum with non-coordinate keys"));
        }
        let keys = radix_hir::reduction_group_keys(group);
        let Some(type_id) = expression.ty else {
            return Err(unsupported("tensor axis reduction without a result type"));
        };
        let Ty::Tensor(out_elem) = classify(self.type_view(), type_id)? else {
            return Err(not_yet("tensor axis reduction result outside a tensor"));
        };
        if out_elem == TensorElem::Bool {
            return Err(not_yet("boolean tensor axis reduction cell"));
        }
        if tensor_shape_rank(self.types, type_id) != Some(keys.len()) {
            return Err(not_yet(
                "tensor axis reduction group without a matching result shape",
            ));
        }
        // A declared result shape can contain empty buckets or be smaller than
        // the source axes. Use it, with checked keys, whenever it is available.
        // Inferred axis-sugar shapes still follow the source carrier at runtime.
        if !extremum
            && tensor_shape_id(self.types, type_id).is_some_and(|shape| {
                matches!(self.types.get_index(shape), IndexExpr::Tuple(axes)
                    if axes.iter().all(|axis| self.extent_text(*axis).is_ok()))
            })
        {
            kept = None;
        }
        let mut tensor = self.expr(source)?;
        let Value::Tensor(src_elem) = tensor.value else {
            return Err(unsupported(
                "tensor axis reduction source outside tensor storage",
            ));
        };
        if src_elem == TensorElem::Bool && *op != radix_hir::HirReductionOp::Count {
            return Err(not_yet("boolean tensor axis reduction source"));
        }
        let identity = match (extremum, identity) {
            (true, Some(identity)) => {
                let mut operand = self.tensor_element(identity, out_elem)?;
                let prelude = self.bind(&mut operand)?;
                Some((prelude, operand.text))
            }
            (true, None) => {
                return Err(not_yet("tensor axis extremum without an identity"));
            }
            (false, _) => None,
        };
        // The term: the element itself, or a body whose binder reads it. The
        // semantic expansion carries a binding exactly when the authored mean
        // or count needs one, so an unmatched pair stays a named refusal.
        let term = match (binding, body) {
            (None, None) => None,
            (Some((binding_id, binding_name)), Some(term_body)) => {
                let term = match (term_body.statements.as_slice(), term_body.expr.as_deref()) {
                    ([], Some(term)) => term,
                    ([statement], None) => match &statement.kind {
                        radix_hir::HirStatementKind::Return(Some(term)) => term,
                        _ => return Err(not_yet("tensor axis term outside a single return")),
                    },
                    _ => return Err(not_yet("tensor axis term outside a single return")),
                };
                let Some(kind) = self.names.binding_kind(*binding_id) else {
                    return Err(unsupported(
                        "axis binder the name catalog does not classify",
                    ));
                };
                let raw = self.names.resolve_symbol(*binding_name);
                let name = self.scope.claim(&prefixed_binding_name(kind, raw));
                Some((name, *binding_id, term))
            }
            _ => return Err(not_yet("tensor axis reduction binding without a body")),
        };
        self.support.need(Helper::Tensor(out_elem.family()));
        self.support.need(Helper::Tensor(src_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        self.support.need_ints();
        let prelude = self.bind(&mut tensor)?;
        let src = tensor.text.clone();
        let src_marker = src_elem.marker();
        let out_marker = out_elem.marker();
        let shape_at = |axis: usize| format!("faber_tensor_{src_marker}_shape({src})[{axis}]");
        // One integer local per source coordinate, claimed under the catalog's
        // binding spelling. Reduction coordinates are synthetic per-node names,
        // so claims never collide across sibling reductions.
        let mut counters = Vec::with_capacity(coordinates.len());
        for (def_id, name) in coordinates {
            let Some(kind) = self.names.binding_kind(*def_id) else {
                return Err(unsupported("coordinate the name catalog does not classify"));
            };
            let raw = self.names.resolve_symbol(*name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            self.locals.insert(
                *def_id,
                Local {
                    name: c_name.clone(),
                    ty: Ty::Int,
                    constant: None,
                },
            );
            counters.push(c_name);
        }
        let out = format!("faber_o{}", self.temps);
        self.temps += 1;
        let lin = format!("faber_s{}", self.temps);
        self.temps += 1;
        let cell = format!("faber_c{}", self.temps);
        self.temps += 1;
        let release = u8::from(is_fresh_tensor(source, self.names, self.types));
        let dimensions = if let Some(kept) = &kept {
            kept.iter().map(|&axis| shape_at(axis)).collect::<Vec<_>>()
        } else {
            let Some(shape_id) = tensor_shape_id(self.types, type_id) else {
                return Err(not_yet("grouped reduction without a result shape"));
            };
            let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
                return Err(not_yet("grouped reduction with a non-tuple shape"));
            };
            axes.iter()
                .map(|axis| self.extent_text(*axis))
                .collect::<Result<Vec<_>, _>>()?
        };
        let shape = if dimensions.is_empty() {
            "NULL".to_owned()
        } else {
            format!("(int64_t[]){{{}}}", dimensions.join(", "))
        };
        let mut text = format!("(__extension__ ({{ {prelude}");
        let declared = self.declare(Ty::Tensor(out_elem), &out, false)?;
        match &identity {
            Some((identity_prelude, identity)) => text.push_str(&format!(
                "{identity_prelude} {declared} = faber_tensor_{out_marker}_filled_shape({},{shape},{identity}); ",
                keys.len(),
            )),
            None => text.push_str(&format!(
                "{declared} = faber_tensor_{out_marker}_empty_shape({}, {shape}); ",
                keys.len(),
            )),
        }
        text.push_str(&format!("int64_t {lin} = 0; "));
        for (axis, counter) in counters.iter().enumerate() {
            text.push_str(&format!(
                "for (int64_t {counter} = 0; {counter} < {}; ++{counter}) ",
                shape_at(axis)
            ));
        }
        text.push_str("{ ");
        let element = format!("faber_tensor_{src_marker}_flat_at({src}, {lin})");
        if let Some(kept) = &kept {
            text.push_str(&cell_offset(&cell, kept, &counters, &shape_at));
        }
        let mut term_operand = if let Some((name, binding_id, term)) = &term {
            let binder = self.declare(src_elem.ty(), name, false)?;
            text.push_str(&format!("{binder} = {element}; "));
            let previous = self.locals.insert(
                *binding_id,
                Local {
                    name: name.clone(),
                    ty: src_elem.ty(),
                    constant: None,
                },
            );
            let lowered = self.expr(term);
            match previous {
                Some(previous) => self.locals.insert(*binding_id, previous),
                None => self.locals.remove(binding_id),
            };
            lowered?
        } else {
            Operand::new(element, Value::from(src_elem.ty()))
        };
        // Extrema compare a term more than once; evaluate it only once per cell.
        text.push_str(&self.bind(&mut term_operand)?);
        if kept.is_none() {
            text.push_str(&format!("int64_t {cell} = 0; "));
            for (axis, key) in keys.iter().enumerate() {
                let mut key = self.expr(key)?;
                if !key.is_integer() {
                    return Err(not_yet("grouped reduction key outside integer storage"));
                }
                text.push_str(&self.bind(&mut key)?);
                let extent = format!("faber_tensor_{out_marker}_shape({out})[{axis}]");
                text.push_str(&format!(
                    "if (((faber_i128)({key}) < 0) || ((faber_i128)({key}) >= (faber_i128)({extent}))) faber_trap(\"tensor set invalid index\"); {cell} = {cell} * ({extent}) + (int64_t)({key}); ",
                    key = key.text,
                ));
            }
        }
        let first_term = (0..coordinates.len())
            .filter(|axis| kept.as_ref().is_some_and(|kept| !kept.contains(axis)))
            .map(|axis| format!("{} == 0", counters[axis]))
            .collect::<Vec<_>>()
            .join(" && ");
        let first_term = if first_term.is_empty() {
            "true".to_owned()
        } else {
            first_term
        };
        let fold = self.axis_fold(
            op,
            out_elem,
            &term_operand,
            &cur_read(&out, &cell),
            &first_term,
        )?;
        text.push_str(&fold);
        text.push_str(&format!("{lin}++; "));
        text.push_str("} ");
        text.push_str(&format!(
            "if (({release}u) != 0u) {{ faber_tensor_{src_marker}_release(&{src}); }} {out}; }}))"
        ));
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(true))
    }

    /// Emit the fold of one term into the output cell: float sums add in the
    /// cell's width, integer sums go through the checked helper and the cell's
    /// store rule, integer extrema compare exactly, and float extrema follow the
    /// runner's number-beats-NaN combine. A term outside the output family stays
    /// a named refusal.
    fn axis_fold(
        &mut self,
        op: &radix_hir::HirReductionOp,
        out_elem: TensorElem,
        term: &Operand,
        cur: &str,
        first_term: &str,
    ) -> Result<String, CodegenError> {
        if *op == radix_hir::HirReductionOp::Count {
            if term.value != Value::Truth {
                return Err(not_yet("tensor axis count term that is not boolean"));
            }
            if !integer_tensor_elem(out_elem) {
                return Err(not_yet("tensor axis count with non-integer output"));
            }
            let sum = Operand::new(
                format!(
                    "faber_add((faber_i128)({cur}), (faber_i128)({}))",
                    term.text
                ),
                Value::Exact,
            );
            let stored = self.store_value(sum, out_elem.ty())?;
            return Ok(format!("{cur} = {}; ", stored.text));
        }
        let float_expect = match out_elem {
            TensorElem::Float => Some(Value::Float),
            TensorElem::Float32 => Some(Value::Float32),
            _ => None,
        };
        if let Some(expected) = float_expect {
            if term.value != expected {
                return Err(not_yet("tensor axis term outside the float output cell"));
            }
        } else if !term.is_integer() {
            return Err(not_yet("tensor axis term outside the integer output cell"));
        }
        let operator = match op {
            radix_hir::HirReductionOp::Max => ">",
            _ => "<",
        };
        Ok(match op {
            radix_hir::HirReductionOp::Sum if float_expect == Some(Value::Float) => {
                format!("{cur} = {cur} + ({}); ", term.text)
            }
            radix_hir::HirReductionOp::Sum => {
                if float_expect.is_some() {
                    format!(
                        "{cur} = (float)(((double){cur}) + ((double)({}))); ",
                        term.text
                    )
                } else {
                    let sum = Operand::new(
                        format!(
                            "faber_add((faber_i128)({cur}), (faber_i128)({}))",
                            term.text
                        ),
                        Value::Exact,
                    );
                    let stored = self.store_value(sum, out_elem.ty())?;
                    if stored.value != Value::from(out_elem.ty()) {
                        return Err(unsupported(
                            "tensor axis sum stored without an element check",
                        ));
                    }
                    format!("{cur} = {}; ", stored.text)
                }
            }
            _ if float_expect.is_some() => format!(
                "{cur} = (({first_term}) || (!isnan({}) && (isnan({cur}) || (({}) {operator} ({cur}))))) ? ({}) : ({cur}); ",
                term.text, term.text, term.text,
            ),
            _ => format!(
                "{cur} = ({})(((((faber_i128)({})) {operator} ((faber_i128)({cur}))) ? ({}) : ({cur}))); ",
                out_elem.c_type(),
                term.text,
                term.text,
            ),
        })
    }

    /// Lower `+ - ⊙ ⊘` between tensors, `⋅` matrix product, and a scalar lifted over a
    /// tensor with `+ - * /`. Integer tensors use the scalar range-rule per element.
    ///
    /// # Errors
    /// Rejects unsupported element classes, scalar operands, and operators.
    pub(crate) fn tensor_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        l: Operand,
        r: Operand,
        result_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        if let (Value::Tensor(a), Value::Tensor(b)) = (l.value, r.value) {
            if a == b
                && matches!(
                    op,
                    HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
                )
            {
                let effect = l.effect || r.effect;
                let left_release = u8::from(is_fresh_tensor(left, self.names, self.types));
                let right_release = u8::from(is_fresh_tensor(right, self.names, self.types));
                self.support.need(Helper::Tensor(a.family()));
                self.support.need_bool();
                let (mut l, mut r) = (l, r);
                let mut prelude = self.bind(&mut l)?;
                prelude.push_str(&self.bind(&mut r)?);
                let (lhs, rhs) = (l.text, r.text);
                let equal = format!("faber_eq{}", self.temps);
                let index = format!("faber_i{}", self.temps + 1);
                self.temps += 2;
                let marker = a.marker();
                let negate = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
                    "!"
                } else {
                    ""
                };
                let text = format!(
                    "(__extension__ ({{ {prelude} bool {equal} = {lhs}.storage != NULL && {rhs}.storage != NULL && faber_tensor_{marker}_rank({lhs}) == faber_tensor_{marker}_rank({rhs}) && (faber_tensor_{marker}_rank({lhs}) == 0 || memcmp(faber_tensor_{marker}_shape({lhs}), faber_tensor_{marker}_shape({rhs}), (size_t)faber_tensor_{marker}_rank({lhs}) * sizeof(int64_t)) == 0); if ({equal}) for (int64_t {index} = 0; {index} < faber_tensor_{marker}_length({lhs}); ++{index}) {equal} = {equal} && (faber_tensor_{marker}_flat_at({lhs}, {index}) == faber_tensor_{marker}_flat_at({rhs}, {index})); if ({left_release}u) faber_tensor_{marker}_release(&{lhs}); if ({right_release}u) faber_tensor_{marker}_release(&{rhs}); {negate}{equal}; }}))"
                );
                return Ok(Operand::new(text, Value::Truth).with_effect(effect));
            }
        }
        if matches!(op, HirBinOp::And | HirBinOp::Or)
            && matches!(l.value, Value::Tensor(TensorElem::Bool) | Value::Truth)
            && matches!(r.value, Value::Tensor(TensorElem::Bool) | Value::Truth)
            && (matches!(l.value, Value::Tensor(_)) || matches!(r.value, Value::Tensor(_)))
        {
            return self.tensor_integer_binary(op, left, right, l, r, result_ty);
        }
        if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) && (matches!(
            l.value,
            Value::Tensor(TensorElem::Float | TensorElem::Float32)
        ) || matches!(
            r.value,
            Value::Tensor(TensorElem::Float | TensorElem::Float32)
        )) {
            return self.tensor_integer_binary(op, left, right, l, r, result_ty);
        }
        if (matches!(l.value, Value::Tensor(elem) if integer_tensor_elem(elem))
            || matches!(r.value, Value::Tensor(elem) if integer_tensor_elem(elem)))
            && matches!(
                op,
                HirBinOp::Add
                    | HirBinOp::Sub
                    | HirBinOp::Mul
                    | HirBinOp::Div
                    | HirBinOp::Mod
                    | HirBinOp::TrueDiv
                    | HirBinOp::Hadamard
                    | HirBinOp::HadamardDiv
                    | HirBinOp::Lt
                    | HirBinOp::Gt
                    | HirBinOp::LtEq
                    | HirBinOp::GtEq
                    | HirBinOp::ApproxEq
                    | HirBinOp::ApproxNotEq
            )
        {
            return self.tensor_integer_binary(op, left, right, l, r, result_ty);
        }
        let effect = l.effect || r.effect;
        let float_family =
            |elem: TensorElem| matches!(elem, TensorElem::Float | TensorElem::Float32);
        let (elem, call, release) = match (l.value, r.value) {
            (Value::Tensor(a), Value::Tensor(b)) if a == b => {
                if !float_family(a) {
                    return Err(not_yet("tensor arithmetic outside float elements"));
                }
                let name = match op {
                    HirBinOp::Add => "add",
                    HirBinOp::Sub => "sub",
                    HirBinOp::Hadamard => "mul",
                    HirBinOp::HadamardDiv => "div",
                    HirBinOp::Dot => {
                        // TARGET: the C carrier's matrix product is rank-two by
                        // rank-two only; the runner also computes batched and
                        // vector-argument products, so those shapes are refused
                        // here by name rather than trapping at run.
                        let rank_of = |expr: &HirExpression| {
                            expr.ty.and_then(|ty| tensor_shape_rank(self.types, ty))
                        };
                        if rank_of(left) != Some(2) || rank_of(right) != Some(2) {
                            return Err(not_yet(
                                "tensor matrix product outside the C rank-two subset",
                            ));
                        }
                        "matmul"
                    }
                    _ => return Err(not_yet("tensor operator")),
                };
                let release = u8::from(is_fresh_tensor(left, self.names, self.types))
                    | (u8::from(is_fresh_tensor(right, self.names, self.types)) << 1);
                (a, format!("faber_tensor_{}_{name}", a.marker()), release)
            }
            (Value::Tensor(a), scalar) | (scalar, Value::Tensor(a)) => {
                let tensor_on_left = matches!(l.value, Value::Tensor(_));
                if !float_family(a) {
                    return Err(not_yet("tensor arithmetic outside float elements"));
                }
                let expected = if a == TensorElem::Float {
                    Value::Float
                } else {
                    Value::Float32
                };
                if scalar != expected {
                    return Err(not_yet(
                        "tensor lift of a scalar outside the element family",
                    ));
                }
                let name = match (op, tensor_on_left) {
                    (HirBinOp::Add, _) => "add",
                    (HirBinOp::Mul, _) => "mul",
                    (HirBinOp::Sub, true) => "sub",
                    (HirBinOp::Sub, false) => "rsub",
                    (HirBinOp::Div | HirBinOp::TrueDiv, true) => "div",
                    (HirBinOp::Div | HirBinOp::TrueDiv, false) => "rdiv",
                    _ => return Err(not_yet("tensor operator")),
                };
                let tensor_expr = if tensor_on_left { left } else { right };
                let release = u8::from(is_fresh_tensor(tensor_expr, self.names, self.types));
                (
                    a,
                    format!("faber_tensor_{}_lift_{name}", a.marker()),
                    release,
                )
            }
            _ => return Err(unsupported("tensor operator between mismatched operands")),
        };
        self.support.need(Helper::Tensor(elem.family()));
        self.support.need(Helper::TensorArith(elem.family()));
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        // The lift helper takes the tensor first and the scalar second in both orders.
        let (first, second) = if matches!(l.value, Value::Tensor(_)) {
            (l.text, r.text)
        } else {
            (r.text, l.text)
        };
        let text = wrap(&prelude, &format!("{call}({first}, {second}, {release}u)"));
        Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
    }

    fn tensor_integer_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        mut l: Operand,
        mut r: Operand,
        result_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let tensor_elem = |value: Value| match value {
            Value::Tensor(elem)
                if integer_tensor_elem(elem)
                    || matches!(
                        elem,
                        TensorElem::Bool | TensorElem::Float | TensorElem::Float32
                    ) =>
            {
                Some(elem)
            }
            _ => None,
        };
        let (Some(_), Some(result_ty)) = (
            tensor_elem(l.value).or_else(|| tensor_elem(r.value)),
            result_ty,
        ) else {
            return Err(not_yet(
                "integer tensor lift without an integer result type",
            ));
        };
        let Ty::Tensor(out_elem) = classify(self.types, result_ty)? else {
            return Err(unsupported("integer tensor lift result is not a tensor"));
        };
        let comparison = matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        );
        if !integer_tensor_elem(out_elem)
            && !(out_elem == TensorElem::Bool && comparison)
            && !(out_elem == TensorElem::Bool && matches!(op, HirBinOp::And | HirBinOp::Or))
            && !(op == HirBinOp::TrueDiv
                && matches!(out_elem, TensorElem::Float | TensorElem::Float32))
        {
            return Err(not_yet("integer tensor lift to an unsupported element"));
        }
        if !matches!(
            l.value,
            Value::Tensor(_)
                | Value::Int
                | Value::Exact
                | Value::Truth
                | Value::Float
                | Value::Float32
        ) || !matches!(
            r.value,
            Value::Tensor(_)
                | Value::Int
                | Value::Exact
                | Value::Truth
                | Value::Float
                | Value::Float32
        ) {
            return Err(not_yet("integer tensor lift with a non-integer scalar"));
        }
        let tensor_left = matches!(l.value, Value::Tensor(_));
        let tensor_right = matches!(r.value, Value::Tensor(_));
        let left_elem = tensor_elem(l.value);
        let right_elem = tensor_elem(r.value);
        if tensor_left && left_elem.is_none() || tensor_right && right_elem.is_none() {
            return Err(not_yet("integer tensor lift outside integer elements"));
        }
        let left_release = u8::from(is_fresh_tensor(left, self.names, self.types));
        let right_release = u8::from(is_fresh_tensor(right, self.names, self.types));
        let effect = l.effect || r.effect;
        let mut prelude = self.bind(&mut l)?;
        prelude.push_str(&self.bind(&mut r)?);
        let ltext = l.text.clone();
        let rtext = r.text.clone();
        let index = format!("faber_i{}", self.temps);
        let out = format!("faber_o{}", self.temps + 1);
        self.temps += 2;
        let src_name = if tensor_left { &ltext } else { &rtext };
        let left_read = left_elem.map_or_else(
            || ltext.clone(),
            |elem| {
                tensor_cell_operand(
                    elem,
                    &format!("faber_tensor_{}_flat_at({ltext}, {index})", elem.marker()),
                )
            },
        );
        let right_read = right_elem.map_or_else(
            || rtext.clone(),
            |elem| {
                tensor_cell_operand(
                    elem,
                    &format!("faber_tensor_{}_flat_at({rtext}, {index})", elem.marker()),
                )
            },
        );
        let left_value = left_elem.map_or(l.value, tensor_value_class);
        let right_value = right_elem.map_or(r.value, tensor_value_class);
        let left_operand = Operand::new(left_read, left_value);
        let right_operand = Operand::new(right_read, right_value);
        let scalar_op = match op {
            HirBinOp::Hadamard => HirBinOp::Mul,
            HirBinOp::HadamardDiv => HirBinOp::Div,
            other => other,
        };
        let value = if matches!(scalar_op, HirBinOp::And | HirBinOp::Or) {
            let glyph = if scalar_op == HirBinOp::And {
                "&&"
            } else {
                "||"
            };
            Operand::new(
                format!("({}) {glyph} ({})", left_operand.text, right_operand.text),
                Value::Truth,
            )
        } else if comparison && matches!(left_value, Value::Float | Value::Float32) {
            self.float_binary(scalar_op, left_operand, right_operand)?
        } else if comparison {
            self.comparison(scalar_op, left_operand, right_operand)?
        } else if scalar_op == HirBinOp::TrueDiv {
            self.float_binary(scalar_op, left_operand, right_operand)?
        } else {
            let modular_origin = matches!(left_elem, Some(TensorElem::Modular(_)))
                || matches!(right_elem, Some(TensorElem::Modular(_)))
                || matches!(out_elem, TensorElem::Modular(_))
                || (left_elem.is_none() && self.has_modular_origin(left))
                || (right_elem.is_none() && self.has_modular_origin(right));
            let wide = modular_origin
                && (matches!(scalar_op, HirBinOp::Div | HirBinOp::Mod)
                    || self.modular_mode == crate::expr::ModularMode::PreserveWide);
            self.arithmetic(scalar_op, left_operand, right_operand, wide)?
        };
        let stored = self.settle(value, out_elem.ty())?;
        if stored.value != Value::from(out_elem.ty()) {
            return Err(unsupported(
                "integer tensor lift cell stored without range check",
            ));
        }
        if let Some(elem) = left_elem {
            self.support.need(Helper::Tensor(elem.family()));
        }
        if let Some(elem) = right_elem {
            self.support.need(Helper::Tensor(elem.family()));
        }
        self.support.need(Helper::Tensor(out_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        let payload = self.text_literal("tensor arithmetic shape mismatch")?;
        let route = self.fault_route(&payload);
        let shape_guard = if tensor_left && tensor_right {
            format!(
                "{ltext}.storage == NULL || {rtext}.storage == NULL || {ltext}.storage->rank != {rtext}.storage->rank || ({ltext}.storage->rank > 0 && memcmp({ltext}.storage->shape, {rtext}.storage->shape, (size_t){ltext}.storage->rank * sizeof(int64_t)) != 0)"
            )
        } else {
            let tensor_name = if tensor_left { &ltext } else { &rtext };
            format!("{tensor_name}.storage == NULL")
        };
        let tensor_release = match (left_elem, right_elem) {
            (Some(left_elem), Some(right_elem)) if tensor_left && tensor_right => format!(
                "if ({left_release}u) faber_tensor_{}_release(&{ltext}); if ({right_release}u) faber_tensor_{}_release(&{rtext});",
                left_elem.marker(),
                right_elem.marker()
            ),
            (Some(left_elem), _) if tensor_left => format!(
                "if ({left_release}u) faber_tensor_{}_release(&{ltext});",
                left_elem.marker()
            ),
            (_, Some(right_elem)) if tensor_right => format!(
                "if ({right_release}u) faber_tensor_{}_release(&{rtext});",
                right_elem.marker()
            ),
            _ => return Err(unsupported("integer tensor lift release carrier mismatch")),
        };
        let out_marker = out_elem.marker();
        let text = format!(
            "(__extension__ ({{ {prelude} if ({shape_guard}) {{ {route} }} faber_tensor_{out_marker} {out} = faber_tensor_{out_marker}_filled_shape({src_name}.storage->rank, {src_name}.storage->shape, ({out_c_type})0); for (size_t {index} = 0; {index} < {src_name}.storage->data_length; ++{index}) {{ {out}.storage->data[{index}] = {stored_text}; }} {tensor_release} {out}; }}))",
            out_c_type = out_elem.c_type(),
            stored_text = stored.text,
        );
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(effect))
    }

    /// Lower a select conditional whose condition is a boolean tensor mask.
    ///
    /// The mask and both branch values bind in the prelude, so both sides
    /// evaluate exactly once even though the per-cell `?:` selects one cell
    /// value per index. A tensor branch must carry the result element and
    /// agree with the mask's shape; an element scalar broadcasts. A boolean
    /// result takes boolean scalar branches or boolean tensor branches. The
    /// result takes the mask's shape and the analyzed result element, and
    /// every cell passes the branch elements' scalar select and the store-time
    /// range rule.
    ///
    /// # Errors
    /// Rejects a mask outside the boolean family, an unresolved result type,
    /// a result element outside the numeric or boolean lift families, and
    /// branch carriers that match neither the result tensor nor its element
    /// scalar.
    pub(crate) fn tensor_conditional(
        &mut self,
        expr: &HirExpression,
        cond: &HirExpression,
        then_block: &radix_hir::HirBlock,
        else_block: &radix_hir::HirBlock,
        mut mask: Operand,
    ) -> Result<Operand, CodegenError> {
        fn arm(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
            if block.statements.is_empty() {
                block.expr.as_deref()
            } else {
                None
            }
        }
        let (Some(then_expr), Some(else_expr)) = (arm(then_block), arm(else_block)) else {
            return Err(not_yet("tensor conditional with statements in a branch"));
        };
        let Value::Tensor(mask_elem) = mask.value else {
            return Err(unsupported("tensor selection with a scalar condition"));
        };
        if mask_elem != TensorElem::Bool {
            return Err(unsupported(
                "tensor selection condition is not a boolean tensor",
            ));
        }
        let Some(result_ty) = expr.ty else {
            return Err(unsupported("tensor selection without a resolved type"));
        };
        let Ty::Tensor(out_elem) = classify(self.types, result_ty)? else {
            return Err(unsupported("tensor selection result is not a tensor"));
        };
        let float_result = matches!(out_elem, TensorElem::Float | TensorElem::Float32);
        let bool_result = out_elem == TensorElem::Bool;
        if !(float_result || integer_tensor_elem(out_elem) || bool_result) {
            return Err(not_yet("tensor selection to an unsupported element"));
        }
        let mut then_value = self.expr(then_expr)?;
        let mut else_value = self.expr(else_expr)?;
        for value in [&mut then_value, &mut else_value] {
            match value.value {
                Value::Tensor(branch_elem) if branch_elem == out_elem => {}
                Value::Tensor(_) => {
                    return Err(unsupported("tensor selection branch element mismatch"));
                }
                // A float result takes its own float carrier; an integer result
                // takes any integer scalar carrier (narrow cells read as Int,
                // u64 families as Exact), and a boolean result takes a truth
                // scalar: the same admission the shared gate applies. The
                // store-time range rule still applies per cell.
                carrier
                    if (float_result && carrier == Value::from(out_elem.ty()))
                        || (bool_result && carrier == Value::Truth)
                        || (!float_result
                            && !bool_result
                            && matches!(carrier, Value::Int | Value::Exact)) => {}
                _ => {
                    return Err(unsupported(
                        "tensor selection scalar branch carrier mismatch",
                    ));
                }
            }
        }
        let mask_release = u8::from(is_fresh_tensor(cond, self.names, self.types));
        let then_tensor = matches!(then_value.value, Value::Tensor(_));
        let else_tensor = matches!(else_value.value, Value::Tensor(_));
        let then_release = if then_tensor {
            u8::from(is_fresh_tensor(then_expr, self.names, self.types))
        } else {
            0
        };
        let else_release = if else_tensor {
            u8::from(is_fresh_tensor(else_expr, self.names, self.types))
        } else {
            0
        };
        let effect = mask.effect || then_value.effect || else_value.effect;
        let mut prelude = self.bind(&mut mask)?;
        prelude.push_str(&self.bind(&mut then_value)?);
        prelude.push_str(&self.bind(&mut else_value)?);
        let mask_text = mask.text.clone();
        let then_text = then_value.text.clone();
        let else_text = else_value.text.clone();
        let index = format!("faber_i{}", self.temps);
        let out = format!("faber_o{}", self.temps + 1);
        self.temps += 2;
        self.support.need(Helper::Tensor(TensorElem::Bool));
        self.support.need(Helper::Tensor(out_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        let payload = self.text_literal("tensor arithmetic shape mismatch")?;
        let route = self.fault_route(&payload);
        let shape_guard = format!(
            "{mask_text}.storage == NULL{}{}",
            if then_tensor {
                format!(
                    " || {then_text}.storage == NULL || {mask_text}.storage->rank != {then_text}.storage->rank || ({mask_text}.storage->rank > 0 && memcmp({mask_text}.storage->shape, {then_text}.storage->shape, (size_t){mask_text}.storage->rank * sizeof(int64_t)) != 0)"
                )
            } else {
                String::new()
            },
            if else_tensor {
                format!(
                    " || {else_text}.storage == NULL || {mask_text}.storage->rank != {else_text}.storage->rank || ({mask_text}.storage->rank > 0 && memcmp({mask_text}.storage->shape, {else_text}.storage->shape, (size_t){mask_text}.storage->rank * sizeof(int64_t)) != 0)"
                )
            } else {
                String::new()
            },
        );
        let mask_read = format!("faber_tensor_bool_flat_at({mask_text}, {index})");
        // A boolean result reads its boolean cells directly; the numeric
        // results take the shared per-family cell operand.
        let cell_read = |read: String| {
            if bool_result {
                read
            } else {
                tensor_cell_operand(out_elem, &read)
            }
        };
        let then_read = if then_tensor {
            cell_read(format!(
                "faber_tensor_{}_flat_at({then_text}, {index})",
                out_elem.marker()
            ))
        } else {
            then_text.clone()
        };
        let else_read = if else_tensor {
            cell_read(format!(
                "faber_tensor_{}_flat_at({else_text}, {index})",
                out_elem.marker()
            ))
        } else {
            else_text.clone()
        };
        let selected = Operand::new(
            format!("({mask_read}) ? ({then_read}) : ({else_read})"),
            if bool_result {
                Value::Truth
            } else {
                tensor_value_class(out_elem)
            },
        );
        let stored = self.settle(selected, out_elem.ty())?;
        if stored.value != Value::from(out_elem.ty()) {
            return Err(unsupported(
                "tensor selection cell stored without range check",
            ));
        }
        let releases = format!(
            "if ({mask_release}u) faber_tensor_bool_release(&{mask_text}); {}{}",
            if then_tensor {
                format!(
                    "if ({then_release}u) faber_tensor_{}_release(&{then_text}); ",
                    out_elem.marker()
                )
            } else {
                String::new()
            },
            if else_tensor {
                format!(
                    "if ({else_release}u) faber_tensor_{}_release(&{else_text}); ",
                    out_elem.marker()
                )
            } else {
                String::new()
            },
        );
        let out_marker = out_elem.marker();
        let text = format!(
            "(__extension__ ({{ {prelude} if ({shape_guard}) {{ {route} }} faber_tensor_{out_marker} {out} = faber_tensor_{out_marker}_filled_shape({mask_text}.storage->rank, {mask_text}.storage->shape, ({out_c_type})0); for (size_t {index} = 0; {index} < {mask_text}.storage->data_length; ++{index}) {{ {out}.storage->data[{index}] = {stored_text}; }} {releases} {out}; }}))",
            out_c_type = out_elem.c_type(),
            stored_text = stored.text,
        );
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(effect))
    }

    /// Lower `vel singula` over a nullable-element tensor: every none cell
    /// fills with one scalar of the payload class and every present cell keeps
    /// its payload. The result is an integer tensor shaped by the source,
    /// allocated through the plain integer family so no optional struct is
    /// ever broadcast through the filled-shape helper.
    ///
    /// # Errors
    /// Rejects a non-tensor or non-nullable source, an unresolved or
    /// non-tensor result, a result element outside the integer family, and a
    /// fallback scalar outside the payload class.
    pub(crate) fn tensor_coalesce(
        &mut self,
        left: &HirExpression,
        right: &HirExpression,
        result_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let mut l = self.expr(left)?;
        let Value::Tensor(elem) = l.value else {
            return Err(unsupported("nullable tensor fill on a non-tensor"));
        };
        if elem != TensorElem::Opt {
            return Err(unsupported(
                "nullable tensor fill outside nullable elements",
            ));
        }
        let Some(result_ty) = result_ty else {
            return Err(unsupported("nullable tensor fill without a result type"));
        };
        let Ty::Tensor(out_elem) = classify(self.types, result_ty)? else {
            return Err(unsupported("nullable tensor fill result is not a tensor"));
        };
        if out_elem != TensorElem::Int {
            return Err(not_yet("nullable tensor fill to an unsupported element"));
        }
        let mut r = self.expr(right)?;
        if r.value != Value::from(out_elem.ty()) {
            return Err(not_yet(
                "nullable tensor fill fallback outside the payload class",
            ));
        }
        let left_release = u8::from(is_fresh_tensor(left, self.names, self.types));
        let effect = l.effect || r.effect;
        let mut prelude = self.bind(&mut l)?;
        prelude.push_str(&self.bind(&mut r)?);
        let ltext = l.text.clone();
        let rtext = r.text.clone();
        let index = format!("faber_i{}", self.temps);
        let out = format!("faber_o{}", self.temps + 1);
        self.temps += 2;
        self.support.need(Helper::Tensor(elem));
        self.support.need(Helper::Tensor(out_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        let payload = self.text_literal("tensor arithmetic shape mismatch")?;
        let route = self.fault_route(&payload);
        let text = format!(
            "(__extension__ ({{ {prelude} if ({ltext}.storage == NULL) {{ {route} }} faber_tensor_i64 {out} = faber_tensor_i64_filled_shape({ltext}.storage->rank, {ltext}.storage->shape, (int64_t)0); for (size_t {index} = 0; {index} < {ltext}.storage->data_length; ++{index}) {{ {out}.storage->data[{index}] = ((faber_tensor_opt_i64_flat_at({ltext}, {index})).has ? ((int64_t)(faber_tensor_opt_i64_flat_at({ltext}, {index})).value) : ({rtext})); }} if (({left_release}u) != 0u) {{ faber_tensor_opt_i64_release(&{ltext}); }} {out}; }}))"
        );
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(effect))
    }

    pub(crate) fn tensor_unary(
        &mut self,
        op: radix_hir::HirUnOp,
        source: &HirExpression,
        mut value: Operand,
        result_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let Value::Tensor(source_elem) = value.value else {
            return Err(unsupported("unary tensor lift on a non-tensor"));
        };
        if !((op == radix_hir::HirUnOp::Neg && integer_tensor_elem(source_elem))
            || (op == radix_hir::HirUnOp::Not && source_elem == TensorElem::Bool))
        {
            return Err(not_yet("unary tensor operator outside integer negation"));
        }
        let Some(result_ty) = result_ty else {
            return Err(unsupported("unary tensor lift without a result type"));
        };
        let Ty::Tensor(out_elem) = classify(self.types, result_ty)? else {
            return Err(unsupported("unary tensor lift result is not a tensor"));
        };
        if !((op == radix_hir::HirUnOp::Neg && integer_tensor_elem(out_elem))
            || (op == radix_hir::HirUnOp::Not && out_elem == TensorElem::Bool))
        {
            return Err(not_yet("unary tensor lift to an unsupported element"));
        }
        let effect = value.effect;
        let prelude = self.bind(&mut value)?;
        let tensor = value.text.clone();
        let index = format!("faber_i{}", self.temps);
        let out = format!("faber_o{}", self.temps + 1);
        self.temps += 2;
        let cell_text = tensor_cell_operand(
            source_elem,
            &format!(
                "faber_tensor_{}_flat_at({tensor}, {index})",
                source_elem.marker()
            ),
        );
        let cell = Operand::new(cell_text, tensor_value_class(source_elem));
        let result = if op == radix_hir::HirUnOp::Not {
            Operand::new(format!("!({})", cell.text), Value::Truth)
        } else {
            let zero = self.int(0)?;
            let wide = matches!(source_elem, TensorElem::Modular(_))
                && self.modular_mode == crate::expr::ModularMode::PreserveWide;
            self.arithmetic(HirBinOp::Sub, zero, cell, wide)?
        };
        let stored = self.settle(result, out_elem.ty())?;
        if stored.value != Value::from(out_elem.ty()) {
            return Err(unsupported("unary tensor cell stored without range check"));
        }
        self.support.need(Helper::Tensor(source_elem.family()));
        self.support.need(Helper::Tensor(out_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        let payload = self.text_literal("tensor unary arithmetic on invalid storage")?;
        let route = self.fault_route(&payload);
        let release = u8::from(is_fresh_tensor(source, self.names, self.types));
        let text = format!(
            "(__extension__ ({{ {prelude} if ({tensor}.storage == NULL) {{ {route} }} faber_tensor_{out_marker} {out} = faber_tensor_{out_marker}_filled_shape({tensor}.storage->rank, {tensor}.storage->shape, ({out_c_type})0); for (size_t {index} = 0; {index} < {tensor}.storage->data_length; ++{index}) {{ {out}.storage->data[{index}] = {stored_text}; }} if ({release}u) faber_tensor_{source_marker}_release(&{tensor}); {out}; }}))",
            out_marker = out_elem.marker(),
            out_c_type = out_elem.c_type(),
            stored_text = stored.text,
            source_marker = source_elem.marker(),
        );
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(effect))
    }

    /// Lower tensor `maximus`/`minimus` against a same-shape tensor or a scalar, one
    /// element at a time under the store-time range rule.
    ///
    /// Integer cells compare through the scalar comparison lowering, so mixed widths
    /// join in the exact carrier and a narrowing store traps; float cells take the
    /// scalar IEEE extremum helper of the matching width. A scalar broadcasts over
    /// the receiver's shape; two tensors must agree in shape or the loop faults.
    ///
    /// # Errors
    /// Rejects element classes outside the integer and float families, a float peer
    /// of another width, non-tensor result types, and unsupported scalar classes.
    pub(crate) fn tensor_extremum(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let minimum = match self.names.resolve_symbol(method) {
            "minimus" => true,
            "maximus" => false,
            _ => return Err(not_yet("tensor method outside the C carrier subset")),
        };
        let [arg] = args else {
            return Err(unsupported("tensor extremum method arity"));
        };
        let Some(result_ty) = expr.ty else {
            return Err(unsupported("tensor extremum without a result type"));
        };
        let Ty::Tensor(out_elem) = classify(self.types, result_ty)? else {
            return Err(unsupported("tensor extremum result is not a tensor"));
        };
        let float_family =
            |elem: TensorElem| matches!(elem, TensorElem::Float | TensorElem::Float32);
        if !integer_tensor_elem(elem) && !float_family(elem) {
            return Err(not_yet(
                "tensor extremum outside the numeric element families",
            ));
        }
        if integer_tensor_elem(elem) && !integer_tensor_elem(out_elem) {
            return Err(not_yet("tensor extremum to a non-integer element"));
        }
        if float_family(elem) && out_elem != elem {
            return Err(not_yet("tensor extremum to a different float element"));
        }
        let mut l = self.expr(receiver)?;
        if l.value != Value::Tensor(elem) {
            return Err(unsupported(
                "tensor extremum receiver element family mismatch",
            ));
        }
        let mut r = self.expr(&arg.expr)?;
        let right_elem = match r.value {
            Value::Tensor(peer) => Some(peer),
            _ => None,
        };
        let peer_ok = right_elem.is_some_and(|peer| {
            if integer_tensor_elem(elem) {
                integer_tensor_elem(peer)
            } else {
                peer == elem
            }
        });
        let scalar_ok = if float_family(elem) {
            matches!(
                (elem, r.value),
                (TensorElem::Float, Value::Float) | (TensorElem::Float32, Value::Float32)
            )
        } else {
            matches!(r.value, Value::Int | Value::Exact)
        };
        if !peer_ok && !scalar_ok {
            return Err(not_yet("tensor extremum with an unsupported peer operand"));
        }
        let right_elem = if peer_ok { right_elem } else { None };
        let effect = l.effect || r.effect;
        let mut prelude = self.bind(&mut l)?;
        prelude.push_str(&self.bind(&mut r)?);
        let ltext = l.text.clone();
        let rtext = r.text.clone();
        let index = format!("faber_i{}", self.temps);
        let out = format!("faber_o{}", self.temps + 1);
        self.temps += 2;
        let cell = |elem: TensorElem, text: String| match elem {
            TensorElem::Float => (format!("((double)({text}))"), Value::Float),
            TensorElem::Float32 => (format!("((float)({text}))"), Value::Float32),
            other => (tensor_cell_operand(other, &text), tensor_value_class(other)),
        };
        let (left_read, left_value) = cell(
            elem,
            format!("faber_tensor_{}_flat_at({ltext}, {index})", elem.marker()),
        );
        let (right_read, right_value) = match right_elem {
            Some(peer) => cell(
                peer,
                format!("faber_tensor_{}_flat_at({rtext}, {index})", peer.marker()),
            ),
            None => (rtext.clone(), r.value),
        };
        let combined = if float_family(elem) {
            self.support.need(Helper::Float);
            let suffix = if elem == TensorElem::Float32 {
                "f32"
            } else {
                "f64"
            };
            let helper = if minimum {
                "faber_minimum"
            } else {
                "faber_maximum"
            };
            Operand::new(
                format!("{helper}_{suffix}({left_read}, {right_read})"),
                left_value,
            )
        } else {
            let comparison = self.comparison(
                if minimum { HirBinOp::Lt } else { HirBinOp::Gt },
                Operand::new(left_read.clone(), left_value),
                Operand::new(right_read.clone(), right_value),
            )?;
            let value = if left_value == Value::Exact || right_value == Value::Exact {
                Value::Exact
            } else {
                Value::Int
            };
            Operand::new(
                format!("({} ? {} : {})", comparison.text, left_read, right_read),
                value,
            )
        };
        let stored = self.settle(combined, out_elem.ty())?;
        if stored.value != Value::from(out_elem.ty()) {
            return Err(unsupported(
                "tensor extremum cell stored without range check",
            ));
        }
        self.support.need(Helper::Tensor(elem.family()));
        if let Some(peer) = right_elem {
            self.support.need(Helper::Tensor(peer.family()));
        }
        self.support.need(Helper::Tensor(out_elem.family()));
        self.need_class(Ty::Tensor(out_elem));
        let payload = self.text_literal("tensor extremum shape mismatch")?;
        let route = self.fault_route(&payload);
        let shape_guard = if right_elem.is_some() {
            format!(
                "{ltext}.storage == NULL || {rtext}.storage == NULL || {ltext}.storage->rank != {rtext}.storage->rank || ({ltext}.storage->rank > 0 && memcmp({ltext}.storage->shape, {rtext}.storage->shape, (size_t){ltext}.storage->rank * sizeof(int64_t)) != 0)"
            )
        } else {
            format!("{ltext}.storage == NULL")
        };
        let left_release = u8::from(is_fresh_tensor(receiver, self.names, self.types));
        let right_release = u8::from(is_fresh_tensor(&arg.expr, self.names, self.types));
        let tensor_release = match right_elem {
            Some(peer) => format!(
                "if ({left_release}u) faber_tensor_{}_release(&{ltext}); if ({right_release}u) faber_tensor_{}_release(&{rtext});",
                elem.marker(),
                peer.marker()
            ),
            None => format!(
                "if ({left_release}u) faber_tensor_{}_release(&{ltext});",
                elem.marker()
            ),
        };
        let out_marker = out_elem.marker();
        let text = format!(
            "(__extension__ ({{ {prelude} if ({shape_guard}) {{ {route} }} faber_tensor_{out_marker} {out} = faber_tensor_{out_marker}_filled_shape({ltext}.storage->rank, {ltext}.storage->shape, ({out_c_type})0); for (size_t {index} = 0; {index} < {ltext}.storage->data_length; ++{index}) {{ {out}.storage->data[{index}] = {stored_text}; }} {tensor_release} {out}; }}))",
            out_c_type = out_elem.c_type(),
            stored_text = stored.text,
        );
        Ok(Operand::new(text, Value::Tensor(out_elem)).with_effect(effect))
    }

    /// Lower tensor bracket read. This form traps, as the runner's index operator does.
    pub(crate) fn tensor_index_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        // A lane-body slice binding is an alias: the read folds into the base
        // parameter's full row-major coordinates and continues through the ordinary
        // bounds-checked `_at` path.
        let (tensor, coordinates) = if let HirExpressionKind::Path(id) = &base.kind
            && let Some(view) = self.lane_slice_views.get(id).cloned()
        {
            if view.elem != elem {
                return Err(unsupported("lane slice read with a mismatched element"));
            }
            self.lane_slice_access(&view, index)?
        } else {
            let tensor = self.expr(base)?;
            (tensor, self.tensor_coordinates(index)?)
        };
        let (prelude, tensor, rank, indices, effect, _) =
            self.sequence_tensor_indices(tensor, coordinates, None)?;
        self.support.need(Helper::Tensor(elem.family()));
        let text = wrap(
            &prelude,
            &format!(
                "faber_tensor_{}_at({tensor}, {rank}, {indices})",
                elem.marker()
            ),
        );
        // A sized cell is a C `intN_t`/`uintN_t`; widen it to the value carrier the
        // arithmetic and `print` take.
        let (text, value) = match elem {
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
            TensorElem::Opt => (text, Value::Opt(crate::ty::Inner::Int)),
            TensorElem::Class(id) => {
                let c_type = self.c_type(Ty::Class(radix_hir::DefId(id)))?;
                (
                    format!("(({c_type})({text}))"),
                    Value::Class(radix_hir::DefId(id)),
                )
            }
        };
        Ok(Operand::new(text, value).with_effect(effect))
    }

    /// Lower tensor bracket write. This form traps and never writes outside storage.
    ///
    /// Inside a lane-kernel callback the store still bounds-checks, then lands in the
    /// chunk's write log under the destination's launch-local ordinal: publication waits
    /// for the join, so no lane observes another chunk's store mid-launch.
    pub(crate) fn tensor_index_write(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        value: &HirExpression,
        elem: TensorElem,
    ) -> Result<String, CodegenError> {
        let tensor = self.expr(base)?;
        let coordinates = self.tensor_coordinates(index)?;
        let value = self.tensor_element(value, elem)?;
        let ordinal = match &base.kind {
            HirExpressionKind::Path(id) => self
                .lane_store_log
                .as_ref()
                .and_then(|log| log.get(id).copied()),
            _ => None,
        };
        let (prelude, tensor, rank, indices, _, item) =
            self.sequence_tensor_indices(tensor, coordinates, Some(value))?;
        self.support.need(Helper::Tensor(elem.family()));
        if let Some(ordinal) = ordinal {
            self.support.need(Helper::LaneLaunch);
            self.support.need(Helper::Trap);
            let cell = elem.c_type();
            let offset = format!("faber_o{}", self.temps);
            self.temps += 1;
            let logged = format!("faber_w{}", self.temps);
            self.temps += 1;
            return Ok(format!(
                "{prelude}{{ size_t {offset}; {cell} {logged} = ({cell})({item}); \
                 if (!faber_tensor_{}_offset({tensor}, {rank}, {indices}, &{offset}) || \
                 {offset} >= ({tensor}).storage->data_length) faber_trap(\"tensor set invalid index\"); \
                 faber_lane_log_write(log, {ordinal}, (size_t)(faber_tensor_{}_cell(({tensor}).storage, {offset}) - ({tensor}).storage->data), sizeof {logged}, &{logged}); }}",
                elem.marker(),
                elem.marker(),
                item = item.text
            ));
        }
        Ok(format!(
            "{prelude}faber_tensor_{}_set({tensor}, {rank}, {indices}, {});",
            elem.marker(),
            item.text
        ))
    }

    /// Emit a failable `accipe`: the named bounds fault routes through the nearest
    /// handler/caller channel, or traps when there is no error channel.
    fn tensor_method_get(
        &mut self,
        tensor: Operand,
        index: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let coordinates = self.tensor_coordinates(index)?;
        let (prelude, tensor, rank, indices, effect, _) =
            self.sequence_tensor_indices(tensor, coordinates, None)?;
        let suffix = elem.marker();
        let offset = format!("faber_w{}", self.temps);
        self.temps += 1;
        let result = format!("faber_r{}", self.temps);
        self.temps += 1;
        let payload = self.text_literal("tensor get invalid index")?;
        let route = self.fault_route(&payload);
        let c_type = elem.c_type();
        let zero = elem.zero_cell();
        let text = format!(
            "(__extension__ ({{ {prelude}size_t {offset}; {c_type} {result} = {zero}; \
             if (!faber_tensor_{suffix}_offset({tensor}, {rank}, {indices}, &{offset}) || \
                 {offset} >= ({tensor}).storage->data_length) {{ {route} }} \
             else {{ {result} = faber_tensor_{suffix}_flat_at({tensor}, {offset}); }} {result}; }}))"
        );
        Ok(Operand::new(text, Value::from(elem.ty())).with_effect(effect))
    }

    /// Emit a failable `ponde`, validating the complete coordinate tuple before storing.
    fn tensor_method_set(
        &mut self,
        tensor: Operand,
        index: &HirExpression,
        value: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let coordinates = self.tensor_coordinates(index)?;
        let item = self.tensor_element(value, elem)?;
        let (prelude, tensor, rank, indices, effect, item) =
            self.sequence_tensor_indices(tensor, coordinates, Some(item))?;
        let suffix = elem.marker();
        let offset = format!("faber_w{}", self.temps);
        self.temps += 1;
        let payload = self.text_literal("tensor set invalid index")?;
        let route = self.fault_route(&payload);
        let text = format!(
            "(__extension__ ({{ {prelude}size_t {offset}; \
             if (!faber_tensor_{suffix}_offset({tensor}, {rank}, {indices}, &{offset}) || \
                 {offset} >= ({tensor}).storage->data_length) {{ {route} }} \
             else {{ faber_tensor_{suffix}_set({tensor}, {rank}, {indices}, {}); }} }}))",
            item.text
        );
        Ok(Operand::new(text, Value::Void).with_effect(effect || item.effect))
    }

    /// Fold one read through a lane-body slice alias into the base parameter's full
    /// row-major coordinates. A kept axis maps its outer coordinate to `start + k*step`;
    /// a dropped axis contributes the temp its coordinate was bound to. The outer count
    /// must equal the number of kept axes.
    fn lane_slice_access(
        &mut self,
        view: &LaneSliceView,
        index: &HirExpression,
    ) -> Result<(Operand, TensorCoordinates), CodegenError> {
        let HirExpressionKind::Array(elements) = &index.kind else {
            return Err(unsupported("lane slice read without a coordinate tuple"));
        };
        let kept = view
            .axes
            .iter()
            .filter(|axis| matches!(axis, SliceAxis::Kept { .. }))
            .count();
        if elements.len() != kept {
            return Err(unsupported(
                "lane slice read with the wrong coordinate count",
            ));
        }
        let tensor = self.path(view.base)?;
        let mut outer = elements.iter();
        let mut coordinates = Vec::with_capacity(view.axes.len());
        for axis in &view.axes {
            match axis {
                SliceAxis::Kept { start, step } => {
                    let Some(HirArrayElement::Expr(element)) = outer.next() else {
                        return Err(unsupported("lane slice read without a coordinate"));
                    };
                    let coordinate = self.tensor_coordinate(element)?;
                    coordinates.push(compose_slice_axis(*start, *step, coordinate));
                }
                SliceAxis::Dropped(temp) => {
                    coordinates.push(Operand::new(temp.clone(), Value::Int));
                }
            }
        }
        Ok((tensor, TensorCoordinates::Tuple(coordinates)))
    }

    /// Convert a tensor index to a static coordinate tuple or an existing integer list.
    fn tensor_coordinates(
        &mut self,
        index: &HirExpression,
    ) -> Result<TensorCoordinates, CodegenError> {
        if let HirExpressionKind::Array(elements) = &index.kind {
            let mut coordinates = Vec::with_capacity(elements.len());
            for element in elements {
                let HirArrayElement::Expr(value) = element else {
                    return Err(not_yet("spread or inferred tensor coordinate"));
                };
                coordinates.push(self.tensor_coordinate(value)?);
            }
            return Ok(TensorCoordinates::Tuple(coordinates));
        }
        let coordinate = self.expr(index)?;
        match coordinate.value {
            Value::List(Elem::Int) => Ok(TensorCoordinates::List(coordinate)),
            Value::Int | Value::Exact => {
                let coordinate = self.fit(coordinate)?;
                Ok(TensorCoordinates::Tuple(vec![coordinate]))
            }
            _ => Err(not_yet("tensor coordinate that is not an integer tuple")),
        }
    }

    fn tensor_coordinate(&mut self, coordinate: &HirExpression) -> Result<Operand, CodegenError> {
        let coordinate = self.expr(coordinate)?;
        if !matches!(coordinate.value, Value::Int | Value::Exact) {
            return Err(unsupported("tensor coordinate that is not an integer"));
        }
        self.fit(coordinate)
    }

    /// Sequence receiver, coordinates, and optional stored value in source order.
    /// The tuple is returned as a C compound array; a list source uses its items buffer.
    fn sequence_tensor_indices(
        &mut self,
        tensor: Operand,
        coordinates: TensorCoordinates,
        value: Option<Operand>,
    ) -> Result<(String, String, String, String, bool, Operand), CodegenError> {
        match coordinates {
            TensorCoordinates::Tuple(mut coordinates) => {
                let has_value = value.is_some();
                let mut operands =
                    Vec::with_capacity(1 + coordinates.len() + usize::from(has_value));
                operands.push(tensor);
                operands.append(&mut coordinates);
                if let Some(value) = value {
                    operands.push(value);
                }
                let prelude = self.sequence(&mut operands)?;
                let tensor = operands.remove(0);
                let item = if has_value {
                    operands
                        .pop()
                        .ok_or_else(|| unsupported("tensor store without a value operand"))?
                } else {
                    Operand::new("(void)0".to_owned(), Value::Void)
                };
                let coords = operands;
                let rank = coords.len().to_string();
                let indices = if coords.is_empty() {
                    "NULL".to_owned()
                } else {
                    format!(
                        "(int64_t[]){{{}}}",
                        coords
                            .iter()
                            .map(|coordinate| coordinate.text.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                let effect = tensor.effect || coords.iter().any(|coord| coord.effect);
                Ok((prelude, tensor.text, rank, indices, effect, item))
            }
            TensorCoordinates::List(coordinates) => {
                let mut operands = vec![tensor, coordinates];
                if let Some(value) = value {
                    operands.push(value);
                }
                let prelude = self.sequence(&mut operands)?;
                let tensor = operands.remove(0);
                let coordinates = operands.remove(0);
                let item = if operands.is_empty() {
                    Operand::new("(void)0".to_owned(), Value::Void)
                } else {
                    operands.remove(0)
                };
                let rank = format!("({})->len", coordinates.text);
                let indices = format!("({})->items", coordinates.text);
                let effect = tensor.effect || coordinates.effect;
                Ok((prelude, tensor.text, rank, indices, effect, item))
            }
        }
    }

    /// Apply the destination tensor element's checked/modular store rule.
    fn tensor_element(
        &mut self,
        value: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let value = self.expr(value)?;
        let class = elem.ty();
        let value = match elem {
            TensorElem::Bool => self.settle(value, class)?,
            TensorElem::Int => self.fit(value)?,
            TensorElem::Sized(width) => self.settle(value, Ty::Sized(width))?,
            TensorElem::Modular(width) => self.settle(value, Ty::Modular(width))?,
            TensorElem::Bits(width) => self.settle(value, Ty::Bits(width))?,
            TensorElem::Float | TensorElem::Float32 => self.settle(value, class)?,
            TensorElem::Opt => {
                return Err(not_yet("tensor element store outside the optional carrier"));
            }
            TensorElem::Class(id) if value.value == Value::Class(radix_hir::DefId(id)) => value,
            TensorElem::Class(_) => return Err(unsupported("tensor element genus mismatch")),
        };
        if value.value != Value::from(class) {
            return Err(unsupported("value stored without a tensor element check"));
        }
        Ok(value)
    }
}

/// Emit `start + k*step` for one kept slice axis, dropping `*1` and `+0`.
fn compose_slice_axis(start: i64, step: i64, coordinate: Operand) -> Operand {
    let mut text = if step == 1 {
        coordinate.text
    } else {
        format!("(({}) * ((int64_t){step}))", coordinate.text)
    };
    if start != 0 {
        text = format!("(({text}) + ((int64_t){start}))");
    }
    Operand::new(text, coordinate.value).with_effect(coordinate.effect)
}

/// Whether integer tensor elements can exceed a checked integer destination's range.
/// Such conversions remain refused until per-cell failure can select the conversion's
/// recovery or fault channel; emitting `faber_fit_*` would instead terminate the process.
fn tensor_conversion_can_fail(source: TensorElem, target: TensorElem) -> bool {
    let source_range = match source {
        TensorElem::Int => (i128::from(i64::MIN), i128::from(i64::MAX)),
        TensorElem::Sized(width) | TensorElem::Modular(width) => width.range(),
        TensorElem::Bits(width) => crate::ty::int_width_of_bits(width).range(),
        TensorElem::Bool
        | TensorElem::Float
        | TensorElem::Float32
        | TensorElem::Opt
        | TensorElem::Class(_) => {
            return false;
        }
    };
    let target_range = match target {
        TensorElem::Int => (i128::from(i64::MIN), i128::from(i64::MAX)),
        TensorElem::Sized(width) => width.range(),
        TensorElem::Bool
        | TensorElem::Float
        | TensorElem::Float32
        | TensorElem::Opt
        | TensorElem::Modular(_)
        | TensorElem::Bits(_)
        | TensorElem::Class(_) => return false,
    };
    source_range.0 < target_range.0 || source_range.1 > target_range.1
}

/// The per-cell store rule of a tensor element conversion, as C text over the source
/// cell. This is the `tensor_element` rule applied cell by cell: a checked store into a
/// sized width, the wrapping store into a modular width, the plain width cast
/// into raw bits, and the C cast between float widths and from any integer cell into a
/// float. A floating source has no store rule without a rounding hint, so `None` names
/// that pair's refusal at the caller.
fn tensor_element_store(source: TensorElem, target: TensorElem, cell: &str) -> Option<String> {
    match (source, target) {
        (TensorElem::Float, TensorElem::Float32) => Some(format!("((float)({cell}))")),
        (TensorElem::Float32, TensorElem::Float) => Some(format!("((double)({cell}))")),
        (TensorElem::Bool, _) | (_, TensorElem::Bool) => None,
        // A floating source has no store rule without a rounding hint: `fit`
        // and the width stores take integer cells only.
        (TensorElem::Float | TensorElem::Float32, _) => None,
        (_, TensorElem::Float) => Some(format!("((double)({cell}))")),
        (_, TensorElem::Float32) => Some(format!("((float)({cell}))")),
        (_, TensorElem::Int) => Some(format!("((int64_t)({cell}))")),
        (_, TensorElem::Sized(width)) => {
            Some(format!("((int64_t)faber_fit_{}({cell}))", width.marker()))
        }
        (_, TensorElem::Modular(width)) => Some(format!(
            "((int64_t)faber_store_wrapping_{}({cell}))",
            width.marker()
        )),
        (_, TensorElem::Bits(width)) => {
            let cell_type = crate::ty::int_width_of_bits(width).c_type();
            Some(format!("(({cell_type})({cell}))"))
        }
        (TensorElem::Opt, _) | (_, TensorElem::Opt) => None,
        (TensorElem::Class(_), _) | (_, TensorElem::Class(_)) => None,
    }
}

/// Read a literal tensor extent tuple for conversions that materialize a static C carrier.
fn literal_tensor_dimensions(
    types: &radix_types::TypeTable,
    target: TypeId,
) -> Result<Vec<i64>, CodegenError> {
    let Some(shape) = tensor_shape_id(types, target) else {
        return Err(not_yet("tensor conversion target without a tensor shape"));
    };
    let IndexExpr::Tuple(axes) = types.get_index(shape) else {
        return Err(not_yet("tensor conversion target with a non-tuple shape"));
    };
    axes.iter()
        .map(|axis| {
            let IndexExpr::Literal(dimension) = types.get_index(*axis) else {
                return Err(not_yet("tensor conversion target with a non-literal shape"));
            };
            i64::try_from(*dimension)
                .map_err(|_| impossible("tensor dimension outside the C shape range"))
        })
        .collect()
}

/// Byte width of one tensor element in the bulk byte-list decode.
///
/// The one-byte integer classes have no byte-order row in `byte_scalar_decode`,
/// so they are named here; every wider class takes that decode row's width.
pub(crate) fn tensor_element_byte_width(elem: TensorElem) -> Option<usize> {
    match elem.ty() {
        Ty::Sized(IntWidth::I8 | IntWidth::U8) => Some(1),
        class => crate::conversio::byte_scalar_decode(class, "").map(|(width, _)| width),
    }
}

/// C expression decoding a collected `bits` pattern into one tensor cell.
pub(crate) fn tensor_byte_decode(elem: TensorElem, bits: &str) -> Option<String> {
    match elem.ty() {
        Ty::Sized(IntWidth::I8) => Some(format!("faber_bits_read_i8((uint8_t){bits})")),
        Ty::Sized(IntWidth::U8) => Some(format!("(uint8_t){bits}")),
        class => crate::conversio::byte_scalar_decode(class, bits).map(|(_, decoded)| decoded),
    }
}

/// The static rank of the tensor type, peeling aliases and access wrappers.
/// A shape that is not an axis tuple is the bare kept extent of a synthesized
/// rank-one result, as an axis reduction over all but one axis interns it.
pub(crate) fn tensor_shape_rank(types: &radix_types::TypeTable, ty: TypeId) -> Option<usize> {
    let shape = tensor_shape_id(types, ty)?;
    match types.get_index(shape) {
        IndexExpr::Tuple(axes) => Some(axes.len()),
        _ => Some(1),
    }
}

/// Find the declared tensor shape after transparent aliases and access wrappers.
pub(crate) fn tensor_shape_id(
    types: &radix_types::TypeTable,
    mut ty: TypeId,
) -> Option<radix_types::IndexId> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(_, shape) => return Some(*shape),
            _ => return None,
        }
    }
}

/// The list element family a tensor family copies into, for `planata` and display.
fn tensor_list_elem(elem: TensorElem) -> Result<Elem, CodegenError> {
    Ok(match elem {
        TensorElem::Bool => Elem::Bool,
        TensorElem::Int => Elem::Int,
        TensorElem::Float => Elem::Float,
        TensorElem::Float32 => Elem::Float32,
        TensorElem::Sized(width) => Elem::Sized(width),
        TensorElem::Modular(width) => Elem::Modular(width),
        TensorElem::Bits(width) => Elem::Bits(width),
        TensorElem::Opt => Elem::OptionalInt,
        TensorElem::Class(id) => Elem::Class(radix_hir::DefId(id)),
    })
}

/// Map a grouped reduction key onto positions among the source coordinates.
///
/// The axis sugar keys each kept axis exactly once by its coordinate path; an
/// `Array` keys several. Any other key shape, repeat, or unknown coordinate is
/// a named refusal rather than an arbitrary bucket index.
fn axis_key_positions(
    group: &HirExpression,
    coordinates: &[(DefId, Symbol)],
) -> Result<Vec<usize>, CodegenError> {
    let mut keys = Vec::new();
    match &group.kind {
        HirExpressionKind::Path(def_id) => keys.push(*def_id),
        HirExpressionKind::Array(elements) => {
            for element in elements {
                let HirArrayElement::Expr(element) = element else {
                    return Err(not_yet("tensor axis reduction spread key"));
                };
                let HirExpressionKind::Path(def_id) = &element.kind else {
                    return Err(not_yet(
                        "tensor axis reduction key outside a coordinate path",
                    ));
                };
                keys.push(*def_id);
            }
        }
        _ => {
            return Err(not_yet(
                "tensor axis reduction key outside a coordinate path",
            ));
        }
    }
    let mut kept = Vec::with_capacity(keys.len());
    for key in keys {
        let position = coordinates
            .iter()
            .position(|(def_id, _)| *def_id == key)
            .ok_or_else(|| not_yet("tensor axis reduction key without a source coordinate"))?;
        if kept.contains(&position) {
            return Err(not_yet("tensor axis reduction key repeating a coordinate"));
        }
        kept.push(position);
    }
    Ok(kept)
}

/// The current output-cell read for a fold, addressed by the offset counter.
fn cur_read(out: &str, cell: &str) -> String {
    format!("{out}.storage->data[{cell}]")
}

/// The output-cell offset text: row-major over the kept coordinate counters.
fn cell_offset(
    cell: &str,
    kept: &[usize],
    counters: &[String],
    shape_at: &impl Fn(usize) -> String,
) -> String {
    let mut text = String::new();
    match kept.first() {
        Some(&first) => text.push_str(&format!("int64_t {cell} = {}; ", counters[first])),
        None => text.push_str(&format!("int64_t {cell} = 0; ")),
    }
    for &axis in kept.iter().skip(1) {
        text.push_str(&format!(
            "{cell} = {cell} * {} + {}; ",
            shape_at(axis),
            counters[axis]
        ));
    }
    text
}

fn integer_tensor_elem(elem: TensorElem) -> bool {
    matches!(
        elem,
        TensorElem::Int | TensorElem::Sized(_) | TensorElem::Modular(_)
    )
}

fn tensor_value_class(elem: TensorElem) -> Value {
    match elem {
        TensorElem::Sized(IntWidth::U64) | TensorElem::Modular(IntWidth::U64) => Value::Exact,
        TensorElem::Float => Value::Float,
        TensorElem::Float32 => Value::Float32,
        _ => Value::Int,
    }
}

fn tensor_cell_operand(elem: TensorElem, text: &str) -> String {
    match tensor_value_class(elem) {
        Value::Exact => format!("((faber_i128)({text}))"),
        Value::Float | Value::Float32 => text.to_owned(),
        _ => format!("((int64_t)({text}))"),
    }
}

/// Whether an expression yields a tensor nobody else holds: arithmetic, comparisons and grouped reductions
/// allocate their own storage, as does the rank-2 tensor transpose. A path, ordinary call, or
/// field read may alias a stored tensor, so those are never released by the operation that reads them.
pub(crate) fn is_fresh_tensor(
    expr: &HirExpression,
    names: &radix_codegen_shared::names::NameCatalog<'_>,
    types: &radix_types::TypeTable,
) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Binary(
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Dot,
            ..
        ) | HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, ..)
            | HirExpressionKind::Reduction {
                group: Some(_),
                filum: None,
                ..
            }
    ) || match &expr.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
            receiver.ty.is_some_and(|receiver_ty| {
                radix_intrinsics::lookup_method_for_type_id(
                    receiver_ty,
                    types,
                    names.resolve_symbol(*method),
                    args.len(),
                )
                .is_some_and(|entry| {
                    if matches!(
                        entry.mir_kind,
                        IntrinsicMirKind::Collection(
                            MirCollectionOp::TensorTranspose
                                | MirCollectionOp::TensorReshape
                                | MirCollectionOp::TensorSlice
                                | MirCollectionOp::TensorMaterialize
                                | MirCollectionOp::TensorMath(_)
                        )
                    ) {
                        return true;
                    }
                    // Elementwise extrema over a tensor receiver allocates its own
                    // result carrier, so a chained call is a releasable temporary.
                    matches!(
                        entry.mir_kind,
                        IntrinsicMirKind::Collection(
                            MirCollectionOp::Maximum | MirCollectionOp::Minimum
                        )
                    ) && classify(types, receiver_ty)
                        .is_ok_and(|class| matches!(class, Ty::Tensor(_)))
                })
            })
        }
        _ => false,
    }
}
