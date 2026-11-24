//! C tensor carrier operations for indexing and row-major iteration.
//!
//! The carrier owns a flat, shape-carrying heap buffer. Empty construction, element count,
//! full-coordinate reads and writes, checked `accipe`/`ponde`, and iteration use that carrier;
//! arithmetic, shape methods, slices, and other tensor methods remain named refusals.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, IntWidth, TensorElem, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::{BitsWidth, IndexExpr, IndexId, MirCollectionOp, RuntimeExtentId, Type, TypeId};
use std::fmt::Write as _;

/// A tensor coordinate source: either an inline tuple or a runtime integer list.
enum TensorCoordinates {
    Tuple(Vec<Operand>),
    List(Operand),
}

impl Emitter<'_> {
    /// Resolve one C-representable tensor axis to a run-time `int64_t` expression.
    fn extent_text(&self, index: IndexId) -> Result<String, CodegenError> {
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
            IndexExpr::Param(_) => Err(not_yet("tensor shape generic parameter without a C value")),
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
    /// A byte-list source (unbounded or bounded octeti) is decoded, never copied element by
    /// element, so it takes its own arm before the general list copy.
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
            (Some(Ty::List(_)), Some(Ty::Tensor(element)), false) => {
                self.tensor_from_list(source, target, element).map(Some)
            }
            (Some(Ty::Tensor(source_element)), Some(Ty::Tensor(target_element)), _) => self
                .tensor_to_tensor(source, target, source_element, target_element)
                .map(Some),
            (Some(Ty::Tensor(_)), Some(Ty::List(list_element)), _) => {
                self.tensor_to_list(source, list_element).map(Some)
            }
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
            "faber_tensor_{}_from(INT64_C({length}), {}->cells, 2, {shape})",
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
            return Err(unsupported("tensor-to-list element class mismatch"));
        }
        let list_elem = list_element;
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::New));
        self.support
            .need(Helper::List(list_elem, crate::helpers::ListOp::Push));
        let effect = tensor.effect;
        let prelude = self.bind(&mut tensor)?;
        let release = u8::from(is_fresh_tensor(source));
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
             {source_c_type} {cell} = {source_name}.storage->data[{index}]; \
             {out}.storage->data[{index}] = {stored}; }} {out}; }}))",
            m = source_element.marker(),
            n = target_element.marker(),
            c_type = target_element.c_type(),
            source_c_type = source_element.c_type(),
            tensor = tensor.text,
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Tensor(target_element)).with_effect(effect))
    }

    /// Render a statically shaped floating tensor as the runner's nested row-major list text.
    pub(crate) fn tensor_show(
        &mut self,
        value: &Operand,
        type_id: Option<TypeId>,
    ) -> Result<String, CodegenError> {
        let Value::Tensor(element @ (TensorElem::Float | TensorElem::Float32)) = value.value else {
            return Err(not_yet("showing a tensor outside floating elements"));
        };
        let Some(type_id) = type_id else {
            return Err(not_yet("showing a tensor without a resolved shape"));
        };
        let dimensions = literal_tensor_dimensions(self.types, type_id)?;
        let cell_count = dimensions.iter().try_fold(1usize, |count, dimension| {
            usize::try_from(*dimension)
                .ok()
                .and_then(|extent| count.checked_mul(extent))
        });
        if cell_count.is_none_or(|count| count > 256) {
            return Err(not_yet("showing a tensor above the fixed text carrier"));
        }
        let open = self.text_literal("[")?;
        let close = self.text_literal("]")?;
        let comma = self.text_literal(", ")?;
        let mut parts = Vec::new();
        let mut offset = 0usize;
        append_tensor_text_parts(
            0,
            &dimensions,
            &mut offset,
            &open,
            &close,
            &comma,
            element,
            &value.text,
            &mut parts,
        )?;
        let mut tensor = value.clone();
        let prelude = self.bind(&mut tensor)?;
        // Replace the original text in each cell expression with the single bound carrier.
        for part in &mut parts {
            *part = part.replace(&value.text, &tensor.text);
        }
        self.support.need(Helper::Arena);
        self.support.need(Helper::FloatText);
        self.support.need(Helper::Tensor(element.family()));
        self.need_class(Ty::Tensor(element));
        let mut args = Vec::with_capacity(parts.len() + 1);
        args.push(format!("{}", parts.len()));
        args.extend(parts);
        let text = format!(
            "(__extension__ ({{ {prelude}faber_text faber_s{} = faber_join(faber_a, {}, {}); faber_s{}; }}))",
            self.temps,
            args[0],
            args[1..].join(", "),
            self.temps
        );
        self.temps += 1;
        Ok(text)
    }

    /// Copy a flat unbounded numeric list into a tensor with a literal shape.
    /// The semantic conversion has already proven equal element types; this route
    /// checks that carrier fact again and lets the tensor constructor verify the
    /// source length against the shape at runtime.
    pub(crate) fn tensor_from_list(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        elem: TensorElem,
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
        let Some(shape_id) = tensor_shape_id(self.types, target) else {
            return Err(not_yet("list-to-tensor target without a tensor shape"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet("list-to-tensor conversion with a non-tuple shape"));
        };
        let rank = axes.len();
        let mut dimensions = Vec::with_capacity(rank);
        for axis in axes {
            let IndexExpr::Literal(dimension) = self.types.get_index(*axis) else {
                return Err(not_yet(
                    "list-to-tensor conversion with a non-literal shape",
                ));
            };
            let Ok(dimension) = i64::try_from(*dimension) else {
                // target: C tensor extents are i64
                return Err(impossible(
                    "list-to-tensor dimension outside the C shape range",
                ));
            };
            dimensions.push(dimension);
        }
        if matches!(&source.kind, HirExpressionKind::Array(_)) {
            let literal_elem = match self.types.get(source_ty) {
                Type::Array(inner) | Type::BoundedArray { element: inner, .. } => *inner,
                _ => return Err(not_yet("array-to-tensor literal outside list storage")),
            };
            if bounded_literal || classify(self.types, literal_elem)? != elem.ty() {
                return self.tensor_from_array_literal(source, target, elem);
            }
        }
        let mut flat = self.expr(source)?;
        let Value::List(source_elem) = flat.value else {
            return Err(not_yet("list-to-tensor source outside list storage"));
        };
        if source_elem.ty() != elem.ty() {
            return Err(unsupported("list-to-tensor element class mismatch"));
        }
        let effect = flat.effect;
        let prelude = self.bind(&mut flat)?;
        self.support.need(Helper::Tensor(elem.family()));
        self.need_class(Ty::Tensor(elem));
        let dimensions = if dimensions.is_empty() {
            "NULL".to_owned()
        } else {
            let values = dimensions
                .iter()
                .map(|dimension| format!("INT64_C({dimension})"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("(int64_t[]){{{values}}}")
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
    /// order and copies the bytes as they are; a wider one needs a `Le`/`Be` hint and is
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
                "tensor crea invalid shape",
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            ),
        );
        Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
    }

    /// Lower the catalogued count, shape, `accipe`, `ponde`, and `flatten` tensor methods.
    /// All other tensor methods retain the explicit C-carrier refusal.
    pub(crate) fn tensor_method(
        &mut self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[HirCallArg],
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "tensor method without a resolved receiver type",
            ));
        };
        let name = self.names.resolve_symbol(method);
        if name == "crea" && args.len() == 2 && matches!(receiver.kind, HirExpressionKind::Vacua) {
            return self.tensor_construct(receiver, args, elem);
        }
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, name, args.len())
        else {
            return Err(not_yet("tensor method"));
        };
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
            IntrinsicMirKind::Collection(MirCollectionOp::Sum) if args.is_empty() => {
                if elem != TensorElem::Float {
                    return Err(not_yet("tensor sum outside binary64 elements"));
                }
                self.support.need(Helper::TensorSum(elem.family()));
                let release = u8::from(is_fresh_tensor(receiver));
                Ok(Operand::new(
                    format!("faber_tensor_f64_sum({}, {release}u)", tensor.text),
                    Value::Float,
                )
                .with_effect(tensor.effect))
            }
            // `magnitudines`/`shape`: a fresh `list<int>` of the live extents, read
            // from the carrier's rank and shape so run-time extents stay correct.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorShape) if args.is_empty() => {
                self.support
                    .need(Helper::List(Elem::Int, crate::helpers::ListOp::New));
                self.support
                    .need(Helper::List(Elem::Int, crate::helpers::ListOp::Push));
                let release = u8::from(is_fresh_tensor(receiver));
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
            // `planata`/`flatten`: the flat carrier already holds the row-major
            // cell order, so the list copies that order element by element.
            IntrinsicMirKind::Collection(MirCollectionOp::TensorFlatten) if args.is_empty() => {
                let list_elem = match elem {
                    TensorElem::Bool => {
                        return Err(not_yet("boolean tensor flatten has no list carrier"));
                    }
                    TensorElem::Int => Elem::Int,
                    TensorElem::Float => Elem::Float,
                    TensorElem::Float32 => Elem::Float32,
                    TensorElem::Sized(width) => Elem::Sized(width),
                    TensorElem::Modular(width) => Elem::Modular(width),
                    TensorElem::Bits(width) => Elem::Bits(width),
                };
                self.support
                    .need(Helper::List(list_elem, crate::helpers::ListOp::Of));
                let release = u8::from(is_fresh_tensor(receiver));
                let source = format!("faber_t{}", self.temps);
                self.temps += 1;
                let marker = elem.marker();
                let suffix = self.elem_suffix(list_elem)?;
                let expr = tensor.text.clone();
                let text = format!(
                    "(__extension__ ({{ faber_tensor_{marker} {source} = ({expr}); \
                     faber_list_{suffix} *faber_flattened = faber_list_{suffix}_of(faber_a, \
                     faber_tensor_{marker}_length({source}), faber_tensor_{marker}_data({source})); \
                     if (({release}u) != 0u) {{ faber_tensor_{marker}_release(&{source}); }} \
                     faber_flattened; }}))"
                );
                Ok(Operand::new(text, Value::List(list_elem)).with_effect(tensor.effect))
            }
            _ => Err(not_yet("tensor method outside the C carrier subset")),
        }
    }

    /// Lower `+ - ⊙ ⊘` between tensors, `· ` matrix product, and a scalar lifted over a
    /// tensor with `+ - * /`. Only float element families are admitted: their element math
    /// is plain IEEE with no per-element check, while an integer element would need the
    /// store-time range rule applied to every cell. Each result is a fresh tensor; an
    /// operand that is itself the fresh result of tensor arithmetic is released by the
    /// operation that consumes it, so a chained expression keeps no intermediate alive.
    ///
    /// # Errors
    /// Rejects non-float elements, a scalar that is not the tensor's element family, and
    /// operators outside the subset above.
    pub(crate) fn tensor_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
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
                let release =
                    u8::from(is_fresh_tensor(left)) | (u8::from(is_fresh_tensor(right)) << 1);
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
                let release = u8::from(is_fresh_tensor(tensor_expr));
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
        let (first, second) = if matches!(l.value, Value::Tensor(_))
            && !matches!(r.value, Value::Tensor(_))
            || matches!(l.value, Value::Tensor(_)) && matches!(r.value, Value::Tensor(_))
        {
            (l.text, r.text)
        } else {
            (r.text, l.text)
        };
        let text = wrap(&prelude, &format!("{call}({first}, {second}, {release}u)"));
        Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
    }

    /// Lower tensor bracket read. This form traps, as the runner's index operator does.
    pub(crate) fn tensor_index_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let tensor = self.expr(base)?;
        let coordinates = self.tensor_coordinates(index)?;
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
        };
        Ok(Operand::new(text, value).with_effect(effect))
    }

    /// Lower tensor bracket write. This form traps and never writes outside storage.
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
        let (prelude, tensor, rank, indices, _, item) =
            self.sequence_tensor_indices(tensor, coordinates, Some(value))?;
        self.support.need(Helper::Tensor(elem.family()));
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
        let payload = self.text_literal("tensor accipe invalid index")?;
        let route = self.fault_route(&payload);
        let c_type = elem.c_type();
        let text = format!(
            "(__extension__ ({{ {prelude}size_t {offset}; {c_type} {result} = 0; \
             if (!faber_tensor_{suffix}_offset({tensor}, {rank}, {indices}, &{offset}) || \
                 {offset} >= ({tensor}).storage->data_length) {{ {route} }} \
             else {{ {result} = ({tensor}).storage->data[{offset}]; }} {result}; }}))"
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
        let payload = self.text_literal("tensor ponde invalid index")?;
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
            _ => Err(unsupported(
                "tensor coordinate that is not an integer tuple",
            )),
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
            TensorElem::Bool => return Err(not_yet("boolean tensor element")),
            TensorElem::Int => self.fit(value)?,
            TensorElem::Sized(width) => self.settle(value, Ty::Sized(width))?,
            TensorElem::Modular(width) => self.settle(value, Ty::Modular(width))?,
            TensorElem::Bits(width) => self.settle(value, Ty::Bits(width))?,
            TensorElem::Float | TensorElem::Float32 => self.settle(value, class)?,
        };
        if value.value != Value::from(class) {
            return Err(unsupported("value stored without a tensor element check"));
        }
        Ok(value)
    }
}

/// Whether integer tensor elements can exceed a checked integer destination's range.
/// Such conversions remain refused until per-cell failure can select the conversion's
/// recovery or fault channel; emitting `faber_fit_*` would instead terminate the process.
fn tensor_conversion_can_fail(source: TensorElem, target: TensorElem) -> bool {
    let source_range = match source {
        TensorElem::Int => (i128::from(i64::MIN), i128::from(i64::MAX)),
        TensorElem::Sized(width) | TensorElem::Modular(width) => width.range(),
        TensorElem::Bits(width) => crate::ty::int_width_of_bits(width).range(),
        TensorElem::Bool | TensorElem::Float | TensorElem::Float32 => return false,
    };
    let target_range = match target {
        TensorElem::Int => (i128::from(i64::MIN), i128::from(i64::MAX)),
        TensorElem::Sized(width) => width.range(),
        TensorElem::Bool
        | TensorElem::Float
        | TensorElem::Float32
        | TensorElem::Modular(_)
        | TensorElem::Bits(_) => return false,
    };
    source_range.0 < target_range.0 || source_range.1 > target_range.1
}

/// The per-cell store rule of a tensor element conversion, as C text over the source
/// cell. This is the `tensor_element` rule applied cell by cell: a checked store into a
/// sized or modular width, the wrapping store into a modular width, the plain width cast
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
    }
}

/// Append static punctuation and row-major cells for a statically shaped tensor display.
#[allow(clippy::too_many_arguments)]
fn append_tensor_text_parts(
    axis: usize,
    dimensions: &[i64],
    offset: &mut usize,
    open: &str,
    close: &str,
    comma: &str,
    element: TensorElem,
    tensor: &str,
    parts: &mut Vec<String>,
) -> Result<(), CodegenError> {
    parts.push(open.to_owned());
    let extent = usize::try_from(dimensions[axis])
        .map_err(|_| impossible("negative literal tensor dimension while showing"))?;
    for index in 0..extent {
        if index != 0 {
            parts.push(comma.to_owned());
        }
        if axis + 1 == dimensions.len() {
            let function = if element == TensorElem::Float32 {
                "faber_float_text_f32"
            } else {
                "faber_float_text"
            };
            parts.push(format!(
                "{function}(faber_a, ({tensor}).storage->data[{}])",
                *offset
            ));
            *offset += 1;
        } else {
            append_tensor_text_parts(
                axis + 1,
                dimensions,
                offset,
                open,
                close,
                comma,
                element,
                tensor,
                parts,
            )?;
        }
    }
    parts.push(close.to_owned());
    Ok(())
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
fn tensor_element_byte_width(elem: TensorElem) -> Option<usize> {
    match elem.ty() {
        Ty::Sized(IntWidth::I8 | IntWidth::U8) => Some(1),
        class => crate::conversio::byte_scalar_decode(class, "").map(|(width, _)| width),
    }
}

/// C expression decoding a collected `bits` pattern into one tensor cell.
fn tensor_byte_decode(elem: TensorElem, bits: &str) -> Option<String> {
    match elem.ty() {
        Ty::Sized(IntWidth::I8) => Some(format!("faber_bits_read_i8((uint8_t){bits})")),
        Ty::Sized(IntWidth::U8) => Some(format!("(uint8_t){bits}")),
        class => crate::conversio::byte_scalar_decode(class, bits).map(|(_, decoded)| decoded),
    }
}

/// The static rank of the tensor type, peeling aliases and access wrappers.
pub(crate) fn tensor_shape_rank(types: &radix_types::TypeTable, ty: TypeId) -> Option<usize> {
    let shape = tensor_shape_id(types, ty)?;
    match types.get_index(shape) {
        IndexExpr::Tuple(axes) => Some(axes.len()),
        _ => None,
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

/// Whether an expression yields a tensor nobody else holds: the direct result of tensor
/// arithmetic, which allocates its own storage. A path, call or field read may alias a
/// stored tensor, so those are never released by the operation that reads them.
pub(crate) fn is_fresh_tensor(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Binary(
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
                | HirBinOp::Dot,
            ..
        )
    )
}
