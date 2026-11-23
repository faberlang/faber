//! C tensor carrier operations for indexing and row-major iteration.
//!
//! The carrier owns a flat, shape-carrying heap buffer. Empty construction, element count,
//! full-coordinate reads and writes, checked `accipe`/`ponde`, and iteration use that carrier;
//! arithmetic, shape methods, slices, and other tensor methods remain named refusals.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, IntWidth, TensorElem, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicMirKind;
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
        if !matches!(self.types.get(source_ty), Type::Array(_)) {
            return Err(not_yet("list-to-tensor conversion outside unbounded lists"));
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

    /// Lower the catalogued count, `accipe`, `ponde`, and `flatten` tensor methods.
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
                    .need(Helper::List(list_elem, crate::helpers::ListOp::New));
                self.support
                    .need(Helper::List(list_elem, crate::helpers::ListOp::Push));
                let release = u8::from(is_fresh_tensor(receiver));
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
fn is_fresh_tensor(expr: &HirExpression) -> bool {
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
