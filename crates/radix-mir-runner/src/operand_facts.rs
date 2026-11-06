//! Operand facts: static types, float, bit and modular-word widths, display widths,
//! tuple parts, and tensor extents.

use super::{
    Host, MirOperand, MirPlaceBase, MirProjection, MirType, NumericWidth, Runner, RunnerError,
    Span, Type, TypeId, TypeTable, Value, dynamic_display_type, element_display_width, holds_bits,
    holds_interval, holds_littera, round_float, tuple_parts, value,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// `TensorExtent`: the carrier's extent on `axis`, read from its shape.
    pub(crate) fn eval_tensor_extent(
        &mut self,
        tensor: &MirOperand,
        axis: u32,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Value::Tensor(tensor) = self.eval_operand(tensor, span)? else {
            return Err(RunnerError::internal(
                span,
                "tensor extent operand is not a tensor",
            ));
        };
        let extent = tensor.borrow().shape.get(axis as usize).copied();
        extent.map(Value::Int).ok_or_else(|| {
            RunnerError::internal(span, "tensor extent axis is out of range for the carrier")
        })
    }

    /// Declared display width for a diagnostic operand (scalar or numeric
    /// collection element): the float width or `d64` decimal width its value
    /// renders at. Struct-field and element projections resolve through the
    /// field's declared type.
    pub(crate) fn operand_float_width(&self, operand: &MirOperand) -> Option<NumericWidth> {
        Self::element_display_width(self.operand_static_type(operand)?, self.types, 0)
    }

    /// Display shape of a diagnostic operand whose static type is (or holds) a
    /// tuple; `None` for an interval and every non-tuple.
    pub(crate) fn operand_tuple_parts(&self, operand: &MirOperand) -> Option<value::TupleParts> {
        tuple_parts(self.operand_static_type(operand)?, self.types, 0)
    }

    /// Whether a diagnostic operand's static type is (or holds) a dynamic
    /// `valor`/`json` carrier, which displays as a JSON-shaped object.
    pub(crate) fn operand_is_dynamic(&self, operand: &MirOperand) -> bool {
        self.operand_static_type(operand)
            .is_some_and(|ty| dynamic_display_type(ty, self.types, 0))
    }

    /// Raw-bits width of a diagnostic operand whose static type is (or holds)
    /// a `bN`, so it prints as hexadecimal at the full width.
    pub(crate) fn operand_bits_width(
        &self,
        operand: &MirOperand,
    ) -> Option<radix_types::BitsWidth> {
        holds_bits(self.operand_static_type(operand)?, self.types, 0)
    }

    /// Whether a diagnostic operand's static type is (or holds) a `littera`,
    /// so its ascii-carried elements print as chars rather than text.
    pub(crate) fn operand_holds_littera(&self, operand: &MirOperand) -> bool {
        self.operand_static_type(operand)
            .is_some_and(|ty| holds_littera(ty, self.types, 0))
    }

    /// Whether a diagnostic operand's static type is (or holds) an
    /// `intervallum`, so its tuple-shaped carrier renders as the interval
    /// construction literal rather than a debug tuple.
    pub(crate) fn operand_holds_interval(&self, operand: &MirOperand) -> bool {
        self.operand_static_type(operand)
            .is_some_and(|ty| holds_interval(ty, self.types, 0))
    }

    /// Recover display-oriented static type information, or `None` when it is unavailable.
    /// Resolves declared struct fields and constant tuple indexes. Other numeric element
    /// projections retain the collection type for wrapper-aware display helpers; unsupported
    /// projections and constants have no answer. This is not general MIR type inference.
    pub(crate) fn operand_static_type(&self, operand: &MirOperand) -> Option<TypeId> {
        // PERF: the frame's shared slot table answers temps and locals without
        // hashing the function id per read; a parameter local with no declared
        // local stays untyped, exactly as the declared-locals-only lookup this
        // replaced (`param_only` carries that fact densely).
        let frame = self.frames.last()?;
        let ty = match operand {
            MirOperand::Temp(id) => frame.slots.temp_ty(*id)?,
            MirOperand::Place(place) => {
                let base = match place.base {
                    MirPlaceBase::Temp(id) => frame.slots.temp_ty(id),
                    MirPlaceBase::Local(id) if frame.slots.local_param_only(id) => None,
                    MirPlaceBase::Local(id) => frame.slots.local_ty(id),
                }?;
                let mut ty = base;
                for projection in &place.projections {
                    ty = match projection {
                        MirProjection::Field(field) => {
                            let Type::Struct(def) = self.types.get(ty) else {
                                return None;
                            };
                            self.context
                                .struct_fields
                                .get(def)?
                                .get(field)?
                                .semantic_id()
                        }
                        MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                            match radix_mir::ty::tuple_index_projection(
                                index,
                                MirType::semantic(ty),
                                self.types,
                            )
                            .ok()?
                            {
                                Some((_, element_ty)) => element_ty.semantic_id(),
                                None => ty,
                            }
                        }
                        // An element of a numeric collection renders at the
                        // collection's element width.
                        MirProjection::VectorLane(_) | MirProjection::MatrixCell { .. } => ty,
                        _ => return None,
                    };
                }
                return Some(ty);
            }
            MirOperand::Value(id) => self
                .prepared
                .value_types
                .get(&(frame.function, *id))
                .map(|ty| ty.semantic_id())?,
            MirOperand::Constant(_) => return None,
        };
        Some(ty)
    }

    /// Reuse the bounded wrapper walk for per-operand rendering and construction helpers.
    pub(crate) fn element_display_width(
        ty: TypeId,
        types: &TypeTable,
        depth: u8,
    ) -> Option<NumericWidth> {
        element_display_width(ty, types, depth)
    }

    /// Apply declared float width to a newly stored scalar.
    ///
    /// Collection values stay untouched here so a list copy keeps its `Rc`.
    /// List/vector/matrix *elements* round in `eval_construct`.
    pub(crate) fn apply_declared_float_width(&self, value: Value, ty: TypeId) -> Value {
        let Value::Float(v) = value else {
            return value;
        };
        match self.prepared.width_facts.effective(self.types, ty) {
            Some(width) if width.is_float() => Value::Float(round_float(v, width)),
            _ => Value::Float(v),
        }
    }

    /// Narrow immediate float elements to the declared wrapper element width. Non-float elements
    /// and widths are unchanged; this does not recursively rebuild nested collections.
    pub(crate) fn apply_element_display_width(&self, items: Vec<Value>, ty: TypeId) -> Vec<Value> {
        match Self::element_display_width(ty, self.types, 0) {
            Some(width) if width.is_float() => items
                .into_iter()
                .map(|item| match item {
                    Value::Float(v) => Value::Float(round_float(v, width)),
                    other => other,
                })
                .collect(),
            _ => items,
        }
    }

    /// Resolve the semantic numeric result width used by arithmetic dispatch. Nonnumeric or
    /// unrecognized widths fall back to `i64`; float store fidelity is handled separately.
    pub(crate) fn resolve_int_width(&self, ty: radix_mir::MirType) -> NumericWidth {
        self.prepared
            .width_facts
            .effective(self.types, ty.semantic_id())
            .unwrap_or(NumericWidth::I64)
    }

    /// Raw-bits width of a direct bits type, or `None` for other types (including aliases).
    /// Bit operations on these carriers act at exactly that width.
    pub(crate) fn bits_width(&self, ty: radix_mir::MirType) -> Option<radix_types::BitsWidth> {
        self.prepared.width_facts.bits(self.types, ty.semantic_id())
    }

    /// Width of a direct modular-word result type; `None` selects non-modular result dispatch.
    /// Unlike the operand-origin probes below, this helper does not follow aliases.
    pub(crate) fn modular_word_width(&self, ty: radix_mir::MirType) -> Option<NumericWidth> {
        match self.types.get(ty.semantic_id()) {
            Type::ModularWord(width) => Some(*width),
            _ => None,
        }
    }

    /// Width of a modular word operand, following type aliases. A bitwise
    /// intermediate can lose its word result type even though the other
    /// multiplication operand remains a `wrapping<W>` value.
    pub(crate) fn operand_modular_word_width(&self, operand: &MirOperand) -> Option<NumericWidth> {
        let ty = self.operand_static_type(operand)?;
        self.prepared.width_facts.modular(self.types, ty)
    }

    /// Whether an operand's *static* type is a `wrapping<W>` word, following
    /// type aliases to their underlying word. Range-based typing can give
    /// arithmetic on such operands a plain integer result, so the result type
    /// alone cannot decide whether `/` is modular.
    pub(crate) fn operand_is_modular_word(&self, operand: &MirOperand) -> bool {
        let Some(ty) = self.operand_static_type(operand) else {
            return false;
        };
        self.prepared.width_facts.modular(self.types, ty).is_some()
    }
}
