//! Shared type-category predicates and arity/tensor assertions for MIR validation.
//!
//! These helpers classify semantic types for runtime-call, value, statement, and
//! aggregate validators. Category predicates inspect outer semantic constructors
//! without peeling aliases unless explicitly documented (the tensor/matrix helpers
//! peel transparent `Alias` and `Ref` wrappers). None of these helpers infer
//! missing types or check physical device layouts.

use super::super::Validator;
use crate::{MirBinOp, MirType};
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

/// Storage family that elementwise operations must preserve, independently of length bounds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ElementwiseCollectionKind {
    /// Unbounded, capacity-bounded, or ranged list storage.
    Array,
    /// Unbounded or capacity-bounded FIFO storage.
    Queue,
    /// Unbounded or capacity-bounded LIFO storage.
    Stack,
}

impl Validator<'_, '_> {
    /// Append `message` unless the semantic type, after transparent alias/access-marker wrappers,
    /// is exactly `Tensor`.
    ///
    /// Does not validate elements, extents, or layout; the type ID must address the context's
    /// arena. Failure records a diagnostic without stopping the caller.
    pub(crate) fn require_tensor_type(&mut self, ty: MirType, span: Span, message: &'static str) {
        if self.tensor_leaf_kind(ty) != Some(false) {
            self.error(span, message);
        }
    }

    /// Append `message` unless the semantic type is a tensor or matrix after peeling transparent
    /// alias/access-marker wrappers.
    pub(crate) fn require_tensor_or_matrix_type(
        &mut self,
        ty: MirType,
        span: Span,
        message: &'static str,
    ) {
        if self.tensor_leaf_kind(ty).is_none() {
            self.error(span, message);
        }
    }

    /// Return the element type of a tensor or matrix after peeling aliases and access markers.
    pub(super) fn tensor_or_matrix_element_type(&self, ty: MirType) -> Option<radix_types::TypeId> {
        let mut ty = ty.semantic_id();
        loop {
            match self.context.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(element, _) | Type::Matrix(element, _) => return Some(*element),
                Type::Field {
                    element,
                    layout: radix_types::FieldLayout::Compact,
                    ..
                } => {
                    return radix_types::compact_field_carrier_type(
                        self.context.types.as_table(),
                        *element,
                    );
                }
                Type::Field {
                    element,
                    layout: radix_types::FieldLayout::Masked,
                    ..
                } if radix_types::compact_scalar_field_kind(
                    self.context.types.as_table(),
                    *element,
                )
                .is_some() =>
                {
                    return Some(*element);
                }
                _ => return None,
            }
        }
    }

    /// Whether `ty` transparently wraps a tensor (`Some(false)`) or matrix (`Some(true)`).
    pub(super) fn tensor_leaf_kind(&self, ty: MirType) -> Option<bool> {
        let mut ty = ty.semantic_id();
        loop {
            match self.context.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(_, _) => return Some(false),
                Type::Field {
                    element,
                    layout: radix_types::FieldLayout::Compact,
                    ..
                } if radix_types::compact_field_element_kind(
                    self.context.types.as_table(),
                    *element,
                )
                .is_some() =>
                {
                    return Some(false);
                }
                Type::Field {
                    element,
                    layout: radix_types::FieldLayout::Masked,
                    ..
                } if radix_types::compact_scalar_field_kind(
                    self.context.types.as_table(),
                    *element,
                )
                .is_some() =>
                {
                    return Some(false);
                }
                Type::Matrix(_, _) => return Some(true),
                _ => return None,
            }
        }
    }

    /// Append an arity diagnostic unless `actual == expected`, including zero-argument calls.
    ///
    /// `label` identifies the operation in the diagnostic. This does not stop validation or make
    /// subsequent indexing safe; callers must still guard accesses after an arity mismatch.
    pub(crate) fn require_arg_count(
        &mut self,
        actual: usize,
        expected: usize,
        span: Span,
        label: &'static str,
    ) {
        if actual != expected {
            self.error(span, format!("{label} expects {expected} MIR arguments"));
        }
    }

    /// Classify top-level list, queue, or stack types, ignoring capacity/range refinements.
    ///
    /// `None` excludes sets, tensors, and all other types. Unlike `collection_element_ty`, this
    /// narrower classification identifies only storage families supported by elementwise calls.
    pub(super) fn elementwise_collection_kind(
        &self,
        collection_ty: MirType,
    ) -> Option<ElementwiseCollectionKind> {
        match self.type_kind(collection_ty) {
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => {
                Some(ElementwiseCollectionKind::Array)
            }
            Type::Queue(_) | Type::BoundedQueue { .. } => Some(ElementwiseCollectionKind::Queue),
            Type::Stack(_) | Type::BoundedStack { .. } => Some(ElementwiseCollectionKind::Stack),
            _ => None,
        }
    }

    /// Return a semantic-only element type for list, queue, stack, or set storage.
    ///
    /// Bounded/ranged list and bounded queue/stack forms share their unbounded family's element
    /// rule. `None` means another outer type, including tensors and maps, not failed inference.
    /// Layout IDs and length refinements are not propagated; aliases are not unwrapped.
    pub(crate) fn collection_element_ty(&self, collection_ty: MirType) -> Option<MirType> {
        match self.type_kind(collection_ty) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Set(inner) => Some(MirType::semantic(*inner)),
            _ => None,
        }
    }

    /// Return tensor rank from the shape expression's structure, without evaluating extents.
    ///
    /// Literal, parameter, runtime, affine, and divide expressions describe one axis. A tuple
    /// contributes its length, even with symbolic dimensions or no dimensions. `Some(0)` is a
    /// known rank-zero tensor, not missing shape evidence. `None` means a non-tensor type or an
    /// inferred/unspecified shape, not necessarily invalid MIR. Known rank therefore does not
    /// imply literal extents or a known element count; the device shape readers can be stricter
    /// about which symbolic shape forms they admit.
    pub(crate) fn static_tensor_rank(&self, ty: MirType) -> Option<usize> {
        match self.type_kind(ty) {
            Type::Tensor(_, shape) => match self.context.types.get_index(*shape) {
                IndexExpr::Literal(_)
                | IndexExpr::Param(_)
                | IndexExpr::Runtime(_)
                | IndexExpr::LengthRange { .. }
                | IndexExpr::Affine { .. }
                | IndexExpr::Scale { .. }
                | IndexExpr::Divide { .. }
                | IndexExpr::Add { .. }
                | IndexExpr::Subtract { .. } => Some(1),
                IndexExpr::Tuple(dims) => Some(dims.len()),
                IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
            },
            _ => None,
        }
    }

    /// Whether a plain integer result contains the entire carrier range of a word-like element.
    ///
    /// Accepts modular words, saturating words, and ranged integers, using their underlying width
    /// rather than a ranged integer's narrower declared bounds. Plain `number` has i64 range.
    /// `false` means another type or a non-containing/non-integer width; it requests the normal
    /// assignability check in collection summation, not immediate rejection.
    pub(super) fn word_sum_widens(&self, element: MirType, result: MirType) -> bool {
        let (Type::ModularWord(word)
        | Type::SaturatingWord(word)
        | Type::RangedInt { width: word, .. }) = self.type_kind(element)
        else {
            return false;
        };
        let result_width = match self.type_kind(result) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => NumericWidth::I64,
            Type::SizedNumeric(Primitive::Int, width) => *width,
            _ => return false,
        };
        match (word.integer_range(), result_width.integer_range()) {
            (Some((lo, hi)), Some((result_lo, result_hi))) => result_lo <= lo && hi <= result_hi,
            _ => false,
        }
    }

    /// Recognize scalar integer/float categories, including policy and ranged numeric types.
    ///
    /// This semantic classification ignores layout and does not unwrap aliases or accept tensors,
    /// vectors, raw bits, or booleans. The following predicates likewise inspect outer type kinds.
    pub(crate) fn is_numeric_type(&self, ty: MirType) -> bool {
        matches!(
            self.type_kind(ty),
            Type::Primitive(
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Decimal
                    | Primitive::Float
            ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        )
    }

    /// The value carrier a same-as-receiver scalar method yields for a float
    /// receiver: a trapping policy cell computes at its bare width and the
    /// destination applies the cell policy at the store; a saturating cell
    /// keeps its family. Other receivers pass through unchanged.
    pub(super) fn policy_float_scalar_value(&self, receiver_ty: MirType) -> MirType {
        if let Type::PolicyFloat(policy, width) | Type::RangedFloat { policy, width, .. } =
            self.type_kind(receiver_ty)
            && *policy == radix_types::FloatPolicy::Trapping
        {
            if *width == NumericWidth::F64 {
                return self.primitive(Primitive::Float);
            }
            if let Some(bare) = self
                .context
                .types
                .find_sized_numeric(Primitive::Float, *width)
            {
                return MirType::semantic(bare);
            }
        }
        receiver_ty
    }

    /// Recognize plain/sized integers, modular/saturating words, and ranged integers.
    ///
    /// Excludes floats, raw bits, booleans, and aggregate element types; no value range is checked.
    pub(crate) fn is_numeric_integral_type(&self, ty: MirType) -> bool {
        matches!(
            self.type_kind(ty),
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Decimal
            ) | Type::SizedNumeric(Primitive::Int, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
        )
    }

    /// Recognize scalar bitwise operand categories: integral types and raw `Bits` markers.
    ///
    /// This does not check width agreement between operands or a result type.
    pub(crate) fn is_bitwise_operand_type(&self, ty: MirType) -> bool {
        self.is_numeric_integral_type(ty) || matches!(self.type_kind(ty), Type::Bits(_))
    }

    /// Recognize 4 KiB page-aligned buffer `pN` / `pages[N]` types.
    pub(crate) fn is_pages_type(&self, ty: MirType) -> bool {
        matches!(self.type_kind(ty), Type::Pages { .. })
    }

    /// Recognize plain/sized `float` and policy-float scalars, irrespective of layout.
    ///
    /// Tensor operands are handled separately by `is_float_operand_type`; integers are not coerced.
    pub(crate) fn is_float_type(&self, ty: MirType) -> bool {
        matches!(
            self.type_kind(ty),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        )
    }

    /// Recognize scalar floats or tensors whose immediate element type is a scalar float.
    ///
    /// Tensor shape is irrelevant to this predicate; vectors, matrices, and nested tensors do not
    /// qualify. It does not establish shape or width agreement between multiple operands.
    pub(crate) fn is_float_operand_type(&self, ty: MirType) -> bool {
        match self.type_kind(ty) {
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => true,
            Type::Tensor(inner, _) => self.is_float_type(MirType::semantic(*inner)),
            _ => false,
        }
    }

    /// Recognize the scalar `Sqrt` operand and result carriers: floats and complex
    /// cells whose component is a float. A target that cannot lower a complex root
    /// refuses it by name after validation.
    pub(crate) fn is_sqrt_operand_type(&self, ty: MirType) -> bool {
        self.is_float_operand_type(ty)
            || matches!(
                self.type_kind(ty),
                Type::Complex(inner) if self.is_float_type(MirType::semantic(*inner))
            )
    }

    /// Admit scalar numeric operands for arithmetic, plus plain text for addition only.
    ///
    /// This is a per-operand category test; it does not prove that the other operand or result
    /// is compatible, and does not admit tensor arithmetic through this scalar path.
    pub(crate) fn is_arithmetic_operand_type(&self, op: MirBinOp, ty: MirType) -> bool {
        self.is_numeric_type(ty) || (matches!(op, MirBinOp::Add) && self.is_text_type(ty))
    }

    /// Recognize only the plain `text` primitive, not bounded text, ASCII, or aliases.
    pub(crate) fn is_text_type(&self, ty: MirType) -> bool {
        matches!(self.type_kind(ty), Type::Primitive(Primitive::String))
    }
}
