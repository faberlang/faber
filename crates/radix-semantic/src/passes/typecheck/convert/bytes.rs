//! Bytes-family conversions: `octeti`, bytes lists and tensors, and text lists.
//!
//! `convert.rs` dispatches explicit `↥` rows here after registry and hint
//! admission. This module owns bytes/text list and tensor conversions and the
//! register-window bridge, including their endian, width, and length checks.
//! Conversion failure-channel propagation stays in `channel.rs`; shared numeric
//! and collection helpers stay in `convert.rs`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

impl TypeChecker<'_> {
    /// `octeti ↦ lista<E>` decodes each element's bytes as one exact numeric
    /// bit pattern. One-byte integers need no endian hint; wider values do.
    pub(super) fn check_bytes_to_list_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !(matches!(
            self.types.get(self.resolve_inferred_type(source_ty)),
            Type::Primitive(Primitive::Bytes)
        ) || self.is_bytes_list(source_ty))
        {
            return None;
        }
        let Type::Array(elem) = self.types.get(target_resolved).clone() else {
            return None;
        };
        // Dynamic byte-list to numeric-list conversions belong to the ordinary
        // list width checker, which owns `bits_via_clause_required`. Keep the
        // bytes-specific unsupported refusal for nonnumeric list elements.
        if self.is_bytes_list(source_ty)
            && matches!(
                self.primitive_conversion_family(elem),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
        {
            return None;
        }
        if self.bits_width_of(elem).is_some() {
            return self.check_bits_conversion(source_ty, target_resolved, params, span);
        }
        let Some(width) = bytes_list_element_width_bytes(self.types.get(elem)) else {
            if matches!(
                self.primitive_conversion_family(elem),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            ) {
                return None;
            }
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        };
        // Preserve the established refusal for a byte-order hint on a
        // one-byte bits reinterpretation; no new hint rule is introduced here.
        if width == 1 && !params.is_empty() {
            return None;
        }
        if width == 1 || self.conversion_has_endian_hint(params) {
            return Some(target_resolved);
        }
        let issue = match self.primitive_conversion_family(elem) {
            PrimitiveConversionFamily::Float => {
                radix_diagnostics::DiagnosticId::BytesToFloatUnspecified
            }
            _ => radix_diagnostics::DiagnosticId::BytesToIntUnspecified,
        };
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    /// `lista<E> ↦ octeti` encodes each numeric element into its exact byte
    /// representation. Wider values require an explicit byte order; u8/i8 do
    /// not have one.
    pub(super) fn check_numeric_list_to_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target_is_bytes = matches!(
            self.types.get(self.resolve_inferred_type(target_resolved)),
            Type::Primitive(Primitive::Bytes)
        ) || self.is_bytes_list(target_resolved);
        if !target_is_bytes {
            return None;
        }
        // A dynamic numeric list targeting `lista<b8>` is a list-to-list
        // width conversion, so the bits checker owns its endian requirement
        // and named refusal. This row handles scalar and bytes carriers.
        if self.is_bytes_list(target_resolved)
            && matches!(
                self.types.get(self.resolve_inferred_type(source_ty)),
                Type::Array(_)
            )
        {
            return None;
        }
        let Type::Array(elem) = self
            .types
            .get(self.resolve_inferred_type(source_ty))
            .clone()
        else {
            return None;
        };
        if self.bits_width_of(elem).is_some() {
            return self.check_bits_conversion(source_ty, target_resolved, params, span);
        }
        if !matches!(
            self.primitive_conversion_family(elem),
            PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
        ) {
            return None;
        }
        let Some(width) = bytes_list_element_width_bytes(self.types.get(elem)) else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericToBytesUnspecified,
                span,
            );
            return Some(self.error_type);
        };
        if width == 1 && !params.is_empty() {
            return None;
        }
        if width > 1 && !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericToBytesUnspecified,
                span,
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `W ↦ octeti<N> via be|le` is the infallible write inverse of
    /// `octeti ↦ W`. The byte length is exactly the element width, so the row
    /// takes no `⊥` recovery and no failure channel. A source without an
    /// exact endian width (`int`, `u8`/`i8`, `f16`, `bf16`, policy floats) or
    /// a missing/foreign hint stays with `numeric_to_bytes_unspecified`; a
    /// capacity that is not the literal width is `bytes_endian_width_mismatch`.
    /// An 8-bit source is not built: an 8-bit value has no byte order.
    pub(super) fn check_numeric_to_bounded_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::BoundedBytes { capacity } = self
            .types
            .get(self.resolve_inferred_type(target_resolved))
            .clone()
        else {
            return None;
        };
        if self.is_inf_type(source_ty)
            || !matches!(
                self.primitive_conversion_family(source_ty),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
        {
            return None;
        }
        let Some(width) =
            endian_read_width_bytes(self.types.get(self.resolve_inferred_type(source_ty)))
        else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericToBytesUnspecified,
                span,
            );
            return Some(self.error_type);
        };
        if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericToBytesUnspecified,
                span,
            );
            return Some(self.error_type);
        }
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity).clone() else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch,
                span,
            );
            return Some(self.error_type);
        };
        if usize::try_from(capacity) != Ok(width) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch,
                span,
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `tensor<E, [d1, ..]> ↦ octeti via be|le` is the exact inverse of
    /// `octeti ↦ tensor`: element `i` becomes bytes `[i*w, (i+1)*w)` in the
    /// hinted order, no numeric conversion. The hint is required for every
    /// element wider than 8 bits and the row cannot fail (the length is
    /// `product(shape) x w`).
    pub(super) fn check_tensor_to_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !(matches!(
            self.types.get(self.resolve_inferred_type(target_resolved)),
            Type::Primitive(Primitive::Bytes)
        ) || self.is_bytes_list(target_resolved))
        {
            return None;
        }
        let Type::Tensor(elem, _) = self
            .types
            .get(self.resolve_inferred_type(source_ty))
            .clone()
        else {
            return None;
        };
        // An 8-bit element has no byte order: a lone `via le` / `via be` is an
        // optional no-op on it and any other clause is refused; every wider
        // element still requires one.
        let one_byte = matches!(
            self.types.get(self.resolve_inferred_type(elem)),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8)
        );
        if one_byte {
            if !params.is_empty() && !self.conversion_is_byte_order_only(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(target_resolved);
        }
        if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::TensorToListB8Unspecified,
                span,
            );
            return Some(self.error_type);
        }
        let elem_ty = self.types.get(self.resolve_inferred_type(elem));
        if bytes_tensor_element_width_bytes(elem_ty).is_none()
            && packed_tensor_element_bits(elem_ty).is_none()
        {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::TensorToListB8ElementUnsupported,
                span,
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `octeti ↦ tensor<E, [d1, ..]> via be|le` is a faithful bit
    /// reinterpretation of the bytes (row-major, byte order from the hint).
    /// The hint is required for every element wider than 8 bits and forbidden
    /// on 8-bit ones; `E` is one of u8 i8 i16 u16 i32
    /// u32 i64 u64 f32 f64, a non-native packed integer (`u1`..`u63`, `i2`..`i63`),
    /// or a fixed-layout genus (little-endian only: `le` required, width from the
    /// layout law). The byte length must equal `product(shape) x width` (or
    /// `4 x row_padded_words` for non-native packed integers) exactly: checked here
    /// only when the source length is static (a byte-list literal or a constant window),
    /// every extent is a literal and the element is a scalar; otherwise it is a
    /// runtime check (a genus row's width is not known to the checker).
    pub(super) fn check_bytes_to_tensor_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_bytes_tensor_source(source_ty) {
            return None;
        }
        let Type::Tensor(elem, shape) = self.types.get(target_carrier).clone() else {
            return None;
        };
        // A genus element is a fixed-layout record whose byte
        // image is the device layout law's: little-endian, field offsets from
        // `resolve_struct_layout`. The checker cannot see that layout, so it
        // admits the element, requires the explicit `le` clause (a `be` clause
        // is refused by name) and leaves the byte count to the run-time check:
        // truncation, misalignment and overflow are named conversion failures.
        if matches!(
            self.types.get(self.resolve_inferred_type(elem)),
            Type::Struct(_)
        ) {
            if !self.conversion_has_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
                    span,
                );
                return Some(self.error_type);
            }
            if self.conversion_has_big_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ListB8ToTensorRecordBigEndian,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(target_resolved);
        }
        // An 8-bit element has no byte order: a lone `via le` / `via be` is an
        // optional no-op on it and any other clause is refused; every wider
        // or bit-packed element still requires one.
        let elem_ty = self.types.get(self.resolve_inferred_type(elem));
        let one_byte = matches!(
            elem_ty,
            Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8)
        );
        if one_byte {
            if !params.is_empty() && !self.conversion_is_byte_order_only(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                    span,
                );
                return Some(self.error_type);
            }
        } else if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
                span,
            );
            return Some(self.error_type);
        }
        let expected = if let Some(bits) = packed_tensor_element_bits(elem_ty) {
            packed_tensor_expected_words(shape, bits, self.types)
                .and_then(|words| u128::from(words).checked_mul(4))
        } else if let Some(width) = bytes_tensor_element_width_bytes(elem_ty) {
            radix_types::i64s_from_literal_index(shape, self.types).and_then(|dims| {
                dims.iter().try_fold(width as u128, |acc, dim| {
                    acc.checked_mul(u128::try_from(*dim).ok()?)
                })
            })
        } else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListB8ToTensorElementUnsupported,
                span,
            );
            return Some(self.error_type);
        };
        if let (Some(expected), Some(actual)) = (expected, self.static_bytes_window_len(source))
            && expected != actual as u128
        {
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ListB8ToTensorLengthMismatch,
                    SemanticErrorKind::ConversionInvalid,
                    span,
                )
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()),
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `tensor<uK|iK, [shape]> ↦ list<b32>`: infallible view of the packed
    /// 32-bit words (row-padded to whole 32-bit words). Takes no `via` clause.
    pub(super) fn check_packed_tensor_to_words_list_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_words_list(target_resolved) {
            return None;
        }
        let Type::Tensor(elem, _) = self
            .types
            .get(self.resolve_inferred_type(source_ty))
            .clone()
        else {
            return None;
        };
        let elem_ty = self.types.get(self.resolve_inferred_type(elem));
        packed_tensor_element_bits(elem_ty)?;
        if !params.is_empty() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `list<b32> ↦ tensor<uK|iK, [shape]>`: failable construction of a packed
    /// tensor from row-padded 32-bit words. Takes no `via` clause.
    pub(super) fn check_words_list_to_packed_tensor_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_words_list_source(source_ty) {
            return None;
        }
        let Type::Tensor(elem, shape) = self.types.get(target_carrier).clone() else {
            return None;
        };
        let elem_ty = self.types.get(self.resolve_inferred_type(elem));
        let bits = packed_tensor_element_bits(elem_ty)?;
        if !params.is_empty() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return Some(self.error_type);
        }
        if let (Some(expected), Some(actual)) = (
            packed_tensor_expected_words(shape, bits, self.types),
            static_array_literal_len(source),
        ) && u128::from(expected) != actual as u128
        {
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ListB32ToTensorLengthMismatch,
                    SemanticErrorKind::ConversionInvalid,
                    span,
                )
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()),
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `lista<b32>`: the 32-bit packed-word list.
    fn is_words_list(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element) => {
                self.bits_width_of(*element) == Some(radix_types::BitsWidth::B32)
            }
            _ => false,
        }
    }

    /// Any `lista<b32>` source carrier (dynamic list, sized literal, or ranged
    /// list) feeding `list<b32> ↦ tensor<uK|iK, [shape]>`.
    fn is_words_list_source(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => {
                self.bits_width_of(*element) == Some(radix_types::BitsWidth::B32)
            }
            _ => false,
        }
    }

    /// The byte-string forms of a conversion side: `lista<b8>` (`bytes`) and
    /// the bounded `octeti<N>` form. One helper for every byte row (bulk
    /// decode, endian windows, register targets, the tensor inverse).
    fn is_bytes_tensor_source(&self, source_ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(source_ty)) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            _ => self.is_bytes_list(source_ty),
        }
    }

    /// `lista<b8>`: the unbounded raw-bits byte list `octeti`/`bytes` names.
    fn is_bytes_list(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element) => {
                self.bits_width_of(*element) == Some(radix_types::BitsWidth::B8)
            }
            _ => false,
        }
    }

    /// The conversion family used by the refusing primitive rows: a byte list
    /// is the `Bytes` family on either side, every other type keeps its
    /// ordinary family.
    pub(super) fn bytes_conversion_family(&self, ty: TypeId) -> PrimitiveConversionFamily {
        if self.is_bytes_list(ty) {
            PrimitiveConversionFamily::Bytes
        } else {
            self.primitive_conversion_family(ty)
        }
    }

    /// Register-class rows. Register-in windows
    /// (`octeti<N> ↦ vector<T, N/width>`), register-out
    /// (`vector<T, size N> ↦ lista<T>` / `↦ octeti<N>`), and element bridges
    /// (`vector<T, size N> ↦ vector<U, size N>`). Window elements are u16/u32
    /// only in the current row set; every window needs a static byte length
    /// with `widths × count = N` and a `be`/`le` hint. Out-of-set bridges and
    /// wrong widths fail closed.
    pub(super) fn check_register_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        match (
            self.types.get(source_resolved).clone(),
            self.types.get(target_resolved).clone(),
        ) {
            // Register-in: exact static bytes window into a vector register.
            (source_kind, Type::Vector(elem, width))
                if matches!(
                    source_kind,
                    Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes)
                ) || self.is_bytes_list(source_resolved) =>
            {
                if !self.conversion_has_endian_hint(params) {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::BytesToVectorUnspecified,
                        span,
                    );
                    return Some(self.error_type);
                }
                let Some(count) = crate::literal_vector_width(width, self.types) else {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::ListToVectorLiteralWidth,
                        span,
                    );
                    return Some(self.error_type);
                };
                let Some(element_bytes) = self.register_element_width_bytes(elem) else {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
                        span,
                    );
                    return Some(self.error_type);
                };
                let Some(window_bytes) = self.register_window_len(source, source_resolved) else {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::BytesToVectorUnspecified,
                        span,
                    );
                    return Some(self.error_type);
                };
                if u64::from(count) * u64::from(element_bytes) != window_bytes {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                Some(target_resolved)
            }
            // Register-out / bridges from a vector register.
            (Type::Vector(elem, width), target_ty) => {
                let Some(count) = crate::literal_vector_width(width, self.types) else {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::ListToVectorLiteralWidth,
                        span,
                    );
                    return Some(self.error_type);
                };
                match target_ty {
                    Type::Array(target_elem) => {
                        if self.types.equals(elem, target_elem) {
                            Some(target_resolved)
                        } else {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterOutElementMismatch,
                                span,
                            );
                            Some(self.error_type)
                        }
                    }
                    Type::BoundedBytes { capacity } => {
                        if !self.conversion_has_endian_hint(params) {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::VectorToBytesUnspecified,
                                span,
                            );
                            return Some(self.error_type);
                        }
                        let Some(element_bytes) = self.register_element_width_bytes(elem) else {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
                                span,
                            );
                            return Some(self.error_type);
                        };
                        let IndexExpr::Literal(capacity) = self.types.get_index(capacity).clone()
                        else {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
                                span,
                            );
                            return Some(self.error_type);
                        };
                        if u64::from(count) * u64::from(element_bytes) != capacity {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
                                span,
                            );
                            return Some(self.error_type);
                        }
                        Some(target_resolved)
                    }
                    Type::Vector(target_elem, target_width) => {
                        let target_count = crate::literal_vector_width(target_width, self.types);
                        if target_count != Some(count) {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterBridgeWidthMismatch,
                                span,
                            );
                            return Some(self.error_type);
                        }
                        if self.register_bridge_element_allowed(elem, target_elem) {
                            Some(target_resolved)
                        } else {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::RegisterBridgeElementUnsupported,
                                span,
                            );
                            Some(self.error_type)
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Register window element widths the current rows admit: u16 and u32
    /// integer only.
    fn register_element_width_bytes(&self, elem: TypeId) -> Option<u8> {
        match self.types.get(self.resolve_inferred_type(elem)) {
            Type::SizedNumeric(Primitive::Int, NumericWidth::U16) => Some(2),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => Some(4),
            _ => None,
        }
    }

    /// Static byte length of a register-in source: a literal/index window, or
    /// a bounded `octeti<N>` value with a literal capacity.
    fn register_window_len(&self, source: &HirExpression, source_resolved: TypeId) -> Option<u64> {
        if let Some(len) = self.static_bytes_window_len(source) {
            return Some(len as u64);
        }
        match self.types.get(source_resolved) {
            Type::BoundedBytes { capacity } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(capacity) => Some(*capacity),
                _ => None,
            },
            _ => None,
        }
    }

    /// Bridge element set: numeric scalar → numeric scalar (number/float).
    fn register_bridge_element_allowed(&self, elem: TypeId, target_elem: TypeId) -> bool {
        let numeric = |ty: TypeId| {
            matches!(
                self.types.get(self.resolve_inferred_type(ty)),
                Type::Primitive(Primitive::Int | Primitive::Float)
                    | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            )
        };
        numeric(elem) && numeric(target_elem)
    }

    /// Reject primitive `↦` pairs with no single obvious meaning (byte
    /// reinterpretation, etc.). A list of anything but a bits marker is not
    /// text: `lista<T> ↦ textus` and `lista<T, magnitudo N> ↦ textus<M>` have
    /// no grammar row for any `T`; the byte buffer (`octeti`) is a distinct
    /// type and keeps its row. A registered user conversion row for the pair
    /// stays authoritative.
    pub(super) fn check_list_to_text_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(
            self.types.get(target_carrier),
            Type::Primitive(Primitive::String) | Type::BoundedString { .. }
        ) {
            return None;
        }
        let source = self.resolve_inferred_type(source_ty);
        let element = match self.types.get(source) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => *element,
            _ => return None,
        };
        let element = self.resolve_inferred_type(element);
        if matches!(
            self.types.get(element),
            Type::Bits(_)
                | Type::Primitive(Primitive::Bytes | Primitive::Value | Primitive::Unknown)
                | Type::Param(_)
                | Type::Infer(_)
        ) {
            return None;
        }
        if self
            .resolver
            .conversion_row_for(source, target_resolved)
            .is_some()
        {
            return None;
        }
        self.invalid_conversion(
            radix_diagnostics::DiagnosticId::ListToStringUnsupported,
            span,
        );
        Some(self.error_type)
    }

    /// Mirror of `check_list_to_text_conversion`: a string does
    /// not become a list of anything — the element type does not say which
    /// encoding it is. `textus ↦ lista<bN>` is the encoded text row and is
    /// handled earlier by `check_bits_text_conversion`; a registered user
    /// conversion row for the pair stays authoritative.
    pub(super) fn check_text_to_list_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(
            self.types.get(target_carrier),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            return None;
        }
        let source = self.resolve_inferred_type(source_ty);
        if !matches!(
            self.types.get(source),
            Type::Primitive(Primitive::String) | Type::BoundedString { .. }
        ) {
            return None;
        }
        if self
            .resolver
            .conversion_row_for(source, target_resolved)
            .is_some()
        {
            return None;
        }
        self.invalid_conversion(
            radix_diagnostics::DiagnosticId::StringToListUnsupported,
            span,
        );
        Some(self.error_type)
    }
}

/// Bit width of a non-native packed integer element (`u1`..`u63`, `i2`..`i63` excluding `{8, 16, 32}`).
fn packed_tensor_element_bits(ty: &Type) -> Option<u8> {
    match ty {
        Type::SizedNumeric(Primitive::Int, width) if width.is_non_native_int() => width
            .int_bit_width()
            .and_then(|bits| u8::try_from(bits).ok()),
        _ => None,
    }
}

/// Expected row-padded 32-bit word count for a statically shaped packed tensor.
fn packed_tensor_expected_words(
    shape: radix_types::IndexId,
    bits: u8,
    types: &radix_types::TypeTable,
) -> Option<u64> {
    let dims = radix_types::i64s_from_literal_index(shape, types)?;
    let u64_dims: Vec<u64> = dims
        .into_iter()
        .map(u64::try_from)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    radix_types::packed_tensor_word_count(&u64_dims, bits)
}

/// Exact element count of a list literal without spreads or holes.
fn static_array_literal_len(expr: &HirExpression) -> Option<usize> {
    let HirExpressionKind::Array(items) = &expr.kind else {
        return None;
    };
    if items
        .iter()
        .any(|item| !matches!(item, radix_hir::HirArrayElement::Expr(_)))
    {
        return None;
    }
    Some(items.len())
}
