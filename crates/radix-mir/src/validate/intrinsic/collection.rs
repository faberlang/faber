//! Collection-op dispatch, arity table, and list/map/set validation for MIR.
//!
//! `validate_collection_call` enforces the declarative arity contract for every
//! `MirCollectionOp` and routes each family to a focused validator helper (here
//! for lists/maps/sets, or in the sibling `elementwise`, `numeric`,
//! `sparse_interval`, `tensor`, `tensor_contracts`, and `text` modules).

use super::super::{FunctionScope, Validator};
use super::numeric::BinaryFloatMathMessages;
use crate::{MirCollectionOp, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{NumericWidth, Primitive, Type};

/// Declarative operand-count envelope for a [`MirCollectionOp`].
#[derive(Clone, Copy)]
enum CollectionArity {
    Exact(usize),
    Or(usize, usize),
    Range(usize, usize),
    AtLeast(usize),
}

const fn collection_arity(op: MirCollectionOp) -> CollectionArity {
    match op {
        MirCollectionOp::Length
        | MirCollectionOp::TextByteLen
        | MirCollectionOp::IsEmpty
        | MirCollectionOp::HeapPop
        | MirCollectionOp::HeapPeek
        | MirCollectionOp::HeapIsFull
        | MirCollectionOp::First
        | MirCollectionOp::Last
        | MirCollectionOp::RemoveFirst
        | MirCollectionOp::RemoveLast
        | MirCollectionOp::Reverse
        | MirCollectionOp::ReverseInPlace
        | MirCollectionOp::Sort
        | MirCollectionOp::Uppercase
        | MirCollectionOp::Lowercase
        | MirCollectionOp::Trim
        | MirCollectionOp::Absolute
        | MirCollectionOp::Signum
        | MirCollectionOp::Round
        | MirCollectionOp::Floor
        | MirCollectionOp::Ceiling
        | MirCollectionOp::Truncate
        | MirCollectionOp::Sum
        | MirCollectionOp::ArgMax
        | MirCollectionOp::ArgMin
        | MirCollectionOp::TensorRank
        | MirCollectionOp::TensorNorm
        | MirCollectionOp::TensorShape
        | MirCollectionOp::TensorFlatten
        | MirCollectionOp::TensorMaterialize
        | MirCollectionOp::TensorMean
        | MirCollectionOp::TensorNeg
        | MirCollectionOp::ArrayNeg
        | MirCollectionOp::ArrayNot
        | MirCollectionOp::TensorMath(_)
        | MirCollectionOp::SinCos
        | MirCollectionOp::ScalarMath(_)
        | MirCollectionOp::TensorGelu
        | MirCollectionOp::TensorRelu
        | MirCollectionOp::TensorSoftmax
        | MirCollectionOp::TensorTranspose
        | MirCollectionOp::SparseNonzeroCount
        | MirCollectionOp::SparseDensify
        | MirCollectionOp::IntervalLength
        | MirCollectionOp::IntervalMaterialize
        | MirCollectionOp::Keys
        | MirCollectionOp::Values
        | MirCollectionOp::CordCursor
        | MirCollectionOp::TextEscape
        | MirCollectionOp::MatchText
        | MirCollectionOp::MatchStart
        | MirCollectionOp::MatchEnd
        | MirCollectionOp::TensorCausalMaskedSoftmax => CollectionArity::Exact(1),
        MirCollectionOp::Argsort | MirCollectionOp::SliceFrom => CollectionArity::Exact(2),
        MirCollectionOp::ArrayAdd
        | MirCollectionOp::ArraySub
        | MirCollectionOp::ArrayMul
        | MirCollectionOp::ArrayDiv
        | MirCollectionOp::ArrayMod
        | MirCollectionOp::ArrayTrueDiv
        | MirCollectionOp::ArrayLt
        | MirCollectionOp::ArrayGt
        | MirCollectionOp::ArrayLtEq
        | MirCollectionOp::ArrayGtEq
        | MirCollectionOp::ArrayValueEq
        | MirCollectionOp::ArrayValueNotEq
        | MirCollectionOp::ArrayAnd
        | MirCollectionOp::ArrayOr
        | MirCollectionOp::Append
        | MirCollectionOp::HeapPush
        | MirCollectionOp::SortByKeys
        | MirCollectionOp::Compare
        | MirCollectionOp::AppendImmutable
        | MirCollectionOp::Delete
        | MirCollectionOp::Index
        | MirCollectionOp::Contains
        | MirCollectionOp::Union
        | MirCollectionOp::Intersection
        | MirCollectionOp::Difference
        | MirCollectionOp::SymmetricDifference
        | MirCollectionOp::IsSubset
        | MirCollectionOp::IsSuperset
        | MirCollectionOp::IsStrictSubset
        | MirCollectionOp::IsStrictSuperset
        | MirCollectionOp::Take
        | MirCollectionOp::TakeLast
        | MirCollectionOp::DropFirst
        | MirCollectionOp::ByteView
        | MirCollectionOp::ByteViewChecked
        | MirCollectionOp::StartsWith
        | MirCollectionOp::EndsWith
        | MirCollectionOp::Split
        | MirCollectionOp::Join
        | MirCollectionOp::Minimum
        | MirCollectionOp::Maximum
        | MirCollectionOp::Atan2
        | MirCollectionOp::Hypot
        | MirCollectionOp::Ldexp
        | MirCollectionOp::TensorLdexp
        | MirCollectionOp::TensorMath2(_)
        | MirCollectionOp::TensorSumAxis
        | MirCollectionOp::TensorLogSumExp
        | MirCollectionOp::TensorReshape
        | MirCollectionOp::TensorExpand
        | MirCollectionOp::TensorShift
        | MirCollectionOp::TensorCopyInto
        | MirCollectionOp::TensorGet
        | MirCollectionOp::TensorFill
        | MirCollectionOp::TensorAdd
        | MirCollectionOp::TensorSub
        | MirCollectionOp::TensorMul
        | MirCollectionOp::TensorMatMul
        | MirCollectionOp::TensorCruxEntropia
        | MirCollectionOp::TensorSsmScan
        | MirCollectionOp::TensorDiv
        | MirCollectionOp::TensorScatterAdd
        | MirCollectionOp::RegexMatches
        | MirCollectionOp::RegexFind
        | MirCollectionOp::RegexFindAll
        | MirCollectionOp::RegexSplit
        | MirCollectionOp::MatchGroup
        | MirCollectionOp::MatchNamed
        | MirCollectionOp::SparseGet
        | MirCollectionOp::IntervalIntersect
        | MirCollectionOp::IntervalUnion
        | MirCollectionOp::IntervalContains
        | MirCollectionOp::IntervalClamp => CollectionArity::Exact(2),
        MirCollectionOp::AppendEncodedBytes { .. } => CollectionArity::Exact(2),
        MirCollectionOp::Put
        | MirCollectionOp::Slice
        | MirCollectionOp::TextSliceBytes
        | MirCollectionOp::Replace
        | MirCollectionOp::RegexReplace
        | MirCollectionOp::RegexReplaceEach
        | MirCollectionOp::TensorSet
        | MirCollectionOp::TensorCreate
        | MirCollectionOp::TensorQuantizedMatMul
        | MirCollectionOp::TensorGroupedMatMul
        | MirCollectionOp::TensorSsmConv1d
        | MirCollectionOp::SparseSet
        | MirCollectionOp::Fma
        | MirCollectionOp::TensorFma
        | MirCollectionOp::TopK
        | MirCollectionOp::TensorIndexedGather
        | MirCollectionOp::TensorSliceVectorLoad
        | MirCollectionOp::Find => CollectionArity::Exact(3),
        MirCollectionOp::TensorIndexedScatter => CollectionArity::Exact(5),
        MirCollectionOp::TensorRmsNorm
        | MirCollectionOp::TensorRope
        | MirCollectionOp::TensorRopeHalf => CollectionArity::Exact(4),
        // [base, leading index, leading extent, source]: a contiguous window copy-into.
        MirCollectionOp::TensorSliceView => CollectionArity::Exact(4),
        // [base, offset, extent, value]: kernel rank-1 slice vector store.
        MirCollectionOp::TensorSliceVectorStore => CollectionArity::Exact(4),
        // [receiver, k, axis, descending]: per-slice top-k returning [values, indices].
        MirCollectionOp::TensorTopk => CollectionArity::Exact(4),
        // [receiver, starts, ends, steps, keeps, inclusives]: one entry per axis.
        MirCollectionOp::TensorSliceNd => CollectionArity::Exact(6),
        // [axis, p0, ..]: one axis constant and at least two peer tensors.
        MirCollectionOp::TensorConcat => CollectionArity::AtLeast(3),
        // [axis, index, dy, p0, ..]: two constants, the cotangent and at least two peers.
        MirCollectionOp::TensorSliceAxis => CollectionArity::AtLeast(5),
        // A caller-stated coalesce identity is an optional second scalar operand;
        // the no-identity static path carries only the tensor.
        MirCollectionOp::TensorMax | MirCollectionOp::TensorMin => CollectionArity::Or(1, 2),
        // Dense gather is [table, ids]; packed gather may add a GGML type-ID constant.
        // This arity allowance does not validate that constant's packing format.
        MirCollectionOp::TensorGather => CollectionArity::Or(2, 3),
        // Integer-target cross-entropy is [logits, ids] or [logits, ids, weights].
        MirCollectionOp::TensorCruxEntropiaInteger => CollectionArity::Or(2, 3),
        MirCollectionOp::TensorCruxEntropiaIntegerVjp => CollectionArity::Or(3, 4),
        MirCollectionOp::TensorLogSumExpVjp => CollectionArity::Exact(3),
        // A padded bounded-list snapshot adds fill after [seed, flat, shape]; the
        // unpadded form has no fill operand.
        MirCollectionOp::TensorFromFlat | MirCollectionOp::TensorSlice => CollectionArity::Or(3, 4),
        MirCollectionOp::Approximate => CollectionArity::Or(3, 5),
        MirCollectionOp::TensorLayerNorm => CollectionArity::Range(3, 5),
        // Attention variants carry different tensor-peer and shape/layout segments.
        // Only the broad operand-count envelope is checked here; the ABI contract owns
        // the interpretation of those segments.
        MirCollectionOp::TensorBatchedAttention => CollectionArity::Range(7, 16),
    }
}

impl Validator<'_, '_> {
    fn check_collection_arity(&mut self, op: MirCollectionOp, actual: usize, span: Span) {
        match collection_arity(op) {
            CollectionArity::Exact(expected) if actual != expected => {
                self.error(
                    span,
                    format!("collection {op:?} expects {expected} MIR arguments"),
                );
            }
            CollectionArity::Or(first, second) if actual != first && actual != second => {
                self.error(
                    span,
                    format!("collection {op:?} expects {first} or {second} MIR arguments"),
                );
            }
            CollectionArity::Range(lo, hi) if !(lo..=hi).contains(&actual) => {
                self.error(
                    span,
                    format!("collection {op:?} expects {lo}-{hi} MIR arguments"),
                );
            }
            CollectionArity::AtLeast(lo) if actual < lo => {
                self.error(
                    span,
                    format!("collection {op:?} expects at least {lo} MIR arguments"),
                );
            }
            CollectionArity::Exact(_)
            | CollectionArity::Or(_, _)
            | CollectionArity::Range(_, _)
            | CollectionArity::AtLeast(_) => {}
        }
    }

    /// Dispatch collection operations after checking their fixed or variable operand count.
    ///
    /// The receiver is argument zero. The enclosing runtime-call validator checks all operands
    /// and the declared result type; branches here impose selected operation-specific type, shape,
    /// constant, and mutation contracts. Failure to resolve a receiver skips dependent checks
    /// without clearing errors. This is not a complete source signature checker: several tensor
    /// branches require only tensor categories, and dynamic lengths/indices are not evaluated.
    /// Detailed compiler-owned device contracts are separate in `crate::abi::contract`; this
    /// method does not invoke them. The shared `require_exact` and assignability helpers compare
    /// semantic types, so passing these checks alone does not prove a device layout.
    pub(crate) fn validate_collection_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.check_collection_arity(op, call.args.len(), span);
        // An arity mismatch does not suppress checks on operands that are present. Each
        // branch must still guard its own accesses and avoid assuming a receiver resolved.
        let first_arg_ty = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span));
        match op {
            MirCollectionOp::Length => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Int),
                span,
                "collection length result is not numerus",
            ),
            MirCollectionOp::Compare => {
                self.validate_collection_compare(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::IsEmpty => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Bool),
                span,
                "collection is-empty result is not bivalens",
            ),
            MirCollectionOp::Find => self.validate_text_find(scope, first_arg_ty, call, span),
            MirCollectionOp::Contains => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Bool),
                span,
                "collection contains result is not bivalens",
            ),
            MirCollectionOp::HeapPush
            | MirCollectionOp::HeapPop
            | MirCollectionOp::HeapPeek
            | MirCollectionOp::HeapIsFull => {
                self.validate_heap_operation(scope, op, first_arg_ty, call, span);
            }
            MirCollectionOp::Append | MirCollectionOp::AppendImmutable => {
                self.validate_collection_append(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::AppendEncodedBytes { .. } => {
                self.validate_append_encoded_bytes(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Put => self.validate_collection_put(scope, first_arg_ty, call, span),
            MirCollectionOp::Delete => {
                self.validate_collection_delete(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Index => {
                self.validate_collection_index(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::First
            | MirCollectionOp::Last
            | MirCollectionOp::RemoveFirst
            | MirCollectionOp::RemoveLast => {
                self.validate_collection_edge_element(first_arg_ty, call, span);
            }
            MirCollectionOp::Reverse | MirCollectionOp::Sort => {
                self.validate_collection_preserve_elements(first_arg_ty, call, span);
            }
            MirCollectionOp::Argsort | MirCollectionOp::TopK => {}
            MirCollectionOp::SortByKeys => {
                self.validate_collection_sort_by_keys(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst => {
                self.validate_collection_copy_view(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Sum => self.validate_collection_sum(first_arg_ty, call, span),
            MirCollectionOp::ArgMax | MirCollectionOp::ArgMin => {
                self.validate_collection_arg_extrema(first_arg_ty, call, span);
            }
            MirCollectionOp::ReverseInPlace => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Void),
                span,
                "collection reverse-in-place does not return vacuum",
            ),
            MirCollectionOp::Keys | MirCollectionOp::Values => {
                self.validate_map_snapshot_call(first_arg_ty, call.return_ty, span, op);
            }
            MirCollectionOp::Union
            | MirCollectionOp::Intersection
            | MirCollectionOp::Difference
            | MirCollectionOp::SymmetricDifference => {
                self.validate_set_algebra(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::IsSubset
            | MirCollectionOp::IsSuperset
            | MirCollectionOp::IsStrictSubset
            | MirCollectionOp::IsStrictSuperset => {
                self.validate_set_predicate(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Slice => {
                self.validate_collection_slice(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::SliceFrom => {
                self.validate_text_slice_from(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TextSliceBytes => {
                self.validate_text_slice_bytes(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TextByteLen => {
                self.validate_text_byte_len(first_arg_ty, call, span);
            }
            MirCollectionOp::ByteView | MirCollectionOp::ByteViewChecked => {
                self.validate_collection_byte_view(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::StartsWith | MirCollectionOp::EndsWith => {
                self.validate_text_predicate(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::RegexMatches => {
                self.validate_regex_matches(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::RegexFind
            | MirCollectionOp::RegexFindAll
            | MirCollectionOp::RegexSplit
            | MirCollectionOp::MatchText
            | MirCollectionOp::MatchStart
            | MirCollectionOp::MatchEnd
            | MirCollectionOp::MatchGroup
            | MirCollectionOp::MatchNamed => {
                self.validate_regex_match_call(scope, op, first_arg_ty, call, span);
            }
            MirCollectionOp::RegexReplace | MirCollectionOp::TextEscape => {
                self.validate_regex_text_call(scope, op, first_arg_ty, call, span);
            }
            MirCollectionOp::RegexReplaceEach => {
                self.validate_regex_replace_each_call(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Uppercase | MirCollectionOp::Lowercase | MirCollectionOp::Trim => {
                self.validate_text_transform(first_arg_ty, call, span);
            }
            MirCollectionOp::Split => self.validate_text_split(scope, first_arg_ty, call, span),
            MirCollectionOp::Join => self.validate_list_join(scope, first_arg_ty, call, span),
            MirCollectionOp::Replace => self.validate_text_replace(scope, first_arg_ty, call, span),
            MirCollectionOp::CordCursor => self.validate_cord_cursor(first_arg_ty, call, span),
            MirCollectionOp::ScalarMath(function) => {
                self.validate_scalar_math(function, first_arg_ty, call, span);
            }
            MirCollectionOp::SinCos => self.validate_sincos(first_arg_ty, call, span),
            MirCollectionOp::Atan2 => self.validate_binary_float_math(
                scope,
                first_arg_ty,
                call,
                span,
                &BinaryFloatMathMessages {
                    receiver: "atan2 receiver is not fractus",
                    operand: "atan2 operand type mismatch",
                    result: "atan2 result type mismatch",
                },
            ),
            MirCollectionOp::Hypot => self.validate_binary_float_math(
                scope,
                first_arg_ty,
                call,
                span,
                &BinaryFloatMathMessages {
                    receiver: "hypot receiver is not fractus",
                    operand: "hypot operand type mismatch",
                    result: "hypot result type mismatch",
                },
            ),
            MirCollectionOp::Ldexp => self.validate_ldexp(scope, first_arg_ty, call, span),
            MirCollectionOp::Fma => self.validate_fma(scope, first_arg_ty, call, span),
            MirCollectionOp::Absolute | MirCollectionOp::Signum => {
                self.validate_abs_or_sign(op, first_arg_ty, call, span);
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                self.validate_numeric_clamp(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Approximate => {
                self.validate_approximate(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::Round
            | MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Truncate => {
                self.validate_numeric_rounding(first_arg_ty, call, span);
            }
            MirCollectionOp::ArrayNeg | MirCollectionOp::ArrayNot => {
                self.validate_array_unary_elementwise(first_arg_ty, call, span);
            }
            MirCollectionOp::ArrayAdd
            | MirCollectionOp::ArraySub
            | MirCollectionOp::ArrayMul
            | MirCollectionOp::ArrayDiv
            | MirCollectionOp::ArrayMod
            | MirCollectionOp::ArrayTrueDiv
            | MirCollectionOp::ArrayLt
            | MirCollectionOp::ArrayGt
            | MirCollectionOp::ArrayLtEq
            | MirCollectionOp::ArrayGtEq
            | MirCollectionOp::ArrayValueEq
            | MirCollectionOp::ArrayValueNotEq
            | MirCollectionOp::ArrayAnd
            | MirCollectionOp::ArrayOr => {
                self.validate_array_binary_elementwise(scope, op, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorLogSumExp | MirCollectionOp::TensorLogSumExpVjp => {
                let shape = crate::abi::recipe_shape::LogSumExpCall::of(op, &call.args).and_then(
                    |operands| {
                        let upstream_ty = operands
                            .upstream
                            .and_then(|operand| self.validate_operand(scope, operand, span));
                        operands.shape(call.return_ty, self.context, |operand| {
                            if std::ptr::eq(operand, operands.input) {
                                first_arg_ty
                            } else {
                                upstream_ty
                            }
                        })
                    },
                );
                if shape.is_none() {
                    self.error(span, "logsumexp requires f32 tensors, a constant in-range axis, and matching reduced and full shapes");
                }
            }
            MirCollectionOp::TensorSumAxis => {
                self.validate_tensor_sum_axis(first_arg_ty, call, span);
            }
            MirCollectionOp::TensorRank => self.validate_tensor_rank(first_arg_ty, call, span),
            // The compiler-owned attention operation gets only the broad arity check here.
            // Device launch/shape admission queries in crate::abi::contract inspect its packed
            // tensor/constant segments separately; structural MIR validation does not call them.
            MirCollectionOp::TensorBatchedAttention => {}
            MirCollectionOp::TensorNorm => self.validate_tensor_norm_op(first_arg_ty, call, span),
            MirCollectionOp::TensorShape => self.validate_tensor_shape_op(first_arg_ty, call, span),
            MirCollectionOp::TensorFlatten => {
                self.validate_tensor_flatten(first_arg_ty, call, span);
            }
            MirCollectionOp::TensorMaterialize => {
                self.validate_tensor_materialize(first_arg_ty, call, span);
            }
            MirCollectionOp::TensorExpand => self.validate_tensor_expand(scope, call, span),
            MirCollectionOp::TensorCopyInto => self.validate_tensor_copy_into(scope, call, span),
            MirCollectionOp::TensorSliceView => self.validate_tensor_slice_view(scope, call, span),
            MirCollectionOp::TensorSliceVectorLoad => {
                self.validate_tensor_slice_vector_load(scope, call, span);
            }
            MirCollectionOp::TensorSliceVectorStore => {
                self.validate_tensor_slice_vector_store(scope, call, span);
            }
            MirCollectionOp::TensorTopk => {
                self.validate_tensor_topk(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorShift => {
                self.validate_tensor_shift(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorAdd
            | MirCollectionOp::TensorSub
            | MirCollectionOp::TensorMul
            | MirCollectionOp::TensorDiv => {
                self.validate_tensor_binary_arithmetic(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorReshape
            | MirCollectionOp::TensorCreate
            | MirCollectionOp::TensorFromFlat
            | MirCollectionOp::TensorSlice
            | MirCollectionOp::TensorMatMul
            | MirCollectionOp::TensorNeg
            | MirCollectionOp::TensorMath(_)
            | MirCollectionOp::TensorMath2(_)
            | MirCollectionOp::TensorLdexp
            | MirCollectionOp::TensorFma
            | MirCollectionOp::TensorGelu
            | MirCollectionOp::TensorRelu
            | MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorTranspose
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorQuantizedMatMul
            | MirCollectionOp::TensorGroupedMatMul
            | MirCollectionOp::TensorSsmConv1d
            | MirCollectionOp::TensorSsmScan => {
                self.validate_tensor_category_pair(first_arg_ty, call, span);
            }
            MirCollectionOp::TensorSliceNd => self.validate_tensor_slice_nd(scope, call, span),
            MirCollectionOp::TensorConcat | MirCollectionOp::TensorSliceAxis => {
                self.validate_tensor_concat(op, scope, call, span)
            }
            MirCollectionOp::TensorGet => self.validate_tensor_get(first_arg_ty, call, span),
            MirCollectionOp::TensorSet => self.validate_tensor_set(first_arg_ty, call, span),
            MirCollectionOp::TensorFill => self.validate_tensor_fill(first_arg_ty, call, span),
            MirCollectionOp::TensorMean
            | MirCollectionOp::TensorMax
            | MirCollectionOp::TensorMin => {
                self.validate_tensor_reduction(op, scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorCruxEntropia => {
                self.validate_tensor_cross_entropy(first_arg_ty, call, span);
            }
            MirCollectionOp::TensorCruxEntropiaInteger
            | MirCollectionOp::TensorCruxEntropiaIntegerVjp => {
                self.validate_tensor_cross_entropy_integer(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorLayerNorm => {
                self.validate_tensor_layernorm(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorRmsNorm => {
                self.validate_tensor_rms_norm(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf => {
                self.validate_tensor_rope(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorGather => {
                self.validate_tensor_gather(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorIndexedGather | MirCollectionOp::TensorIndexedScatter => {
                self.validate_tensor_indexed(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::TensorScatterAdd => {
                self.validate_tensor_scatter_add(scope, call, span);
            }
            MirCollectionOp::SparseNonzeroCount => {
                self.validate_sparse_nonzero_count(first_arg_ty, call, span);
            }
            MirCollectionOp::SparseDensify => {
                self.validate_sparse_densify(first_arg_ty, call, span);
            }
            MirCollectionOp::SparseGet => self.validate_sparse_get(first_arg_ty, call, span),
            MirCollectionOp::SparseSet => self.validate_sparse_set(scope, first_arg_ty, call, span),
            MirCollectionOp::IntervalLength => {
                self.validate_interval_length(first_arg_ty, call, span);
            }
            MirCollectionOp::IntervalContains => {
                self.validate_interval_contains(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion => {
                self.validate_interval_algebra(scope, first_arg_ty, call, span);
            }
            MirCollectionOp::IntervalClamp => self.validate_interval_clamp(scope, call, span),
            MirCollectionOp::IntervalMaterialize => {
                self.validate_interval_materialize(first_arg_ty, call, span);
            }
        }
    }

    fn validate_collection_compare(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Int),
            span,
            "collection compare result is not numerus",
        );
        let second_arg_ty = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span));
        if let (Some(lhs), Some(rhs)) = (first_arg_ty, second_arg_ty) {
            self.require_assignable(rhs, lhs, span, "collection compare operands differ");
        }
    }

    fn validate_heap_operation(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        receiver: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver) = receiver else { return };
        let types = &self.context.types;
        let receiver = types.peel_access_marker(receiver.semantic_id()).1;
        let Type::Heap {
            element, capacity, ..
        } = *types.get(receiver)
        else {
            self.error(span, "priority operation requires a heap receiver");
            return;
        };
        let element = MirType::semantic(element);
        match op {
            MirCollectionOp::HeapPush => {
                self.require_exact(
                    call.return_ty,
                    self.primitive(Primitive::Void),
                    span,
                    "heap push must return void",
                );
                if let Some(item) = call.args.get(1)
                    && let Some(item_ty) = self.validate_operand(scope, item, span)
                {
                    self.require_assignable_or_fitting_constant(
                        item,
                        item_ty,
                        element,
                        span,
                        "heap item type mismatch",
                    );
                }
            }
            MirCollectionOp::HeapIsFull => {
                if capacity.is_none() {
                    self.error(span, "heap fullness check requires a bounded heap");
                }
                self.require_exact(
                    call.return_ty,
                    self.primitive(Primitive::Bool),
                    span,
                    "heap fullness result must be bool",
                );
            }
            _ => {
                if !self
                    .context
                    .types
                    .nullable_inner(call.return_ty.semantic_id())
                    .is_some_and(|inner| self.context.types.equals(inner, element.semantic_id()))
                {
                    self.error(span, "heap read must return an optional element");
                }
            }
        }
    }

    fn validate_collection_append(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let (Some(collection_ty), Some(value)) = (first_arg_ty, call.args.get(1)) else {
            return;
        };
        let value_ty = self.validate_operand(scope, value, span);
        if let (Some(element_ty), Some(value_ty)) =
            (self.collection_element_ty(collection_ty), value_ty)
        {
            self.require_assignable_or_fitting_constant(
                value,
                value_ty,
                element_ty,
                span,
                "collection append value type mismatch",
            );
        }
    }

    /// The ruled direct encode: a dynamic `list<b8>` receiver, a 2, 4 or 8 byte sized
    /// numeric operand, and a `vacuum` result.
    fn validate_append_encoded_bytes(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let element = match self.type_kind(receiver_ty) {
            Type::Array(element) => Some(*element),
            _ => None,
        };
        let Some(element) = element else {
            self.error(span, "encoded byte append receiver is not a list");
            return;
        };
        if !matches!(
            self.type_kind(MirType::semantic(element)),
            Type::Bits(radix_types::BitsWidth::B8)
        ) {
            self.error(span, "encoded byte append receiver is not a list of b8");
        }
        if let Some(arg) = call.args.get(1)
            && let Some(actual_ty) = self.validate_operand(scope, arg, span)
        {
            let width = match self.type_kind(actual_ty) {
                Type::SizedNumeric(_, width) => Some(width),
                _ => None,
            };
            let encoded = matches!(
                width,
                Some(
                    radix_types::NumericWidth::I16
                        | radix_types::NumericWidth::U16
                        | radix_types::NumericWidth::I32
                        | radix_types::NumericWidth::U32
                        | radix_types::NumericWidth::I64
                        | radix_types::NumericWidth::U64
                        | radix_types::NumericWidth::F32
                        | radix_types::NumericWidth::F64
                )
            );
            if !encoded {
                self.error(
                    span,
                    "encoded byte append value is not a 2, 4 or 8 byte sized number",
                );
            }
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "encoded byte append result type mismatch",
        );
    }

    fn validate_collection_put(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "collection put does not return vacuum",
        );
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        let (Type::Map(key_ty, value_ty) | Type::Ledger(key_ty, value_ty)) =
            self.type_kind(collection_ty)
        else {
            self.error(span, "collection put receiver is not a map");
            return;
        };
        let key_ty = MirType::semantic(*key_ty);
        let value_ty = MirType::semantic(*value_ty);
        if let Some(key) = call.args.get(1)
            && let Some(arg_ty) = self.validate_operand(scope, key, span)
        {
            self.require_assignable_or_fitting_constant(
                key,
                arg_ty,
                key_ty,
                span,
                "collection put key type mismatch",
            );
        }
        if let Some(value) = call.args.get(2)
            && let Some(arg_ty) = self.validate_operand(scope, value, span)
        {
            self.require_assignable_or_fitting_constant(
                value,
                arg_ty,
                value_ty,
                span,
                "collection put value type mismatch",
            );
        }
    }

    fn validate_collection_delete(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "collection delete result is not bivalens",
        );
        let (Some(collection_ty), Some(value)) = (first_arg_ty, call.args.get(1)) else {
            return;
        };
        let Some(value_ty) = self.validate_operand(scope, value, span) else {
            return;
        };
        let expected = match self.type_kind(collection_ty) {
            Type::Map(key, _) | Type::Ledger(key, _) => Some((
                MirType::semantic(*key),
                "collection delete key type mismatch",
            )),
            Type::Set(inner) => Some((
                MirType::semantic(*inner),
                "collection delete element type mismatch",
            )),
            _ => None,
        };
        if let Some((expected_ty, message)) = expected {
            self.require_assignable_or_fitting_constant(
                value,
                value_ty,
                expected_ty,
                span,
                message,
            );
        } else {
            self.error(span, "collection delete receiver is not map or set");
        }
    }

    fn validate_collection_index(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let (Some(collection_ty), Some(index)) = (first_arg_ty, call.args.get(1)) else {
            return;
        };
        let index_ty = self.validate_operand(scope, index, span);
        let result_ty =
            self.project_index(collection_ty, index_ty.map(|ty| (index, ty)), span, true);
        if let Some(result_ty) = result_ty {
            self.require_assignable(
                result_ty,
                call.return_ty,
                span,
                "collection index result type mismatch",
            );
        }
    }

    fn validate_collection_edge_element(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        let Some(element_ty) = self.collection_element_ty(collection_ty) else {
            return;
        };
        match self.type_kind(call.return_ty) {
            Type::Option(inner) => {
                self.require_assignable(
                    MirType::semantic(*inner),
                    element_ty,
                    span,
                    "collection first/last/remove result is not an option of the element type",
                );
            }
            _ => self.require_assignable(
                call.return_ty,
                element_ty,
                span,
                "collection first/last/remove result type mismatch",
            ),
        }
    }

    fn validate_collection_preserve_elements(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        // Reverse/sort preserve the element type; the receiver's
        // exact-bounds literal shape (BoundedArray) does not carry
        // onto the ArrayInner result. Compare element types and
        // fall back to the whole-type check for non-collections.
        match (
            self.collection_element_ty(call.return_ty),
            self.collection_element_ty(collection_ty),
        ) {
            (Some(result_elem), Some(receiver_elem)) => {
                self.require_assignable(
                    result_elem,
                    receiver_elem,
                    span,
                    "collection reverse/sort result type mismatch",
                );
            }
            _ => {
                self.require_assignable(
                    call.return_ty,
                    collection_ty,
                    span,
                    "collection reverse/sort result type mismatch",
                );
            }
        }
    }

    fn validate_collection_sort_by_keys(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        let keys_ty = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span));
        if keys_ty
            .and_then(|ty| self.collection_element_ty(ty))
            .is_none()
        {
            self.error(span, "collection sort_by_keys keys are not a lista");
        }
        match (
            self.collection_element_ty(call.return_ty),
            self.collection_element_ty(collection_ty),
        ) {
            (Some(result_elem), Some(receiver_elem)) => self.require_assignable(
                result_elem,
                receiver_elem,
                span,
                "collection sort_by_keys result type mismatch",
            ),
            _ => self.error(span, "collection sort_by_keys receiver is not a lista"),
        }
    }

    fn validate_collection_copy_view(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(collection_ty) = first_arg_ty {
            // A fixed-width receiver (BoundedArray) yields an
            // ArrayInner copy/view: only the element type carries.
            let (Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) =
                self.type_kind(collection_ty)
            else {
                self.error(span, "list copy/view receiver is not a lista");
                return;
            };
            match (
                self.collection_element_ty(call.return_ty),
                self.collection_element_ty(collection_ty),
            ) {
                (Some(result_elem), Some(receiver_elem)) => self.require_assignable(
                    result_elem,
                    receiver_elem,
                    span,
                    "list copy/view result type mismatch",
                ),
                _ => self.require_assignable(
                    call.return_ty,
                    collection_ty,
                    span,
                    "list copy/view result type mismatch",
                ),
            }
        }
        if let Some(count) = call.args.get(1)
            && let Some(count_ty) = self.validate_operand(scope, count, span)
        {
            self.require_exact(
                count_ty,
                self.primitive(Primitive::Int),
                span,
                "list copy/view count is not numerus",
            );
        }
    }

    fn validate_collection_sum(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        let (inner, tensor_receiver) = match self.type_kind(collection_ty) {
            Type::Array(inner) => (*inner, false),
            Type::Tensor(inner, _) => (*inner, true),
            _ => {
                self.error(span, "collection sum receiver is not a lista or tensor");
                return;
            }
        };
        let element_ty = MirType::semantic(inner);
        // A complex tensor cell is a numeric sum element, matching the checker's
        // admission: the bridge sums its component pair and re-rounds the result
        // to the declared component format, so the result type is the cell type.
        // A flat lista keeps numeric-only elements, matching the checker and
        // the list-sum lowering.
        let complex_tensor_cell =
            tensor_receiver && self.context.types.complex_component(inner).is_some();
        if !self.is_numeric_type(element_ty) && !complex_tensor_cell {
            self.error(span, "collection sum element is not numeric");
            return;
        }
        // A `wrapping` or `saturating` word sums exactly like its
        // width, so a plain integer that holds the word's range is a
        // valid result: the store applies the word's policy.
        if !self.word_sum_widens(element_ty, call.return_ty) {
            self.require_assignable(
                element_ty,
                call.return_ty,
                span,
                "collection sum result type mismatch",
            );
        }
    }

    fn validate_collection_arg_extrema(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Optional index results can represent an empty collection without a numeric
        // sentinel. Require that representation here; choosing the winning element
        // and returning absence on empty input belong to execution.
        let Some(collection_ty) = first_arg_ty else {
            return;
        };
        let inner = match self.type_kind(collection_ty) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. } => *inner,
            _ => {
                self.error(span, "collection argmax/argmin receiver is not a lista");
                return;
            }
        };
        if !self.is_numeric_type(MirType::semantic(inner)) {
            self.error(span, "collection argmax/argmin element is not numeric");
            return;
        }
        match self.type_kind(call.return_ty) {
            Type::Option(index)
                if self
                    .context
                    .types
                    .equals(*index, self.context.types.primitive(Primitive::Int)) => {}
            _ => self.error(
                span,
                "collection argmax/argmin result is not signatus ∪ nihil",
            ),
        }
    }

    /// Check key/value snapshot result categories for a map or ledger receiver.
    ///
    /// Only `Keys` and `Values` are handled; other operations do nothing. `collection_ty == None`
    /// skips checks after absent/failed receiver resolution. A result must be an unbounded array,
    /// and its element type must be assignable to the selected map key/value type (that is the
    /// direction checked here, not exact type equality). No iteration or ordering is performed.
    pub(crate) fn validate_map_snapshot_call(
        &mut self,
        collection_ty: Option<MirType>,
        result_ty: MirType,
        span: Span,
        op: MirCollectionOp,
    ) {
        let (receiver_msg, array_msg, element_msg) = match op {
            MirCollectionOp::Keys => (
                "collection keys receiver is not a map",
                "collection keys result is not an array",
                "collection keys result is not an array of the map key type",
            ),
            MirCollectionOp::Values => (
                "collection values receiver is not a map",
                "collection values result is not an array",
                "collection values result is not an array of the map value type",
            ),
            _ => return,
        };
        let Some(collection_ty) = collection_ty else {
            return;
        };
        let element_ty = match self.type_kind(collection_ty) {
            Type::Map(key, _) | Type::Ledger(key, _) if matches!(op, MirCollectionOp::Keys) => *key,
            Type::Map(_, value) | Type::Ledger(_, value)
                if matches!(op, MirCollectionOp::Values) =>
            {
                *value
            }
            _ => {
                self.error(span, receiver_msg);
                return;
            }
        };
        match self.type_kind(result_ty) {
            Type::Array(inner) => self.require_assignable(
                MirType::semantic(*inner),
                MirType::semantic(element_ty),
                span,
                element_msg,
            ),
            _ => self.error(span, array_msg),
        }
    }

    fn validate_set_algebra(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let (Some(collection_ty), Some(other)) = (first_arg_ty, call.args.get(1)) else {
            return;
        };
        let other_ty = self.validate_operand(scope, other, span);
        if !matches!(self.type_kind(collection_ty), Type::Set(_)) {
            self.error(span, "set algebra receiver is not a set");
        }
        if let Some(other_ty) = other_ty {
            self.require_assignable(
                other_ty,
                collection_ty,
                span,
                "set algebra argument type mismatch",
            );
        }
        self.require_assignable(
            collection_ty,
            call.return_ty,
            span,
            "set algebra result type mismatch",
        );
    }

    fn validate_set_predicate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "set predicate result is not bivalens",
        );
        let (Some(collection_ty), Some(other)) = (first_arg_ty, call.args.get(1)) else {
            return;
        };
        let other_ty = self.validate_operand(scope, other, span);
        if !matches!(
            self.type_kind(collection_ty),
            Type::Set(_) | Type::Range(..)
        ) {
            self.error(span, "inclusion predicate receiver is not a set or range");
        }
        if let Some(other_ty) = other_ty {
            self.require_assignable(
                other_ty,
                collection_ty,
                span,
                "inclusion predicate argument type mismatch",
            );
        }
    }

    fn validate_collection_slice(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty {
            self.validate_slice_receiver_and_result(receiver_ty, call.return_ty, span);
        }
        for arg in call.args.iter().skip(1).take(2) {
            if let Some(arg_ty) = self.validate_operand(scope, arg, span) {
                self.require_exact(
                    arg_ty,
                    self.primitive(Primitive::Int),
                    span,
                    "slice index is not numerus",
                );
            }
        }
    }

    /// Check the checked byte view: `[byte_list, offset]`, a runtime `numerus` offset.
    ///
    /// The receiver is the byte list the window stays bound to; only that list (packed
    /// `octeti` or a list of `b8`) has the addressable byte storage the view aliases, so
    /// a view over a scalar or a wider element type is refused here. The static window
    /// length belongs to the result type, so it has no operand and no independent arity.
    /// Whether the window fits is a run-time bounds question for the target's
    /// alternate-exit edge, not a static MIR invariant.
    fn validate_collection_byte_view(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty {
            if !self.is_byte_list_or_immutable_ref(receiver_ty) {
                self.error(span, "byte view receiver is not a byte list");
            }
        }
        if let Some(offset_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_exact(
                offset_ty,
                self.primitive(Primitive::Int),
                span,
                "byte view offset is not numerus",
            );
        }
    }

    fn is_byte_list_or_immutable_ref(&self, ty: MirType) -> bool {
        match self.type_kind(ty) {
            Type::Ref(radix_types::SemanticMutability::Immutable, inner) => {
                self.is_byte_list(MirType::semantic(*inner))
            }
            _ => self.is_byte_list(ty),
        }
    }

    /// The byte-list receiver contract: a packed byte buffer (`octeti`, bounded or not),
    /// or a list whose element is the `b8` bit type.
    fn is_byte_list(&self, ty: MirType) -> bool {
        match self.type_kind(ty) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => matches!(
                self.type_kind(MirType::semantic(*element)),
                Type::Bits(radix_types::BitsWidth::B8)
            ),
            _ => false,
        }
    }

    fn validate_slice_receiver_and_result(
        &mut self,
        receiver_ty: MirType,
        return_ty: MirType,
        span: Span,
    ) {
        match self.type_kind(receiver_ty) {
            Type::Primitive(Primitive::String) | Type::BoundedString { .. } => {
                self.require_assignable(
                    return_ty,
                    self.primitive(Primitive::String),
                    span,
                    "text slice result is not textus",
                );
            }
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
                self.require_assignable(
                    return_ty,
                    self.primitive(Primitive::Ascii),
                    span,
                    "ascii slice result is not ascii",
                );
            }
            Type::Array(_) => {
                self.require_assignable(
                    return_ty,
                    receiver_ty,
                    span,
                    "list slice result type mismatch",
                );
            }
            // A standalone non-empty list literal types as the
            // exact-length witness `list<T, magnitudo N>`. Slicing it yields
            // the unbounded list of the same element type.
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                match self.type_kind(return_ty) {
                    Type::Array(inner)
                        if self.context.types.as_table().equals(*inner, *element) => {}
                    _ => self.error(span, "list slice result type mismatch"),
                }
            }
            // A byte buffer (`lista<b8>` bounded or not) slices to its
            // numeric view: the semantic recipes expose the element as an
            // unsigned byte, so the result is the unbounded `lista<u8>`.
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
                let byte = self
                    .context
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::U8);
                match (self.type_kind(return_ty), byte) {
                    (Type::Array(inner), Some(byte)) if *inner == byte => {}
                    _ => self.error(span, "list slice result type mismatch"),
                }
            }
            _ => self.error(span, "slice receiver is not textus or lista"),
        }
    }
}
