//! Aggregate construction, container/scalar collection-operation dispatch, projection reads,
//! and host tensor bridge lowering.

use cranelift_codegen::ir::InstBuilder;

use super::{
    Decline, FunctionLower, Lowered, MirCollectionOp, MirOperand, MirPlace, Rep, Value, abi, lift,
};

mod aggregate;
mod byte_ref;
mod interval;
mod list;
mod map;
mod projection;
mod scalar;
mod tensor;
mod tensor_ops;
mod tensor_topk;
mod text;

pub(crate) use tensor_ops::scaled_contraction_supported;

#[cfg(test)]
#[path = "collections_test.rs"]
mod collections_test;

#[cfg(test)]
#[path = "collections_compare_test.rs"]
mod collections_compare_test;

impl FunctionLower<'_, '_> {
    /// Dispatch lifts before carrier-specific operations.
    pub(super) fn collection_op(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("collection arity"));
        };
        if self
            .operand_rep(receiver)
            .is_ok_and(|rep| rep == Rep::ByteRef)
            || (op == MirCollectionOp::Compare
                && args.get(1).is_some_and(|other| {
                    self.operand_rep(other).is_ok_and(|rep| rep == Rep::ByteRef)
                }))
        {
            return self.collection_byte_ref(destination, op, args);
        }
        if let Some(lift) = lift::list_lift(op) {
            return self.list_lift(destination, lift, args);
        }
        let (handle, rep) = if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
            self.scalar_wide(receiver)?
        } else {
            self.scalar(receiver)?
        };
        self.collection_scalar(destination, op, args, receiver, handle, rep)
    }

    fn collection_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        if rep == Rep::PackedBytes {
            return self.collection_packed_byte_list(destination, op, args, receiver, handle);
        }
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Tensor) => {
                let count = self.call_runtime(&abi::device::TENSOR_LENGTH, &[handle])?;
                self.finish_collection(destination, (count, Rep::Int))
            }
            (MirCollectionOp::TensorMax | MirCollectionOp::TensorMin, Rep::Tensor) => {
                self.collection_tensor_extremum(destination, op, args, handle)
            }
            (MirCollectionOp::Sum, Rep::Tensor) => {
                self.collection_tensor_sum(destination, receiver, handle)
            }
            (
                MirCollectionOp::Absolute
                | MirCollectionOp::Signum
                | MirCollectionOp::Minimum
                | MirCollectionOp::Maximum
                | MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate
                | MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Sqrt),
                Rep::Dec,
            ) => self.collection_decimal(destination, op, args, handle),
            (
                MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate,
                Rep::Float,
            ) => self.collection_floor_scalar(destination, op, handle),
            (MirCollectionOp::Absolute, Rep::Int) => {
                self.collection_absolute_int(destination, handle)
            }
            (MirCollectionOp::Absolute, Rep::Inf) => {
                self.collection_absolute_inf(destination, handle)
            }
            (MirCollectionOp::Absolute, Rep::WideInt(width)) => {
                self.collection_absolute_wide(destination, handle, width)
            }
            (MirCollectionOp::Absolute, Rep::Float) => {
                self.collection_absolute_float(destination, handle)
            }
            (MirCollectionOp::Signum, Rep::Int) => self.collection_signum_int(destination, handle),
            (MirCollectionOp::Signum, Rep::Inf) => self.collection_sign_inf(destination, handle),
            (MirCollectionOp::Signum, Rep::WideInt(width)) => {
                self.collection_sign_wide(destination, handle, width)
            }
            (
                MirCollectionOp::Minimum | MirCollectionOp::Maximum,
                Rep::Int | Rep::Float | Rep::Inf | Rep::WideInt(_),
            ) => self.collection_minimum_scalar(destination, op, args, handle, rep),
            (MirCollectionOp::Compare, Rep::Int | Rep::Float | Rep::Text | Rep::WideInt(_)) => {
                self.collection_compare_scalar(destination, args, handle, rep)
            }
            (MirCollectionOp::Signum, Rep::Float) => {
                self.collection_signum_float(destination, handle)
            }
            (MirCollectionOp::ScalarMath(function), Rep::Float | Rep::Int) => {
                self.collection_scalar_math(destination, handle, rep, function)
            }
            (
                MirCollectionOp::Approximate,
                Rep::Float | Rep::Int | Rep::Dec | Rep::Inf | Rep::WideInt(_),
            ) => self.collection_approximate_scalar(destination, args),
            (MirCollectionOp::SinCos, Rep::Float) if args.len() == 1 => {
                self.collection_sincos(destination, handle)
            }
            (MirCollectionOp::Atan2, Rep::Float) => {
                self.collection_atan2_scalar(destination, args, handle)
            }
            (MirCollectionOp::Hypot, Rep::Float) => {
                self.collection_hypot_scalar(destination, args, handle)
            }
            (MirCollectionOp::Ldexp, Rep::Float) => {
                self.collection_ldexp_scalar(destination, args, handle)
            }
            (MirCollectionOp::Fma, Rep::Float) => {
                self.collection_fma_scalar(destination, args, handle)
            }
            _ => self.collection_pattern(destination, op, args, receiver, handle, rep),
        }
    }

    fn collection_pattern(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (
                MirCollectionOp::RegexMatches
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit,
                Rep::Regex,
            ) => self.collection_query_regex(destination, op, args, handle),
            (MirCollectionOp::RegexReplace | MirCollectionOp::RegexReplaceEach, Rep::Regex) => {
                self.collection_replace_regex(destination, op, args, handle)
            }
            (
                MirCollectionOp::MatchText
                | MirCollectionOp::MatchStart
                | MirCollectionOp::MatchEnd,
                Rep::Match,
            ) => self.collection_query_match(destination, op, handle),
            (MirCollectionOp::MatchGroup | MirCollectionOp::MatchNamed, Rep::Match) => {
                self.collection_select_match(destination, op, args, handle)
            }
            _ => self.collection_interval(destination, op, args, receiver, handle, rep),
        }
    }

    fn collection_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IntervalClamp, Rep::Int) => {
                self.collection_clamp_int(destination, args, handle)
            }
            (MirCollectionOp::IntervalClamp, Rep::Tuple) => {
                self.collection_interval_clamp(destination, args, handle)
            }
            (MirCollectionOp::IntervalLength | MirCollectionOp::IntervalContains, Rep::Tuple) => {
                self.collection_query_interval(destination, op, args, handle)
            }
            (MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion, Rep::Tuple) => {
                self.collection_combine_intervals(destination, op, args, handle)
            }
            (
                MirCollectionOp::IsSubset
                | MirCollectionOp::IsSuperset
                | MirCollectionOp::IsStrictSubset
                | MirCollectionOp::IsStrictSuperset,
                Rep::Tuple,
            ) => self.collection_interval_relation(destination, op, args, receiver, handle),
            (MirCollectionOp::IntervalMaterialize, Rep::Tuple) => {
                self.collection_materialize_interval(destination, handle)
            }
            _ => self.collection_list(destination, op, args, receiver, handle, rep),
        }
    }

    pub(in crate::lower) fn collection_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::List | Rep::Matrix) => {
                let ty = self.operand_type(receiver).ok();
                if let Some(ty) = ty.filter(|ty| {
                    matches!(
                        self.state.input.types.get(
                            self.state
                                .input
                                .types
                                .peel_access_marker(ty.semantic_id())
                                .1
                        ),
                        super::Type::Matrix(..)
                    )
                }) {
                    let length = self.matrix_length(ty)?;
                    self.finish_collection(destination, (Some(length), Rep::Int))
                } else {
                    self.collection_length_list(destination, handle)
                }
            }
            (MirCollectionOp::Minimum | MirCollectionOp::Maximum, Rep::List) => {
                self.collection_minimum_list(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Index, Rep::List) => {
                self.collection_index_list(destination, args, handle)
            }
            (MirCollectionOp::Length, Rep::ByteView) => {
                self.collection_length_byte_view(destination, handle)
            }
            (MirCollectionOp::Index, Rep::ByteView) => {
                self.collection_index_byte_view(destination, args, handle)
            }
            (MirCollectionOp::ByteViewChecked, Rep::List) => {
                self.collection_byte_view_checked(destination, args, 0, handle)
            }
            (MirCollectionOp::ByteViewChecked, Rep::ByteView) => {
                self.collection_byte_view_checked(destination, args, 2, handle)
            }
            (MirCollectionOp::Append, Rep::List) => {
                self.collection_append_list(args, receiver, handle)
            }
            (MirCollectionOp::AppendEncodedBytes { big }, Rep::List) => {
                self.collection_append_encoded_bytes(args, receiver, handle, big)
            }
            (MirCollectionOp::Contains, Rep::List) => {
                self.collection_contains_list(destination, args, receiver, handle)
            }
            (MirCollectionOp::Sum, Rep::List) => {
                self.collection_sum_list(destination, receiver, handle)
            }
            (MirCollectionOp::SortByKeys, Rep::List) => {
                self.collection_sort_list_by_keys(destination, args, handle)
            }
            (MirCollectionOp::AppendImmutable, Rep::List) => {
                self.collection_append_list_copy(destination, args, receiver, handle)
            }
            (
                MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst,
                Rep::List,
            ) => self.collection_take_list(destination, op, args, handle),
            (MirCollectionOp::First | MirCollectionOp::Last, Rep::List) => {
                self.collection_first_list(destination, op, receiver, handle)
            }
            (MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast, Rep::List) => {
                self.collection_remove_list_end(destination, op, receiver, handle)
            }
            (MirCollectionOp::ReverseInPlace, Rep::List) => {
                self.collection_reverse_list_in_place(handle)
            }
            (MirCollectionOp::Compare, Rep::Tuple | Rep::List) => {
                self.collection_compare_list(destination, args, handle, rep)
            }
            (MirCollectionOp::ArgMax | MirCollectionOp::ArgMin, Rep::List) => {
                self.collection_arg_extremum_list(destination, op, handle)
            }
            (MirCollectionOp::Reverse, Rep::List) => {
                self.collection_reverse_list(destination, handle)
            }
            (MirCollectionOp::Sort, Rep::List) => self.collection_sort_list(destination, handle),
            (MirCollectionOp::TopK, Rep::List) => {
                let kind = self
                    .builder
                    .ins()
                    .iconst(cranelift_codegen::ir::types::I64, 0);
                self.collection_topk(destination, args, kind, handle)
            }
            (MirCollectionOp::Argsort, Rep::List) => {
                self.collection_argsort_list(destination, args, handle)
            }
            _ => self.collection_map(destination, op, args, receiver, handle, rep),
        }
    }

    fn collection_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Map | Rep::Set) => {
                self.collection_length_map(destination, handle)
            }
            (MirCollectionOp::IsEmpty, Rep::Map | Rep::Set) => {
                self.collection_is_empty_map(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Map) => {
                self.collection_index_map(destination, args, receiver, handle)
            }
            (MirCollectionOp::Contains | MirCollectionOp::Delete, Rep::Map | Rep::Set) => {
                self.collection_contains_map(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Put, Rep::Map) => self.collection_put_map(args, receiver, handle),
            (MirCollectionOp::Append, Rep::Set) => {
                self.collection_append_set(args, receiver, handle)
            }
            (MirCollectionOp::Keys, Rep::Map) => self.collection_keys_map(destination, handle),
            (MirCollectionOp::Values, Rep::Map) => self.collection_values_map(destination, handle),
            (
                MirCollectionOp::Union
                | MirCollectionOp::Intersection
                | MirCollectionOp::Difference
                | MirCollectionOp::SymmetricDifference,
                Rep::Set,
            ) => self.collection_set_algebra(destination, op, args, handle),
            (
                MirCollectionOp::IsSubset
                | MirCollectionOp::IsSuperset
                | MirCollectionOp::IsStrictSubset
                | MirCollectionOp::IsStrictSuperset,
                Rep::Set,
            ) => self.collection_set_relation(destination, op, args, handle),
            _ => self.collection_text(destination, op, args, handle, rep),
        }
    }

    fn collection_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Text) => {
                self.collection_length_text(destination, handle)
            }
            (MirCollectionOp::TextByteLen, Rep::Text) => {
                self.collection_byte_len_text(destination, handle)
            }
            (MirCollectionOp::SliceFrom, Rep::Text) => {
                self.collection_slice_from_text(destination, args, handle)
            }
            (MirCollectionOp::TextSliceBytes, Rep::Text) => {
                self.collection_slice_bytes_text(destination, args, handle)
            }
            (MirCollectionOp::TextEscape, Rep::Text) => {
                self.collection_escape_text(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Text) => {
                self.collection_index_text(destination, args, handle)
            }
            (
                MirCollectionOp::Uppercase | MirCollectionOp::Lowercase | MirCollectionOp::Trim,
                Rep::Text,
            ) => self.collection_map_text(destination, op, handle),
            (
                MirCollectionOp::StartsWith | MirCollectionOp::EndsWith | MirCollectionOp::Contains,
                Rep::Text,
            ) => self.collection_test_text(destination, op, args, handle),
            (MirCollectionOp::Find, Rep::Text) => {
                self.collection_find_text(destination, args, handle)
            }
            (MirCollectionOp::Split, Rep::Text) => {
                self.collection_split_text(destination, args, handle)
            }
            // A list receiver joined by a text separator produces one text.
            (MirCollectionOp::Join, Rep::List) => {
                self.collection_join_list(destination, args, handle)
            }
            (MirCollectionOp::Replace, Rep::Text) => {
                self.collection_replace_text(destination, args, handle)
            }
            _ => self.collection_shared(destination, op, args, handle, rep),
        }
    }

    fn collection_shared(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IsEmpty, Rep::Text | Rep::List) => {
                self.collection_is_empty_sequence(destination, handle, rep)
            }
            (MirCollectionOp::Slice, Rep::List | Rep::Text) => {
                self.collection_slice_shared(destination, args, handle, rep)
            }
            _ => Err(crate::lower::decline_not_yet!(
                "collection_operation_on",
                format!("collection operation {op:?} on {rep:?}")
            )),
        }
    }

    /// Store only with both destination and value; effects remain otherwise.
    pub(super) fn finish_collection(
        &mut self,
        destination: Option<&MirPlace>,
        result: (Option<Value>, Rep),
    ) -> Lowered<()> {
        match (destination, result.0) {
            (Some(destination), value @ Some(_)) => {
                self.define_result(destination, value, result.1)
            }
            _ => Ok(()),
        }
    }
}
