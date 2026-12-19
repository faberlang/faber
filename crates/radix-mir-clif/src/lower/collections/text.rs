//! Text, regex, and match collection-operation lowering.

use crate::abi;
use crate::lower::{
    Decline, FunctionLower, InstBuilder, Lowered, MirCollectionOp, MirOperand, MirPlace, Rep,
    Value, rep_of, types,
};

/// The lowered operation always carries a receiver, needle, and explicit offset.
pub(super) fn find_operands(args: &[MirOperand]) -> Option<(&MirOperand, &MirOperand)> {
    match args {
        [_, needle, offset] => Some((needle, offset)),
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Text length is not the header's byte length.
    pub(super) fn collection_length_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let length = self.call_runtime(&abi::TEXT_LEN, &[handle])?;
        self.finish_collection(destination, (length, Rep::Int))
    }

    /// Byte length in O(1) for statically-known ASCII receivers.
    pub(super) fn collection_byte_len_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let length = self.call_runtime(&abi::TEXT_BYTE_LEN, &[handle])?;
        self.finish_collection(destination, (length, Rep::Int))
    }

    /// Suffix slice `start..len` of a text/ASCII receiver.
    pub(super) fn collection_slice_from_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, start] = args else {
            return Err(Decline::new("slice_from arity"));
        };
        let (start, start_rep) = self.scalar(start)?;
        if start_rep != Rep::Int {
            return Err(Decline::new("slice_from bound representation"));
        }
        let sliced = self.call_runtime(&abi::TEXT_SLICE_FROM, &[handle, start])?;
        self.finish_collection(destination, (sliced, Rep::Text))
    }

    /// Byte-offset slice `start..end` for statically-known ASCII receivers.
    pub(super) fn collection_slice_bytes_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, start, end] = args else {
            return Err(Decline::new("text_slice_bytes arity"));
        };
        let (start, start_rep) = self.scalar(start)?;
        let (end, end_rep) = self.scalar(end)?;
        if start_rep != Rep::Int || end_rep != Rep::Int {
            return Err(Decline::new("text_slice_bytes bound representation"));
        }
        let sliced = self.call_runtime(&abi::TEXT_SLICE_BYTES, &[handle, start, end])?;
        self.finish_collection(destination, (sliced, Rep::Text))
    }

    /// Delegate escaping to the text runtime.
    pub(super) fn collection_escape_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let escaped = self.call_runtime(&abi::TEXT_ESCAPE, &[handle])?;
        self.finish_collection(destination, (escaped, Rep::Text))
    }

    /// Optional destinations select non-trapping lookup.
    pub(super) fn collection_index_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, index] = args else {
            return Err(Decline::new("index arity"));
        };
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep != Rep::Int {
            return Err(Decline::new("text index representation"));
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        let optional = match destination {
            Some(destination) => {
                let ty = self.place_type(destination)?;
                rep_of(self.state.input.types, ty)? == Rep::Opt
            }
            None => false,
        };
        let result = if optional {
            let found = self
                .call_runtime(&abi::TEXT_INDEX_OPT, &[handle, index])?
                .ok_or_else(|| Decline::new("text index result"))?;
            (Some(found), Rep::Opt)
        } else {
            let character = self
                .call_runtime(&abi::TEXT_INDEX, &[handle, index])?
                .ok_or_else(|| Decline::new("text index result"))?;
            (Some(character), Rep::Char)
        };
        self.finish_collection(destination, result)
    }

    /// Linear text-list join: the receiver's pieces and the separator between
    /// neighbours are copied once into the result slot by the runtime call.
    pub(super) fn collection_join_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, separator] = args else {
            return Err(Decline::new("list join arity"));
        };
        let (separator, separator_rep) = self.scalar(separator)?;
        if separator_rep != Rep::Text {
            return Err(Decline::new("list join separator"));
        }
        let joined = self.call_runtime(&abi::TEXT_JOIN_LIST, &[handle, separator])?;
        self.finish_collection(destination, (joined, Rep::Text))
    }

    /// Case/trim operations use runtime modes.
    pub(super) fn collection_map_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let mode = match op {
            MirCollectionOp::Uppercase => 0,
            MirCollectionOp::Lowercase => 1,
            _ => 2,
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let mapped = self.call_runtime(&abi::TEXT_MAP, &[handle, mode])?;
        self.finish_collection(destination, (mapped, Rep::Text))
    }

    /// Prefix/suffix/containment require a text needle.
    pub(super) fn collection_test_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("text test arity"));
        };
        let (other, other_rep) = self.scalar(other)?;
        if other_rep != Rep::Text {
            return Err(Decline::new("text test operand"));
        }
        let mode = match op {
            MirCollectionOp::StartsWith => 0,
            MirCollectionOp::EndsWith => 1,
            _ => 2,
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let tested = self.call_runtime(&abi::TEXT_TEST, &[handle, other, mode])?;
        self.finish_collection(destination, (tested, Rep::Bool))
    }

    /// Lower the canonical text-search operands to the nullable-index runtime call.
    pub(super) fn collection_find_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let (needle, offset) =
            find_operands(args).ok_or_else(|| Decline::new("text find arity"))?;
        let (needle, needle_rep) = self.scalar(needle)?;
        if needle_rep != Rep::Text {
            return Err(Decline::new("text find needle representation"));
        }
        let (offset_value, offset_rep) = self.scalar(offset)?;
        if offset_rep != Rep::Int {
            return Err(Decline::new("text find offset representation"));
        }
        let offset_value = self.integer_index_for_operand(offset, offset_value, offset_rep)?;
        let found = self.call_runtime(&abi::TEXT_FIND, &[handle, needle, offset_value])?;
        self.finish_collection(destination, (found, Rep::Opt))
    }

    /// Require a text delimiter; return a list.
    pub(super) fn collection_split_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, delimiter] = args else {
            return Err(Decline::new("split arity"));
        };
        let (delimiter, delimiter_rep) = self.scalar(delimiter)?;
        if delimiter_rep != Rep::Text {
            return Err(crate::lower::decline_not_yet!(
                "split_delimiter",
                "split delimiter"
            ));
        }
        let parts = self.call_runtime(&abi::TEXT_SPLIT, &[handle, delimiter])?;
        self.finish_collection(destination, (parts, Rep::List))
    }

    /// Require text search/replacement operands.
    pub(super) fn collection_replace_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, from, to] = args else {
            return Err(Decline::new("replace arity"));
        };
        let (from, from_rep) = self.scalar(from)?;
        let (to, to_rep) = self.scalar(to)?;
        if from_rep != Rep::Text || to_rep != Rep::Text {
            return Err(Decline::new("replace operands"));
        }
        let replaced = self.call_runtime(&abi::TEXT_REPLACE, &[handle, from, to])?;
        self.finish_collection(destination, (replaced, Rep::Text))
    }

    /// Query kind selects bool/optional/list; require text input.
    pub(super) fn collection_query_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, text] = args else {
            return Err(Decline::new("regex operation arity"));
        };
        let (text, text_rep) = self.scalar(text)?;
        if !matches!(text_rep, Rep::Text | Rep::Char) {
            return Err(Decline::new("regex operation on a non-text"));
        }
        let (symbol, result) = match op {
            MirCollectionOp::RegexMatches => (&abi::REGEX_MATCHES, Rep::Bool),
            MirCollectionOp::RegexFind => (&abi::REGEX_FIND, Rep::Opt),
            MirCollectionOp::RegexFindAll => (&abi::REGEX_FIND_ALL, Rep::List),
            _ => (&abi::REGEX_SPLIT, Rep::List),
        };
        let queried = self.call_runtime(symbol, &[handle, text])?;
        self.finish_collection(destination, (queried, result))
    }

    /// Operation selects text or replacement-list input.
    pub(super) fn collection_replace_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, text, replacement] = args else {
            return Err(Decline::new("regex replace arity"));
        };
        let (text, text_rep) = self.scalar(text)?;
        let (replacement, replacement_rep) = self.scalar(replacement)?;
        let wanted = if op == MirCollectionOp::RegexReplace {
            Rep::Text
        } else {
            Rep::List
        };
        if !matches!(text_rep, Rep::Text | Rep::Char)
            || (replacement_rep != wanted && !(wanted == Rep::Text && replacement_rep == Rep::Char))
        {
            return Err(Decline::new("regex replace operands"));
        }
        let symbol = if op == MirCollectionOp::RegexReplace {
            &abi::REGEX_REPLACE
        } else {
            &abi::REGEX_REPLACE_EACH
        };
        let replaced = self.call_runtime(symbol, &[handle, text, replacement])?;
        self.finish_collection(destination, (replaced, Rep::Text))
    }

    /// Read stored match text or bounds.
    pub(super) fn collection_query_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let (symbol, result) = match op {
            MirCollectionOp::MatchText => (&abi::MATCH_TEXT, Rep::Text),
            MirCollectionOp::MatchStart => (&abi::MATCH_START, Rep::Int),
            _ => (&abi::MATCH_END, Rep::Int),
        };
        let value = self.call_runtime(symbol, &[handle])?;
        self.finish_collection(destination, (value, result))
    }

    /// Number/name selection returns optional groups.
    pub(super) fn collection_select_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let [_, selector] = args else {
            return Err(Decline::new("match group arity"));
        };
        let (selector, selector_rep) = self.scalar(selector)?;
        let symbol = match (op, selector_rep) {
            (MirCollectionOp::MatchGroup, Rep::Int) => &abi::MATCH_GROUP,
            (MirCollectionOp::MatchNamed, Rep::Text | Rep::Char) => &abi::MATCH_NAMED,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "match_group_selector",
                    "match group selector"
                ));
            }
        };
        let selected = self.call_runtime(symbol, &[handle, selector])?;
        self.finish_collection(destination, (selected, Rep::Opt))
    }
}
