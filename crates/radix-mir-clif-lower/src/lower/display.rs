//! Text rendering and output: value display, format strings, and print.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirOperand, MirPlace, MirType,
    NumericWidth, Primitive, Rep, Type, TypeId, TypeTable, Value, abi, resolve, types,
};
use cranelift_codegen::ir::{StackSlotData, StackSlotKind};

/// Whether `ty` holds `value`/`json` data through lists, maps or options; such a value shows in
/// the dynamic display (bare text, sorted map keys), as the runner's `dynamic_display_type`.
fn holds_dynamic_data(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match resolve(types, ty) {
        Type::Primitive(Primitive::Value | Primitive::Json) => true,
        Type::Map(_, element)
        | Type::Option(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => holds_dynamic_data(types, *element, depth + 1),
        _ => false,
    }
}

impl FunctionLower<'_, '_> {
    /// Refuse tuples nested in collections; direct tuple elements and an optional's payload
    /// retain their own static shape, and the runtime renders the optional's tagged payload.
    pub(super) fn refuse_nested_tuple_display(&self, operand: &MirOperand) -> Lowered<()> {
        let Ok(ty) = self.operand_type(operand) else {
            return Ok(());
        };
        let table = self.state.input.types;
        let mut pending = vec![(ty.semantic_id(), false)];
        let mut depth = 0;
        while let Some((id, inside_collection)) = pending.pop() {
            depth += 1;
            if depth > 32 {
                break;
            }
            match resolve(table, id) {
                Type::Tuple(_) if inside_collection => {
                    return Err(crate::lower::decline_not_yet!(
                        "display_of_a_nested_tuple",
                        "display of a nested tuple"
                    ));
                }
                Type::Tuple(elements) => {
                    pending.extend(elements.iter().map(|element| (*element, false)));
                }
                // An optional keeps its payload's own shape at the display site: the runtime
                // renders a present payload through its tag (`none` otherwise), so a tuple
                // directly inside an option is not nested. Deeper collections still nest.
                Type::Option(element) => pending.push((*element, inside_collection)),
                Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::Queue(element)
                | Type::Stack(element)
                | Type::Set(element) => pending.push((*element, true)),
                Type::Map(key, value) | Type::Ledger(key, value) => {
                    pending.push((*key, true));
                    pending.push((*value, true));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Display flag 1 for narrow typed operands, else 0 (including unknown types).
    /// A policy-float cell displays at its carrier width, exactly as a bare
    /// narrow float does (`float_narrow_place` applies the same rule at stores).
    pub(super) fn float_narrow(&self, operand: &MirOperand) -> i64 {
        let Ok(ty) = self.operand_type(operand) else {
            return 0;
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
                if width.is_float() && *width != NumericWidth::F64 =>
            {
                1
            }
            _ => 0,
        }
    }

    /// Render in the dynamic (`value`/`json`) display when `dynamic`.
    pub(super) fn render_text_in(
        &mut self,
        value: Value,
        rep: Rep,
        narrow: i64,
        dynamic: bool,
    ) -> Lowered<Value> {
        let rendered = match rep {
            Rep::Text => return Ok(value),
            Rep::Regex => self.call_runtime(&abi::REGEX_TEXT, &[value])?,
            Rep::Match => self.call_runtime(&abi::MATCH_TEXT, &[value])?,
            Rep::Dec => self.call_runtime(&abi::DEC_TEXT, &[value])?,
            Rep::Inf => self.call_runtime(&abi::INF_TEXT, &[value])?,
            Rep::WideInt(_) => self.call_runtime(&abi::WIDE_LIMBS_TEXT, &[value])?,
            Rep::Ins => self.call_runtime(&abi::INS_TEXT, &[value])?,
            Rep::Int if self.is_wide(value) => self.text_from_wide(value)?,
            Rep::Int => self.call_runtime(&abi::TEXT_FROM_I64, &[value])?,
            Rep::Float => {
                let narrow = self.builder.ins().iconst(types::I32, narrow);
                self.call_runtime(&abi::TEXT_FROM_F64, &[value, narrow])?
            }
            Rep::Bool => self.call_runtime(&abi::TEXT_FROM_BOOL, &[value])?,
            Rep::List => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::TEXT_FROM_LIST, &[value, mode])?
            }
            Rep::PackedBytes => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::PACKED_BYTE_LIST_TO_TEXT, &[value, mode])?
            }
            Rep::Matrix => return Err(Decline::new("matrix text without type")),
            Rep::Record => {
                let fault = self
                    .call_runtime(&abi::FAULT_RECORD_TEXT, &[value])?
                    .ok_or_else(|| Decline::new("fault display result"))?;
                let ordinary = self
                    .call_runtime(&abi::TEXT_FROM_RECORD, &[value])?
                    .ok_or_else(|| Decline::new("record display result"))?;
                let is_fault = self.builder.ins().icmp_imm_s(IntCC::NotEqual, fault, 0);
                Some(self.builder.ins().select(is_fault, fault, ordinary))
            }
            Rep::Opt => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::TEXT_FROM_OPT, &[value, mode])?
            }
            Rep::Map | Rep::Set => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::TEXT_FROM_MAP, &[value, mode])?
            }
            Rep::Bits(width) if width.is_wide() => {
                self.call_runtime(&abi::WIDE_LIMBS_TEXT, &[value])?
            }
            Rep::Bits(width) => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(width.bits()));
                self.call_runtime(&abi::TEXT_FROM_BITS, &[value, bits])?
            }
            Rep::Func => {
                return Err(crate::lower::decline_not_yet!(
                    "function_value_as_text",
                    "function value as text"
                ));
            }
            Rep::ByteView => {
                return Err(crate::lower::decline_not_yet!(
                    "byte_view_as_text",
                    "byte view as text"
                ));
            }
            Rep::ByteRef => {
                return Err(crate::lower::decline_not_yet!(
                    "byte_list_carrier_as_text",
                    "byte-list carrier as text"
                ));
            }
            Rep::Tuple => {
                return Err(crate::lower::decline_not_yet!(
                    "tuple_as_text",
                    "tuple as text"
                ));
            }
            // The interpreter renders a tensor through its dense cells; the bridge has no
            // display symbol yet, so a tensor reaching text form declines by name.
            Rep::Tensor => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_display",
                    "tensor display"
                ));
            }
            Rep::Unit => {
                return Err(crate::lower::decline_not_yet!(
                    "unit_rendered_as_text",
                    "unit rendered as text"
                ));
            }
            Rep::Complex => self.call_runtime(&abi::COMPLEX_TO_TEXT, &[value])?,
            Rep::Pages => {
                return Err(crate::lower::decline_not_yet!(
                    "pages_display",
                    "pages display"
                ));
            }
        };
        rendered.ok_or_else(|| Decline::new("text rendering result"))
    }

    /// Render a statically unsigned `u64` from its full bit pattern; other values keep the
    /// ordinary representation-selected renderer.
    pub(super) fn render_text_operand(
        &mut self,
        value: Value,
        rep: Rep,
        operand: &MirOperand,
        narrow: i64,
        dynamic: bool,
    ) -> Lowered<Value> {
        if self
            .operand_type(operand)
            .is_ok_and(|ty| self.state.is_sermo_handle(ty))
        {
            return self
                .call_runtime(&abi::SERMO_TEXT, &[value])?
                .ok_or_else(|| Decline::new("sermo display result"));
        }
        if let Ok(ty) = self.operand_type(operand)
            && matches!(
                resolve(self.state.input.types, ty.semantic_id()),
                Type::Matrix(..)
            )
        {
            let rows = self.matrix_rows(value, ty)?;
            return self.render_text_in(rows, Rep::List, narrow, dynamic);
        }
        if rep == Rep::Tensor
            && let Ok(ty) = self.operand_type(operand)
            && let Type::Tensor(element, _) = resolve(self.state.input.types, ty.semantic_id())
        {
            let element = *element;
            // Readback must observe device writes and surface pending kernel faults.
            self.device_barrier()?;
            let list = self.element_tensor_list(value, element)?;
            return self.render_text_in(list, Rep::List, narrow, dynamic);
        }
        if rep == Rep::Int && self.u64_sized_operand(operand) {
            let exact = if self.is_wide(value) {
                value
            } else {
                self.builder.ins().uextend(types::I128, value)
            };
            return self
                .text_from_wide(exact)?
                .ok_or_else(|| Decline::new("wide text result"));
        }
        if rep == Rep::Tuple
            && let Ok(ty) = self.operand_type(operand)
        {
            return self.tuple_or_interval_text(value, ty.semantic_id());
        }
        if rep == Rep::Opt
            && let Ok(ty) = self.operand_type(operand)
            && matches!(
                resolve(self.state.input.types, ty.semantic_id()),
                Type::Union(_)
            )
        {
            let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
            return self
                .call_runtime(&abi::TEXT_FROM_UNION, &[value, mode])?
                .ok_or_else(|| Decline::new("union display result"));
        }
        if rep == Rep::Opt
            && let Ok(ty) = self.operand_type(operand)
            && let Some(step) = self.optional_interval_step(ty.semantic_id())
        {
            return self.optional_interval_text(value, step);
        }
        self.render_text_in(value, rep, narrow, dynamic)
    }

    /// The step of an `interval ∪ none` type, whose present value shows as its construction form.
    fn optional_interval_step(&self, ty: TypeId) -> Option<radix_types::IndexId> {
        let Type::Option(inner) = resolve(self.state.input.types, ty) else {
            return None;
        };
        match resolve(self.state.input.types, *inner) {
            Type::Range(_, step) => Some(*step),
            _ => None,
        }
    }

    /// Render an optional interval: `none` when absent, else the interval's construction form.
    fn optional_interval_text(
        &mut self,
        optional: Value,
        step: radix_types::IndexId,
    ) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let payload = self
            .call_runtime(&abi::OPT_BITS_OR, &[optional, zero])?
            .ok_or_else(|| Decline::new("optional interval payload"))?;
        let present = self.builder.ins().icmp(IntCC::NotEqual, payload, zero);
        let shown = self.builder.create_block();
        let absent = self.builder.create_block();
        let join = self.builder.create_block();
        let pointer = self.state.pointer;
        self.builder.append_block_param(join, pointer);
        self.builder.ins().brif(present, shown, &[], absent, &[]);
        self.builder.switch_to_block(shown);
        let text = self.interval_text(payload, step)?;
        self.builder.ins().jump(join, &[text.into()]);
        self.builder.switch_to_block(absent);
        let none = self.text_literal(b"none")?;
        self.builder.ins().jump(join, &[none.into()]);
        self.builder.switch_to_block(join);
        Ok(self.builder.block_params(join)[0])
    }

    /// Render a semantic tuple or integer interval carried by the same runtime list handle.
    fn tuple_or_interval_text(&mut self, value: Value, ty: TypeId) -> Lowered<Value> {
        match resolve(self.state.input.types, ty) {
            Type::Tuple(_) => self.tuple_text(value, ty),
            Type::Range(_, step) => self.interval_text(value, *step),
            _ => Err(crate::lower::decline_not_yet!(
                "tuple_display_type",
                "tuple display type"
            )),
        }
    }

    /// Render an integer interval's bounds, inclusion glyph, and optional compile-time step.
    fn interval_text(&mut self, value: Value, step: radix_types::IndexId) -> Lowered<Value> {
        let lower_index = self.builder.ins().iconst(types::I64, 0);
        let upper_index = self.builder.ins().iconst(types::I64, 1);
        let inclusive_index = self.builder.ins().iconst(types::I64, 2);
        let lower = self
            .call_runtime(&abi::LIST_GET, &[value, lower_index])?
            .ok_or_else(|| Decline::new("interval lower bound"))?;
        let upper = self
            .call_runtime(&abi::LIST_GET, &[value, upper_index])?
            .ok_or_else(|| Decline::new("interval upper bound"))?;
        let inclusive = self
            .call_runtime(&abi::LIST_GET, &[value, inclusive_index])?
            .ok_or_else(|| Decline::new("interval inclusion flag"))?;
        let lower = self
            .call_runtime(&abi::TEXT_FROM_I64, &[lower])?
            .ok_or_else(|| Decline::new("interval lower text"))?;
        let upper = self
            .call_runtime(&abi::TEXT_FROM_I64, &[upper])?
            .ok_or_else(|| Decline::new("interval upper text"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let inclusive_zero = self.builder.ins().icmp(IntCC::Equal, inclusive, zero);
        let exclusive_glyph = self.text_literal("‥".as_bytes())?;
        let inclusive_glyph = self.text_literal("…".as_bytes())?;
        let glyph = self
            .builder
            .ins()
            .select(inclusive_zero, exclusive_glyph, inclusive_glyph);
        let mut text = self
            .call_runtime(&abi::TEXT_CONCAT, &[lower, glyph])?
            .ok_or_else(|| Decline::new("interval range text"))?;
        text = self
            .call_runtime(&abi::TEXT_CONCAT, &[text, upper])?
            .ok_or_else(|| Decline::new("interval bound text"))?;
        if let radix_types::IndexExpr::Literal(step) = self.state.input.types.get_index(step)
            && *step != 1
        {
            let suffix = self.text_literal(format!(" per {step}").as_bytes())?;
            text = self
                .call_runtime(&abi::TEXT_CONCAT, &[text, suffix])?
                .ok_or_else(|| Decline::new("interval step text"))?;
        }
        Ok(text)
    }

    /// Render a typed tuple by applying each element's own display representation.
    fn tuple_text(&mut self, value: Value, ty: TypeId) -> Lowered<Value> {
        let Type::Tuple(elements) = resolve(self.state.input.types, ty) else {
            return Err(crate::lower::decline_not_yet!(
                "tuple_display_type",
                "tuple display type"
            ));
        };
        let elements = elements.clone();
        // Load the active runtime tuple word at display time. Multi-entry JIT bundles share
        // lowered helpers across shims, so baking `input.tokens[3]` would pin the first entry's
        // locale onto every shared helper even after a later shim installs different tokens.
        let mut text = self
            .call_runtime(&abi::TEXT_TUPLE_PREFIX, &[])?
            .ok_or_else(|| Decline::new("tuple display prefix"))?;
        for (index, element) in elements.into_iter().enumerate() {
            if index != 0 {
                let separator = self.text_literal(b", ")?;
                text = self
                    .call_runtime(&abi::TEXT_CONCAT, &[text, separator])?
                    .ok_or_else(|| Decline::new("tuple display separator"))?;
            }
            let index = i64::try_from(index).map_err(|_| Decline::new("tuple index"))?;
            let index_value = self.builder.ins().iconst(types::I64, index);
            let bits = self
                .call_runtime(&abi::LIST_GET, &[value, index_value])?
                .ok_or_else(|| Decline::new("tuple element"))?;
            let element_ty = MirType::semantic(element);
            let rep = super::rep_of(self.state.input.types, element_ty)?;
            let value = self.element_value(bits, rep);
            let value = if rep == Rep::Int
                && matches!(
                    resolve(self.state.input.types, element),
                    Type::RangedInt {
                        width: NumericWidth::U64,
                        ..
                    } | Type::WitnessRangedInt {
                        width: NumericWidth::U64,
                        ..
                    }
                ) {
                self.builder.ins().uextend(types::I128, value)
            } else {
                value
            };
            let rendered = if rep == Rep::Text {
                self.call_runtime(&abi::TEXT_DEBUG, &[value])?
                    .ok_or_else(|| Decline::new("tuple text element"))?
            } else if rep == Rep::Tuple
                && matches!(resolve(self.state.input.types, element), Type::Tuple(_))
            {
                self.tuple_text(value, element)?
            } else {
                let narrow = match resolve(self.state.input.types, element) {
                    Type::SizedNumeric(Primitive::Float, width)
                        if width.is_float() && *width != NumericWidth::F64 =>
                    {
                        1
                    }
                    _ => 0,
                };
                self.render_text_in(
                    value,
                    rep,
                    narrow,
                    holds_dynamic_data(self.state.input.types, element, 0),
                )?
            };
            text = self
                .call_runtime(&abi::TEXT_CONCAT, &[text, rendered])?
                .ok_or_else(|| Decline::new("tuple display element"))?;
        }
        let suffix = self.text_literal(b"]")?;
        self.call_runtime(&abi::TEXT_CONCAT, &[text, suffix])?
            .ok_or_else(|| Decline::new("tuple display result"))
    }

    /// Render operands in order; assemble `§` pieces. Invalid indices stay literal, empty
    /// templates give empty text.
    pub(super) fn format_string(
        &mut self,
        destination: &MirPlace,
        template: radix_lexer::Symbol,
        args: &[MirOperand],
    ) -> Lowered<()> {
        /// Decoded template pieces; argument indices refer to already-rendered operands.
        enum Part {
            Literal(String),
            Argument(usize),
        }
        let template = radix_lexer::string_literal::decode_textus_literal(
            self.state.input.interner.resolve(template),
        );
        let mut rendered: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            if self.operand_rep(arg).is_ok_and(|rep| rep == Rep::ByteRef) {
                let (kind, handle) = self.byte_ref_operand(arg)?;
                let dynamic = self.dynamic_display(arg);
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                let is_packed = self.builder.ins().icmp_imm_s(
                    IntCC::Equal,
                    kind,
                    abi::BYTE_LIST_CARRIER_PACKED,
                );
                let is_list =
                    self.builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, kind, abi::BYTE_LIST_CARRIER_LIST);
                let valid = self.builder.ins().bor(is_packed, is_list);
                let invalid = self.builder.ins().icmp_imm_s(IntCC::Equal, valid, 0);
                self.trap_if(invalid, "byte-list carrier requires list backing")?;
                let packed_blk = self.builder.create_block();
                let list_blk = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                self.builder
                    .ins()
                    .brif(is_packed, packed_blk, &[], list_blk, &[]);
                self.builder.switch_to_block(packed_blk);
                let packed_text = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_TO_TEXT, &[handle, mode])?
                    .ok_or_else(|| Decline::new("packed byte-list carrier display"))?;
                self.builder
                    .ins()
                    .jump(done, &[cranelift_codegen::ir::BlockArg::Value(packed_text)]);
                self.builder.switch_to_block(list_blk);
                let list_text = self
                    .call_runtime(&abi::TEXT_FROM_LIST, &[handle, mode])?
                    .ok_or_else(|| Decline::new("byte-list carrier display"))?;
                self.builder
                    .ins()
                    .jump(done, &[cranelift_codegen::ir::BlockArg::Value(list_text)]);
                self.builder.switch_to_block(done);
                rendered.push(self.builder.block_params(done)[0]);
                continue;
            }
            let (value, rep) = self.scalar_wide(arg)?;
            self.refuse_nested_tuple_display(arg)?;
            let narrow = self.float_narrow(arg);
            // A hole shows its argument exactly as `print` does, `value` data included.
            let dynamic = self.dynamic_display(arg);
            rendered.push(self.render_text_operand(value, rep, arg, narrow, dynamic)?);
        }
        let mut parts: Vec<Part> = Vec::new();
        let mut literal = String::new();
        let mut chars = template.chars().peekable();
        let mut next_arg = 0usize;
        while let Some(ch) = chars.next() {
            if ch != '§' {
                literal.push(ch);
                continue;
            }
            let mut index = String::new();
            while chars.peek().is_some_and(char::is_ascii_digit) {
                if let Some(digit) = chars.next() {
                    index.push(digit);
                }
            }
            let arg_index = if index.is_empty() {
                let current = next_arg;
                next_arg += 1;
                current
            } else {
                index.parse::<usize>().unwrap_or(usize::MAX)
            };
            if arg_index < rendered.len() {
                if !literal.is_empty() {
                    parts.push(Part::Literal(std::mem::take(&mut literal)));
                }
                parts.push(Part::Argument(arg_index));
            } else {
                literal.push('§');
                literal.push_str(&index);
            }
        }
        if !literal.is_empty() {
            parts.push(Part::Literal(literal));
        }
        let mut pieces: Vec<Value> = Vec::with_capacity(parts.len());
        for part in &parts {
            match part {
                Part::Literal(text) => pieces.push(self.text_literal(text.as_bytes())?),
                Part::Argument(index) => pieces.push(rendered[*index]),
            }
        }
        let result = match pieces.as_slice() {
            [] => self.text_literal(b"")?,
            [only] => *only,
            many => self.join_text(many)?,
        };
        self.define_result(destination, Some(result), Rep::Text)
    }

    /// Join text handles into one new text with one runtime call: the handles go
    /// into one stack array and `__faber_clif_v1_text_join` writes every piece
    /// once into its final arena slot.
    ///
    /// WHY: a left fold of pair concats costs N−1 runtime calls and re-copies
    /// the accumulated prefix per piece; one join is one call and N copies.
    pub(super) fn join_text(&mut self, pieces: &[Value]) -> Lowered<Value> {
        let pointer = self.state.pointer;
        let width = usize::try_from(pointer.bytes())
            .map_err(|_| Decline::new("text join pointer width"))?;
        let extent = usize::checked_mul(pieces.len(), width)
            .and_then(|bytes| u32::try_from(bytes).ok())
            .ok_or_else(|| Decline::new("text join array extent"))?;
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            extent,
            3,
        ));
        for (index, piece) in pieces.iter().enumerate() {
            let offset = u32::try_from(index * width)
                .ok()
                .and_then(|offset| i32::try_from(offset).ok())
                .ok_or_else(|| Decline::new("text join array extent"))?;
            self.builder
                .ins()
                .stack_store(pointer, *piece, slot, offset);
        }
        let base = self.builder.ins().stack_addr(pointer, slot, 0);
        let count = self.builder.ins().iconst(
            types::I64,
            i64::try_from(pieces.len()).map_err(|_| Decline::new("text join piece count"))?,
        );
        self.call_runtime(&abi::TEXT_JOIN, &[count, base])?
            .ok_or_else(|| Decline::new("text join result"))
    }

    /// Whether a displayed operand shows in the dynamic (`value`/`json`) display: its static
    /// type holds `value`/`json` data through lists, maps or options, the runner's rule.
    pub(super) fn dynamic_display(&self, operand: &MirOperand) -> bool {
        self.operand_type(operand)
            .is_ok_and(|ty| holds_dynamic_data(self.state.input.types, ty.semantic_id(), 0))
    }
}
