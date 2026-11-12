//! Text rendering and output: value display, format strings, and print.

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MirDiagnosticKind, MirOperand, MirPlace,
    NumericWidth, Primitive, Rep, Type, TypeId, TypeTable, Value, abi, resolve, types,
};

/// Whether `ty` holds `value`/`json` data through lists, maps or options; such a value shows in
/// the dynamic display (bare text, sorted map keys), as the runner's `dynamic_display_type`.
fn holds_dynamic_data(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match resolve(types, ty) {
        Type::Primitive(Primitive::Valor | Primitive::Json) => true,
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
    /// Default float display width; typed sites use `render_text_at`.
    pub(super) fn render_text(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        self.render_text_at(value, rep, 0)
    }

    /// Check up to 32 array/set/map/optional types for nested tuples, whose display lacks tuple
    /// heads. Unknown operand types bypass checking.
    pub(super) fn refuse_nested_tuple_display(&self, operand: &MirOperand) -> Lowered<()> {
        let Ok(ty) = self.operand_type(operand) else {
            return Ok(());
        };
        let table = self.state.input.types;
        let mut pending = vec![ty.semantic_id()];
        let mut depth = 0;
        while let Some(id) = pending.pop() {
            depth += 1;
            if depth > 32 {
                break;
            }
            match resolve(table, id) {
                Type::Tuple(_) if id != ty.semantic_id() => {
                    return Err(Decline::new("display of a nested tuple"));
                }
                Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::Set(element) => {
                    pending.push(*element);
                }
                Type::Option(inner) => pending.push(*inner),
                Type::Map(key, value) | Type::Ledger(key, value) => {
                    pending.push(*key);
                    pending.push(*value);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Display flag 1 for narrow typed operands, else 0 (including unknown types).
    pub(super) fn float_narrow(&self, operand: &MirOperand) -> i64 {
        let Ok(ty) = self.operand_type(operand) else {
            return 0;
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Fractus, width)
                if width.is_float() && *width != NumericWidth::F64 =>
            {
                1
            }
            _ => 0,
        }
    }

    /// Select display ABI/width; unit/functions/tuples decline.
    pub(super) fn render_text_at(&mut self, value: Value, rep: Rep, narrow: i64) -> Lowered<Value> {
        self.render_text_in(value, rep, narrow, false)
    }

    /// As [`Self::render_text_at`], in the dynamic (`value`/`json`) display when `dynamic`.
    pub(super) fn render_text_in(
        &mut self,
        value: Value,
        rep: Rep,
        narrow: i64,
        dynamic: bool,
    ) -> Lowered<Value> {
        let rendered = match rep {
            Rep::Text | Rep::Char => return Ok(value),
            Rep::Regex => self.call_runtime(&abi::REGEX_TEXT, &[value])?,
            Rep::Match => self.call_runtime(&abi::MATCH_TEXT, &[value])?,
            Rep::Dec => self.call_runtime(&abi::DEC_TEXT, &[value])?,
            Rep::Inf => self.call_runtime(&abi::INF_TEXT, &[value])?,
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
            Rep::Record => self.call_runtime(&abi::TEXT_FROM_RECORD, &[value])?,
            Rep::Opt => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::TEXT_FROM_OPT, &[value, mode])?
            }
            Rep::Map | Rep::Set => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::TEXT_FROM_MAP, &[value, mode])?
            }
            Rep::Bits(width) => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(width.bits()));
                self.call_runtime(&abi::TEXT_FROM_BITS, &[value, bits])?
            }
            Rep::Func => return Err(Decline::new("function value as text")),
            Rep::Tuple => return Err(Decline::new("tuple as text")),
            // The interpreter renders a tensor through its dense cells; the bridge has no
            // display symbol yet, so a tensor reaching text form declines by name.
            Rep::Tensor => return Err(Decline::new("tensor display")),
            Rep::Unit => return Err(Decline::new("unit rendered as text")),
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
        self.render_text_in(value, rep, narrow, dynamic)
    }

    /// Zero-extend a narrow cell when its declared type is unsigned `u64`.
    fn unsigned_u64_value(&mut self, value: Value) -> Value {
        if self.is_wide(value) {
            value
        } else {
            self.builder.ins().uextend(types::I128, value)
        }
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
        let template = radix_lexer::textus_literal::decode_textus_literal(
            self.state.input.interner.resolve(template),
        );
        let mut rendered: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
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
        let mut accumulated: Option<Value> = None;
        for part in parts {
            let piece = match part {
                Part::Literal(text) => self.text_literal(text.as_bytes())?,
                Part::Argument(index) => rendered[index],
            };
            accumulated = Some(match accumulated {
                None => piece,
                Some(left) => self
                    .call_runtime(&abi::TEXT_CONCAT, &[left, piece])?
                    .ok_or_else(|| Decline::new("text concat result"))?,
            });
        }
        let result = match accumulated {
            Some(value) => value,
            None => self.text_literal(b"")?,
        };
        self.define_result(destination, Some(result), Rep::Text)
    }

    /// Whether a displayed operand shows in the dynamic (`value`/`json`) display: its static
    /// type holds `value`/`json` data through lists, maps or options, the runner's rule.
    pub(super) fn dynamic_display(&self, operand: &MirOperand) -> bool {
        self.operand_type(operand)
            .is_ok_and(|ty| holds_dynamic_data(self.state.input.types, ty.semantic_id(), 0))
    }

    /// Select stream/display ABI after nested-tuple checks.
    pub(super) fn print(&mut self, kind: MirDiagnosticKind, argument: &MirOperand) -> Lowered<()> {
        self.device_barrier()?;
        let stream = match kind {
            MirDiagnosticKind::Nota | MirDiagnosticKind::Scribe => 0,
            MirDiagnosticKind::Vide | MirDiagnosticKind::Mone => 1,
        };
        let stream = self.builder.ins().iconst(types::I32, stream);
        let (value, rep) = self.scalar_wide(argument)?;
        self.refuse_nested_tuple_display(argument)?;
        let dynamic = self.dynamic_display(argument);
        if self
            .operand_type(argument)
            .is_ok_and(|ty| self.state.is_sermo_handle(ty))
        {
            let text = self
                .call_runtime(&abi::SERMO_TEXT, &[value])?
                .ok_or_else(|| Decline::new("sermo display result"))?;
            self.call_runtime(&abi::PRINT_TEXT, &[stream, text])?;
            return Ok(());
        }
        match rep {
            Rep::Int if self.is_wide(value) => self.print_wide(stream, value)?,
            Rep::Int if self.u64_sized_operand(argument) => {
                let value = self.unsigned_u64_value(value);
                self.print_wide(stream, value)?;
            }
            Rep::Int => {
                let reference = self.runtime_ref(&abi::PRINT_I64)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Float => {
                let reference = self.runtime_ref(&abi::PRINT_F64)?;
                let narrow = self.float_narrow(argument);
                let narrow = self.builder.ins().iconst(types::I32, narrow);
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        narrow,
                    ],
                );
            }
            Rep::Bool => {
                let reference = self.runtime_ref(&abi::PRINT_BOOL)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Bits(width) => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(width.bits()));
                let reference = self.runtime_ref(&abi::PRINT_BITS)?;
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        bits,
                    ],
                );
            }
            Rep::Tuple => {
                if !self.operand_type(argument).is_ok_and(|ty| {
                    matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Tuple(_)
                    )
                }) {
                    return Err(Decline::new("tuple print"));
                }
                let dynamic = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                self.call_runtime(&abi::PRINT_TUPLE, &[stream, value, dynamic])?;
            }
            Rep::List | Rep::Tensor => {
                // Tensor output has the same flat row-major display as a list. The barrier
                // above delivers pending device faults before this readback or any output.
                let value = if rep == Rep::Tensor {
                    let element = self.tensor_element_type(argument)?;
                    self.dense_tensor_list(value, element)?
                } else if let Ok(ty) = self.operand_type(argument)
                    && matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Matrix(..)
                    )
                {
                    self.matrix_rows(value, ty)?
                } else {
                    value
                };
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                let reference = self.runtime_ref(&abi::PRINT_LIST)?;
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        mode,
                    ],
                );
            }
            Rep::Record => {
                let reference = self.runtime_ref(&abi::PRINT_RECORD)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Opt => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                let reference = self.runtime_ref(&abi::PRINT_OPT)?;
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        mode,
                    ],
                );
            }
            Rep::Map | Rep::Set => {
                let mode = self.builder.ins().iconst(types::I32, i64::from(dynamic));
                let reference = self.runtime_ref(&abi::PRINT_MAP)?;
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        mode,
                    ],
                );
            }
            Rep::Regex | Rep::Match | Rep::Dec | Rep::Inf | Rep::Ins => {
                let text = self.render_text(value, rep)?;
                let reference = self.runtime_ref(&abi::PRINT_TEXT)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, text],
                );
            }
            Rep::Text | Rep::Char => {
                let reference = self.runtime_ref(&abi::PRINT_TEXT)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Func => return Err(Decline::new("function value print")),
            Rep::Unit => return Err(Decline::new("unit print")),
        }
        Ok(())
    }
}
