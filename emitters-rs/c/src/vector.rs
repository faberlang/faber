//! Fixed-lane value carriers for the numeric vector subset.
//!
//! Each concrete `(element carrier, lane count)` is emitted as a small C struct with an inline
//! lane array. Struct assignment, parameter passing, and return therefore copy all lanes; no
//! arena allocation or pointer identity is involved. Register arithmetic and matrix operations
//! remain outside this module.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, TensorElem, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{
    HirArrayElement, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind,
    HirShapedConversion,
};
use radix_types::{IndexExpr, Type, TypeId};
use std::fmt::Write as _;

pub(crate) fn carrier_name(element: TensorElem, width: u8) -> String {
    format!("faber_vector_{}x{width}", element.marker())
}

pub(crate) fn list_element(element: TensorElem) -> Elem {
    match element {
        TensorElem::Bool => Elem::Bool,
        TensorElem::Int => Elem::Int,
        TensorElem::Float => Elem::Float,
        TensorElem::Float32 => Elem::Float32,
        TensorElem::Sized(width) => Elem::Sized(width),
        TensorElem::Modular(width) => Elem::Modular(width),
        TensorElem::Bits(width) => Elem::Bits(width),
        // Vectors never carry the optional family (vector_elem refuses it); the
        // arm keeps the match total over the shared element enum.
        TensorElem::Opt => Elem::OptionalInt,
        TensorElem::Class(id) => Elem::Class(radix_hir::DefId(id)),
    }
}

fn is_bridge(source: TensorElem, target: TensorElem) -> bool {
    matches!(
        (source, target),
        (
            TensorElem::Sized(crate::ty::IntWidth::U32),
            TensorElem::Float32
        ) | (TensorElem::Float32, TensorElem::Float)
    )
}

fn vector_lane_read(text: String, element: TensorElem) -> String {
    match element {
        TensorElem::Bool
        | TensorElem::Float
        | TensorElem::Float32
        | TensorElem::Opt
        | TensorElem::Class(_) => text,
        TensorElem::Sized(crate::ty::IntWidth::U64)
        | TensorElem::Modular(crate::ty::IntWidth::U64)
        | TensorElem::Bits(radix_types::BitsWidth::B64) => format!("((faber_i128){text})"),
        TensorElem::Int | TensorElem::Sized(_) | TensorElem::Modular(_) | TensorElem::Bits(_) => {
            format!("((int64_t){text})")
        }
    }
}

/// Read a static unsigned literal used by a typechecked vector range slice.
fn vector_slice_literal(expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        _ => None,
    }
}

impl Emitter<'_> {
    /// Emit deterministic value-struct declarations and only the display helpers that are used.
    pub(crate) fn vector_declarations(&self) -> String {
        let mut out = String::new();
        for &(element, width) in &self.vectors {
            let name = carrier_name(element, width);
            writeln!(
                out,
                "typedef struct {name} {{ {} lanes[{width}]; }} {name};",
                element.c_type()
            )
            .ok();
        }
        if self
            .vector_shows
            .iter()
            .any(|(element, _)| *element == TensorElem::Bool)
        {
            out.push_str(
                "static inline __attribute__((unused)) const char *faber_vector_bool_show(\n\
                 const bool *lanes, size_t width, char *buffer, const char *yes, const char *no) {\n\
                 size_t at = 0;\n\
                 size_t lane;\n\
                 buffer[at++] = '[';\n\
                 for (lane = 0; lane < width; lane++) {\n\
                 const char *text = lanes[lane] ? yes : no;\n\
                 size_t length = strlen(text);\n\
                 if (lane > 0) { buffer[at++] = ','; buffer[at++] = ' '; }\n\
                 memcpy(buffer + at, text, length); at += length;\n\
                 }\n\
                 buffer[at++] = ']'; buffer[at] = '\\0'; return buffer;\n\
                 }\n\n",
            );
        }
        for &(element, width) in &self.vector_shows {
            let name = carrier_name(element, width);
            let (formatter, buffer_size) = match element {
                TensorElem::Bool => continue,
                TensorElem::Float => ("faber_f64_text", "FABER_F64_TEXT"),
                TensorElem::Float32 => ("faber_f32_text", "FABER_F32_TEXT"),
                _ => ("faber_i128_text", "41"),
            };
            writeln!(
                out,
                "FABER_VECTOR_SHOW({}, {width}, {formatter}, {buffer_size})",
                name.trim_start_matches("faber_vector_")
            )
            .ok();
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// Lower an array literal in a known fixed-lane vector context.
    pub(crate) fn vector_literal(
        &mut self,
        elements: &[HirArrayElement],
        element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        if elements.len() != usize::from(width) {
            return Err(unsupported("vector literal with a lane count mismatch"));
        }
        let mut operands = Vec::with_capacity(elements.len());
        for entry in elements {
            let HirArrayElement::Expr(expr) = entry else {
                return Err(not_yet("vector literal with spread or inferred elements"));
            };
            let value = self.expr(expr)?;
            let value = self.settle(value, element.ty())?;
            if value.value != Value::from(element.ty()) {
                return Err(unsupported("vector lane stored without a store check"));
            }
            operands.push(value);
        }
        let prelude = self.sequence(&mut operands)?;
        let lanes = operands
            .iter()
            .map(|operand| operand.text.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let name = carrier_name(element, width);
        Ok(Operand::new(
            wrap(&prelude, &format!("({name}){{ .lanes = {{{lanes}}} }}")),
            Value::Vector(element, width),
        ))
    }

    /// Read an in-range lane directly or check its run-time index before selecting.
    pub(crate) fn vector_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        let mut vector = self.expr(base)?;
        if vector.value != Value::Vector(element, width) {
            return Err(unsupported("vector lane read from another carrier"));
        }
        let mut position = self.expr(index)?;
        if position.effect {
            return Err(not_yet("vector lane index with effects"));
        }
        let lane = position
            .constant
            .and_then(|n| u8::try_from(n).ok())
            .filter(|lane| *lane < width);
        if let Some(lane) = lane {
            let effect = vector.effect || position.effect;
            let mut operands = [vector, position];
            let prelude = self.sequence(&mut operands)?;
            let [vector, _position] = operands;
            let text = format!("({}).lanes[{lane}]", vector.text);
            return Ok(Operand::new(
                wrap(&prelude, &vector_lane_read(text, element)),
                Value::from(element.ty()),
            )
            .with_effect(effect));
        }

        let effect = vector.effect || position.effect;
        let mut prelude = self.bind(&mut vector)?;
        let (index_prelude, lane) = self.vector_runtime_lane_index(&mut position, width)?;
        prelude.push_str(&index_prelude);
        let text = format!("({}).lanes[{lane}]", vector.text);
        Ok(Operand::new(
            wrap(&prelude, &vector_lane_read(text, element)),
            Value::from(element.ty()),
        )
        .with_effect(effect))
    }

    /// Project a scalar or a reordered vector from one evaluation of the receiver.
    pub(crate) fn vector_coordinate(
        &mut self,
        mut vector: Operand,
        element: TensorElem,
        width: u8,
        field: &str,
    ) -> Result<Operand, CodegenError> {
        if !(1..=4).contains(&width) || !(1..=4).contains(&field.len()) {
            return Err(unsupported("invalid vector coordinate width"));
        }
        let effect = vector.effect;
        let declaration = self.bind(&mut vector)?;
        let mut lanes = Vec::new();
        for coordinate in field.chars() {
            let index = "xyzw"
                .find(coordinate)
                .filter(|i| *i < usize::from(width))
                .ok_or_else(|| unsupported("invalid vector coordinate"))?;
            lanes.push(format!("{}.lanes[{index}]", vector.text));
        }
        let (text, value) = if lanes.len() == 1 {
            (
                vector_lane_read(lanes.pop().unwrap(), element),
                Value::from(element.ty()),
            )
        } else {
            let width = lanes.len() as u8;
            self.need_class(Ty::Vector(element, width));
            let name = carrier_name(element, width);
            (
                format!("({name}){{ .lanes = {{{}}} }}", lanes.join(", ")),
                Value::Vector(element, width),
            )
        };
        Ok(Operand::new(wrap(&declaration, &text), value).with_effect(effect))
    }

    /// Copy a statically bounded vector range into its analyzed fixed-width carrier.
    /// Typechecking proves the endpoints fit the source width; keeping them literal here
    /// avoids introducing a run-time bounds path for this by-value slice.
    pub(crate) fn vector_range_slice(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        element: TensorElem,
        result_width: u8,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
        else {
            return Err(not_yet("vector range slice with a non-interval index"));
        };
        let Some(start) = vector_slice_literal(start) else {
            return Err(not_yet("vector range slice with a non-literal start"));
        };
        let Some(end) = vector_slice_literal(end) else {
            return Err(not_yet("vector range slice with a non-literal end"));
        };
        let step = match step {
            Some(step) => vector_slice_literal(step),
            None => Some(1),
        }
        .filter(|step| *step > 0)
        .ok_or_else(|| not_yet("vector range slice with an invalid literal step"))?;
        let end = if matches!(kind, HirRangeKind::Inclusive) {
            end.checked_add(1)
                .ok_or_else(|| not_yet("vector range slice endpoint overflow"))?
        } else {
            end
        };

        let mut vector = self.expr(base)?;
        let Value::Vector(source_element, source_width) = vector.value else {
            return Err(unsupported("vector range slice from another carrier"));
        };
        if source_element != element || start > end || end > u64::from(source_width) {
            return Err(unsupported(
                "vector range slice outside its analyzed carrier",
            ));
        }
        let selected_width = (end - start).div_ceil(step);
        if selected_width != u64::from(result_width) {
            return Err(unsupported("vector range slice result width mismatch"));
        }

        self.need_class(Ty::Vector(element, result_width));
        let effect = vector.effect;
        let declaration = self.bind(&mut vector)?;
        let mut lanes = Vec::with_capacity(usize::from(result_width));
        let mut lane = start;
        while lane < end {
            lanes.push(format!("{}.lanes[{lane}]", vector.text));
            let Some(next) = lane.checked_add(step) else {
                break;
            };
            lane = next;
        }
        let name = carrier_name(element, result_width);
        let text = format!("({name}){{ .lanes = {{{}}} }}", lanes.join(", "));
        Ok(Operand::new(
            wrap(&declaration, &text),
            Value::Vector(element, result_width),
        )
        .with_effect(effect))
    }

    /// Replace an in-range lane directly or check its run-time index before storing.
    pub(crate) fn vector_write(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        value: &HirExpression,
        element: TensorElem,
        width: u8,
    ) -> Result<String, CodegenError> {
        let vector = self.expr(base)?;
        if vector.value != Value::Vector(element, width) {
            return Err(unsupported("vector lane assignment to another carrier"));
        }
        let mut position = self.expr(index)?;
        if position.effect {
            return Err(not_yet("vector lane index with effects"));
        }
        let lane = position
            .constant
            .and_then(|n| u8::try_from(n).ok())
            .filter(|lane| *lane < width);
        let value = self.expr(value)?;
        let value = self.settle(value, element.ty())?;
        if value.value != Value::from(element.ty()) {
            return Err(unsupported("vector lane stored without a store check"));
        }
        if [&position, &value]
            .iter()
            .filter(|operand| operand.effect)
            .count()
            > 1
        {
            return Err(not_yet(
                "vector lane assignment with calls on multiple sides",
            ));
        }
        if let Some(lane) = lane {
            return Ok(format!("({}).lanes[{lane}] = {};", vector.text, value.text));
        }
        let (prelude, lane) = self.vector_runtime_lane_index(&mut position, width)?;
        Ok(format!(
            "{prelude}({}).lanes[{lane}] = {};",
            vector.text, value.text
        ))
    }

    /// Bind a dynamic lane once, then check both signed and upper bounds.
    /// Exact and unbounded integers are checked before narrowing so large values cannot alias
    /// an in-range lane through an implementation-defined C conversion.
    fn vector_runtime_lane_index(
        &mut self,
        position: &mut Operand,
        width: u8,
    ) -> Result<(String, String), CodegenError> {
        let mut prelude = String::new();
        let index_value = position.value;
        prelude.push_str(&self.bind(position)?);
        let index_text = position.text.clone();
        self.support.need(Helper::Trap);
        let trap = crate::trap::c_trap_lit(
            "array index out of bounds",
            radix_runtime_contract::trap::TrapKind::ProgramLogic,
        );
        let lane = match index_value {
            Value::Int => index_text,
            Value::Exact => {
                prelude.push_str(&format!(
                    "if ({index_text} < 0 || {index_text} >= {width}) {trap}; "
                ));
                let mut lane = Operand::new(format!("((int64_t)({index_text}))"), Value::Int);
                prelude.push_str(&self.bind(&mut lane)?);
                lane.text
            }
            Value::BigInt => {
                self.support.need(Helper::BigInt);
                let mut exact = Operand::new("((faber_i128)0)".to_owned(), Value::Exact);
                prelude.push_str(&self.bind(&mut exact)?);
                let upper = i16::from(width) - 1;
                prelude.push_str(&format!(
                    "if (faber_magnus_try_int({index_text}, 0, {upper}, &{}) != 0) {trap}; ",
                    exact.text
                ));
                let mut lane = Operand::new(format!("((int64_t){})", exact.text), Value::Int);
                prelude.push_str(&self.bind(&mut lane)?);
                lane.text
            }
            _ => return Err(unsupported("vector lane index that is not an integer")),
        };
        prelude.push_str(&format!("if ({lane} < 0 || {lane} >= {width}) {trap}; "));
        Ok((prelude, lane))
    }

    /// Convert a fixed-lane value to a fresh growable list, preserving lane order.
    pub(crate) fn vector_to_list(
        &mut self,
        source: &HirExpression,
        element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        let vector = self.expr(source)?;
        if vector.value != Value::Vector(element, width) {
            return Err(unsupported("vector to list with a different element class"));
        }
        let elem = list_element(element);
        self.support.need(Helper::List(elem, ListOp::Of));
        Ok(Operand::new(
            format!(
                "faber_list_{}_of(faber_a, {width}, ({}).lanes)",
                self.elem_suffix(elem)?,
                vector.text
            ),
            Value::List(elem),
        )
        .with_effect(vector.effect))
    }

    /// Convert an exactly-capacity-matched bounded list into the inline lane array.
    /// Bounded-list spare cells are initialized to the element zero, so the conversion copies the
    /// full capacity, not just the live prefix.
    pub(crate) fn bounded_list_to_vector(
        &mut self,
        source: &HirExpression,
        target: (TensorElem, u8),
        source_ty: TypeId,
    ) -> Result<Operand, CodegenError> {
        let (element, width) = target;
        let Type::BoundedArray {
            element: source_element,
            capacity,
        } = peeled_type(self.types, source_ty)
        else {
            return Err(not_yet("bounded list to vector requires a bounded list"));
        };
        let Some(source_capacity) = literal_capacity(self.types, *capacity) else {
            return Err(not_yet(
                "bounded list to vector with an unresolved capacity",
            ));
        };
        if source_capacity != u64::from(width) {
            return Err(unsupported(
                "bounded list capacity does not match vector width",
            ));
        }
        if classify(self.type_view(), *source_element)? != element.ty() {
            return Err(unsupported(
                "bounded list element does not match vector element",
            ));
        }
        let mut list = self.expr(source)?;
        let expected = list_element(element);
        if list.value != Value::List(expected) {
            return Err(unsupported(
                "bounded list element does not match vector element",
            ));
        }
        let declaration = self.bind(&mut list)?;
        let name = carrier_name(element, width);
        let result = format!("faber_v{}", self.temps);
        self.temps += 1;
        let text = format!(
            "(__extension__ ({{ {declaration}{name} {result}; memcpy({result}.lanes, ({})->items, sizeof {result}.lanes); {result}; }}))",
            list.text
        );
        Ok(Operand::new(text, Value::Vector(element, width)).with_effect(list.effect))
    }

    /// Route a plain equal-width shaped vector conversion through `vector_bridge`
    /// for the two admitted pairs; any other shaped form is refused.
    pub(crate) fn shaped_vector_conversion(
        &mut self,
        conversion: &HirShapedConversion,
        target_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let unsupported_form = || not_yet("shaped_conversion_target_unsupported");
        if !conversion.params.is_empty() || conversion.recovery.is_some() {
            return Err(unsupported_form());
        }
        let (Some(source_ty), Some(target_ty)) = (conversion.source.ty, target_ty) else {
            return Err(unsupported_form());
        };
        match (
            classify(self.type_view(), source_ty),
            classify(self.type_view(), target_ty),
        ) {
            (Ok(Ty::Vector(from, source_width)), Ok(Ty::Vector(to, target_width)))
                if source_width == target_width && is_bridge(from, to) =>
            {
                self.vector_bridge(&conversion.source, from, to, target_width)
            }
            _ => Err(unsupported_form()),
        }
    }

    /// Convert between the two explicitly admitted vector bridge pairs, lane by lane.
    pub(crate) fn vector_bridge(
        &mut self,
        source: &HirExpression,
        source_element: TensorElem,
        target_element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        if !is_bridge(source_element, target_element) {
            return Err(not_yet("vector bridge element pair outside the C subset"));
        }
        let mut vector = self.expr(source)?;
        if vector.value != Value::Vector(source_element, width) {
            return Err(unsupported("vector bridge source carrier mismatch"));
        }
        let declaration = self.bind(&mut vector)?;
        let target = carrier_name(target_element, width);
        let lanes = (0..width)
            .map(|lane| {
                format!(
                    "(({}){} .lanes[{lane}])",
                    target_element.c_type(),
                    vector.text
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        Ok(Operand::new(
            wrap(
                &declaration,
                &format!("({target}){{ .lanes = {{{lanes}}} }}"),
            ),
            Value::Vector(target_element, width),
        )
        .with_effect(vector.effect))
    }

    /// Decode an endian-tagged byte list into exactly WIDTH fixed lanes. The C runtime's
    /// byte decoder handles width divisibility; this path additionally checks that the decoded
    /// lane count is the vector's static width before copying the inline array.
    fn byte_list_to_vector(
        &mut self,
        source: &HirExpression,
        target: (TensorElem, u8),
        params: &[radix_lexer::Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        if recovery.is_some() {
            return Err(not_yet("octeti to vector conversion with recovery"));
        }
        let Some(be) = self.endian_hint(params) else {
            return Err(not_yet("octeti to vector conversion without endian hint"));
        };
        let (element, width) = target;
        let lane_bytes: usize = match element {
            TensorElem::Sized(crate::ty::IntWidth::U16)
            | TensorElem::Bits(radix_types::BitsWidth::B16) => 2,
            TensorElem::Sized(crate::ty::IntWidth::U32)
            | TensorElem::Bits(radix_types::BitsWidth::B32) => 4,
            TensorElem::Sized(crate::ty::IntWidth::U64)
            | TensorElem::Bits(radix_types::BitsWidth::B64) => 8,
            _ => {
                return Err(not_yet("octeti to vector element outside the byte decoder"));
            }
        };
        let mut bytes = self.expr(source)?;
        if bytes.value != Value::List(Elem::Bits(radix_types::BitsWidth::B8)) {
            return Err(unsupported("octeti to vector source is not a byte list"));
        }
        let declaration = self.bind(&mut bytes)?;
        let result = format!("faber_v{}", self.temps);
        let lane = format!("faber_i{}", self.temps + 1);
        let byte_idx = format!("faber_b{}", self.temps + 2);
        let word = format!("faber_w{}", self.temps + 3);
        self.temps += 4;
        let carrier = carrier_name(element, width);
        let lane_c_type = element.c_type();
        self.support.need(Helper::List(
            Elem::Bits(radix_types::BitsWidth::B8),
            ListOp::Struct,
        ));
        self.support.need(Helper::Trap);
        let shift = if be {
            format!("(size_t)({lane_bytes} - 1 - {byte_idx})")
        } else {
            byte_idx.clone()
        };
        let text = format!(
            "(__extension__ ({{ {declaration} if (({bytes})->len % {lane_bytes} != 0) {len_trap}; if (({bytes})->len / {lane_bytes} != {width}) {width_trap}; {carrier} {result}; for (size_t {lane} = 0; {lane} < {width}; ++{lane}) {{ uint64_t {word} = 0; for (size_t {byte_idx} = 0; {byte_idx} < {lane_bytes}; ++{byte_idx}) {{ {word} |= (uint64_t)({bytes})->items[{lane} * {lane_bytes} + {byte_idx}] << ({shift} * 8); }} {result}.lanes[{lane}] = ({lane_c_type}){word}; }} {result}; }}))",
            bytes = bytes.text,
            len_trap = crate::trap::c_trap_lit(
                radix_runtime_contract::trap::text::BITS_LIST_LENGTH_MISMATCH,
                radix_runtime_contract::trap::TrapKind::Conversion,
            ),
            width_trap = crate::trap::c_trap_lit(
                radix_runtime_contract::trap::text::BYTES_VECTOR_LENGTH_MISMATCH,
                radix_runtime_contract::trap::TrapKind::Conversion,
            ),
        );
        Ok(Operand::new(text, Value::Vector(element, width)).with_effect(true))
    }

    /// Lower vector displays with the fixed-size runtime formatter and runner's bracket text.
    pub(crate) fn vector_show(
        &mut self,
        value: &Operand,
        element: TensorElem,
        width: u8,
    ) -> Result<String, CodegenError> {
        self.vector_shows.insert((element.family(), width));
        if element == TensorElem::Bool {
            let tokens = self.names.display_tokens();
            let yes = self.text_literal(&tokens.true_)?;
            let no = self.text_literal(&tokens.false_)?;
            let lane_text = tokens.true_.len().max(tokens.false_.len());
            let capacity = (lane_text + 2) * usize::from(width) + 3;
            return Ok(format!(
                "faber_vector_bool_show(({}).lanes, {width}, (char[{capacity}]){{0}}, {yes}, {no})",
                value.text
            ));
        }
        let lane_buffer = match element {
            TensorElem::Float => 400usize,
            TensorElem::Float32 => 64,
            _ => 41,
        };
        let capacity = (lane_buffer + 2) * usize::from(width) + 3;
        Ok(format!(
            "faber_vector_{}x{width}_text({}, (char[{capacity}]){{0}})",
            element.marker(),
            value.text
        ))
    }

    /// Convert the supported vector conversion family or return a named refusal.
    pub(crate) fn vector_conversion(
        &mut self,
        source: &HirExpression,
        target: (TensorElem, u8),
        params: &[radix_lexer::Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let (target_element, target_width) = target;
        if let HirExpressionKind::Array(elements) = &source.kind {
            return self.vector_literal(elements, target_element, target_width);
        }
        let Some(source_ty) = source.ty else {
            return Err(unsupported("vector conversion without a source type"));
        };
        let source_class = classify(self.type_view(), source_ty)?;
        match source_class {
            Ty::Vector(source_element, source_width) if source_width == target_width => {
                if source_element == target_element {
                    self.expr(source)
                } else {
                    self.vector_bridge(source, source_element, target_element, target_width)
                }
            }
            Ty::Vector(_, _) => Err(unsupported("vector bridge width mismatch")),
            Ty::List(Elem::Bits(radix_types::BitsWidth::B8)) => {
                self.byte_list_to_vector(source, target, params, recovery)
            }
            Ty::List(_) => self.bounded_list_to_vector(source, target, source_ty),
            _ => Err(not_yet("conversion to vector from this value")),
        }
    }
}

fn peeled_type(types: &radix_types::TypeTable, ty: TypeId) -> &Type {
    match types.get(ty) {
        Type::Alias(_, inner) => peeled_type(types, *inner),
        other => other,
    }
}

fn literal_capacity(types: &radix_types::TypeTable, capacity: radix_types::IndexId) -> Option<u64> {
    match types.get_index(capacity) {
        IndexExpr::Literal(value) => Some(*value),
        _ => None,
    }
}
