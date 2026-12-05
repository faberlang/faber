//! Fixed-layout genus decoding for the C tensor byte-conversion route.
//!
//! The C tensor carrier keeps a genus row as an opaque arena-object pointer. This module validates
//! the semantic row layout before admitting conversion and materializes every row exactly once;
//! ordinary tensor indexing and field stores then use the existing genus and tensor paths.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, IntWidth, TensorElem, Ty, TypeView, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::DefId;
use radix_types::{IndexExpr, Type, TypeId};
use std::fmt::Write as _;

const MAX_GENUS_ROW_BYTES: usize = 4096;

#[derive(Clone, Copy)]
enum RowFieldKind {
    Scalar(TensorElem),
    FixedList { element: TensorElem, length: usize },
}

#[derive(Clone)]
struct RowField {
    c_name: String,
    class: Ty,
    offset: usize,
    kind: RowFieldKind,
}

impl Emitter<'_> {
    /// Decode little-endian fixed-layout genus rows into fresh arena objects in a tensor.
    pub(crate) fn tensor_from_genus_bytes(
        &mut self,
        source: &radix_hir::HirExpression,
        target: TypeId,
        element: TensorElem,
        params: &[radix_lexer::Symbol],
        recovery: Option<&radix_hir::HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let TensorElem::Genus(def_id) = element else {
            return Err(unsupported("record tensor decoder without a genus element"));
        };
        if self.endian_hint(params) != Some(false) {
            return Err(not_yet(
                "record tensor conversion requires little-endian order",
            ));
        }
        let (fields, row_width) = self.genus_row_fields(DefId(def_id))?;
        if row_width == 0 {
            return Err(not_yet("fixed-layout genus tensor has zero row width"));
        }

        let Some(source_ty) = source.ty else {
            return Err(unsupported(
                "byte-list-to-tensor source without a resolved type",
            ));
        };
        let Some(shape_id) = crate::tensor::tensor_shape_id(self.types, target) else {
            return Err(not_yet("byte-list-to-tensor target without a tensor shape"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(not_yet(
                "byte-list-to-tensor conversion with a non-tuple shape",
            ));
        };
        let rank = axes.len();
        let mut dimensions = Vec::with_capacity(rank);
        for axis in axes {
            dimensions.push(self.extent_text(*axis)?);
        }

        let mut value = self.expr(source)?;
        if value.value != Value::List(Elem::Bits(radix_types::BitsWidth::B8)) {
            return Err(not_yet("record tensor source outside byte-list storage"));
        }
        if crate::conversio::is_bounded_byte_list_type(self.types, source_ty) {
            value = self.bounded_bytes_to_unbounded(&value);
        }
        let mut effect = value.effect;
        let prelude = self.bind(&mut value)?;
        self.support.need(Helper::Tensor(element.family()));
        self.support.need(Helper::Arena);
        self.support.need(Helper::Trap);
        self.need_class(Ty::Tensor(element));

        let n = self.temps;
        self.temps += 1;
        let count = format!("faber_record_count{n}");
        let length = format!("faber_record_length{n}");
        let shape = format!("faber_record_shape{n}");
        let data = format!("faber_record_data{n}");
        let row = format!("faber_record_row{n}");
        let source_name = value.text;
        let marker = element.marker();
        let shape_decl = if rank == 0 {
            String::new()
        } else {
            format!("const int64_t {shape}[] = {{{}}}; ", dimensions.join(", "))
        };
        let shape_arg = if rank == 0 {
            "NULL".to_owned()
        } else {
            shape.clone()
        };
        let genus = self
            .genera
            .get(&DefId(def_id))
            .ok_or_else(|| unsupported("genus outside the program"))?;
        let c_name = genus.c_name.clone();
        if self.current_is_static_body() {
            return Err(not_yet(
                "record tensor byte decoding in an arena-elided static function",
            ));
        }
        let mut decode = String::new();
        writeln!(
            decode,
            "{c_name} *faber_record_cell{n} = faber_alloc(faber_a, sizeof *faber_record_cell{n});"
        )
        .ok();
        for (field_index, field) in fields.iter().enumerate() {
            let (scalar, repeat) = match field.kind {
                RowFieldKind::Scalar(scalar) => (scalar, 1),
                RowFieldKind::FixedList { element, length } => (element, length),
            };
            if let RowFieldKind::FixedList { length, .. } = field.kind {
                let Ty::List(list_element) = field.class else {
                    return Err(unsupported(
                        "record tensor fixed list field carrier mismatch",
                    ));
                };
                let suffix = self.elem_suffix(list_element)?;
                let c_type = self.elem_list_c_pointer(list_element)?;
                self.support.need(Helper::List(list_element, ListOp::New));
                let list = format!("faber_record_list{n}_{field_index}");
                writeln!(
                    decode,
                    "{c_type}{list} = faber_list_{suffix}_new_fixed(faber_a, INT64_C({length}));"
                )
                .ok();
                let index = format!("faber_record_cell_index{n}_{field_index}");
                let offset = field.offset;
                let width = tensor_byte_width(scalar)
                    .ok_or_else(|| not_yet("fixed-layout genus tensor list element width"))?;
                let decoded =
                    record_decode_expr(scalar, &format!("faber_record_bits{n}_{field_index}"))?;
                writeln!(
                    decode,
                    "for (size_t {index} = 0; {index} < {repeat}; ++{index}) {{"
                )
                .ok();
                writeln!(
                    decode,
                    "    uint64_t faber_record_bits{n}_{field_index} = 0;"
                )
                .ok();
                for byte in 0..width {
                    writeln!(
                        decode,
                        "    faber_record_bits{n}_{field_index} |= (uint64_t){source_name}->items[{row} * {row_width} + {offset} + {index} * {width} + {byte}] << ({});",
                        byte * 8
                    )
                    .ok();
                }
                writeln!(
                    decode,
                    "    {list}->items[{index}] = ({})({decoded});",
                    scalar.c_type()
                )
                .ok();
                writeln!(decode, "}}").ok();
                writeln!(decode, "{list}->len = INT64_C({length});").ok();
                writeln!(decode, "faber_record_cell{n}->{} = {list};", field.c_name).ok();
            } else {
                let width = tensor_byte_width(scalar)
                    .ok_or_else(|| not_yet("fixed-layout genus tensor scalar width"))?;
                let bits = format!("faber_record_bits{n}_{field_index}");
                writeln!(decode, "uint64_t {bits} = 0;").ok();
                for byte in 0..width {
                    writeln!(
                        decode,
                        "{bits} |= (uint64_t){source_name}->items[{row} * {row_width} + {} + {byte}] << ({});",
                        field.offset,
                        byte * 8
                    )
                    .ok();
                }
                let decoded = record_decode_expr(scalar, &bits)?;
                let c_type = self.c_type(field.class)?;
                writeln!(
                    decode,
                    "faber_record_cell{n}->{} = ({c_type})({decoded});",
                    field.c_name
                )
                .ok();
            }
        }
        let element_data = format!("faber_record_cell{n}");
        let text = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Tensor(element) {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!(
                    "(__extension__ ({{ {prelude}{shape_decl} const size_t {count} = faber_tensor_{marker}_shape_count({rank}, {shape_arg}); \
                     const int64_t {length} = (int64_t)({source_name})->len; \
                     (({count} <= SIZE_MAX / {row_width}) && (uint64_t){length} == (uint64_t){count} * {row_width}) ? \
                     (__extension__ ({{ void **{data} = {count} == 0 ? NULL : malloc({count} * sizeof *{data}); \
                     if ({count} != 0 && {data} == NULL) faber_trap(\"out of memory\"); \
                     for (size_t {row} = 0; {row} < {count}; ++{row}) {{ {decode} {data}[{row}] = {element_data}; }} \
                     faber_tensor_{marker} {element_data}_tensor = faber_tensor_{marker}_from((int64_t){count}, {data}, {rank}, {shape_arg}); free({data}); {element_data}_tensor; }})) : {}; }}))",
                    fallback.text
                )
            }
            None => {
                let payload = self.text_literal(
                    radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH,
                )?;
                let route = self
                    .fault_route_kind(&payload, radix_runtime_contract::trap::TrapKind::Conversion);
                format!(
                    "(__extension__ ({{ {prelude}{shape_decl} const size_t {count} = faber_tensor_{marker}_shape_count({rank}, {shape_arg}); \
                     const int64_t {length} = (int64_t)({source_name})->len; \
                     if ({count} > SIZE_MAX / {row_width}) {{ faber_trap(\"tensor element count overflow\"); }} \
                     if ((uint64_t){length} != (uint64_t){count} * {row_width}) {{ {route} }} \
                     void **{data} = {count} == 0 ? NULL : malloc({count} * sizeof *{data}); \
                     if ({count} != 0 && {data} == NULL) faber_trap(\"out of memory\"); \
                     for (size_t {row} = 0; {row} < {count}; ++{row}) {{ {decode} {data}[{row}] = {element_data}; }} \
                     faber_tensor_{marker} {element_data}_tensor = faber_tensor_{marker}_from((int64_t){count}, {data}, {rank}, {shape_arg}); free({data}); {element_data}_tensor; }}))"
                )
            }
        };
        Ok(Operand::new(text, Value::Tensor(element)).with_effect(effect))
    }

    fn genus_row_fields(&mut self, def_id: DefId) -> Result<(Vec<RowField>, usize), CodegenError> {
        let genus_fields = self
            .genera
            .get(&def_id)
            .ok_or_else(|| unsupported("genus outside the program"))?
            .fields
            .clone();
        let mut fields = Vec::with_capacity(genus_fields.len());
        let mut offset = 0usize;
        let mut maximum_alignment = 1usize;
        for field in &genus_fields {
            if field.sponte {
                return Err(not_yet("fixed-layout genus tensor optional field"));
            }
            let (kind, size, alignment) = self.genus_row_field(field.type_id, field.ty)?;
            offset = align_up(offset, alignment)
                .ok_or_else(|| not_yet("fixed-layout genus tensor row width overflow"))?;
            fields.push(RowField {
                c_name: field.c_name.clone(),
                class: field.ty,
                offset,
                kind,
            });
            offset = offset
                .checked_add(size)
                .ok_or_else(|| not_yet("fixed-layout genus tensor row width overflow"))?;
            maximum_alignment = maximum_alignment.max(alignment);
        }
        if fields.is_empty() {
            return Err(not_yet("fixed-layout genus tensor has no byte fields"));
        }
        let row_width = align_up(offset, maximum_alignment)
            .ok_or_else(|| not_yet("fixed-layout genus tensor row width overflow"))?;
        if row_width > MAX_GENUS_ROW_BYTES {
            return Err(not_yet(
                "fixed-layout genus tensor row exceeds the C layout limit",
            ));
        }
        self.support.need(Helper::Arena);
        Ok((fields, row_width))
    }

    fn genus_row_field(
        &mut self,
        type_id: TypeId,
        class: Ty,
    ) -> Result<(RowFieldKind, usize, usize), CodegenError> {
        if let Some((element, width)) = row_scalar(self.type_view(), type_id) {
            self.need_class(class);
            return Ok((RowFieldKind::Scalar(element), width, width));
        }
        let (_, mut resolved) = self.types.peel_access_marker(type_id);
        while let Type::Alias(_, inner) = self.types.get(resolved) {
            resolved = *inner;
        }
        let Type::BoundedArray {
            element: inner,
            capacity,
        } = self.types.get(resolved)
        else {
            return Err(not_yet(
                "fixed-layout genus tensor field outside scalar storage",
            ));
        };
        let IndexExpr::Literal(length) = self.types.get_index(*capacity) else {
            return Err(not_yet(
                "fixed-layout genus tensor list field without a literal bound",
            ));
        };
        let length = usize::try_from(*length)
            .map_err(|_| not_yet("fixed-layout genus tensor list field capacity overflow"))?;
        let Some((element, width)) = row_scalar(self.type_view(), *inner) else {
            return Err(not_yet(
                "fixed-layout genus tensor list element outside scalar storage",
            ));
        };
        let Ty::List(list_element) = class else {
            return Err(unsupported(
                "fixed-layout genus tensor list field class mismatch",
            ));
        };
        if list_element.ty() != element.ty() {
            return Err(unsupported(
                "fixed-layout genus tensor list element mismatch",
            ));
        }
        self.need_class(Ty::List(list_element));
        let size = width
            .checked_mul(length)
            .ok_or_else(|| not_yet("fixed-layout genus tensor list field width overflow"))?;
        Ok((RowFieldKind::FixedList { element, length }, size, width))
    }
}

fn row_scalar(types: TypeView<'_>, type_id: TypeId) -> Option<(TensorElem, usize)> {
    let elem = match classify(types, type_id).ok()? {
        Ty::Int => TensorElem::Int,
        Ty::Float32 => TensorElem::Float32,
        Ty::Sized(width) => TensorElem::Sized(width),
        _ => return None,
    };
    tensor_byte_width(elem).map(|width| (elem, width))
}

fn tensor_byte_width(elem: TensorElem) -> Option<usize> {
    match elem {
        TensorElem::Sized(IntWidth::I8 | IntWidth::U8) => Some(1),
        TensorElem::Genus(_) => None,
        other => crate::tensor::tensor_element_byte_width(other),
    }
}

fn record_decode_expr(elem: TensorElem, bits: &str) -> Result<String, CodegenError> {
    match elem {
        TensorElem::Sized(IntWidth::I8) => Ok(format!("faber_bits_read_i8((uint8_t){bits})")),
        TensorElem::Sized(IntWidth::U8) => Ok(format!("(uint8_t){bits}")),
        other => crate::tensor::tensor_byte_decode(other, bits)
            .ok_or_else(|| not_yet("fixed-layout genus tensor field decoder")),
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    let padding = (alignment - (value % alignment)) % alignment;
    value.checked_add(padding)
}
