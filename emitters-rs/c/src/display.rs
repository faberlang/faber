//! Arena-free `FILE *` streaming display for settled-static C bodies.
//!
//! Settled-static functions omit `faber_arena *faber_a`, so printing lists,
//! classes, unions, and optionals streams directly to `stdout`/`stderr` through
//! `fputs`/`fprintf` and fixed stack scratch buffers instead of building
//! intermediate arena strings through `faber_join`.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::genus::Shape;
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, IntWidth, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::DefId;
use radix_types::BitsWidth;
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Request an arena-free `FILE *` streaming display helper for a genus and return its call text.
    pub(crate) fn fprint_genus(
        &mut self,
        stream: &str,
        text: &str,
        def_id: DefId,
    ) -> Result<String, CodegenError> {
        if !self.fprints.contains(&def_id) {
            self.fprints.push(def_id);
        }
        let c_name = self.genus(def_id)?.c_name.clone();
        self.support.need_stdio();
        Ok(format!("{c_name}_fprint({stream}, {text})"))
    }

    /// Emit `(prototypes, definitions)` for all requested arena-free genus streaming helpers.
    pub(crate) fn fprint_functions(&mut self) -> Result<(String, String), CodegenError> {
        let mut prototypes = String::new();
        let mut definitions = String::new();
        let mut done = 0;
        while done < self.fprints.len() {
            let def_id = self.fprints[done];
            done += 1;
            if matches!(self.genus(def_id)?.shape, Shape::Enum { .. }) {
                let (prototype, definition) = self.enum_fprint(def_id)?;
                prototypes.push_str(&prototype);
                definitions.push_str(&definition);
                continue;
            }
            let (c_name, name, fields) = {
                let genus = self.genus(def_id)?;
                (
                    genus.c_name.clone(),
                    genus.name.clone(),
                    genus.fields.clone(),
                )
            };
            let signature =
                format!("static void {c_name}_fprint(FILE *faber_out, const {c_name} *value)");
            prototypes.push_str(&signature);
            prototypes.push_str(";\n");
            self.support.need_stdio();
            if fields.is_empty() {
                write!(
                    definitions,
                    "{signature} {{\n    (void)value;\n    fputs({}, faber_out);\n}}\n\n",
                    self.text_literal(&format!("{name} {{}}"))?
                )
                .ok();
                continue;
            }
            let mut body = format!(
                "    fputs({}, faber_out);\n",
                self.text_literal(&format!("{name} {{ "))?
            );
            for (position, field) in fields.iter().enumerate() {
                let separator = if position == 0 { "" } else { ", " };
                writeln!(
                    body,
                    "    fputs({}, faber_out);",
                    self.text_literal(&format!("{separator}{} = ", field.name))?
                )
                .ok();
                let read = format!("value->{}", field.c_name);
                let stmt = self.fprint_field("faber_out", &read, field.ty)?;
                writeln!(body, "    {stmt}").ok();
            }
            body.push_str("    fputs(\" }\", faber_out);\n");
            write!(definitions, "{signature} {{\n{body}}}\n\n").ok();
        }
        Ok((prototypes, definitions))
    }

    /// Emit an arena-free `FILE *` streaming display helper for one collected enumeration.
    pub(crate) fn enum_fprint(&mut self, def_id: DefId) -> Result<(String, String), CodegenError> {
        if let Some(info) = self.conversio_fault_info(def_id) {
            self.support.need_stdio();
            self.support.need(Helper::Conv);
            let signature = format!(
                "static void {}_fprint(FILE *faber_out, const {} *value)",
                info.c_name, info.c_name
            );
            let body = format!(
                "    if (value->tag == {}) {{ faber_conv_fault_fprint(faber_out, false, value->{}, value->{}); return; }}\n    faber_conv_fault_fprint(faber_out, true, value->{}, value->{});\n",
                info.failed_tag,
                info.failed_from,
                info.failed_to,
                info.out_of_range_from,
                info.out_of_range_to
            );
            return Ok((
                format!("{signature};\n"),
                format!("{signature} {{\n{body}}}\n\n"),
            ));
        }
        let (c_name, name, variants) = {
            let genus = self
                .genera
                .get(&def_id)
                .ok_or_else(|| unsupported("union outside the program"))?;
            let Shape::Enum { variants } = &genus.shape else {
                return Err(unsupported("enumeration outside the program"));
            };
            (genus.c_name.clone(), genus.name.clone(), variants.clone())
        };
        let signature =
            format!("static void {c_name}_fprint(FILE *faber_out, const {c_name} *value)");
        self.support.need_stdio();
        let mut body = String::new();
        for (position, variant) in variants.iter().enumerate() {
            let last = position + 1 == variants.len();
            let arm = if variant.fields.is_empty() {
                let head = self.text_literal(&format!("{name}.{}", variant.name))?;
                format!("fputs({head}, faber_out); return;")
            } else {
                let mut stmts = format!(
                    "fputs({}, faber_out); ",
                    self.text_literal(&format!("{name}.{} {{ ", variant.name))?
                );
                for (at, field) in variant.fields.iter().enumerate() {
                    let separator = if at == 0 { "" } else { ", " };
                    write!(
                        stmts,
                        "fputs({}, faber_out); ",
                        self.text_literal(&format!("{separator}{} = ", field.name))?
                    )
                    .ok();
                    let read = format!("value->{}", field.c_name);
                    let field_stmt = self.fprint_field("faber_out", &read, field.ty)?;
                    write!(stmts, "{field_stmt} ").ok();
                }
                stmts.push_str("fputs(\" }\", faber_out); return;");
                stmts
            };
            if last {
                writeln!(body, "    {arm}").ok();
            } else {
                writeln!(body, "    if (value->tag == {}) {{ {arm} }}", variant.tag).ok();
            }
        }
        let definition = format!("{signature} {{\n{body}}}\n\n");
        Ok((format!("{signature};\n"), definition))
    }

    /// Emit one C statement that writes a typed value directly to `stream` without arena allocation.
    pub(crate) fn fprint_field(
        &mut self,
        stream: &str,
        read: &str,
        ty: Ty,
    ) -> Result<String, CodegenError> {
        let tokens = self.names.display_tokens().clone();
        match ty {
            Ty::WideInt => {
                self.support.need_ints();
                Ok(format!(
                    "fputs(faber_i128_text({read}, (char[41]){{0}}), {stream});"
                ))
            }
            Ty::Text => {
                self.support.need(Helper::Text);
                Ok(format!("faber_fprint_quoted({stream}, {read});"))
            }
            Ty::Int => {
                self.support.need_ints();
                Ok(format!("fprintf({stream}, \"%\" PRId64, {read});"))
            }
            Ty::Char => {
                self.support.need(Helper::Text);
                Ok(format!(
                    "fputs(faber_char_text_into((uint32_t)({read}), (char[5]){{0}}), {stream});"
                ))
            }
            Ty::Bool => {
                let yes = self.text_literal(&tokens.true_)?;
                let no = self.text_literal(&tokens.false_)?;
                Ok(format!("fputs(({read}) ? {yes} : {no}, {stream});"))
            }
            Ty::Float => {
                self.support.need(Helper::Float);
                Ok(format!(
                    "fputs(faber_f64_text({read}, (char[FABER_F64_TEXT]){{0}}), {stream});"
                ))
            }
            Ty::Float32 => {
                self.support.need(Helper::Float);
                Ok(format!(
                    "fputs(faber_f32_text({read}, (char[FABER_F32_TEXT]){{0}}), {stream});"
                ))
            }
            Ty::Decimal => {
                self.support.need(Helper::Decimal);
                Ok(format!(
                    "fputs(faber_dec_text_into({read}, (char[48]){{0}}), {stream});"
                ))
            }
            Ty::Sized(width) | Ty::Modular(width) | Ty::Saturating(width) => {
                self.support.need_ints();
                match width {
                    IntWidth::I8 | IntWidth::I16 | IntWidth::I32 => Ok(format!(
                        "fprintf({stream}, \"%\" PRId64, (int64_t)({read}));"
                    )),
                    IntWidth::U8 | IntWidth::U16 | IntWidth::U32 | IntWidth::U64 => Ok(format!(
                        "fprintf({stream}, \"%\" PRIu64, (uint64_t)({read}));"
                    )),
                }
            }
            Ty::Bits(width) => {
                self.support.need_ints();
                let spec = match width {
                    BitsWidth::B8 => "0x%02\" PRIx8 \"",
                    BitsWidth::B16 => "0x%04\" PRIx16 \"",
                    BitsWidth::B32 => "0x%08\" PRIx32 \"",
                    BitsWidth::B64 => "0x%016\" PRIx64 \"",
                    BitsWidth::Width(_) => {
                        return Err(not_yet("printing wide raw bits field"));
                    }
                };
                Ok(format!("fprintf({stream}, \"{spec}\", {read});"))
            }
            Ty::List(elem) | Ty::Set(elem) => {
                Ok(format!("{};", self.fprint_list(stream, read, elem, false)?))
            }
            Ty::Class(def_id) => Ok(format!("{};", self.fprint_genus(stream, read, def_id)?)),
            Ty::Vector(elem, width) => {
                let operand = Operand::new(read.to_owned(), Value::Vector(elem, width));
                let shown = self.vector_show(&operand, elem, width)?;
                Ok(format!("fputs({shown}, {stream});"))
            }
            Ty::Matrix(elem, rows, columns) => {
                let operand = Operand::new(read.to_owned(), Value::Matrix(elem, rows, columns));
                let shown = self.matrix_show(&operand, elem, rows, columns);
                Ok(format!("fputs({shown}, {stream});"))
            }
            Ty::Opt(inner) => {
                let none = self.text_literal(&tokens.none)?;
                if inner.is_pointer() {
                    let inner_stmt = self.fprint_field(stream, read, inner.ty())?;
                    Ok(format!(
                        "if ({read} == NULL) {{ fputs({none}, {stream}); }} else {{ {inner_stmt} }}"
                    ))
                } else {
                    let inner_read = format!("({read}).value");
                    let inner_stmt = self.fprint_field(stream, &inner_read, inner.ty())?;
                    Ok(format!(
                        "if (!({read}).has) {{ fputs({none}, {stream}); }} else {{ {inner_stmt} }}"
                    ))
                }
            }
            Ty::None => {
                let none = self.text_literal(&tokens.none)?;
                Ok(format!("fputs({none}, {stream});"))
            }
            Ty::BigInt
            | Ty::Value
            | Ty::Regex
            | Ty::Match
            | Ty::Map(..)
            | Ty::Tensor(_)
            | Ty::Record(_)
            | Ty::Range
            | Ty::Func(_) => Err(not_yet("arena-free field display for this class")),
        }
    }

    /// Emit an arena-free `FILE *` streaming display call for a list or set value.
    pub(crate) fn fprint_list(
        &mut self,
        stream: &str,
        text: &str,
        elem: Elem,
        as_float: bool,
    ) -> Result<String, CodegenError> {
        if matches!(elem, Elem::Class(_)) {
            return Err(not_yet("display of a list of genus"));
        }
        if matches!(elem, Elem::Tensor(_)) {
            return Err(not_yet("display of a list of tensors"));
        }
        if elem == Elem::BigInt {
            return Err(not_yet("arena-free display of a list of inf"));
        }
        self.support.need(Helper::List(elem, ListOp::Struct));
        self.support.need_stdio();
        if elem == Elem::Float32 && as_float {
            return Ok(format!("faber_list_f32_fprint_as_float({stream}, {text})"));
        }
        if elem == Elem::OptionalInt {
            let none = self.text_literal(&self.names.display_tokens().none.clone())?;
            return Ok(format!(
                "faber_list_opt_i64_fprint({stream}, {text}, {none})"
            ));
        }
        if elem != Elem::Bool {
            return Ok(format!(
                "faber_list_{}_fprint({stream}, {text})",
                self.elem_suffix(elem)?
            ));
        }
        let tokens = self.names.display_tokens();
        let (yes, no) = (
            self.text_literal(&tokens.true_)?,
            self.text_literal(&tokens.false_)?,
        );
        Ok(format!(
            "faber_list_bool_fprint({stream}, {text}, {yes}, {no})"
        ))
    }
}
