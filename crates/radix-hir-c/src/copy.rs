//! Aggregate duplication (`copy`) for arena-backed and stack-backed static C bodies.
//!
//! Arena-using bodies duplicate classes, lists, and tensors through generated
//! `*_copy` helpers and runtime `faber_list_*_copy`. Arena-elided static bodies
//! never allocate on the heap: non-escaping bounded lists and value-field classes
//! copy into block-scoped stack slots, while escaping or pointer-field copies in
//! arena-elided bodies fail closed with a named `not_yet`.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::genus::Shape;
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::DefId;
use radix_types::TypeId;
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Emit `(prototypes, definitions)` for requested arena-backed genus copy helpers.
    ///
    /// Each helper allocates an object from `faber_a` and copies the recorded fields
    /// through `copy_field`. A per-copy source map preserves aliases and terminates cycles.
    /// Nested genus requests extend the worklist and duplicate definition IDs are emitted once;
    /// no requests yield empty strings.
    pub(crate) fn copy_functions(&mut self) -> Result<(String, String), CodegenError> {
        let mut prototypes = String::new();
        let mut definitions = String::new();
        let mut done = 0;
        let mut emitted: Vec<DefId> = Vec::new();
        while done < self.copies.len() {
            let def_id = self.copies[done];
            done += 1;
            if emitted.contains(&def_id) {
                continue;
            }
            emitted.push(def_id);
            let (c_name, fields) = {
                let genus = self.genus(def_id)?;
                (genus.c_name.clone(), genus.fields.clone())
            };
            let signature = format!(
                "static {c_name} *{c_name}_copy_ctx(faber_arena *faber_a, const {c_name} *faber_self, faber_copy_entry **faber_seen)"
            );
            prototypes.push_str(&signature);
            prototypes.push_str(";\n");
            writeln!(
                prototypes,
                "static inline __attribute__((unused)) {c_name} *{c_name}_copy(faber_arena *, const {c_name} *);"
            )
            .ok();
            self.support.need(Helper::Arena);
            let mut body = String::new();
            if fields.is_empty() {
                body.push_str("    (void)faber_self;\n");
            }
            for field in &fields {
                let read = format!("faber_self->{}", field.c_name);
                let written = self.copy_field(&read, field.ty)?;
                writeln!(body, "    faber_copy->{} = {written};", field.c_name).ok();
            }
            write!(
                definitions,
                "{signature} {{\n    if (faber_self == NULL) return NULL;\n    for (faber_copy_entry *e = *faber_seen; e != NULL; e = e->next) if (e->source == faber_self) return ({c_name} *)e->copy;\n    {c_name} *faber_copy = faber_alloc(faber_a, sizeof *faber_copy);\n    faber_copy_entry *entry = faber_alloc(faber_a, sizeof *entry);\n    *entry = (faber_copy_entry){{ faber_self, faber_copy, *faber_seen }};\n    *faber_seen = entry;\n{body}    return faber_copy;\n}}\nstatic inline {c_name} *{c_name}_copy(faber_arena *faber_a, const {c_name} *faber_self) {{\n    faber_copy_entry *seen = NULL;\n    return {c_name}_copy_ctx(faber_a, faber_self, &seen);\n}}\n\n"
            )
            .ok();
        }
        if !prototypes.is_empty() {
            prototypes.insert_str(0, "typedef struct faber_copy_entry { const void *source; void *copy; struct faber_copy_entry *next; } faber_copy_entry;\n");
        }
        Ok((prototypes, definitions))
    }

    /// Build a field-copy expression for already addressable source text.
    pub(crate) fn copy_field(&mut self, read: &str, ty: Ty) -> Result<String, CodegenError> {
        Ok(match ty {
            Ty::WideInt => read.to_owned(),
            Ty::List(elem) => {
                if matches!(elem, Elem::Class(_)) {
                    return Err(not_yet("copy of a list of genus field"));
                }
                self.support.need(Helper::List(elem, ListOp::Of));
                format!(
                    "faber_list_{}_copy(faber_a, {read})",
                    self.elem_suffix(elem)?
                )
            }
            Ty::Class(inner) => self.genus_copy_call(inner, read)?,
            Ty::Opt(inner) => match inner {
                Inner::Text
                | Inner::Regex
                | Inner::Match
                | Inner::Int
                | Inner::Char
                | Inner::Bool
                | Inner::Float
                | Inner::Float32
                | Inner::Range
                | Inner::Matrix(..)
                | Inner::Sized(_)
                | Inner::Saturating(_)
                | Inner::Modular(_)
                | Inner::Bits(_) => read.to_owned(),
                Inner::List(elem) => {
                    if matches!(elem, Elem::Class(_)) {
                        return Err(not_yet("copy of an optional list of genus field"));
                    }
                    self.support.need(Helper::List(elem, ListOp::Of));
                    format!(
                        "({read} == NULL ? NULL : faber_list_{}_copy(faber_a, {read}))",
                        self.elem_suffix(elem)?
                    )
                }
                Inner::Class(id) => {
                    let clone = self.genus_copy_call(id, read)?;
                    format!("({read} == NULL ? NULL : {clone})")
                }
                Inner::Map(..) => return Err(not_yet("copy of an optional map field")),
            },
            Ty::Int
            | Ty::Char
            | Ty::Bool
            | Ty::Float
            | Ty::Float32
            | Ty::Decimal
            | Ty::BigInt
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_)
            | Ty::Text
            | Ty::Value
            | Ty::Regex
            | Ty::Match
            | Ty::Set(_)
            | Ty::Map(..)
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Record(_)
            | Ty::Range
            | Ty::Func(_)
            | Ty::None => read.to_owned(),
        })
    }

    /// Name a genus clone call and append its definition ID to the copy worklist.
    fn genus_copy_call(&mut self, def_id: DefId, read: &str) -> Result<String, CodegenError> {
        let c_name = self.genus(def_id)?.c_name.clone();
        self.copies.push(def_id);
        Ok(format!("{c_name}_copy_ctx(faber_a, {read}, faber_seen)"))
    }

    /// Emit aggregate duplication for a value-side `copy` marker.
    ///
    /// When the enclosing body has no arena (`!self.current_takes_arena()`), bounded lists
    /// and value-field classes copy into non-escaping stack storage; escaping copies or
    /// deep pointer-field copies refuse cleanly with `not_yet` rather than heap-allocating.
    pub(crate) fn copy_value(
        &mut self,
        value: Operand,
        copy_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        let effect = value.effect;
        let static_body = self.current_is_static_body();
        match value.value {
            Value::List(elem) => {
                if matches!(elem, Elem::Tensor(_)) {
                    return Err(not_yet("copy of a list of tensors"));
                }
                if static_body {
                    if let Some(sret) = self.static_sret_for_type(copy_ty, Some(Ty::List(elem)))? {
                        let slot = self.alloc_static_stack_slot(
                            sret.c_type(),
                            "escaping bounded list copy in an arena-elided static function",
                        )?;
                        let text = self.sret_store_expr(&sret, &format!("&{slot}"), &value.text)?;
                        return Ok(Operand::new(text, Value::List(elem)).with_effect(effect));
                    }
                    return Err(not_yet(
                        "unbounded list copy in an arena-elided static function",
                    ));
                }
                self.support.need(Helper::Arena);
                if let Elem::Class(def_id) = elem {
                    let Some(genus) = self.genera.get(&def_id) else {
                        return Err(unsupported("copy of a genus outside the program"));
                    };
                    if matches!(&genus.shape, Shape::Class) {
                        let c_name = genus.c_name.clone();
                        let list_ptr = self.elem_list_c_pointer(elem)?;
                        let suffix = self.elem_suffix(elem)?;
                        let source = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let duplicate = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let index = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        self.copies.push(def_id);
                        self.support.need(Helper::List(elem, ListOp::New));
                        let new_call = format!("faber_list_{suffix}_new(faber_a, {source}->len)");
                        let item_copy = format!(
                            "{c_name}_copy_ctx(faber_a, {source}->items[{index}], &faber_seen)"
                        );
                        let text = format!(
                            "(__extension__ ({{ {list_ptr} {source} = ({}); \\
                         {list_ptr} {duplicate} = {new_call}; faber_copy_entry *faber_seen = NULL; \\
                         for (int64_t {index} = 0; {index} < {source}->len; {index}++) {{ \\
                         {duplicate}->items[{index}] = {item_copy}; }} \\
                         {duplicate}->len = {source}->len; {duplicate}; }}))",
                            value.text
                        );
                        return Ok(Operand::new(text, Value::List(elem)).with_effect(effect));
                    }
                }
                let suffix = self.elem_suffix(elem)?;
                self.support.need(Helper::List(elem, ListOp::Of));
                let text = format!("faber_list_{suffix}_copy(faber_a, {})", value.text);
                Ok(Operand::new(text, Value::List(elem)).with_effect(effect))
            }
            Value::Class(def_id) => {
                let c_name = self.genus(def_id)?.c_name.clone();
                if static_body {
                    if let Some(sret) =
                        self.static_sret_for_type(copy_ty, Some(Ty::Class(def_id)))?
                    {
                        let slot = self.alloc_static_stack_slot(
                            sret.c_type(),
                            "escaping class copy in an arena-elided static function",
                        )?;
                        let text = self.sret_store_expr(&sret, &format!("&{slot}"), &value.text)?;
                        return Ok(Operand::new(text, Value::Class(def_id)).with_effect(effect));
                    }
                    let is_unit_enum = matches!(
                        &self.genus(def_id)?.shape,
                        Shape::Enum { variants } if variants.iter().all(|v| v.fields.is_empty())
                    );
                    if is_unit_enum {
                        return Ok(value);
                    }
                    return Err(not_yet("class copy in an arena-elided static function"));
                }
                self.support.need(Helper::Arena);
                self.copies.push(def_id);
                let text = format!("{c_name}_copy(faber_a, {})", value.text);
                Ok(Operand::new(text, Value::Class(def_id)).with_effect(effect))
            }
            Value::Opt(Inner::Class(def_id)) => {
                if matches!(&self.genus(def_id)?.shape, Shape::Enum { .. }) {
                    return Ok(value);
                }
                if static_body {
                    if let Some(sret) =
                        self.static_sret_for_type(copy_ty, Some(Ty::Opt(Inner::Class(def_id))))?
                    {
                        let slot = self.alloc_static_stack_slot(
                            sret.c_type(),
                            "escaping optional class copy in an arena-elided static function",
                        )?;
                        let text = self.sret_store_expr(&sret, &format!("&{slot}"), &value.text)?;
                        return Ok(Operand::new(text, value.value).with_effect(effect));
                    }
                    return Err(not_yet(
                        "optional class copy in an arena-elided static function",
                    ));
                }
                self.support.need(Helper::Arena);
                let c_name = self.genus(def_id)?.c_name.clone();
                self.copies.push(def_id);
                Ok(Operand::new(
                    format!("{c_name}_copy(faber_a, {})", value.text),
                    value.value,
                )
                .with_effect(effect))
            }
            Value::Record(id) => {
                if static_body
                    && let Some(sret) = self.static_sret_for_type(copy_ty, Some(Ty::Record(id)))?
                {
                    let slot = self.alloc_static_stack_slot(
                        sret.c_type(),
                        "escaping record copy in an arena-elided static function",
                    )?;
                    let text = self.sret_store_expr(&sret, &format!("&{slot}"), &value.text)?;
                    return Ok(Operand::new(text, Value::Record(id)).with_effect(effect));
                }
                Ok(value)
            }
            Value::Tensor(elem) => {
                self.support.need(Helper::Tensor(elem.family()));
                let text = format!("faber_tensor_{}_copy({})", elem.marker(), value.text);
                Ok(Operand::new(text, Value::Tensor(elem)).with_effect(effect))
            }
            Value::Int
            | Value::Exact
            | Value::BigInt
            | Value::Text
            | Value::Dynamic
            | Value::Regex
            | Value::Match
            | Value::Truth
            | Value::Void
            | Value::Vector(..)
            | Value::Matrix(..)
            | Value::Set(_)
            | Value::Map(..)
            | Value::Float
            | Value::Float32
            | Value::Decimal
            | Value::Opt(_)
            | Value::None
            | Value::Func(_)
            | Value::Range => Ok(value),
        }
    }
}
