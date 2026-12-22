//! Stack-backed aggregate storage and caller-owned `sret` lowering for arena-elided static C bodies.
//!
//! Settled-static C functions omit `faber_arena *faber_a` and never allocate heap memory.
//! Local classes, payload unions, value records with pointer-backed fields, and fixed-capacity
//! bounded lists live in block-scoped automatic storage. When a settled-static function returns
//! a pointer-backed aggregate (or a value record containing one), its C ABI receives a caller-owned
//! `faber_sret` out-storage pointer instead of `faber_a`. Returns preserve pointers to the
//! receiver and aggregate arguments, including reachable objects; other payloads are copied into `*faber_sret`
//! before the frame exits.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::genus::{Class, Field, Shape};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, Ty, TypeView, classify};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirStatement,
    HirStatementKind,
};
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};
use std::fmt::Write as _;

/// One `faber_sret_*` storage typedef/helper registered in post-order dependency sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SretDecl {
    /// Fixed-capacity bounded list `(elem, capacity)`.
    BoundedList(Elem, u64),
    /// Class or payload union with at least one nested pointer-backed field.
    Nominal(DefId),
    /// Structural value record with at least one pointer-backed field.
    Record(u32),
}

/// Caller-owned out-storage layout for a settled-static C callable returning a pointer-backed
/// aggregate (`class`, payload `union`, fixed-capacity bounded `list`, value `record` with
/// pointer-backed fields, or an optional of a nullable aggregate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StaticSret {
    /// Class or payload union whose fields contain no nested pointer-backed aggregates.
    FlatNominal { c_name: String, nullable: bool },
    /// Class or payload union with one or more nested pointer-backed fields.
    NestedNominal {
        c_name: String,
        sret_type: String,
        nullable: bool,
    },
    /// Structural value record (`faber_record_<id>`) containing pointer-backed field(s).
    NestedRecord { id: u32, sret_type: String },
    /// Fixed-capacity bounded list `list<T, size N>` (or bounded bytes `bytes<size N>`).
    BoundedList {
        elem: Elem,
        capacity: u64,
        sret_type: String,
        nullable: bool,
    },
}

impl StaticSret {
    /// C typedef/struct name of the caller-owned out-storage slot.
    pub(crate) fn c_type(&self) -> &str {
        match self {
            StaticSret::FlatNominal { c_name, .. } => c_name,
            StaticSret::NestedNominal { sret_type, .. }
            | StaticSret::NestedRecord { sret_type, .. }
            | StaticSret::BoundedList { sret_type, .. } => sret_type,
        }
    }

    /// Whether the returned carrier is a nullable pointer (`Option` carrier).
    pub(crate) fn nullable(&self) -> bool {
        match self {
            StaticSret::FlatNominal { nullable, .. }
            | StaticSret::NestedNominal { nullable, .. }
            | StaticSret::BoundedList { nullable, .. } => *nullable,
            StaticSret::NestedRecord { .. } => false,
        }
    }
}

impl Emitter<'_> {
    /// Return the fixed literal capacity of a bounded list or optional bounded list type.
    pub(crate) fn sret_list_capacity(&self, ty: TypeId) -> Option<u64> {
        let (_, ty) = self.types.peel_access_marker(ty);
        if let Type::Alias(_, inner) | Type::Option(inner) = self.types.get(ty) {
            return self.sret_list_capacity(*inner);
        }
        if let Type::Union(members) = self.types.get(ty)
            && members.len() == 2
        {
            let none = members.iter().copied().find(|member| {
                matches!(self.types.get(*member), Type::Primitive(Primitive::None))
            })?;
            let value = members.iter().copied().find(|member| *member != none)?;
            return self.sret_list_capacity(value);
        }
        if let Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } =
            self.types.get(ty)
            && let IndexExpr::Literal(value) = self.types.get_index(*capacity)
        {
            return Some(*value);
        }
        None
    }

    fn is_bounded_ref_return(&self, ret_ty: Option<TypeId>) -> bool {
        ret_ty.is_some_and(|ty| self.types.is_ref_view(ty) && self.types.is_bounded_buffer(ty))
    }

    /// A bounded `ref` result returns its source pointer, never caller-owned copy storage.
    /// Use this at both sides of the callable ABI; explicit copy and field storage still
    /// request their layout with `static_sret_for_type`.
    pub(crate) fn static_sret_for_return(
        &mut self,
        ret_ty: Option<TypeId>,
        ret: Option<Ty>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        if self.is_bounded_ref_return(ret_ty) {
            Ok(None)
        } else {
            self.static_sret_for_type(ret_ty, ret)
        }
    }

    /// Determine and register the caller-owned `sret` layout for a static return type, if any.
    ///
    /// Returns `Ok(None)` for return carriers that need no caller-owned out-storage: scalars,
    /// vectors, matrices, strings, unit-only enums, tensors, ranges, function values,
    /// value-only records, and unbounded lists, which are shared pointers.
    pub(crate) fn static_sret_for_type(
        &mut self,
        ret_ty: Option<TypeId>,
        ret: Option<Ty>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let Some(class) = ret else {
            return Ok(None);
        };
        let mut visiting = FxHashSet::default();
        self.static_sret_for_class(ret_ty, class, &mut visiting)
    }

    fn static_sret_for_class(
        &mut self,
        type_id: Option<TypeId>,
        class: Ty,
        visiting: &mut FxHashSet<DefId>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        match class {
            Ty::WideInt => Ok(None),
            Ty::Class(def_id) => self.static_sret_for_genus(def_id, false, visiting),
            Ty::Opt(Inner::Class(def_id)) => self.static_sret_for_genus(def_id, true, visiting),
            Ty::List(elem) => self.static_sret_for_list(type_id, elem, false, visiting),
            Ty::Opt(Inner::List(elem)) => self.static_sret_for_list(type_id, elem, true, visiting),
            Ty::Record(id) => self.static_sret_for_record(id, visiting),
            Ty::Set(_) | Ty::Map(..) | Ty::Opt(Inner::Map(..)) => Err(not_yet(
                "dynamic collection return in an arena-elided static function",
            )),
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
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Range
            | Ty::Func(_)
            | Ty::None
            | Ty::Opt(
                Inner::Int
                | Inner::Char
                | Inner::Text
                | Inner::Regex
                | Inner::Match
                | Inner::Bool
                | Inner::Float
                | Inner::Float32
                | Inner::Sized(_)
                | Inner::Saturating(_)
                | Inner::Modular(_)
                | Inner::Bits(_)
                | Inner::Matrix(..)
                | Inner::Range,
            ) => Ok(None),
        }
    }

    fn static_sret_for_record(
        &mut self,
        id: u32,
        visiting: &mut FxHashSet<DefId>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let fields = self.structural_fields(id)?;
        let mut has_nested = false;
        for field in fields {
            if self
                .static_sret_for_class(Some(field.type_id), field.ty, visiting)?
                .is_some()
            {
                has_nested = true;
            }
        }
        if has_nested {
            let decl = SretDecl::Record(id);
            if !self.sret_decls.contains(&decl) {
                self.sret_decls.push(decl);
            }
            Ok(Some(StaticSret::NestedRecord {
                id,
                sret_type: format!("faber_sret_record_{id}"),
            }))
        } else {
            Ok(None)
        }
    }

    fn static_sret_for_list(
        &mut self,
        type_id: Option<TypeId>,
        elem: Elem,
        nullable: bool,
        visiting: &mut FxHashSet<DefId>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let Some(capacity) = type_id.and_then(|ty| self.sret_list_capacity(ty)) else {
            // An unbounded list is a shared pointer carrier, not by-value storage: the
            // callee returns the pointer it was handed, exactly as a text or tensor
            // return does, so no caller-owned out-storage is involved. A settled-static
            // body cannot construct one (list construction there needs an arena), so an
            // arena-elided callee can only return a pointer that already outlives it.
            return Ok(None);
        };
        if let Elem::Class(def_id) = elem {
            self.static_sret_for_genus(def_id, false, visiting)?;
        }
        self.need_class(Ty::List(elem));
        self.support.need(Helper::List(elem, ListOp::Struct));
        let suffix = self.elem_suffix(elem)?;
        let decl = SretDecl::BoundedList(elem, capacity);
        if !self.sret_decls.contains(&decl) {
            self.sret_decls.push(decl);
        }
        Ok(Some(StaticSret::BoundedList {
            elem,
            capacity,
            sret_type: format!("faber_sret_list_{suffix}_{capacity}"),
            nullable,
        }))
    }

    fn static_sret_for_genus(
        &mut self,
        def_id: DefId,
        nullable: bool,
        visiting: &mut FxHashSet<DefId>,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let (c_name, is_unit_enum, field_specs) = {
            let Some(genus) = self.genera.get(&def_id) else {
                return Err(unsupported("genus outside the program"));
            };
            let is_unit_enum = match &genus.shape {
                Shape::Class => false,
                Shape::Enum { variants } => variants.iter().all(|v| v.fields.is_empty()),
            };
            let field_specs: Vec<(TypeId, Ty)> = match &genus.shape {
                Shape::Class => genus.fields.iter().map(|f| (f.type_id, f.ty)).collect(),
                Shape::Enum { variants } => variants
                    .iter()
                    .flat_map(|v| v.fields.iter().map(|f| (f.type_id, f.ty)))
                    .collect(),
            };
            (genus.c_name.clone(), is_unit_enum, field_specs)
        };
        if is_unit_enum {
            return Ok(None);
        }
        if !visiting.insert(def_id) {
            return Err(not_yet(
                "recursive class or union return in an arena-elided static function",
            ));
        }
        let mut has_nested = false;
        for (field_type_id, field_ty) in field_specs {
            if self
                .static_sret_for_class(Some(field_type_id), field_ty, visiting)?
                .is_some()
            {
                has_nested = true;
            }
        }
        visiting.remove(&def_id);
        if has_nested {
            let decl = SretDecl::Nominal(def_id);
            if !self.sret_decls.contains(&decl) {
                self.sret_decls.push(decl);
            }
            Ok(Some(StaticSret::NestedNominal {
                sret_type: format!("faber_sret_{c_name}"),
                c_name,
                nullable,
            }))
        } else {
            Ok(Some(StaticSret::FlatNominal { c_name, nullable }))
        }
    }

    /// Emit `faber_sret_*` storage typedefs and inline deep-copy helpers needed by this unit,
    /// in strict topological post-order so every nested child precedes its parent.
    pub(crate) fn sret_declarations(&mut self) -> Result<String, CodegenError> {
        let borrows = self.borrow_declarations()?;
        // `size_t` in these helpers needs `<stddef.h>` via `faber.h`. Skip them
        // when this unit has no structural return, so a header-free program stays header-free.
        let needs_sret_entry = self.uses_sret_entry
            || !self.sret_decls.is_empty()
            || !borrows.is_empty()
            || self.functions.values().any(|f| f.sret.is_some());
        if !needs_sret_entry {
            return Ok(String::new());
        }
        self.support.need_ints();
        let mut out = String::from(
            "typedef struct { const void *src; void *dst; } faber_sret_entry;
static inline __attribute__((unused)) void *faber_sret_find(faber_sret_entry *entries, size_t count, const void *src) { for (size_t i = 0; i < count; ++i) if (entries[i].src == src) return entries[i].dst; return NULL; }
static inline __attribute__((unused)) int faber_sret_is_borrowed(const void *value, const void *const *borrowed, size_t count) { for (size_t i = 0; i < count; ++i) if (value == borrowed[i]) return 1; return 0; }\n",
        );
        for &decl in &self.sret_decls {
            match decl {
                SretDecl::BoundedList(elem, capacity) => {
                    self.emit_sret_list_decl(&mut out, elem, capacity)?;
                }
                SretDecl::Nominal(def_id) => {
                    self.emit_sret_nominal_decl(&mut out, def_id)?;
                }
                SretDecl::Record(id) => {
                    self.emit_sret_record_decl(&mut out, id)?;
                }
            }
        }
        out.push_str(&borrows);
        Ok(out)
    }

    fn emit_sret_list_decl(
        &self,
        out: &mut String,
        elem: Elem,
        capacity: u64,
    ) -> Result<(), CodegenError> {
        let suffix = self.elem_suffix(elem)?;
        let elem_ty = self.elem_c_type(elem)?;
        let sret_type = format!("faber_sret_list_{suffix}_{capacity}");
        let genus_elem_sret = if let Elem::Class(def_id) = elem {
            self.genus_sret_info(def_id)?
        } else {
            None
        };
        writeln!(out, "typedef struct {sret_type} {{").ok();
        writeln!(out, "    faber_list_{suffix} hdr;").ok();
        if capacity > 0 {
            writeln!(out, "    {elem_ty} data[{capacity}];").ok();
            if let Some((elem_sret_ty, _)) = &genus_elem_sret {
                writeln!(out, "    {elem_sret_ty} elems[{capacity}];").ok();
            }
        }
        writeln!(out, "}} {sret_type};\n").ok();
        if let Some((_, elem_is_nested)) = genus_elem_sret {
            let list_ptr = self.elem_list_c_pointer(elem)?;
            let store_name = format!("faber_sret_store_list_{suffix}_{capacity}");
            writeln!(
                out,
                "static inline {list_ptr}{store_name}({sret_type} *dst, const faber_list_{suffix} *src, const void *const *borrowed, size_t count, faber_sret_entry *entries, size_t *used) {{"
            )
            .ok();
            if capacity == 0 {
                writeln!(out, "    dst->hdr.items = NULL;").ok();
                writeln!(out, "    dst->hdr.len = 0;").ok();
                writeln!(out, "    dst->hdr.cap = 0;").ok();
                writeln!(
                    out,
                    "    (void)src; (void)borrowed; (void)count; (void)entries; (void)used;"
                )
                .ok();
            } else {
                writeln!(out, "    dst->hdr.items = dst->data;").ok();
                writeln!(out, "    dst->hdr.len = src->len;").ok();
                writeln!(out, "    dst->hdr.cap = INT64_C({capacity});").ok();
                writeln!(
                    out,
                    "    for (int64_t faber_i = 0; faber_i < src->len; faber_i++) {{"
                )
                .ok();
                if let Elem::Class(def_id) = elem {
                    let c_name = &self.genus(def_id)?.c_name;
                    let elem_sret = if elem_is_nested {
                        StaticSret::NestedNominal {
                            c_name: c_name.clone(),
                            sret_type: format!("faber_sret_{c_name}"),
                            nullable: true,
                        }
                    } else {
                        StaticSret::FlatNominal {
                            c_name: c_name.clone(),
                            nullable: true,
                        }
                    };
                    let assign = self.sret_inline_store_stmt(
                        &elem_sret,
                        "dst->data[faber_i]",
                        "&dst->elems[faber_i]",
                        "src->items[faber_i]",
                    )?;
                    writeln!(out, "        {assign}").ok();
                }
                writeln!(out, "    }}").ok();
            }
            writeln!(out, "    return &dst->hdr;\n}}\n").ok();
        }
        Ok(())
    }

    fn emit_sret_nominal_decl(&self, out: &mut String, def_id: DefId) -> Result<(), CodegenError> {
        let genus = self.genus(def_id)?;
        let c_name = &genus.c_name;
        let sret_type = format!("faber_sret_{c_name}");
        let mut field_entries: Vec<(Option<i64>, &Field, StaticSret)> = Vec::new();
        match &genus.shape {
            Shape::Class => {
                for field in &genus.fields {
                    if let Some(sret) = self.existing_sret_for_field(field)? {
                        field_entries.push((None, field, sret));
                    }
                }
            }
            Shape::Enum { variants } => {
                for variant in variants {
                    for field in &variant.fields {
                        if let Some(sret) = self.existing_sret_for_field(field)? {
                            field_entries.push((Some(variant.tag), field, sret));
                        }
                    }
                }
            }
        }
        writeln!(out, "typedef struct {sret_type} {{").ok();
        writeln!(out, "    {c_name} val;").ok();
        for (_, field, sret) in &field_entries {
            writeln!(out, "    {} f_{};", sret.c_type(), field.c_name).ok();
        }
        writeln!(out, "}} {sret_type};\n").ok();
        writeln!(
            out,
            "static inline {c_name} *faber_sret_store_{c_name}({sret_type} *dst, const {c_name} *src, const void *const *borrowed, size_t count, faber_sret_entry *entries, size_t *used) {{"
        )
        .ok();
        writeln!(out, "    dst->val = *src;").ok();
        for (variant_tag, field, sret) in &field_entries {
            let dst_slot = format!("&dst->f_{}", field.c_name);
            let src_field = format!("src->{}", field.c_name);
            let assign = self.sret_inline_store_stmt(
                sret,
                &format!("dst->val.{}", field.c_name),
                &dst_slot,
                &src_field,
            )?;
            if let Some(tag) = variant_tag {
                writeln!(out, "    if (src->tag == {tag}) {{ {assign} }}").ok();
            } else {
                writeln!(out, "    {assign}").ok();
            }
        }
        writeln!(out, "    return &dst->val;\n}}\n").ok();
        Ok(())
    }

    fn emit_sret_record_decl(&self, out: &mut String, id: u32) -> Result<(), CodegenError> {
        let fields = self.structural_fields(id)?;
        let record_ty = format!("faber_record_{id}");
        let sret_type = format!("faber_sret_record_{id}");
        let mut field_entries: Vec<(Field, StaticSret)> = Vec::new();
        for field in fields {
            if let Some(sret) = self.existing_sret_for_field(&field)? {
                field_entries.push((field, sret));
            }
        }
        writeln!(out, "typedef struct {sret_type} {{").ok();
        for (field, sret) in &field_entries {
            writeln!(out, "    {} f_{};", sret.c_type(), field.c_name).ok();
        }
        writeln!(out, "}} {sret_type};\n").ok();
        writeln!(
            out,
            "static inline {record_ty} faber_sret_store_record_{id}({sret_type} *dst, {record_ty} src, const void *const *borrowed, size_t count, faber_sret_entry *entries, size_t *used) {{"
        )
        .ok();
        writeln!(out, "    {record_ty} out = src;").ok();
        for (field, sret) in &field_entries {
            let dst_slot = format!("&dst->f_{}", field.c_name);
            let src_field = format!("src.{}", field.c_name);
            let assign = self.sret_inline_store_stmt(
                sret,
                &format!("out.{}", field.c_name),
                &dst_slot,
                &src_field,
            )?;
            writeln!(out, "    {assign}").ok();
        }
        writeln!(out, "    return out;\n}}\n").ok();
        Ok(())
    }

    /// Return `Some((sret_c_type, is_nested))` for a non-unit genus, or `None` for a unit-only enum.
    fn genus_sret_info(&self, def_id: DefId) -> Result<Option<(String, bool)>, CodegenError> {
        let genus = self.genus(def_id)?;
        let is_unit_enum = match &genus.shape {
            Shape::Class => false,
            Shape::Enum { variants } => variants.iter().all(|v| v.fields.is_empty()),
        };
        if is_unit_enum {
            return Ok(None);
        }
        if self.sret_decls.contains(&SretDecl::Nominal(def_id)) {
            Ok(Some((format!("faber_sret_{}", genus.c_name), true)))
        } else {
            Ok(Some((genus.c_name.clone(), false)))
        }
    }

    fn existing_sret_for_field(&self, field: &Field) -> Result<Option<StaticSret>, CodegenError> {
        match field.ty {
            Ty::WideInt => Ok(None),
            Ty::Class(def_id) => self.existing_sret_for_genus(def_id, false),
            Ty::Opt(Inner::Class(def_id)) => self.existing_sret_for_genus(def_id, true),
            Ty::List(elem) => self.existing_sret_for_list(field.type_id, elem, false),
            Ty::Opt(Inner::List(elem)) => self.existing_sret_for_list(field.type_id, elem, true),
            Ty::Record(id) => {
                if self.sret_decls.contains(&SretDecl::Record(id)) {
                    Ok(Some(StaticSret::NestedRecord {
                        id,
                        sret_type: format!("faber_sret_record_{id}"),
                    }))
                } else {
                    Ok(None)
                }
            }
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
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Range
            | Ty::Func(_)
            | Ty::None
            | Ty::Set(_)
            | Ty::Map(..)
            | Ty::Opt(
                Inner::Int
                | Inner::Char
                | Inner::Text
                | Inner::Regex
                | Inner::Match
                | Inner::Bool
                | Inner::Float
                | Inner::Float32
                | Inner::Sized(_)
                | Inner::Saturating(_)
                | Inner::Modular(_)
                | Inner::Bits(_)
                | Inner::Matrix(..)
                | Inner::Map(..)
                | Inner::Range,
            ) => Ok(None),
        }
    }

    fn existing_sret_for_genus(
        &self,
        def_id: DefId,
        nullable: bool,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let Some((sret_ty, is_nested)) = self.genus_sret_info(def_id)? else {
            return Ok(None);
        };
        let c_name = self.genus(def_id)?.c_name.clone();
        if is_nested {
            Ok(Some(StaticSret::NestedNominal {
                c_name,
                sret_type: sret_ty,
                nullable,
            }))
        } else {
            Ok(Some(StaticSret::FlatNominal { c_name, nullable }))
        }
    }

    fn existing_sret_for_list(
        &self,
        type_id: TypeId,
        elem: Elem,
        nullable: bool,
    ) -> Result<Option<StaticSret>, CodegenError> {
        let Some(capacity) = self.sret_list_capacity(type_id) else {
            return Ok(None);
        };
        let suffix = self.elem_suffix(elem)?;
        Ok(Some(StaticSret::BoundedList {
            elem,
            capacity,
            sret_type: format!("faber_sret_list_{suffix}_{capacity}"),
            nullable,
        }))
    }

    pub(crate) fn sret_inline_store_stmt(
        &self,
        sret: &StaticSret,
        lhs: &str,
        dst_ptr: &str,
        src_expr: &str,
    ) -> Result<String, CodegenError> {
        let store = self.sret_direct_store_call(sret, dst_ptr, src_expr, "borrowed", "count")?;
        let store = if matches!(sret, StaticSret::NestedRecord { .. }) {
            store
        } else {
            let ty = self.sret_result_c_type(sret)?;
            format!(
                "faber_sret_is_borrowed({src_expr}, borrowed, count) ? ({src_expr}) : (__extension__ ({{ {ty}faber_found = faber_sret_find(entries, *used, {src_expr}); if (!faber_found) {{ entries[(*used)++] = (faber_sret_entry){{ {src_expr}, (void *)({dst_ptr}) }}; faber_found = {store}; }} faber_found; }}))"
            )
        };
        if sret.nullable() {
            Ok(format!("{lhs} = ({src_expr}) != NULL ? ({store}) : NULL;"))
        } else {
            Ok(format!("{lhs} = {store};"))
        }
    }

    fn sret_direct_store_call(
        &self,
        sret: &StaticSret,
        dst_ptr: &str,
        src_expr: &str,
        borrowed: &str,
        count: &str,
    ) -> Result<String, CodegenError> {
        match sret {
            StaticSret::FlatNominal { .. } => {
                Ok(format!("(*({dst_ptr}) = *({src_expr}), ({dst_ptr}))"))
            }
            StaticSret::NestedNominal { c_name, .. } => Ok(format!(
                "faber_sret_store_{c_name}({dst_ptr}, {src_expr}, {borrowed}, {count}, entries, used)"
            )),
            StaticSret::NestedRecord { id, .. } => Ok(format!(
                "faber_sret_store_record_{id}({dst_ptr}, {src_expr}, {borrowed}, {count}, entries, used)"
            )),
            StaticSret::BoundedList { elem, capacity, .. } => {
                let suffix = self.elem_suffix(*elem)?;
                let has_genus_store = if let Elem::Class(def_id) = elem {
                    self.genus_sret_info(*def_id)?.is_some()
                } else {
                    false
                };
                if has_genus_store {
                    Ok(format!(
                        "faber_sret_store_list_{suffix}_{capacity}({dst_ptr}, {src_expr}, {borrowed}, {count}, entries, used)"
                    ))
                } else {
                    let data = if *capacity == 0 {
                        "NULL".to_owned()
                    } else {
                        format!("({dst_ptr})->data")
                    };
                    Ok(format!(
                        "faber_list_{suffix}_copy_into_fixed(&({dst_ptr})->hdr, {data}, INT64_C({capacity}), {src_expr})"
                    ))
                }
            }
        }
    }

    /// Emit a C expression that copies `src_expr` into caller-owned `*dst_ptr` and evaluates
    /// to the stored pointer/record (or `NULL` when `sret.nullable()` and `src_expr == NULL`).
    pub(crate) fn sret_store_expr(
        &mut self,
        sret: &StaticSret,
        dst_ptr: &str,
        src_expr: &str,
    ) -> Result<String, CodegenError> {
        self.sret_store_borrowed_expr(sret, dst_ptr, src_expr, "NULL", "0")
    }

    /// Emit a return store, preserving nested pointers present in the caller-owned inputs.
    pub(crate) fn sret_store_borrowed_expr(
        &mut self,
        sret: &StaticSret,
        dst_ptr: &str,
        src_expr: &str,
        borrowed: &str,
        count: &str,
    ) -> Result<String, CodegenError> {
        self.uses_sret_entry = true;
        let ret_ty = self.sret_result_c_type(sret)?;
        let rv = format!("faber_rv{}", self.temps);
        self.temps += 1;
        let store = self.sret_direct_store_call(sret, dst_ptr, &rv, borrowed, count)?;
        // Each mapped identity has a distinct, nonempty destination within this layout.
        let context = format!(
            "faber_sret_entry faber_entries[sizeof({}) + 1]; faber_sret_entry *entries = faber_entries; size_t faber_used = 0; size_t *used = &faber_used; (void)entries; (void)used;",
            sret.c_type()
        );
        if sret.nullable() {
            Ok(format!(
                "(__extension__ ({{ {ret_ty}{rv} = ({src_expr}); {context} {rv} != NULL ? ({store}) : NULL; }}))"
            ))
        } else {
            Ok(format!(
                "(__extension__ ({{ {ret_ty}{rv} = ({src_expr}); {context} {store}; }}))"
            ))
        }
    }

    /// Emit a C expression for a static closure returning an aggregate through the uniform
    /// `faber_arena *faber_a` parameter (backed by caller stack chunk or caller arena).
    pub(crate) fn sret_closure_return_expr(
        &mut self,
        sret: &StaticSret,
        src_expr: &str,
    ) -> Result<String, CodegenError> {
        self.uses_sret_entry = true;
        self.support.need(Helper::Arena);
        let ret_ty = self.sret_result_c_type(sret)?;
        let sret_ty = sret.c_type().to_owned();
        let rv = format!("faber_rv{}", self.temps);
        self.temps += 1;
        let dst = format!("faber_sd{}", self.temps);
        self.temps += 1;
        let store = self.sret_direct_store_call(sret, &dst, &rv, "NULL", "0")?;
        let context = format!(
            "faber_sret_entry faber_entries[sizeof({sret_ty}) + 1]; faber_sret_entry *entries = faber_entries; size_t faber_used = 0; size_t *used = &faber_used; (void)entries; (void)used;"
        );
        if sret.nullable() {
            Ok(format!(
                "(__extension__ ({{ {ret_ty}{rv} = ({src_expr}); {rv} != NULL ? (__extension__ ({{ {sret_ty} *{dst} = faber_alloc(faber_a, sizeof *{dst}); {context} {store}; }})) : NULL; }}))"
            ))
        } else {
            Ok(format!(
                "(__extension__ ({{ {ret_ty}{rv} = ({src_expr}); {sret_ty} *{dst} = faber_alloc(faber_a, sizeof *{dst}); {context} {store}; }}))"
            ))
        }
    }

    fn sret_result_c_type(&self, sret: &StaticSret) -> Result<String, CodegenError> {
        match sret {
            StaticSret::FlatNominal { c_name, .. } | StaticSret::NestedNominal { c_name, .. } => {
                Ok(format!("{c_name} *"))
            }
            StaticSret::NestedRecord { id, .. } => Ok(format!("faber_record_{id} ")),
            StaticSret::BoundedList { elem, .. } => self.elem_list_c_pointer(*elem),
        }
    }

    /// Allocate the caller-owned `sret` storage argument for calling an `sret` static function.
    ///
    /// Settled-static callers reserve automatic stack storage in `stmt_stack_decls` (zero heap);
    /// allocating callers allocate from `faber_a` so returned values safely escape loops or frames.
    pub(crate) fn alloc_static_sret_arg(
        &mut self,
        sret: &StaticSret,
    ) -> Result<String, CodegenError> {
        let sret_ty = sret.c_type().to_owned();
        if self.current_is_static_body() {
            let slot = self.alloc_static_stack_slot(
                &sret_ty,
                "escaping aggregate return in an arena-elided static function",
            )?;
            Ok(format!("&{slot}"))
        } else {
            self.support.need(Helper::Arena);
            Ok(format!("faber_alloc(faber_a, sizeof({sret_ty}))"))
        }
    }

    /// Reserve a single-chunk stack-backed `faber_arena` for a settled-static indirect call whose
    /// uniform value-ABI target returns a fixed-size `StaticSret` aggregate.
    pub(crate) fn alloc_static_stack_arena(
        &mut self,
        sret: &StaticSret,
    ) -> Result<String, CodegenError> {
        if !self.allow_static_stack {
            return Err(not_yet(
                "escaping indirect aggregate call in an arena-elided static function",
            ));
        }
        self.support.need(Helper::Arena);
        let sret_ty = sret.c_type();
        let buf = format!("faber_sc{}", self.temps);
        self.temps += 1;
        let arena = format!("faber_sa{}", self.temps);
        self.temps += 1;
        let buf_decl = format!(
            "_Alignas(faber_chunk) unsigned char {buf}[sizeof(faber_chunk) + sizeof({sret_ty}) + _Alignof(max_align_t) + _Alignof(faber_i128)];"
        );
        if self.loops == 0 {
            self.fn_stack_decls.push(buf_decl);
        } else {
            self.stmt_stack_decls.push(buf_decl);
        }
        self.stmt_stack_decls.push(format!(
            "faber_arena {arena} = faber_stack_arena_init({buf}, sizeof {buf});"
        ));
        Ok(format!("&{arena}"))
    }

    /// Whether an arena-elided function body may lower pointer-backed aggregates into
    /// frame/loop automatic storage (with return values copied into caller-owned `sret` storage).
    pub(crate) fn block_allows_static_stack(
        &self,
        block: &HirBlock,
        ret_ty: Option<TypeId>,
        has_sret: bool,
        non_cell_params: &[DefId],
    ) -> bool {
        // A checked bounded borrow cannot refer to stack storage created in
        // this body. Its result needs no deep-copy destination to escape safely.
        let allows_pointer_return = has_sret || self.is_bounded_ref_return(ret_ty);
        let mut checker = EscapeChecker::new(
            self.types,
            self.type_view(),
            &self.genera,
            allows_pointer_return,
            non_cell_params,
        );
        if !allows_pointer_return
            && ret_ty.is_some_and(|ty| checker.type_id_has_pointer_carrier(ty))
        {
            return false;
        }
        checker.visit_block(block);
        !checker.escapes
    }

    /// Whether an arena-elided closure body may lower pointer-backed aggregates into stack storage.
    pub(crate) fn closure_allows_static_stack(
        &self,
        body: &HirExpression,
        ret_ty: Option<TypeId>,
        ret: Option<Ty>,
        has_sret: bool,
        non_cell_params: &[DefId],
    ) -> bool {
        let allows_pointer_return = has_sret || self.is_bounded_ref_return(ret_ty);
        let mut checker = EscapeChecker::new(
            self.types,
            self.type_view(),
            &self.genera,
            allows_pointer_return,
            non_cell_params,
        );
        if !allows_pointer_return && ret.is_some_and(|ty| checker.ty_has_pointer_carrier(ty)) {
            return false;
        }
        if let HirExpressionKind::Block(block) = &body.kind {
            checker.visit_block(block);
        } else {
            checker.visit_expr(body);
        }
        !checker.escapes
    }

    /// Reserve an automatic variable `{c_type} {slot};` for a non-escaping static aggregate,
    /// hoisted to function-frame scope outside loops and statement-scoped inside loops.
    pub(crate) fn alloc_static_stack_slot(
        &mut self,
        c_type: &str,
        refusal: &'static str,
    ) -> Result<String, CodegenError> {
        if !self.allow_static_stack {
            return Err(not_yet(refusal));
        }
        let slot = format!("faber_s{}", self.temps);
        self.temps += 1;
        let decl = format!("{c_type} {slot};");
        if self.loops == 0 {
            self.fn_stack_decls.push(decl);
        } else {
            self.stmt_stack_decls.push(decl);
        }
        Ok(slot)
    }

    /// Reserve automatic storage for a non-escaping bounded list of fixed `capacity`,
    /// returning `(header_slot_name, storage_ptr_expr)`.
    pub(crate) fn alloc_static_stack_list(
        &mut self,
        elem: Elem,
        capacity: u64,
        refusal: &'static str,
    ) -> Result<(String, String), CodegenError> {
        if !self.allow_static_stack {
            return Err(not_yet(refusal));
        }
        let suffix = self.elem_suffix(elem)?;
        let elem_ty = self.elem_c_type(elem)?;
        let slot = format!("faber_s{}", self.temps);
        self.temps += 1;
        let storage = if capacity == 0 {
            "NULL".to_owned()
        } else {
            let buf = format!("faber_buf{}", self.temps);
            self.temps += 1;
            let buf_decl = format!("{elem_ty} {buf}[{capacity}];");
            if self.loops == 0 {
                self.fn_stack_decls.push(buf_decl);
            } else {
                self.stmt_stack_decls.push(buf_decl);
            }
            buf
        };
        let hdr_decl = format!("faber_list_{suffix} {slot};");
        if self.loops == 0 {
            self.fn_stack_decls.push(hdr_decl);
        } else {
            self.stmt_stack_decls.push(hdr_decl);
        }
        Ok((slot, storage))
    }
}

struct EscapeChecker<'a> {
    types: &'a TypeTable,
    view: TypeView<'a>,
    genera: &'a FxHashMap<DefId, Class>,
    allows_pointer_return: bool,
    loop_depth: usize,
    local_loop_depth: FxHashMap<DefId, usize>,
    fresh_local_loop_depth: FxHashMap<DefId, usize>,
    non_cell_params: FxHashSet<DefId>,
    escapes: bool,
}

impl<'a> EscapeChecker<'a> {
    fn new(
        types: &'a TypeTable,
        view: TypeView<'a>,
        genera: &'a FxHashMap<DefId, Class>,
        allows_pointer_return: bool,
        non_cell_params: &[DefId],
    ) -> Self {
        Self {
            types,
            view,
            genera,
            allows_pointer_return,
            loop_depth: 0,
            local_loop_depth: FxHashMap::default(),
            fresh_local_loop_depth: FxHashMap::default(),
            non_cell_params: non_cell_params.iter().copied().collect(),
            escapes: false,
        }
    }

    fn root_local_def(expr: &HirExpression) -> Option<DefId> {
        let mut cursor = expr;
        while let HirExpressionKind::Field(base, _) = &cursor.kind {
            cursor = base;
        }
        if let HirExpressionKind::Path(def_id) = &cursor.kind {
            Some(*def_id)
        } else {
            None
        }
    }

    fn is_fresh_same_loop_local(&self, expr: &HirExpression) -> bool {
        Self::root_local_def(expr)
            .and_then(|def_id| self.fresh_local_loop_depth.get(&def_id).copied())
            == Some(self.loop_depth)
    }

    fn is_fresh_expr(&self, expr: &HirExpression) -> bool {
        if matches!(
            &expr.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
        ) {
            return true;
        }
        if let HirExpressionKind::Struct(_, fields) = &expr.kind {
            return fields.iter().all(|(_, value)| {
                !value
                    .ty
                    .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
                    || self.is_fresh_expr(value)
            });
        }
        if let HirExpressionKind::Array(elements) = &expr.kind {
            return elements.iter().all(|elem| match elem {
                radix_hir::HirArrayElement::Expr(value)
                | radix_hir::HirArrayElement::Spread(value) => {
                    !value
                        .ty
                        .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
                        || self.is_fresh_expr(value)
                }
                radix_hir::HirArrayElement::Infer(_) => true,
            });
        }
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            return self.fresh_local_loop_depth.get(def_id).copied() == Some(self.loop_depth);
        }
        if let HirExpressionKind::Block(block) = &expr.kind {
            return block
                .expr
                .as_ref()
                .is_some_and(|tail| self.is_fresh_expr(tail));
        }
        false
    }

    fn type_id_has_pointer_carrier(&self, ty: TypeId) -> bool {
        let mut raw = ty;
        while let Type::Alias(_, inner) = self.types.get(raw) {
            raw = *inner;
        }
        if matches!(
            self.types.get(raw),
            Type::Primitive(Primitive::Void | Primitive::Never | Primitive::None)
        ) {
            return false;
        }
        match classify(self.view, raw) {
            Ok(class) => self.ty_has_pointer_carrier(class),
            Err(_) => true,
        }
    }

    fn ty_has_pointer_carrier(&self, ty: Ty) -> bool {
        match ty {
            Ty::WideInt => false,
            Ty::Class(def_id) => match self.genera.get(&def_id) {
                Some(genus) => match &genus.shape {
                    Shape::Class => true,
                    Shape::Enum { variants } => variants.iter().any(|v| !v.fields.is_empty()),
                },
                None => true,
            },
            Ty::List(_) | Ty::Set(_) | Ty::Map(..) => true,
            Ty::Opt(inner) => self.ty_has_pointer_carrier(inner.ty()),
            Ty::Record(id) => {
                if let Type::Record(fields) = self.types.get(TypeId(id)) {
                    fields
                        .values()
                        .any(|field_ty| self.type_id_has_pointer_carrier(*field_ty))
                } else {
                    true
                }
            }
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
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Range
            | Ty::Func(_)
            | Ty::None => false,
        }
    }

    fn elem_has_pointer_carrier(&self, elem: Elem) -> bool {
        match elem {
            Elem::Class(def_id) => self.ty_has_pointer_carrier(Ty::Class(def_id)),
            Elem::Nested(_) => true,
            Elem::Int
            | Elem::Text
            | Elem::Bool
            | Elem::Float
            | Elem::Float32
            | Elem::Decimal
            | Elem::BigInt
            | Elem::Match
            | Elem::Sized(_)
            | Elem::Modular(_)
            | Elem::Saturating(_)
            | Elem::Bits(_)
            | Elem::OptionalInt
            | Elem::Tensor(_) => false,
        }
    }

    /// Whether a mutable object of type `ty` contains any field or element slot that could
    /// retain a pointer-backed aggregate passed into a call or method.
    fn type_id_can_store_pointer_carrier(&self, ty: TypeId) -> bool {
        let mut raw = ty;
        while let Type::Alias(_, inner) = self.types.get(raw) {
            raw = *inner;
        }
        if matches!(
            self.types.get(raw),
            Type::Primitive(Primitive::Void | Primitive::Never | Primitive::None)
        ) {
            return false;
        }
        match classify(self.view, raw) {
            Ok(class) => self.ty_can_store_pointer_carrier(class),
            Err(_) => true,
        }
    }

    fn ty_can_store_pointer_carrier(&self, ty: Ty) -> bool {
        match ty {
            Ty::WideInt => false,
            Ty::Class(def_id) => match self.genera.get(&def_id) {
                Some(genus) => match &genus.shape {
                    Shape::Class => genus
                        .fields
                        .iter()
                        .any(|field| self.ty_has_pointer_carrier(field.ty)),
                    Shape::Enum { variants } => variants.iter().any(|variant| {
                        variant
                            .fields
                            .iter()
                            .any(|field| self.ty_has_pointer_carrier(field.ty))
                    }),
                },
                None => true,
            },
            Ty::List(elem) | Ty::Set(elem) => self.elem_has_pointer_carrier(elem),
            Ty::Map(k, v) => self.elem_has_pointer_carrier(k) || self.elem_has_pointer_carrier(v),
            Ty::Opt(inner) => self.ty_can_store_pointer_carrier(inner.ty()),
            Ty::Record(id) => {
                if let Type::Record(fields) = self.types.get(TypeId(id)) {
                    fields
                        .values()
                        .any(|field_ty| self.type_id_can_store_pointer_carrier(*field_ty))
                } else {
                    true
                }
            }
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
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Range
            | Ty::Func(_)
            | Ty::None => false,
        }
    }

    /// Check whether a direct call or method call could store a local stack pointer into an
    /// outer-scoped or caller-owned mutable destination.
    ///
    /// Read-only calls (any number of non-`mut` arguments, or receivers whose type cannot store
    /// pointer-backed fields/elements) never escape local stack slots.
    fn check_call_args(&mut self, args: &[HirCallArg], receiver: Option<&HirExpression>) {
        let receiver_has_ptr = receiver
            .and_then(|expr| expr.ty)
            .is_some_and(|ty| self.type_id_has_pointer_carrier(ty));
        let ptr_arg_count = args
            .iter()
            .filter(|arg| {
                arg.expr
                    .ty
                    .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
            })
            .count();

        if let Some(recv) = receiver
            && ptr_arg_count > 0
            && !self.is_fresh_same_loop_local(recv)
            && recv
                .ty
                .is_some_and(|ty| self.type_id_can_store_pointer_carrier(ty))
        {
            self.escapes = true;
            return;
        }

        for arg in args {
            if !matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)) {
                continue;
            }
            if self.is_fresh_same_loop_local(&arg.expr) {
                continue;
            }
            let arg_can_store_ptr = arg
                .expr
                .ty
                .is_some_and(|ty| self.type_id_can_store_pointer_carrier(ty));
            if !arg_can_store_ptr {
                continue;
            }
            let arg_is_ptr = arg
                .expr
                .ty
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty));
            let other_ptr_sources = ptr_arg_count.saturating_sub(usize::from(arg_is_ptr))
                + usize::from(receiver_has_ptr);
            if other_ptr_sources > 0 {
                self.escapes = true;
                return;
            }
        }
    }
}

impl HirVisitor for EscapeChecker<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        if self.escapes {
            return;
        }
        if self.loop_depth > 0
            && !block.statements.is_empty()
            && block
                .expr
                .as_ref()
                .and_then(|tail| tail.ty)
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
        {
            self.escapes = true;
            return;
        }
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.escapes {
            return;
        }
        if let HirStatementKind::Local(local) = &stmt.kind {
            self.local_loop_depth.insert(local.def_id, self.loop_depth);
            if local
                .init
                .as_ref()
                .is_none_or(|init| self.is_fresh_expr(init))
            {
                self.fresh_local_loop_depth
                    .insert(local.def_id, self.loop_depth);
            }
        }
        if !self.allows_pointer_return
            && let HirStatementKind::Return(Some(expr)) = &stmt.kind
            && expr
                .ty
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
        {
            self.escapes = true;
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.escapes {
            return;
        }
        // Nested closures are checked independently when emitted.
        if matches!(expr.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        if let HirExpressionKind::For {
            iter,
            guard,
            filter,
            body,
            ..
        } = &expr.kind
        {
            self.visit_expr(iter);
            self.loop_depth += 1;
            if let Some(guard) = guard {
                self.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                self.visit_expr(filter);
            }
            self.visit_block(body);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::ForRange { ranges, body, .. } = &expr.kind {
            for range in ranges {
                self.visit_expr(range);
            }
            self.loop_depth += 1;
            self.visit_block(body);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::ForLockstep {
            sources,
            guard,
            filter,
            body,
            ..
        } = &expr.kind
        {
            for source in sources {
                self.visit_expr(source);
            }
            self.loop_depth += 1;
            if let Some(guard) = guard {
                self.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                self.visit_expr(filter);
            }
            self.visit_block(body);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::ForFields {
            source,
            guard,
            filter,
            authored_body,
            steps,
            ..
        } = &expr.kind
        {
            self.visit_expr(source);
            self.loop_depth += 1;
            if let Some(guard) = guard {
                self.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                self.visit_expr(filter);
            }
            self.visit_block(authored_body);
            for step in steps {
                self.visit_block(&step.body);
            }
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::Reduction {
            prelude,
            source,
            lockstep,
            group,
            filter,
            body,
            identity,
            ..
        } = &expr.kind
        {
            for stmt in prelude {
                self.visit_stmt(stmt);
            }
            self.visit_expr(source);
            for extra in lockstep {
                self.visit_expr(&extra.source);
            }
            if let Some(group) = group {
                self.visit_expr(group);
            }
            if let Some(identity) = identity {
                self.visit_expr(identity);
            }
            self.loop_depth += 1;
            if let Some(filter) = filter {
                self.visit_expr(filter);
            }
            if let Some(body) = body {
                self.visit_block(body);
            }
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::CarriedReduction { init, walk, .. } = &expr.kind {
            self.visit_expr(init);
            self.loop_depth += 1;
            self.visit_expr(walk);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::CarriedReduce { init, nest, .. } = &expr.kind {
            self.visit_expr(init);
            self.loop_depth += 1;
            self.visit_expr(nest);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::Scan {
            source,
            group,
            body,
            ..
        } = &expr.kind
        {
            self.visit_expr(source);
            if let Some(group) = group {
                self.visit_expr(group);
            }
            self.loop_depth += 1;
            self.visit_block(body);
            self.loop_depth -= 1;
            return;
        }
        if let HirExpressionKind::Sort { source, body, .. } = &expr.kind {
            self.visit_expr(source);
            if let Some(body) = body {
                self.loop_depth += 1;
                self.visit_block(body);
                self.loop_depth -= 1;
            }
            return;
        }
        if let HirExpressionKind::Assign(target, value) = &expr.kind {
            let involves_ptr = target
                .ty
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
                || value
                    .ty
                    .is_some_and(|ty| self.type_id_has_pointer_carrier(ty));
            if involves_ptr {
                let safe_target = if let HirExpressionKind::Path(def_id) = &target.kind {
                    self.local_loop_depth.get(def_id).copied() == Some(self.loop_depth)
                        || (self.loop_depth == 0 && self.non_cell_params.contains(def_id))
                } else if matches!(&target.kind, HirExpressionKind::Field(..)) {
                    self.is_fresh_same_loop_local(target)
                } else {
                    false
                };
                if !safe_target {
                    self.escapes = true;
                    return;
                }
            }
            if !self.is_fresh_expr(value)
                && let Some(def_id) = Self::root_local_def(target)
                && value
                    .ty
                    .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
            {
                self.fresh_local_loop_depth.remove(&def_id);
            }
        } else if let HirExpressionKind::SinkInto { sink, item } = &expr.kind {
            if item
                .ty
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
                && !self.is_fresh_same_loop_local(sink)
            {
                self.escapes = true;
                return;
            }
        } else if let HirExpressionKind::CopyInto { target, value } = &expr.kind {
            if value
                .ty
                .is_some_and(|ty| self.type_id_has_pointer_carrier(ty))
                && !self.is_fresh_same_loop_local(target)
            {
                self.escapes = true;
                return;
            }
        } else if let HirExpressionKind::Call(_, _, args, _) = &expr.kind {
            self.check_call_args(args, None);
        } else if let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &expr.kind {
            self.check_call_args(args, Some(receiver));
        }
        walk_expr(self, expr);
    }
}
