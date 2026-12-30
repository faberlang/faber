//! Class layouts, object operations, and shared enumeration representation metadata for C.
//!
//! `items.rs` supplies analyzed struct declarations with the matching type arena and name
//! catalog. Collection keys layouts by module-local `DefId`, classifies fields, and claims C
//! names before signatures and bodies are emitted. `enumeration.rs` fills the same `Genus`
//! records for tagged values and owns tag-aware construction, display, and equality; `ty.rs`
//! owns semantic type admission. This module also spells storage types and C declarators.
//!
//! Instances use pointers, so ordinary bindings alias objects. Forward typedefs precede struct
//! bodies, allowing mutually referring pointer fields. Methods are functions whose receiver
//! follows the optional arena parameter; `items.rs` binds the genus ID to `faber_self`. Class
//! construction assumes unique checked fields and a compatible copy base. These operations are
//! not a second semantic validator; ordinary field lookup does not check an enum's active tag.
//!
//! Outputs are declaration/expression text and deferred display/copy helper requests. Emission
//! mutates only pass-local names, runtime requirements, temporary counters, and worklists.
//! `lib.rs` expands the worklists before selecting includes and assembling declarations ahead of
//! their consumers. Missing metadata and unsupported operations return `CodegenError`; failure
//! abandons the pass rather than rolling back its mutations. Out-of-range type IDs or symbols
//! can panic through arena lookup. No files are accessed or tools launched: allocation, hooks,
//! and recursive display/copy calls run only in the generated program, without object-cycle
//! detection here.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::{Helper, ListOp};
use crate::names::Namer;
use crate::ty::{Elem, Inner, Ty, classify, returns};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::{DefId, HirExpression, HirStruct};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};
use std::fmt::Write as _;

/// Collected C representation of one module-local class or enumeration.
///
/// Stored under its declaration `DefId` in `Emitter::genera`. Fields retain declaration order;
/// enumeration records instead flatten variant payloads, with tag-specific metadata in `shape`.
pub(crate) struct Class {
    /// Claimed C typedef/struct name, based on `g_<Name>` and suffixed on collision.
    pub(crate) c_name: String,
    /// Source type spelling used in generated display text.
    pub(crate) name: String,
    /// Instance fields, or all flattened variant payload fields; empty is a valid representation.
    pub(crate) fields: Vec<Field>,
    /// Type-level constants (`const T X = e`), by source name. They belong to
    /// the type and are read through it (`Color.RUBER`), never from an
    /// instance; `c_name` is the file-scope C name.
    pub(crate) consts: Vec<(String, ClassConst)>,
    /// Method source names and their definitions.
    pub(crate) methods: Vec<(String, DefId)>,
    /// Whether ordinary class layout or enumeration-specific layout must be emitted.
    pub(crate) shape: Shape,
}

/// One type-level constant, with file-scope storage rather than an instance slot.
///
/// Collection claims its name before any initializer is emitted. `items.rs` orders initialization
/// together with module constants; this record alone carries no initialization-order guarantee.
#[derive(Clone)]
pub(crate) struct ClassConst {
    /// Field definition ID used to identify this constant in the initialization dependency graph.
    pub(crate) def_id: DefId,
    /// Claimed file-scope name, separate from instance members.
    pub(crate) c_name: String,
    /// Required storage class; emission rejects an initializer of a different value class.
    pub(crate) ty: Ty,
    /// Cloned analyzed initializer, emitted after all callable signatures are known.
    pub(crate) value: HirExpression,
}

/// Layout and operation discriminator for a collected `Genus` record.
///
/// Class operations use `Genus::fields` directly. Consumers reading enum payloads must select the
/// active variant's fields by tag, because the common field list also contains inactive payloads.
#[derive(Clone)]
pub(crate) enum Shape {
    /// A `class`: fields and methods.
    Class,
    /// An enumeration or tagged union; variant order supplies the stored numeric tag.
    /// `variants` retains declaration order, including payload-less variants; empty is accepted
    /// by collection but does not establish that display or conversion has a usable case.
    Enum { variants: Vec<Variant> },
}

/// One variant of an enumeration.
#[derive(Clone)]
pub(crate) struct Variant {
    /// Variant definition in the same HIR identity space as the parent enumeration.
    pub(crate) def_id: DefId,
    /// Source spelling for display and payload field lookup.
    pub(crate) name: String,
    /// Zero-based position, not an authored `ordo` conversion discriminant.
    pub(crate) tag: i64,
    /// Claimed static-object name, emitted only when `fields` is empty.
    pub(crate) static_name: String,
    /// This variant's payload fields in declaration order; empty means a unit variant.
    pub(crate) fields: Vec<Field>,
}

/// One instance or variant-payload field, excluding type-level constants.
///
/// Ordinary class construction uses the default/omission policy below. Enumeration collection
/// records no defaults and requires an explicitly supplied value for every payload field.
#[derive(Clone)]
pub(crate) struct Field {
    /// Source field spelling used for lookup and display, not a C identifier.
    pub(crate) name: String,
    /// Original semantic type, retained for fixed-layout byte decoding.
    pub(crate) type_id: TypeId,
    /// Claimed C member spelling unique within the containing struct.
    pub(crate) c_name: String,
    /// C storage class, already wrapped as optional when `sponte` requires it.
    pub(crate) ty: Ty,
    /// Analyzed default used when an ordinary construction omits this field.
    /// `None` requires either optional absence or an explicit value; a copy base bypasses defaults.
    pub(crate) default: Option<HirExpression>,
    /// Whether omission without a default yields none. This is distinct from an explicitly
    /// optional type: only the field's optional marker grants this omission behavior.
    pub(crate) sponte: bool,
    /// JSON object key used when decoding dynamic values; defaults to the source field name.
    pub(crate) json_key: String,
}

impl Emitter<'_> {
    /// The first string value of a field's `@ json` annotation renames its input key.
    /// All other annotations, including another family's `nomen`, leave the key unchanged.
    fn json_wire_key(&self, annotations: &[radix_hir::HirAnnotation]) -> Option<String> {
        let annotation = annotations
            .iter()
            .find(|annotation| self.names.resolve_symbol(annotation.family) == "json")?;
        let first = annotation.fields.first()?;
        match &first.value {
            radix_hir::HirAnnotationValue::String(symbol) => {
                Some(self.names.resolve_symbol(*symbol).to_owned())
            }
            radix_hir::HirAnnotationValue::Expr(expr) => match &expr.kind {
                radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::String(symbol)) => {
                    Some(self.names.resolve_symbol(*symbol).to_owned())
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Emit deterministic typedefs for structural records in the type arena.
    /// Record IDs are assigned after their child types, so ascending arena order emits nested
    /// by-value records before their parents. Genus-list families are declared between the genus
    /// forward typedefs and record bodies so structural fields can use those list pointers.
    pub(crate) fn record_declarations(&mut self) -> Result<String, CodegenError> {
        let record_ids = self
            .types
            .types()
            .iter()
            .enumerate()
            .filter_map(|(index, ty)| {
                if matches!(ty, Type::Record(_)) {
                    u32::try_from(index).ok()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let records = record_ids
            .into_iter()
            .filter_map(|id| self.structural_fields(id).ok().map(|fields| (id, fields)))
            .collect::<Vec<_>>();
        if records.is_empty() {
            return Ok(String::new());
        }
        for (_, fields) in &records {
            for field in fields {
                self.need_class(field.ty);
            }
        }

        let mut out = String::new();
        let mut genera = self
            .genera
            .values()
            .map(|genus| genus.c_name.clone())
            .collect::<Vec<_>>();
        genera.sort();
        for name in genera {
            writeln!(out, "typedef struct {name} {name};").ok();
        }
        out.push_str(&self.genus_list_family_declarations());
        for (id, _) in &records {
            writeln!(out, "typedef struct faber_record_{id} faber_record_{id};").ok();
        }
        for (id, fields) in records {
            writeln!(out, "struct faber_record_{id} {{").ok();
            if fields.is_empty() {
                out.push_str("    char faber_record_empty;\n");
            }
            for field in fields {
                writeln!(out, "    {};", self.declare(field.ty, &field.c_name, true)?).ok();
            }
            out.push_str("};\n\n");
        }
        Ok(out)
    }

    /// Emit aliases and runtime list-family definitions for collected genus elements.
    /// Genus pointers are valid with only the forward typedefs emitted by `record_declarations`.
    fn genus_list_family_declarations(&mut self) -> String {
        let mut out = String::new();
        let mut elements = self
            .genus_list_elements
            .iter()
            .filter_map(|def_id| {
                self.genera
                    .get(def_id)
                    .map(|genus| (*def_id, genus.c_name.clone()))
            })
            .collect::<Vec<_>>();
        elements.sort_by(|left, right| left.1.cmp(&right.1));
        for (def_id, c_name) in elements {
            self.support.need(crate::helpers::Helper::List(
                Elem::Class(def_id),
                ListOp::Struct,
            ));
            writeln!(out, "typedef {c_name} *faber_elem_{c_name};").ok();
            // The element is a pointer, so a bounded genus list's spare cells hold NULL.
            writeln!(
                out,
                "FABER_LIST_FAMILY({c_name}, faber_elem_{c_name}, NULL)"
            )
            .ok();
            writeln!(out, "FABER_LIST_POINTER_GET({c_name}, faber_elem_{c_name})").ok();
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// Build deterministic field metadata for a table-local structural record type.
    pub(crate) fn structural_fields(&self, id: u32) -> Result<Vec<Field>, CodegenError> {
        let Type::Record(fields) = self.types.get(TypeId(id)) else {
            return Err(unsupported("record type without a structural layout"));
        };
        let mut ordered = fields.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|(symbol, _)| self.names.resolve_symbol(**symbol).to_owned());
        let mut scope = Namer::program_scope();
        ordered
            .into_iter()
            .map(|(symbol, ty)| {
                let name = self.names.resolve_symbol(*symbol).to_owned();
                let c_name = scope.claim(&format!("f_{name}"));
                Ok(Field {
                    name: name.clone(),
                    type_id: *ty,
                    c_name,
                    ty: classify(self.type_view(), *ty)?,
                    default: None,
                    sponte: false,
                    json_key: name,
                })
            })
            .collect()
    }

    /// Convert a structural record value to a distinct but field-compatible record `TypeId`.
    pub(crate) fn settle_record(
        &mut self,
        value: Operand,
        target_id: u32,
    ) -> Result<Operand, CodegenError> {
        let Value::Record(source_id) = value.value else {
            return Ok(value);
        };
        if source_id == target_id {
            return Ok(value);
        }
        let source_fields = self.structural_fields(source_id)?;
        let target_fields = self.structural_fields(target_id)?;
        if source_fields.len() != target_fields.len()
            || !source_fields
                .iter()
                .zip(&target_fields)
                .all(|(s, t)| s.name == t.name && s.c_name == t.c_name)
        {
            return Ok(value);
        }
        let src_ty = self.c_type(Ty::Record(source_id))?;
        let dst_ty = self.c_type(Ty::Record(target_id))?;
        let tmp = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut inits = Vec::with_capacity(target_fields.len());
        for (source_field, target_field) in source_fields.iter().zip(&target_fields) {
            let field_op = Operand::new(
                format!("{tmp}.{}", source_field.c_name),
                Value::from(source_field.ty),
            );
            let settled = self.settle(field_op, target_field.ty)?;
            if settled.value != Value::from(target_field.ty) {
                return Ok(value);
            }
            inits.push(format!(".{} = {}", target_field.c_name, settled.text));
        }
        let init_list = if inits.is_empty() {
            "0".to_owned()
        } else {
            inits.join(", ")
        };
        let text = format!(
            "(__extension__ ({{ {src_ty} {tmp} = ({}); (({dst_ty}){{ {init_list} }}); }}))",
            value.text
        );
        Ok(Operand::new(text, Value::Record(target_id)).with_effect(value.effect))
    }

    /// Construct an ad-hoc record by value. A spread evaluates its source once and copies fields
    /// shared with the target shape, supporting partial object-pattern rest records.
    pub(crate) fn construct_record(
        &mut self,
        id: u32,
        entries: &[radix_hir::HirObjectField],
    ) -> Result<Operand, CodegenError> {
        let fields = self.structural_fields(id)?;
        let mut field_index = FxHashMap::default();
        for field in &fields {
            field_index.entry(field.name.as_str()).or_insert(field);
        }
        let c_type = self.c_type(Ty::Record(id))?;
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body = format!("{c_type} {target} = {{0}}; ");
        let mut assigned = FxHashSet::default();
        let mut effect = false;
        for entry in entries {
            match &entry.key {
                radix_hir::HirObjectKey::Ident(symbol) => {
                    let Some(value) = &entry.value else {
                        return Err(not_yet("shorthand field in a record literal"));
                    };
                    let name = self.names.resolve_symbol(*symbol);
                    let field = field_index
                        .get(name)
                        .ok_or_else(|| unsupported("field the record does not declare"))?;
                    let value = self.field_value(value, field.ty)?;
                    effect |= value.effect;
                    write!(body, "{target}.{} = {}; ", field.c_name, value.text).ok();
                    assigned.insert(field.name.clone());
                }
                radix_hir::HirObjectKey::Spread(source) => {
                    let source = self.expr(source)?;
                    let Value::Record(source_id) = source.value else {
                        return Err(unsupported("record spread from a non-record value"));
                    };
                    effect |= source.effect;
                    let source_fields = self.structural_fields(source_id)?;
                    let mut source_index = FxHashMap::default();
                    for field in &source_fields {
                        source_index.entry(field.name.as_str()).or_insert(field);
                    }
                    let base = format!("faber_t{}", self.temps);
                    self.temps += 1;
                    let source_type = self.c_type(Ty::Record(source_id))?;
                    write!(body, "{source_type} {base} = {}; ", source.text).ok();
                    for field in &fields {
                        if assigned.contains(&field.name) {
                            continue;
                        }
                        if let Some(source_field) = source_index.get(field.name.as_str()) {
                            let read = Self::cell_read(
                                &format!("{base}.{}", source_field.c_name),
                                source_field.ty,
                            );
                            let value = self.settle(read, field.ty)?;
                            if value.value != Value::from(field.ty) {
                                return Err(unsupported(
                                    "record spread field has an incompatible type",
                                ));
                            }
                            self.need_class(field.ty);
                            write!(body, "{target}.{} = {}; ", field.c_name, value.text).ok();
                            assigned.insert(field.name.clone());
                        }
                    }
                }
                _ => return Err(not_yet("record literal key that is not a field name")),
            }
        }
        if fields.iter().any(|field| !assigned.contains(&field.name)) {
            return Err(unsupported("record construction that omits a field"));
        }
        Ok(Operand::new(
            format!("(__extension__ ({{ {body}{target}; }}))"),
            Value::Record(id),
        )
        .with_effect(effect))
    }

    /// Spell list element storage, using a `faber_elem_<genus>` alias for genus pointers.
    /// Records no helper needs; the caller must arrange the runtime or alias declaration.
    ///
    /// # Errors
    /// Rejects a genus definition ID absent from this pass's collected layouts.
    pub(crate) fn elem_c_type(&self, elem: Elem) -> Result<String, CodegenError> {
        Ok(match elem {
            Elem::Int => "int64_t".to_owned(),
            Elem::Text => "faber_text".to_owned(),
            Elem::Bool => "bool".to_owned(),
            Elem::Float => "double".to_owned(),
            Elem::Float32 => "float".to_owned(),
            Elem::Decimal => "faber_dec".to_owned(),
            Elem::BigInt => "faber_magnus".to_owned(),
            Elem::Match => "faber_elem_match".to_owned(),
            Elem::Sized(width) | Elem::Modular(width) | Elem::Saturating(width) => {
                width.c_type().to_owned()
            }
            Elem::Bits(width) => crate::ty::int_width_of_bits(width).c_type().to_owned(),
            Elem::OptionalInt => "faber_opt_i64".to_owned(),
            // The cell is the family's by-value handle struct, so a list
            // element shares storage with the tensor it was built from.
            Elem::Tensor(element) => format!("faber_tensor_{}", element.family().marker()),
            Elem::Class(def_id) => {
                let genus = self
                    .genera
                    .get(&def_id)
                    .ok_or_else(|| unsupported("genus list element outside the program"))?;
                format!("faber_elem_{}", genus.c_name)
            }
            // A nested cell is the inner family's pointer, behind the
            // family's cell typedef (see `nested_list_family_declarations`):
            // a compound literal of cells converts to the constructor's
            // `const` cell pointer only through the typedef, the way a genus
            // cell does.
            Elem::Nested(_) => format!("faber_elem_{}", self.elem_suffix(elem)?),
        })
    }

    /// Spell a runtime list-family suffix, retaining raw-bits and width distinctions.
    /// Genus suffixes use their claimed C names; the result requests no runtime support.
    ///
    /// # Errors
    /// Rejects a genus definition ID absent from this pass's collected layouts.
    pub(crate) fn elem_suffix(&self, elem: Elem) -> Result<String, CodegenError> {
        Ok(match elem {
            Elem::Int => "i64".to_owned(),
            Elem::Text => "text".to_owned(),
            Elem::Bool => "bool".to_owned(),
            Elem::Float => "f64".to_owned(),
            Elem::Float32 => "f32".to_owned(),
            Elem::Decimal => "d64".to_owned(),
            Elem::BigInt => "magnus".to_owned(),
            Elem::Match => "match".to_owned(),
            Elem::Sized(width) | Elem::Modular(width) | Elem::Saturating(width) => {
                width.marker().to_owned()
            }
            Elem::Bits(width) => width.faber_marker().into_owned(),
            Elem::OptionalInt => "opt_i64".to_owned(),
            // Keep tensor families apart from same-width scalar cells.
            Elem::Tensor(element) => format!("tensor_{}", element.family().marker()),
            Elem::Class(def_id) => self
                .genera
                .get(&def_id)
                .map(|genus| genus.c_name.clone())
                .ok_or_else(|| unsupported("genus list element outside the program"))?,
            Elem::Nested(packed) => {
                let inner = Elem::unpack(packed)
                    .ok_or_else(|| unsupported("nested list family outside the program"))?;
                format!("list_{}", self.elem_suffix(inner)?)
            }
        })
    }

    /// Spell a pointer to list-family storage; sets share this representation.
    /// Does not request a family declaration or allocation.
    ///
    /// # Errors
    /// Propagates a missing-genus error from suffix lookup.
    pub(crate) fn elem_list_c_pointer(&self, elem: Elem) -> Result<String, CodegenError> {
        Ok(format!("faber_list_{} *", self.elem_suffix(elem)?))
    }

    /// Instantiate the tensor and nested-list families this translation unit uses.
    ///
    /// A tensor list cell is the family's by-value handle struct, whose typed
    /// zero is the null handle; the tensor family is declared by the support
    /// text before this point. A nested list cell stores a pointer to the inner
    /// family, so the outer
    /// family is the same template over that pointer, with NULL as the typed
    /// zero of a spare cell. The cell keeps the genus elements' shape: a
    /// `faber_elem_<family>` typedef carries the pointer, so a compound
    /// literal of cells converts to the constructor's `const` cell pointer.
    /// The scalar families live in the runtime header; each nested family
    /// declares itself here, so the invocations are order-independent (a
    /// pointer to a not-yet-declared struct is valid C).
    pub(crate) fn nested_list_family_declarations(&self) -> String {
        let mut out = String::new();
        if self.support.has_magnus_list_family() {
            out.push_str("FABER_LIST_FAMILY(magnus, faber_magnus, ((faber_magnus){0}))\n");
        }
        // A tensor list stores the family's by-value handle. Its spare cells
        // hold the null handle, and the tensor family itself is emitted by the
        // support text before this point.
        for family in self.support.tensor_list_families() {
            let Elem::Tensor(element) = family else {
                continue;
            };
            let suffix = format!("tensor_{}", element.family().marker());
            let cell = format!("faber_tensor_{}", element.family().marker());
            writeln!(out, "FABER_LIST_FAMILY({suffix}, {cell}, (({cell}){{0}}))").ok();
        }
        for family in self.support.nested_list_families() {
            let Elem::Nested(packed) = family else {
                continue;
            };
            let Some(inner) = Elem::unpack(packed) else {
                continue;
            };
            let Ok(inner_pointer) = self.elem_list_c_pointer(inner) else {
                continue;
            };
            let Ok(suffix) = self.elem_suffix(family) else {
                continue;
            };
            writeln!(out, "typedef {inner_pointer} faber_elem_{suffix};").ok();
            writeln!(
                out,
                "FABER_LIST_FAMILY({suffix}, faber_elem_{suffix}, NULL)"
            )
            .ok();
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// Spell a classified storage type without declaring it or requesting runtime support.
    ///
    /// Pointer optionals reuse payload pointers and `NULL`; scalar optionals use runtime structs.
    /// Function values use the selected arena ABI. A spelling alone does not request the
    /// corresponding header, concrete list family, or genus declaration.
    ///
    /// # Errors
    /// Rejects a missing genus, invalid function signature, or storage class without an
    /// implemented C spelling; propagates nested function parameter/result classification errors.
    ///
    /// # Panics
    /// Panics if a function signature or a type it references lies outside this type arena.
    pub(crate) fn c_type(&self, ty: Ty) -> Result<String, CodegenError> {
        if let Ty::Tensor(elem) = ty {
            return Ok(format!("faber_tensor_{}", elem.marker()));
        }
        if let Ty::Vector(elem, width) = ty {
            return Ok(crate::vector::carrier_name(elem.family(), width));
        }
        if let Ty::Matrix(elem, rows, columns) = ty {
            return Ok(crate::matrix::carrier_name(elem, rows, columns));
        }
        if let Ty::List(elem) | Ty::Set(elem) = ty {
            return self.elem_list_c_pointer(elem);
        }
        if let Ty::Opt(inner) = ty {
            if let Some(opt_struct) = inner.value_opt_struct() {
                return Ok(opt_struct);
            }
            return self.c_type(inner.ty());
        }
        if let Ty::Func(_) = ty {
            return Ok("faber_fn".to_owned());
        }
        if let Some(builtin) = ty.builtin_c_type() {
            return Ok(builtin.to_owned());
        }
        if let Ty::Record(id) = ty {
            return Ok(format!("faber_record_{id}"));
        }
        let Ty::Class(def_id) = ty else {
            return Err(not_yet("type without a C spelling"));
        };
        match self.genera.get(&def_id) {
            Some(genus) => Ok(format!("{} *", genus.c_name)),
            None => Err(unsupported("genus outside the program")),
        }
    }

    /// Spell the code pointer behind a function value of a `Type::Func` ID from this pass's type
    /// arena, for the cast at its call sites.
    ///
    /// Every function value's code takes the hidden arena (when enabled), then its environment
    /// pointer, then the source parameters. Returns an unsupported error if the ID does not name a
    /// function or any parameter/result cannot be classified. Invalid or foreign type IDs panic
    /// through type-table lookup.
    pub(crate) fn func_code_type(&self, id: u32) -> Result<String, CodegenError> {
        let radix_types::Type::Func(sig) = self.types.get(radix_types::TypeId(id)) else {
            return Err(unsupported("function value without a signature"));
        };
        let mut slots = Vec::with_capacity(sig.params.len() + 2);
        if self.arena {
            slots.push("faber_arena *".to_owned());
        }
        slots.push("void *".to_owned());
        for param in &sig.params {
            let class = classify(self.type_view(), param.ty)?;
            slots.push(self.c_type(class)?);
        }
        let ret = returns(self.type_view(), sig.ret)?;
        let ret_text = match ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        Ok(format!("{ret_text} (*)({})", slots.join(", ")))
    }

    /// Format a declarator for a caller-supplied valid C name, without initializer or semicolon.
    ///
    /// Immutable scalar bindings gain `const`; immutable pointer bindings fix the pointer, not
    /// the pointed-to object's fields. Requests no helpers and performs no name validation.
    ///
    /// # Errors
    /// Propagates unsupported storage-spelling errors from `c_type`.
    ///
    /// # Panics
    /// Panics on invalid function signature type IDs as described by `c_type`.
    pub(crate) fn declare(
        &self,
        ty: Ty,
        name: &str,
        mutable: bool,
    ) -> Result<String, CodegenError> {
        let c_type = self.c_type(ty)?;
        Ok(match (c_type.ends_with('*'), mutable) {
            (true, false) => format!("{c_type}const {name}"),
            (true, true) => format!("{c_type}{name}"),
            (false, false) => format!("const {c_type} {name}"),
            (false, true) => format!("{c_type} {name}"),
        })
    }

    /// Collect a class layout under its module-local definition ID before writing any bodies.
    ///
    /// Claims file-scope and member names, separates type-level constants, and wraps fields with
    /// an optional marker. Method IDs are retained here; `items` collects their signatures later.
    /// Field defaults are cloned, not emitted until construction. A bare optional field marker
    /// wraps storage even without an initializer. Reusing `def_id` replaces its existing record,
    /// so callers must supply unique declaration IDs and collect each declaration once.
    ///
    /// # Errors
    /// Rejects a generic genus without an instance, an instance missing from the table,
    /// non-ignorable annotations, constants without values, unsupported field types, and
    /// optional markers without a supported optional representation. On error the pass may have
    /// claimed names or requirements; the caller must abort rather than retry it.
    ///
    /// # Panics
    /// Panics if a declared field type or resolved symbol lies outside its matching arena.
    pub(crate) fn collect_genus(
        &mut self,
        def_id: DefId,
        genus: &HirStruct,
        instance: Option<(DefId, Vec<(radix_lexer::Symbol, radix_types::TypeId)>)>,
    ) -> Result<(), CodegenError> {
        if !genus.type_params.is_empty() && instance.is_none() {
            return Err(not_yet("generic genus"));
        }
        let name = self.names.resolve_symbol(genus.name).to_owned();
        let (layout_id, layout_name, subst) = match instance {
            Some((synthetic, subst)) => {
                let number = self
                    .instances
                    .number(synthetic)
                    .ok_or_else(|| unsupported("generic genus instance without a table entry"))?;
                (synthetic, format!("{name}_{number}"), Some(subst))
            }
            None => (def_id, name.clone(), None),
        };
        let c_name = self.items_scope.claim(&format!("g_{layout_name}"));
        let mut members = Namer::program_scope();
        let mut fields = Vec::with_capacity(genus.fields.len());
        let mut consts = Vec::new();
        for field in &genus.fields {
            if crate::ty::instans_precision(self.types, field.ty).is_some() {
                return Err(not_yet("time instant type"));
            }
            if field.annotations.iter().any(|a| {
                !self.ignorable_annotation(a)
                    && !matches!(self.names.resolve_symbol(a.family), "json" | "meta")
            }) {
                return Err(not_yet("field annotation"));
            }
            if field.is_static() {
                // Type-level constants need separate file-scope storage, not a slot in every
                // instance. Defer their initializer emission until method signatures are known.
                let Some(init) = &field.init else {
                    return Err(not_yet("class constant without a value"));
                };
                let field_name = self.names.resolve_symbol(field.name).to_owned();
                let view = match subst.as_deref() {
                    Some(subst) => self.type_view().substituted(subst),
                    None => self.type_view(),
                };
                let ty = classify(view, field.ty)?;
                let c_name = self
                    .items_scope
                    .claim(&format!("k_{layout_name}_{field_name}"));
                consts.push((
                    field_name,
                    ClassConst {
                        def_id: field.def_id,
                        c_name,
                        ty,
                        value: init.clone(),
                    },
                ));
                continue;
            }
            let field_name = self.names.resolve_symbol(field.name).to_owned();
            let view = match subst.as_deref() {
                Some(subst) => self.type_view().substituted(subst),
                None => self.type_view(),
            };
            let declared = classify(view, field.ty)?;
            let ty = if field.sponte {
                match crate::ty::Inner::from_ty(declared) {
                    Some(inner) => Ty::Opt(inner),
                    None => {
                        return Err(not_yet("optional field of a sized integer or optional"));
                    }
                }
            } else {
                declared
            };
            if matches!(
                ty,
                Ty::List(Elem::Class(_)) | Ty::Opt(Inner::List(Elem::Class(_)))
            ) {
                self.need_class(ty);
            }
            let json_key = self.json_wire_key(&field.annotations);
            fields.push(Field {
                c_name: members.claim(&format!("m_{field_name}")),
                name: field_name.clone(),
                type_id: field.ty,
                ty,
                default: field.init.clone(),
                sponte: field.sponte,
                json_key: json_key.unwrap_or(field_name),
            });
        }
        let mut methods = Vec::with_capacity(genus.methods.len());
        for method in &genus.methods {
            if method
                .annotations
                .iter()
                .any(|a| !self.ignorable_annotation(a))
            {
                return Err(not_yet("method annotation"));
            }
            let method_name = self.names.resolve_symbol(method.func.name).to_owned();
            methods.push((method_name, method.def_id));
        }
        self.genera.insert(
            layout_id,
            Class {
                c_name,
                name,
                fields,
                consts,
                methods,
                shape: Shape::Class,
            },
        );
        Ok(())
    }

    /// Emit genus forward typedefs, optionally including their list families, and struct bodies.
    ///
    /// Supply collected definition IDs in declaration order without duplicates; absent IDs are
    /// silently skipped. Pointer aliases must precede bodies for mutually referring genera.
    /// If structural records exist, their list families have already been emitted before the
    /// record bodies; otherwise family declarations stay here with the genus bodies. Empty
    /// classes receive a dummy byte because C forbids empty structs. Enumeration bodies come from
    /// `enumeration.rs`. This does not discover additional genera by traversing field types;
    /// `need_class` supplies that worklist.
    ///
    /// # Errors
    /// Propagates unsupported field type spellings or enum-body errors.
    ///
    /// # Panics
    /// Panics if a field's function signature refers outside the matching type arena.
    pub(crate) fn genus_declarations(
        &mut self,
        order: &[DefId],
        include_list_families: bool,
    ) -> Result<String, CodegenError> {
        let mut out = String::new();
        for def_id in order {
            if let Some(genus) = self.genera.get(def_id) {
                writeln!(out, "typedef struct {0} {0};", genus.c_name).ok();
            }
        }
        if include_list_families {
            out.push_str(&self.genus_list_family_declarations());
        }
        if !out.is_empty() {
            out.push('\n');
        }
        for def_id in order {
            let Some(genus) = self.genera.get(def_id) else {
                continue;
            };
            if matches!(genus.shape, Shape::Enum { .. }) {
                out.push_str(&self.enum_body(genus)?);
                continue;
            }
            writeln!(out, "struct {} {{", genus.c_name).ok();
            if genus.fields.is_empty() {
                // C forbids an empty struct; the member is never read.
                out.push_str("    char m_unused;\n");
            }
            for field in &genus.fields {
                writeln!(out, "    {};", self.declare(field.ty, &field.c_name, true)?).ok();
            }
            out.push_str("};\n\n");
        }
        Ok(out)
    }

    /// Borrow a collected layout, returning a named error instead of inventing an external type.
    pub(crate) fn genus(&self, def_id: DefId) -> Result<&Class, CodegenError> {
        self.genera
            .get(&def_id)
            .ok_or_else(|| unsupported("genus outside the program"))
    }

    /// Build an arena object as one C statement expression whose result is the object pointer.
    ///
    /// Explicit fields execute in `given` order. Without `base`, omitted fields use defaults or
    /// optional none in declaration order. With `base`, it is evaluated after explicit fields
    /// and omitted fields are copied from it with a shared copy context; defaults are bypassed. A `creo` hook, if
    /// collected, runs after all fields are assigned. Records allocation and any hook call.
    ///
    /// Callers provide a class definition and semantically checked, nonduplicate field names.
    /// This method does not recheck duplicate fields or the base expression's class. The result's
    /// effect flag combines explicit fields, the base, and any hook; default-initializer effects
    /// are currently not included. Allocation alone does not mark the operand effectful.
    ///
    /// # Errors
    /// Rejects unknown genera/fields, required omissions, incompatible stores, or an unavailable
    /// hook signature. Propagates default, base, and supplied-value emission failures.
    ///
    /// # Panics
    /// Panics if expression emission or field-name lookup visits an out-of-range type or symbol.
    pub(crate) fn construct(
        &mut self,
        def_id: DefId,
        given: &[(Symbol, &HirExpression)],
        base: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let (c_name, fields) = {
            let genus = self.genus(def_id)?;
            (genus.c_name.clone(), genus.fields.clone())
        };
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body = if self.current_is_static_body() {
            let slot = self.alloc_static_stack_slot(
                &c_name,
                "escaping class construction in an arena-elided static function",
            )?;
            format!("{c_name} *{target} = &{slot}; ")
        } else {
            self.support.need(Helper::Arena);
            format!("{c_name} *{target} = faber_alloc(faber_a, sizeof *{target}); ")
        };
        let mut field_index = FxHashMap::default();
        for field in &fields {
            field_index.entry(field.name.as_str()).or_insert(field);
        }
        let mut effect = false;
        let mut assigned = FxHashSet::default();
        for (symbol, value) in given {
            let name = self.names.resolve_symbol(*symbol);
            let value: &HirExpression = value;
            let Some(field) = field_index.get(name) else {
                return Err(unsupported(
                    "construction of a field the genus does not declare",
                ));
            };
            let operand = self.field_value(value, field.ty)?;
            effect |= operand.effect;
            write!(body, "{target}->{} = {}; ", field.c_name, operand.text).ok();
            assigned.insert(field.name.as_str());
        }
        for field in &fields {
            if assigned.contains(field.name.as_str()) {
                continue;
            }
            if base.is_some() {
                // The base supplies omitted fields after explicit initializers.
                continue;
            }
            let operand = match (&field.default, field.sponte) {
                (Some(default), _) => self.field_value(default, field.ty)?,
                (None, true) => self.none_of(field.ty)?,
                (None, false) => {
                    return Err(unsupported(
                        "construction that omits a field without a default",
                    ));
                }
            };
            write!(body, "{target}->{} = {}; ", field.c_name, operand.text).ok();
        }
        if let Some(base) = base {
            let base_operand = self.expr(base)?;
            let has_omissions = fields
                .iter()
                .any(|field| !assigned.contains(field.name.as_str()));
            effect |= base_operand.effect;
            if !has_omissions {
                write!(body, "(void)({}); ", base_operand.text).ok();
            } else if self.current_is_static_body() {
                let base_target = format!("faber_t{}", self.temps);
                self.temps += 1;
                write!(body, "{c_name} *{base_target} = {}; ", base_operand.text).ok();
                // One stack copy map is shared by all inherited fields, including nested sret
                // stores. The combined slot sizes bound the number of mapped identities.
                let mut assignments = String::new();
                let mut sizes = String::new();
                for field in &fields {
                    if assigned.contains(field.name.as_str()) {
                        continue;
                    }
                    let lhs = format!("{target}->{}", field.c_name);
                    let read = format!("{base_target}->{}", field.c_name);
                    if let Some(sret) =
                        self.static_sret_for_type(Some(field.type_id), Some(field.ty))?
                    {
                        let slot = self.alloc_static_stack_slot(
                            sret.c_type(),
                            "escaping inherited aggregate in an arena-elided static construction",
                        )?;
                        write!(sizes, " + sizeof({})", sret.c_type()).ok();
                        let stmt =
                            self.sret_inline_store_stmt(&sret, &lhs, &format!("&{slot}"), &read)?;
                        write!(assignments, "{stmt} ").ok();
                    } else if matches!(field.ty, Ty::List(_) | Ty::Opt(Inner::List(_))) {
                        return Err(not_yet(
                            "unbounded list copy in an arena-elided static function",
                        ));
                    } else {
                        write!(assignments, "{lhs} = {read}; ").ok();
                    }
                }
                if !sizes.is_empty() {
                    self.uses_sret_entry = true;
                    write!(body, "faber_sret_entry faber_entries[1{sizes}]; faber_sret_entry *entries = faber_entries; size_t faber_used = 0; size_t *used = &faber_used; const void *const *borrowed = NULL; size_t count = 0; ").ok();
                }
                body.push_str(&assignments);
            } else {
                let base_target = format!("faber_t{}", self.temps);
                self.temps += 1;
                write!(body, "{c_name} *{base_target} = {}; ", base_operand.text).ok();
                // copy_field requests a helper whenever it needs the shared genus map.
                let copies_before = self.copies.len();
                let mut assignments = String::new();
                for field in &fields {
                    if assigned.contains(field.name.as_str()) {
                        continue;
                    }
                    let read = format!("{base_target}->{}", field.c_name);
                    let copied = self.copy_field(&read, field.ty)?;
                    write!(assignments, "{target}->{} = {copied}; ", field.c_name).ok();
                }
                if self.copies.len() != copies_before {
                    body.push_str("faber_copy_entry *faber_copy_seen = NULL; faber_copy_entry **faber_seen = &faber_copy_seen; ");
                }
                body.push_str(&assignments);
            }
        }
        // The hook must observe a complete object, never partially initialized fields.
        // Recording it as a call also keeps its generated definition from being marked unused.
        let hook = self
            .genus(def_id)?
            .methods
            .iter()
            .find(|(name, _)| name == "creo")
            .map(|(_, def)| *def);
        if let Some(hook) = hook {
            let hook = self.instances.method(hook, def_id).unwrap_or(hook);
            let Some(function) = self.functions.get(&hook) else {
                return Err(not_yet(
                    "construction with a creo hook before its signature is known",
                ));
            };
            let (hook_name, takes_arena) = function.direct_call_target();
            let arena = if takes_arena { "faber_a, " } else { "" };
            write!(body, "{hook_name}({arena}{target}); ").ok();
            self.called.insert(hook);
            effect = true;
        }
        let text = format!("(__extension__ ({{ {body}{target}; }}))");
        Ok(Operand::new(text, Value::Class(def_id)).with_effect(effect))
    }

    /// Adapt a genus-typed object literal to `construct` without changing field order.
    ///
    /// Only identifier keys with explicit values and spread bases are accepted; shorthand and
    /// computed keys are rejected. Analyzed input must enforce any spread-count restriction:
    /// this adapter retains only the last spread as the base, after gathering explicit entries.
    /// Empty entries still construct an object, applying the class's omission policy.
    ///
    /// # Errors
    /// Rejects shorthand or non-identifier/non-spread keys, then propagates `construct` errors.
    ///
    /// # Panics
    /// Has the same type/symbol lookup panic conditions as `construct`.
    pub(crate) fn construct_entries(
        &mut self,
        def_id: DefId,
        entries: &[radix_hir::HirObjectField],
    ) -> Result<Operand, CodegenError> {
        let mut given = Vec::with_capacity(entries.len());
        let mut base: Option<&HirExpression> = None;
        for entry in entries {
            match &entry.key {
                radix_hir::HirObjectKey::Ident(symbol) => {
                    let Some(value) = &entry.value else {
                        return Err(not_yet("shorthand field in an object literal"));
                    };
                    given.push((*symbol, value));
                }
                // `Genus { … } from source`: every omitted field is copied.
                radix_hir::HirObjectKey::Spread(source) => base = Some(source),
                _ => return Err(not_yet("object literal key that is not a field name")),
            }
        }
        self.construct(def_id, &given, base)
    }

    /// Emit and settle a field initializer to the required storage class.
    ///
    /// Applies the same checked narrowing/optional wrapping as other stores, then requires the
    /// matching value class and records its runtime needs. Success carries the settled operand,
    /// including its effects and any store proof; it is not an evaluation of the initializer.
    ///
    /// # Errors
    /// Propagates expression/store errors and rejects a remaining value-class mismatch rather
    /// than allowing an implicit C conversion.
    ///
    /// # Panics
    /// Panics if expression emission visits a type ID or symbol outside its matching arena.
    pub(crate) fn field_value(
        &mut self,
        value: &HirExpression,
        ty: Ty,
    ) -> Result<Operand, CodegenError> {
        let operand = self.expr(value)?;
        let operand = self.settle(operand, ty)?;
        if operand.value != Value::from(ty) {
            return Err(unsupported("value stored without a store check"));
        }
        self.need_class(ty);
        Ok(operand)
    }

    /// Resolve an instance field from an already classified genus operand.
    /// `name` belongs to this module's interner; no operand is evaluated here. Returned metadata
    /// is cloned. This does not guard an enum tag or check that an instance pointer is non-null.
    ///
    /// # Errors
    /// Rejects a non-genus carrier, missing collected layout, or undeclared field.
    ///
    /// # Panics
    /// Panics if `name` is outside the name catalog's interner.
    pub(crate) fn field_of(&self, base: &Operand, name: Symbol) -> Result<Field, CodegenError> {
        let name = self.names.resolve_symbol(name);
        if let Value::Record(id) = base.value {
            return self
                .structural_fields(id)?
                .into_iter()
                .find(|field| field.name == name)
                .ok_or_else(|| unsupported("field the record does not declare"));
        }
        let Value::Class(def_id) = base.value else {
            return Err(not_yet(
                "field access on a value that is not a genus or record",
            ));
        };
        self.genus(def_id)?
            .fields
            .iter()
            .find(|field| field.name == name)
            .cloned()
            .ok_or_else(|| unsupported("field the genus does not declare"))
    }

    /// Emit a member read, checking type-level constants before evaluating an instance base.
    /// A `Path` to a type can name a collected constant; otherwise delegates to instance lookup.
    /// Instance reads preserve the base's effect flag. Constant reads use the preclaimed storage
    /// name; callers must arrange its declaration and dependency-ordered initialization.
    ///
    /// # Errors
    /// Propagates expression, missing-layout, and missing-field errors.
    ///
    /// # Panics
    /// Panics if `name` or a type/symbol reached during base emission is outside its arena.
    pub(crate) fn field_read(
        &mut self,
        base: &HirExpression,
        name: Symbol,
    ) -> Result<Operand, CodegenError> {
        // A CLI argument record's field reads through the parser's struct, not
        // the genus layout the analyzed record type would refuse to name.
        if let radix_hir::HirExpressionKind::Path(def_id) = &base.kind
            && let Some(binding) = self.cli_bindings.get(def_id)
        {
            let (surface_index, var) = binding.clone();
            let field_name = self.names.resolve_symbol(name).to_owned();
            let plan = self
                .cli
                .as_ref()
                .ok_or_else(|| unsupported("CLI record without a plan"))?;
            let surface = if plan.entry.index == surface_index {
                &plan.entry
            } else {
                plan.commands
                    .iter()
                    .filter_map(|command| command.surface.as_ref())
                    .find(|surface| surface.index == surface_index)
                    .ok_or_else(|| unsupported("CLI record surface missing"))?
            };
            let field = surface
                .fields
                .iter()
                .find(|field| field.binding == field_name)
                .ok_or_else(|| unsupported("field the CLI record does not declare"))?;
            return Ok(Self::cell_read(
                &format!("{var}.{}", field.c_name),
                field.class,
            ));
        }
        // A type-level constant has its own storage. Resolve it before interpreting the genus
        // path as an instance, which would try to read storage that a type name does not own.
        if let radix_hir::HirExpressionKind::Path(def_id) = &base.kind {
            let field_name = self.names.resolve_symbol(name).to_owned();
            if let Some((c_name, ty)) = self.class_const(*def_id, &field_name) {
                return Ok(Self::cell_read(&c_name, ty));
            }
        }
        let base = self.expr(base)?;
        if let Value::Vector(element, width) = base.value {
            return self.vector_coordinate(base, element, width, self.names.resolve_symbol(name));
        }
        self.field_from(&base, name)
    }

    /// Look up type-level constant storage by exact source spelling.
    /// `None` means either the genus or the named constant was not collected; no error is emitted.
    fn class_const(&self, def_id: DefId, name: &str) -> Option<(String, Ty)> {
        let genus = self.genera.get(&def_id)?;
        genus
            .consts
            .iter()
            .find(|(source, _)| source == name)
            .map(|(_, konst)| (konst.c_name.clone(), konst.ty))
    }

    /// Emit one class constant as `(file_scope_declaration, entry_assignment)`.
    ///
    /// `genus_id` identifies the collected class and `constant_id` its field definition, not a
    /// source symbol. All callable signatures must already be collected; `items.rs` invokes this
    /// in dependency order. Literal/folded C initializers go directly in immutable statics; other
    /// values use mutable statics assigned before the entry body. Storage is always marked unused
    /// to avoid host warnings even when the constant is never read. An empty second string means
    /// the declaration completely initializes the constant, not that its value is missing.
    ///
    /// Allocation, literal, and type requirements accumulate in the pass. Module-only emission
    /// rejects nonempty entry assignments later, because there is no `main` to execute them.
    ///
    /// # Errors
    /// Rejects an unknown genus/constant pair or an emitted value with the wrong carrier;
    /// propagates initializer and C declarator failures. No empty-success fallback exists.
    ///
    /// # Panics
    /// Panics if initializer emission or type spelling visits an out-of-range type or symbol.
    pub(crate) fn class_constants(
        &mut self,
        genus_id: DefId,
        constant_id: DefId,
    ) -> Result<(String, String), CodegenError> {
        let konst = self
            .genera
            .get(&genus_id)
            .and_then(|genus| {
                genus
                    .consts
                    .iter()
                    .find(|(_, konst)| konst.def_id == constant_id)
            })
            .map(|(_, konst)| konst.clone())
            .ok_or_else(|| unsupported("class constant outside the program"))?;
        let value = self.expr(&konst.value)?;
        if value.value != Value::from(konst.ty) {
            return Err(unsupported("class constant without a folded value"));
        }
        self.need_class(konst.ty);
        if crate::items::file_scope_initializer(&value, &konst.value) {
            Ok((
                format!(
                    "static {} __attribute__((unused)) = {};\n",
                    self.declare(konst.ty, &konst.c_name, false)?,
                    value.text
                ),
                String::new(),
            ))
        } else {
            Ok((
                format!(
                    "static {} __attribute__((unused));\n",
                    self.declare(konst.ty, &konst.c_name, true)?
                ),
                format!("    {} = {};\n", konst.c_name, value.text),
            ))
        }
    }

    /// Build an instance field read from an existing operand, preserving its effect flag.
    /// The operand's text is embedded once. Effectful bases invalidate the narrow arithmetic
    /// fast path because fallback evaluation must not repeat a call.
    ///
    /// # Errors
    /// Propagates `field_of` lookup errors; this does not validate arbitrary pointer values.
    ///
    /// # Panics
    /// Panics if `name` is outside the name catalog's interner.
    pub(crate) fn field_from(
        &mut self,
        base: &Operand,
        name: Symbol,
    ) -> Result<Operand, CodegenError> {
        let field = self.field_of(base, name)?;
        let text = if matches!(base.value, Value::Record(_)) {
            format!("({}).{}", base.text, field.c_name)
        } else {
            format!("({})->{}", base.text, field.c_name)
        };
        let mut operand = Self::cell_read(&text, field.ty).with_effect(base.effect);
        // A fallback must not repeat a receiver call just to retry arithmetic at wider precision.
        if base.effect {
            operand.narrow = None;
        }
        Ok(operand)
    }

    /// Emit a checked field assignment statement, including its terminating semicolon.
    ///
    /// Both expressions and the destination field must be supported. The generated statement
    /// evaluates each text once; it does not introduce temporaries to order two effects.
    ///
    /// # Errors
    /// Refuses when both base and value carry effects because C leaves their relative evaluation
    /// order unspecified on this path. Propagates other lookup, expression, and store errors.
    ///
    /// # Panics
    /// Panics if field-name lookup or expression emission visits an out-of-range type or symbol.
    pub(crate) fn field_write(
        &mut self,
        base: &HirExpression,
        name: Symbol,
        value: &HirExpression,
    ) -> Result<String, CodegenError> {
        let base = self.expr(base)?;
        let field = self.field_of(&base, name)?;
        let value = self.field_value(value, field.ty)?;
        // This emission path has no temporary-based sequencing for two effectful operands;
        // accepting both would expose C's unspecified assignment-operand evaluation order.
        if base.effect && value.effect {
            return Err(not_yet("field assignment with calls on both sides"));
        }
        let access = if matches!(base.value, Value::Record(_)) {
            format!("({}).{}", base.text, field.c_name)
        } else {
            format!("({})->{}", base.text, field.c_name)
        };
        Ok(format!("{access} = {};", value.text))
    }

    /// Whether an annotation needs no C representation.
    ///
    /// Visibility and kernel-role family names are accepted in every emission route. Kernel
    /// execution is represented by `HirFunction::is_kernel`; this C target lowers the supported
    /// host-callable subset directly instead of treating the annotation as an attribute. Semantic
    /// access checks belong to earlier passes; package linkage uses the caller's resolved export
    /// facts, not these markers. Every other family returns `false`; arguments are not inspected.
    ///
    /// # Panics
    /// Panics if the family symbol is outside the name catalog's interner.
    pub(crate) fn ignorable_annotation(&self, annotation: &radix_hir::HirAnnotation) -> bool {
        matches!(
            self.names.resolve_symbol(annotation.family),
            "private"
                | "internal"
                | "privata"
                | "interna"
                | "public"
                | "publica"
                | "kernel"
                | "nucleum"
        )
    }

    /// Resolve and invoke an instance method, passing the receiver after the optional arena.
    /// Requires a genus operand and a collected source-name/method-ID pair. Argument settlement,
    /// omission policy, sequencing, and call-effect marking belong to `invoke`.
    ///
    /// # Errors
    /// Rejects a non-genus receiver, missing metadata, or an undeclared method; propagates
    /// argument, call-signature, and sequencing failures from `invoke`.
    ///
    /// # Panics
    /// Panics if method lookup or argument emission visits an out-of-range type or symbol.
    pub(crate) fn genus_method(
        &mut self,
        receiver: Operand,
        method: Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let Value::Class(def_id) = receiver.value else {
            return Err(unsupported("method call on a value that is not a genus"));
        };
        let name = self.names.resolve_symbol(method);
        let Some(method_def) = self
            .genus(def_id)?
            .methods
            .iter()
            .find(|(method_name, _)| method_name == name)
            .map(|(_, def)| *def)
        else {
            return Err(not_yet("method the genus does not declare"));
        };
        // A concrete instance layout owns its own copy of every declared method.
        let method_def = self
            .instances
            .method(method_def, def_id)
            .unwrap_or(method_def);
        self.invoke(method_def, Some(receiver), args)
    }

    /// Enqueue a display helper once per definition, preserving first-request order.
    /// Nested fields may grow the same queue while helpers are being written.
    fn need_show(&mut self, def_id: DefId) {
        if !self.shows.contains(&def_id) {
            self.shows.push(def_id);
        }
    }

    /// Request and name the display helper used by printing and template holes.
    /// `text` must be an expression for a non-null value of the collected genus. Payload-less
    /// enums omit the arena argument; other helpers take it. Registers a deferred request, not a
    /// definition or an allocation requirement: `show_functions` discovers the latter.
    ///
    /// # Errors
    /// Rejects a missing genus; its request may already have been queued when lookup fails.
    pub(crate) fn show_genus(&mut self, text: &str, def_id: DefId) -> Result<String, CodegenError> {
        self.need_show(def_id);
        let genus = self.genus(def_id)?;
        // A payload-less enumeration shows from a name table and takes no
        // arena.
        let plain = matches!(&genus.shape, Shape::Enum { variants }
            if variants.iter().all(|variant| variant.fields.is_empty()));
        let arena = if plain { "" } else { "faber_a, " };
        Ok(format!("{}_show({arena}{text})", genus.c_name))
    }

    /// Emit `(prototypes, definitions)` for requested display helpers and nested requests.
    ///
    /// Requests are deduplicated by `need_show`, so recursive type references terminate this
    /// emission worklist; this does not establish cycle-safe display at run time. Empty requests
    /// yield empty strings. Requests are retained, so the enclosing pass calls this once.
    /// Enumeration formatting is delegated to `enumeration.rs`. Generated literals and runtime
    /// needs join pass state; all prototypes must precede definitions that call nested helpers.
    ///
    /// # Errors
    /// Rejects missing metadata or unsupported field display, including delegated enum errors.
    pub(crate) fn show_functions(&mut self) -> Result<(String, String), CodegenError> {
        let mut prototypes = String::new();
        let mut definitions = String::new();
        let mut done = 0;
        while done < self.shows.len() {
            let def_id = self.shows[done];
            done += 1;
            if matches!(self.genus(def_id)?.shape, Shape::Enum { .. }) {
                let (prototype, definition) = self.enum_show(def_id)?;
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
            let signature = format!(
                "static const char *{c_name}_show(faber_arena *faber_a, const {c_name} *value)"
            );
            prototypes.push_str(&signature);
            prototypes.push_str(";\n");
            // `Point { x = 1, tag = "p" }`, as the runner shows a genus.
            // A genus with no fields shows as `Name {}`.
            if fields.is_empty() {
                write!(
                    definitions,
                    "{signature} {{\n    (void)value;\n    (void)faber_a;\n    return {};\n}}\n\n",
                    self.text_literal(&format!("{name} {{}}"))?
                )
                .ok();
                continue;
            }
            let mut parts = vec![self.text_literal(&format!("{name} {{ "))?];
            for (position, field) in fields.iter().enumerate() {
                let separator = if position == 0 { "" } else { ", " };
                parts.push(self.text_literal(&format!("{separator}{} = ", field.name))?);
                let read = format!("value->{}", field.c_name);
                let shown = self.show_field(&read, field.ty)?;
                parts.push(shown);
            }
            parts.push(self.text_literal(" }")?);
            self.support.need(Helper::Join);
            write!(
                definitions,
                "{signature} {{\n    return faber_join(faber_a, {}, {});\n}}\n\n",
                parts.len(),
                parts.join(", ")
            )
            .ok();
        }
        Ok((prototypes, definitions))
    }

    /// Format one field for aggregate display, quoting text rather than printing it bare.
    /// `read` must be valid C expression text of class `ty`. Non-optional pointer carriers must
    /// be live and non-null; optional pointers may be `NULL`. Records quoting/display requirements;
    /// boolean reads gain parentheses so the ordinary formatter can use them as C conditions.
    ///
    /// # Errors
    /// Propagates unsupported display errors from the ordinary value formatter.
    pub(crate) fn show_field(&mut self, read: &str, ty: Ty) -> Result<String, CodegenError> {
        if ty == Ty::Text {
            self.support.need(Helper::Quoted);
            return Ok(format!("faber_quoted(faber_a, {read})"));
        }
        if let Ty::Bits(width) = ty {
            return self.bits_show(width, read);
        }
        let read = if ty == Ty::Bool {
            format!("({read})")
        } else {
            read.to_owned()
        };
        let operand = Operand::new(read, Value::from(ty));
        self.show(&operand)
    }
}

#[cfg(test)]
#[path = "genus_construct_test.rs"]
mod genus_construct_test;
