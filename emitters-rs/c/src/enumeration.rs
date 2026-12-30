//! Enumeration and tagged-union layout, construction, display, equality, and `ordo` conversions.
//!
//! `items.rs` supplies analyzed `HirEnum` declarations before bodies are emitted. Collection fills
//! the emitter's `genera` table and variant-to-parent/index map with module-local definition IDs;
//! field types and names use the accompanying type table and name catalog. Type classification,
//! general genus operations, expression dispatch, and pattern tag tests live in `ty.rs`,
//! `genus.rs`, `expr.rs`, and `stmt.rs`, respectively.
//!
//! Both enum forms use a genus pointer to a struct containing an `int64_t` tag and the flattened
//! fields of every variant, not a C `enum` or C union. Tags are zero-based declaration positions,
//! independent of numeric discriminants carried by HIR conversion routes. Unit variants have one
//! static object each; payload constructors allocate in the arena and initialize only the selected
//! payload. Only that variant's fields may be read. Display and equality assume a non-null value
//! with a declared tag; they do not validate arbitrary foreign pointers or tags.
//!
//! Methods return C fragments or update collection and deferred-helper tables. `lib.rs` assembles
//! the resulting declarations and helper functions after body emission has discovered their use.
//! Unsupported declarations, field classes, constructions, or conversion rows return structured
//! errors; state changes are not rolled back, so failure abandons the enclosing emission.
//! Collection can accept an empty enum, but display and outward conversion need a nonempty set
//! of variants; collection alone is not a certificate that every operation is representable.
//! Invalid type IDs can panic during field classification, and aliases must terminate. No source
//! files or tools are accessed here. Allocations, traps, and recovery branches described below
//! are effects of the generated program, not of running the emitter.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value, c_int64};
use crate::genus::{Class, Field, Shape, Variant};
use crate::helpers::Helper;
use crate::names::Namer;
use crate::ty::{Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{DefId, HirEnum, HirEnumConversionMember, HirEnumConversionRow, HirExpression};
use radix_lexer::Symbol;
use std::fmt::Write as _;

/// Layout facts for the built-in `ConversioFault` enum (`Failed` / `OutOfRange`).
pub(crate) struct ConversioFaultInfo {
    pub(crate) c_name: String,
    pub(crate) failed_tag: i64,
    pub(crate) failed_from: String,
    pub(crate) failed_to: String,
    pub(crate) out_of_range_tag: i64,
    pub(crate) out_of_range_from: String,
    pub(crate) out_of_range_to: String,
}

impl Emitter<'_> {
    /// Collect one enum's target names, positional tags, and flattened payload layout.
    ///
    /// `def_id`, variant IDs, symbols, and field types must come from the analyzed module being
    /// emitted. Success claims file-scope type/static names, inserts each variant's parent/index
    /// mapping, and stores the `Shape::Enum` record. Fields have no defaults in this record.
    /// Collection preserves declaration order and does not reject an empty variant list. Collect
    /// each enum once with unique definition IDs: insertion replaces existing table entries rather
    /// than diagnosing duplicate IDs. Flattened C member names include the variant name and share
    /// one naming scope, since all payloads occupy the same struct namespace.
    ///
    /// # Errors
    /// Rejects generic declarations, shared fields, unclassifiable field types, and a variant
    /// position beyond `i64`. Failure may already have claimed names; it is not transactional.
    ///
    /// # Panics
    /// Panics if field classification reaches a type ID outside the emitter's type table.
    pub(crate) fn collect_enum(
        &mut self,
        def_id: DefId,
        declaration: &HirEnum,
    ) -> Result<(), CodegenError> {
        if !declaration.type_params.is_empty() {
            return Err(not_yet("generic union"));
        }
        if !declaration.commune_fields.is_empty() {
            return Err(not_yet("union with shared (commune) fields"));
        }
        let name = self.names.resolve_symbol(declaration.name).to_owned();
        let c_name = self.items_scope.claim(&format!("g_{name}"));
        let mut members = Namer::program_scope();
        let mut fields = Vec::new();
        let mut variants = Vec::with_capacity(declaration.variants.len());
        // The tag is the position. An `ordo` discriminant is a conversion
        // fact: the `↦` route carries each member's resolved value.
        for (index, variant) in declaration.variants.iter().enumerate() {
            let tag = i64::try_from(index)
                // target: variant tags are i64
                .map_err(|_| impossible("union with more variants than i64"))?;
            let variant_name = self.names.resolve_symbol(variant.name).to_owned();
            let mut own = Vec::with_capacity(variant.fields.len());
            for field in &variant.fields {
                let field_name = self.names.resolve_symbol(field.name).to_owned();
                own.push(Field {
                    c_name: members.claim(&format!("m_{variant_name}_{field_name}")),
                    name: field_name.clone(),
                    type_id: field.ty,
                    ty: classify(self.type_view(), field.ty)?,
                    default: None,
                    sponte: false,
                    json_key: field_name,
                });
            }
            fields.extend(own.iter().cloned());
            let static_name = self.items_scope.claim(&format!("k_{name}_{variant_name}"));
            variants.push(Variant {
                def_id: variant.def_id,
                name: variant_name,
                tag,
                static_name,
                fields: own,
            });
        }
        for (index, variant) in variants.iter().enumerate() {
            self.variants.insert(variant.def_id, (def_id, index));
        }
        self.support.need_ints();
        self.genera.insert(
            def_id,
            Class {
                c_name,
                name,
                fields,
                consts: Vec::new(),
                methods: Vec::new(),
                shape: Shape::Enum { variants },
            },
        );
        Ok(())
    }

    /// Look up a collected variant and borrow its record together with its parent enum ID.
    ///
    /// Returns `None` for an unknown ID, missing parent, non-enum parent, or out-of-range recorded
    /// index. The input is a variant definition ID, not its parent ID or numeric discriminant.
    /// This lookup borrows collection metadata without changing helper requests or support flags.
    pub(crate) fn variant(&self, def_id: DefId) -> Option<(DefId, &Variant)> {
        let (enum_def, index) = *self.variants.get(&def_id)?;
        match &self.genera.get(&enum_def)?.shape {
            Shape::Enum { variants } => variants.get(index).map(|variant| (enum_def, variant)),
            Shape::Class => None,
        }
    }

    /// Return a payload-free variant as the address of its canonical file-scope static.
    ///
    /// The operand carries the parent enum's `Value::Genus` class and needs no arena allocation.
    /// Returns `None` if lookup fails or the variant has fields; it does not construct defaults.
    pub(crate) fn unit_variant(&self, def_id: DefId) -> Option<Operand> {
        let (enum_def, variant) = self.variant(def_id)?;
        if !variant.fields.is_empty() {
            return None;
        }
        Some(Operand::new(
            format!("(&{})", variant.static_name),
            Value::Class(enum_def),
        ))
    }

    /// Construct a collected variant from field names interned in this module's name catalog.
    ///
    /// `given` is in source evaluation order and must contain one value for each declared field.
    /// Empty input for a unit variant returns its static address; otherwise the generated code
    /// allocates once, writes the tag, and stores fields in supplied order. Field storage checks
    /// are delegated to `field_value`; the result carries the parent enum's value class. Distinct
    /// supplied names are a caller obligation; count and membership alone do not establish that
    /// every field is initialized. Allocation support is recorded independently of the operand's
    /// effect flag, which combines field-expression effects rather than marking allocation itself.
    ///
    /// # Errors
    /// Rejects unknown variants, a field-count mismatch, undeclared field names, or unsupported
    /// field expressions/stores. The local checks establish count and membership, not uniqueness.
    pub(crate) fn construct_variant(
        &mut self,
        def_id: DefId,
        given: &[(Symbol, &HirExpression)],
    ) -> Result<Operand, CodegenError> {
        let named: Vec<(String, &HirExpression)> = given
            .iter()
            .map(|(symbol, value)| (self.names.resolve_symbol(*symbol).to_owned(), *value))
            .collect();
        self.construct_variant_named(def_id, &named)
    }

    /// Shared constructor after callers have resolved symbols or positional arguments to names.
    ///
    /// The caller supplies unique names covering the declared payload exactly. Arena support is
    /// requested only after the unit-variant fast path, so canonical statics do not force arena
    /// parameters into an otherwise allocation-free program.
    fn construct_variant_named(
        &mut self,
        def_id: DefId,
        given: &[(String, &HirExpression)],
    ) -> Result<Operand, CodegenError> {
        let Some((enum_def, variant)) = self.variant(def_id) else {
            return Err(unsupported("construction of a name that is not a variant"));
        };
        if variant.fields.is_empty() && given.is_empty() {
            return self
                .unit_variant(def_id)
                .ok_or_else(|| unsupported("construction of a name that is not a variant"));
        }
        let (tag, declared) = (variant.tag, variant.fields.clone());
        let c_name = self
            .genera
            .get(&enum_def)
            .map(|genus| genus.c_name.clone())
            .ok_or_else(|| unsupported("union outside the program"))?;
        if given.len() != declared.len() {
            return Err(unsupported("variant construction with omitted fields"));
        }
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body = if self.current_is_static_body() {
            let slot = self.alloc_static_stack_slot(
                &c_name,
                "escaping union payload construction in an arena-elided static function",
            )?;
            format!("{c_name} *{target} = &{slot}; {target}->tag = {tag}; ")
        } else {
            self.support.need(Helper::Arena);
            format!(
                "{c_name} *{target} = faber_alloc(faber_a, sizeof *{target}); {target}->tag = {tag}; "
            )
        };
        let mut effect = false;
        // Separate assignment statements fix field evaluation order. Do not replace them with a
        // compound initializer whose element evaluation order C leaves unspecified.
        for (name, value) in given {
            let Some(field) = declared.iter().find(|field| field.name == *name) else {
                return Err(unsupported(
                    "construction of a field the variant does not declare",
                ));
            };
            let operand = self.field_value(value, field.ty)?;
            effect |= operand.effect;
            write!(body, "{target}->{} = {}; ", field.c_name, operand.text).ok();
        }
        let text = format!("(__extension__ ({{ {body}{target}; }}))");
        Ok(Operand::new(text, Value::Class(enum_def)).with_effect(effect))
    }

    /// Adapt a variant-constructor call to the named-field constructor.
    ///
    /// Explicit names are resolved through the module catalog. An unnamed argument uses its
    /// argument position to select a declared field, even if earlier arguments were named;
    /// this is not a search for the next unfilled field. Supplied order is retained for evaluation.
    /// As with direct construction, prior analysis must rule out duplicate field assignments.
    ///
    /// # Errors
    /// Rejects unknown variants, spread or marked arguments, and positional arguments beyond the
    /// declaration, then propagates the named constructor's field and expression errors.
    pub(crate) fn construct_variant_call(
        &mut self,
        def_id: DefId,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let declared: Vec<String> = match self.variant(def_id) {
            Some((_, variant)) => variant
                .fields
                .iter()
                .map(|field| field.name.clone())
                .collect(),
            None => return Err(unsupported("construction of a name that is not a variant")),
        };
        let mut given = Vec::with_capacity(args.len());
        for (position, arg) in args.iter().enumerate() {
            if arg.spread || arg.marker.is_some() {
                return Err(not_yet("spread or marked variant argument"));
            }
            let name = match (arg.name, declared.get(position)) {
                (Some(name), _) => self.names.resolve_symbol(name).to_owned(),
                (None, Some(name)) => name.clone(),
                (None, None) => return Err(unsupported("variant construction with extra fields")),
            };
            given.push((name, &arg.expr));
        }
        self.construct_variant_named(def_id, &given)
    }

    /// Emit the tagged struct body and statics for its unit variants, but no forward typedef.
    ///
    /// `genus_declarations` in `genus.rs` supplies the typedef before calling this method.
    /// `genus` must be a collected enum record; the flattened field order determines C layout.
    /// Inactive payload fields are storage only, not extra semantic fields. Canonical statics
    /// make unit-only enum equality possible without allocating a fresh object per occurrence.
    /// Returns a rejection for a non-enum record or a field that cannot be declared in C.
    pub(crate) fn enum_body(&self, genus: &Class) -> Result<String, CodegenError> {
        let Shape::Enum { variants } = &genus.shape else {
            return Err(unsupported("enumeration outside the program"));
        };
        let mut out = format!("struct {} {{\n    int64_t tag;\n", genus.c_name);
        for field in &genus.fields {
            writeln!(out, "    {};", self.declare(field.ty, &field.c_name, true)?).ok();
        }
        out.push_str("};\n\n");
        for variant in variants.iter().filter(|variant| variant.fields.is_empty()) {
            // Static storage zeroes the payload; the tag is the only member
            // a unit variant reads.
            writeln!(
                out,
                "static __attribute__((unused)) {} {} = {{ .tag = {} }};",
                genus.c_name, variant.static_name, variant.tag
            )
            .ok();
        }
        out.push('\n');
        Ok(out)
    }

    /// Return `(prototype, definition)` for a collected enum's display helper.
    ///
    /// Output is `Type.Variant` or `Type.Variant { f = v, ... }` in declaration order; field
    /// display, including quoted text, is delegated to `show_field`. Any payload variant makes
    /// the signature take an arena because joining field text allocates. A unit-only enum
    /// returns static text without an arena. Requires at least one variant and valid runtime
    /// tags; neither is checked here. An empty enum currently emits a non-void helper without a
    /// return, so callers must not request display for it. Literal and helper requirements are
    /// registered during emission, including display requests for nested genus fields. `genus.rs`
    /// walks that growing request list; this method emits only the requested enum's helper.
    ///
    /// # Errors
    /// Rejects missing or non-enum definitions and propagates literal or field-display failures.
    pub(crate) fn conversio_fault_info(&self, def_id: DefId) -> Option<ConversioFaultInfo> {
        let genus = self.genera.get(&def_id)?;
        if genus.name != "ConversioFault" {
            return None;
        }
        let Shape::Enum { variants } = &genus.shape else {
            return None;
        };
        if variants.len() != 2 {
            return None;
        }
        let mut failed = None;
        let mut out_of_range = None;
        for variant in variants {
            if variant.fields.len() != 2 {
                continue;
            }
            let mut from_field = None;
            let mut to_field = None;
            for field in &variant.fields {
                if field.ty != Ty::Text {
                    from_field = None;
                    to_field = None;
                    break;
                }
                match field.name.as_str() {
                    "from" => from_field = Some(field.c_name.clone()),
                    "to" => to_field = Some(field.c_name.clone()),
                    _ => {
                        from_field = None;
                        to_field = None;
                        break;
                    }
                }
            }
            let (Some(from_field), Some(to_field)) = (from_field, to_field) else {
                continue;
            };
            match variant.name.as_str() {
                "Failed" => failed = Some((variant.tag, from_field, to_field)),
                "OutOfRange" => out_of_range = Some((variant.tag, from_field, to_field)),
                _ => {}
            }
        }
        let (failed_tag, failed_from, failed_to) = failed?;
        let (out_of_range_tag, out_of_range_from, out_of_range_to) = out_of_range?;
        Some(ConversioFaultInfo {
            c_name: genus.c_name.clone(),
            failed_tag,
            failed_from,
            failed_to,
            out_of_range_tag,
            out_of_range_from,
            out_of_range_to,
        })
    }

    /// Intern a static `ConversioFault` payload carrying compile-time `from`/`to` labels.
    ///
    /// Returns the claimed C identifier of the file-scope `static const` object, which is
    /// emitted right after the genus declarations and remains valid across error-channel jumps.
    pub(crate) fn intern_conversio_fault(
        &mut self,
        def_id: DefId,
        out_of_range: bool,
        from: &'static str,
        to: &'static str,
    ) -> Result<String, CodegenError> {
        let key = (def_id, out_of_range, from, to);
        if let Some(existing) = self.conversio_fault_static_index.get(&key) {
            return Ok(existing.clone());
        }
        let info = self
            .conversio_fault_info(def_id)
            .ok_or_else(|| unsupported("conversion fault enum outside the program"))?;
        let from_lit = self.text_literal(from)?;
        let to_lit = self.text_literal(to)?;
        let (tag, from_field, to_field) = if out_of_range {
            (
                info.out_of_range_tag,
                info.out_of_range_from,
                info.out_of_range_to,
            )
        } else {
            (info.failed_tag, info.failed_from, info.failed_to)
        };
        let index = self.conversio_fault_statics.len();
        let name = self.items_scope.claim(&format!("faber_cf{index}"));
        self.conversio_fault_statics.push(format!(
            "static const __attribute__((unused)) {} {name} = {{ .tag = {tag}, .{from_field} = {from_lit}, .{to_field} = {to_lit} }};",
            info.c_name
        ));
        self.conversio_fault_static_index.insert(key, name.clone());
        Ok(name)
    }

    pub(crate) fn enum_show(&mut self, def_id: DefId) -> Result<(String, String), CodegenError> {
        if let Some(info) = self.conversio_fault_info(def_id) {
            self.support.need(Helper::Arena);
            self.support.need(Helper::Conv);
            let signature = format!(
                "static const char *{}_show(faber_arena *faber_a, const {} *value)",
                info.c_name, info.c_name
            );
            let body = format!(
                "    if (value->tag == {}) {{ return faber_conv_fault_show(faber_a, false, value->{}, value->{}); }}\n    return faber_conv_fault_show(faber_a, true, value->{}, value->{});\n",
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
        let payload = variants.iter().any(|variant| !variant.fields.is_empty());
        let arena = if payload {
            "faber_arena *faber_a, "
        } else {
            ""
        };
        let signature = format!("static const char *{c_name}_show({arena}const {c_name} *value)");
        let mut body = String::new();
        for (position, variant) in variants.iter().enumerate() {
            let last = position + 1 == variants.len();
            let head = self.text_literal(&format!("{name}.{}", variant.name))?;
            let line = if variant.fields.is_empty() {
                format!("return {head};")
            } else {
                let mut parts = vec![self.text_literal(&format!("{name}.{} {{ ", variant.name))?];
                for (at, field) in variant.fields.iter().enumerate() {
                    let separator = if at == 0 { "" } else { ", " };
                    parts.push(self.text_literal(&format!("{separator}{} = ", field.name))?);
                    let read = format!("value->{}", field.c_name);
                    parts.push(self.show_field(&read, field.ty)?);
                }
                parts.push(self.text_literal(" }")?);
                self.support.need(Helper::Join);
                format!(
                    "return faber_join(faber_a, {}, {});",
                    parts.len(),
                    parts.join(", ")
                )
            };
            // Constructors supply valid tags, so the final variant needs no redundant test.
            // A forged or corrupted tag is outside this display helper's input contract.
            if last {
                writeln!(body, "    {line}").ok();
            } else {
                writeln!(body, "    if (value->tag == {}) {{ {line} }}", variant.tag).ok();
            }
        }
        let definition = format!("{signature} {{\n{body}}}\n\n");
        Ok((format!("{signature};\n"), definition))
    }

    /// Build equality text for two already-sequenced pointers of the same collected enum type.
    ///
    /// Unit-only enums compare canonical static addresses. If any variant has a payload, request
    /// one deferred structural helper and return a call to it. The input strings are C expressions,
    /// not source names; this method does not arrange their evaluation order.
    ///
    /// # Errors
    /// Rejects missing or non-enum definitions. Unsupported payload comparisons are diagnosed
    /// later by `equal_functions`, even when the compared runtime variants would have no fields.
    pub(crate) fn enum_equal(
        &mut self,
        def_id: DefId,
        left: &str,
        right: &str,
    ) -> Result<String, CodegenError> {
        let (c_name, variants) = {
            let genus = self
                .genera
                .get(&def_id)
                .ok_or_else(|| unsupported("union outside the program"))?;
            let Shape::Enum { variants } = &genus.shape else {
                return Err(not_yet("comparison of genus values"));
            };
            (genus.c_name.clone(), variants.clone())
        };
        if variants.iter().all(|variant| variant.fields.is_empty()) {
            return Ok(format!("({left} == {right})"));
        }
        let name = format!("{c_name}_equal");
        if !self.equals.contains(&def_id) {
            self.equals.push(def_id);
        }
        Ok(format!("{name}({left}, {right})"))
    }

    /// Compare enum operands with the source language's operand sequencing.
    ///
    /// The caller must supply an equality/inequality operator and operands belonging to `def_id`.
    /// `NotEq` and `StrictNotEq` negate the shared equality result; other operators are not
    /// validated here. Returns a truth operand preserving both input effect flags and propagates
    /// sequencing or enum-lookup errors.
    pub(crate) fn enum_comparison(
        &mut self,
        op: radix_hir::HirBinOp,
        def_id: DefId,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let equal = self.enum_equal(def_id, &l.text, &r.text)?;
        let negate = matches!(
            op,
            radix_hir::HirBinOp::NotEq | radix_hir::HirBinOp::StrictNotEq
        );
        let body = if negate { format!("(!{equal})") } else { equal };
        let text = crate::expr::wrap(&prelude, &body);
        Ok(Operand::new(text, Value::Truth).with_effect(effect))
    }

    /// Emit `(prototypes, definitions)` for the requested structural equality helpers.
    ///
    /// The list can grow when a payload field is itself an enum. Each requested definition is
    /// emitted once per traversal, in request order, with all prototypes returned separately for
    /// forward calls. Empty input returns empty strings; the request list is retained, not drained.
    /// Runtime helpers first compare tags, then only the active variant's fields. Equal tags with
    /// no payload take the final `true` branch, not a pointer comparison. Deduplicating requests
    /// terminates emission for recursive enum types, but runtime recursion has no visited-pair
    /// guard: equality of cyclic payload graphs is not established by this work-list algorithm.
    ///
    /// # Errors
    /// Rejects stale/non-enum requests or any unsupported payload equality class, including
    /// ordinary class fields. Helper requests and support flags are not rolled back on failure.
    pub(crate) fn equal_functions(&mut self) -> Result<(String, String), CodegenError> {
        let mut prototypes = String::new();
        let mut definitions = String::new();
        let mut done = 0;
        // Nested enum fields can request further helpers. Walking the growing list reaches
        // those dependencies; enum_equal deduplicates requests, including recursive references.
        while done < self.equals.len() {
            let def_id = self.equals[done];
            done += 1;
            let (c_name, variants) = {
                let genus = self
                    .genera
                    .get(&def_id)
                    .ok_or_else(|| unsupported("union outside the program"))?;
                let Shape::Enum { variants } = &genus.shape else {
                    return Err(not_yet("comparison of genus values"));
                };
                (genus.c_name.clone(), variants.clone())
            };
            let signature =
                format!("static bool {c_name}_equal(const {c_name} *a, const {c_name} *b)");
            let mut body = String::from("    if (a->tag != b->tag) { return false; }\n");
            for variant in variants.iter().filter(|variant| !variant.fields.is_empty()) {
                let mut tests = Vec::new();
                for field in &variant.fields {
                    tests.push(self.field_equal(field)?);
                }
                writeln!(
                    body,
                    "    if (a->tag == {}) {{ return {}; }}",
                    variant.tag,
                    tests.join(" && ")
                )
                .ok();
            }
            body.push_str("    return true;\n");
            writeln!(prototypes, "{signature};").ok();
            write!(definitions, "{signature} {{\n{body}}}\n\n").ok();
        }
        if !prototypes.is_empty() {
            self.support.need_bool();
        }
        Ok((prototypes, definitions))
    }

    /// Compare corresponding payload fields named by the surrounding helper's `a` and `b`.
    ///
    /// Integer, sized integer, truth, and none fields compare directly; text uses `strcmp`;
    /// genus fields request enum equality recursively. Other classes return a named refusal
    /// rather than silently comparing storage addresses or inventing collection equality.
    fn field_equal(&mut self, field: &Field) -> Result<String, CodegenError> {
        let (a, b) = (
            format!("a->{}", field.c_name),
            format!("b->{}", field.c_name),
        );
        match field.ty {
            Ty::WideInt | Ty::Int | Ty::Char | Ty::Sized(_) | Ty::Bool | Ty::None => {
                Ok(format!("({a} == {b})"))
            }
            Ty::BigInt => {
                self.support.need(crate::helpers::Helper::BigInt);
                Ok(format!("(faber_magnus_cmp({a}, {b}) == 0)"))
            }

            Ty::Text => {
                self.support.need_stdio();
                Ok(format!("(strcmp({a}, {b}) == 0)"))
            }
            Ty::Regex => Err(not_yet("equality of a union with a regex payload")),
            Ty::Match => Err(not_yet("equality of a union with a regex match payload")),
            Ty::Class(def_id) => self.enum_equal(def_id, &a, &b),
            Ty::Tensor(_) => Err(not_yet("equality of a union with a tensor payload")),
            Ty::Vector(..) => Err(not_yet("equality of a union with a vector payload")),
            Ty::Matrix(..) => Err(not_yet("equality of a union with a matrix payload")),
            Ty::Float
            | Ty::Float32
            | Ty::Opt(_)
            | Ty::List(_)
            | Ty::Set(_)
            | Ty::Map(..)
            | Ty::Decimal
            | Ty::Value
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_)
            | Ty::Range
            | Ty::Record(_)
            | Ty::Func(_) => Err(not_yet("equality of a union with a payload of this class")),
        }
    }
}

impl Emitter<'_> {
    /// Emit a resolved `ordo` conversion, evaluating the source once in a temporary.
    ///
    /// `members` must be the semantic route for this source/target enum, in declaration order.
    /// For outward rows, its positions must match collected variant tags: numeric output uses
    /// each `value`, while text output uses the member name, not `Type.Variant`. A nonempty list
    /// and valid source tag are required because the last member is the unchecked fall-through.
    ///
    /// For `FromNumerus`, `value == None` skips a member (for example a duplicate discriminant).
    /// Matching members must be collected unit variants. `Some(recovery)` supplies a lazily
    /// evaluated enum expression on no match; `None` emits `faber_abort`. If multiple supplied
    /// members retain the same numeric value, the first in route order wins. Recovery is ignored
    /// on the infallible outward rows. The semantic route must ensure a coherent parent enum and
    /// recovery type; this method checks the recovery's genus value class, not its definition ID.
    /// No route is re-derived from names or declaration discriminants at emission time.
    ///
    /// # Errors
    /// Rejects incompatible source/row classes, missing collected definitions, empty usable
    /// routes, missing outward numeric discriminants, or non-unit inward members. Expression
    /// emission errors propagate. The returned effect flag combines source and recovery effects.
    pub(crate) fn ordo_conversion(
        &mut self,
        source: &HirExpression,
        row: HirEnumConversionRow,
        members: &[HirEnumConversionMember],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let value = self.expr(source)?;
        let effect = value.effect;
        let n = self.temps;
        self.temps += 1;
        let held = format!("faber_v{n}");
        match (row, value.value) {
            (
                HirEnumConversionRow::ToInt | HirEnumConversionRow::ToString,
                Value::Class(def_id),
            ) => {
                let c_name = self
                    .genera
                    .get(&def_id)
                    .map(|genus| genus.c_name.clone())
                    .ok_or_else(|| unsupported("enumeration outside the program"))?;
                let text = matches!(row, HirEnumConversionRow::ToString);
                let mut arms = Vec::with_capacity(members.len());
                for (position, member) in members.iter().enumerate() {
                    let result = if text {
                        let raw = self.names.resolve_symbol(member.name).to_owned();
                        self.text_literal(&raw)?
                    } else {
                        let Some(number) = member.value else {
                            return Err(not_yet("ordo member without a numeric discriminant"));
                        };
                        self.support.need_ints();
                        c_int64(number)
                    };
                    arms.push((position, result));
                }
                let Some((_, last)) = arms.pop() else {
                    return Err(not_yet("conversion of an enumeration with no members"));
                };
                let mut chain = last;
                for (position, result) in arms.into_iter().rev() {
                    chain = format!("({held}->tag == {position} ? {result} : {chain})");
                }
                let form = if text { Value::Text } else { Value::Int };
                let body = format!(
                    "(__extension__ ({{ const {c_name} *{held} = {}; {chain}; }}))",
                    value.text
                );
                Ok(Operand::new(body, form).with_effect(effect))
            }
            (HirEnumConversionRow::FromInt, Value::Int | Value::Exact) => {
                let mut effect = effect;
                let mut chain = if let Some(recovery) = recovery {
                    let fallback = self.expr(recovery)?;
                    let Value::Class(_) = fallback.value else {
                        return Err(unsupported("recovery value of a different class"));
                    };
                    effect |= fallback.effect;
                    fallback.text
                } else {
                    self.support.need(Helper::Trap);
                    format!(
                        "({}, NULL)",
                        crate::trap::c_abort_lit(
                            "no enum member has this value",
                            radix_runtime_contract::trap::TrapKind::ProgramLogic,
                        )
                    )
                };
                let mut def = None;
                // Reverse folding preserves route priority: the earliest numeric match becomes
                // the outermost test, and the recovery stays only at the no-match leaf.
                for member in members.iter().rev() {
                    let Some(number) = member.value else {
                        continue;
                    };
                    let Some(object) = self.unit_variant(member.variant) else {
                        return Err(not_yet("ordo member that is not a unit variant"));
                    };
                    if let Value::Class(enum_def) = object.value {
                        def = Some(enum_def);
                    }
                    self.support.need_ints();
                    chain = format!(
                        "({held} == (faber_i128){} ? {} : {chain})",
                        c_int64(number),
                        object.text
                    );
                }
                let Some(def) = def else {
                    return Err(not_yet("conversion to an enumeration with no members"));
                };
                self.support.need(Helper::Types);
                let body = format!(
                    "(__extension__ ({{ const faber_i128 {held} = {}; {chain}; }}))",
                    value.text
                );
                Ok(Operand::new(body, Value::Class(def)).with_effect(effect))
            }
            _ => Err(not_yet("ordo conversion between these value classes")),
        }
    }
}
