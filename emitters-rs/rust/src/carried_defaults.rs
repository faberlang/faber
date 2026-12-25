//! Owned producer-side struct field defaults carried across module boundaries.
//!
//! WHY: `ResolverSnapshot` (`StructFieldSnapshot.init`) is `None` whenever an
//! interface is rebuilt from a declaration summary or AST-only snapshot, and
//! `InterfaceFieldDefault` only transports a definition-free subset. When a
//! consumer constructs an imported struct and omits fields with defaults in the
//! producer, `emitters-rs/rust` must still materialize those defaults so `rustc`
//! does not reject the struct literal with `E0063`.
//!
//! Every `TypeId` stored here is remapped into the importer's `TypeTable`, and
//! every string payload (`String` literals, decimal text, field names, regexes)
//! is stored as owned UTF-8 so `ImportedNamespaceInfo<'static>` holds zero
//! borrowed producer arenas and never assumes producer symbols exist in the
//! importer's `Interner`.

use crate::carried_nominals::canonical_export_name;
use crate::ident::rust_ident;
use crate::import_params::{NamespaceImportLookup, remap_type_id_with_nominal_defs};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
    HirItemKind, HirLiteral, HirModule, HirObjectField, HirObjectKey, HirStruct, HirUnOp,
};
use radix_hir_fhir::artifact::{FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot};
use radix_lexer::{Interner, Symbol};
use radix_syntax::JsonValue;
use radix_types::{Type, TypeId, TypeTable};
use std::collections::BTreeMap;

/// Maximum constant-inlining depth when a producer field default names a
/// producer-local `const` item (`HirItemKind::Constant`).
const MAX_CONST_INLINE_DEPTH: usize = 16;

/// Owned field metadata for an imported struct's default/voluntary fields,
/// keyed in declaration order under the importer-local struct `DefId`.
#[derive(Debug, Clone, PartialEq)]
pub struct CarriedStructFieldDefault {
    pub name: String,
    pub ty: TypeId,
    pub sponte: bool,
    pub init: Option<ImportedFieldDefault>,
}

/// Owned, arena-independent representation of a producer struct field initializer.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportedFieldDefault {
    Empty {
        ty: Option<TypeId>,
    },
    Literal {
        value: ImportedFieldLiteral,
        ty: Option<TypeId>,
    },
    Unary {
        op: HirUnOp,
        operand: Box<Self>,
        ty: Option<TypeId>,
    },
    Binary {
        op: HirBinOp,
        lhs: Box<Self>,
        rhs: Box<Self>,
        ty: Option<TypeId>,
    },
    Array {
        elements: Vec<ImportedDefaultArrayElement>,
        ty: Option<TypeId>,
    },
    Tuple {
        elements: Vec<Self>,
        type_args: Option<Vec<TypeId>>,
        ty: Option<TypeId>,
    },
    FormatCall {
        template: String,
        args: Vec<Self>,
        ty: Option<TypeId>,
    },
    Widen {
        operand: Box<Self>,
        from: TypeId,
        to: TypeId,
        ty: Option<TypeId>,
    },
    Ascribe {
        source: Box<Self>,
        target: TypeId,
        entries: Option<Vec<ImportedDefaultObjectField>>,
        ty: Option<TypeId>,
    },
    Conversion {
        source: Box<Self>,
        target: ImportedDefaultConversionTarget,
        params: Vec<String>,
        recovery: Option<Box<Self>>,
        ty: Option<TypeId>,
    },
    Struct {
        target: ImportedStructDefaultTarget,
        fields: Vec<(String, Self)>,
        ty: Option<TypeId>,
    },
    EnumVariant {
        target: ImportedEnumVariantTarget,
        args: Vec<(Option<String>, Self)>,
        ty: Option<TypeId>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedDefaultArrayElement {
    Expr(ImportedFieldDefault),
    Spread(ImportedFieldDefault),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedDefaultObjectKey {
    Ident(String),
    String(String),
    Computed(ImportedFieldDefault),
    Spread(ImportedFieldDefault),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImportedDefaultObjectField {
    pub key: ImportedDefaultObjectKey,
    pub value: Option<ImportedFieldDefault>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedDefaultConversionTarget {
    Type(TypeId),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedStructDefaultTarget {
    Mapped(DefId),
    External {
        rust_path: String,
        omitted: Vec<CarriedStructFieldDefault>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedEnumVariantTarget {
    MappedVariant {
        variant_def: DefId,
    },
    MappedEnum {
        enum_def: DefId,
        variant_name: String,
    },
    External {
        rust_path: String,
        variant_name: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedFieldLiteral {
    Int(u64),
    BigInt(Box<str>),
    Infinity,
    NaN,
    Float(f64),
    FloatText {
        value: f64,
        text: String,
        atom: Option<radix_lexer::MathAtom>,
    },
    String(String),
    Ascii(String),
    Bytes(String),
    Regex {
        pattern: String,
        flags: Option<String>,
    },
    JsonValue(ImportedOwnedJsonValue),
    Bool(bool),
    Nil,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportedOwnedJsonValue {
    Object(Vec<(String, Self)>),
    Array(Vec<Self>),
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
}

/// Optional resolution context for nominals referenced inside a producer's field
/// defaults that are NOT in `nominal_defs` (e.g. `headers.Headers {}` inside
/// `norma:http/response.Response` when the consumer did not import `headers`).
#[derive(Default)]
pub struct ProducerExternalLookup<'a> {
    pub external_structs: FxHashMap<DefId, ExternalStructTarget<'a>>,
    pub external_enums: FxHashMap<DefId, String>,
    pub external_variants: FxHashMap<DefId, (String, String)>,
}

pub struct ExternalStructTarget<'a> {
    pub rust_path: String,
    pub hir: &'a HirStruct,
    pub types: &'a TypeTable,
    pub interner: &'a Interner,
    pub module_hir: &'a HirModule,
}

/// Record carried external struct/enum metadata from a producer's `LoadedProvider`
/// `nested` units or sibling units so defaults constructing unimported nested
/// structs (e.g. `headers.Headers {}` or `fs.Reader {}`) resolve cleanly.
pub(crate) fn build_producer_external_lookup_from_module<'a>(
    producer_hir: &'a HirModule,
    producer_interner: &'a Interner,
    producer_types: &'a TypeTable,
    producer_module_segments: Option<&[String]>,
    imported_type_paths: &FxHashMap<DefId, String>,
    imported_structs: Vec<(
        DefId,
        &'a HirStruct,
        &'a TypeTable,
        &'a Interner,
        &'a HirModule,
    )>,
    imported_enums: Vec<(DefId, Vec<(DefId, String)>)>,
) -> ProducerExternalLookup<'a> {
    let mut lookup = ProducerExternalLookup::default();
    if let Some(segments) = producer_module_segments {
        let prefix = if segments.is_empty() {
            "crate".to_owned()
        } else {
            format!("crate::{}", segments.join("::"))
        };
        for item in &producer_hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    let rust_path = format!(
                        "{prefix}::{}",
                        rust_ident(producer_interner.resolve(strukt.name))
                    );
                    lookup.external_structs.insert(
                        item.def_id,
                        ExternalStructTarget {
                            rust_path,
                            hir: strukt,
                            types: producer_types,
                            interner: producer_interner,
                            module_hir: producer_hir,
                        },
                    );
                }
                HirItemKind::Enum(enum_item) => {
                    let enum_path = format!(
                        "{prefix}::{}",
                        rust_ident(producer_interner.resolve(enum_item.name))
                    );
                    lookup.external_enums.insert(item.def_id, enum_path.clone());
                    for variant in &enum_item.variants {
                        let v_name =
                            rust_ident(producer_interner.resolve(variant.name)).into_owned();
                        lookup
                            .external_variants
                            .insert(variant.def_id, (enum_path.clone(), v_name));
                    }
                }
                _ => {}
            }
        }
    }
    for (def_id, strukt, types, interner, module_hir) in imported_structs {
        if let Some(rust_path) = imported_type_paths.get(&def_id) {
            lookup.external_structs.insert(
                def_id,
                ExternalStructTarget {
                    rust_path: rust_path.clone(),
                    hir: strukt,
                    types,
                    interner,
                    module_hir,
                },
            );
        }
    }
    for (enum_def, variants) in imported_enums {
        if let Some(enum_path) = imported_type_paths.get(&enum_def) {
            lookup.external_enums.insert(enum_def, enum_path.clone());
            for (variant_def, variant_name) in variants {
                lookup
                    .external_variants
                    .insert(variant_def, (enum_path.clone(), variant_name));
            }
        }
    }
    lookup
}

/// Collect `producer_variant_def -> consumer_variant_def` and
/// `producer_variant_def -> (consumer_enum_def, variant_name)` across
/// `consumer_resolver` and `producer_hir`.
pub(crate) fn collect_carried_variant_maps(
    producer_hir: &HirModule,
    producer_interner: &Interner,
    nominal_defs: &FxHashMap<DefId, DefId>,
    consumer_resolver: &ResolverSnapshot,
    consumer_interner: &Interner,
) -> (FxHashMap<DefId, DefId>, FxHashMap<DefId, (DefId, String)>) {
    let mut consumer_variants_by_enum: FxHashMap<DefId, FxHashMap<&str, DefId>> =
        FxHashMap::default();
    for (_, iface) in &consumer_resolver.file_interfaces {
        for (_, export) in &iface.exports {
            if let FileExportSnapshot::Enum {
                def_id, variants, ..
            } = export
            {
                let entry = consumer_variants_by_enum.entry(*def_id).or_default();
                for variant in variants {
                    entry.insert(consumer_interner.resolve(variant.name), variant.def_id);
                }
            }
        }
    }
    let mut variant_defs = FxHashMap::default();
    let mut enum_variants = FxHashMap::default();
    for item in &producer_hir.items {
        let HirItemKind::Enum(enum_item) = &item.kind else {
            continue;
        };
        let Some(&consumer_enum_def) = nominal_defs.get(&item.def_id) else {
            continue;
        };
        let consumer_variants = consumer_variants_by_enum.get(&consumer_enum_def);
        for variant in &enum_item.variants {
            let v_name = producer_interner.resolve(variant.name);
            enum_variants.insert(variant.def_id, (consumer_enum_def, v_name.to_owned()));
            if let Some(&consumer_variant_def) = consumer_variants.and_then(|map| map.get(v_name)) {
                variant_defs.insert(variant.def_id, consumer_variant_def);
            }
        }
    }
    (variant_defs, enum_variants)
}

/// Same variant map builder using `NamespaceImportLookup` (for package siblings).
pub(crate) fn collect_sibling_variant_maps(
    producer_hir: &HirModule,
    producer_interner: &Interner,
    nominal_defs: &FxHashMap<DefId, DefId>,
    resolver: &impl NamespaceImportLookup,
    binding: Symbol,
    consumer_interner: &Interner,
) -> (FxHashMap<DefId, DefId>, FxHashMap<DefId, (DefId, String)>) {
    let mut consumer_variants_by_enum: FxHashMap<DefId, FxHashMap<&str, DefId>> =
        FxHashMap::default();
    for variant in resolver.imported_file_enum_variants(binding) {
        consumer_variants_by_enum
            .entry(variant.enum_def)
            .or_default()
            .insert(consumer_interner.resolve(variant.name), variant.variant_def);
    }
    let mut variant_defs = FxHashMap::default();
    let mut enum_variants = FxHashMap::default();
    for item in &producer_hir.items {
        let HirItemKind::Enum(enum_item) = &item.kind else {
            continue;
        };
        let Some(&consumer_enum_def) = nominal_defs.get(&item.def_id) else {
            continue;
        };
        let consumer_variants = consumer_variants_by_enum.get(&consumer_enum_def);
        for variant in &enum_item.variants {
            let v_name = producer_interner.resolve(variant.name);
            enum_variants.insert(variant.def_id, (consumer_enum_def, v_name.to_owned()));
            if let Some(&consumer_variant_def) = consumer_variants.and_then(|map| map.get(v_name)) {
                variant_defs.insert(variant.def_id, consumer_variant_def);
            }
        }
    }
    (variant_defs, enum_variants)
}

/// Collect carried producer-side struct field defaults for every struct mapped in
/// `nominal_defs`, remapping types into `importer_types` and storing owned
/// default expressions independent of producer arenas.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_carried_struct_field_defaults(
    producer_hir: &HirModule,
    producer_interner: &Interner,
    producer_types: &TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    variant_defs: &FxHashMap<DefId, DefId>,
    enum_variants: &FxHashMap<DefId, (DefId, String)>,
    external: &ProducerExternalLookup<'_>,
    importer_types: &mut TypeTable,
    importer_interner: &Interner,
    out: &mut FxHashMap<DefId, Vec<CarriedStructFieldDefault>>,
) {
    let producer_consts = collect_producer_consts(producer_hir);
    let ctx = CaptureContext {
        producer_interner,
        producer_types,
        producer_consts: &producer_consts,
        nominal_defs,
        variant_defs,
        enum_variants,
        external,
        importer_interner,
    };
    for item in &producer_hir.items {
        let Some(&importer_def) = nominal_defs.get(&item.def_id) else {
            continue;
        };
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let mut defaults = Vec::new();
        for field in strukt.fields.iter().filter(|field| !field.is_static()) {
            if !field.sponte && field.init.is_none() {
                continue;
            }
            let ty = remap_type_id_with_nominal_defs(
                field.ty,
                producer_types,
                importer_types,
                nominal_defs,
                producer_interner,
                importer_interner,
            );
            let init = field
                .init
                .as_ref()
                .and_then(|expr| capture_field_default(&ctx, expr, importer_types, 0));
            defaults.push(CarriedStructFieldDefault {
                name: producer_interner.resolve(field.name).to_owned(),
                ty,
                sponte: field.sponte,
                init,
            });
        }
        if !defaults.is_empty() {
            out.entry(importer_def)
                .and_modify(|existing| merge_carried_defaults(existing, &defaults))
                .or_insert(defaults);
        }
    }
}

fn merge_carried_defaults(
    existing: &mut Vec<CarriedStructFieldDefault>,
    incoming: &[CarriedStructFieldDefault],
) {
    for candidate in incoming {
        if let Some(slot) = existing.iter_mut().find(|f| f.name == candidate.name) {
            if slot.init.is_none() && candidate.init.is_some() {
                slot.init = candidate.init.clone();
            }
            slot.sponte |= candidate.sponte;
        } else {
            existing.push(candidate.clone());
        }
    }
}

fn collect_producer_consts(hir: &HirModule) -> FxHashMap<DefId, &HirExpression> {
    let mut map = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Constant(konst) = &item.kind {
            map.insert(item.def_id, &konst.value);
        }
    }
    map
}

struct CaptureContext<'a> {
    producer_interner: &'a Interner,
    producer_types: &'a TypeTable,
    producer_consts: &'a FxHashMap<DefId, &'a HirExpression>,
    nominal_defs: &'a FxHashMap<DefId, DefId>,
    variant_defs: &'a FxHashMap<DefId, DefId>,
    enum_variants: &'a FxHashMap<DefId, (DefId, String)>,
    external: &'a ProducerExternalLookup<'a>,
    importer_interner: &'a Interner,
}

impl<'a> CaptureContext<'a> {
    fn remap_ty(&self, ty: TypeId, importer_types: &mut TypeTable) -> TypeId {
        remap_type_id_with_nominal_defs(
            ty,
            self.producer_types,
            importer_types,
            self.nominal_defs,
            self.producer_interner,
            self.importer_interner,
        )
    }
}

fn capture_field_default(
    ctx: &CaptureContext<'_>,
    expr: &HirExpression,
    importer_types: &mut TypeTable,
    depth: usize,
) -> Option<ImportedFieldDefault> {
    if depth > MAX_CONST_INLINE_DEPTH {
        return None;
    }
    let ty = expr.ty.map(|t| ctx.remap_ty(t, importer_types));
    match &expr.kind {
        HirExpressionKind::Empty => Some(ImportedFieldDefault::Empty { ty }),
        HirExpressionKind::Literal(lit) => Some(ImportedFieldDefault::Literal {
            value: capture_literal(lit, ctx.producer_interner)?,
            ty,
        }),
        HirExpressionKind::Unary(op, operand) => Some(ImportedFieldDefault::Unary {
            op: *op,
            operand: Box::new(capture_field_default(
                ctx,
                operand,
                importer_types,
                depth + 1,
            )?),
            ty,
        }),
        HirExpressionKind::Binary(op, lhs, rhs) => Some(ImportedFieldDefault::Binary {
            op: *op,
            lhs: Box::new(capture_field_default(ctx, lhs, importer_types, depth + 1)?),
            rhs: Box::new(capture_field_default(ctx, rhs, importer_types, depth + 1)?),
            ty,
        }),
        HirExpressionKind::Array(elements) => {
            let mut out = Vec::with_capacity(elements.len());
            for elem in elements {
                match elem {
                    HirArrayElement::Expr(inner) => out.push(ImportedDefaultArrayElement::Expr(
                        capture_field_default(ctx, inner, importer_types, depth + 1)?,
                    )),
                    HirArrayElement::Spread(inner) => {
                        out.push(ImportedDefaultArrayElement::Spread(capture_field_default(
                            ctx,
                            inner,
                            importer_types,
                            depth + 1,
                        )?))
                    }
                    HirArrayElement::Infer(_) => return None,
                }
            }
            Some(ImportedFieldDefault::Array { elements: out, ty })
        }
        HirExpressionKind::Tuple(elements, type_args) => {
            let mut out = Vec::with_capacity(elements.len());
            for elem in elements {
                out.push(capture_field_default(ctx, elem, importer_types, depth + 1)?);
            }
            let type_args = type_args.as_ref().map(|args| {
                args.iter()
                    .map(|arg| ctx.remap_ty(*arg, importer_types))
                    .collect()
            });
            Some(ImportedFieldDefault::Tuple {
                elements: out,
                type_args,
                ty,
            })
        }
        HirExpressionKind::FormatCall(template, args) => {
            let mut out = Vec::with_capacity(args.len());
            for arg in args {
                out.push(capture_field_default(ctx, arg, importer_types, depth + 1)?);
            }
            Some(ImportedFieldDefault::FormatCall {
                template: ctx.producer_interner.resolve(*template).to_owned(),
                args: out,
                ty,
            })
        }
        HirExpressionKind::Widen { operand, from, to } => Some(ImportedFieldDefault::Widen {
            operand: Box::new(capture_field_default(
                ctx,
                operand,
                importer_types,
                depth + 1,
            )?),
            from: ctx.remap_ty(*from, importer_types),
            to: ctx.remap_ty(*to, importer_types),
            ty,
        }),
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => capture_ascribe_default(
            ctx,
            source,
            *target,
            entries.as_deref(),
            ty,
            importer_types,
            depth,
        ),
        HirExpressionKind::Conversion {
            source,
            target,
            params,
            recovery,
            route: None,
            implicit: None,
        } => {
            let conv_target = match target {
                HirConversionTarget::Type(target_ty) => {
                    ImportedDefaultConversionTarget::Type(ctx.remap_ty(*target_ty, importer_types))
                }
            };
            let params = params
                .iter()
                .map(|p| ctx.producer_interner.resolve(*p).to_owned())
                .collect();
            let recovery = match recovery {
                Some(rec) => Some(Box::new(capture_field_default(
                    ctx,
                    rec,
                    importer_types,
                    depth + 1,
                )?)),
                None => None,
            };
            Some(ImportedFieldDefault::Conversion {
                source: Box::new(capture_field_default(
                    ctx,
                    source,
                    importer_types,
                    depth + 1,
                )?),
                target: conv_target,
                params,
                recovery,
                ty,
            })
        }
        HirExpressionKind::Struct(def_id, fields) => {
            capture_struct_default(ctx, *def_id, fields, ty, importer_types, depth)
        }
        HirExpressionKind::Path(def_id) => {
            if let Some(target) = capture_variant_target(ctx, *def_id) {
                return Some(ImportedFieldDefault::EnumVariant {
                    target,
                    args: Vec::new(),
                    ty,
                });
            }
            if let Some(konst_expr) = ctx.producer_consts.get(def_id) {
                return capture_field_default(ctx, konst_expr, importer_types, depth + 1);
            }
            None
        }
        HirExpressionKind::Field(base, member) => {
            let variant_name = ctx.producer_interner.resolve(*member);
            capture_enum_field_variant(ctx, base, variant_name, ty)
        }
        HirExpressionKind::Call(callee, _, args, None) => {
            capture_variant_call_default(ctx, callee, args, ty, importer_types, depth)
        }
        _ => None,
    }
}

fn capture_ascribe_default(
    ctx: &CaptureContext<'_>,
    source: &HirExpression,
    target: TypeId,
    entries: Option<&[HirObjectField]>,
    ty: Option<TypeId>,
    importer_types: &mut TypeTable,
    depth: usize,
) -> Option<ImportedFieldDefault> {
    if let Some(entries) = entries
        && !entries
            .iter()
            .any(|field| matches!(field.key, HirObjectKey::Spread(_)))
        && let Type::Struct(producer_struct_def) = ctx.producer_types.get(target)
        && !ctx.nominal_defs.contains_key(producer_struct_def)
    {
        let mut fields = Vec::new();
        for entry in entries {
            let (HirObjectKey::Ident(name) | HirObjectKey::String(name)) = &entry.key else {
                return None;
            };
            let Some(val) = &entry.value else {
                return None;
            };
            fields.push((
                ctx.producer_interner.resolve(*name).to_owned(),
                capture_field_default(ctx, val, importer_types, depth + 1)?,
            ));
        }
        return capture_external_struct_from_fields(
            ctx,
            *producer_struct_def,
            fields,
            ty,
            importer_types,
            depth,
        );
    }
    let remapped_target = ctx.remap_ty(target, importer_types);
    let captured_entries = match entries {
        Some(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for entry in entries {
                let key = match &entry.key {
                    HirObjectKey::Ident(sym) => ImportedDefaultObjectKey::Ident(
                        ctx.producer_interner.resolve(*sym).to_owned(),
                    ),
                    HirObjectKey::String(sym) => ImportedDefaultObjectKey::String(
                        ctx.producer_interner.resolve(*sym).to_owned(),
                    ),
                    HirObjectKey::Computed(inner) => ImportedDefaultObjectKey::Computed(
                        capture_field_default(ctx, inner, importer_types, depth + 1)?,
                    ),
                    HirObjectKey::Spread(inner) => ImportedDefaultObjectKey::Spread(
                        capture_field_default(ctx, inner, importer_types, depth + 1)?,
                    ),
                };
                let value = match &entry.value {
                    Some(val) => Some(capture_field_default(ctx, val, importer_types, depth + 1)?),
                    None => None,
                };
                out.push(ImportedDefaultObjectField { key, value });
            }
            Some(out)
        }
        None => None,
    };
    Some(ImportedFieldDefault::Ascribe {
        source: Box::new(capture_field_default(
            ctx,
            source,
            importer_types,
            depth + 1,
        )?),
        target: remapped_target,
        entries: captured_entries,
        ty,
    })
}

fn capture_struct_default(
    ctx: &CaptureContext<'_>,
    producer_struct_def: DefId,
    fields: &[(Symbol, HirExpression)],
    ty: Option<TypeId>,
    importer_types: &mut TypeTable,
    depth: usize,
) -> Option<ImportedFieldDefault> {
    let mut captured_fields = Vec::with_capacity(fields.len());
    for (name, val) in fields {
        captured_fields.push((
            ctx.producer_interner.resolve(*name).to_owned(),
            capture_field_default(ctx, val, importer_types, depth + 1)?,
        ));
    }
    if let Some(&consumer_def) = ctx.nominal_defs.get(&producer_struct_def) {
        return Some(ImportedFieldDefault::Struct {
            target: ImportedStructDefaultTarget::Mapped(consumer_def),
            fields: captured_fields,
            ty,
        });
    }
    capture_external_struct_from_fields(
        ctx,
        producer_struct_def,
        captured_fields,
        ty,
        importer_types,
        depth,
    )
}

fn capture_external_struct_from_fields(
    ctx: &CaptureContext<'_>,
    producer_struct_def: DefId,
    fields: Vec<(String, ImportedFieldDefault)>,
    ty: Option<TypeId>,
    importer_types: &mut TypeTable,
    depth: usize,
) -> Option<ImportedFieldDefault> {
    let target = ctx.external.external_structs.get(&producer_struct_def)?;
    let provided: FxHashSet<&str> = fields.iter().map(|(name, _)| name.as_str()).collect();
    let ext_consts = collect_producer_consts(target.module_hir);
    let ext_ctx = CaptureContext {
        producer_interner: target.interner,
        producer_types: target.types,
        producer_consts: &ext_consts,
        nominal_defs: ctx.nominal_defs,
        variant_defs: ctx.variant_defs,
        enum_variants: ctx.enum_variants,
        external: ctx.external,
        importer_interner: ctx.importer_interner,
    };
    let mut omitted = Vec::new();
    for field in target.hir.fields.iter().filter(|field| !field.is_static()) {
        let name = target.interner.resolve(field.name);
        if provided.contains(name) || (!field.sponte && field.init.is_none()) {
            continue;
        }
        let field_ty = ext_ctx.remap_ty(field.ty, importer_types);
        let init = field
            .init
            .as_ref()
            .and_then(|expr| capture_field_default(&ext_ctx, expr, importer_types, depth + 1));
        omitted.push(CarriedStructFieldDefault {
            name: name.to_owned(),
            ty: field_ty,
            sponte: field.sponte,
            init,
        });
    }
    Some(ImportedFieldDefault::Struct {
        target: ImportedStructDefaultTarget::External {
            rust_path: target.rust_path.clone(),
            omitted,
        },
        fields,
        ty,
    })
}

fn capture_variant_target(
    ctx: &CaptureContext<'_>,
    producer_variant_def: DefId,
) -> Option<ImportedEnumVariantTarget> {
    if let Some(&variant_def) = ctx.variant_defs.get(&producer_variant_def) {
        return Some(ImportedEnumVariantTarget::MappedVariant { variant_def });
    }
    if let Some((enum_def, variant_name)) = ctx.enum_variants.get(&producer_variant_def) {
        return Some(ImportedEnumVariantTarget::MappedEnum {
            enum_def: *enum_def,
            variant_name: variant_name.clone(),
        });
    }
    if let Some((rust_path, variant_name)) =
        ctx.external.external_variants.get(&producer_variant_def)
    {
        return Some(ImportedEnumVariantTarget::External {
            rust_path: rust_path.clone(),
            variant_name: variant_name.clone(),
        });
    }
    None
}

fn capture_enum_field_variant(
    ctx: &CaptureContext<'_>,
    base: &HirExpression,
    variant_name: &str,
    ty: Option<TypeId>,
) -> Option<ImportedFieldDefault> {
    let HirExpressionKind::Path(enum_def) = base.kind else {
        return None;
    };
    if let Some(&consumer_enum_def) = ctx.nominal_defs.get(&enum_def) {
        return Some(ImportedFieldDefault::EnumVariant {
            target: ImportedEnumVariantTarget::MappedEnum {
                enum_def: consumer_enum_def,
                variant_name: variant_name.to_owned(),
            },
            args: Vec::new(),
            ty,
        });
    }
    if let Some(rust_path) = ctx.external.external_enums.get(&enum_def) {
        return Some(ImportedFieldDefault::EnumVariant {
            target: ImportedEnumVariantTarget::External {
                rust_path: rust_path.clone(),
                variant_name: variant_name.to_owned(),
            },
            args: Vec::new(),
            ty,
        });
    }
    None
}

fn capture_variant_call_default(
    ctx: &CaptureContext<'_>,
    callee: &HirExpression,
    args: &[radix_hir::HirCallArg],
    ty: Option<TypeId>,
    importer_types: &mut TypeTable,
    depth: usize,
) -> Option<ImportedFieldDefault> {
    let HirExpressionKind::Path(variant_def) = callee.kind else {
        return None;
    };
    let target = capture_variant_target(ctx, variant_def)?;
    let mut captured_args = Vec::with_capacity(args.len());
    for arg in args {
        let name = arg
            .name
            .map(|sym| ctx.producer_interner.resolve(sym).to_owned());
        captured_args.push((
            name,
            capture_field_default(ctx, &arg.expr, importer_types, depth + 1)?,
        ));
    }
    Some(ImportedFieldDefault::EnumVariant {
        target,
        args: captured_args,
        ty,
    })
}

fn capture_literal(lit: &HirLiteral, interner: &Interner) -> Option<ImportedFieldLiteral> {
    Some(match lit {
        HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
            ImportedFieldLiteral::Int(*value)
        }
        HirLiteral::BigInt(digits) => ImportedFieldLiteral::BigInt(digits.clone()),
        HirLiteral::Infinity => ImportedFieldLiteral::Infinity,
        HirLiteral::NaN => ImportedFieldLiteral::NaN,
        HirLiteral::Float(value) => ImportedFieldLiteral::Float(*value),
        HirLiteral::FloatText { value, text, atom } => ImportedFieldLiteral::FloatText {
            value: *value,
            text: interner.resolve(*text).to_owned(),
            atom: *atom,
        },
        HirLiteral::String(sym) => ImportedFieldLiteral::String(
            radix_lexer::string_literal::decode_textus_literal(interner.resolve(*sym)),
        ),
        HirLiteral::Ascii(sym) => {
            let raw = interner.resolve(*sym);
            let decoded = radix_lexer::ascii_literal::decode_ascii_literal(raw).ok()?;
            ImportedFieldLiteral::Ascii(decoded)
        }
        HirLiteral::Bytes(sym) => ImportedFieldLiteral::Bytes(interner.resolve(*sym).to_owned()),
        HirLiteral::Regex(pattern, flags) => ImportedFieldLiteral::Regex {
            pattern: interner.resolve(*pattern).to_owned(),
            flags: flags.map(|f| interner.resolve(f).to_owned()),
        },
        HirLiteral::JsonValue(value) => {
            ImportedFieldLiteral::JsonValue(capture_json_value(value, interner))
        }
        HirLiteral::Bool(value) => ImportedFieldLiteral::Bool(*value),
        HirLiteral::Nil => ImportedFieldLiteral::Nil,
    })
}

fn capture_json_value(value: &JsonValue, interner: &Interner) -> ImportedOwnedJsonValue {
    match value {
        JsonValue::Object(members) => ImportedOwnedJsonValue::Object(
            members
                .iter()
                .map(|m| {
                    (
                        interner.resolve(m.key).to_owned(),
                        capture_json_value(&m.value, interner),
                    )
                })
                .collect(),
        ),
        JsonValue::Array(items) => ImportedOwnedJsonValue::Array(
            items
                .iter()
                .map(|item| capture_json_value(item, interner))
                .collect(),
        ),
        JsonValue::String(sym) => ImportedOwnedJsonValue::String(interner.resolve(*sym).to_owned()),
        JsonValue::Int(n) => ImportedOwnedJsonValue::Int(*n),
        JsonValue::Float(n) => ImportedOwnedJsonValue::Float(*n),
        JsonValue::Bool(b) => ImportedOwnedJsonValue::Bool(*b),
        JsonValue::Null => ImportedOwnedJsonValue::Null,
    }
}

impl ImportedFieldDefault {
    /// Convert back to an importer-arena `HirExpression` whenever every embedded
    /// symbol already exists in `interner` and every struct/variant target is
    /// mapped to an importer-local `DefId`.
    pub(crate) fn to_hir_expression(&self, interner: &Interner) -> Option<HirExpression> {
        let mk = |kind: HirExpressionKind, ty: Option<TypeId>| HirExpression {
            id: HirId(0),
            kind,
            ty,
            span: Span::default(),
        };
        match self {
            Self::Empty { ty } => Some(mk(HirExpressionKind::Empty, *ty)),
            Self::Literal { value, ty } => {
                let lit = match value {
                    ImportedFieldLiteral::Int(v) => HirLiteral::Int(*v),
                    ImportedFieldLiteral::BigInt(digits) => HirLiteral::BigInt(digits.clone()),
                    ImportedFieldLiteral::Infinity => HirLiteral::Infinity,
                    ImportedFieldLiteral::NaN => HirLiteral::NaN,
                    ImportedFieldLiteral::Float(v) => HirLiteral::Float(*v),
                    ImportedFieldLiteral::FloatText { value, text, atom } => {
                        HirLiteral::FloatText {
                            value: *value,
                            text: interner.lookup(text)?,
                            atom: *atom,
                        }
                    }
                    ImportedFieldLiteral::Bool(b) => HirLiteral::Bool(*b),
                    ImportedFieldLiteral::Nil => HirLiteral::Nil,
                    // String/Ascii/Bytes/Regex/JsonValue carry decoded/owned text or symbols
                    // that may not appear in `interner`, so let the owned emitter render them.
                    ImportedFieldLiteral::String(_)
                    | ImportedFieldLiteral::Ascii(_)
                    | ImportedFieldLiteral::Bytes(_)
                    | ImportedFieldLiteral::Regex { .. }
                    | ImportedFieldLiteral::JsonValue(_) => return None,
                };
                Some(mk(HirExpressionKind::Literal(lit), *ty))
            }
            Self::Unary { op, operand, ty } => Some(mk(
                HirExpressionKind::Unary(*op, Box::new(operand.to_hir_expression(interner)?)),
                *ty,
            )),
            Self::Binary { op, lhs, rhs, ty } => Some(mk(
                HirExpressionKind::Binary(
                    *op,
                    Box::new(lhs.to_hir_expression(interner)?),
                    Box::new(rhs.to_hir_expression(interner)?),
                ),
                *ty,
            )),
            Self::Array { elements, ty } => {
                let mut out = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        ImportedDefaultArrayElement::Expr(inner) => {
                            out.push(HirArrayElement::Expr(inner.to_hir_expression(interner)?));
                        }
                        ImportedDefaultArrayElement::Spread(inner) => {
                            out.push(HirArrayElement::Spread(inner.to_hir_expression(interner)?));
                        }
                    }
                }
                Some(mk(HirExpressionKind::Array(out), *ty))
            }
            Self::Tuple {
                elements,
                type_args,
                ty,
            } => {
                let mut out = Vec::with_capacity(elements.len());
                for elem in elements {
                    out.push(elem.to_hir_expression(interner)?);
                }
                Some(mk(HirExpressionKind::Tuple(out, type_args.clone()), *ty))
            }
            Self::Widen {
                operand,
                from,
                to,
                ty,
            } => Some(mk(
                HirExpressionKind::Widen {
                    operand: Box::new(operand.to_hir_expression(interner)?),
                    from: *from,
                    to: *to,
                },
                *ty,
            )),
            _ => None,
        }
    }
}

/// Build an `ExternalStructTarget` map for a `LoadedProvider`'s own items and
/// `nested` providers, given the Rust module path mapping for `nested` keys.
pub(crate) fn collect_provider_external_structs<'a>(
    provider_hir: &'a HirModule,
    provider_interner: &'a Interner,
    provider_types: &'a TypeTable,
    provider_resolver: &'a ResolverSnapshot,
    nested: &'a BTreeMap<String, radix_hir_fhir::loaded::LoadedProviderEntry>,
    provider_segments: Option<&[String]>,
    nested_mount_segments: &dyn Fn(&str, &HirModule, &Interner) -> Option<Vec<String>>,
) -> ProducerExternalLookup<'a> {
    let mut imported_type_paths: FxHashMap<DefId, String> = FxHashMap::default();
    let mut imported_structs = Vec::new();
    let mut imported_enums = Vec::new();

    for (nested_key, entry) in nested {
        let radix_hir_fhir::loaded::LoadedProviderEntry::Unit(nested_unit) = entry else {
            continue;
        };
        let Some(segments) = nested_mount_segments(nested_key, provider_hir, provider_interner)
        else {
            continue;
        };
        let Some((_, iface)) = find_matching_interface(provider_resolver, nested_key) else {
            continue;
        };
        let prefix = if segments.is_empty() {
            "crate".to_owned()
        } else {
            format!("crate::{}", segments.join("::"))
        };
        let mut by_name: FxHashMap<&str, &HirStruct> = FxHashMap::default();
        let mut enum_by_name: FxHashMap<&str, &radix_hir::HirEnum> = FxHashMap::default();
        for item in &nested_unit.artifact.hir.items {
            match &item.kind {
                HirItemKind::Struct(s) => {
                    by_name.insert(nested_unit.interner.resolve(s.name), s);
                }
                HirItemKind::Enum(e) => {
                    enum_by_name.insert(nested_unit.interner.resolve(e.name), e);
                }
                _ => {}
            }
        }
        for (member, export) in &iface.exports {
            let canonical = canonical_export_name(iface, *member);
            let name = provider_interner.resolve(canonical);
            match export {
                FileExportSnapshot::Struct { def_id, .. } => {
                    if let Some(strukt) = by_name.get(name) {
                        imported_type_paths
                            .insert(*def_id, format!("{prefix}::{}", rust_ident(name)));
                        imported_structs.push((
                            *def_id,
                            *strukt,
                            &nested_unit.types,
                            &nested_unit.interner,
                            &nested_unit.artifact.hir,
                        ));
                    }
                }
                FileExportSnapshot::Enum {
                    def_id, variants, ..
                } => {
                    let enum_path = format!("{prefix}::{}", rust_ident(name));
                    imported_type_paths.insert(*def_id, enum_path);
                    let mut mapped_variants = Vec::new();
                    for v in variants {
                        mapped_variants.push((
                            v.def_id,
                            rust_ident(provider_interner.resolve(v.name)).into_owned(),
                        ));
                    }
                    imported_enums.push((*def_id, mapped_variants));
                }
                _ => {}
            }
        }
    }

    build_producer_external_lookup_from_module(
        provider_hir,
        provider_interner,
        provider_types,
        provider_segments,
        &imported_type_paths,
        imported_structs,
        imported_enums,
    )
}

fn find_matching_interface<'a>(
    resolver: &'a ResolverSnapshot,
    nested_key: &str,
) -> Option<(Symbol, &'a FileInterfaceSnapshot)> {
    let (owner, rest) = nested_key.split_once(':')?;
    let owner = if owner == "faber" { "norma" } else { owner };
    let path: Vec<&str> = rest.split([':', '/']).filter(|p| !p.is_empty()).collect();
    resolver.file_interfaces.iter().find_map(|(sym, iface)| {
        let identity = iface.identity.as_ref()?;
        let iface_owner = match (&*identity.provider, &identity.package) {
            ("package", Some(pkg)) => pkg.as_str(),
            (p, None) if p != "package" => {
                if p == "faber" {
                    "norma"
                } else {
                    p
                }
            }
            _ => return None,
        };
        let matches_path = identity
            .module_path
            .iter()
            .map(String::as_str)
            .eq(path.iter().copied());
        (iface_owner == owner && matches_path).then_some((*sym, iface))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_sibling_struct_defaults(
    sibling: &crate::import_params::SiblingModuleExports<'_>,
    nominal_defs: &FxHashMap<DefId, DefId>,
    resolver: &impl NamespaceImportLookup,
    binding: Symbol,
    entry_types: &mut TypeTable,
    entry_interner: &Interner,
    out: &mut FxHashMap<DefId, Vec<CarriedStructFieldDefault>>,
) {
    let (variant_defs, enum_variants) = collect_sibling_variant_maps(
        sibling.hir,
        sibling.interner,
        nominal_defs,
        resolver,
        binding,
        entry_interner,
    );
    let external = build_producer_external_lookup_from_module(
        sibling.hir,
        sibling.interner,
        sibling.types,
        Some(&sibling.module_path),
        &FxHashMap::default(),
        Vec::new(),
        Vec::new(),
    );
    collect_carried_struct_field_defaults(
        sibling.hir,
        sibling.interner,
        sibling.types,
        nominal_defs,
        &variant_defs,
        &enum_variants,
        &external,
        entry_types,
        entry_interner,
        out,
    );
}
