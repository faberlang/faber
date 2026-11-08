//! In-memory integrity checks for decoded analyzed-HIR snapshots, before live reconstruction.
//!
//! The postcard unit decoder and the `MessagePack` codecs supply a borrowed [`HirArtifact`]
//! plus its type/interner lengths after wire-header checks and payload deserialization. This
//! module checks HIR, type/index snapshots, resolver exports, semantic side tables, carried
//! providers, and selected presentation records together. Byte decoding, schema/shape
//! compatibility, source identity, package linkage, and reconstruction into live analyzed
//! state belong to the codecs and driver, not this walk.
//!
//! On entry, every table must accompany the HIR and arenas that gave its IDs meaning; the
//! caller-supplied lengths must be the artifact's actual lengths. Dense `Symbol`, `TypeId`,
//! and `IndexId` references use bounds. Sparse `DefId` and `HirId` references use collected
//! membership sets, with separate rules for builtin and synthesized companion definitions.
//! Presentation anchors have their own namespace. Provider HIR, types, extents, and symbols
//! are checked in fresh provider-local contexts, not in the consumer's arenas.
//!
//! Registries precede reference checks so declarations need not precede uses. Duplicate
//! interner strings and cycles along alias/reference/applied-base chains are refused before
//! authored type forms are matched to their semantic witnesses. Selected keyed side tables
//! also enforce uniqueness and cross-row requirements so reconstruction cannot discard facts.
//!
//! Validation allocates local registries without mutating the artifact, reading files,
//! launching processes, or emitting diagnostics. The first detected violation returns
//! [`HirArtifactError`]; codecs propagate or wrap it rather than returning that artifact.
//! A carried provider's `Failed` marker is retained data, not itself an integrity error.
//! Success returns only `()`, not a durable proof token or a repeat of semantic analysis.
//! It does not establish complete field coverage, definition uniqueness, target eligibility,
//! or general graph acyclicity. Optional expression types may remain absent and HIR recovery
//! expressions are accepted. Recursive walks have no depth/resource limit.
//!
//! After codec acceptance, `radix-module/src/hir/artifact.rs` rebuilds analyzed state for HIR
//! consumers or subsequent HIR-to-MIR lowering, each of which still applies its own admission
//! checks. A wire-field change needs review of both registry collection and validation here.

use crate::artifact::HirArtifact;
use crate::error::HirArtifactError;
use handroll::{FxHashMap, FxHashSet};

// ---------------------------------------------------------------------------
// Authored type-site inventory and form validation
// ---------------------------------------------------------------------------

/// Record the first semantic witness for an owner/slot pair.
///
/// Collection is an inventory, not a uniqueness check: repeated insertions keep
/// the existing type. Duplicate authored records are rejected separately. In
/// particular, several type-test patterns in one expression can map to one slot;
/// the inventory retains the first witness rather than representing each pattern.
fn register_type_site(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId>,
    owner: radix_hir::HirOwnerRef,
    slot: radix_hir::HirTypeSlot,
    ty: radix_types::TypeId,
) {
    sites
        .entry(radix_hir::HirTypeSite { owner, slot })
        .or_insert(ty);
}

/// Inventory value-parameter, CLI-parameter, and optional result slots.
///
/// Parameters own their slots by `DefId`; return/error slots use the callable's
/// definition. A missing HIR result type creates no corresponding site. This
/// helper serves functions and struct methods; interface signatures are inventoried
/// separately and contribute parameter slots only.
// Slot ordinals use a u32 wire namespace. The casts assume each child list
// fits that namespace; collection does not enforce a separate length limit.
#[allow(clippy::cast_possible_truncation)]
fn register_function_type_sites(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId>,
    owner: radix_types::DefId,
    function: &radix_hir::HirFunction,
) {
    for (ordinal, param) in function.params.iter().enumerate() {
        register_type_site(
            sites,
            radix_hir::HirOwnerRef::Def(param.def_id),
            radix_hir::HirTypeSlot::Parameter(ordinal as u32),
            param.ty,
        );
    }
    if let Some(param) = &function.cli_args {
        register_type_site(
            sites,
            radix_hir::HirOwnerRef::Def(param.def_id),
            radix_hir::HirTypeSlot::Parameter(function.params.len() as u32),
            param.ty,
        );
    }
    if let Some(ty) = function.ret_ty {
        register_type_site(
            sites,
            radix_hir::HirOwnerRef::Def(owner),
            radix_hir::HirTypeSlot::Return,
            ty,
        );
    }
    if let Some(ty) = function.err_ty {
        register_type_site(
            sites,
            radix_hir::HirOwnerRef::Def(owner),
            radix_hir::HirTypeSlot::Error,
            ty,
        );
    }
}

/// Inventory only type-valued annotation fields, using their type-field ordinal.
///
/// Non-type fields do not advance that ordinal; the annotation ordinal still
/// counts every annotation. These keys must match the presentation producer.
#[allow(clippy::cast_possible_truncation)]
fn register_annotation_type_sites(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId>,
    owner: &radix_hir::HirOwnerRef,
    annotations: &[radix_hir::HirAnnotation],
) {
    for (annotation, ann) in annotations.iter().enumerate() {
        let mut type_field = 0;
        for value in &ann.fields {
            if let radix_hir::HirAnnotationValue::Type(ty) = &value.value {
                register_type_site(
                    sites,
                    owner.clone(),
                    radix_hir::HirTypeSlot::AnnotationField {
                        annotation: annotation as u32,
                        field: type_field,
                    },
                    *ty,
                );
                type_field += 1;
            }
        }
    }
}

/// Rebuild the checkable authored-type slots from normalized HIR.
///
/// Some source constructs share a semantic carrier, so the inventory can expose
/// multiple slots for one witness. It does not infer missing authored records.
/// Its owner/slot conventions must agree with `TypeSiteRegistry` in
/// `radix-module/src/hir/presentation_witness.rs`, which normalizes witnesses
/// before serialization; this collector checks that result without rewriting it.
struct TypeSiteCollector {
    /// First witness recorded for each semantic owner and authored slot.
    sites: FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId>,
    /// Enclosing expression used to own pattern type slots; `None` outside expressions.
    current_expr: Option<radix_hir::HirId>,
    /// Sidecar IDs that retain ascription slots after constructor rewriting.
    inferred_constructor_ids: FxHashSet<radix_hir::HirId>,
}

impl TypeSiteCollector {
    /// Start with no sites, no enclosing expression, and no rewritten constructors.
    fn new() -> Self {
        Self {
            sites: FxHashMap::default(),
            current_expr: None,
            inferred_constructor_ids: FxHashSet::default(),
        }
    }
}

impl radix_hir::visit::HirVisitor for TypeSiteCollector {
    /// Register declaration/field slots before descending into their expression children.
    // Ordinal casts assume the child lists fit the u32 slot namespace.
    #[allow(clippy::cast_possible_truncation)]
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        let owner = radix_hir::HirOwnerRef::Def(item.def_id);
        register_annotation_type_sites(&mut self.sites, &owner, &item.annotations);
        match &item.kind {
            radix_hir::HirItemKind::Function(function) => {
                register_function_type_sites(&mut self.sites, item.def_id, function);
            }
            radix_hir::HirItemKind::Struct(strukt) => {
                for (ordinal, field) in strukt.fields.iter().enumerate() {
                    register_type_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(ordinal as u32),
                        field.ty,
                    );
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(field.def_id),
                        radix_hir::HirTypeSlot::Declared,
                        field.ty,
                    );
                    register_annotation_type_sites(
                        &mut self.sites,
                        &radix_hir::HirOwnerRef::Def(field.def_id),
                        &field.annotations,
                    );
                }
            }
            radix_hir::HirItemKind::Enum(enum_item) => {
                for (ordinal, field) in enum_item.commune_fields.iter().enumerate() {
                    register_type_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(ordinal as u32),
                        field.ty,
                    );
                }
                for variant in &enum_item.variants {
                    for (ordinal, field) in variant.fields.iter().enumerate() {
                        register_type_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(variant.def_id),
                            radix_hir::HirTypeSlot::Field(ordinal as u32),
                            field.ty,
                        );
                    }
                }
            }
            radix_hir::HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    for (ordinal, param) in method.params.iter().enumerate() {
                        register_type_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(param.def_id),
                            radix_hir::HirTypeSlot::Parameter(ordinal as u32),
                            param.ty,
                        );
                    }
                }
            }
            radix_hir::HirItemKind::TypeAlias(alias) => {
                register_type_site(
                    &mut self.sites,
                    owner.clone(),
                    radix_hir::HirTypeSlot::AliasBody,
                    alias.ty,
                );
            }
            radix_hir::HirItemKind::Schema(schema) => {
                for (ordinal, column) in schema.columns.iter().enumerate() {
                    register_type_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(ordinal as u32),
                        column.ty,
                    );
                }
            }
            radix_hir::HirItemKind::Constant(constant) => {
                if let Some(ty) = constant.ty {
                    register_type_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Declared,
                        ty,
                    );
                }
            }
            radix_hir::HirItemKind::Import(_) => {}
        }
        radix_hir::visit::walk_item(self, item);
    }

    /// Methods use their own definition, not the containing struct, for callable slots.
    fn visit_method(&mut self, method: &radix_hir::HirMethod) {
        register_function_type_sites(&mut self.sites, method.def_id, &method.func);
        register_annotation_type_sites(
            &mut self.sites,
            &radix_hir::HirOwnerRef::Def(method.def_id),
            &method.annotations,
        );
        radix_hir::visit::walk_method(self, method);
    }

    /// A local contributes a declared slot only when its optional type is present.
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local.ty {
            register_type_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Def(local.def_id),
                radix_hir::HirTypeSlot::Declared,
                ty,
            );
        }
        radix_hir::visit::walk_local(self, local);
    }

    /// Inventory expression-specific slots while preserving the enclosing-pattern owner.
    // Ordinal casts assume the child lists fit the u32 slot namespace.
    #[allow(clippy::cast_possible_truncation)]
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        let previous = self.current_expr.replace(expr.id);
        match &expr.kind {
            radix_hir::HirExpressionKind::Verte { target, .. } => {
                register_type_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::AscriptionTarget,
                    *target,
                );
                register_type_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::TypedZero,
                    *target,
                );
                // Finge casts currently lower to the same `Verte` carrier as
                // static ascription; the wire has no discriminator to tell
                // those two source slots apart, so both are checkable sites.
                register_type_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::ConversionTarget,
                    *target,
                );
            }
            radix_hir::HirExpressionKind::Conversio {
                target: radix_hir::HirConversioTarget::Type(ty),
                ..
            } => {
                register_type_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::ConversionTarget,
                    *ty,
                );
                // An inferred constructor rewritten to a set-cell conversion
                // keeps the literal's node id and the lowering's authored `_`
                // record at the ascription slot. Register that site so the
                // presentation record is recognized here the same way the
                // serialize registry keeps it on write.
                if self.inferred_constructor_ids.contains(&expr.id) {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::AscriptionTarget,
                        *ty,
                    );
                }
            }
            radix_hir::HirExpressionKind::TypeCheck { ty, .. } => register_type_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Hir(expr.id),
                radix_hir::HirTypeSlot::TypeCheckTarget,
                *ty,
            ),
            radix_hir::HirExpressionKind::Tuple(_, Some(type_args)) => {
                for (ordinal, ty) in type_args.iter().enumerate() {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::TupleTypeArgument(ordinal as u32),
                        *ty,
                    );
                }
            }
            radix_hir::HirExpressionKind::Clausura(params, ret, err, _) => {
                for (ordinal, param) in params.iter().enumerate() {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(param.def_id),
                        radix_hir::HirTypeSlot::ClosureParameter(ordinal as u32),
                        param.ty,
                    );
                }
                if let Some(ty) = ret {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::Return,
                        *ty,
                    );
                }
                if let Some(ty) = err {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::Error,
                        *ty,
                    );
                }
            }
            radix_hir::HirExpressionKind::MethodCall(receiver, ..)
                if matches!(receiver.kind, radix_hir::HirExpressionKind::Vacua) =>
            {
                // A tensor typed zero `Type {}` lowers to a `crea` call on a
                // `vacua` receiver pre-typed with the claimed tensor type.
                if let Some(ty) = receiver.ty {
                    register_type_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::TypedZero,
                        ty,
                    );
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
        // A child expression must not become the owner of the parent's later patterns.
        self.current_expr = previous;
    }

    /// Type-test patterns share their enclosing expression's single pattern-type slot.
    fn visit_pattern(&mut self, pattern: &radix_hir::HirPattern) {
        if let (Some(owner), radix_hir::HirPattern::TypeTest { ty, .. }) =
            (self.current_expr, pattern)
        {
            register_type_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Hir(owner),
                radix_hir::HirTypeSlot::PatternType,
                *ty,
            );
        }
        radix_hir::visit::walk_pattern(self, pattern);
    }
}

/// Combine visited HIR sites with typed discard-binding records from presentation.
///
/// Inferred-constructor IDs affect which rewritten expression slots exist.
/// Discards without a type contribute no site; this inventory is later checked
/// against the owner registry when an authored type record uses a slot.
fn collect_type_site_registry(
    artifact: &HirArtifact,
) -> FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId> {
    let mut collector = TypeSiteCollector::new();
    collector.inferred_constructor_ids.extend(
        artifact
            .presentation
            .inferred_constructor_ids
            .iter()
            .copied(),
    );
    radix_hir::visit::walk_program(&mut collector, &artifact.hir);
    for discard in &artifact.presentation.discard_binding_stmts {
        if let Some(ty) = discard.ty {
            register_type_site(
                &mut collector.sites,
                radix_hir::HirOwnerRef::Hir(discard.expr_id),
                radix_hir::HirTypeSlot::DiscardBinding,
                ty,
            );
        }
    }
    collector.sites
}

/// Identify local and imported definitions eligible for a `Named` type-form head.
///
/// Functions and exports lacking a nominal definition are not named type heads.
/// This is narrower than ordinary definition membership.
fn collect_named_type_defs(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut defs = FxHashSet::default();
    for item in &artifact.hir.items {
        if matches!(
            &item.kind,
            radix_hir::HirItemKind::Struct(_)
                | radix_hir::HirItemKind::Enum(_)
                | radix_hir::HirItemKind::Interface(_)
                | radix_hir::HirItemKind::TypeAlias(_)
        ) {
            defs.insert(item.def_id);
        }
    }
    for (_, interface) in &artifact.resolver.file_interfaces {
        for (_, export) in &interface.exports {
            match export {
                crate::artifact::FileExportSnapshot::Struct { def_id, .. }
                | crate::artifact::FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } => {
                    defs.insert(*def_id);
                }
                crate::artifact::FileExportSnapshot::Enum { def_id, .. } => {
                    defs.insert(*def_id);
                }
                crate::artifact::FileExportSnapshot::Function(_)
                | crate::artifact::FileExportSnapshot::Type { def_id: None, .. } => {}
            }
        }
    }
    defs
}

/// Every typus parameter each type-alias item declares, keyed by the item's
/// `DefId`.
///
/// A generic alias body is parametric in its declared typus parameters only:
/// `magnitudo` size parameters are compile-time facts that never appear as a
/// `Type::Param` in the recorded body, so collecting them would invite
/// bindings no structural match can consume. Nongeneric and size-only aliases
/// retain an empty vector so the named-form fallback can distinguish them from
/// aliases with typus parameters. Imported alias declarations are not inventoried.
fn collect_generic_alias_params(
    artifact: &HirArtifact,
) -> FxHashMap<radix_types::DefId, Vec<radix_lexer::Symbol>> {
    let mut params = FxHashMap::default();
    for item in &artifact.hir.items {
        if let radix_hir::HirItemKind::TypeAlias(alias) = &item.kind {
            params.insert(
                item.def_id,
                alias
                    .type_params
                    .iter()
                    .filter(|param| param.is_typus())
                    .map(|param| param.name)
                    .collect(),
            );
        }
    }
    params
}

/// Generic defaults declared by local named types, in the same order as their applied arguments.
/// Imported declarations have no local HIR parameter inventory and therefore cannot authorize
/// omission of an argument on their own.
fn collect_named_type_defaults(
    artifact: &HirArtifact,
) -> FxHashMap<radix_types::DefId, Vec<Option<radix_types::SemanticGenericParamDefault>>> {
    let mut defaults = FxHashMap::default();
    for item in &artifact.hir.items {
        let params = match &item.kind {
            radix_hir::HirItemKind::Struct(strukt) => &strukt.type_params,
            radix_hir::HirItemKind::Enum(enumeration) => &enumeration.type_params,
            radix_hir::HirItemKind::Interface(interface) => &interface.type_params,
            radix_hir::HirItemKind::TypeAlias(alias) => &alias.type_params,
            _ => continue,
        };
        defaults.insert(
            item.def_id,
            params.iter().map(|param| param.default.clone()).collect(),
        );
    }
    defaults
}

/// Use the semantic owner's raw ID as presentation-error context.
///
/// The error field is called `anchor`, but this value is not a source-anchor ID;
/// the issue and type site determine whether it denotes a HIR node or definition.
fn type_site_anchor(site: &radix_hir::HirTypeSite) -> u32 {
    match site.owner {
        radix_hir::HirOwnerRef::Hir(id) => id.0,
        radix_hir::HirOwnerRef::Def(def_id) => def_id.0,
    }
}

/// Pair a stable authored-form issue string with its semantic owner's ID.
fn type_presentation_issue(issue: &'static str, site: &radix_hir::HirTypeSite) -> HirArtifactError {
    HirArtifactError::InvalidPresentation {
        issue,
        anchor: type_site_anchor(site),
    }
}

/// Require a type child with exactly the parent's expected semantic witness.
///
/// Recurse with the original root slot so nested holes obey the same slot policy.
/// Callback failures propagate unchanged; kind/witness mismatches are presentation errors.
#[allow(clippy::too_many_arguments)]
fn validate_type_arg(
    arg: &radix_hir::HirTypeFormArg,
    expected: radix_types::TypeId,
    site: &radix_hir::HirTypeSite,
    root_slot: &radix_hir::HirTypeSlot,
    types: &radix_types::TypeTableSnapshot,
    named_defs: &FxHashSet<radix_types::DefId>,
    alias_params: &FxHashMap<radix_types::DefId, Vec<radix_lexer::Symbol>>,
    named_defaults: &FxHashMap<
        radix_types::DefId,
        Vec<Option<radix_types::SemanticGenericParamDefault>>,
    >,
    conversation: Option<radix_types::DefId>,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
    check_type: &dyn Fn(radix_types::TypeId) -> Result<(), HirArtifactError>,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let radix_hir::HirTypeFormArg::Type(child) = arg else {
        return Err(type_presentation_issue("type_argument_kind", site));
    };
    if child.ty != expected {
        return Err(type_presentation_issue("nested_witness_mismatch", site));
    }
    validate_type_form(
        child,
        site,
        root_slot,
        types,
        named_defs,
        alias_params,
        named_defaults,
        conversation,
        check_symbol,
        check_def,
        check_type,
        check_index,
    )
}

/// Require an in-bounds size argument equal to the expected `IndexId`.
///
/// Equality is arena identity, not evaluation or algebraic equivalence of extents.
fn validate_size_arg(
    arg: &radix_hir::HirTypeFormArg,
    expected: radix_types::IndexId,
    site: &radix_hir::HirTypeSite,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let radix_hir::HirTypeFormArg::Size(index) = arg else {
        return Err(type_presentation_issue("size_argument_kind", site));
    };
    check_index(*index)?;
    if *index != expected {
        return Err(type_presentation_issue("size_witness_mismatch", site));
    }
    Ok(())
}

/// Whether `element` is the u8 byte element the `octeti` word names.
///
/// The producer interns the byte-list element either as the raw 8-bit word
/// (`b8`, the seeded `octeti_list`) or as the sized unsigned numeric
/// (`numerus<u8>`, the octeti type-identity bridge), so both spell the same
/// u8 element; a wider width or another primitive is a different array.
fn is_octeti_byte_element(
    types: &radix_types::TypeTableSnapshot,
    element: radix_types::TypeId,
) -> bool {
    matches!(
        types.types().get(element.0 as usize),
        Some(
            radix_types::Type::Bits(radix_types::BitsWidth::B8)
                | radix_types::Type::SizedNumeric(
                    radix_types::Primitive::Numerus,
                    radix_types::NumericWidth::U8,
                ),
        )
    )
}

/// Restrict a short aggregate element to an argument-free short sized numeric form.
///
/// The parent already checks the child's witness and recursively validates it;
/// this adds the spelling-level restriction rather than choosing a numeric type.
fn validate_short_numeric_child(
    arg: &radix_hir::HirTypeFormArg,
    site: &radix_hir::HirTypeSite,
    types: &radix_types::TypeTableSnapshot,
) -> Result<(), HirArtifactError> {
    let radix_hir::HirTypeFormArg::Type(child) = arg else {
        return Err(type_presentation_issue("short_child_kind", site));
    };
    if !matches!(
        types.types().get(child.ty.0 as usize),
        Some(radix_types::Type::SizedNumeric(_, _))
    ) || !matches!(
        child.head,
        radix_hir::HirTypeFormHead::Semantic(level) if level.0 == 1
    ) || !child.args.is_empty()
    {
        return Err(type_presentation_issue("short_width_child", site));
    }
    Ok(())
}

/// Restrict a short array child to an argument-free short numeric or raw-bits width form.
///
/// Unlike tensor-family fused heads, fused list heads also admit raw `b8`-style bit widths.
fn validate_short_array_child(
    arg: &radix_hir::HirTypeFormArg,
    site: &radix_hir::HirTypeSite,
    types: &radix_types::TypeTableSnapshot,
) -> Result<(), HirArtifactError> {
    let radix_hir::HirTypeFormArg::Type(child) = arg else {
        return Err(type_presentation_issue("short_child_kind", site));
    };
    if !matches!(
        types.types().get(child.ty.0 as usize),
        Some(radix_types::Type::SizedNumeric(_, _) | radix_types::Type::Bits(_))
    ) || !matches!(
        child.head,
        radix_hir::HirTypeFormHead::Semantic(level) if level.0 == 1
    ) || !child.args.is_empty()
    {
        return Err(type_presentation_issue("short_width_child", site));
    }
    Ok(())
}

/// Match a named authored path to a nominal or recorded transparent-alias witness.
///
/// The path must be nonempty and its symbols valid; the designated definition,
/// argument kinds, arity, and witnesses must agree. Path spelling is not resolved
/// again. Generic aliases bind typus arguments before structural matching; the
/// optional conversation constructor permits the specific erased-argument carrier
/// pairing. Other mismatches return presentation errors, not guessed witnesses.
#[allow(clippy::too_many_arguments)]
fn validate_named_form(
    form: &radix_hir::HirTypeForm,
    site: &radix_hir::HirTypeSite,
    types: &radix_types::TypeTableSnapshot,
    named_defs: &FxHashSet<radix_types::DefId>,
    alias_params: &FxHashMap<radix_types::DefId, Vec<radix_lexer::Symbol>>,
    named_defaults: &FxHashMap<
        radix_types::DefId,
        Vec<Option<radix_types::SemanticGenericParamDefault>>,
    >,
    conversation: Option<radix_types::DefId>,
    path_def: radix_types::DefId,
    path: &[radix_lexer::Symbol],
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
    check_type: &dyn Fn(radix_types::TypeId) -> Result<(), HirArtifactError>,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
    root_slot: &radix_hir::HirTypeSlot,
) -> Result<(), HirArtifactError> {
    check_def(path_def)?;
    if !named_defs.contains(&path_def) {
        return Err(type_presentation_issue("named_def_not_type", site));
    }
    if path.is_empty() {
        return Err(type_presentation_issue("empty_named_path", site));
    }
    for symbol in path {
        check_symbol(*symbol)?;
    }

    let (witness_def, applied_args) = match named_witness(types, form.ty) {
        Some(witness) if witness.0 == path_def => witness,
        Some(_)
            if alias_params.get(&path_def).is_none_or(Vec::is_empty)
                && transparent_alias_body_witness(types, path_def, form.ty) =>
        {
            (path_def, Vec::new())
        }
        Some(_) => {
            return Err(type_presentation_issue(
                "named_witness_definition_mismatch",
                site,
            ));
        }
        None => {
            // Generic aliases can lower to an application of their resolved body, with the alias
            // identity retained only by the named source form and the `Type::Alias` declaration.
            // Accept that form only when the applied base is exactly the recorded alias body.
            if let Some(applied) = transparent_applied_alias_witness(types, path_def, form) {
                (path_def, applied)
            } else if let Some(applied) =
                transparent_generic_alias_witness(types, alias_params, path_def, form)
            {
                (path_def, applied)
            } else if alias_params.get(&path_def).is_none_or(Vec::is_empty)
                && transparent_alias_body_witness(types, path_def, form.ty)
            {
                (path_def, Vec::new())
            } else {
                return Err(type_presentation_issue("named_witness_not_named", site));
            }
        }
    };
    if witness_def != path_def {
        return Err(type_presentation_issue(
            "named_witness_definition_mismatch",
            site,
        ));
    }
    if applied_args.len() != form.args.len() {
        // The conversation builtin finalizes `sermo<O, R>` to its bare carrier
        // struct, so its witness carries no argument list even though the author
        // spelled two type arguments. Other omissions are valid only when every
        // omitted declaration parameter has a matching semantic default.
        let conversation_bare =
            is_conversation_bare_carrier(types, conversation, path_def, &applied_args, form);
        let defaults_match = omitted_named_arguments_match(
            types,
            named_defaults.get(&path_def).map(Vec::as_slice),
            form.args.len(),
            &applied_args,
        );
        if !conversation_bare && !defaults_match {
            return Err(type_presentation_issue("named_argument_arity", site));
        }
        if conversation_bare {
            for arg in &form.args {
                let radix_hir::HirTypeFormArg::Type(child) = arg else {
                    return Err(type_presentation_issue("conversation_argument_kind", site));
                };
                validate_type_form(
                    child,
                    site,
                    root_slot,
                    types,
                    named_defs,
                    alias_params,
                    named_defaults,
                    conversation,
                    check_symbol,
                    check_def,
                    check_type,
                    check_index,
                )?;
            }
            return Ok(());
        }
    }
    for (arg, expected) in form.args.iter().zip(applied_args) {
        match expected {
            radix_types::AppliedArg::Type(expected) => match arg {
                radix_hir::HirTypeFormArg::Type(child) => {
                    if child.ty != expected {
                        return Err(type_presentation_issue("named_argument_witness", site));
                    }
                    validate_type_form(
                        child,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_hir::HirTypeFormArg::Name(symbol) if matches!(types.types().get(expected.0 as usize), Some(radix_types::Type::Param(name)) if *name == *symbol) =>
                {
                    check_symbol(*symbol)?;
                }
                radix_hir::HirTypeFormArg::Name(_) => {
                    return Err(type_presentation_issue("named_name_argument_witness", site));
                }
                radix_hir::HirTypeFormArg::Size(_) | radix_hir::HirTypeFormArg::Range(_) => {
                    return Err(type_presentation_issue("named_argument_kind", site));
                }
            },
            radix_types::AppliedArg::Size(expected) => {
                // A size-generic genus applied to a size (`Box<3>`) binds a
                // magnitude parameter; pair the authored `Size` with the
                // semantic witness exactly as the tensor-family shape
                // argument does. Any other authored kind still fails closed
                // through `size_argument_kind`.
                validate_size_arg(arg, expected, site, check_index)?;
            }
        }
    }
    Ok(())
}

/// Whether a `Named` form is the designated conversation constructor's bare
/// carrier pairing.
///
/// `sermo<O, R>` is finalized to its bare `Type::Struct` carrier, so the site
/// witness holds no `Applied` argument list while the author spelled the
/// conversation's two type arguments. Only the compiler-owned constructor
/// recorded on the artifact takes that shape; any other definition, any other
/// witness shape, and any other authored arity keeps the strict rule.
fn is_conversation_bare_carrier(
    types: &radix_types::TypeTableSnapshot,
    conversation: Option<radix_types::DefId>,
    path_def: radix_types::DefId,
    applied_args: &[radix_types::AppliedArg],
    form: &radix_hir::HirTypeForm,
) -> bool {
    conversation == Some(path_def)
        && applied_args.is_empty()
        && form.args.len() == 2
        && matches!(
            types.types().get(form.ty.0 as usize),
            Some(radix_types::Type::Struct(def)) if *def == path_def
        )
}

/// Whether all omitted trailing named-type arguments are supplied by matching declaration defaults.
fn omitted_named_arguments_match(
    types: &radix_types::TypeTableSnapshot,
    defaults: Option<&[Option<radix_types::SemanticGenericParamDefault>]>,
    provided: usize,
    applied_args: &[radix_types::AppliedArg],
) -> bool {
    let Some(defaults) = defaults else {
        return false;
    };
    defaults.len() == applied_args.len()
        && provided <= applied_args.len()
        && defaults[provided..]
            .iter()
            .zip(&applied_args[provided..])
            .all(|(default, applied)| match (default, applied) {
                (
                    Some(radix_types::SemanticGenericParamDefault::Typus(expected)),
                    radix_types::AppliedArg::Type(actual),
                ) => expected == actual,
                (
                    Some(radix_types::SemanticGenericParamDefault::Magnitudo(expected)),
                    radix_types::AppliedArg::Size(actual),
                ) => matches!(
                    types.indices().get(actual.0 as usize),
                    Some(radix_types::IndexExpr::Literal(value)) if value == expected
                ),
                _ => false,
            })
}

/// Validate the artifact's recorded conversation-constructor identity.
///
/// The metadata designates the compiler's `sermo` definition, so its `DefId`
/// must pass ordinary definition membership (including builtin IDs), and the
/// type table must carry that definition's bare struct, the carrier shape used
/// when checking authored `sermo<O, R>`. `None` disables that special pairing.
/// This checks the recorded carrier shape, not the provenance of the compiler
/// designation.
fn validate_conversation_constructor(
    artifact: &HirArtifact,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let Some(def_id) = artifact.conversation_constructor else {
        return Ok(());
    };
    check_def(def_id)?;
    let carrier = artifact
        .types
        .types()
        .iter()
        .any(|ty| matches!(ty, radix_types::Type::Struct(def) if *def == def_id));
    if !carrier {
        return Err(HirArtifactError::InvalidPresentation {
            issue: "conversation_constructor_not_carrier",
            anchor: def_id.0,
        });
    }
    Ok(())
}

/// Whether the artifact records an alias body that matches `body` through
/// `alias_body_matches`, including its limited structural comparison.
///
/// A transparent type alias annotation is finalized at its HIR site to the
/// aliased body, so the authored `Named` head names the alias while the site
/// witness carries no `Type::Alias` wrapper. The recorded alias-to-body fact
/// is the witness for that body; absent it the form still fails closed.
fn transparent_alias_body_witness(
    types: &radix_types::TypeTableSnapshot,
    path_def: radix_types::DefId,
    body: radix_types::TypeId,
) -> bool {
    types.types().iter().any(|ty| {
        let radix_types::Type::Alias(def, alias_body) = ty else {
            return false;
        };
        *def == path_def && alias_body_matches(types, *alias_body, body)
    })
}

fn alias_index_expression_matches(
    types: &radix_types::TypeTableSnapshot,
    left: radix_types::IndexId,
    right: radix_types::IndexId,
    seen: &mut FxHashSet<(radix_types::IndexId, radix_types::IndexId)>,
) -> bool {
    if left == right {
        return true;
    }
    if !seen.insert((left, right)) {
        return false;
    }
    let (Some(left), Some(right)) = (
        types.indices().get(left.0 as usize),
        types.indices().get(right.0 as usize),
    ) else {
        return false;
    };
    match (left, right) {
        (
            radix_types::IndexExpr::Affine {
                base: left_base,
                offset: left_offset,
            },
            radix_types::IndexExpr::Affine {
                base: right_base,
                offset: right_offset,
            },
        ) => {
            left_offset == right_offset
                && alias_index_expression_matches(types, *left_base, *right_base, seen)
        }
        (
            radix_types::IndexExpr::Divide {
                numerator: left_numerator,
                divisor: left_divisor,
            },
            radix_types::IndexExpr::Divide {
                numerator: right_numerator,
                divisor: right_divisor,
            },
        ) => {
            left_divisor == right_divisor
                && alias_index_expression_matches(types, *left_numerator, *right_numerator, seen)
        }
        (radix_types::IndexExpr::Tuple(left), radix_types::IndexExpr::Tuple(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| alias_index_expression_matches(types, *left, *right, seen))
        }
        (left, right) => left == right,
    }
}

/// Whether a recorded alias body names `target`, directly or through a chain of
/// further transparent aliases.
///
/// `type B = A` records `Alias(B, Alias(A, int))` while the site it annotates is
/// finalized to `int`, so the chain — not just the immediate body — is the
/// alias-to-body fact. The body can also nest that chain inside a container
/// (`type C = list<B>` records `Array(Alias(B, …))` while the site carries
/// `Array(int)`), so the comparison strips aliases at every recursive level.
/// Only the container, tensor-family, record, tuple, and function arms below are compared
/// structurally; other unequal IDs do not match. Reference arms compare referents without
/// comparing access qualifiers. This is an authored-witness comparison, not general semantic
/// type equivalence.
fn alias_body_matches(
    types: &radix_types::TypeTableSnapshot,
    body: radix_types::TypeId,
    target: radix_types::TypeId,
) -> bool {
    let body = strip_transparent_aliases(types, body);
    let target = strip_transparent_aliases(types, target);
    if body == target {
        return true;
    }
    let pair = |left: radix_types::TypeId, right: radix_types::TypeId| {
        alias_body_matches(types, left, right)
    };
    match (
        types.types().get(body.0 as usize),
        types.types().get(target.0 as usize),
    ) {
        (
            Some(radix_types::Type::BoundedAscii {
                capacity: body_capacity,
            }),
            Some(radix_types::Type::BoundedAscii {
                capacity: target_capacity,
            }),
        ) => {
            // `ascii<_>` is a nongeneric alias with a fresh inference extent at each use.
            // The alias identity proves the constructor while the inferred capacity deliberately
            // leaves the concrete use-site bound open.
            matches!(
                types.indices().get(body_capacity.0 as usize),
                Some(radix_types::IndexExpr::Infer(_))
            ) || alias_index_expression_matches(
                types,
                *body_capacity,
                *target_capacity,
                &mut FxHashSet::default(),
            )
        }
        (Some(radix_types::Type::Array(left)), Some(radix_types::Type::Array(right)))
        | (Some(radix_types::Type::Queue(left)), Some(radix_types::Type::Queue(right)))
        | (Some(radix_types::Type::Stack(left)), Some(radix_types::Type::Stack(right)))
        | (Some(radix_types::Type::Set(left)), Some(radix_types::Type::Set(right)))
        | (Some(radix_types::Type::Promissum(left)), Some(radix_types::Type::Promissum(right)))
        | (Some(radix_types::Type::Cursor(left)), Some(radix_types::Type::Cursor(right)))
        | (Some(radix_types::Type::Atomic(left)), Some(radix_types::Type::Atomic(right)))
        | (Some(radix_types::Type::Option(left)), Some(radix_types::Type::Option(right)))
        | (Some(radix_types::Type::Ref(_, left)), Some(radix_types::Type::Ref(_, right))) => {
            pair(*left, *right)
        }
        (
            Some(radix_types::Type::Map(left_key, left_value)),
            Some(radix_types::Type::Map(right_key, right_value)),
        )
        | (
            Some(radix_types::Type::PromissumFailable(left_key, left_value)),
            Some(radix_types::Type::PromissumFailable(right_key, right_value)),
        )
        | (
            Some(radix_types::Type::AsyncCursor(left_key, left_value)),
            Some(radix_types::Type::AsyncCursor(right_key, right_value)),
        ) => pair(*left_key, *right_key) && pair(*left_value, *right_value),
        (
            Some(
                radix_types::Type::Tensor(left, left_shape)
                | radix_types::Type::Vector(left, left_shape)
                | radix_types::Type::Matrix(left, left_shape)
                | radix_types::Type::Sparsa(left, left_shape),
            ),
            Some(
                radix_types::Type::Tensor(right, right_shape)
                | radix_types::Type::Vector(right, right_shape)
                | radix_types::Type::Matrix(right, right_shape)
                | radix_types::Type::Sparsa(right, right_shape),
            ),
        ) => {
            let same_variant = matches!(
                (
                    types.types().get(body.0 as usize),
                    types.types().get(target.0 as usize),
                ),
                (
                    Some(radix_types::Type::Tensor(..)),
                    Some(radix_types::Type::Tensor(..)),
                ) | (
                    Some(radix_types::Type::Vector(..)),
                    Some(radix_types::Type::Vector(..)),
                ) | (
                    Some(radix_types::Type::Matrix(..)),
                    Some(radix_types::Type::Matrix(..)),
                ) | (
                    Some(radix_types::Type::Sparsa(..)),
                    Some(radix_types::Type::Sparsa(..)),
                )
            );
            same_variant
                && alias_index_expression_matches(
                    types,
                    *left_shape,
                    *right_shape,
                    &mut FxHashSet::default(),
                )
                && pair(*left, *right)
        }
        (Some(radix_types::Type::Record(left)), Some(radix_types::Type::Record(right))) => {
            left.len() == right.len()
                && left.iter().all(|(label, left_ty)| {
                    right
                        .get(label)
                        .is_some_and(|right_ty| pair(*left_ty, *right_ty))
                })
        }
        (Some(radix_types::Type::Tuple(left)), Some(radix_types::Type::Tuple(right))) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| pair(*left, *right))
        }
        (Some(radix_types::Type::Func(left)), Some(radix_types::Type::Func(right))) => {
            left.type_params == right.type_params
                && left.params.len() == right.params.len()
                && left.params.iter().zip(&right.params).all(|(left, right)| {
                    left.mode == right.mode
                        && left.optional == right.optional
                        && left.sponte == right.sponte
                        && pair(left.ty, right.ty)
                })
                && pair(left.ret, right.ret)
                && match (left.err, right.err) {
                    (Some(left), Some(right)) => pair(left, right),
                    (None, None) => true,
                    _ => false,
                }
                && left.is_async == right.is_async
                && left.is_generator == right.is_generator
        }
        _ => false,
    }
}

/// Follow alias edges, returning the first non-alias or missing slot's ID.
///
/// A repeated ID also stops the walk; this helper does not report a cycle.
/// The main validation path rejects transparent chain cycles beforehand.
fn strip_transparent_aliases(
    types: &radix_types::TypeTableSnapshot,
    ty: radix_types::TypeId,
) -> radix_types::TypeId {
    let mut current = ty;
    let mut seen = FxHashSet::default();
    while seen.insert(current) {
        match types.types().get(current.0 as usize) {
            Some(radix_types::Type::Alias(_, inner)) => current = *inner,
            _ => return current,
        }
    }
    current
}

/// Whether a generic alias body structurally matches an authored site witness.
///
/// A generic alias body is parametric: the recorded `Type::Alias(def, body)`
/// keeps its declared parameters (`map<K, V>`) while the authored site is
/// finalized to the substitution (`map<string, int>`), so an exact-body
/// comparison can never agree. Matching therefore binds each authored argument
/// to the alias parameter that names it — `bindings[i]` pairs the i-th
/// parameter name with that argument's witness — and compares the two shapes
/// structurally. A body parameter matches only a named binding; recursive
/// arms preserve the variant and its checked attributes. Other pairs use
/// equality of the stored `Type` values. Call after checking transparent chains;
/// this recursive comparison does not maintain its own visited-pair set.
fn generic_alias_body_matches(
    types: &radix_types::TypeTableSnapshot,
    bindings: &[(radix_lexer::Symbol, radix_types::TypeId)],
    body: radix_types::TypeId,
    witness: radix_types::TypeId,
) -> bool {
    let (Some(body_ty), Some(witness_ty)) = (
        types.types().get(body.0 as usize),
        types.types().get(witness.0 as usize),
    ) else {
        return false;
    };
    let recurse = |body: radix_types::TypeId, witness: radix_types::TypeId| {
        generic_alias_body_matches(types, bindings, body, witness)
    };
    let same_variant = std::mem::discriminant(body_ty) == std::mem::discriminant(witness_ty);
    match (body_ty, witness_ty) {
        // A parameter binds by name against the authored argument witness, so a
        // permuted body (`map<V, K>`) still matches its own substitution.
        (radix_types::Type::Param(name), _) => bindings
            .iter()
            .any(|(param, arg)| param == name && *arg == witness),
        (
            radix_types::Type::Array(body_child)
            | radix_types::Type::Queue(body_child)
            | radix_types::Type::Stack(body_child)
            | radix_types::Type::Set(body_child)
            | radix_types::Type::Promissum(body_child)
            | radix_types::Type::Cursor(body_child)
            | radix_types::Type::Atomic(body_child)
            | radix_types::Type::Option(body_child),
            radix_types::Type::Array(witness_child)
            | radix_types::Type::Queue(witness_child)
            | radix_types::Type::Stack(witness_child)
            | radix_types::Type::Set(witness_child)
            | radix_types::Type::Promissum(witness_child)
            | radix_types::Type::Cursor(witness_child)
            | radix_types::Type::Atomic(witness_child)
            | radix_types::Type::Option(witness_child),
        ) => same_variant && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Intervallum(body_child, body_step),
            radix_types::Type::Intervallum(witness_child, witness_step),
        ) => body_step == witness_step && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Ref(body_mutability, body_child),
            radix_types::Type::Ref(witness_mutability, witness_child),
        ) => body_mutability == witness_mutability && recurse(*body_child, *witness_child),
        (
            radix_types::Type::RangedArray {
                element: body_child,
                min: body_min,
                max: body_max,
            },
            radix_types::Type::RangedArray {
                element: witness_child,
                min: witness_min,
                max: witness_max,
            },
        ) => {
            body_min == witness_min
                && body_max == witness_max
                && recurse(*body_child, *witness_child)
        }
        (
            radix_types::Type::BoundedArray {
                element: body_child,
                capacity: body_capacity,
            }
            | radix_types::Type::BoundedQueue {
                element: body_child,
                capacity: body_capacity,
            }
            | radix_types::Type::BoundedStack {
                element: body_child,
                capacity: body_capacity,
            },
            radix_types::Type::BoundedArray {
                element: witness_child,
                capacity: witness_capacity,
            }
            | radix_types::Type::BoundedQueue {
                element: witness_child,
                capacity: witness_capacity,
            }
            | radix_types::Type::BoundedStack {
                element: witness_child,
                capacity: witness_capacity,
            },
        ) => {
            same_variant
                && body_capacity == witness_capacity
                && recurse(*body_child, *witness_child)
        }
        (
            radix_types::Type::Tensor(body_child, body_shape)
            | radix_types::Type::Vector(body_child, body_shape)
            | radix_types::Type::Matrix(body_child, body_shape)
            | radix_types::Type::Sparsa(body_child, body_shape),
            radix_types::Type::Tensor(witness_child, witness_shape)
            | radix_types::Type::Vector(witness_child, witness_shape)
            | radix_types::Type::Matrix(witness_child, witness_shape)
            | radix_types::Type::Sparsa(witness_child, witness_shape),
        ) => same_variant && body_shape == witness_shape && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Map(body_key, body_value)
            | radix_types::Type::Ledger(body_key, body_value)
            | radix_types::Type::PromissumFailable(body_key, body_value)
            | radix_types::Type::AsyncCursor(body_key, body_value),
            radix_types::Type::Map(witness_key, witness_value)
            | radix_types::Type::Ledger(witness_key, witness_value)
            | radix_types::Type::PromissumFailable(witness_key, witness_value)
            | radix_types::Type::AsyncCursor(witness_key, witness_value),
        ) => {
            same_variant && recurse(*body_key, *witness_key) && recurse(*body_value, *witness_value)
        }
        (
            radix_types::Type::Union(body_members)
            | radix_types::Type::Tuple(body_members)
            | radix_types::Type::Intersection(body_members),
            radix_types::Type::Union(witness_members)
            | radix_types::Type::Tuple(witness_members)
            | radix_types::Type::Intersection(witness_members),
        ) => {
            same_variant
                && body_members.len() == witness_members.len()
                && body_members
                    .iter()
                    .zip(witness_members)
                    .all(|(body, witness)| recurse(*body, *witness))
        }
        (
            radix_types::Type::Alias(body_def, body_child),
            radix_types::Type::Alias(witness_def, witness_child),
        ) => body_def == witness_def && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Applied(body_base, body_args),
            radix_types::Type::Applied(witness_base, witness_args),
        ) => {
            recurse(*body_base, *witness_base)
                && body_args.len() == witness_args.len()
                && body_args
                    .iter()
                    .zip(witness_args)
                    .all(|(body, witness)| match (body, witness) {
                        (
                            radix_types::AppliedArg::Type(body),
                            radix_types::AppliedArg::Type(witness),
                        ) => recurse(*body, *witness),
                        (
                            radix_types::AppliedArg::Size(body),
                            radix_types::AppliedArg::Size(witness),
                        ) => body == witness,
                        (radix_types::AppliedArg::Type(_), radix_types::AppliedArg::Size(_))
                        | (radix_types::AppliedArg::Size(_), radix_types::AppliedArg::Type(_)) => {
                            false
                        }
                    })
        }
        (radix_types::Type::Record(body_fields), radix_types::Type::Record(witness_fields)) => {
            body_fields.len() == witness_fields.len()
                && body_fields.iter().all(|(key, body_field)| {
                    witness_fields
                        .get(key)
                        .is_some_and(|witness_field| recurse(*body_field, *witness_field))
                })
        }
        // Unhandled carriers use stored-value equality rather than attempting
        // substitution through a shape this matcher does not understand.
        (body_ty, witness_ty) => body_ty == witness_ty,
    }
}

/// Recover an applied generic alias whose finalized witness is the application of its recorded body.
///
/// Some aliases lower to `Applied(body, args)` rather than preserving the alias as the applied
/// base. The named source head still carries the alias `DefId`; requiring the applied base to equal
/// the declaration's recorded body ties the authored arguments to that alias identity.
fn transparent_applied_alias_witness(
    types: &radix_types::TypeTableSnapshot,
    path_def: radix_types::DefId,
    form: &radix_hir::HirTypeForm,
) -> Option<Vec<radix_types::AppliedArg>> {
    let radix_types::Type::Applied(base, args) = types.types().get(form.ty.0 as usize)? else {
        return None;
    };
    let declared_body = types.types().iter().find_map(|ty| match ty {
        radix_types::Type::Alias(def, body) if *def == path_def => Some(*body),
        _ => None,
    })?;
    (*base == declared_body).then(|| args.clone())
}

/// The applied-argument witness for a generic alias form, when it resolves.
///
/// A generic alias site is finalized to the substitution (`pairs<int, str>`)
/// while the recorded body keeps its declared parameters (`pairs<K, V>`), so
/// the authored arguments cannot be checked against the body directly. This
/// helper binds each typus parameter to the authored argument that names it
/// and accepts only when the body structurally matches the site witness under
/// those bindings (see `generic_alias_body_matches`); the returned arguments
/// are the authored children's witness IDs. An undeclared alias, missing body,
/// arity mismatch, or non-type argument returns `None`.
fn transparent_generic_alias_witness(
    types: &radix_types::TypeTableSnapshot,
    alias_params: &FxHashMap<radix_types::DefId, Vec<radix_lexer::Symbol>>,
    path_def: radix_types::DefId,
    form: &radix_hir::HirTypeForm,
) -> Option<Vec<radix_types::AppliedArg>> {
    let params = alias_params.get(&path_def)?;
    let body = types.types().iter().find_map(|ty| match ty {
        radix_types::Type::Alias(def, alias_body) if *def == path_def => Some(*alias_body),
        _ => None,
    })?;
    if form.args.len() != params.len() {
        return None;
    }
    let children: Vec<&radix_hir::HirTypeForm> = form
        .args
        .iter()
        .map(|arg| match arg {
            radix_hir::HirTypeFormArg::Type(child) => Some(child.as_ref()),
            radix_hir::HirTypeFormArg::Name(_)
            | radix_hir::HirTypeFormArg::Size(_)
            | radix_hir::HirTypeFormArg::Range(_) => None,
        })
        .collect::<Option<Vec<&radix_hir::HirTypeForm>>>()?;
    let bindings: Vec<(radix_lexer::Symbol, radix_types::TypeId)> = params
        .iter()
        .copied()
        .zip(children.iter().map(|child| child.ty))
        .collect();
    generic_alias_body_matches(types, &bindings, body, form.ty).then(|| {
        children
            .iter()
            .map(|child| radix_types::AppliedArg::Type(child.ty))
            .collect()
    })
}

/// Find a named identity through references and applied bases.
///
/// Preserve only the outermost application's arguments; a bare nominal returns
/// an empty vector. Alias identities are returned without expanding their bodies.
/// Missing slots, non-named endpoints, and repeated IDs return `None`.
fn named_witness(
    types: &radix_types::TypeTableSnapshot,
    ty: radix_types::TypeId,
) -> Option<(radix_types::DefId, Vec<radix_types::AppliedArg>)> {
    let mut current = ty;
    let mut seen = FxHashSet::default();
    let mut outer_args = None;
    while seen.insert(current) {
        match types.types().get(current.0 as usize)? {
            radix_types::Type::Struct(def_id)
            | radix_types::Type::Enum(def_id)
            | radix_types::Type::Interface(def_id)
            | radix_types::Type::Alias(def_id, _) => {
                return Some((*def_id, outer_args.unwrap_or_default()));
            }
            radix_types::Type::Applied(base, args) => {
                outer_args.get_or_insert_with(|| args.clone());
                current = *base;
            }
            radix_types::Type::Ref(_, inner) => current = *inner,
            _ => return None,
        }
    }
    None
}

/// Decode a literal `i128` endpoint or signed infinity without resolving names.
///
/// Named endpoints and unparseable/out-of-range literals return `None`; callers
/// reject those as nonconstant presentation ranges.
fn range_endpoint(
    bound: &radix_hir::HirRangeBound,
) -> Option<radix_types::numeric_width::RangeEnd> {
    match bound {
        radix_hir::HirRangeBound::Literal(value) => value
            .parse::<i128>()
            .ok()
            .map(radix_types::numeric_width::RangeEnd::Value),
        radix_hir::HirRangeBound::Unbounded { negative: true } => {
            Some(radix_types::numeric_width::RangeEnd::NegInf)
        }
        radix_hir::HirRangeBound::Unbounded { negative: false } => {
            Some(radix_types::numeric_width::RangeEnd::PosInf)
        }
        radix_hir::HirRangeBound::Name { .. } => None,
    }
}

/// Compare one constant authored integer range with the witness's resolved bounds.
///
/// Named bounds have their symbols checked but are still refused as nonconstant.
/// Unbounded numerics require both infinities; fixed-width carriers use the shared
/// range resolver, preserving its inclusive/exclusive endpoint interpretation.
fn validate_policy_range(
    form: &radix_hir::HirTypeForm,
    ty: &radix_types::Type,
    site: &radix_hir::HirTypeSite,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let [radix_hir::HirTypeFormArg::Range(range)] = form.args.as_slice() else {
        return Err(type_presentation_issue("policy_range_arity", site));
    };
    for bound in [&range.lo, &range.hi] {
        if let radix_hir::HirRangeBound::Name { name, .. } = bound {
            check_symbol(*name)?;
        }
    }
    let (Some(lo), Some(hi)) = (range_endpoint(&range.lo), range_endpoint(&range.hi)) else {
        return Err(type_presentation_issue("policy_range_not_constant", site));
    };
    if matches!(
        ty,
        radix_types::Type::SizedNumeric(radix_types::Primitive::Numerus, width)
            if width.is_unbounded()
    ) {
        return if matches!(lo, radix_types::numeric_width::RangeEnd::NegInf)
            && matches!(hi, radix_types::numeric_width::RangeEnd::PosInf)
        {
            Ok(())
        } else {
            Err(type_presentation_issue("policy_range_witness", site))
        };
    }
    let (width, bounds) = match ty {
        radix_types::Type::RangedInt { width, lo, hi, .. } => (*width, (*lo, *hi)),
        radix_types::Type::SizedNumeric(radix_types::Primitive::Numerus, width)
        | radix_types::Type::ModularWord(width)
        | radix_types::Type::SaturatingWord(width) => (
            *width,
            width
                .integer_range()
                .ok_or_else(|| type_presentation_issue("policy_range_witness", site))?,
        ),
        _ => return Err(type_presentation_issue("policy_range_witness", site)),
    };
    let resolved = radix_types::resolve_ranged_int(width, lo, hi, range.inclusive)
        .map_err(|_| type_presentation_issue("policy_range_witness", site))?;
    if resolved != bounds {
        return Err(type_presentation_issue("policy_range_witness", site));
    }
    Ok(())
}

/// The authored `size lo‥hi` range of a list form, checked against resolved length bounds.
///
/// Endpoints must be constants. An unbounded array witnesses `(0, None)`;
/// bounded arrays and byte buffers need a literal capacity to witness `(0, Some(max))`.
/// A ranged array supplies its stored minimum and optional maximum directly.
/// The shared range resolver interprets endpoint inclusivity; this function
/// compares that result rather than re-inferring a container type from spelling.
fn validate_list_size_range(
    range: &radix_hir::HirRangeArgument,
    ty: &radix_types::Type,
    types: &radix_types::TypeTableSnapshot,
    site: &radix_hir::HirTypeSite,
) -> Result<(), HirArtifactError> {
    let (Some(lo), Some(hi)) = (range_endpoint(&range.lo), range_endpoint(&range.hi)) else {
        return Err(type_presentation_issue("list_range_not_constant", site));
    };
    let resolved = radix_types::numeric_width::resolve_ranged_list(lo, hi, range.inclusive)
        .map_err(|_| type_presentation_issue("list_range_witness", site))?;
    let witness = match ty {
        radix_types::Type::Array(_) => (0, None),
        radix_types::Type::RangedArray { min, max, .. } => (*min, *max),
        radix_types::Type::BoundedArray { capacity, .. }
        | radix_types::Type::BoundedOcteti { capacity } => {
            match types.indices().get(capacity.0 as usize) {
                Some(radix_types::IndexExpr::Literal(max)) => (0, Some(*max)),
                _ => return Err(type_presentation_issue("list_range_witness", site)),
            }
        }
        _ => return Err(type_presentation_issue("list_range_witness", site)),
    };
    if resolved != witness {
        return Err(type_presentation_issue("list_range_witness", site));
    }
    Ok(())
}

/// Recursively check an authored head, level, and arguments against `form.ty`.
///
/// Witness types are authoritative: this validates retained spelling choices, not
/// source typing. `root_slot` stays fixed through recursion for hole legality.
/// The callback context must describe `types`; named definitions and alias parameter
/// inventories come from the same artifact. `conversation == None` disables its
/// special bare-carrier pairing. Transparent chains must be checked before entry.
/// Unsupported head/level/arity combinations return presentation errors; no form
/// is synthesized, and inferred/error witnesses are accepted in the listed shapes.
#[allow(clippy::too_many_arguments)]
fn validate_type_form(
    form: &radix_hir::HirTypeForm,
    site: &radix_hir::HirTypeSite,
    root_slot: &radix_hir::HirTypeSlot,
    types: &radix_types::TypeTableSnapshot,
    named_defs: &FxHashSet<radix_types::DefId>,
    alias_params: &FxHashMap<radix_types::DefId, Vec<radix_lexer::Symbol>>,
    named_defaults: &FxHashMap<
        radix_types::DefId,
        Vec<Option<radix_types::SemanticGenericParamDefault>>,
    >,
    conversation: Option<radix_types::DefId>,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
    check_type: &dyn Fn(radix_types::TypeId) -> Result<(), HirArtifactError>,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    check_type(form.ty)?;
    match &form.head {
        radix_hir::HirTypeFormHead::Infer | radix_hir::HirTypeFormHead::UnionHole => {
            // A `_` hole is legal at a binding cell. An inferred constructor
            // or typed-constructor ascription (`_ { … }`, `{ … } ∷ T`) also
            // records its authored hole at the expression's materialized
            // `AscriptionTarget` slot, and a closure parameter written `_ m`
            // records its hole at the parameter's `ClosureParameter` slot; in
            // both cases the root-witness check has already pinned that slot's
            // type to the HIR node's resolved type, so the hole carries no
            // further presentation fact there. Other slots still fail closed.
            let legal = match root_slot {
                radix_hir::HirTypeSlot::Declared | radix_hir::HirTypeSlot::DiscardBinding => true,
                radix_hir::HirTypeSlot::Parameter(_) => {
                    matches!(form.head, radix_hir::HirTypeFormHead::Infer)
                }
                radix_hir::HirTypeSlot::AscriptionTarget
                | radix_hir::HirTypeSlot::ClosureParameter(_) => {
                    matches!(form.head, radix_hir::HirTypeFormHead::Infer)
                }
                _ => false,
            };
            if !legal {
                return Err(type_presentation_issue("hole_in_illegal_slot", site));
            }
            if !form.args.is_empty() {
                return Err(type_presentation_issue("hole_arguments", site));
            }
            return Ok(());
        }
        radix_hir::HirTypeFormHead::Named { def_id, path } => {
            return validate_named_form(
                form,
                site,
                types,
                named_defs,
                alias_params,
                named_defaults,
                conversation,
                *def_id,
                path,
                check_symbol,
                check_def,
                check_type,
                check_index,
                root_slot,
            );
        }
        radix_hir::HirTypeFormHead::ImportedAlias { path } => {
            // Imported aliases retain a resolved body but no defining identity.
            // Check path symbols and the absence of authored arguments; whether
            // the path actually denotes this witness cannot be checked here.
            if path.is_empty() {
                return Err(type_presentation_issue("empty_imported_alias_path", site));
            }
            for symbol in path {
                check_symbol(*symbol)?;
            }
            if !form.args.is_empty() {
                return Err(type_presentation_issue("imported_alias_arguments", site));
            }
            return Ok(());
        }
        radix_hir::HirTypeFormHead::Semantic(level) => {
            let ty = types
                .types()
                .get(form.ty.0 as usize)
                .ok_or_else(|| type_presentation_issue("type_witness_missing", site))?;
            match ty {
                radix_types::Type::SizedNumeric(prim, width) => {
                    // Level 2 is the explicit policy word (`trapping<u8>`);
                    // a retained full-width range is the sole permitted arg.
                    let policy_ok = level.0 != 2 || *prim == radix_types::Primitive::Numerus;
                    let inf_word_ok = !matches!(level.0, 3 | 4)
                        || (*prim == radix_types::Primitive::Numerus && width.is_unbounded());
                    let range_arg =
                        matches!(form.args.as_slice(), [radix_hir::HirTypeFormArg::Range(_)]);
                    if level.0 > 4
                        || !policy_ok
                        || !inf_word_ok
                        || !(form.args.is_empty()
                            || (range_arg
                                && matches!(level.0, 2..=4)
                                && *prim == radix_types::Primitive::Numerus))
                    {
                        return Err(type_presentation_issue("numeric_level_or_arity", site));
                    }
                    if range_arg {
                        validate_policy_range(form, ty, site, check_symbol)?;
                    }
                }
                radix_types::Type::PolicyFloat(_, _) => {
                    // Float policy cells do not admit ranged integer arguments.
                    if !matches!(level.0, 0 | 2) || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::RangedInt { .. } => {
                    if !matches!(level.0, 0 | 2)
                        || (!form.args.is_empty()
                            && !matches!(
                                form.args.as_slice(),
                                [radix_hir::HirTypeFormArg::Range(_)]
                            ))
                    {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                    if !form.args.is_empty() {
                        validate_policy_range(form, ty, site, check_symbol)?;
                    }
                }
                radix_types::Type::Bits(_) => {
                    // A bare width word (`b8`) is authored at SHORT level; the
                    // long form remains legal for a spelled-out head.
                    if !matches!(level.0, 0 | 1) || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::Primitive(_)
                | radix_types::Type::TensorEdgePolicy(_)
                | radix_types::Type::SizedInstans(_)
                | radix_types::Type::BoundedTextus { .. }
                | radix_types::Type::BoundedAscii { .. } => {
                    if level.0 != 0 || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::ModularWord(width)
                | radix_types::Type::SaturatingWord(width) => {
                    if level.0 != 0
                        || (!form.args.is_empty()
                            && !matches!(
                                form.args.as_slice(),
                                [radix_hir::HirTypeFormArg::Range(_)]
                            ))
                    {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                    if !form.args.is_empty() {
                        validate_policy_range(form, ty, site, check_symbol)?;
                    }
                    // Ensure these policy carriers have an integer width.
                    if width.integer_range().is_none() {
                        return Err(type_presentation_issue("policy_range_witness", site));
                    }
                }
                radix_types::Type::BoundedOcteti { .. } => {
                    // The authored `list<b8, size N>`: the bounded byte buffer is
                    // authored as a list head over one raw-byte (`b8`) element
                    // argument; the capacity lives in the root witness, as for
                    // every bounded list.
                    // `size 0…8` keeps its authored range beside the element.
                    let authored_range = if let [_, radix_hir::HirTypeFormArg::Range(range)] =
                        form.args.as_slice()
                    {
                        Some(range)
                    } else {
                        None
                    };
                    if level.0 != 0 || (authored_range.is_none() && form.args.len() != 1) {
                        return Err(type_presentation_issue("bounded_octeti_shape", site));
                    }
                    if let Some(range) = authored_range {
                        validate_list_size_range(range, ty, types, site)?;
                    }
                    let radix_hir::HirTypeFormArg::Type(child) = &form.args[0] else {
                        return Err(type_presentation_issue("type_argument_kind", site));
                    };
                    if !matches!(
                        types.types().get(child.ty.0 as usize),
                        Some(radix_types::Type::Bits(radix_types::BitsWidth::B8))
                    ) {
                        return Err(type_presentation_issue("bounded_octeti_element", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        child.ty,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_types::Type::Array(element) => {
                    // `octeti` is authored as the zero-argument primitive word
                    // while its semantic witness is the byte-list array
                    // `lista<b8>`. The u8 element is the octeti/list identity,
                    // not a missing authored argument; every other element
                    // type and every other level still needs the one argument.
                    if form.args.is_empty()
                        && level.0 == 0
                        && is_octeti_byte_element(types, *element)
                    {
                        return Ok(());
                    }
                    // `size 0…∞` keeps the authored range beside the element.
                    if let [_, radix_hir::HirTypeFormArg::Range(range)] = form.args.as_slice() {
                        validate_list_size_range(range, ty, types, site)?;
                    } else if form.args.len() != 1 {
                        return Err(type_presentation_issue("array_argument_arity", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *element,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                    if level.0 == 1 {
                        validate_short_array_child(&form.args[0], site, types)?;
                    } else if level.0 != 0 {
                        return Err(type_presentation_issue("array_level", site));
                    }
                }
                radix_types::Type::BoundedArray { element, .. }
                | radix_types::Type::RangedArray { element, .. } => {
                    if let [_, radix_hir::HirTypeFormArg::Range(range)] = form.args.as_slice() {
                        validate_list_size_range(range, ty, types, site)?;
                    } else if form.args.len() != 1 {
                        return Err(type_presentation_issue("bounded_array_shape", site));
                    }
                    if level.0 != 0 {
                        return Err(type_presentation_issue("bounded_array_shape", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *element,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_types::Type::Tensor(element, shape)
                | radix_types::Type::Vector(element, shape)
                | radix_types::Type::Matrix(element, shape)
                | radix_types::Type::Sparsa(element, shape) => {
                    // Only the tensor form carries an explicit shape argument;
                    // the other families keep their shape in the semantic witness.
                    let has_explicit_shape = matches!(ty, radix_types::Type::Tensor(..));
                    let expected_arity = if has_explicit_shape { 2 } else { 1 };
                    if form.args.len() != expected_arity || level.0 > 1 {
                        return Err(type_presentation_issue("aggregate_level_or_arity", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *element,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                    if has_explicit_shape {
                        validate_size_arg(&form.args[1], *shape, site, check_index)?;
                    }
                    if level.0 == 1 {
                        validate_short_numeric_child(&form.args[0], site, types)?;
                    }
                    // Vectors reject only tuples of the wrong rank; matrices
                    // require a rank-two tuple, not an arbitrary extent expression.
                    match ty {
                        radix_types::Type::Vector(_, index)
                            if matches!(
                                types.indices().get(index.0 as usize),
                                Some(radix_types::IndexExpr::Tuple(dims)) if dims.len() != 1
                            ) =>
                        {
                            return Err(type_presentation_issue("vector_shape", site));
                        }
                        radix_types::Type::Matrix(_, index)
                            if !matches!(
                                types.indices().get(index.0 as usize),
                                Some(radix_types::IndexExpr::Tuple(dims)) if dims.len() == 2
                            ) =>
                        {
                            return Err(type_presentation_issue("matrix_shape", site));
                        }
                        _ => {}
                    }
                }
                radix_types::Type::Map(key, value) | radix_types::Type::Ledger(key, value) => {
                    if level.0 != 0 || (!form.args.is_empty() && form.args.len() != 2) {
                        return Err(type_presentation_issue("map_shape", site));
                    }
                    if form.args.len() == 2 {
                        validate_type_arg(
                            &form.args[0],
                            *key,
                            site,
                            root_slot,
                            types,
                            named_defs,
                            alias_params,
                            named_defaults,
                            conversation,
                            check_symbol,
                            check_def,
                            check_type,
                            check_index,
                        )?;
                        validate_type_arg(
                            &form.args[1],
                            *value,
                            site,
                            root_slot,
                            types,
                            named_defs,
                            alias_params,
                            named_defaults,
                            conversation,
                            check_symbol,
                            check_def,
                            check_type,
                            check_index,
                        )?;
                    }
                }
                radix_types::Type::Record(fields) => {
                    if level.0 != 0 || form.args.len() != fields.len() {
                        return Err(type_presentation_issue("record_shape", site));
                    }
                    // Type-form arguments carry no record keys. Match the multiset of
                    // witness types so map iteration order cannot determine acceptance.
                    let mut expected = fields.values().copied().collect::<Vec<_>>();
                    for arg in &form.args {
                        let radix_hir::HirTypeFormArg::Type(child) = arg else {
                            return Err(type_presentation_issue("record_argument_kind", site));
                        };
                        let Some(position) = expected.iter().position(|ty| *ty == child.ty) else {
                            return Err(type_presentation_issue("record_witness_mismatch", site));
                        };
                        expected.swap_remove(position);
                        validate_type_form(
                            child,
                            site,
                            root_slot,
                            types,
                            named_defs,
                            alias_params,
                            named_defaults,
                            conversation,
                            check_symbol,
                            check_def,
                            check_type,
                            check_index,
                        )?;
                    }
                }
                radix_types::Type::Promissum(element)
                | radix_types::Type::Cursor(element)
                | radix_types::Type::Set(element)
                | radix_types::Type::Atomic(element)
                | radix_types::Type::Intervallum(element, _)
                | radix_types::Type::Option(element) => {
                    if level.0 != 0 {
                        return Err(type_presentation_issue("semantic_level", site));
                    }
                    if matches!(ty, radix_types::Type::Option(_)) {
                        match form.args.as_slice() {
                            [] => {}
                            [arg] => validate_type_arg(
                                arg,
                                *element,
                                site,
                                root_slot,
                                types,
                                named_defs,
                                alias_params,
                                named_defaults,
                                conversation,
                                check_symbol,
                                check_def,
                                check_type,
                                check_index,
                            )?,
                            _ => return Err(type_presentation_issue("option_shape", site)),
                        }
                    } else {
                        if form.args.len() != 1 {
                            return Err(type_presentation_issue("unary_argument_arity", site));
                        }
                        validate_type_arg(
                            &form.args[0],
                            *element,
                            site,
                            root_slot,
                            types,
                            named_defs,
                            alias_params,
                            named_defaults,
                            conversation,
                            check_symbol,
                            check_def,
                            check_type,
                            check_index,
                        )?;
                    }
                }
                radix_types::Type::PromissumFailable(success, alternate)
                | radix_types::Type::AsyncCursor(success, alternate) => {
                    if level.0 != 0 || form.args.len() != 2 {
                        return Err(type_presentation_issue("binary_argument_arity", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *success,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                    validate_type_arg(
                        &form.args[1],
                        *alternate,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_types::Type::Ref(_, inner) => {
                    if level.0 != 0 || form.args.len() != 1 {
                        return Err(type_presentation_issue("reference_shape", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *inner,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_types::Type::Union(_)
                | radix_types::Type::Intersection(_)
                | radix_types::Type::Func(_) => {
                    if level.0 != 0 || !form.args.is_empty() {
                        return Err(type_presentation_issue("canonical_shape", site));
                    }
                }
                radix_types::Type::Tuple(members) => {
                    if level.0 != 0 || form.args.len() != members.len() {
                        return Err(type_presentation_issue("tuple_shape", site));
                    }
                    for (arg, expected) in form.args.iter().zip(members) {
                        validate_type_arg(
                            arg,
                            *expected,
                            site,
                            root_slot,
                            types,
                            named_defs,
                            alias_params,
                            named_defaults,
                            conversation,
                            check_symbol,
                            check_def,
                            check_type,
                            check_index,
                        )?;
                    }
                }
                radix_types::Type::Param(_)
                | radix_types::Type::Infer(_)
                | radix_types::Type::InferUnion(_)
                | radix_types::Type::MarkerHole { .. }
                | radix_types::Type::Error => {
                    if level.0 != 0 || !form.args.is_empty() {
                        return Err(type_presentation_issue("opaque_shape", site));
                    }
                }
                radix_types::Type::Struct(_)
                | radix_types::Type::Enum(_)
                | radix_types::Type::Interface(_)
                | radix_types::Type::Alias(_, _)
                | radix_types::Type::Applied(_, _) => {
                    return Err(type_presentation_issue("semantic_named_constructor", site));
                }
                radix_types::Type::Queue(element) | radix_types::Type::Stack(element) => {
                    if level.0 != 0 || form.args.len() != 1 {
                        return Err(type_presentation_issue("queue_stack_shape", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *element,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
                radix_types::Type::BoundedQueue { element, .. }
                | radix_types::Type::BoundedStack { element, .. } => {
                    if level.0 != 0 || form.args.len() != 1 {
                        return Err(type_presentation_issue("bounded_queue_stack_shape", site));
                    }
                    validate_type_arg(
                        &form.args[0],
                        *element,
                        site,
                        root_slot,
                        types,
                        named_defs,
                        alias_params,
                        named_defaults,
                        conversation,
                        check_symbol,
                        check_def,
                        check_type,
                        check_index,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Check each present authored record against the rebuilt site inventory.
///
/// Reject repeated owner/slot keys, absent owners or slots, and unequal root
/// witnesses before checking nested forms. This is not a completeness check:
/// an empty record list is legal even when HIR offers checkable type sites.
///
/// `presentation` must be the artifact's own sidecar, and the callbacks must
/// use the artifact's arenas and registries. Site collection also consults
/// `artifact.presentation` for discard bindings and rewritten constructor IDs.
/// Callback errors propagate unchanged; form mismatches use presentation errors.
fn validate_authored_type_records(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
    check_hir: &dyn Fn(radix_hir::HirId) -> Result<(), HirArtifactError>,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
    check_type: &dyn Fn(radix_types::TypeId) -> Result<(), HirArtifactError>,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let sites = collect_type_site_registry(artifact);
    let named_defs = collect_named_type_defs(artifact);
    let alias_params = collect_generic_alias_params(artifact);
    let named_defaults = collect_named_type_defaults(artifact);
    let conversation = artifact.conversation_constructor;
    let mut seen = FxHashSet::default();
    for authored in &presentation.authored_types {
        if !seen.insert(authored.site.clone()) {
            return Err(type_presentation_issue(
                "duplicate_type_site",
                &authored.site,
            ));
        }
        match authored.site.owner {
            radix_hir::HirOwnerRef::Hir(id) => check_hir(id)?,
            radix_hir::HirOwnerRef::Def(def_id) => check_def(def_id)?,
        }
        let Some(expected) = sites.get(&authored.site).copied() else {
            return Err(type_presentation_issue("unknown_type_slot", &authored.site));
        };
        check_type(authored.form.ty)?;
        if authored.form.ty != expected {
            return Err(type_presentation_issue(
                "root_witness_mismatch",
                &authored.site,
            ));
        }
        validate_type_form(
            &authored.form,
            &authored.site,
            &authored.site.slot,
            &artifact.types,
            &named_defs,
            &alias_params,
            &named_defaults,
            conversation,
            check_symbol,
            check_def,
            check_type,
            check_index,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Referential integrity validation
// ---------------------------------------------------------------------------

/// Collect the artifact's accepted definition identities, including carried providers
/// and the declared identities of generated backward companions.
///
/// HIR declarations, selected binding sites, library entries, and imported
/// nominal exports supply membership. Provider definitions are added for nominal
/// references in consumer signatures; provider node IDs are never added to the
/// consumer's HIR registry. Backward companions have no HIR item, but their lane
/// metadata declares the identities that generated function references resolve to.
/// This set does not prove uniqueness or definition kind. Ordinary references
/// pass if present here or if `is_builtin` accepts them.
fn collect_def_registry(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut registry =
        collect_def_registry_for_parts(&artifact.hir, &artifact.libraries, &artifact.resolver);
    collect_carried_provider_defs(&artifact.provider_units, &mut registry);
    for entry in &artifact.radix_lanes {
        if let Some(backward) = &entry.backward {
            registry.insert(backward.companion_def_id);
        }
    }
    registry
}

/// Add the definition sites owned by provider-carried units to the
/// consumer's registry. A consumer's library-call signatures legitimately
/// name nominal defs owned by a provider (for example `fault.IoFault` in the
/// `err_ty` of an imported `fs` function), and those defs are absent from the
/// consumer's own arenas and resolver snapshot. Without them the referential
/// walk rejects valid consumer tables with a false `DanglingIndex`.
fn collect_carried_provider_defs(
    units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use crate::artifact::ProviderCarriageEntryWire;

    for entry in units.values() {
        let ProviderCarriageEntryWire::Unit(provider) = entry else {
            continue;
        };
        registry.extend(collect_def_registry_for_parts(
            &provider.hir,
            &radix_hir::LibraryRegistry::default(),
            &provider.resolver,
        ));
        collect_carried_provider_defs(&provider.nested, registry);
    }
}

/// Gather identities accepted for one HIR/library/resolver combination.
///
/// Library identities and imported nominal/method exports stand in for declarations
/// absent from local HIR. Type-arena references and conversion-row function uses do
/// not create membership. A set records existence, not duplicate-definition errors.
/// Entry-annotation contract IDs establish membership here, unlike item-annotation contracts;
/// pattern constructor references are validated against enum declarations separately.
fn collect_def_registry_for_parts(
    hir: &radix_hir::HirModule,
    libraries: &radix_hir::LibraryRegistry,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut registry = FxHashSet::default();

    collect_item_defs(&hir.items, &mut registry);

    if let Some(ref entry) = hir.entry {
        collect_block_defs(entry, &mut registry);
    }

    // Entry contracts also establish membership here, unlike item-annotation
    // contracts. Their later membership check is not independent evidence of
    // a declaration; expression payloads can contribute actual binding sites.
    for ann in &hir.entry_annotations {
        if let Some(def_id) = ann.contract_id {
            registry.insert(def_id);
        }
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr_defs(e, &mut registry);
            }
        }
    }

    // Imported library identities can lack local HIR declarations. Both keys
    // and payload IDs are accepted; collection does not prove they agree.
    for def_id in libraries.bindings.keys() {
        registry.insert(*def_id);
    }
    for binding in libraries.bindings.values() {
        registry.insert(binding.local_def_id);
    }
    for def_id in libraries.items.keys() {
        registry.insert(*def_id);
    }
    for item in libraries.items.values() {
        registry.insert(item.def_id);
    }
    for def_id in libraries.exports.keys() {
        registry.insert(*def_id);
    }
    for (pair, _) in libraries.reexports.keys() {
        registry.insert(*pair);
    }
    // Registry conversion rows name ordinary in-tree functions; their def
    // sites come from the HIR walk above, so a row naming any other def
    // fails the membership check below instead of self-blessing here.

    // Imported-nominal def sites from the resolver snapshot. The resolver
    // allocates imported nominal types (structs, enums, interfaces) as fresh
    // unit-local DefIds and carries each one as a file-interface export
    // identity (`Struct` exports and `Type` exports with `Some(def_id)`); the
    // definition site lives only in the resolver snapshot on the wire, not
    // in a serialized resolver symbol map. Without collecting these sites,
    // valid imported nominal references would fail membership checks. The
    // type arena uses the same identities for Struct/Enum/Interface; a def
    // mentioned only by that arena does not establish its own membership.
    for (_, iface) in &resolver.file_interfaces {
        for (_, export) in &iface.exports {
            match export {
                crate::artifact::FileExportSnapshot::Struct {
                    def_id, methods, ..
                } => {
                    registry.insert(*def_id);
                    for method in methods {
                        registry.insert(method.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Enum {
                    def_id, variants, ..
                } => {
                    registry.insert(*def_id);
                    for variant in variants {
                        registry.insert(variant.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Type {
                    def_id: Some(d), ..
                } => {
                    registry.insert(*d);
                }
                crate::artifact::FileExportSnapshot::Type { def_id: None, .. }
                | crate::artifact::FileExportSnapshot::Function(_) => {}
            }
        }
    }

    registry
}

/// Collect only variant identities backed by a declaration, not arbitrary pattern references.
fn collect_variant_registry(
    hir: &radix_hir::HirModule,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut variants = FxHashSet::default();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Enum(decl) = &item.kind {
            variants.extend(decl.variants.iter().map(|variant| variant.def_id));
        }
    }
    for (_, interface) in &resolver.file_interfaces {
        for (_, export) in &interface.exports {
            if let crate::artifact::FileExportSnapshot::Enum { variants: rows, .. } = export {
                variants.extend(rows.iter().map(|variant| variant.def_id));
            }
        }
    }
    variants
}

/// Register item-owned identities and bindings reachable from their payloads.
///
/// Folded constants retain authored subtrees on the wire; those subtrees contribute
/// identities too. Imported declarations are represented by the import's local IDs.
fn collect_item_defs(items: &[radix_hir::HirItem], registry: &mut FxHashSet<radix_types::DefId>) {
    use radix_hir::HirItemKind;

    for item in items {
        registry.insert(item.def_id);
        for ann in &item.annotations {
            collect_annotation_defs(ann, registry);
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                collect_function_defs(func, registry);
            }
            HirItemKind::Struct(s) => {
                for tp in &s.type_params {
                    registry.insert(tp.def_id);
                }
                for field in &s.fields {
                    registry.insert(field.def_id);
                    for ann in &field.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr_defs(init, registry);
                    }
                }
                for method in &s.methods {
                    registry.insert(method.def_id);
                    for ann in &method.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_function_defs(&method.func, registry);
                }
            }
            HirItemKind::Enum(e) => {
                for tp in &e.type_params {
                    registry.insert(tp.def_id);
                }
                for variant in &e.variants {
                    registry.insert(variant.def_id);
                }
            }
            HirItemKind::Interface(iface) => {
                for tp in &iface.type_params {
                    registry.insert(tp.def_id);
                }
                // A required signature is a definition site on the wire: its
                // def_id is the identity member trivia and a type-parameter
                // bound call target. Struct methods register above; without
                // this row the validator rejects those keys as dangling.
                for method in &iface.methods {
                    registry.insert(method.def_id);
                    for param in &method.params {
                        collect_param_defs(param, registry);
                    }
                }
            }
            HirItemKind::TypeAlias(a) => {
                for tp in &a.type_params {
                    registry.insert(tp.def_id);
                }
            }
            HirItemKind::Schema(_schema) => {
                // The item def_id is registered above; schema columns carry
                // symbols and type ids, never def ids of their own.
            }
            HirItemKind::Constant(c) => {
                collect_expr_defs(&c.value, registry);
                // A `comptime { … }` initializer keeps its authored body in
                // `statica.authored` after folding replaced `value`; that body
                // is still on the wire, so its defs must be registered too.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr_defs(authored, registry);
                }
            }
            HirItemKind::Import(imp) => {
                for ii in &imp.items {
                    registry.insert(ii.def_id);
                }
            }
        }
    }
}

/// Find awaited constant/local definitions eligible for await-assignment witnesses.
#[derive(Default)]
struct AwaitBindingCollector {
    /// Only declarations with `is_await` set, not all definitions containing awaits.
    defs: FxHashSet<radix_types::DefId>,
}

impl radix_hir::visit::HirVisitor for AwaitBindingCollector {
    /// Include awaited constants while retaining traversal into nested declarations.
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        if let radix_hir::HirItemKind::Constant(constant) = &item.kind
            && constant.is_await
        {
            self.defs.insert(item.def_id);
        }
        radix_hir::visit::walk_item(self, item);
    }

    /// Include awaited locals without treating other await expressions as bindings.
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if local.is_await {
            self.defs.insert(local.def_id);
        }
        radix_hir::visit::walk_local(self, local);
    }
}

/// Register generic parameters, value parameters, and nested sites in defaults
/// or the body; the caller registers the function and its annotations. Defaults
/// can introduce closures, `itera` bindings, and `cape` bindings; skipping them
/// false-rejects a valid artifact at `check_def`.
fn collect_function_defs(
    func: &radix_hir::HirFunction,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for tp in &func.type_params {
        registry.insert(tp.def_id);
    }
    for param in &func.params {
        collect_param_defs(param, registry);
    }
    if let Some(ref cli) = func.cli_args {
        collect_param_defs(cli, registry);
    }
    if let Some(ref body) = func.body {
        collect_block_defs(body, registry);
    }
}

/// Register a parameter and any binding sites nested in its optional default.
fn collect_param_defs(param: &radix_hir::HirParam, registry: &mut FxHashSet<radix_types::DefId>) {
    registry.insert(param.def_id);
    if let Some(ref init) = param.default {
        collect_expr_defs(init, registry);
    }
}

/// Collect definition-site `DefIds` from a HIR block, recursing into
/// statements and expressions.
fn collect_block_defs(block: &radix_hir::HirBlock, registry: &mut FxHashSet<radix_types::DefId>) {
    use radix_hir::HirStatementKind;

    for stmt in &block.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            registry.insert(local.def_id);
        }
        collect_stmt_expr_defs(&stmt.kind, registry);
    }
    if let Some(ref expr) = block.expr {
        collect_expr_defs(expr, registry);
    }
}

/// Collect bindings nested in a statement's executable expression/block payloads.
///
/// The caller registers the local statement's own definition; this helper reaches
/// any further definitions introduced inside its initializer or guarded bodies.
fn collect_stmt_expr_defs(
    kind: &radix_hir::HirStatementKind,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirStatementKind;
    match kind {
        HirStatementKind::Local(local) => {
            if let Some(ref init) = local.init {
                collect_expr_defs(init, registry);
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Redde(Some(expr))
        | HirStatementKind::ReddeFilum(Some(expr)) => {
            collect_expr_defs(expr, registry);
        }
        HirStatementKind::IncDec(inc) => {
            collect_expr_defs(&inc.target, registry);
        }
        HirStatementKind::Custodi(cust) => {
            for clause in &cust.clauses {
                collect_expr_defs(&clause.cond, registry);
                collect_block_defs(&clause.body, registry);
            }
        }
        HirStatementKind::Rumpe
        | HirStatementKind::Perge
        | HirStatementKind::Tacet
        | HirStatementKind::Redde(None)
        | HirStatementKind::ReddeFilum(None) => {}
    }
}

/// Collect definition-site `DefIds` from annotation expression payloads.
///
/// Annotation expressions may introduce bindings just like body expressions.
/// Contract IDs are references, not declarations, and are not registered here.
fn collect_annotation_defs(
    ann: &radix_hir::HirAnnotation,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for field in &ann.fields {
        if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
            collect_expr_defs(e, registry);
        }
    }
}

/// Collect inline binding sites and their descendants from an expression tree.
///
/// Loops, closures, reductions, and catches introduce definitions without a local
/// statement. Ordinary `Path` and variant-pattern references do not create membership, so a
/// dangling definition cannot validate itself merely by appearing in the HIR tree.
fn collect_expr_defs(
    expr: &radix_hir::HirExpression,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirExpressionKind;

    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Insere(_)
        | HirExpressionKind::Vacua
        | HirExpressionKind::ReadLine(_)
        | HirExpressionKind::Error => {}
        HirExpressionKind::Marked { expr, .. } => collect_expr_defs(expr, registry),
        HirExpressionKind::Reduction {
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            ..
        } => {
            collect_expr_defs(source, registry);
            for (id, _) in coordinates {
                registry.insert(*id);
            }
            if let Some((id, _)) = filum {
                registry.insert(*id);
            }
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
            if let Some(identity) = identity {
                collect_expr_defs(identity, registry);
            }
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            for (id, _) in coordinates {
                registry.insert(*id);
            }
            registry.insert(filum.0);
            registry.insert(binding.0);
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
        }
        HirExpressionKind::Praefixum(inner)
        | HirExpressionKind::Format { value: inner, .. }
        | HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner) => {
            collect_expr_defs(inner, registry);
        }
        HirExpressionKind::CopyInto { target, value } => {
            collect_expr_defs(target, registry);
            collect_expr_defs(value, registry);
        }
        HirExpressionKind::SinkInto { sink, item } => {
            collect_expr_defs(sink, registry);
            collect_expr_defs(item, registry);
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            collect_expr_defs(lhs, registry);
            collect_expr_defs(rhs, registry);
        }
        HirExpressionKind::Call(callee, _, args, _) => {
            collect_expr_defs(callee, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            collect_expr_defs(call, registry);
            for selector in selected_arguments {
                collect_expr_defs(selector, registry);
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            collect_expr_defs(receiver, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Field(target, _) => {
            collect_expr_defs(target, registry);
        }
        HirExpressionKind::Index(target, index) => {
            collect_expr_defs(target, registry);
            collect_expr_defs(index, registry);
        }
        HirExpressionKind::OptionalChain(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirOptionalChainKind::Member(_) => {}
                radix_hir::HirOptionalChainKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::NonNull(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                radix_hir::HirNonNullKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirNonNullKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::Block(block) => collect_block_defs(block, registry),
        HirExpressionKind::Si {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            collect_expr_defs(cond, registry);
            collect_block_defs(then_block, registry);
            if let Some(cape) = then_catch {
                registry.insert(cape.binding_def_id);
                collect_block_defs(&cape.body, registry);
            }
            if let Some(else_block) = else_block {
                collect_block_defs(else_block, registry);
            }
        }
        HirExpressionKind::Discerne {
            scrutinees, arms, ..
        } => {
            for s in scrutinees {
                collect_expr_defs(s, registry);
            }
            for arm in arms {
                for pat in &arm.patterns {
                    collect_pattern_defs(pat, registry);
                }
                collect_expr_defs(&arm.body, registry);
            }
        }
        HirExpressionKind::Loop(body) => collect_block_defs(body, registry),
        HirExpressionKind::Dum(cond, body) => {
            collect_expr_defs(cond, registry);
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Itera {
            coordinates,
            binding: def_id,
            iter: iterable,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            registry.insert(*def_id);
            collect_expr_defs(iterable, registry);
            collect_block_defs(body, registry);
        }
        HirExpressionKind::IteraLockstep {
            sources,
            coordinates,
            bindings,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for source in sources {
                collect_expr_defs(source, registry);
            }
            collect_block_defs(body, registry);
        }
        // Range-product binders are definition sites, so paths in the body
        // must be able to resolve them even though no local statement declares them.
        HirExpressionKind::IteraRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for range in ranges {
                collect_expr_defs(range, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Intervallum {
            start, end, step, ..
        } => {
            collect_expr_defs(start, registry);
            collect_expr_defs(end, registry);
            if let Some(s) = step {
                collect_expr_defs(s, registry);
            }
        }
        HirExpressionKind::ConversioAssign {
            target,
            source,
            recovery,
            ..
        } => {
            collect_expr_defs(target, registry);
            collect_expr_defs(source, registry);
            if let Some(recovery) = recovery {
                collect_expr_defs(recovery, registry);
            }
        }
        HirExpressionKind::Array(elements) => {
            for elem in elements {
                match elem {
                    radix_hir::HirArrayElement::Expr(e) | radix_hir::HirArrayElement::Spread(e) => {
                        collect_expr_defs(e, registry);
                    }
                    radix_hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, e) in fields {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::Tuple(elements, _) => {
            for e in elements {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::Scribe(_, args) | HirExpressionKind::Scriptum(_, args) => {
            for a in args {
                collect_expr_defs(a, registry);
            }
        }
        HirExpressionKind::Adfirma(expr, msg) => {
            collect_expr_defs(expr, registry);
            if let Some(m) = msg {
                collect_expr_defs(m, registry);
            }
        }
        HirExpressionKind::Panic(expr)
        | HirExpressionKind::Throw(expr)
        | HirExpressionKind::TypeCheck { expr, .. } => {
            collect_expr_defs(expr, registry);
        }
        HirExpressionKind::Handled { body, catch } => {
            collect_block_defs(body, registry);
            registry.insert(catch.binding_def_id);
            collect_block_defs(&catch.body, registry);
        }
        HirExpressionKind::Trap(body) => {
            collect_block_defs(body, registry);
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            collect_block_defs(body, registry);
            collect_expr_defs(default, registry);
        }
        HirExpressionKind::Clausura(params, _, _, body) => {
            for param in params {
                collect_param_defs(param, registry);
            }
            collect_expr_defs(body, registry);
        }
        HirExpressionKind::Cede(inner)
        | HirExpressionKind::Reddet(inner)
        | HirExpressionKind::Tacebit(inner)
        | HirExpressionKind::Yield(inner) => collect_expr_defs(inner, registry),
        HirExpressionKind::Verte {
            source, entries, ..
        } => {
            collect_expr_defs(source, registry);
            if let Some(entries) = entries {
                for entry in entries {
                    if let radix_hir::HirObjectKey::Computed(ref e)
                    | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                    {
                        collect_expr_defs(e, registry);
                    }
                    if let Some(ref v) = entry.value {
                        collect_expr_defs(v, registry);
                    }
                }
            }
        }
        HirExpressionKind::Conversio {
            source,
            target,
            recovery,
            ..
        } => {
            collect_expr_defs(source, registry);
            if let radix_hir::HirConversioTarget::Intervallum(e) = target {
                collect_expr_defs(e, registry);
            }
            if let Some(r) = recovery {
                collect_expr_defs(r, registry);
            }
        }
        HirExpressionKind::Widen { operand, .. } => collect_expr_defs(operand, registry),
        HirExpressionKind::Ad { opener, .. } => {
            if let Some(o) = opener {
                collect_expr_defs(o, registry);
            }
        }
    }
}

/// Collect binding sites from a pattern. Variant constructors are references, not declarations;
/// their identities must come from local enum HIR, a carried imported enum export, or the builtin
/// identity namespace.
fn collect_pattern_defs(pat: &radix_hir::HirPattern, registry: &mut FxHashSet<radix_types::DefId>) {
    match pat {
        radix_hir::HirPattern::Binding(def_id, _) | radix_hir::HirPattern::Alias(def_id, _, _) => {
            registry.insert(*def_id);
        }
        radix_hir::HirPattern::Variant(_, subpatterns) => {
            for pattern in subpatterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::TypeTest { binding, .. } => {
            if let Some((def_id, _)) = binding {
                registry.insert(*def_id);
            }
        }
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::Wildcard => {}
    }
    if let radix_hir::HirPattern::Alias(_, _, inner) = pat {
        collect_pattern_defs(inner, registry);
    }
    if let radix_hir::HirPattern::Variant(_, sub_patterns) = pat {
        for sp in sub_patterns {
            collect_pattern_defs(sp, registry);
        }
    }
}

/// Collect sparse `HirId` membership for all serialized consumer trees.
///
/// In addition to the main HIR module, test-hook bodies are serialized under
/// presentation and retain their own IDs for carried side-table references.
/// Counting nodes or using the largest observed allocation as a dense bound
/// would not prove that a referenced node actually survived lowering.
fn collect_hir_registry(artifact: &HirArtifact) -> FxHashSet<radix_hir::HirId> {
    collect_hir_registry_for_hir(
        &artifact.hir,
        artifact
            .presentation
            .test_hooks
            .iter()
            .map(|hook| &hook.body),
    )
}

/// Gather sparse node membership for the module and additional serialized blocks.
///
/// Items, nested statements, and expressions all contribute IDs. Blocks and
/// patterns do not add independent IDs. Defaults, annotations, retained
/// authored constant bodies, and extra sidecar blocks are included. Repeated
/// IDs collapse in the set rather than causing an error.
fn collect_hir_registry_for_hir<'a>(
    hir: &radix_hir::HirModule,
    additional_blocks: impl IntoIterator<Item = &'a radix_hir::HirBlock>,
) -> FxHashSet<radix_hir::HirId> {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    /// Include statement IDs as well as expressions, since side tables can name either.
    fn collect_block(block: &radix_hir::HirBlock, registry: &mut FxHashSet<radix_hir::HirId>) {
        for stmt in &block.statements {
            registry.insert(stmt.id);
            match &stmt.kind {
                HirStatementKind::Expr(expr)
                | HirStatementKind::Redde(Some(expr))
                | HirStatementKind::ReddeFilum(Some(expr)) => {
                    collect_expr(expr, registry);
                }
                HirStatementKind::IncDec(inc) => collect_expr(&inc.target, registry),
                HirStatementKind::Local(local) => {
                    if let Some(ref init) = local.init {
                        collect_expr(init, registry);
                    }
                }
                HirStatementKind::Custodi(cust) => {
                    for clause in &cust.clauses {
                        collect_expr(&clause.cond, registry);
                        collect_block(&clause.body, registry);
                    }
                }
                HirStatementKind::Rumpe
                | HirStatementKind::Perge
                | HirStatementKind::Tacet
                | HirStatementKind::Redde(None)
                | HirStatementKind::ReddeFilum(None) => {}
            }
        }
        if let Some(ref expr) = block.expr {
            collect_expr(expr, registry);
        }
    }

    /// Follow semantic expression children, including defaults and conversion entries.
    fn collect_expr(expr: &radix_hir::HirExpression, registry: &mut FxHashSet<radix_hir::HirId>) {
        registry.insert(expr.id);
        match &expr.kind {
            HirExpressionKind::Reduction {
                source,
                group,
                body,
                identity,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                if let Some(body) = body {
                    collect_block(body, registry);
                }
                if let Some(identity) = identity {
                    collect_expr(identity, registry);
                }
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::Sort { source, body, .. } => {
                collect_expr(source, registry);
                if let Some(body) = body {
                    collect_block(body, registry);
                }
            }
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                collect_expr(lhs, registry);
                collect_expr(rhs, registry);
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Praefixum(inner)
            | HirExpressionKind::Format { value: inner, .. } => {
                collect_expr(inner, registry);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                collect_expr(callee, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                collect_expr(target, registry);
                collect_expr(value, registry);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                collect_expr(sink, registry);
                collect_expr(item, registry);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                collect_expr(call, registry);
                for selector in selected_arguments {
                    collect_expr(selector, registry);
                }
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                collect_expr(receiver, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::Field(target, _) => {
                collect_expr(target, registry);
            }
            HirExpressionKind::Index(target, index) => {
                collect_expr(target, registry);
                collect_expr(index, registry);
            }
            HirExpressionKind::OptionalChain(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirOptionalChainKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirOptionalChainKind::Member(_) => {}
                }
            }
            HirExpressionKind::Marked { expr, .. }
            | HirExpressionKind::TypeCheck { expr, .. }
            | HirExpressionKind::Panic(expr)
            | HirExpressionKind::Throw(expr)
            | HirExpressionKind::Cede(expr)
            | HirExpressionKind::Reddet(expr)
            | HirExpressionKind::Tacebit(expr)
            | HirExpressionKind::Yield(expr) => {
                collect_expr(expr, registry);
            }
            HirExpressionKind::NonNull(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirNonNullKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                }
            }
            HirExpressionKind::Block(block) => collect_block(block, registry),
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                collect_expr(cond, registry);
                collect_block(then_block, registry);
                if let Some(cape) = then_catch {
                    collect_block(&cape.body, registry);
                }
                if let Some(else_block) = else_block {
                    collect_block(else_block, registry);
                }
            }
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => {
                for s in scrutinees {
                    collect_expr(s, registry);
                }
                for arm in arms {
                    collect_expr(&arm.body, registry);
                }
            }
            HirExpressionKind::Loop(body) => collect_block(body, registry),
            HirExpressionKind::Dum(cond, body) => {
                collect_expr(cond, registry);
                collect_block(body, registry);
            }
            HirExpressionKind::Itera {
                iter: iterable,
                body,
                ..
            } => {
                collect_expr(iterable, registry);
                collect_block(body, registry);
            }
            HirExpressionKind::IteraLockstep { sources, body, .. } => {
                for source in sources {
                    collect_expr(source, registry);
                }
                collect_block(body, registry);
            }
            // Range expressions can own side-table sites independently of the body.
            HirExpressionKind::IteraRange { ranges, body, .. } => {
                for range in ranges {
                    collect_expr(range, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                collect_expr(target, registry);
                collect_expr(source, registry);
                if let Some(recovery) = recovery {
                    collect_expr(recovery, registry);
                }
            }
            HirExpressionKind::Array(elements) => {
                for elem in elements {
                    match elem {
                        radix_hir::HirArrayElement::Expr(e)
                        | radix_hir::HirArrayElement::Spread(e) => {
                            collect_expr(e, registry);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, e) in fields {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for e in elements {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::Scribe(_, args) | HirExpressionKind::Scriptum(_, args) => {
                for a in args {
                    collect_expr(a, registry);
                }
            }
            HirExpressionKind::Adfirma(expr, msg) => {
                collect_expr(expr, registry);
                if let Some(m) = msg {
                    collect_expr(m, registry);
                }
            }
            HirExpressionKind::Handled { body, catch } => {
                collect_block(body, registry);
                collect_block(&catch.body, registry);
            }
            HirExpressionKind::Trap(body) => {
                collect_block(body, registry);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                collect_block(body, registry);
                collect_expr(default, registry);
            }
            HirExpressionKind::Clausura(params, _, _, body) => {
                for param in params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, registry);
                    }
                }
                collect_expr(body, registry);
            }
            HirExpressionKind::Verte {
                source, entries, ..
            } => {
                collect_expr(source, registry);
                if let Some(entries) = entries {
                    for entry in entries {
                        if let radix_hir::HirObjectKey::Computed(ref e)
                        | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                        {
                            collect_expr(e, registry);
                        }
                        if let Some(ref v) = entry.value {
                            collect_expr(v, registry);
                        }
                    }
                }
            }
            HirExpressionKind::Conversio {
                source,
                target,
                recovery,
                ..
            } => {
                collect_expr(source, registry);
                if let radix_hir::HirConversioTarget::Intervallum(e) = target {
                    collect_expr(e, registry);
                }
                if let Some(r) = recovery {
                    collect_expr(r, registry);
                }
            }
            HirExpressionKind::Widen { operand, .. } => collect_expr(operand, registry),
            HirExpressionKind::Ad { opener, .. } => {
                if let Some(o) = opener {
                    collect_expr(o, registry);
                }
            }
            HirExpressionKind::Intervallum {
                start, end, step, ..
            } => {
                collect_expr(start, registry);
                collect_expr(end, registry);
                if let Some(s) = step {
                    collect_expr(s, registry);
                }
            }
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Insere(_)
            | HirExpressionKind::Vacua
            | HirExpressionKind::ReadLine(_)
            | HirExpressionKind::Error => {}
        }
    }

    /// Annotation payloads can own HIR sites even when no executable body uses them.
    fn collect_annotation(
        ann: &radix_hir::HirAnnotation,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr(e, registry);
            }
        }
    }

    let mut registry = FxHashSet::default();

    for item in &hir.items {
        registry.insert(item.id);
        for ann in &item.annotations {
            collect_annotation(ann, &mut registry);
        }
        match &item.kind {
            radix_hir::HirItemKind::Function(func) => {
                for param in &func.params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, &mut registry);
                    }
                }
                if let Some(cli_args) = &func.cli_args
                    && let Some(default) = &cli_args.default
                {
                    collect_expr(default, &mut registry);
                }
                if let Some(ref body) = func.body {
                    collect_block(body, &mut registry);
                }
            }
            radix_hir::HirItemKind::Struct(s) => {
                for field in &s.fields {
                    for ann in &field.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr(init, &mut registry);
                    }
                }
                for method in &s.methods {
                    for ann in &method.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    for param in &method.func.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                    if let Some(cli_args) = &method.func.cli_args
                        && let Some(default) = &cli_args.default
                    {
                        collect_expr(default, &mut registry);
                    }
                    if let Some(ref body) = method.func.body {
                        collect_block(body, &mut registry);
                    }
                }
            }
            radix_hir::HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    for param in &method.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                }
            }
            radix_hir::HirItemKind::Constant(c) => {
                collect_expr(&c.value, &mut registry);
                // The authored `comptime { … }` body survives folding in
                // `statica.authored`; walk it so its HirIds stay resolvable.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr(authored, &mut registry);
                }
            }
            _ => {}
        }
    }
    if let Some(ref entry) = hir.entry {
        collect_block(entry, &mut registry);
    }
    // Entry annotations can own side-table sites without an executable entry block.
    for ann in &hir.entry_annotations {
        collect_annotation(ann, &mut registry);
    }
    for block in additional_blocks {
        collect_block(block, &mut registry);
    }

    registry
}

/// Reject cycles made only of `Applied` base, `Ref`, and `Alias` edges.
///
/// Run before authored-form helpers follow those chains. Completed paths are
/// memoized across starts; an out-of-range target stops this walk and is left
/// to the bounds checks. Other type children are not traversed, so success is
/// not a general acyclicity proof for the type graph. Nominal recursion ends
/// at a struct or enum identity rather than expanding its declaration.
fn validate_type_chains(types: &radix_types::TypeTableSnapshot) -> Result<(), HirArtifactError> {
    let mut done = vec![false; types.type_count()];
    for start in 0..done.len() {
        let mut path = Vec::new();
        let mut visiting = FxHashSet::default();
        let mut current = start;
        while current < done.len() && !done[current] {
            if !visiting.insert(current) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "types",
                    detail: format!("cyclic type chain at TypeId({current})"),
                });
            }
            path.push(current);
            current = match &types.types()[current] {
                radix_types::Type::Applied(base, _)
                | radix_types::Type::Ref(_, base)
                | radix_types::Type::Alias(_, base) => base.0 as usize,
                _ => break,
            };
        }
        for index in path {
            done[index] = true;
        }
    }
    Ok(())
}

/// Reject duplicate strings whose indices would collapse when re-interned.
///
/// `Interner::from_string_table` rebuilds by raw interning, which deduplicates
/// repeated rows and shifts later symbol indices. This must precede live
/// reconstruction; an in-bounds symbol alone cannot detect that identity loss.
/// Byte equality is sufficient here: identifier normalization already belongs
/// to the producer, while literal and comment payloads must remain byte-exact.
/// An empty snapshot is allowed here; any symbol use must still pass bounds checks.
fn validate_interner(rows: &[String]) -> Result<(), HirArtifactError> {
    let mut seen = FxHashSet::default();
    for row in rows {
        if !seen.insert(row) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "interner",
                detail: "duplicate string row".to_owned(),
            });
        }
    }
    Ok(())
}

/// Read-only reference context for exactly one artifact or provider namespace.
///
/// Dense arenas use lengths; sparse identities use membership. `arena_size` in
/// missing-definition/node errors is the set's cardinality, not an upper ID bound.
/// The caller must keep `types` and `type_count` coherent and supply the matching
/// symbol/extent lengths; bounds checks do not establish arena provenance.
struct IntegrityChecks<'a> {
    /// Matching type slots, used when a check must inspect a signature's scalar carrier.
    types: &'a [radix_types::Type],
    /// Accepted local/imported identities, plus carried definitions in the root context.
    def_registry: &'a FxHashSet<radix_types::DefId>,
    /// Variant identities proven by a local enum or a carried imported-enum export.
    variant_registry: &'a FxHashSet<radix_types::DefId>,
    /// Node membership for this HIR tree alone, with allocation gaps preserved.
    hir_registry: &'a FxHashSet<radix_hir::HirId>,
    /// Number of dense type slots in the matching snapshot.
    type_count: usize,
    /// Number of ordered string rows; symbols must index this exact interner.
    interner_len: usize,
    /// Number of dense symbolic-extent slots in the matching type snapshot.
    index_count: usize,
}

impl IntegrityChecks<'_> {
    /// Check only the dense symbol bound, not spelling or normalization.
    fn check_symbol(&self, sym: radix_lexer::Symbol) -> Result<(), HirArtifactError> {
        let idx = sym.0 as usize;
        if idx >= self.interner_len {
            return Err(HirArtifactError::DanglingIndex {
                kind: "Symbol",
                index: sym.0,
                arena_size: self.interner_len,
            });
        }
        Ok(())
    }

    /// Accept builtin-range IDs or registry members, without checking definition kind.
    fn check_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        if def_id.is_builtin() {
            return Ok(());
        }
        if !self.def_registry.contains(&def_id) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "DefId",
                index: def_id.0,
                arena_size: self.def_registry.len(),
            });
        }
        Ok(())
    }

    /// Check that a variant identity has a local or carried enum declaration.
    fn check_variant_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        if def_id.is_builtin() || self.variant_registry.contains(&def_id) {
            return Ok(());
        }
        Err(HirArtifactError::MalformedSnapshot {
            kind: "resolver",
            detail: format!(
                "variant definition id {} has no local or imported enum declaration",
                def_id.0
            ),
        })
    }

    /// A backward companion identity is synthesized in the companion `DefId`
    /// family and names a function the reverse-AD transform generates later.
    /// Its identity is carried by lane metadata rather than a HIR item; this
    /// check enforces the reserved family. It does not check allocation,
    /// uniqueness, or exclusion of the invalid-definition sentinel.
    fn check_companion_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        if def_id.is_companion() {
            return Ok(());
        }
        Err(HirArtifactError::DanglingIndex {
            kind: "DefId",
            index: def_id.0,
            arena_size: self.def_registry.len(),
        })
    }

    /// Require actual node membership; a small number alone does not establish a node.
    fn check_hir(&self, hir_id: radix_hir::HirId) -> Result<(), HirArtifactError> {
        if !self.hir_registry.contains(&hir_id) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirId",
                index: hir_id.0,
                arena_size: self.hir_registry.len(),
            });
        }
        Ok(())
    }

    /// Check a type slot's bound; its contents are validated by the separate arena walk.
    fn check_type(&self, ty: radix_types::TypeId) -> Result<(), HirArtifactError> {
        let idx = ty.0 as usize;
        if idx >= self.type_count {
            return Err(HirArtifactError::DanglingIndex {
                kind: "TypeId",
                index: ty.0,
                arena_size: self.type_count,
            });
        }
        Ok(())
    }

    /// Check an extent slot's bound without evaluating or traversing the expression.
    fn check_index(&self, index: radix_types::IndexId) -> Result<(), HirArtifactError> {
        let idx = index.0 as usize;
        if idx >= self.index_count {
            return Err(HirArtifactError::DanglingIndex {
                kind: "IndexId",
                index: index.0,
                arena_size: self.index_count,
            });
        }
        Ok(())
    }
}

/// Check custom callback identities or a deferred policy's type reference.
///
/// Builtin tags carry no references; an absent custom transform is permitted.
/// This does not inspect callback signatures or prove that a policy is admitted.
fn validate_resolved_tensor_edge_policy(
    policy: &crate::artifact::ResolvedTensorEdgePolicyWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match policy {
        crate::artifact::ResolvedTensorEdgePolicyWire::Builtin(_) => Ok(()),
        crate::artifact::ResolvedTensorEdgePolicyWire::Custom {
            policy_def,
            remap,
            transform,
        } => {
            checks.check_def(*policy_def)?;
            checks.check_def(*remap)?;
            if let Some(transform) = transform {
                checks.check_def(*transform)?;
            }
            Ok(())
        }
        crate::artifact::ResolvedTensorEdgePolicyWire::Deferred { policy_type } => {
            checks.check_type(*policy_type)
        }
    }
}

/// Check the source-shape and shift-expression references of one provenance context.
fn validate_tensor_shift_context(
    context: crate::artifact::TensorShiftContextWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_index(context.source_shape)?;
    checks.check_hir(context.shift_expression)
}

/// Validate sparse site/member references and unique left-operand keys for `ordo` rows.
///
/// Rebuilding the live table keys it by the left operand, so duplicate keys would
/// overwrite an earlier comparison. Member IDs pass ordinary definition membership;
/// their variant kind, ordering values, and correspondence to the comparison are
/// not checked. Empty member rows are permitted.
fn validate_ordo_order_rows(
    table: &crate::artifact::TensorEdgePolicyTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut sites = FxHashSet::default();
    for comparison in &table.ordo_order {
        checks.check_hir(comparison.lhs)?;
        if !sites.insert(comparison.lhs) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate ordo order row for HirId({})", comparison.lhs.0),
            });
        }
        for (variant, _) in &comparison.rows {
            checks.check_def(*variant)?;
        }
    }
    Ok(())
}

/// Check references in a carried provider's edge-policy table.
///
/// Unlike the top-level walk, this does not check most duplicate keys, required
/// limes/provenance partners, or the absence of deferred concrete providers.
/// `ordo` row uniqueness is checked by the shared helper.
fn validate_tensor_edge_policy_ids(
    table: &crate::artifact::TensorEdgePolicyTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for row in &table.calls {
        checks.check_hir(row.call)?;
        validate_resolved_tensor_edge_policy(&row.policy, checks)?;
    }
    for expression in &table.shifted_expressions {
        checks.check_hir(*expression)?;
    }
    for (expression, context) in &table.shifted_view_expressions {
        checks.check_hir(*expression)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for binding in &table.shifted_bindings {
        checks.check_def(*binding)?;
    }
    for (binding, context) in &table.shifted_view_bindings {
        checks.check_def(*binding)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for (call, context) in &table.limes_contexts {
        checks.check_hir(*call)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for row in &table.function_requirements {
        checks.check_def(row.function)?;
        for requirement in &row.requirements {
            checks.check_type(requirement.policy_type)?;
            checks.check_type(requirement.element_type)?;
        }
    }
    for provider in &table.provider_impls {
        checks.check_type(provider.policy_type)?;
        checks.check_type(provider.element_type)?;
        validate_resolved_tensor_edge_policy(&provider.policy, checks)?;
    }
    validate_ordo_order_rows(table, checks)
}

/// Check shape-table keys, extent witnesses, and relation boundary tags.
///
/// Uniqueness is per row family, so one call/function may occur in distinct
/// families. Calls accept only call relations, stores only store relations, and
/// function rows neither. The families are not required to contain matching key
/// sets, and duplicate `proven_indexes` entries are accepted. A site's membership
/// does not prove it has the node kind suggested by the row's name. Success
/// preserves references and classification, not proof that runtime shape relations hold.
fn validate_shape_obligation_table(
    table: &crate::artifact::ShapeObligationTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut seen = FxHashSet::default();
    for row in &table.calls {
        if !seen.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate calls row".to_owned(),
            });
        }
        checks.check_hir(row.call)?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if relation.boundary != crate::artifact::ShapeRelationBoundaryWire::Call {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "call row contains a non-call relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.call_size_bindings {
        if !seen.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate call_size_bindings row".to_owned(),
            });
        }
        checks.check_hir(row.call)?;
        for binding in &row.bindings {
            checks.check_index(binding.witness)?;
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.functions {
        if !seen.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate functions row".to_owned(),
            });
        }
        checks.check_def(row.function)?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if matches!(
                relation.boundary,
                crate::artifact::ShapeRelationBoundaryWire::Call
                    | crate::artifact::ShapeRelationBoundaryWire::Store
            ) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "function row contains a call or store relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.stores {
        if !seen.insert(row.initializer) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate stores row".to_owned(),
            });
        }
        checks.check_hir(row.initializer)?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if relation.boundary != crate::artifact::ShapeRelationBoundaryWire::Store {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "store row contains a non-store relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.function_size_bindings {
        if !seen.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate function_size_bindings row".to_owned(),
            });
        }
        checks.check_def(row.function)?;
        for binding in &row.bindings {
            checks.check_index(binding.witness)?;
        }
    }
    for access in &table.proven_indexes {
        checks.check_hir(*access)?;
    }
    Ok(())
}

/// Check shape references in both symbolic endpoints, without evaluating the range.
///
/// Parameter-definition terms are not checked by this walker; no ordering,
/// arithmetic-domain, or kernel-admission property is established here.
fn validate_kernel_value_range(
    range: &crate::artifact::KernelValueRangeWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    /// Recurse through symbolic arithmetic solely to reach its shape-index leaves.
    fn validate_expression(
        expression: &crate::artifact::KernelRangeExprWire,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::KernelRangeExprWire as Range;
        match expression {
            Range::Shape(index) => checks.check_index(*index),
            Range::Add(lhs, rhs)
            | Range::Subtract(lhs, rhs)
            | Range::Multiply(lhs, rhs)
            | Range::FloorDivide(lhs, rhs)
            | Range::Minimum(lhs, rhs)
            | Range::Maximum(lhs, rhs) => {
                validate_expression(lhs, checks)?;
                validate_expression(rhs, checks)
            }
            // Only shape terms are checked here; constant values and parameter
            // definition identities pass through without further validation.
            Range::Constant(_) | Range::Parameter(_) => Ok(()),
        }
    }

    validate_expression(&range.minimum, checks)?;
    validate_expression(&range.maximum, checks)
}

/// Check decoded HIR, snapshots, semantic facts, and presentation before reconstruction.
///
/// `type_count` and `interner_len` must equal this artifact's snapshot lengths;
/// callers derive them from `artifact.types.type_count()` and `artifact.interner.len()`.
/// Index bounds come directly from the artifact. These supplied counts are used
/// as bounds without checking their equality to the snapshots. No live type table
/// or interner is needed, and no artifact data is changed. Empty tables and missing
/// optional HIR fields are allowed unless a checked reference requires their contents.
/// Header version/shape and source-identity checks are the caller's responsibility;
/// calling this function directly does not apply either codec's wire gates.
/// Reconstruction additionally requires seeded primitives and a valid
/// unspecified-shape cache, checked by `TypeTable::from_snapshot` rather than here.
///
/// Registries are collected before references are checked, so forward references
/// and gaps in allocated IDs are allowed. Interner uniqueness and transparent
/// type-chain checks precede presentation matching. Nested providers receive
/// separate checking contexts rather than borrowing the consumer's arenas.
/// Success covers the implemented walks, not full typing, definition uniqueness,
/// node-kind correctness for every side-table key, or general graph acyclicity.
///
/// # Errors
///
/// Returns the first detected `HirArtifactError::DanglingIndex` for a missing
/// reference, `HirArtifactError::InvalidPresentation` for inconsistent authored
/// forms/anchors, or `HirArtifactError::MalformedSnapshot` for structural defects
/// such as duplicate interner strings, cyclic transparent chains, duplicate
/// checked table keys, or unsupported imported field initializers. Errors are
/// values for the codec to propagate or wrap; no diagnostics are emitted here.
/// The order of checks is an implementation detail, not a stable error-priority
/// contract when an artifact contains several independent defects.
///
/// # Panics
///
/// There is no deliberate panic path when the companion snapshots are coherent.
/// Recursive tree, type-form, and eligibility-graph walks have no depth limit;
/// this is not a resource-exhaustion guard for arbitrary input.
pub(crate) fn validate_referential_integrity(
    artifact: &HirArtifact,
    type_count: usize,
    interner_len: usize,
) -> Result<(), HirArtifactError> {
    use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

    /// Check the type witness of a generic default when present.
    ///
    /// `None` is no default; a `Magnitudo` default is a literal with no arena edge.
    fn validate_type_param_default(
        default: Option<&radix_types::SemanticGenericParamDefault>,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        if let Some(radix_types::SemanticGenericParamDefault::Typus(ty)) = default {
            checks.check_type(*ty)?;
        }
        Ok(())
    }

    /// Check a HIR generic parameter's identity, name, constraint, and optional default.
    ///
    /// Definition membership was collected from the owner; this does not prove
    /// default compatibility or satisfaction of the declared constraint.
    fn validate_type_param(
        tp: &radix_hir::HirTypeParam,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_def(tp.def_id)?;
        checks.check_symbol(tp.name)?;
        match &tp.constraint {
            radix_hir::HirTypeParamConstraint::Any => {}
            radix_hir::HirTypeParamConstraint::OneOf(tys) => {
                for ty in tys {
                    checks.check_type(*ty)?;
                }
            }
            radix_hir::HirTypeParamConstraint::Implet(bounds) => {
                for bound in bounds {
                    checks.check_def(bound.contract)?;
                    for ty in &bound.args {
                        checks.check_type(*ty)?;
                    }
                }
            }
        }
        validate_type_param_default(tp.default.as_ref(), checks)
    }

    /// Check constraint references in type-arena and exported function signatures.
    ///
    /// `Any` and empty constraint lists add no references. Contract membership and
    /// type bounds do not establish that a bound is satisfied or names an interface.
    fn validate_generic_param_constraint(
        constraint: &radix_types::TypeParamConstraint,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match constraint {
            radix_types::TypeParamConstraint::Any => {}
            radix_types::TypeParamConstraint::OneOf(tys) => {
                for ty in tys {
                    checks.check_type(*ty)?;
                }
            }
            radix_types::TypeParamConstraint::Implet(bounds) => {
                for bound in bounds {
                    checks.check_def(bound.contract)?;
                    for ty in &bound.args {
                        checks.check_type(*ty)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate each item's IDs and annotations before its variant-specific payload.
    fn validate_items(
        items: &[radix_hir::HirItem],
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for item in items {
            checks.check_hir(item.id)?;
            checks.check_def(item.def_id)?;
            for ann in &item.annotations {
                validate_annotation(ann, checks)?;
            }
            validate_item_kind(&item.kind, checks)?;
        }
        Ok(())
    }

    /// Check callable types, names, defaults, optional body, and test-metadata symbols.
    ///
    /// Missing return/error annotations or bodies are allowed; this is not a
    /// declaration-completeness check or a requirement that every function be executable.
    fn validate_function(
        func: &radix_hir::HirFunction,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(func.name)?;
        for tp in &func.type_params {
            validate_type_param(tp, checks)?;
        }
        for param in &func.params {
            checks.check_def(param.def_id)?;
            checks.check_symbol(param.name)?;
            checks.check_type(param.ty)?;
            if let Some(ref init) = param.default {
                validate_expr(init, checks)?;
            }
        }
        if let Some(ref cli_args) = func.cli_args {
            checks.check_def(cli_args.def_id)?;
            checks.check_symbol(cli_args.name)?;
            checks.check_type(cli_args.ty)?;
            if let Some(ref init) = cli_args.default {
                validate_expr(init, checks)?;
            }
        }
        if let Some(ty) = func.ret_ty {
            checks.check_type(ty)?;
        }
        if let Some(ty) = func.err_ty {
            checks.check_type(ty)?;
        }
        if let Some(ref body) = func.body {
            validate_block(body, checks)?;
        }
        if let Some(ref test_meta) = func.test {
            checks.check_symbol(test_meta.name)?;
            for sym in &test_meta.suite_path {
                checks.check_symbol(*sym)?;
            }
            for m in &test_meta.modifiers {
                match m {
                    radix_hir::HirTestModifier::Omitte(s)
                    | radix_hir::HirTestModifier::Futurum(s)
                    | radix_hir::HirTestModifier::Tag(s)
                    | radix_hir::HirTestModifier::SolumIn(s) => checks.check_symbol(*s)?,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Dispatch declaration payload checks without resolving imports or evaluating constants.
    ///
    /// Constants are checked through their current `value` only. The registries
    /// also include `statica.authored`, but this validation walk does not inspect
    /// that retained pre-folding subtree's symbol/type/reference payloads.
    fn validate_item_kind(
        kind: &HirItemKind,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match kind {
            HirItemKind::Function(func) => {
                validate_function(func, checks)?;
            }
            HirItemKind::Struct(s) => {
                validate_struct_item(s, checks)?;
            }
            HirItemKind::Enum(e) => {
                validate_enum_item(e, checks)?;
            }
            HirItemKind::Interface(iface) => {
                validate_interface_item(iface, checks)?;
            }
            HirItemKind::TypeAlias(a) => {
                checks.check_symbol(a.name)?;
                for tp in &a.type_params {
                    validate_type_param(tp, checks)?;
                }
                checks.check_type(a.ty)?;
            }
            HirItemKind::Schema(schema) => {
                checks.check_symbol(schema.name)?;
                for col in &schema.columns {
                    checks.check_symbol(col.name)?;
                    checks.check_symbol(col.source)?;
                    checks.check_type(col.ty)?;
                }
            }
            HirItemKind::Constant(c) => {
                checks.check_symbol(c.name)?;
                if let Some(ty) = c.ty {
                    checks.check_type(ty)?;
                }
                validate_expr(&c.value, checks)?;
            }
            HirItemKind::Import(imp) => {
                checks.check_symbol(imp.path)?;
                for item in &imp.items {
                    checks.check_def(item.def_id)?;
                    checks.check_symbol(item.name)?;
                    if let Some(a) = item.alias {
                        checks.check_symbol(a)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Check local fields, methods, and implemented-contract references in one context.
    fn validate_struct_item(
        item: &radix_hir::HirStruct,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for field in &item.fields {
            checks.check_def(field.def_id)?;
            checks.check_symbol(field.name)?;
            checks.check_type(field.ty)?;
            for ann in &field.annotations {
                validate_annotation(ann, checks)?;
            }
            if let Some(ref init) = field.init {
                validate_expr(init, checks)?;
            }
        }
        for method in &item.methods {
            checks.check_def(method.def_id)?;
            for ann in &method.annotations {
                validate_annotation(ann, checks)?;
            }
            validate_function(&method.func, checks)?;
        }
        for contract in &item.implements {
            checks.check_def(contract.contract)?;
            for arg in &contract.args {
                checks.check_type(*arg)?;
            }
        }
        Ok(())
    }

    /// Check enum variants and both shared and variant-specific field types/names.
    fn validate_enum_item(
        item: &radix_hir::HirEnum,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for field in &item.commune_fields {
            checks.check_symbol(field.name)?;
            checks.check_type(field.ty)?;
        }
        for variant in &item.variants {
            checks.check_def(variant.def_id)?;
            checks.check_symbol(variant.name)?;
            for field in &variant.fields {
                checks.check_symbol(field.name)?;
                checks.check_type(field.ty)?;
            }
        }
        Ok(())
    }

    /// Check required signatures and availability text, without validating implementations.
    fn validate_interface_item(
        item: &radix_hir::HirInterface,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for method in &item.methods {
            for a in &method.availability {
                let radix_hir::HirAvailability::Nondum { target, reason } = a;
                if let Some(t) = target {
                    checks.check_symbol(*t)?;
                }
                if let Some(r) = reason {
                    checks.check_symbol(*r)?;
                }
            }
            checks.check_symbol(method.name)?;
            for param in &method.params {
                checks.check_def(param.def_id)?;
                checks.check_symbol(param.name)?;
                checks.check_type(param.ty)?;
                if let Some(ref init) = param.default {
                    validate_expr(init, checks)?;
                }
            }
            if let Some(ty) = method.ret_ty {
                checks.check_type(ty)?;
            }
            if let Some(ty) = method.err_ty {
                checks.check_type(ty)?;
            }
        }
        Ok(())
    }

    /// Check statements and the optional tail; absent local types/initializers are legal.
    fn validate_block(
        block: &radix_hir::HirBlock,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for stmt in &block.statements {
            checks.check_hir(stmt.id)?;
            match &stmt.kind {
                HirStatementKind::Local(local) => {
                    checks.check_def(local.def_id)?;
                    checks.check_symbol(local.name)?;
                    if let Some(site) = &local.await_store
                        && let Some(slot) = site.slot
                    {
                        checks.check_symbol(slot)?;
                    }
                    if let Some(ty) = local.ty {
                        checks.check_type(ty)?;
                    }
                    if let Some(ref init) = local.init {
                        validate_expr(init, checks)?;
                    }
                }
                HirStatementKind::Expr(expr)
                | HirStatementKind::Redde(Some(expr))
                | HirStatementKind::ReddeFilum(Some(expr)) => {
                    validate_expr(expr, checks)?;
                }
                HirStatementKind::IncDec(inc) => {
                    validate_expr(&inc.target, checks)?;
                }
                HirStatementKind::Custodi(cust) => {
                    for clause in &cust.clauses {
                        validate_expr(&clause.cond, checks)?;
                        validate_block(&clause.body, checks)?;
                    }
                }
                HirStatementKind::Rumpe
                | HirStatementKind::Perge
                | HirStatementKind::Tacet
                | HirStatementKind::Redde(None)
                | HirStatementKind::ReddeFilum(None) => {}
            }
        }
        if let Some(ref expr) = block.expr {
            validate_expr(expr, checks)?;
        }
        Ok(())
    }

    /// Check the expression's identity, optional type, and references in the listed arms.
    ///
    /// Optional fields are checked when present, not required to be populated.
    /// Recovery expressions are accepted here; rejection before emission belongs
    /// to semantic/consumer gates, not this representation-integrity walk. Literal
    /// checks cover string, ASCII, octet, and regex symbols, but do not currently
    /// inspect the exact-decimal `FloatText::text` symbol.
    fn validate_expr(
        expr: &radix_hir::HirExpression,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_hir(expr.id)?;
        if let Some(ty) = expr.ty {
            checks.check_type(ty)?;
        }
        match &expr.kind {
            HirExpressionKind::Reduction {
                source,
                coordinates,
                group,
                filum,
                binding,
                body,
                identity,
                ..
            } => {
                validate_expr(source, checks)?;
                for (id, name) in coordinates {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some((id, name)) = filum {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some((id, name)) = binding {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some(group) = group {
                    validate_expr(group, checks)?;
                }
                if let Some(body) = body {
                    validate_block(body, checks)?;
                }
                if let Some(identity) = identity {
                    validate_expr(identity, checks)?;
                }
            }
            HirExpressionKind::Scan {
                source,
                coordinates,
                group,
                filum,
                binding,
                body,
                ..
            } => {
                validate_expr(source, checks)?;
                for (id, name) in coordinates {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                checks.check_def(filum.0)?;
                checks.check_symbol(filum.1)?;
                checks.check_def(binding.0)?;
                checks.check_symbol(binding.1)?;
                if let Some(group) = group {
                    validate_expr(group, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::Sort {
                source,
                binding,
                body,
                ..
            } => {
                validate_expr(source, checks)?;
                if let Some((id, name)) = binding {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some(body) = body {
                    validate_block(body, checks)?;
                }
            }
            HirExpressionKind::Path(def_id) => checks.check_def(*def_id)?,
            HirExpressionKind::Literal(lit) => match lit {
                radix_hir::HirLiteral::String(s)
                | radix_hir::HirLiteral::Ascii(s)
                | radix_hir::HirLiteral::Octeti(s)
                | radix_hir::HirLiteral::Regex(s, None) => checks.check_symbol(*s)?,
                radix_hir::HirLiteral::Regex(s, Some(f)) => {
                    checks.check_symbol(*s)?;
                    checks.check_symbol(*f)?;
                }
                _ => {}
            },
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                validate_expr(lhs, checks)?;
                validate_expr(rhs, checks)?;
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Cede(inner)
            | HirExpressionKind::Reddet(inner)
            | HirExpressionKind::Tacebit(inner)
            | HirExpressionKind::Yield(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Praefixum(inner) => {
                validate_expr(inner, checks)?;
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                validate_expr(callee, checks)?;
                for ty in type_args {
                    checks.check_type(*ty)?;
                }
                for arg in args {
                    if let Some(n) = arg.name {
                        checks.check_symbol(n)?;
                    }
                    validate_expr(&arg.expr, checks)?;
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                validate_expr(target, checks)?;
                validate_expr(value, checks)?;
            }
            HirExpressionKind::SinkInto { sink, item } => {
                validate_expr(sink, checks)?;
                validate_expr(item, checks)?;
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                validate_expr(call, checks)?;
                for selector in selected_arguments {
                    validate_expr(selector, checks)?;
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
                validate_expr(receiver, checks)?;
                checks.check_symbol(*method)?;
                for ty in type_args {
                    checks.check_type(*ty)?;
                }
                for arg in args {
                    if let Some(n) = arg.name {
                        checks.check_symbol(n)?;
                    }
                    validate_expr(&arg.expr, checks)?;
                }
            }
            HirExpressionKind::Field(target, field) => {
                validate_expr(target, checks)?;
                checks.check_symbol(*field)?;
            }
            HirExpressionKind::Index(target, index) => {
                validate_expr(target, checks)?;
                validate_expr(index, checks)?;
            }
            HirExpressionKind::OptionalChain(base, chain) => {
                validate_expr(base, checks)?;
                match chain {
                    radix_hir::HirOptionalChainKind::Member(s) => checks.check_symbol(*s)?,
                    radix_hir::HirOptionalChainKind::Index(e) => {
                        validate_expr(e, checks)?;
                    }
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            if let Some(n) = arg.name {
                                checks.check_symbol(n)?;
                            }
                            validate_expr(&arg.expr, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::Marked { expr, .. } => validate_expr(expr, checks)?,
            HirExpressionKind::NonNull(base, chain) => {
                validate_expr(base, checks)?;
                match chain {
                    radix_hir::HirNonNullKind::Value => {}
                    radix_hir::HirNonNullKind::Member(s) => checks.check_symbol(*s)?,
                    radix_hir::HirNonNullKind::Index(e) => {
                        validate_expr(e, checks)?;
                    }
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            if let Some(n) = arg.name {
                                checks.check_symbol(n)?;
                            }
                            validate_expr(&arg.expr, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::Block(block) => {
                validate_block(block, checks)?;
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                validate_expr(cond, checks)?;
                validate_block(then_block, checks)?;
                if let Some(cape) = then_catch {
                    checks.check_def(cape.binding_def_id)?;
                    checks.check_symbol(cape.binding_name)?;
                    if let Some(ty) = cape.binding_ty {
                        checks.check_type(ty)?;
                    }
                    validate_block(&cape.body, checks)?;
                }
                if let Some(else_block) = else_block {
                    validate_block(else_block, checks)?;
                }
            }
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => {
                for s in scrutinees {
                    validate_expr(s, checks)?;
                }
                for arm in arms {
                    for pat in &arm.patterns {
                        validate_pattern(pat, checks)?;
                    }
                    validate_expr(&arm.body, checks)?;
                }
            }
            HirExpressionKind::Loop(body) => {
                validate_block(body, checks)?;
            }
            HirExpressionKind::Dum(cond, body) => {
                validate_expr(cond, checks)?;
                validate_block(body, checks)?;
            }
            HirExpressionKind::Itera {
                coordinates,
                binding: def_id,
                binding_name: sym,
                iter: iterable,
                body,
                ..
            } => {
                for (coordinate_def_id, coordinate_name) in coordinates {
                    checks.check_def(*coordinate_def_id)?;
                    checks.check_symbol(*coordinate_name)?;
                }
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
                validate_expr(iterable, checks)?;
                validate_block(body, checks)?;
            }
            HirExpressionKind::IteraLockstep {
                sources,
                coordinates,
                bindings,
                body,
                ..
            } => {
                for (coordinate_def_id, coordinate_name) in coordinates {
                    checks.check_def(*coordinate_def_id)?;
                    checks.check_symbol(*coordinate_name)?;
                }
                for (binding_def_id, binding_name) in bindings {
                    checks.check_def(*binding_def_id)?;
                    checks.check_symbol(*binding_name)?;
                }
                for source in sources {
                    validate_expr(source, checks)?;
                }
                validate_block(body, checks)?;
            }
            // Product binders are declared by this expression rather than local
            // statements, but their names still belong to the same interner.
            HirExpressionKind::IteraRange {
                ranges,
                bindings,
                body,
                ..
            } => {
                for (binding_def_id, binding_name) in bindings {
                    checks.check_def(*binding_def_id)?;
                    checks.check_symbol(*binding_name)?;
                }
                for range in ranges {
                    validate_expr(range, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::Intervallum {
                start, end, step, ..
            } => {
                validate_expr(start, checks)?;
                validate_expr(end, checks)?;
                if let Some(s) = step {
                    validate_expr(s, checks)?;
                }
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                validate_expr(target, checks)?;
                validate_expr(source, checks)?;
                if let Some(recovery) = recovery {
                    validate_expr(recovery, checks)?;
                }
            }
            HirExpressionKind::Array(elements) => {
                for elem in elements {
                    match elem {
                        radix_hir::HirArrayElement::Expr(e)
                        | radix_hir::HirArrayElement::Spread(e) => {
                            validate_expr(e, checks)?;
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(def_id, fields) => {
                checks.check_def(*def_id)?;
                for (sym, e) in fields {
                    checks.check_symbol(*sym)?;
                    validate_expr(e, checks)?;
                }
            }
            HirExpressionKind::Tuple(elements, type_args) => {
                for e in elements {
                    validate_expr(e, checks)?;
                }
                if let Some(tas) = type_args {
                    for ty in tas {
                        checks.check_type(*ty)?;
                    }
                }
            }
            HirExpressionKind::Scribe(_, args) => {
                for a in args {
                    validate_expr(a, checks)?;
                }
            }
            HirExpressionKind::Scriptum(template, args) => {
                checks.check_symbol(*template)?;
                for a in args {
                    validate_expr(a, checks)?;
                }
            }
            HirExpressionKind::Adfirma(expr, msg) => {
                validate_expr(expr, checks)?;
                if let Some(m) = msg {
                    validate_expr(m, checks)?;
                }
            }
            HirExpressionKind::Panic(expr) | HirExpressionKind::Throw(expr) => {
                validate_expr(expr, checks)?;
            }
            HirExpressionKind::Handled { body, catch } => {
                validate_block(body, checks)?;
                checks.check_def(catch.binding_def_id)?;
                checks.check_symbol(catch.binding_name)?;
                if let Some(ty) = catch.binding_ty {
                    checks.check_type(ty)?;
                }
                validate_block(&catch.body, checks)?;
            }
            HirExpressionKind::Trap(body) => {
                validate_block(body, checks)?;
            }
            HirExpressionKind::CallDefault {
                body,
                default,
                err_ty,
            } => {
                validate_block(body, checks)?;
                validate_expr(default, checks)?;
                if let Some(ty) = err_ty {
                    checks.check_type(*ty)?;
                }
            }
            HirExpressionKind::Clausura(params, ret_ty, err_ty, body) => {
                for param in params {
                    checks.check_def(param.def_id)?;
                    checks.check_symbol(param.name)?;
                    checks.check_type(param.ty)?;
                    if let Some(ref init) = param.default {
                        validate_expr(init, checks)?;
                    }
                }
                if let Some(ty) = ret_ty {
                    checks.check_type(*ty)?;
                }
                if let Some(ty) = err_ty {
                    checks.check_type(*ty)?;
                }
                validate_expr(body, checks)?;
            }
            HirExpressionKind::Verte {
                source,
                target,
                entries,
            } => {
                validate_expr(source, checks)?;
                checks.check_type(*target)?;
                if let Some(entries) = entries {
                    for entry in entries {
                        match &entry.key {
                            radix_hir::HirObjectKey::Ident(s)
                            | radix_hir::HirObjectKey::String(s) => checks.check_symbol(*s)?,
                            radix_hir::HirObjectKey::Computed(e)
                            | radix_hir::HirObjectKey::Spread(e) => {
                                validate_expr(e, checks)?;
                            }
                        }
                        if let Some(ref v) = entry.value {
                            validate_expr(v, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::Conversio {
                route,
                source,
                target,
                params,
                recovery,
                implicit,
            } => {
                match route {
                    Some(radix_hir::HirConversioRoute::Function { def_id, .. }) => {
                        checks.check_def(*def_id)?;
                    }
                    Some(radix_hir::HirConversioRoute::Ordo { members, .. }) => {
                        for member in members {
                            checks.check_def(member.variant)?;
                            checks.check_symbol(member.name)?;
                        }
                    }
                    None => {}
                }
                if let Some(site) = implicit
                    && let Some(slot) = site.slot
                {
                    checks.check_symbol(slot)?;
                }
                validate_expr(source, checks)?;
                match target {
                    radix_hir::HirConversioTarget::Type(ty) => checks.check_type(*ty)?,
                    radix_hir::HirConversioTarget::Intervallum(e) => {
                        validate_expr(e, checks)?;
                    }
                }
                for sym in params {
                    checks.check_symbol(*sym)?;
                }
                if let Some(r) = recovery {
                    validate_expr(r, checks)?;
                }
            }
            HirExpressionKind::Widen { operand, from, to } => {
                validate_expr(operand, checks)?;
                checks.check_type(*from)?;
                checks.check_type(*to)?;
            }
            HirExpressionKind::Ad { route, opener } => {
                checks.check_symbol(*route)?;
                if let Some(o) = opener {
                    validate_expr(o, checks)?;
                }
            }
            HirExpressionKind::TypeCheck { expr, ty, .. } => {
                validate_expr(expr, checks)?;
                checks.check_type(*ty)?;
            }
            HirExpressionKind::Format { value, spec } => {
                checks.check_symbol(*spec)?;
                validate_expr(value, checks)?;
            }
            HirExpressionKind::Insere(path) => {
                checks.check_symbol(*path)?;
            }
            HirExpressionKind::Vacua
            | HirExpressionKind::ReadLine(_)
            | HirExpressionKind::Error => {}
        }
        Ok(())
    }

    /// Recurse through binding/variant patterns and check selected IDs and literal symbols.
    ///
    /// A type-test's optional binding is checked, but its tested type and candidate
    /// variant are not. Literal checks use the same string/regex subset as the
    /// expression walker and do not inspect `FloatText::text`. Pattern constructor
    /// membership is not independent evidence of a declaration, because collection
    /// accepts variant-pattern IDs into the registry.
    fn validate_pattern(
        pat: &radix_hir::HirPattern,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match pat {
            radix_hir::HirPattern::Binding(def_id, sym) => {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
            }
            radix_hir::HirPattern::Alias(def_id, sym, inner) => {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
                validate_pattern(inner, checks)?;
            }
            radix_hir::HirPattern::Variant(def_id, subpatterns) => {
                checks.check_variant_def(*def_id)?;
                checks.check_def(*def_id)?;
                for sp in subpatterns {
                    validate_pattern(sp, checks)?;
                }
            }
            radix_hir::HirPattern::Literal(lit) | radix_hir::HirPattern::NegatedLiteral(lit) => {
                match lit {
                    radix_hir::HirLiteral::String(s)
                    | radix_hir::HirLiteral::Ascii(s)
                    | radix_hir::HirLiteral::Octeti(s)
                    | radix_hir::HirLiteral::Regex(s, None) => checks.check_symbol(*s)?,
                    radix_hir::HirLiteral::Regex(s, Some(f)) => {
                        checks.check_symbol(*s)?;
                        checks.check_symbol(*f)?;
                    }
                    _ => {}
                }
            }
            radix_hir::HirPattern::TypeTest {
                candidate, binding, ..
            } => {
                if let Some(def_id) = candidate {
                    checks.check_variant_def(*def_id)?;
                    checks.check_def(*def_id)?;
                }
                if let Some((def_id, sym)) = binding {
                    checks.check_def(*def_id)?;
                    checks.check_symbol(*sym)?;
                }
            }
            radix_hir::HirPattern::Or(patterns) => {
                for pattern in patterns {
                    validate_pattern(pattern, checks)?;
                }
            }
            radix_hir::HirPattern::Wildcard => {}
        }
        Ok(())
    }

    /// Check annotation text, optional contract identity, and referenced field payloads.
    ///
    /// Numeric/boolean constants and `Nihil` need no lookup; expression values
    /// use the same HIR context as the annotation's owner.
    fn validate_annotation(
        ann: &radix_hir::HirAnnotation,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(ann.family)?;
        if let Some(def_id) = ann.contract_id {
            checks.check_def(def_id)?;
        }
        for field in &ann.fields {
            checks.check_symbol(field.name)?;
            match &field.value {
                radix_hir::HirAnnotationValue::Expr(e) => {
                    validate_expr(e, checks)?;
                }
                radix_hir::HirAnnotationValue::Type(ty) => checks.check_type(*ty)?,
                radix_hir::HirAnnotationValue::Symbol(s)
                | radix_hir::HirAnnotationValue::String(s) => checks.check_symbol(*s)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Check owner/attachment coherence and selected authored-form witnesses.
    ///
    /// Source anchors are independent of semantic `HirId`s. An owner's absent
    /// semantic link is legal, but a present one must resolve. Await-assignment
    /// records must name awaited declarations, and repeated checked witness keys
    /// are refused so reconstruction cannot silently overwrite them. Missing
    /// authored type records are allowed; present ones must agree with HIR.
    /// Other presentation families are only partially covered: this function is
    /// not an exhaustive validation of every witness vector in `HirPresentation`.
    /// It does not require spans or anchors to describe actual source bytes;
    /// no source buffer is available to establish that relationship.
    fn validate_presentation(
        artifact: &HirArtifact,
        presentation: &radix_hir::HirPresentation,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        // Owner anchor ids must be unique. Each owner's semantic back-ref,
        // when present, must resolve to an in-tree node (HirId) or a known
        // definition (DefId); a dangling back-ref is a sidecar corruption.
        let mut owner_ids: FxHashSet<u32> = FxHashSet::default();
        for owner in &presentation.owners {
            if !owner_ids.insert(owner.id.0) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "duplicate_owner_anchor",
                    anchor: owner.id.0,
                });
            }
            match &owner.semantic {
                Some(radix_hir::HirOwnerRef::Hir(id)) => checks.check_hir(*id)?,
                Some(radix_hir::HirOwnerRef::Def(def_id)) => checks.check_def(*def_id)?,
                None => {}
            }
        }

        let mut await_bindings = AwaitBindingCollector::default();
        radix_hir::visit::walk_program(&mut await_bindings, &artifact.hir);
        let mut await_assignment_defs = FxHashSet::default();
        for def_id in &presentation.await_assignment_bindings {
            checks.check_def(*def_id)?;
            if !await_bindings.defs.contains(def_id) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "await_assignment_binding_not_awaited",
                    anchor: def_id.0,
                });
            }
            if !await_assignment_defs.insert(*def_id) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "duplicate_await_assignment_binding",
                    anchor: def_id.0,
                });
            }
        }
        for def_id in &presentation.compile_time_locals {
            checks.check_def(*def_id)?;
        }
        for def_id in &presentation.kernel_head_defs {
            checks.check_def(*def_id)?;
        }
        for binding in &presentation.function_modifier_bindings {
            checks.check_def(binding.local)?;
        }
        validate_presentation_attachments(presentation, &owner_ids, checks)?;

        validate_presentation_structural_ends(presentation)?;

        let check_symbol = |sym| checks.check_symbol(sym);
        let check_hir = |hir_id| checks.check_hir(hir_id);
        let check_def = |def_id| checks.check_def(def_id);
        let check_type = |ty| checks.check_type(ty);
        let check_index = |index| checks.check_index(index);
        validate_authored_type_records(
            artifact,
            presentation,
            &check_symbol,
            &check_hir,
            &check_def,
            &check_type,
            &check_index,
        )?;
        validate_conversation_constructor(artifact, &check_def)?;

        // Each by-label `iuncta` read annotates exactly one rewritten index
        // node. A dangling or duplicated id is a producer defect: emission
        // would otherwise silently keep the numeric spelling.
        let mut label_access_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        for access in &presentation.tuple_label_accesses {
            checks.check_symbol(access.label)?;
            checks.check_hir(access.expr_id)?;
            if !label_access_ids.insert(access.expr_id) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "duplicate_tuple_label_access",
                    anchor: access.expr_id.0,
                });
            }
        }

        // Each template application records its authored holes at most once.
        let mut template_hole_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        for holes in &presentation.template_holes {
            checks.check_symbol(holes.template)?;
            checks.check_hir(holes.expr)?;
            for (label, _) in &holes.labeled_actuals {
                checks.check_symbol(*label)?;
            }
            if !template_hole_ids.insert(holes.expr) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "duplicate_template_holes",
                    anchor: holes.expr.0,
                });
            }
        }

        Ok(())
    }

    // ── Type arena walk helper ──────────────────────────────────────────

    /// Check immediate references stored in a type slot, not recursive type equivalence.
    ///
    /// Every slot is visited separately by the caller, avoiding recursive expansion
    /// of nominal definitions. Scalar widths, inference markers, and error sentinels
    /// have no checked references here and are not rejected for their semantic state.
    fn validate_type(
        ty: &radix_types::Type,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match ty {
            radix_types::Type::Primitive(_)
            | radix_types::Type::TensorEdgePolicy(_)
            | radix_types::Type::SizedNumeric(_, _)
            | radix_types::Type::ModularWord(_)
            | radix_types::Type::Bits(_)
            | radix_types::Type::SaturatingWord(_)
            | radix_types::Type::RangedInt { .. }
            | radix_types::Type::PolicyFloat(_, _)
            | radix_types::Type::SizedInstans(_)
            | radix_types::Type::Infer(_)
            | radix_types::Type::InferUnion(_)
            | radix_types::Type::MarkerHole { .. }
            | radix_types::Type::Error => {}
            radix_types::Type::Array(t)
            | radix_types::Type::Set(t)
            | radix_types::Type::Promissum(t)
            | radix_types::Type::Cursor(t)
            | radix_types::Type::Queue(t)
            | radix_types::Type::Stack(t)
            | radix_types::Type::Atomic(t)
            | radix_types::Type::Intervallum(t, _)
            | radix_types::Type::Option(t)
            | radix_types::Type::Ref(_, t) => {
                checks.check_type(*t)?;
            }
            radix_types::Type::PromissumFailable(t, e) | radix_types::Type::AsyncCursor(t, e) => {
                checks.check_type(*t)?;
                checks.check_type(*e)?;
            }
            radix_types::Type::Map(k, v) | radix_types::Type::Ledger(k, v) => {
                checks.check_type(*k)?;
                checks.check_type(*v)?;
            }
            radix_types::Type::Record(fields) => {
                for (&sym, &tid) in fields {
                    checks.check_symbol(sym)?;
                    checks.check_type(tid)?;
                }
            }
            radix_types::Type::RangedArray { element, .. } => {
                checks.check_type(*element)?;
            }
            radix_types::Type::Tensor(t, i)
            | radix_types::Type::Vector(t, i)
            | radix_types::Type::Matrix(t, i)
            | radix_types::Type::Sparsa(t, i)
            | radix_types::Type::BoundedArray {
                element: t,
                capacity: i,
            }
            | radix_types::Type::BoundedQueue {
                element: t,
                capacity: i,
            }
            | radix_types::Type::BoundedStack {
                element: t,
                capacity: i,
            } => {
                checks.check_type(*t)?;
                checks.check_index(*i)?;
            }
            radix_types::Type::BoundedTextus { capacity }
            | radix_types::Type::BoundedAscii { capacity }
            | radix_types::Type::BoundedOcteti { capacity } => {
                checks.check_index(*capacity)?;
            }
            radix_types::Type::Struct(d)
            | radix_types::Type::Enum(d)
            | radix_types::Type::Interface(d) => {
                checks.check_def(*d)?;
            }
            radix_types::Type::Alias(d, t) => {
                checks.check_def(*d)?;
                checks.check_type(*t)?;
            }
            radix_types::Type::Func(sig) => {
                checks.check_type(sig.ret)?;
                if let Some(et) = sig.err {
                    checks.check_type(et)?;
                }
                for param in &sig.type_params {
                    validate_generic_param_constraint(&param.constraint, checks)?;
                    if let Some(radix_types::SemanticGenericParamDefault::Typus(ty)) = param.default
                    {
                        checks.check_type(ty)?;
                    }
                    checks.check_symbol(param.name)?;
                }
                for pt in &sig.params {
                    checks.check_type(pt.ty)?;
                }
            }
            radix_types::Type::Param(name) => {
                checks.check_symbol(*name)?;
            }
            radix_types::Type::Applied(base, args) => {
                checks.check_type(*base)?;
                for arg in args {
                    match arg {
                        radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                        radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                    }
                }
            }
            radix_types::Type::Union(members)
            | radix_types::Type::Intersection(members)
            | radix_types::Type::Tuple(members) => {
                for m in members {
                    checks.check_type(*m)?;
                }
            }
        }
        Ok(())
    }

    // ── Resolver snapshot walk helper ───────────────────────────────────

    /// Field initializers cross the interface as a restricted expression tree.
    ///
    /// Symbols and types have already been mapped to the importer's arenas, but
    /// `HirId`s still belong to the exporter and are deliberately not checked.
    /// Literals, `Vacua`, unary/binary expressions, arrays, tuples, `Scriptum`, and
    /// `Verte` recurse through this same allowlist. Inferred array elements and all
    /// other expression forms return `MalformedSnapshot`, even if their references
    /// would be in bounds. This prevents foreign definition uses from being treated
    /// as valid local HIR; it does not evaluate an initializer or typecheck operators.
    fn validate_field_init(
        expr: &radix_hir::HirExpression,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use radix_hir::{HirArrayElement, HirLiteral, HirObjectKey};
        if let Some(ty) = expr.ty {
            checks.check_type(ty)?;
        }
        match &expr.kind {
            HirExpressionKind::Literal(literal) => match literal {
                HirLiteral::String(sym) | HirLiteral::Ascii(sym) | HirLiteral::Octeti(sym) => {
                    checks.check_symbol(*sym)
                }
                HirLiteral::FloatText { text, .. } => checks.check_symbol(*text),
                HirLiteral::Regex(pattern, flags) => {
                    checks.check_symbol(*pattern)?;
                    flags.map_or(Ok(()), |flags| checks.check_symbol(flags))
                }
                _ => Ok(()),
            },
            HirExpressionKind::Vacua => Ok(()),
            HirExpressionKind::Unary(_, inner) => validate_field_init(inner, checks),
            HirExpressionKind::Binary(_, left, right) => {
                validate_field_init(left, checks)?;
                validate_field_init(right, checks)
            }
            HirExpressionKind::Array(items) => {
                for item in items {
                    match item {
                        HirArrayElement::Expr(inner) | HirArrayElement::Spread(inner) => {
                            validate_field_init(inner, checks)?;
                        }
                        HirArrayElement::Infer(_) => return Err(unsupported_field_init()),
                    }
                }
                Ok(())
            }
            HirExpressionKind::Tuple(items, arguments) => {
                for item in items {
                    validate_field_init(item, checks)?;
                }
                for argument in arguments.iter().flatten() {
                    checks.check_type(*argument)?;
                }
                Ok(())
            }
            HirExpressionKind::Scriptum(template, items) => {
                checks.check_symbol(*template)?;
                for item in items {
                    validate_field_init(item, checks)?;
                }
                Ok(())
            }
            HirExpressionKind::Verte {
                source,
                target,
                entries,
            } => {
                checks.check_type(*target)?;
                validate_field_init(source, checks)?;
                for entry in entries.iter().flatten() {
                    match &entry.key {
                        HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                            checks.check_symbol(*name)?;
                        }
                        HirObjectKey::Computed(inner) | HirObjectKey::Spread(inner) => {
                            validate_field_init(inner, checks)?;
                        }
                    }
                    if let Some(value) = &entry.value {
                        validate_field_init(value, checks)?;
                    }
                }
                Ok(())
            }
            _ => Err(unsupported_field_init()),
        }
    }

    /// Keep unsupported initializer syntax distinct from an individual dangling reference.
    fn unsupported_field_init() -> HirArtifactError {
        HirArtifactError::MalformedSnapshot {
            kind: "file interface field initializer",
            detail: "expression form is outside the definition-free initializer surface".to_owned(),
        }
    }

    /// Check exported signatures, nominal payloads, and imported proof/body contracts.
    ///
    /// All checked symbols, types, and nominal definitions use the importing
    /// context. A missing library identity is legal; a present one needs a nonempty
    /// provider string and module-path vector, not necessarily nonempty segments.
    /// Field initializers use the restricted walker because their node IDs still
    /// belong to the exporter.
    ///
    /// Eligibility and device member keys must each be unique within their own
    /// contract list and name a function export. `ScalarF32V1` requires a source
    /// body channel and a nongeneric, synchronous, nongenerator, nonfailable f32
    /// signature with owned, required, non-`sponte` f32 parameters. Zero parameters
    /// are allowed. This is a signature/tag check, not validation of a source body.
    /// Device contracts accept source or missing bodies; canonical bodies need
    /// nonempty template bytes; template validity and device-mode compatibility
    /// are not verified here.
    /// Ordinary export-name uniqueness and export-kind consistency beyond these
    /// checks are not established by this walk. Availability and folded-constant
    /// payload vectors are not inspected. Imported struct implementation rows
    /// check argument types but not the implemented contract's definition ID.
    fn validate_file_interface_snapshot(
        iface: &crate::artifact::FileInterfaceSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::{DeviceBodyChannelWire, FileExportSnapshot};

        let mut device_members = std::collections::BTreeSet::new();
        let mut eligibility_members = std::collections::BTreeSet::new();
        // An ordinary eligibility proof is independent of an authored device role.
        // Check its source/signature surface rather than requiring a device-contract row.
        for (member, contract) in &iface.eligibility_contracts {
            checks.check_symbol(*member)?;
            let signature = iface.exports.iter().find_map(|(name, export)| {
                if name != member {
                    return None;
                }
                match export {
                    FileExportSnapshot::Function(sig) => Some(sig),
                    _ => None,
                }
            });
            // Inspect the stored carrier directly: aliases and other wrappers do
            // not establish the concrete scalar signature this proof tag requires.
            let scalar = |ty: radix_types::TypeId| {
                matches!(
                    checks.types.get(ty.0 as usize),
                    Some(radix_types::Type::SizedNumeric(
                        radix_types::Primitive::Fractus,
                        radix_types::NumericWidth::F32
                    ))
                )
            };
            let signature_valid = signature.is_some_and(|sig| {
                sig.type_params.is_empty()
                    && !sig.is_async
                    && !sig.is_generator
                    && sig.err.is_none()
                    && scalar(sig.ret)
                    && sig.params.iter().all(|param| {
                        scalar(param.ty)
                            && param.mode == radix_types::SemanticParamMode::Owned
                            && !param.optional
                            && !param.sponte
                    })
            });
            let proof_valid = match contract.proof {
                crate::artifact::EligibilityProofWire::ScalarF32V1 => {
                    matches!(contract.body, DeviceBodyChannelWire::Source) && signature_valid
                }
            };
            if !eligibility_members.insert(member.0) || !proof_valid {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "EligibilityContract",
                    detail: "eligibility proof must name one concrete scalar-f32 source callable"
                        .to_owned(),
                });
            }
        }
        for (member, contract) in &iface.device_contracts {
            checks.check_symbol(*member)?;
            if !device_members.insert(member.0)
                || !iface.exports.iter().any(|(name, export)| {
                    name == member && matches!(export, FileExportSnapshot::Function(_))
                })
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "DeviceContract",
                    detail: "device contract must name one exported function".to_owned(),
                });
            }
            if matches!(&contract.body, DeviceBodyChannelWire::Canonical { template, .. } if template.is_empty())
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "DeviceContract",
                    detail: "canonical device body must have template bytes".to_owned(),
                });
            }
        }
        for member in &iface.const_members {
            checks.check_symbol(*member)?;
        }
        for (canonical, projected) in &iface.canonical_exports {
            checks.check_symbol(*canonical)?;
            checks.check_symbol(*projected)?;
        }
        if let Some(identity) = &iface.identity
            && (identity.provider.is_empty() || identity.module_path.is_empty())
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "file interface identity",
                detail: "a library identity names a provider and a module path".to_owned(),
            });
        }
        for (sym, export) in &iface.exports {
            checks.check_symbol(*sym)?;
            match export {
                FileExportSnapshot::Function(sig) => {
                    checks.check_type(sig.ret)?;
                    if let Some(et) = sig.err {
                        checks.check_type(et)?;
                    }
                    for param in &sig.type_params {
                        checks.check_symbol(param.name)?;
                        validate_generic_param_constraint(&param.constraint, checks)?;
                        if let Some(radix_types::SemanticGenericParamDefault::Typus(ty)) =
                            param.default
                        {
                            checks.check_type(ty)?;
                        }
                    }
                    for pt in &sig.params {
                        checks.check_type(pt.ty)?;
                    }
                }
                FileExportSnapshot::Type { ty, def_id } => {
                    checks.check_type(*ty)?;
                    if let Some(d) = def_id {
                        checks.check_def(*d)?;
                    }
                }
                FileExportSnapshot::Enum {
                    def_id,
                    ty,
                    variants,
                    shared_fields,
                } => {
                    checks.check_def(*def_id)?;
                    checks.check_type(*ty)?;
                    if !matches!(
                        checks.types.get(ty.0 as usize),
                        Some(radix_types::Type::Enum(type_def)) if type_def == def_id
                    ) {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "resolver",
                            detail: format!(
                                "enum export definition id {} does not match its enum type",
                                def_id.0
                            ),
                        });
                    }
                    for field in shared_fields {
                        checks.check_symbol(field.name)?;
                        checks.check_type(field.ty)?;
                        if let Some(init) = &field.init {
                            validate_field_init(init, checks)?;
                        }
                    }
                    for variant in variants {
                        checks.check_def(variant.def_id)?;
                        checks.check_symbol(variant.name)?;
                        for field in &variant.fields {
                            checks.check_symbol(field.name)?;
                            checks.check_type(field.ty)?;
                            if let Some(init) = &field.init {
                                validate_field_init(init, checks)?;
                            }
                        }
                    }
                }
                FileExportSnapshot::Struct {
                    def_id,
                    ty,
                    type_params,
                    fields,
                    methods,
                    implements,
                    ..
                } => {
                    checks.check_def(*def_id)?;
                    checks.check_type(*ty)?;
                    for param in type_params {
                        checks.check_symbol(*param)?;
                    }
                    for field in fields {
                        checks.check_symbol(field.name)?;
                        checks.check_type(field.ty)?;
                        if let Some(init) = &field.init {
                            validate_field_init(init, checks)?;
                        }
                    }
                    for contract in implements {
                        for arg in &contract.args {
                            checks.check_type(*arg)?;
                        }
                    }
                    for method in methods {
                        checks.check_def(method.def_id)?;
                        checks.check_symbol(method.name)?;
                        checks.check_symbol(method.surface_name)?;
                        checks.check_type(method.sig.ret)?;
                        if let Some(error_ty) = method.sig.err {
                            checks.check_type(error_ty)?;
                        }
                        for param in &method.sig.type_params {
                            checks.check_symbol(param.name)?;
                            validate_generic_param_constraint(&param.constraint, checks)?;
                            if let Some(radix_types::SemanticGenericParamDefault::Typus(ty)) =
                                param.default
                            {
                                checks.check_type(ty)?;
                            }
                        }
                        for param in &method.sig.params {
                            checks.check_type(param.ty)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Recurse into embedded provider units with fresh local checking contexts.
    ///
    /// Each unit supplies its own snapshots, resolver, HIR, generic calls, and
    /// shape/policy facts; consumer arena lengths cannot validate these references.
    /// `Failed` markers carry no unit to inspect and are skipped without turning
    /// that recorded provider failure into an error from this integrity walk.
    /// Map keys and failure messages are opaque strings, not resolved import paths
    /// or evidence that a provider can be loaded or executed.
    /// Providers have no presentation sidecar or consumer-only top-level tables.
    /// Their definition registry is built from that provider's HIR and resolver
    /// with an empty library registry; unlike the root registry, it is not extended
    /// with definitions from nested providers. Nested units are then checked in
    /// turn, and a failure in any unit aborts the enclosing artifact's validation.
    fn validate_nested_providers(
        units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::ProviderCarriageEntryWire;

        for entry in units.values() {
            let ProviderCarriageEntryWire::Unit(provider) = entry else {
                continue;
            };
            let provider = provider.as_ref();
            let libraries = radix_hir::LibraryRegistry::default();
            let def_registry =
                collect_def_registry_for_parts(&provider.hir, &libraries, &provider.resolver);
            let hir_registry = collect_hir_registry_for_hir(&provider.hir, std::iter::empty());
            let variant_registry = collect_variant_registry(&provider.hir, &provider.resolver);
            let checks = IntegrityChecks {
                types: provider.types.types(),
                def_registry: &def_registry,
                variant_registry: &variant_registry,
                hir_registry: &hir_registry,
                type_count: provider.types.type_count(),
                interner_len: provider.interner.len(),
                index_count: provider.types.indices().len(),
            };
            validate_interner(&provider.interner)?;
            validate_type_chains(&provider.types)?;
            validate_items(&provider.hir.items, &checks)?;
            if let Some(entry) = &provider.hir.entry {
                validate_block(entry, &checks)?;
            }
            for annotation in &provider.hir.entry_annotations {
                validate_annotation(annotation, &checks)?;
            }
            if let Some(name) = provider.hir.entry_args_name {
                checks.check_symbol(name)?;
            }
            for ty in provider.types.types() {
                validate_type(ty, &checks)?;
            }
            validate_indices(&provider.types, &checks)?;
            validate_resolver(&provider.resolver, &checks)?;
            validate_generic_calls(&provider.resolved_generic_calls, &checks)?;
            validate_tensor_edge_policy_ids(&provider.tensor_edge_policies, &checks)?;
            validate_shape_obligation_table(&provider.shape_obligations, &checks)?;
            validate_nested_providers(&provider.nested)?;
        }
        Ok(())
    }

    /// Check the serialized resolver subset, not resolution or namespace lookup.
    ///
    /// Imported nominal exports supply registry identities; conversion rows merely
    /// reference existing functions. `fn_def_id == None` adds no function-reference
    /// check; both source and destination types are still checked. Qualified-name
    /// strings are not re-resolved, and list order/duplicate keys are not checked.
    /// Namespace-export binding keys are checked, but their member-symbol lists
    /// and the ambiguous-imported-nominal name list are not inspected.
    /// Unserialized resolver state is rebuilt by the module driver.
    fn validate_resolver(
        resolver: &crate::artifact::ResolverSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for (sym, _) in &resolver.namespace_exports {
            checks.check_symbol(*sym)?;
        }
        for (sym, iface) in &resolver.file_interfaces {
            checks.check_symbol(*sym)?;
            validate_file_interface_snapshot(iface, checks)?;
        }
        for sym in &resolver.used_namespaces {
            checks.check_symbol(*sym)?;
        }
        for (def_id, sym) in &resolver.module_bindings {
            checks.check_def(*def_id)?;
            checks.check_symbol(*sym)?;
        }
        for ((_, sym), ty) in &resolver.imported_nominal_types {
            checks.check_symbol(*sym)?;
            checks.check_type(*ty)?;
        }
        for row in &resolver.conversion_rows {
            if let Some(fn_def_id) = row.fn_def_id {
                checks.check_def(fn_def_id)?;
            }
            checks.check_type(row.source)?;
            checks.check_type(row.destination)?;
        }

        Ok(())
    }

    /// Check immediate extent-expression edges and runtime source identities.
    ///
    /// Positional parameter/argument sources contain no checked arena references.
    /// Binding/expression sources use sparse membership; field paths use symbols.
    /// `Literal`, `Infer`, and `Unspecified` add no references and are accepted;
    /// this is not a requirement that every extent be solved before transport.
    /// No extent arithmetic, axis-range, or index-graph acyclicity is proved here.
    fn validate_indices(
        types: &radix_types::TypeTableSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for index in types.indices() {
            match index {
                radix_types::IndexExpr::Tuple(children) => {
                    for child in children {
                        checks.check_index(*child)?;
                    }
                }
                radix_types::IndexExpr::Param(symbol) => checks.check_symbol(*symbol)?,
                radix_types::IndexExpr::Affine { base, .. } => checks.check_index(*base)?,
                radix_types::IndexExpr::Divide { numerator, .. } => {
                    checks.check_index(*numerator)?;
                }
                radix_types::IndexExpr::Runtime(source) => match source {
                    radix_types::RuntimeExtentId::ScalarBinding(binding)
                    | radix_types::RuntimeExtentId::TensorBindingAxis { binding, .. } => {
                        checks.check_def(*binding)?;
                    }
                    radix_types::RuntimeExtentId::TensorFieldAxis {
                        binding, fields, ..
                    } => {
                        checks.check_def(*binding)?;
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::FunctionParameterFieldAxis { fields, .. }
                    | radix_types::RuntimeExtentId::CallArgumentFieldAxis { fields, .. } => {
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::ExpressionFieldAxis {
                        expression,
                        fields,
                        ..
                    } => {
                        checks.check_hir(radix_hir::HirId(*expression))?;
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::ScalarExpression { expression }
                    | radix_types::RuntimeExtentId::ExpressionAxis { expression, .. } => {
                        checks.check_hir(radix_hir::HirId(*expression))?;
                    }
                    radix_types::RuntimeExtentId::ScalarParameter { .. }
                    | radix_types::RuntimeExtentId::CallArgumentAxis { .. }
                    | radix_types::RuntimeExtentId::FunctionParameterAxis { .. } => {}
                },
                radix_types::IndexExpr::Literal(_)
                | radix_types::IndexExpr::Infer(_)
                | radix_types::IndexExpr::Unspecified => {}
            }
        }

        Ok(())
    }

    /// Check generic binding names and kind-tagged type/size witnesses.
    ///
    /// The optional callee identity, call span, binding order, and duplicate rows
    /// are not checked here; empty bindings need no arena data.
    fn validate_generic_calls(
        calls: &[radix_types::ResolvedGenericCall],
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for row in calls {
            for binding in &row.bindings {
                checks.check_symbol(binding.name)?;
                match binding.witness {
                    radix_types::GenericWitness::Typus(ty) => checks.check_type(ty)?,
                    radix_types::GenericWitness::Magnitudo(xi) => checks.check_index(xi)?,
                }
            }
        }

        Ok(())
    }

    // Collect identities before checking uses: declarations need not precede
    // references in serialized order.
    let def_registry = collect_def_registry(artifact);

    // HirId registry: collect every HirId-bearing node in the tree (items +
    // statements + expressions) into a membership-test set. HirIds are
    // allocated by a monotonic counter in the lowerer, but error recovery
    // discards partially-constructed nodes, leaving gaps in the ID space.
    // A count-based bound would false-positive on those gaps; only a
    // membership test is correct.
    let hir_registry = collect_hir_registry(artifact);

    let variant_registry = collect_variant_registry(&artifact.hir, &artifact.resolver);
    let checks = IntegrityChecks {
        types: artifact.types.types(),
        def_registry: &def_registry,
        variant_registry: &variant_registry,
        hir_registry: &hir_registry,
        type_count,
        interner_len,
        index_count: artifact.types.indices().len(),
    };

    // ── Top-level validation ───────────────────────────────────────────

    validate_interner(&artifact.interner)?;
    validate_type_chains(&artifact.types)?;

    // The HIR walk checks references, not whether analysis completed successfully.
    validate_items(&artifact.hir.items, &checks)?;
    if let Some(ref entry) = artifact.hir.entry {
        validate_block(entry, &checks)?;
    }
    for ann in &artifact.hir.entry_annotations {
        validate_annotation(ann, &checks)?;
    }
    if let Some(sym) = artifact.hir.entry_args_name {
        checks.check_symbol(sym)?;
    }

    // Builtin-role tags are carried facts; membership does not recompute their roles.
    for (def_id, _) in &artifact.gpu_builtins {
        checks.check_def(*def_id)?;
    }

    // Facts must keep their callable/capture/type references through reconstruction.
    // Entry facts have no callable key; neither branch recomputes effects or captures.
    for (def_id, fact) in &artifact.function_facts.entries {
        checks.check_def(*def_id)?;
        for edge in &fact.call_edges {
            checks.check_def(*edge)?;
        }
        for capture in &fact.captures {
            checks.check_def(capture.def_id)?;
        }
        for (pd, _mode) in &fact.param_modes {
            checks.check_def(*pd)?;
        }
        if let Some(ty) = fact.err_ty {
            checks.check_type(ty)?;
        }
    }
    if let Some(ref entry_fact) = artifact.function_facts.entry {
        for edge in &entry_fact.call_edges {
            checks.check_def(*edge)?;
        }
        for capture in &entry_fact.captures {
            checks.check_def(capture.def_id)?;
        }
        for (pd, _mode) in &entry_fact.param_modes {
            checks.check_def(*pd)?;
        }
        if let Some(ty) = entry_fact.err_ty {
            checks.check_type(ty)?;
        }
    }

    validate_kernel_eligibility(artifact, &checks)?;

    // Only local identities have numeric membership here; qualified names remain
    // wire strings rather than triggering cross-module resolution during validation.
    for use_wire in &artifact.resolved_uses {
        if let crate::artifact::ResolvedUseKeyWire::Local(def_id) = use_wire.key {
            checks.check_def(def_id)?;
        }
        if let Some(enclosing) = use_wire.enclosing {
            checks.check_def(enclosing)?;
        }
        if let Some(local) = use_wire.local {
            checks.check_def(local)?;
        }
    }

    // Library entries also supply registry membership, so these checks alone
    // do not establish that an exported definition has an in-tree declaration.
    for def_id in artifact.libraries.bindings.keys() {
        checks.check_def(*def_id)?;
    }
    for binding in artifact.libraries.bindings.values() {
        checks.check_def(binding.local_def_id)?;
    }
    for def_id in artifact.libraries.items.keys() {
        checks.check_def(*def_id)?;
    }
    for item in artifact.libraries.items.values() {
        checks.check_def(item.def_id)?;
    }
    for def_id in artifact.libraries.exports.keys() {
        checks.check_def(*def_id)?;
    }
    for (pair, _) in artifact.libraries.reexports.keys() {
        checks.check_def(*pair)?;
    }

    // CLI binding symbols become keys in the argument record. Validate all scopes,
    // including global and per-command groups, against this exact interner.
    if let Some(program) = &artifact.cli_program {
        let groups = std::iter::once((&program.global_options, &program.global_operands))
            .chain(std::iter::once((&program.options, &program.operands)))
            .chain(
                program
                    .commands
                    .iter()
                    .map(|command| (&command.options, &command.operands)),
            );
        for (options, operands) in groups {
            for option in options {
                checks.check_symbol(option.binding_symbol)?;
            }
            for operand in operands {
                checks.check_symbol(operand.binding_symbol)?;
            }
        }
    }

    // Conversion rows are uses of existing definitions, not declarations
    // that can establish their own membership in the registry.
    validate_resolver(&artifact.resolver, &checks)?;

    // Visit even unused arena slots: reconstruction retains the full snapshot, not
    // just the subset reachable from an expression's optional type.
    for ty in artifact.types.types() {
        validate_type(ty, &checks)?;
    }
    validate_indices(&artifact.types, &checks)?;

    // Persisted runtime guards keep their original sites and extent witnesses;
    // membership/boundary checks do not replace evaluating the guards at runtime.
    validate_shape_obligation_table(&artifact.shape_obligations, &checks)?;
    // Role IDs are carried selections, not roles rederived from declaration names.
    // None records no selected contract; binding vectors require membership only,
    // without checking uniqueness or whether each binding implements that role.
    {
        let roles = &artifact.contract_roles;
        for def_id in [roles.ordering, roles.closing, roles.sinking]
            .into_iter()
            .flatten()
        {
            checks.check_def(def_id)?;
        }
        for def_id in roles
            .ordering_bindings
            .iter()
            .chain(&roles.sinking_bindings)
        {
            checks.check_def(*def_id)?;
        }
    }

    // Kernel/target keys must be unique to preserve reports during rebuilding.
    // Callees and shape terms are checked here; reports are not recomputed and
    // parameter terms in symbolic ranges are not membership-checked.
    let mut requirement_kernels = FxHashSet::default();
    for kernel in &artifact.kernel_requirements.kernels {
        checks.check_def(kernel.def_id)?;
        if !requirement_kernels.insert(kernel.def_id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "kernel requirements",
                detail: format!("duplicate kernel row for DefId({})", kernel.def_id.0),
            });
        }
        let mut targets = FxHashSet::default();
        for report in &kernel.target_reports {
            if !targets.insert(report.target) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "kernel requirements",
                    detail: format!("duplicate target row for DefId({})", kernel.def_id.0),
                });
            }
            for callee in &report.callees {
                checks.check_def(*callee)?;
            }
            for condition in &report.extent_conditions {
                validate_kernel_value_range(&condition.range, &checks)?;
            }
            for failure in &report.failures {
                match failure {
                    crate::artifact::KernelRequirementFailureWire::CalleeNotAdmitted { callee } => {
                        checks.check_def(*callee)?;
                    }
                    crate::artifact::KernelRequirementFailureWire::IntermediateOutOfRange {
                        range,
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::StoreOutOfRange {
                        range,
                        ..
                    } => validate_kernel_value_range(range, &checks)?,
                    crate::artifact::KernelRequirementFailureWire::RecursiveCall
                    | crate::artifact::KernelRequirementFailureWire::UnsupportedIntegerWidth {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::UnsupportedFloatWidth {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::UnsupportedIntegerRange {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::DivideByZeroPossible {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::NegativeShiftCountPossible {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::TensorEdgePolicyDeferred {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::SaturatingLoweringDeferred {
                        ..
                    }
                    | crate::artifact::KernelRequirementFailureWire::OptionFRequired { .. } => {}
                }
            }
        }
    }

    // Root policy tables rebuild keyed maps and sets, so duplicate identities
    // would silently discard facts. Dispatch calls require limes contexts, and
    // shifted markers require provenance; the reverse directions are not required.
    // Carried providers use the narrower reference-only helper above instead.
    let edge_policies = &artifact.tensor_edge_policies;
    let mut policy_calls = FxHashSet::default();
    for row in &edge_policies.calls {
        checks.check_hir(row.call)?;
        if !policy_calls.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate call row for HirId({})", row.call.0),
            });
        }
        validate_resolved_tensor_edge_policy(&row.policy, &checks)?;
        if !edge_policies
            .limes_contexts
            .iter()
            .any(|(call, _)| *call == row.call)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "call row for HirId({}) has no edge-policy context",
                    row.call.0
                ),
            });
        }
    }
    let mut shifted_expressions = FxHashSet::default();
    for expression in &edge_policies.shifted_expressions {
        checks.check_hir(*expression)?;
        if !shifted_expressions.insert(*expression) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted expression HirId({})", expression.0),
            });
        }
        if !edge_policies
            .shifted_view_expressions
            .iter()
            .any(|(id, _)| id == expression)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "shifted expression HirId({}) has no provenance",
                    expression.0
                ),
            });
        }
    }
    let mut shifted_view_expressions = FxHashSet::default();
    for (expression, context) in &edge_policies.shifted_view_expressions {
        checks.check_hir(*expression)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !shifted_view_expressions.insert(*expression) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted-view expression HirId({})", expression.0),
            });
        }
    }
    let mut shifted_bindings = FxHashSet::default();
    for binding in &edge_policies.shifted_bindings {
        checks.check_def(*binding)?;
        if !shifted_bindings.insert(*binding) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted binding DefId({})", binding.0),
            });
        }
        if !edge_policies
            .shifted_view_bindings
            .iter()
            .any(|(id, _)| id == binding)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("shifted binding DefId({}) has no provenance", binding.0),
            });
        }
    }
    let mut shifted_view_bindings = FxHashSet::default();
    for (binding, context) in &edge_policies.shifted_view_bindings {
        checks.check_def(*binding)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !shifted_view_bindings.insert(*binding) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted-view binding DefId({})", binding.0),
            });
        }
    }
    let mut limes_contexts = FxHashSet::default();
    for (call, context) in &edge_policies.limes_contexts {
        checks.check_hir(*call)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !limes_contexts.insert(*call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate edge-policy context HirId({})", call.0),
            });
        }
    }
    let mut functions = FxHashSet::default();
    for row in &edge_policies.function_requirements {
        checks.check_def(row.function)?;
        if !functions.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "duplicate function requirement row for DefId({})",
                    row.function.0
                ),
            });
        }
        for requirement in &row.requirements {
            checks.check_type(requirement.policy_type)?;
            checks.check_type(requirement.element_type)?;
        }
    }
    let mut providers = FxHashSet::default();
    for provider in &edge_policies.provider_impls {
        checks.check_type(provider.policy_type)?;
        checks.check_type(provider.element_type)?;
        if !providers.insert((provider.policy_type, provider.element_type, provider.rank)) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: "duplicate concrete provider identity".to_owned(),
            });
        }
        validate_resolved_tensor_edge_policy(&provider.policy, &checks)?;
        if matches!(
            provider.policy,
            crate::artifact::ResolvedTensorEdgePolicyWire::Deferred { .. }
        ) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: "concrete provider catalog contains a deferred policy".to_owned(),
            });
        }
    }
    validate_ordo_order_rows(edge_policies, &checks)?;
    validate_nested_providers(&artifact.provider_units)?;

    // Presentation matching follows type-chain validation because authored
    // named forms may follow alias, reference, and application chains.
    validate_presentation(artifact, &artifact.presentation, &checks)?;

    // Provenance identities must survive loading; these checks do not rerun
    // borrow analysis or prove the truth of the recorded region relationships.
    for row in &artifact.capability_provenance.functions {
        checks.check_def(row.function)?;
        match row.returned_borrow {
            crate::artifact::ReturnedBorrowWire::None => {}
            crate::artifact::ReturnedBorrowWire::Parameter(def_id)
            | crate::artifact::ReturnedBorrowWire::Definition(def_id) => {
                checks.check_def(def_id)?;
            }
        }
        for relationship in &row.required_regions {
            checks.check_def(relationship.from)?;
            checks.check_def(relationship.to)?;
        }
        for last_use in &row.last_uses {
            checks.check_def(last_use.borrower)?;
            checks.check_hir(last_use.site)?;
        }
    }

    // Generic witnesses retain their kind; a size ID must not be interpreted as a
    // type ID merely because the two dense arenas happen to have similar lengths.
    validate_generic_calls(&artifact.resolved_generic_calls, &checks)?;

    // Backward companions are generated later, so their reserved identity
    // family, rather than an in-tree HIR declaration, is the acceptance
    // criterion. Their declared lane metadata also makes the identity available
    // to ordinary references. Selected parameter symbols, lane/companion
    // compatibility, and duplicate primal rows are not checked by this loop.
    for entry in &artifact.radix_lanes {
        checks.check_def(entry.def_id)?;
        if let Some(backward) = &entry.backward {
            checks.check_symbol(backward.companion_name)?;
            checks.check_companion_def(backward.companion_def_id)?;
        }
    }

    Ok(())
}

/// Check attachment ownership, comment symbols, and optional entry/region anchors.
///
/// `owner_ids` must come from the already uniqueness-checked owner inventory.
/// Owners may have no attachment; attachments may not share or invent an owner.
/// Empty leading-trivia lists are legal. This checks ownership and symbol bounds,
/// not trivia ordering, source-span containment, or the anchor's owner kind.
fn validate_presentation_attachments(
    presentation: &radix_hir::HirPresentation,
    owner_ids: &FxHashSet<u32>,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    // Prevent reconstruction from overwriting one owner's trivia with another
    // attachment; comment text must still resolve in the same interner.
    let mut attached_anchors: FxHashSet<u32> = FxHashSet::default();
    for attachment in &presentation.attachments {
        if !owner_ids.contains(&attachment.anchor.0) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: attachment.anchor.0,
                arena_size: owner_ids.len(),
            });
        }
        if !attached_anchors.insert(attachment.anchor.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_attachment_owner",
                anchor: attachment.anchor.0,
            });
        }
        for trivia in &attachment.leading {
            if let radix_hir::HirTrivia::CommentLine { text, .. } = trivia {
                checks.check_symbol(*text)?;
            }
        }
    }

    // The entry-start anchor, when present, must name a registered owner.
    if let Some(anchor) = presentation.entry_start_anchor.as_ref()
        && !owner_ids.contains(&anchor.0)
    {
        return Err(HirArtifactError::DanglingIndex {
            kind: "HirSourceAnchorId",
            index: anchor.0,
            arena_size: owner_ids.len(),
        });
    }

    // Region text shares the artifact interner; its optional anchor shares
    // the presentation owner namespace rather than the semantic ID namespace.
    if let Some(region) = presentation.region.as_ref() {
        checks.check_symbol(region.name)?;
        for line in &region.doc {
            checks.check_symbol(*line)?;
        }
        if let Some(anchor) = region.anchor.as_ref()
            && !owner_ids.contains(&anchor.0)
        {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: anchor.0,
                arena_size: owner_ids.len(),
            });
        }
    }

    Ok(())
}

/// Check uniqueness and owner consistency of block/program end anchors.
///
/// Ends without trivia need no owner record. Owner uniqueness is checked by the
/// caller; this helper checks collisions and the end-kind relationships below.
/// `BlockEnd` owners need membership in the combined block/program end set, while
/// `ProgramEnd` owners must match the program end exactly. Matching these records
/// to the HIR blocks' own `end` fields or to source spans is not checked here.
fn validate_presentation_structural_ends(
    presentation: &radix_hir::HirPresentation,
) -> Result<(), HirArtifactError> {
    // Structural ends (block ends + program end) must be anchor-consistent
    // with the owners registry. Lowering allocates every anchor from one
    // arena, so end ids are unique and never shared with a non-end owner;
    // an end that carries trivia is registered as an end owner. ProgramEnd
    // owners must match the program end; BlockEnd owners are checked against
    // the combined end-ID set. Trivia-free ends legitimately have no owner record
    // (owners are registered only when trivia exists), so an end id absent
    // from the registry is legal.
    let mut end_ids: FxHashSet<u32> = FxHashSet::default();
    for end in &presentation.block_ends {
        if !end_ids.insert(end.id.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_block_end_anchor",
                anchor: end.id.0,
            });
        }
    }
    if !end_ids.insert(presentation.program_end.id.0) {
        return Err(HirArtifactError::InvalidPresentation {
            issue: "program_end_collides_with_block_end",
            anchor: presentation.program_end.id.0,
        });
    }
    for owner in &presentation.owners {
        match owner.kind {
            radix_hir::HirTriviaOwnerKind::BlockEnd => {
                if !end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "block_end_owner_without_end",
                        anchor: owner.id.0,
                    });
                }
            }
            radix_hir::HirTriviaOwnerKind::ProgramEnd => {
                if owner.id != presentation.program_end.id {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "program_end_owner_mismatch",
                        anchor: owner.id.0,
                    });
                }
            }
            _ => {
                if end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "end_anchor_reused_as_owner",
                        anchor: owner.id.0,
                    });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;

/// Check completeness and internal consistency of the root unit's eligibility report.
///
/// Each function item, struct method, and required interface method needs exactly
/// one keyed row. Extra rows are accepted if their IDs pass ordinary membership;
/// no entry-body row is required. This check does not run for carried providers,
/// whose persisted subset has no eligibility report.
///
/// `Proven` rows have no reasons. `Conditional` rows have a nonempty list containing
/// only `Generic` reasons; every other nonproven row also needs a reason. Both
/// proven and conditional rows may depend only on proven rows, and neither may
/// belong to a recursive dependency component or have a self-edge. Other statuses
/// can retain recursive or unresolved dependencies as explicit nonproof facts.
///
/// A dependency with no report row needs a matching `UnresolvedDependency` reason;
/// that target is intentionally not required to be a registered definition. Such
/// reasons must name actual dependency edges. `Dependency` reasons use ordinary
/// definition membership, and legality reasons need a nonempty diagnostic code.
/// The report's body analysis, dependency completeness, and diagnostic contents
/// are not verified here. Any inconsistency detected below returns
/// `HirArtifactError::MalformedSnapshot`; definition membership failures propagate
/// `HirArtifactError::DanglingIndex`. The artifact is never changed.
fn validate_kernel_eligibility(
    artifact: &HirArtifact,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use crate::artifact::{EligibilityReasonWire as R, EligibilityStatusWire as S};
    let malformed = |detail: String| HirArtifactError::MalformedSnapshot {
        kind: "kernel eligibility",
        detail,
    };
    // Build the complete row map before checking dependencies: serialized order
    // is not a call-graph ordering, and forward edges must remain valid.
    let mut rows = FxHashMap::default();
    for (id, row) in &artifact.kernel_eligibility.functions {
        checks.check_def(*id)?;
        if rows.insert(*id, row).is_some() {
            return Err(malformed(format!("duplicate callable DefId({})", id.0)));
        }
    }
    // Required interface signatures are callable identities even without a body.
    // The report must retain their nonproof state rather than treating absence as success.
    let mut required = Vec::new();
    for item in &artifact.hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Function(_) => required.push(item.def_id),
            radix_hir::HirItemKind::Struct(strukt) => {
                required.extend(strukt.methods.iter().map(|method| method.def_id));
            }
            radix_hir::HirItemKind::Interface(interface) => {
                required.extend(interface.methods.iter().map(|method| method.def_id));
            }
            _ => {}
        }
    }
    for id in required {
        if !rows.contains_key(&id) {
            return Err(malformed(format!("missing callable DefId({})", id.0)));
        }
    }
    for (id, row) in &artifact.kernel_eligibility.functions {
        if row.status == S::Proven && !row.reasons.is_empty() {
            return Err(malformed(format!(
                "proven callable DefId({}) has missing proofs",
                id.0
            )));
        }
        if row.status == S::Conditional
            && (row.reasons.is_empty()
                || !row
                    .reasons
                    .iter()
                    .all(|reason| matches!(reason, R::Generic)))
        {
            return Err(malformed(format!(
                "conditional callable DefId({}) has no generic condition",
                id.0
            )));
        }
        if row.status != S::Proven && row.reasons.is_empty() {
            return Err(malformed(format!(
                "nonproven callable DefId({}) has no reason",
                id.0
            )));
        }
        // Conditional means only generic work remains; it cannot hide a missing
        // callee proof. Rejected/unproven rows may keep unresolved targets explicitly.
        for dependency in &row.dependencies {
            if !rows.contains_key(dependency) && !row.reasons.iter().any(|reason| matches!(reason, R::UnresolvedDependency(target) if target == dependency)) {
                return Err(malformed(format!("call edge DefId({}) has no proof or unresolved reason", dependency.0)));
            }
            if matches!(row.status, S::Proven | S::Conditional)
                && !rows
                    .get(dependency)
                    .is_some_and(|callee| callee.status == S::Proven)
            {
                return Err(malformed(format!(
                    "proven callable DefId({}) has unproven dependency",
                    id.0
                )));
            }
        }
        for reason in &row.reasons {
            match reason {
                R::Dependency(target) => {
                    checks.check_def(*target)?;
                }
                R::UnresolvedDependency(target) if !row.dependencies.contains(target) => {
                    return Err(malformed(format!(
                        "unresolved DefId({}) is not a call edge",
                        target.0
                    )));
                }
                R::Legality(error) if error.code.is_empty() => {
                    return Err(malformed(
                        "legality reason has no diagnostic code".to_owned(),
                    ));
                }
                _ => {}
            }
        }
    }
    // Status/reason checks alone could accept a cycle of mutually proven rows.
    // SCCs expose mutual recursion; singleton components still need a self-edge
    // check. Missing-row successors are graph leaves, not newly established proofs.
    let nodes = rows.keys().copied().collect();
    let edges: FxHashMap<_, _> = rows
        .iter()
        .map(|(id, row)| (*id, row.dependencies.clone()))
        .collect();
    let components = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
    let mut sizes = FxHashMap::<usize, usize>::default();
    for component in components.values() {
        *sizes.entry(*component).or_default() += 1;
    }
    for (id, row) in rows {
        let recursive = sizes[&components[&id]] > 1 || row.dependencies.contains(&id);
        if matches!(row.status, S::Proven | S::Conditional) && recursive {
            return Err(malformed(format!(
                "proven callable DefId({}) has recursive dependency",
                id.0
            )));
        }
    }
    Ok(())
}
