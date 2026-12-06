//! Authored type-site inventory and presentation-form validation.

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
            radix_hir::HirExpressionKind::Ascribe { target, .. } => {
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
            radix_hir::HirExpressionKind::Conversion {
                target: radix_hir::HirConversionTarget::Type(ty),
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
            radix_hir::HirExpressionKind::Closure(params, ret, err, _) => {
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
                if matches!(receiver.kind, radix_hir::HirExpressionKind::Empty) =>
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
        let pattern_ty = match pattern {
            radix_hir::HirPattern::TypeTest { ty, .. } => Some(*ty),
            _ => None,
        };
        if let (Some(owner), Some(ty)) = (self.current_expr, pattern_ty) {
            register_type_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Hir(owner),
                radix_hir::HirTypeSlot::PatternType,
                ty,
            );
        }
        radix_hir::visit::walk_pattern(self, pattern);
    }
}

/// Collect HIR type sites, including slots retained by rewritten constructors.
///
/// Presentation-only discard sites are added separately by the caller.
fn collect_type_site_registry(
    hir: &radix_hir::HirModule,
    inferred_constructor_ids: impl IntoIterator<Item = radix_hir::HirId>,
) -> FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId> {
    let mut collector = TypeSiteCollector::new();
    collector
        .inferred_constructor_ids
        .extend(inferred_constructor_ids);
    radix_hir::visit::walk_program(&mut collector, hir);
    collector.sites
}

/// Add typed discard sites, which have no local node in HIR.
fn register_discard_type_sites(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, radix_types::TypeId>,
    discards: &[radix_hir::HirDiscardBinding],
) {
    for discard in discards {
        if let Some(ty) = discard.ty {
            register_type_site(
                sites,
                radix_hir::HirOwnerRef::Hir(discard.expr_id),
                radix_hir::HirTypeSlot::DiscardBinding,
                ty,
            );
        }
    }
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
                | crate::artifact::FileExportSnapshot::Enum { def_id, .. }
                | crate::artifact::FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } => {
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
pub(super) fn collect_generic_alias_params(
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
                    radix_types::Primitive::Int,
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
                radix_hir::HirTypeFormArg::Size(_)
                | radix_hir::HirTypeFormArg::Range(_)
                | radix_hir::HirTypeFormArg::Policy(_) => {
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
            radix_types::AppliedArg::Policy(expected) => match (arg, expected) {
                (
                    radix_hir::HirTypeFormArg::Policy(
                        radix_types::GenericPolicyArg::Policy(actual)
                        | radix_types::GenericPolicyArg::Param(actual),
                    ),
                    radix_types::GenericPolicyArg::Policy(sym)
                    | radix_types::GenericPolicyArg::Param(sym),
                ) if *actual == sym => {
                    check_symbol(sym)?;
                }
                (radix_hir::HirTypeFormArg::Policy(_), _) => {
                    return Err(type_presentation_issue("named_argument_witness", site));
                }
                (_, _) => {
                    return Err(type_presentation_issue("named_argument_kind", site));
                }
            },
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
                    Some(radix_types::SemanticGenericParamDefault::Type(expected)),
                    radix_types::AppliedArg::Type(actual),
                ) => expected == actual,
                (
                    Some(radix_types::SemanticGenericParamDefault::Size(expected)),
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
pub(super) fn validate_conversation_constructor(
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
            radix_types::IndexExpr::Add {
                lhs: left_lhs,
                rhs: left_rhs,
            },
            radix_types::IndexExpr::Add {
                lhs: right_lhs,
                rhs: right_rhs,
            },
        )
        | (
            radix_types::IndexExpr::Subtract {
                lhs: left_lhs,
                rhs: left_rhs,
            },
            radix_types::IndexExpr::Subtract {
                lhs: right_lhs,
                rhs: right_rhs,
            },
        ) => {
            alias_index_expression_matches(types, *left_lhs, *right_lhs, seen)
                && alias_index_expression_matches(types, *left_rhs, *right_rhs, seen)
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
            // `ascii<size _>` is a nongeneric alias with a fresh inference extent at each use.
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
        | (Some(radix_types::Type::Promise(left)), Some(radix_types::Type::Promise(right)))
        | (Some(radix_types::Type::Cursor(left)), Some(radix_types::Type::Cursor(right)))
        | (Some(radix_types::Type::Atomic(left)), Some(radix_types::Type::Atomic(right)))
        | (Some(radix_types::Type::Complex(left)), Some(radix_types::Type::Complex(right)))
        | (Some(radix_types::Type::Option(left)), Some(radix_types::Type::Option(right)))
        | (Some(radix_types::Type::Ref(_, left)), Some(radix_types::Type::Ref(_, right))) => {
            pair(*left, *right)
        }
        (
            Some(radix_types::Type::Map(left_key, left_value)),
            Some(radix_types::Type::Map(right_key, right_value)),
        )
        | (
            Some(radix_types::Type::PromiseFailable(left_key, left_value)),
            Some(radix_types::Type::PromiseFailable(right_key, right_value)),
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
                | radix_types::Type::Sparse(left, left_shape),
            ),
            Some(
                radix_types::Type::Tensor(right, right_shape)
                | radix_types::Type::Vector(right, right_shape)
                | radix_types::Type::Matrix(right, right_shape)
                | radix_types::Type::Sparse(right, right_shape),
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
                    Some(radix_types::Type::Sparse(..)),
                    Some(radix_types::Type::Sparse(..)),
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
pub(super) fn generic_alias_body_matches(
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
            | radix_types::Type::Promise(body_child)
            | radix_types::Type::Cursor(body_child)
            | radix_types::Type::Atomic(body_child)
            | radix_types::Type::Complex(body_child)
            | radix_types::Type::Option(body_child),
            radix_types::Type::Array(witness_child)
            | radix_types::Type::Queue(witness_child)
            | radix_types::Type::Stack(witness_child)
            | radix_types::Type::Set(witness_child)
            | radix_types::Type::Promise(witness_child)
            | radix_types::Type::Cursor(witness_child)
            | radix_types::Type::Atomic(witness_child)
            | radix_types::Type::Complex(witness_child)
            | radix_types::Type::Option(witness_child),
        ) => same_variant && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Range(body_child, body_step),
            radix_types::Type::Range(witness_child, witness_step),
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
            | radix_types::Type::Sparse(body_child, body_shape),
            radix_types::Type::Tensor(witness_child, witness_shape)
            | radix_types::Type::Vector(witness_child, witness_shape)
            | radix_types::Type::Matrix(witness_child, witness_shape)
            | radix_types::Type::Sparse(witness_child, witness_shape),
        ) => same_variant && body_shape == witness_shape && recurse(*body_child, *witness_child),
        (
            radix_types::Type::Map(body_key, body_value)
            | radix_types::Type::Ledger(body_key, body_value)
            | radix_types::Type::PromiseFailable(body_key, body_value)
            | radix_types::Type::AsyncCursor(body_key, body_value),
            radix_types::Type::Map(witness_key, witness_value)
            | radix_types::Type::Ledger(witness_key, witness_value)
            | radix_types::Type::PromiseFailable(witness_key, witness_value)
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
                        (
                            radix_types::AppliedArg::Policy(body),
                            radix_types::AppliedArg::Policy(witness),
                        ) => body == witness,
                        (
                            radix_types::AppliedArg::Type(_),
                            radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_),
                        )
                        | (
                            radix_types::AppliedArg::Size(_),
                            radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Policy(_),
                        )
                        | (
                            radix_types::AppliedArg::Policy(_),
                            radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Size(_),
                        ) => false,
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
pub(super) fn transparent_generic_alias_witness(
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
            | radix_hir::HirTypeFormArg::Range(_)
            | radix_hir::HirTypeFormArg::Policy(_) => None,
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
/// Named endpoints and unparseable/out-of-range literals return `None`; a named
/// endpoint is admitted by `validate_policy_range` through its symbol instead.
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
        radix_hir::HirRangeBound::Name { .. } | radix_hir::HirRangeBound::Affine { .. } => None,
    }
}

/// Compare one authored integer range with the witness's resolved bounds.
///
/// A named or affine endpoint names a size witness, whose snapshot the lowering
/// already resolved into the semantic range; here only its symbol is checked, and
/// the resolved type stands as the record of that resolution. Literal ranges must
/// reproduce the resolved bounds. Unbounded numerics require both infinities;
/// fixed-width carriers use the shared range resolver, preserving its
/// inclusive/exclusive endpoint interpretation.
fn validate_policy_range(
    form: &radix_hir::HirTypeForm,
    ty: &radix_types::Type,
    site: &radix_hir::HirTypeSite,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let [radix_hir::HirTypeFormArg::Range(range)] = form.args.as_slice() else {
        return Err(type_presentation_issue("policy_range_arity", site));
    };
    let mut sized_end = false;
    for bound in [&range.lo, &range.hi] {
        if let radix_hir::HirRangeBound::Name { name, .. }
        | radix_hir::HirRangeBound::Affine { name, .. } = bound
        {
            check_symbol(*name)?;
            sized_end = true;
        }
    }
    // A size-ended range was resolved against its witness while lowering, which
    // owns the width and emptiness checks; the interned range carries the result.
    if sized_end {
        return Ok(());
    }
    let (Some(lo), Some(hi)) = (range_endpoint(&range.lo), range_endpoint(&range.hi)) else {
        return Err(type_presentation_issue("policy_range_not_constant", site));
    };
    if matches!(
        ty,
        radix_types::Type::SizedNumeric(radix_types::Primitive::Int, width)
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
        radix_types::Type::SizedNumeric(radix_types::Primitive::Int, width)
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

/// Re-resolve the retained decimal endpoints at the witness's width, just
/// as lowering does. The high-bound bit pattern and inclusivity are separate.
fn validate_float_policy_range(
    args: &[radix_hir::HirTypeFormArg],
    width: radix_types::NumericWidth,
    bounds: (u64, u64, bool),
    site: &radix_hir::HirTypeSite,
) -> Result<(), HirArtifactError> {
    let [radix_hir::HirTypeFormArg::Range(range)] = args else {
        return Err(type_presentation_issue("policy_range_arity", site));
    };
    let endpoint = |bound: &radix_hir::HirRangeBound| match bound {
        radix_hir::HirRangeBound::Literal(text) => {
            text.parse::<f64>().ok().filter(|v| v.is_finite())
        }
        radix_hir::HirRangeBound::Unbounded { negative: true } => Some(f64::NEG_INFINITY),
        radix_hir::HirRangeBound::Unbounded { negative: false } => Some(f64::INFINITY),
        _ => None,
    };
    let (Some(lo), Some(hi)) = (endpoint(&range.lo), endpoint(&range.hi)) else {
        return Err(type_presentation_issue("policy_range_not_constant", site));
    };
    let (lo, hi) = radix_types::numeric_width::resolve_ranged_float(width, lo, hi, range.inclusive)
        .map_err(|_| type_presentation_issue("policy_range_witness", site))?;
    if (lo.to_bits(), hi.to_bits(), range.inclusive) != bounds {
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
        | radix_types::Type::BoundedBytes { capacity } => {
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
                radix_hir::HirTypeSlot::Parameter(_)
                | radix_hir::HirTypeSlot::AscriptionTarget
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
                    // Level 6 is `trapping<int, -∞ … ∞>` canonicalized to `i64`.
                    let policy_ok = level.0 != 2 || *prim == radix_types::Primitive::Int;
                    let inf_word_ok = !matches!(level.0, 3 | 4)
                        || (*prim == radix_types::Primitive::Int && width.is_unbounded());
                    let int_width_ok = level.0 != 6
                        || (*prim == radix_types::Primitive::Int
                            && *width == radix_types::NumericWidth::I64);
                    let range_arg =
                        matches!(form.args.as_slice(), [radix_hir::HirTypeFormArg::Range(_)]);
                    if (level.0 > 4 && level.0 != 6)
                        || !policy_ok
                        || !inf_word_ok
                        || !int_width_ok
                        || !(form.args.is_empty()
                            || (range_arg
                                && matches!(level.0, 2..=4 | 6)
                                && *prim == radix_types::Primitive::Int))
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
                radix_types::Type::RangedFloat {
                    width,
                    lo,
                    hi,
                    hi_inclusive,
                    ..
                } => {
                    if !matches!(level.0, 0 | 2) {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                    validate_float_policy_range(
                        &form.args,
                        *width,
                        (*lo, *hi, *hi_inclusive),
                        site,
                    )?;
                }
                radix_types::Type::RangedInt { width, .. }
                | radix_types::Type::WitnessRangedInt { width, .. } => {
                    let level_ok = matches!(level.0, 0 | 2)
                        || (level.0 == 6 && *width == radix_types::NumericWidth::I64);
                    if !level_ok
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
                radix_types::Type::Bits(width) => {
                    // Bare `bN` uses SHORT (`1`), `bits[W]` uses LONG (`0`), `w1`..`w32` uses
                    // WORDS_SHORT (`7`), and `words[N]` uses WORDS_LONG (`8`).
                    let level_ok = matches!(level.0, 0 | 1)
                        || (level.0 == 7
                            && width.word_count().is_some_and(|n| (1..=32).contains(&n)))
                        || (level.0 == 8 && width.is_word_aligned());
                    if !level_ok || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::SymbolicBits { .. } => {
                    if !matches!(level.0, 0 | 1 | 8) || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::Pages { .. }
                | radix_types::Type::SymbolicFloat { .. }
                | radix_types::Type::SymbolicSigned { .. }
                | radix_types::Type::SymbolicUnsigned { .. }
                | radix_types::Type::SymbolicDecimal { .. } => {
                    // A bare width word (`p4`) is authored at SHORT level; the
                    // long form remains legal for a spelled-out head (`pages[N]`).
                    if !matches!(level.0, 0 | 1) || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::Primitive(_)
                | radix_types::Type::TensorEdgePolicy(_)
                | radix_types::Type::SizedInstant(_)
                | radix_types::Type::BoundedString { .. }
                | radix_types::Type::BoundedAscii { .. } => {
                    if level.0 != 0 || !form.args.is_empty() {
                        return Err(type_presentation_issue("semantic_level_or_arity", site));
                    }
                }
                radix_types::Type::ModularWord(width)
                | radix_types::Type::SaturatingWord(width) => {
                    let level_ok = level.0 == 0
                        || (level.0 == 6
                            && *width == radix_types::NumericWidth::I64
                            && !form.args.is_empty());
                    if !level_ok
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
                    if !width.is_fixed_int() {
                        return Err(type_presentation_issue("policy_range_witness", site));
                    }
                }
                radix_types::Type::BoundedBytes { .. } => {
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
                radix_types::Type::Complex(element) => {
                    if form.args.len() != 1 {
                        return Err(type_presentation_issue("complex_argument_arity", site));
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
                        let radix_hir::HirTypeFormArg::Type(child) = &form.args[0] else {
                            return Err(type_presentation_issue("short_child_kind", site));
                        };
                        if !matches!(
                            types.types().get(child.ty.0 as usize),
                            Some(radix_types::Type::SizedNumeric(
                                radix_types::Primitive::Float,
                                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                            ))
                        ) || !matches!(
                            child.head,
                            radix_hir::HirTypeFormHead::Semantic(child_level) if child_level.0 == 1
                        ) || !child.args.is_empty()
                        {
                            return Err(type_presentation_issue("short_width_child", site));
                        }
                    } else if level.0 != 0 {
                        return Err(type_presentation_issue("complex_level", site));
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
                | radix_types::Type::Sparse(element, shape) => {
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
                radix_types::Type::Promise(element)
                | radix_types::Type::Cursor(element)
                | radix_types::Type::Set(element)
                | radix_types::Type::Atomic(element)
                | radix_types::Type::Range(element, _)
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
                radix_types::Type::PromiseFailable(success, alternate)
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
/// use the artifact's arenas and registries. Discard bindings and rewritten
/// constructor IDs are supplied from that sidecar to the site inventory.
/// Callback errors propagate unchanged; form mismatches use presentation errors.
pub(super) fn validate_authored_type_records(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    check_symbol: &dyn Fn(radix_lexer::Symbol) -> Result<(), HirArtifactError>,
    check_hir: &dyn Fn(radix_hir::HirId) -> Result<(), HirArtifactError>,
    check_def: &dyn Fn(radix_types::DefId) -> Result<(), HirArtifactError>,
    check_type: &dyn Fn(radix_types::TypeId) -> Result<(), HirArtifactError>,
    check_index: &dyn Fn(radix_types::IndexId) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let mut sites = collect_type_site_registry(
        &artifact.hir,
        presentation
            .exprs
            .ids_with_mark(radix_hir::HirExprMarkKind::InferredConstructor),
    );
    register_discard_type_sites(&mut sites, &presentation.bindings.discards);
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
