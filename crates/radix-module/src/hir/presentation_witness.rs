//! Reconcile authored type-form witnesses with finalized semantic HIR.
//!
//! Lowering records presentation before typechecking can refine type witnesses or rewrite an
//! expression's carrier. This module inventories checkable type sites in HIR, repairs struct-field
//! owner keys, and updates the matching forms in `HirPresentation`. It is shared by FHIR snapshot
//! construction in `serialize` and Faber re-emission in `crate::codegen` and `crate::driver`;
//! keeping it independent of `hir-fhir` lets formatting use the same rules without artifact codecs.
//!
//! HIR, presentation IDs, and the type arena must describe the same analyzed module. Only the
//! sidecar is mutated: no semantic type is inferred, arena entry allocated, or HIR node rewritten.
//! The site inventory mirrors `radix_hir_fhir`'s validator; it is not itself an integrity check.
//! Unknown non-hole records remain for that validator to reject, while unknown inference holes
//! are discarded because they encode no authored type spelling. No diagnostics, files, or
//! processes are produced. Invalid visited type IDs can panic; callers must supply coherent
//! arenas and terminating type/form nesting for the recursive reconciliation.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_item, walk_method, walk_pattern};
use radix_types::{AppliedArg, Type, TypeId, TypeTable};

// ── Authored presentation witness reconciliation ─────────────────────────

/// Reconcile authored type records before FHIR snapshotting or canonical Faber re-emission.
///
/// The caller supplies HIR, its presentation sidecar, and its finalized type arena from the same
/// analysis. HIR's type at a registered site is authoritative. Forms retain authored path, labels,
/// and child order where possible; semantic wrapper forms represent changed witnesses without
/// inventing new authored syntax. Struct-field owners are remapped before the registry is built.
///
/// Unknown sites are retained unless the record is an inference hole, in which case it is removed.
/// Duplicate records are not diagnosed or deduplicated. Completion does not prove that an artifact
/// will validate, and callers that mutate a live sidecar receive no rollback or diagnostic bundle.
/// Only `authored_types` and the derived reduction-prelude witnesses change; HIR and the type
/// arena are borrowed without mutation.
///
/// # Panics
///
/// Panics if a type ID followed while reconciling a registered form is outside `types`.
#[doc(hidden)]
#[doc(hidden)]
pub fn normalize_presentation_witnesses(
    hir: &radix_hir::HirModule,
    presentation: &mut radix_hir::HirPresentation,
    types: &TypeTable,
) {
    // The reduction-prelude witness inventory lives in `radix-hir` beside the
    // sidecar it fills, so consumers that re-emit without crossing this
    // artifact boundary (for example the faber emitter's direct tests) run the
    // same production producer.
    radix_hir::record_reduction_prelude_witnesses(hir, presentation);
    remap_struct_field_sites(hir, presentation);
    let registry = TypeSiteRegistry::build(hir, presentation);
    for authored in &mut presentation.authored_types {
        if let Some(expected) = registry.sites.get(&authored.site).copied() {
            normalize_type_form(&mut authored.form, expected, types);
        }
    }
    // An authored `_` hole at a position HIR never materializes (for example
    // the target of an inferred constructor `_ { … }`) carries no presentation
    // information: the resolved cell type is the HIR node's fact. Drop it here
    // so the artifact validator does not reject the hole's site as unknown. A
    // non-hole record with an unknown site is a producer-side integrity defect
    // and is left for the validator to fail closed.
    presentation.authored_types.retain(|authored| {
        registry.sites.contains_key(&authored.site) || !matches!(authored.form.head, radix_hir::HirTypeFormHead::Infer)
    });
}

/// The validator's field inventory names a struct field by its containing
/// struct and `Field(n)`, while lowering records the field definition as the
/// owner. Move only that producer-side spelling mismatch; enum and schema
/// field sites already use the validator's accepted owner shape.
fn remap_struct_field_sites(hir: &radix_hir::HirModule, presentation: &mut radix_hir::HirPresentation) {
    let mut authored_by_site = FxHashMap::default();
    for authored in &mut presentation.authored_types {
        // Preserve the first-match rule without changing serialized site order.
        authored_by_site
            .entry(authored.site.clone())
            .or_insert(authored);
    }
    for item in &hir.items {
        let radix_hir::HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for (ordinal, field) in strukt.fields.iter().enumerate() {
            let old_site = radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Def(field.def_id),
                slot: radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
            };
            if let Some(authored) = authored_by_site.get_mut(&old_site) {
                authored.site.owner = radix_hir::HirOwnerRef::Def(item.def_id);
            }
        }
    }
}

/// First-witness inventory of authored type slots that the current HIR can support.
///
/// Match the inventory in `radix_hir_fhir/src/validate.rs` when adding a site: normalizing a slot
/// the decoder cannot recognize would produce a record that can be written but not loaded.
#[derive(Default)]
struct TypeSiteRegistry {
    /// Owner/slot keys map to type IDs in the caller's unchanged arena.
    sites: FxHashMap<radix_hir::HirTypeSite, TypeId>,
    /// Enclosing expression for pattern-owned slots; `None` outside an expression subtree.
    current_expr: Option<radix_hir::HirId>,
    /// Rewritten constructors whose authored ascription slots must survive carrier changes.
    inferred_constructor_ids: FxHashSet<radix_hir::HirId>,
}

impl TypeSiteRegistry {
    /// Inventory HIR slots, then add typed discards that exist only in presentation.
    /// Discards without a type provide no witness and therefore contribute no registry entry.
    fn build(hir: &radix_hir::HirModule, presentation: &radix_hir::HirPresentation) -> Self {
        let mut registry = Self::default();
        registry.inferred_constructor_ids.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::InferredConstructor),
        );
        radix_hir::visit::walk_program(&mut registry, hir);
        for discard in &presentation.bindings.discards {
            if let Some(ty) = discard.ty {
                register_site(
                    &mut registry.sites,
                    radix_hir::HirOwnerRef::Hir(discard.expr_id),
                    radix_hir::HirTypeSlot::DiscardBinding,
                    ty,
                );
            }
        }
        registry
    }
}

/// Keep the first witness for a site; conflicting repeats remain a producer concern.
/// Converted ordinals saturate at `u32::MAX`; callers must keep child lists within that namespace.
fn register_site(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, TypeId>,
    owner: radix_hir::HirOwnerRef,
    slot: radix_hir::HirTypeSlot,
    ty: TypeId,
) {
    sites
        .entry(radix_hir::HirTypeSite { owner, slot })
        .or_insert(ty);
}

/// Parameters own their slots; return and error channels belong to the callable definition.
/// A CLI-rest parameter follows ordinary parameters, and absent exit annotations add no site.
fn register_function_sites(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, TypeId>,
    owner: radix_hir::DefId,
    function: &radix_hir::HirFunction,
) {
    for (ordinal, param) in function.params.iter().enumerate() {
        register_site(
            sites,
            radix_hir::HirOwnerRef::Def(param.def_id),
            radix_hir::HirTypeSlot::Parameter(u32::try_from(ordinal).unwrap_or(u32::MAX)),
            param.ty,
        );
    }
    if let Some(param) = &function.cli_args {
        register_site(
            sites,
            radix_hir::HirOwnerRef::Def(param.def_id),
            radix_hir::HirTypeSlot::Parameter(u32::try_from(function.params.len()).unwrap_or(u32::MAX)),
            param.ty,
        );
    }
    if let Some(ty) = function.ret_ty {
        register_site(sites, radix_hir::HirOwnerRef::Def(owner), radix_hir::HirTypeSlot::Return, ty);
    }
    if let Some(ty) = function.err_ty {
        register_site(sites, radix_hir::HirOwnerRef::Def(owner), radix_hir::HirTypeSlot::Error, ty);
    }
}

/// Use each annotation's ordinal but count only type-valued fields within that annotation.
/// Non-type fields must not shift type-slot keys relative to lowering and wire validation.
fn register_annotation_sites(
    sites: &mut FxHashMap<radix_hir::HirTypeSite, TypeId>,
    owner: &radix_hir::HirOwnerRef,
    annotations: &[radix_hir::HirAnnotation],
) {
    for (annotation, ann) in annotations.iter().enumerate() {
        let mut field = 0;
        for value in &ann.fields {
            if let radix_hir::HirAnnotationValue::Type(ty) = value.value {
                register_site(
                    sites,
                    (*owner).clone(),
                    radix_hir::HirTypeSlot::AnnotationField {
                        annotation: u32::try_from(annotation).unwrap_or(u32::MAX),
                        field,
                    },
                    ty,
                );
                field += 1;
            }
        }
    }
}

impl HirVisitor for TypeSiteRegistry {
    /// Capture declaration-owned types that structural walkers do not dereference.
    /// Children still need descent for local, method, and expression-owned type sites.
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        let owner = radix_hir::HirOwnerRef::Def(item.def_id);
        register_annotation_sites(&mut self.sites, &owner, &item.annotations);
        match &item.kind {
            radix_hir::HirItemKind::Function(function) => {
                register_function_sites(&mut self.sites, item.def_id, function);
            }
            radix_hir::HirItemKind::Struct(strukt) => {
                for (ordinal, field) in strukt.fields.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        field.ty,
                    );
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(field.def_id),
                        radix_hir::HirTypeSlot::Declared,
                        field.ty,
                    );
                    register_annotation_sites(
                        &mut self.sites,
                        &radix_hir::HirOwnerRef::Def(field.def_id),
                        &field.annotations,
                    );
                }
            }
            radix_hir::HirItemKind::Enum(enumeration) => {
                for (ordinal, field) in enumeration.commune_fields.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        field.ty,
                    );
                }
                for variant in &enumeration.variants {
                    for (ordinal, field) in variant.fields.iter().enumerate() {
                        register_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(variant.def_id),
                            radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                            field.ty,
                        );
                    }
                }
            }
            radix_hir::HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    for (ordinal, param) in method.params.iter().enumerate() {
                        register_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(param.def_id),
                            radix_hir::HirTypeSlot::Parameter(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                            param.ty,
                        );
                    }
                    if let Some(ty) = method.ret_ty {
                        register_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(method.def_id),
                            radix_hir::HirTypeSlot::Return,
                            ty,
                        );
                    }
                    if let Some(ty) = method.err_ty {
                        register_site(
                            &mut self.sites,
                            radix_hir::HirOwnerRef::Def(method.def_id),
                            radix_hir::HirTypeSlot::Error,
                            ty,
                        );
                    }
                }
            }
            radix_hir::HirItemKind::TypeAlias(alias) => {
                register_site(&mut self.sites, owner.clone(), radix_hir::HirTypeSlot::AliasBody, alias.ty);
            }
            radix_hir::HirItemKind::Schema(schema) => {
                for (ordinal, column) in schema.columns.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        column.ty,
                    );
                }
            }
            radix_hir::HirItemKind::Constant(constant) => {
                if let Some(ty) = constant.ty {
                    register_site(&mut self.sites, owner.clone(), radix_hir::HirTypeSlot::Declared, ty);
                }
            }
            radix_hir::HirItemKind::Import(_) => {}
            radix_hir::HirItemKind::Space(space) => {
                for (ordinal, axis) in space.axes.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        owner.clone(),
                        radix_hir::HirTypeSlot::Field(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        axis.ty,
                    );
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(axis.def_id),
                        radix_hir::HirTypeSlot::Declared,
                        axis.ty,
                    );
                    register_annotation_sites(
                        &mut self.sites,
                        &radix_hir::HirOwnerRef::Def(axis.def_id),
                        &axis.annotations,
                    );
                }
                for method in &space.methods {
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(method.def_id),
                        radix_hir::HirTypeSlot::Return,
                        method.ret_ty,
                    );
                    register_annotation_sites(
                        &mut self.sites,
                        &radix_hir::HirOwnerRef::Def(method.def_id),
                        &method.annotations,
                    );
                }
            }
        }
        walk_item(self, item);
    }

    /// Methods own their callable slots independently of the enclosing struct's field slots.
    fn visit_method(&mut self, method: &radix_hir::HirMethod) {
        register_function_sites(&mut self.sites, method.def_id, &method.func);
        register_annotation_sites(
            &mut self.sites,
            &radix_hir::HirOwnerRef::Def(method.def_id),
            &method.annotations,
        );
        walk_method(self, method);
    }

    /// A local contributes a declared slot only when its optional HIR type is present.
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local.ty {
            register_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Def(local.def_id),
                radix_hir::HirTypeSlot::Declared,
                ty,
            );
        }
        radix_hir::visit::walk_local(self, local);
    }

    /// Inventory expression-specific slots and make this expression the owner of nested patterns.
    /// Several authored constructs share a carrier, so one witness can support several slot kinds.
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        let previous = self.current_expr.replace(expr.id);
        match &expr.kind {
            radix_hir::HirExpressionKind::Ascribe { target, .. } => {
                register_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::AscriptionTarget,
                    *target,
                );
                register_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::TypedZero,
                    *target,
                );
                register_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::ConversionTarget,
                    *target,
                );
            }
            radix_hir::HirExpressionKind::ShapedConversion(conversion) => {
                register_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::ConversionTarget,
                    conversion.target_element,
                );
            }
            radix_hir::HirExpressionKind::Conversion { target: radix_hir::HirConversionTarget::Type(ty), .. } => {
                register_site(
                    &mut self.sites,
                    radix_hir::HirOwnerRef::Hir(expr.id),
                    radix_hir::HirTypeSlot::ConversionTarget,
                    *ty,
                );
                // An inferred constructor rewritten to a set-cell conversion
                // keeps the literal's node id and the lowering's authored `_`
                // record at the ascription slot. Register that site so the
                // presentation record survives reconciliation and the emitter
                // can print the hole.
                if self.inferred_constructor_ids.contains(&expr.id) {
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::AscriptionTarget,
                        *ty,
                    );
                }
            }
            radix_hir::HirExpressionKind::TypeCheck { ty, .. } => register_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Hir(expr.id),
                radix_hir::HirTypeSlot::TypeCheckTarget,
                *ty,
            ),
            radix_hir::HirExpressionKind::Tuple(_, Some(type_args)) => {
                for (ordinal, ty) in type_args.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::TupleTypeArgument(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        *ty,
                    );
                }
            }
            radix_hir::HirExpressionKind::Closure(params, ret, err, _) => {
                for (ordinal, param) in params.iter().enumerate() {
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Def(param.def_id),
                        radix_hir::HirTypeSlot::ClosureParameter(u32::try_from(ordinal).unwrap_or(u32::MAX)),
                        param.ty,
                    );
                }
                if let Some(ty) = ret {
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::Return,
                        *ty,
                    );
                }
                if let Some(ty) = err {
                    register_site(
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
                    register_site(
                        &mut self.sites,
                        radix_hir::HirOwnerRef::Hir(expr.id),
                        radix_hir::HirTypeSlot::TypedZero,
                        ty,
                    );
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
        // A child expression must not steal ownership of patterns later visited in its parent.
        self.current_expr = previous;
    }

    /// Type-test patterns share their enclosing expression's single pattern-type slot.
    /// With no expression owner the pattern contributes no site; nested patterns still descend.
    fn visit_pattern(&mut self, pattern: &radix_hir::HirPattern) {
        if let (Some(owner), radix_hir::HirPattern::TypeTest { ty, .. }) = (self.current_expr, pattern) {
            register_site(
                &mut self.sites,
                radix_hir::HirOwnerRef::Hir(owner),
                radix_hir::HirTypeSlot::PatternType,
                *ty,
            );
        }
        walk_pattern(self, pattern);
    }
}

/// Rebind a form to the semantic witness, then reconcile only its existing authored children.
///
/// A newly introduced reference wraps the former form rather than replacing its authored head.
/// Positional reconciliation considers type arguments only; record fields use labels instead.
/// Missing children and unsupported type shapes are not repaired here, and only tensor shapes
/// have their existing size child updated. The artifact validator owns full shape/arity checks.
fn normalize_type_form(form: &mut radix_hir::HirTypeForm, expected: TypeId, types: &TypeTable) {
    let recorded = form.ty;
    if let Type::Ref(_, inner) = types.get(expected)
        && recorded != expected
    {
        let mut child = form.clone();
        normalize_type_form(&mut child, *inner, types);
        form.ty = expected;
        form.head = radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG);
        form.args = vec![radix_hir::HirTypeFormArg::Type(Box::new(child))];
        return;
    }

    form.ty = expected;
    match types.get(expected) {
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Range(inner, _)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. }
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _) => {
            normalize_first_type_arg(form, *inner, types);
        }
        Type::Tensor(inner, shape) => {
            // A named alias still spells its own arguments after its carrier
            // is finalized. Its size argument is not the tensor's full shape.
            if !matches!(form.head, radix_hir::HirTypeFormHead::Named { .. }) {
                normalize_first_type_arg(form, *inner, types);
                normalize_size_arg(form, *shape);
            }
        }
        Type::Map(key, value) | Type::PromiseFailable(key, value) | Type::AsyncCursor(key, value) => {
            normalize_type_args(form, &[*key, *value], types);
        }
        Type::Option(inner) => {
            // An optional form can carry no explicit type child; do not invent source syntax.
            if form
                .args
                .iter()
                .any(|arg| matches!(arg, radix_hir::HirTypeFormArg::Type(_)))
            {
                normalize_first_type_arg(form, *inner, types);
            }
        }
        Type::Ref(_, inner) => normalize_first_type_arg(form, *inner, types),
        Type::Tuple(members) => normalize_type_args(form, members, types),
        Type::Func(sig) => {
            // Function-type children mirror the validator's positional row:
            // parameters, then the success return, then the error channel.
            // Without this arm a tensor nested in a function type (e.g. a
            // failable callback's return) never gets its size witness
            // reconciled to the finalized shape.
            let mut expected: Vec<TypeId> = sig.params.iter().map(|param| param.ty).collect();
            expected.push(sig.ret);
            if let Some(err) = sig.err {
                expected.push(err);
            }
            normalize_type_args(form, &expected, types);
        }
        Type::Record(fields) => {
            // The witness map has no order; authored children are keyed by
            // their label, never zipped against map iteration order.
            for arg in &mut form.args {
                if let radix_hir::HirTypeFormArg::Type(child) = arg
                    && let Some(expected) = child.label.and_then(|label| fields.get(&label))
                {
                    normalize_type_form_arg(child, *expected, types);
                }
            }
        }
        Type::Applied(_, args) => {
            let members = args
                .iter()
                .filter_map(|arg| match arg {
                    AppliedArg::Type(ty) => Some(*ty),
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                })
                .collect::<Vec<_>>();
            normalize_type_args(form, &members, types);
        }
        _ => {}
    }
}

/// Normalize the first type child, ignoring size children and leaving an absent child absent.
fn normalize_first_type_arg(form: &mut radix_hir::HirTypeForm, expected: TypeId, types: &TypeTable) {
    if let Some(radix_hir::HirTypeFormArg::Type(child)) = form
        .args
        .iter_mut()
        .find(|arg| matches!(arg, radix_hir::HirTypeFormArg::Type(_)))
    {
        normalize_type_form_arg(child, expected, types);
    }
}

fn same_aggregate_witness(types: &TypeTable, left: TypeId, right: TypeId) -> bool {
    let same_constructor = matches!(
        (types.get(left), types.get(right)),
        (Type::Tensor(..), Type::Tensor(..))
            | (Type::Vector(..), Type::Vector(..))
            | (Type::Matrix(..), Type::Matrix(..))
            | (Type::Sparse(..), Type::Sparse(..))
            | (Type::Record(_), Type::Record(_))
    );
    same_constructor && types.equals(left, right)
}

/// Whether `ty` is a named witness the artifact validator spells as a
/// constructor head of its own rather than as a canonical form.
///
/// A `Semantic` head over one of these carries a named type inside a canonical
/// form, which the validator rejects as `semantic_named_constructor`.
fn is_named_witness(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Struct(_) | Type::Enum(_) | Type::Interface(_) | Type::Alias(_, _) | Type::Applied(_, _)
    )
}

/// Preserve a named constructor or transparent function-alias head when the witness changes.
/// Other changed children keep their original spelling under a semantic wrapper before recursion.
fn normalize_type_form_arg(child: &mut radix_hir::HirTypeForm, expected: TypeId, types: &TypeTable) {
    // Structurally equal aggregate witnesses can have distinct ids when their shape expressions
    // were interned independently. Rebinding such a form in place preserves the authored
    // aggregate and reconciles its children; wrapping it as a changed witness would reinterpret
    // the whole aggregate as an element child. Other unequal witnesses retain the wrapper logic,
    // including named aliases whose source identity must remain explicit.
    // Explicit function forms likewise need their parameter/return/error row intact.
    let same_explicit_function = matches!(child.head, radix_hir::HirTypeFormHead::Semantic(_))
        && matches!((types.get(child.ty), types.get(expected)), (Type::Func(_), Type::Func(_)))
        && types.equals(child.ty, expected);
    if child.ty != expected && !same_aggregate_witness(types, child.ty, expected) && !same_explicit_function {
        let named_function_alias = matches!(
            (&child.head, types.get(expected)),
            (radix_hir::HirTypeFormHead::Named { .. }, Type::Func(_))
        );
        if is_named_witness(types, expected) || named_function_alias {
            // A named witness is its own constructor head: the recorded child
            // already names the type, so pairing it with the finalized witness
            // needs no canonical form. A function alias has the same rule: its
            // signature is canonical in FHIR, but the alias head is preserved
            // and the validator checks its transparent body against that exact
            // signature.
            child.ty = expected;
        } else {
            let original = child.clone();
            child.ty = expected;
            child.head = radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG);
            child.args = vec![radix_hir::HirTypeFormArg::Type(Box::new(original))];
        }
    }
    normalize_type_form(child, expected, types);
}

/// Pair authored type children with semantic type arguments, excluding size arguments.
/// `zip` deliberately leaves unmatched children alone; this is reconciliation, not arity repair.
fn normalize_type_args(form: &mut radix_hir::HirTypeForm, expected: &[TypeId], types: &TypeTable) {
    for (child, expected) in form
        .args
        .iter_mut()
        .filter_map(|arg| match arg {
            radix_hir::HirTypeFormArg::Type(child) => Some(child),
            _ => None,
        })
        .zip(expected.iter().copied())
    {
        normalize_type_form_arg(child, expected, types);
    }
}

/// Replace the first existing size witness without appending a missing authored argument.
/// Named applications receive missing size arguments separately in the FHIR snapshot adapter.
fn normalize_size_arg(form: &mut radix_hir::HirTypeForm, expected: radix_types::IndexId) {
    if let Some(radix_hir::HirTypeFormArg::Size(index)) = form
        .args
        .iter_mut()
        .find(|arg| matches!(arg, radix_hir::HirTypeFormArg::Size(_)))
    {
        *index = expected;
    }
}
