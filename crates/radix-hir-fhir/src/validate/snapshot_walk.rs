use super::*;
use radix_hir::HirExpressionKind;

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
pub(super) fn validate_presentation(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    // Owner anchor ids must be unique. Each owner's semantic back-ref,
    // when present, must resolve to an in-tree node (HirId) or a known
    // definition (DefId); a dangling back-ref is a sidecar corruption.
    let mut owner_ids: FxHashSet<u32> = FxHashSet::default();
    for owner in &presentation.trivia.owners {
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
    let mut yield_await_inventory = YieldAwaitInventory::default();
    radix_hir::visit::walk_program(&mut yield_await_inventory, &artifact.hir);
    let mut await_assignment_defs = FxHashSet::default();
    let mut yield_await_defs = FxHashSet::default();
    for mark in &presentation.decls.marks {
        let def_id = mark.def_id();
        checks.check_def(def_id)?;
        match mark {
            radix_hir::HirDefMark::AwaitAssignment(_) => {
                if !await_bindings.defs.contains(&def_id) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "await_assignment_binding_not_awaited",
                        anchor: def_id.0,
                    });
                }
                if !await_assignment_defs.insert(def_id) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "duplicate_await_assignment_binding",
                        anchor: def_id.0,
                    });
                }
            }
            radix_hir::HirDefMark::YieldAwait(_) => {
                if !await_bindings.defs.contains(&def_id) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "yield_await_binding_not_awaited",
                        anchor: def_id.0,
                    });
                }
                if !yield_await_defs.insert(def_id) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "duplicate_yield_await_binding",
                        anchor: def_id.0,
                    });
                }
                let name_is_synthetic = yield_await_inventory
                    .runs
                    .get(&def_id)
                    .and_then(|name| artifact.interner.get(name.0 as usize))
                    .is_some_and(|name| {
                        name.strip_prefix(&format!("__yield_await_{}", def_id.0))
                            .is_some_and(|suffix| suffix.bytes().all(|b| b == b'_'))
                    });
                if !name_is_synthetic
                    || yield_await_inventory.definitions.get(&def_id) != Some(&1)
                    || yield_await_inventory.uses.get(&def_id) != Some(&1)
                {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "invalid_yield_await_expansion",
                        anchor: def_id.0,
                    });
                }
            }
            radix_hir::HirDefMark::CompileTimeLocal(_)
            | radix_hir::HirDefMark::KernelHead(_)
            | radix_hir::HirDefMark::AssociatedSize(_) => {}
        }
    }
    for binding in &presentation.bindings.function_modifiers {
        checks.check_def(binding.local)?;
    }
    validate_presentation_attachments(presentation, &owner_ids, checks)?;
    validate_reduction_preludes(artifact, presentation, checks)?;
    validate_converted_binders(artifact, presentation, checks)?;
    validate_implied_range_starts(artifact, checks)?;

    validate_presentation_structural_ends(presentation)?;

    let check_symbol = |sym| checks.check_symbol(sym);
    let check_hir = |hir_id| checks.check_hir(hir_id);
    let check_def = |def_id| checks.check_def(def_id);
    let check_type = |ty| checks.check_type(ty);
    let check_index = |index| checks.check_index(index);
    type_form_validation::validate_authored_type_records(
        artifact,
        presentation,
        &check_symbol,
        &check_hir,
        &check_def,
        &check_type,
        &check_index,
    )?;
    for authored in &presentation.authored_types {
        validate_type_form_space_exprs(&authored.form, checks)?;
    }
    let check_constructor_def = |def_id| {
        checks.check_def_with_kinds(
            def_id,
            &[ExternalDefKind::Struct],
            "conversation constructor",
        )
    };
    type_form_validation::validate_conversation_constructor(artifact, &check_constructor_def)?;

    // Each by-label `iuncta` read and each template-holes record annotates at most one
    // expression node. A dangling or duplicated id is a producer defect.
    let mut label_access_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
    let mut template_hole_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
    let mut int_literal_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
    let mut route_text_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
    for payload in &presentation.exprs.payloads {
        match payload {
            radix_hir::HirExprPayload::TupleLabel(access) => {
                checks.check_symbol(access.label)?;
                checks.check_hir(access.expr_id)?;
                if !label_access_ids.insert(access.expr_id) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "duplicate_tuple_label_access",
                        anchor: access.expr_id.0,
                    });
                }
            }
            radix_hir::HirExprPayload::TemplateHoles(holes) => {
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
            radix_hir::HirExprPayload::IntLiteralText(lit) => {
                checks.check_symbol(lit.text)?;
                checks.check_hir(lit.expr)?;
                if !int_literal_ids.insert(lit.expr) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "duplicate_int_literal_text",
                        anchor: lit.expr.0,
                    });
                }
            }
            radix_hir::HirExprPayload::RouteText(route) => {
                checks.check_symbol(route.text)?;
                checks.check_hir(route.expr)?;
                if !route_text_ids.insert(route.expr) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "duplicate_route_text",
                        anchor: route.expr.0,
                    });
                }
            }
            radix_hir::HirExprPayload::Embed(_) => {}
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
pub(super) fn validate_type(
    ty: &radix_types::Type,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match ty {
        radix_types::Type::Rational
        | radix_types::Type::Primitive(_)
        | radix_types::Type::TensorEdgePolicy(_)
        | radix_types::Type::SizedNumeric(_, _)
        | radix_types::Type::ModularWord(_)
        | radix_types::Type::Bits(_)
        | radix_types::Type::SaturatingWord(_)
        | radix_types::Type::RangedInt { .. }
        | radix_types::Type::WitnessRangedInt { .. }
        | radix_types::Type::PolicyFloat(_, _)
        | radix_types::Type::RangedFloat { .. }
        | radix_types::Type::SizedInstant(_)
        | radix_types::Type::Infer(_)
        | radix_types::Type::InferUnion(_)
        | radix_types::Type::MarkerHole { .. }
        | radix_types::Type::Error => {}
        radix_types::Type::Array(t)
        | radix_types::Type::Set(t)
        | radix_types::Type::Promise(t)
        | radix_types::Type::Cursor(t)
        | radix_types::Type::Queue(t)
        | radix_types::Type::Stack(t)
        | radix_types::Type::Atomic(t)
        | radix_types::Type::Complex(t)
        | radix_types::Type::Range(t, _)
        | radix_types::Type::Option(t)
        | radix_types::Type::Ref(_, t) => {
            checks.check_type(*t)?;
        }
        radix_types::Type::PromiseFailable(t, e) | radix_types::Type::AsyncCursor(t, e) => {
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
        | radix_types::Type::Sparse(t, i)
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
        radix_types::Type::Heap {
            element, capacity, ..
        } => {
            checks.check_type(*element)?;
            if let Some(capacity) = capacity {
                checks.check_index(*capacity)?;
            }
        }
        radix_types::Type::BoundedString { capacity }
        | radix_types::Type::BoundedAscii { capacity }
        | radix_types::Type::BoundedBytes { capacity }
        | radix_types::Type::Pages { count: capacity } => {
            checks.check_index(*capacity)?;
        }
        radix_types::Type::SymbolicFloat { sign, exp, mant } => {
            checks.check_index(*sign)?;
            checks.check_index(*exp)?;
            checks.check_index(*mant)?;
        }
        radix_types::Type::SymbolicSigned { width }
        | radix_types::Type::SymbolicUnsigned { width }
        | radix_types::Type::SymbolicBits { width } => {
            checks.check_index(*width)?;
        }
        radix_types::Type::SymbolicDecimal { width, scale } => {
            checks.check_index(*width)?;
            checks.check_index(*scale)?;
        }
        radix_types::Type::Struct(d) => {
            checks.check_def_with_kinds(*d, &[ExternalDefKind::Struct], "type struct")?;
        }
        radix_types::Type::Enum(d) => {
            checks.check_def_with_kinds(*d, &[ExternalDefKind::Enum], "type enum")?;
        }
        radix_types::Type::Interface(d) => {
            checks.check_def_with_kinds(*d, &[ExternalDefKind::Interface], "type interface")?;
        }
        radix_types::Type::Alias(d, t) => {
            checks.check_def_with_kinds(*d, &[ExternalDefKind::TypeAlias], "type alias")?;
            checks.check_type(*t)?;
        }
        radix_types::Type::Func(sig) => {
            checks.check_type(sig.ret)?;
            if let Some(et) = sig.err {
                checks.check_type(et)?;
            }
            for param in &sig.type_params {
                validate_generic_param_constraint(&param.constraint, checks)?;
                validate_generic_param_domain(param, checks)?;
                if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) = param.default {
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
                    radix_types::AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => checks.check_symbol(*sym)?,
                    // An unsolved `via _` hole must never reach a serialized artifact.
                    radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "types",
                            detail: "unsolved policy hole in applied type".to_owned(),
                        });
                    }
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
        radix_types::Type::Space(def_id) => {
            checks.check_def_with_kinds(*def_id, &[ExternalDefKind::Space], "type space")?;
        }
        radix_types::Type::Point(space) | radix_types::Type::Field { domain: space, .. } => {
            if let radix_types::Type::Field { element, .. } = ty {
                checks.check_type(*element)?;
            }
            fn check_space_ref(
                space: &radix_types::SpaceRef,
                checks: &IntegrityChecks<'_>,
            ) -> Result<(), HirArtifactError> {
                match space {
                    radix_types::SpaceRef::Named(def_id) => checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Space],
                        "point space",
                    ),
                    radix_types::SpaceRef::Specialize { base, args } => {
                        check_space_ref(base, checks)?;
                        for arg in args {
                            match arg {
                                radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                                radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                                radix_types::AppliedArg::Policy(
                                    radix_types::GenericPolicyArg::Policy(sym)
                                    | radix_types::GenericPolicyArg::Param(sym),
                                ) => checks.check_symbol(*sym)?,
                                radix_types::AppliedArg::Policy(
                                    radix_types::GenericPolicyArg::Infer(_),
                                ) => {
                                    return Err(HirArtifactError::MalformedSnapshot {
                                        kind: "types",
                                        detail: "unsolved policy hole in space point type"
                                            .to_owned(),
                                    });
                                }
                            }
                        }
                        Ok(())
                    }
                    radix_types::SpaceRef::Refine { base, .. } => check_space_ref(base, checks),
                    radix_types::SpaceRef::Apply { base, span } => {
                        if span.0 > span.1 {
                            return Err(HirArtifactError::MalformedSnapshot {
                                kind: "types",
                                detail: "invalid space application span".to_owned(),
                            });
                        }
                        check_space_ref(base, checks)
                    }
                    radix_types::SpaceRef::Binder {
                        domain, body, span, ..
                    } => {
                        if span.0 > span.1 {
                            return Err(HirArtifactError::MalformedSnapshot {
                                kind: "types",
                                detail: "invalid space binder span".to_owned(),
                            });
                        }
                        check_space_ref(domain, checks)?;
                        check_space_ref(body, checks)
                    }
                    radix_types::SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | radix_types::SpaceRef::Binary { left, right, .. }
                    | radix_types::SpaceRef::Relation { left, right } => {
                        check_space_ref(left, checks)?;
                        check_space_ref(right, checks)
                    }
                }
            }
            check_space_ref(space, checks)?;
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
pub(super) fn validate_field_init(
    expr: &radix_hir::HirExpression,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use radix_hir::{HirArrayElement, HirLiteral, HirObjectKey};
    if let Some(ty) = expr.ty {
        checks.check_type(ty)?;
    }
    match &expr.kind {
        HirExpressionKind::Literal(literal) => match literal {
            HirLiteral::String(sym) | HirLiteral::Ascii(sym) | HirLiteral::Bytes(sym) => {
                checks.check_symbol(*sym)
            }
            HirLiteral::IntText { text, .. } | HirLiteral::FloatText { text, .. } => {
                checks.check_symbol(*text)
            }
            HirLiteral::Regex(pattern, flags) => {
                checks.check_symbol(*pattern)?;
                flags.map_or(Ok(()), |flags| checks.check_symbol(flags))
            }
            _ => Ok(()),
        },
        HirExpressionKind::Empty => Ok(()),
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
        HirExpressionKind::FormatCall(template, items) => {
            checks.check_symbol(*template)?;
            for item in items {
                validate_field_init(item, checks)?;
            }
            Ok(())
        }
        HirExpressionKind::Ascribe {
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
pub(super) fn unsupported_field_init() -> HirArtifactError {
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
/// are allowed. `PureStaticV1` requires a source channel, pure/static flags and
/// fixed-width leaves with owned required parameters. This is a signature/tag check,
/// not validation of a source body. Device contracts accept source or missing bodies; canonical bodies need
/// nonempty template bytes; template validity and device-mode compatibility
/// are not verified here.
/// Ordinary export-name uniqueness and export-kind consistency beyond these
/// checks are not established by this walk. Availability and folded-constant
/// payload vectors are not inspected. Imported struct implementation rows
/// check argument types but not the implemented contract's definition ID.
pub(super) fn validate_file_interface_snapshot(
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
                    radix_types::Primitive::Float,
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
        let leaf = |ty: radix_types::TypeId| {
            matches!(
                checks.types.get(ty.0 as usize),
                Some(
                    radix_types::Type::SizedNumeric(..)
                        | radix_types::Type::Bits(..)
                        | radix_types::Type::Vector(..)
                        | radix_types::Type::Struct(..)
                        | radix_types::Type::Enum(..)
                )
            )
        };
        let pure_static_valid = signature.is_some_and(|sig| {
            sig.is_pure
                && sig.is_static
                && !sig.is_capturing
                && sig.type_params.is_empty()
                && !sig.is_async
                && !sig.is_generator
                && sig.err.is_none()
                && (leaf(sig.ret)
                    || matches!(
                        checks.types.get(sig.ret.0 as usize),
                        Some(radix_types::Type::Primitive(radix_types::Primitive::Void))
                    ))
                && sig.params.iter().all(|p| {
                    leaf(p.ty)
                        && p.mode == radix_types::SemanticParamMode::Owned
                        && !p.optional
                        && !p.sponte
                })
        });
        let proof_valid = match contract.proof {
            crate::artifact::EligibilityProofWire::PureStaticV1 => {
                matches!(contract.body, DeviceBodyChannelWire::Source) && pure_static_valid
            }
            crate::artifact::EligibilityProofWire::ScalarF32V1 => {
                matches!(contract.body, DeviceBodyChannelWire::Source) && signature_valid
            }
        };
        if !eligibility_members.insert(member.0) || !proof_valid {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "EligibilityContract",
                detail: "eligibility proof must name a valid source callable".to_owned(),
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
    let mut policy_members = FxHashSet::default();
    for (member, row) in &iface.tensor_edge_policy_requirements {
        checks.check_symbol(*member)?;
        let signature = iface
            .exports
            .iter()
            .find_map(|(name, export)| match export {
                FileExportSnapshot::Function(sig) if name == member => Some(sig),
                _ => None,
            });
        if !policy_members.insert(*member)
            || !row.function.is_builtin()
            || row.requirements.is_empty()
            || signature.is_none()
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "resolver",
                detail: "invalid imported tensor edge-policy requirements row".to_owned(),
            });
        }
        for requirement in &row.requirements {
            checks.check_type(requirement.policy_type)?;
            checks.check_type(requirement.element_type)?;
            if !signature.is_some_and(|signature| {
                let radix_types::Type::Param(name) =
                    &checks.types[requirement.policy_type.0 as usize]
                else {
                    return false;
                };
                signature.type_params.iter().any(|param| {
                    param.name == *name
                        && matches!(
                            param.sort,
                            radix_types::GenericParamSort::Type
                                | radix_types::GenericParamSort::Policy
                        )
                })
            }) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "resolver",
                    detail:
                        "imported tensor edge policy must name an exported function type parameter"
                            .to_owned(),
                });
            }
        }
    }
    let mut field_walk_members = std::collections::BTreeSet::new();
    for member in &iface.field_walk_templates {
        checks.check_symbol(*member)?;
        if !field_walk_members.insert(member.0)
            || !iface.exports.iter().any(|(name, export)| {
                name == member && matches!(export, FileExportSnapshot::Function(_))
            })
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "FieldWalkTemplate",
                detail: "field-walk template must name one exported function".to_owned(),
            });
        }
    }
    let mut air_members = std::collections::BTreeSet::new();
    for member in &iface.air_callables {
        checks.check_symbol(*member)?;
        if !air_members.insert(member.0)
            || !iface.exports.iter().any(|(name, export)| {
                name == member && matches!(export, FileExportSnapshot::Function(_))
            })
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "AirCallable",
                detail: "AIR callable must name one exported function".to_owned(),
            });
        }
    }
    for member in &iface.const_members {
        checks.check_symbol(*member)?;
    }
    for (member, _) in &iface.deprecated {
        checks.check_symbol(*member)?;
    }
    for ((owner, member), _) in &iface.deprecated_members {
        checks.check_symbol(*owner)?;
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
                    validate_generic_param_domain(param, checks)?;
                    if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) = param.default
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
                    checks.check_def_with_kinds(
                        *d,
                        &[
                            ExternalDefKind::Struct,
                            ExternalDefKind::Enum,
                            ExternalDefKind::Interface,
                            ExternalDefKind::TypeAlias,
                            ExternalDefKind::Const,
                            ExternalDefKind::Space,
                        ],
                        "file export type",
                    )?;
                }
            }
            FileExportSnapshot::Enum {
                def_id,
                ty,
                variants,
                shared_fields,
            } => {
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Enum],
                    "file export enum",
                )?;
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
                    checks.check_def_with_kinds(
                        variant.def_id,
                        &[ExternalDefKind::Variant],
                        "file export enum variant",
                    )?;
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
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Struct],
                    "file export struct",
                )?;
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
                    checks.check_def_with_kinds(
                        method.def_id,
                        &[ExternalDefKind::Method],
                        "file export struct method",
                    )?;
                    checks.check_symbol(method.name)?;
                    checks.check_symbol(method.surface_name)?;
                    checks.check_type(method.sig.ret)?;
                    if let Some(error_ty) = method.sig.err {
                        checks.check_type(error_ty)?;
                    }
                    for param in &method.sig.type_params {
                        checks.check_symbol(param.name)?;
                        validate_generic_param_constraint(&param.constraint, checks)?;
                        validate_generic_param_domain(param, checks)?;
                        if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) =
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
            FileExportSnapshot::Space {
                def_id,
                ty,
                axes,
                methods,
            } => {
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Space],
                    "file export space",
                )?;
                checks.check_type(*ty)?;
                if !matches!(
                    checks.types.get(ty.0 as usize),
                    Some(radix_types::Type::Space(type_def)) if type_def == def_id
                ) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "resolver",
                        detail: format!(
                            "space export definition id {} does not match its space type",
                            def_id.0
                        ),
                    });
                }
                for (axis_name, axis_def) in axes {
                    checks.check_symbol(*axis_name)?;
                    checks.check_def_with_kinds(
                        *axis_def,
                        &[ExternalDefKind::Axis],
                        "file export space axis",
                    )?;
                }
                for (method_name, method_def) in methods {
                    checks.check_symbol(*method_name)?;
                    checks.check_def_with_kinds(
                        *method_def,
                        &[ExternalDefKind::Method],
                        "file export space method",
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Validate every `HirSpaceExpr` retained inside an authored type form using
/// the same HIR integrity checker as declaration and `PointConstruct` spaces.
fn validate_type_form_space_exprs(
    form: &radix_hir::HirTypeForm,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for arg in &form.args {
        match arg {
            radix_hir::HirTypeFormArg::Type(child) => {
                validate_type_form_space_exprs(child, checks)?;
            }
            radix_hir::HirTypeFormArg::Space(space) => {
                validate_space_expr(space, checks)?;
            }
            radix_hir::HirTypeFormArg::Size(_)
            | radix_hir::HirTypeFormArg::Name(_)
            | radix_hir::HirTypeFormArg::Range(_)
            | radix_hir::HirTypeFormArg::Policy(_) => {}
        }
    }
    Ok(())
}
