//! Format 2 presentation sidecar records: trivia, structural ends, and authored
//! type forms.

use radix_hir::{
    HirAuthoredTypeUse, HirBlockEnd, HirEntryPresentation, HirModuleEnd, HirOwnerRef,
    HirPresentation, HirTrivia, HirTriviaAttachment, HirTriviaOwner, HirTriviaOwnerKind,
    HirTriviaSidecar, HirTypeForm, HirTypeFormArg, HirTypeFormHead, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Interner, Span};
use radix_sexp::sexp::Sexp;

use crate::HirArtifactError;

use super::meta::encode_type_id;
use super::record::{RecordBuilder, child, fail, indexed};

fn program_end_is_default(end: &HirModuleEnd) -> bool {
    end.id.0 == 0 && end.span == Span::default()
}

/// Encode the presentation section when any persisted record is present.
///
/// Derived loop control destinations are `#[serde(skip)]` runtime facts and are
/// not part of the persisted wire shape (the canonical codec omits them too).
pub(super) fn encode_presentation(
    value: &HirPresentation,
    interner: &Interner,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    reject_unsupported_sections(value, path)?;
    let trivia = &value.trivia;
    let has_trivia = !trivia.owners.is_empty()
        || !trivia.attachments.is_empty()
        || !trivia.block_ends.is_empty()
        || !matches!(trivia.entry, HirEntryPresentation::Implicit)
        || !program_end_is_default(&trivia.program_end);
    if !has_trivia && value.authored_types.is_empty() {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("presentation", path)?;
    if !value.authored_types.is_empty() {
        record.field(
            "authored-types",
            Sexp::List(
                value
                    .authored_types
                    .iter()
                    .enumerate()
                    .map(|(index, use_)| {
                        encode_authored_type(
                            use_,
                            interner,
                            &indexed(path, "authored-types", index),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if has_trivia {
        record.field(
            "trivia",
            encode_trivia(&value.trivia, interner, &child(path, "trivia"))?,
        );
    }
    Ok(Some(record.build()?))
}

fn reject_unsupported_sections(
    value: &HirPresentation,
    path: &str,
) -> Result<(), HirArtifactError> {
    let reject = |segment: &str, detail: &str| -> Result<(), HirArtifactError> {
        Err(fail(
            &child(path, segment),
            format!("presentation `{segment}` is outside the format 2 spike subset: {detail}"),
        ))
    };
    if !value.exprs.marks.is_empty() {
        reject("exprs/marks", "expression surface marks are not carried")?;
    }
    if !value.exprs.payloads.is_empty() {
        reject("exprs/payloads", "expression payloads are not carried")?;
    }
    if !value.loops.converted_binders.is_empty() {
        reject(
            "loops/converted-binders",
            "loop binder witnesses are not carried",
        )?;
    }
    if !value.loops.axis_sugar.is_empty() {
        reject("loops/axis-sugar", "axis sugar witnesses are not carried")?;
    }
    if !value.loops.scan_binder_conversions.is_empty() {
        reject(
            "loops/scan-binder-conversions",
            "scan binder conversion witnesses are not carried",
        )?;
    }
    if !value.loops.range_coordinates.is_empty() {
        reject(
            "loops/range-coordinates",
            "range coordinate witnesses are not carried",
        )?;
    }
    if !value.loops.labeled_coordinates.is_empty() {
        reject(
            "loops/labeled-coordinates",
            "labeled coordinate witnesses are not carried",
        )?;
    }
    if !value.loops.group_key_candidates.is_empty() {
        reject(
            "loops/group-key-candidates",
            "group key candidate witnesses are not carried",
        )?;
    }
    if !value.bindings.discards.is_empty() {
        reject("bindings/discards", "discard bindings are not carried")?;
    }
    if !value.bindings.destructures.is_empty() {
        reject(
            "bindings/destructures",
            "destructure bindings are not carried",
        )?;
    }
    if !value.bindings.function_modifiers.is_empty() {
        reject(
            "bindings/function-modifiers",
            "function modifier bindings are not carried",
        )?;
    }
    if !value.decls.marks.is_empty() {
        reject("decls/marks", "declaration marks are not carried")?;
    }
    if !value.decls.ordo_enums.is_empty() {
        reject(
            "decls/ordered-enums",
            "ordered enum witnesses are not carried",
        )?;
    }
    if !value.decls.variant_paths.is_empty() {
        reject("decls/variant-paths", "variant paths are not carried")?;
    }
    if !value.reduction_preludes.is_empty() {
        reject("reduction-preludes", "reduction preludes are not carried")?;
    }
    if !value.test_hooks.is_empty() {
        reject("test-hooks", "test hooks are not carried")?;
    }
    if value.trivia.region.is_some() {
        reject(
            "trivia/region",
            "module region declarations are not carried",
        )?;
    }
    Ok(())
}

fn encode_trivia(
    value: &HirTriviaSidecar,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("trivia", path)?;
    if !value.attachments.is_empty() {
        record.field(
            "attachments",
            Sexp::List(
                value
                    .attachments
                    .iter()
                    .enumerate()
                    .map(|(index, attachment)| {
                        encode_attachment(
                            attachment,
                            interner,
                            &indexed(path, "attachments", index),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if !value.block_ends.is_empty() {
        record.field(
            "block-ends",
            Sexp::List(
                value
                    .block_ends
                    .iter()
                    .enumerate()
                    .map(|(index, end)| encode_block_end(end, &indexed(path, "block-ends", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if let HirEntryPresentation::Explicit { start_anchor } = &value.entry {
        let entry = match start_anchor {
            None => crate::sexp::node("explicit", []),
            Some(anchor) => crate::sexp::node("explicit", [Sexp::Uint(u64::from(anchor.0))]),
        };
        record.field("entry", entry);
    }
    if !value.owners.is_empty() {
        record.field(
            "owners",
            Sexp::List(
                value
                    .owners
                    .iter()
                    .enumerate()
                    .map(|(index, owner)| encode_owner(owner, &indexed(path, "owners", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if !program_end_is_default(&value.program_end) {
        record.field(
            "program-end",
            encode_program_end(&value.program_end, &child(path, "program-end"))?,
        );
    }
    record.build()
}

fn encode_owner(owner: &HirTriviaOwner, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("owner", path)?;
    record.field("id", Sexp::Uint(u64::from(owner.id.0)));
    let kind = match &owner.kind {
        HirTriviaOwnerKind::Item => Sexp::Symbol("item".into()),
        HirTriviaOwnerKind::Statement => Sexp::Symbol("statement".into()),
        HirTriviaOwnerKind::Member => Sexp::Symbol("member".into()),
        HirTriviaOwnerKind::UnionSharedField { ordinal } => {
            crate::sexp::node("union-shared-field", [Sexp::Uint(u64::from(*ordinal))])
        }
        HirTriviaOwnerKind::Entry => Sexp::Symbol("entry".into()),
        HirTriviaOwnerKind::BlockEnd => Sexp::Symbol("block-end".into()),
        HirTriviaOwnerKind::ProgramEnd => Sexp::Symbol("program-end".into()),
        HirTriviaOwnerKind::Region => Sexp::Symbol("region".into()),
        HirTriviaOwnerKind::Continuation => Sexp::Symbol("continuation".into()),
    };
    record.field("kind", kind);
    if let Some(semantic) = &owner.semantic {
        record.field(
            "semantic",
            encode_owner_ref(semantic, &child(path, "semantic"))?,
        );
    }
    record.build()
}

fn encode_owner_ref(reference: &HirOwnerRef, path: &str) -> Result<Sexp, HirArtifactError> {
    match reference {
        HirOwnerRef::Hir(id) => Ok(crate::sexp::node("hir-id", [Sexp::Uint(u64::from(id.0))])),
        HirOwnerRef::Def(def) => crate::sexp::encode_def_id(*def)
            .map_err(|error| fail(path, format!("invalid owner definition identity: {error}"))),
    }
}

fn encode_attachment(
    attachment: &HirTriviaAttachment,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("attachment", path)?;
    record.field("anchor", Sexp::Uint(u64::from(attachment.anchor.0)));
    if !attachment.leading.is_empty() {
        record.field(
            "leading",
            Sexp::List(
                attachment
                    .leading
                    .iter()
                    .map(|item| encode_trivia_item(item, interner))
                    .collect::<Vec<_>>(),
            ),
        );
    }
    record.build()
}

fn encode_trivia_item(item: &HirTrivia, interner: &Interner) -> Sexp {
    match item {
        HirTrivia::CommentLine { text, span } => crate::sexp::node(
            "comment",
            [
                crate::sexp::encode_symbol(*text, interner),
                crate::sexp::encode_span(*span),
            ],
        ),
        HirTrivia::Newline { span } => {
            crate::sexp::node("newline", [crate::sexp::encode_span(*span)])
        }
    }
}

fn encode_block_end(end: &HirBlockEnd, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("block-end", path)?;
    record.field("id", Sexp::Uint(u64::from(end.id.0)));
    record.field("span", crate::sexp::encode_span(end.span));
    record.build()
}

fn encode_program_end(end: &HirModuleEnd, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("program-end", path)?;
    record.field("id", Sexp::Uint(u64::from(end.id.0)));
    record.field("span", crate::sexp::encode_span(end.span));
    record.build()
}

fn encode_authored_type(
    authored: &HirAuthoredTypeUse,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("authored", path)?;
    record.field(
        "form",
        encode_type_form(&authored.form, interner, &child(path, "form"))?,
    );
    record.field(
        "site",
        encode_type_site(&authored.site, &child(path, "site"))?,
    );
    record.build()
}

fn encode_type_site(site: &HirTypeSite, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("site", path)?;
    record.field(
        "owner",
        encode_owner_ref(&site.owner, &child(path, "owner"))?,
    );
    record.field("slot", encode_type_slot(&site.slot, &child(path, "slot"))?);
    record.build()
}

fn encode_type_slot(slot: &HirTypeSlot, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("slot", path)?;
    let (kind, ordinal, annotation, field) = match slot {
        HirTypeSlot::Declared => ("declared", None, None, None),
        HirTypeSlot::AliasBody => ("alias-body", None, None, None),
        HirTypeSlot::Parameter(index) => ("parameter", Some(*index), None, None),
        HirTypeSlot::Return => ("return", None, None, None),
        HirTypeSlot::Error => ("error", None, None, None),
        HirTypeSlot::Field(index) => ("field", Some(*index), None, None),
        HirTypeSlot::AnnotationField { annotation, field } => {
            ("annotation-field", None, Some(*annotation), Some(*field))
        }
        HirTypeSlot::ClosureParameter(index) => ("closure-parameter", Some(*index), None, None),
        HirTypeSlot::TupleTypeArgument(index) => ("tuple-type-argument", Some(*index), None, None),
        HirTypeSlot::AscriptionTarget => ("ascription-target", None, None, None),
        HirTypeSlot::ConversionTarget => ("conversion-target", None, None, None),
        HirTypeSlot::TypedZero => ("typed-zero", None, None, None),
        HirTypeSlot::TypeCheckTarget => ("type-check-target", None, None, None),
        HirTypeSlot::PatternType => ("pattern-type", None, None, None),
        HirTypeSlot::DiscardBinding => ("discard-binding", None, None, None),
    };
    record.field("kind", Sexp::Symbol(kind.into()));
    if let Some(annotation) = annotation {
        record.field("annotation", Sexp::Uint(u64::from(annotation)));
    }
    if let Some(field) = field {
        record.field("field", Sexp::Uint(u64::from(field)));
    }
    if let Some(ordinal) = ordinal {
        record.field("ordinal", Sexp::Uint(u64::from(ordinal)));
    }
    record.build()
}

fn encode_type_form(
    form: &HirTypeForm,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("form", path)?;
    if !form.args.is_empty() {
        record.field(
            "args",
            Sexp::List(
                form.args
                    .iter()
                    .enumerate()
                    .map(|(index, arg)| {
                        encode_type_form_arg(arg, interner, &indexed(path, "args", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    let head = match &form.head {
        HirTypeFormHead::Semantic(level) => {
            crate::sexp::node("semantic", [Sexp::Uint(u64::from(level.0))])
        }
        other => {
            let name = match other {
                HirTypeFormHead::Named { .. } => "named",
                HirTypeFormHead::ImportedAlias { .. } => "imported-alias",
                HirTypeFormHead::Infer => "infer",
                HirTypeFormHead::UnionHole => "union-hole",
                HirTypeFormHead::Semantic(_) => "semantic",
            };
            return Err(fail(
                &child(path, "head"),
                format!("unsupported authored type head `{name}` in format 2 spike"),
            ));
        }
    };
    record.field("head", head);
    if let Some(label) = form.label {
        record.field("label", crate::sexp::encode_symbol(label, interner));
    }
    record.field("ty", encode_type_id(form.ty));
    record.build()
}

fn encode_type_form_arg(
    arg: &HirTypeFormArg,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    Ok(match arg {
        HirTypeFormArg::Type(form) => crate::sexp::node(
            "type",
            [encode_type_form(form, interner, &child(path, "type"))?],
        ),
        HirTypeFormArg::Size(id) => crate::sexp::node("size", [Sexp::Uint(u64::from(id.0))]),
        HirTypeFormArg::Name(name) => {
            crate::sexp::node("name", [crate::sexp::encode_symbol(*name, interner)])
        }
        HirTypeFormArg::Range(range) => crate::sexp::node(
            "range",
            [
                encode_range_bound(&range.lo, interner),
                encode_range_bound(&range.hi, interner),
                Sexp::Bool(range.inclusive),
            ],
        ),
        HirTypeFormArg::Policy(policy) => crate::sexp::node(
            "policy",
            [crate::sexp::encode_generic_policy_arg(policy, interner)],
        ),
        HirTypeFormArg::Space(space) => crate::sexp::node(
            "space",
            [super::hir::encode_space_expr(
                space,
                interner,
                &child(path, "space"),
            )?],
        ),
    })
}

fn encode_range_bound(bound: &radix_hir::HirRangeBound, interner: &Interner) -> Sexp {
    match bound {
        radix_hir::HirRangeBound::Literal(spelling) => {
            crate::sexp::node("literal", [Sexp::Str(spelling.clone())])
        }
        radix_hir::HirRangeBound::Unbounded { negative } => {
            crate::sexp::node("unbounded", [Sexp::Bool(*negative)])
        }
        radix_hir::HirRangeBound::Name { name, lifted } => crate::sexp::node(
            "name",
            [
                crate::sexp::encode_symbol(*name, interner),
                Sexp::Bool(*lifted),
            ],
        ),
        radix_hir::HirRangeBound::Affine {
            name,
            lifted,
            offset,
        } => crate::sexp::node(
            "affine",
            [
                crate::sexp::encode_symbol(*name, interner),
                Sexp::Bool(*lifted),
                crate::sexp::encode_i128(*offset),
            ],
        ),
    }
}
