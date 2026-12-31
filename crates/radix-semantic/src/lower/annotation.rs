//! Normalize parsed annotations into HIR metadata and callable generic constraints.
//!
//! Declaration and entry lowering supply syntax from the enclosing `Lowerer`'s program, with
//! the same interner, resolver, and type table. Optional `AnnotationContractMetadata` is keyed
//! by application span: a matching resolved application takes precedence over syntax lowering.
//! Contract discovery, attachment checks, and constant-payload validation belong to
//! `annotation_contract`; a missing metadata entry is not a successful validation result.
//!
//! Built-in syntax views normalize sugar and braced forms into `HirAnnotation` fields. Generic
//! braced expression fields become HIR expressions, whereas unpromoted statement annotations
//! retain raw tokens. Only the resolved-contract path sets `contract_id`; `None` covers both
//! compiler-owned and unresolved families. The returned records still need their owning
//! interner and type table. Built-in builders often use the whole annotation's span rather
//! than the individual payload token's span.
//!
//! Item-owned type fields can record authored forms in `HirPresentation`, keyed by owner,
//! annotation ordinal, and type-field ordinal. `brace_authored` distinguishes selected authored
//! forms, but some sugar deliberately normalizes to braced records; it is not a universal
//! record of source syntax. This file also applies closed domains to callable generic rows and
//! projects availability and device-role metadata. It does not typecheck payload expressions,
//! prove contract conformance, or establish host target availability. Braced availability targets
//! are checked against the static target-name vocabulary.
//!
//! Helpers intern names and types, allocate expression IDs, update capture counters and the
//! presentation sidecar, and accumulate diagnostics while retaining recovery HIR. The semantic
//! coordinator in `lib.rs` stops before typechecking on lowering errors; a returned annotation
//! alone is not evidence of successful analysis. Declaration lowering in `lower/decl.rs` and
//! typechecking in `passes/typecheck` consume these records. No files are read or processes run.

use super::Lowerer;
use crate::{ContractPayloadValue, Primitive, ResolvedContractApplication, Type, TypeId};
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirAvailability, HirOwnerRef,
    HirTypeParam, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{
    Annotation, AnnotationFamily, AnnotationField, AnnotationFieldKey, AnnotationFieldValue,
    AnnotationKind, AnnotationStmt, BracedAnnotation, CliAnnotation, CommandAnnotation,
    KernelAnnotation, OperandAnnotation, OptionAnnotation, RadixTypeDomainAnnotation, TypeExpr,
    braced_cli_nomen, braced_imperium_nomen, braced_nondum_view, braced_operandus_view,
    braced_optio_view, braced_radix_lane_view, braced_radix_typus_view, braced_verte_view,
    nondum_from_stmt, radix_lane_from_stmt, shader_contract_from_stmt, verte_from_stmt,
};

/// Copy a contract pass's constant payload without introducing executable expressions.
/// Symbols keep their original interner identity; no parsing or type validation occurs here.
fn lower_contract_payload(value: &ContractPayloadValue) -> HirAnnotationValue {
    match value {
        ContractPayloadValue::String(sym) => HirAnnotationValue::String(*sym),
        ContractPayloadValue::Int(n) => HirAnnotationValue::Int(*n),
        ContractPayloadValue::Float(n) => HirAnnotationValue::Float(*n),
        ContractPayloadValue::Bool(b) => HirAnnotationValue::Bool(*b),
        ContractPayloadValue::Nil => HirAnnotationValue::Nil,
    }
}

/// Extract availability metadata from a normalized `nondum` annotation.
///
/// `interner` must own the annotation's family, field-name, and payload symbols. Returns `None`
/// only for another family. A matching family always yields `HirAvailability::NotYet`: absent
/// or wrongly tagged `target` and `ratio` fields leave the corresponding options `None`.
/// A target-less gate means unavailable on every target, not available by default; a missing
/// reason means no explanatory text was supplied. Unknown fields are ignored, and the last
/// correctly tagged occurrence of each recognized field wins. A later wrongly tagged field
/// does not clear an earlier recognized value.
///
/// This is a read-only projection, not a validity check: it emits no diagnostics and neither
/// resolves target names nor checks raw token arguments. Target and reason symbols are copied
/// without resolving their text; their consumers still need the same interner.
///
/// # Panics
///
/// Panics if a family or inspected field-name symbol is outside `interner`'s allocated range.
#[must_use]
pub fn try_parse_nondum_annotation(
    annotation: &HirAnnotation,
    interner: &Interner,
) -> Option<HirAvailability> {
    if AnnotationFamily::from_symbol(annotation.family, interner)
        != Some(AnnotationFamily::Unimplemented)
    {
        return None;
    }

    let mut target = None;
    let mut reason = None;
    for field in &annotation.fields {
        match AnnotationFieldKey::from_symbol(field.name, interner) {
            Some(AnnotationFieldKey::Target) => {
                if let HirAnnotationValue::Symbol(symbol) = field.value {
                    target = Some(symbol);
                }
            }
            Some(AnnotationFieldKey::Reason) => {
                if let HirAnnotationValue::String(symbol) = field.value {
                    reason = Some(symbol);
                }
            }
            _ => {}
        }
    }

    Some(HirAvailability::NotYet { target, reason })
}

impl Lowerer<'_> {
    /// Lower an item's annotation list while capturing type forms under its definition ID.
    ///
    /// The caller supplies the carrying item's ID and must not nest an existing capture: this
    /// clears the owner afterward instead of restoring an outer owner. Empty input returns an
    /// empty list; the owner and all captured sites belong to this lowering run. Only type
    /// fields lower through this capture; resolved constant contract payloads need no type site.
    /// Diagnostics and arena additions are retained even when an annotation recovers.
    pub(super) fn lower_item_annotations(
        &mut self,
        def_id: DefId,
        annotations: &[Annotation],
    ) -> Vec<HirAnnotation> {
        self.annotation_capture = Some(HirOwnerRef::Def(def_id));
        let lowered = self.lower_annotations(annotations);
        self.annotation_capture = None;
        lowered
    }

    /// Preserve annotation order, resetting the type-field counter for each annotation.
    ///
    /// Uses any active carrying owner but does not create one. Annotation ordinals beyond
    /// `u32` saturate at `u32::MAX`; the final ordinal/counter remain in lowering state. Empty
    /// input leaves both counters unchanged. Each annotation keeps its position even on
    /// recovery, so later presentation sites use the original list ordinals.
    ///
    /// Type and expression lowering may append diagnostics; the returned list is not filtered
    /// to validated annotations.
    pub(super) fn lower_annotations(&mut self, annotations: &[Annotation]) -> Vec<HirAnnotation> {
        annotations
            .iter()
            .enumerate()
            .map(|(ordinal, annotation)| {
                self.annotation_ordinal = Some(u32::try_from(ordinal).unwrap_or(u32::MAX));
                self.annotation_field_ordinal = 0;

                self.lower_annotation(annotation)
            })
            .collect()
    }

    /// Lower a type-valued annotation field, capturing its authored form when both a carrying
    /// owner and an annotation ordinal are in scope; otherwise return only its semantic type.
    ///
    /// The field counter counts type-valued fields, not every field in the record. All paths
    /// advance it once, including a recovered type error. Captured sites must not nest another
    /// authored-type capture. Type diagnostics and error types follow `lower/types.rs`; this
    /// entry uses ordinary type-position rules, not parameter or signature rules.
    pub(super) fn lower_annotation_type(&mut self, ty: &TypeExpr) -> TypeId {
        let field_ordinal = self.annotation_field_ordinal;
        self.annotation_field_ordinal += 1;
        match (self.annotation_capture.clone(), self.annotation_ordinal) {
            (Some(owner), Some(annotation)) => self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner,
                    slot: radix_hir::HirTypeSlot::AnnotationField {
                        annotation,
                        field: field_ordinal,
                    },
                },
                ty,
                false,
                false,
            ),
            _ => self.lower_type(ty),
        }
    }

    /// Normalize one annotation, preferring a span-matched resolved contract application.
    ///
    /// Without a resolved application, built-in variants use canonical fields and unknown
    /// families retain generic fields or raw tokens. No contract validity is inferred from
    /// that fallback. Call through `lower_annotations` when ordinal-based type capture matters;
    /// this method alone does not initialize that context. The result retains the application
    /// span; generic expression fields may emit lowering errors and contain recovery nodes.
    pub(super) fn lower_annotation(&mut self, annotation: &Annotation) -> HirAnnotation {
        // Contract payloads have already been checked as constants. Prefer that identity and
        // value representation to lowering their syntax again as executable expressions.
        if let Some(resolved) = self
            .annotation_contracts
            .and_then(|meta| meta.application_at(annotation.span))
        {
            return Self::lower_resolved_contract(resolved, annotation.span);
        }

        match &annotation.kind {
            AnnotationKind::Statement(stmt) => {
                self.lower_statement_annotation(stmt, annotation.span)
            }
            AnnotationKind::RadixTypeDomain(domain) => {
                self.lower_radix_typus_domain(domain, annotation.span)
            }
            AnnotationKind::RadixLane(lane) => {
                let radix_sym = self.intern_annotation_family(AnnotationFamily::Faber);
                self.lower_radix_lane_fields(radix_sym, lane.lane, annotation.span)
            }
            AnnotationKind::FaberDeprecated(dep) => {
                self.lower_faber_deprecated_annotation(dep, annotation.span)
            }
            AnnotationKind::FaberDiagnostic(diag) => {
                self.lower_faber_diagnostic_annotation(diag, annotation.span)
            }
            AnnotationKind::FaberKernel(kernel) => {
                self.lower_faber_kernel_annotation(kernel, annotation.span)
            }
            AnnotationKind::Kernel(nucleum) => {
                self.lower_nucleum_annotation(nucleum, annotation.span)
            }
            // Standalone `@ conversio` marker; the ordered pair is derived
            // and enrolled from the function signature by `lower_functio`.
            AnnotationKind::Conversion => {
                self.unit_annotation(AnnotationFamily::Conversion, annotation.span)
            }
            // `@ ad '<route>'` / `answer '<route>' (...)` carries one canonical route
            // string plus optional `authored_route`, `head`, and `external` fields;
            // `HirAnnotation::ad_route` reads the canonical route.
            AnnotationKind::Route(ad) => {
                let canonical = self.canonicalize_route_symbol(ad.route);
                let mut fields = vec![HirAnnotationField {
                    name: self.intern_annotation_field(AnnotationFieldKey::Route),
                    value: HirAnnotationValue::String(canonical),
                    span: ad.route_span,
                }];
                if canonical != ad.route {
                    fields.push(HirAnnotationField {
                        name: self.interner.intern("authored_route"),
                        value: HirAnnotationValue::String(ad.route),
                        span: ad.route_span,
                    });
                }
                if ad.head_form {
                    fields.push(HirAnnotationField {
                        name: self.interner.intern("head"),
                        value: HirAnnotationValue::Bool(true),
                        span: annotation.span,
                    });
                }
                if ad.external {
                    fields.push(HirAnnotationField {
                        name: self.interner.intern("external"),
                        value: HirAnnotationValue::Bool(true),
                        span: annotation.span,
                    });
                }
                let mut lowered = HirAnnotation::with_fields(
                    self.intern_annotation_family(AnnotationFamily::Route),
                    fields,
                    annotation.span,
                );
                lowered.brace_authored = false;
                lowered
            }
            AnnotationKind::Cli(cli) => self.lower_cli_annotation(cli, annotation.span),
            AnnotationKind::Command(imperium) => {
                self.lower_imperium_annotation(imperium, annotation.span)
            }
            AnnotationKind::Option(optio) => self.lower_optio_annotation(optio, annotation.span),
            AnnotationKind::Operand(operandus) => {
                self.lower_operandus_annotation(operandus, annotation.span)
            }
            AnnotationKind::Future => {
                self.unit_annotation(AnnotationFamily::Future, annotation.span)
            }
            AnnotationKind::Cursor => {
                self.unit_annotation(AnnotationFamily::Stream, annotation.span)
            }
            AnnotationKind::Tag => self.unit_annotation(AnnotationFamily::Tag, annotation.span),
            AnnotationKind::Only => self.unit_annotation(AnnotationFamily::Only, annotation.span),
            AnnotationKind::Skip => self.unit_annotation(AnnotationFamily::Skip, annotation.span),
            AnnotationKind::Measure => {
                self.unit_annotation(AnnotationFamily::Measure, annotation.span)
            }
            AnnotationKind::Public => {
                self.unit_annotation(AnnotationFamily::Public, annotation.span)
            }
            AnnotationKind::Protected => {
                self.unit_annotation(AnnotationFamily::Protected, annotation.span)
            }
            AnnotationKind::Private => {
                self.unit_annotation(AnnotationFamily::Private, annotation.span)
            }
            AnnotationKind::Internal => {
                self.unit_annotation(AnnotationFamily::Internal, annotation.span)
            }
            AnnotationKind::Braced(braced) => self.lower_braced_annotation(braced, annotation.span),
        }
    }

    /// Lower the `@ annotatio` marker of a contract genus, which collection already validated.
    ///
    /// The marker carries only its attachment target. A bare marker or an empty brace body
    /// lowers to a bare record; a braced `target` lowers to the canonical target word, so the
    /// authored identifier, string and type spellings all re-emit alike. The record exists for
    /// source re-emission: nothing reads it as a contract application.
    pub(super) fn lower_annotatio_marker(&mut self, annotation: &Annotation) -> HirAnnotation {
        let family = self.intern_annotation_family(AnnotationFamily::Annotation);
        let mut fields = Vec::new();
        if let AnnotationKind::Braced(braced) = &annotation.kind {
            for field in &braced.fields {
                if field.key != Some(AnnotationFieldKey::Target) {
                    continue;
                }
                let Some(target) =
                    crate::annotation_contract::AnnotationAttachmentTarget::from_field_value(
                        &field.value,
                        self.interner,
                    )
                else {
                    continue;
                };
                fields.push(HirAnnotationField {
                    name: field.name.name,
                    value: HirAnnotationValue::Symbol(self.intern_field_name(target.as_str())),
                    span: field.span,
                });
            }
        }
        let mut lowered = HirAnnotation::with_fields(family, fields, annotation.span);
        lowered.brace_authored = !lowered.fields.is_empty();
        lowered
    }

    /// Copy already validated contract fields and retain their resolved contract identity.
    ///
    /// The supplied span is the application site, not the contract declaration. These records
    /// have no raw arguments and use braced presentation, even if their syntax was sugar.
    fn lower_resolved_contract(
        resolved: &ResolvedContractApplication,
        span: Span,
    ) -> HirAnnotation {
        let fields = resolved
            .fields
            .iter()
            .map(|field| HirAnnotationField {
                name: field.name,
                value: lower_contract_payload(&field.value),
                span: field.span,
            })
            .collect();

        HirAnnotation {
            family: resolved.family,
            fields,
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: Some(resolved.contract_id),
            span,
        }
    }

    /// Recognize built-in braced views before falling back to a generic field record.
    ///
    /// These syntax views are permissive projections, not schema validation: a recognized
    /// optional property can be dropped or defaulted when malformed. If a required view shape
    /// is absent, the generic fallback retains fields as expressions/types instead. The
    /// `contract` marker is special: only literal string fields survive, relying on earlier
    /// validation to have rejected other payloads. No fallback creates a resolved contract ID.
    fn lower_braced_annotation(&mut self, braced: &BracedAnnotation, span: Span) -> HirAnnotation {
        let family = braced.family;

        if family == Some(AnnotationFamily::Contract) {
            // The compiler-owned marker was validated before HIR lowering.
            // Keep its environment a constant metadata value, not an ordinary
            // executable expression in the annotation payload.
            let fields = braced
                .fields
                .iter()
                .filter_map(|field| {
                    let AnnotationFieldValue::Expr(expr) = &field.value else {
                        return None;
                    };
                    let radix_syntax::ExprKind::Literal(radix_syntax::Literal::String(value)) =
                        expr.kind
                    else {
                        return None;
                    };
                    Some(HirAnnotationField {
                        name: field.name.name,
                        value: HirAnnotationValue::String(value),
                        span: field.span,
                    })
                })
                .collect();
            return HirAnnotation::with_fields(braced.name.name, fields, span);
        }

        // Both families lower to the same `nomen` record, so one shared
        // builder covers `@ cli` and `@ imperium`; the family check inside
        // each view helper keeps them mutually exclusive.
        let nomen = braced_cli_nomen(braced, self.interner)
            .or_else(|| braced_imperium_nomen(braced, self.interner));
        if let Some(nomen) = nomen {
            return HirAnnotation {
                family: braced.name.name,
                fields: vec![HirAnnotationField {
                    name: self.intern_annotation_field(AnnotationFieldKey::Name),
                    value: HirAnnotationValue::String(nomen),
                    span,
                }],
                raw_args: Vec::new(),
                has_unpromoted_args: false,
                brace_authored: true,
                contract_id: None,
                span,
            };
        }

        if let Some(view) = braced_optio_view(braced, self.interner) {
            return self.lower_braced_optio(braced.name.name, &view, span);
        }

        if let Some(view) = braced_operandus_view(braced, self.interner) {
            return self.lower_braced_operandus(braced.name.name, &view, span);
        }

        if let Some(view) = braced_nondum_view(braced, self.interner) {
            if let Some(target) = view.target {
                let name = self.interner.resolve(target);
                if !radix_target::Target::ALL
                    .iter()
                    .any(|candidate| candidate.availability_spellings().contains(&name))
                {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::UnstableUnknownTarget,
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "target",
                            name.to_owned(),
                        )],
                        view.target_span.unwrap_or(span),
                    );
                }
            }
            return self.lower_nondum_fields(braced.name.name, view.target, view.ratio, span);
        }

        if let Some(view) = braced_radix_lane_view(braced, self.interner) {
            return self.lower_radix_lane_fields(braced.name.name, view.lane, span);
        }

        if let Some(view) = braced_radix_typus_view(braced, self.interner) {
            return self.lower_braced_radix_typus(braced.name.name, view, span);
        }

        if let Some(view) = braced_verte_view(braced, self.interner) {
            return self.lower_verte_fields(
                braced.name.name,
                view.target,
                view.methodus,
                view.forma_spelling.as_deref(),
                span,
            );
        }

        if matches!(
            family,
            Some(
                AnnotationFamily::Future
                    | AnnotationFamily::Stream
                    | AnnotationFamily::Tag
                    | AnnotationFamily::Only
                    | AnnotationFamily::Skip
                    | AnnotationFamily::Measure
                    | AnnotationFamily::Public
                    | AnnotationFamily::Protected
                    | AnnotationFamily::Private
                    | AnnotationFamily::Internal
            )
        ) && braced.fields.is_empty()
        {
            // Authored empty braced record (`@ futura { }`) — keep the braces.
            return HirAnnotation::with_fields(braced.name.name, Vec::new(), span);
        }

        HirAnnotation {
            family: braced.name.name,
            fields: braced
                .fields
                .iter()
                .map(|field| self.lower_braced_field(field))
                .collect(),
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Normalize a recognized option record to the same field vocabulary as option sugar.
    /// Missing optional properties emit no field; `ubique` is emitted only when true. Defaults
    /// stay expression trees for later analysis rather than being evaluated as metadata here.
    fn lower_braced_optio(
        &mut self,
        family: Symbol,
        view: &radix_syntax::BracedOptionView<'_>,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = vec![HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Binding),
            value: HirAnnotationValue::Symbol(view.binding.name),
            span: view.binding.span,
        }];

        if let Some(short) = view.short {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Short),
                value: HirAnnotationValue::String(short),
                span,
            });
        }
        if let Some(long) = view.long {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Long),
                value: HirAnnotationValue::String(long),
                span,
            });
        }
        if let Some(ty) = view.ty {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Type),
                value: HirAnnotationValue::Type(self.lower_annotation_type(ty)),
                span: ty.span,
            });
        }
        if let Some(description) = view.description {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Description),
                value: HirAnnotationValue::String(description),
                span,
            });
        }
        if view.global {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Global),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        if let Some(default) = view.default {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Default),
                value: HirAnnotationValue::Expr(Box::new(self.lower_expr(default))),
                span: default.span,
            });
        }

        HirAnnotation::with_fields(family, fields, span)
    }

    /// Normalize a recognized operand record, retaining its type and binding unconditionally.
    /// Rest/global flags are presence-only true fields; omitted descriptions and defaults do
    /// not create placeholders. Type fields participate in the active authored-type capture.
    fn lower_braced_operandus(
        &mut self,
        family: Symbol,
        view: &radix_syntax::BracedOperandView<'_>,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = Vec::new();
        if view.is_rest {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Rest),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        fields.push(HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Type),
            value: HirAnnotationValue::Type(self.lower_annotation_type(view.ty)),
            span: view.ty.span,
        });
        fields.push(HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Binding),
            value: HirAnnotationValue::Symbol(view.binding.name),
            span: view.binding.span,
        });
        if let Some(description) = view.description {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Description),
                value: HirAnnotationValue::String(description),
                span,
            });
        }
        if view.global {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Global),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        if let Some(default) = view.default {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Default),
                value: HirAnnotationValue::Expr(Box::new(self.lower_expr(default))),
                span: default.span,
            });
        }

        HirAnnotation::with_fields(family, fields, span)
    }

    /// Lower a generic record field without interpreting its name or folding its expression.
    /// Field spans remain the syntax spans; type-valued fields use the active capture context.
    fn lower_braced_field(&mut self, field: &AnnotationField) -> HirAnnotationField {
        let name = field.name.name;
        let value = match &field.value {
            AnnotationFieldValue::Expr(expr) => {
                HirAnnotationValue::Expr(Box::new(self.lower_expr(expr)))
            }
            AnnotationFieldValue::Type(ty) => {
                HirAnnotationValue::Type(self.lower_annotation_type(ty))
            }
        };
        HirAnnotationField {
            name,
            value,
            span: field.span,
        }
    }

    /// Build a fieldless bare marker; the braced path must remain distinct for re-emission.
    fn unit_annotation(&mut self, family: AnnotationFamily, span: Span) -> HirAnnotation {
        let mut annotation =
            HirAnnotation::with_fields(self.intern_annotation_family(family), Vec::new(), span);
        // Bare marker (`@ futura`); braced empty records route through the
        // braced-annotation path with the authored flag set.
        annotation.brace_authored = false;
        annotation
    }

    /// Promote recognized token-based families into fields without reparsing arbitrary ones.
    ///
    /// Known empty markers stay bare. The fallback preserves tokens verbatim, leaves fields
    /// empty, and uses braced presentation; this flag is not a universal syntax witness. The
    /// syntax views decide which token shapes match; this path adds no payload validation.
    fn lower_statement_annotation(&mut self, stmt: &AnnotationStmt, span: Span) -> HirAnnotation {
        let family = stmt.name.name;

        if let Some(view) = shader_contract_from_stmt(stmt) {
            return HirAnnotation::with_fields(
                family,
                vec![HirAnnotationField {
                    name: self.intern_annotation_field(AnnotationFieldKey::Role),
                    value: HirAnnotationValue::String(view.role),
                    span: view.span,
                }],
                span,
            );
        }

        if let Some(view) = nondum_from_stmt(stmt, self.interner) {
            return self.lower_nondum_fields(family, view.target, view.ratio, span);
        }

        if let Some(view) = radix_lane_from_stmt(stmt, self.interner) {
            return self.lower_radix_lane_fields(family, view.lane, span);
        }

        if let Some(view) = verte_from_stmt(stmt, self.interner) {
            return self.lower_verte_fields(
                family,
                view.target,
                view.methodus,
                view.forma_spelling.as_deref(),
                span,
            );
        }

        if matches!(
            AnnotationFamily::from_symbol(family, self.interner),
            Some(
                AnnotationFamily::Future
                    | AnnotationFamily::Stream
                    | AnnotationFamily::Kernel
                    | AnnotationFamily::Only
                    | AnnotationFamily::Skip
                    | AnnotationFamily::Measure
            )
        ) && stmt.args.is_empty()
        {
            let mut annotation = HirAnnotation::with_fields(family, Vec::new(), span);
            annotation.brace_authored = false;
            return annotation;
        }

        // Unknown token syntax must remain available to its eventual consumer. Guessing an
        // expression here would both lose the original tokens and impose unrelated scope rules.
        HirAnnotation {
            family,
            fields: Vec::new(),
            raw_args: stmt.args.clone(),
            has_unpromoted_args: !stmt.args.is_empty(),
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Share availability normalization between sugar and braced views.
    /// An absent target or reason produces no field, not a sentinel symbol or empty string.
    fn lower_nondum_fields(
        &mut self,
        family: Symbol,
        target: Option<Symbol>,
        ratio: Option<Symbol>,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = Vec::new();
        if let Some(target) = target {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Target),
                value: HirAnnotationValue::Symbol(target),
                span,
            });
        }
        if let Some(ratio) = ratio {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Reason),
                value: HirAnnotationValue::String(ratio),
                span,
            });
        }
        HirAnnotation::with_fields(family, fields, span)
    }

    /// Represent a selected `radix` lane as a string-valued field for downstream lane analysis.
    /// This does not resolve or validate the lane against declarations.
    fn lower_radix_lane_fields(
        &mut self,
        family: Symbol,
        lane: Symbol,
        span: Span,
    ) -> HirAnnotation {
        HirAnnotation {
            family,
            fields: vec![HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Lane),
                value: HirAnnotationValue::String(lane),
                span,
            }],
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Preserve a braced type domain as a parameter symbol plus ordered `allowed` type fields.
    /// Concrete-member checks and duplicate elimination occur when applying the constraint.
    fn lower_braced_radix_typus(
        &mut self,
        family: Symbol,
        view: radix_syntax::RadixTypeView<'_>,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = vec![HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Param),
            value: HirAnnotationValue::Symbol(view.param),
            span: view.param_span,
        }];
        for ty in view.allowed {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Allowed),
                value: HirAnnotationValue::Type(self.lower_annotation_type(ty)),
                span: ty.span,
            });
        }
        HirAnnotation::with_fields(family, fields, span)
    }

    /// Build target-specific emission metadata, preferring a method over a format if both exist.
    /// Target/method/format validity is not checked here; omitted options produce no fields.
    fn lower_verte_fields(
        &mut self,
        family: Symbol,
        target: Symbol,
        methodus: Option<Symbol>,
        forma_spelling: Option<&str>,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = vec![HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Target),
            value: HirAnnotationValue::Symbol(target),
            span,
        }];
        if let Some(methodus) = methodus {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Method),
                value: HirAnnotationValue::String(methodus),
                span,
            });
        } else if let Some(forma_spelling) = forma_spelling {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Template),
                value: HirAnnotationValue::String(self.interner.intern(forma_spelling)),
                span,
            });
        }
        HirAnnotation::with_fields(family, fields, span)
    }

    /// Carry nucleus role and non-default safety tier without deciding device-role legality.
    fn lower_nucleum_annotation(
        &mut self,
        nucleum: &KernelAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let family = self.intern_annotation_family(AnnotationFamily::Kernel);
        let mut fields = Vec::new();
        // The tier is carried as its Latin keyword identity (`laxus`,
        // `intutus`); the default tier writes nothing.
        if let Some(identity) = nucleum.tier.identity() {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Tier),
                value: HirAnnotationValue::Symbol(self.intern_field_name(identity)),
                span,
            });
        }
        // Authored brace shape: `@ nucleum { … }` keeps braces; the sugar
        // markers (`@ kernel`, `@ kernel laxus`) stay bare.
        let braced = nucleum.braced;
        let mut annotation = HirAnnotation::with_fields(family, fields, span);
        annotation.brace_authored = braced;
        annotation
    }

    /// Normalize CLI-name sugar into the same string `nomen` field as a braced CLI record.
    fn lower_cli_annotation(&mut self, cli: &CliAnnotation, span: Span) -> HirAnnotation {
        HirAnnotation {
            family: self.intern_annotation_family(AnnotationFamily::Cli),
            fields: vec![HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Name),
                value: HirAnnotationValue::String(cli.name),
                span,
            }],
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Normalize command-name sugar into a string `nomen` field; command validation is separate.
    fn lower_imperium_annotation(
        &mut self,
        imperium: &CommandAnnotation,
        span: Span,
    ) -> HirAnnotation {
        HirAnnotation {
            family: self.intern_annotation_family(AnnotationFamily::Command),
            fields: vec![HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Name),
                value: HirAnnotationValue::String(imperium.name),
                span,
            }],
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Normalize option sugar, preserving optional properties only when supplied.
    /// Types use authored capture and defaults remain HIR expressions, matching the braced path.
    fn lower_optio_annotation(&mut self, optio: &OptionAnnotation, span: Span) -> HirAnnotation {
        let mut fields = vec![HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Binding),
            value: HirAnnotationValue::Symbol(optio.binding.name),
            span: optio.binding.span,
        }];

        if let Some(short) = optio.short {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Short),
                value: HirAnnotationValue::String(short),
                span,
            });
        }
        if let Some(long) = optio.long {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Long),
                value: HirAnnotationValue::String(long),
                span,
            });
        }
        if let Some(ty) = &optio.ty {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Type),
                value: HirAnnotationValue::Type(self.lower_annotation_type(ty)),
                span: ty.span,
            });
        }
        if let Some(description) = optio.description {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Description),
                value: HirAnnotationValue::String(description),
                span,
            });
        }
        if optio.global {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Global),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        if let Some(default) = &optio.default {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Default),
                value: HirAnnotationValue::Expr(Box::new(self.lower_expr(default))),
                span: default.span,
            });
        }

        HirAnnotation::with_fields(
            self.intern_annotation_family(AnnotationFamily::Option),
            fields,
            span,
        )
    }

    /// Normalize operand sugar without deciding CLI cardinality, binding, or default validity.
    /// The canonical fields match the braced path, including presence-only rest/global flags.
    fn lower_operandus_annotation(
        &mut self,
        operandus: &OperandAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = Vec::new();
        if operandus.is_rest {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Rest),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        fields.push(HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Type),
            value: HirAnnotationValue::Type(self.lower_annotation_type(&operandus.ty)),
            span: operandus.ty.span,
        });
        fields.push(HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Binding),
            value: HirAnnotationValue::Symbol(operandus.binding.name),
            span: operandus.binding.span,
        });
        if let Some(description) = operandus.description {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Description),
                value: HirAnnotationValue::String(description),
                span,
            });
        }
        if operandus.global {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Global),
                value: HirAnnotationValue::Bool(true),
                span,
            });
        }
        if let Some(default) = &operandus.default {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Default),
                value: HirAnnotationValue::Expr(Box::new(self.lower_expr(default))),
                span: default.span,
            });
        }

        HirAnnotation::with_fields(
            self.intern_annotation_family(AnnotationFamily::Operand),
            fields,
            span,
        )
    }

    /// Lower type-domain sugar to the same repeated `allowed` fields as the braced form.
    /// Preserve input order here; constraint application handles admission and deduplication.
    fn lower_radix_typus_domain(
        &mut self,
        domain: &RadixTypeDomainAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = vec![HirAnnotationField {
            name: self.intern_annotation_field(AnnotationFieldKey::Param),
            value: HirAnnotationValue::Symbol(domain.param.name),
            span: domain.param.span,
        }];
        for ty in &domain.allowed {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Allowed),
                value: HirAnnotationValue::Type(self.lower_annotation_type(ty)),
                span: ty.span,
            });
        }

        HirAnnotation::with_fields(
            self.intern_annotation_family(AnnotationFamily::Faber),
            fields,
            span,
        )
    }

    /// Lower `@ faber deprecated` (`la`: `@ faber obsoletum`) into a normalized `HirAnnotation`
    /// carrying `raw_args = [Ident("obsoletum")]` plus any populated metadata fields.
    fn lower_faber_deprecated_annotation(
        &mut self,
        dep: &radix_syntax::FaberDeprecatedAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = Vec::new();
        if let Some(since) = dep.since {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Since),
                value: HirAnnotationValue::String(since),
                span: dep.since_span.unwrap_or(span),
            });
        }
        if let Some(note) = dep.note {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Note),
                value: HirAnnotationValue::String(note),
                span: dep.note_span.unwrap_or(span),
            });
        }
        if let Some(replace) = dep.replace {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Replace),
                value: HirAnnotationValue::String(replace),
                span: dep.replace_span.unwrap_or(span),
            });
        }
        if let Some(retired) = dep.retired {
            fields.push(HirAnnotationField {
                name: self.intern_annotation_field(AnnotationFieldKey::Retired),
                value: HirAnnotationValue::String(retired),
                span: dep.retired_span.unwrap_or(span),
            });
        }
        let directive_sym = self
            .interner
            .intern(radix_lexer::KeywordId::Obsoletum.canonical_key());
        HirAnnotation {
            family: self.intern_annotation_family(AnnotationFamily::Faber),
            fields,
            raw_args: vec![radix_lexer::Token::new(
                radix_lexer::TokenKind::Ident(directive_sym),
                span,
            )],
            has_unpromoted_args: false,
            brace_authored: dep.braced,
            contract_id: None,
            span,
        }
    }

    /// Lower `@ faber allow/warn/deny(...)` (`la`: `permitte`/`mone`/`nega`) into a normalized
    /// `HirAnnotation` carrying `raw_args = [Ident(level_kw), Ident(target0), ...]`.
    fn lower_faber_diagnostic_annotation(
        &mut self,
        diag: &radix_syntax::FaberDiagnosticAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let level_kw = match diag.level {
            radix_syntax::DiagnosticDirectiveLevel::Allow => radix_lexer::KeywordId::Permitte,
            radix_syntax::DiagnosticDirectiveLevel::Warn => radix_lexer::KeywordId::Mone,
            radix_syntax::DiagnosticDirectiveLevel::Deny => radix_lexer::KeywordId::Nega,
        };
        let level_sym = self.interner.intern(level_kw.canonical_key());
        let mut raw_args = vec![radix_lexer::Token::new(
            radix_lexer::TokenKind::Ident(level_sym),
            diag.directive_span,
        )];
        for target in &diag.targets {
            let sym = self.interner.intern(&target.name);
            raw_args.push(radix_lexer::Token::new(
                radix_lexer::TokenKind::Ident(sym),
                target.span,
            ));
        }
        HirAnnotation {
            family: self.intern_annotation_family(AnnotationFamily::Faber),
            fields: Vec::new(),
            raw_args,
            has_unpromoted_args: false,
            brace_authored: false,
            contract_id: None,
            span,
        }
    }

    /// Lower `@ faber kernel { suffix = "..." }` into a normalized `HirAnnotation`
    /// carrying `fields = [suffix = String(...)]` (persisted by FHIR) and
    /// `raw_args = [Ident("kernel")]`.
    fn lower_faber_kernel_annotation(
        &mut self,
        kernel: &radix_syntax::FaberKernelAnnotation,
        span: Span,
    ) -> HirAnnotation {
        let mut fields = Vec::new();
        if let Some(suffix) = kernel.suffix {
            fields.push(HirAnnotationField {
                name: self.interner.intern("suffix"),
                value: HirAnnotationValue::String(suffix),
                span: kernel.suffix_span.unwrap_or(span),
            });
        }
        let directive_sym = self.interner.intern("kernel");
        HirAnnotation {
            family: self.intern_annotation_family(AnnotationFamily::Faber),
            fields,
            raw_args: vec![radix_lexer::Token::new(
                radix_lexer::TokenKind::Ident(directive_sym),
                span,
            )],
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// Merge `radix` closed domains into an already lowered callable generic row.
    ///
    /// Parameters are matched by symbol in this row, not by resolver lookup. Unknown names,
    /// non-type parameters, contract-bounded and float-constrained parameters, and
    /// non-concrete members diagnose at the offending field. Invalid members are skipped while
    /// valid members still accumulate;
    /// an empty result is `OneOf([])`, not an unconstrained `Any` parameter. Annotations lacking
    /// a symbol-valued `param`, and fields with unrecognized names/value tags, are ignored.
    ///
    /// Repeated domains extend an existing `OneOf`; sorting followed by adjacent semantic
    /// equality deduplication collapses alias-equal duplicates. Retained entries remain type
    /// IDs, not expanded type trees, and their order is the sorted order rather than source
    /// order. Diagnostics do not roll back earlier changes to the row.
    ///
    /// Callers must already have installed callable bounds so an `Implet` or `Float`
    /// constraint can be rejected rather than overwritten. On error, `current_span` remains at
    /// the last rejected
    /// field; callers needing a different default diagnostic location must establish it again.
    pub(super) fn apply_type_param_constraints_from_annotations(
        &mut self,
        type_params: &mut [HirTypeParam],
        annotations: &[HirAnnotation],
    ) {
        for annotation in annotations {
            if !AnnotationFamily::from_symbol(annotation.family, self.interner)
                .is_some_and(AnnotationFamily::is_faber_or_radix)
            {
                continue;
            }

            let Some(param_field) = annotation.fields.iter().find(|field| {
                AnnotationFieldKey::from_symbol(field.name, self.interner)
                    == Some(AnnotationFieldKey::Param)
            }) else {
                continue;
            };
            let HirAnnotationValue::Symbol(param_name) = param_field.value else {
                continue;
            };

            let Some(param_index) = type_params
                .iter()
                .position(|param| param.name == param_name)
            else {
                self.current_span = param_field.span;
                self.error(radix_diagnostics::DiagnosticId::RadixTypeUnknownGeneric);
                continue;
            };
            if type_params[param_index].kind != radix_syntax::GenericParamKind::Type {
                self.current_span = param_field.span;
                self.error(radix_diagnostics::DiagnosticId::RadixTypeNotTypeParam);
                continue;
            }

            let mut allowed = match &type_params[param_index].constraint {
                HirTypeParamConstraint::Any => Vec::new(),
                HirTypeParamConstraint::OneOf(existing) => existing.clone(),
                // A closed type list and a contract or numeric-family bound use distinct
                // constraint variants; reject the combination rather than overwrite the bound.
                HirTypeParamConstraint::Implements(_)
                | HirTypeParamConstraint::Float
                | HirTypeParamConstraint::Signed
                | HirTypeParamConstraint::Unsigned
                | HirTypeParamConstraint::Bits
                | HirTypeParamConstraint::Word
                | HirTypeParamConstraint::Page
                | HirTypeParamConstraint::Decimal => {
                    self.current_span = param_field.span;
                    self.error(radix_diagnostics::DiagnosticId::RadixTypeBoundedParam);
                    continue;
                }
            };
            for field in &annotation.fields {
                if AnnotationFieldKey::from_symbol(field.name, self.interner)
                    != Some(AnnotationFieldKey::Allowed)
                {
                    continue;
                }
                let HirAnnotationValue::Type(ty) = field.value else {
                    continue;
                };
                if !self.type_param_domain_member_is_concrete(ty) {
                    self.current_span = field.span;
                    self.error(radix_diagnostics::DiagnosticId::RadixTypeAllowedTypeNotConcrete);
                    continue;
                }
                allowed.push(ty);
            }
            // Sorting before adjacent dedup avoids a quadratic distinct-member scan.
            // Equal aliases must cluster by semantic key, not just by arena ordinal:
            // otherwise an unrelated member between an alias and its target survives
            // deduplication, and length-based constraint comparison sees a false difference.
            allowed.sort_by_key(|id| (self.types.union_member_sort_key(*id).0, id.0));
            allowed.dedup_by(|a, b| self.types.equals(*a, *b));
            type_params[param_index].constraint = HirTypeParamConstraint::OneOf(allowed);
        }
    }

    /// Project every `nondum` record into availability metadata in annotation order.
    /// Empty means none matched; duplicates are retained and fields follow the permissive
    /// rules of `try_parse_nondum_annotation`, without new diagnostics.
    pub(super) fn lower_availability_from_annotations(
        &self,
        annotations: &[HirAnnotation],
    ) -> Vec<HirAvailability> {
        annotations
            .iter()
            .filter_map(|a| try_parse_nondum_annotation(a, self.interner))
            .collect()
    }

    /// Test family identity without considering fields, raw arguments, or contract IDs.
    /// The interner must own the supplied annotation symbols; an empty list returns false.
    pub(super) fn annotation_family_is(
        annotations: &[HirAnnotation],
        interner: &radix_lexer::Interner,
        family: AnnotationFamily,
    ) -> bool {
        annotations.iter().any(|annotation| {
            AnnotationFamily::from_symbol(annotation.family, interner) == Some(family)
        })
    }

    /// Return whether any normalized `nucleum` annotation selects the kernel bit.
    ///
    /// Any `nucleum` record marks a kernel; no matching annotations yields `false`. The
    /// retired `fragment` spellings never reach lowering: the parser refuses them with
    /// `nucleum_fragment_mode_retired` before an annotation exists.
    pub(super) fn nucleum_entry_bit(
        annotations: &[HirAnnotation],
        interner: &radix_lexer::Interner,
    ) -> bool {
        Self::annotation_family_is(annotations, interner, AnnotationFamily::Kernel)
    }

    /// Intern a typed compiler-owned annotation family name in the program's symbol arena.
    fn intern_annotation_family(&mut self, family: AnnotationFamily) -> Symbol {
        self.interner.intern(family.canonical_name())
    }

    /// Intern a typed compiler-owned annotation field key in the program's symbol arena.
    fn intern_annotation_field(&mut self, field: AnnotationFieldKey) -> Symbol {
        self.interner.intern(field.canonical_name())
    }

    /// Intern compiler-owned canonical field/family spelling in the program's symbol arena.
    fn intern_field_name(&mut self, name: &str) -> Symbol {
        self.interner.intern(name)
    }

    /// Test the type structure accepted in an `allowed` domain member.
    ///
    /// Reject unknown/error types, generic type parameters, inference variables, and marker
    /// holes through every traversed type component. Function types must also have no generic
    /// row. Nominal definitions are accepted without inspecting their declarations; dimensions,
    /// bounds, and applied size arguments are not checked for concreteness here.
    ///
    /// Rejection concerns type structure, not whether a type is inhabited or usable on a
    /// target. Empty structural rows pass vacuously. The exhaustive match requires each new
    /// type carrier to make an explicit admission decision.
    fn type_param_domain_member_is_concrete(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::Primitive(Primitive::Unknown)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Rational
            | Type::Error => false,
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedQueue { element: inner, .. }
            | Type::BoundedStack { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Option(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => self.type_param_domain_member_is_concrete(*inner),
            Type::PromiseFailable(first, second)
            | Type::AsyncCursor(first, second)
            | Type::Map(first, second)
            | Type::Ledger(first, second) => {
                self.type_param_domain_member_is_concrete(*first)
                    && self.type_param_domain_member_is_concrete(*second)
            }
            Type::Record(fields) => fields
                .values()
                .all(|field| self.type_param_domain_member_is_concrete(*field)),
            Type::Func(sig) => {
                sig.type_params.is_empty()
                    && sig
                        .params
                        .iter()
                        .all(|param| self.type_param_domain_member_is_concrete(param.ty))
                    && self.type_param_domain_member_is_concrete(sig.ret)
                    && sig
                        .err
                        .is_none_or(|err| self.type_param_domain_member_is_concrete(err))
            }
            Type::Applied(base, args) => {
                self.type_param_domain_member_is_concrete(*base)
                    && args.iter().all(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.type_param_domain_member_is_concrete(*id)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            true
                        }
                    })
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => members
                .iter()
                .all(|member| self.type_param_domain_member_is_concrete(*member)),
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Pages { .. }
            | Type::SizedNumeric(..)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => true,
        }
    }
}

#[cfg(test)]
#[path = "annotation_test.rs"]
mod annotation_test;
