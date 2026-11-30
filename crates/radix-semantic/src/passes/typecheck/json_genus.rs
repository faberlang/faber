//! Declaration validation for compiler-owned `@ json` genera and field names.
//!
//! `collect.rs` records local JSON genera before `item.rs` checks their fields;
//! imported JSON identities come from the resolver. Inputs are lowered HIR,
//! the matching type arena and interner, and the complete `json_structs` set.
//! Nested genera are accepted by identity, not recursively expanded, so forward
//! references and recursive nominal declarations do not depend on check order.
//! Membership marks a declaration for JSON use; it does not certify that its
//! fields passed validation. Each local declaration is checked independently,
//! and imported declarations are not revalidated by this module.
//!
//! Checks append `AnnotationInvalid` diagnostics without changing HIR or the
//! JSON identity set; type resolution may compress checker substitutions.
//! Error types and unsolved ordinary inference holes are tolerated to avoid
//! secondary errors; this is not a final inference check.
//! Missing interner data disables annotation recognition. No I/O occurs here.
//! Generic annotation handling lives elsewhere; JSON literal typing is in
//! `lookup.rs`, and conversion admission is in `convert.rs`, not this module.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::{HirAnnotation, HirAnnotationValue, HirExpressionKind, HirField, HirLiteral};

// Declaration eligibility, field representation, and naming failures stay distinct
// so diagnostics can explain which part of the JSON contract was refused.
const ISSUE_JSON_ANNOTATION_UNSUPPORTED_SITE: &str = "json_annotation_unsupported_site";
const ISSUE_JSON_FIELD_ANNOTATION_OUTSIDE_JSON_GENUS: &str =
    "json_field_annotation_outside_json_genus";
const ISSUE_JSON_GENUS_FIELD_TYPE_UNSUPPORTED: &str = "json_genus_field_type_unsupported";
const ISSUE_JSON_GENUS_MAP_KEY_NOT_TEXT: &str = "json_genus_map_key_not_textus";
const ISSUE_JSON_GENUS_NESTED_REQUIRES_JSON: &str = "json_genus_nested_requires_json";
const ISSUE_JSON_FIELD_ANNOTATION_OPTION: &str = "json_field_annotation_option";
const ISSUE_JSON_FIELD_NOMEN_EMPTY: &str = "json_field_nomen_empty";
const ISSUE_JSON_GENUS_DUPLICATE_FIELD_NAME: &str = "json_genus_duplicate_field_name";

impl TypeChecker<'_> {
    /// Whether any annotation family spells `json` in this checker's interner.
    ///
    /// Used during declaration collection; does not validate annotation fields.
    /// Returns false for an empty slice or when no interner was supplied.
    pub fn annotations_contain_json(&self, annotations: &[HirAnnotation]) -> bool {
        annotations
            .iter()
            .any(|annotation| self.annotation_is_json(annotation))
    }

    /// Append one invalid-annotation diagnostic per `json` annotation at a forbidden site.
    ///
    /// `site` is the diagnostic argument naming the declaration kind. The caller
    /// decides which sites are forbidden; function and entry checking use this
    /// helper. Unrecognized families, including all families without an interner,
    /// are ignored. Annotations remain in HIR after rejection.
    pub fn reject_json_annotations_on_site(
        &mut self,
        annotations: &[HirAnnotation],
        site: &'static str,
    ) {
        for annotation in annotations {
            if self.annotation_is_json(annotation) {
                self.errors.push(
                    SemanticError::structured(
                        SemanticErrorKind::AnnotationInvalid,
                        annotation.span,
                    )
                    .with_arg("issue", ISSUE_JSON_ANNOTATION_UNSUPPORTED_SITE)
                    .with_arg("site", site),
                );
            }
        }
    }

    /// Validate field types and effective JSON names for one collected genus.
    ///
    /// `def_id` must identify `strukt`; the caller must populate `json_structs`
    /// before checking any genus. For a JSON genus, reject static fields,
    /// unsupported value types, and duplicate effective names. Other genera
    /// reject valid JSON field-name annotations; malformed ones report their
    /// own annotation errors first.
    ///
    /// Errors accumulate at field or annotation spans without removing the
    /// declaration or withdrawing its JSON identity. Static fields are refused
    /// before value-type and collision checks and do not enter the name table.
    /// Names fall back to authored field names when no valid rename is returned,
    /// so an invalid rename can also expose a duplicate name. This does not check
    /// field defaults or generate serialization metadata; `item.rs` checks defaults.
    pub fn check_json_struct_contract(&mut self, def_id: DefId, strukt: &HirStruct) {
        let is_json = self.json_structs.contains(&def_id);
        let mut output_names = FxHashMap::default();

        for field in &strukt.fields {
            let json_field = self.json_field_nomen(field);
            if !is_json && json_field.is_some() {
                self.error_issue(
                    SemanticErrorKind::AnnotationInvalid,
                    ISSUE_JSON_FIELD_ANNOTATION_OUTSIDE_JSON_GENUS,
                    field.span,
                );
                continue;
            }

            if !is_json {
                continue;
            }

            if field.is_static() {
                self.error_issue(
                    SemanticErrorKind::AnnotationInvalid,
                    ISSUE_JSON_GENUS_FIELD_TYPE_UNSUPPORTED,
                    field.span,
                );
                continue;
            }

            // Validate the value independently of its name so one malformed
            // field does not hide a separate naming conflict on that field.
            self.check_json_safe_type(field.ty, field.span);
            let output_name = match json_field {
                Some(name) => name,
                None => field.name,
            };
            if let Some(previous) = output_names.insert(output_name, field.span) {
                let name = self.resolve_symbol_for_diag(output_name);
                self.errors.push(
                    SemanticError::structured(SemanticErrorKind::AnnotationInvalid, field.span)
                        .with_arg("issue", ISSUE_JSON_GENUS_DUPLICATE_FIELD_NAME)
                        .with_arg("name", name)
                        .with_arg("previous_span", format!("{previous:?}")),
                );
            }
        }
    }

    /// Check the JSON field subset after resolving aliases and substitutions.
    ///
    /// Scalar leaves are null, Boolean, bare/sized `numerus` or `fractus`, bare
    /// text/ASCII, and bare/precision-sized instants. Dynamic `valor`, `json`, and
    /// `ignotum` are not field escapes. Arrays, options, and map values recurse;
    /// map keys must resolve to bare `textus`. Nominal leaves require membership
    /// in `json_structs`, leaving their own fields to declaration checking.
    /// `Error` and `Infer` leaves deliberately produce no additional diagnostic.
    /// References, applied generic nominals, bounded strings, and collection
    /// kinds not matched below are refused rather than inferred to be JSON-safe.
    fn check_json_safe_type(&mut self, ty: TypeId, span: radix_lexer::Span) {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Primitive(
                Primitive::Nihil
                | Primitive::Bivalens
                | Primitive::Numerus
                | Primitive::Fractus
                | Primitive::Textus
                | Primitive::Ascii
                | Primitive::Instans,
            )
            | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
            | Type::SizedInstans(_)
            | Type::Error
            | Type::Infer(_) => {}
            Type::Array(inner) | Type::Option(inner) => {
                self.check_json_safe_type(inner, span);
            }
            Type::Map(key, value) => {
                if !matches!(
                    self.types.get(self.resolve_inferred_type(key)),
                    Type::Primitive(Primitive::Textus)
                ) {
                    self.error_issue(
                        SemanticErrorKind::AnnotationInvalid,
                        ISSUE_JSON_GENUS_MAP_KEY_NOT_TEXT,
                        span,
                    );
                }
                self.check_json_safe_type(value, span);
            }
            Type::Union(members) => self.check_json_union(members, span),
            Type::Struct(nested) if self.json_structs.contains(&nested) => {}
            Type::Struct(_) => {
                self.error_issue(
                    SemanticErrorKind::AnnotationInvalid,
                    ISSUE_JSON_GENUS_NESTED_REQUIRES_JSON,
                    span,
                );
            }
            _ => {
                self.error_issue(
                    SemanticErrorKind::AnnotationInvalid,
                    ISSUE_JSON_GENUS_FIELD_TYPE_UNSUPPORTED,
                    span,
                );
            }
        }
    }

    /// Admit a union only when exactly one non-`nihil` constituent remains.
    ///
    /// This accepts the nullable-union subset without requiring a null member
    /// to be present. Entries are counted, not deduplicated or recursively
    /// flattened; the survivor must independently satisfy the JSON field rules.
    /// Arbitrary tagged alternatives have no representation admitted here.
    fn check_json_union(&mut self, members: Vec<TypeId>, span: radix_lexer::Span) {
        let nihil = self.types.primitive(Primitive::Nihil);
        let mut non_nil = Vec::new();
        for member in members {
            let resolved = self.resolve_inferred_type(member);
            if self.types.equals(resolved, nihil) {
                continue;
            }
            non_nil.push(resolved);
        }
        if non_nil.len() != 1 {
            self.error_issue(
                SemanticErrorKind::AnnotationInvalid,
                ISSUE_JSON_GENUS_FIELD_TYPE_UNSUPPORTED,
                span,
            );
            return;
        }
        self.check_json_safe_type(non_nil[0], span);
    }

    /// Read the first field-level `json` annotation as one nonempty `nomen` string.
    ///
    /// `None` means absent or invalid, not necessarily undiagnosed: malformed
    /// options append diagnostics here. Only the first matching annotation is
    /// inspected, and the returned symbol belongs to the current interner.
    /// The stored string is used as the output name, without constant evaluation
    /// or additional normalization. Invalid annotations do not hide later fields.
    fn json_field_nomen(&mut self, field: &HirField) -> Option<Symbol> {
        let annotation = field
            .annotations
            .iter()
            .find(|annotation| self.annotation_is_json(annotation))?;
        if annotation.fields.len() != 1 {
            self.error_issue(
                SemanticErrorKind::AnnotationInvalid,
                ISSUE_JSON_FIELD_ANNOTATION_OPTION,
                annotation.span,
            );
            return None;
        }
        let option = &annotation.fields[0];
        if radix_syntax::AnnotationFieldKey::from_canonical_name(
            &self.resolve_symbol_for_diag(option.name),
        ) != Some(radix_syntax::AnnotationFieldKey::Name)
        {
            self.error_issue(
                SemanticErrorKind::AnnotationInvalid,
                ISSUE_JSON_FIELD_ANNOTATION_OPTION,
                option.span,
            );
            return None;
        }
        let Some(name) = Self::annotation_string_value(&option.value) else {
            self.error_issue(
                SemanticErrorKind::AnnotationInvalid,
                ISSUE_JSON_FIELD_ANNOTATION_OPTION,
                option.span,
            );
            return None;
        };
        if self.resolve_symbol_for_diag(name).is_empty() {
            self.error_issue(
                SemanticErrorKind::AnnotationInvalid,
                ISSUE_JSON_FIELD_NOMEN_EMPTY,
                option.span,
            );
            return None;
        }
        Some(name)
    }

    /// Extract an interned string from either lowered annotation representation.
    ///
    /// Literal expression strings and direct string values are accepted; no
    /// constant evaluation is performed, and every other form returns `None`.
    fn annotation_string_value(value: &HirAnnotationValue) -> Option<Symbol> {
        match value {
            HirAnnotationValue::String(symbol) => Some(*symbol),
            HirAnnotationValue::Expr(expr) => match &expr.kind {
                HirExpressionKind::Literal(HirLiteral::String(symbol)) => Some(*symbol),
                _ => None,
            },
            _ => None,
        }
    }

    /// Recognize the typed JSON annotation family, or return false without an interner.
    fn annotation_is_json(&self, annotation: &HirAnnotation) -> bool {
        self.interner.is_some_and(|interner| {
            radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
                == Some(radix_syntax::AnnotationFamily::Json)
        })
    }

    /// Render a symbol for option checks and messages, using `sym#N` without an interner.
    ///
    /// With an interner present, the symbol must belong to that interner.
    fn resolve_symbol_for_diag(&self, symbol: Symbol) -> String {
        self.interner.map_or_else(
            || format!("sym#{}", symbol.0),
            |interner| interner.resolve(symbol).to_owned(),
        )
    }
}
