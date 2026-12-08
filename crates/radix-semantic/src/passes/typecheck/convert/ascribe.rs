//! Static ascription (`∷` / `verte`), nominal facts, and target-shaped construction.
//!
//! `expr.rs` delegates authored `Verte` HIR here and `convert.rs` delegates
//! number/fact ascription. This module owns numeric and nominal ascription
//! evidence, constructor/object entry checking, and inferred constructor
//! targets; runtime `↥` conversion stays in the parent and its other children.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

impl TypeChecker<'_> {
    /// Check static ascription (`∷` / `verte`) and target-shaped construction.
    ///
    /// `target` and any `expected` type must use this checker's arena. `entries`
    /// is `Some`, even if empty, for extracted object-constructor fields whose
    /// source is a placeholder; handled entries bypass source checking. `None`
    /// checks `source` as an expression. Context is supplied selectively for
    /// constructors, policy cells, empty/optional/map-slot lists, and JSON data.
    ///
    /// `expected: None` means no enclosing expected type. When present it can
    /// supply generic constructor witnesses, but it does not replace a concrete
    /// authored target arbitrarily. Bare generic construction can intern an
    /// applied target, and unresolved target holes unify with source evidence.
    /// `valor` sources are refused rather than statically asserting their shape.
    ///
    /// Returns the effective target in most paths, or a refined map/ledger or
    /// unified inference result where applicable. The expression walker records
    /// this result and canonicalizes a target containing raw inference IDs;
    /// this by-value `target` parameter cannot itself update that HIR field.
    /// Checking can rewrite children, add types, and bind inference variables.
    ///
    /// # Errors
    ///
    /// Invalid entries, cross-container ascriptions, and unprovable numeric or
    /// nominal facts append structured diagnostics. Many such paths retain the
    /// effective target to avoid cascades, while dynamic `valor` returns the
    /// error type. Inspect diagnostics rather than treating the result as proof.
    ///
    /// # Panics
    ///
    /// Invalid type/index IDs can panic at arena lookup. The source, entries,
    /// expected type, and declaration metadata must belong to one analysis.
    pub fn check_verte(
        &mut self,
        source: &mut HirExpression,
        target: TypeId,
        entries: Option<&mut Vec<HirObjectField>>,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let entries_absent = entries.is_none();
        let target_resolved = self.resolve_inferred_type(target);
        // Only nominal struct/enum targets drive constructor substitution.
        // Interface-boxing ascriptions (`Civis { … } ∷ Nominatum`) stay
        // trusting: the concrete construction is checked against its own
        // fields and the interface target is adopted by the cast.
        let target_is_nominal = self.is_nominal_construction_target(target_resolved);
        let constructor_source = target_is_nominal
            && (entries.is_some()
                || self.source_is_variant_constructor(source)
                || matches!(
                    &source.kind,
                    HirExpressionKind::Ascribe {
                        entries: Some(_),
                        ..
                    }
                ));
        let effective_target =
            self.effective_constructor_target(target_resolved, expected, constructor_source);
        // WHY: a quoted-key JSON literal is `json` data, not a genus value, so
        // `{ "k": v } ∷ Genus` names the entries-need-a-map error exactly as
        // `_ { "k": v }` does. The empty literal is the genus construction and
        // reaches here as `entries`, never as a JSON source.
        let json_entries_for_genus = entries.is_none()
            && matches!(
                &source.kind,
                HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(
                    _
                )))
            )
            && self.is_genus_ascription_target(target_resolved);

        if let Some(result) = self.check_verte_object_entries(effective_target, entries, span) {
            return result;
        }
        if let Some(result) = self.check_complex_verte_tuple(effective_target, source, span) {
            return result;
        }
        if json_entries_for_genus {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::InferredConstructorEntriesNeedMap,
                span,
            );
            // The named error stands alone: the node takes the target's type.
            return effective_target;
        }

        // WHY: an empty list has no element evidence to check in the array
        // target loop below. Its authored list ascription supplies that fact;
        // an erased target such as `valor` does not.
        let empty_list_source =
            matches!(&source.kind, HirExpressionKind::Array(elements) if elements.is_empty());
        let list_target = matches!(
            self.types.get(effective_target),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        );
        // WHY: a list literal ascribed to a list whose slot is optional
        // (`[null, 1] ∷ list<int ∪ none>`) must be typed against that slot
        // exactly as a declaration cell types it; without the expected type
        // the bare literal joins `none` with `int` and fails SEM010.
        let optional_slot_list_source = list_target
            && matches!(&source.kind, HirExpressionKind::Array(_))
            && self.list_slot_carries_optional(effective_target);
        // WHY: a JSON-object literal ascribed to a map, or listed inside an
        // ascribed list whose slot is a map, is typed against that map exactly
        // as a declaration cell types it, so `json_nested_value_requires_value`
        // and per-entry value checks apply to both spellings.
        let json_literal_source = matches!(
            &source.kind,
            HirExpressionKind::Literal(HirLiteral::JsonValue(_))
        ) && matches!(
            self.types.get(effective_target),
            Type::Map(..) | Type::Ledger(..)
        );
        let map_slot_list_source = list_target
            && matches!(&source.kind, HirExpressionKind::Array(_))
            && self.list_slot_carries_map(effective_target);
        // A `Verte` over a JSON object names its data type without requiring
        // an enclosing typed cell. Supply `json` rather than `None` so the
        // literal checker does not diagnose missing context; map and nominal
        // construction above still receive their more specific expectations.
        let json_object_source = matches!(
            &source.kind,
            HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(_)))
        );
        let source_expected = (constructor_source
            || (empty_list_source && list_target)
            || optional_slot_list_source
            || json_literal_source
            || map_slot_list_source)
            .then_some(effective_target)
            .or_else(|| json_object_source.then(|| self.json_type()));
        let source_ty = if matches!(
            self.types.get(effective_target),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::PolicyFloat(_, _)
                | Type::RangedInt { .. }
        ) {
            // WHY: modular ascription shapes integer literals so the ordinary
            // literal checker enforces the u32 range. Non-literal number
            // values remain a different family and require explicit `↦`.
            self.check_expr_with_expected(source, Some(effective_target))
        } else {
            self.check_expr_with_expected(source, source_expected)
        };
        let source_resolved = self.resolve_inferred_type(source_ty);

        if matches!(
            self.types.get(source_resolved),
            Type::Primitive(Primitive::Value)
        ) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::ValorVerteUnsupported, span);
            return self.error_type;
        }

        // WHY: an aggregate target needs a construction-shaped source: object
        // entries, a variant/constructor call for that target, a JSON object
        // for a map or ledger, a list literal for a list-family target, a
        // 2-tuple for a complex, or a value the target already has. Any other
        // definite-typed source would reach MIR lowering as an unsupported
        // aggregate shape, so refuse it here by name, after the valor refusal
        // above (a valor source keeps `valor_verte_unsupported`). Error and
        // inference-hole sources stay silent: their own diagnostics or the
        // ordinary ascription flow own them, and an ascription over a
        // hole-carrying source is the statement that names the witness
        // (`mk(1) ∷ lista<numerus>`). A resolved `ignotum` source is refused
        // like any other non-construction source: no runtime value carries the
        // aggregate representation, so lowering cannot convert it. An
        // array-family source ascribed to a map keeps the
        // `array_ascription_to_map` law in the target match below, and two
        // nominal types with a non-constructor source are the nominal proof
        // law's business, not this shape rule. A construction-shaped source
        // (a variant call, or a nested ascription carrying object entries)
        // gets no nominal exemption: when its value is not the target, no
        // later law fires for it, so the shape refusal owns it.
        let target_is_aggregate = matches!(
            self.types.get(effective_target),
            Type::Record(_)
                | Type::Map(..)
                | Type::Ledger(..)
                | Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Vector(..)
                | Type::Set(_)
                | Type::Enum(_)
                | Type::Complex(_)
                | Type::Struct(_)
        ) || self.is_nominal_construction_target(effective_target);
        let source_definite = !matches!(
            self.types.get(source_resolved),
            Type::Error | Type::Infer(_)
        ) && !self.verte_type_has_inference_hole(source_resolved);
        let construction_shaped = self.source_is_variant_constructor(source)
            || matches!(
                &source.kind,
                HirExpressionKind::Ascribe {
                    entries: Some(_),
                    ..
                }
            );
        let source_matches_target = self.types.equals(source_resolved, effective_target);
        let source_is_accepted = source_matches_target
            || self.variant_belongs_to_enum(source_resolved, effective_target)
            || (matches!(&source.kind, HirExpressionKind::Array(_))
                && matches!(
                    self.types.get(effective_target),
                    Type::Array(_)
                        | Type::BoundedArray { .. }
                        | Type::RangedArray { .. }
                        | Type::Vector(..)
                        | Type::Set(_)
                ))
            || (matches!(
                self.types.get(source_resolved),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            ) && matches!(self.types.get(effective_target), Type::Map(..)))
            || json_literal_source
            || (!construction_shaped
                && self.nominal_def(source_resolved).is_some()
                && self.nominal_def(effective_target).is_some());
        if entries_absent && target_is_aggregate && source_definite && !source_is_accepted {
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::VerteSourceNotConstructor,
                span,
                &[("issue", "verte_source_not_constructor".to_owned())],
            );
            return effective_target;
        }

        // WHY: an infer target carries no conversion shape, so the source use
        // site is the only evidence available to constrain it.
        if self.is_infer(effective_target) {
            return self.unify_join(
                source_ty,
                target,
                source.span,
                radix_diagnostics::DiagnosticId::InvalidCast,
            );
        }

        match self.types.get(effective_target).clone() {
            Type::Array(elem_ty) => {
                self.check_verte_array_target(source, elem_ty);
            }
            Type::Vector(elem_ty, width) => {
                self.check_verte_vector_target(source, elem_ty, width, span);
            }
            Type::Matrix(elem_ty, shape) => {
                // Matrix `verte` constructors carry nested rows. Give every synthesized zero
                // the declared cell context with bounded row/column capacities so zero-init
                // matrices do not masquerade as unbounded heap lists.
                let matrix_ty = if let radix_types::IndexExpr::Tuple(dims) =
                    self.types.get_index(shape).clone()
                    && dims.len() == 2
                {
                    let row_ty = self.types.bounded_array(elem_ty, dims[1]);
                    self.types.bounded_array(row_ty, dims[0])
                } else {
                    let row_ty = self.types.array(elem_ty);
                    self.types.array(row_ty)
                };
                self.check_expr_with_expected(source, Some(matrix_ty));
            }
            Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::SizedNumeric(..)
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Primitive(
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal,
            ) => {
                self.check_verte_numeric_fact(source, source_resolved, effective_target, span);
            }
            Type::Map(..) => {
                self.check_array_source_cross_kind_ascription(
                    source_resolved,
                    radix_diagnostics::DiagnosticId::ArrayAscriptionToMap,
                    span,
                );
            }
            Type::Tensor(..) => {
                self.check_array_source_cross_kind_ascription(
                    source_resolved,
                    radix_diagnostics::DiagnosticId::ArrayAscriptionToTensor,
                    span,
                );
            }
            // Non-collection targets already typechecked the source above
            // (with the effective target as constructor context when the
            // source is a constructor); re-checking here would duplicate
            // diagnostics for ill-typed sources.
            _ => {}
        }
        // Nominal targets carry the proof law: two genus types with no
        // declared relation are not an ascription, they are a conversion.
        // Constructor sources are construction, already checked against the
        // target above.
        if !constructor_source {
            self.check_verte_nominal_fact(source_resolved, effective_target, span);
        }
        effective_target
    }

    /// Reject an array source ascribed to a cross-container-kind target —
    /// a map or a tensor, whatever the target's key or shape is.
    ///
    /// An array is neither a map nor a tensor: `∷` asserts a type the
    /// expression already has, and crossing container kinds is a conversion,
    /// never an ascription. Index-keying does
    /// not make an array a map, and shape agreement does not make it a
    /// tensor: matching rank and lengths is a coincidence, while structural
    /// compatibility is an assumption the source does not establish — like
    /// casting a signed integer to unsigned, the result is probably not what
    /// you expected. The sanctioned path is the conversion operator `↦`.
    /// Only a source whose family is definite fires the rule: an identifier
    /// or unresolved-type expression is what ascription is for
    /// (`raw ∷ lista<textus>` stays legal).
    fn check_array_source_cross_kind_ascription(
        &mut self,
        source: TypeId,
        issue: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        if matches!(
            self.types.get(source),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.invalid_conversion(issue, span);
        }
    }

    /// Check numeric `∷` evidence when both types have `NumericFact` entries.
    ///
    /// Literal containment, float-width representability, and permitted
    /// same-family widening are facts; narrowing or crossing real/integer
    /// families requires runtime `↦`. Ranged targets additionally need literal
    /// containment or assignability. Error, inference, and unclassified types
    /// return without a diagnostic here, so this helper does not prove every
    /// numeric-looking ascription. It appends errors without changing the
    /// caller's chosen result type.
    fn check_verte_numeric_fact(
        &mut self,
        source: &HirExpression,
        source_resolved: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let source_ty = self.resolve_inferred_type(source_resolved);
        let target_ty = self.resolve_inferred_type(target);
        if matches!(self.types.get(source_ty), Type::Error | Type::Infer(_)) {
            return;
        }
        let (Some(source_fact), Some(target_fact)) = (
            numeric_fact(self.types.get(source_ty)),
            numeric_fact(self.types.get(target_ty)),
        ) else {
            return;
        };

        // A ranged target is stated by ascription only when the range is a
        // proven fact: a literal inside it, or a ranged cell it contains.
        // Every other value lands in it through a store or an authored `↦`.
        if let Some((_, _, lo, hi)) = self.types.ranged_int_parts(target_ty) {
            let holds = match static_integer_magnitude(source) {
                Some(value) => (lo..=hi).contains(&value),
                None => self.types.is_assignable(source_ty, target_ty),
            };
            if !holds {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
                    span,
                );
            }
            return;
        }

        // A folded integer literal is a fact when the target width holds the
        // value; int↔float and int→decimal stay conversions (decimal law:
        // integer literals keep their own family).
        if let Some(value) = static_integer_magnitude(source) {
            // `inf` holds every integer constant.
            let holds = target_fact.family == NumericFactFamily::Unbounded
                || target_fact
                    .width
                    .and_then(integer_width_range)
                    .is_some_and(|(min, max)| value >= min && value <= max);
            if !holds {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
                    span,
                );
            }
            return;
        }
        if let Some(value) = static_float_magnitude(source) {
            let holds = match target_fact.family {
                NumericFactFamily::Float { .. } => target_fact
                    .width
                    .is_some_and(|width| float_width_holds(width, value)),
                _ => false,
            };
            if !holds {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
                    span,
                );
            }
            return;
        }

        // A float cell is its own family. A non-literal value never enters
        // or leaves one by ascription; it needs an authored `↦`.
        let is_cell = |ty: TypeId| {
            matches!(
                self.types.get(ty),
                Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
            )
        };
        if (is_cell(source_ty) || is_cell(target_ty)) && !self.types.equals(source_ty, target_ty) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
                span,
            );
            return;
        }

        // Non-literal sources: lossless widening inside one family only.
        if !source_fact.family.admits(target_fact.family) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
                span,
            );
        }
    }

    /// Enforce the proof law for `∷` between nominal types: the ascription
    /// must state a fact the compiler can prove. The proved facts are the same
    /// nominal type — a `type` alias resolves to its target before this runs —
    /// a variant ascribed to its own parent enum (the pattern/test that
    /// narrowed it already proved the membership), and a genus ascribed to an
    /// interface its declaration names in `implet`. There is no class
    /// inheritance, so every other nominal pair (class→class, enum→enum,
    /// interface→class) is unprovable and takes the explicit `↦` conversion.
    ///
    /// Constructor sources are construction, not ascription: their fields are
    /// checked against the target directly, so they are not this law's
    /// business.
    fn check_verte_nominal_fact(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let source_ty = self.resolve_inferred_type(source);
        let target_ty = self.resolve_inferred_type(target);
        if self.types.equals(source_ty, target_ty) {
            return;
        }
        if self.nominal_def(source_ty).is_none() || self.nominal_def(target_ty).is_none() {
            return;
        }
        if self.variant_belongs_to_enum(source_ty, target_ty) {
            return;
        }
        if self.nominal_declares_interface(source_ty, target_ty) {
            return;
        }
        // A generic constructor-like call can reach this law with its witness
        // still unsolved (`mk(1)` is `Box<?>` until something names `?`). The
        // ascription is the statement that names it, so unifying the applied
        // arguments proves the pair and refines the result. A trial failure is
        // rolled back and the ordinary rejection below still fires.
        if self.verte_inferred_source_refines(source_ty, target_ty, span) {
            return;
        }
        let found = self.format_union_constituent_type(source_ty);
        let expected = self.format_union_constituent_type(target_ty);
        self.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::NominalAscriptionNotProvable,
            span,
            &[("found", found), ("expected", expected)],
        );
    }

    /// Whether an ascription source still carrying an inference hole is
    /// refined into `target` by unifying the applied arguments.
    ///
    /// The source of a generic constructor-like call (`mk(1)` typed `Box<?>`)
    /// reaches the nominal law carrying the call-site infer id inside the
    /// applied arguments, even when the witness is already solved; `Box<?>` and
    /// `Box<numerus>` are then table-distinct although the ascription is the
    /// plain refinement that names the witness. The trial runs through the
    /// ordinary assignment unification so the difference is bridged and genuine
    /// mismatches (different genus bases, unrelated witnesses) still fail: on
    /// failure both the diagnostics and the substitutions are rolled back and
    /// the caller rejects as before.
    fn verte_inferred_source_refines(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if !self.verte_type_has_inference_hole(source) {
            return false;
        }
        let errors_before = self.errors.len();
        let substitutions_before = self.infer.substitutions.borrow().clone();
        self.unify_assign_issue(
            source,
            target,
            span,
            radix_diagnostics::DiagnosticId::NominalAscriptionNotProvable,
        );
        if self.errors.len() == errors_before {
            return true;
        }
        self.errors.truncate(errors_before);
        *self.infer.substitutions.borrow_mut() = substitutions_before;
        self.infer.occurs_cache.clear();
        false
    }

    /// Detect raw type-inference IDs in supported type positions.
    ///
    /// Deliberately does not chase substitutions: a solved call-site ID can
    /// still distinguish `Box<?>` from its canonical `Box<numerus>` entry.
    /// Nominal refinement uses this to decide whether to try unification;
    /// `expr.rs` also uses it to canonicalize the stored `Verte` target after
    /// checking. `true` therefore does not mean a witness is still unsolved.
    ///
    /// Walks supported container, union, tuple, alias, and applied type slots
    /// with a cycle guard. Size arguments/index holes and declared nominal
    /// field tables are not traversed; `false` is not a full finalization test.
    pub(crate) fn verte_type_has_inference_hole(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.verte_type_has_inference_hole_inner(ty, &mut seen)
    }

    /// Recursive half of `verte_type_has_inference_hole`, walking container
    /// and applied-argument positions; `seen` guards recursive types.
    fn verte_type_has_inference_hole_inner(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match self.types.get(ty) {
            Type::Infer(_) => true,
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Option(inner) => self.verte_type_has_inference_hole_inner(*inner, seen),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.verte_type_has_inference_hole_inner(*key, seen)
                    || self.verte_type_has_inference_hole_inner(*value, seen)
            }
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.verte_type_has_inference_hole_inner(*inner, seen)
            }
            Type::Union(types) => types
                .iter()
                .any(|member| self.verte_type_has_inference_hole_inner(*member, seen)),
            Type::Tuple(types) => types
                .iter()
                .any(|member| self.verte_type_has_inference_hole_inner(*member, seen)),
            Type::Applied(base, args) => {
                self.verte_type_has_inference_hole_inner(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.verte_type_has_inference_hole_inner(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            _ => false,
        }
    }

    /// Whether `source` is one of `target`'s closed-set variants. A binding
    /// narrowed by `discerne`/`est` carries the variant's own nominal
    /// (`Type::Struct(variant_def)`) while the parent is the `discretio`
    /// (`Type::Enum(enum_def)`); the shared `variant_parent` table records
    /// the membership, so it is the proof and no second table is needed.
    fn variant_belongs_to_enum(&self, source: TypeId, target: TypeId) -> bool {
        let Some(variant_def) = self.nominal_def(source) else {
            return false;
        };
        let Some(enum_def) = self.enum_def_from_type(target) else {
            return false;
        };
        self.variants.variant_parent.get(&variant_def).copied() == Some(enum_def)
    }

    /// The struct/enum/interface declaration a resolved nominal type names,
    /// after peeling aliases, access markers and applied arguments.
    fn nominal_def(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Struct(def) | Type::Enum(def) | Type::Interface(def) => Some(*def),
            Type::Ref(_, inner) => self.nominal_def(*inner),
            Type::Applied(base, _) => self.nominal_def(*base),
            _ => None,
        }
    }

    /// Whether the source genus declares the target interface in its `implet`
    /// clause. This is the one nominal ascription that states a fact beyond
    /// type identity: the declaration already commits the genus to the
    /// contract, so casting a value of the genus to the contract adds
    /// no unproven claim.
    fn nominal_declares_interface(&self, source: TypeId, target: TypeId) -> bool {
        let target_resolved = self.resolve_inferred_type(target);
        // `None` in a slot is a size argument on the contract application:
        // the contract identity is the proof, and the size slot is not this
        // law's evidence.
        let (target_def, target_args): (DefId, Vec<Option<TypeId>>) =
            match self.types.get(target_resolved) {
                Type::Interface(def) => (*def, Vec::new()),
                Type::Applied(base, args) => {
                    let Type::Interface(def) = self.types.get(self.resolve_inferred_type(*base))
                    else {
                        return false;
                    };
                    let args = args
                        .iter()
                        .map(|arg| match arg {
                            radix_types::AppliedArg::Type(ty) => Some(*ty),
                            radix_types::AppliedArg::Size(_)
                            | radix_types::AppliedArg::Policy(_) => None,
                        })
                        .collect();
                    (*def, args)
                }
                _ => return false,
            };
        let Some(source_def) = self.struct_def_from_type(source) else {
            return false;
        };
        let Some(declared) = self.contracts.implemented_contracts.get(&source_def) else {
            return false;
        };
        declared.iter().any(|contract| {
            contract.contract == target_def
                && contract.args.len() == target_args.len()
                && contract
                    .args
                    .iter()
                    .zip(&target_args)
                    .all(|(declared_arg, target_arg)| {
                        target_arg.is_none_or(|target_arg| {
                            self.declared_contract_arg_matches(
                                source,
                                source_def,
                                *declared_arg,
                                target_arg,
                            )
                        })
                    })
        })
    }

    /// Whether one declared `implet` argument matches the target's. A declared
    /// argument that is a source type parameter reads the source's applied
    /// witness at that position; when the source is unapplied the declaration
    /// itself is the proof, so the argument is accepted rather than rejected.
    fn declared_contract_arg_matches(
        &self,
        source: TypeId,
        source_def: DefId,
        declared: TypeId,
        target: TypeId,
    ) -> bool {
        let declared = self.resolve_inferred_type(declared);
        let target = self.resolve_inferred_type(target);
        let Type::Param(sym) = self.types.get(declared) else {
            return self.types.equals(declared, target);
        };
        let Some(position) = self
            .nominals
            .type_params_by_def
            .get(&source_def)
            .and_then(|params| params.iter().position(|param| *param == *sym))
        else {
            return true;
        };
        let Type::Applied(_, args) = self.types.get(self.resolve_inferred_type(source)) else {
            return true;
        };
        let Some(radix_types::AppliedArg::Type(witness)) = args.get(position) else {
            return true;
        };
        self.types
            .equals(self.resolve_inferred_type(*witness), target)
    }

    /// Whether a `∷` source is a variant-constructor call (finge-lowered
    /// `Call` whose callee path resolves to a variant).
    fn source_is_variant_constructor(&self, source: &HirExpression) -> bool {
        let HirExpressionKind::Call(callee, _, _, _) = &source.kind else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return false;
        };
        self.variants.variant_parent.contains_key(def_id)
    }

    /// Whether a resolved type is a genus (bare or applied struct), the only
    /// ascription target that a keyed literal constructs.
    fn is_genus_ascription_target(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Struct(_) => true,
            Type::Applied(base, _) => matches!(
                self.types.get(self.resolve_inferred_type(*base)),
                Type::Struct(_)
            ),
            _ => false,
        }
    }

    /// Whether a resolved type is a struct/enum construction target (bare or
    /// applied nominal). Interface/collection/other targets are not.
    fn is_nominal_construction_target(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Struct(_) | Type::Enum(_) => true,
            Type::Applied(base, _) => matches!(
                self.types.get(self.resolve_inferred_type(*base)),
                Type::Struct(_) | Type::Enum(_)
            ),
            _ => false,
        }
    }

    /// Compute the effective nominal target for a constructor `∷` form.
    ///
    /// An already-applied target is used as-is. A bare `Enum`/`Struct` target
    /// whose def declares type params adopts the enclosing expected type's
    /// witnesses (or fresh inference variables) so payload/field checking can
    /// substitute them. Non-constructor conversions keep the trusting
    /// bare-target behavior.
    fn effective_constructor_target(
        &mut self,
        target_resolved: TypeId,
        expected: Option<TypeId>,
        constructor_source: bool,
    ) -> TypeId {
        if !constructor_source || matches!(self.types.get(target_resolved), Type::Applied(..)) {
            return target_resolved;
        }
        let (def_id, base) = match self.types.get(target_resolved).clone() {
            Type::Enum(def_id) => (def_id, Type::Enum(def_id)),
            Type::Struct(def_id) => (def_id, Type::Struct(def_id)),
            _ => return target_resolved,
        };
        if !self.nominal_is_generic(def_id) {
            return target_resolved;
        }
        // Contextual instantiation: a bare generic head under an
        // enclosing applied expected type of the same nominal adopts that
        // type's arguments — magnitudo witnesses included — instead of fresh
        // inference variables, so `Gen { … }` under `→ Gen<3>` checks its
        // fields against `N ↦ 3`.
        if let Some(expected) = expected {
            let resolved_expected = self.resolve_inferred_type(expected);
            if let Type::Applied(expected_base, _) = self.types.get(resolved_expected)
                && let Type::Struct(expected_def) =
                    self.types.get(self.resolve_inferred_type(*expected_base))
                && *expected_def == def_id
            {
                return resolved_expected;
            }
        }
        let witnesses =
            self.constructor_witnesses(def_id, &[], expected, radix_lexer::Span::default());
        let base_ty = self.types.intern(base);
        let witnesses = witnesses
            .into_iter()
            .map(radix_types::AppliedArg::Type)
            .collect();
        self.types.intern(Type::Applied(base_ty, witnesses))
    }

    /// True when `ty` is a list whose element slot is optional, directly or
    /// through nested lists (`list<int ∪ none>`, `list<list<int ∪ none>>`).
    fn list_slot_carries_optional(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => self.slot_carries_optional(*elem),
            _ => false,
        }
    }

    /// True when `ty` is a list whose element slot is a map, directly or
    /// through nested lists (`list<map<string, int>>`).
    fn list_slot_carries_map(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => self.slot_carries_map(*elem),
            _ => false,
        }
    }

    /// Whether the slot is a map, directly or through nested lists.
    fn slot_carries_map(&self, slot: TypeId) -> bool {
        let slot = self.resolve_inferred_type(slot);
        matches!(self.types.get(slot), Type::Map(..) | Type::Ledger(..))
            || self.list_slot_carries_map(slot)
    }

    /// Whether the slot is optional, directly or through nested lists.
    fn slot_carries_optional(&self, slot: TypeId) -> bool {
        let slot = self.resolve_inferred_type(slot);
        matches!(self.types.get(slot), Type::Option(_)) || self.list_slot_carries_optional(slot)
    }

    /// Element checks for `source ∷ lista<T>`: every element expression is
    /// checked (against the slot when the slot is optional or a map, exactly
    /// as a declaration cell would) and unified with `T`; a spread must be a
    /// list of `T`; shape holes are refused by name. A non-literal source
    /// is just checked as an expression.
    fn check_verte_array_target(&mut self, source: &mut HirExpression, elem_ty: TypeId) {
        let HirExpressionKind::Array(elements) = &mut source.kind else {
            self.check_expr(source);
            return;
        };

        let optional_slot = self.slot_carries_optional(elem_ty) || self.slot_carries_map(elem_ty);
        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    // WHY: an optional (or nested optional) or map slot types
                    // its element literals against the slot, as a declaration
                    // does.
                    let element_ty = if optional_slot {
                        self.check_expr_with_expected(expr, Some(elem_ty))
                    } else {
                        self.check_expr(expr)
                    };
                    self.unify_join(
                        element_ty,
                        elem_ty,
                        expr.span,
                        radix_diagnostics::DiagnosticId::ArrayElementTypeMismatch,
                    );
                }
                HirArrayElement::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    match self.types.get(self.resolve_inferred_type(spread_ty)) {
                        Type::Array(inner)
                        | Type::BoundedArray { element: inner, .. }
                        | Type::RangedArray { element: inner, .. } => {
                            self.unify_join(
                                *inner,
                                elem_ty,
                                expr.span,
                                radix_diagnostics::DiagnosticId::ArraySpreadElementTypeMismatch,
                            );
                        }
                        _ => {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::ArraySpreadRequiresList,
                                expr.span,
                            );
                        }
                    }
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                        source.span,
                    );
                }
            }
        }
    }

    /// Element checks for `source ∷ vector<T, size N>`: a literal width must
    /// equal the element count, every element is checked against `T`, and
    /// spreads and shape holes are refused by name. A non-literal source is
    /// just checked as an expression.
    pub(super) fn check_verte_vector_target(
        &mut self,
        source: &mut HirExpression,
        elem_ty: TypeId,
        width: crate::IndexId,
        span: radix_lexer::Span,
    ) {
        let HirExpressionKind::Array(elements) = &mut source.kind else {
            self.check_expr(source);
            return;
        };

        if let Some(width) = crate::literal_vector_width(width, self.types)
            && elements.len() != usize::from(width)
        {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::VectorConstructorWidthArity,
                span,
            );
        }

        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    let element_ty = self.check_expr_with_expected(expr, Some(elem_ty));
                    self.unify_join(
                        element_ty,
                        elem_ty,
                        expr.span,
                        radix_diagnostics::DiagnosticId::VectorElementTypeMismatch,
                    );
                }
                HirArrayElement::Spread(expr) => {
                    self.check_expr(expr);
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::VectorConstructorForbidsSpread,
                        expr.span,
                    );
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                        source.span,
                    );
                }
            }
        }
    }

    /// Check map/ledger entries and optionally refine an inferred value slot.
    ///
    /// Bare/string keys supply text, computed keys and values use element-store
    /// context, and spreads must be maps or ledgers with compatible slots.
    /// `None` means the declared value slot is already concrete, not that
    /// checking failed. For an unresolved slot, returns a same-family carrier
    /// whose value is the sole observed type, an interned union of observations,
    /// or the original hole when entries provide none. Errors can accompany
    /// either result, and key-slot refinement is left to ordinary unification.
    pub(super) fn check_verte_map_target(
        &mut self,
        entries: &mut [HirObjectField],
        key_ty: TypeId,
        value_ty: TypeId,
        span: radix_lexer::Span,
        target_resolved: TypeId,
    ) -> Option<TypeId> {
        let mut inferred_values = Vec::new();
        for field in entries {
            match &mut field.key {
                HirObjectKey::Ident(_) | HirObjectKey::String(_) => {
                    let text = self.text_type();
                    self.unify_join(
                        text,
                        key_ty,
                        span,
                        radix_diagnostics::DiagnosticId::MapKeyTypeMismatch,
                    );
                }
                HirObjectKey::Computed(key) => {
                    // A key lands in the declared key type as a store.
                    let actual_key_ty = self.check_store_by_type(
                        key,
                        key_ty,
                        StoreSite::new(HirStoreKind::Element),
                    );
                    self.unify_join(
                        actual_key_ty,
                        key_ty,
                        key.span,
                        radix_diagnostics::DiagnosticId::MapKeyTypeMismatch,
                    );
                }
                HirObjectKey::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    match self
                        .types
                        .get(self.resolve_inferred_type(spread_ty))
                        .clone()
                    {
                        Type::Map(spread_key_ty, spread_value_ty)
                        | Type::Ledger(spread_key_ty, spread_value_ty) => {
                            self.unify_join(
                                spread_key_ty,
                                key_ty,
                                expr.span,
                                radix_diagnostics::DiagnosticId::MapSpreadKeyTypeMismatch,
                            );
                            inferred_values.push(self.resolve_inferred_type(spread_value_ty));
                            if !self.is_infer(self.resolve_inferred_type(value_ty)) {
                                self.unify_join(
                                    spread_value_ty,
                                    value_ty,
                                    expr.span,
                                    radix_diagnostics::DiagnosticId::MapSpreadValueTypeMismatch,
                                );
                            }
                        }
                        _ => {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::ObjectSpreadRequiresMap,
                                expr.span,
                            );
                        }
                    }
                    continue;
                }
            }

            let Some(value) = &mut field.value else {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::ObjectFieldRequiresValue,
                    span,
                );
                continue;
            };
            let value_ty_actual =
                self.check_store_by_type(value, value_ty, StoreSite::new(HirStoreKind::Element));
            // A map entry value is a construction slot: an unmarked bounded
            // explicit value from a named place is refused like a field store,
            // after the value is checked, without rechecking the expression.
            self.reject_explicit_named_store(value, value_ty_actual, Some(value_ty));
            inferred_values.push(self.resolve_inferred_type(value_ty_actual));
            let value_resolved = self.resolve_inferred_type(value_ty);
            // WHY: infer/ignotum/union value targets are already broad enough to
            // accept the entry while preserving the explicit map shape.
            if !(self.is_infer(value_resolved)
                || matches!(
                    self.types.get(value_resolved),
                    Type::Primitive(Primitive::Unknown)
                )
                || matches!(self.types.get(value_resolved), Type::Union(_)))
            {
                self.unify_join(
                    value_ty_actual,
                    value_ty,
                    value.span,
                    radix_diagnostics::DiagnosticId::MapValueTypeMismatch,
                );
            }
        }

        if !self.is_infer(self.resolve_inferred_type(value_ty)) {
            return None;
        }

        let inferred_value_ty = match inferred_values.as_slice() {
            [] => value_ty,
            [single] => *single,
            _ => self.types.intern(Type::Union(inferred_values)),
        };
        Some(
            if matches!(
                self.types.get(self.resolve_inferred_type(target_resolved)),
                Type::Ledger(..)
            ) {
                self.types.ledger(key_ty, inferred_value_ty)
            } else {
                self.types.map(key_ty, inferred_value_ty)
            },
        )
    }
}
