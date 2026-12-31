//! Semantic projection, type admissibility, and assignment relations for MIR.
//!
//! `value` walks a place's projections and asks this module for each result type;
//! `stmt`, `aggregate`, and `intrinsic` reuse the relation and constant helpers.
//! Semantic IDs and symbols must belong to the immutable validation context. Struct,
//! variant, closure, and generic projections also require its declaration maps;
//! generic substitution can only reuse types already present in the arena.
//!
//! Projection helpers return `None` when no result type is available and usually
//! append a diagnostic. They may still return `Some` after a recoverable mismatch;
//! callers must inspect the validator's accumulated errors for overall success.
//! An absent index type suppresses dependent checks rather than inventing a type.
//! Semantic projection is separate from representation checking: a missing base
//! layout skips that additional check, while recognized device layouts constrain
//! the projection form and result representation. Dynamic bounds are not proved.
//!
//! Type admissibility walks selected type children with a visited set, not all
//! declaration metadata or index expressions. Arena bounds remain a precondition.
//! `Index` and `ProvenIndex` reach the same type/representation checks from
//! `value`: this module neither establishes nor consumes a dynamic bounds proof.
//! Helpers may populate type-query memo caches and the validator's lazy type
//! substitution index, but never intern a replacement type or rewrite MIR. There
//! is no I/O; `validator` owns the public result and proof-token boundary.

use super::{FunctionScope, MirValidationError, Validator};
use crate::generic::{MirPolicyBindings, MirShapeBindings};
use crate::{
    MirAggregateCarrier, MirAggregateFamily, MirBlockId, MirClosureEnvironmentId, MirConstant,
    MirDeviceViewElement, MirGenericBindings, MirKernelBuiltin, MirLayoutKind, MirLocalId,
    MirOperand, MirProjection, MirScalarLayout, MirType,
};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeId};

impl Validator<'_, '_> {
    /// Resolve a captured definition within one closure environment's metadata.
    /// Missing environments or captures append an error and return `None`; this
    /// lookup alone does not verify the type of the environment operand.
    pub(crate) fn project_closure_capture(
        &mut self,
        environment_id: MirClosureEnvironmentId,
        source: DefId,
        span: Span,
    ) -> Option<MirType> {
        self.context
            .closure_environments
            .get(&environment_id)
            .and_then(|environment| {
                environment
                    .captures
                    .iter()
                    .find(|capture| capture.source == source)
                    .map(|capture| capture.ty)
            })
            .or_else(|| {
                self.error(span, "closure capture projection is missing metadata");
                None
            })
    }

    /// Derive a named field's type, using declaration metadata where required.
    /// Records carry their fields directly; structs and applied structs need the
    /// context maps. Map/ledger fields are text keys, enum fields must agree on
    /// every variant, and handler-message/unknown bases have special treatment.
    /// Applied fields substitute both type and size arguments in declaration order.
    /// A key mismatch can still return a value type.
    /// Unlike variant-parent lookup, this dispatch does not peel references or
    /// non-point aliases; `Type::Alias` chains wrapping `Type::Point` are
    /// peeled cycle-safely. Producer normalization must supply other supported
    /// bases directly.
    pub(crate) fn project_field(
        &mut self,
        base_ty: MirType,
        field: Symbol,
        span: Span,
    ) -> Option<MirType> {
        if self.is_handler_error_nuntius_projection(base_ty, field) {
            return Some(self.primitive(Primitive::String));
        }
        if matches!(self.type_kind(base_ty), Type::Primitive(Primitive::Unknown)) {
            return Some(self.primitive(Primitive::Unknown));
        }
        match self.type_kind(base_ty).clone() {
            Type::Struct(def_id) => self
                .context
                .struct_fields
                .get(&def_id)
                .and_then(|fields| fields.get(&field))
                .copied()
                .or_else(|| {
                    self.error(span, "struct field projection is missing field metadata");
                    None
                }),
            Type::Record(fields) => {
                fields
                    .get(&field)
                    .copied()
                    .map(MirType::semantic)
                    .or_else(|| {
                        self.error(span, "record field projection references unknown field");
                        None
                    })
            }
            Type::Applied(base, args) => {
                let Type::Struct(def_id) = self.context.types.get(base) else {
                    self.error(span, "applied field projection base is not a struct");
                    return None;
                };
                let Some(raw_field_ty) = self
                    .context
                    .struct_fields
                    .get(def_id)
                    .and_then(|fields| fields.get(&field))
                    .copied()
                else {
                    self.error(
                        span,
                        "applied struct field projection is missing field metadata",
                    );
                    return None;
                };
                let Some(params) = self.context.struct_type_params.get(def_id) else {
                    self.error(
                        span,
                        "applied struct field projection is missing type parameters",
                    );
                    return None;
                };
                if params.len() != args.len() {
                    self.errors.push(MirValidationError::with_issue(
                        span,
                        super::APPLIED_STRUCT_FIELD_ARGUMENT_COUNT_MISMATCH,
                        "applied struct field projection type argument count mismatch",
                    ));
                    return None;
                }
                let mut bindings = MirGenericBindings::default();
                let mut shapes = MirShapeBindings::default();
                let mut policies = MirPolicyBindings::default();
                for (param, arg) in params.iter().zip(args) {
                    match arg {
                        radix_types::AppliedArg::Type(id) => {
                            bindings.insert(*param, MirType::semantic(id));
                        }
                        radix_types::AppliedArg::Size(index) => {
                            shapes.insert(*param, index);
                        }
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(
                            sym,
                        )) => {
                            policies.insert(*param, sym);
                        }
                        radix_types::AppliedArg::Policy(_) => {}
                    }
                }
                self.instantiate_existing(raw_field_ty, &bindings, &shapes, &policies, span)
                    .map_err(|error| self.error(error.span, error.message))
                    .ok()
            }
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.require_assignable(
                    self.primitive(Primitive::String),
                    MirType::semantic(key),
                    span,
                    "map field projection key type mismatch",
                );
                Some(MirType::semantic(value))
            }
            Type::Enum(def_id) => self.project_enum_commune_field(def_id, field, span),
            Type::Union(members)
                if self.context.interner.as_interner().is_some_and(|interner| {
                    interner.resolve(field) == crate::HANDLER_MESSAGE_FIELD
                }) =>
            {
                if members.is_empty() {
                    self.error(span, "message projection has no union members");
                    return None;
                }
                for member in members {
                    let ty = self.project_field(MirType::semantic(member), field, span)?;
                    if !matches!(self.type_kind(ty), Type::Primitive(Primitive::String)) {
                        self.error(span, "message projection union field is not text");
                        return None;
                    }
                }
                Some(self.primitive(Primitive::String))
            }
            Type::Point(space_ref) => self.project_point_field(&space_ref, field, span),
            Type::Alias(_, _) => {
                let Some(peeled) = self.peel_aliases(base_ty.semantic_id()) else {
                    self.error(span, "field projection base contains a cyclic type alias");
                    return None;
                };
                if let Type::Point(space_ref) = self.context.types.get(peeled) {
                    let space_ref = space_ref.clone();
                    self.project_point_field(&space_ref, field, span)
                } else {
                    self.error(span, "field projection base is not a struct or record");
                    None
                }
            }
            _ => {
                self.error(span, "field projection base is not a struct or record");
                None
            }
        }
    }

    fn project_point_field(
        &mut self,
        space_ref: &radix_types::SpaceRef,
        field: Symbol,
        span: Span,
    ) -> Option<MirType> {
        let Some(axes) = self.context.types.space_ref_axes(space_ref) else {
            self.error(
                span,
                "point field projection is missing space domain metadata",
            );
            return None;
        };
        let Some((_, axis_ty)) = axes.into_iter().find(|(name, _)| *name == field) else {
            self.error(span, "point field projection references unknown axis");
            return None;
        };
        Some(MirType::semantic(axis_ty))
    }

    /// Resolve a common enum field only when every listed variant carries it.
    /// The variant list must be nonempty and payload `MirType`s must be exactly
    /// equal, including layout annotations; a mere assignment conversion is not
    /// enough to choose one projection type. Missing/disagreeing metadata is an
    /// error and returns `None`; no annotation is consulted here.
    fn project_enum_commune_field(
        &mut self,
        enum_def: DefId,
        field: Symbol,
        span: Span,
    ) -> Option<MirType> {
        let Some(variants) = self.context.enum_variants.get(&enum_def).cloned() else {
            self.error(span, "enum field projection is missing variant metadata");
            return None;
        };
        if variants.is_empty() {
            self.error(span, "enum field projection has no variants");
            return None;
        }
        let mut field_ty = None;
        for variant in variants {
            let Some(ty) = self
                .context
                .variant_fields
                .get(&variant)
                .and_then(|fields| fields.get(&field))
                .copied()
            else {
                self.error(
                    span,
                    "enum field projection is not present on every variant",
                );
                return None;
            };
            match field_ty {
                None => field_ty = Some(ty),
                Some(existing) if existing == ty => {}
                Some(_) => {
                    self.error(span, "enum field projection type disagrees across variants");
                    return None;
                }
            }
        }
        field_ty
    }

    /// Resolve a constant vector lane only when its literal width contains it.
    /// Nonvectors, symbolic widths, and out-of-range lanes append an error and
    /// return `None`; success returns the semantic element type without a layout.
    pub(crate) fn project_vector_lane(
        &mut self,
        base_ty: MirType,
        index: u8,
        span: Span,
    ) -> Option<MirType> {
        let Type::Vector(element, width) = self.type_kind(base_ty).clone() else {
            self.error(span, "vector lane projection base is not vector");
            return None;
        };
        match self.context.types.get_index(width) {
            IndexExpr::Literal(width) if u64::from(index) < *width => {
                Some(MirType::semantic(element))
            }
            IndexExpr::Literal(_) => {
                self.error(span, "vector lane projection index is out of bounds");
                None
            }
            _ => {
                self.error(span, "vector lane projection width is not a literal");
                None
            }
        }
    }

    /// Resolve a constant cell in a matrix with a supported literal shape.
    /// Both coordinates are zero-based. The shape must contain exactly two literal
    /// dimensions that each fit in `u8`; the result is semantic-only. Invalid bases,
    /// unsupported shapes, or out-of-range coordinates diagnose and return `None`.
    pub(crate) fn project_matrix_cell(
        &mut self,
        base_ty: MirType,
        row: u8,
        column: u8,
        span: Span,
    ) -> Option<MirType> {
        let Type::Matrix(element, shape) = self.type_kind(base_ty).clone() else {
            self.error(span, "matrix cell projection base is not matrix");
            return None;
        };
        match crate::matrix_shape::literal_matrix_shape(shape, self.context.types.as_table()) {
            Some((rows, columns)) if row < rows && column < columns => {
                Some(MirType::semantic(element))
            }
            Some(_) => {
                self.error(span, "matrix cell projection index is out of bounds");
                None
            }
            None => {
                self.error(span, "matrix cell projection shape is not literal");
                None
            }
        }
    }

    /// Recognize the handler message field on text or unknown error carriers,
    /// or on a built-in fault family union (single or mixed). Without an
    /// interner, this spelling-based compatibility case is disabled.
    /// With one, `field` must be a symbol from that same interner.
    pub(crate) fn is_handler_error_nuntius_projection(
        &self,
        base_ty: MirType,
        field: Symbol,
    ) -> bool {
        let Some(interner) = self.context.interner.as_interner() else {
            return false;
        };
        if interner.resolve(field) != crate::HANDLER_MESSAGE_FIELD {
            return false;
        }
        self.is_message_carrier(base_ty)
    }

    /// Whether every runtime constituent of `ty` exposes a text message.
    ///
    /// The union arm mirrors the checker's constituent-based rule, so a mixed
    /// union such as `IndexFault ∪ textus` remains a valid `.nuntius`
    /// receiver. Nested unions recurse because the checker flattens their
    /// constituents before probing the field.
    fn is_message_carrier(&self, ty: MirType) -> bool {
        match self.type_kind(ty) {
            Type::Primitive(Primitive::String | Primitive::Unknown) => true,
            Type::Enum(def_id) => self.is_builtin_fault_family(*def_id),
            Type::Union(members) => {
                !members.is_empty()
                    && members
                        .iter()
                        .all(|member| self.is_message_carrier(MirType::semantic(*member)))
            }
            _ => false,
        }
    }

    /// Whether `def_id` is one of the five implicit-prelude fault unions.
    ///
    /// The MIR context records variant display names (`Family.Variant`) but no
    /// enum-level name, so membership is read from the family prefix every
    /// listed variant carries. Missing metadata or a mixed-family enum is not
    /// a fault carrier.
    fn is_builtin_fault_family(&self, def_id: DefId) -> bool {
        let Some(variants) = self.context.enum_variants.get(&def_id) else {
            return false;
        };
        let mut family = None;
        for variant in variants {
            let Some((name, _)) = self
                .context
                .display_names
                .get(variant)
                .and_then(|display| display.split_once('.'))
            else {
                return false;
            };
            if !radix_runtime_contract::fault_codes::is_builtin_family(name) {
                return false;
            }
            match family {
                Some(family) if family != name => return false,
                Some(_) => {}
                None => family = Some(name),
            }
        }
        family.is_some()
    }

    /// Check a variant's enum parent and resolve/instantiate its payload field.
    /// Aliases, references, and applied enum bases are unwrapped for parent
    /// identity. A parent mismatch is diagnosed but does not suppress the field
    /// lookup; missing fields or failed instantiation return `None`.
    pub(crate) fn project_variant_field(
        &mut self,
        base_ty: MirType,
        variant: DefId,
        field: Symbol,
        span: Span,
    ) -> Option<MirType> {
        if let Some(enum_def) = self.enum_def_from_type(base_ty) {
            self.validate_variant_parent(variant, enum_def, span);
        } else {
            self.error(span, "variant field projection base is not enum");
        }
        let raw_field_ty = self
            .context
            .variant_fields
            .get(&variant)
            .and_then(|fields| fields.get(&field))
            .copied()
            .or_else(|| {
                self.error(span, "variant field projection is missing field metadata");
                None
            })?;
        self.instantiate_variant_field_ty(base_ty, raw_field_ty, span)
    }

    /// Require an explicit variant-to-enum parent entry matching `enum_def`.
    /// Missing metadata is an error, not permission to infer a parent from use.
    pub(crate) fn validate_variant_parent(&mut self, variant: DefId, enum_def: DefId, span: Span) {
        match self.context.variant_parents.get(&variant).copied() {
            Some(parent) if parent == enum_def => {}
            Some(_) => self.error(span, "enum variant does not belong to enum type"),
            None => self.error(span, "enum variant is missing parent metadata"),
        }
    }

    /// Derive a scalar-element or range-window result for an indexable base.
    /// `index` pairs the operand with its already-validated type; `None` means
    /// operand validation supplied no type, so dependent checks are skipped.
    /// Tuples require an in-range integer constant; collections generally check
    /// key/bound types only, leaving live-length and dynamic bounds to execution.
    /// List windows must reuse an existing array type; no arena entry is interned.
    /// A scalar element type may still be returned after an index-type diagnostic,
    /// so `Some` is not an independent certificate that the projection is valid.
    pub(crate) fn project_index(
        &mut self,
        base_ty: MirType,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
        list_read: bool,
    ) -> Option<MirType> {
        match self.type_kind(base_ty).clone() {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
                if index.is_some_and(|(_, index_ty)| {
                    matches!(self.type_kind(index_ty), Type::Range(..))
                }) =>
            {
                // A range selects a list window rather than an element. Reuse
                // the array type that lowering must have put in the arena;
                // this validator cannot intern a missing window result type.
                let (_, index_ty) = index?;
                if let Some(bound) = self.intervallum_bound(index_ty) {
                    self.require_assignable(
                        MirType::semantic(bound),
                        self.primitive(Primitive::Int),
                        span,
                        "list window range bounds are not int",
                    );
                }
                let window = self.context.types.as_table().find_array(inner);
                if window.is_none() {
                    self.error(
                        span,
                        "list window result type is missing from the type table",
                    );
                }
                window.map(MirType::semantic)
            }
            Type::Array(inner) => {
                let message = "array index is not int";
                if list_read {
                    self.require_list_index(index, span, message);
                } else {
                    self.require_numerus_index(index, span, message);
                }
                Some(MirType::semantic(inner))
            }
            // A stepped cursor walk reads the item the runtime cached for this
            // index; the element type is the cursor's payload.
            Type::Cursor(inner) => {
                self.require_numerus_index(index, span, "cursor index is not int");
                Some(MirType::semantic(inner))
            }
            // Queue/stack iteration reads the array-backed runtime carrier
            // through `Collection(Index)`, while the semantic types remain
            // opaque handles for their method surfaces.
            Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. } => {
                self.require_numerus_index(index, span, "queue or stack index is not int");
                Some(MirType::semantic(inner))
            }
            // Bounded storage keeps a live length distinct from capacity;
            // this layer checks the index type, not whether a lane is live.
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                self.require_numerus_index(index, span, "bounded array index is not int");
                Some(MirType::semantic(element))
            }
            // Bounded text buffers use the shared scalar-result rules, while
            // ranges preserve the receiver's text/ASCII family. Bounded byte buffers
            // preserve the `bytes` carrier.
            Type::BoundedAscii { .. } | Type::BoundedString { .. } => {
                if let Some((_, index_ty)) = index
                    && let Some(bound) = self.intervallum_bound(index_ty)
                {
                    self.require_assignable(
                        MirType::semantic(bound),
                        self.primitive(Primitive::Int),
                        span,
                        "bounded cord index range bounds are not int",
                    );
                    let family = if matches!(self.type_kind(base_ty), Type::BoundedAscii { .. }) {
                        Primitive::Ascii
                    } else {
                        Primitive::String
                    };
                    return Some(self.primitive(family));
                }
                self.require_list_index(index, span, "bounded buffer index is not int");
                match crate::ty::index_projection_result_ty(base_ty, self.context.types.as_table())
                {
                    Ok(ty) => Some(ty),
                    Err(error) => {
                        self.error(span, error.message);
                        None
                    }
                }
            }
            // A dynamic lane select has the vector's scalar element type. This
            // validates the index type only; unlike VectorLane, it does not compare
            // even a constant operand with the vector's declared width.
            Type::Vector(element, _) => {
                self.require_numerus_index(index, span, "vector lane index is not int");
                Some(MirType::semantic(element))
            }
            Type::Tensor(inner, _) => {
                if let Some((_, index_ty)) = index {
                    self.require_device_view_index(index_ty, span);
                }
                Some(MirType::semantic(inner))
            }
            Type::Map(key, value) | Type::Ledger(key, value) => {
                if let Some((index_op, index_ty)) = index {
                    self.require_assignable_or_fitting_constant(
                        index_op,
                        index_ty,
                        MirType::semantic(key),
                        span,
                        "map index key type mismatch",
                    );
                }
                Some(MirType::semantic(value))
            }
            Type::Primitive(Primitive::String) => Some(self.project_textus_index(index, span)),
            Type::Primitive(Primitive::Ascii) => Some(self.project_ascii_index(index, span)),
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
                self.project_octeti_index(base_ty, index, span)
            }
            Type::Bits(width) if width.is_word_aligned() => {
                self.require_numerus_index(index, span, "words lane index is not int");
                self.context
                    .types
                    .as_table()
                    .find_equal(&Type::Bits(radix_types::BitsWidth::B32))
                    .map(MirType::semantic)
            }
            Type::Pages { .. } => {
                self.require_numerus_index(index, span, "pages block index is not int");
                self.context
                    .types
                    .as_table()
                    .find_equal(&Type::Bits(radix_types::BitsWidth::Width(1024)))
                    .map(MirType::semantic)
            }
            Type::Tuple(_) => self.project_index_tuple(base_ty, index, span),
            Type::Point(space_ref) => {
                if let Some([base_ty, member_ty]) =
                    self.context.types.dependent_sum_point_fields(&space_ref)
                {
                    return match index.map(|(operand, _)| operand) {
                        Some(MirOperand::Constant(MirConstant::Int(0))) => {
                            Some(MirType::semantic(base_ty))
                        }
                        Some(MirOperand::Constant(MirConstant::Int(1))) => {
                            Some(MirType::semantic(member_ty))
                        }
                        _ => {
                            self.error(
                                span,
                                "dependent sum point projection requires constant base or member index",
                            );
                            None
                        }
                    };
                }
                let mut scratch = self.context.types.as_table().clone();
                if !matches!(
                    radix_types::space_mapping::mapping_operands(&space_ref, &mut scratch),
                    Ok(Some(_))
                ) && !radix_types::space_mapping::is_direct_relation_ref(
                    &space_ref,
                    self.context.types.as_table(),
                ) && !radix_types::space_mapping::is_product_binder_ref(
                    &space_ref,
                    self.context.types.as_table(),
                ) {
                    self.error(span, "index projection on non-mapping point");
                    return None;
                }
                match index.map(|(operand, _)| operand) {
                    Some(MirOperand::Constant(MirConstant::Int(0))) => {
                        Some(self.primitive(Primitive::Int))
                    }
                    Some(MirOperand::Constant(MirConstant::Int(1))) => self
                        .context
                        .types
                        .as_table()
                        .find_sized_numeric(Primitive::Int, NumericWidth::Inf)
                        .map(MirType::semantic),
                    _ => {
                        self.error(
                            span,
                            "mapping point projection requires constant tag or payload index",
                        );
                        None
                    }
                }
            }
            // A checked byte view indexes through its window: the scalar element is the
            // payload's byte cell, read through the view record rather than the source list,
            // whose trailing bytes the window deliberately excludes.
            Type::Ref(radix_types::SemanticMutability::Immutable, inner)
                if self.is_checked_byte_view_payload(inner) =>
            {
                self.require_numerus_index(index, span, "byte view index is not an integer");
                match crate::ty::index_projection_result_ty(base_ty, self.context.types.as_table())
                {
                    Ok(ty) => Some(ty),
                    Err(error) => {
                        self.error(span, error.message);
                        None
                    }
                }
            }
            _ => {
                self.error(span, "index projection base is not indexable");
                None
            }
        }
    }

    /// Return a range index's bound type, or `None` for a non-`Intervallum` type.
    /// This is a direct kind test: aliases are not peeled and no error is added.
    fn intervallum_bound(&self, ty: MirType) -> Option<TypeId> {
        match self.type_kind(ty) {
            Type::Range(bound, _) => Some(*bound),
            _ => None,
        }
    }

    /// Whether `ty` is an immutable byte-list payload (`list<b8>`, `list<b8, size N>`,
    /// or `bytes<size N>`) carried by a borrowed two-word byte-ref.
    fn is_checked_byte_view_payload(&self, ty: TypeId) -> bool {
        match self.type_kind(MirType::semantic(ty)) {
            Type::BoundedBytes { .. } => true,
            Type::Array(element) | Type::BoundedArray { element, .. } => matches!(
                self.type_kind(MirType::semantic(*element)),
                Type::Bits(radix_types::BitsWidth::B8)
            ),
            _ => false,
        }
    }

    /// Require an integer-assignable scalar index (including `u64`) when its type is available.
    /// Used by list, queue/stack, buffer, text, and vector reads; `None` avoids a secondary
    /// diagnostic after operand validation failed. Policy words (`wrapping<W>` /
    /// `saturating<W>` and their ranged forms) also pass: the checker admits them as integer
    /// indices and lowering keeps a runtime index representation for them. This is not a bounds
    /// check.
    fn require_numerus_index(
        &mut self,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
        message: &str,
    ) {
        if let Some((_, index_ty)) = index
            && !self.assignable(index_ty, self.primitive(Primitive::Int))
            && !self.is_u64_index_scalar(index_ty)
            && !self.is_policy_word_index_scalar(index_ty)
        {
            self.error(span, message);
        }
    }

    /// List reads additionally accept wide integer expressions; bounds are checked at runtime.
    fn require_list_index(
        &mut self,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
        message: &str,
    ) {
        if let Some((_, ty)) = index {
            let types = self.context.types.as_table();
            let mut current = ty.semantic_id();
            while let Type::Alias(_, inner) = types.get(current) {
                current = *inner;
            }
            let wide = match types.get(current) {
                Type::SizedNumeric(Primitive::Int, width)
                | Type::RangedInt { width, .. }
                | Type::WitnessRangedInt { width, .. } => {
                    width.is_wide_int() && !width.is_decimal()
                }
                _ => false,
            };
            if !wide {
                self.require_numerus_index(index, span, message);
            }
        }
    }

    /// Recognize policy-word integer scalar index types (`wrapping<W>` /
    /// `saturating<W>`, plain or ranged) through aliases. These are integers to the checker
    /// and their MIR carrier is the wide/native index the backends narrow themselves.
    fn is_policy_word_index_scalar(&self, ty: MirType) -> bool {
        let types = self.context.types.as_table();
        let mut current = ty.semantic_id();
        while let Type::Alias(_, inner) = types.get(current) {
            current = *inner;
        }
        matches!(
            types.get(current),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt {
                    policy: IntPolicy::Wrapping | IntPolicy::Saturating,
                    ..
                }
                | Type::WitnessRangedInt {
                    policy: IntPolicy::Wrapping | IntPolicy::Saturating,
                    ..
                }
        )
    }

    /// Recognize `u64` integer scalar index types through aliases.
    fn is_u64_index_scalar(&self, ty: MirType) -> bool {
        let types = self.context.types.as_table();
        let mut current = ty.semantic_id();
        while let Type::Alias(_, inner) = types.get(current) {
            current = *inner;
        }
        matches!(
            types.get(current),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
                | Type::RangedInt {
                    width: NumericWidth::U64,
                    ..
                }
                | Type::WitnessRangedInt {
                    width: NumericWidth::U64,
                    ..
                }
        )
    }

    /// Index text: a range produces a `text` window, a scalar index reads one character (`char`).
    /// Supplied scalar indices or range bounds must be integer-assignable; an
    /// absent index type skips this check. Type errors do not suppress the result.
    fn project_textus_index(
        &mut self,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
    ) -> MirType {
        if let Some((_, index_ty)) = index {
            // Ranges are substring windows rather than scalar integer keys;
            // their bound type must still be integer-assignable.
            if let Some(range_bound) = self.intervallum_bound(index_ty) {
                self.require_assignable(
                    MirType::semantic(range_bound),
                    self.primitive(Primitive::Int),
                    span,
                    "string index range bounds are not int",
                );
                return self.primitive(Primitive::String);
            }
            self.require_list_index(index, span, "string index is not int");
        }
        if let Some(id) = self.context.types.find_bounded_string_one() {
            MirType::semantic(id)
        } else {
            self.primitive(Primitive::String)
        }
    }

    /// Index ascii text: a range produces an `ascii` window, a scalar index reads `ascii[1]`.
    /// Supplied scalar indices or range bounds must be integer-assignable; an absent index
    /// type skips this check. Type errors do not suppress the result.
    fn project_ascii_index(
        &mut self,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
    ) -> MirType {
        if let Some((_, index_ty)) = index {
            if let Some(range_bound) = self.intervallum_bound(index_ty) {
                self.require_assignable(
                    MirType::semantic(range_bound),
                    self.primitive(Primitive::Int),
                    span,
                    "ascii index range bounds are not int",
                );
                return self.primitive(Primitive::Ascii);
            }
            self.require_list_index(index, span, "ascii index is not int");
        }
        if let Some(id) = self.context.types.find_bounded_ascii_one() {
            MirType::semantic(id)
        } else {
            self.primitive(Primitive::Ascii)
        }
    }

    /// Preserve the byte-buffer carrier for a range, or derive a scalar byte type.
    /// Range bounds and scalar indices must be integer-assignable when known.
    /// Scalar result lookup uses the shared type projection rules and converts
    /// their failure to a diagnostic plus `None`; it does not intern a byte type.
    fn project_octeti_index(
        &mut self,
        base_ty: MirType,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
    ) -> Option<MirType> {
        if let Some((_, index_ty)) = index {
            // A range index is a window read, not a scalar integer key.
            // Its bounds must still be integer-valued, and the window
            // preserves the bytes carrier for a following conversion.
            if let Some(range_bound) = self.intervallum_bound(index_ty) {
                self.require_assignable(
                    MirType::semantic(range_bound),
                    self.primitive(Primitive::Int),
                    span,
                    "bytes index range bounds are not int",
                );
                return Some(self.primitive(Primitive::Bytes));
            }
            self.require_numerus_index(index, span, "bytes index is not int");
        }
        match crate::ty::index_projection_result_ty(base_ty, self.context.types.as_table()) {
            Ok(ty) => Some(ty),
            Err(error) => {
                self.error(span, error.message);
                None
            }
        }
    }

    /// Resolve a tuple element with the shared constant-index rule. An absent
    /// index type suppresses dependent checks; a known nonconstant or invalid
    /// constant reports the same validator diagnostic as before.
    fn project_index_tuple(
        &mut self,
        base_ty: MirType,
        index: Option<(&MirOperand, MirType)>,
        span: Span,
    ) -> Option<MirType> {
        let (index, _) = index?;
        match crate::ty::tuple_index_projection(index, base_ty, self.context.types.as_table()) {
            Ok(Some((_, result_ty))) => Some(result_ty),
            Ok(None) => None,
            Err(error) => {
                self.error(span, error.message);
                None
            }
        }
    }

    /// Constrain a semantically resolved projection by its physical carrier.
    /// A missing base layout skips this layer. Recognized views, vectors,
    /// matrices, and physical aggregates impose additional form/element checks;
    /// opaque and other unhandled carriers add no restrictions here. A refused
    /// struct device layout is left to device admission, not diagnosed here.
    /// Semantic projection must run first to supply `result_ty`; this function
    /// checks neither its derivation nor runtime index bounds. Representation
    /// failures append diagnostics without discarding the semantic result.
    pub(crate) fn validate_projection_representation(
        &mut self,
        base_ty: MirType,
        result_ty: MirType,
        projection: &MirProjection,
        span: Span,
    ) {
        let Ok(base_layout) = self.context.layouts.layout_for_type(base_ty) else {
            return;
        };
        match base_layout.kind {
            MirLayoutKind::DeviceView(view) => {
                if !matches!(
                    projection,
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                ) {
                    self.error(span, "device view projection must be an index");
                }
                if !view.row_major || view.offset_elements != 0 {
                    self.error(
                        span,
                        "device view index projection requires materialized row-major storage",
                    );
                }
                // WHY: the index is one integer into row-major storage of any
                // rank; the lowerer linearizes an N-element tensor index.
                let Ok(result_layout) = self.context.layouts.layout_for_type(result_ty) else {
                    self.error(span, "device view projection result has no layout");
                    return;
                };
                let expected = match view.element {
                    MirDeviceViewElement::Scalar(scalar) => Some(MirLayoutKind::Scalar(scalar)),
                    MirDeviceViewElement::Vector(vector) => {
                        Some(MirLayoutKind::DeviceVector(vector))
                    }
                    // WHY: a record element's byte facts come from
                    // `resolve_struct_layout`, not the layout table; the index
                    // projection is admitted by element type identity.
                    MirDeviceViewElement::Record(record_ty) => {
                        if result_ty.semantic_id() != record_ty {
                            self.error(span, "device view projection element layout mismatch");
                        }
                        None
                    }
                    // WHY: indexing a bit-packed `tensor<uK|iK>` yields the
                    // element's standalone scalar, whose layout is its next
                    // native register carrier (prior work Phase 2 wave 1).
                    MirDeviceViewElement::PackedInt { bits, signed } => Some(
                        MirLayoutKind::Scalar(crate::non_native_int_carrier(bits, signed)),
                    ),
                };
                // `bytes<N>[lo‥hi]` is an `bytes` window: the static byte
                // buffer projects to the opaque unbounded carrier, not to its
                // `u8` cell. A scalar `bytes<N>[i]` still yields the `u8`
                // element through the same element-type tables.
                let octeti_window = view.length.is_some()
                    && matches!(
                        view.element,
                        MirDeviceViewElement::Scalar(MirScalarLayout::U8)
                    )
                    && matches!(self.type_kind(result_ty), Type::Primitive(Primitive::Bytes));
                if expected.is_some_and(|expected| result_layout.kind != expected) && !octeti_window
                {
                    self.error(span, "device view projection element layout mismatch");
                }
            }
            // Bounded lists and text buffers have physical element cells plus
            // a live length. Their index projection must agree with the stored
            // scalar element when both element layouts are available.
            MirLayoutKind::Aggregate(layout)
                if layout.carrier == MirAggregateCarrier::PhysicalValue
                    && matches!(
                        layout.family,
                        MirAggregateFamily::BoundedArray
                            | MirAggregateFamily::BoundedAscii
                            | MirAggregateFamily::BoundedString
                    ) =>
            {
                if !matches!(
                    projection,
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                ) {
                    self.error(span, "bounded array projection must be an index");
                }
                let Ok(result_layout) = self.context.layouts.layout_for_type(result_ty) else {
                    self.error(span, "bounded array projection result has no layout");
                    return;
                };
                if let (Some(element), MirLayoutKind::Scalar(result_scalar)) =
                    (layout.element, result_layout.kind)
                    && result_scalar != element
                {
                    self.error(span, "bounded array projection element layout mismatch");
                }
            }
            // A genus (struct) value's field read: the field's byte facts and
            // element come from `resolve_struct_layout`, which the layout table
            // cannot see. The result must be that field's own element — a
            // scalar, a device vector, or the physical fixed-array aggregate
            // (`list<T, size N>`, validated at its own index projection below).
            MirLayoutKind::Aggregate(layout)
                if layout.carrier == MirAggregateCarrier::PhysicalValue
                    && layout.family == MirAggregateFamily::Struct =>
            {
                let MirProjection::Field(name) = projection else {
                    self.error(span, "struct value projection must be a field read");
                    return;
                };
                // A refused device struct layout need not invalidate an
                // ordinary field read. Device admission owns that refusal;
                // semantic field metadata has already been checked separately.
                let index = self.existing_type_index.get_or_init(|| {
                    crate::generic::ExistingTypeIndex::build(self.context.types.as_table())
                });
                let Ok(struct_layout) = crate::struct_layout::resolve_struct_layout_with_index(
                    base_ty,
                    self.context,
                    index,
                ) else {
                    return;
                };
                let Some(field) = struct_layout
                    .fields
                    .iter()
                    .find(|field| field.name == *name)
                else {
                    self.error(
                        span,
                        "struct field projection references an undeclared field",
                    );
                    return;
                };
                let Ok(result_layout) = self.context.layouts.layout_for_type(result_ty) else {
                    self.error(span, "struct field projection result has no layout");
                    return;
                };
                if matches!(
                    self.type_kind(result_ty),
                    Type::BoundedArray { .. } | Type::RangedArray { .. }
                ) {
                    let physical_array = matches!(
                        result_layout.kind,
                        MirLayoutKind::Aggregate(array)
                            if array.family == MirAggregateFamily::BoundedArray
                                && array.carrier == MirAggregateCarrier::PhysicalValue
                    );
                    if !physical_array {
                        self.error(span, "struct field projection element layout mismatch");
                    }
                    return;
                }
                let expected = match field.element {
                    MirDeviceViewElement::Scalar(scalar) => Some(MirLayoutKind::Scalar(scalar)),
                    MirDeviceViewElement::Vector(vector) => {
                        Some(MirLayoutKind::DeviceVector(vector))
                    }
                    MirDeviceViewElement::Record(_) => None,
                    // Struct fields never carry a packed element (the struct
                    // resolver admits only scalar/vector/record fields); kept
                    // exhaustive so a future admission is a decision here.
                    MirDeviceViewElement::PackedInt { bits, signed } => Some(
                        MirLayoutKind::Scalar(crate::non_native_int_carrier(bits, signed)),
                    ),
                };
                if expected.is_some_and(|expected| result_layout.kind != expected) {
                    self.error(span, "struct field projection element layout mismatch");
                }
            }
            MirLayoutKind::Aggregate(layout)
                if layout.carrier == MirAggregateCarrier::PhysicalValue
                    && layout.family != MirAggregateFamily::Tuple =>
            {
                if matches!(
                    projection,
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                ) {
                    if let Type::Point(space) = self.type_kind(base_ty).clone() {
                        if self
                            .context
                            .types
                            .dependent_sum_point_fields(&space)
                            .is_some()
                        {
                            // Dependent sum points admit literal indices 0 (base) and 1 (member).
                            return;
                        }
                        let mut scratch = self.context.types.as_table().clone();
                        if matches!(
                            radix_types::space_mapping::mapping_operands(&space, &mut scratch),
                            Ok(Some(_))
                        ) || radix_types::space_mapping::is_direct_relation_ref(
                            &space,
                            self.context.types.as_table(),
                        ) || radix_types::space_mapping::is_product_binder_ref(
                            &space,
                            self.context.types.as_table(),
                        ) {
                            // The semantic projection contract above admits only the
                            // mapping tag and ordinal at literal indices 0 and 1.
                            return;
                        }
                    }
                    self.error(
                        span,
                        "physical aggregate representation has no index projection contract",
                    );
                }
            }
            MirLayoutKind::Aggregate(layout)
                if layout.family == MirAggregateFamily::TensorRuntime =>
            {
                if matches!(
                    projection,
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                ) {
                    self.error(
                        span,
                        "tensor runtime aggregate has no device-view projection contract",
                    );
                }
            }
            MirLayoutKind::DeviceVector(vector) => {
                self.validate_device_vector_projection(vector.element, result_ty, projection, span);
            }
            MirLayoutKind::DeviceMatrix(matrix) => {
                if !matches!(projection, MirProjection::MatrixCell { .. }) {
                    self.error(span, "device matrix projection must be a matrix cell");
                }
                let Ok(result_layout) = self.context.layouts.layout_for_type(result_ty) else {
                    self.error(span, "device matrix projection result has no layout");
                    return;
                };
                if result_layout.kind != MirLayoutKind::Scalar(matrix.element) {
                    self.error(span, "device matrix cell element layout mismatch");
                }
            }
            MirLayoutKind::PackedNumeric(packed) => {
                self.error(span, packed.unsupported_execution_issue());
            }
            MirLayoutKind::Aggregate(_)
            | MirLayoutKind::Scalar(_)
            | MirLayoutKind::Atomic(_)
            | MirLayoutKind::OpaqueHandle
            | MirLayoutKind::Void
            | MirLayoutKind::Never => {}
        }
    }

    /// Allow vector fields, lanes, and index selects with compatible elements.
    /// Result layout must be a scalar or vector of `element`. This check does not
    /// validate field spelling, lane bounds, or result width.
    fn validate_device_vector_projection(
        &mut self,
        element: MirScalarLayout,
        result_ty: MirType,
        projection: &MirProjection,
        span: Span,
    ) {
        if !matches!(
            projection,
            MirProjection::Field(_)
                | MirProjection::VectorLane(_)
                | MirProjection::Index(_)
                | MirProjection::ProvenIndex(_)
        ) {
            self.error(
                span,
                "device vector projection must be a field, lane, or lane select",
            );
        }
        let Ok(result_layout) = self.context.layouts.layout_for_type(result_ty) else {
            self.error(span, "device vector projection result has no layout");
            return;
        };
        if let MirLayoutKind::DeviceVector(result_vector) = result_layout.kind {
            if result_vector.element != element {
                self.error(span, "device vector projection element layout mismatch");
            }
        } else if let MirLayoutKind::Scalar(result_scalar) = result_layout.kind {
            if result_scalar != element {
                self.error(span, "device vector lane element layout mismatch");
            }
        } else {
            self.error(
                span,
                "device vector projection result must be a vector or element scalar",
            );
        }
    }

    /// Require an integer semantic type for a linearized tensor/view index.
    /// Both plain and sized `number` are accepted; no width or bounds proof is made.
    pub(crate) fn require_device_view_index(&mut self, index_ty: MirType, span: Span) {
        match self.type_kind(index_ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => {}
            _ => self.error(span, "device view index is not integer"),
        }
    }

    /// Append an error unless this function's collected block set contains the ID.
    pub(crate) fn require_block(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        block: MirBlockId,
        span: Span,
    ) {
        if !scope.blocks.contains(&block) {
            self.error(span, format!("block bb{} does not exist", block.0));
        }
    }

    /// Check semantic type admissibility with a fresh cycle/duplicate guard.
    /// This does not validate the optional layout ID or establish arena bounds.
    /// Success covers only the children traversed by `validate_type_id`, not all
    /// nested types or the separate declaration metadata.
    pub(crate) fn validate_mir_type(&mut self, ty: MirType, span: Span) {
        if matches!(self.context.types.get(ty.semantic_id()), Type::Rational)
            && !matches!(self.context.layouts.layout_for_type(ty), Ok(layout) if layout.kind == crate::MirLayoutKind::Scalar(crate::MirScalarLayout::Rational))
        {
            self.error(span, "MIR rational type has wrong layout");
        }
        let mut seen = FxHashSet::default();
        self.validate_type_id(ty.semantic_id(), span, &mut seen);
    }

    /// Reject unresolved inference, marker holes, recovery errors, and type-only
    /// edge-policy markers in the type graph traversed here.
    /// `seen` belongs to this walk and suppresses revisits. Container/callable
    /// children and applied type arguments are traversed; tuple elements,
    /// interval bounds, index expressions, and nominal declaration fields are not.
    /// A type parameter is permitted, since generic MIR is represented explicitly.
    /// Revisiting a type stops descent without a diagnostic; the guard prevents
    /// repeated work, not an independent rejection of cyclic type graphs.
    pub(crate) fn validate_type_id(
        &mut self,
        ty: TypeId,
        span: Span,
        seen: &mut FxHashSet<TypeId>,
    ) {
        if !seen.insert(ty) {
            return;
        }

        match self.context.types.get(ty).clone() {
            Type::Infer(_) | Type::InferUnion(_) => {
                self.error(span, "MIR type is unresolved inference variable");
            }
            Type::MarkerHole { .. } => self.error(span, "MIR type is unresolved marker-width hole"),
            Type::Error => self.error(span, "MIR type is semantic error recovery type"),
            Type::Rational => {}
            Type::TensorEdgePolicy(_) => {
                self.error(span, "MIR type is a type-only tensor edge-policy marker");
            }
            Type::Pages { count } => {
                if let IndexExpr::Literal(n) = self.context.types.get_index(count)
                    && !(1..=radix_types::numeric_width::MAX_PAGES_COUNT).contains(n)
                {
                    self.error(
                        span,
                        format!(
                            "MIR type `pages` count must be between 1 and {}",
                            radix_types::numeric_width::MAX_PAGES_COUNT
                        ),
                    );
                }
            }
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Complex(inner)
            | Type::Sparse(inner, _)
            | Type::Atomic(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedQueue { element: inner, .. }
            | Type::BoundedStack { element: inner, .. } => self.validate_type_id(inner, span, seen),
            Type::Field { element, .. } => self.validate_type_id(element, span, seen),
            Type::Heap {
                element, capacity, ..
            } => {
                self.validate_type_id(element, span, seen);
                if let Some(capacity) = capacity {
                    let types = &self.context.types;
                    if capacity.0 as usize >= types.index_count()
                        || !matches!(
                            types.get_index(capacity),
                            radix_types::IndexExpr::Literal(_) | radix_types::IndexExpr::Param(_)
                        )
                    {
                        self.error(
                            span,
                            "heap capacity must be a static natural or a size parameter",
                        );
                    }
                }
            }
            Type::PromiseFailable(success, alternate) | Type::AsyncCursor(success, alternate) => {
                self.validate_type_id(success, span, seen);
                self.validate_type_id(alternate, span, seen);
            }
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.validate_type_id(key, span, seen);
                self.validate_type_id(value, span, seen);
            }
            Type::Record(fields) => {
                for field_ty in fields.values() {
                    self.validate_type_id(*field_ty, span, seen);
                }
            }
            Type::Func(sig) => {
                for param in &sig.params {
                    self.validate_type_id(param.ty, span, seen);
                }
                self.validate_type_id(sig.ret, span, seen);
                if let Some(error_ty) = sig.err {
                    self.validate_type_id(error_ty, span, seen);
                }
            }
            Type::Applied(base, args) => {
                self.validate_type_id(base, span, seen);
                for arg in args {
                    if let radix_types::AppliedArg::Type(id) = arg {
                        self.validate_type_id(id, span, seen);
                    }
                }
            }
            Type::Union(members) | Type::Intersection(members) => {
                for member in members {
                    self.validate_type_id(member, span, seen);
                }
            }
            Type::Primitive(_)
            | Type::SizedNumeric(_, _)
            | Type::ModularWord(_)
            | Type::Bits(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Range(..)
            | Type::Tuple(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_) => {}
        }
    }

    /// Append the supplied diagnostic when the semantic assignment relation fails.
    /// Layout identity is not part of this test; representation checks are separate.
    pub(crate) fn require_assignable(
        &mut self,
        from: MirType,
        to: MirType,
        span: Span,
        message: impl Into<String>,
    ) {
        if !self.assignable(from, to) {
            self.error(span, message);
        }
    }

    /// Use semantic assignability, with context-supplied struct conformance.
    /// For a direct struct-to-interface pair, membership in `struct_contracts`
    /// is authoritative and a missing entry means `false`. An intersection
    /// target demands every member (each member re-enters this ladder, so
    /// struct-to-interface conformance keeps applying per member); an
    /// identical pair stays an identity. All other pairs use
    /// `TypeTable::is_assignable`; layout annotations are ignored.
    pub(crate) fn assignable(&self, from: MirType, to: MirType) -> bool {
        let types = self.context.types.as_table();
        if let (Type::Struct(strukt), Type::Interface(contract)) =
            (types.get(from.semantic_id()), types.get(to.semantic_id()))
        {
            return self
                .context
                .struct_contracts
                .get(strukt)
                .is_some_and(|contracts| contracts.contains(contract));
        }
        if let Type::Intersection(members) = types.get(to.semantic_id()) {
            return types.equals(from.semantic_id(), to.semantic_id())
                || members
                    .iter()
                    .all(|&member| self.assignable(from, MirType::semantic(member)));
        }
        if self.optional_same_width_int_assignable(from.semantic_id(), to.semantic_id()) {
            return true;
        }
        types.is_assignable(from.semantic_id(), to.semantic_id())
    }

    /// Whether `from` and `to` are optional bounded-integer carriers of the same
    /// bit width whose payload range fits without runtime conversion (Ruling 51:
    /// `saturating<u8> ∪ none` stores into `u8 ∪ none`).
    fn optional_same_width_int_assignable(&self, from: TypeId, to: TypeId) -> bool {
        let types = self.context.types.as_table();
        let peel = |mut ty: TypeId| {
            loop {
                ty = types.peel_access_marker(ty).1;
                match types.get(ty) {
                    Type::Alias(_, inner) => ty = *inner,
                    _ => return ty,
                }
            }
        };
        let (Type::Option(from_inner), Type::Option(to_inner)) =
            (types.get(peel(from)), types.get(peel(to)))
        else {
            return false;
        };
        let int_info = |ty: TypeId| -> Option<(
            radix_types::NumericWidth,
            (i128, i128),
            Option<(radix_types::IndexId, radix_types::IndexId)>,
        )> {
            let ty = peel(ty);
            let width = match types.get(ty) {
                Type::Primitive(Primitive::Int | Primitive::Signed) => {
                    radix_types::NumericWidth::I64
                }
                Type::Primitive(Primitive::Unsigned) => radix_types::NumericWidth::U64,
                Type::SizedNumeric(Primitive::Int, width)
                    if !width.is_decimal() && !width.is_unbounded() =>
                {
                    *width
                }
                Type::ModularWord(width)
                | Type::SaturatingWord(width)
                | Type::RangedInt { width, .. }
                | Type::WitnessRangedInt { width, .. } => *width,
                _ => return None,
            };
            let width_range = width.integer_range()?;
            let range = types
                .ranged_int_parts(ty)
                .map_or(width_range, |(_, _, lo, hi)| (lo, hi));
            let witness = types
                .witness_ranged_parts(ty)
                .map(|(_, _, lo, hi)| (lo, hi));
            Some((width, range, witness))
        };
        let (Some((src_w, src_range, src_witness)), Some((dst_w, dst_range, dst_witness))) =
            (int_info(*from_inner), int_info(*to_inner))
        else {
            return false;
        };
        if src_w != dst_w {
            return false;
        }
        match (src_witness, dst_witness) {
            (_, None) => src_range.0 >= dst_range.0 && src_range.1 <= dst_range.1,
            (Some((src_lo, src_hi)), Some((dst_lo, dst_hi))) => {
                types.index_equals(src_lo, dst_lo) && types.index_equals(src_hi, dst_hi)
            }
            (None, Some(_)) => false,
        }
    }

    /// Accept assignment or the supported context-typed constant exceptions.
    /// MIR literals have default types rather than every source-checked landing
    /// type, so integer range fitting, ASCII-to-character, and float-to-policy
    /// cases need separate handling. The latter two test kind only, not payload
    /// length, finiteness, or exact representability. All other failures append
    /// the supplied diagnostic; the operand's type must be supplied as `found`.
    pub(crate) fn require_assignable_or_fitting_constant(
        &mut self,
        operand: &MirOperand,
        found: MirType,
        expected: MirType,
        span: Span,
        message: &'static str,
    ) {
        if self.assignable(found, expected) {
            return;
        }
        if self.integer_constant_fits(operand, expected)
            || self.bounded_text_constant_fits(operand, expected)
            || self.policy_float_constant_fits(operand, expected)
        {
            return;
        }
        self.error(span, message);
    }

    /// Admit a string or ASCII constant in an exact-length text slot (including
    /// inside a union slot such as `int ∪ string[1]`). Only the constant family
    /// and destination family are checked; exact length is enforced by semantic
    /// analysis.
    fn bounded_text_constant_fits(&self, operand: &MirOperand, expected: MirType) -> bool {
        let is_ascii = match operand {
            MirOperand::Constant(MirConstant::Ascii(_)) => true,
            MirOperand::Constant(MirConstant::String(_)) => false,
            _ => return false,
        };
        match self.type_kind(expected) {
            Type::BoundedAscii { .. } => is_ascii,
            Type::BoundedString { .. } => !is_ascii,
            Type::Union(members) => members
                .iter()
                .any(|&member| self.bounded_text_constant_fits(operand, MirType::semantic(member))),
            _ => false,
        }
    }

    /// Admit a default-typed float literal in a policy-float slot.
    /// This is a kind-level exception: payload finiteness and exact
    /// representability in the destination width are not checked here.
    fn policy_float_constant_fits(&self, operand: &MirOperand, expected: MirType) -> bool {
        matches!(operand, MirOperand::Constant(MirConstant::Float(_)))
            && matches!(
                self.type_kind(expected),
                Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
            )
    }

    /// Check a literal against an integer, modular, saturating, ranged, or bits slot.
    /// Integer range comparisons widen signed/unsigned 64-bit payloads to `i128`;
    /// bits slots require a nonnegative fitting pattern. Exact big integers are
    /// accepted only by unbounded `number`. Other operands/types return `false`.
    pub(crate) fn integer_constant_fits(&self, operand: &MirOperand, expected: MirType) -> bool {
        let MirOperand::Constant(constant) = operand else {
            return false;
        };
        let (signed, unsigned) = match constant {
            MirConstant::Int(v) => (Some(*v), None),
            MirConstant::UInt(v) => (None, Some(*v)),
            // Big-integer payloads are not narrowed or inspected here; only
            // the unbounded integer destination preserves them without fitting.
            MirConstant::Magnus(_) => {
                return matches!(
                    self.type_kind(expected),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
                );
            }
            MirConstant::Decimal {
                carrier,
                bits,
                scale,
            } => {
                return match self.type_kind(expected) {
                    Type::SizedNumeric(Primitive::Int, width) => {
                        width.decimal_format().is_some_and(|fmt| {
                            fmt.bits() == *bits
                                && fmt.scale() == *scale
                                && width.decimal_carrier_range().is_some_and(|(lo, hi)| {
                                    (lo..=hi).contains(&i128::from(*carrier))
                                })
                        })
                    }
                    Type::Primitive(Primitive::Decimal) => *bits == 64 && *scale == 8,
                    _ => false,
                };
            }
            _ => return false,
        };
        match self.type_kind(expected) {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width) => {
                let (lo, hi) = numerus_width_range(*width);
                match (signed, unsigned) {
                    (Some(v), _) => (lo..=hi).contains(&i128::from(v)),
                    (_, Some(v)) => (lo..=hi).contains(&i128::from(v)),
                    (None, None) => false,
                }
            }
            // Use the ranged cell's inclusive interval directly: fitting is a
            // comparison, never truncation or modular folding of the payload.
            Type::RangedInt { lo, hi, .. } => match (signed, unsigned) {
                (Some(v), _) => (*lo..=*hi).contains(&i128::from(v)),
                (_, Some(v)) => (*lo..=*hi).contains(&i128::from(v)),
                (None, None) => false,
            },
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Decimal) => {
                signed.is_some() || unsigned.is_some_and(|v| i64::try_from(v).is_ok())
            }
            Type::Primitive(Primitive::Unsigned) => {
                unsigned.is_some() || signed.is_some_and(|v| v >= 0)
            }
            // Bits slots accept a fitting nonnegative pattern, not a signed
            // value reinterpreted or truncated into the destination width.
            Type::Bits(width) => match (signed, unsigned) {
                (Some(v), _) => {
                    u64::try_from(v).is_ok_and(|v| width.bits() == 64 || v >> width.bits() == 0)
                }
                (_, Some(v)) => width.bits() == 64 || v >> width.bits() == 0,
                (None, None) => false,
            },
            _ => false,
        }
    }

    /// Require identical semantic IDs, deliberately ignoring optional layout IDs.
    /// Unlike assignability, this does not admit coercions or equivalent aliases.
    pub(crate) fn require_exact(
        &mut self,
        found: MirType,
        expected: MirType,
        span: Span,
        message: &'static str,
    ) {
        if !self
            .context
            .types
            .as_table()
            .equals(found.semantic_id(), expected.semantic_id())
        {
            self.error(span, message);
        }
    }

    /// Recover the default semantic type carried implicitly by a MIR constant.
    /// Unsigned and big-integer constants reuse an existing sized type, falling
    /// back to plain `number` if absent. Decimal constants require a valid `(W, S)`
    /// format, an in-range carrier, and an interned matching decimal type in the
    /// type table; malformed decimal constants record a validation error and return
    /// `None`. Shape sizes are `float`; function constants are `ignotum` here and
    /// receive callable handling elsewhere. No new type is interned.
    pub(crate) fn constant_ty(&mut self, value: &MirConstant, span: Span) -> Option<MirType> {
        let ty = match value {
            MirConstant::Int(_) => self.primitive(Primitive::Int),
            // Unsigned constants carry the sized `number<u64>` type so typed
            // boundaries (tabula keys, copia members) accept them exactly.
            MirConstant::UInt(_) => self
                .context
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                .map_or_else(|| self.primitive(Primitive::Int), MirType::semantic),
            // A shape-size scalar is a float-sized compile-time value (the
            // symbolic companion divides by it at runtime).
            MirConstant::Float(_) | MirConstant::ShapeSize { .. } => {
                self.primitive(Primitive::Float)
            }
            MirConstant::String(_) => self.primitive(Primitive::String),
            MirConstant::Ascii(_) => self.primitive(Primitive::Ascii),
            MirConstant::Bool(_) => self.primitive(Primitive::Bool),
            MirConstant::Nil => self.primitive(Primitive::None),
            MirConstant::Unit => self.primitive(Primitive::Void),
            MirConstant::Bytes(_) => self.primitive(Primitive::Bytes),
            MirConstant::Regex { .. } => self.primitive(Primitive::Regex),
            MirConstant::Function(_) => self.primitive(Primitive::Unknown),
            MirConstant::Rational {
                numerator,
                denominator,
            } => {
                if !MirConstant::rational_is_canonical(numerator, denominator) {
                    self.error(span, "invalid canonical rational constant");
                    return None;
                }
                let Some(ty) = self.context.types.find_interned(&Type::Rational) else {
                    self.error(span, "missing interned rational type");
                    return None;
                };
                MirType::semantic(ty)
            }
            // An exact bignum constant is the unbounded integer; the sized
            // type is interned whenever an `inf` is declared, and the
            // fallback keeps hand-built programs typing as a plain integer.
            MirConstant::Magnus(_) => self
                .context
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::Inf)
                .map_or_else(|| self.primitive(Primitive::Int), MirType::semantic),
            MirConstant::Decimal {
                carrier,
                bits,
                scale,
            } => {
                let Some(width) = NumericWidth::decimal_bits(*bits, *scale) else {
                    self.error(
                        span,
                        format!("invalid decimal constant format decimal[{bits}, {scale}]"),
                    );
                    return None;
                };
                if !width
                    .decimal_carrier_range()
                    .is_some_and(|(lo, hi)| (lo..=hi).contains(&i128::from(*carrier)))
                {
                    self.error(
                        span,
                        format!(
                            "decimal constant carrier {carrier} out of range for decimal[{bits}, {scale}]"
                        ),
                    );
                    return None;
                }
                let Some(ty) = self
                    .context
                    .types
                    .find_sized_numeric(Primitive::Int, width)
                    .or_else(|| {
                        (width == NumericWidth::D64)
                            .then(|| {
                                self.context
                                    .types
                                    .find_interned(&Type::Primitive(Primitive::Decimal))
                            })
                            .flatten()
                    })
                else {
                    self.error(
                        span,
                        format!("missing interned decimal type for decimal[{bits}, {scale}]"),
                    );
                    return None;
                };
                MirType::semantic(ty)
            }
        };
        Some(ty)
    }

    /// Wrap this context's canonical primitive ID without a layout annotation.
    pub(crate) fn primitive(&self, primitive: Primitive) -> MirType {
        MirType::semantic(self.context.types.primitive(primitive))
    }

    /// Test for the physical `u32` scalar layout; missing layouts return `false`.
    pub(crate) fn is_u32_scalar(&self, ty: MirType) -> bool {
        self.context
            .layouts
            .layout_for_type(ty)
            .is_ok_and(|layout| layout.kind == MirLayoutKind::Scalar(MirScalarLayout::U32))
    }

    /// Test for a physical three-lane `u32` kernel-builtin vector.
    /// Missing or nonvector layouts return `false`, independent of semantic spelling.
    pub(crate) fn is_u32_vector3(&self, ty: MirType) -> bool {
        let Ok(layout) = self.context.layouts.layout_for_type(ty) else {
            return false;
        };
        let MirLayoutKind::DeviceVector(vector) = layout.kind else {
            return false;
        };
        vector.element == MirScalarLayout::U32 && vector.width == MirKernelBuiltin::VECTOR_WIDTH
    }

    /// Test exact identity with the canonical `vacuum` semantic type.
    pub(crate) fn is_vacuum(&self, ty: MirType) -> bool {
        ty.semantic_id() == self.context.types.primitive(Primitive::Void)
    }

    /// Recognize bare `vacuum` or `nihil` as allowing a no-value return.
    /// This is broader than `is_vacuum` but does not unwrap aliases.
    pub(crate) fn is_unit_return(&self, ty: MirType) -> bool {
        matches!(
            self.context.types.get(ty.semantic_id()),
            Type::Primitive(Primitive::Void | Primitive::None)
        )
    }

    /// Test exact identity with the canonical never-returning semantic type.
    pub(crate) fn is_numquam(&self, ty: MirType) -> bool {
        ty.semantic_id() == self.context.types.primitive(Primitive::Never)
    }

    /// Borrow the semantic type from the context's arena, ignoring layout metadata.
    /// The semantic ID must be in range; `TypeTable::get` indexes directly.
    pub(crate) fn type_kind(&self, ty: MirType) -> &Type {
        self.context.types.get(ty.semantic_id())
    }

    /// Resolve a `Type::Alias` chain to its underlying semantic type.
    /// Returns `None` if the chain contains a cycle.
    pub(crate) fn peel_aliases(&self, mut ty: TypeId) -> Option<TypeId> {
        let Type::Alias(_, inner) = self.context.types.get(ty) else {
            return Some(ty);
        };
        let mut seen = FxHashSet::default();
        seen.insert(ty);
        ty = *inner;
        while let Type::Alias(_, next) = self.context.types.get(ty) {
            if !seen.insert(ty) {
                return None;
            }
            ty = *next;
        }
        Some(ty)
    }

    /// Unwrap applied bases, aliases, and references to find an enum definition.
    /// Other types return `None`; wrapper chains are assumed to be acyclic.
    pub(crate) fn enum_def_from_type(&self, ty: MirType) -> Option<DefId> {
        match self.type_kind(ty) {
            Type::Enum(def_id) => Some(*def_id),
            Type::Applied(base, _) => self.enum_def_from_type(MirType::semantic(*base)),
            Type::Alias(_, inner) | Type::Ref(_, inner) => {
                self.enum_def_from_type(MirType::semantic(*inner))
            }
            _ => None,
        }
    }

    /// Return an option payload or a union's sole non-null arm, peeling aliases.
    /// `None` means no such inner type is identified, including an alias cycle;
    /// the result has no layout annotation.
    ///
    /// # Panics
    /// The underlying `TypeTable::nullable_inner` can panic on a union containing
    /// null arms but no non-null arm, rather than returning `None` for that form.
    pub(crate) fn nullable_inner_ty(&self, ty: MirType) -> Option<MirType> {
        self.context
            .types
            .nullable_inner(ty.semantic_id())
            .map(MirType::semantic)
    }

    /// Append one diagnostic at each repeated declaration's supplied span.
    /// An empty list adds no errors; collision collection belongs to `FunctionShape`.
    pub(crate) fn report_duplicate_local_ids(&mut self, pairs: &[(MirLocalId, Span)]) {
        for (id, span) in pairs {
            self.error(*span, format!("duplicate MIR local id _{}", id.0));
        }
    }

    /// Append a span-bearing diagnostic, deriving its issue key from the message.
    /// This records a failure only; it neither emits nor renders a diagnostic.
    pub(crate) fn error(&mut self, span: Span, message: impl Into<String>) {
        self.errors.push(MirValidationError::new(span, message));
    }
}

/// Inclusive integer-fitting range in `i128`, including the full `u64` domain.
/// Noninteger width tags use the `i64` carrier range; `Inf` uses the entire
/// `i128` range as a sentinel that admits every 64-bit MIR integer literal,
/// not as a bound on arbitrary-precision values.
fn numerus_width_range(width: NumericWidth) -> (i128, i128) {
    if let Some(range) = width.integer_range() {
        return range;
    }
    match width {
        // `inf` has no bound: every `Int`/`UInt` constant range-checks (a
        // `MirConstant::Magnus` is admitted by `integer_constant_fits`
        // directly, never through this i128 window).
        NumericWidth::Inf => (i128::MIN, i128::MAX),
        // The fallback for float and decimal width tags is the signed
        // carrier domain, not a floating-point representability calculation.
        _ => (i128::from(i64::MIN), i128::from(i64::MAX)),
    }
}
