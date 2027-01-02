//! Side-effect-free typed projection lookup for named sources (#4945, Query A4).
//!
//! Implements the Query A2 (#4943) lookup contract over checked source types
//! without mutating `TypeTable`, compression maps, or diagnostic sinks, and
//! without introducing a global column-name registry or new surface spellings.
//!
//! # Ruled Example & Five-Way Correspondence (#4943)
//!
//! For an axis declared as:
//!
//! ```text
//! axis i32 year ∈ [2010, 2012]
//! ```
//!
//! and a domain-indexed field `field<Span, f32>` over that space, five distinct
//! concepts stay strictly separate:
//!
//! | Concept | Value at second point | Representation |
//! | --- | --- | --- |
//! | Axis name | `year` | `SpaceAxisSpec::name` (`Symbol`) |
//! | Semantic coordinate | `2012` | `SpaceAxisValue::Int(2012)` (type `i32`) |
//! | Axis position | `1` on `[2010, 2012]` | `u64` via `encode_value` / `decode_index` |
//! | Compact ordinal | `MemberOrdinal` on owning space | skips holes from `owner_predicate` |
//! | Storage offset / layout | `FieldAddress::CompactOrdinal` vs `MaskedPosition` | `FieldLayout::Compact` vs `Masked` |
//!
//! The field's stored element value (`f32`) at that point is independent of both
//! the semantic coordinate (`2012`) and the zero-based position (`1`).
//!
//! With a hole — for example `[2010, 2011, 2012]` restricted by `without year ≡ 2011`:
//!
//! - `2012` retains **axis position `2`** on the axis domain `[2010, 2011, 2012]`.
//! - Under [`FieldLayout::Masked`], `2012` sits at **dense position `2`** with
//!   `valid[2] ≡ true`, while the excluded hole keeps `valid[1] ≡ false`.
//! - Under [`FieldLayout::Compact`], the hole has no slot, so `2012` shifts to
//!   **compact ordinal `1`** and compact storage offset `1`.
//!
//! # Source Ownership & Collision Rules
//!
//! - **Declared space (`Type::Space`, `Type::Point`)**: owns axis names,
//!   declaration identities (`def_id`, portable `origin`), declaration order,
//!   and coordinate domains.
//! - **Domain-indexed field (`Type::Field`)**: inherits axes from its owning
//!   space while preserving `element_ty` and explicit `FieldLayout`
//!   (`Compact` vs `Masked`).
//! - **Record / class (`Type::Record`, `Type::Struct`)**: readable members
//!   only (respecting `@ private` / `@ internal` provenance and excluding
//!   static `const` fields). A record member may supply a grouping key under
//!   #4944, but **never creates a tensor axis** (`domain_mapping` is `None`).
//! - **Unnamed tensor / sequence / tuple**: bare `tensor<f32, [2]>`, `matrix`,
//!   `vector`, `array`, and `tuple` expose **no** dimension labels and always
//!   return [`ProjectionLookup::Absent`]. A matching extent, variable name, or
//!   unrelated record member cannot supply a missing axis.
//! - **Collisions & ambiguity**:
//!   - Two unrelated spaces with identical shape `[2]` produce distinct
//!     `owner_def_id` / `def_id` / `origin` identities; equal shape never
//!     implies compatibility.
//!   - An imported alias whose `SpaceMemberOrigin` matches the defining axis
//!     compares equal via [`ProjectionDecl::same_declaration`] even when
//!     consumer-local `DefId`s differ.
//!   - Multiple distinct candidates matching the same name (for example a
//!     colliding product `SpaceA × SpaceB`, a malformed `SpaceDomainSpec` with
//!     duplicate axis names, or a union of distinct declarations exposing the
//!     same name) return [`ProjectionLookup::Ambiguous`] instead of guessing.
//!   - A same-name `@ private` or cross-package `@ internal` field is excluded
//!     from readable candidates and returns [`ProjectionLookup::Absent`] without
//!     leaking its existence or colliding with a readable member.

use super::TypeChecker;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_syntax::{FieldLayout, SpaceBinOp};
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDecodeError, SpaceDomainSpec,
    SpaceMemberOrigin, SpacePredicateExpr, same_space_member,
};
use radix_types::{
    AppliedArg, BitsWidth, FuncSig, GenericParamDescriptor, GenericPolicyArg, IndexExpr, IndexId,
    NumericWidth, ParamType, Primitive, SpaceRef, Type, TypeId, TypeTable,
};

/// Maximum alias/reference/inference hops followed by [`TypeChecker::peel_source_type_readonly`].
const MAX_SOURCE_PEEL_STEPS: usize = 64;

/// Side-effect-free lookup result for a named projection on a checked source type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionLookup {
    /// Uniquely resolved projection (declared space axis or readable member).
    Resolved(ResolvedProjection),
    /// No readable axis or member with the queried name exists on this source.
    Absent,
    /// Two or more distinct candidates match the queried name; callers must
    /// reject ambiguity rather than picking the first match.
    Ambiguous(Vec<ResolvedProjection>),
}

/// Identity of the checked source exposing a named projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionSource {
    /// A declared computational space (`spatium`), queried via `Type::Space` or `Type::Point`.
    Space {
        /// Space reference retaining specialization, refinement, and composition identity.
        space: SpaceRef,
        /// Owning space declaration identity.
        owner_def_id: DefId,
    },
    /// A domain-indexed field (`field<D, T>`), inheriting axes from `D` while
    /// preserving the independent payload element type and static layout.
    Field {
        /// Field domain reference retaining specialization/refinement identity.
        domain: SpaceRef,
        /// Owning space declaration identity of `domain`.
        owner_def_id: DefId,
        /// Field payload element type (independent of axis coordinate and position).
        element_ty: TypeId,
        /// Static backing layout (`Compact` vs `Masked`), kept strictly distinct.
        layout: FieldLayout,
    },
    /// An anonymous structural record (`record<...>`).
    /// Record members may supply grouping keys under #4944, never tensor axes.
    Record,
    /// A nominal class (`genus`). Only readable instance members are exposed;
    /// class fields never create tensor axes.
    Struct {
        /// Owning nominal struct definition identity.
        owner_def_id: DefId,
    },
}

impl ProjectionSource {
    /// Whether two sources identify the same underlying owner, layout, and element type.
    #[must_use]
    pub fn same_source_identity(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Space {
                    owner_def_id: a, ..
                },
                Self::Space {
                    owner_def_id: b, ..
                },
            )
            | (Self::Struct { owner_def_id: a }, Self::Struct { owner_def_id: b }) => a == b,
            (
                Self::Field {
                    owner_def_id: a,
                    element_ty: ea,
                    layout: la,
                    ..
                },
                Self::Field {
                    owner_def_id: b,
                    element_ty: eb,
                    layout: lb,
                    ..
                },
            ) => a == b && ea == eb && la == lb,
            (Self::Record, Self::Record) => true,
            _ => false,
        }
    }
}

/// Declaration identity of a resolved named projection, reusing existing metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionDecl {
    /// A declared space axis reusing [`SpaceAxisSpec`] `def_id`, `origin`, and `order`.
    SpaceAxis {
        /// Resolved axis definition identity (`SpaceAxisSpec::def_id`).
        def_id: DefId,
        /// Portable defining member identity across modules and aliases, when recorded.
        origin: Option<SpaceMemberOrigin>,
        /// Zero-based declaration position within the owning space's axis list.
        order: u32,
    },
    /// A readable structural record field identified by its interned label.
    RecordMember {
        /// Field label in the matching interner.
        name: Symbol,
    },
    /// A readable nominal class (`genus`) instance field.
    StructMember {
        /// Declaring struct definition identity.
        owner_def_id: DefId,
        /// Field label in the matching interner.
        name: Symbol,
        /// Whether the field is declared optional.
        optional: bool,
    },
}

impl ProjectionDecl {
    /// Whether two projections refer to the same underlying declaration.
    ///
    /// For space axes, delegates to [`same_space_member`] so imported aliases
    /// with matching [`SpaceMemberOrigin`] compare equal even across distinct
    /// consumer-local `DefId`s, while unrelated equal-shape declarations differ.
    #[must_use]
    pub fn same_declaration(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::SpaceAxis {
                    def_id: a,
                    origin: ao,
                    ..
                },
                Self::SpaceAxis {
                    def_id: b,
                    origin: bo,
                    ..
                },
            ) => same_space_member(*a, ao, *b, bo),
            (Self::RecordMember { name: a }, Self::RecordMember { name: b }) => a == b,
            (
                Self::StructMember {
                    owner_def_id: oa,
                    name: na,
                    ..
                },
                Self::StructMember {
                    owner_def_id: ob,
                    name: nb,
                    ..
                },
            ) => oa == ob && na == nb,
            _ => false,
        }
    }
}

/// Domain-to-position metadata for a statically resolved space axis projection.
///
/// Holes recorded in `owner_predicate` affect compact member ordinals and
/// masked validity bits without shifting `axis_order` or axis positions within
/// `domain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisDomainMapping {
    /// Zero-based declaration order of the axis within its owning space.
    pub axis_order: u32,
    /// Finite coordinate domain (`Values`, `IntRange`, or nested `Space`).
    pub domain: SpaceAxisDomain,
    /// Symbolic or concrete axis cardinality (`SpaceAxisSpec::extent`).
    pub extent: IndexId,
    /// Owning space predicate when resolved, preserving refinement holes.
    pub owner_predicate: Option<SpacePredicateExpr>,
    /// Static field layout when queried on a `Type::Field`; `None` for spaces/points.
    pub field_layout: Option<FieldLayout>,
}

/// Resolved typed projection for one named axis or readable member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedProjection {
    /// Queried axis or member name.
    pub name: Symbol,
    /// Source identity exposing this projection.
    pub source: ProjectionSource,
    /// Declaration identity (axis `def_id`/`origin`/`order` or member identity).
    pub decl: ProjectionDecl,
    /// Projected value type: axis coordinate type for space axes, or member type
    /// for record/struct members.
    pub value_ty: TypeId,
    /// Static domain-to-position mapping for space axes; `None` for dependent
    /// axes without a static domain and always `None` for record/struct members.
    pub domain_mapping: Option<AxisDomainMapping>,
}

impl ResolvedProjection {
    /// Decode zero-based axis `position` into its semantic coordinate value.
    ///
    /// Returns `None` when this projection is not a statically mapped space axis.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the axis domain is symbolic or `position` is out of range.
    pub fn value_at_position(
        &self,
        position: u64,
        types: &TypeTable,
    ) -> Option<Result<SpaceAxisValue, SpaceDecodeError>> {
        let spec = self.as_axis_spec()?;
        Some(spec.decode_index(position, types))
    }

    /// Encode semantic coordinate `value` into its zero-based axis position.
    ///
    /// Returns `None` when this projection is not a statically mapped space axis.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the axis domain is symbolic or `value` is outside the domain.
    pub fn position_of_value(
        &self,
        value: &SpaceAxisValue,
        types: &TypeTable,
    ) -> Option<Result<u64, SpaceDecodeError>> {
        let spec = self.as_axis_spec()?;
        Some(spec.encode_value(value, types))
    }

    fn as_axis_spec(&self) -> Option<SpaceAxisSpec> {
        let ProjectionDecl::SpaceAxis {
            def_id,
            ref origin,
            order,
        } = self.decl
        else {
            return None;
        };
        let mapping = self.domain_mapping.as_ref()?;
        Some(SpaceAxisSpec {
            def_id,
            origin: origin.clone(),
            name: self.name,
            order,
            ty: self.value_ty,
            domain: mapping.domain.clone(),
            extent: mapping.extent,
            requires_runtime_uniqueness_check: false,
        })
    }
}

struct ReadonlySubstBindings {
    vars: FxHashMap<Symbol, TypeId>,
    shape_vars: FxHashMap<Symbol, IndexId>,
    policy_vars: FxHashMap<Symbol, GenericPolicyArg>,
}

impl ReadonlySubstBindings {
    fn is_empty(&self) -> bool {
        self.vars.is_empty() && self.shape_vars.is_empty() && self.policy_vars.is_empty()
    }

    fn policy_pairs(&self) -> Vec<(Symbol, GenericPolicyArg)> {
        self.policy_vars.iter().map(|(&k, &v)| (k, v)).collect()
    }

    fn without_shadowed(&self, shadowed: &[GenericParamDescriptor]) -> Option<Self> {
        if shadowed.is_empty() {
            return None;
        }
        let has_shadow = shadowed.iter().any(|p| {
            self.vars.contains_key(&p.name)
                || self.shape_vars.contains_key(&p.name)
                || self.policy_vars.contains_key(&p.name)
        });
        if !has_shadow {
            return None;
        }
        let mut cloned = Self {
            vars: self.vars.clone(),
            shape_vars: self.shape_vars.clone(),
            policy_vars: self.policy_vars.clone(),
        };
        for param in shadowed {
            cloned.vars.remove(&param.name);
            cloned.shape_vars.remove(&param.name);
            cloned.policy_vars.remove(&param.name);
        }
        Some(cloned)
    }
}

impl TypeChecker<'_> {
    /// Look up a named axis or readable member on a checked source type without
    /// mutating checker state, type tables, or diagnostics.
    ///
    /// Handles declared spaces (`Type::Space`, `Type::Point`), domain-indexed
    /// fields (`Type::Field`), structural records (`Type::Record`), nominal
    /// classes (`Type::Struct`, enforcing `@ private` / `@ internal` privacy and
    /// excluding static `const` members), and unions (`Type::Union`).
    /// Unnamed tensors, matrices, vectors, arrays, tuples, and optionals
    /// always return [`ProjectionLookup::Absent`].
    #[must_use]
    pub fn lookup_named_projection(&self, source_ty: TypeId, name: Symbol) -> ProjectionLookup {
        let payload = self.peel_source_type_readonly(source_ty);
        match self.types.get(payload) {
            Type::Space(def_id) => {
                let space_ref = SpaceRef::Named(*def_id);
                self.lookup_space_ref_projection(&space_ref, name, None)
            }
            Type::Point(space_ref) => self.lookup_space_ref_projection(space_ref, name, None),
            Type::Field {
                domain,
                element,
                layout,
            } => self.lookup_space_ref_projection(domain, name, Some((*element, *layout))),
            Type::Record(fields) => match fields.get(&name).copied() {
                Some(value_ty) => ProjectionLookup::Resolved(ResolvedProjection {
                    name,
                    source: ProjectionSource::Record,
                    decl: ProjectionDecl::RecordMember { name },
                    value_ty,
                    domain_mapping: None,
                }),
                None => ProjectionLookup::Absent,
            },
            Type::Struct(def_id) => self.lookup_struct_projection(*def_id, &[], name),
            Type::Applied(base, args) => {
                match self.types.get(self.peel_source_type_readonly(*base)) {
                    Type::Struct(def_id) => self.lookup_struct_projection(*def_id, args, name),
                    _ => ProjectionLookup::Absent,
                }
            }
            Type::Union(members) => self.lookup_union_projection(members, name),
            _ => ProjectionLookup::Absent,
        }
    }

    /// Resolve the effective read type of a [`ResolvedProjection`], mirroring
    /// ordinary member access (`access.rs`):
    ///
    /// - For [`ProjectionDecl::StructMember`], instantiates the declared field
    ///   type via [`Self::applied_field_type`] so compound substituted types
    ///   (such as `option<i32>` or `list<i32>`) intern cleanly even when absent
    ///   during the side-effect-free [`Self::lookup_named_projection`] pass, and
    ///   wraps `optional` fields in `Type::Option` at most once (guarded by
    ///   [`TypeTable::nullable_inner`]).
    /// - For space axes, field axes, and record members, keeps `proj.value_ty`.
    /// - Preserves `AccessMarker::Ref` on non-scalar projected values when
    ///   `source_ty` is a ref view.
    pub fn effective_projection_read_type(
        &mut self,
        source_ty: TypeId,
        proj: &ResolvedProjection,
    ) -> TypeId {
        let field_ty = match proj.decl {
            ProjectionDecl::StructMember {
                owner_def_id,
                name,
                optional,
            } => {
                let raw_ty = self
                    .nominals
                    .structs
                    .get(&owner_def_id)
                    .and_then(|info| info.fields.get(&name))
                    .map_or(proj.value_ty, |field| field.ty);
                let owner_ty = self.projection_struct_receiver(source_ty, owner_def_id);
                let substituted = self.applied_field_type(owner_ty, owner_def_id, raw_ty);
                if optional && self.types.nullable_inner(substituted).is_none() {
                    self.types.option(substituted)
                } else {
                    substituted
                }
            }
            ProjectionDecl::SpaceAxis { .. } | ProjectionDecl::RecordMember { .. } => proj.value_ty,
        };
        if self.types.is_ref_view(source_ty)
            && !self.types.is_scalar_for_access_marker(field_ty)
            && !self.types.is_ref_view(field_ty)
        {
            self.types
                .access_marker(radix_types::AccessMarker::Ref, field_ty)
        } else {
            field_ty
        }
    }

    fn projection_struct_receiver(&self, source_ty: TypeId, owner_def_id: DefId) -> TypeId {
        let peeled = self.peel_source_type_readonly(source_ty);
        if let Type::Union(members) = self.types.get(peeled) {
            for &member in members {
                let member_peeled = self.peel_source_type_readonly(member);
                match self.types.get(member_peeled) {
                    Type::Applied(base, _)
                        if matches!(
                            self.types.get(self.peel_source_type_readonly(*base)),
                            Type::Struct(def) if *def == owner_def_id
                        ) =>
                    {
                        return member_peeled;
                    }
                    Type::Struct(def) if *def == owner_def_id => return member_peeled,
                    _ => {}
                }
            }
        }
        peeled
    }

    /// Follow inference substitutions, type aliases, access markers, and `ref`
    /// wrappers using immutable reads only (no path compression or interning).
    fn peel_source_type_readonly(&self, ty: TypeId) -> TypeId {
        let mut current = ty;
        let subs = self.infer.substitutions.borrow();
        for _ in 0..MAX_SOURCE_PEEL_STEPS {
            if let Some(infer) = self.infer_var_of(current)
                && let Some(&subst) = subs.get(&infer)
            {
                current = subst;
                continue;
            }
            let (_, unpeeled) = self.types.peel_access_marker(current);
            if unpeeled != current {
                current = unpeeled;
                continue;
            }
            match self.types.get(current) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => current = *inner,
                Type::MarkerHole { var, .. } => {
                    if let Some(&subst) = subs.get(var) {
                        current = subst;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        current
    }

    fn lookup_struct_projection(
        &self,
        struct_def: DefId,
        args: &[AppliedArg],
        name: Symbol,
    ) -> ProjectionLookup {
        let Some(field) = self
            .nominals
            .structs
            .get(&struct_def)
            .and_then(|info| info.fields.get(&name))
        else {
            return ProjectionLookup::Absent;
        };
        if field.modifier == Some(radix_syntax::FieldModifier::Const) {
            return ProjectionLookup::Absent;
        }
        if !self.member_reachable(struct_def, field.visibility) {
            return ProjectionLookup::Absent;
        }
        let value_ty = self.applied_field_type_readonly(struct_def, args, field.ty);
        ProjectionLookup::Resolved(ResolvedProjection {
            name,
            source: ProjectionSource::Struct {
                owner_def_id: struct_def,
            },
            decl: ProjectionDecl::StructMember {
                owner_def_id: struct_def,
                name,
                optional: field.optional,
            },
            value_ty,
            domain_mapping: None,
        })
    }

    /// Substitute an applied generic nominal's arguments into a declared field
    /// type using only immutable lookups over `TypeTable` and inference maps.
    fn applied_field_type_readonly(
        &self,
        struct_def: DefId,
        args: &[AppliedArg],
        field_ty: TypeId,
    ) -> TypeId {
        if args.is_empty() {
            return field_ty;
        }
        let Some(params) = self.nominals.type_params_by_def.get(&struct_def) else {
            return field_ty;
        };
        let bindings = self.applied_bindings_readonly(params, args);
        if bindings.is_empty() {
            return field_ty;
        }
        self.substitute_type_params_readonly(field_ty, &bindings)
    }

    fn applied_bindings_readonly(
        &self,
        params: &[Symbol],
        args: &[AppliedArg],
    ) -> ReadonlySubstBindings {
        let mut vars = FxHashMap::default();
        let mut shape_vars = FxHashMap::default();
        let mut policy_vars = FxHashMap::default();
        for (param, arg) in params.iter().zip(args.iter()) {
            match arg {
                AppliedArg::Type(witness) => {
                    vars.insert(*param, self.resolve_infer_only_readonly(*witness));
                }
                AppliedArg::Size(witness) => {
                    shape_vars.insert(*param, self.resolve_index_infer_only_readonly(*witness));
                }
                AppliedArg::Policy(policy) => {
                    policy_vars.insert(*param, self.resolve_policy(*policy));
                }
            }
        }
        ReadonlySubstBindings {
            vars,
            shape_vars,
            policy_vars,
        }
    }

    fn resolve_infer_only_readonly(&self, ty: TypeId) -> TypeId {
        let mut current = ty;
        let subs = self.infer.substitutions.borrow();
        for _ in 0..MAX_SOURCE_PEEL_STEPS {
            if let Some(infer) = self.infer_var_of(current)
                && let Some(&subst) = subs.get(&infer)
            {
                current = subst;
                continue;
            }
            if let Type::MarkerHole { var, .. } = self.types.get(current)
                && let Some(&subst) = subs.get(var)
            {
                current = subst;
                continue;
            }
            break;
        }
        current
    }

    fn resolve_index_infer_only_readonly(&self, id: IndexId) -> IndexId {
        let mut current = id;
        let subs = self.index_infer.substitutions();
        for _ in 0..MAX_SOURCE_PEEL_STEPS {
            if let IndexExpr::Infer(var) = self.types.get_index(current)
                && let Some(&subst) = subs.get(var)
            {
                current = subst;
                continue;
            }
            break;
        }
        current
    }

    fn lookup_existing_type(&self, candidate: &Type) -> Option<TypeId> {
        self.types
            .find_interned(candidate)
            .or_else(|| self.types.find_equal(candidate))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn lookup_existing_index(&self, candidate: &IndexExpr) -> Option<IndexId> {
        (0..self.types.index_count())
            .map(|idx| IndexId(idx as u32))
            .find(|&id| self.types.get_index(id) == candidate)
    }

    fn substitute_type_params_readonly(
        &self,
        ty: TypeId,
        bindings: &ReadonlySubstBindings,
    ) -> TypeId {
        let current = self.resolve_infer_only_readonly(ty);
        match self.types.get(current) {
            Type::Param(sym) => bindings.vars.get(sym).copied().unwrap_or(current),
            Type::Alias(def, inner) => {
                let new_inner = self.substitute_type_params_readonly(*inner, bindings);
                if new_inner == *inner {
                    current
                } else {
                    self.lookup_existing_type(&Type::Alias(*def, new_inner))
                        .unwrap_or(new_inner)
                }
            }
            Type::Array(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Array, bindings)
            }
            Type::Set(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Set, bindings)
            }
            Type::Promise(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Promise, bindings)
            }
            Type::Cursor(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Cursor, bindings)
            }
            Type::Queue(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Queue, bindings)
            }
            Type::Stack(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Stack, bindings)
            }
            Type::Atomic(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Atomic, bindings)
            }
            Type::Complex(inner) => {
                self.substitute_unary_readonly(current, *inner, Type::Complex, bindings)
            }
            Type::Option(inner) => {
                let new_inner = self.substitute_type_params_readonly(*inner, bindings);
                if new_inner == *inner {
                    return current;
                }
                if self
                    .types
                    .equals(new_inner, self.types.primitive(Primitive::Never))
                {
                    return self.types.primitive(Primitive::None);
                }
                self.lookup_existing_type(&Type::Option(new_inner))
                    .unwrap_or(current)
            }
            Type::Ref(mode, inner) => {
                let new_inner = self.substitute_type_params_readonly(*inner, bindings);
                if new_inner == *inner {
                    current
                } else {
                    self.lookup_existing_type(&Type::Ref(*mode, new_inner))
                        .unwrap_or(current)
                }
            }
            Type::Map(k, v) => {
                self.substitute_binary_readonly(current, *k, *v, Type::Map, bindings)
            }
            Type::Ledger(k, v) => {
                self.substitute_binary_readonly(current, *k, *v, Type::Ledger, bindings)
            }
            Type::PromiseFailable(ok, err) => {
                self.substitute_binary_readonly(current, *ok, *err, Type::PromiseFailable, bindings)
            }
            Type::AsyncCursor(item, alt) => {
                self.substitute_binary_readonly(current, *item, *alt, Type::AsyncCursor, bindings)
            }
            Type::Range(inner, step) => {
                let new_inner = self.substitute_type_params_readonly(*inner, bindings);
                let new_step = self.substitute_index_params_readonly(*step, &bindings.shape_vars);
                if new_inner == *inner && new_step == *step {
                    current
                } else {
                    self.lookup_existing_type(&Type::Range(new_inner, new_step))
                        .unwrap_or(current)
                }
            }
            Type::Tensor(elem, shape) => {
                self.substitute_elem_index_readonly(current, *elem, *shape, Type::Tensor, bindings)
            }
            Type::Vector(elem, width) => {
                self.substitute_elem_index_readonly(current, *elem, *width, Type::Vector, bindings)
            }
            Type::Matrix(elem, shape) => {
                self.substitute_elem_index_readonly(current, *elem, *shape, Type::Matrix, bindings)
            }
            Type::Sparse(elem, shape) => {
                self.substitute_elem_index_readonly(current, *elem, *shape, Type::Sparse, bindings)
            }
            Type::BoundedArray { element, capacity } => self.substitute_elem_index_readonly(
                current,
                *element,
                *capacity,
                |element, capacity| Type::BoundedArray { element, capacity },
                bindings,
            ),
            Type::BoundedQueue { element, capacity } => self.substitute_elem_index_readonly(
                current,
                *element,
                *capacity,
                |element, capacity| Type::BoundedQueue { element, capacity },
                bindings,
            ),
            Type::BoundedStack { element, capacity } => self.substitute_elem_index_readonly(
                current,
                *element,
                *capacity,
                |element, capacity| Type::BoundedStack { element, capacity },
                bindings,
            ),
            Type::RangedArray { element, min, max } => {
                let new_elem = self.substitute_type_params_readonly(*element, bindings);
                if new_elem == *element {
                    current
                } else {
                    self.lookup_existing_type(&Type::RangedArray {
                        element: new_elem,
                        min: *min,
                        max: *max,
                    })
                    .unwrap_or(current)
                }
            }
            Type::Heap {
                element,
                capacity,
                direction,
            } => {
                let new_elem = self.substitute_type_params_readonly(*element, bindings);
                let new_cap = capacity
                    .map(|c| self.substitute_index_params_readonly(c, &bindings.shape_vars));
                if new_elem == *element && new_cap == *capacity {
                    current
                } else {
                    self.lookup_existing_type(&Type::Heap {
                        element: new_elem,
                        capacity: new_cap,
                        direction: *direction,
                    })
                    .unwrap_or(current)
                }
            }
            Type::BoundedAscii { capacity } => self.substitute_index_only_readonly(
                current,
                *capacity,
                |capacity| Type::BoundedAscii { capacity },
                &bindings.shape_vars,
            ),
            Type::BoundedString { capacity } => self.substitute_index_only_readonly(
                current,
                *capacity,
                |capacity| Type::BoundedString { capacity },
                &bindings.shape_vars,
            ),
            Type::BoundedBytes { capacity } => self.substitute_index_only_readonly(
                current,
                *capacity,
                |capacity| Type::BoundedBytes { capacity },
                &bindings.shape_vars,
            ),
            Type::Pages { count } => self.substitute_index_only_readonly(
                current,
                *count,
                |count| Type::Pages { count },
                &bindings.shape_vars,
            ),
            Type::SymbolicFloat { sign, exp, mant } => {
                let new_sign = self.substitute_index_params_readonly(*sign, &bindings.shape_vars);
                let new_exp = self.substitute_index_params_readonly(*exp, &bindings.shape_vars);
                let new_mant = self.substitute_index_params_readonly(*mant, &bindings.shape_vars);
                if new_sign == *sign && new_exp == *exp && new_mant == *mant {
                    return current;
                }
                if let (IndexExpr::Literal(s), IndexExpr::Literal(e), IndexExpr::Literal(m)) = (
                    self.types.get_index(new_sign),
                    self.types.get_index(new_exp),
                    self.types.get_index(new_mant),
                ) && let (Some(signed), Ok(exp_bits), Ok(mant_bits)) = (
                    match *s {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    },
                    u8::try_from(*e),
                    u8::try_from(*m),
                ) && let Some(width) = NumericWidth::float_bits(signed, exp_bits, mant_bits)
                    && let Some(found) = self.types.find_sized_numeric(Primitive::Float, width)
                {
                    return found;
                }
                self.lookup_existing_type(&Type::SymbolicFloat {
                    sign: new_sign,
                    exp: new_exp,
                    mant: new_mant,
                })
                .unwrap_or(current)
            }
            Type::SymbolicSigned { width } => self.substitute_symbolic_int_readonly(
                current,
                *width,
                true,
                |width| Type::SymbolicSigned { width },
                &bindings.shape_vars,
            ),
            Type::SymbolicUnsigned { width } => self.substitute_symbolic_int_readonly(
                current,
                *width,
                false,
                |width| Type::SymbolicUnsigned { width },
                &bindings.shape_vars,
            ),
            Type::SymbolicBits { width } => {
                let new_width = self.substitute_index_params_readonly(*width, &bindings.shape_vars);
                if new_width == *width {
                    return current;
                }
                if let Ok(Some(resolved)) =
                    BitsWidth::parameterized_bits_index(new_width, self.types)
                    && let Some(found) = self.lookup_existing_type(&Type::Bits(resolved))
                {
                    return found;
                }
                self.lookup_existing_type(&Type::SymbolicBits { width: new_width })
                    .unwrap_or(current)
            }
            Type::SymbolicDecimal { width, scale } => {
                let new_width = self.substitute_index_params_readonly(*width, &bindings.shape_vars);
                let new_scale = self.substitute_index_params_readonly(*scale, &bindings.shape_vars);
                if new_width == *width && new_scale == *scale {
                    return current;
                }
                if let Ok(Some(resolved)) =
                    NumericWidth::parameterized_decimal_indices(new_width, new_scale, self.types)
                    && let Some(found) = self.types.find_sized_numeric(Primitive::Int, resolved)
                {
                    return found;
                }
                self.lookup_existing_type(&Type::SymbolicDecimal {
                    width: new_width,
                    scale: new_scale,
                })
                .unwrap_or(current)
            }
            Type::Field {
                domain,
                element,
                layout,
            } => {
                let new_domain = self.substitute_field_domain_readonly(domain, bindings);
                let new_element = self.substitute_type_params_readonly(*element, bindings);
                if new_domain == *domain && new_element == *element {
                    current
                } else {
                    self.lookup_existing_type(&Type::Field {
                        domain: new_domain,
                        element: new_element,
                        layout: *layout,
                    })
                    .unwrap_or(current)
                }
            }
            Type::Record(fields) => {
                let mut changed = false;
                let new_fields: FxHashMap<Symbol, TypeId> = fields
                    .iter()
                    .map(|(name, field_ty)| {
                        let new_ty = self.substitute_type_params_readonly(*field_ty, bindings);
                        changed |= new_ty != *field_ty;
                        (*name, new_ty)
                    })
                    .collect();
                if !changed {
                    current
                } else {
                    self.lookup_existing_type(&Type::Record(new_fields))
                        .unwrap_or(current)
                }
            }
            Type::Func(sig) => self.substitute_func_sig_readonly(current, sig, bindings),
            Type::Applied(base, inner_args) => {
                let new_base = self.substitute_type_params_readonly(*base, bindings);
                let policy_pairs = bindings.policy_pairs();
                let mut changed = new_base != *base;
                let new_args: Vec<AppliedArg> = inner_args
                    .iter()
                    .map(|arg| match arg {
                        AppliedArg::Type(id) => {
                            let new_id = self.substitute_type_params_readonly(*id, bindings);
                            changed |= new_id != *id;
                            AppliedArg::Type(new_id)
                        }
                        AppliedArg::Size(id) => {
                            let new_id =
                                self.substitute_index_params_readonly(*id, &bindings.shape_vars);
                            changed |= new_id != *id;
                            AppliedArg::Size(new_id)
                        }
                        AppliedArg::Policy(policy) => {
                            let new_policy =
                                self.resolve_policy(policy.substitute_bindings(&policy_pairs));
                            changed |= new_policy != *policy;
                            AppliedArg::Policy(new_policy)
                        }
                    })
                    .collect();
                if !changed {
                    current
                } else {
                    self.lookup_existing_type(&Type::Applied(new_base, new_args))
                        .unwrap_or(current)
                }
            }
            Type::Union(members) => {
                let mut changed = false;
                let mut new_members: Vec<TypeId> = members
                    .iter()
                    .map(|member| {
                        let new_m = self.substitute_type_params_readonly(*member, bindings);
                        changed |= new_m != *member;
                        new_m
                    })
                    .collect();
                if !changed {
                    return current;
                }
                let never = self.types.primitive(Primitive::Never);
                if new_members.iter().any(|&m| !self.types.equals(m, never)) {
                    new_members.retain(|&m| !self.types.equals(m, never));
                }
                if new_members.len() == 1
                    || (!new_members.is_empty()
                        && new_members.iter().all(|&m| self.types.equals(m, never)))
                {
                    return new_members[0];
                }
                self.lookup_existing_type(&Type::Union(new_members))
                    .unwrap_or(current)
            }
            Type::Intersection(members) => {
                let mut changed = false;
                let new_members: Vec<TypeId> = members
                    .iter()
                    .map(|member| {
                        let new_m = self.substitute_type_params_readonly(*member, bindings);
                        changed |= new_m != *member;
                        new_m
                    })
                    .collect();
                if !changed {
                    current
                } else {
                    self.lookup_existing_type(&Type::Intersection(new_members))
                        .unwrap_or(current)
                }
            }
            Type::Tuple(elements) => {
                let mut changed = false;
                let new_elements: Vec<TypeId> = elements
                    .iter()
                    .map(|elem| {
                        let new_e = self.substitute_type_params_readonly(*elem, bindings);
                        changed |= new_e != *elem;
                        new_e
                    })
                    .collect();
                if !changed {
                    current
                } else {
                    self.lookup_existing_type(&Type::Tuple(new_elements))
                        .unwrap_or(current)
                }
            }
            _ => current,
        }
    }

    fn substitute_unary_readonly(
        &self,
        current: TypeId,
        inner: TypeId,
        rebuild: fn(TypeId) -> Type,
        bindings: &ReadonlySubstBindings,
    ) -> TypeId {
        let new_inner = self.substitute_type_params_readonly(inner, bindings);
        if new_inner == inner {
            current
        } else {
            self.lookup_existing_type(&rebuild(new_inner))
                .unwrap_or(current)
        }
    }

    fn substitute_binary_readonly(
        &self,
        current: TypeId,
        first: TypeId,
        second: TypeId,
        rebuild: fn(TypeId, TypeId) -> Type,
        bindings: &ReadonlySubstBindings,
    ) -> TypeId {
        let new_first = self.substitute_type_params_readonly(first, bindings);
        let new_second = self.substitute_type_params_readonly(second, bindings);
        if new_first == first && new_second == second {
            current
        } else {
            self.lookup_existing_type(&rebuild(new_first, new_second))
                .unwrap_or(current)
        }
    }

    fn substitute_elem_index_readonly(
        &self,
        current: TypeId,
        elem: TypeId,
        index: IndexId,
        rebuild: fn(TypeId, IndexId) -> Type,
        bindings: &ReadonlySubstBindings,
    ) -> TypeId {
        let new_elem = self.substitute_type_params_readonly(elem, bindings);
        let new_index = self.substitute_index_params_readonly(index, &bindings.shape_vars);
        if new_elem == elem && new_index == index {
            current
        } else {
            self.lookup_existing_type(&rebuild(new_elem, new_index))
                .unwrap_or(current)
        }
    }

    fn substitute_index_only_readonly(
        &self,
        current: TypeId,
        index: IndexId,
        rebuild: fn(IndexId) -> Type,
        shape_vars: &FxHashMap<Symbol, IndexId>,
    ) -> TypeId {
        let new_index = self.substitute_index_params_readonly(index, shape_vars);
        if new_index == index {
            current
        } else {
            self.lookup_existing_type(&rebuild(new_index))
                .unwrap_or(current)
        }
    }

    fn substitute_symbolic_int_readonly(
        &self,
        current: TypeId,
        width: IndexId,
        signed: bool,
        rebuild: fn(IndexId) -> Type,
        shape_vars: &FxHashMap<Symbol, IndexId>,
    ) -> TypeId {
        let new_width = self.substitute_index_params_readonly(width, shape_vars);
        if new_width == width {
            return current;
        }
        if let Ok(Some(resolved)) =
            NumericWidth::parameterized_integer_index(new_width, signed, self.types)
            && let Some(found) = self.types.find_sized_numeric(Primitive::Int, resolved)
        {
            return found;
        }
        self.lookup_existing_type(&rebuild(new_width))
            .unwrap_or(current)
    }

    fn substitute_func_sig_readonly(
        &self,
        current: TypeId,
        sig: &FuncSig,
        bindings: &ReadonlySubstBindings,
    ) -> TypeId {
        let unshadowed = bindings.without_shadowed(&sig.type_params);
        let effective = unshadowed.as_ref().unwrap_or(bindings);
        let mut changed = false;
        let params: Vec<ParamType> = sig
            .params
            .iter()
            .map(|param| {
                let new_ty = self.substitute_type_params_readonly(param.ty, effective);
                changed |= new_ty != param.ty;
                ParamType {
                    ty: new_ty,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                }
            })
            .collect();
        let ret = self.substitute_type_params_readonly(sig.ret, effective);
        changed |= ret != sig.ret;
        let err = sig.err.map(|err_ty| {
            let new_err = self.substitute_type_params_readonly(err_ty, effective);
            changed |= new_err != err_ty;
            new_err
        });
        if !changed {
            return current;
        }
        let substituted = FuncSig {
            type_params: sig.type_params.clone(),
            params,
            ret,
            err,
            is_async: sig.is_async,
            is_generator: sig.is_generator,
            is_capturing: sig.is_capturing,
            is_pure: sig.is_pure,
            is_readonly: sig.is_readonly,
            is_static: sig.is_static,
        };
        self.lookup_existing_type(&Type::Func(substituted))
            .unwrap_or(current)
    }

    fn substitute_field_domain_readonly(
        &self,
        domain: &SpaceRef,
        bindings: &ReadonlySubstBindings,
    ) -> SpaceRef {
        match domain {
            apply @ (SpaceRef::Apply { .. } | SpaceRef::Binder { .. }) => apply.clone(),
            SpaceRef::Named(id) => SpaceRef::Named(*id),
            SpaceRef::Specialize { base, args } => {
                let new_base = Box::new(self.substitute_field_domain_readonly(base, bindings));
                let policy_pairs = bindings.policy_pairs();
                let new_args = args
                    .iter()
                    .map(|arg| match arg {
                        AppliedArg::Type(ty) => {
                            AppliedArg::Type(self.substitute_type_params_readonly(*ty, bindings))
                        }
                        AppliedArg::Size(index) => AppliedArg::Size(
                            self.substitute_index_params_readonly(*index, &bindings.shape_vars),
                        ),
                        AppliedArg::Policy(policy) => AppliedArg::Policy(
                            self.resolve_policy(policy.substitute_bindings(&policy_pairs)),
                        ),
                    })
                    .collect();
                SpaceRef::Specialize {
                    base: new_base,
                    args: new_args,
                }
            }
            SpaceRef::Refine { base, span } => SpaceRef::Refine {
                base: Box::new(self.substitute_field_domain_readonly(base, bindings)),
                span: *span,
            },
            SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
                domain: Box::new(self.substitute_field_domain_readonly(domain, bindings)),
                codomain: Box::new(self.substitute_field_domain_readonly(codomain, bindings)),
            },
            SpaceRef::Relation { left, right } => SpaceRef::Relation {
                left: Box::new(self.substitute_field_domain_readonly(left, bindings)),
                right: Box::new(self.substitute_field_domain_readonly(right, bindings)),
            },
            SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
                left: Box::new(self.substitute_field_domain_readonly(left, bindings)),
                op: *op,
                right: Box::new(self.substitute_field_domain_readonly(right, bindings)),
            },
        }
    }

    fn substitute_index_params_readonly(
        &self,
        id: IndexId,
        shape_vars: &FxHashMap<Symbol, IndexId>,
    ) -> IndexId {
        if shape_vars.is_empty() {
            return id;
        }
        let current = self.resolve_index_infer_only_readonly(id);
        match self.types.get_index(current) {
            IndexExpr::Param(sym) => shape_vars.get(sym).copied().unwrap_or(current),
            IndexExpr::Tuple(dims) => {
                let mut changed = false;
                let new_dims: Vec<IndexId> = dims
                    .iter()
                    .map(|dim| {
                        let new_dim = self.substitute_index_params_readonly(*dim, shape_vars);
                        changed |= new_dim != *dim;
                        new_dim
                    })
                    .collect();
                if !changed {
                    current
                } else {
                    self.lookup_existing_index(&IndexExpr::Tuple(new_dims))
                        .unwrap_or(current)
                }
            }
            IndexExpr::Affine { base, offset } => {
                let new_base = self.substitute_index_params_readonly(*base, shape_vars);
                if new_base == *base {
                    return current;
                }
                if *offset == 0 {
                    return new_base;
                }
                if let IndexExpr::Literal(n) = self.types.get_index(new_base)
                    && let Some(sum) = i128::from(*n).checked_add(*offset)
                    && let Ok(lit) = u64::try_from(sum)
                    && let Some(found) = self.lookup_existing_index(&IndexExpr::Literal(lit))
                {
                    return found;
                }
                self.types
                    .find_affine_index(new_base, *offset)
                    .unwrap_or(current)
            }
            IndexExpr::Scale { base, factor } => {
                let new_base = self.substitute_index_params_readonly(*base, shape_vars);
                if new_base == *base {
                    current
                } else {
                    self.lookup_existing_index(&IndexExpr::Scale {
                        base: new_base,
                        factor: *factor,
                    })
                    .unwrap_or(current)
                }
            }
            IndexExpr::Divide { numerator, divisor } => {
                let new_num = self.substitute_index_params_readonly(*numerator, shape_vars);
                if new_num == *numerator {
                    current
                } else {
                    self.lookup_existing_index(&IndexExpr::Divide {
                        numerator: new_num,
                        divisor: *divisor,
                    })
                    .unwrap_or(current)
                }
            }
            IndexExpr::Add { lhs, rhs } => {
                let new_lhs = self.substitute_index_params_readonly(*lhs, shape_vars);
                let new_rhs = self.substitute_index_params_readonly(*rhs, shape_vars);
                if new_lhs == *lhs && new_rhs == *rhs {
                    current
                } else {
                    self.lookup_existing_index(&IndexExpr::Add {
                        lhs: new_lhs,
                        rhs: new_rhs,
                    })
                    .unwrap_or(current)
                }
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let new_lhs = self.substitute_index_params_readonly(*lhs, shape_vars);
                let new_rhs = self.substitute_index_params_readonly(*rhs, shape_vars);
                if new_lhs == *lhs && new_rhs == *rhs {
                    current
                } else {
                    self.lookup_existing_index(&IndexExpr::Subtract {
                        lhs: new_lhs,
                        rhs: new_rhs,
                    })
                    .unwrap_or(current)
                }
            }
            _ => current,
        }
    }

    fn lookup_union_projection(&self, members: &[TypeId], name: Symbol) -> ProjectionLookup {
        if members.is_empty() {
            return ProjectionLookup::Absent;
        }
        let mut all_candidates = Vec::new();
        let mut saw_ambiguous = false;
        for &member in members {
            match self.lookup_named_projection(member, name) {
                ProjectionLookup::Absent => return ProjectionLookup::Absent,
                ProjectionLookup::Resolved(proj) => all_candidates.push(proj),
                ProjectionLookup::Ambiguous(cands) => {
                    saw_ambiguous = true;
                    all_candidates.extend(cands);
                }
            }
        }
        if saw_ambiguous {
            return ProjectionLookup::Ambiguous(all_candidates);
        }
        let mut distinct: Vec<ResolvedProjection> = Vec::new();
        for cand in all_candidates {
            let duplicate = distinct.iter().any(|prev| {
                prev.decl.same_declaration(&cand.decl) && prev.value_ty == cand.value_ty
            });
            if !duplicate {
                distinct.push(cand);
            }
        }
        match distinct.len() {
            0 => ProjectionLookup::Absent,
            1 => match distinct.into_iter().next() {
                Some(only) => ProjectionLookup::Resolved(only),
                None => ProjectionLookup::Absent,
            },
            _ => ProjectionLookup::Ambiguous(distinct),
        }
    }

    fn lookup_space_ref_projection(
        &self,
        space_ref: &SpaceRef,
        name: Symbol,
        field_context: Option<(TypeId, FieldLayout)>,
    ) -> ProjectionLookup {
        if let Some(spec) = self
            .types
            .resolve_space_ref_domain_readonly(space_ref)
            .ok()
            .flatten()
            .or_else(|| self.resolve_named_space_domain_through_alias(space_ref))
        {
            return resolve_axis_from_domain_spec(&spec, space_ref, name, field_context);
        }
        if let SpaceRef::Binary {
            left,
            op: SpaceBinOp::Product,
            right,
        } = space_ref
        {
            let mut candidates = Vec::new();
            for side in [left.as_ref(), right.as_ref()] {
                match self.lookup_space_ref_projection(side, name, field_context) {
                    ProjectionLookup::Resolved(proj) => candidates.push(proj),
                    ProjectionLookup::Ambiguous(cands) => candidates.extend(cands),
                    ProjectionLookup::Absent => {}
                }
            }
            return match candidates.len() {
                0 => ProjectionLookup::Absent,
                1 => match candidates.into_iter().next() {
                    Some(only) => ProjectionLookup::Resolved(only),
                    None => ProjectionLookup::Absent,
                },
                _ => ProjectionLookup::Ambiguous(candidates),
            };
        }
        if let Some(spec) = self.types.space_ref_base_domain(space_ref) {
            return resolve_axis_from_domain_spec(spec, space_ref, name, field_context);
        }
        self.lookup_dependent_space_ref_axis(space_ref, name, field_context)
    }

    fn resolve_named_space_domain_through_alias(
        &self,
        space_ref: &SpaceRef,
    ) -> Option<SpaceDomainSpec> {
        let SpaceRef::Named(def_id) = space_ref else {
            return None;
        };
        let resolved = self.resolver.bare_space_def_id(*def_id)?;
        if resolved == *def_id {
            return None;
        }
        self.types.space_domain(resolved).cloned()
    }

    fn lookup_dependent_space_ref_axis(
        &self,
        space_ref: &SpaceRef,
        name: Symbol,
        field_context: Option<(TypeId, FieldLayout)>,
    ) -> ProjectionLookup {
        let base_def = match space_ref {
            SpaceRef::Named(def_id) => self.resolver.bare_space_def_id(*def_id).unwrap_or(*def_id),
            SpaceRef::Apply { base, .. }
            | SpaceRef::Specialize { base, .. }
            | SpaceRef::Refine { base, .. } => {
                return self.lookup_dependent_space_ref_axis(base, name, field_context);
            }
            SpaceRef::Mapping { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Binder { .. } => return ProjectionLookup::Absent,
        };
        if let Some(dep) = self.types.space_dependent_domain(base_def) {
            return resolve_dependent_axis(dep, space_ref, name, field_context);
        }
        let Some(fam) = self.types.space_family(base_def) else {
            return ProjectionLookup::Absent;
        };
        if let Some(dep) = &fam.dependent_domain {
            return resolve_dependent_axis(dep, space_ref, name, field_context);
        }
        if let Some(dom) = &fam.constant_domain {
            return resolve_axis_from_domain_spec(dom, space_ref, name, field_context);
        }
        ProjectionLookup::Absent
    }
}

fn projection_source_for_space(
    space_ref: &SpaceRef,
    owner_def_id: DefId,
    field_context: Option<(TypeId, FieldLayout)>,
) -> ProjectionSource {
    match field_context {
        Some((element_ty, layout)) => ProjectionSource::Field {
            domain: space_ref.clone(),
            owner_def_id,
            element_ty,
            layout,
        },
        None => ProjectionSource::Space {
            space: space_ref.clone(),
            owner_def_id,
        },
    }
}

fn resolve_axis_from_domain_spec(
    spec: &SpaceDomainSpec,
    space_ref: &SpaceRef,
    name: Symbol,
    field_context: Option<(TypeId, FieldLayout)>,
) -> ProjectionLookup {
    let field_layout = field_context.map(|(_, layout)| layout);
    let mut matches: Vec<ResolvedProjection> = spec
        .axes
        .iter()
        .filter(|axis| axis.name == name)
        .map(|axis| ResolvedProjection {
            name,
            source: projection_source_for_space(space_ref, spec.space_def_id, field_context),
            decl: ProjectionDecl::SpaceAxis {
                def_id: axis.def_id,
                origin: axis.origin.clone(),
                order: axis.order,
            },
            value_ty: axis.ty,
            domain_mapping: Some(AxisDomainMapping {
                axis_order: axis.order,
                domain: axis.domain.clone(),
                extent: axis.extent,
                owner_predicate: Some(spec.predicate.clone()),
                field_layout,
            }),
        })
        .collect();
    match matches.len() {
        0 => ProjectionLookup::Absent,
        1 => match matches.pop() {
            Some(only) => ProjectionLookup::Resolved(only),
            None => ProjectionLookup::Absent,
        },
        _ => ProjectionLookup::Ambiguous(matches),
    }
}

fn resolve_dependent_axis(
    dep: &radix_types::DependentSpaceSpec,
    space_ref: &SpaceRef,
    name: Symbol,
    field_context: Option<(TypeId, FieldLayout)>,
) -> ProjectionLookup {
    let mut matches: Vec<ResolvedProjection> = dep
        .axes
        .iter()
        .filter(|axis| axis.name == name)
        .map(|axis| ResolvedProjection {
            name,
            source: projection_source_for_space(space_ref, dep.space_def_id, field_context),
            decl: ProjectionDecl::SpaceAxis {
                def_id: axis.def_id,
                origin: None,
                order: axis.order,
            },
            value_ty: axis.ty,
            domain_mapping: None,
        })
        .collect();
    match matches.len() {
        0 => ProjectionLookup::Absent,
        1 => match matches.pop() {
            Some(only) => ProjectionLookup::Resolved(only),
            None => ProjectionLookup::Absent,
        },
        _ => ProjectionLookup::Ambiguous(matches),
    }
}
