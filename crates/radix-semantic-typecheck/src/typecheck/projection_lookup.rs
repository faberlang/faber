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
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_syntax::{FieldLayout, SpaceBinOp};
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDecodeError, SpaceDomainSpec,
    SpaceMemberOrigin, SpacePredicateExpr, same_space_member,
};
use radix_types::{IndexId, SpaceRef, Type, TypeId, TypeTable};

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
            Type::Struct(def_id) => self.lookup_struct_projection(*def_id, name),
            Type::Applied(base, _) => match self.types.get(self.peel_source_type_readonly(*base)) {
                Type::Struct(def_id) => self.lookup_struct_projection(*def_id, name),
                _ => ProjectionLookup::Absent,
            },
            Type::Union(members) => self.lookup_union_projection(members, name),
            _ => ProjectionLookup::Absent,
        }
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

    fn lookup_struct_projection(&self, struct_def: DefId, name: Symbol) -> ProjectionLookup {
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
            value_ty: field.ty,
            domain_mapping: None,
        })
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
