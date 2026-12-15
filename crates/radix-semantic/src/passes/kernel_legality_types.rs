//! Recursive value-family classification for typed-HIR device legality.
//!
//! Given a type ID, its matching type/index arena, and the local nominal-member facts collected
//! by `kernel_legality`, return the first refused family label or `None`. Labels distinguish
//! host-owned values, unsupported numeric policies/list bounds, and compiler-internal atomic
//! state. `kernel_legality_body` maps them to diagnostic issues; this file emits no diagnostics,
//! changes no arenas, performs no I/O, and decides neither target widths nor MIR representation.
//!
//! Visited type and nominal-definition sets bound recursive expansion. A repeated node adds no
//! new refusal; a nominal with no local member row also yields none. Inference placeholders,
//! function types, and error types are not refused here. Consequently `None` means no family
//! was found in the available facts, not that an arbitrary or partially typed value is proven
//! device-safe. Entry handles must belong to the supplied arena; malformed IDs may panic.
//! Requirement inference and the later device-safe MIR gate remain independent boundaries.

use super::kernel_legality::ModuleFacts;
use crate::{CollectionKind, Primitive, Type, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_types::{BuiltinTypeHead, FloatPolicy, TensorFamilyKind};

/// Family label of a nominal `class` (`genus`): heap/arena-allocated on the host,
/// so `static` callables cannot construct or copy one, while kernels still inspect
/// member types through `host_only_family`.
pub(super) const FAMILY_CLASS: &str = radix_lexer::KeywordId::Genus.canonical_key();

/// Family label of an atomic cell: legal device state, but compiler-internal
/// workgroup plumbing rather than a host-only value, so the caller reports it
/// under the workgroup issue instead of the host-type issue.
pub(super) const FAMILY_ATOMIC: &str = "atomic";

/// Family label of the unbounded integer `inf`: an arbitrary-precision heap
/// value with no device layout, so a kernel may not name it. Bounded widths
/// are legal here; which widths a target can lower is a different question.
pub(super) const FAMILY_INF: &str = "inf";

/// Family label of the unsized `int` (`numerus`) type: kernels require an
/// explicit integer width (`i32`, `i64`, etc.).
pub(super) const FAMILY_INT: &str = "int";

/// Family label of bare and symbolic-width host-only `signed` (`signatus`).
/// Kernels require a concrete integer width (`signed[32]`, `i32`, etc.).
pub(super) const FAMILY_SIGNED: &str = "signed";

/// Family label of bare and symbolic-width host-only `unsigned` (`insignatus`).
/// Kernels require a concrete integer width (`unsigned[32]`, `u32`, etc.).
pub(super) const FAMILY_UNSIGNED: &str = "unsigned";

/// Family label of bare and symbolic-width host-only `decimal` (`decimalis`).
/// Kernels require a concrete decimal width (`d64`, `decimal[2]`, etc.).
pub(super) const FAMILY_DECIMAL: &str = "decimal";

/// Family label of a `saturating<float>` cell: admitted by the language, but
/// its device lowering is not built; a named refusal until it is.
pub(super) const FAMILY_SATURATING_FLOAT: &str = "saturating<float>";

/// Family label of a ranged float cell (`trapping<f32, 0‥1>`): device code
/// does not apply a float range policy yet, so kernels are refused with this
/// named issue rather than the generic host-type one.
pub(super) const FAMILY_RANGED_FLOAT: &str = "ranged policy";

/// Family label of a list with no upper size (`list<T, size 1…∞>`): a kernel
/// unrolls every slot up to the maximum, so it needs a finite constant one.
pub(super) const FAMILY_UNBOUNDED_LIST_SIZE: &str = "list size …∞";

/// Return the first refused family reachable from `ty`, or `None` if none is found.
///
/// Outer families take precedence over their contents. Ordered composites and local nominal
/// member vectors retain their stored order; record fields use hash-map iteration order, not
/// declaration order. Each type ID and nominal definition expands once. A repeated node can be
/// skipped because its first expansion already explores the same reachable members.
///
/// Missing nominal facts and inference/error/function types yield no label, so `None` alone is
/// not a complete device-safety proof. No diagnostics are emitted or input state mutated.
///
/// # Panics
///
/// `ty` and all reachable type handles must belong to `types`; arena access panics for invalid IDs.
pub(super) fn host_only_family(
    ty: TypeId,
    types: &TypeTable,
    facts: &ModuleFacts,
) -> Option<&'static str> {
    Walk {
        types,
        facts,
        seen_types: FxHashSet::default(),
        seen_defs: FxHashSet::default(),
        allocating_only: false,
        nested_class_allocates: false,
    }
    .family(ty)
}

/// Return the allocating family of an expression's constructed carrier,
/// without treating borrowed `class` handles retained inside stack aggregates
/// (`record`, `tuple`, bounded arrays, optionals, unions, enums) as class
/// allocations. Direct `class` construction, unbounded containers, `text`,
/// `inf`, `tensor`, `sparse`, and `pages[N]` remain rejected.
pub(super) fn direct_allocating_family(
    ty: TypeId,
    types: &TypeTable,
    facts: &ModuleFacts,
) -> Option<&'static str> {
    Walk {
        types,
        facts,
        seen_types: FxHashSet::default(),
        seen_defs: FxHashSet::default(),
        allocating_only: true,
        nested_class_allocates: false,
    }
    .family_at(ty, true)
}

/// Return the first allocating family, ignoring device-only numeric restrictions.
///
/// Filtering during traversal matters: a non-allocating member must not hide a
/// later allocating member of the same composite type.
pub(super) fn allocating_family(
    ty: TypeId,
    types: &TypeTable,
    facts: &ModuleFacts,
) -> Option<&'static str> {
    Walk {
        types,
        facts,
        seen_types: FxHashSet::default(),
        seen_defs: FxHashSet::default(),
        allocating_only: true,
        nested_class_allocates: true,
    }
    .family_at(ty, true)
}

/// One classification traversal. The seen-sets make the walk terminate on
/// recursive types and mutually recursive nominal definitions; `facts`
/// supplies the member lists of the nominals declared in this module.
struct Walk<'a> {
    types: &'a TypeTable,
    facts: &'a ModuleFacts,
    seen_types: FxHashSet<TypeId>,
    seen_defs: FxHashSet<DefId>,
    allocating_only: bool,
    nested_class_allocates: bool,
}

impl Walk<'_> {
    /// Classify one type: the first host-only family inside it, or `None`.
    /// Entering a type marks it seen, so an edge back into a type whose
    /// expansion is still in progress classifies as no family.
    fn family(&mut self, ty: TypeId) -> Option<&'static str> {
        self.family_at(ty, false)
    }

    fn family_at(&mut self, ty: TypeId, top_level: bool) -> Option<&'static str> {
        if !self.seen_types.insert(ty) {
            return None;
        }
        let family = match self.types.get(ty) {
            Type::Rational => Some("rational"),
            Type::Primitive(primitive) => primitive_family(*primitive),
            // Unbounded containers grow through the host allocator, so the
            // whole value is host-only whatever its element type is.
            Type::Array(_) => Some(CollectionKind::List.canonical_name()),
            Type::Queue(_) => Some(CollectionKind::Queue.canonical_name()),
            Type::Stack(_) => Some(CollectionKind::Stack.canonical_name()),
            Type::Heap { .. } => Some(CollectionKind::Heap.canonical_name()),
            Type::Map(..) => Some(CollectionKind::Map.canonical_name()),
            Type::Ledger(..) => Some(CollectionKind::Ledger.canonical_name()),
            Type::Set(_) => Some(CollectionKind::Set.canonical_name()),
            Type::Promise(_) | Type::PromiseFailable(..) => {
                Some(CollectionKind::Promise.canonical_name())
            }
            Type::Cursor(_) | Type::AsyncCursor(..) => {
                Some(CollectionKind::Cursor.canonical_name())
            }
            Type::Atomic(_) => Some(FAMILY_ATOMIC),
            Type::SizedInstant(_) => Some(Primitive::Instant.canonical_name()),
            Type::Interface(_) => Some("pactum"),
            // A size range with no upper end cannot be unrolled; a finite one
            // is as legal here as a bounded list (the device gate owns carriers).
            Type::RangedArray { max: None, .. } => Some(FAMILY_UNBOUNDED_LIST_SIZE),
            Type::Tensor(element, _) => {
                if self.allocating_only {
                    Some(TensorFamilyKind::Tensor.canonical_name())
                } else {
                    self.family(*element)
                }
            }
            Type::Sparse(element, _) => {
                if self.allocating_only {
                    Some(TensorFamilyKind::Sparse.canonical_name())
                } else {
                    self.family(*element)
                }
            }
            Type::Ref(_, element) | Type::Alias(_, element) => self.family_at(*element, top_level),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Range(element, _)
            | Type::Option(element) => self.family(*element),
            // A trapping float cell is admitted: its device store faults on a
            // non-finite value, so the device itself delivers the policy (the
            // lane store checks; which formats KIR can hold is its own gate).
            Type::PolicyFloat(FloatPolicy::Trapping, _) => None,
            // A `saturating<float>` is refused only until its device lowering
            // exists.
            Type::PolicyFloat(FloatPolicy::Saturating, _) => Some(FAMILY_SATURATING_FLOAT),
            Type::RangedFloat { .. } => Some(FAMILY_RANGED_FLOAT),
            Type::Struct(def) => {
                if self.allocating_only {
                    (top_level || self.nested_class_allocates).then_some(FAMILY_CLASS)
                } else {
                    self.nominal(*def, false)
                }
            }
            Type::Enum(def) => self.nominal(*def, true),
            Type::Applied(base, args) => self.family_at(*base, top_level).or_else(|| {
                // A generic application is checked base-first, then its type
                // arguments in order; size arguments carry no value.
                args.iter().find_map(|arg| match arg {
                    radix_types::AppliedArg::Type(inner) => self.family(*inner),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                })
            }),
            // The unbounded integer is a heap value with no device layout, so
            // it is host-only, named by its marker. Every other width stays
            // legal here; requirement inference owns the width questions.
            Type::SizedNumeric(_, width) if width.is_unbounded() => Some(FAMILY_INF),
            Type::SymbolicSigned { .. } => Some(FAMILY_SIGNED),
            Type::SymbolicUnsigned { .. } => Some(FAMILY_UNSIGNED),
            Type::SymbolicDecimal { .. } => Some(FAMILY_DECIMAL),
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                members.iter().find_map(|member| self.family(*member))
            }
            Type::Record(fields) => fields.values().find_map(|field| self.family(*field)),
            // `pages[N]` allocates 4096 * N bytes through the host allocator and
            // registers an arena destructor, so `static` callables reject it while
            // kernel device legality continues to inspect pages via its own gates.
            Type::Pages { .. } => self
                .allocating_only
                .then_some(BuiltinTypeHead::Pages.canonical_name()),
            // Fixed-capacity text/byte buffers are not the unbounded host families above.
            // Function values need separate closure/composition checks, while placeholders,
            // parameters, and poison carry no concrete host family to report here. Returning
            // no label for these is not a proof that inference or earlier diagnostics succeeded.
            Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(..)
            | Type::SymbolicFloat { .. }
            | Type::SymbolicBits { .. }
            | Type::Complex(_)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::TensorEdgePolicy(_)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => None,
        };
        family.filter(|family| {
            !self.allocating_only
                || (!matches!(
                    *family,
                    FAMILY_INT
                        | FAMILY_SIGNED
                        | FAMILY_UNSIGNED
                        | FAMILY_ATOMIC
                        | FAMILY_SATURATING_FLOAT
                        | FAMILY_RANGED_FLOAT
                        | FAMILY_DECIMAL
                ) && *family != Primitive::Instant.canonical_name()
                    && *family != Primitive::Char.canonical_name())
        })
    }

    /// Return the first refused family in the available member list for a nominal definition.
    ///
    /// The member list comes from `facts`, which covers only local declarations. An imported
    /// or otherwise absent nominal yields no family; whether every such definition has an
    /// equivalent exporting-module check is not verified here. `seen_defs` breaks nominal
    /// cycles independently of the type-ID traversal.
    fn nominal(&mut self, def: DefId, is_enum: bool) -> Option<&'static str> {
        if !self.seen_defs.insert(def) {
            return None;
        }
        let members = if is_enum {
            self.facts.enum_fields.get(&def)
        } else {
            self.facts.struct_fields.get(&def)
        }?;
        members.iter().find_map(|member| self.family(*member))
    }
}

/// Classify a primitive. Host-only: the text family (`ascii` machine text,
/// `textus`, the `littera` character, the internal byte buffer) and the
/// host-runtime values (regex and its match, `json`, dynamic `valor`, the
/// `ignotum` escape hatch, the `instans` point-in-time). Legal: numbers,
/// floats, booleans, and the unit-like `nihil`/`vacuum`/`numquam`.
fn primitive_family(primitive: Primitive) -> Option<&'static str> {
    match primitive {
        Primitive::Ascii
        | Primitive::String
        | Primitive::Bytes
        | Primitive::Regex
        | Primitive::Match
        | Primitive::Json
        | Primitive::Value
        | Primitive::Unknown
        | Primitive::Instant
        | Primitive::Char => Some(primitive.canonical_name()),
        Primitive::Int => Some(FAMILY_INT),
        Primitive::Signed => Some(FAMILY_SIGNED),
        Primitive::Unsigned => Some(FAMILY_UNSIGNED),
        Primitive::Decimal => Some(FAMILY_DECIMAL),
        Primitive::Float
        | Primitive::Bool
        | Primitive::None
        | Primitive::Void
        | Primitive::Never => None,
    }
}

#[cfg(test)]
#[path = "kernel_legality_types_test.rs"]
mod tests;
