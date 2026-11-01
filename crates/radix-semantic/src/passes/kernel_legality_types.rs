//! Value-type legality for device code: which types a kernel body may name.
//!
//! A pure classification over the shared type table plus the module-local
//! member facts: given a type, decide whether the value it describes can live
//! in a kernel (a `@ nucleum` function, a fragment, or a device region) or
//! needs the host runtime. The answer is a family label — the user-visible
//! name of the first host-only type found inside the queried type — so the
//! caller's diagnostic can name what to remove instead of only that something
//! is wrong.
//!
//! The line this file draws:
//!
//! - Heap-backed and dynamically shaped values (unbounded text and lists,
//!   dynamic values, host handles, promises, cursors) have no device storage,
//!   so naming one is a language refusal independent of target.
//! - Numeric widths are deliberately not decided here: every bounded numeric
//!   is admitted, and which widths a given target can lower belongs to the
//!   per-target requirement inference and the device-safe MIR gate behind it.
//! - Three families are named refusals whose device lowering is planned but
//!   not built (`saturating<float>`, ranged integers, lists with no upper
//!   size): each keeps its own issue, so the diagnostic can say the language
//!   admits the type and the device does not yet.
//! - `atomic` cells are device workgroup state, not host-only values, but they
//!   are compiler-internal: user source may not name them, so they report
//!   under the workgroup issue rather than the host-type one.
//!
//! Boundary: read-only. This file produces no diagnostics and mutates no
//! arena; the body walk in `super::kernel_legality_body` maps each family to
//! its issue, and `super::kernel_legality` owns the pass boundary and the
//! module facts the nominal walk reads.

use super::kernel_legality::ModuleFacts;
use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_types::FloatPolicy;

/// Family label of an atomic cell: legal device state, but compiler-internal
/// workgroup plumbing rather than a host-only value, so the caller reports it
/// under the workgroup issue instead of the host-type issue.
pub(super) const FAMILY_ATOMIC: &str = "atomic";

/// Family label of the unbounded integer `inf`: an arbitrary-precision heap
/// value with no device layout, so a kernel may not name it. Bounded widths
/// are legal here; which widths a target can lower is a different question.
pub(super) const FAMILY_INF: &str = "inf";

/// Family label of a `trapping<float>` cell: host-only by language rule — a
/// device has no trap to deliver — and reported under the generic host-type
/// issue, unlike the not-built families below.
pub(super) const FAMILY_TRAPPING_FLOAT: &str = "trapping<float>";

/// Family label of a `saturating<float>` cell: admitted by the language, but
/// its device lowering is not built; a named refusal until it is.
pub(super) const FAMILY_SATURATING_FLOAT: &str = "saturating<float>";

/// Family label of a ranged integer cell (`saturating<u32, 0‥W>`): admitted on
/// the host, but device code does not apply a range policy yet, so kernels are
/// refused with this named issue rather than the generic host-type one.
pub(super) const FAMILY_RANGED_INT: &str = "ranged policy";

/// Family label of a list with no upper size (`list<T, size 1…∞>`): a kernel
/// unrolls every slot up to the maximum, so it needs a finite constant one.
pub(super) const FAMILY_UNBOUNDED_LIST_SIZE: &str = "list size …∞";

/// First host-only family found inside `ty`, or `None` when the whole type is
/// legal in a kernel.
///
/// "First" is the walk's structural order: a type is inspected before its
/// parts, and composite members are inspected in declaration order, so the
/// label names the outermost (then earliest) host-only member — the first
/// thing a reader of the source would remove. Each `TypeId` and each nominal
/// definition is expanded once; a re-entry (a recursive type, a mutually
/// recursive nominal) contributes no family at that point, which cannot hide
/// a host-only leaf, because every member of the re-entered type is reachable
/// through its first, still-in-progress expansion.
///
/// Never fails and has no effects: this is a read over `types` and `facts`.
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
    }
    .family(ty)
}

/// One classification traversal. The seen-sets make the walk terminate on
/// recursive types and mutually recursive nominal definitions; `facts`
/// supplies the member lists of the nominals declared in this module.
struct Walk<'a> {
    types: &'a TypeTable,
    facts: &'a ModuleFacts,
    seen_types: FxHashSet<TypeId>,
    seen_defs: FxHashSet<DefId>,
}

impl Walk<'_> {
    /// Classify one type: the first host-only family inside it, or `None`.
    /// Entering a type marks it seen, so an edge back into a type whose
    /// expansion is still in progress classifies as no family.
    fn family(&mut self, ty: TypeId) -> Option<&'static str> {
        if !self.seen_types.insert(ty) {
            return None;
        }
        match self.types.get(ty) {
            Type::Primitive(primitive) => primitive_family(*primitive),
            // Unbounded containers grow through the host allocator, so the
            // whole value is host-only whatever its element type is.
            Type::Array(_) => Some("lista"),
            Type::Queue(_) => Some("queue"),
            Type::Stack(_) => Some("stack"),
            Type::Map(..) => Some("tabula"),
            Type::Ledger(..) => Some("tabulae"),
            Type::Set(_) => Some("copia"),
            Type::Promissum(_) | Type::PromissumFailable(..) => Some("promissum"),
            Type::Cursor(_) | Type::AsyncCursor(..) => Some("cursor"),
            Type::Atomic(_) => Some(FAMILY_ATOMIC),
            Type::SizedInstans(_) => Some("instans"),
            Type::Interface(_) => Some("pactum"),
            // A size range with no upper end cannot be unrolled; a finite one
            // is as legal here as a bounded list (the device gate owns carriers).
            Type::RangedArray { max: None, .. } => Some(FAMILY_UNBOUNDED_LIST_SIZE),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparsa(element, _)
            | Type::Intervallum(element, _)
            | Type::Option(element)
            | Type::Ref(_, element)
            | Type::Alias(_, element) => self.family(*element),
            // `trapping<float>` is a language rule (a device has no trap to
            // deliver); `saturating<float>` is refused only until its device
            // lowering exists.
            Type::PolicyFloat(FloatPolicy::Trapping, _) => Some(FAMILY_TRAPPING_FLOAT),
            Type::PolicyFloat(FloatPolicy::Saturating, _) => Some(FAMILY_SATURATING_FLOAT),
            Type::RangedInt { .. } => Some(FAMILY_RANGED_INT),
            Type::Struct(def) => self.nominal(*def, false),
            Type::Enum(def) => self.nominal(*def, true),
            Type::Applied(base, args) => self.family(*base).or_else(|| {
                // A generic application is checked base-first, then its type
                // arguments in order; size arguments carry no value.
                args.iter().find_map(|arg| match arg {
                    radix_types::AppliedArg::Type(inner) => self.family(*inner),
                    radix_types::AppliedArg::Size(_) => None,
                })
            }),
            // The unbounded integer is a heap value with no device layout, so
            // it is host-only, named by its marker. Every other width stays
            // legal here; requirement inference owns the width questions.
            Type::SizedNumeric(_, width) if width.is_unbounded() => Some(FAMILY_INF),
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                members.iter().find_map(|member| self.family(*member))
            }
            Type::Record(fields) => fields.values().find_map(|field| self.family(*field)),
            // Bounded buffers have a static capacity, so the element is the
            // only question; closures are the compiler's inlining question,
            // not a value family; inference placeholders, parameters and the
            // poison `Error` type carry no host value to report (the error is
            // already diagnosed where it was produced).
            Type::BoundedTextus { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedOcteti { .. }
            | Type::SizedNumeric(..)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::TensorEdgePolicy(_)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => None,
        }
    }

    /// A nominal type is legal when every member is legal.
    ///
    /// The member list comes from `facts`, which covers only definitions of
    /// this module; an imported nominal has no local member table and stays
    /// admitted — the exporting module checked it where it is declared.
    /// `seen_defs` breaks mutual recursion between nominal definitions the
    /// same way `seen_types` breaks type cycles.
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
        Primitive::Ascii => Some("ascii"),
        Primitive::Textus => Some("textus"),
        Primitive::Octeti => Some("lista<b8>"),
        Primitive::Regex => Some("regex"),
        Primitive::Match => Some("match"),
        Primitive::Json => Some("json"),
        Primitive::Valor => Some("valor"),
        Primitive::Ignotum => Some("ignotum"),
        Primitive::Instans => Some("instans"),
        Primitive::Littera => Some("littera"),
        Primitive::Numerus
        | Primitive::Fractus
        | Primitive::Bivalens
        | Primitive::Nihil
        | Primitive::Vacuum
        | Primitive::Numquam => None,
    }
}
