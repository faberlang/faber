//! Semantic API boundary for numeric widths and conversion-hint recognition.
//!
//! Width parsing, policy types, range checks, and interning helpers are owned by
//! `radix_types::numeric_width` and re-exported unchanged here, so resolution and HIR lowering
//! share the same width/policy constructors rather than maintain separate interpretations. The
//! only local logic recognizes rounding-hint spellings. Conversion lowering in `lower::expr`
//! records accepted hints; `passes::typecheck::convert` owns conversion legality.
//! The local predicate is a pure string query: it neither validates operand types nor emits
//! diagnostics, mutates arenas, reads files, or launches processes.

/// Shared width types, diagnostic identities, and lowering helpers from `radix_types`.
///
/// Their contracts and any arena mutation or error callbacks belong to
/// `radix_types::numeric_width`; this re-export adds no semantic validation. In particular, a
/// lowering helper's interned recovery ID must still be paired with its reported issues; an
/// unrecognized name and a recognized but invalid width need not have the same return shape.
pub use radix_types::numeric_width::*;

/// Recognize the supported rounding hints for fractional-to-integer conversions.
///
/// Accepts only lower-case `floor`, `ceil`, `half_even`, and `trunc`.
/// Other casing, surrounding whitespace, and unknown spellings return `false`; this function
/// does not normalize input or choose a rounding mode.
///
/// Unlike `is_conversio_radix_hint`, these hints select which integer a fractional value becomes.
/// Recognition alone does not admit a conversion: lowering records the hint and the checker owns
/// the source/target type rules. Conversion-directed assignment can recognize a spelling before
/// its destination type is known, so this predicate must not imply target-family admission.
#[must_use]
pub fn is_float_rounding_hint(marker: &str) -> bool {
    matches!(marker, "floor" | "ceil" | "half_even" | "trunc")
}

/// Whether a structural value type contains a rational (nominal fields are unavailable here).
pub(crate) fn contains_rational(types: &crate::TypeTable, ty: crate::TypeId) -> bool {
    contains_rational_with(types, ty, &|_| Vec::new())
}

/// Search structural children and supplied nominal fields, terminating on cycles.
pub(crate) fn contains_rational_with(
    types: &crate::TypeTable,
    ty: crate::TypeId,
    fields: &impl Fn(radix_hir::DefId) -> Vec<crate::TypeId>,
) -> bool {
    fn visit(
        types: &crate::TypeTable,
        ty: crate::TypeId,
        seen: &mut handroll::FxHashSet<crate::TypeId>,
        fields: &impl Fn(radix_hir::DefId) -> Vec<crate::TypeId>,
    ) -> bool {
        use crate::Type;
        if !seen.insert(ty) {
            return false;
        }
        let mut child = |id| visit(types, id, seen, fields);
        match types.get(ty) {
            Type::Rational => true,
            Type::Struct(def) | Type::Enum(def) => fields(*def).into_iter().any(&mut child),
            Type::Array(t)
            | Type::Queue(t)
            | Type::Stack(t)
            | Type::Set(t)
            | Type::Promise(t)
            | Type::Cursor(t)
            | Type::Atomic(t)
            | Type::Complex(t)
            | Type::Range(t, _)
            | Type::Option(t)
            | Type::Ref(_, t)
            | Type::Alias(_, t)
            | Type::Tensor(t, _)
            | Type::Vector(t, _)
            | Type::Matrix(t, _)
            | Type::Sparse(t, _)
            | Type::BoundedArray { element: t, .. }
            | Type::RangedArray { element: t, .. }
            | Type::BoundedQueue { element: t, .. }
            | Type::BoundedStack { element: t, .. }
            | Type::Heap { element: t, .. } => child(*t),
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => child(*a) || child(*b),
            Type::Record(fields) => fields.values().copied().any(&mut child),
            Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
                items.iter().copied().any(&mut child)
            }
            Type::Applied(base, args) => {
                child(*base)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(t) => child(*t),
                        _ => false,
                    })
            }
            Type::Func(sig) => {
                sig.params.iter().any(|p| child(p.ty))
                    || child(sig.ret)
                    || sig.err.is_some_and(&mut child)
            }
            _ => false,
        }
    }
    visit(types, ty, &mut handroll::FxHashSet::default(), fields)
}
