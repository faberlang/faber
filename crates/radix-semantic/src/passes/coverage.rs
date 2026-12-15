//! Pattern-matrix coverage for typed `discerne` scrutinee products.
//!
//! This is the computation shared by `exhaustive` diagnostics and its return-path coverage query,
//! not a target-capability check. It reads HIR patterns and scrutinee types plus a map of enum
//! definitions to complete variant lists, all from the same analysis. It returns coverage, one
//! missing-value witness, or an explicit inability to decide; it does not mutate HIR or emit
//! findings.
//!
//! Following the usefulness question for pattern matching (Maranget, JFP 2007), the recursion asks
//! whether an all-wildcard row would cover any value not already matched. Columns are closed enum,
//! boolean, or union spaces, or open spaces for which only catchalls prove full coverage. Union
//! members are compared with `TypeTable::equals`; partial payload patterns are not expanded into
//! additional columns. Arms have no guards, so every admitted row contributes its full coverage.
//!
//! Arity is checked before indexing rows, and top-level alternatives expand into a Cartesian
//! product of rows. Unsupported patterns produce `Unchecked`; upstream-owned missing types or wrong
//! arity can produce `Skipped`. Missing types do not force `Skipped` if wildcard heads suffice: an
//! all-catchall row short-circuits other pattern checks after arity checking. Normalization does
//! not establish pattern typing or binding validity independently; those belong to typecheck.
//!
//! `exhaustive` owns diagnostic severity and witness spelling. Its `discerne_definitely_covered`
//! query exposes only `Covered` as proof to return-path analysis and HIR-to-MIR lowering. Neither
//! diagnostic recovery nor an implicit open-space switch miss is converted into total coverage.
//! There is no file access, process execution, or persistent side table.

use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirExpression, HirLiteral, HirMatchArm, HirPattern, HirPolicyDispatchArm,
    HirPolicyPattern,
};
use radix_lexer::Symbol;

/// One whole alternative of a closed column, identified in the input definition/type arenas.
/// Variant payloads are not represented: only catchall payload patterns are admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ctor {
    /// An enum variant's definition identity, not its enclosing enum ID.
    Variant(DefId),
    /// One of the two boolean values.
    Bool(bool),
    /// A union constituent's semantic type, including the null member when present.
    Member(TypeId),
    /// A bare member of a bounded `via` policy domain.
    PolicyMember(Symbol),
}

/// One uncovered choice per scrutinee, in column order. `None` means an unnamed value from an open
/// or unknown space, rendered as `_`, not a null literal. An empty witness is useful only for an
/// uncovered product with no remaining columns.
pub(crate) type Witness = Vec<Option<Ctor>>;

/// The value space a scrutinee column ranges over; closed lists retain producer order.
#[derive(Debug, Clone)]
pub(crate) enum Space {
    /// Complete variant list of a known enum; an empty list has no constructors.
    Enum(Vec<DefId>),
    /// The closed set of true and false.
    Bool,
    /// Complete member list of a union or nullable type.
    Union(Vec<TypeId>),
    /// Complete bare member list of a bounded `via` policy domain.
    Policy(Vec<Symbol>),
    /// A space not enumerated here; individual literals never exhaust it.
    Open,
    /// An enum whose variant list is not visible: only a catchall covers it,
    /// and a variant head makes coverage uncomputable.
    UnknownEnum,
    /// Untyped scrutinee: typecheck owns the diagnostic.
    Unknown,
}

/// Outcome of a coverage computation.
#[derive(Debug, Clone)]
pub(crate) enum Coverage {
    /// No value remains unmatched under the admitted matrix abstraction.
    Covered,
    /// One uncovered scrutinee combination; this does not enumerate every missing case.
    Missing(Witness),
    /// A pattern/space pair the abstraction cannot account for, including a partial variant
    /// payload or an alternative still nested beneath an alias. Not evidence of a missing case.
    Unchecked,
    /// An upstream pass owns the problem (untyped scrutinee with a non-wildcard head, or pattern
    /// arity). A wildcard can still cover an untyped column without enumerating its values.
    Skipped,
}

/// One column of a normalized row; variant payloads must already be catchalls.
#[derive(Debug, Clone, Copy)]
enum Head {
    /// Matches the whole column, including a whole-column type test.
    Wild,
    /// Names one known enum constructor.
    Variant(DefId),
    /// Names a single boolean constructor.
    Bool(bool),
    /// Can cover an equal union member, but not an arbitrary open space.
    TypeTest(TypeId),
    /// A null literal, distinct from a wildcard witness.
    Nil,
    /// A non-bool, non-nil literal: one value of an open space.
    Value,
    /// One bare member of a bounded `via` policy domain.
    PolicyMember(Symbol),
}

/// Compute whether `arms` cover the product of `scrutinees` without evaluating arm bodies.
///
/// Type IDs and pattern definition IDs must belong to `types` and `enum_variants` for this
/// analysis. A known enum's variant vector must be complete; a missing entry becomes `UnknownEnum`
/// rather than an empty enum. Pattern arity mismatches return `Skipped`, unsupported normalized
/// heads return `Unchecked`, and neither result is proof of coverage. Empty arms leave a nonempty
/// value space uncovered. Missing witnesses follow input column and constructor order; they are not
/// canonical source values. Closed columns with no constructors have no values to leave uncovered;
/// at zero columns, a single empty row covers the empty product. This query does not perform
/// duplicate-pattern or reachability diagnostics. A `Covered` result says nothing about whether
/// arm bodies return, fail, or fall through.
///
/// # Panics
///
/// Referenced type IDs, including those in type-test heads, must belong to `types`. Arena lookup
/// can panic for invalid handles; alias/reference/applied wrapper chains must terminate.
pub(crate) fn coverage(
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
) -> Coverage {
    let columns: Vec<(Space, Option<TypeId>)> = scrutinees
        .iter()
        .map(|scrutinee| match scrutinee.ty {
            Some(ty) => (space_for(ty, types, enum_variants), Some(ty)),
            None => (Space::Unknown, None),
        })
        .collect();

    if arms.iter().any(|arm| arm.patterns.len() != columns.len()) {
        return Coverage::Skipped;
    }
    // An all-catchall row proves this query without interpreting other patterns. Arity must be
    // checked first: a malformed row must not masquerade as coverage of fewer columns.
    if arms.iter().any(|arm| arm.patterns.iter().all(is_catchall)) {
        return Coverage::Covered;
    }

    let mut rows = Vec::with_capacity(arms.len());
    for arm in arms {
        // An Or is one source arm but several coverage rows: each alternative
        // independently covers its constructor while sharing the arm body.
        let mut arm_rows = vec![Vec::with_capacity(columns.len())];
        for (pattern, (space, ty)) in arm.patterns.iter().zip(&columns) {
            let alternatives = pattern_alternatives(pattern);
            // An empty `Or` admits no normalized rows, which would otherwise look like an ordinary
            // uncovered case. It is not a pattern shape this matrix can certify.
            if alternatives.is_empty() {
                return Coverage::Unchecked;
            }
            let mut next_rows = Vec::with_capacity(arm_rows.len() * alternatives.len());
            for row in arm_rows {
                for alternative in &alternatives {
                    let Some(head) = normalize(alternative, space, *ty, types) else {
                        return Coverage::Unchecked;
                    };
                    match admit(head, space) {
                        Admit::Yes => {
                            let mut row = row.clone();
                            row.push(head);
                            next_rows.push(row);
                        }
                        Admit::Unchecked => return Coverage::Unchecked,
                        Admit::Skipped => return Coverage::Skipped,
                    }
                }
            }
            arm_rows = next_rows;
        }
        rows.extend(arm_rows);
    }

    let spaces: Vec<Space> = columns.into_iter().map(|(space, _)| space).collect();
    match missing(&rows, &spaces, types) {
        Some(witness) => Coverage::Missing(witness),
        None => Coverage::Covered,
    }
}

/// Compute whether `arms` cover every member of a bounded `via` policy domain.
///
/// Reuses the same [`Space::Policy`] / [`Ctor::PolicyMember`] matrix computation as
/// ordinary enum matches. Foreign member patterns are ignored here because typechecking
/// already diagnoses them with `policy_arg_outside_domain`.
pub(crate) fn policy_coverage(
    domain_members: &[Symbol],
    arms: &[HirPolicyDispatchArm],
    types: &TypeTable,
) -> Coverage {
    if arms.iter().any(|arm| arm.pattern.is_catchall()) {
        return Coverage::Covered;
    }
    let mut rows = Vec::new();
    for arm in arms {
        collect_policy_heads(&arm.pattern, domain_members, &mut rows);
    }
    let spaces = [Space::Policy(domain_members.to_vec())];
    match missing(&rows, &spaces, types) {
        Some(witness) => Coverage::Missing(witness),
        None => Coverage::Covered,
    }
}

fn collect_policy_heads(
    pattern: &HirPolicyPattern,
    domain_members: &[Symbol],
    rows: &mut Vec<Vec<Head>>,
) {
    match pattern {
        HirPolicyPattern::Wildcard => rows.push(vec![Head::Wild]),
        HirPolicyPattern::Member(member) => {
            if domain_members.contains(member) {
                rows.push(vec![Head::PolicyMember(*member)]);
            }
        }
        HirPolicyPattern::Or(alternatives) => {
            for alternative in alternatives {
                collect_policy_heads(alternative, domain_members, rows);
            }
        }
    }
}

/// Classify a typed scrutinee using enum, boolean, then union recognition, otherwise `Open`.
///
/// Enum and union recognition reuse `exhaustive`'s wrapper handling. A missing enum list is
/// unknown, not evidence that the enum has no values. Untyped scrutinees are handled by `coverage`,
/// not here.
pub(crate) fn space_for(
    ty: TypeId,
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
) -> Space {
    if let Some(enum_def) = super::exhaustive::enum_def_from_type(ty, types) {
        return match enum_variants.get(&enum_def) {
            Some(variants) => Space::Enum(variants.clone()),
            // A variant list we cannot see is not a closed set we can check.
            None => Space::UnknownEnum,
        };
    }
    if is_bivalens(ty, types) {
        return Space::Bool;
    }
    if let Some(members) = super::exhaustive::union_members_from_type(ty, types) {
        return Space::Union(members);
    }
    Space::Open
}

impl Space {
    /// Enumerate a closed column; `None` requires the default-matrix path, not an empty domain.
    fn ctors(&self) -> Option<Vec<Ctor>> {
        match self {
            Space::Enum(variants) => Some(variants.iter().copied().map(Ctor::Variant).collect()),
            Space::Bool => Some(vec![Ctor::Bool(true), Ctor::Bool(false)]),
            Space::Union(members) => Some(members.iter().copied().map(Ctor::Member).collect()),
            Space::Policy(members) => {
                Some(members.iter().copied().map(Ctor::PolicyMember).collect())
            }
            Space::Open | Space::UnknownEnum | Space::Unknown => None,
        }
    }
}

/// Recognize booleans through aliases and references, but not arbitrary applied types.
fn is_bivalens(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Bool) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => is_bivalens(*inner, types),
        _ => false,
    }
}

/// Recognize structural catchalls, including aliases and an alternative containing a catchall.
/// Whole-type tests are recognized later by `normalize`, once the column type is known.
fn is_catchall(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => true,
        HirPattern::Alias(_, _, inner) => is_catchall(inner),
        HirPattern::Or(alternatives) => alternatives.iter().any(is_catchall),
        HirPattern::Variant(_, _)
        | HirPattern::TypeTest { .. }
        | HirPattern::Family { .. }
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_) => false,
    }
}

/// Reduce a pattern to a head, or return `None` for an unexpanded alternative or partial payload.
///
/// Aliases recurse; enum type-test candidates become variants. A type test equal to the column type
/// matches the whole column, so it can complete even an otherwise open space. A narrower type test
/// in an open space is admitted but contributes no default row: its complement is not enumerable.
fn normalize(
    pattern: &HirPattern,
    space: &Space,
    column_ty: Option<TypeId>,
    types: &TypeTable,
) -> Option<Head> {
    Some(match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => Head::Wild,
        HirPattern::Alias(_, _, inner) => return normalize(inner, space, column_ty, types),
        HirPattern::Or(_) => return None,
        HirPattern::Variant(def_id, payload) => {
            if !payload.iter().all(is_catchall) {
                return None;
            }
            Head::Variant(*def_id)
        }
        HirPattern::TypeTest { ty, candidate, .. } => match (space, candidate) {
            (Space::Enum(_), Some(def_id)) => Head::Variant(*def_id),
            _ if column_ty.is_some_and(|column| types.equals(*ty, column)) => Head::Wild,
            _ => Head::TypeTest(*ty),
        },
        HirPattern::Family {
            resolved: Some(ty), ..
        } => match column_ty {
            Some(column) if types.equals(*ty, column) => Head::Wild,
            _ => Head::TypeTest(*ty),
        },
        HirPattern::Family { resolved: None, .. } => return None,
        HirPattern::Literal(HirLiteral::Bool(value)) => Head::Bool(*value),
        HirPattern::Literal(HirLiteral::Nil) => Head::Nil,
        // A signed number literal is one value of an open space.
        HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => Head::Value,
    })
}

/// Separate unsupported pattern/space pairs from facts owned by upstream validation.
enum Admit {
    /// The matrix abstraction can account for this head.
    Yes,
    /// This head does not fit the column's coverage model.
    Unchecked,
    /// The scrutinee type is missing and typecheck owns the finding.
    Skipped,
}

/// Whether a head is a pattern kind its column's space can be computed for.
fn admit(head: Head, space: &Space) -> Admit {
    let fits = match (space, head) {
        (_, Head::Wild)
        | (Space::Bool, Head::Bool(_))
        | (Space::Union(_), Head::TypeTest(_) | Head::Nil)
        | (Space::Open, Head::Value | Head::TypeTest(_) | Head::Nil) => true,
        (Space::Enum(variants), Head::Variant(def_id)) => variants.contains(&def_id),
        (Space::Unknown, _) => return Admit::Skipped,
        _ => false,
    };
    if fits { Admit::Yes } else { Admit::Unchecked }
}

/// Only whole-column matches survive when an open column is removed from the matrix.
fn is_wild(head: Head) -> bool {
    matches!(head, Head::Wild)
}

/// Whether a (non-wildcard or wildcard) head matches every value of `ctor`.
fn covers(head: Head, ctor: Ctor, types: &TypeTable) -> bool {
    match (head, ctor) {
        (Head::Wild, _) => true,
        (Head::Variant(a), Ctor::Variant(b)) => a == b,
        (Head::Bool(a), Ctor::Bool(b)) => a == b,
        (Head::TypeTest(ty), Ctor::Member(member)) => types.equals(ty, member),
        (Head::Nil, Ctor::Member(member)) => {
            matches!(types.get(member), Type::Primitive(Primitive::None))
        }
        (Head::PolicyMember(a), Ctor::PolicyMember(b)) => a == b,
        _ => false,
    }
}

/// Return a witness for an all-wildcard row useful against `rows`, or `None` if already covered.
///
/// Every row must have exactly `spaces.len()` heads; `coverage` establishes this before recursion.
/// Each recursive call removes a column. When explicit heads name every constructor of a closed
/// space, specialize for each constructor, retaining wildcard rows too. Otherwise the default
/// matrix (wildcard rows only) decides, and a witness uses the first unnamed constructor. Open
/// spaces have no finite constructor set and use an unnamed (`None`) witness component. This is a
/// witness in the column abstraction: a union-member head identifies a type, not a concrete value
/// of that type, and enum payload values are not constructed.
///
/// At zero columns, any remaining row covers the sole empty tuple. With no rows, that empty tuple
/// is itself the witness; this distinction is the recursion's termination rule.
fn missing(rows: &[Vec<Head>], spaces: &[Space], types: &TypeTable) -> Option<Witness> {
    let Some((space, rest)) = spaces.split_first() else {
        return rows.is_empty().then(Vec::new);
    };

    let default = || -> Vec<Vec<Head>> {
        rows.iter()
            .filter(|row| is_wild(row[0]))
            .map(|row| row[1..].to_vec())
            .collect()
    };

    let Some(ctors) = space.ctors() else {
        let mut witness = missing(&default(), rest, types)?;
        witness.insert(0, None);
        return Some(witness);
    };

    let named = |ctor: Ctor| {
        rows.iter()
            .any(|row| !is_wild(row[0]) && covers(row[0], ctor, types))
    };
    // A missing constructor needs only wildcard rows from this column. Named rows for other
    // constructors cannot rule out a witness in its remaining columns.
    if let Some(uncovered) = ctors.iter().copied().find(|ctor| !named(*ctor)) {
        let mut witness = missing(&default(), rest, types)?;
        witness.insert(0, Some(uncovered));
        return Some(witness);
    }

    for ctor in ctors {
        let specialized: Vec<Vec<Head>> = rows
            .iter()
            .filter(|row| covers(row[0], ctor, types))
            .map(|row| row[1..].to_vec())
            .collect();
        if let Some(mut witness) = missing(&specialized, rest, types) {
            witness.insert(0, Some(ctor));
            return Some(witness);
        }
    }
    None
}

/// Expand only a top-level `Or`; nested alternatives are not recursively flattened here.
/// `normalize` handles aliases but rejects any `Or` still present beneath them.
fn pattern_alternatives(pattern: &HirPattern) -> Vec<&HirPattern> {
    match pattern {
        HirPattern::Or(alternatives) => alternatives.iter().collect(),
        _ => vec![pattern],
    }
}
