//! Resolve a `via` parameter's written scoped policy domain.
//!
//! The parser carries `via P ∈ MyEnum` and `via P ∈ [a, b]` as syntax-only
//! domains. Both declaration paths (HIR lowering and declaration-type
//! lowering) share this helper so a Named domain resolves to the enum's
//! variants once, and the duplicate-member and default-membership checks agree.
//! List members are arbitrary bare policy words; only Named domains consult the
//! resolver. An unresolvable or non-enum Named domain is a semantic error and
//! yields no domain rather than widening the parameter to every word.

use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_syntax::{GenericParamDefault, TypeParamDomain};
use radix_types::PolicyDomain;

const ISSUE_UNKNOWN_TYPE: &str = "unknown_type";
const ISSUE_DUPLICATE_MEMBER: &str = "policy_domain_duplicate_member";
const ISSUE_ARG_OUTSIDE_DOMAIN: &str = "policy_arg_outside_domain";

/// Resolve one written domain and validate its member list and default.
///
/// Returns `None` when a Named domain does not resolve to an enum; diagnostics
/// for that and for any duplicate or default-membership violation are appended
/// to `errors`. An absent domain is not accepted here because callers only
/// invoke this helper when `domain` is `Some`.
pub(crate) fn resolve_policy_domain(
    domain: &TypeParamDomain,
    default: Option<&GenericParamDefault>,
    resolver: &Resolver,
    errors: &mut Vec<SemanticError>,
) -> Option<PolicyDomain> {
    let members = match domain {
        TypeParamDomain::Named(ident) => match resolve_named_members(resolver, ident.name) {
            Some(members) => members,
            None => {
                errors.push(
                    SemanticError::structured(SemanticErrorKind::TypeUndefined, ident.span)
                        .with_arg("issue", ISSUE_UNKNOWN_TYPE),
                );
                return None;
            }
        },
        TypeParamDomain::Members(written) => {
            for (index, member) in written.iter().enumerate() {
                if written[..index]
                    .iter()
                    .any(|earlier| earlier.name == member.name)
                {
                    errors.push(
                        SemanticError::structured(
                            SemanticErrorKind::OperandTypesInvalid,
                            member.span,
                        )
                        .with_arg("issue", ISSUE_DUPLICATE_MEMBER),
                    );
                }
            }
            written.iter().map(|member| member.name).collect()
        }
    };

    if let Some(GenericParamDefault::Policy(member, _)) = default {
        if !members.contains(&member.name) {
            errors.push(
                SemanticError::structured(SemanticErrorKind::OperandTypesInvalid, member.span)
                    .with_arg("issue", ISSUE_ARG_OUTSIDE_DOMAIN),
            );
        }
    }

    Some(PolicyDomain { members })
}

/// Variant spellings of an enum declaration in ascending definition-ID order.
///
/// Mirrors the resolver's declaration-time variant lookup from public
/// primitives because the sibling resolve module keeps its helper private.
fn resolve_named_members(resolver: &Resolver, name: Symbol) -> Option<Vec<Symbol>> {
    let parent = resolver.lookup_type(name)?;
    if resolver.get_symbol(parent).map(|symbol| symbol.kind) != Some(SymbolKind::Enum) {
        return None;
    }
    let variants = variant_children(resolver, parent);
    if variants.is_empty() {
        return None;
    }
    Some(
        variants
            .into_iter()
            .filter_map(|variant| resolver.get_symbol(variant).map(|symbol| symbol.name))
            .collect(),
    )
}

/// Child variant definitions of one enum parent, sorted by definition ID.
fn variant_children(resolver: &Resolver, parent: DefId) -> Vec<DefId> {
    let mut variants: Vec<DefId> = resolver
        .variant_parents_all()
        .into_iter()
        .filter(|(_, owner)| *owner == parent)
        .map(|(variant, _)| variant)
        .collect();
    variants.sort_by_key(|variant| variant.0);
    variants
}
