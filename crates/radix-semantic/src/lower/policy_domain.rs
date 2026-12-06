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
use radix_diagnostics::DiagnosticId;
use radix_hir::DefId;
use radix_lexer::{Interner, KeywordId, Symbol};
use radix_syntax::{GenericParamDefault, TypeParamDomain};
use radix_types::{
    GenericParamDescriptor, PolicyDomain, PolicyDomainKind, SemanticGenericParamDefault,
};

/// Canonical Latin key for a sort direction or bisect bound policy in the active
/// `locale_pack` (or directly in Latin when no pack is attached). Foreign-locale
/// spellings return `None`.
pub(crate) fn canonical_direction_policy_word(
    word: &str,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> Option<&'static str> {
    let canonical = match locale_pack {
        Some(pack) => pack.keyword_latin_key(word)?,
        None => word,
    };
    match KeywordId::from_canonical_key(canonical) {
        Some(KeywordId::Ascendens) => Some(KeywordId::Ascendens.canonical_key()),
        Some(KeywordId::Descendens) => Some(KeywordId::Descendens.canonical_key()),
        Some(KeywordId::Inferior) => Some(KeywordId::Inferior.canonical_key()),
        Some(KeywordId::Superior) => Some(KeywordId::Superior.canonical_key()),
        _ => None,
    }
}

/// Resolve a reader-local reduction policy to its canonical identity.
pub(crate) fn canonical_builtin_policy_word(
    word: &str,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> Option<&'static str> {
    let key = match locale_pack {
        Some(pack) => pack.keyword_latin_key(word)?,
        None => word,
    };
    match KeywordId::from_canonical_key(key) {
        Some(KeywordId::Summa) => Some(KeywordId::Summa.canonical_key()),
        Some(KeywordId::Factum) => Some(KeywordId::Factum.canonical_key()),
        Some(KeywordId::Maxima) => Some(KeywordId::Maxima.canonical_key()),
        Some(KeywordId::Minima) => Some(KeywordId::Minima.canonical_key()),
        _ => None,
    }
}

/// True when `word` is a sort direction or bisect bound key written in another
/// locale than `locale_pack`: the pack does not recognize the spelling, but the
/// spelling is a canonical Latin key. Such a key is internally identical to one
/// produced by canonicalizing a valid localized declaration, so only the site
/// that still holds the authored spelling and its pack can seal it.
pub(crate) fn is_foreign_direction_spelling(
    word: &str,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> bool {
    locale_pack.is_some()
        && canonical_direction_policy_word(word, locale_pack).is_none()
        && is_canonical_direction_key(word)
}

/// True when `word` is a canonical sort direction or bisect bound key.
pub(crate) fn is_canonical_direction_key(word: &str) -> bool {
    matches!(
        KeywordId::from_canonical_key(word),
        Some(
            KeywordId::Ascendens
                | KeywordId::Descendens
                | KeywordId::Inferior
                | KeywordId::Superior
        )
    )
}

/// Canonicalize a sort direction or bisect bound policy symbol through `locale_pack`, leaving
/// other words untouched.
pub(crate) fn canonicalize_direction_symbol(
    sym: Symbol,
    interner: &mut Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> Symbol {
    let word = interner.resolve(sym).to_owned();
    match canonical_direction_policy_word(&word, locale_pack) {
        Some(canonical) => interner.intern(canonical),
        None => sym,
    }
}

/// Canonicalize a sort direction, bisect bound, or reduction policy symbol through
/// `locale_pack`, leaving ordinary domain members untouched.
pub(crate) fn canonicalize_policy_symbol(
    sym: Symbol,
    interner: &mut Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> Symbol {
    let direction = canonicalize_direction_symbol(sym, interner, locale_pack);
    let word = interner.resolve(direction).to_owned();
    match canonical_builtin_policy_word(&word, locale_pack) {
        Some(canonical) => interner.intern(canonical),
        None => direction,
    }
}

/// Canonicalize policy words inside a descriptor's scoped domain and default so
/// cross-locale imports and calls compare locale-independent Latin keys.
///
/// An unrestricted reduction default keeps its authored identity: no domain supplies a
/// fixed identity, so reader-locale sealing validates that spelling at the call.
pub(crate) fn canonicalize_policy_descriptor(
    descriptor: &mut GenericParamDescriptor,
    interner: &mut Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
    listed: bool,
    named: bool,
) {
    let scoped = listed;
    if let Some(domain) = &mut descriptor.domain {
        for member in &mut domain.members {
            *member = if listed {
                canonicalize_policy_symbol(*member, interner, locale_pack)
            } else if named {
                *member
            } else {
                canonicalize_direction_symbol(*member, interner, locale_pack)
            };
        }
    }
    if let Some(SemanticGenericParamDefault::PolicyName(member)) = &mut descriptor.default {
        *member = if scoped {
            canonicalize_policy_symbol(*member, interner, locale_pack)
        } else if named {
            *member
        } else {
            canonicalize_direction_symbol(*member, interner, locale_pack)
        };
    }
}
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
    let (members, kind) = match domain {
        TypeParamDomain::Named(ident) => match resolve_named_members(resolver, ident.name) {
            Some(members) => (members, PolicyDomainKind::Named),
            None => {
                errors.push(SemanticError::from_id(
                    DiagnosticId::UnknownType,
                    SemanticErrorKind::TypeUndefined,
                    ident.span,
                ));
                return None;
            }
        },
        TypeParamDomain::Members(written) => {
            for (index, member) in written.iter().enumerate() {
                if written[..index]
                    .iter()
                    .any(|earlier| earlier.name == member.name)
                {
                    errors.push(SemanticError::from_id(
                        DiagnosticId::PolicyDomainDuplicateMember,
                        SemanticErrorKind::OperandTypesInvalid,
                        member.span,
                    ));
                }
            }
            let members = written.iter().map(|member| member.name).collect::<Vec<_>>();
            (members, PolicyDomainKind::Listed)
        }
    };

    if let Some(GenericParamDefault::Policy(member, _)) = default {
        if !members.contains(&member.name) {
            errors.push(SemanticError::from_id(
                DiagnosticId::PolicyArgOutsideDomain,
                SemanticErrorKind::OperandTypesInvalid,
                member.span,
            ));
        }
    }

    Some(PolicyDomain { members, kind })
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
