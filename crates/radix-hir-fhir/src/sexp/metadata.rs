//! Portable module metadata sections.
use super::*;
use radix_hir::{HirDeprecation, HirDeprecationTable, HirDiagnosticDirective, HirDiagnosticLevel};

fn optional_symbol(value: Option<Symbol>, interner: &Interner) -> Sexp {
    value.map_or(Sexp::Nil, |s| encode_symbol(s, interner))
}

fn read_optional_symbol(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Option<Symbol>, HirArtifactError> {
    if matches!(value, Sexp::Nil) {
        Ok(None)
    } else {
        decode_symbol(value, interner).map(Some)
    }
}

fn deprecation(value: &HirDeprecation, interner: &Interner) -> Sexp {
    node(
        "deprecation",
        [
            optional_symbol(value.since, interner),
            optional_symbol(value.note, interner),
            optional_symbol(value.replace, interner),
            optional_symbol(value.retired, interner),
        ],
    )
}

fn read_deprecation(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<HirDeprecation, HirArtifactError> {
    let a = children(value, "deprecation", 4)?;
    Ok(HirDeprecation {
        since: read_optional_symbol(&a[0], interner)?,
        note: read_optional_symbol(&a[1], interner)?,
        replace: read_optional_symbol(&a[2], interner)?,
        retired: read_optional_symbol(&a[3], interner)?,
    })
}

/// Encode deprecations in key order and preserve module policy order.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a symbol is absent from the interner.
pub fn encode_deprecations(
    value: &HirDeprecationTable,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let policies = value.module_policies.iter().map(|p| {
        node(
            "policy",
            [
                Sexp::Symbol(
                    match p.level {
                        HirDiagnosticLevel::Allow => "allow",
                        HirDiagnosticLevel::Warn => "warn",
                        HirDiagnosticLevel::Deny => "deny",
                    }
                    .into(),
                ),
                node(
                    "targets",
                    p.targets.iter().map(|s| encode_symbol(*s, interner)),
                ),
            ],
        )
    });
    let mut defs = value.defs.iter().collect::<Vec<_>>();
    defs.sort_by_key(|(id, _)| id.0);
    let defs = defs
        .into_iter()
        .map(|(id, dep)| {
            Ok(node(
                "def-deprecation",
                [encode_def_id(*id)?, deprecation(dep, interner)],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut members = value.members.iter().collect::<Vec<_>>();
    members.sort_by(|(a, an, _), (b, bn, _)| {
        a.0.cmp(&b.0)
            .then_with(|| interner.resolve(*an).cmp(interner.resolve(*bn)))
    });
    let members = members
        .into_iter()
        .map(|(id, name, dep)| {
            Ok(node(
                "member-deprecation",
                [
                    encode_def_id(*id)?,
                    encode_symbol(*name, interner),
                    deprecation(dep, interner),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "deprecations",
        [
            node(
                "module",
                [value
                    .module
                    .as_ref()
                    .map_or(Sexp::Nil, |d| deprecation(d, interner))],
            ),
            node("policies", policies),
            node("definitions", defs),
            node("members", members),
        ],
    ))
}

/// Decode deprecation and diagnostic metadata, interning its text in the destination table.
///
/// # Errors
/// Rejects malformed nodes, levels, symbols and definition identities. The artifact integrity
/// validator must still check that definition identities refer to the accompanying module.
pub fn decode_deprecations(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<HirDeprecationTable, HirArtifactError> {
    let a = children(value, "deprecations", 4)?;
    let module = &children(&a[0], "module", 1)?[0];
    let module = if matches!(module, Sexp::Nil) {
        None
    } else {
        Some(read_deprecation(module, interner)?)
    };
    let (tag, policies) = index_tag(&a[1])?;
    if tag != "policies" {
        return Err(invalid("expected policies node"));
    }
    let mut module_policies = Vec::with_capacity(policies.len());
    for policy in policies {
        let p = children(policy, "policy", 2)?;
        let level = match &p[0] {
            Sexp::Symbol(s) if s == "allow" => HirDiagnosticLevel::Allow,
            Sexp::Symbol(s) if s == "warn" => HirDiagnosticLevel::Warn,
            Sexp::Symbol(s) if s == "deny" => HirDiagnosticLevel::Deny,
            _ => return Err(invalid("unknown diagnostic policy level")),
        };
        let (tag, targets) = index_tag(&p[1])?;
        if tag != "targets" {
            return Err(invalid("expected policy targets"));
        }
        module_policies.push(HirDiagnosticDirective {
            level,
            targets: targets
                .iter()
                .map(|v| decode_symbol(v, interner))
                .collect::<Result<_, _>>()?,
        });
    }
    let (tag, rows) = index_tag(&a[2])?;
    if tag != "definitions" {
        return Err(invalid("expected deprecation definitions"));
    }
    let mut defs = Vec::with_capacity(rows.len());
    for row in rows {
        let r = children(row, "def-deprecation", 2)?;
        defs.push((decode_def_id(&r[0])?, read_deprecation(&r[1], interner)?));
    }
    let (tag, rows) = index_tag(&a[3])?;
    if tag != "members" {
        return Err(invalid("expected deprecation members"));
    }
    let mut members = Vec::with_capacity(rows.len());
    for row in rows {
        let r = children(row, "member-deprecation", 3)?;
        members.push((
            decode_def_id(&r[0])?,
            decode_symbol(&r[1], interner)?,
            read_deprecation(&r[2], interner)?,
        ));
    }
    Ok(HirDeprecationTable {
        module,
        module_policies,
        defs,
        members,
    })
}

/// Encode the runtime display spellings for this module.
pub fn encode_display_tokens(value: &crate::DisplayTokensWire) -> Sexp {
    node(
        "display-tokens",
        [&value.true_, &value.false_, &value.none, &value.tuple]
            .into_iter()
            .map(|s| Sexp::Str(s.clone())),
    )
}

/// Decode runtime display spellings.
///
/// # Errors
/// Rejects malformed sections and non-string spellings.
pub fn decode_display_tokens(value: &Sexp) -> Result<crate::DisplayTokensWire, HirArtifactError> {
    let a = children(value, "display-tokens", 4)?;
    let text = |v: &Sexp| match v {
        Sexp::Str(s) => Ok(s.clone()),
        _ => Err(invalid("expected display token text")),
    };
    Ok(crate::DisplayTokensWire {
        true_: text(&a[0])?,
        false_: text(&a[1])?,
        none: text(&a[2])?,
        tuple: text(&a[3])?,
    })
}
