//! Union member rule + is-refinement tests (type-algebra U1R).
//!
//! The permissive baseline this unit flips: dot-access on `∪` receivers used
//! to fall through `check_field_from_type` to a silent `Type::Error` sink —
//! sound but loose, no member rule. The common-member rule makes those sites
//! real signatures or attributed `union_member_not_common` errors, and
//! `est M` becomes the narrowing recovery path (`si` branches, `non est`
//! mirror, `adfirma` assert-remainder).
//!
//! Fixtures use latin spellings (`genus`, `functio`, `textus`, `redde`,
//! `si`, `secus`, `est`, `non est`, `adfirma`) because the radix unit-test
//! harness compiles bare source without the en-locale lex pack.

use crate::test_support;

/// Two nominal constituents sharing no members: `nuntius` vs `fructus`.
fn errata_bonum(body: &str) -> String {
    let decls = "\
genus Errata {
    varia textus nuntius
}

genus Bonum {
    varia textus fructus
}

";
    format!("{decls}{body}")
}

// ---------------------------------------------------------------------------
// Permissive-baseline flip: union member access
// ---------------------------------------------------------------------------

#[test]
fn union_common_field_has_real_signature() {
    // Both constituents expose `nuntius : textus` — a common member with a
    // real signature, not ignotum.
    test_support::assert_accepts_la(concat!(
        "genus Errata {\n    varia textus nuntius\n}\n\n",
        "genus Signum {\n    varia textus nuntius\n    varia textus nota\n}\n\n",
        "functio f(Errata ∪ Signum r) → textus { redde r.nuntius }",
    ));
}

#[test]
fn union_field_type_disagreement_is_not_common() {
    // Same field name, different types across constituents: not a common
    // member; design note names each constituent's type.
    test_support::assert_rejects_with_id_la(
        concat!(
            "genus A {\n    varia textus commune\n}\n\n",
            "genus B {\n    varia signatus commune\n}\n\n",
            "functio f(A ∪ B r) → textus { redde r.commune }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberDiffers,
    );
}

#[test]
fn union_common_method_has_real_signature() {
    // Same-name methods with agreeing signatures across constituents are
    // callable with a real signature.
    test_support::assert_accepts_la(concat!(
        "genus A {\n    functio code() → signatus { redde 1 }\n}\n\n",
        "genus B {\n    functio code() → signatus { redde 2 }\n}\n\n",
        "functio f(A ∪ B r) → signatus { redde r.code() }",
    ));
}

#[test]
fn union_shadowed_method_is_not_common() {
    // Incompatible same-name signatures remove the method from the common
    // set; the call rejects naming each constituent's signature (design note).
    test_support::assert_rejects_with_id_la(
        concat!(
            "genus A {\n    functio code(signatus n) → signatus { redde n }\n}\n\n",
            "genus B {\n    functio code(textus s) → signatus { redde 1 }\n}\n\n",
            "functio f(A ∪ B r) → signatus { redde r.code(5) }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberDiffers,
    );
}

#[test]
fn union_alias_receiver_follows_member_rule() {
    // `typus U = A ∪ B` is the same type as its unfolded union (BO-S-4 alias
    // transparency); the member rule sees through the alias.
    test_support::assert_rejects_with_id_la(
        concat!(
            "genus A {\n    varia textus commune\n}\n\n",
            "genus B {\n    varia textus commune\n}\n\n",
            "typus U = A ∪ B\n\n",
            "functio f(U r) → textus { redde r.absens }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

// ---------------------------------------------------------------------------
// si refinement: `est M` / `non est M`
// ---------------------------------------------------------------------------

#[test]
fn if_is_narrows_then_branch() {
    // Fails without the TypeCheck arm (nuntius is not a common member); the
    // taken branch narrows `r` to Errata.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r) → textus {\n    si r ⊨ Errata { redde r.nuntius }\n    redde \"\"\n}",
    ));
}

#[test]
fn if_is_else_branch_is_union_minus_member() {
    // The fallthrough of `r est Errata` keeps every member except Errata —
    // here exactly Bonum, so the Bonum-only member is available there.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r) → textus {\n    si r ⊨ Errata {\n        redde r.nuntius\n    } secus {\n        redde r.fructus\n    }\n}",
    ));
}

#[test]
fn if_non_is_mirrors() {
    // `r non est Bonum` narrows the taken branch to the union minus Bonum
    // (Errata) and the fallthrough to Bonum.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r) → textus {\n    si r ⊭ Bonum {\n        redde r.nuntius\n    } secus {\n        redde r.fructus\n    }\n}",
    ));
}

#[test]
fn if_refinement_does_not_leak_past_normal_join() {
    // Both edges continue, so a branch-only refinement must not escape the
    // `si`; the incoming union remains the only sound continuation type.
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            "functio f(Errata ∪ Bonum r) → textus {\n    si r ⊨ Errata { nota r.nuntius }\n    redde r.nuntius\n}",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn if_is_compound_conjunction_narrows_taken_branch_only() {
    // nn-u2 conservatism carries to member tests: `r est Errata et cond`
    // narrows the taken branch; the fallthrough stays un-narrowed.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r, bivalens c) → textus {\n    si r ⊨ Errata et c { redde r.nuntius }\n    redde \"\"\n}",
    ));
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            "functio f(Errata ∪ Bonum r, bivalens c) → textus {\n    si r ⊨ Errata et c { redde \"\" } secus { redde r.nuntius }\n}",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn mutable_binding_refines_until_reassigned() {
    // prior work: union type tests narrow `varia` bindings just like null
    // probes do, and invalidate on reassignment inside the branch.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum seed) {\n    varia Errata ∪ Bonum r ← copy seed\n    si r ⊨ Errata { nota r.nuntius }\n}",
    ));
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            "functio f(Errata ∪ Bonum seed) {\n    varia Errata ∪ Bonum r ← copy seed\n    si r ⊨ Errata {\n        r ← copy seed\n        nota r.nuntius\n    }\n}",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

// ---------------------------------------------------------------------------
// adfirma assert-remainder refinement
// ---------------------------------------------------------------------------

#[test]
fn assert_is_narrows_rest_of_block() {
    // The adopted two-line idiom: `assert r is Errata` then `r.nuntius`.
    // Provable before UT on a hand-annotated union.
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r) → textus {\n    adfirma r ⊨ Errata\n    adfirma r.nuntius ≡ \"boom\"\n    redde r.nuntius\n}",
    ));
}

#[test]
fn assert_refinement_restored_at_block_exit() {
    // The override lives exactly for the rest of its block; after the block,
    // `r` is the full union again.
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            "functio f(Errata ∪ Bonum r) → textus {\n    {\n        adfirma r ⊨ Errata\n        adfirma r.nuntius ≡ \"boom\"\n    }\n    redde r.nuntius\n}",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn assert_non_is_narrows_to_union_minus_member() {
    test_support::assert_accepts_la(&errata_bonum(
        "functio f(Errata ∪ Bonum r) → textus {\n    adfirma r ⊭ Errata\n    redde r.fructus\n}",
    ));
}

// ---------------------------------------------------------------------------
// Dead-test warning + value-equality preservation
// ---------------------------------------------------------------------------

#[test]
fn is_member_absent_from_union_warns() {
    // `est M` where M is not a union member is a statically dead test — a
    // WARN, never an error, so value-equality Binary(Is) stays untouched.
    test_support::assert_warns_with_id_la(
        &errata_bonum("functio f(Errata ∪ Bonum r) → bivalens { redde r ⊨ signatus }"),
        radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023,
    );
}

#[test]
fn policy_member_type_test_matches_declared_type_only() {
    // Ruling 51: pattern/type tests match the declared type, including store policy.
    // `v est u8` against `saturatus<u8> ∪ nihil` warns W0041 (`type_test_member_absent`),
    // while `v est saturatus<u8>` matches the declared member without warning.
    let dead = test_support::analyze_source_la(
        "functio f(saturatus<u8> ∪ nihil v) → bivalens { redde v ⊨ u8 }",
    );
    assert!(dead.is_ok(), "{:?}", dead.diagnostics);
    let warn = dead
        .diagnostics
        .iter()
        .find(|d| {
            !d.is_error()
                && d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023)
        })
        .unwrap_or_else(|| panic!("expected W0041 warning, got {:?}", dead.diagnostics));
    assert!(warn.args.iter().any(|arg| arg.name == "type"));
    assert!(warn.args.iter().any(|arg| arg.name == "union"));

    let matched = test_support::analyze_source_la(
        "functio f(saturatus<u8> ∪ nihil v) → bivalens { redde v ⊨ saturatus<u8> }",
    );
    assert!(matched.is_ok(), "{:?}", matched.diagnostics);
    assert!(!matched.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023)
    }));
}

// ---------------------------------------------------------------------------
// ∪-of-nominal guardrails (1, 3, 4 at annotation sites)
// ---------------------------------------------------------------------------

#[test]
fn empty_common_member_union_warns_store_only() {
    // Guardrail 3: constituents sharing no members are store-only.
    test_support::assert_warns_with_id_la(
        &errata_bonum("functio f(Errata ∪ Bonum r) → textus { redde \"\" }"),
        radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025,
    );
}

#[test]
fn shared_field_union_is_quiet() {
    // Common members exist, so guardrail 3 stays quiet, and the retired
    // guardrail 1 (WARN024) no longer teaches narrowing (design note).
    let result = test_support::analyze_and_get_diagnostics_la(concat!(
        "genus A {\n    varia textus commune\n}\n\n",
        "genus B {\n    varia textus commune\n}\n\n",
        "functio f(A ∪ B r) → textus { redde r.commune }",
    ));
    assert!(!result.iter().any(|err| !err.is_error()
        && matches!(
            err.diagnostic_id,
            Some(
                radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025
                    | radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026
            )
        )));
}

#[test]
fn payload_free_enum_annotation_draws_no_union_warning() {
    // A declared enum is not a written `∪`: neither the bare annotation nor
    // `E ∪ nihil` draws a union guardrail warning.
    let result = test_support::analyze_and_get_diagnostics_la(concat!(
        "ordo Kind { plain, fizz }\n\n",
        "functio f(Kind k, Kind ∪ nihil m) → signatus {\n",
        "    sit Kind j ← Kind.fizz\n",
        "    redde 1\n",
        "}",
    ));
    assert!(!result.iter().any(|err| !err.is_error()
        && matches!(
            err.diagnostic_id,
            Some(
                radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025
                    | radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026
            )
        )));
}

#[test]
fn shadowed_method_union_warns_at_annotation() {
    // Guardrail 4: same-name method with incompatible signatures names the
    // collision at the `∪` site.
    test_support::assert_warns_with_id_la(
        concat!(
            "genus A {\n    functio code(signatus n) → signatus { redde n }\n}\n\n",
            "genus B {\n    functio code(textus s) → signatus { redde 1 }\n}\n\n",
            "functio f(A ∪ B r) → signatus { redde 1 }",
        ),
        radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026,
    );
}

#[test]
fn primitive_union_annotation_does_not_warn() {
    // Guardrails 3/4 are the ∪-of-nominal family: a primitive union has no
    // nominal members and no declared-member view, so nothing fires.
    let result =
        test_support::analyze_and_get_diagnostics_la("functio f(signatus ∪ textus u) { nota u }");
    assert!(!result.iter().any(|err| !err.is_error()
        && matches!(
            err.diagnostic_id,
            Some(
                radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025
                    | radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026
            )
        )));
}

// ---------------------------------------------------------------------------
// Closed enum variant members (N0)
// ---------------------------------------------------------------------------

const CARRIER: &str = r"genus ErrorDetail {
    varia textus body
}

discretio Carrier {
    DetailCarrier { ErrorDetail detail },
    TextCarrier { textus text }
}

";

#[test]
fn enum_variant_refinement_reaches_return_funnel() {
    test_support::assert_accepts_la(&format!(
        "{CARRIER}functio probe(Carrier r) → textus {{\n    adfirma r ⊨ DetailCarrier\n    redde r.detail.body\n}}"
    ));
}

#[test]
fn enum_variant_refinement_reaches_initializer_funnel() {
    test_support::assert_accepts_la(&format!(
        "{CARRIER}functio probe(Carrier r) → textus {{\n    adfirma r ⊨ DetailCarrier\n    sit textus body ← r.detail.body\n    redde body\n}}"
    ));
}

#[test]
fn union_type_set_satisfaction_narrows_both_branches_without_dead_warning() {
    let source = r#"
typus Scalar = signatus ∪ textus

functio inline_pos(signatus ∪ textus ∪ bivalens x) → bivalens {
    si x ⊨ signatus ∪ textus {
        si x ⊨ signatus {
            sit signatus n ← x + 1
            redde n ≻ 0
        }
        sit textus s ← x
        redde s.longitudo() ≻ 0
    }
    redde x
}

functio alias_neg(signatus ∪ textus ∪ bivalens x) → bivalens {
    si x ⊭ Scalar {
        redde x
    }
    si x ⊨ signatus {
        redde x ≻ 0
    }
    sit textus s ← x
    redde s.longitudo() ≻ 0
}

functio legacy_union(signatus ∪ textus ∪ bivalens x) → bivalens {
    si x ⊨ signatus ∪ textus {
        redde falsum
    }
    redde x
}

functio partial_overlap(signatus ∪ textus ∪ bivalens x) → signatus {
    si x ⊨ signatus ∪ fractus {
        redde x + 1
    }
    si x ⊨ textus {
        redde x.longitudo()
    }
    sit bivalens b ← x
    si b {
        redde 1
    }
    redde 0
}

functio nullable_subset(signatus ∪ textus ∪ nihil x) → signatus {
    si x ⊨ signatus ∪ nihil {
        redde x vel 0
    }
    redde x.longitudo()
}
"#;
    let unit = test_support::analyze_source_la(source);
    assert!(
        unit.is_ok(),
        "union type-set narrowing must typecheck cleanly: {:?}",
        unit.diagnostics
    );
    assert!(
        !unit.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023)
        }),
        "non-empty union intersection must not emit W0041: {:?}",
        unit.diagnostics
    );
}

#[test]
fn disjoint_union_type_set_warns_w0041_rendering_union_instead_of_any() {
    let unit = test_support::analyze_source_la(
        r"
functio probe(signatus ∪ textus x) → bivalens {
    redde x ⊨ fractus ∪ bivalens
}
",
    );
    let warning = unit
        .diagnostics
        .iter()
        .find(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023)
        })
        .unwrap_or_else(|| panic!("expected W0041, got {:?}", unit.diagnostics));
    let tested = warning
        .args
        .iter()
        .find(|arg| arg.name == "type")
        .map(|arg| arg.value.as_str())
        .unwrap_or("");
    assert!(
        tested.contains('∪') && tested.contains("fractus") && tested.contains("bivalens"),
        "expected W0041 type arg to render the tested union rather than `ignotum`/`any`, got `{tested}`"
    );
}

#[test]
fn narrowed_union_with_aliases_uses_canonical_union_member_sort_order() {
    let source = r#"
typus IntAlias = signatus
typus TextAlias = textus

functio check(IntAlias ∪ TextAlias ∪ bivalens x) → bivalens {
    si x ⊭ bivalens {
        sit signatus ∪ textus narrowed ← x
        redde narrowed ⊨ signatus
    }
    redde x
}
"#;
    let unit = test_support::analyze_source_la(source);
    assert!(
        unit.is_ok(),
        "narrowed aliased union must match canonical union order: {:?}",
        unit.diagnostics
    );
}
