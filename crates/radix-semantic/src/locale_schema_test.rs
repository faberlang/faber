//! Locale pack schema assertions live apart from catalog-identity coverage.

use super::{LocalePack, latin_locale_pack};
use std::collections::BTreeSet;

#[test]
fn latin_scaffold_includes_uncatalogued_codegen_envelope() {
    let pack = latin_locale_pack();
    let codegen_code = radix_diagnostics::DiagnosticId::CodegenSourceReemissionFailed.code();
    let codegen = &pack.diagnostics[codegen_code];

    let mut expected_codes: BTreeSet<String> = radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .map(|entry| entry.code.to_owned())
        .collect();
    expected_codes.extend(
        radix_runtime_contract::fault_codes::FAULT_CODES
            .iter()
            .map(|fault| fault.code.to_owned()),
    );
    let scaffold_codes = pack.diagnostics.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(scaffold_codes, expected_codes);
    assert_eq!(codegen.message, codegen_code);
    assert!(codegen.help.is_none());
}

#[test]
fn flat_diagnostic_row_loads_and_rejects_nested_issues_table() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.E0003]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("flat diagnostic row is valid in a reader pack");

    assert_eq!(
        pack.diagnostics["E0003"].message,
        "initialization cycle: {cycle}"
    );

    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.E0002.issues.c_constant_initialization_cycle]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("nested .issues tables must be rejected");
    match err {
        super::LocalePackLoadError::Toml(parse_err) => {
            assert!(
                parse_err.to_string().contains("unknown field `issues`"),
                "expected unknown field `issues` parse error, got: {parse_err}"
            );
        }
        other => panic!("expected TOML parse error rejecting nested `issues`, got: {other:?}"),
    }
}

/// A symbolic spec code is a catalog identity, not a pack row key: rows must key
/// by flat `[EWI]nnnn` (or a runtime fault code). Pinning both sides of that
/// seam, because the corpus deprecated-spelling packs carried a `LOCALE005`
/// row from before the flat-code flip and failed to load (`UnknownDiagnosticCode`,
/// exit 78) until they were rekeyed to `I0008`.
#[test]
fn flat_diagnostic_row_rejects_symbolic_spec_codes() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.LOCALE005]
message = "deprecated {kind} spelling '{alias}'"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("symbolic spec codes are not pack row keys");
    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    assert!(
        issues.contains(&super::LocalePackIssue::UnknownDiagnosticCode {
            code: "LOCALE005".to_string()
        }),
        "expected LOCALE005 to be an unknown pack row code, got: {issues:?}"
    );

    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.I0008]
message = "deprecated {kind} spelling '{alias}'"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("the flat code for the same diagnostic loads");
    assert_eq!(
        pack.diagnostics["I0008"].message,
        "deprecated {kind} spelling '{alias}'"
    );
}

#[test]
fn shared_range_word_and_scan_total_spelling_load_together() {
    // `exclusive` is both the `ante` range word and the `scan_exclusive`
    // total mode; `inclusive` is likewise `usque` and `scan_inclusive`.
    LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["la"]

[keywords]
ante = "exclusive"
scan_exclusive = "exclusive"
usque = "inclusive"
scan_inclusive = "inclusive"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("a range word may repeat the scan-total spelling exactly");
}

#[test]
fn shared_range_word_exception_requires_equal_canonicals() {
    // The scan row may repeat the range word only when it is the same
    // spelling; an alias that repeats the range word is still a duplicate.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["la"]

[keywords]
ante = "exclusive"
scan_exclusive = { canonical = "other", aliases = ["exclusive"] }

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("an unequal canonical does not sanction the duplicate");

    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    assert!(
        issues.contains(&super::LocalePackIssue::DuplicateSpelling {
            spelling: "exclusive".to_string()
        }),
        "expected DuplicateSpelling for 'exclusive' in issues: {issues:?}"
    );
}

#[test]
fn embedded_locale_registry_matches_workspace_pack_dirs() {
    let registry = super::load_locale_registry_from_str(super::EMBEDDED_LOCALE_REGISTRY_TOML)
        .expect("embedded locale/registry.toml must parse and validate");
    assert_eq!(registry, *super::installed_locale_registry());

    let locale_root = super::workspace_locale_root();
    let mut disk_ids: Vec<String> = std::fs::read_dir(&locale_root)
        .expect("read workspace locale root")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.join("pack.toml").is_file() {
                path.file_name()?.to_str().map(str::to_owned)
            } else {
                None
            }
        })
        .collect();
    disk_ids.sort();

    let mut reg_ids: Vec<String> = registry.all_ids().into_iter().map(str::to_owned).collect();
    reg_ids.sort();
    assert_eq!(
        reg_ids, disk_ids,
        "locale/registry.toml must match every locale/<id>/pack.toml directory on disk"
    );
    assert!(registry.all_ids().contains(&"en"));
    assert!(registry.all_ids().contains(&"la"));
    assert!(!registry.translated_ids().contains(&"en"));
    assert!(!registry.translated_ids().contains(&"la"));
    assert_eq!(
        &registry.detectable_ids()[..2],
        &["en", "la"],
        "core locales come first in detectable_ids"
    );
}

#[test]
fn locale_registry_rejects_duplicate_and_empty_ids() {
    let dup = r#"
schema_version = 1
[[locales]]
id = "en"
role = "core"
detectable = true
render_ebnf = false
[[locales]]
id = "en"
role = "core"
detectable = true
render_ebnf = false
"#;
    assert!(super::load_locale_registry_from_str(dup).is_err());

    let bad_version = r#"
schema_version = 99
[[locales]]
id = "en"
role = "core"
detectable = true
render_ebnf = false
"#;
    assert!(super::load_locale_registry_from_str(bad_version).is_err());
}

#[test]
fn specialized_conversion_policy_words_resolve_in_the_reader_locale() {
    use super::conversion_policy_word;
    use radix_syntax::ConversionPolicy as Policy;

    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    for (word, policy) in [
        ("le", Policy::Le),
        ("be", Policy::Be),
        ("hex", Policy::Hex),
        ("bin", Policy::Bin),
        ("oct", Policy::Oct),
        ("code", Policy::Code),
        ("floor", Policy::Floor),
        ("ceil", Policy::Ceil),
        ("trunc", Policy::Trunc),
        ("half_even", Policy::HalfEven),
    ] {
        assert_eq!(conversion_policy_word(&en, word), Some(policy));
        assert_eq!(conversion_policy_word(&la, word), Some(policy));
    }
    for pack in [&en, &la] {
        for word in ["unknown", "Bits", "∑", "Floor"] {
            assert_eq!(conversion_policy_word(pack, word), None, "{word}");
        }
    }
    assert_eq!(conversion_policy_word(&en, "sum"), None);
    assert_eq!(conversion_policy_word(&la, "summa"), None);

    // A pack can spell a conversion keyword differently from its registry key.
    let localized = include_str!("../../../locale/en/pack.toml").replacen(
        "floor = \"floor\"\nceil =",
        "floor = \"downward\"\nceil =",
        1,
    );
    let localized = LocalePack::from_toml_str(&localized).unwrap();
    assert_eq!(
        conversion_policy_word(&localized, "downward"),
        Some(Policy::Floor)
    );
    assert_eq!(conversion_policy_word(&localized, "floor"), None);
}

#[test]
fn specialized_policy_words_resolve_in_the_reader_locale() {
    use super::{reduction_policy_word, sort_policy_word};
    use radix_hir::{HirReductionOp as Op, HirSortDirection as Direction};

    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    for (english, latin, op) in [
        ("sum", "summa", Op::Sum),
        ("product", "factum", Op::Product),
        ("max", "maxima", Op::Max),
        ("min", "minima", Op::Min),
        ("argmax", "argmaxima", Op::ArgMax),
        ("argmin", "argminima", Op::ArgMin),
        ("all", "omnia", Op::All),
        ("any", "quilibet", Op::Any),
        ("count", "numeratio", Op::Count),
        ("first", "prima", Op::First),
    ] {
        assert_eq!(reduction_policy_word(&en, english), Some(op));
        assert_eq!(reduction_policy_word(&la, latin), Some(op));
    }
    for (english, latin, direction) in [
        ("asc", "ascendens", Direction::Ascending),
        ("desc", "descendens", Direction::Descending),
    ] {
        assert_eq!(sort_policy_word(&en, english), Some(direction));
        assert_eq!(sort_policy_word(&la, latin), Some(direction));
    }
    assert_eq!(reduction_policy_word(&en, "summa"), None);
    assert_eq!(reduction_policy_word(&la, "sum"), None);
    assert_eq!(reduction_policy_word(&en, "asc"), None);
    assert_eq!(sort_policy_word(&en, "sum"), None);
    assert_eq!(sort_policy_word(&en, "ascendens"), None);
    assert_eq!(reduction_policy_word(&en, "∑"), None);
    assert_eq!(sort_policy_word(&en, "unknown"), None);
}

#[test]
fn specialized_operator_binding_respects_slot_and_reader_locale() {
    use super::{
        OperatorPolicySlot as Slot, SpecializedOperatorPolicy as Resolved,
        SpecializedPolicyLookup as Lookup, specialized_operator_policy,
    };
    use radix_hir::{HirReductionOp, HirSortDirection};
    use radix_types::GenericPolicyArg::{Infer, Param, Policy};

    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    let mut interner = radix_lexer::Interner::new();
    let sum = interner.intern("sum");
    let summa = interner.intern("summa");
    let asc = interner.intern("asc");
    let canonical_asc = interner.intern("ascendens");
    let canonical_desc = interner.intern("descendens");
    let unknown = interner.intern("unknown");
    let parameter = interner.intern("V");
    let resolve = |pack, binding, slot| specialized_operator_policy(pack, &interner, binding, slot);
    assert_eq!(
        resolve(&en, Policy(sum), Slot::ReductionOrScan),
        Lookup::Resolved(Resolved::Reduction(HirReductionOp::Sum))
    );
    assert_eq!(
        resolve(&en, Policy(summa), Slot::ReductionOrScan),
        Lookup::Resolved(Resolved::Reduction(HirReductionOp::Sum))
    );
    assert_eq!(
        resolve(&la, Policy(summa), Slot::ReductionOrScan),
        Lookup::Resolved(Resolved::Reduction(HirReductionOp::Sum))
    );
    assert_eq!(
        resolve(&en, Policy(asc), Slot::Sort),
        Lookup::Resolved(Resolved::Sort(HirSortDirection::Ascending))
    );
    assert_eq!(
        resolve(&en, Policy(canonical_asc), Slot::Sort),
        Lookup::Resolved(Resolved::Sort(HirSortDirection::Ascending))
    );
    assert_eq!(
        resolve(&en, Policy(canonical_desc), Slot::Sort),
        Lookup::Resolved(Resolved::Sort(HirSortDirection::Descending))
    );
    assert_eq!(
        resolve(&en, Policy(summa), Slot::Sort),
        Lookup::IncompatibleWord
    );
    assert_eq!(
        resolve(&en, Policy(sum), Slot::Sort),
        Lookup::IncompatibleWord
    );
    assert_eq!(
        resolve(&en, Policy(asc), Slot::ReductionOrScan),
        Lookup::IncompatibleWord
    );
    assert_eq!(
        resolve(&la, Policy(sum), Slot::ReductionOrScan),
        Lookup::IncompatibleWord
    );
    assert_eq!(
        resolve(&en, Policy(unknown), Slot::Sort),
        Lookup::IncompatibleWord
    );
    assert_eq!(
        resolve(&en, Param(parameter), Slot::ReductionOrScan),
        Lookup::Unresolved
    );
    assert_eq!(
        resolve(
            &en,
            Infer(radix_types::policy_inference::PolicyVar::from_index(0)),
            Slot::Sort
        ),
        Lookup::Unresolved
    );
}

#[test]
fn specialized_conversion_binding_distinguishes_unresolved_and_wrong_slot() {
    use super::{SpecializedPolicyLookup as Lookup, specialized_conversion_policy};
    use radix_syntax::ConversionPolicy;
    use radix_types::GenericPolicyArg::{Param, Policy};

    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    let mut interner = radix_lexer::Interner::new();
    let floor = interner.intern("floor");
    let sum = interner.intern("sum");
    let unknown = interner.intern("unknown");
    let parameter = interner.intern("V");
    let resolve = |pack, binding| specialized_conversion_policy(pack, &interner, binding);
    assert_eq!(
        resolve(&en, Policy(floor)),
        Lookup::Resolved(ConversionPolicy::Floor)
    );
    assert_eq!(
        resolve(&la, Policy(floor)),
        Lookup::Resolved(ConversionPolicy::Floor)
    );
    assert_eq!(resolve(&en, Policy(sum)), Lookup::IncompatibleWord);
    assert_eq!(resolve(&en, Policy(unknown)), Lookup::IncompatibleWord);
    assert_eq!(resolve(&en, Param(parameter)), Lookup::Unresolved);
}

#[test]
fn schema_v2_parses_deprecated_tables_non_ascii_nfkc_library_members_and_image_roundtrip() {
    use super::{
        DeprecatedLibraryMemberMatch, DeprecatedSpellingMatch, LOCALE_PACK_IMAGE_VERSION,
        LOCALE_PACK_SCHEMA_VERSION, LocalePack,
    };
    use crate::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
    use radix_diagnostics::Edition;
    use radix_intrinsics::IntrinsicReceiver;

    assert_eq!(LOCALE_PACK_SCHEMA_VERSION, 2);
    assert_eq!(LOCALE_PACK_IMAGE_VERSION, 4);

    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
schema_version = 2

[keywords]
functio = "fn"
gregatim = "batch"
itera = "for"
dum = "while"
fac = "do"
apud = "at"
perge = "continue"
rumpe = "break"

[types]
textus = "text"

[intrinsics]
continet = "contains"

[deprecated.hyginus.keywords]
all = "gregatim"
"旧词" = "gregatim"

[deprecated.keywords]
each = "itera"

[deprecated.hyginus.types]
str = "textus"

[deprecated.hyginus.intrinsics]
has = "continet"

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "digest"

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "old_digest"
retired = "hyginus"

[[library_members]]
provider = "norma"
module_path = ["sink"]
owner = "Sink"
kind = "method"
canonical = "flush"
surface = "flush"

[[library_members]]
provider = "norma"
module_path = ["sink"]
owner = "Sink"
kind = "method"
canonical = "flush"
surface = "old_flush"
deprecated = true

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("valid schema v2 pack");

    assert_eq!(
        pack.deprecated_keyword("all"),
        Some(DeprecatedSpellingMatch {
            alias: "all",
            key: "gregatim",
            replacement: "batch",
            retired: Some(Edition::Hyginus),
        })
    );
    assert_eq!(
        pack.deprecated_keyword("旧词"),
        Some(DeprecatedSpellingMatch {
            alias: "旧词",
            key: "gregatim",
            replacement: "batch",
            retired: Some(Edition::Hyginus),
        })
    );
    assert_eq!(
        pack.deprecated_keyword("each"),
        Some(DeprecatedSpellingMatch {
            alias: "each",
            key: "itera",
            replacement: "for",
            retired: None,
        })
    );
    assert_eq!(
        pack.deprecated_type("str"),
        Some(DeprecatedSpellingMatch {
            alias: "str",
            key: "textus",
            replacement: "text",
            retired: Some(Edition::Hyginus),
        })
    );
    assert_eq!(
        pack.deprecated_intrinsic(IntrinsicReceiver::List, "has"),
        Some(DeprecatedSpellingMatch {
            alias: "has",
            key: "continet",
            replacement: "contains",
            retired: Some(Edition::Hyginus),
        })
    );
    let crypto_id = InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["crypto".to_owned()],
    };
    assert_eq!(
        pack.deprecated_library_member(
            &crypto_id,
            None,
            InterfaceMemberKind::Function,
            "old_digest",
        ),
        Some(DeprecatedLibraryMemberMatch {
            alias: "old_digest",
            canonical: "digest",
            replacement: "digest",
            retired: Some(Edition::Hyginus),
        })
    );
    let sink_id = InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["sink".to_owned()],
    };
    assert_eq!(
        pack.deprecated_library_member(
            &sink_id,
            Some("Sink"),
            InterfaceMemberKind::Method,
            "old_flush",
        ),
        Some(DeprecatedLibraryMemberMatch {
            alias: "old_flush",
            canonical: "flush",
            replacement: "flush",
            retired: None,
        })
    );

    // Postcard image roundtrip preserves deprecated rows and lookup caches.
    let bytes = postcard::to_allocvec(&pack.to_image()).expect("encode schema v2 image");
    let decoded = LocalePack::from_postcard(&bytes).expect("decode schema v2 image");
    assert_eq!(decoded, pack);
    assert_eq!(
        decoded.deprecated_keyword("旧词"),
        pack.deprecated_keyword("旧词")
    );
    assert_eq!(
        decoded.deprecated_intrinsic(IntrinsicReceiver::List, "has"),
        pack.deprecated_intrinsic(IntrinsicReceiver::List, "has")
    );
    assert_eq!(
        decoded.deprecated_library_member(
            &crypto_id,
            None,
            InterfaceMemberKind::Function,
            "old_digest",
        ),
        pack.deprecated_library_member(
            &crypto_id,
            None,
            InterfaceMemberKind::Function,
            "old_digest",
        )
    );
}

#[test]
fn schema_v2_validation_rejects_collisions_unknown_keys_and_unknown_editions() {
    use super::{LocalePack, LocalePackIssue, LocalePackLoadError};

    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-bad"
schema_version = 2

[keywords]
functio = "fn"
gregatim = "batch"

[types]
textus = "text"

[intrinsics]
continet = "contains"

[deprecated.unknown_edition.keywords]
old_kw = "gregatim"

[deprecated.hyginus.keywords]
batch = "gregatim"
bad_kw = "no_such_keyword"

[deprecated.hyginus.types]
text = "textus"
bad_ty = "no_such_type"

[deprecated.hyginus.intrinsics]
contains = "continet"
bad_in = "no_such_intrinsic"

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "digest"

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "digest"
deprecated = true

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "legacy_digest"
retired = "bogus_edition"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("invalid deprecated declarations must fail closed");

    let LocalePackLoadError::Validation(issues) = err else {
        panic!("expected Validation error, got {err:?}");
    };
    assert!(issues.contains(&LocalePackIssue::UnknownDeprecatedEdition {
        edition: "unknown_edition".to_owned(),
    }));
    assert!(issues.contains(&LocalePackIssue::UnknownDeprecatedEdition {
        edition: "bogus_edition".to_owned(),
    }));
    assert!(
        issues.contains(&LocalePackIssue::DeprecatedAliasCollidesWithActive {
            section: "keywords",
            alias: "batch".to_owned(),
        })
    );
    assert!(issues.contains(&LocalePackIssue::UnknownKeyword {
        key: "no_such_keyword".to_owned(),
    }));
    assert!(
        issues.contains(&LocalePackIssue::DeprecatedAliasCollidesWithActive {
            section: "types",
            alias: "text".to_owned(),
        })
    );
    assert!(issues.contains(&LocalePackIssue::UnknownType {
        key: "no_such_type".to_owned(),
    }));
    assert!(
        issues.contains(&LocalePackIssue::DeprecatedAliasCollidesWithActive {
            section: "intrinsics",
            alias: "contains".to_owned(),
        })
    );
    assert!(issues.contains(&LocalePackIssue::UnknownIntrinsic {
        key: "no_such_intrinsic".to_owned(),
    }));
    assert!(issues.iter().any(|issue| matches!(
        issue,
        LocalePackIssue::DeprecatedLibraryMemberCollidesWithActive { surface, .. } if surface == "digest"
    )));
}

#[test]
fn schema_v2_inheritance_and_library_fragment_merge_preserve_deprecated_spellings() {
    use super::{LocalePack, merge_inherited_pack};
    use crate::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
    use radix_diagnostics::Edition;

    let parent = LocalePack::from_toml_str(
        r#"
[pack]
id = "parent"
schema_version = 2

[keywords]
gregatim = "batch"

[deprecated.hyginus.keywords]
all = "gregatim"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("parent");
    let child = LocalePack::from_toml_str(
        r#"
[pack]
id = "child"
schema_version = 2
inherits = "parent"

[keywords]
gregatim = "group_batch"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("child");
    let mut merged = merge_inherited_pack(parent, child);
    let kw = merged
        .deprecated_keyword("all")
        .expect("inherited deprecated keyword");
    assert_eq!(kw.key, "gregatim");
    assert_eq!(kw.replacement, "group_batch");
    assert_eq!(kw.retired, Some(Edition::Hyginus));

    let fragment = LocalePack::from_toml_str(
        r#"
[pack]
id = "child"
schema_version = 2

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "hash_digest"

[[library_members]]
provider = "norma"
module_path = ["crypto"]
kind = "function"
canonical = "digest"
surface = "old_hash"
retired = "hyginus"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("fragment");
    merged.merge_library_members_from(&fragment);

    let crypto_id = InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["crypto".to_owned()],
    };
    let member = merged
        .deprecated_library_member(&crypto_id, None, InterfaceMemberKind::Function, "old_hash")
        .expect("merged deprecated library member");
    assert_eq!(member.replacement, "hash_digest");
    assert_eq!(member.retired, Some(Edition::Hyginus));
}

#[test]
fn installed_annotation_record_keys_and_foreign_surface_table_agree() {
    use radix_lexer::{FOREIGN_ANNOTATION_FIELD_SURFACES, KeywordId};
    let root = super::workspace_locale_root();
    let mut actual = BTreeSet::new();
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path().join("pack.toml");
        if !path.is_file() {
            continue;
        }
        let pack = LocalePack::from_toml_path(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        for id in [
            KeywordId::Binding,
            KeywordId::Param,
            KeywordId::Allowed,
            KeywordId::Methodus,
            KeywordId::Template,
            KeywordId::Route,
            KeywordId::Role,
            KeywordId::Tier,
            KeywordId::Since,
            KeywordId::Note,
            KeywordId::Replace,
            KeywordId::Retired,
            KeywordId::Ratio,
        ] {
            let key = id.canonical_key();
            assert_eq!(
                pack.keywords
                    .get(key)
                    .unwrap_or_else(|| panic!("{}: {key}", path.display()))
                    .canonical,
                key
            );
            assert_eq!(pack.keyword_latin_key(key), Some(key));
        }
        for id in [
            KeywordId::Nomen,
            KeywordId::Typus,
            KeywordId::Brevis,
            KeywordId::Longum,
            KeywordId::Descriptio,
            KeywordId::Ubique,
            KeywordId::Vel,
            KeywordId::Ceteri,
            KeywordId::Lane,
        ] {
            let key = id.canonical_key();
            if let Some(row) = pack.keywords.get(key)
                && row.canonical != key
            {
                actual.insert((row.canonical.clone(), key));
            }
        }
    }
    let expected = FOREIGN_ANNOTATION_FIELD_SURFACES
        .iter()
        .map(|(surface, id)| ((*surface).to_owned(), id.canonical_key()))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn record_type_placeholder_survives_annotation_key_collision() {
    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    assert_eq!(
        en.template_placeholder_spelling("ratio").as_deref(),
        Some("record")
    );
    assert_eq!(
        la.template_placeholder_spelling("ratio").as_deref(),
        Some("ratio")
    );
    assert_eq!(
        en.contextual_keyword_surface(radix_lexer::KeywordId::Ratio.canonical_key()),
        "ratio"
    );
}

#[test]
fn dot4_diagnostic_and_neighbor_have_localized_messages_and_help() {
    let code = radix_diagnostics::DiagnosticId::Dot4OperandsUnsupported.code();
    assert_eq!(code, "E1836");
    for source in [
        include_str!("../../../locale/en/pack.toml"),
        include_str!("../../../locale/la/pack.toml"),
    ] {
        let pack = LocalePack::from_toml_str(source).expect("valid locale pack");
        for key in [code, "E1835"] {
            let template = &pack.diagnostics[key];
            assert!(!template.message.is_empty());
            assert!(template.help.as_ref().is_some_and(|help| !help.is_empty()));
        }
    }
}

#[test]
fn text_find_spelling_resolves_by_receiver_in_every_installed_pack() {
    use radix_intrinsics::IntrinsicReceiver;
    for locale in super::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(super::workspace_locale_pack_path(locale)).unwrap();
        let text_surface = pack
            .intrinsics
            .get("reperi")
            .expect("text search spelling")
            .canonical
            .as_str();
        assert_eq!(
            pack.intrinsic_canonical(IntrinsicReceiver::String, text_surface),
            Some("reperi"),
            "{locale}"
        );
        if locale != "la" {
            assert_eq!(
                pack.intrinsic_canonical(IntrinsicReceiver::List, text_surface),
                Some("reperta"),
                "{locale}"
            );
            assert_eq!(
                pack.intrinsic_canonical(IntrinsicReceiver::Regex, text_surface),
                Some("inventa"),
                "{locale}"
            );
        }
    }
}

#[test]
fn duplicate_spelling_validation_separates_keyword_and_type_sections() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["la"]

[keywords]
ante = { canonical = "shared", aliases = ["twice"] }
usque = { canonical = "other", aliases = ["twice"] }

[types]
numerus = "shared"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("duplicate aliases in a section are rejected");
    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    let duplicates: Vec<_> = issues
        .iter()
        .filter_map(|issue| match issue {
            super::LocalePackIssue::DuplicateSpelling { spelling } => Some(spelling.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(duplicates, ["twice"]);
}

#[test]
fn three_shape_wrong_context_diagnostic_has_localized_rows() {
    use radix_parser::ParseErrorKind;
    let kind = ParseErrorKind::ThereforeWrongContext;
    assert_eq!(
        crate::catalog_syntax::parse_spec(kind.clone()).code,
        "PARSE026"
    );
    assert_eq!(
        crate::catalog_syntax::parse_message(kind.clone(), &[]).as_deref(),
        Some("∴ is not allowed in this position")
    );
    assert_eq!(
        crate::catalog_syntax::parse_help(kind, &[]).as_deref(),
        Some("use '∴' only at a compact expression body joint")
    );
    for locale in super::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(super::workspace_locale_pack_path(locale)).unwrap();
        let row = &pack.diagnostics["E0374"];
        assert!(row.message.contains('∴'), "{locale}");
        assert!(
            row.help.as_ref().is_some_and(|help| help.contains('∴')),
            "{locale}"
        );
        assert!(!row.message.contains("{clausura}"), "{locale}");
    }
}

#[test]
fn no_test_cases_diagnostic_renders_in_every_installed_pack() {
    let diagnostic = radix_diagnostics::Diagnostic::from_id(
        radix_diagnostics::DiagnosticId::NoTestCasesDiscovered,
        "no test cases discovered",
    )
    .with_arg("case", "test")
    .with_arg("test", "test")
    .with_arg("assertion", "assert")
    .with_arg("discovery", "src/*.proba");
    for locale in super::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(super::workspace_locale_pack_path(locale)).unwrap();
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.unwrap();
        assert_eq!(help.lines().count(), 2, "{locale}: {help}");
        assert!(help.contains("{ assert ... }"), "{locale}: {help}");
        assert!(help.contains("src/*.proba"), "{locale}: {help}");
        assert!(!rendered.message.is_empty());
        if locale == "en" {
            assert_eq!(rendered.message, "no test cases discovered");
        }
    }
}
