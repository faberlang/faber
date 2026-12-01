//! Locale pack schema assertions live apart from catalog-identity coverage.

use super::{LocalePack, known_diagnostic_codes, latin_locale_pack};
use std::collections::BTreeSet;

const CODEGEN_DIAGNOSTIC_CODE: &str = "CODEGEN001";

#[test]
fn constructor_intrinsic_locale_rows_are_separate_from_value_methods() {
    use radix_intrinsics::IntrinsicReceiver;

    for (source, spelling) in [
        (include_str!("../../../locale/en/pack.toml"), "prefill"),
        (include_str!("../../../locale/la/pack.toml"), "praeimple"),
    ] {
        let pack = LocalePack::from_toml_str(source).expect("valid locale pack");
        assert_eq!(pack.intrinsic_surface("praeimple"), spelling);
        assert_eq!(
            pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, spelling),
            Some("praeimple")
        );
        assert_eq!(
            pack.constructor_intrinsic_canonical(IntrinsicReceiver::Tensor, spelling),
            None
        );
        assert_eq!(
            pack.intrinsic_canonical(IntrinsicReceiver::List, spelling),
            None
        );
    }
}

#[test]
fn constructor_intrinsic_lookup_obeys_locale_and_receiver() {
    use super::lookup_localized_constructor_intrinsic as lookup;
    use radix_intrinsics::IntrinsicReceiver::{List, Tensor};

    let en = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let la = LocalePack::from_toml_str(include_str!("../../../locale/la/pack.toml")).unwrap();
    let canonical =
        |pack, receiver, spelling| lookup(pack, receiver, spelling).map(|row| row.faber_name);
    assert_eq!(canonical(Some(&en), List, "prefill"), Some("praeimple"));
    assert_eq!(canonical(Some(&en), List, "praeimple"), None);
    assert_eq!(canonical(Some(&la), List, "praeimple"), Some("praeimple"));
    assert_eq!(canonical(None, List, "praeimple"), Some("praeimple"));
    assert_eq!(canonical(Some(&la), List, "prefill"), None);
    assert_eq!(canonical(Some(&en), Tensor, "prefill"), None);
    assert_eq!(canonical(Some(&en), List, "append"), None);
    let untranslated = LocalePack::from_toml_str(
        r#"
[pack]
id = "test"
[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .unwrap();
    assert_eq!(canonical(Some(&untranslated), List, "praeimple"), None);
    assert_eq!(canonical(Some(&untranslated), List, "prefill"), None);
}

#[test]
fn constructor_intrinsic_locale_aliases_are_family_scoped() {
    use radix_intrinsics::IntrinsicReceiver;

    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "test"
[intrinsics]
praeimple = { canonical = "prefill", aliases = ["fill"] }
[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("constructor row is recognized");
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "fill"),
        Some("praeimple")
    );
    assert_eq!(
        super::lookup_localized_constructor_intrinsic(Some(&pack), IntrinsicReceiver::List, "fill")
            .map(|row| row.faber_name),
        Some("praeimple")
    );
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "praeimple"),
        None
    );
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "append"),
        None
    );
}

#[test]
fn latin_scaffold_includes_uncatalogued_codegen_envelope() {
    let pack = latin_locale_pack();
    let codegen = &pack.diagnostics[CODEGEN_DIAGNOSTIC_CODE];

    let mut expected_codes = known_diagnostic_codes();
    assert!(expected_codes.insert(CODEGEN_DIAGNOSTIC_CODE.to_string()));
    let scaffold_codes = pack.diagnostics.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(scaffold_codes, expected_codes);
    assert_eq!(codegen.message, "CODEGEN001");
    assert!(codegen.help.is_none());
    assert!(codegen.issues.is_empty());
}

#[test]
fn issue_only_diagnostic_parent_needs_no_message() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.CODEGEN001.issues.c_constant_initialization_cycle]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("an issue-only diagnostic family is a valid reader pack");

    let codegen = &pack.diagnostics["CODEGEN001"];
    assert!(codegen.message.is_empty());
    assert_eq!(
        codegen.issues["c_constant_initialization_cycle"].message,
        "initialization cycle: {cycle}"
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
    let unknown = interner.intern("unknown");
    let parameter = interner.intern("V");
    let resolve = |pack, binding, slot| specialized_operator_policy(pack, &interner, binding, slot);
    assert_eq!(
        resolve(&en, Policy(sum), Slot::ReductionOrScan),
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
