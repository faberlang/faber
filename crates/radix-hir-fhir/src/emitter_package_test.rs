use crate::emitter_package::EmitterPackage;
use serde_json::{Value, json};

fn valid() -> Value {
    json!({"version":1,"manifest":null,"entry":"src/main.fab","device":null,
    "modules":[
        {"source":"src/main.fab","segments":["main"],"document":"module-0.fab",
         "imports":[{"binding":"helper","source":"src/helper.fab"}],
         "providers":[{"binding":"io","selective":false,"provider":"norma","module":["io"],"visibility":"public"}]},
        {"source":"src/helper.fab","segments":["helper"],"document":"module-1.fab","imports":[],"providers":[]}
    ]})
}

fn check(value: Value) -> Result<(), String> {
    serde_json::from_value::<EmitterPackage>(value)
        .unwrap()
        .validate()
}

#[test]
fn emitter_package_validates_identities_and_links() {
    assert!(check(valid()).is_ok());
    for field in ["manifest", "entry", "device"] {
        let mut missing = valid();
        missing.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<EmitterPackage>(missing).is_err(),
            "missing {field}"
        );
    }
    let mut transitive = valid();
    let mut provider = transitive["modules"][0]["providers"][0].clone();
    provider["module"] = json!(["other"]);
    transitive["modules"][0]["providers"]
        .as_array_mut()
        .unwrap()
        .push(provider);
    assert!(check(transitive).is_ok());
    let mut root = valid();
    root["modules"][1]["segments"] = json!([]);
    assert!(check(root).is_ok());
    let mut library = valid();
    library["entry"] = Value::Null;
    assert!(check(library).is_ok());
    for bad in [
        "../outside",
        "/absolute",
        "//server/share",
        "///leading",
        "a/",
        "a/../b",
        "a//b",
        "a/./b",
        "a\\b",
        "C:/foo",
        "a\0b",
        "",
    ] {
        for field in ["source", "document"] {
            let mut value = valid();
            value["modules"][0][field] = json!(bad);
            assert!(check(value).is_err(), "accepted {field} {bad:?}");
        }
        let mut value = valid();
        value["device"] = json!(bad);
        assert!(check(value).is_err(), "accepted device {bad:?}");
    }
    for (field, replacement) in [
        ("source", json!("src/helper.fab")),
        ("segments", json!(["helper"])),
        ("document", json!("module-1.fab")),
    ] {
        let mut value = valid();
        value["modules"][0][field] = replacement;
        assert!(check(value).is_err(), "duplicate {field}");
    }
    let mut value = valid();
    value["modules"][0]["imports"][0]["source"] = json!("src/missing.fab");
    assert!(check(value).is_err());
    let mut value = valid();
    value["entry"] = json!("src/missing.fab");
    assert!(check(value).is_err());
    let mut value = valid();
    value["modules"][0]["providers"][0]["visibility"] = json!("unknown");
    assert!(check(value).is_err());
    let mut value = valid();
    value["device"] = json!("module-1.fab");
    assert!(check(value).is_err());
}

#[test]
fn emitter_package_loads_each_hir_document_and_rejects_bad_sections() {
    let package: EmitterPackage = serde_json::from_value(valid()).unwrap();
    let document = |source: &str| {
        let mut artifact = crate::test_support::text_stub_artifact();
        artifact.source_identity.relative_path = source.to_owned();
        format!(
            "+++ toml\n\n+++ sexp hir\n{}\n+++ sexp mir\nignored\n",
            crate::encode_sexp(&artifact).unwrap()
        )
    };
    let load = |name: &str| {
        Ok(document(if name == "module-0.fab" {
            "src/main.fab"
        } else {
            "src/helper.fab"
        }))
    };
    let units = crate::emitter_package::load_units(&package, load).unwrap();
    assert_eq!(units.len(), 2);
    assert_eq!(
        units[1].artifact.source_identity.relative_path,
        "src/helper.fab"
    );
    // Source identity paths are not module identities.
    assert!(crate::emitter_package::load_units(&package, |_| Ok(document("main.fab"))).is_ok());
    assert!(
        crate::emitter_package::load_units(&package, |_| {
            let doc = document("main.fab");
            Ok(doc.replacen(
                "+++ sexp hir\n",
                "+++ sexp hir sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
                1,
            ))
        })
        .is_ok()
    );
    assert!(crate::emitter_package::load_units(&package, |_| Ok("+++ toml\n".into())).is_err());
    assert!(
        crate::emitter_package::load_units(&package, |_| Ok(format!(
            "{}\n+++ sexp hir\n()\n",
            document("src/main.fab")
        )))
        .is_err()
    );
}

#[test]
fn emitter_package_retains_provider_carriage_and_unit_local_call_ids() {
    use crate::{ProviderCarriageEntryWire, ProviderUnitWire};
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement,
        HirStatementKind,
    };
    use std::collections::BTreeMap;
    let package: EmitterPackage = serde_json::from_value(valid()).unwrap();
    let mut artifact = crate::test_support::text_stub_artifact();
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    function.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Default::default(),
            }),
            span: Default::default(),
        }],
        None,
        Default::default(),
    ));
    artifact
        .resolved_generic_calls
        .push(radix_types::ResolvedGenericCall {
            call_span: Default::default(),
            call_id: Some(HirId(3)),
            callee: None,
            bindings: vec![],
        });
    let provider = ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: artifact.authored_wide_int.clone(),
        resolved_generic_calls: artifact.resolved_generic_calls.clone(),
        conversion_policy_verdicts: artifact.conversion_policy_verdicts.clone(),
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: artifact.radix_lanes.clone(),
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
        local_constant_facts: Vec::new(),
    };
    artifact.provider_units.insert(
        "norma:io".into(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let mut failed = artifact.clone();
    failed.provider_units.insert(
        "missing".into(),
        ProviderCarriageEntryWire::Failed {
            message: "unavailable".into(),
        },
    );
    let failed_document = format!("+++ sexp hir\n{}", crate::encode_sexp(&failed).unwrap());
    assert!(
        crate::emitter_package::load_units(&package, |_| Ok(failed_document.clone()))
            .err()
            .unwrap()
            .contains("unavailable")
    );
    let document = format!(
        "+++ toml\n\n+++ sexp hir\n{}",
        crate::encode_sexp(&artifact).unwrap()
    );
    let units = crate::emitter_package::load_units(&package, |_| Ok(document.clone())).unwrap();
    assert_eq!(units.len(), 2);
    for unit in units {
        let row = &unit.types.resolved_generic_calls[0];
        assert_eq!(row.call_id, Some(HirId(3)));
        assert_eq!(row.call_span, Default::default());
        let crate::loaded::LoadedProviderEntry::Unit(provider) = &unit.provider_units["norma:io"]
        else {
            panic!("provider")
        };
        assert_eq!(
            provider.types.resolved_generic_calls[0].call_id,
            Some(HirId(3))
        );
    }
}

// Exercise the exact envelope strings used by the Norma corpus, before either
// consumer attempts tier-specific document decoding.
#[test]
fn norma_package_envelopes_match_rust_graph_validation() {
    let corpus = include_str!("../../../corpus/norma/ir/package/src/main.fab");
    let literal = |name: &str| -> String {
        let prefix = format!("    let string {name} ← ");
        let line = corpus
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap();
        serde_json::from_str(line).unwrap()
    };
    let prefix = literal("prefix");
    let suffix = literal("suffix");
    let a = literal("a");
    let b = literal("b");
    let parse = |wire: String| {
        serde_json::from_str::<EmitterPackage>(&wire)
            .map_err(|err| err.to_string())
            .and_then(|package| package.validate())
    };
    assert!(parse(format!("{prefix}{a}{suffix}")).is_ok());
    assert!(parse(format!("{prefix}{a},{b}{suffix}")).is_ok());
    assert!(parse(format!("{prefix}{a},{a}{suffix}")).is_err());
    assert!(parse(format!("{prefix}{b}{suffix}")).is_err());
    let dup_doc = literal("dupe_doc");
    let dup_id = literal("dupe_id");
    assert!(parse(format!("{prefix}{a},{dup_doc}{suffix}")).is_err());
    assert!(parse(format!("{prefix}{a},{dup_id}{suffix}")).is_err());

    // These cases are also exercised by Norma; both consumers see the same
    // graph bytes, including identities that defeat naive concatenation.
    for (first, second) in [("paired1", "paired2"), ("collision1", "collision2")] {
        assert!(parse(format!(
            "{{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":null,\"modules\":[{},{}]}}",
            literal(first), literal(second)
        )).is_ok(), "identity pair {first}/{second}");
    }
    for wire in [
        "{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":\"../x\",\"modules\":[]}",
        "{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":\"/absolute\",\"modules\":[]}",
        "{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":\"a/./b\",\"modules\":[]}",
        "{\"version\":1,\"entry\":null,\"device\":null,\"modules\":[]}",
    ] {
        assert!(parse(wire.into()).is_err(), "accepted {wire}");
    }
    assert!(
        parse(format!(
            "{{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":null,\"modules\":[{b}]}}"
        ))
        .is_err()
    );
    for name in ["duplicate_import", "invalid_provider"] {
        assert!(
            parse(format!("{prefix}{a},{}{suffix}", literal(name))).is_err(),
            "{name}"
        );
    }
    assert!(
        parse(format!(
            "{prefix}{a},{}{suffix}",
            literal("repeated_provider_binding")
        ))
        .is_ok()
    );

    let left = literal("left");
    let right = literal("right");
    let provider = literal("provider_mir");
    assert!(parse(format!(
        "{{\"version\":1,\"manifest\":null,\"entry\":\"left.fab\",\"device\":null,\"modules\":[{left},{right}],\"mir_providers\":[{provider}]}}"
    )).is_ok());

    // These exact document bytes are also fed through Norma's selector. Both
    // reject missing/duplicate sections; the selector intentionally accepts an
    // invalid HIR body, which the Rust tier loader must reject.
    let package: EmitterPackage = serde_json::from_str(&format!("{prefix}{a}{suffix}")).unwrap();
    for name in ["tier_missing", "tier_duplicate", "tier_invalid"] {
        let document = literal(name);
        assert!(
            crate::emitter_package::load_units(&package, |_| Ok(document.clone())).is_err(),
            "Rust HIR loader unexpectedly accepted {name}"
        );
    }
    let artifact = crate::test_support::text_stub_artifact();
    let document = format!("+++ sexp hir\n{}", crate::encode_sexp(&artifact).unwrap());
    assert!(crate::emitter_package::load_units(&package, |_| Ok(document.clone())).is_ok());

    // The Rust HIR envelope deliberately ignores the MIR extension fields.
    // Norma checks their document closure and ID shape before tier selection.
    for name in ["bad_link", "bad_id", "oversized", "bad_body"] {
        let record = literal(name);
        assert!(parse(format!(
            "{{\"version\":1,\"manifest\":null,\"entry\":null,\"device\":null,\"modules\":[{record}]}}"
        )).is_ok(), "Rust envelope unexpectedly validates {name}");
    }
}

#[test]
fn module_digest_is_optional_and_must_be_lowercase_sha256_hex() {
    let mut base = valid();
    let pkg: EmitterPackage = serde_json::from_value(base.clone()).unwrap();
    pkg.validate().unwrap();
    assert_eq!(pkg.modules[0].module_digest, None);

    let valid_digest = "a".repeat(64);
    base["modules"][0]["module_digest"] = serde_json::json!(valid_digest);
    let with_digest: EmitterPackage = serde_json::from_value(base.clone()).unwrap();
    with_digest.validate().unwrap();
    assert_eq!(
        with_digest.modules[0].module_digest.as_deref(),
        Some(valid_digest.as_str())
    );

    base["modules"][0]["module_digest"] = serde_json::Value::Null;
    let with_null: EmitterPackage = serde_json::from_value(base.clone()).unwrap();
    with_null.validate().unwrap();
    assert_eq!(with_null.modules[0].module_digest, None);

    for bad in [
        "".to_owned(),
        "a".repeat(63),
        "a".repeat(65),
        "A".repeat(64),
        format!("{}g", "0".repeat(63)),
    ] {
        base["modules"][0]["module_digest"] = serde_json::json!(bad);
        assert!(
            check(base.clone()).is_err(),
            "expected invalid module_digest `{bad}` to be rejected"
        );
    }

    base["modules"][0]["module_digest"] = serde_json::json!(123);
    assert!(serde_json::from_value::<EmitterPackage>(base).is_err());
}

#[test]
fn emitter_package_validates_test_unit_metadata() {
    let legacy: EmitterPackage = serde_json::from_value(valid()).unwrap();
    legacy.validate().unwrap();
    assert_eq!(legacy.modules[0].kind, "module");
    assert_eq!(legacy.modules[0].owner, None);
    assert_eq!(legacy.modules[0].unit_id, None);
    assert_eq!(legacy.modules[0].effective_unit_id(), "src/main.fab");

    // Valid module + paired test_section (with self-import) + standalone test_file.
    let full = json!({
        "version": 1,
        "manifest": "faber.toml",
        "entry": "src/main.fab",
        "device": null,
        "modules": [
            {
                "source": "src/main.fab",
                "segments": ["main"],
                "document": "module-0.fab",
                "imports": [],
                "providers": []
            },
            {
                "source": "src/main.__test__.fab",
                "segments": ["main", "__test__"],
                "document": "module-1.fab",
                "imports": [{"binding": "main", "source": "src/main.fab"}],
                "providers": [],
                "kind": "test_section",
                "owner": "src/main.fab",
                "unit_id": "tests/section/main"
            },
            {
                "source": "tests/math.proba",
                "segments": ["tests", "math"],
                "document": "module-2.fab",
                "imports": [{"binding": "main", "source": "src/main.fab"}],
                "providers": [],
                "kind": "test_file",
                "unit_id": "tests/math.proba"
            }
        ]
    });
    let parsed: EmitterPackage = serde_json::from_value(full).unwrap();
    parsed.validate().unwrap();
    assert_eq!(parsed.modules[1].kind, "test_section");
    assert_eq!(parsed.modules[1].owner.as_deref(), Some("src/main.fab"));
    assert_eq!(
        parsed.modules[1].unit_id.as_deref(),
        Some("tests/section/main")
    );
    assert_eq!(parsed.modules[1].effective_unit_id(), "tests/section/main");
    assert_eq!(parsed.modules[2].kind, "test_file");
    assert_eq!(parsed.modules[2].owner, None);
    assert_eq!(parsed.modules[2].effective_unit_id(), "tests/math.proba");

    // Paired test_section with zero self-imports (owner exports no @ public names).
    let no_self_import = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {
                "source": "src/priv.fab",
                "segments": ["priv"],
                "document": "module-0.fab",
                "imports": [],
                "providers": [],
                "kind": "module"
            },
            {
                "source": "src/priv.__test__.fab",
                "segments": ["priv", "__test__"],
                "document": "module-1.fab",
                "imports": [],
                "providers": [],
                "kind": "test_section",
                "owner": "src/priv.fab",
                "unit_id": "tests/section/priv"
            }
        ]
    });
    assert!(check(no_self_import).is_ok());

    // Entryless test-only package.
    let test_only = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {
                "source": "tests/only.proba",
                "segments": ["tests", "only"],
                "document": "module-0.fab",
                "imports": [],
                "providers": [],
                "kind": "test_file"
            }
        ]
    });
    let test_only_pkg: EmitterPackage = serde_json::from_value(test_only).unwrap();
    test_only_pkg.validate().unwrap();
    assert_eq!(
        test_only_pkg.modules[0].effective_unit_id(),
        "tests/only.proba"
    );

    // Invalid kind values.
    for bad_kind in ["", "unknown", "MODULE"] {
        let mut v = valid();
        v["modules"][0]["kind"] = json!(bad_kind);
        assert!(check(v).is_err(), "accepted kind {bad_kind:?}");
    }
    let mut null_kind = valid();
    null_kind["modules"][0]["kind"] = Value::Null;
    assert!(serde_json::from_value::<EmitterPackage>(null_kind).is_err());

    // owner forbidden for module and test_file.
    let mut module_with_owner = valid();
    module_with_owner["modules"][1]["owner"] = json!("src/main.fab");
    assert!(check(module_with_owner).is_err());

    let mut test_file_with_owner = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {"source": "src/a.fab", "segments": ["a"], "document": "a.ir", "imports": [], "providers": []},
            {"source": "tests/t.proba", "segments": ["t"], "document": "t.ir", "imports": [], "providers": [], "kind": "test_file", "owner": "src/a.fab"}
        ]
    });
    assert!(check(test_file_with_owner.clone()).is_err());
    test_file_with_owner["modules"][1]["owner"] = Value::Null;
    assert!(check(test_file_with_owner).is_ok());

    // test_section requires owner naming a "module" record.
    let mut missing_owner = valid();
    missing_owner["modules"][1]["kind"] = json!("test_section");
    assert!(check(missing_owner).is_err());

    let mut unknown_owner = valid();
    unknown_owner["modules"][1]["kind"] = json!("test_section");
    unknown_owner["modules"][1]["owner"] = json!("src/missing.fab");
    assert!(check(unknown_owner).is_err());

    let owner_is_test_file = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {"source": "tests/a.proba", "segments": ["a"], "document": "a.ir", "imports": [], "providers": [], "kind": "test_file"},
            {"source": "tests/b.fab", "segments": ["b"], "document": "b.ir", "imports": [], "providers": [], "kind": "test_section", "owner": "tests/a.proba"}
        ]
    });
    assert!(check(owner_is_test_file).is_err());

    let owner_is_test_section = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {"source": "src/a.fab", "segments": ["a"], "document": "a.ir", "imports": [], "providers": []},
            {"source": "src/a.s1.fab", "segments": ["a", "s1"], "document": "s1.ir", "imports": [], "providers": [], "kind": "test_section", "owner": "src/a.fab"},
            {"source": "src/a.s2.fab", "segments": ["a", "s2"], "document": "s2.ir", "imports": [], "providers": [], "kind": "test_section", "owner": "src/a.s1.fab"}
        ]
    });
    assert!(check(owner_is_test_section).is_err());

    let duplicate_test_section_owner = json!({
        "version": 1,
        "manifest": null,
        "entry": null,
        "device": null,
        "modules": [
            {"source": "src/a.fab", "segments": ["a"], "document": "a.ir", "imports": [], "providers": []},
            {"source": "src/a.s1.fab", "segments": ["a", "s1"], "document": "s1.ir", "imports": [], "providers": [], "kind": "test_section", "owner": "src/a.fab"},
            {"source": "src/a.s2.fab", "segments": ["a", "s2"], "document": "s2.ir", "imports": [], "providers": [], "kind": "test_section", "owner": "src/a.fab"}
        ]
    });
    assert!(check(duplicate_test_section_owner).is_err());

    // Strict safe_path enforcement on ::test colons and traversal.
    for bad in [
        "src/main.fab::test",
        "a:b",
        "../outside",
        "/abs",
        "a\\b",
        "a\0b",
        "",
    ] {
        let mut bad_unit_id = valid();
        bad_unit_id["modules"][0]["unit_id"] = json!(bad);
        assert!(check(bad_unit_id).is_err(), "accepted unit_id {bad:?}");

        let mut bad_owner = json!({
            "version": 1,
            "manifest": null,
            "entry": null,
            "device": null,
            "modules": [
                {"source": "src/a.fab", "segments": ["a"], "document": "a.ir", "imports": [], "providers": []},
                {"source": "src/a.test.fab", "segments": ["a", "t"], "document": "t.ir", "imports": [], "providers": [], "kind": "test_section", "owner": bad}
            ]
        });
        assert!(check(bad_owner.clone()).is_err(), "accepted owner {bad:?}");
        bad_owner["modules"][1]["owner"] = json!("src/a.fab");
        bad_owner["modules"][1]["source"] = json!(bad);
        assert!(check(bad_owner).is_err(), "accepted source {bad:?}");
    }

    // Duplicate unit_id and unit_id colliding with another module's source.
    let mut dup_unit_id = valid();
    dup_unit_id["modules"][0]["unit_id"] = json!("shared/id");
    dup_unit_id["modules"][1]["unit_id"] = json!("shared/id");
    assert!(check(dup_unit_id).is_err());

    let mut colliding_unit_id = valid();
    colliding_unit_id["modules"][1]["unit_id"] = json!("src/main.fab");
    assert!(check(colliding_unit_id).is_err());

    // entry cannot name a test unit, and imports cannot target a test unit.
    let entry_is_test = json!({
        "version": 1,
        "manifest": null,
        "entry": "tests/a.proba",
        "device": null,
        "modules": [
            {"source": "tests/a.proba", "segments": ["a"], "document": "a.ir", "imports": [], "providers": [], "kind": "test_file"}
        ]
    });
    assert!(check(entry_is_test).is_err());

    let import_targets_test = json!({
        "version": 1,
        "manifest": null,
        "entry": "src/main.fab",
        "device": null,
        "modules": [
            {"source": "src/main.fab", "segments": ["main"], "document": "main.ir", "imports": [{"binding": "t", "source": "tests/a.proba"}], "providers": []},
            {"source": "tests/a.proba", "segments": ["a"], "document": "a.ir", "imports": [], "providers": [], "kind": "test_file"}
        ]
    });
    assert!(check(import_targets_test).is_err());
}

#[test]
fn emitter_package_validates_test_focus_metadata() {
    let base = || {
        json!({
            "version": 1,
            "manifest": null,
            "entry": null,
            "device": null,
            "modules": [
                {"source": "src/alpha.fab", "segments": ["alpha"], "document": "a.ir", "imports": [], "providers": [], "kind": "test_file", "unit_id": "src/alpha.fab"},
                {"source": "src/beta.fab", "segments": ["beta"], "document": "b.ir", "imports": [], "providers": [], "kind": "test_file", "unit_id": "src/beta.fab"}
            ]
        })
    };

    // Omitted and null are valid.
    let legacy: EmitterPackage = serde_json::from_value(base()).unwrap();
    legacy.validate().unwrap();
    assert_eq!(legacy.test_focus, None);

    let mut with_null = base();
    with_null["test_focus"] = Value::Null;
    assert!(check(with_null).is_ok());

    // Valid unfocused summary and focused summary.
    let mut unfocused = base();
    unfocused["test_focus"] = json!({
        "focused": false,
        "focused_units": [],
        "total_cases": 3,
        "focused_cases": 0
    });
    assert!(check(unfocused).is_ok());

    let mut focused = base();
    focused["test_focus"] = json!({
        "focused": true,
        "focused_units": ["src/alpha.fab"],
        "total_cases": 3,
        "focused_cases": 1
    });
    let parsed: EmitterPackage = serde_json::from_value(focused).unwrap();
    parsed.validate().unwrap();
    let tf = parsed.test_focus.unwrap();
    assert!(tf.focused);
    assert_eq!(tf.focused_units, vec!["src/alpha.fab".to_owned()]);
    assert_eq!(tf.total_cases, 3);
    assert_eq!(tf.focused_cases, 1);

    // Explicit focus with zero marked cases is valid.
    let mut explicit_empty = base();
    explicit_empty["test_focus"] = json!({
        "focused": true,
        "focused_units": [],
        "total_cases": 2,
        "focused_cases": 0
    });
    assert!(check(explicit_empty).is_ok());

    // forbid_only can leave focused=false while reporting marked focused_cases.
    let mut forbid = base();
    forbid["test_focus"] = json!({
        "focused": false,
        "focused_units": ["src/alpha.fab"],
        "total_cases": 3,
        "focused_cases": 1
    });
    assert!(check(forbid).is_ok());

    // Reject invalid summaries.
    for bad in [
        json!({"focused": false, "focused_units": [], "total_cases": 1, "focused_cases": 2}),
        json!({"focused": true, "focused_units": [], "total_cases": 2, "focused_cases": 1}),
        json!({"focused": false, "focused_units": ["src/alpha.fab"], "total_cases": 2, "focused_cases": 0}),
        json!({"focused": true, "focused_units": ["src/alpha.fab", "src/beta.fab"], "total_cases": 2, "focused_cases": 1}),
        json!({"focused": true, "focused_units": ["src/alpha.fab", "src/alpha.fab"], "total_cases": 2, "focused_cases": 2}),
        json!({"focused": true, "focused_units": ["src/missing.fab"], "total_cases": 2, "focused_cases": 1}),
        json!({"focused": true, "focused_units": ["src/alpha.fab::test"], "total_cases": 2, "focused_cases": 1}),
    ] {
        let mut v = base();
        v["test_focus"] = bad.clone();
        assert!(check(v).is_err(), "accepted invalid test_focus {bad}");
    }
}
