//! Negotiated host-float adaptation through the portable HIR service.

use super::*;

#[test]
fn portable_hir_host_float_widen_changes_only_requested_output() {
    let source = "+++ faber\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {}\n";
    let config = Config::default();
    let neutral = emit_portable_hir_document(&config, "widen.fab", source).unwrap();
    let widened =
        emit_portable_hir_document_with_host_float_widen(&config, "widen.fab", source, true)
            .unwrap();
    let extract = |text: &str| {
        let split = crate::driver::split_frontmatter(text).unwrap();
        crate::hir::artifact::load_hir_sexp(split.hir_section().unwrap().content).unwrap()
    };
    let original = extract(&neutral.text);
    let adapted = extract(&widened.text);
    let original_hir = format!("{:?}", original.hir);
    let adapted_hir = format!("{:?}", adapted.hir);
    assert!(!original_hir.contains("Conversion"), "{original_hir}");
    assert!(adapted_hir.contains("Conversion"), "{adapted_hir}");
    let again = emit_portable_hir_document(&config, "widen.fab", source).unwrap();
    assert_eq!(neutral.text, again.text, "neutral HIR remains unchanged");
}

#[test]
fn portable_hir_host_float_widen_preserves_kernels_and_adapts_nested_providers() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("main.fab");
    let source = "import from \"./outer\" outer\n@ kernel\n@ public\nfn device(f32 a, f32 b) → f32 { return (a + b) - a }\nmain { print outer.value(1.0, 2.0) }\n";
    std::fs::write(&root, source).unwrap();
    std::fs::write(
        dir.path().join("outer.fab"),
        "import from \"./inner\" inner\n@ public\nfn value(f32 a, f32 b) → f32 { return inner.value(a, b) }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("inner.fab"),
        "@ public\nfn value(f32 a, f32 b) → f32 { print a\n return (a + b) - a }\n",
    )
    .unwrap();
    let output = emit_portable_hir_document_with_host_float_widen(
        &Config::default(),
        root.to_str().unwrap(),
        source,
        true,
    )
    .unwrap();
    let split = crate::driver::split_frontmatter(&output.text).unwrap();
    let payload = split.hir_section().unwrap().content;
    crate::hir::artifact::load_hir_sexp(payload).expect("adapted provider graph remains loadable");
    let artifact = radix_hir_fhir::decode_sexp(payload).unwrap();
    assert!(
        !format!("{:?}", artifact.hir).contains("Conversion"),
        "kernel must retain device arithmetic"
    );
    let outer = artifact.provider_units.get("./outer").unwrap();
    let radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(outer) = outer else {
        panic!("outer provider missing")
    };
    let inner = outer.nested.get("./inner").unwrap();
    let radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(inner) = inner else {
        panic!("inner provider missing")
    };
    assert!(
        format!("{:?}", inner.hir).contains("Conversion"),
        "nested provider must be widened"
    );
}

#[test]
fn portable_hir_host_float_widen_tracks_device_demand_through_providers() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("main.fab");
    let source = "import from \"./outer\" outer\nmain { print outer.relay_host(1.0, 2.0)\n do eligible { print outer.relay_device(1.0, 2.0) } }\n";
    std::fs::write(&root, source).unwrap();
    std::fs::write(dir.path().join("outer.fab"), "import from \"./inner\" let { device, host }\n@ public\nfn relay_device(f32 a, f32 b) → f32 { return device(a, b) }\n@ public\nfn relay_host(f32 a, f32 b) → f32 { return host(a, b) }\n").unwrap();
    std::fs::write(dir.path().join("inner.fab"), "@ public\nfn device(f32 a, f32 b) → f32 { return (a + b) - a }\n@ public\nfn host(f32 a, f32 b) → f32 { return (a + b) - a }\n").unwrap();
    let output = emit_portable_hir_document_with_host_float_widen(
        &Config::default(),
        root.to_str().unwrap(),
        source,
        true,
    )
    .unwrap();
    let split = crate::driver::split_frontmatter(&output.text).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    let radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(outer) =
        artifact.provider_units.get("./outer").unwrap()
    else {
        panic!("outer")
    };
    let radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(inner) =
        outer.nested.get("./inner").unwrap()
    else {
        panic!("inner")
    };
    let functions: Vec<_> = inner
        .hir
        .items
        .iter()
        .filter(|item| matches!(&item.kind, crate::hir::HirItemKind::Function(_)))
        .collect();
    assert_eq!(functions.len(), 2);
    assert!(
        !format!("{:?}", functions[0]).contains("Conversion"),
        "device demand must propagate"
    );
    assert!(
        format!("{:?}", functions[1]).contains("Conversion"),
        "host-only provider must widen"
    );
}

#[test]
fn portable_hir_and_mir_carry_the_same_cli_source() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ cli { name = "tool" }
@ option { binding = count, long = "count", type = int, coalesce = 2 }
main args args { let signed x ← args.count }
"#;
    let config = Config::default().with_dev_locale_root();
    let hir = emit_portable_hir_document(&config, "main.fab", source).unwrap();
    let split = crate::driver::split_frontmatter(&hir.text).unwrap();
    let hir = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    let cli = hir.cli_program.unwrap();
    assert_eq!(cli.name, "tool");
    assert_eq!(cli.options[0].binding, "count");
    assert_eq!(cli.options[0].long.as_deref(), Some("count"));
    assert!(matches!(
        cli.options[0].default,
        Some(radix_hir_fhir::artifact::CliDefaultWire::Integer(2))
    ));
    let mir = crate::mir_output_for_source_with_arena("main.fab", source, config, true).unwrap();
    let split = crate::driver::split_frontmatter(&mir).unwrap();
    let mir =
        radix_mir::sexp::serde_codec::decode_self_contained(split.mir_section().unwrap().content)
            .unwrap();
    assert!(!mir.program().functions.is_empty());
}

#[test]
fn post_decode_host_float_widen_leaves_canonical_document_unchanged() {
    let source = "+++ faber\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {}\n";
    let config = Config::default();
    let canonical = emit_portable_hir_document(&config, "post.fab", source).unwrap();
    let canonical_bytes = canonical.text.clone();
    let split = crate::driver::split_frontmatter(&canonical.text).unwrap();
    let mut decoded = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    decoded.portable_policy = "canonical-v1".to_owned();
    let original_policy = decoded.portable_policy.clone();
    let original_identity = decoded.source_identity.clone();

    let adapted_artifact = adapt_decoded_hir_host_floats(decoded, &config).unwrap();
    assert_eq!(adapted_artifact.portable_policy, original_policy);
    assert_eq!(adapted_artifact.source_identity, original_identity);
    assert_eq!(adapted_artifact.analysis_stamp, 0);
    assert!(
        format!("{:?}", adapted_artifact.hir).contains("Conversion"),
        "post-decode adaptation must widen host float expressions"
    );

    let adapted_doc =
        adapt_portable_hir_document_host_floats("post.fab", &canonical.text, &config).unwrap();
    assert_eq!(
        canonical.text, canonical_bytes,
        "canonical document must remain unchanged"
    );
    let widened_via_service =
        emit_portable_hir_document_with_host_float_widen(&config, "post.fab", source, true)
            .unwrap();
    assert_eq!(
        adapted_doc, widened_via_service.text,
        "post-decode helper and service widening must emit byte-identical output"
    );
    let re_canonical = emit_portable_hir_document(&config, "post.fab", source).unwrap();
    assert_eq!(canonical_bytes, re_canonical.text);
}

#[test]
fn executable_hir_evaluates_comptime_initializers_uniformly_without_widening() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed ANSWER = comptime { return 2 + 3 }\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain { print ANSWER }\n";
    let config = Config::default().with_dev_locale_root();
    let canonical = emit_executable_hir_document(&config, "exec.fab", source, false).unwrap();
    let split = crate::driver::split_frontmatter(&canonical.text).unwrap();
    let decoded = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    let constant = decoded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Constant(konst) => Some(konst),
            _ => None,
        })
        .expect("ANSWER constant must be present");
    assert!(
        matches!(
            constant.value.kind,
            crate::hir::HirExpressionKind::Literal(crate::hir::HirLiteral::Int(5))
        ),
        "executable canonical HIR must evaluate comptime initializers: {:?}",
        constant.value.kind
    );
    let hir_dbg = format!("{:?}", decoded.hir);
    assert!(
        !hir_dbg.contains("Conversion"),
        "canonical HIR must not apply host-float widening pre-encode: {hir_dbg}"
    );
}
