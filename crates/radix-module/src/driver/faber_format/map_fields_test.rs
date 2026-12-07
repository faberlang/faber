use super::test_gate::assert_canonical_idempotent;

#[test]
fn map_fields_preserves_pruned_arms_and_empty_class_body() {
    let source = r#"+++ toml
locale = "la"
+++ faber
genus Inane {}
functio vacuum(Inane r) → Inane {
    redde mapa ex r sit x { redde x }
}
functio copia(ratio<nomen: textus, quantitas: numerus> r) → ratio<nomen: textus, quantitas: numerus> {
    redde mapa ex r sit v {
        discerne v {
            casu textus ut s { redde s }
            casu numerus ut n { redde n }
        }
    }
}
"#;
    let formatted = assert_canonical_idempotent("map-arms.fab", source).expect("format twice");
    assert!(formatted.contains("casu textus"), "{formatted}");
    assert!(formatted.contains("casu numerus"), "{formatted}");
    assert!(formatted.contains("mapa ex r sit x"), "{formatted}");
    assert!(formatted.contains("redde x"), "{formatted}");
}

#[cfg(feature = "hir-go")]
#[test]
fn map_fields_go_rebuilds_the_checked_fields() {
    let source = include_str!("../../../../../corpus/behavior/map-fields/identity-en/main.fab");
    let result = crate::program::compile_cli_source("map-fields.fab", source, crate::codegen::Target::HirGo);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("{:?}", result.diagnostics);
    };
    assert!(output.code.contains("A: func() int"), "{}", output.code);
    assert!(output.code.contains("B: func() int"), "{}", output.code);
}

#[test]
fn map_fields_keeps_authored_body_on_both_format_passes() {
    for (file, head, term) in [
        ("identity-en", "map from r let x", "return x"),
        ("identity-la", "mapa ex r sit x", "redde x"),
        ("class-en", "map from p let x", "return x"),
        ("class-la", "mapa ex p sit x", "redde x"),
    ] {
        let path = format!(
            "{}/../../corpus/behavior/map-fields/{file}/main.fab",
            env!("CARGO_MANIFEST_DIR")
        );
        let source = std::fs::read_to_string(&path).expect("corpus source");
        let formatted = assert_canonical_idempotent(&path, &source).expect("format twice");
        assert!(formatted.contains(head), "{formatted}");
        assert!(formatted.contains(term), "{formatted}");
    }
}

#[test]
fn map_fields_lockstep_conversion_roundtrips() {
    let source = include_str!("../../../../../corpus/behavior/map-fields/lockstep-name/main.fab");
    let formatted = assert_canonical_idempotent("map-lockstep.fab", source).expect("format twice");
    assert!(
        formatted.contains("map from a and b at [name] let x and y → string"),
        "{formatted}"
    );
}
