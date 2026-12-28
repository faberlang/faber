use super::*;

#[test]
fn generated_route_build_plans_select_leaf() {
    let fixture = include_str!("../tests/fixtures/route-build/clock.hir");
    for (source, expected) in [
        (fixture.replace("tempus:", "custom:"), false),
        (fixture.to_owned(), true),
    ] {
        let unit = decode_hir_document(&source).expect("decode route fixture");
        let (regex, tokio, leaf) = collect_unit_build_needs(&unit);
        let emitted = emit_loaded_unit(&unit, &EmitOptions::default()).expect("emit route fixture");
        assert!(emitted.code.contains("faber::frame"));
        let plan = finalize_plan(
            "test",
            "0.1.0",
            BuildKind::Library,
            regex,
            tokio,
            leaf,
            &emitted.code,
        );
        let cargo = render_cargo_toml(&plan, Some(Path::new("/tmp/runtime")), None);
        assert_eq!(plan.needs_leaf, expected, "{cargo}");
        assert_eq!(cargo.contains("\"leaf\""), expected, "{cargo}");
    }
    let fault = finalize_plan(
        "fault",
        "0.1.0",
        BuildKind::Library,
        false,
        false,
        false,
        "faber::leaf::database_fault_value()",
    );
    assert!(fault.needs_leaf);
}
