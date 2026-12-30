use super::*;
use radix::module::driver::Config;

#[test]
fn reports_exact_symbolic_deferred_and_bounded_powers() {
    let source = r#"+++
locale = "en"
+++
space Bit { axis bool b ∈ [false, true] }
space Inputs { axis size i ∈ 0 ‥ 1024 }
space Exact = Inputs → Bit
space Generic<size N> { axis size x ∈ 0 ‥ N }
space Symbolic<size N> = Generic<size N> → Bit
space Holes { axis size x ∈ 0 ‥ 4
    without x ≡ 2 }
space ThreeMaps = Holes → Bit
space Large { axis size x ∈ 0 ‥ 1000000
    with x ≡ 2 }
space Deferred = Large → Bit
space A { axis size a ∈ 0 ‥ 3
    axis size b ∈ 0 ‥ 100000000000000
    axis size c ∈ 0 ‥ 100000000000000 }
space B { axis size d ∈ 0 ‥ 10000000000
    axis size e ∈ 0 ‥ 10000000000
    axis size f ∈ 0 ‥ 10000000000 }
space Huge = A × B
space Factored = Huge → Bit
"#;
    let mut unit = analyze_source(
        &Session::new(Config::default()),
        "inspect.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diags| panic!("{diags:?}"));
    let render = |unit: &mut AnalyzedModule, numeric| {
        let mut output = Vec::new();
        inspect_spaces(unit, numeric, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    };
    let first = render(&mut unit, false);
    assert!(first.contains("ThreeMaps: exact 8\n"), "{first}");
    assert!(first.contains("Deferred: deferred predicate\n"), "{first}");
    assert!(
        first.contains("Symbolic: symbolic (2 ^ size(N))\n"),
        "{first}"
    );
    assert!(
        first.contains(
            "Factored: exact (2 ^ 30000000000000000000000000000000000000000000000000000000000)\n"
        ),
        "{first}"
    );
    let numeric = render(&mut unit, true);
    let expected = radix_types::space_count::SpaceCount::from_magnus(
        handroll::Magnus::one().shl(1024).unwrap(),
    )
    .unwrap();
    assert!(numeric.contains(&format!("Exact: exact {expected}\n")));
    assert!(numeric.contains("numeric unavailable (exceeds 131072-bit budget)"));
    assert!(
        numeric.contains(
            "Symbolic: symbolic (2 ^ size(N)); numeric unavailable (unresolved dependency)"
        )
    );
    assert!(
        numeric
            .contains("Deferred: deferred predicate; numeric unavailable (membership not counted)")
    );
    assert_eq!(first, render(&mut unit, false));
}

#[test]
fn documented_source_reports_all_four_outcomes() {
    let source = include_str!("../../../../docs/spaces/counts.fab");
    let mut unit = analyze_source(
        &Session::new(faber_cli::package::product_locale_base()),
        "docs/spaces/counts.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diags| panic!("{diags:?}"));
    let mut bytes = Vec::new();
    inspect_spaces(&mut unit, true, &mut bytes).unwrap();
    let output = String::from_utf8(bytes).unwrap();
    let value = radix_types::space_count::SpaceCount::from_magnus(
        handroll::Magnus::one().shl(1024).unwrap(),
    )
    .unwrap();
    assert!(
        output.contains(&format!("Exact: exact {value}\n")),
        "{output}"
    );
    assert!(
        output.contains(
            "Symbolic: symbolic (2 ^ size(N)); numeric unavailable (unresolved dependency)"
        ),
        "{output}"
    );
    assert!(
        output
            .contains("Deferred: deferred predicate; numeric unavailable (membership not counted)"),
        "{output}"
    );
    assert!(output.contains("Factored: exact (2 ^ 30000000000000000000000000000000000000000000000000000000000); numeric unavailable (exceeds 131072-bit budget)"), "{output}");
}
