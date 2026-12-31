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

#[test]
fn reports_configuration_counts_with_mapping_axes() {
    let source = r#"+++
locale = "en"
+++
space Bit { axis bool value ∈ [false, true] }
space Triple {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
    axis bool c ∈ [false, true]
}
space Cell { axis unsigned i ∈ 0 ‥ 8 }
space Rule = Triple → Bit
space Board = Cell → Bit
space Automaton {
    axis point<Rule> rule ∈ Rule
    axis point<Board> board ∈ Board
}

space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}
space Topology = Link → Bit
space Config {
    axis point<Worker> lead ∈ Worker
    axis point<Topology> topology ∈ Topology
}

space AllPairs {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
space BigTopo = AllPairs → Bit
space HyperTopo = BigTopo → Bit
space HyperConfig {
    axis point<Worker> lead ∈ Worker
    axis point<HyperTopo> topo ∈ HyperTopo
}

space Generic<size N> { axis size x ∈ 0 ‥ N }
space SymbolicFirst<size N> = Generic<size N> → Bit
space SymbolicNested<size N> = SymbolicFirst<size N> → Bit

space Empty { axis unsigned id ∈ 0 ‥ 0 }
space EmptyMap = Empty → Bit
space NoMap = Worker → Empty
space WithEmptyMap {
    axis point<Worker> lead ∈ Worker
    axis point<EmptyMap> m ∈ EmptyMap
}
space WithNoMap {
    axis point<Worker> lead ∈ Worker
    axis point<NoMap> m ∈ NoMap
}
space WithEmptyAxis {
    axis point<Empty> e ∈ Empty
    axis point<Topology> topo ∈ Topology
}

space FilteredConfig {
    axis point<Worker> lead ∈ Worker
    axis point<Topology> topology ∈ Topology
    with lead.team ≡ 0
}
space Large {
    axis unsigned i ∈ 0 ‥ 1000000
    with i ≡ 2
}
space DeferredMap = Large → Bit
space WithDeferredMap {
    axis point<Worker> lead ∈ Worker
    axis point<DeferredMap> m ∈ DeferredMap
}
"#;
    let mut unit = analyze_source(
        &Session::new(Config::default()),
        "mapping_configs.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diags| panic!("{diags:?}"));
    let render = |unit: &mut AnalyzedModule, numeric| {
        let mut output = Vec::new();
        inspect_spaces(unit, numeric, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    };
    let expected_cfg = radix_types::space_count::SpaceCount::from_magnus(
        handroll::Magnus::one().shl(229).unwrap(),
    )
    .unwrap();
    let factored = render(&mut unit, false);
    assert!(factored.contains("Automaton: exact 65536\n"), "{factored}");
    assert!(
        factored.contains(&format!("Config: exact {expected_cfg}\n")),
        "{factored}"
    );
    assert!(
        factored.contains("HyperConfig: exact (32 × (2 ^ "),
        "{factored}"
    );
    assert!(
        factored.contains("SymbolicNested: symbolic (2 ^ (2 ^ size(N)))\n"),
        "{factored}"
    );
    assert!(factored.contains("WithEmptyMap: exact 32\n"), "{factored}");
    assert!(factored.contains("WithNoMap: exact 0\n"), "{factored}");
    assert!(factored.contains("WithEmptyAxis: exact 0\n"), "{factored}");
    assert!(
        factored.contains("FilteredConfig: deferred predicate\n"),
        "{factored}"
    );
    assert!(
        factored.contains("WithDeferredMap: deferred predicate\n"),
        "{factored}"
    );
    let numeric = render(&mut unit, true);
    assert!(
        numeric.contains(&format!("Config: exact {expected_cfg}\n")),
        "{numeric}"
    );
    assert!(
        numeric.contains("HyperConfig: exact (32 × (2 ^ ")
            && numeric.contains("numeric unavailable (exceeds 131072-bit budget)"),
        "{numeric}"
    );
    assert!(
        numeric.contains("SymbolicNested: symbolic (2 ^ (2 ^ size(N))); numeric unavailable (unresolved dependency)"),
        "{numeric}"
    );
    assert!(
        numeric.contains(
            "FilteredConfig: deferred predicate; numeric unavailable (membership not counted)"
        ),
        "{numeric}"
    );
    assert!(
        numeric.contains(
            "WithDeferredMap: deferred predicate; numeric unavailable (membership not counted)"
        ),
        "{numeric}"
    );
}

#[test]
fn reports_relation_counts_empty_filtered_symbolic_and_huge() {
    let source = r#"+++
locale = "en"
+++
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel3x2 = Left ↔ Right

space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Big { axis size x ∈ 0 ‥ 5000 }
space HugeMap = Big → Right
space LeftEmpty = Empty ↔ HugeMap
space RightEmpty = HugeMap ↔ Empty

space Node {
    axis unsigned id ∈ 0 ‥ 4
    without id ≡ 2
}
space FilteredSelf = Node ↔ Node
space InlineFilteredSelf = Left { without i ≡ 1 } ↔ Left { without i ≡ 1 }

space HugeFiltered {
    axis unsigned id ∈ 0 ‥ 1000000
    with id ≡ 2
}
space DeferredSelf = HugeFiltered ↔ HugeFiltered
space EmptyDeferred = Empty ↔ HugeFiltered

space Generic<size N> { axis size x ∈ 0 ‥ N }
space SymbolicRel<size N, size M> = Generic<size N> ↔ Generic<size M>

space HugeA {
    axis size a ∈ 0 ‥ 100000000000000
    axis size b ∈ 0 ‥ 100000000000000
}
space HugeB {
    axis size c ∈ 0 ‥ 100000000000000
    axis size d ∈ 0 ‥ 100000000000000
}
space HugeRel = HugeA ↔ HugeB
"#;
    let mut unit = analyze_source(
        &Session::new(Config::default()),
        "relations.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diags| panic!("{diags:?}"));
    let render = |unit: &mut AnalyzedModule, numeric| {
        let mut output = Vec::new();
        inspect_spaces(unit, numeric, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    };
    let factored = render(&mut unit, false);
    assert!(factored.contains("Rel3x2: exact 64\n"), "{factored}");
    assert!(factored.contains("LeftEmpty: exact 1\n"), "{factored}");
    assert!(factored.contains("RightEmpty: exact 1\n"), "{factored}");
    assert!(factored.contains("FilteredSelf: exact 512\n"), "{factored}");
    assert!(
        factored.contains("InlineFilteredSelf: exact 16\n"),
        "{factored}"
    );
    assert!(
        factored.contains("DeferredSelf: deferred predicate\n"),
        "{factored}"
    );
    assert!(factored.contains("EmptyDeferred: exact 1\n"), "{factored}");
    assert!(
        factored.contains("SymbolicRel: symbolic (2 ^ (size(N) × size(M)))\n"),
        "{factored}"
    );
    assert!(
        factored.contains(
            "HugeRel: exact (2 ^ 100000000000000000000000000000000000000000000000000000000)\n"
        ),
        "{factored}"
    );
    let numeric = render(&mut unit, true);
    assert!(numeric.contains("Rel3x2: exact 64\n"), "{numeric}");
    assert!(
        numeric.contains("HugeRel: exact (2 ^ 100000000000000000000000000000000000000000000000000000000); numeric unavailable (exceeds 131072-bit budget)\n"),
        "{numeric}"
    );
    assert!(
        numeric.contains(
            "DeferredSelf: deferred predicate; numeric unavailable (membership not counted)\n"
        ),
        "{numeric}"
    );
}

#[test]
fn reports_dependent_sum_and_product_counts_and_budgets() {
    let source = r#"+++
locale = "en"
+++
space Team { axis unsigned id ∈ exclusive 3 }
space Empty { axis unsigned id ∈ exclusive 0 }
space Bit { axis bool b ∈ [false, true] }

space Roster234(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}
space Sum234 = ∑ t ∈ Team { Roster234(t) }
space Prod234 = ∏ t ∈ Team { Roster234(t) }

space EmptyRoster(point<Empty> t) { axis unsigned slot ∈ exclusive 4 }
space EmptySum = ∑ t ∈ Empty { EmptyRoster(t) }
space EmptyProd = ∏ t ∈ Empty { EmptyRoster(t) }

space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}
space Sum204 = ∑ t ∈ Team { Roster204(t) }
space Prod204 = ∏ t ∈ Team { Roster204(t) }

space Single(point<Team> t) { axis unsigned slot ∈ exclusive 1 }
space SumSingle = ∑ t ∈ Team { Single(t) }
space ProdSingle = ∏ t ∈ Team { Single(t) }

space Big { axis size i ∈ exclusive 1000000 }
space BigDep(point<Big> t) {
    axis unsigned slot ∈ exclusive 4
    with slot ≺ t.i
}
space UnaffordableDep = ∑ t ∈ Big { BigDep(t) }
space HugeConstProd = ∏ t ∈ Big { Bit }
"#;
    let mut unit = analyze_source(
        &Session::new(Config::default()),
        "dependent_binders.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diags| panic!("{diags:?}"));
    let render = |unit: &mut AnalyzedModule, numeric| {
        let mut output = Vec::new();
        inspect_spaces(unit, numeric, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    };
    let factored = render(&mut unit, false);
    assert!(factored.contains("Sum234: exact 9\n"), "{factored}");
    assert!(factored.contains("Prod234: exact 24\n"), "{factored}");
    assert!(factored.contains("EmptySum: exact 0\n"), "{factored}");
    assert!(factored.contains("EmptyProd: exact 1\n"), "{factored}");
    assert!(factored.contains("Sum204: exact 6\n"), "{factored}");
    assert!(factored.contains("Prod204: exact 0\n"), "{factored}");
    assert!(factored.contains("SumSingle: exact 3\n"), "{factored}");
    assert!(factored.contains("ProdSingle: exact 1\n"), "{factored}");
    assert!(
        factored.contains("UnaffordableDep: budget exceeded (exceeds count budget)\n"),
        "{factored}"
    );
    assert!(
        factored.contains("HugeConstProd: exact (2 ^ 1000000)\n"),
        "{factored}"
    );
    let numeric = render(&mut unit, true);
    assert!(
        numeric.contains(
            "HugeConstProd: exact (2 ^ 1000000); numeric unavailable (exceeds 131072-bit budget)\n"
        ),
        "{numeric}"
    );
}
