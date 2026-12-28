//! Host JIT coverage for virtual space reductions using the production runtime symbols.

use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

#[test]
fn space_reductions_match_explicit_enumeration() {
    let source = r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
}
space Patches = Patch<size 16>
space Small { axis signed x ∈ [1, 2, 3] without x ≡ 2 }
space Unsorted { axis signed x ∈ [3, 1, 2] without x ≡ 2 }
space NoMembers { axis signed x ∈ [1, 2] without x ≻ 0 }
space Empty { axis size x ∈ 0 ‥ 0 }
space Tied { axis signed x ∈ [9, -4, 2] axis signed y ∈ [3, 1] without x ≡ 9 }
space FloatScores { axis signed x ∈ [0, 1, 2] }
space Image {
    axis u16 width ∈ [1, 2, 255, 512, 65535]
    axis u16 height ∈ [1, 2, 3]
    axis u16 display ∈ [0, 1, 2, 3]
    fn geometry() → size ∴ width * height
    fn varying() → size ∴ width * height + display
}
space ComplexImage {
    axis u8 width ∈ [1, 2, 31, 63, 255]
    axis u8 height ∈ [1, 2, 3]
    axis u16 display ∈ [0, 1, 2, 3]
    fn complex() → size ∴ width * height + 1000000 / (width + height)
}
space SafeProjection {
    axis u16 width ∈ [0, 1, 2]
    axis u16 display ∈ [0, 1, 2, 3]
    without width ≡ 0
    fn quotient() → size ∴ 10 / width
}
space FilteredProjection {
    axis u16 width ∈ [0, 1, 2]
    axis u16 display ∈ [0, 1, 2, 3]
    fn quotient() → size ∴ 10 / width
}
fn pattern_probe() → signed { return ∑ from Small mut [x] { x ← x + 1 return x } }
fn arg_pattern_probe() → point<Small> { return reduce via argmax from Small let [x] ∴ x }
fn demo() {
    let point<Small> rank_one ← arg_pattern_probe()
    assert rank_one.x ≡ 3
    let point<Patches> high ← reduce via argmax from Patches let p ∴ p.samples()
    let point<Patches> low ← reduce via argmin from Patches let [edge, channels] ∴ edge * edge * channels
    assert high.edge ≡ 8
    assert high.channels ≡ 4
    assert high.samples() ≡ 256
    assert low.edge ≡ 2
    assert low.channels ≡ 1
    mut unsigned reference_score ← 0
    mut unsigned reference_edge ← 0
    mut unsigned reference_channels ← 0
    for from Patches let p {
        if p.samples() ≻ reference_score {
            reference_score ← p.samples()
            reference_edge ← p.edge
            reference_channels ← p.channels
        }
    }
    assert high.edge ≡ reference_edge
    assert high.channels ≡ reference_channels
    let point<Tied> tied ← reduce via argmax from Tied let p ∴ when p.x ≡ 9 then 100 else 1
    assert tied.x ≡ -4
    assert tied.y ≡ 3
    let _ no_arg ← reduce via argmax from Tied let p if false ∴ p.x
    assert no_arg ≡ null
    let _ empty_arg ← reduce via argmin from Empty let p ∴ p.x
    assert empty_arg ≡ null
    let _ excluded_arg ← reduce via argmax from NoMembers let p ∴ p.x
    assert excluded_arg ≡ null
    let point<FloatScores> float_high ← reduce via argmax from FloatScores let p ∴ when p.x ≡ 0 then NaN else (p.x ↦ f64)
    let point<FloatScores> float_low ← reduce via argmin from FloatScores let p ∴ when p.x ≡ 0 then NaN else (p.x ↦ f64)
    assert float_high.x ≡ 2
    assert float_low.x ≡ 1
    assert (∀ from Image let p ∴ p.geometry() ≡ p.width * p.height)
    assert (∀ from ComplexImage let p ∴ p.complex() ≡ p.width * p.height + 1000000 / (p.width + p.height))
    assert (∀ from Image let p ∴ p.varying() ≡ p.width * p.height + p.display)
    assert (∀ from SafeProjection let p ∴ p.quotient() ≻ 0)
    assert (∀ from FilteredProjection let p if p.width ≢ 0 ∴ p.quotient() ≻ 0)
    assert (∑ from Patches let p ∴ p.samples()) ≡ 624
    assert (reduce via sum from Patches let [edge, channels] ∴ edge * edge * channels) ≡ 624
    assert (reduce via product from Small let p ∴ p.x) ≡ 3
    assert (∏ from Small let [x] ∴ x) ≡ 3
    assert pattern_probe() ≡ 6
    assert (reduce via min from Small let p ∴ p.x) ≡ 1
    assert (reduce via max from Small let p ∴ p.x) ≡ 3
    assert (reduce via count from Small let p ∴ p.x ≻ 0) ≡ 2
    assert (∀ from Small let p ∴ p.x ≻ 0)
    assert (reduce via all from Small let p ∴ p.x ≻ 0)
    assert (∃ from Small let p ∴ p.x ≡ 3)
    assert (reduce via any from Small let p ∴ p.x ≡ 3)
    assert (∑ from Small let [x] ∴ 10 / (x - 2)) ≡ 0
    assert (∑ from Empty let p ∴ p.x) ≡ 0
    assert (reduce via product from Empty let p ∴ p.x) ≡ 1
    assert (reduce via count from Empty let p ∴ p.x ≻ 0) ≡ 0
    assert (∀ from Empty let p ∴ p.x ≻ 0)
    assert ¬(∃ from Empty let p ∴ p.x ≻ 0)
    let point<Small> fallback ← point<Small> { x ← 1 }
    let _ selected ← (reduce via first from Small let p ∴ p.x ≻ 1) ⁇ fallback
    assert selected.x ≡ 3
    let _ no_match ← reduce via first from Small let p ∴ p.x ≻ 3
    assert no_match ≡ null
    let point<Unsorted> unsorted_fallback ← point<Unsorted> { x ← 1 }
    let _ earliest ← (reduce via first from Unsorted let p ∴ p.x ≻ 0) ⁇ unsorted_fallback
    assert earliest.x ≡ 3
    let _ no_max ← reduce via max from Small let p if false ∴ p.x
    assert no_max ≡ null
    let _ empty_min ← reduce via min from Empty let p ∴ p.x
    assert empty_min ≡ null
    let _ excluded_max ← reduce via max from NoMembers let p ∴ p.x
    assert excluded_max ≡ null
    assert (reduce via count from Small let p if false ∴ p.x ≻ 0) ≡ 0
    assert (∑ from Small let p if false ∴ p.x) ≡ 0
    assert (∏ from Small let p if false ∴ p.x) ≡ 1
    assert (∀ from Small let p if false ∴ p.x ≻ 0)
    assert ¬(∃ from Small let p if false ∴ p.x ≻ 0)
    let _ empty_first ← reduce via first from Empty let p ∴ p.x ≻ 0
    assert empty_first ≡ null
    let _ ordinary_first ← reduce via first from 0 ‥ 4 let x ∴ x ≻ 1
    assert (ordinary_first ⁇ 0) ≡ 2
}
"#;
    run_space_reduction(source, false);
}

#[test]
fn grouped_space_reductions_preserve_positions() {
    let source = r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
}
space Patches = Patch<size 16>
space Rows { axis size x ∈ [1, 2, 3] axis size y ∈ [1, 2] without x ≡ 2 }
space Cube { axis size x ∈ [1, 2] axis size y ∈ [1, 2] axis size z ∈ [1, 2] }
space EmptyGrid { axis signed x ∈ [1, 2] axis signed y ∈ 0 ‥ 0 }
space Winners {
    axis signed x ∈ [10, 20, 30]
    axis signed y ∈ [5, 7, 9]
    without x ≡ 20
    without x ≡ 10 and y ≡ 5
}
fn pattern_probe() → signed { return 1 }
fn demo() {
    let tensor<unsigned, [3]> rows ← ∑ from Patches at [i, j] per i let p ∴ p.samples()
    assert rows[0] ≡ 32 and rows[1] ≡ 80 and rows[2] ≡ 512
    let tensor<unsigned, [3]> columns ← ∑ from Patches at [i, j] per j let p ∴ p.samples()
    assert columns[0] ≡ 84 and columns[1] ≡ 204 and columns[2] ≡ 336
    let tensor<unsigned, [3]> empty_row ← ∑ from Rows at [i, j] per i let [?, y] ∴ y
    assert empty_row[0] ≡ 3 and empty_row[1] ≡ 0 and empty_row[2] ≡ 3
    let tensor<unsigned, [3]> maxima ← reduce via max from Rows at [i, j] per i let [?, y] { return y } coalesce each 99
    assert maxima[0] ≡ 2 and maxima[1] ≡ 99 and maxima[2] ≡ 2
    let tensor<unsigned, [2, 2]> cube ← ∑ from Cube at [i, j, k] per [i, k] let [x, y, z] if x ≡ z ∴ y
    assert cube[[0, 0]] ≡ 3 and cube[[0, 1]] ≡ 0 and cube[[1, 0]] ≡ 0 and cube[[1, 1]] ≡ 3
    let tensor<signed ∪ none, [3]> winners ← reduce via argmax from Winners at [i, j] per i let [x, y] ∴ when y ≡ 5 then 100 else 1
    assert (winners[0] ⁇ -1) ≡ 1
    assert winners[1] ≡ null
    assert (winners[2] ⁇ -1) ≡ 0
    let tensor<signed, [3]> losers ← reduce via argmin from Winners at [i, j] per j let [x, y] { return x } coalesce each -1
    assert losers[0] ≡ 2 and losers[1] ≡ 0 and losers[2] ≡ 0
    let tensor<signed ∪ none, [2]> empty ← reduce via argmax from EmptyGrid at [i, j] per i let [x, y] ∴ x + y
    assert empty[0] ≡ null and empty[1] ≡ null
}
"#;
    run_space_reduction(source, true);
}

fn run_space_reduction(source: &str, grouped: bool) {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "analysis: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = radix_mir_lower::lower::lower_analyzed_unit(view, Default::default())
        .expect("MIR lowering");
    let dump = radix_mir::dump::dump_program(lowered.validated.program());
    println!("{dump}");
    if !grouped {
        assert!(
            !dump.contains("construct tensor"),
            "space walks must not materialize tensors: {dump}"
        );
        assert!(
            !dump.contains("tensor_"),
            "space walks must not call tensor operations: {dump}"
        );
    }
    let pattern = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| parsed.interner.resolve(name) == "pattern_probe")
        })
        .expect("pattern probe");
    assert!(
        !pattern
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, radix_mir::MirStatementKind::Construct { aggregate, .. }
            if aggregate.kind == radix_mir::MirAggregateKind::Point)
            }),
        "destructured reduction must not allocate points: {dump}"
    );
    if !grouped {
        let arg_pattern = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| parsed.interner.resolve(name) == "arg_pattern_probe")
            })
            .expect("arg-pattern probe");
        assert_eq!(
        arg_pattern
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter(|statement| {
                matches!(&statement.kind, radix_mir::MirStatementKind::Construct { aggregate, .. }
                if aggregate.kind == radix_mir::MirAggregateKind::Point)
            })
            .count(),
        1,
        "the destructured fold must construct only the winning point: {dump}"
    );
    }
    let demo = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| parsed.interner.resolve(name) == "demo")
        })
        .expect("demo");
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let image = radix_mir_clif::emit_jit_function(
        &lowered.validated,
        &parsed.interner,
        &faber_rt_clif::runtime_symbols(),
        grouped.then_some(&route),
        demo.id,
    )
    .expect("CLIF JIT");
    // SAFETY: the image remains alive during the production runtime's arena callback.
    let status = unsafe {
        faber_rt_clif::with_run_arena(Vec::new(), |arena| (image.incipit())(arena.cast_mut()))
    };
    assert_eq!(status, 0);
}
