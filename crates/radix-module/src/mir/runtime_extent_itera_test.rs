//! Loops over tensors read their bounds from the carrier at run time.
//!
//! The run-time behavior (a run-time `int`, a `size` generic or a `mut`
//! parameter walking the same loop as a literal-shape tensor) lives in
//! `corpus/behavior/runtime-extent-itera/`. What stays here is the lowering
//! fact it rests on: a literal extent folds to a constant bound with no
//! carrier read, and a run-time extent reads `tensor_shape`.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::{MirLoweringOptions, dump_program, lower_analyzed_unit};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

/// Corpus-style English source: the TOML head selects the code locale.
fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn dump(source: &str) -> String {
    let source = english(source);
    let unit = analyze_source(&session(), "runtime-extent-itera.fab", &source, AnalyzeRequest::default())
        .expect("runtime-extent itera source analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|error| panic!("runtime-extent itera must lower: {error:?}"));
    dump_program(lowered.validated.program())
}

#[test]
fn literal_extent_loop_keeps_literal_bounds_and_runtime_extent_reads_the_carrier() {
    let literal = dump(
        r"
main {
    let tf32[2, 3] a ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ tf32[2, 3]
    mut signed acc ← 0
    for from a at [i, j] let c { acc ← acc + i * 10 + j }
    print acc
}
",
    );
    assert!(
        !literal.contains("tensor_shape"),
        "a literal extent folds to a constant bound with no carrier read: {literal}"
    );

    let runtime = dump(
        r"
fn rt(signed v) → signed { return v }
main {
    let signed n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, size n] a ← flat ↦ tf32[2, size n]
    mut signed acc ← 0
    for from a at [i, j] let c { acc ← acc + i * 10 + j }
    print acc
}
",
    );
    assert!(
        runtime.contains("tensor_shape"),
        "a runtime extent is read from the carrier shape: {runtime}"
    );
}

#[test]
fn mixed_literal_and_runtime_extent_loop_validates_index_list() {
    let source = r"
fn rt(signed v) → signed { return v }
main {
    let signed n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, size n] a ← flat ↦ tensor<f32, [2, size n]>
    mut f32 total ← 0.0
    mut signed coordinates ← 0
    for from a at [i, j] let c {
        total ← total + c
        coordinates ← coordinates + i * 10 + j
    }
    print total
    print coordinates
}
";
    let dumped = dump(source);
    assert!(dumped.contains("tensor_get"), "mixed shaped loop emits tensor_get: {dumped}");
}

#[test]
fn host_runtime_coordinate_conversions_validate_in_mir() {
    let source = r"
fn rt(signed v) → signed { return v }
main {
    let signed n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← flat ↦ tensor<f32, [size n]>
    mut f32 total ← 0.0
    for from a at [j] let c {
        total ← total + (j ↦ f32) + c
    }
    print total
}
";
    let dumped = dump(source);
    assert!(dumped.contains("convert"), "host coordinate conversions emit convert: {dumped}");
}

#[test]
fn host_coordinate_conversions_validate_in_mir() {
    let source = r"
fn rt(signed v) → signed { return v }

fn sum_generic<float F, unsigned U, size N>(tensor<F, [N]> src) → F {
    mut F acc ← 0.0
    for from src at [j] let c {
        let U p ← j
        acc ← acc + (j ↦ F) + (p ↦ F) + c
    }
    return acc
}

main {
    let signed n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← flat ↦ tensor<f32, [size n]>
    mut f32 s32 ← 0.0
    mut f64 s64 ← 0.0
    for from a at [j] let c {
        s32 ← s32 + (j ↦ f32) + c
        s64 ← s64 + (j ↦ f64)
    }
    let f32 g32 ← sum_generic<f32, u32, size n>(a)
    print s32
    print s64
    print g32
}
";
    let dumped = dump(source);
    assert!(dumped.contains("convert"), "host coordinate conversions emit convert: {dumped}");
}

#[test]
fn numeric_host_runtime_size_specializations_keep_formal_witnesses() {
    let source = english(
        r"
fn rt(signed v) → signed { return v }
fn sum_generic<float F, unsigned U, size N>(tensor<F, [N]> src) → F {
    mut F acc ← 0.0
    for from src at [j] let c {
        let U p ← j
        acc ← acc + (j ↦ F) + (p ↦ F) + c
    }
    return acc
}
main {
    let signed n ← rt(3)
    let list<f32> xs ← [1.0, 2.0, 3.0]
    let list<f64> ys ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← xs ↦ tensor<f32, [size n]>
    let tf64[size n] b ← ys ↦ tensor<f64, [size n]>
    print sum_generic<f32, u32, size n>(a)
    print sum_generic<f64, u64, size n>(b)
}
",
    );
    let config = Config::default().with_target(Target::MirClif);
    let mut unit = analyze_source(
        &Session::new(config.clone()),
        "runtime-extent-itera.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    crate::driver::qualify_for_target(&mut unit, &config, "runtime-extent-itera.fab", &source).unwrap();
    let functions: Vec<_> = unit.hir.items.iter().filter(|item| {
        matches!(&item.kind, crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name).starts_with("sum_generic__"))
    }).collect();
    assert_eq!(functions.len(), 2);
    for function in functions {
        let bindings = &unit.shape_obligations.function_size_bindings[&function.def_id];
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].parameter, 0);
        assert!(matches!(
            unit.types.get_index(bindings[0].witness),
            crate::semantic::IndexExpr::Runtime(crate::semantic::RuntimeExtentId::FunctionParameterAxis {
                parameter: 0,
                axis: 0
            })
        ));
    }
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("specializations lower");
}

#[test]
fn numeric_host_specialization_preserves_repeated_extent_entry_checks() {
    let source = english(
        r"
fn first<float F, size N>(tensor<F, [N]> a, tensor<F, [N]> b) → F {
    return a[[0]] + b[[0]]
}
main {
    let tf32[2] a ← [1.0, 2.0] ↦ tf32[2]
    print first<f32, size 2>(a, a)
}
",
    );
    let config = Config::default().with_target(Target::MirClif);
    let mut unit = analyze_source(
        &Session::new(config.clone()),
        "runtime-extent-itera.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    crate::driver::qualify_for_target(&mut unit, &config, "runtime-extent-itera.fab", &source).unwrap();
    let function = unit.hir.items.iter().find(|item| matches!(&item.kind, crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name).starts_with("first__"))).expect("numeric specialization");
    let relations = &unit.shape_obligations.functions[&function.def_id];
    assert!(
        relations
            .iter()
            .any(|relation| relation.boundary == crate::semantic::ShapeRelationBoundary::FunctionEntry)
    );
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("entry checks lower");
}

#[test]
fn numeric_host_return_relations_do_not_reuse_stale_expression_ids() {
    let source = english(
        r"
fn convert<float F, size N, size M>(tensor<F, [N]> carrier, tensor<F, [M]> values) → tensor<F, [N]> {
    return values
}
main {
    let tf32[2] a ← [1.0, 2.0] ↦ tf32[2]
    let tf32[2] b ← convert<f32, size 2, size 2>(a, a)
    print b
}
",
    );
    let config = Config::default().with_target(Target::MirClif);
    let mut unit = analyze_source(
        &Session::new(config.clone()),
        "runtime-extent-itera.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    let has_return = unit
        .shape_obligations
        .functions
        .values()
        .flatten()
        .any(|relation| relation.boundary == crate::semantic::ShapeRelationBoundary::FunctionReturn);
    assert!(has_return, "fixture must require a return relation");
    crate::driver::qualify_for_target(&mut unit, &config, "runtime-extent-itera.fab", &source).unwrap();
    let function = unit.hir.items.iter().find(|item| matches!(&item.kind, crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name).starts_with("convert__"))).expect("numeric specialization");
    assert!(
        !unit
            .shape_obligations
            .function_size_bindings
            .contains_key(&function.def_id)
    );
}

#[test]
fn numeric_host_with_expression_shape_checks_keeps_missing_witness_refusal() {
    let source = english(
        r"
fn pair<size N>(tf32[N] a, tf32[N] b) → f32 { return a[[0]] + b[[0]] }
fn outer<float F, size N, size M>(tf32[N] a, tf32[M] b, F value) → f32 {
    return pair(a, b)
}
fn rt(signed x) → signed { return x }
main {
    let signed n ← rt(2)
    let list<f32> xs ← [1.0, 2.0]
    let tf32[size n] a ← xs ↦ tf32[size n]
    print outer<f32, size n, size n>(a, a, 1.0)
}
",
    );
    let config = Config::default().with_target(Target::MirClif);
    let mut unit = analyze_source(
        &Session::new(config.clone()),
        "runtime-extent-itera.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    assert!(!unit.shape_obligations.calls.is_empty(), "fixture needs a call shape check");
    crate::driver::qualify_for_target(&mut unit, &config, "runtime-extent-itera.fab", &source).unwrap();
    let function = unit.hir.items.iter().find(|item| matches!(&item.kind, crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name).starts_with("outer__"))).expect("numeric specialization");
    assert!(
        !unit
            .shape_obligations
            .function_size_bindings
            .contains_key(&function.def_id)
    );
    let errors = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect_err("unmapped expression checks must not be admitted");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "invalid_mir_runtime_generic_shape_has_no_stable_formal_carrier_witness"),
        "{errors:?}"
    );
}
