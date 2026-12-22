use super::*;

/// Whether a recorded index term reads a call argument's first list element.
///
/// Mirrors the checker's own traversal (affine, division, and tuple children)
/// so these tests prove the recorded rows independently of the drop rule.
fn reads_call_argument_element(types: &TypeTable, index: IndexId) -> bool {
    match types.get_index(index) {
        IndexExpr::Runtime(RuntimeExtentId::CallArgumentElementAxis { .. }) => true,
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .any(|dimension| reads_call_argument_element(types, *dimension)),
        IndexExpr::Affine { base, .. } => reads_call_argument_element(types, *base),
        IndexExpr::Divide { numerator, .. } => reads_call_argument_element(types, *numerator),
        _ => false,
    }
}

/// Analyze `source` and return the fixture; panics when analysis reports errors.
fn analyzed(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    result
}

/// No call relation or call size binding may read a first list element.
fn assert_no_call_row_reads_a_first_element(result: &crate::test_support::AnalyzedFixture) {
    let obligations = &result.result.shape_obligations;
    let types = &result.result.types;
    for relations in obligations.calls.values() {
        for relation in relations {
            assert!(
                !reads_call_argument_element(types, relation.left)
                    && !reads_call_argument_element(types, relation.right),
                "call relation reads a first element: {relation:?}"
            );
        }
    }
    for bindings in obligations.call_size_bindings.values() {
        for binding in bindings {
            assert!(
                !reads_call_argument_element(types, binding.witness),
                "call size binding reads a first element: {binding:?}"
            );
        }
    }
}

/// The one recorded function size binding, by pattern.
fn single_function_binding(
    result: &crate::test_support::AnalyzedFixture,
) -> (radix_hir::DefId, RuntimeSizeBinding) {
    let rows = &result.result.shape_obligations.function_size_bindings;
    assert_eq!(rows.len(), 1, "one generic function records a size binding");
    let (function, bindings) = rows.iter().next().expect("the map entry exists");
    assert_eq!(bindings.len(), 1, "one size parameter is witnessed");
    (*function, bindings[0].clone())
}

#[test]
fn an_empty_list_argument_keeps_its_size_witness_on_the_tensor_argument() {
    let result = analyzed(
        r#"
fn fill<size C>(mut list<tensor<f32, [C, 4]>> ka, tensor<f32, [2, C]> sc) → void {
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
}

fn run(signed capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    fill(mut ka, sc)
    print ka.length()
}

main {
    run(16)
}
"#,
    );
    assert_no_call_row_reads_a_first_element(&result);

    let (_, binding) = single_function_binding(&result);
    let types = &result.result.types;
    assert!(
        matches!(
            types.get_index(binding.witness),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter: 1,
                axis: 1
            })
        ),
        "the callee reads C from the tensor formal, not the list's first element"
    );
}

#[test]
fn an_empty_list_argument_after_the_tensor_keeps_the_witness_on_the_tensor() {
    let result = analyzed(
        r#"
fn fill<size C>(tensor<f32, [2, C]> sc, mut list<tensor<f32, [C, 4]>> ka) → void {
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
    print ka.length()
}

fn run(signed capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    fill(sc, mut ka)
}

main {
    run(16)
}
"#,
    );
    assert_no_call_row_reads_a_first_element(&result);

    let (_, binding) = single_function_binding(&result);
    let types = &result.result.types;
    assert!(
        matches!(
            types.get_index(binding.witness),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter: 0,
                axis: 1
            })
        ),
        "the callee reads C from the tensor formal, not the list's first element"
    );
}

#[test]
fn a_list_without_another_carrier_still_witnesses_through_its_first_element() {
    let result = analyzed(
        r#"
fn rows<size C>(list<tensor<f32, [C, 4]>> ka) → signed {
    return C
}

fn run(signed capacity) → void {
    let size C ← capacity
    mut list<tensor<f32, [C, 4]>> ka ← empty
    let tensor<f32, [C, 4]> x ← tf32[C, 4] {}
    ka.append(x)
    print rows(ka)
}

main {
    run(16)
}
"#,
    );
    let (_, binding) = single_function_binding(&result);
    let types = &result.result.types;
    assert!(
        matches!(
            types.get_index(binding.witness),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterElementAxis {
                parameter: 0,
                axis: 0
            })
        ),
        "a list-only size witness keeps its first-element carrier"
    );
}
