//! Regression coverage for tensor indexing, arithmetic, reduction, and matmul typecheck rules.
//!
//! These tests lock the typecheck behaviour for tensor element access (`accipe`),
//! shape inference (`structa` / `crea`), elementwise arithmetic, broadcast
//! unification, reductions (`summa` / `media`), and matrix multiplication.

fn rejects_with_id(source: &str, id: radix_diagnostics::DiagnosticId) {
    crate::test_support::assert_rejects_with_id_la(source, id);
}

fn has_static_two_by_two_shape(
    result: &crate::test_support::AnalyzedFixture,
    ty: crate::TypeId,
) -> bool {
    let radix_types::Type::Tensor(_, shape) = result.types.get(ty) else {
        return false;
    };
    let crate::IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
        return false;
    };
    dims.len() == 2
        && dims
            .iter()
            .all(|dim| matches!(result.types.get_index(*dim), crate::IndexExpr::Literal(2)))
}

#[test]
fn mutable_shape_list_initializer_witness_is_not_used_after_mutation() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"main {
    mut list<int> dimensions ← [2, 2]
    dimensions[0] ← 3
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, size dimensions> direct ← data ↦ tensor<f32, size dimensions>
    let list<int> alias ← dimensions
    let tensor<f32, size alias> copied ← data ↦ tensor<f32, size alias>
    let tensor<f32, [2, 2]> base ← data ↦ tensor<f32, [2, 2]>
    let tensor<f32, size dimensions> reshaped ← base.reshape(dimensions)
}
"#,
        config,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let local_types = crate::test_support::entry_local_tys(&result);
    for (name, index) in [("direct", 2), ("copied", 4), ("reshaped", 6)] {
        assert!(
            !has_static_two_by_two_shape(&result, local_types[index]),
            "{name} incorrectly retained the mutable initializer shape [2, 2]"
        );
    }
}

#[test]
fn immutable_shape_list_still_infers_shape_after_a_function_call() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"fn do_nothing() { }

main {
    let list<int> dimensions ← [2, 2]
    do_nothing()
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2, 2]> base ← data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 2]> reshaped ← base.reshape(dimensions)
}
"#,
        config,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let local_types = crate::test_support::entry_local_tys(&result);
    assert!(
        has_static_two_by_two_shape(&result, local_types[3]),
        "immutable literal shape witness should survive the function call"
    );
}

// --- tensor arithmetic glyphs (exact shape, explicit expansion) ---

// --- tensor reductions (Commit B: sum / media) ---

// --- tensor matmul (Commit C: linear algebra) ---

// --- symbolic shape contracts (Phase 2A: magnitudo shape params) ---
// These pin the shape-changing contract surface consuming `IndexExpr::Param`
// dims in generic bodies (the `sdpa-full` / `broadcast-symbolic` /
// `reduce-symbolic` repro shapes).

#[test]
fn tensor_divide_en_surface_preserves_same_generic_shape() {
    // Match Gradus math.fab's English surface and the real non-la intrinsic
    // canonicalization path, not registry-direct Latin spelling.
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"@ kernel
@ public
fn divide_sym<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
    return a.divided(b)
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "Gradus' en-surface generic divide must preserve [M,N]: {:?}",
        result.diagnostics
    );
}

#[test]
fn generic_tensor_call_keeps_immutable_scalar_shape_witness_and_carrier_guards() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"fn keep_first<size M, size N>(tensor<f32, [M, N]> left, tensor<f32, [M, N]> right) → tensor<f32, [M, N]> {
    return left
}

main {
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let int n ← data.length() / 2
    let int m ← data.length() / 2
    let tensor<f32, [size n, size n]> source ← data ↦ tensor<f32, [size n, size n]>
    let tensor<f32, [size m, size n]> other ← data ↦ tensor<f32, [size m, size n]>
    let tensor<f32, [size n, size n]> result ← keep_first(source, other)
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "generic result shape should retain immutable scalar identity: {:?}",
        result.diagnostics
    );

    let guarded_axes: std::collections::BTreeSet<_> = result
        .shape_obligations
        .calls
        .values()
        .flatten()
        .filter_map(|relation| {
            let crate::index::IndexExpr::Runtime(radix_types::RuntimeExtentId::CallArgumentAxis {
                argument,
                axis,
            }) = result.types.get_index(relation.left)
            else {
                return None;
            };
            matches!(
                result.types.get_index(relation.right),
                crate::index::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(_))
            )
            .then_some((*argument, *axis))
        })
        .collect();
    assert_eq!(
        guarded_axes,
        std::collections::BTreeSet::from([(0, 0), (0, 1), (1, 0), (1, 1)]),
        "each runtime carrier axis must still be checked against the stable size witness"
    );

    let second_argument_axis_zero_witnesses: std::collections::BTreeSet<_> = result
        .shape_obligations
        .calls
        .values()
        .flatten()
        .filter_map(|relation| {
            let crate::index::IndexExpr::Runtime(radix_types::RuntimeExtentId::CallArgumentAxis {
                argument: 1,
                axis: 0,
            }) = result.types.get_index(relation.left)
            else {
                return None;
            };
            match result.types.get_index(relation.right) {
                crate::index::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(
                    def_id,
                )) => Some(def_id.0),
                _ => None,
            }
        })
        .collect();
    assert_eq!(
        second_argument_axis_zero_witnesses.len(),
        2,
        "the second argument's physical extent and repeated generic extent remain separate runtime checks"
    );
}

// --- U1 head-axis: batched rank-3/4 matmul admission (leading head axes) ---

// --- S0-G8: vector lane access ---

// --- U2 head-axis: batched additive-masked softmax (rank-3/4) ---

#[test]
fn vector_constant_lane_index_rejects_provable_oob_and_negative() {
    for index in ["3", "-1"] {
        rejects_with_id(
            &format!(
                r"incipit {{
  sit vector<f32, magnitudo 3> v ← [1.0, 2.0, 3.0] ↦ vector<f32, magnitudo 3>
  nota v[{index}]
}}"
            ),
            radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        );
    }
}

#[test]
fn tensor_constructor_shape_affine_scalar_expression_matches_annotation() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(
        r#"fn runtime_size(int value) → int {
    return value
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0]
    let int n ← runtime_size(4)
    let tensor<f32, [size (n - 1)]> dynamic ← flat ↦ tensor<f32, [size (n - 1)]>
}
"#,
        config,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn computed_index_arithmetic_keeps_the_i64_slot_type() {
    crate::test_support::assert_accepts_la(
        r"incipit {
    varia tensor<numerus, [3]> rows ← vacua
    varia tensor<numerus, [3, 4]> grid ← vacua
    itera ex rows apud [i] filum lane sit value {
        itera ab 0 ‥ 3 sit j {
            grid[[i, j + 1]] ← value + 1
            grid.ponde([i, j + 1], value + 1)
            sit numerus next ← grid.accipe([i, j + 1])
            grid[[i, j]] ← next
        }
    }
}",
    );
}

#[test]
fn computed_scalar_tensor_index_read_and_write() {
    crate::test_support::assert_accepts_la(
        r"incipit {
    varia tensor<numerus, [4]> values ← vacua
    sit numerus i ← 2
    values[i - 1] ← 7
    sit numerus result ← values[i - 1]
}",
    );
    rejects_with_id(
        r"incipit {
    sit tensor<numerus, [2, 2]> values ← vacua
    sit numerus i ← 1
    nota values[i - 1]
}",
        radix_diagnostics::DiagnosticId::TensorScalarIndexRank,
    );
    rejects_with_id(
        r"incipit {
    sit tensor<numerus, [4]> values ← vacua
    nota values[1.0 + 2.0]
}",
        radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
    );
}

#[test]
fn integer_target_cross_entropy_is_refused_with_its_own_issue() {
    // The ruled integer-target overload passes class IDs as a rank-one
    // i32/u32 tensor. The dense peer row must keep rejecting it, and the
    // recognized spelling answers with the overload's dedicated refusal
    // instead of the generic peer mismatch.
    rejects_with_id(
        r"functio amittit(tf32[2, 3] logits, tensor<i32, [2]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
        radix_diagnostics::DiagnosticId::TensorCrossEntropyIntegerLoweringNotYet,
    );
}

#[test]
fn u32_integer_target_cross_entropy_is_refused_with_its_own_issue() {
    rejects_with_id(
        r"functio amittit(tf32[2, 3] logits, tensor<u32, [2]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
        radix_diagnostics::DiagnosticId::TensorCrossEntropyIntegerLoweringNotYet,
    );
}

#[test]
fn dense_cross_entropy_peer_dispatch_is_unchanged() {
    // A numeric peer still reaches the dense row: no overload issue fires
    // and the call is accepted.
    crate::test_support::assert_accepts_la(
        r"functio amittit(tf32[2, 3] logits, tf32[2, 3] targets) → f32 {
    redde logits.cross_entropy(targets)
}
incipit {}",
    );
}

#[test]
fn integer_cross_entropy_rejects_invalid_shapes_and_types() {
    use radix_diagnostics::DiagnosticId;
    for (source, expected) in [
        (
            r"functio amittit(tf32[3, 4] logits, tensor<i32, [2]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
            DiagnosticId::IncompatibleTensorIndex,
        ),
        (
            r"functio amittit(tf32[4] logits, tensor<u32, [2]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
            DiagnosticId::SemanticArgumentTypeMismatch,
        ),
        (
            r"functio amittit(tf32[2, 4] logits, tensor<i16, [2]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
            DiagnosticId::SemanticArgumentTypeMismatch,
        ),
        (
            r"functio amittit(tf32[2, 4] logits, tensor<i32, [2, 4]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
            DiagnosticId::SemanticArgumentTypeMismatch,
        ),
    ] {
        rejects_with_id(source, expected);
    }
}

#[test]
fn integer_cross_entropy_batch_check_uses_localized_method_lookup() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r"fn loss(tensor<f32, [3, 4]> logits, tensor<u32, [2]> ids) → f32 {
    return logits.cross_entropy(ids)
}
main {}",
        config,
    );
    assert!(
        result.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn integer_cross_entropy_symbolic_batch_agreement_has_no_shape_diagnostic() {
    let result = crate::test_support::analyze_source_la(
        r"functio amittit<magnitudo B>(tf32[B, 4] logits, tensor<i32, [B]> ids) → f32 {
    redde logits.cross_entropy(ids)
}
incipit {}",
    );
    assert!(
        result.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::TensorCrossEntropyIntegerLoweringNotYet)),
        "{:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|error| matches!(
            error.diagnostic_id,
            Some(
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex
                    | radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch
            )
        )),
        "{:?}",
        result.diagnostics
    );
}
