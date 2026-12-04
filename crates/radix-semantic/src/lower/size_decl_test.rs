use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_target::Target;

#[test]
fn interface_assoc_size_rows_lower_into_hir() {
    // Bodyless contract rows survive HIR lowering (HirInterface::sizes) in
    // source order; resolution and conformance arrive with the projection
    // work, so this pins only the kept surface.
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "interface Forma {\n    const size N\n    fn lege() → int\n}\n\nfn main() {\n    print 0\n}\n",
        config,
    );
    assert!(
        !result.is_ok()
            && result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::InterfaceAssocSizeUnsupportedNotYet)),
        "associated size rows must be refused: {:?}",
        result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("hir");
    let interface = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Interface(interface)
                if result.interner.resolve(interface.name) == "Forma" =>
            {
                Some(interface)
            }
            _ => None,
        })
        .expect("interface item");
    let names: Vec<&str> = interface
        .sizes
        .iter()
        .map(|size| result.interner.resolve(size.name))
        .collect();
    assert_eq!(names, vec!["N"]);
}

#[test]
fn let_size_witness_is_an_annotation_literal_and_generic_call_extent() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn keep_first<size M, size N>(tensor<f32, [M, N]> left, tensor<f32, [M, N]> right) → tensor<f32, [M, N]> {\n    return left\n}\n\nfn main() {\n    let int rows ← 2\n    let size R ← rows\n    let tf32[R, 2] tensor ← tf32[R, 2] {}\n    let tf32[R, 2] inferred ← keep_first(tensor, tensor)\n    print inferred.shape().get(0)\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "let size witness must flow through annotation, constructor extent, and generic call: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .result
            .types
            .resolved_generic_calls
            .iter()
            .any(|call| {
                call.bindings
                    .iter()
                    .any(|binding| result.interner.resolve(binding.name) == "M")
                    && call
                        .bindings
                        .iter()
                        .any(|binding| result.interner.resolve(binding.name) == "N")
            }),
        "the size-generic call should infer both dimension bindings"
    );
}

#[test]
fn mutable_int_is_not_a_dimension_witness() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let mutable = analyze_source_with_config(
        "fn main() {\n    mut int R ← 2\n    let tf32[R] value ← tf32[R] {}\n}\n",
        config,
    );
    assert!(
        mutable.diagnostics.iter().any(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::AnnotationExtentBareValueName)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "name" && arg.value == "R")
        }),
        "mutable int remains inadmissible as a dimension: {:?}",
        mutable.diagnostics
    );
}

#[test]
fn size_decl_binds_immutable_value() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result =
        analyze_source_with_config("fn main() {\n    let size H ← 3\n    print H\n}\n", config);
    assert!(
        result.is_ok(),
        "expected green, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn size_decl_rejects_negative_literal() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result =
        analyze_source_with_config("fn main() {\n    let size H ← -3\n    print H\n}\n", config);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::SizeLiftNegative)),
        "expected size_lift_negative, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn module_static_size_resolves_in_forward_callable_tensor_extents() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack"),
    );
    let result = analyze_source_with_config(
        r#"fn identity(tensor<f32, [N]> input) → tensor<f32, [N]> {
    return input
}

const size N = 4

main {
    let tensor<f32, [4]> input ← tensor<f32, [4]> {}
    let tensor<f32, [4]> output ← identity(input)
    print output.shape().get(0)
    print N
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "module-level static size must resolve in callable tensor extents: {:?}",
        result.diagnostics
    );
}

#[test]
fn static_size_folds_in_tensor_shape() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn main() {\n    const size N = 64\n    mut tf32[N, 2] values ← tf32[N, 2] {}\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "expected static size to fold, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn static_size_affine_extent_checks() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn main() {\n    const size N = 3\n    let list<f32> zeros ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n    do {\n        mut tf32[N + 1, 2] values ← zeros ↦ tf32[N + 1, 2]\n    }\n    catch err {\n    }\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "expected static affine extent N + 1 to fold to 4, got: {:?}",
        result.diagnostics
    );
}

// Z1 affine store: a provably negative static affine extent
// (`const size N = 0` then `tf32[N - 1, 2]`) raises size_lift_negative
// at this store. The checker folds the static value (typecheck static_size_values)
// into the affine extent's lift obligation.
#[test]
fn static_size_affine_extent_rejects_provably_negative() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn main() {\n    const size N = 0\n    let list<f32> zeros ← [0.0, 0.0]\n    mut tf32[N - 1, 2] values ← zeros ↦ tf32[N - 1, 2]\n}\n",
        config,
    );
    assert!(
        result.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SizeLiftNegativeOperand)),
        "expected size_lift_negative at the N - 1 store, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn runtime_size_affine_extent_checks() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn probe(i32 h) {\n    let size H ← h\n    let list<f32> zeros ← [0.0, 0.0]\n    do {\n        mut tf32[H + 1] values ← zeros ↦ tf32[H + 1]\n    }\n    catch err {\n    }\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "expected runtime affine extent H + 1 to check, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn class_assoc_size_supplies_remain_refused_until_specialization_is_available() {
    for source in [
        "genus P { fixum magnitudo N = 4 }",
        "genus P<magnitudo M> { fixum magnitudo N = M }",
    ] {
        crate::test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::InterfaceAssocSizeUnsupportedNotYet,
        );
    }
}

#[test]
fn assoc_size_owner_param_resolution_keeps_temporary_refusal() {
    for source in [
        "class P<size D> { const size D = D }",
        "class P<size M> { const size N = M }",
    ] {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        );
        let result = analyze_source_with_config(source, config);
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::InterfaceAssocSizeUnsupportedNotYet)),
            "temporary refusal must remain: {:?}",
            result.diagnostics
        );
        assert!(
            !result.diagnostics.iter().any(
                |d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)
            ),
            "owner size parameter must resolve in the initializer: {:?}",
            result.diagnostics
        );
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::DuplicateDefinition)),
            "owner size must not collide with its supply: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn assoc_size_initializer_does_not_bind_its_own_name() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config("class P { const size N = N }", config);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)),
        "self-reference must not resolve to the new field: {:?}",
        result.diagnostics
    );
}

#[test]
fn assoc_size_still_collides_with_non_size_owner_param() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config("class P<N> { const size N = 4 }", config);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::DuplicateDefinition)),
        "non-size owner parameter must still collide: {:?}",
        result.diagnostics
    );
}
