use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_target::Target;

#[test]
fn interface_assoc_size_rows_lower_into_hir() {
    // Bodyless contract rows survive HIR lowering (HirInterface::sizes) in
    // source order and are accepted: an implementing genus satisfies a row
    // with a checked supply, and an omitted one is reported by conformance.
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "interface Forma {\n    const size N\n    fn lege() → signed\n}\n\nfn main() {\n    print 0\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "associated size rows must be accepted: {:?}",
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
        "fn keep_first<size M, size N>(tensor<f32, [M, N]> left, tensor<f32, [M, N]> right) → tensor<f32, [M, N]> {\n    return left\n}\n\nfn main() {\n    let signed rows ← 2\n    let size R ← rows\n    let tf32[R, 2] tensor ← tf32[R, 2] {}\n    let tf32[R, 2] inferred ← keep_first(tensor, tensor)\n    print inferred.shape().get(0)\n}\n",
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
fn let_size_from_unsigned_flows_through_generic_call_assign() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(
        "fn keep_first<size H, size C>(tensor<f32, [H, C]> left, tensor<f32, [H, C]> right) → tensor<f32, [H, C]> {\n    return left\n}\n\nfn main() {\n    let unsigned context ← 64\n    let size C ← context\n    let tensor<f32, [15, size C]> sc ← tensor<f32, [15, size C]> {}\n    mut tensor<f32, [15, size C]> pr ← tensor<f32, [15, size C]> {}\n    pr ← keep_first(sc, sc)\n    print pr.shape().get(0)\n}\n",
        config,
    );
    assert!(
        result.is_ok(),
        "let size from unsigned must flow through annotation, constructor, generic call, and assign: {:?}",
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
                    .any(|binding| result.interner.resolve(binding.name) == "H")
                    && call
                        .bindings
                        .iter()
                        .any(|binding| result.interner.resolve(binding.name) == "C")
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
        "fn main() {\n    mut signed R ← 2\n    let tf32[R] value ← tf32[R] {}\n}\n",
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
        "mutable signed remains inadmissible as a dimension: {:?}",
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
fn assoc_size_supply_rows_accept_literal_and_forwarded_forms() {
    for (source, expected_supply) in [
        ("genus P { fixum magnitudo N = 4 }", "4"),
        ("genus P<magnitudo M> { fixum magnitudo N = M }", "M"),
    ] {
        let result = crate::test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "checked supplies must be accepted: {:?}",
            result.diagnostics
        );
        let hir = result.result.hir.as_ref().expect("hir");
        let def_id = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Struct(struct_item)
                    if result.interner.resolve(struct_item.name) == "P" =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("genus item");
        let rows = result
            .result
            .resolver
            .assoc_size_supplies(def_id)
            .expect("local supplies available");
        assert_eq!(rows.len(), 1, "one row per supply: {source}");
        assert_eq!(result.interner.resolve(rows[0].name), "N");
        match rows[0].supply {
            crate::scope::AssocSizeSupply::Literal(value) => {
                assert_eq!(value.to_string(), expected_supply, "{source}");
            }
            crate::scope::AssocSizeSupply::ParamRef(symbol) => {
                assert_eq!(result.interner.resolve(symbol), expected_supply, "{source}");
            }
        }
    }
}

#[test]
fn assoc_size_owner_param_resolution_forwards_the_supply() {
    for (source, row_name, forwarded) in [
        ("class P<size D> { const size D = D }", "D", "D"),
        ("class P<size M> { const size N = M }", "N", "M"),
    ] {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        );
        let result = analyze_source_with_config(source, config);
        assert!(
            result.is_ok(),
            "owner size parameters must forward: {:?}",
            result.diagnostics
        );
        let hir = result.result.hir.as_ref().expect("hir");
        let def_id = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Struct(struct_item)
                    if result.interner.resolve(struct_item.name) == "P" =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("genus item");
        let rows = result
            .result
            .resolver
            .assoc_size_supplies(def_id)
            .expect("local supplies available");
        assert_eq!(rows.len(), 1, "one row per supply: {source}");
        assert_eq!(
            result.interner.resolve(rows[0].name),
            row_name,
            "the row keeps its declared name: {source}"
        );
        match rows[0].supply {
            crate::scope::AssocSizeSupply::ParamRef(symbol) => {
                assert_eq!(result.interner.resolve(symbol), forwarded, "{source}");
            }
            crate::scope::AssocSizeSupply::Literal(value) => {
                panic!("expected a forwarded supply, found literal {value}: {source}");
            }
        }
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
fn assoc_size_supply_rejects_arbitrary_expressions() {
    crate::test_support::assert_rejects_with_id_and_args_la(
        "genus P { fixum magnitudo N = 2 + 2 }",
        radix_diagnostics::DiagnosticId::AssocSizeSupplyInvalid,
        &[
            radix_diagnostics::DiagnosticArg::new("size", "N"),
            radix_diagnostics::DiagnosticArg::new("genus", "P"),
        ],
    );
    crate::test_support::assert_rejects_with_id_la(
        "genus P { fixum signatus M = 3 fixum magnitudo N = M }",
        radix_diagnostics::DiagnosticId::AssocSizeSupplyInvalid,
    );
    crate::test_support::assert_rejects_with_id_la(
        "genus P { fixum magnitudo N = M }",
        radix_diagnostics::DiagnosticId::AssocSizeSupplyInvalid,
    );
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

#[test]
fn assoc_size_forwarding_does_not_enable_ordinary_const_initializers() {
    let result =
        crate::test_support::analyze_source_la("genus P<magnitudo M> { fixum signatus N = M }");
    assert!(
        !result.is_ok(),
        "ordinary const must not acquire the supply-only size frame: {:?}",
        result.diagnostics
    );
}

#[test]
fn static_size_constant_initializers() {
    fn analyze(source: &str) -> crate::test_support::AnalyzedFixture {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        analyze_source_with_config(source, config)
    }
    for source in [
        "const size N = M\nconst size P = N + 1\nconst size M = 4\nfn main() { print P\n }",
        "fn main() { const size N = 4\n const size M = N\n print M\n }",
        "fn main() { const unsigned U = 4\n const size N = U\n print N\n }",
        "fn main() { const signed X = 4\n const size N = X ↦ unsigned\n print N\n }",
        "const unsigned U = 4\nconst size N = U\nfn main() { print N\n }",
        "fn identity(tensor<f32, [N]> x) → tensor<f32, [N]> { return x }\nconst unsigned U = 4\nconst size N = U\nfn main() {}",
        "fn main() { const u32 U = 4\n const size N = U\n print N\n }",
        "fn main() { const u64 U = 4\n const size N = U\n print N\n }",
        "fn main() { const unsigned[32] U = 4\n const size N = U\n print N\n }",
        "fn main() { const signed X = 4\n const size N = X ↦ size\n print N\n }",
        "fn main() { const size N = u32(4)\n print N\n }",
        "const signed X = 4\nconst size N = X ↦ unsigned\nconst size M = N\nfn main() {}",
        "fn main() { const size N = 2 + 2\n const size M = N + 1\n print M\n }",
    ] {
        let result = analyze(source);
        assert!(result.is_ok(), "{source}: {:?}", result.diagnostics);
    }
    let result = analyze("const size A = 4\nconst size B = u32(4)\nfn main() {} ");
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let hir = result.result.hir.as_ref().unwrap();
    let values: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Constant(c)
                if ["A", "B"].contains(&result.interner.resolve(c.name)) =>
            {
                match c.value.kind {
                    radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
                        Some(value)
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    assert_eq!(values, vec![4, 4]);
    for source in [
        "fn main() { const signed X = 4\n const size N = X\n }",
        "fn main() { const signed X = 4\n const size N = X\n }",
        "fn main() { const size N = -1\n }",
        "fn main() { const unsigned U = 4\n const size N = U ↦ signed\n }",
        "fn main() { let unsigned U ← 4\n const size N = U\n }",
    ] {
        let result = analyze(source);
        let diag = result
            .diagnostics
            .iter()
            .find(|d| {
                d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SizeStaticRequiresLiteral)
            })
            .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "size_param" && arg.value == "size")
        );
    }
}
