use super::reject_unbounded_integer;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn exempt_targets_pass_and_non_exempt_refuse_shared_inf_gate() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::Inf);

    assert!(reject_unbounded_integer(&types, Target::HirPython).is_ok());
    assert!(reject_unbounded_integer(&types, Target::MirWasm).is_ok());
    assert!(reject_unbounded_integer(&types, Target::HirC).is_err());
}

#[test]
fn rational_route_matrix_refuses_named_targets() {
    use super::{reject_rational_route, reject_rational_type};
    let empty = TypeTable::new();
    for shape in ["signature", "nested", "expression"] {
        let mut types = TypeTable::new();
        let rational = types.rational();
        if shape == "nested" {
            let nested = types.option(rational);
            types.map(rational, nested);
        } else if shape == "signature" {
            types.function(radix_types::FuncSig {
                type_params: vec![],
                params: vec![],
                ret: rational,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            });
        }
        for &target in Target::ALL {
            assert!(reject_rational_type(&empty, target).is_ok());
            let result = reject_rational_type(&types, target);
            if matches!(target, Target::HirFhir | Target::HirFaber) {
                assert!(result.is_ok());
            } else {
                let error = result.unwrap_err();
                for (name, value) in [
                    ("issue", "rational_type_target_unsupported_not_yet"),
                    ("type", "rational"),
                    ("target", target.as_str()),
                ] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == name && arg.value == value),
                        "{target}: {name}"
                    );
                }
            }
        }
        for route in [
            "rust",
            "ts",
            "go",
            "python",
            "c",
            "swift",
            "haskell",
            "llvm",
            "wasm-text",
            "wasm",
            "sexp",
            "fortran",
            "odin",
            "pascal",
            "cobol",
        ] {
            assert!(reject_rational_route(&types, route, true).is_ok());
            let error = reject_rational_route(&types, route, false).unwrap_err();
            for (name, value) in [
                ("issue", "rational_type_target_unsupported_not_yet"),
                ("type", "rational"),
                ("target", route),
            ] {
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value)
                );
            }
            assert!(reject_rational_route(&empty, route, false).is_ok());
        }
    }
}

#[test]
fn plugin_inf_admission_is_limited_to_rust_wasm_isa_and_python_routes() {
    use super::reject_unbounded_integer_for_plugin;
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    assert!(reject_unbounded_integer_for_plugin(&types, "rust", "faber-emit-rust").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "wasm", "faber-emit-wasm").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "wasm-text", "faber-emit-wasm").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "isa", "faber-emit-isa").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "python", "faber-emit-python").is_ok());
    for (target, plugin) in [
        ("rust", "other"),
        ("wasm", "other"),
        ("wasm-text", "other"),
        ("isa", "other"),
        ("python", "other"),
        ("ts", "faber-emit-rust"),
        ("ts", "faber-emit-wasm"),
        ("ts", "faber-emit-isa"),
        ("ts", "faber-emit-python"),
        ("ts", "faber-emit-ts"),
        ("c", "faber-emit-c"),
        ("swift", "faber-emit-swift"),
    ] {
        assert!(
            reject_unbounded_integer_for_plugin(&types, target, plugin).is_err(),
            "{target} {plugin}"
        );
        assert!(reject_unbounded_integer_for_plugin(&TypeTable::new(), target, plugin).is_ok());
    }
}
