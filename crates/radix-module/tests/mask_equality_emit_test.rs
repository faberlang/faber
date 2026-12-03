#![cfg(feature = "hir-rust")]

#[test]
fn mask_equality_emit_corpus() {
    use radix_module::codegen::Target;
    for (shape, case) in [
        (
            "matrix",
            include_str!("../../../corpus/reference/operator-group/matrix/lift-compare.fab"),
        ),
        (
            "tensor",
            include_str!("../../../corpus/reference/operator-group/tensor/lift-compare.fab"),
        ),
        (
            "vector",
            include_str!("../../../corpus/reference/operator-group/vector/lift-compare.fab"),
        ),
    ] {
        let source = case
            .split("+++ faber\n")
            .nth(1)
            .unwrap()
            .split("+++ text stdout")
            .next()
            .unwrap();
        let source = source
            .lines()
            .filter(|line| !line.contains("console.out") && !line.contains("import from \"norma:console\""))
            .collect::<Vec<_>>()
            .join("\n");
        let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
        let result = radix_module::program::compile_cli_source("lift-compare.fab", &program, Target::HirRust);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error),
            "{shape}: {:?}",
            result.diagnostics
        );
        let Some(radix_module::Output::Rust(output)) = result.output else {
            panic!("{shape}: {:?}", result.diagnostics)
        };
        let code = &output.code;
        assert!(!code.contains(".eq(") && !code.contains(".neq("), "{shape}: {code}");
        if shape == "tensor" {
            let equal = code
                .lines()
                .find(|line| line.contains("let l_level:"))
                .unwrap();
            let unequal = code
                .lines()
                .find(|line| line.contains("let l_unlike:"))
                .unwrap();
            assert!(equal.contains(".convert_elements(|__x0|") && equal.contains(" == "), "{equal}");
            assert!(
                unequal.contains(".lift_with(") && unequal.contains("|__x0, __x1|") && unequal.contains(" != "),
                "{unequal}"
            );
        } else {
            let prefix = if shape == "matrix" { "cell" } else { "lane" };
            for (name, op) in [("equal", " == "), ("apart", " != ")] {
                let body = code
                    .split(&format!("fn {prefix}_{name}("))
                    .nth(1)
                    .unwrap()
                    .split("\n}")
                    .next()
                    .unwrap();
                assert!(body.contains("std::array::from_fn") && body.contains(op), "{body}");
            }
        }
    }
}

#[test]
fn mask_equality_emit_mixed_lanes_refused() {
    let source = r#"+++
locale = "en"
+++
fn mixed(tensor<f32, [2, 2]> a, int b) → tensor<bool, [2, 2]> {
    return a.eq(b)
}
main {}
"#;
    let result = radix_module::program::compile_cli_source("mixed.fab", source, radix_module::codegen::Target::HirRust);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E1765")
                && d.args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet")),
        "{:?}",
        result.diagnostics
    );
}
