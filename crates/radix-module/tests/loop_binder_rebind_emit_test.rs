#![cfg(feature = "hir-rust")]

fn compile_case(case: &str) -> String {
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
    let result =
        radix_module::program::compile_cli_source("loop.fab", &program, radix_module::codegen::Target::HirRust);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(radix_diagnostics::Diagnostic::is_error),
        "{:?}",
        result.diagnostics
    );
    let Some(radix_module::Output::Rust(output)) = result.output else {
        panic!("{:?}", result.diagnostics)
    };
    output.code
}

#[test]
fn loop_binder_rebind_emit_original() {
    let code = compile_case(include_str!(
        "../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab"
    ));
    assert!(code.contains(".iter_mut()"), "{code}");
    assert!(code.contains("std::rc::Rc::new(move "), "{code}");
    assert!(code.contains(" = l_outer.clone(); l_x = &mut __faber_loop_rebind_"), "{code}");
    assert!(!code.contains("*l_x = "), "{code}");
}

#[test]
fn loop_binder_rebind_emit_branch() {
    let code = compile_case(include_str!(
        "../../../corpus/reference/modifier/purus/closure-loop-binder-rebind-branch.fab"
    ));
    let declaration = code.find("let mut __faber_loop_rebind_").expect(&code);
    let branch = code.find("if ").expect(&code);
    let clone = code
        .find(" = l_outer.clone(); l_x = &mut __faber_loop_rebind_")
        .expect(&code);
    let rebind = code.find("l_x = &mut ").expect(&code);
    assert!(declaration < branch && branch < clone && clone < rebind, "{code}");
    assert!(!code.contains("*l_x = "), "{code}");
}

#[test]
fn loop_binder_rebind_emit_unsupported_source_refused() {
    let case = include_str!("../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let source = source.replace("x ← outer", "x ← Holder { value = 20 }");
    let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
    let result =
        radix_module::program::compile_cli_source("loop.fab", &program, radix_module::codegen::Target::HirRust);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E1765")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "mutable_loop_binder_rebind_source_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn loop_binder_rebind_emit_impure_capture_refused() {
    let case = include_str!("../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap()
        .replace("capture pure", "capture");
    let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
    let result =
        radix_module::program::compile_cli_source("loop.fab", &program, radix_module::codegen::Target::HirRust);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E1765")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "mutable_loop_binder_rebind_source_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn loop_binder_rebind_emit_read_only_iteration_unchanged() {
    let case = include_str!("../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab");
    let source = case.replace(
        "for from xs let mut x {\n            x.value ↑\n            total ← total + x.value\n            x ← outer\n        }",
        "for from xs let x {\n            total ← total + x.value\n        }",
    );
    let code = compile_case(&source);
    assert!(!code.contains(".iter_mut()"), "{code}");
    assert!(!code.contains("__faber_loop_rebind_"), "{code}");
}

#[test]
fn loop_binder_rebind_emit_shared_capture_refused() {
    let case = include_str!("../../../corpus/reference/modifier/purus/closure-loop-binder-fresh-mutation.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap()
        .replace("    print read()", "    outer.value ↑\n    print read()");
    let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
    let result =
        radix_module::program::compile_cli_source("loop.fab", &program, radix_module::codegen::Target::HirRust);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E1765")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "mutable_loop_binder_rebind_source_not_yet")),
        "{:?}",
        result.diagnostics
    );
}
