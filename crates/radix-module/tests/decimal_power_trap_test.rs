//! Decimal negative-power traps in generated source.

fn compile(target: radix_module::codegen::Target) -> String {
    let fixture = include_str!("../../../corpus/behavior/decimal-faults/d64-negative-power-exponent-traps/main.fab");
    let source = format!("+++\nlocale = \"en\"\n+++\n{}", fixture.split_once("+++ faber\n").unwrap().1);
    let result = radix_module::program::compile_cli_source("decimal-power.fab", &source, target);
    match result.output {
        Some(radix_module::Output::Go(output)) => output.code,
        Some(radix_module::Output::Python(output)) => output.code,
        Some(radix_module::Output::TypeScript(output)) => output.code,
        _ => panic!("compilation failed: {:?}", result.diagnostics),
    }
}

#[cfg(feature = "hir-go")]
#[test]
fn decimal_power_go_emits_contract_trap() {
    let code = compile(radix_module::codegen::Target::HirGo);
    assert!(
        code.contains(&format!(
            "panic(rt.TrapFail({:?}))",
            radix_runtime_contract::trap::text::NEGATIVE_EXPONENT
        )),
        "{code}"
    );
}

#[cfg(feature = "hir-python")]
#[test]
fn decimal_power_python_emits_contract_trap() {
    let code = compile(radix_module::codegen::Target::HirPython);
    assert!(
        code.contains(&format!(
            "raise FaberTrap({:?}, 70)",
            radix_runtime_contract::trap::text::NEGATIVE_EXPONENT
        )),
        "{code}"
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn decimal_power_typescript_emits_contract_trap() {
    let code = compile(radix_module::codegen::Target::HirTypeScript);
    assert!(
        code.contains(&format!(
            "throw __faberRaise({:?},70,false)",
            radix_runtime_contract::trap::text::NEGATIVE_EXPONENT
        )),
        "{code}"
    );
}
