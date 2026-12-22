//! Two-channel `never` calls on the C target: a `→ never ⇥ E` callee has no C
//! result, its body only fills the error channel, and callers check the error
//! before any success value.

use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::program::compile_cli_source;

fn source() -> String {
    "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
     fn hard_stop() → never ⇥ never {\n\
         panic \"unexpected hard stop\"\n\
     }\n\
     fn fail(int value) → never ⇥ string {\n\
         throw \"refused\"\n\
     }\n\
     fn recover() → int {\n\
         do {\n\
             fail(3)\n\
         } catch err {\n\
             return 2\n\
         }\n\
         return 4\n\
     }\n\
      fn propagate() → int ⇥ string {\n\
         fail(8)\n\
     }\n\
     main {\n\
         let int a ← recover()\n\
         let int b ← propagate() ⊥ 9\n\
     }\n"
    .to_owned()
}

fn compile(source: &str) -> radix_module::CompileResult {
    compile_cli_source("never-channel-c", source, Target::HirC)
}

fn emit_c(source: &str) -> String {
    let result = compile(source);
    let code = match result.output {
        Some(Output::C(out)) => out.code,
        Some(_) | None => panic!("no C output: {:?}", result.diagnostics),
    };
    assert!(
        !result
            .diagnostics
            .iter()
            .any(radix_diagnostics::Diagnostic::is_error),
        "the two-channel case must lower to C: {:?}",
        result.diagnostics
    );
    assert!(!code.contains("#error"), "{code}");
    code
}

#[test]
fn never_channel_calls_lower_to_c_without_a_success_result() {
    let code = emit_c(&source());
    // A `→ never ⇥ string` callee has no C result and is not `_Noreturn`: it
    // physically returns through its error channel.
    assert!(
        code.contains("static void f_fail(int64_t p_value, faber_chan *faber_e) {\n    (void)p_value;\n    *faber_e = (faber_chan){true, (const void *)(faber_L1.s)};\n    goto faber_fail;"),
        "{code}"
    );
    assert!(!code.contains("_Noreturn void f_fail"), "{code}");
    // The caught edge routes the error to the handler; no success temp is read.
    assert!(
        code.contains("f_fail(INT64_C(3), &faber_t2); if (faber_t2.set) { faber_c0 = faber_t2; goto faber_c0_handler; }; }"),
        "{code}"
    );
    // A propagating never call leaves no normal value: the continuation traps
    // instead of returning a fabricated success.
    assert!(
        code.contains("f_fail(INT64_C(8), &faber_t3); if (faber_t3.set) { *faber_e = faber_t3; goto faber_fail; }; }));\n    faber_trap_class(\"function ended without a return\", 70);"),
        "{code}"
    );
    // The caught fallback is the only normal value.
    assert!(
        code.contains("if (faber_c4.set) { faber_t7 = INT64_C(9); } faber_t7;"),
        "{code}"
    );
    assert!(
        code.contains("static __attribute__((unused)) void f_hard_stop(void) {\n    faber_abort_dynamic(faber_L0.s);\n}"),
        "{code}"
    );
}

#[test]
fn c_refuses_a_tail_bottom_call_by_name_instead_of_fabricating_a_result() {
    let source = source().replace("fail(8)\n", "return fail(8)\n");
    assert!(source.contains("return fail(8)"));
    let result = compile(&source);
    let refusal = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code.as_deref() == Some("E0002"))
        .unwrap_or_else(|| panic!("expected the named C refusal: {:?}", result.diagnostics));
    let issue = refusal
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("issue arg");
    assert_eq!(issue, "c_target_unsupported");
    assert!(result.output.is_none(), "a refusal emits no C");
}
