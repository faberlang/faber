//! Rust-target emission pins for `list<string>.join(sep)` (la `lista<textus>.conglutina(sep)`).

use crate::Output;

fn emit_rust(name: &str, source: &str) -> String {
    let result = crate::program::compile_cli_source(name, source, crate::codegen::Target::HirRust);
    for diagnostic in &result.diagnostics {
        assert!(!diagnostic.is_error(), "join fixture {name} failed analysis: {diagnostic:?}");
    }
    match result.output {
        Some(Output::Rust(out)) => out.code,
        Some(_) => panic!("compiler did not produce Rust output for {name}"),
        None => panic!("no output for {name}: {:?}", result.diagnostics),
    }
}

#[test]
fn list_join_corpus_compiles_and_runs_on_rust() {
    let cases = [
        (
            "join-typical",
            include_str!("../../../corpus/behavior/conglutina/join-typical-pieces/main.fab"),
            "[a, b, c]\n[solus]\n[αβγ]\n3\n[a/b/c]\n",
        ),
        (
            "join-empty",
            include_str!("../../../corpus/behavior/conglutina/join-empty-list-and-empty-separator/main.fab"),
            "[]\n0\nabcdef\n",
        ),
        (
            "join-la",
            include_str!("../../../corpus/behavior/conglutina/join-la-separator/main.fab"),
            "[Marcus et Livia et Quintus]\n",
        ),
        (
            "join-la-empty",
            include_str!("../../../corpus/behavior/conglutina/join-la-empty-unicode/main.fab"),
            "[]\n[αβ]\n[sola]\n",
        ),
    ];
    for (name, source, expected) in cases {
        let code = emit_rust(name, source);
        let binary = crate::backend_smoke::compile_emitted_rust_binary_release(&code, name);
        let result = std::process::Command::new(binary)
            .output()
            .expect("run joined list");
        assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));
        assert_eq!(String::from_utf8_lossy(&result.stdout), expected, "{name}");
    }
}

/// The join emits one slice join, not a fold of pair concatenations.
#[test]
fn list_join_emits_a_single_slice_join() {
    let code = emit_rust(
        "list-join",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let list<string> pieces ← [\"ab\", \"cd\", \"ef\"]\n    print \"§\"(pieces.join(\", \"))\n}\n",
    );
    assert!(code.contains(".join("), "the emitter names the slice join: {code}");
    assert!(
        code.contains(".collect::<Vec<_>>()"),
        "the pieces are collected once before the join: {code}"
    );
    assert!(
        !code.contains("format!(\"{}{}\""),
        "the emitter does not fold pair concatenations: {code}"
    );
}
