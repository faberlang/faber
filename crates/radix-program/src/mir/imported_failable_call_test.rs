//! A failable function exported by a sibling package file keeps its declared
//! success type at a caller that never imports the fault's home library.
//!
//! The sibling's `⇥ fault.IoFault` names a `norma:fault` nominal. The caller's
//! import contract must install that library transitively, or the canonical
//! nominal lookup misses, the whole export is skipped (WARN014) and the call
//! types as unresolved. The second probe covers the merge path: a sibling unit
//! plus a failable generic library call (`fs.read_file<string>`) whose
//! template names a helper of its own library.

use super::*;

const LOADER_UTIL: &str = r#"import from "norma:fault" fault

@ public
fn make(signed n) → list<f32> ⇥ fault.IoFault {
    mut list<f32> out ← []
    for range 0‥n let k {
        out.append(1.5)
    }
    return out
}
"#;

const LOADER_LIST_MAIN: &str = r#"import from "./util" util

main {
    let list<f32> g ← util.make(3)
    print g.length()
}
"#;

const LOADER_TENSOR_MAIN: &str = r#"import from "./util" util

main {
    let size H ← 2
    let size W ← 3
    let tensor<f32, [H, W]> t ← util.make(H * W) ↦ tensor<f32, [H, W]>
    print t
}
"#;

const PLAIN_UTIL: &str = r"@ public
fn make(signed n) → signed {
    return n + 1
}
";

const SIBLING_AND_LIBRARY_GENERIC_MAIN: &str = r#"import from "norma:fs" fs
import from "./util" util

main {
    let signed n ← util.make(2)
    let string text ← fs.read_file<string>("/definitely/not/here")
    print n
    print text
}
"#;

fn write_package(dir: &std::path::Path, util: &str, main: &str) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "imported-failable-call"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), util).expect("write util.fab");
    fs::write(src.join("main.fab"), main).expect("write main.fab");
    src.join("main.fab")
}

fn issues(
    diagnostics: &[Diagnostic],
) -> Vec<(
    Option<radix_module::diagnostics::DiagnosticId>,
    Option<&str>,
)> {
    diagnostics
        .iter()
        .map(|diagnostic| (diagnostic.diagnostic_id, diagnostic.issue()))
        .collect()
}

#[test]
fn sibling_unit_with_failable_generic_library_call_validates() {
    let dir = crate::test_support::test_temp_dir("sibling-and-library-generic");
    let entry = write_package(dir.as_ref(), PLAIN_UTIL, SIBLING_AND_LIBRARY_GENERIC_MAIN);
    let result = with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    );
    if let Err(diagnostics) = &result {
        panic!(
            "sibling unit plus fs.read_file<string> must lower, got {:?}",
            issues(diagnostics)
        );
    }
}

#[test]
fn imported_never_channels_and_failable_generator_keep_distinct_abis() {
    let dir = crate::test_support::test_temp_dir("imported-never-abi");
    let entry = write_package(
        dir.as_ref(),
        r#"@ public
fn items() generator → signed ⇥ string {
    yield 1
    throw "end"
}

@ public
fn pick<E>(list<E> contents) → signed ⇥ E { return 7 }
"#,
        r#"import from "./util" util

fn direct(list<never> contents) → signed { return util.pick(contents) }
fn explicit(list<never> contents) → signed { return util.pick<never>(contents) }

main {
    do { let _ stream ← util.items() } catch err { print err }
    let list<never> contents ← []
    print direct(contents)
    print explicit(contents)
}
"#,
    );
    with_lowered_package_mir(
        &Config::default().with_target(radix_module::codegen::Target::MirClif),
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let functions = &lowered.validated.program().functions;
            let generator = functions.iter().find(|function| {
                function.name.is_some_and(|name| lowered.interner.resolve(name) == "items") && function.is_generator
            }).expect("linked generator definition");
            assert!(generator.error_ty.is_some());
            let constructs_cursor = functions.iter().any(|function| {
                function.blocks.iter().flat_map(|block| &block.statements).any(|stmt| matches!(&stmt.kind,
                    radix_mir::MirStatementKind::RuntimeCall { call, .. }
                        if matches!(&call.intrinsic, radix_mir::MirIntrinsic::CursorStream(stream) if Some(stream.callee) == generator.source)))
            });
            assert!(constructs_cursor, "the imported failable generator must construct a cursor");
            for function in functions {
                for block in &function.blocks {
                    if let radix_mir::MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind {
                        assert!(!matches!(callee, radix_mir::MirCallee::Definition { source, .. } if Some(*source) == generator.source));
                        assert!(!matches!(callee, radix_mir::MirCallee::Function(id) if *id == generator.id));
                    }
                }
            }
            for name in ["direct", "explicit"] {
                let function = functions.iter().find(|function| {
                    function.name.is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                }).expect("consumer wrapper");
                assert!(function.blocks.iter().all(|block| !matches!(block.terminator.kind, radix_mir::MirTerminatorKind::TryCall { .. })), "{name}: {:?}", function.blocks);
                assert!(function.blocks.iter().flat_map(|block| &block.statements).any(|stmt| matches!(stmt.kind, radix_mir::MirStatementKind::Call { .. })), "{name}");
            }
        },
    )
    .expect("independently analyzed sibling units link and validate");
}
