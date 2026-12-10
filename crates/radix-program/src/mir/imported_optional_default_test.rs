//! An imported function's optional defaults run from any package caller.
//!
//! A sibling unit's exported function may declare `coalesce` (en) / `vel`
//! (la) default parameters. The entry or another sibling caller omits the
//! argument; the package link carries only the callee's synthetic definition
//! id, so the omitted argument must be filled from linked callee metadata
//! before the runner sees a call-argument count mismatch.

use super::*;
use radix_mir_interpreter::BufferHost;

const UTIL: &str = r#"@ public
fn plus(int a coalesce 5) → int {
    return a + 1
}

@ public
fn greet(string t coalesce "salve") → string {
    return t
}
"#;

const MAIN: &str = r#"import from "./util" util

main {
    print util.plus()
    print util.plus(1)
    print util.greet()
    print util.greet("yo")
}
"#;

fn write_package(dir: &std::path::Path, util: &str, main: &str) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "imported-optional-default"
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

fn write_package_with_mid(
    dir: &std::path::Path,
    util: &str,
    mid: &str,
    main: &str,
) -> std::path::PathBuf {
    let entry = write_package(dir, util, main);
    let source_dir = entry.parent().expect("package source directory");
    fs::write(source_dir.join("mid.fab"), mid).expect("write mid.fab");
    entry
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
fn imported_sibling_default_call_runs() {
    let dir = crate::test_support::test_temp_dir("imported-sibling-default");
    let mid = r#"import from "./util" util
@ public
fn twice() → int { return util.plus() + util.plus() }
"#;
    let main = r#"import from "./mid" mid
main {
    print mid.twice() }
"#;
    let entry = write_package_with_mid(dir.as_ref(), UTIL, mid, main);
    let mut host = BufferHost::default();
    if let Err(diagnostics) = run_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    ) {
        panic!(
            "an imported optional-default call from a sibling must run, got {:?}",
            issues(&diagnostics)
        );
    }
    assert_eq!(host.stdout_lines, vec!["12"]);
}

#[test]
fn imported_optional_default_scalar_and_text_run() {
    let dir = crate::test_support::test_temp_dir("imported-optional-default");
    let entry = write_package(dir.as_ref(), UTIL, MAIN);
    let mut host = BufferHost::default();
    if let Err(diagnostics) = run_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    ) {
        panic!(
            "an imported optional-default call must run from the package entry, got {:?}",
            issues(&diagnostics)
        );
    }
    assert_eq!(
        host.stdout_lines,
        vec![
            "6".to_owned(),
            "2".to_owned(),
            "salve".to_owned(),
            "yo".to_owned()
        ]
    );
}

#[test]
fn imported_generic_optional_tensor_links_and_validates() {
    let dir = crate::test_support::test_temp_dir("imported-optional-tensor-generic");
    let lib = r#"+++
locale = "en"
+++
@ public
class OptTensor<size N> {
    let tensor<f32, [N]> buf
    let tensor<f32, [N]> extra optional
}

@ public
kernel fill<size N>(tensor<f32, [N]> fdom, mut tensor<f32, [N]> fout, f32 fval) → void {
    for from fdom at [i] thread lane let ? {
        fout[[i]] ← fval
    }
}

@ public
fn u4<size N>(tensor<f32, [N]> gdom, mut tensor<f32, [N]> gout, tensor<f32, [N]> ∪ none gx coalesce null) → void {
    if gx ⊭ none {
        fill(gx, mut gout, 20.0)
    } else {
        fill(gdom, mut gout, 10.0)
    }
}

@ public
fn go_read<size N>(tensor<f32, [N]> gdom, mut tensor<f32, [N]> gout, OptTensor<N> ge) → void {
    if ge.extra ⊭ none {
        fill(ge.extra, mut gout, 7.0)
    } else {
        fill(ge.buf, mut gout, 6.0)
    }
}
"#;
    let main = r#"+++
locale = "en"
+++
import from "./util" util

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    util.u4(dom, mut out)
    util.u4(dom, mut out, dom)
    let util.OptTensor<4> omitted ← util.OptTensor<4> { buf = dom }
    let util.OptTensor<4> present ← util.OptTensor<4> { buf = dom, extra = dom }
    util.go_read(dom, mut out, omitted)
    util.go_read(dom, mut out, present)
    print out[[0]]
}
"#;
    let entry = write_package(dir.as_ref(), lib, main);
    let config = Config::default().with_library_home(dir.join("libhome"));
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_lowered| {},
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "imported generic optional tensor package must lower and validate, got {:?}",
            issues(&diagnostics)
        )
    });
}
