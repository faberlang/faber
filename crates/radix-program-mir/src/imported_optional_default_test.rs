//! An imported function's optional defaults run from any package caller.
//!
//! A sibling unit's exported function may declare `coalesce` (en) / `vel`
//! (la) default parameters. The entry or another sibling caller omits the
//! argument; the package link carries only the callee's synthetic definition
//! id, so the omitted argument must be filled from linked callee metadata
//! before the runner sees a call-argument count mismatch.

use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
use super::*;

const UTIL: &str = r#"@ public
fn plus(signed a coalesce 5) → signed {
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
fn twice() → signed { return util.plus() + util.plus() }
"#;
    let main = r#"import from "./mid" mid
main {
    print mid.twice() }
"#;
    let entry = write_package_with_mid(dir.as_ref(), UTIL, mid, main);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["12"]);
}

#[test]
fn imported_optional_default_scalar_and_text_run() {
    let dir = crate::test_support::test_temp_dir("imported-optional-default");
    let entry = write_package(dir.as_ref(), UTIL, MAIN);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["6", "2", "salve", "yo"]);
}

#[test]
fn imported_class_method_coalesce_defaults_run() {
    let dir = crate::test_support::test_temp_dir("imported-method-coalesce-default");
    let util = r#"@ public
class Cfg {
    let signed port
}

@ public
class Node {
    let signed base

    fn add_link(signed peer_id, string endpoint, Cfg ∪ none cfg coalesce null) → signed {
        if cfg ⊭ none {
            return self.base + peer_id + cfg.port + endpoint.length()
        }
        return self.base + peer_id + endpoint.length()
    }

    fn bump(signed x, signed bonus coalesce 10) → signed {
        return self.base + x + bonus
    }

    fn self_bump(signed x) → signed {
        return self.bump(x)
    }
}

@ public
fn make_node(signed base) → Node {
    return Node { base ← base }
}

@ public
fn make_cfg(signed port) → Cfg {
    return Cfg { port ← port }
}
"#;
    let main = r#"import from "./util" util

class LocalBox {
    let signed base

    fn add(signed x, signed bonus coalesce 7) → signed {
        return self.base + x + bonus
    }
}

main {
    let util.Node n ← util.make_node(100)
    let util.Cfg cfg ← util.make_cfg(42)
    print n.add_link(1, "ab")
    print n.add_link(1, "ab", cfg)
    print n.bump(2)
    print n.bump(2, 5)
    print n.self_bump(3)
    let util.Node ∪ none maybe_node ← n
    print maybe_node?bump(4) ⁇ -1
    let LocalBox b ← LocalBox { base ← 10 }
    print b.add(3)
    print b.add(3, 2)
}
"#;
    let entry = write_package(dir.as_ref(), util, main);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &["103", "145", "112", "107", "113", "114", "20", "15"]
    );
}

#[test]
fn imported_generic_class_method_coalesce_defaults_run() {
    let dir = crate::test_support::test_temp_dir("imported-generic-method-coalesce-default");
    let util = r#"@ public
class Box<T> {
    let T value

    fn with_fallback(T ∪ none alt coalesce null) → T {
        if alt ⊭ none {
            return alt
        }
        return self.value
    }

    fn bump(signed x, signed bonus coalesce 10) → signed {
        return x + bonus
    }

    fn self_bump(signed x) → signed {
        return self.bump(x)
    }

    fn with_ref_default(ref T other, T ∪ none alt coalesce null) → T {
        if alt ⊭ none {
            return alt
        }
        return other
    }
}

@ public
fn make_box<T>(T value) → Box<T> {
    return Box<T> { value ← value }
}
"#;
    let main = r#"import from "./util" util

main {
    let util.Box<signed> bi ← util.make_box<signed>(100)
    print bi.with_fallback()
    print bi.with_fallback(7)
    print bi.bump(2)
    print bi.bump(2, 5)
    print bi.self_bump(3)
    print bi.with_ref_default(11)
    print bi.with_ref_default(11, 20)

    let util.Box<string> bs ← util.make_box<string>("base")
    print bs.with_fallback()
    print bs.with_fallback("override")
    print bs.with_ref_default("ref-base")
    print bs.with_ref_default("ref-base", "ref-override")
}
"#;
    let entry = write_package(dir.as_ref(), util, main);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "100",
            "7",
            "12",
            "7",
            "13",
            "11",
            "20",
            "base",
            "override",
            "ref-base",
            "ref-override"
        ]
    );
}

#[test]
fn imported_generic_class_optional_chain_method_calls_run() {
    let dir = crate::test_support::test_temp_dir("imported-generic-optional-chain-method");
    let util = r#"@ public
class Box<T> {
    let T value

    fn with_fallback(T ∪ none alt coalesce null) → T {
        if alt ⊭ none {
            return alt
        }
        return self.value
    }

    fn bump(signed x, signed bonus coalesce 10) → signed {
        return x + bonus
    }
}

@ public
fn make_box<T>(T value) → Box<T> {
    return Box<T> { value ← value }
}
"#;
    let main = r#"import from "./util" util

main {
    let util.Box<signed> bi ← util.make_box<signed>(100)
    let util.Box<signed> ∪ none maybe_bi ← bi
    let util.Box<signed> ∪ none none_bi ← null
    print maybe_bi?bump(4, 5) ⁇ -1
    print maybe_bi?bump(4) ⁇ -1
    print maybe_bi?with_fallback(7) ⁇ -1
    print maybe_bi?with_fallback() ⁇ -1
    print none_bi?bump(4, 5) ⁇ -1
    print none_bi?bump(4) ⁇ -1
    print none_bi?with_fallback(7) ⁇ -1
    print none_bi?with_fallback() ⁇ -1

    let util.Box<string> bs ← util.make_box<string>("base")
    let util.Box<string> ∪ none maybe_bs ← bs
    let util.Box<string> ∪ none none_bs ← null
    print maybe_bs?bump(2, 3) ⁇ -1
    print maybe_bs?bump(2) ⁇ -1
    print maybe_bs?with_fallback("override") ⁇ "missing"
    print maybe_bs?with_fallback() ⁇ "missing"
    print none_bs?with_fallback("override") ⁇ "missing"
    print none_bs?with_fallback() ⁇ "missing"
}
"#;
    let entry = write_package(dir.as_ref(), util, main);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "9", "14", "7", "100", "-1", "-1", "-1", "-1", "5", "12", "override", "base",
            "missing", "missing",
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
