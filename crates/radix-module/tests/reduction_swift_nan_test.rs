#![cfg(feature = "hir-swift")]

use radix_module::codegen::{Target, generate_from_analyzed};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::locale::{KeywordSurface, LocalePack};
use std::fs;
use std::process::Command;

fn english_pack() -> LocalePack {
    let path = radix_module::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("English locale pack loads")
}

fn emit_swift(source: &str) -> String {
    let config = Config::default().with_locale_pack(english_pack());
    let session = Session::new(config);
    let analyzed = analyze_source(&session, "reduction-swift-nan.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let english = english_pack();
    let surface = KeywordSurface::new(&english);
    match generate_from_analyzed(Target::HirSwift, &analyzed, &surface).expect("Swift emit") {
        radix_module::Output::Swift(output) => output.code,
        _ => panic!("expected Swift output"),
    }
}

#[test]
fn swift_range_max_and_min_replace_an_initial_nan_with_a_number() {
    let source = r#"
main {
    print reduce via max from 0 ‥ 2 let k { return k ≡ 0 ✓ NaN ✗ 1.0 }
    print reduce via min from 0 ‥ 2 let k { return k ≡ 0 ✓ NaN ✗ 1.0 }
}
"#;
    let code = emit_swift(source);
    if Command::new("swift").arg("--version").output().is_err() {
        assert_eq!(
            code.matches("_fabreduce_current.isNaN").count(),
            2,
            "both extrema must test whether the current numeric accumulator is NaN:\n{code}"
        );
        return;
    }
    let directory = tempfile::tempdir().expect("temporary directory is available");
    let swift_path = directory.path().join("reduction.swift");
    fs::write(&swift_path, code).expect("generated Swift source writes");
    let output = Command::new("swift")
        .arg(&swift_path)
        .output()
        .expect("Swift is required to execute this Swift backend regression");
    assert!(
        output.status.success(),
        "generated Swift failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "1.0\n1.0\n");
}
