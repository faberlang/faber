#![cfg(feature = "hir-go")]

use radix_module::codegen::Target;
use radix_module::program::compile_cli_source;

#[test]
fn lockstep_written_ranges_run_through_pipeline() {
    let source = r#"+++
locale = "en"
+++
main {
    for exclusive 3 with 10 … 0 step 5 let i with j { print i, j }
    for exclusive -3 with exclusive 0 let i with j { print i, j }
    for inclusive 0 with inclusive 0 let i with j { print i, j }
    for exclusive 3 with [7, 8, 9] let i with j { print i, j }
}
"#;
    let result = compile_cli_source("go-lockstep-ranges.fab", source, Target::HirGo);
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(radix_module::Output::Go(output)) = result.output else {
        panic!("expected Go")
    };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/go-lockstep-pipeline-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    std::fs::write(dir.join("main.go"), &output.code).unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&run.stderr),
        output.code
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "0 10\n1 5\n2 0\n0 0\n0 7\n1 8\n2 9\n");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lockstep_dynamic_step_pipeline_preserves_entry_effects() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/go-lockstep-step-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    for (bound, stride, expected_out, trap) in [
        (-1, 2, "bound\nfirst\nsecond\n", None),
        (0, 0, "bound\nfirst\n", Some("range step must be positive")),
        (-1, -2, "bound\nfirst\n", Some("range step must be positive")),
        (2, 2, "bound\nfirst\nsecond\n", Some("iteration sources must have equal length")),
    ] {
        let source = format!(
            r#"+++
locale = "en"
+++
fn bound() → int {{ print "bound" return {bound} }}
fn first() → int {{ print "first" return {stride} }}
fn second() → int {{ print "second" return 1 }}
main {{
    for exclusive bound() step first() with exclusive 0 step second() let i with j {{ print i, j }}
}}
"#
        );
        let result = compile_cli_source("go-lockstep-step.fab", &source, Target::HirGo);
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(radix_module::Output::Go(output)) = result.output else {
            panic!("expected Go")
        };
        std::fs::write(dir.join("main.go"), &output.code).unwrap();
        let run = std::process::Command::new("go")
            .args(["run", "."])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_eq!(run.status.success(), trap.is_none(), "{}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(String::from_utf8_lossy(&run.stdout), expected_out);
        if let Some(trap) = trap {
            assert!(
                String::from_utf8_lossy(&run.stderr).contains(trap),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lockstep_list_head_with_range_reaches_named_go_refusal() {
    let source = "+++\nlocale = \"en\"\n+++\nmain { for from [7, 8, 9] with 0 ‥ 3 let i with j { print i, j } }\n";
    let result = compile_cli_source("go-lockstep-mixed.fab", source, Target::HirGo);
    assert!(!result.success());
    assert!(
        result.diagnostics.iter().any(|d| {
            d.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "go_lockstep_range_source_not_yet")
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn lockstep_mismatch_guard_is_emitted_for_real_fixture_sources() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/reference/keyword/itera/lockstep-n2.fab"
    ));
    let result = compile_cli_source("go-lockstep-n2.fab", source, Target::HirGo);
    assert!(result.success(), "{:?}", result.diagnostics);
    let code = match result.output {
        Some(radix_module::Output::Go(output)) => output.code,
        _ => panic!("expected Go output"),
    };
    assert!(
        code.contains("iteration sources must have equal length"),
        "Go must trap before a mismatched lockstep walk: {code}"
    );
}

#[test]
fn lockstep_range_heads_corpus_executes_on_go() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/lockstep/range-heads-walk-one-shared-index/main.fab"
    ));
    let result = radix_module::program::compile_cli_source(
        "range-heads-walk-one-shared-index.fab",
        source,
        radix_module::codegen::Target::HirGo,
    );
    let Some(radix_module::Output::Go(output)) = result.output else {
        panic!("Go emission failed: {:?}", result.diagnostics);
    };
    let dir = std::env::temp_dir().join(format!("faber-go-range-heads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(dir.join("main.go"), output.code).unwrap();
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "0 0\n1 1\n2 2\nempty heads\none member\n0 0\nauthored strides\n0 0\n2 1\n4 2\ndescending explicit heads\n3 2\n2 1\n1 0\nnested lockstep\n0 0 0\n0 2 1\n1 0 0\n1 2 1\nnested implied joined heads\n0 0 0\n0 1 1\n1 0 0\n1 1 1\nnested explicit joined heads\n0 3 0\n0 2 1\n1 3 0\n1 2 1\ncomma heads stay products\n0 0\n0 1\n1 0\n1 1\n"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lockstep_unbounded_ranges_execute() {
    let source = r#"+++
locale = "en"
+++
main {
    let inf lo ← 9223372036854775808
    let inf hi ← 9223372036854775811
    for range lo ‥ hi with exclusive 3 let x with y { print x, y }
}
"#;
    let result = compile_cli_source("go-lockstep-wide.fab", source, Target::HirGo);
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(radix_module::Output::Go(output)) = result.output else {
        panic!("expected Go")
    };
    let dir = tempfile::tempdir().unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(
        dir.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    std::fs::write(dir.path().join("main.go"), &output.code).unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&run.stderr),
        output.code
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "9223372036854775808 0\n9223372036854775809 1\n9223372036854775810 2\n"
    );
}

#[test]
fn lockstep_inferred_wide_ranges_execute() {
    use radix_module::codegen::generate_from_analyzed;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    use radix_module::locale::{KeywordSurface, LocalePack, workspace_locale_pack_path};
    let pack = LocalePack::from_toml_path(&workspace_locale_pack_path("en")).unwrap();
    // Preserve inferred widths through the portable analysis, then exercise the Go emitter.
    let session = Session::new(
        Config::default()
            .with_locale_pack(pack.clone())
            .with_target(Target::HirFaber),
    );
    let source = r#"main {
    let u64 n ← 18446744073709551615
    for range (n + 1) ‥ (n + 4) with exclusive 3 let x with y { print x, y }
    for range (n + 4) ‥ (n + 1) with exclusive 3 let x with y { print x, y }
}"#;
    let unit = analyze_source(&session, "wide.fab", source, AnalyzeRequest::default()).unwrap();
    let radix_module::Output::Go(output) =
        generate_from_analyzed(Target::HirGo, &unit, &KeywordSurface::new(&pack)).unwrap()
    else {
        panic!("expected Go")
    };
    let dir = tempfile::tempdir().unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(
        dir.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    std::fs::write(dir.path().join("main.go"), &output.code).unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&run.stderr),
        output.code
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "18446744073709551616 0\n18446744073709551617 1\n18446744073709551618 2\n18446744073709551619 0\n18446744073709551618 1\n18446744073709551617 2\n"
    );
}
