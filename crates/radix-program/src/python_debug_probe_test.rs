//! Throwaway debug probe (deleted before delivery): print the assembled
//! python units for a fixture package.

use std::fs;
use std::path::PathBuf;

use radix_module::codegen::Target;
use radix_module::driver::Config;

use crate::emit::{EmissionSeams, PackageCompileResult, compile_package_result};
use crate::test_support::test_analysis_seams;

#[cfg(feature = "hir-go")]
fn never_go(_: &crate::analyze::AnalyzedProgram, _: &std::path::Path) -> PackageCompileResult {
    unreachable!()
}

#[cfg(feature = "hir-ts")]
fn never_ts(
    _: &crate::analyze::AnalyzedProgram,
    _: &std::path::Path,
) -> radix_module::CompileResult {
    unreachable!()
}

fn test_seams() -> EmissionSeams {
    EmissionSeams {
        analysis: test_analysis_seams(),
        #[cfg(feature = "hir-go")]
        emit_go: never_go,
        #[cfg(feature = "hir-ts")]
        emit_ts: never_ts,
    }
}

fn write_pkg(dir: &PathBuf) {
    fs::create_dir_all(dir).expect("dir");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "probe"

[paths]
source = "."
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("main.fab"),
        "import from \"./decl\" decl\n\nfn read(decl.Inner i) → string {\n    return i.tag\n}\n\nmain {\n    let decl.Inner e ← decl.mk_inner(\"x\")\n    print read(e)\n}\n",
    )
    .expect("main");
    fs::write(
        dir.join("decl.fab"),
        "module decl\n\n@ public\nclass Inner {\n    mut string tag\n}\n\n@ public\nfn mk_inner(string t) → Inner {\n    return Inner { tag = t }\n}\n",
    )
    .expect("decl");
}

#[test]
fn debug_probe_python_units() {
    let (dir, owns_dir) = match std::env::var("PY_PROBE_DIR") {
        Ok(path) => (PathBuf::from(path), false),
        Err(_) => {
            let dir = std::env::temp_dir().join(format!("py-debug-probe-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            write_pkg(&dir);
            (dir, true)
        }
    };
    let result = compile_package_result(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &test_seams(),
    );
    for diag in &result.compile_result.diagnostics {
        eprintln!(
            "diag: {} [{:?}] {:?}",
            diag.message,
            diag.code,
            diag.issue()
        );
    }
    eprintln!(
        "entry:\n{}",
        match &result.compile_result.output {
            Some(radix_module::Output::Python(out)) => out.code.clone(),
            _ => "<none>".to_owned(),
        }
    );
    for (file, code) in &result.python_modules {
        eprintln!("== {file} ==\n{code}");
    }
    if owns_dir {
        let _ = fs::remove_dir_all(&dir);
    }
}
