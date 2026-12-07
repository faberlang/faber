//! Package-level reserved console closure, from authored units and nested libraries.

use std::fs;

use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use radix_module::semantic::deprecated_io::CONSOLE;

use crate::analyze::analyze_package;
use crate::test_support::{test_analysis_seams, test_temp_dir};

const MIGRATED_CONSOLE_CASES: &[&str] = &[
    "behavior/deprecated-io/console-output-keeps-runtime-stderr-clean/main.fab",
    "behavior/textus/runner-runs-mone-to-stderr-buffer/main.fab",
    "behavior/route-serve/dic-writes-stdout-and-mone-writes-stderr/main.fab",
    "behavior/conversio-assign/runner-runs-conversio-assign-corpus-fixture/main.fab",
    "behavior/conversio-runtime/runner-runs-instans-conversio-fixture/main.fab",
    "behavior/conversio-runtime/runner-runs-octeti-conversio-fixture/main.fab",
    "behavior/conversio-runtime/runner-runs-octeti-unify-fixture/main.fab",
    "behavior/conversio-runtime/runner-runs-radix-conversio-fixture/main.fab",
    "behavior/failable-call/runner-handles-direct-conversio-inside-fac-cape/main.fab",
    "behavior/failable-call/runner-keeps-inline-conversio-recovery-local/main.fab",
    "behavior/failable-call/runner-propagates-failable-runtime-conversio-through-try-call/main.fab",
    "behavior/failable-call/runner-runs-try-call-fac-cape-fixture/main.fab",
    "behavior/fractus/runner-runs-fractus-approximata-fixture/main.fab",
    "behavior/fractus/runner-runs-fractus-math-fixture/main.fab",
    "behavior/lista/runner-appends-octeti-byte-in-place/main.fab",
    "behavior/lista/runner-longitudo-of-empty-lista-is-zero/main.fab",
    "behavior/lista/runner-sums-empty-numerus-lista/main.fab",
    "behavior/nota/runner-runs-nota-multi-arg-collections-fixture/main.fab",
    "behavior/register-lane/runner-divides-register-pairs-and-takes-their-extrema-lane-by-lane/main.fab",
    "behavior/register-lane/runner-evaluates-both-sides-of-register-logic-and-select/main.fab",
    "behavior/register-lane/runner-lifts-comparisons-logic-and-select-over-registers-lane-by-lane/main.fab",
    "behavior/register-lane/runner-lifts-integer-matrix-arithmetic-with-scalar-semantics/main.fab",
    "behavior/register-lane/runner-lifts-integer-vector-arithmetic-with-scalar-semantics/main.fab",
    "behavior/register-lane/runner-lifts-unary-math-over-matrix-cells/main.fab",
    "behavior/register-lane/runner-runs-glyph-matrix-matmul-product/main.fab",
    "behavior/register-lane/runner-runs-glyph-vector-cross-product/main.fab",
    "behavior/register-lane/runner-runs-glyph-vector-dot-product/main.fab",
    "behavior/register-lane/runner-runs-glyph-vector-hadamard-product/main.fab",
    "behavior/register-lane/runner-runs-glyph-vector-outer-product/main.fab",
    "behavior/register-lane/runner-runs-matrix-applica-known-product/main.fab",
    "behavior/register-lane/runner-runs-matrix-lift-scalar-fixture/main.fab",
    "behavior/register-lane/runner-runs-matrix-matmul-identity-product/main.fab",
    "behavior/register-lane/runner-runs-matrix4-transform-chain-matches-cpu/main.fab",
    "behavior/register-lane/runner-runs-the-method-twins-of-the-register-lift/main.fab",
    "behavior/register-lane/runner-runs-vector-lift-scalar-fixture/main.fab",
    "behavior/register-lane/scalar-select-lanes/main.fab",
    "behavior/tabula/runner-runs-tabula-methodi-accessus-fixture/main.fab",
    "behavior/trapped/trapped-capta-reads-returned-and-thrown-payloads/main.fab",
    "behavior/trapped/trapped-explicit-iace-initializes-the-thrown-variant/main.fab",
    "behavior/vector-matrix/matrix-inversa-2x2-applies-the-known-inverse/main.fab",
    "behavior/vector-matrix/matrix4-affine-inversa-restores-the-local-point/main.fab",
    "behavior/vector-matrix/vector-norma-and-normalizata-match-hand-computation/main.fab",
    "reference/case/line/all-three-sections.fab",
];

#[test]
fn migrated_console_output_case_has_no_legacy_io_warning() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = Config::default().with_library_home(root.join("lib"));
    for case in MIGRATED_CONSOLE_CASES {
        let entry = root.join("corpus").join(case);
        let package = analyze_package(&config, &entry, &test_analysis_seams())
            .unwrap_or_else(|diagnostics| panic!("{case}: {diagnostics:?}"));
        assert!(
            !package.diagnostics.iter().any(
                |diagnostic| diagnostic.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated)
            ),
            "{case}: {:?}",
            package.diagnostics
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn migrated_console_cases_keep_jit_streams() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    if let Ok(case) = std::env::var("FABER_MIGRATED_CONSOLE_CASE") {
        let entry = root.join(&case);
        let config = clif_config().with_library_home(root.join("../lib"));
        run_clif_package(&config, &entry);
        return;
    }
    for case in MIGRATED_CONSOLE_CASES {
        let source = fs::read_to_string(root.join(case)).unwrap();
        let expected_out = source
            .split_once("+++ text stdout\n")
            .unwrap()
            .1
            .split("+++ ")
            .next()
            .unwrap();
        let expected_err = source
            .split_once("+++ text stderr\n")
            .unwrap()
            .1
            .split("+++ ")
            .next()
            .unwrap();
        let stdin = source
            .split_once("+++ text stdin\n")
            .map(|(_, rest)| rest.split("+++ ").next().unwrap())
            .unwrap_or("");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "deprecated_io_rewrite_test::migrated_console_cases_keep_jit_streams",
                "--nocapture",
            ])
            .env("FABER_MIGRATED_CONSOLE_CASE", case)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        if !stdin.trim().is_empty() {
            child
                .stdin
                .take()
                .unwrap()
                .write_all(format!("{}\n", stdin.trim()).as_bytes())
                .unwrap();
        } else {
            drop(child.stdin.take());
        }
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{case}: {stdout}\n{stderr}");
        let runtime = stdout
            .split_once("-- package runtime start --\n")
            .unwrap()
            .1
            .split_once("-- package runtime end --\n")
            .unwrap()
            .0;
        assert_eq!(
            radix_module::driver::normalize_section_text(runtime),
            radix_module::driver::normalize_section_text(expected_out),
            "{case} stdout"
        );
        assert_eq!(
            radix_module::driver::normalize_section_text(&stderr),
            radix_module::driver::normalize_section_text(expected_err),
            "{case} stderr"
        );
    }
}

#[test]
fn deprecated_io_rewrite_package_binding_is_private_and_demand_driven() {
    let dir = test_temp_dir("compat-console-contract");
    let path = dir.join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    let check = |source: &str| {
        fs::write(&path, source).unwrap();
        analyze_package(&config, &path, &test_analysis_seams())
    };
    let plain = check("main { let _ all ← read }").unwrap();
    let unit = &plain.entry_node().unwrap().analysis;
    assert!(
        unit.resolver
            .deprecated_io_console(&unit.interner)
            .is_none()
    );
    assert!(unit.provider_units.get(CONSOLE).is_none());

    let compatibility = check("main { let string console ← \"local\"\n print console }").unwrap();
    let unit = compatibility.entry_node().unwrap();
    assert!(unit.namespace_exports.is_empty());
    assert!(unit.analysis.provider_units.get(CONSOLE).is_some());
    assert!(
        !unit
            .analysis
            .hir
            .items
            .iter()
            .any(|item| matches!(item.kind, HirItemKind::Import(_)))
    );
    assert!(
        unit.analysis
            .resolver
            .deprecated_io_console(&unit.analysis.interner)
            .is_some()
    );
    assert!(check("main { print 1\n console.read_line() }").is_err());

    let explicit = check("import from \"norma:console\"\n\nmain { print 1 }").unwrap();
    assert!(explicit.diagnostics.iter().any(|diagnostic| diagnostic.diagnostic_id() == Some(DiagnosticId::WarnUnusedImport002)));
    let unit = &explicit.entry_node().unwrap().analysis;
    let authored = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import.items[0].def_id),
            _ => None,
        })
        .unwrap();
    assert_ne!(
        Some(authored),
        unit.resolver.deprecated_io_console(&unit.interner)
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_reachable_through_nested_library() {
    const CASE: &str = "nested";
    if std::env::var("FABER_DEPRECATED_IO_PACKAGE_CHILD").as_deref() != Ok(CASE) {
        assert_package_stdout(
            "deprecated_io_rewrite_test::deprecated_io_rewrite_reachable_through_nested_library",
            CASE,
            b"entry\nnested\n",
        );
        return;
    }
    let dir = test_temp_dir("compat-console-nested");
    let libhome = dir.join("lib");
    let lib = libhome.join("compatlib/src");
    fs::create_dir_all(&lib).unwrap();
    fs::write(
        lib.join("nested.fab"),
        "@ public\nfn emit() → void { print \"nested\" }\n",
    )
    .unwrap();
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "import from \"compatlib:nested\"\n\nmain {\n print \"entry\"\n nested.emit()\n}\n",
    )
    .unwrap();
    let config = clif_config().with_library_home(libhome);
    crate::mir::with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |unit| {
            let functions = &unit.validated.program().functions;
            let count = |name: &str| {
                functions
                    .iter()
                    .filter(|f| {
                        f.name
                            .is_some_and(|symbol| unit.interner.resolve(symbol) == name)
                    })
                    .count()
            };
            assert_eq!(count("emit"), 1);
            assert_eq!(
                count("sink"),
                1,
                "deduplicate provider bodies, not caller bindings"
            );
            assert_eq!(
                count("read_line"),
                0,
                "unused console members must be pruned"
            );
        },
    )
    .unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    run_clif_package(&config, &entry);
}

#[cfg(feature = "mir-clif")]
fn clif_config() -> Config {
    faber_cli::package::register_clif_runtime();
    Config::default()
        .with_target(Target::MirClif)
        .with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime().unwrap().clone(),
        ))
}

#[cfg(feature = "mir-clif")]
fn run_clif_package(config: &Config, path: &std::path::Path) {
    use std::io::Write;
    let result =
        crate::emit::compile_package_clif(config, path, &crate::test_support::test_mir_seams());
    let Some(radix_module::Output::ClifJit(image)) = result.output else {
        panic!("package JIT: {:?}", result.diagnostics);
    };
    println!("-- package runtime start --");
    std::io::stdout().flush().unwrap();
    let mut status = None;
    // SAFETY: the registered CPU runtime lends its arena for this image's entry call.
    unsafe {
        (radix_module::installed_clif_host_ops()
            .unwrap()
            .run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    println!("-- package runtime end --");
}

#[cfg(feature = "mir-clif")]
fn assert_package_stdout(test: &str, child: &str, expected: &[u8]) {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env("FABER_DEPRECATED_IO_PACKAGE_CHILD", child)
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let runtime = stdout
        .split_once("-- package runtime start --\n")
        .unwrap()
        .1;
    let runtime = runtime.split_once("-- package runtime end --\n").unwrap().0;
    assert_eq!(runtime.as_bytes(), expected);
    assert!(output.stderr.is_empty(), "{:?}", output.stderr);
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_runs_print_only_package() {
    const CASE: &str = "print-only";
    if std::env::var("FABER_DEPRECATED_IO_PACKAGE_CHILD").as_deref() != Ok(CASE) {
        assert_package_stdout(
            "deprecated_io_rewrite_test::deprecated_io_rewrite_runs_print_only_package",
            CASE,
            b"package 42\n",
        );
        return;
    }
    let dir = test_temp_dir(CASE);
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"package\", 42 }\n").unwrap();
    fs::write(dir.join("faber.toml"), "[package]\nname = \"compat-package\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n").unwrap();
    run_clif_package(&clif_config(), &entry);
}

#[cfg(all(feature = "mir-clif", feature = "hir-fhir"))]
#[test]
fn deprecated_io_rewrite_runs_loaded_package() {
    use radix_module::driver::{Session, portable_hir_payload_digest};
    const CASE: &str = "loaded";
    if std::env::var("FABER_DEPRECATED_IO_PACKAGE_CHILD").as_deref() != Ok(CASE) {
        assert_package_stdout(
            "deprecated_io_rewrite_test::deprecated_io_rewrite_runs_loaded_package",
            CASE,
            b"loaded 42\n",
        );
        return;
    }
    let dir = test_temp_dir(CASE);
    let entry = dir.join("main.fab");
    let source = "main { print \"loaded\", 42 }\n";
    fs::write(&entry, source).unwrap();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let original =
        radix_module::program::analyze_prepared_program_path(&session, &entry, source).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    let digest = portable_hir_payload_digest(&payload);
    fs::write(
        &entry,
        format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{digest}\n{payload}"),
    )
    .unwrap();
    let config = clif_config();
    let loaded = analyze_package(&config, &entry, &test_analysis_seams()).unwrap();
    let path = &loaded.entry_node().unwrap().path;
    assert!(loaded.carried_links.as_ref().unwrap()[path].contains_key(CONSOLE));
    run_clif_package(&config, &entry);
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_standalone_clif_object_links_console() {
    let dir = test_temp_dir("compat-console-clif-object");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { write \"no newline\" }\n").unwrap();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib"));
    let result = faber_cli::package::standalone_linked_compile_result(&config, &entry).unwrap();
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!("single-file Clif object emission: {:?}", result.diagnostics);
    };
    assert!(!object.bytes.is_empty());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated))
    );
    fs::remove_file(&entry).unwrap();
    let missing = faber_cli::package::standalone_linked_compile_result(&config, &entry).unwrap();
    assert!(missing.output.is_none());
    assert_eq!(
        missing.diagnostics[0].diagnostic_id(),
        Some(DiagnosticId::SourceReadFailed)
    );
}

/// Compile without argv, then link and run the actual object with different argv vectors.
/// JIT still parses the caller's arguments before emission.
#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_standalone_object_binds_runtime_operands() {
    let dir = test_temp_dir("compat-console-required-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"@ cli "tool"
@ option name short "n" long "name" type string
@ option { binding = code, long = "code", type = int, coalesce = 0 }
@ operand string input
@ operand rest int counts
main args args exit args.code {
  print args.input
  print args.name coalesce "none"
  print args.counts
}
"#,
    )
    .unwrap();
    let object_config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib"));
    let result =
        faber_cli::package::standalone_linked_compile_result(&object_config, &entry).unwrap();
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!("required-operand object emission: {:?}", result.diagnostics);
    };
    assert!(!object.bytes.is_empty());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated))
    );

    let executable = link_native_clif_test_object(&dir, &object.bytes);
    let run = |args: &[&str]| {
        std::process::Command::new(&executable)
            .args(args)
            .output()
            .unwrap()
    };
    for (args, stdout, status) in [
        (&["Ada"][..], "Ada\nnone\n[]\n", 0),
        (
            &["--name=λ:猫", "--code=7", "--", "-Grace", "-3", "2"],
            "-Grace\nλ:猫\n[-3, 2]\n",
            7,
        ),
        (&["Lin", "-n", "last", "1"], "Lin\nlast\n[1]\n", 0),
    ] {
        let output = run(args);
        assert_eq!(output.status.code(), Some(status), "{args:?}: {output:?}");
        assert_eq!(output.stdout, stdout.as_bytes(), "{args:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
    }
    let missing_native = run(&[]);
    assert!(!missing_native.status.success(), "{missing_native:?}");
    assert!(missing_native.stdout.is_empty(), "{missing_native:?}");
    assert!(
        String::from_utf8_lossy(&missing_native.stderr)
            .contains("missing required CLI operand input")
    );
    for (args, diagnostic) in [
        (&["Ada", "--code", "bad"][..], "invalid CLI value"),
        (&["Ada", "--unknown"], "unknown CLI option"),
        (&["Ada", "--name"], "missing value for CLI option"),
    ] {
        let output = run(args);
        assert!(!output.status.success(), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(diagnostic),
            "{args:?}: {output:?}"
        );
    }
    let help = run(&["--help"]);
    assert!(help.status.success(), "{help:?}");
    assert!(
        String::from_utf8_lossy(&help.stdout).contains("--name"),
        "{help:?}"
    );
    assert!(help.stderr.is_empty(), "{help:?}");

    let seams = crate::test_support::test_mir_seams();
    let jit = clif_config();
    let missing = crate::emit::compile_file_clif(&jit, &entry, &seams, Some(&[]));
    assert!(
        missing.output.is_none(),
        "missing operand compiled: {:?}",
        missing.diagnostics
    );
    assert!(
        missing.diagnostics.iter().any(|diag| diag.diagnostic_id()
            == Some(DiagnosticId::PackageMirCliSurfaceUnsupported)
            && diag
                .args
                .iter()
                .any(|arg| arg.name == "operand" && arg.value == "input")),
        "{:?}",
        missing.diagnostics
    );
    let supplied = crate::emit::compile_file_clif(&jit, &entry, &seams, Some(&["Ada".to_owned()]));
    assert!(
        matches!(supplied.output, Some(radix_module::Output::ClifJit(_))),
        "supplied operand: {:?}",
        supplied.diagnostics
    );
}

/// Link only: Cargo already built the matching runtime staticlib as a dependency of this test.
#[cfg(feature = "mir-clif")]
pub(crate) fn link_native_clif_test_object(
    dir: &std::path::Path,
    bytes: &[u8],
) -> std::path::PathBuf {
    let object = dir.join("native.o");
    let executable = dir.join("native");
    fs::write(&object, bytes).unwrap();
    let test = std::env::current_exe().unwrap();
    let archive = fs::read_dir(test.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("libfaber_rt_clif-") && name.ends_with(".a")
        })
        .max_by_key(|entry| {
            entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .unwrap()
        })
        .unwrap_or_else(|| panic!("missing Cargo-built CLIF runtime archive next to {test:?}"))
        .path();
    let flags: &[&str] = if cfg!(target_os = "macos") {
        &[
            "-Wl,-dead_strip",
            "-framework",
            "Security",
            "-framework",
            "CoreFoundation",
        ]
    } else {
        &["-Wl,--gc-sections", "-lm", "-ldl", "-lpthread"]
    };
    let link = std::process::Command::new("cc")
        .arg(object)
        .arg(&archive)
        .args(flags)
        .arg("-o")
        .arg(&executable)
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "link with {archive:?}: {}",
        String::from_utf8_lossy(&link.stderr)
    );
    executable
}

#[cfg(feature = "mir-wasm")]
#[test]
fn deprecated_io_rewrite_wasm_links_console_provider() {
    let dir = test_temp_dir("compat-console-wasm");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "main { let _ line ← read line\n print line\n warn \"stderr\" }\n",
    )
    .unwrap();
    let config = Config::default().with_target(Target::MirWasm);
    let seams = crate::test_support::test_mir_seams();
    let result = crate::wasm::compile_file_wasm_text(&config, &entry, &seams);
    let Some(radix_module::Output::WasmText(output)) = result.output else {
        panic!(
            "single-file Wasm console emission: {:?}",
            result.diagnostics
        );
    };
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|diag| diag.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated))
            .count(),
        3
    );
    assert!(!output.code.contains("faber_external"), "{}", output.code);
    assert!(
        !output.code.contains("read_bytes"),
        "unused console export was retained"
    );
    assert!(output.code.contains("(call $__faber_rt_v1_fatal_opaque "));
    for (member, count) in [("read_line", 1), ("sink", 2)] {
        let functions: Vec<_> = output
            .code
            .lines()
            .filter_map(|line| line.trim_start().strip_prefix("(func $"))
            .filter_map(|declaration| declaration.split_whitespace().next())
            .filter(|name| name.contains(member))
            .collect();
        assert_eq!(functions.len(), count, "{member}: {}", output.code);
        for function in functions {
            assert!(
                output.code.contains(&format!("(call ${function}")),
                "{function}: {}",
                output.code
            );
        }
    }
    let package = analyze_package(&config, &entry, &test_analysis_seams()).unwrap();
    crate::mir::with_check_lowered_package_mir_from_graph(
        &config, package, &seams, |unit| {
            use radix_mir::{MirIntrinsic, MirStatementKind, MirTerminatorKind};
            let functions = &unit.validated.program().functions;
            let named = |name| functions.iter().filter(|function| {
                function.name.is_some_and(|sym| unit.interner.resolve(sym) == name)
            }).count();
            assert_eq!(named("read_line"), 1);
            assert_eq!(named("sink"), 2, "stdout and stderr provider bodies");
            let names = radix_mir::names::MirNames::new(unit.validated.program(), unit.validated.validation().types.as_table(), &unit.interner);
            let body = names.explicit_entry_function().unwrap();
            assert_eq!(body.blocks.iter().filter(|block| matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. })).count(), 2);
            assert!(body.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Panic)
            }));
            let (wat, bytes) = radix_mir_wasm::emit_wasm_text_and_binary_probe_with_context(
                &unit.validated, &unit.interner,
            ).unwrap_or_else(|error| panic!("Wasm console emission: {error}"));
            let module = wasmi::Module::new(&wasmi::Engine::default(), &bytes[..])
                .unwrap_or_else(|error| panic!("invalid console module: {error}\n{wat}"));
            assert!(module.imports().all(|import| import.module() != "faber_external"));
            for function in functions.iter().filter(|function| {
                function.name.is_some_and(|name| matches!(unit.interner.resolve(name), "read_line" | "sink"))
            }) {
                let name = names.function(function);
                assert!(wat.contains(&format!("(func ${name} ")), "missing provider definition {name}");
                assert!(wat.contains(&format!("(call ${name}")), "missing internal use of {name}");
            }
            assert!(wat.contains("(call $__faber_rt_v1_sermo_materialize_text "));
            assert!(wat.contains("(drop (call $__faber_rt_v1_sermo_materialize_valor "));
            assert!(wat.contains("(call $__faber_rt_v1_fatal_opaque "));
            assert!(!body.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Diagnostic(_) | MirIntrinsic::ReadLine))
            }));
        },
    ).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
}

#[test]
fn deprecated_io_rewrite_rejects_missing_and_malformed_dependencies() {
    let dir = test_temp_dir("compat-console-dependency");
    let home = dir.join("lib");
    let norma = home.join("norma/src");
    fs::create_dir_all(&norma).unwrap();
    let main = dir.join("main.fab");
    let config = Config::default().with_library_home(home);
    fs::write(&main, "main { let _ input ← read }\n").unwrap();
    assert!(analyze_package(&config, &main, &test_analysis_seams()).is_ok());
    let source = "main { print 1 }\n";
    fs::write(&main, source).unwrap();
    for provider in [
        None,
        Some("@ public\nfn wrong() → void {}\n"),
        Some("@ public\nfn broken(\n"),
    ] {
        if let Some(provider) = provider {
            fs::write(norma.join("console.fab"), provider).unwrap();
        }
        let Err(diagnostics) = analyze_package(&config, &main, &test_analysis_seams()) else {
            panic!("required console dependency was accepted: {provider:?}");
        };
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.issue() == Some("deprecated_io_console_dependency")),
            "{diagnostics:?}"
        );
        let session = radix_module::driver::Session::new(config.clone());
        let Err(diagnostic) =
            radix_module::program::prepare_program_module(&main, source, &session)
        else {
            panic!("file preparation accepted required console dependency: {provider:?}");
        };
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.value == "deprecated_io_console_dependency"),
            "{diagnostic:?}"
        );
    }
}

#[test]
fn deprecated_io_rewrite_console_dependencies_are_demand_driven_and_cycle_safe() {
    let dir = test_temp_dir("compat-console-cycle");
    let home = dir.join("lib");
    let norma = home.join("norma/src");
    fs::create_dir_all(&norma).unwrap();
    let workspace_norma =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma/src");
    for name in ["console.fab", "fault.fab", "sink.fab", "value.fab"] {
        fs::copy(workspace_norma.join(name), norma.join(name)).unwrap();
    }
    let entry = dir.join("main.fab");
    let config = Config::default().with_library_home(home);
    let check = |source: &str| {
        fs::write(&entry, source).unwrap();
        analyze_package(&config, &entry, &test_analysis_seams())
    };
    // Both dependencies are analyzed without installing a reverse console edge.
    let no_output =
        check("import from \"norma:fault\"\nimport from \"norma:sink\"\n\nmain {}\n").unwrap();
    assert!(
        no_output
            .entry_node()
            .unwrap()
            .analysis
            .provider_units
            .get(CONSOLE)
            .is_none()
    );
    assert!(check("main { print 42 }\n").is_ok());

    // A provider with a genuine backedge fails closed; a provisional console
    // interface must never let one of its unfinished dependencies proceed.
    let fault = norma.join("fault.fab");
    let mut source = fs::read_to_string(&fault).unwrap();
    source.push_str("\nfn console_cycle() → void { print 42 }\n");
    fs::write(fault, source).unwrap();
    let diagnostics = check("main { print 42 }\n").err().unwrap();
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.issue() == Some("deprecated_io_console_dependency")),
        "{diagnostics:?}"
    );
    let session = radix_module::driver::Session::new(config);
    let result =
        radix_module::program::prepare_program_module(&entry, "main { print 42 }\n", &session);
    assert!(result.err().is_some_and(|diagnostic| {
        diagnostic
            .args
            .iter()
            .any(|arg| arg.value == "deprecated_io_console_dependency")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn deprecated_io_rewrite_rust_package_console_module_does_not_replace_sibling() {
    let dir = test_temp_dir("compat-console-rust-collision");
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("console.fab"),
        "@ public\nfn decoy() → string { return \"authored\" }\n",
    )
    .unwrap();
    fs::write(&entry, "import from \"./console\"\n\nmain { let _ line ← read line\n print console.decoy(), line }\n").unwrap();
    let output = crate::emit::compile_package(
        &Config::default().with_target(Target::HirRust),
        &entry,
        &crate::emit::EmissionSeams::with_analysis(test_analysis_seams()),
    );
    let Some(radix_module::Output::Rust(output)) = output.output else {
        panic!("{:?}", output.diagnostics);
    };
    for expected in [
        "mod console {",
        "fn decoy() -> String",
        "crate::console::decoy()",
        "mod __faber_compat_console_0 {",
        "faber::trap::fail_result(crate::__faber_compat_console_0::read_line())",
        "fn read_line() -> Result<Option<String>, String>",
        "impl crate::sink::Sink<String> for ConsoleOut",
        "impl crate::sink::Sink<String> for ConsoleErr",
    ] {
        assert!(
            output.code.contains(expected),
            "missing {expected:?}\n{}",
            output.code
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_reference_cases_compile_single_file() {
    const CHILD: &str = "FABER_REFERENCE_CONSOLE_CASE";
    const START: &str = "-- reference output start --\n";
    const END: &str = "-- reference output end --\n";
    if let Some(path) = std::env::var_os(CHILD) {
        let result = crate::emit::compile_file_clif(
            &clif_config(),
            std::path::Path::new(&path),
            &crate::test_support::test_mir_seams(),
            Some(&[]),
        );
        let Some(radix_module::Output::ClifJit(image)) = result.output else {
            panic!("{:?}", result.diagnostics);
        };
        use std::io::Write;
        print!("{START}");
        std::io::stdout().flush().unwrap();
        let mut status = None;
        // SAFETY: the registered runtime supplies the arena for the compiled image.
        unsafe {
            (radix_module::installed_clif_host_ops()
                .unwrap()
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()))
            });
        }
        assert_eq!(status, Some(0));
        print!("{END}");
        return;
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let dir = test_temp_dir("compat-console-reference");
    for case in [
        "concept/range-head-sugar-en/nested-reduction.fab",
        "keyword/ex/objectum.fab",
        "keyword/fac/fac-discipline-la.fab",
        "keyword/fac/fac-discipline.fab",
        "keyword/fac/fac-omnia-dum-continue.fab",
        "keyword/idonea/eligible-la.fab",
        "keyword/idonea/eligible.fab",
    ] {
        let source = fs::read_to_string(root.join(case)).unwrap();
        let (_, expected) = source.split_once("+++ text stdout\n").unwrap();
        let path = dir.join("main.fab");
        fs::write(&path, &source).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "deprecated_io_rewrite_test::deprecated_io_reference_cases_compile_single_file",
                "--nocapture",
            ])
            .env(CHILD, &path)
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            output.status.success(),
            "{case}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let actual = stdout
            .split_once(START)
            .unwrap()
            .1
            .split_once(END)
            .unwrap()
            .0;
        assert_eq!(actual, expected, "{case}");
    }
}
