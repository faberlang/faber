//! Package-level reserved console closure, from authored units and nested libraries.

use std::fs;

use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use radix_module::semantic::deprecated_io::CONSOLE;

use crate::analyze::analyze_package;
use crate::test_support::{test_analysis_seams, test_temp_dir};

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
    let package = analyze_package(&config, &entry, &test_analysis_seams()).unwrap();
    crate::mir::with_check_lowered_package_mir_from_graph(
        &config, package, &crate::test_support::test_mir_seams(), |unit| {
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
