#![cfg(all(feature = "mir-clif", feature = "private-tests"))]
//! Shared subprocess harness for running Faber packages and linked test functions
//! on the Cranelift JIT inside `radix-program` unit tests.

use super::*;
use radix_mir_values::BufferHost;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::process::Command;

const CHILD_SPEC_ENV: &str = "RADIX_PROGRAM_CLIF_TEST_SPEC";
const STDOUT_BEGIN_MARKER: &str = "RADIX_PROGRAM_CLIF_STDOUT_BEGIN\n";
const PREPARE_FAILED_EXIT: i32 = 124;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum ClifPackageMode {
    /// Run the package entry (`incipit` / `main`) via `with_interpreted_bound_package_mir`.
    Entry,
    /// Link the package's `proba` / `test` roots via `with_linked_test_package_lowered_mir` and
    /// execute the `test_index`-th test function in `function_ids`.
    LinkedTest {
        /// When `Some`, isolate that `.proba` root's local closure before linking (mirroring `faber test`).
        proba_root: Option<PathBuf>,
        /// When `Some`, link the named function instead of `test` blocks.
        fn_name: Option<String>,
        test_index: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ClifPackageRequest {
    pub(crate) input: PathBuf,
    pub(crate) library_home: Option<PathBuf>,
    pub(crate) latin_locale: bool,
    pub(crate) host_kernels: bool,
    pub(crate) args: Vec<String>,
    pub(crate) mode: ClifPackageMode,
    pub(crate) require_cache_hits: bool,
}

impl ClifPackageRequest {
    pub(crate) fn entry(input: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            library_home: None,
            latin_locale: false,
            host_kernels: false,
            args: Vec::new(),
            mode: ClifPackageMode::Entry,
            require_cache_hits: false,
        }
    }

    pub(crate) fn linked_test(
        input: impl Into<PathBuf>,
        proba_root: Option<PathBuf>,
        test_index: usize,
    ) -> Self {
        Self {
            mode: ClifPackageMode::LinkedTest {
                proba_root,
                fn_name: None,
                test_index,
            },
            ..Self::entry(input)
        }
    }

    pub(crate) fn linked_fn(input: impl Into<PathBuf>, fn_name: impl Into<String>) -> Self {
        Self {
            mode: ClifPackageMode::LinkedTest {
                proba_root: None,
                fn_name: Some(fn_name.into()),
                test_index: 0,
            },
            ..Self::entry(input)
        }
    }

    pub(crate) fn with_library_home(mut self, path: impl Into<PathBuf>) -> Self {
        self.library_home = Some(path.into());
        self
    }

    pub(crate) fn with_latin_locale(mut self) -> Self {
        self.latin_locale = true;
        self
    }

    pub(crate) fn with_host_kernels(mut self) -> Self {
        self.host_kernels = true;
        self
    }

    pub(crate) fn with_args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }

    pub(crate) fn with_test_root(mut self, path: impl Into<PathBuf>) -> Self {
        if let ClifPackageMode::LinkedTest { proba_root, .. } = &mut self.mode {
            *proba_root = Some(path.into());
        }
        self
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ClifPackageOutput {
    pub(crate) exit_code: Option<i32>,
    pub(crate) stdout_lines: Vec<String>,
    pub(crate) stderr: String,
    pub(crate) prepare_failed: bool,
}

impl ClifPackageOutput {
    pub(crate) fn assert_ok(&self) -> &[String] {
        assert!(
            !self.prepare_failed && self.exit_code == Some(0),
            "package CLIF JIT failed (prepare_failed={}, exit={:?}):\nstdout:\n{}\nstderr:\n{}",
            self.prepare_failed,
            self.exit_code,
            self.stdout_lines.join("\n"),
            self.stderr
        );
        &self.stdout_lines
    }
}

pub(crate) fn run_package_clif_jit(request: &ClifPackageRequest) -> ClifPackageOutput {
    let spec = serde_json::to_string(request).expect("serialize package CLIF run request");
    let child = Command::new(std::env::current_exe().expect("current test binary"))
        .args([
            "--exact",
            "mir::clif_harness_test::clif_jit_package_child_runner",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD_SPEC_ENV, spec)
        .output()
        .expect("spawn package CLIF JIT child runner");

    let raw_stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr).into_owned();
    let exit_code = child.status.code();
    let prepare_failed = exit_code == Some(PREPARE_FAILED_EXIT);
    let stdout_lines = raw_stdout
        .split_once(STDOUT_BEGIN_MARKER)
        .map(|(_, body)| body.lines().map(ToOwned::to_owned).collect())
        .unwrap_or_default();

    ClifPackageOutput {
        exit_code,
        stdout_lines,
        stderr,
        prepare_failed,
    }
}

/// Analyze and link all `.proba` test functions in `input`, then execute each one
/// in an isolated CLIF JIT subprocess and return their concatenated stdout lines.
pub(crate) fn run_all_linked_tests_clif_jit(
    input: &Path,
    library_home: Option<&Path>,
    proba_root: Option<&Path>,
) -> Vec<String> {
    let mut base = ClifPackageRequest::linked_test(input, proba_root.map(Path::to_path_buf), 0);
    if let Some(lib) = library_home {
        base = base.with_library_home(lib);
    }
    let config = build_config(&base);
    let (package, scope) = prepare_linked_test_package(&config, input, proba_root, None)
        .unwrap_or_else(|diagnostics| {
            panic!("prepare linked test package failed: {diagnostics:?}")
        });
    let count = with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |_lowered, ids| ids.len(),
    )
    .unwrap_or_else(|diagnostics| panic!("link test package failed: {diagnostics:?}"));
    assert!(count > 0, "expected at least one linked test function");
    let mut stdout = Vec::new();
    for index in 0..count {
        let mut req =
            ClifPackageRequest::linked_test(input, proba_root.map(Path::to_path_buf), index);
        if let Some(lib) = library_home {
            req = req.with_library_home(lib);
        }
        let out = run_package_clif_jit(&req);
        stdout.extend_from_slice(out.assert_ok());
    }
    stdout
}

pub(super) fn build_config(request: &ClifPackageRequest) -> Config {
    let mut config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_dev_locale_root();
    if let Some(lib_home) = &request.library_home {
        config = config.with_library_home(lib_home.clone());
    }
    if request.latin_locale {
        config = config.with_latin_locale();
    }
    if request.host_kernels {
        config = config.with_host_kernels();
    }
    config
}

fn prepare_linked_test_package(
    config: &Config,
    input: &Path,
    proba_root: Option<&Path>,
    fn_name: Option<&str>,
) -> Result<(AnalyzedProgram, TestPackageScope), Vec<Diagnostic>> {
    let mut package = crate::analyze::analyze_package_for_tests(
        config,
        input,
        None,
        &crate::test_support::test_analysis_seams(),
    )?;
    if let Some(proba_path) = proba_root {
        let (root_id, _) = package
            .node_by_path(proba_path)
            .ok_or_else(|| vec![mir_diag(proba_path, "proba root is not an analyzed node")])?;
        let root_id = root_id.clone();
        let included = package.imports.local_closure(std::iter::once(&root_id));
        package.nodes.retain(|id, _| included.contains(id));
        package.entry = Some(root_id.clone());
        package.roots = vec![root_id];
    }
    let mut functions = Vec::new();
    for unit in package.nodes.values() {
        for item in &unit.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind {
                let matches = match fn_name {
                    Some(target) => unit.analysis.interner.resolve(function.name) == target,
                    None => function.test.is_some(),
                };
                if matches {
                    functions.push((unit.path.clone(), item.def_id));
                }
            }
        }
    }
    let scope = TestPackageScope::for_program(&package, functions);
    Ok((package, scope))
}

fn execute_validated_entry(
    input: &Path,
    lowered: &LoweredMirUnit<'_>,
    validated: &radix_mir::ValidatedMir<'_>,
    entry_id: MirFunctionId,
    args: Vec<String>,
    cli_exit_code: Option<i32>,
) -> ! {
    faber_cli::package::register_clif_runtime();
    let runtime = radix_module::installed_clif_runtime().expect("linked CLIF runtime");
    let host_ops = radix_module::installed_clif_host_ops().expect("linked CLIF host ops");

    // Try plain CLIF JIT first (supports custom argv and preserves exact CLI exit code).
    if let Ok(program) = radix_mir_clif::emit_jit_function(
        validated,
        &lowered.interner,
        &runtime.symbols(),
        None,
        entry_id,
    ) {
        print!("{STDOUT_BEGIN_MARKER}");
        let _ = std::io::stdout().flush();
        let mut status = 0;
        // SAFETY: runtime and host_ops come from the same linked CLIF runtime.
        unsafe {
            (host_ops.run_with_arena)(args, &mut |arena| {
                status = (program.incipit())(arena.cast_mut());
            });
        }
        let final_status = if status == 0 {
            cli_exit_code.unwrap_or(0)
        } else {
            status
        };
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        std::process::exit(final_status);
    }

    // Fall back to the host-tensor CLIF route for packages that use dense tensor ops.
    let session = faber_cli::package::CaseDeviceSession::Absent;
    let _ = input;
    print!("{STDOUT_BEGIN_MARKER}");
    let _ = std::io::stdout().flush();
    match faber_cli::package::run_test_case(validated, &lowered.interner, entry_id, &session) {}
}

#[test]
fn clif_jit_package_child_runner() {
    let Some(spec) = std::env::var_os(CHILD_SPEC_ENV) else {
        return;
    };
    let request: ClifPackageRequest =
        serde_json::from_str(&spec.to_string_lossy()).expect("parse package CLIF run request");
    let config = build_config(&request);
    let seams = crate::test_support::test_mir_seams();

    match &request.mode {
        ClifPackageMode::Entry => {
            let mut host = BufferHost::with_argumenta(request.args.clone());
            let result: Result<(), Vec<Diagnostic>> = with_interpreted_bound_package_mir(
                &config,
                &request.input,
                &mut host,
                &seams,
                |lowered, validated, cli_exit_code, _host| {
                    if request.require_cache_hits {
                        assert!(
                            crate::library::take_hir_section_cache_hits() > 0,
                            "expected HIR cache hits"
                        );
                        assert!(
                            crate::mir::take_mir_section_cache_hits() > 0,
                            "expected MIR cache hits"
                        );
                    }
                    let entry_id = radix_mir::MirNames::new(
                        validated.program(),
                        validated.validation().types.as_table(),
                        &lowered.interner,
                    )
                    .explicit_entry_function()
                    .map(|f| f.id)
                    .ok_or_else(|| vec![mir_diag(&request.input, "no explicit entry function")])?;
                    execute_validated_entry(
                        &request.input,
                        lowered,
                        validated,
                        entry_id,
                        request.args.clone(),
                        cli_exit_code,
                    )
                },
            );
            if let Err(diagnostics) = result {
                eprintln!("PACKAGE_CLIF_PREPARE_DIAGNOSTICS: {diagnostics:?}");
                let _ = std::io::stderr().flush();
                std::process::exit(PREPARE_FAILED_EXIT);
            }
        }
        ClifPackageMode::LinkedTest {
            proba_root,
            fn_name,
            test_index,
        } => {
            let (package, scope) = match prepare_linked_test_package(
                &config,
                &request.input,
                proba_root.as_deref(),
                fn_name.as_deref(),
            ) {
                Ok(pair) => pair,
                Err(diagnostics) => {
                    eprintln!("PACKAGE_CLIF_ANALYZE_DIAGNOSTICS: {diagnostics:?}");
                    let _ = std::io::stderr().flush();
                    std::process::exit(PREPARE_FAILED_EXIT);
                }
            };
            let result: Result<(), Vec<Diagnostic>> = with_linked_test_package_lowered_mir(
                package,
                &scope,
                &config,
                &seams,
                |lowered, test_functions| {
                    let Some(&fn_id) = test_functions.values().nth(*test_index) else {
                        eprintln!(
                            "PACKAGE_CLIF_LINK_DIAGNOSTICS: linked test index {test_index} out of bounds"
                        );
                        let _ = std::io::stderr().flush();
                        std::process::exit(PREPARE_FAILED_EXIT);
                    };
                    execute_validated_entry(
                        &request.input,
                        lowered,
                        &lowered.validated,
                        fn_id,
                        Vec::new(),
                        None,
                    )
                },
            );
            if let Err(diagnostics) = result {
                eprintln!("PACKAGE_CLIF_LINK_DIAGNOSTICS: {diagnostics:?}");
                let _ = std::io::stderr().flush();
                std::process::exit(PREPARE_FAILED_EXIT);
            }
        }
    }
}
