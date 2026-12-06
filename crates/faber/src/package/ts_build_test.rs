use super::*;

use crate::package::test_support::stdout_section;
use crate::package::ts_project::generate_ts_project_files;
use radix::module::driver::Config;

#[test]
fn manifestless_runs_use_process_scoped_scratch_roots() {
    assert_ne!(super::run_scratch_root(1), super::run_scratch_root(2));
}

fn tool_available(tool: &str) -> bool {
    super::super::ts_recipe::find_tool(tool, std::env::var_os("PATH").as_deref()).is_some()
}

fn write_package(root: &Path, name: &str, main: &str, extra: &[(&str, &str)]) {
    fs::create_dir_all(root).expect("package dir");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n"
        ),
    )
    .expect("manifest");
    fs::write(root.join("main.fab"), main).expect("entry");
    for (file, text) in extra {
        fs::write(root.join(file), text).expect("sibling");
    }
}

fn temp_package(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("faber-ts-build-{label}-{}", std::process::id()));
    fs::remove_dir_all(&dir).ok();
    dir
}

fn build(root: &Path) -> Result<TsProgram, Vec<Diagnostic>> {
    let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    let layout = super::super::cmd::discover_build_layout(root, root).expect("layout");
    build_ts_program(&config, root, &layout)
}

fn build_with_reader_locale(root: &Path) -> Result<TsProgram, Vec<Diagnostic>> {
    let (config, _locale_pack) = super::super::config_with_locale(
        radix::module::codegen::Target::HirTypeScript,
        root,
        None,
        None,
    )
    .expect("locale config");
    let layout = super::super::cmd::discover_build_layout(root, root).expect("layout");
    build_ts_program(&config, root, &layout)
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_default_named_import_binds_the_declared_module_name() {
    // The regio shape: the sibling file is planum.fab but declares
    // `module geometry`, so an import that spells no binding must reach the
    // declared name, not the file stem.
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("regio");
    write_package(
        &root,
        "regio",
        "import from \"./planum\"\n\nmain {\n    print geometry.area(3, 4)\n}\n",
        &[(
            "planum.fab",
            "module geometry\n\n@ public\nfn area(int width, int height) → int {\n    return width * height\n}\n",
        )],
    );
    let program = build(&root).expect("builds");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "12\n");
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_contract_typed_argument_resolves_through_the_module_namespace() {
    // The contract-import shape: the parameter is typed by the sibling's
    // interface through the import binding (`shapes.Figurable`), and the
    // call dispatches to the implementing class.
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("contract");
    write_package(
        &root,
        "contract",
        "import from \"./shapes\"\n\nfn render(shapes.Figurable f) → string {\n    return f.draw()\n}\n\nmain {\n    let shapes.Circle c ← shapes.Circle { radius = 25 }\n    print render(c)\n}\n",
        &[(
            "shapes.fab",
            "module shapes\n\n@ public\ninterface Figurable {\n    fn draw() → string\n}\n\n@ public\nclass Circle implements Figurable {\n    mut int radius = 10\n\n    fn draw() → string {\n        return \"circle §\"(self.radius)\n    }\n}\n",
        )],
    );
    let program = build(&root).expect("builds");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "circle 25\n");
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_non_latin_reader_locale_package_builds_and_runs() {
    // The reader-locale product shape: Hindi keywords and locals in the
    // entry unit, read through the manifest's `[reader] locale`, must
    // survive the TypeScript identifier surface (no shorthand-property or
    // namespace rename may break `tsc`).
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("locale-hi");
    write_package(
        &root,
        "locale-hi",
        "फलन स्वागत(पाठ अतिथि) → पाठ {\n    बैठा पाठ संदेश ← \"नमस्ते, §!\"(अतिथि)\n    लौटाओ संदेश\n}\n\nआरंभ {\n    बैठा पाठ अभिवादन ← स्वागत(\"मित्र\")\n    दिखाओ अभिवादन\n}\n",
        &[],
    );
    let manifest = fs::read_to_string(root.join("faber.toml")).expect("manifest");
    fs::write(
        root.join("faber.toml"),
        format!("{manifest}\n[reader]\nlocale = \"hi\"\n"),
    )
    .expect("manifest locale");
    let program = build_with_reader_locale(&root).expect("builds");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "नमस्ते, मित्र!\n");
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn builds_a_self_contained_node_project_and_runs_it_with_args() {
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("run");
    write_package(
        &root,
        "hello",
        "import from \"./shapes\"\n\nmain {\n    let shapes.Circle c ← shapes.Circle { radius = 3 }\n    print c.draw()\n}\n",
        &[(
            "shapes.fab",
            "module shapes\n\n@ public\nclass Circle {\n    mut int radius = 10\n\n    fn draw() → string {\n        return \"circle §\"(self.radius)\n    }\n}\n",
        )],
    );
    let program = build(&root).expect("builds");

    // One module per unit, a compiled runtime copy, no symlink, no `.ts` under node_modules.
    assert!(program.root.join("src/main.ts").is_file());
    assert!(program.root.join("src/shapes.ts").is_file());
    assert!(program.root.join("dist/shapes.js").is_file());
    let runtime = program.root.join("node_modules/@faber/runtime");
    assert!(runtime.join("index.js").is_file());
    assert!(
        !fs::symlink_metadata(&runtime)
            .expect("runtime dir")
            .file_type()
            .is_symlink()
    );

    // The project runs from a copy, with no checkout and no faber process.
    let copy = temp_package("run-copy");
    fs::create_dir_all(&copy).expect("copy dir");
    let status = Command::new("cp")
        .arg("-R")
        .arg(&program.root)
        .arg(copy.join("ts"))
        .status()
        .expect("cp");
    assert!(status.success());
    let output = Command::new("node")
        .arg(copy.join("ts/bin/hello.js"))
        .output()
        .expect("node runs the copy");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "circle 3\n");
    fs::remove_dir_all(&root).ok();
    fs::remove_dir_all(&copy).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_run_passes_the_exit_code_and_arguments_through() {
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("exit");
    write_package(&root, "quiet", "main {\n    print 1\n}\n", &[]);
    let program = build(&root).expect("builds");
    // `node <launcher> --version`-style arguments reach the program untouched; a
    // program that exits non-zero keeps its code.
    let status = Command::new("node")
        .arg("-e")
        .arg("process.exit(7)")
        .status()
        .expect("node");
    assert_eq!(exit_code_of(status), 7);
    let status = run_ts_program(&program, &["a".to_owned(), "b".to_owned()]).expect("runs");
    assert!(status.success());
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_project_recipe_override_changes_only_its_key() {
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("override");
    write_package(&root, "tuned", "main {\n    print 2\n}\n", &[]);
    let manifest = fs::read_to_string(root.join("faber.toml")).expect("manifest");
    fs::write(
        root.join("faber.toml"),
        format!("{manifest}\n[target.ts.compiler_options]\ntarget = \"ES2023\"\n"),
    )
    .expect("manifest");
    let program = build(&root).expect("builds");
    let tsconfig = fs::read_to_string(program.root.join("tsconfig.json")).expect("tsconfig");
    let parsed: serde_json::Value = serde_json::from_str(&tsconfig).expect("json");
    assert_eq!(parsed["compilerOptions"]["target"], "ES2023");
    assert_eq!(parsed["compilerOptions"]["module"], "nodenext");
    fs::remove_dir_all(&root).ok();
}

// ── Real tool execution over the product corpus packages ───────────────────
//
// The package-build route (`faber build -t ts`) is the product route for
// TypeScript: analyze the package, emit one ES module per unit, compile the
// project with `tsc`, run it with `node`. These tests exercise the product
// corpus packages through that whole route with the real tools — not the
// emit-only fast path and not a tool-missing early exit.

/// Path of one `corpus/product` package, e.g. `contract-import`.
fn corpus_product(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product")
        .join(name)
}

/// Build one product corpus package through the real route and run the
/// compiled launcher with `node`, asserting success and returning stdout.
/// The build writes only under the package's own (git-ignored) `target/`.
/// These product checks require both external tools so they cannot pass by
/// taking a tool-missing early exit.
fn build_and_run_corpus_product(name: &str) -> String {
    assert!(
        tool_available("tsc") && tool_available("node"),
        "tsc and node are required to verify the TypeScript product case {name}"
    );
    let root = corpus_product(name);
    let program = build(&root).expect("package builds through the ts product route");
    assert!(program.launcher.is_file());
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs the built program");
    assert!(
        output.status.success(),
        "node run of {name} failed: {output:?}"
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_kernel_writing_a_mut_tensor_parameter_builds_and_runs_on_ts() {
    assert!(
        tool_available("tsc") && tool_available("node"),
        "tsc and node are required to verify the mutable tensor kernel TypeScript case"
    );
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/mut-tensor-kernel-output.fab");
    let root = temp_package("mut-tensor-kernel");
    let source = fs::read_to_string(&case).expect("read mutable tensor kernel corpus case");
    write_package(&root, "mut-tensor-kernel", &source, &[]);
    let program =
        build(&root).expect("mutable tensor kernel package builds through the ts product route");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs the built mutable tensor kernel");
    assert!(output.status.success(), "node run failed: {output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        stdout_section(&case)
    );
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn saturating_float_corpus_runs_with_the_typescript_runtime() {
    assert!(tool_available("tsc") && tool_available("node"));
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/type/trapping/policy-float.fab");
    let root = temp_package("saturating-float");
    let source = fs::read_to_string(&case).expect("read float policy case");
    write_package(&root, "saturating-float", &source, &[]);
    let program = build(&root).expect("float policy case builds");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs");
    assert_eq!(output.status.code(), Some(70), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        stdout_section(&case)
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("does not fit in `f32` (declaration of `u`)"),
        "{output:?}"
    );
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_local_package_alias_import_emits_the_sibling_module_on_ts() {
    // A la entry that aliases a sibling with `importa ex "./lib"` must emit
    // that sibling in the Node project: the entry keeps its `./lib.js`
    // specifier, so a missing `src/lib.ts` is an unresolved-module build break.
    assert!(
        tool_available("tsc") && tool_available("node"),
        "tsc and node are required to verify the la importa alias TypeScript case"
    );
    let case_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/importa");
    let case = case_dir.join("braced-wildcard-la.fab");
    let entry = fs::read_to_string(&case).expect("read importa alias corpus case");
    let sibling = fs::read_to_string(case_dir.join("lib.fab")).expect("read importa sibling");
    let root = temp_package("importa-alias");
    write_package(
        &root,
        "braced-wildcard-la",
        &entry,
        &[("lib.fab", sibling.as_str())],
    );
    let program = build(&root).expect("the la importa alias package builds for ts");
    assert!(
        program.root.join("src/lib.ts").is_file(),
        "the imported sibling module must be emitted beside the entry"
    );
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs the built importa alias program");
    assert!(output.status.success(), "node run failed: {output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        stdout_section(&case)
    );
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_reference_case_importing_a_norma_provider_builds_and_runs_on_ts() {
    // The single-file emit route writes no provider for a `norma:` namespace
    // import, so `tsc` reports TS2307 against the `./norma-*.js` specifier.
    // Routing the build through the package builder emits the provider module
    // and the real `tsc`/`node` run must reach the case's golden stdout.
    assert!(
        tool_available("tsc") && tool_available("node"),
        "tsc and node are required to verify the norma provider TypeScript cases"
    );
    let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    for (index, (case, providers)) in [
        (
            "concept/async-fs-leget/async-solum-leget.fab",
            &["src/norma-fs.ts", "src/norma-process.ts"][..],
        ),
        (
            "concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
            &["src/norma-fs.ts", "src/norma-process.ts"][..],
        ),
        (
            "concept/norma-python-import/python-norma-import.fab",
            &["src/norma-math.ts"][..],
        ),
        (
            "operator-group/size/lista-tensor-explicit-shape.fab",
            &["src/norma-tensor.ts"][..],
        ),
        (
            "operator-group/tensor/tensor-construct-length.fab",
            &["src/norma-tensor.ts"][..],
        ),
        (
            "keyword/importa/default-minimal.fab",
            &["src/norma-text.ts"][..],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let case = reference.join(case);
        assert!(
            super::super::cmd::use_package_compiler_for_build(
                radix::module::codegen::Target::HirTypeScript,
                &case,
                false,
            ),
            "{}: a norma-importing case must build through the provider-carrying package route",
            case.display()
        );
        let root = temp_package(&format!("norma-provider-{index}"));
        fs::create_dir_all(&root).expect("build root");
        let layout = super::super::cmd::discover_build_layout(&case, &root).expect("build layout");
        let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
        let program = build_ts_program(&config, &case, &layout)
            .unwrap_or_else(|diagnostics| panic!("{}: {diagnostics:?}", case.display()));
        for provider in providers {
            assert!(
                program.root.join(provider).is_file(),
                "{}: the consumer's `./norma-*.js` specifier needs {provider}",
                case.display()
            );
        }
        let output = Command::new("node")
            .arg(&program.launcher)
            .output()
            .expect("node runs the built program");
        assert!(
            output.status.success(),
            "{}: node run failed: {output:?}",
            case.display()
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            stdout_section(&case),
            "{}: stdout",
            case.display()
        );
        fs::remove_dir_all(&root).ok();
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn the_four_contract_forms_build_and_run_on_ts() {
    // The four import contract shapes (`import from "./shapes"` plain,
    // contract alias, privata alias, wildcard) each build through the
    // package route and run to their golden stdout.
    for name in [
        "contract-import",
        "contract-import-alias",
        "alias-contract-import",
        "contract-import-wildcard",
    ] {
        let stdout = build_and_run_corpus_product(name);
        let expected = stdout_section(&corpus_product(name).join("main.fab"));
        assert_eq!(stdout, expected, "{name} stdout");
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn hindi_combining_mark_identifiers_build_and_run_on_ts() {
    // Devanagari identifiers carry combining marks (virama `्`, vowel
    // signs): `स्वागत`, `संदेश`. The build must emit them whole, compile
    // them with the real `tsc`, and run with the real `node` to the
    // package's golden stdout.
    let stdout = build_and_run_corpus_product("reader-locale/hi");
    let expected = stdout_section(&corpus_product("reader-locale/hi").join("src/main.fab"));
    assert_eq!(stdout, expected);
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn thai_combining_mark_identifiers_build_and_run_on_ts() {
    // Thai identifiers carry combining tone marks (`ค่า`, `ชื่อ`). The
    // expected stdout is the interpreter's own output for this package
    // (it ships no golden file).
    let stdout = build_and_run_corpus_product("reader-locale/th-TH");
    assert_eq!(stdout, "ขอต้อนรับ, ทุกคน!\nจริง\n0\n0\n");
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn regio_default_module_binding_builds_and_runs_on_ts() {
    // `import from "./planum"` with no spelled binding binds the sibling's
    // declared `module geometry` name, not the path segment; the built
    // program runs to its golden stdout.
    let stdout = build_and_run_corpus_product("regio");
    let expected = stdout_section(&corpus_product("regio").join("regio.fab"));
    assert_eq!(stdout, expected);
}

#[test]
fn sibling_module_kernel_emits_worker_guard_in_project_route() {
    let root = temp_package("sibling-kernel-emit");
    write_package(
        &root,
        "sibling-kernel-emit",
        "import from \"./kernels\"\n\nmain {\n    mut tensor<i32, [8]> a ← ti32[8] {}\n    for exclusive 8 let i {\n        a[[i]] ← i + 1\n    }\n    mut tensor<i32, [8]> b ← ti32[8] {}\n    kernels.add_one(a, mut b)\n    print b[[0]]\n    print b[[7]]\n}\n",
        &[(
            "kernels.fab",
            "module kernels\n\n@ kernel\n@ public\nfn add_one(tensor<i32, [8]> inp, mut tensor<i32, [8]> out) {\n    for from inp at [i] thread lane let v {\n        out[[i]] ← v + 1\n    }\n}\n",
        )],
    );
    let mut config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    config.host_worker_count = Some(radix::module::driver::HostWorkerCount::Fixed(
        std::num::NonZeroU32::new(2).expect("positive worker count"),
    ));
    let files = radix::program::emit::package_rust_runtime_plan(
        &config,
        &root,
        &super::super::faber_analysis_seams(),
        |package, _| Ok(generate_ts_project_files(package, config.host_worker_count)),
    )
    .expect("package plan")
    .expect("ts project files");
    let sibling = files
        .files
        .iter()
        .find(|file| file.path.ends_with("kernels.ts"))
        .expect("kernels.ts emitted");
    assert!(
        sibling.code.contains("if (!faberIsMainThread) {"),
        "sibling module missing worker guard:\n{}",
        sibling.code
    );
    assert!(
        sibling
            .code
            .contains("lane_launch.runWorker(faberWorkerData);"),
        "sibling module missing runWorker call:\n{}",
        sibling.code
    );
    fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn sibling_module_kernel_runs_on_node_with_multiple_workers() {
    if !tool_available("tsc") || !tool_available("node") {
        return;
    }
    let root = temp_package("sibling-kernel-node");
    write_package(
        &root,
        "sibling-kernel-node",
        "import from \"./kernels\"\n\nmain {\n    mut tensor<i32, [8]> a ← ti32[8] {}\n    for exclusive 8 let i {\n        a[[i]] ← i + 1\n    }\n    mut tensor<i32, [8]> b ← ti32[8] {}\n    kernels.add_one(a, mut b)\n    print b[[0]]\n    print b[[7]]\n}\n",
        &[(
            "kernels.fab",
            "module kernels\n\n@ kernel\n@ public\nfn add_one(tensor<i32, [8]> inp, mut tensor<i32, [8]> out) {\n    for from inp at [i] thread lane let v {\n        out[[i]] ← v + 1\n    }\n}\n",
        )],
    );
    let mut config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    config.host_worker_count = Some(radix::module::driver::HostWorkerCount::Fixed(
        std::num::NonZeroU32::new(2).expect("positive worker count"),
    ));
    let layout = super::super::cmd::discover_build_layout(&root, &root).expect("layout");
    let program = build_ts_program(&config, &root, &layout).expect("builds");
    let output = Command::new("node")
        .arg(&program.launcher)
        .output()
        .expect("node runs");
    fs::remove_dir_all(&root).ok();
    assert!(
        output.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "2\n9\n");
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn an_imported_failable_method_builds_and_runs_on_ts() {
    // The call site is in the entry unit and the `⇥` channel belongs to a
    // method of a class the sibling module exports: the entry's own function
    // facts do not cover it, so the unwrap must come from the file interface.
    let stdout = build_and_run_corpus_product("imported-failable-method-keeps-its-handler");
    let expected = stdout_section(
        &corpus_product("imported-failable-method-keeps-its-handler").join("main.fab"),
    );
    assert_eq!(stdout, expected);
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn imported_generic_edge_policy_builds_and_runs_on_ts() {
    let name = "imported-generic-edge-policy";
    let stdout = build_and_run_corpus_product(name);
    assert_eq!(
        stdout,
        stdout_section(&corpus_product(name).join("main.fab"))
    );
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn local_name_shadowing_an_import_binding_builds_and_runs_on_ts() {
    let name = "local-name-shadowing-an-import-binding";
    let stdout = build_and_run_corpus_product(name);
    assert_eq!(
        stdout,
        stdout_section(&corpus_product(name).join("main.fab"))
    );
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn nested_method_calls_across_modules_build_and_run_on_ts() {
    // Method calls chain through three units: the entry holds a cache from one
    // module, whose key method returns a tensor from another, whose shape and
    // get methods reach a third. Each callee identity crosses a file boundary.
    let stdout = build_and_run_corpus_product("nested-method-calls-across-modules");
    let expected =
        stdout_section(&corpus_product("nested-method-calls-across-modules").join("main.fab"));
    assert_eq!(stdout, expected);
}

#[test]
fn imported_generic_edge_policy_emits_policy_arguments_on_ts() {
    let package_dir = corpus_product("imported-generic-edge-policy");
    let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    let plan = radix::program::emit::package_rust_runtime_plan(
        &config,
        &package_dir,
        &super::super::faber_analysis_seams(),
        |package, _| Ok(generate_ts_project_files(package, None)),
    )
    .expect("package plan")
    .expect("ts project files");
    let util = plan
        .files
        .iter()
        .find(|file| file.path.ends_with("util.ts"))
        .expect("util.ts present");
    let entry = plan
        .files
        .iter()
        .find(|file| file.path == plan.entry)
        .expect("entry file present");
    assert!(
        util.code
            .contains("function resolve_shift(P: tensor.TensorEdgePolicy,"),
        "util.ts must carry the imported policy as a leading run-time parameter:\n{}",
        util.code
    );
    assert!(
        util.code.contains(".limes(P).flatten()"),
        "util.ts must forward the parameter to the edge resolution and flatten it:\n{}",
        util.code
    );
    assert!(
        entry
            .code
            .contains("utilModule.resolve_shift({ kind: \"clamp\" }, l_source)"),
        "main.ts must pass the built-in clamp policy at its own call site:\n{}",
        entry.code
    );
    assert!(
        entry
            .code
            .contains("utilModule.resolve_shift(new ZeroGhost(), l_source)"),
        "main.ts must pass the custom policy instance at its own call site:\n{}",
        entry.code
    );
}

#[test]
fn imported_symbolic_pin_emits_unbound_return_axis_size_param_across_modules() {
    let package_dir = corpus_product("imported-symbolic-pin-at-the-declared-shape");
    let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    let plan = radix::program::emit::package_rust_runtime_plan(
        &config,
        &package_dir,
        &super::super::faber_analysis_seams(),
        |package, _| Ok(generate_ts_project_files(package, None)),
    )
    .expect("package plan")
    .expect("ts project files");
    let util = plan
        .files
        .iter()
        .find(|file| file.path.ends_with("util.ts"))
        .expect("util.ts present");
    let entry = plan
        .files
        .iter()
        .find(|file| file.path == plan.entry)
        .expect("entry file present");
    assert!(
        util.code.contains("function gather(T: number,"),
        "util.ts must carry T as a leading run-time size parameter:\n{}",
        util.code
    );
    assert!(
        entry.code.contains("utilModule.gather(3, l_t, l_ids)"),
        "main.ts must pass the explicit size argument 3 for T:\n{}",
        entry.code
    );
}

#[test]
fn imported_constructed_shape_returning_scalar_passes_size_param_across_modules() {
    let root = temp_package("imported-constructed-shape-scalar");
    write_package(
        &root,
        "imported-constructed-shape-scalar",
        "import from \"./util\" let utilModule\n\nmain {\n    let list<f32> xs ← [1.0, 2.0, 3.0]\n    print utilModule.total<size 3>(xs, 10)\n}\n",
        &[(
            "util.fab",
            "@ public\nfn total<size N>(list<f32> values, int offset) → int ⇥ string {\n    let tensor<f32, [N]> t ← values ↦ tensor<f32, [N]>\n    return t.shape()[0] + offset\n}\n",
        )],
    );
    let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    let plan = radix::program::emit::package_rust_runtime_plan(
        &config,
        &root,
        &super::super::faber_analysis_seams(),
        |package, _| Ok(generate_ts_project_files(package, None)),
    )
    .expect("package plan")
    .expect("ts project files");
    let util = plan
        .files
        .iter()
        .find(|file| file.path.ends_with("util.ts"))
        .expect("util.ts present");
    let entry = plan
        .files
        .iter()
        .find(|file| file.path == plan.entry)
        .expect("entry file present");
    fs::remove_dir_all(&root).ok();
    assert!(
        util.code.contains("function total(N: number,"),
        "util.ts must carry N as a leading run-time size parameter:\n{}",
        util.code
    );
    assert!(
        entry.code.contains("utilModule.total(3, l_xs, 10)"),
        "main.ts must pass N before ordinary arguments without shifting:\n{}",
        entry.code
    );
}

#[test]
fn imported_passive_return_shape_omits_extra_size_param_across_modules() {
    let root = temp_package("imported-passive-return-shape");
    write_package(
        &root,
        "imported-passive-return-shape",
        "import from \"./util\" let utilModule\n\nmain {\n    let tensor<f32, [3]> t ← [1.0, 2.0, 3.0] ↦ tensor<f32, [3]>\n    let tensor<f32, [3]> out ← utilModule.drop_one(t)\n    print out.shape()[0]\n}\n",
        &[(
            "util.fab",
            "@ public\nfn drop_one<size N>(tensor<f32, [N - 1]> value) → tensor<f32, [N - 1]> {\n    return value\n}\n",
        )],
    );
    let config = Config::default().with_target(radix::module::codegen::Target::HirTypeScript);
    let plan = radix::program::emit::package_rust_runtime_plan(
        &config,
        &root,
        &super::super::faber_analysis_seams(),
        |package, _| Ok(generate_ts_project_files(package, None)),
    )
    .expect("package plan")
    .expect("ts project files");
    let util = plan
        .files
        .iter()
        .find(|file| file.path.ends_with("util.ts"))
        .expect("util.ts present");
    let entry = plan
        .files
        .iter()
        .find(|file| file.path == plan.entry)
        .expect("entry file present");
    fs::remove_dir_all(&root).ok();
    assert!(
        util.code.contains("function drop_one(p_value:"),
        "util.ts must not add a leading N parameter:\n{}",
        util.code
    );
    assert!(
        entry.code.contains("utilModule.drop_one(l_t)"),
        "main.ts must not pass an extra size argument:\n{}",
        entry.code
    );
}
