//! Per-module reader locale handoff tests for [`super::qualify_program`].

use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use radix_module::locale::{LocalePack, latin_locale_pack, workspace_locale_pack_path};

use super::{node_qualify_config, qualify_program};
use crate::analyze::{AnalyzedProgram, analyze_package_retaining_library_cache};
use crate::test_support::{test_analysis_seams, test_temp_dir};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn clone_program(program: &AnalyzedProgram) -> AnalyzedProgram {
    AnalyzedProgram {
        spec: program.spec.clone(),
        entry: program.entry.clone(),
        roots: program.roots.clone(),
        nodes: program.nodes.clone(),
        imports: program.imports.clone(),
        entry_frontmatter: program.entry_frontmatter.clone(),
        diagnostics: program.diagnostics.clone(),
        library_resolver: program.library_resolver.clone(),
        routes: program.routes.clone(),
        device_mode: program.device_mode,
        keep_authored_constants: program.keep_authored_constants,
        locale_pack: program.locale_pack.clone(),
        carried_links: program.carried_links.clone(),
    }
}

fn load_en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack")
}

fn load_la_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load la pack")
}

fn custom_en_pack(asc_spelling: &str, hex_spelling: &str) -> LocalePack {
    let source =
        std::fs::read_to_string(workspace_locale_pack_path("en")).expect("read en pack toml");
    let asc_needle = "ascendens = \"asc\"";
    let hex_needle = "hex = \"hex\"";
    assert!(
        source.contains(asc_needle),
        "expected `{asc_needle}` in en pack"
    );
    assert!(
        source.contains(hex_needle),
        "expected `{hex_needle}` in en pack"
    );
    let updated = source
        .replacen(asc_needle, &format!("ascendens = \"{asc_spelling}\""), 1)
        .replacen(hex_needle, &format!("hex = \"{hex_spelling}\""), 1);
    LocalePack::from_toml_str(&updated).expect("parse modified en pack")
}

fn function_names(program: &AnalyzedProgram, path: &Path) -> Vec<String> {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let (_, node) = program
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&canonical))
        .unwrap_or_else(|| panic!("missing module node for {}", path.display()));
    let mut names: Vec<String> = node
        .analysis
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => {
                Some(node.analysis.interner.resolve(function.name).to_owned())
            }
            _ => None,
        })
        .collect();
    names.sort();
    names
}

#[cfg(feature = "package-mir")]
fn lowered_mir_signature(
    config: &Config,
    program: AnalyzedProgram,
    cache: Option<crate::library::LibraryInterfaceCache>,
) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    crate::mir::with_check_lowered_package_mir_qualified(
        config,
        program,
        cache,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            out = lowered
                .validated
                .program()
                .functions
                .iter()
                .map(|function| {
                    let name = function
                        .name
                        .map(|sym| lowered.interner.resolve(sym).to_owned())
                        .unwrap_or_default();
                    let stmt_count: usize =
                        function.blocks.iter().map(|b| b.statements.len()).sum();
                    (name, function.blocks.len(), stmt_count)
                })
                .collect();
            out.sort();
        },
    )
    .expect("MIR lowering and validation should succeed");
    out
}

#[cfg(feature = "mir-clif")]
const CLIF_CHILD_ENV: &str = "RADIX_QUALIFY_LOCALE_CLIF_CHILD";
#[cfg(feature = "mir-clif")]
const CLIF_STDOUT_MARKER: &str = "RADIX_QUALIFY_LOCALE_STDOUT_BEGIN\n";

#[cfg(feature = "mir-clif")]
fn expected_stdout_section(fixture: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(fixture)
        .unwrap_or_else(|err| panic!("read fixture {}: {err}", fixture.display()));
    let (_, rest) = text
        .split_once("\n+++ text stdout\n")
        .unwrap_or_else(|| panic!("fixture {} missing +++ text stdout", fixture.display()));
    let body = rest.split("\n+++ ").next().unwrap_or(rest);
    body.trim_end_matches('\n')
        .lines()
        .map(ToOwned::to_owned)
        .collect()
}

#[cfg(feature = "mir-clif")]
fn run_fixture_clif_mode(fixture: &Path, mode: &str) -> Vec<String> {
    let spec = format!("{mode}\n{}", fixture.display());
    let output = std::process::Command::new(std::env::current_exe().expect("current test exe"))
        .args([
            "--exact",
            "qualify::locale_tests::qualify_locale_clif_child",
            "--nocapture",
            "--quiet",
        ])
        .env(CLIF_CHILD_ENV, spec)
        .output()
        .unwrap_or_else(|err| panic!("spawn CLIF child for {mode}: {err}"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "CLIF child failed for {} mode={mode} status={:?}\nstderr:\n{stderr}",
        fixture.display(),
        output.status.code(),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let (_, body) = stdout.split_once(CLIF_STDOUT_MARKER).unwrap_or_else(|| {
        panic!(
            "CLIF child missing stdout marker for {} mode={mode}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            fixture.display()
        )
    });
    body.lines().map(ToOwned::to_owned).collect()
}

#[cfg(feature = "mir-clif")]
#[test]
fn qualify_locale_clif_child() {
    use std::io::Write;

    let Some(raw) = std::env::var_os(CLIF_CHILD_ENV) else {
        return;
    };
    let raw = raw.to_string_lossy();
    let (mode, path_str) = raw.split_once('\n').expect("mode\\npath child spec");
    let entry = PathBuf::from(path_str);
    let seams = test_analysis_seams();

    let (mut program, cache) = match mode {
        "portable" | "portable_mismatched" => {
            let cfg = Config::default().with_target(Target::HirFhir);
            analyze_package_retaining_library_cache(&cfg, &entry, &seams)
                .unwrap_or_else(|diags| panic!("portable analyze failed: {diags:?}"))
        }
        "native" => {
            let cfg = Config::default().with_target(Target::MirClif);
            analyze_package_retaining_library_cache(&cfg, &entry, &seams)
                .unwrap_or_else(|diags| panic!("native analyze failed: {diags:?}"))
        }
        other => panic!("unknown mode: {other}"),
    };
    let qualify_cfg = if mode == "portable_mismatched" {
        Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(latin_locale_pack())
    } else {
        Config::default().with_target(Target::MirClif)
    };
    qualify_program(&mut program, &qualify_cfg)
        .unwrap_or_else(|diags| panic!("qualify failed for mode={mode}: {diags:?}"));

    crate::mir::with_check_lowered_package_mir_qualified(
        &qualify_cfg,
        program,
        Some(cache),
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validated = &lowered.validated;
            let entry_id = radix_mir::MirNames::new(
                validated.program(),
                validated.validation().types.as_table(),
                &lowered.interner,
            )
            .explicit_entry_function()
            .map(|f| f.id)
            .expect("explicit entry function");

            faber_cli::package::register_clif_runtime();
            let runtime = radix_module::installed_clif_runtime().expect("linked CLIF runtime");
            let host_ops = radix_module::installed_clif_host_ops().expect("linked CLIF host ops");
            if let Ok(jit) = radix_mir_clif::emit_jit_function(
                validated,
                &lowered.interner,
                &runtime.symbols(),
                None,
                entry_id,
            ) {
                print!("{CLIF_STDOUT_MARKER}");
                let _ = std::io::stdout().flush();
                let mut status = 0;
                // SAFETY: runtime and host_ops come from the same linked CLIF runtime.
                unsafe {
                    (host_ops.run_with_arena)(Vec::new(), &mut |arena| {
                        status = (jit.incipit())(arena.cast_mut());
                    });
                }
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                std::process::exit(status);
            }
            let session = faber_cli::package::CaseDeviceSession::Absent;
            print!("{CLIF_STDOUT_MARKER}");
            let _ = std::io::stdout().flush();
            match faber_cli::package::run_test_case(
                validated,
                &lowered.interner,
                entry_id,
                &session,
            ) {}
        },
    )
    .unwrap_or_else(|diags| panic!("MIR lowering failed for mode={mode}: {diags:?}"));
}

#[test]
fn node_qualify_config_prefers_node_then_program_then_config() {
    let en = load_en_pack();
    let la = load_la_pack();
    let custom = custom_en_pack("alpha_asc", "alpha_hex");

    let base_none = Config::default().with_target(Target::MirClif);
    let base_la = base_none.clone().with_locale_pack(la.clone());

    let from_node = node_qualify_config(&base_la, Some(&custom), Some(&en));
    assert!(from_node.locale_pack_explicit);
    assert_eq!(
        from_node
            .locale_pack
            .as_ref()
            .and_then(|pack| pack.keyword_latin_key("alpha_asc")),
        Some("ascendens"),
        "node reader pack must override program and config packs"
    );

    let from_program = node_qualify_config(&base_la, None, Some(&en));
    assert!(from_program.locale_pack_explicit);
    assert_eq!(
        from_program
            .locale_pack
            .as_ref()
            .and_then(|pack| pack.keyword_latin_key("asc")),
        Some("ascendens"),
        "program reader pack must serve as fallback when node pack is absent"
    );

    let from_config = node_qualify_config(&base_la, None, None);
    assert!(!from_config.locale_pack_explicit);
    assert_eq!(
        from_config
            .locale_pack
            .as_ref()
            .and_then(|pack| pack.keyword_latin_key("ascendens")),
        Some("ascendens"),
        "config pack must remain intact when node and program carry no pack"
    );
}

#[test]
fn portable_first_qualifies_corpus_policy_fixtures_matching_native_first() {
    let fixtures = [
        "corpus/behavior/ordina-key/sort-method-direction-policy-forward/main.fab",
        "corpus/behavior/generic-params/policy-generic-head-via-en/main.fab",
    ];
    let root = workspace_root();
    let seams = test_analysis_seams();

    for rel in fixtures {
        let entry = root.join(rel);
        assert!(entry.is_file(), "missing fixture {}", entry.display());

        let portable_cfg = Config::default().with_target(Target::HirFhir);
        let (mut portable, portable_cache) =
            analyze_package_retaining_library_cache(&portable_cfg, &entry, &seams)
                .unwrap_or_else(|diags| panic!("portable analyze failed for {rel}: {diags:?}"));
        assert!(
            portable.diagnostics.iter().all(|d| !d.is_error()),
            "portable diagnostics for {rel}: {:?}",
            portable.diagnostics
        );

        let native_cfg = Config::default().with_target(Target::MirClif);
        let (mut native, native_cache) =
            analyze_package_retaining_library_cache(&native_cfg, &entry, &seams)
                .unwrap_or_else(|diags| panic!("native analyze failed for {rel}: {diags:?}"));
        assert!(
            native.diagnostics.iter().all(|d| !d.is_error()),
            "native diagnostics for {rel}: {:?}",
            native.diagnostics
        );

        // Portable-first qualification succeeds with no config pack and even with a
        // mismatched Latin config pack because each node carries its resolved reader.
        let mut portable_mismatched = clone_program(&portable);
        let mismatched_cfg = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(latin_locale_pack());
        qualify_program(&mut portable_mismatched, &mismatched_cfg).unwrap_or_else(|diags| {
            panic!("portable qualify with mismatched config failed for {rel}: {diags:?}")
        });

        let qualify_cfg = Config::default().with_target(Target::MirClif);
        qualify_program(&mut portable, &qualify_cfg)
            .unwrap_or_else(|diags| panic!("portable qualify failed for {rel}: {diags:?}"));
        qualify_program(&mut native, &qualify_cfg)
            .unwrap_or_else(|diags| panic!("native qualify failed for {rel}: {diags:?}"));

        let portable_fns = function_names(&portable, &entry);
        let mismatched_fns = function_names(&portable_mismatched, &entry);
        let native_fns = function_names(&native, &entry);
        assert_eq!(
            portable_fns, native_fns,
            "portable-first and native-first HIR specialization must match for {rel}"
        );
        assert_eq!(
            mismatched_fns, native_fns,
            "mismatched config pack must not alter node-resolved specialization for {rel}"
        );

        #[cfg(feature = "package-mir")]
        {
            let portable_mir = lowered_mir_signature(&qualify_cfg, portable, Some(portable_cache));
            let native_mir = lowered_mir_signature(&qualify_cfg, native, Some(native_cache));
            assert_eq!(
                portable_mir, native_mir,
                "portable-first and native-first lowered MIR must match for {rel}"
            );
        }

        #[cfg(feature = "mir-clif")]
        {
            let golden = expected_stdout_section(&entry);
            let (portable_out, mismatched_out, native_out) = std::thread::scope(|scope| {
                let p = scope.spawn(|| run_fixture_clif_mode(&entry, "portable"));
                let m = scope.spawn(|| run_fixture_clif_mode(&entry, "portable_mismatched"));
                let n = scope.spawn(|| run_fixture_clif_mode(&entry, "native"));
                (
                    p.join().expect("portable CLIF thread"),
                    m.join().expect("mismatched CLIF thread"),
                    n.join().expect("native CLIF thread"),
                )
            });
            assert_eq!(
                portable_out, golden,
                "portable-first stdout must match golden for {rel}"
            );
            assert_eq!(
                mismatched_out, golden,
                "portable-first stdout with mismatched config pack must match golden for {rel}"
            );
            assert_eq!(
                native_out, golden,
                "native-first stdout must match golden for {rel}"
            );
            assert_eq!(
                portable_out, native_out,
                "portable-first and native-first behavior must match for {rel}"
            );
        }
    }
}

#[test]
fn imported_provider_uses_own_locale_and_keeps_diagnostics_local() {
    let dir = test_temp_dir("qualify-mixed-locale");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"mixed_locale\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    let helper_path = dir.path().join("src/helper.fab");
    let main_path = dir.path().join("src/main.fab");

    std::fs::write(
        &helper_path,
        r#"+++ toml
locale = "la"

+++ faber
functio order_la<via Dir>(lista<signatus> xs) → lista<signatus> {
    redde ordinata via Dir ex xs sit x {
        redde x
    }
}

@ publica
functio sort_la(lista<signatus> xs) → lista<signatus> {
    redde order_la<via ascendens>(xs)
}

functio fold_la<via Op>(tensor<f32, [4]> xs) → f32 {
    redde reducta via Op ex xs
}

functio parse_la<via Radix>(textus s) → u32 ⇥ textus {
    redde s ↦ u32 via Radix
}

@ publica
functio sum_la(tensor<f32, [4]> xs) → f32 {
    sit u32 ? ← parse_la<via hex>("10") ⊥ 0
    redde fold_la<via summa>(xs)
}
"#,
    )
    .expect("write helper.fab");
    std::fs::write(
        &main_path,
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "./helper" helper

fn order_en<via Dir>(list<signed> xs) → list<signed> {
    return sort via Dir from xs let x {
        return x
    }
}

fn fold_en<via Op>(tensor<f32, [4]> xs) → f32 {
    return reduce via Op from xs
}

main {
    let list<signed> a ← order_en<via desc>([3, 1, 2])
    let list<signed> b ← helper.sort_la(a)
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    console.out ⇇ "§ § §\n"(b, fold_en<via sum>(xs), helper.sum_la(xs))
}
"#,
    )
    .expect("write main.fab");

    let en = load_en_pack();
    let la = load_la_pack();
    let seams = test_analysis_seams();
    let portable_cfg = Config::default().with_target(Target::HirFhir);
    let (base, _) = analyze_package_retaining_library_cache(&portable_cfg, &main_path, &seams)
        .expect("analyze mixed-locale package");
    assert!(
        base.diagnostics.iter().all(|d| !d.is_error()),
        "mixed-locale analysis diagnostics: {:?}",
        base.diagnostics
    );

    // Qualify under no pack, English pack (wrong for helper), and Latin pack (wrong for main).
    for qualify_cfg in [
        Config::default().with_target(Target::MirClif),
        Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(en.clone()),
        Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(la.clone()),
    ] {
        let mut program = clone_program(&base);
        qualify_program(&mut program, &qualify_cfg).unwrap_or_else(|diags| {
            panic!("mixed-locale qualify failed with config {qualify_cfg:?}: {diags:?}")
        });
        assert!(
            function_names(&program, &helper_path)
                .iter()
                .any(|name| name.starts_with("order_la__")),
            "helper Latin policy helper must specialize"
        );
        assert!(
            function_names(&program, &main_path)
                .iter()
                .any(|name| name.starts_with("order_en__")),
            "main English policy helper must specialize"
        );
    }

    // Replacing helper's resolved reader with a pack that omits `hex` rejects helper's
    // conversion policy word and attributes the diagnostic strictly to helper.fab,
    // leaving main.fab's reader intact.
    let mut wrong_helper = base;
    let helper_canonical = helper_path.canonicalize().expect("canonical helper");
    let main_canonical = main_path.canonicalize().expect("canonical main");
    let main_pack_before = wrong_helper
        .nodes
        .values()
        .find(|n| n.path.canonicalize().ok().as_ref() == Some(&main_canonical))
        .and_then(|n| n.locale_pack.as_ref())
        .map(|p| p.metadata.id.clone());
    let helper_node = wrong_helper
        .nodes
        .values_mut()
        .find(|n| n.path.canonicalize().ok().as_ref() == Some(&helper_canonical))
        .expect("helper node");
    helper_node.locale_pack = Some(custom_en_pack("asc", "other_hex"));

    let errors = qualify_program(
        &mut wrong_helper,
        &Config::default().with_target(Target::MirClif),
    )
    .expect_err("wrong reader pack for helper must fail qualification");
    assert!(!errors.is_empty(), "expected at least one diagnostic");
    for diag in &errors {
        assert_eq!(
            PathBuf::from(&diag.file).canonicalize().ok().as_ref(),
            Some(&helper_canonical),
            "diagnostic must stay attributed to producing module helper.fab: {diag:?}"
        );
    }
    let main_pack_after = wrong_helper
        .nodes
        .values()
        .find(|n| n.path.canonicalize().ok().as_ref() == Some(&main_canonical))
        .and_then(|n| n.locale_pack.as_ref())
        .map(|p| p.metadata.id.clone());
    assert_eq!(main_pack_before, main_pack_after);
}

#[test]
fn same_named_locale_packs_stay_isolated_per_module() {
    let pack_a = custom_en_pack("alpha_asc", "alpha_hex");
    let pack_b = custom_en_pack("beta_asc", "beta_hex");
    assert_eq!(pack_a.metadata.id, "en");
    assert_eq!(pack_b.metadata.id, "en");
    assert_eq!(pack_a.keyword_latin_key("alpha_asc"), Some("ascendens"));
    assert_eq!(pack_a.keyword_latin_key("beta_asc"), None);
    assert_eq!(pack_b.keyword_latin_key("beta_asc"), Some("ascendens"));
    assert_eq!(pack_b.keyword_latin_key("alpha_asc"), None);
    assert_eq!(pack_a.keyword_latin_key("alpha_hex"), Some("hex"));
    assert_eq!(pack_b.keyword_latin_key("alpha_hex"), None);

    let dir = test_temp_dir("qualify-same-name-packs");
    let path_a = dir.path().join("a.fab");
    let path_b = dir.path().join("b.fab");
    let src_a = r#"fn order_a<via Dir>(list<signed> xs) → list<signed> {
    return sort via Dir from xs let x {
        return x
    }
}

fn parse_a<via Radix>(string text) → u32 {
    mut u32 out ← 0
    out ↤ text via Radix ⊥ 0
    return out
}

main {
    let list<signed> ? ← order_a<via alpha_asc>([3, 1, 2])
    let u32 ? ← parse_a<via alpha_hex>("ff")
}
"#;
    let src_b = r#"fn order_b<via Dir>(list<signed> xs) → list<signed> {
    return sort via Dir from xs let x {
        return x
    }
}

fn parse_b<via Radix>(string text) → u32 {
    mut u32 out ← 0
    out ↤ text via Radix ⊥ 0
    return out
}

main {
    let list<signed> ? ← order_b<via beta_asc>([3, 1, 2])
    let u32 ? ← parse_b<via beta_hex>("ff")
}
"#;
    std::fs::write(&path_a, src_a).expect("write a.fab");
    std::fs::write(&path_b, src_b).expect("write b.fab");

    let analyze_one = |path: &Path, pack: &LocalePack| {
        let cfg = Config::default()
            .with_target(Target::HirFhir)
            .with_resolved_locale_pack(pack.clone());
        let (mut program, _) =
            analyze_package_retaining_library_cache(&cfg, path, &test_analysis_seams())
                .unwrap_or_else(|diags| panic!("analyze failed for {}: {diags:?}", path.display()));
        assert!(
            program.diagnostics.iter().all(|d| !d.is_error()),
            "analysis diagnostics for {}: {:?}",
            path.display(),
            program.diagnostics
        );
        let id = program.entry.clone().expect("entry id");
        let node = program.nodes.remove(&id).expect("entry node");
        (program, id, node)
    };

    let (mut combined, id_a, mut node_a) = analyze_one(&path_a, &pack_a);
    let (_, id_b, mut node_b) = analyze_one(&path_b, &pack_b);
    let id_b = if id_b == id_a {
        crate::analyze::ModuleId::for_spec(&combined.spec, vec!["b".to_owned()])
    } else {
        id_b
    };
    node_a.locale_pack = Some(pack_a.clone());
    node_b.locale_pack = Some(pack_b.clone());
    combined.locale_pack = None;
    combined.nodes.insert(id_a.clone(), node_a);
    combined.nodes.insert(id_b.clone(), node_b);

    // Qualify under no pack, pack_a, and pack_b: every module keeps its own reader object
    // even though both packs share id = "en".
    for cfg in [
        Config::default().with_target(Target::MirClif),
        Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack_a.clone()),
        Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack_b.clone()),
    ] {
        let mut program = clone_program(&combined);
        qualify_program(&mut program, &cfg)
            .unwrap_or_else(|diags| panic!("same-name qualify failed: {diags:?}"));
        assert!(
            function_names(&program, &path_a)
                .iter()
                .any(|name| name.starts_with("order_a__")),
            "node a must specialize under pack_a"
        );
        assert!(
            function_names(&program, &path_b)
                .iter()
                .any(|name| name.starts_with("order_b__")),
            "node b must specialize under pack_b"
        );
    }

    // Swapping node a's reader to the other same-named pack must reject only a.fab.
    let mut swapped = combined;
    if let Some(node) = swapped.nodes.get_mut(&id_a) {
        node.locale_pack = Some(pack_b.clone());
    }
    let errors = qualify_program(
        &mut swapped,
        &Config::default().with_target(Target::MirClif),
    )
    .expect_err("swapped same-name pack must fail qualification for a.fab");
    assert!(!errors.is_empty(), "expected qualification error for a.fab");
    let canonical_a = path_a.canonicalize().expect("canonical a");
    for diag in &errors {
        assert_eq!(
            PathBuf::from(&diag.file).canonicalize().ok().as_ref(),
            Some(&canonical_a),
            "diagnostic must stay local to a.fab: {diag:?}"
        );
    }
}
