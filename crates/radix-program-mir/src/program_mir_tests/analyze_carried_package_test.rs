//! End-to-end proofs for scoped multi-module package reconstruction (`#2996`).
//!
//! Covers a manifest-backed package with two local modules (`src/main.fab` and
//! `src/helper.fab`) and one external lock-pinned provider (`ext:lib`):
//! - Cold vs reload `phase_counts::measure` source module analysis counts.
//! - Fresh-process reconstruction with zero source or provider files on disk.
//! - Reuse of verified provider links, real exported interfaces (with identity
//!   and routes), per-module reader context (`en` + `la`), route ownership, and
//!   device settings (`DeviceMode::Eligible`, `keep_authored_constants = true`).
//! - Live vs restored outcome parity across `MirClif` JIT, `HirFaber`, and
//!   `HirC`/`HirGo`/`HirRust` portable HIR preflight & preparation for both
//!   canonical S-exp (`compact`) and BFAB v1 (`bfab`).
//! - Fail-closed rejection of missing, conflicting, stale, and wrong-shape
//!   provider handles.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use radix_format::emit_from_analyzed;
use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use radix_module::file_interface::InterfaceLibraryIdentity;
use radix_module::locale::latin_locale_pack;
use radix_types::DeviceMode;

use crate::analyze::analyze_carried_package::{
    QualifiedProviderInput, SnapshotEncoding, VerifiedImportLink, VerifiedLinkTarget,
    capture_qualified_package_snapshot, read_qualified_package_snapshot,
    reconstruct_qualified_package, write_qualified_package_snapshot,
};
use crate::analyze::{
    AnalyzedProgram, analyze_package_retaining_library_cache, phase_counts,
    preflight_external_emitter,
};
use crate::library::library_cached_analysis;
use crate::test_support::{test_analysis_seams, test_temp_dir};

const EXT_MANIFEST: &str = r#"[package]
name = "ext"
version = "1.0.0"
edition = "balbus"

[library]
provider = "ext"

[paths]
source = "src"

[build]
kind = "lib"

[locale]
locale = "en"
"#;

const EXT_LIB_SRC: &str = r#"+++ toml
locale = "en"
[routes]
ext_echo = "@demo/ext"

+++ faber
@ public
class Boxed {
    @ public
    let signed value
}

@ public
fn scale(signed x) → signed {
    return x * 3
}

@ answer 'ext_echo:ping'
fn ext_ping(signed x) → signed {
    return x + 10
}
"#;

const APP_MANIFEST: &str = r#"[package]
name = "app"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
ext = "1.0.0"

[routes]
app_ping = "@demo/app"
ext_echo = "@demo/ext"

[build]
kind = "bin"

[locale]
locale = "en"
"#;

const HELPER_SRC: &str = r#"+++ toml
locale = "la"
[routes]
app_ping = "@demo/app"

+++ faber
importa ex "ext:lib" sit ext

functio sort_la<via Dir>(lista<signatus> xs) → lista<signatus> {
    redde ordinata via Dir ex xs sit x {
        redde x
    }
}

@ publica
functio compute(signatus x) → signatus {
    sit lista<signatus> ordered ← sort_la<via ascendens>([3, 1, 2])
    redde ext.scale(x) + ordered[0]
}

@ responsum 'app_ping:hi'
functio app_hi(signatus x) → signatus {
    redde x + 1
}
"#;

const MAIN_SRC: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./helper" let helper
import from "ext:lib" let ext

@ public
fn run_total() → signed {
    let signed a ← helper.compute(5)
    let signed b ← ext.scale(2)
    return a + b
}

main {
    let signed total ← run_total()
    assert total ≡ 22
}
"#;

const EXPECTED_STDOUT: &str = "";

const FRESH_CHILD_ENV: &str = "RADIX_QUALIFIED_PKG_CHILD";
const FRESH_STDOUT_MARKER: &str = "RADIX_QUALIFIED_PKG_STDOUT_BEGIN\n";

fn sha256_file(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    handroll::sha256_hex(&bytes)
}

fn write_fixture_package(root: &Path, helper_src: &str) -> (PathBuf, PathBuf, PathBuf) {
    let lib_root = root.join("libhome").join("ext");
    fs::create_dir_all(lib_root.join("src")).expect("create ext src");
    fs::write(lib_root.join("faber.toml"), EXT_MANIFEST).expect("write ext manifest");
    let ext_file = lib_root.join("src").join("lib.fab");
    fs::write(&ext_file, EXT_LIB_SRC).expect("write ext lib.fab");

    let app_root = root.join("app");
    fs::create_dir_all(app_root.join("src")).expect("create app src");
    fs::write(app_root.join("faber.toml"), APP_MANIFEST).expect("write app manifest");
    let lib_display = lib_root.display();
    fs::write(
        app_root.join("faber.lock"),
        format!(
            "[[package]]\nname = \"ext\"\nversion = \"1.0.0\"\nsource = \"path:{lib_display}\"\npackage_root = \"{lib_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{lib_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    )
    .expect("write faber.lock");
    let helper_file = app_root.join("src").join("helper.fab");
    let main_file = app_root.join("src").join("main.fab");
    fs::write(&helper_file, helper_src).expect("write helper.fab");
    fs::write(&main_file, MAIN_SRC).expect("write main.fab");
    (app_root, helper_file, ext_file)
}

fn cold_analyze_and_capture(
    root: &Path,
    helper_src: &str,
) -> (
    AnalyzedProgram,
    crate::analyze::analyze_carried_package::QualifiedPackageSnapshot,
    phase_counts::AnalysisPhaseCounts,
    String,
) {
    let (app_root, _helper_file, ext_file) = write_fixture_package(root, helper_src);
    let mut cfg = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(root.join("libhome"))
        .with_device_mode(DeviceMode::Eligible);
    cfg.keep_authored_constants = true;
    let ((program, mut lib_cache), counts) = phase_counts::measure(|| {
        analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
            .expect("cold analyze manifest-backed package")
    });
    assert!(
        program.diagnostics.iter().all(|d| !d.is_error()),
        "unexpected cold errors: {:?}",
        program.diagnostics
    );

    let ext_binding = program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
        .find(|imp| imp.module.package == "ext")
        .expect("ext library import binding")
        .clone();
    let ext_analysis =
        library_cached_analysis(&ext_binding, &program.library_resolver, &mut lib_cache)
            .expect("cached external provider analysis")
            .clone();
    let ext_export_names: Vec<String> = ext_analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let tier = radix_module::semantic::passes::visibility_annotation::hir_item_export_tier(
                &item.annotations,
                &ext_analysis.interner,
            );
            tier?;
            let sym = match &item.kind {
                radix_module::hir::HirItemKind::Function(f) => Some(f.name),
                radix_module::hir::HirItemKind::Struct(s) => Some(s.name),
                _ => None,
            }?;
            Some(ext_analysis.interner.resolve(sym).to_owned())
        })
        .collect();
    let ext_pack = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .expect("load en pack");
    let provider_input = QualifiedProviderInput {
        import_path: "ext:lib".to_owned(),
        identity: InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("ext".to_owned()),
            module_path: vec!["lib".to_owned()],
        },
        analysis: ext_analysis,
        source_hash: sha256_file(&ext_file),
        locale_pack: ext_pack,
        export_names: ext_export_names,
    };

    let mut source_hashes = BTreeMap::new();
    for node in program.nodes.values() {
        source_hashes.insert(node.path.clone(), sha256_file(&node.path));
    }
    let ext_faber = emit_from_analyzed(
        &provider_input.analysis.hir,
        &provider_input.analysis.types,
        &provider_input.analysis.interner,
    )
    .expect("live external provider HirFaber emit")
    .code;
    let snapshot = capture_qualified_package_snapshot(
        &program,
        Some("app".to_owned()),
        &source_hashes,
        &provider_input,
    )
    .expect("capture qualified package snapshot");
    (program, snapshot, counts, ext_faber)
}

fn faber_outputs_by_role(program: &AnalyzedProgram) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for node in program.nodes.values() {
        let key = if node
            .analysis
            .module_identity
            .as_ref()
            .is_some_and(|id| id.package.as_deref() == Some("ext"))
        {
            "ext:lib".to_owned()
        } else if node.is_entry {
            "local:entry".to_owned()
        } else {
            "local:helper".to_owned()
        };
        let emitted = emit_from_analyzed(
            &node.analysis.hir,
            &node.analysis.types,
            &node.analysis.interner,
        )
        .unwrap_or_else(|err| panic!("HirFaber emit failed for {key}: {err:?}"));
        out.insert(key, emitted.code);
    }
    out
}

fn assert_external_targets_agree(live: &AnalyzedProgram, restored: &AnalyzedProgram, label: &str) {
    let mut cfg_base = Config::default().with_device_mode(DeviceMode::Eligible);
    cfg_base.keep_authored_constants = true;
    for (target_name, plugin, target, widen) in [
        ("c", "faber-emit-c", Target::HirC, true),
        ("go", "faber-emit-go", Target::HirGo, false),
        ("rust", "faber-emit-rust", Target::HirRust, false),
    ] {
        let live_ok = preflight_external_emitter(live, target_name, plugin);
        let restored_ok = preflight_external_emitter(restored, target_name, plugin);
        assert_eq!(
            live_ok.is_ok(),
            restored_ok.is_ok(),
            "{label} {target_name} preflight mismatch: live={live_ok:?} restored={restored_ok:?}"
        );
        let cfg = cfg_base.clone().with_target(target);
        for node in restored.nodes.values() {
            let name = node.path.display().to_string();
            let prepared = radix_services::prepare_portable_hir_package_artifact(
                &name,
                &node.analysis,
                &cfg,
                widen,
            );
            assert!(
                prepared.is_ok(),
                "{label} {target_name} portable HIR prepare failed for {name}: {:?}",
                prepared.err()
            );
        }
    }
}

fn has_issue(diags: &[radix_module::diagnostics::Diagnostic], issue: &str) -> bool {
    diags.iter().any(|diag| {
        diag.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)
    })
}

fn replay_mir_seams() -> crate::MirSeams {
    let mut seams = crate::test_support::test_mir_seams();
    seams.device_config_for_input = |_| Ok(crate::DeviceManifestConfig::default());
    seams
}

#[cfg(feature = "mir-clif")]
fn run_clif_in_child(snapshot_dir: &Path, encoding: &str, mode: &str) -> String {
    let spec = format!("{mode}\n{encoding}\n{}", snapshot_dir.display());
    let output = std::process::Command::new(std::env::current_exe().expect("current test exe"))
        .args([
            "--exact",
            "analyze::analyze_carried_package::tests::qualified_package_fresh_process_child",
            "--nocapture",
            "--quiet",
        ])
        .env(FRESH_CHILD_ENV, spec)
        .output()
        .expect("spawn fresh replay child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "fresh child failed mode={mode} encoding={encoding} status={:?}\nstderr:\n{stderr}",
        output.status.code(),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let (_, body) = stdout.split_once(FRESH_STDOUT_MARKER).unwrap_or_else(|| {
        panic!("missing stdout marker in child output\nstdout:\n{stdout}\nstderr:\n{stderr}")
    });
    body.to_owned()
}

#[cfg(feature = "mir-clif")]
#[test]
fn qualified_package_fresh_process_child() {
    use std::io::Write;

    let Some(raw) = std::env::var_os(FRESH_CHILD_ENV) else {
        return;
    };
    let raw = raw.to_string_lossy();
    let mut parts = raw.splitn(3, '\n');
    let mode = parts.next().expect("mode");
    let enc_str = parts.next().expect("encoding");
    let snap_dir = PathBuf::from(parts.next().expect("snapshot dir"));
    let encoding = match enc_str {
        "compact" => SnapshotEncoding::CompactSexp,
        "bfab" => SnapshotEncoding::Bfab,
        other => panic!("unknown encoding: {other}"),
    };

    // Absent package & library root prove zero source or provider reads on disk.
    let absent_root = snap_dir.join("absent-package-root");
    let ((reconstructed, ()), reload_counts) = phase_counts::measure(|| {
        let snapshot = read_qualified_package_snapshot(&snap_dir, encoding).expect("read snapshot");
        let graph = reconstruct_qualified_package(&snapshot, &absent_root, encoding, None, None)
            .expect("reconstruct qualified package in fresh process");
        (graph, ())
    });
    assert_eq!(
        reload_counts.modules_analyzed, 0,
        "fresh-process reload must analyze zero local source modules"
    );
    assert_eq!(
        reload_counts.library_interfaces_analyzed, 0,
        "fresh-process reload must analyze zero external provider sources"
    );

    if mode == "check_only" {
        print!("{FRESH_STDOUT_MARKER}ok\n");
        let _ = std::io::stdout().flush();
        return;
    }

    let mut graph = reconstructed;
    // Mismatched Latin config pack proves per-module reader packs win.
    let mut qualify_cfg = Config::default()
        .with_target(Target::MirClif)
        .with_device_mode(graph.device_mode)
        .with_resolved_locale_pack(latin_locale_pack());
    qualify_cfg.keep_authored_constants = graph.keep_authored_constants;
    crate::qualify::qualify_program(&mut graph, &qualify_cfg)
        .expect("qualify reconstructed package");

    crate::with_check_lowered_package_mir_qualified(
        &qualify_cfg,
        graph,
        None,
        &replay_mir_seams(),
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
            let jit = radix_mir_clif::emit_jit_function(
                validated,
                &lowered.interner,
                &runtime.symbols(),
                None,
                entry_id,
            )
            .expect("emit JIT for reconstructed package");
            print!("{FRESH_STDOUT_MARKER}");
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
        },
    )
    .expect("MIR lowering and validation on reconstructed package");
}

#[test]
fn reconstructs_two_local_one_external_across_targets_and_fresh_process() {
    let source_dir = test_temp_dir("qualified-pkg-src");
    let snap_dir = test_temp_dir("qualified-pkg-snap");
    let (live, snapshot, cold_counts, ext_faber) =
        cold_analyze_and_capture(source_dir.path(), HELPER_SRC);

    // Cold path analyzes both local modules and the external provider from source.
    assert_eq!(
        cold_counts.modules_analyzed, 2,
        "cold analysis must analyze both local modules"
    );
    assert!(
        cold_counts.library_interfaces_analyzed >= 1,
        "cold analysis must analyze the external provider from source: {cold_counts:?}"
    );

    write_qualified_package_snapshot(snap_dir.path(), &snapshot).expect("write snapshot");
    let mut live_faber = faber_outputs_by_role(&live);
    live_faber.insert("ext:lib".to_owned(), ext_faber);
    let live_routes_count = live.routes.len();
    assert_eq!(
        live_routes_count, 2,
        "live must own both app and ext routes"
    );

    // Delete the entire source + external provider tree before reload!
    drop(source_dir);

    for (label, encoding) in [
        ("compact", SnapshotEncoding::CompactSexp),
        ("bfab", SnapshotEncoding::Bfab),
    ] {
        let (restored, reload_counts) = phase_counts::measure(|| {
            let loaded = read_qualified_package_snapshot(snap_dir.path(), encoding)
                .expect("read snapshot without source tree");
            reconstruct_qualified_package(
                &loaded,
                &snap_dir.path().join("absent-root"),
                encoding,
                None,
                None,
            )
            .expect("reconstruct package without source tree")
        });
        assert_eq!(
            reload_counts.modules_analyzed, 0,
            "{label} reload must analyze zero local modules"
        );
        assert_eq!(
            reload_counts.library_interfaces_analyzed, 0,
            "{label} reload must analyze zero external provider sources"
        );

        // Verify reused package settings, manifest flag, real interfaces, reader packs, and routes.
        assert!(restored.spec.manifest_backed);
        assert_eq!(restored.device_mode, DeviceMode::Eligible);
        assert!(restored.keep_authored_constants);
        assert_eq!(
            restored.nodes.len(),
            3,
            "{label}: 2 local + 1 external node"
        );
        assert!(restored.carried_links.is_some());

        let ext_node = restored
            .nodes
            .values()
            .find(|n| n.analysis.module_identity.is_some())
            .expect("external provider node");
        assert_eq!(
            ext_node
                .file_interface
                .identity
                .as_ref()
                .and_then(|id| id.package.as_deref()),
            Some("ext")
        );
        assert!(ext_node.file_interface.exports.contains_key("scale"));
        assert!(ext_node.file_interface.exports.contains_key("Boxed"));

        let helper_node = restored
            .nodes
            .values()
            .find(|n| !n.is_entry && n.analysis.module_identity.is_none())
            .expect("helper local node");
        assert_eq!(
            helper_node
                .locale_pack
                .as_ref()
                .map(|p| p.metadata.id.as_str()),
            Some("la"),
            "{label}: helper must retain Latin reader pack"
        );
        assert!(helper_node.file_interface.exports.contains_key("compute"));

        let entry_node = restored.entry_node().expect("entry node");
        assert_eq!(
            entry_node
                .locale_pack
                .as_ref()
                .map(|p| p.metadata.id.as_str()),
            Some("en"),
            "{label}: entry must retain English reader pack"
        );

        assert_eq!(restored.routes.len(), live_routes_count);
        let app_route = restored
            .routes
            .get("@demo/app:hi")
            .expect("app route preserved");
        assert_eq!(app_route.origin.package.as_deref(), Some("app"));
        assert_eq!(app_route.export.handler, "app_hi");
        let ext_route = restored
            .routes
            .get("@demo/ext:ping")
            .expect("ext route preserved");
        assert_eq!(ext_route.origin.package.as_deref(), Some("ext"));
        assert_eq!(ext_route.export.handler, "ext_ping");

        // Compare HirFaber output across all three modules.
        let restored_faber = faber_outputs_by_role(&restored);
        assert_eq!(
            restored_faber, live_faber,
            "{label}: HirFaber re-emission must match live"
        );

        // Compare external HIR targets (c, go, rust) preflight & portable HIR prep.
        assert_external_targets_agree(&live, &restored, label);

        // Confirm qualification succeeds with a mismatched config pack (per-module readers win).
        let mut qualified = restored;
        let mut qualify_cfg = Config::default()
            .with_target(Target::MirClif)
            .with_device_mode(qualified.device_mode)
            .with_resolved_locale_pack(latin_locale_pack());
        qualify_cfg.keep_authored_constants = qualified.keep_authored_constants;
        crate::qualify::qualify_program(&mut qualified, &qualify_cfg)
            .unwrap_or_else(|diags| panic!("{label}: qualify failed: {diags:?}"));
    }

    // Reconstruct and execute on MirClif JIT in fresh OS child processes (zero source files on disk).
    #[cfg(feature = "mir-clif")]
    {
        let (compact_out, bfab_out) = std::thread::scope(|scope| {
            let c = scope.spawn(|| run_clif_in_child(snap_dir.path(), "compact", "run"));
            let b = scope.spawn(|| run_clif_in_child(snap_dir.path(), "bfab", "run"));
            (
                c.join().expect("compact child"),
                b.join().expect("bfab child"),
            )
        });
        assert_eq!(
            compact_out, EXPECTED_STDOUT,
            "compact fresh-process CLIF stdout"
        );
        assert_eq!(bfab_out, EXPECTED_STDOUT, "bfab fresh-process CLIF stdout");
    }

    // Verify package-unit reconstruction hook with explicit empty ExternalDefinitionMap also works.
    let empty_defs = radix_hir_fhir::ExternalDefinitionMap::new();
    let with_defs = reconstruct_qualified_package(
        &snapshot,
        &snap_dir.path().join("absent-with-defs"),
        SnapshotEncoding::CompactSexp,
        None,
        Some(&empty_defs),
    );
    assert!(
        with_defs.is_ok(),
        "reconstruct with empty ExternalDefinitionMap failed: {:?}",
        with_defs.err()
    );
}

#[test]
fn rejects_missing_conflicting_stale_and_wrong_shape_provider_handles() {
    let source_dir = test_temp_dir("qualified-pkg-neg");
    let (_, snapshot, _, _) = cold_analyze_and_capture(source_dir.path(), HELPER_SRC);
    let absent = source_dir.path().join("absent-root");

    // 1. Missing external provider payload.
    let mut missing_provider = snapshot.clone();
    missing_provider.compact_payloads.remove("provider");
    let err = reconstruct_qualified_package(
        &missing_provider,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("missing provider must fail");
    assert!(has_issue(&err, "missing_provider_handle"), "{err:?}");

    // 2. Missing link entry in a local module.
    let mut missing_link = snapshot.clone();
    if let Some(module) = missing_link.evidence.local_modules.first_mut() {
        module.links.clear();
    }
    let err = reconstruct_qualified_package(
        &missing_link,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("missing link must fail");
    assert!(has_issue(&err, "missing_provider_handle"), "{err:?}");

    // 3. Conflicting link target pointing to wrong external provider.
    let mut conflicting_link = snapshot.clone();
    for module in &mut conflicting_link.evidence.local_modules {
        for link in module.links.values_mut() {
            if matches!(link.target, VerifiedLinkTarget::ExternalProvider(_)) {
                link.target = VerifiedLinkTarget::ExternalProvider("other:lib".to_owned());
            }
        }
    }
    let err = reconstruct_qualified_package(
        &conflicting_link,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("conflicting provider link must fail");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // 3b. External import `ext:lib` redirected to local `src/helper.fab` (keeping import_path).
    let mut redirect_ext_to_helper = snapshot.clone();
    if let Some(entry) = redirect_ext_to_helper
        .evidence
        .local_modules
        .iter_mut()
        .find(|m| m.is_entry)
    {
        if let Some(link) = entry.links.get_mut("ext") {
            link.target = VerifiedLinkTarget::Local("src/helper.fab".to_owned());
        }
    }
    let err = reconstruct_qualified_package(
        &redirect_ext_to_helper,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("redirecting ext:lib to helper must fail");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // 3c. External import `ext:lib` redirected to local `src/helper.fab` with spoofed import_path.
    let mut spoof_ext_import_path = snapshot.clone();
    if let Some(entry) = spoof_ext_import_path
        .evidence
        .local_modules
        .iter_mut()
        .find(|m| m.is_entry)
    {
        entry.links.insert(
            "ext".to_owned(),
            VerifiedImportLink {
                import_path: "./helper".to_owned(),
                target: VerifiedLinkTarget::Local("src/helper.fab".to_owned()),
            },
        );
    }
    let err = reconstruct_qualified_package(
        &spoof_ext_import_path,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("spoofing import_path for ext binding must fail");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // 4. Conflicting external provider export surface.
    let mut conflicting_exports = snapshot.clone();
    conflicting_exports
        .evidence
        .external_provider
        .export_names
        .push("phantom".to_owned());
    let err = reconstruct_qualified_package(
        &conflicting_exports,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("conflicting provider exports must fail");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // 5. Dangling extra link entry not declared in module imports.
    let mut extra_link = snapshot.clone();
    if let Some(module) = extra_link.evidence.local_modules.first_mut() {
        module.links.insert(
            "ghost".to_owned(),
            VerifiedImportLink {
                import_path: "ext:lib".to_owned(),
                target: VerifiedLinkTarget::ExternalProvider("ext:lib".to_owned()),
            },
        );
    }
    let err = reconstruct_qualified_package(
        &extra_link,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("extra dangling link must fail");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // 6. Stale provider digest (caller expected different handle digest).
    let err = reconstruct_qualified_package(
        &snapshot,
        &absent,
        SnapshotEncoding::CompactSexp,
        Some("0000000000000000000000000000000000000000000000000000000000000000"),
        None,
    )
    .err()
    .expect("stale expected digest must fail");
    assert!(has_issue(&err, "stale_provider_handle"), "{err:?}");

    // 7. Stale/tampered provider payload bytes.
    let mut tampered = snapshot.clone();
    if let Some(bytes) = tampered.bfab_payloads.get_mut("provider") {
        if let Some(first) = bytes.first_mut() {
            *first ^= 0xff;
        }
    }
    let err = reconstruct_qualified_package(&tampered, &absent, SnapshotEncoding::Bfab, None, None)
        .err()
        .expect("tampered BFAB provider payload must fail");
    assert!(has_issue(&err, "stale_provider_handle"), "{err:?}");

    // 8. Wrong package shape (1 local module instead of 2).
    let mut wrong_shape = snapshot.clone();
    wrong_shape.evidence.local_modules.truncate(1);
    let err = reconstruct_qualified_package(
        &wrong_shape,
        &absent,
        SnapshotEncoding::CompactSexp,
        None,
        None,
    )
    .err()
    .expect("wrong package shape must fail");
    assert!(has_issue(&err, "unsupported_package_shape"), "{err:?}");

    // 9. Duplicate route ownership between local helper and external provider.
    let dup_helper = HELPER_SRC.replace("@ responsum 'app_ping:hi'", "@ responsum 'ext_echo:ping'");
    let dup_dir = test_temp_dir("qualified-pkg-dup-route");
    let (dup_app_root, _, _) = write_fixture_package(dup_dir.path(), &dup_helper);
    fs::write(dup_app_root.join("faber.toml"), APP_MANIFEST).expect("write manifest");
    let cfg = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(dup_dir.path().join("libhome"));
    let dup_err =
        analyze_package_retaining_library_cache(&cfg, &dup_app_root, &test_analysis_seams())
            .err()
            .expect("duplicate route must be rejected");
    assert!(
        dup_err
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AdRouteDuplicate)),
        "expected AdRouteDuplicate, got {dup_err:?}"
    );
}

#[test]
fn capture_rejects_same_exports_replacement_provider() {
    let orig_dir = test_temp_dir("qualified-pkg-orig-ext");
    let alt_dir = test_temp_dir("qualified-pkg-alt-ext");
    let (app_root, _helper_file, _ext_file) = write_fixture_package(orig_dir.path(), HELPER_SRC);
    let alt_ext_src = EXT_LIB_SRC.replace("return x * 3", "return x * 99");
    let (_alt_app_root, _alt_helper_file, alt_ext_file) =
        write_fixture_package(alt_dir.path(), HELPER_SRC);
    fs::write(&alt_ext_file, &alt_ext_src).expect("write alternate ext lib.fab");

    let cfg_orig = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(orig_dir.path().join("libhome"))
        .with_device_mode(DeviceMode::Eligible);
    let (live_program, _) =
        analyze_package_retaining_library_cache(&cfg_orig, &app_root, &test_analysis_seams())
            .expect("analyze original package");

    let cfg_alt = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(alt_dir.path().join("libhome"))
        .with_device_mode(DeviceMode::Eligible);
    let (alt_program, mut alt_cache) = analyze_package_retaining_library_cache(
        &cfg_alt,
        &alt_dir.path().join("app"),
        &test_analysis_seams(),
    )
    .expect("analyze alternate package");

    let alt_binding = alt_program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
        .find(|imp| imp.module.package == "ext")
        .expect("alt ext binding")
        .clone();
    let alt_analysis =
        library_cached_analysis(&alt_binding, &alt_program.library_resolver, &mut alt_cache)
            .expect("alt ext analysis")
            .clone();
    let ext_pack = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .expect("load en pack");
    let replacement = QualifiedProviderInput {
        import_path: "ext:lib".to_owned(),
        identity: InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("ext".to_owned()),
            module_path: vec!["lib".to_owned()],
        },
        analysis: alt_analysis,
        source_hash: sha256_file(&alt_ext_file),
        locale_pack: ext_pack,
        export_names: vec!["Boxed".to_owned(), "scale".to_owned()],
    };
    let mut source_hashes = BTreeMap::new();
    for node in live_program.nodes.values() {
        source_hashes.insert(node.path.clone(), sha256_file(&node.path));
    }

    let err = capture_qualified_package_snapshot(
        &live_program,
        Some("app".to_owned()),
        &source_hashes,
        &replacement,
    )
    .err()
    .expect("same-exports replacement provider must be rejected");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");

    // Mismatched provider identity must also be rejected even with live content.
    let mut live_cfg = cfg_orig;
    live_cfg.keep_authored_constants = true;
    let (_, mut live_cache) =
        analyze_package_retaining_library_cache(&live_cfg, &app_root, &test_analysis_seams())
            .expect("analyze live package");
    let live_binding = live_program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
        .find(|imp| imp.module.package == "ext")
        .expect("live ext binding")
        .clone();
    let live_ext_analysis = library_cached_analysis(
        &live_binding,
        &live_program.library_resolver,
        &mut live_cache,
    )
    .expect("live ext analysis")
    .clone();
    let wrong_identity = QualifiedProviderInput {
        import_path: "ext:lib".to_owned(),
        identity: InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("other_ext".to_owned()),
            module_path: vec!["lib".to_owned()],
        },
        analysis: live_ext_analysis,
        source_hash: replacement.source_hash,
        locale_pack: replacement.locale_pack,
        export_names: replacement.export_names,
    };
    let err = capture_qualified_package_snapshot(
        &live_program,
        Some("app".to_owned()),
        &source_hashes,
        &wrong_identity,
    )
    .err()
    .expect("mismatched provider identity must be rejected");
    assert!(has_issue(&err, "conflicting_provider_handle"), "{err:?}");
}

#[test]
fn qualified_reconstruction_preserves_local_closure_and_marks_provider_incomplete() {
    use crate::analyze::SourceClosureEdgeKind;
    use radix_program::read_observer::Observer;

    let dir = test_temp_dir("qualified-closure-parity");
    let app_root = dir.path().join("app");
    let (live_program, snapshot, _, _) = cold_analyze_and_capture(dir.path(), HELPER_SRC);
    let source_closure = live_program.imports.source_closure().clone();
    assert!(source_closure.is_complete());
    assert!(
        source_closure
            .edges()
            .iter()
            .any(|edge| edge.kind == SourceClosureEdgeKind::Library)
    );
    let expected_local_edges: std::collections::BTreeSet<_> = source_closure
        .edges()
        .iter()
        .filter(|edge| edge.kind == SourceClosureEdgeKind::Local)
        .cloned()
        .collect();
    assert!(!expected_local_edges.is_empty());

    let entry_id = live_program.entry.clone().expect("entry id");
    let expected_local_edge_count = live_program.imports.local_edges(&entry_id).len();
    drop(dir);

    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let observer = Observer::install();
        let restored = reconstruct_qualified_package(&snapshot, &app_root, encoding, None, None)
            .expect("reconstruct");
        let reads = observer.collect();
        assert!(reads.is_empty(), "unexpected source reads: {reads:?}");

        let restored_closure = restored.imports.source_closure();
        assert!(!restored_closure.is_complete());
        assert_eq!(restored_closure.roots(), source_closure.roots());
        assert_eq!(
            restored_closure.local_inputs(),
            source_closure.local_inputs()
        );
        assert_eq!(restored_closure.edges(), &expected_local_edges);
        assert!(
            restored_closure
                .inputs()
                .iter()
                .all(|path| !path.to_string_lossy().contains(".carried")),
            "synthesized carried path leaked into inventory: {:?}",
            restored_closure.inputs()
        );
        assert_ne!(restored_closure, &source_closure);

        let restored_entry_id = restored.entry.clone().expect("restored entry id");
        assert_eq!(
            restored.imports.local_edges(&restored_entry_id).len(),
            expected_local_edge_count + 1
        );
    }
}
