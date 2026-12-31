use std::fs;
use std::path::{Path, PathBuf};

use radix_module::driver::{Config, split_frontmatter};
use radix_semantic::locale::LocalePack;

use crate::library::take_hir_section_cache_hits;
use crate::test_support::CACHE_HIT_SERIAL as SERIAL;
use crate::{take_mir_section_cache_hits, with_interpreted_lowered_package_mir};
use radix_program::norma_precompile::precompile_norma_sources;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonical repo root")
}

fn load_en_pack(root: &Path) -> LocalePack {
    LocalePack::from_toml_path(&root.join("locale/en/pack.toml"))
        .expect("load English reader locale pack")
}

fn tracked_norma_bytes(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
        for entry in fs::read_dir(dir).expect("read norma src dir") {
            let path = entry.expect("read norma src entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "fab") {
                out.push((
                    path.clone(),
                    fs::read(&path).expect("read tracked norma source"),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(&root.join("native/norma/src"), &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

pub(crate) fn stage_stamped_norma_home(
    dir: &Path,
    root: &Path,
) -> (
    PathBuf,
    radix_program::norma_precompile::NormaPrecompileReport,
) {
    let en_pack = load_en_pack(root);
    let lib_home = dir.join("lib");
    let norma_root = lib_home.join("norma");
    let out_src = norma_root.join("src");
    fs::create_dir_all(&out_src).expect("create stamped norma src dir");
    fs::copy(
        root.join("native/norma/faber.toml"),
        norma_root.join("faber.toml"),
    )
    .expect("copy norma faber.toml");
    fs::copy(
        root.join("native/norma/cista.toml"),
        norma_root.join("cista.toml"),
    )
    .expect("copy norma cista.toml");
    let report = precompile_norma_sources(&root.join("native"), &out_src, &en_pack)
        .expect("precompile native/norma");
    (lib_home, report)
}

fn write_console_entry_package(dir: &Path) -> PathBuf {
    let pkg = dir.join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create pkg src");
    fs::write(
        pkg.join("faber.toml"),
        r#"
[package]
name = "norma-precompile-consumer"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write pkg faber.toml");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

import from "norma:console" console

main {
    console.write_line("salve")
}
"#,
    )
    .expect("write main.fab");
    entry
}

#[test]
fn norma_precompile_stamps_hir_and_mir_and_hits_both_caches() {
    let _guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = repo_root();
    let fixture = crate::test_support::test_temp_dir("norma-precompile-hit");
    let tracked_before = tracked_norma_bytes(&root);
    let (lib_home, report) = stage_stamped_norma_home(fixture.as_ref(), &root);
    let types = fs::read_to_string(lib_home.join("norma/src/hir/types.fab"))
        .expect("read precompiled HIR types module");
    assert!(
        split_frontmatter(&types)
            .expect("split HIR types")
            .hir_section()
            .is_some()
    );
    assert_eq!(
        tracked_norma_bytes(&root),
        tracked_before,
        "precompiling must leave tracked native/norma/src byte-identical"
    );

    assert!(
        report.modules >= 40,
        "expected full norma src set, got {report:?}"
    );
    assert!(
        report.mir_modules >= 4,
        "expected plain-host norma modules to carry MIR sections, got {report:?}"
    );

    // All four console-closure modules carry stamped `+++ sexp hir`; plain-host eligible modules
    // (`fault`, `sink`, `value`) also carry stamped `+++ sexp mir`, while tracked in-tree authoring
    // files remain clean (`console.fab` injects generic builtin `scrinium<T>` for `call` routes so
    // `is_cacheable_plain_host_library_mir` keeps it HIR-only).
    for (rel, expect_mir) in [
        ("console.fab", false),
        ("fault.fab", true),
        ("sink.fab", true),
        ("value.fab", true),
    ] {
        let in_tree = fs::read_to_string(root.join("native/norma/src").join(rel))
            .expect("read in-tree norma module");
        let in_tree_split = split_frontmatter(&in_tree).expect("split in-tree frontmatter");
        assert!(
            in_tree_split.hir_section().is_none() && in_tree_split.mir_section().is_none(),
            "in-tree native/norma/src/{rel} must remain unstamped"
        );

        let stamped = fs::read_to_string(lib_home.join("norma/src").join(rel))
            .expect("read stamped norma module");
        let split = split_frontmatter(&stamped).expect("split stamped frontmatter");
        assert!(
            split.hir_section().and_then(|s| s.digest).is_some(),
            "stamped {rel} must carry a stamped +++ sexp hir section"
        );
        assert_eq!(
            split.mir_section().and_then(|s| s.digest).is_some(),
            expect_mir,
            "stamped {rel} +++ sexp mir presence"
        );
        assert_eq!(
            split.body, in_tree_split.body,
            "stamped {rel} must preserve authored body"
        );
    }

    // Co-located `+++ faber test` sections must be preserved alongside `+++ sexp hir`.
    for rel in ["sexp.fab", "json.fab", "math.fab"] {
        let stamped = fs::read_to_string(lib_home.join("norma/src").join(rel))
            .expect("read stamped norma module with tests");
        let split = split_frontmatter(&stamped).expect("split stamped module with tests");
        assert!(
            split.test.is_some(),
            "stamped {rel} must preserve its +++ faber test section"
        );
        assert!(
            split.hir_section().and_then(|s| s.digest).is_some(),
            "stamped {rel} must carry a stamped +++ sexp hir section"
        );
    }

    let entry = write_console_entry_package(fixture.as_ref());
    let seams = crate::test_support::test_mir_seams();

    // Policy-neutral host lowering must hit both cached HIR and cached MIR fast paths.
    let _ = take_hir_section_cache_hits();
    let _ = take_mir_section_cache_hits();
    let neutral_config = Config::default()
        .with_library_home(lib_home.clone())
        .with_host_kernels();
    with_interpreted_lowered_package_mir(&neutral_config, &entry, &seams, |_| ())
        .unwrap_or_else(|diags| panic!("neutral norma:console lowering failed: {diags:?}"));
    let hir_hits = take_hir_section_cache_hits();
    let mir_hits = take_mir_section_cache_hits();
    assert!(
        hir_hits >= 4,
        "expected cached HIR hits across console/fault/sink/value, got {hir_hits}"
    );
    assert!(
        mir_hits >= 1,
        "expected cached MIR hit on plain-host norma closure (norma:value), got {mir_hits}"
    );

    // Non-neutral analysis policy must bypass cached HIR and still lower cleanly.
    let mut non_neutral = Config::default()
        .with_library_home(lib_home.clone())
        .with_host_kernels();
    non_neutral.deterministic_kernels = true;
    with_interpreted_lowered_package_mir(&non_neutral, &entry, &seams, |_| ())
        .unwrap_or_else(|diags| panic!("non-neutral fallback lowering failed: {diags:?}"));
    assert_eq!(
        take_hir_section_cache_hits(),
        0,
        "non-neutral Config must not reuse cached HIR sections"
    );
    let _ = take_mir_section_cache_hits();

    // Device kernel lowering must reuse cached plain-host MIR sections identically.
    let device_config = Config::default().with_library_home(lib_home);
    with_interpreted_lowered_package_mir(&device_config, &entry, &seams, |_| ())
        .unwrap_or_else(|diags| panic!("device-lowering reuse failed: {diags:?}"));
    let device_mir_hits = take_mir_section_cache_hits();
    assert!(
        device_mir_hits >= 1,
        "device kernel lowering must reuse cached plain-host MIR sections, got {device_mir_hits}"
    );
    let _ = take_hir_section_cache_hits();
}

#[cfg(feature = "mir-clif")]
#[test]
fn norma_precompile_console_output_matches_cache_paths() {
    use std::io::Write;
    const CHILD: &str = "RADIX_NORMA_PRECOMPILE_OUTPUT_CHILD";
    let mode = std::env::var(CHILD).ok();
    if mode.is_none() {
        for mode in ["fresh", "hit", "mismatch"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "norma_precompile_test::norma_precompile_console_output_matches_cache_paths",
                    "--nocapture",
                ])
                .env(CHILD, mode)
                .output()
                .expect("run isolated console fixture");
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert!(
                output.status.success(),
                "{mode}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let actual = stdout
                .split_once("-- runtime start --\n")
                .expect("start marker")
                .1
                .split_once("-- runtime end --\n")
                .expect("end marker")
                .0;
            assert_eq!(actual, "salve\n", "{mode}");
            assert!(output.stderr.is_empty(), "{mode}: {:?}", output.stderr);
        }
        return;
    }
    let mode = mode.unwrap();
    let _guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = repo_root();
    let fixture = crate::test_support::test_temp_dir("norma-precompile-output");
    let entry = write_console_entry_package(fixture.as_ref());
    let lib_home = if mode == "fresh" {
        root.join("native")
    } else {
        stage_stamped_norma_home(fixture.as_ref(), &root).0
    };
    faber_cli::package::register_clif_runtime();
    let mut config = Config::default()
        .with_library_home(lib_home)
        .with_host_kernels()
        .with_target(radix_module::Target::MirClif)
        .with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime().unwrap().clone(),
        ));
    config.deterministic_kernels = mode == "mismatch";
    let _ = take_hir_section_cache_hits();
    let _ = take_mir_section_cache_hits();
    let result =
        crate::emit::compile_package_clif(&config, &entry, &crate::test_support::test_mir_seams());
    let Some(radix_module::Output::ClifJit(image)) = result.output else {
        panic!("package JIT: {:?}", result.diagnostics)
    };
    let hir = take_hir_section_cache_hits();
    let mir = take_mir_section_cache_hits();
    if mode == "hit" {
        assert!(hir >= 4, "HIR hits: {hir}");
        assert!(mir >= 1, "MIR hits: {mir}");
    } else {
        assert_eq!(hir, 0, "{mode} HIR hits");
        if mode == "fresh" {
            assert_eq!(mir, 0, "fresh MIR hits");
        }
    }
    println!("-- runtime start --");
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
    println!("-- runtime end --");
}

#[test]
fn sorted_map_precompiled_and_source_interfaces_agree() {
    use crate::library::{LibraryInterfaceCache, LibraryResolver, library_cached_file_interface};
    use radix_module::file_interface::{FileExportKind, InterfaceGenericParamDefault};

    let _guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = repo_root();
    let fixture = crate::test_support::test_temp_dir("sorted-map-precompiled-interface");
    let (stamped_home, _) = stage_stamped_norma_home(fixture.as_ref(), &root);
    let params = |home: &Path| {
        let resolver = LibraryResolver::new(home);
        let module = resolver.resolve("norma:sorted_map").unwrap().unwrap();
        let import = crate::LibraryImportBinding {
            binding: "sorted_map".to_owned(),
            selective: false,
            visibility: radix_module::syntax::Visibility::Private,
            import_span: radix_module::lexer::Span::default(),
            module,
        };
        let config = Config::default().with_library_home(home.to_path_buf());
        let mut cache = LibraryInterfaceCache::with_config(&config)
            .with_locale_loader(crate::test_support::test_locale_pack);
        let interface = library_cached_file_interface(&import, &resolver, &mut cache).unwrap();
        let FileExportKind::Struct(item) = &interface.exports["SortedMap"].kind else {
            panic!("expected SortedMap class");
        };
        item.params.clone()
    };
    let _ = take_hir_section_cache_hits();
    let source = params(&root.join("native"));
    assert_eq!(take_hir_section_cache_hits(), 0);
    let stamped = params(&stamped_home);
    assert!(
        take_hir_section_cache_hits() > 0,
        "must load precompiled HIR"
    );
    assert_eq!(source.len(), 3);
    assert_eq!(
        source[2].domain.as_deref(),
        Some(["asc".to_owned(), "desc".to_owned()].as_slice())
    );
    assert_eq!(
        source[2].default,
        Some(InterfaceGenericParamDefault::Via("asc".to_owned()))
    );
    assert_eq!(source, stamped);
}

#[test]
fn norma_csv_streaming_import_contract_precompiles() {
    let _guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = repo_root();
    let fixture = crate::test_support::test_temp_dir("norma-csv-stream-precompile");
    let (lib_home, _) = stage_stamped_norma_home(fixture.as_ref(), &root);
    let csv = fs::read_to_string(lib_home.join("norma/src/csv.fab"))
        .expect("read precompiled csv module");
    assert!(
        split_frontmatter(&csv)
            .expect("split csv module")
            .hir_section()
            .is_some()
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn norma_csv_streaming_reader_jit() {
    let root = repo_root();
    let entry = root.join("corpus/norma/fs/csv-streaming-reader/src/main.fab");
    faber_cli::package::register_clif_runtime();
    let config = Config::default()
        .with_library_home(root.join("native"))
        .with_host_kernels()
        .with_target(radix_module::Target::MirClif)
        .with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime().unwrap().clone(),
        ));
    let result =
        crate::emit::compile_package_clif(&config, &entry, &crate::test_support::test_mir_seams());
    let Some(radix_module::Output::ClifJit(image)) = result.output else {
        panic!("package JIT: {:?}", result.diagnostics);
    };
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
}
