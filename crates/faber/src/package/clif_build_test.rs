use super::*;
use crate::package::test_support::diagnostic_has_arg;
use radix::module::diagnostics::DiagnosticId;

#[test]
fn prebuilt_archive_rides_only_with_the_feature() {
    assert_eq!(
        PREBUILT_CLIF_RUNTIME.is_some(),
        cfg!(feature = "prebuilt-clif-runtime") && option_env!("FABER_VERIFY_ONLY").is_none()
    );
}

#[test]
fn refuses_when_the_host_archive_is_not_embedded() {
    let diagnostic = embedded_runtime_for_host(None, "x86_64-unknown-linux-gnu").unwrap_err();
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed)
    );
    assert!(diagnostic_has_arg(
        &diagnostic,
        "issue",
        "clif_runtime_archive_unavailable"
    ));
}

#[test]
fn refuses_an_embedded_archive_for_another_host() {
    let diagnostic = embedded_runtime_for_host(
        Some(("aarch64-apple-darwin", b"archive")),
        "x86_64-unknown-linux-gnu",
    )
    .unwrap_err();
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed)
    );
    assert!(diagnostic_has_arg(
        &diagnostic,
        "issue",
        "clif_runtime_archive_unavailable"
    ));
}

#[test]
fn materializes_the_embedded_bytes_under_the_cache() {
    let cache = tempfile::tempdir().unwrap();
    let (archive, first) = {
        let path = stage_runtime_archive(cache.path(), "aarch64-apple-darwin", b"archive")
            .expect("materializes");
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        (path, modified)
    };
    assert!(archive.starts_with(cache.path().join("clif")));
    assert!(archive.to_string_lossy().contains("aarch64-apple-darwin"));
    assert_eq!(fs::read(&archive).unwrap(), b"archive");
    // An intact entry is reused, not rewritten.
    let again =
        stage_runtime_archive(cache.path(), "aarch64-apple-darwin", b"archive").expect("reuses");
    assert_eq!(again, archive);
    assert_eq!(
        fs::metadata(&again).unwrap().modified().unwrap(),
        first,
        "a matching cache entry must not be rewritten"
    );
}

#[test]
fn repairs_a_damaged_cache_entry() {
    let cache = tempfile::tempdir().unwrap();
    let archive =
        stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes").unwrap();
    fs::write(&archive, b"damaged").unwrap();
    let repaired =
        stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes").unwrap();
    assert_eq!(repaired, archive);
    assert_eq!(fs::read(&repaired).unwrap(), b"bytes");
}

#[test]
fn different_bytes_land_under_different_names() {
    let cache = tempfile::tempdir().unwrap();
    let one = stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"one").unwrap();
    let two = stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"two").unwrap();
    assert_ne!(one, two);
    assert_eq!(fs::read(&one).unwrap(), b"one");
    assert_eq!(fs::read(&two).unwrap(), b"two");
}

/// An installed library manifest that declares `build.targets` must pass the
/// public package tool's validation, and a library method's option-chain call on
/// a sibling-imported nominal must link and run from the library home.
#[test]
fn clif_package_runs_library_home_option_chain_method_with_installed_manifest() {
    let dir = crate::package::test_support::test_temp_dir("clif-library-home-option-chain");
    let library = dir.join("libhome").join("geolib");
    let library_src = library.join("src");
    fs::create_dir_all(&library_src).expect("create geolib src");
    fs::write(
        library.join("faber.toml"),
        r#"
[package]
name = "geolib"
version = "1.0.0"
edition = "balbus"

[library]
provider = "geolib"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]
"#,
    )
    .expect("write geolib faber.toml");
    fs::write(
        library_src.join("attribute.fab"),
        r#"+++
locale = "en"
+++

@ public
class Attribute {
    mut string name
    mut int count

    fn scalar_count() → int {
        return self.count
    }
}
"#,
    )
    .expect("write attribute.fab");
    fs::write(
        library_src.join("data.fab"),
        r#"+++
locale = "en"
+++

import from "geolib:attribute" attribute

@ public
class Geometry {
    mut list<attribute.Attribute> attributes

    fn attribute_scalar_count(string name) → int ∪ none {
        let attribute.Attribute ∪ none found ← self.attributes.find(
            fn (attribute.Attribute attr) → bool ∴ attr.name ≡ name
        )
        return found?scalar_count()
    }
}

@ public
fn sample() → Geometry {
    return Geometry {
        attributes = [
            attribute.Attribute { name = "width", count = 3 },
            attribute.Attribute { name = "height", count = 7 }
        ]
    }
}
"#,
    )
    .expect("write data.fab");

    let package = dir.join("pkg");
    let package_src = package.join("src");
    fs::create_dir_all(&package_src).expect("create entry package src");
    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "library-option-chain"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write entry faber.toml");
    let entry = package_src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

import from "geolib:data" data

main {
    let data.Geometry g ← data.sample()
    print g.attribute_scalar_count("width")
    print g.attribute_scalar_count("missing")
}
"#,
    )
    .expect("write main.fab");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif)
        .with_library_home(dir.join("libhome"));
    let result = radix::program::emit::compile_package_clif(
        &config,
        &entry,
        &crate::package::mir::faber_mir_seams(),
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error()),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    let Some(radix::module::Output::ClifObject(object)) = result.output else {
        panic!("expected a clif object output");
    };
    let binary = link_executable(&object.bytes, &dir.join("out"), "library-home-option-chain")
        .expect("link library-home option-chain executable");
    let run = Command::new(&binary)
        .output()
        .expect("run linked executable");
    assert!(
        run.status.success(),
        "run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3\nnone\n",
        "the hit prints 3 and the miss prints none"
    );
}

#[test]
fn refuses_an_executable_path_that_is_a_directory() {
    // The linker would report an opaque "Is a directory" from `ld`; refuse the
    // destination before writing the object and point at `--out-dir`.
    let out = tempfile::tempdir().unwrap();
    fs::create_dir(out.path().join("hello")).unwrap();
    let diagnostic = link_executable(b"object", out.path(), "hello").unwrap_err();
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed)
    );
    assert!(diagnostic_has_arg(&diagnostic, "issue", "clif_link_failed"));
    assert!(diagnostic_has_arg(
        &diagnostic,
        "reason",
        "output_path_is_directory"
    ));
    assert!(
        !out.path().join("hello.o").exists(),
        "the refusal must happen before the object is written"
    );
}

#[test]
fn windows_msvc_filenames_and_link_args_use_coff_conventions() {
    let triple = "x86_64-pc-windows-msvc";
    assert_eq!(
        archive_file_name(triple, "deadbeef"),
        "faber_rt_clif-x86_64-pc-windows-msvc-deadbeef.lib"
    );
    assert_eq!(object_file_name(triple, "game"), "game.obj");
    assert_eq!(executable_file_name(triple, "game"), "game.exe");
    assert_eq!(executable_file_name(triple, "game.EXE"), "game.EXE");

    let args = link_args_for_triple(
        triple,
        Path::new("out/game.obj"),
        Path::new("cache/faber_rt_clif.lib"),
        Path::new("out/game.exe"),
    );
    let rendered: Vec<String> = args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(rendered.contains(&"/NOLOGO".to_owned()));
    assert!(rendered.contains(&"/OPT:REF".to_owned()));
    assert!(rendered.contains(&"/SUBSYSTEM:CONSOLE".to_owned()));
    assert!(rendered.contains(&"/STACK:16777216".to_owned()));
    assert!(rendered.contains(&"/OUT:out/game.exe".to_owned()));
    assert!(rendered.contains(&"out/game.obj".to_owned()));
    assert!(rendered.contains(&"cache/faber_rt_clif.lib".to_owned()));
    assert!(rendered.contains(&"bcrypt.lib".to_owned()));
    assert!(rendered.contains(&"ws2_32.lib".to_owned()));
}

#[test]
fn stages_windows_msvc_runtime_archive_with_lib_extension() {
    let cache = tempfile::tempdir().unwrap();
    let archive =
        stage_runtime_archive(cache.path(), "x86_64-pc-windows-msvc", b"coff-lib").unwrap();
    assert_eq!(archive.extension().and_then(|e| e.to_str()), Some("lib"));
    assert_eq!(fs::read(&archive).unwrap(), b"coff-lib");
}

static CLIF_HOST_MIR_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock_clif_host_mir_counters() -> std::sync::MutexGuard<'static, ()> {
    let guard = CLIF_HOST_MIR_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = radix::program::mir::take_mir_section_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_lowering_calls();
    guard
}

fn open_host_mir_cache(store_root: &Path) -> radix::program::ir_cache::HostMirCache {
    let store = radix::program::ir_cache::GenerationStore::new(store_root);
    let managed = radix::program::ir_cache::ManagedCache::new(
        store,
        radix::program::ir_cache::CacheControlMode::Enabled,
        radix::program::ir_cache::StorageBudget::default(),
        radix::program::ir_cache::StoreFaultPolicy::FailOpen,
    );
    radix::program::ir_cache::HostMirCache::new(managed)
}

fn host_mir_cache_ctx<'a>(
    cache: &'a radix::program::ir_cache::HostMirCache,
    package_root: &Path,
) -> radix::program::ir_cache::HostMirCacheContext<'a> {
    radix::program::ir_cache::HostMirCacheContext {
        cache,
        package: radix::program::ir_cache::PackageInstanceId::new(
            "clif-mixed-mir",
            "1.0.0",
            "root",
        )
        .expect("package id"),
        package_root: package_root.to_path_buf(),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: "commit-test-358".to_owned(),
        edition: "balbus".to_owned(),
        profile_id: radix::program::ir_cache::HOST_MIR_PROFILE_PLAIN_HOST.to_owned(),
        omit_mir_edge_guard: false,
        air_lanes_as_host: false,
    }
}

fn write_clif_test_manifest(pkg_root: &Path) {
    fs::create_dir_all(pkg_root.join("src")).expect("create pkg src");
    fs::write(
        pkg_root.join("faber.toml"),
        r#"
[package]
name = "clif-mixed-mir"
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
    .expect("write faber.toml");
}

fn compile_link_run_clif(
    entry: &Path,
    out_dir: &Path,
    stem: &str,
    host_mir_cache: Option<&radix::program::ir_cache::HostMirCacheContext<'_>>,
) -> (String, Option<i32>, usize, usize, usize) {
    let _ = radix::program::mir::take_mir_section_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_lowering_calls();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif)
        .with_host_kernels();
    let result = radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        &config,
        entry,
        &crate::package::mir::faber_mir_seams(),
        &[],
        host_mir_cache,
    );
    let section_hits = radix::program::mir::take_mir_section_cache_hits();
    let hits = radix::program::mir::take_local_host_mir_cache_hits();
    let lowers = radix::program::mir::take_local_host_mir_lowering_calls();
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error()),
        "unexpected diagnostics for {stem}: {:?}",
        result.diagnostics
    );
    let Some(radix::module::Output::ClifObject(object)) = result.output else {
        panic!("expected a single whole-program clif object output for {stem}");
    };
    let binary = link_executable(&object.bytes, out_dir, stem).expect("link clif executable");
    // Whole-program emission must produce exactly one object file for this stem.
    let object_files: Vec<_> = fs::read_dir(out_dir)
        .expect("read out_dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("o"))
        .collect();
    assert_eq!(
        object_files.len(),
        1,
        "expected whole-program single object file, found {object_files:?}"
    );
    let run = Command::new(&binary)
        .output()
        .expect("run linked clif executable");
    assert!(
        run.status.success(),
        "{stem} failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    (
        String::from_utf8_lossy(&run.stdout).into_owned(),
        run.status.code(),
        hits,
        lowers,
        section_hits,
    )
}

#[test]
fn clif_mixed_mir_diamond_colliding_ids_and_closures_match_clean_build() {
    let _serial = lock_clif_host_mir_counters();
    let dir = crate::package::test_support::test_temp_dir("clif-mixed-diamond-358");
    let pkg_root = dir.join("pkg");
    let cache_root = dir.join("cache");
    write_clif_test_manifest(&pkg_root);

    let shared_v1 = r#"+++
locale = "en"
+++

@ public
class Item {
    let int base
}

@ public
fn score(Item item) → int {
    return item.base * 2
}
"#;
    let left_source = r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
class Box {
    let int value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((int) capture → int f, int x) → int {
    return f(x)
}

@ public
fn compute(Box b) → int {
    let int bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (int n) capture → int ∴ n + bias, 3)
}

@ public
fn label(Tag t) → int {
    switch t {
        case Tag.low {
            return 10
        }
        case Tag.high {
            return 20
        }
    }
}
"#;
    let right_source = r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
class Box {
    let int value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((int) capture → int f, int x) → int {
    return f(x)
}

@ public
fn compute(Box b) → int {
    let int bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (int n) capture → int ∴ n + bias + 100, 5)
}

@ public
fn label(Tag t) → int {
    switch t {
        case Tag.low {
            return 30
        }
        case Tag.high {
            return 40
        }
    }
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./left" left
import from "./right" right
import from "./shared" shared

main {
    let int a ← left.compute(left.Box { value = 4 })
    let int b ← right.compute(right.Box { value = 6 })
    let int s ← shared.score(shared.Item { base = 5 })
    print a
    print b
    print left.label(left.Tag.high)
    print right.label(right.Tag.low)
    print s
}
"#;
    let shared_path = pkg_root.join("src").join("shared.fab");
    fs::write(&shared_path, shared_v1).expect("write shared.fab");
    fs::write(pkg_root.join("src").join("left.fab"), left_source).expect("write left.fab");
    fs::write(pkg_root.join("src").join("right.fab"), right_source).expect("write right.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let (clean_out, clean_code, baseline_hits, _, baseline_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-clean-v1"), "diamond-clean", None);
    assert_eq!(baseline_hits, 0);

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);
    let (cold_out, cold_code, cold_hits, cold_lowers, cold_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-cold"), "diamond-cold", Some(&ctx));
    assert_eq!(cold_hits, 0);
    assert_eq!(cold_section_hits, baseline_section_hits);
    assert_eq!(cold_lowers, 3);
    assert_eq!((cold_out, cold_code), (clean_out.clone(), clean_code));

    // Edit only shared.fab body -> shared lowers freshly, left + right reuse cached MIR.
    let shared_v2 = shared_v1.replace("item.base * 2", "item.base * 3 + 1");
    fs::write(&shared_path, shared_v2).expect("update shared.fab body");
    let (clean_v2_out, clean_v2_code, baseline_v2_hits, _, baseline_v2_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-clean-v2"), "diamond-clean-v2", None);
    assert_eq!(baseline_v2_hits, 0);
    let (mixed_out, mixed_code, mixed_hits, mixed_lowers, mixed_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-mixed"), "diamond-mixed", Some(&ctx));
    assert_eq!(
        mixed_section_hits, baseline_v2_section_hits,
        "local host MIR hits must not inflate precompiled Norma section hits"
    );
    assert!(
        mixed_hits >= 1,
        "expected cached sibling reuse, got {mixed_hits} local hits"
    );
    assert_eq!(mixed_hits, 2);
    assert_eq!(mixed_lowers, 1);
    assert_ne!(
        mixed_out, clean_out,
        "provider body edit must update output"
    );
    assert_eq!((mixed_out, mixed_code), (clean_v2_out, clean_v2_code));
}

#[test]
fn clif_mixed_mir_reordered_declarations_match_clean_build() {
    let _serial = lock_clif_host_mir_counters();
    let dir = crate::package::test_support::test_temp_dir("clif-mixed-reorder-358");
    let pkg_root = dir.join("pkg");
    let cache_root = dir.join("cache");
    write_clif_test_manifest(&pkg_root);

    let provider_v1 = r#"+++
locale = "en"
+++

@ public
class Pair {
    let int first
    let int second
}

@ public
enum Mode {
    add,
    sub
}

@ public
fn alpha(Pair p) → int {
    return p.first * 10 + p.second
}

@ public
fn beta(Mode m, int x) → int {
    switch m {
        case Mode.add {
            return x + 7
        }
        case Mode.sub {
            return x - 7
        }
    }
}
"#;
    let provider_v2 = r#"+++
locale = "en"
+++

@ public
fn beta(Mode m, int x) → int {
    switch m {
        case Mode.add {
            return x + 7
        }
        case Mode.sub {
            return x - 7
        }
    }
}

@ public
enum Mode {
    sub,
    add
}

@ public
fn alpha(Pair p) → int {
    return p.first * 10 + p.second
}

@ public
class Pair {
    let int second
    let int first
}
"#;
    let sibling_source = r#"+++
locale = "en"
+++

import from "./provider" provider

@ public
fn summarize(int a, int b) → int {
    let provider.Pair p ← provider.Pair { first = a, second = b }
    return provider.alpha(p) + provider.beta(provider.Mode.add, a) + provider.beta(provider.Mode.sub, b)
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./provider" provider
import from "./sibling" sibling

main {
    let provider.Pair p ← provider.Pair { first = 4, second = 9 }
    print provider.alpha(p)
    print provider.beta(provider.Mode.add, 10)
    print provider.beta(provider.Mode.sub, 10)
    print sibling.summarize(4, 9)
}
"#;
    let provider_path = pkg_root.join("src").join("provider.fab");
    fs::write(&provider_path, provider_v1).expect("write provider v1");
    fs::write(pkg_root.join("src").join("sibling.fab"), sibling_source).expect("write sibling");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main");

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);
    let (v1_out, v1_code, _, _, _) =
        compile_link_run_clif(&entry, &dir.join("out-v1"), "reorder-v1", Some(&ctx));
    assert_eq!(v1_out, "49\n17\n3\n62\n");
    assert_eq!(v1_code, Some(0));

    // Reorder functions, enum variants, and struct fields in provider.fab.
    fs::write(&provider_path, provider_v2).expect("write provider v2");
    let (clean_out, clean_code, baseline_hits, _, baseline_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-clean-v2"), "reorder-clean", None);
    assert_eq!(baseline_hits, 0);
    let (cached_out, cached_code, hits, lowers, cached_section_hits) = compile_link_run_clif(
        &entry,
        &dir.join("out-cached-v2"),
        "reorder-cached",
        Some(&ctx),
    );
    assert_eq!(
        hits, 0,
        "reordered declarations must invalidate stale layout/order"
    );
    assert_eq!(cached_section_hits, baseline_section_hits);
    assert_eq!(lowers, 2);
    assert_eq!((cached_out, cached_code), (clean_out, clean_code));
    assert_eq!(v1_out, "49\n17\n3\n62\n");

    // Repeating with the reordered provider hits both cached units and matches output.
    let (warm_out, warm_code, warm_hits, warm_lowers, warm_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-warm-v2"), "reorder-warm", Some(&ctx));
    assert_eq!(warm_hits, 2);
    assert_eq!(warm_section_hits, baseline_section_hits);
    assert_eq!(warm_lowers, 0);
    assert_eq!((warm_out, warm_code), (v1_out, v1_code));
}

#[test]
fn clif_mixed_mir_corrupted_blob_and_dangling_callee_recover_safely() {
    let _serial = lock_clif_host_mir_counters();
    let dir = crate::package::test_support::test_temp_dir("clif-mixed-corrupt-358");
    let pkg_root = dir.join("pkg");
    let cache_root = dir.join("cache");
    write_clif_test_manifest(&pkg_root);

    let helper_source = r#"+++
locale = "en"
+++

fn inner(int x) → int {
    return x + 1
}

@ public
fn compute(int x) → int {
    return inner(x) * 2
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.compute(20)
}
"#;
    fs::write(pkg_root.join("src").join("helper.fab"), helper_source).expect("write helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let (clean_out, clean_code, baseline_hits, _, baseline_section_hits) =
        compile_link_run_clif(&entry, &dir.join("out-clean"), "corrupt-clean", None);
    assert_eq!(baseline_hits, 0);
    assert_eq!(clean_out, "42\n");

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);
    let _ = compile_link_run_clif(&entry, &dir.join("out-warm"), "corrupt-warm", Some(&ctx));

    // Poison the cached schema-4 MIR blob with a dangling Definition callee under a matching
    // SHA-256 digest and manifest entry.
    let pinned = cache
        .managed_cache()
        .store()
        .open_pinned_generation()
        .expect("open pinned")
        .expect("pinned generation");
    let record = pinned.manifest().artifacts[0].clone();
    let original_bytes = match pinned.read_artifact(&record).expect("read blob") {
        radix::program::ir_cache::BlobReadOutcome::Hit(bytes) => bytes,
        other => panic!("expected blob hit, got {other:?}"),
    };
    let original = String::from_utf8(original_bytes).expect("utf8");
    drop(pinned);

    let source_needle = original
        .find("Definition")
        .and_then(|start| {
            let tail = &original[start..];
            let src_pos = tail.find("(source ")?;
            let end = tail[src_pos..].find(')')?;
            Some(tail[src_pos..=src_pos + end].to_owned())
        })
        .expect("Definition callee must carry (source N)");
    let poisoned = original.replacen(&source_needle, "(source 999999)", 1);
    assert_ne!(poisoned, original);
    let new_digest = match cache
        .managed_cache()
        .publish_blob_bytes(
            poisoned.as_bytes(),
            radix::program::ir_cache::PayloadEncoding::Text,
        )
        .expect("publish poisoned")
    {
        radix::program::ir_cache::CacheOpOutcome::Completed((digest, _)) => digest,
        other => panic!("expected published blob, got {other:?}"),
    };
    let original_manifest = cache
        .managed_cache()
        .store()
        .open_pinned_generation()
        .expect("reopen pinned")
        .expect("pinned generation")
        .manifest()
        .clone();
    let mut tampered_artifacts = original_manifest.artifacts.clone();
    tampered_artifacts[0].payload_digest = new_digest;
    let manifest = radix::program::ir_cache::GenerationManifest::build(
        original_manifest.package,
        original_manifest.entry,
        original_manifest.derivation_inputs_digest,
        tampered_artifacts,
        original_manifest.links,
    )
    .expect("build tampered manifest");
    cache
        .managed_cache()
        .update_generation(
            &manifest,
            radix::program::ir_cache::MergeConflictPolicy::PreferIncoming,
        )
        .expect("update generation");

    let (recovered_out, recovered_code, recovered_hits, recovered_lowers, recovered_section_hits) =
        compile_link_run_clif(
            &entry,
            &dir.join("out-recovered"),
            "corrupt-recover",
            Some(&ctx),
        );
    assert_eq!(
        recovered_hits, 0,
        "poisoned cached MIR must fail closed instead of executing a wrong call"
    );
    assert_eq!(recovered_section_hits, baseline_section_hits);
    assert_eq!(recovered_lowers, 1);
    assert_eq!((recovered_out, recovered_code), (clean_out, clean_code));
}

#[test]
fn clif_ir_cache_env_and_build_identity_fail_closed() {
    assert_eq!(resolve_ir_cache_mode(None, None), None);
    assert_eq!(resolve_ir_cache_mode(Some(""), None), None);
    assert_eq!(resolve_ir_cache_mode(Some("0"), None), None);
    assert_eq!(resolve_ir_cache_mode(Some("false"), None), None);
    assert_eq!(resolve_ir_cache_mode(Some("no"), None), None);
    assert_eq!(resolve_ir_cache_mode(Some("off"), None), None);

    for truthy in ["1", "true", "TRUE", " yes ", "On"] {
        assert_eq!(
            resolve_ir_cache_mode(Some(truthy), None),
            Some(CacheControlMode::Enabled)
        );
        assert_eq!(
            resolve_ir_cache_mode(Some(truthy), Some("0")),
            Some(CacheControlMode::Enabled)
        );
        assert_eq!(resolve_ir_cache_mode(Some(truthy), Some("1")), None);
        assert_eq!(resolve_ir_cache_mode(Some(truthy), Some(" true ")), None);
    }

    assert_eq!(resolve_producer_build_identity(None), None);
    assert_eq!(resolve_producer_build_identity(Some("")), None);
    assert_eq!(resolve_producer_build_identity(Some("   ")), None);
    assert_eq!(resolve_producer_build_identity(Some("unknown")), None);
    assert_eq!(resolve_producer_build_identity(Some("UNKNOWN")), None);
    assert_eq!(
        resolve_producer_build_identity(Some("abcdef0123")),
        Some("git:abcdef0123".to_owned())
    );
}

#[test]
fn clif_mixed_mir_default_object_config_hits_local_cache_and_refuses_kernels() {
    let _serial = lock_clif_host_mir_counters();
    let dir = crate::package::test_support::test_temp_dir("clif-default-obj-610");
    let pkg_root = dir.join("pkg");
    write_clif_test_manifest(&pkg_root);

    let shared_v1 = r#"+++
locale = "en"
+++

@ public
fn double(int x) → int {
    return x * 2
}
"#;
    let left_source = r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
fn left_val(int x) → int {
    return shared.double(x) + 10
}
"#;
    let right_source = r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
fn right_val(int x) → int {
    return shared.double(x) + 20
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./left" left
import from "./right" right

main {
    print left.left_val(3)
    print right.right_val(4)
}
"#;
    let shared_path = pkg_root.join("src").join("shared.fab");
    fs::write(&shared_path, shared_v1).expect("write shared.fab");
    fs::write(pkg_root.join("src").join("left.fab"), left_source).expect("write left.fab");
    fs::write(pkg_root.join("src").join("right.fab"), right_source).expect("write right.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    // Default `Config::default().with_target(MirClif)` leaves `kernel_lowering = Device`.
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let cache_root = pkg_root.join(STORE_RELATIVE_ROOT);
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    // Cold build publishes all 3 local sibling modules under `<pkg>/target/faber/ir/v1`.
    let _ = radix::program::mir::take_mir_section_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_lowering_calls();
    let cold = radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        &config,
        &entry,
        &crate::package::mir::faber_mir_seams(),
        &[],
        Some(&ctx),
    );
    assert!(
        cold.output.is_some(),
        "unexpected cold diagnostics: {:?}",
        cold.diagnostics
    );
    let cold_section_hits = radix::program::mir::take_mir_section_cache_hits();
    assert_eq!(radix::program::mir::take_local_host_mir_cache_hits(), 0);
    assert_eq!(radix::program::mir::take_local_host_mir_lowering_calls(), 3);
    assert!(cache_root.join("head").is_file() || cache_root.is_dir());

    // Warm repeat hits all 3 local sibling modules without inflating section cache hits.
    let warm = radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        &config,
        &entry,
        &crate::package::mir::faber_mir_seams(),
        &[],
        Some(&ctx),
    );
    assert!(
        warm.output.is_some(),
        "unexpected warm diagnostics: {:?}",
        warm.diagnostics
    );
    assert_eq!(
        radix::program::mir::take_mir_section_cache_hits(),
        cold_section_hits,
        "local host MIR hits must not inflate precompiled Norma section hits"
    );
    assert_eq!(radix::program::mir::take_local_host_mir_cache_hits(), 3);
    assert_eq!(radix::program::mir::take_local_host_mir_lowering_calls(), 0);

    // Editing only shared.fab relinks 2 cached siblings + 1 freshly lowered unit.
    fs::write(&shared_path, shared_v1.replace("x * 2", "x * 3 + 1")).expect("edit shared.fab");
    let mixed = radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        &config,
        &entry,
        &crate::package::mir::faber_mir_seams(),
        &[],
        Some(&ctx),
    );
    assert!(
        mixed.output.is_some(),
        "unexpected mixed diagnostics: {:?}",
        mixed.diagnostics
    );
    assert_eq!(
        radix::program::mir::take_mir_section_cache_hits(),
        cold_section_hits,
        "local host MIR hits must not inflate precompiled Norma section hits"
    );
    assert_eq!(radix::program::mir::take_local_host_mir_cache_hits(), 2);
    assert_eq!(radix::program::mir::take_local_host_mir_lowering_calls(), 1);

    let Some(radix::module::Output::ClifObject(object)) = mixed.output else {
        panic!("expected ClifObject");
    };
    let binary = link_executable(&object.bytes, &dir.join("out-mixed"), "default-obj-mixed")
        .expect("link mixed executable");
    let run = Command::new(&binary).output().expect("run mixed binary");
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout), "20\n33\n");

    // A package containing a `@ kernel` must stay on Device lowering and remain refused.
    let kernel_pkg = dir.join("kernel-pkg");
    let kernel_cache_root = kernel_pkg.join(STORE_RELATIVE_ROOT);
    write_clif_test_manifest(&kernel_pkg);
    fs::write(
        kernel_pkg.join("src").join("k.fab"),
        r#"+++
locale = "en"
+++

@ public
@ kernel
fn add_f32(f32 a, f32 b) → f32 {
    return a + b
}
"#,
    )
    .expect("write k.fab");
    let kernel_entry = kernel_pkg.join("src").join("main.fab");
    fs::write(
        &kernel_entry,
        r#"+++
locale = "en"
+++

import from "./k" k

main {
    print k.add_f32(1.0, 2.0)
}
"#,
    )
    .expect("write kernel main.fab");
    let kernel_cache = open_host_mir_cache(&kernel_cache_root);
    let kernel_ctx = host_mir_cache_ctx(&kernel_cache, &kernel_pkg);
    let _ = radix::program::mir::take_mir_section_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_cache_hits();
    let _ = radix::program::mir::take_local_host_mir_lowering_calls();
    let uncached_kernel =
        radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
            &config,
            &kernel_entry,
            &crate::package::mir::faber_mir_seams(),
            &[],
            None,
        );
    let cached_kernel =
        radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
            &config,
            &kernel_entry,
            &crate::package::mir::faber_mir_seams(),
            &[],
            Some(&kernel_ctx),
        );
    assert!(uncached_kernel.output.is_none());
    assert!(
        cached_kernel.output.is_none(),
        "kernel package must remain refused even with HostMirCache active"
    );
    assert_eq!(radix::program::mir::take_local_host_mir_cache_hits(), 0);
    assert_eq!(radix::program::mir::take_mir_section_cache_hits(), 0);
    assert!(
        !kernel_cache_root.exists(),
        "kernel package must not populate plain-host MIR cache"
    );
}
