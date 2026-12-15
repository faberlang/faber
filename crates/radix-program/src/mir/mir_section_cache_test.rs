//! Fresh `+++ sexp mir` library sections: a stamped arena document serves an imported library
//! unit through the same nominal/variant/interner remap as fresh HIR → MIR lowering, while a
//! stale or malformed section falls back to lowering that unit from its authored body.
//!
//! No in-tree writer emits stamped arena documents, so each test lowers the library module on
//! its own, encodes that unit with `encode_arena_document`, stamps the encoded payload over the
//! library's peeled body with `portable_mir_freshness_stamp`, and writes the section beside the
//! authored source. Most fixtures import nothing (empty digests); the deprecated-console hit
//! stamps the console interface digests the rebuilt contract installs.
//!
//! The hit is observed through the lowering module's test-only cache-hit counter rather than by
//! MIR inequality: fresh lowering must produce the same MIR, so equality alone cannot prove the
//! section was read.

use super::*;
use crate::LibraryImportBinding;
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, library_cached_analysis, library_mir_import_contract,
};
use crate::test_support::CACHE_HIT_SERIAL as SERIAL;
use radix_mir::sexp::serde_codec::{
    ARENA_SCHEMA_VERSION, decode_self_contained, encode_arena_document,
};
use radix_module::driver::{
    PortableMirLoweringPolicy, body_after_hir_splice, portable_hir_imported_interface_digests,
    portable_mir_freshness_matches, portable_mir_freshness_stamp, split_frontmatter,
};
use radix_module::semantic::deprecated_io::CONSOLE;

const LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
class Counter {
    mut int total

    fn bump(int by) → int {
        self.total ← self.total + by
        return self.total
    }
}

@ public
enum Grade {
    low,
    high
}

@ public
fn classify(int total) → Grade {
    if total ≻ 10 {
        return Grade.high
    }
    return Grade.low
}

@ public
fn label(Grade grade) → string {
    switch grade {
        case Grade.high {
            return "high"
        }
        case Grade.low {
            return "low"
        }
    }
}

@ public
fn seed() → Counter {
    return Counter { total = 40 }
}
"#;

const MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    let counter.Counter seeded ← counter.seed()
    print seeded.bump(4)
    print counter.label(counter.classify(seeded.total))
}
"#;

/// Serialize these tests, which share the process-wide cache-hit counter, and clear it.
fn serialized() -> std::sync::MutexGuard<'static, ()> {
    let guard = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _ = crate::mir::lower::take_mir_section_cache_hits();
    guard
}

/// The lower-package route's cached-section freshness policy for this fixture.
fn mir_policy() -> PortableMirLoweringPolicy {
    PortableMirLoweringPolicy {
        schema_version: ARENA_SCHEMA_VERSION,
        device_kernels: false,
        infer_kernel_helpers: true,
        range_guard_i64_edges: true,
    }
}

fn write_library_home(dir: &Path) -> PathBuf {
    let library = dir.join("libhome").join("geolib");
    let src = library.join("src");
    fs::create_dir_all(&src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let source = src.join("counter.fab");
    fs::write(&source, LIBRARY_SOURCE).expect("write counter.fab");
    source
}

fn write_entry_package(dir: &Path) -> PathBuf {
    let package_root = dir.join("pkg");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create entry package src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-entry"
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
    .expect("write entry faber.toml");
    fs::write(src.join("main.fab"), MAIN_SOURCE).expect("write main.fab");
    src.join("main.fab")
}

/// Lower the package through the linked-library route and encode the merged MIR.
fn merged_mir_document(config: &Config, entry: &Path) -> String {
    with_interpreted_lowered_package_mir(
        config,
        entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                .expect("encode merged package MIR")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("package must lower: {diagnostics:?}"))
}

/// Lower the library module on its own and encode the arena document a writer would cache.
fn library_arena_document(config: &Config, library_source: &Path) -> String {
    with_interpreted_lowered_package_mir(
        config,
        library_source,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                .expect("encode library MIR")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("library module must lower: {diagnostics:?}"))
}

/// Append `+++ sexp mir sha256:<stamp>` to `source`, stamping the encoded payload over the
/// document's peeled body.
fn with_mir_section(source: &str, payload: &str) -> String {
    with_mir_section_digests(source, payload, &[])
}

fn with_mir_section_digests(source: &str, payload: &str, digests: &[String]) -> String {
    let split = split_frontmatter(source).expect("split library frontmatter");
    let body = body_after_hir_splice(source, &split);
    let stamp = portable_mir_freshness_stamp(&body, digests, &mir_policy());
    format!("{source}\n+++ sexp mir sha256:{stamp}\n{payload}\n")
}

/// Digests the consumer rebuilds for `geolib:counter` under `config.library_home`.
fn geolib_counter_freshness_digests(config: &Config) -> Vec<String> {
    let home = config
        .library_home
        .as_ref()
        .expect("console hit fixture configures a library home");
    let resolver = LibraryResolver::new(home.clone());
    let import = LibraryImportBinding {
        binding: "counter".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver
            .resolve("geolib:counter")
            .expect("resolve geolib:counter")
            .expect("geolib:counter exists"),
    };
    let mut cache = LibraryInterfaceCache::with_config(config)
        .with_locale_loader(crate::test_support::test_locale_pack);
    let contract = library_mir_import_contract(&import, &resolver, &mut cache)
        .expect("rebuild the stamped import contract");
    let analysis = library_cached_analysis(&import, &resolver, &mut cache)
        .expect("analyze geolib:counter for freshness digests");
    portable_hir_imported_interface_digests(&analysis.hir, &analysis.interner, &contract)
        .unwrap_or_default()
}

#[test]
fn package_mir_library_consumes_fresh_sexp_mir_section() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-hit");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "an unstamped library lowers from HIR"
    );

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped counter.fab");

    let cached = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        1,
        "the stamped library unit must come from its section"
    );
    assert_eq!(
        cached, fresh,
        "a cache hit must produce the same merged MIR as fresh HIR → MIR lowering through the \
         nominal, variant and symbol remap"
    );
}

#[test]
fn package_mir_library_falls_back_on_stale_sexp_mir_section() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-stale");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    // Stamp the original body, then edit that body without restamping: the recorded stamp now
    // describes an older authored body.
    let edited = source.replace("total = 40", "total = 41");
    let stale = with_mir_section(&source, &payload).replace("total = 40", "total = 41");
    fs::write(&library_source, stale).expect("write stale counter.fab");

    let stale = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a stale stamp must not serve the section"
    );

    fs::write(&library_source, &edited).expect("restore the authored body without a section");
    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(
        stale, fresh,
        "fallback must lower the current body, not the cached one"
    );
}

#[test]
fn package_mir_library_falls_back_on_malformed_sexp_mir_section() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-malformed");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    // A fresh stamp proves the body, not the payload: undecodable content must still fall back.
    fs::write(
        &library_source,
        with_mir_section(&source, "(not a mir document)"),
    )
    .expect("write malformed counter.fab");

    let malformed = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a malformed payload must not serve the section"
    );
    assert_eq!(malformed, fresh, "fallback must lower from HIR");
    assert!(
        decode_self_contained("(not a mir document)").is_err(),
        "the fixture payload must be undecodable"
    );
}

#[test]
fn package_mir_library_ignores_section_under_device_lowering() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-device");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    // Device lowering populates device metadata, monomorphizations and tensor-edge-policy
    // sidecars that the arena document does not carry, so a stamped section must not serve it.
    let config = Config::default().with_library_home(fixture.join("libhome"));

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped counter.fab");

    let device = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "device lowering must ignore the section and lower the library from HIR"
    );
    assert_eq!(
        device, fresh,
        "device lowering must be unaffected by the section"
    );
}

const GENERIC_LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
class Box<T> {
    mut T value

    fn get() → T {
        return self.value
    }
}

@ public
fn wrap(int n) → Box<int> {
    return Box { value = n }
}
"#;

const GENERIC_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    let counter.Box<int> boxed ← counter.wrap(7)
    print boxed.get()
}
"#;

fn write_generic_library_home(dir: &Path) -> PathBuf {
    let library = dir.join("libhome").join("geolib");
    let src = library.join("src");
    fs::create_dir_all(&src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let source = src.join("counter.fab");
    fs::write(&source, GENERIC_LIBRARY_SOURCE).expect("write generic counter.fab");
    source
}

fn write_generic_entry_package(dir: &Path) -> PathBuf {
    let package_root = dir.join("pkg");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create entry package src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-generic-entry"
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
    .expect("write entry faber.toml");
    fs::write(src.join("main.fab"), GENERIC_MAIN_SOURCE).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_mir_library_ignores_section_for_generic_class() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-generic");
    let library_source = write_generic_library_home(fixture.as_ref());
    let entry = write_generic_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped generic counter.fab");

    let stamped = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a generic class populates templates the arena schema does not carry, so the section must not hit"
    );
    assert_eq!(
        stamped, fresh,
        "fallback must lower the generic library from HIR with identical MIR"
    );
}

const GENERIC_METHOD_LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
class Holder {
    mut int total

    fn pick<U>(U u) → U {
        return u
    }
}

@ public
fn seed() → Holder {
    return Holder { total = 0 }
}
"#;

const GENERIC_METHOD_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    let counter.Holder held ← counter.seed()
    print held.pick(7)
}
"#;

fn write_generic_method_library_home(dir: &Path) -> PathBuf {
    let library = dir.join("libhome").join("geolib");
    let src = library.join("src");
    fs::create_dir_all(&src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let source = src.join("counter.fab");
    fs::write(&source, GENERIC_METHOD_LIBRARY_SOURCE).expect("write generic-method counter.fab");
    source
}

fn write_generic_method_entry_package(dir: &Path) -> PathBuf {
    let package_root = dir.join("pkg");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create entry package src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-generic-method-entry"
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
    .expect("write entry faber.toml");
    fs::write(src.join("main.fab"), GENERIC_METHOD_MAIN_SOURCE).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_mir_library_ignores_section_for_generic_method_on_plain_class() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-generic-method");
    let library_source = write_generic_method_library_home(fixture.as_ref());
    let entry = write_generic_method_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped generic-method counter.fab");

    let stamped = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a generic method on a plain class populates templates the arena schema does not carry, so the section must not hit"
    );
    assert_eq!(
        stamped, fresh,
        "fallback must lower the plain-class generic-method library from HIR with identical MIR"
    );
}

const CONSOLE_LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
fn announce(int n) → int {
    print n
    return n
}
"#;

const CONSOLE_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    print counter.announce(3)
}
"#;

fn write_console_library_home(dir: &Path) -> PathBuf {
    let library = dir.join("libhome").join("geolib");
    let src = library.join("src");
    fs::create_dir_all(&src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let source = src.join("counter.fab");
    fs::write(&source, CONSOLE_LIBRARY_SOURCE).expect("write console counter.fab");
    source
}

fn write_console_entry_package(dir: &Path) -> PathBuf {
    let package_root = dir.join("pkg");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create entry package src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-console-entry"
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
    .expect("write entry faber.toml");
    fs::write(src.join("main.fab"), CONSOLE_MAIN_SOURCE).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn library_mir_import_contract_installs_deprecated_console_for_freshness() {
    let fixture = crate::test_support::test_temp_dir("mir-section-console-contract");
    let library_source = write_console_library_home(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let resolver = LibraryResolver::new(fixture.join("libhome"));
    let import = LibraryImportBinding {
        binding: "counter".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver
            .resolve("geolib:counter")
            .expect("resolve geolib:counter")
            .expect("geolib:counter exists"),
    };
    let mut cache = LibraryInterfaceCache::with_config(&config)
        .with_locale_loader(crate::test_support::test_locale_pack);
    let contract = library_mir_import_contract(&import, &resolver, &mut cache)
        .expect("rebuild the stamped import contract");
    assert!(
        contract.file_interfaces.contains_key(CONSOLE),
        "a print-using library's rebuilt contract must install deprecated console"
    );

    let analysis =
        library_cached_analysis(&import, &resolver, &mut cache).expect("analyze geolib:counter");
    let digests =
        portable_hir_imported_interface_digests(&analysis.hir, &analysis.interner, &contract)
            .expect("console digests resolve");
    assert!(
        !digests.is_empty(),
        "console installation must contribute freshness digests"
    );

    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    let split = split_frontmatter(&source).expect("split library frontmatter");
    let body = body_after_hir_splice(&source, &split);
    let stamp = portable_mir_freshness_stamp(&body, &digests, &mir_policy());
    assert!(
        portable_mir_freshness_matches(
            &stamp,
            &body,
            &analysis.hir,
            &analysis.interner,
            &contract,
            &mir_policy(),
        ),
        "the rebuilt contract must prove a stamp that includes console digests"
    );
    let empty_stamp = portable_mir_freshness_stamp(&body, &[], &mir_policy());
    assert!(
        !portable_mir_freshness_matches(
            &empty_stamp,
            &body,
            &analysis.hir,
            &analysis.interner,
            &contract,
            &mir_policy(),
        ),
        "omitting console digests from the stamp must not match the rebuilt contract"
    );
}

#[test]
fn package_mir_library_falls_back_for_stamped_deprecated_console_library() {
    // Print rewrites pull console callables into imported_function_params, so the host fast
    // path still refuses the section; the rebuilt contract must nonetheless keep stamp
    // digests aligned so a future gate change cannot drift, and fallback stays clean today.
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-console-fallback");
    let library_source = write_console_library_home(fixture.as_ref());
    let entry = write_console_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let digests = geolib_counter_freshness_digests(&config);
    assert!(!digests.is_empty());
    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(
        &library_source,
        with_mir_section_digests(&source, &payload, &digests),
    )
    .expect("write stamped console counter.fab");

    let stamped = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "imported console params keep the host fast path closed for print libraries"
    );
    assert_eq!(
        stamped, fresh,
        "fallback must still lower a stamped console library identically"
    );
}

const REMAP_LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

class Scratch {
    let int bias
}

union InternalStep {
    Ready {
        int offset
    },
    Done
}

@ public
class Counter {
    mut int total

    fn bump(int by) → int {
        let Scratch s ← Scratch { bias = 1 }
        self.total ← self.total + by + s.bias
        return self.total
    }
}

@ public
enum Grade {
    low,
    high
}

@ public
union Reading {
    Empty,
    Measured {
        int value
        string tag
    }
}

@ public
fn seed() → Counter {
    return Counter { total = 40 }
}

@ public
fn sample(int raw) → Reading {
    let InternalStep step ← variant InternalStep.Ready { offset = 2 }
    match step {
        case InternalStep.Ready let offset {
            return variant Reading.Measured { value = raw + offset, tag = "ok" }
        }
        case InternalStep.Done {
            return variant Reading.Empty
        }
    }
}

@ public
fn summarize(Reading r) → int {
    match r {
        case Reading.Measured let value, tag {
            if tag ≡ "ok" {
                return value
            }
            return 0
        }
        case Reading.Empty {
            return -1
        }
    }
}
"#;

const REMAP_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

class LocalBox {
    let int weight
}

enum LocalTier {
    small,
    large
}

union LocalEvent {
    Quiet,
    Ping {
        int delta
    }
}

fn describe_local(LocalEvent ev) → int {
    match ev {
        case LocalEvent.Ping let delta {
            return delta
        }
        case LocalEvent.Quiet {
            return 0
        }
    }
}

main {
    let LocalBox boxed ← LocalBox { weight = 5 }
    let LocalTier tier ← LocalTier.large
    let LocalEvent ev ← variant LocalEvent.Ping { delta = boxed.weight }
    let counter.Counter seeded ← counter.seed()
    let int bumped ← seeded.bump(describe_local(ev))
    let counter.Reading reading ← counter.sample(bumped)
    let counter.Grade grade ← counter.Grade.high
    match reading {
        case counter.Reading.Measured let value, tag {
            print tag
            print value
        }
        case counter.Reading.Empty {
            print 0
        }
    }
    print counter.summarize(reading)
    switch tier {
        case LocalTier.large {
            switch grade {
                case counter.Grade.high {
                    print 1
                }
                case counter.Grade.low {
                    print 2
                }
            }
        }
        case LocalTier.small {
            print 3
        }
    }
}
"#;

fn write_remap_fixture(dir: &Path) -> (PathBuf, PathBuf) {
    let library = dir.join("libhome").join("geolib");
    let lib_src = library.join("src");
    fs::create_dir_all(&lib_src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let library_source = lib_src.join("counter.fab");
    fs::write(&library_source, REMAP_LIBRARY_SOURCE).expect("write remap counter.fab");

    let package_root = dir.join("pkg");
    let pkg_src = package_root.join("src");
    fs::create_dir_all(&pkg_src).expect("create entry src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-remap-entry"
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
    .expect("write entry faber.toml");
    let entry = pkg_src.join("main.fab");
    fs::write(&entry, REMAP_MAIN_SOURCE).expect("write remap main.fab");
    (library_source, entry)
}

fn def_by_display_name(validation: &radix_mir::MirValidationContext<'_>, name: &str) -> DefId {
    validation
        .display_names
        .iter()
        .find_map(|(def, label)| (label == name).then_some(*def))
        .unwrap_or_else(|| {
            panic!(
                "missing display name `{name}` in {:?}",
                validation.display_names
            )
        })
}

fn resolved_field_order(
    interner: &radix_module::lexer::Interner,
    order: &[radix_module::lexer::Symbol],
) -> Vec<String> {
    order
        .iter()
        .map(|sym| interner.resolve(*sym).to_owned())
        .collect()
}

#[test]
fn package_mir_library_remaps_nominals_variants_and_symbols_on_cache_hit() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-remap");
    let (library_source, entry) = write_remap_fixture(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    // Lower the library standalone to record its pre-remap DefIds and encode the cached payload.
    let (payload, standalone_defs) = with_interpreted_lowered_package_mir(
        &config,
        &library_source,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let payload = encode_arena_document(lowered.validated.program(), validation)
                .expect("encode remap library MIR");
            let defs = (
                def_by_display_name(validation, "Counter"),
                def_by_display_name(validation, "Scratch"),
                def_by_display_name(validation, "Reading.Measured"),
                def_by_display_name(validation, "InternalStep.Ready"),
            );
            (payload, defs)
        },
    )
    .unwrap_or_else(|diagnostics| panic!("standalone library must lower: {diagnostics:?}"));
    let _ = crate::mir::lower::take_mir_section_cache_hits();

    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped remap counter.fab");

    let cached = with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let interner = &lowered.interner;

            // Every entry-local, library-exported, and library-private nominal and variant must
            // land on distinct DefIds in the merged validation context.
            let local_box = def_by_display_name(validation, "LocalBox");
            let counter = def_by_display_name(validation, "Counter");
            let scratch = def_by_display_name(validation, "Scratch");
            let local_ping = def_by_display_name(validation, "LocalEvent.Ping");
            let reading_measured = def_by_display_name(validation, "Reading.Measured");
            let reading_empty = def_by_display_name(validation, "Reading.Empty");
            let internal_ready = def_by_display_name(validation, "InternalStep.Ready");

            let distinct: std::collections::HashSet<DefId> = [
                local_box,
                counter,
                scratch,
                local_ping,
                reading_measured,
                reading_empty,
                internal_ready,
            ]
            .into_iter()
            .collect();
            assert_eq!(
                distinct.len(),
                7,
                "remapped library nominals/variants must not collide with entry-local or sibling defs"
            );

            // Prove non-identity remapping actually occurred for both nominal structs and variants.
            let (standalone_counter, standalone_scratch, standalone_measured, standalone_ready) =
                standalone_defs;
            assert!(
                counter != standalone_counter || scratch != standalone_scratch,
                "at least one cached library nominal must remap away from its standalone DefId"
            );
            assert!(
                reading_measured != standalone_measured || internal_ready != standalone_ready,
                "at least one cached library variant must remap away from its standalone DefId"
            );

            // Verify struct field symbols were remapped into the merged entry interner.
            assert_eq!(
                resolved_field_order(
                    interner,
                    validation
                        .struct_field_order
                        .get(&local_box)
                        .expect("LocalBox field order")
                ),
                vec!["weight"]
            );
            assert_eq!(
                resolved_field_order(
                    interner,
                    validation
                        .struct_field_order
                        .get(&counter)
                        .expect("Counter field order")
                ),
                vec!["total"]
            );
            assert_eq!(
                resolved_field_order(
                    interner,
                    validation
                        .struct_field_order
                        .get(&scratch)
                        .expect("Scratch field order")
                ),
                vec!["bias"]
            );

            // Verify variant parent links and payload field symbols in the merged entry arenas.
            let reading_enum = *validation
                .variant_parents
                .get(&reading_measured)
                .expect("Reading.Measured parent enum");
            assert_eq!(
                validation.variant_parents.get(&reading_empty),
                Some(&reading_enum),
                "Reading.Empty and Reading.Measured must share one remapped parent enum"
            );
            let reading_variants = validation
                .enum_variants
                .get(&reading_enum)
                .expect("Reading enum_variants");
            assert!(reading_variants.contains(&reading_empty));
            assert!(reading_variants.contains(&reading_measured));
            assert_eq!(
                resolved_field_order(
                    interner,
                    validation
                        .variant_field_order
                        .get(&reading_measured)
                        .expect("Reading.Measured payload field order")
                ),
                vec!["value", "tag"]
            );
            assert_eq!(
                resolved_field_order(
                    interner,
                    validation
                        .variant_field_order
                        .get(&internal_ready)
                        .expect("InternalStep.Ready payload field order")
                ),
                vec!["offset"]
            );
            let local_event_enum = *validation
                .variant_parents
                .get(&local_ping)
                .expect("LocalEvent.Ping parent enum");
            assert_ne!(
                local_event_enum, reading_enum,
                "entry-local union must keep a distinct parent enum from cached library union"
            );
            assert_ne!(
                validation.variant_parents.get(&internal_ready),
                Some(&local_event_enum),
                "private library union must not collide with entry-local union"
            );

            encode_arena_document(lowered.validated.program(), validation)
                .expect("encode merged remap package MIR")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("cached remap package must lower: {diagnostics:?}"));

    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        1,
        "stamped remap library must be served from its +++ sexp mir section"
    );
    assert_eq!(
        cached, fresh,
        "cached remap library must produce merged MIR identical to fresh HIR → MIR lowering"
    );
}

#[test]
fn package_mir_library_falls_back_on_policy_mismatch_stamp() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-policy-mismatch");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let payload = library_arena_document(&config, &library_source);
    let source = fs::read_to_string(&library_source).expect("read counter.fab");
    let split = split_frontmatter(&source).expect("split library frontmatter");
    let body = body_after_hir_splice(&source, &split);
    let mismatched_policy = PortableMirLoweringPolicy {
        infer_kernel_helpers: false,
        ..mir_policy()
    };
    let stamp = portable_mir_freshness_stamp(&body, &[], &mismatched_policy);
    fs::write(
        &library_source,
        format!("{source}\n+++ sexp mir sha256:{stamp}\n{payload}\n"),
    )
    .expect("write policy-mismatched counter.fab");

    let fallback = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a section stamped for a different lowering policy must fall back"
    );
    assert_eq!(
        fallback, fresh,
        "policy-mismatch fallback must match fresh HIR → MIR lowering"
    );
}

const BASE_DEP_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
class BaseUnit {
    let int factor
}
"#;

const DEP_COUNTER_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:base" base

@ public
fn scale(base.BaseUnit unit, int n) → int {
    return unit.factor * n
}
"#;

const DEP_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:base" base
import from "geolib:counter" counter

main {
    let base.BaseUnit u ← base.BaseUnit { factor = 3 }
    print counter.scale(u, 7)
}
"#;

/// Lower a single library module via `lower_analyzed_unit` (without linking its dependencies
/// into a standalone package) and encode the schema-4 arena document a section writer caches.
fn library_unit_arena_document(config: &Config, module_spec: &str) -> String {
    let home = config
        .library_home
        .as_ref()
        .expect("fixture configures a library home");
    let resolver = LibraryResolver::new(home.clone());
    let import = LibraryImportBinding {
        binding: "counter".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver
            .resolve(module_spec)
            .expect("resolve library module")
            .expect("library module exists"),
    };
    let mut cache = LibraryInterfaceCache::with_config(config)
        .with_locale_loader(crate::test_support::test_locale_pack);
    let analysis = library_cached_analysis(&import, &resolver, &mut cache)
        .expect("analyze library module for unit MIR");
    let lowered = lower_analyzed_unit(
        analysis.application_view(),
        radix_mir_lower::lower::MirLoweringOptions {
            kernel_lowering: radix_mir_lower::lower::KernelLowering::Host,
            infer_kernel_helpers: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|errors| panic!("library unit must lower: {errors:?}"));
    encode_arena_document(lowered.validated.program(), lowered.validated.validation())
        .expect("encode library unit MIR")
}

#[test]
fn package_mir_library_falls_back_when_imported_library_interface_changes() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-dep-stale");
    let library = fixture.join("libhome").join("geolib");
    let lib_src = library.join("src");
    fs::create_dir_all(&lib_src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let base_source = lib_src.join("base.fab");
    let counter_source = lib_src.join("counter.fab");
    fs::write(&base_source, BASE_DEP_SOURCE).expect("write base.fab");
    fs::write(&counter_source, DEP_COUNTER_SOURCE).expect("write counter.fab");

    let pkg_root = fixture.join("pkg");
    let pkg_src = pkg_root.join("src");
    fs::create_dir_all(&pkg_src).expect("create pkg src");
    fs::write(
        pkg_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-dep-entry"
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
    let entry = pkg_src.join("main.fab");
    fs::write(&entry, DEP_MAIN_SOURCE).expect("write main.fab");

    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    let fresh_before = merged_mir_document(&config, &entry);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    // Stamp geolib:counter against geolib:base's current interface digest.
    let digests = geolib_counter_freshness_digests(&config);
    assert!(
        !digests.is_empty(),
        "importing geolib:base must contribute an interface digest to geolib:counter"
    );
    let payload = library_unit_arena_document(&config, "geolib:counter");
    let counter_text = fs::read_to_string(&counter_source).expect("read counter.fab");
    fs::write(
        &counter_source,
        with_mir_section_digests(&counter_text, &payload, &digests),
    )
    .expect("write stamped counter.fab");

    let cached = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        1,
        "freshly stamped library with imported-interface digests must hit the cache"
    );
    assert_eq!(
        cached, fresh_before,
        "cache hit with imported-interface digests must match fresh lowering"
    );

    // Change geolib:base's exported interface without restamping geolib:counter.
    let updated_base = r#"+++
locale = "en"
+++

@ public
class BaseUnit {
    let int factor
}

@ public
fn extra() → int {
    return 1
}
"#;
    fs::write(&base_source, updated_base).expect("update base.fab");

    let stale_fallback = merged_mir_document(&config, &entry);
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "changing an imported library's interface must invalidate the cached MIR stamp"
    );

    fs::write(&counter_source, &counter_text).expect("restore unstamped counter.fab");
    let fresh_after = merged_mir_document(&config, &entry);
    assert_eq!(
        stale_fallback, fresh_after,
        "dependency-stale fallback must match fresh lowering"
    );
}

const EDGE_POLICY_LIBRARY_SOURCE: &str = r#"+++
locale = "en"
+++

@ public
class ZeroGhost {
    fn remap(vector<int, size 1> coord) → vector<int, size 1> {
        return [0] ↦ vector<int, size 1>
    }
    fn transform(vector<int, size 1> coord, f32 value) → f32 {
        return -value
    }
}

@ public
fn sample_custom(tf32[3] source) → list<f32> {
    return source.shift([1]).edge<via ZeroGhost>().flatten()
}
"#;

const EDGE_POLICY_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    let tf32[3] source ← [1.0, 2.0, 3.0] ↦ tf32[3]
    print counter.sample_custom(source)
}
"#;

#[test]
fn package_mir_library_ignores_section_for_tensor_edge_policy_provider() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-edge-policy");
    let library = fixture.join("libhome").join("geolib");
    let lib_src = library.join("src");
    fs::create_dir_all(&lib_src).expect("create geolib src");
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

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    let library_source = lib_src.join("counter.fab");
    fs::write(&library_source, EDGE_POLICY_LIBRARY_SOURCE).expect("write edge-policy counter.fab");

    let pkg_root = fixture.join("pkg");
    let pkg_src = pkg_root.join("src");
    fs::create_dir_all(&pkg_src).expect("create pkg src");
    fs::write(
        pkg_root.join("faber.toml"),
        r#"
[package]
name = "mir-section-edge-policy-entry"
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
    let entry = pkg_src.join("main.fab");
    fs::write(&entry, EDGE_POLICY_MAIN_SOURCE).expect("write main.fab");

    let config = Config::default()
        .with_library_home(fixture.join("libhome"))
        .with_host_kernels();

    // Confirm only `provider_impls` distinguishes this fixture from a plain host library so the
    // regression test proves the `provider_impls.is_empty()` gate rather than another clause.
    {
        let resolver = LibraryResolver::new(fixture.join("libhome"));
        let import = LibraryImportBinding {
            binding: "counter".to_owned(),
            selective: false,
            visibility: radix_module::syntax::Visibility::Private,
            import_span: radix_module::lexer::Span::default(),
            module: resolver
                .resolve("geolib:counter")
                .expect("resolve geolib:counter")
                .expect("geolib:counter exists"),
        };
        let mut cache = LibraryInterfaceCache::with_config(&config)
            .with_locale_loader(crate::test_support::test_locale_pack);
        let analysis = library_cached_analysis(&import, &resolver, &mut cache)
            .expect("analyze edge-policy library");
        assert!(analysis.kernel_requirements.kernels.is_empty());
        assert!(analysis.kernel_eligibility.eligible_helpers().is_empty());
        assert!(
            !analysis.tensor_edge_policies.provider_impls.is_empty(),
            "edge-policy fixture must populate tensor_edge_policies.provider_impls"
        );
    }

    let (fresh, fresh_providers) = with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let doc =
                encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                    .expect("encode fresh edge-policy MIR");
            (doc, lowered.tensor_edge_policy_metadata.providers.len())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("fresh edge-policy package must lower: {diagnostics:?}"));
    assert!(
        fresh_providers > 0,
        "fixture must populate tensor_edge_policy_metadata.providers"
    );
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);

    let payload = library_unit_arena_document(&config, "geolib:counter");
    let source = fs::read_to_string(&library_source).expect("read edge-policy counter.fab");
    fs::write(&library_source, with_mir_section(&source, &payload))
        .expect("write stamped edge-policy counter.fab");

    let (stamped, stamped_providers) = with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let doc =
                encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                    .expect("encode stamped edge-policy MIR");
            (doc, lowered.tensor_edge_policy_metadata.providers.len())
        },
    )
    .unwrap_or_else(|diagnostics| {
        panic!("stamped edge-policy package must lower: {diagnostics:?}")
    });

    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "a library with tensor edge policy providers must bypass the arena section so providers are not dropped"
    );
    assert_eq!(
        stamped_providers, fresh_providers,
        "fallback must preserve tensor_edge_policy_metadata.providers"
    );
    assert_eq!(
        stamped, fresh,
        "fallback must match fresh lowering for tensor edge policy libraries"
    );
}
