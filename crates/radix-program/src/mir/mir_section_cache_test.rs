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
    mut signed total

    fn bump(signed by) → signed {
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
fn classify(signed total) → Grade {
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
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    guard
}

/// The lower-package route's cached-section freshness policy for this fixture.
fn mir_policy() -> PortableMirLoweringPolicy {
    PortableMirLoweringPolicy {
        schema_version: ARENA_SCHEMA_VERSION,
        device_kernels: false,
        infer_kernel_helpers: true,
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
fn package_mir_library_reuses_section_under_device_lowering() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("mir-section-device");
    let library_source = write_library_home(fixture.as_ref());
    let entry = write_entry_package(fixture.as_ref());
    // Plain-host library units carry no device metadata, monomorphizations, or
    // tensor-edge-policy sidecars and lower identically under host and device lowering,
    // so a stamped section serves device builds cleanly too.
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
        1,
        "device lowering must reuse the canonical plain-host library MIR section"
    );
    assert_eq!(
        device, fresh,
        "device lowering must produce identical MIR from the cached section"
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
fn wrap(signed n) → Box<signed> {
    return Box { value = n }
}
"#;

const GENERIC_MAIN_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:counter" counter

main {
    let counter.Box<signed> boxed ← counter.wrap(7)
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
    mut signed total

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
fn announce(signed n) → signed {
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
    let signed bias
}

union InternalStep {
    Ready {
        signed offset
    },
    Done
}

@ public
class Counter {
    mut signed total

    fn bump(signed by) → signed {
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
        signed value
        string tag
    }
}

@ public
fn seed() → Counter {
    return Counter { total = 40 }
}

@ public
fn sample(signed raw) → Reading {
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
fn summarize(Reading r) → signed {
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
    let signed weight
}

enum LocalTier {
    small,
    large
}

union LocalEvent {
    Quiet,
    Ping {
        signed delta
    }
}

fn describe_local(LocalEvent ev) → signed {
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
    let signed bumped ← seeded.bump(describe_local(ev))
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
    let signed factor
}
"#;

const DEP_COUNTER_SOURCE: &str = r#"+++
locale = "en"
+++

import from "geolib:base" base

@ public
fn scale(base.BaseUnit unit, signed n) → signed {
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
    let signed factor
}

@ public
fn extra() → signed {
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
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {
        return [0] ↦ vector<signed, size 1>
    }
    fn transform(vector<signed, size 1> coord, f32 value) → f32 {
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

fn open_host_mir_cache(store_root: &Path) -> crate::ir_cache::HostMirCache {
    let store = crate::ir_cache::GenerationStore::new(store_root);
    let managed = crate::ir_cache::ManagedCache::new(
        store,
        crate::ir_cache::CacheControlMode::Enabled,
        crate::ir_cache::StorageBudget::default(),
        crate::ir_cache::StoreFaultPolicy::FailOpen,
    );
    crate::ir_cache::HostMirCache::new(managed)
}

fn host_mir_cache_ctx<'a>(
    cache: &'a crate::ir_cache::HostMirCache,
    package_root: &Path,
) -> crate::ir_cache::HostMirCacheContext<'a> {
    crate::ir_cache::HostMirCacheContext {
        cache,
        package: crate::ir_cache::PackageInstanceId::new("local-mir-fixture", "1.0.0", "root")
            .expect("package id"),
        package_root: package_root.to_path_buf(),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: "commit-test-357".to_owned(),
        edition: "balbus".to_owned(),
        profile_id: crate::ir_cache::HOST_MIR_PROFILE_PLAIN_HOST.to_owned(),
        air_lanes_as_host: false,
    }
}

fn write_local_pkg_manifest(pkg_root: &Path) {
    fs::create_dir_all(pkg_root.join("src")).expect("create pkg src");
    fs::write(
        pkg_root.join("faber.toml"),
        r#"
[package]
name = "local-mir-fixture"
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

fn merged_local_mir_document(
    config: &Config,
    entry: &Path,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
) -> String {
    crate::mir::driver::with_interpreted_lowered_package_mir_and_host_mir_cache(
        config,
        entry,
        &crate::test_support::test_mir_seams(),
        host_mir_cache,
        |lowered| {
            encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                .expect("encode merged local package MIR")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("local package must lower: {diagnostics:?}"))
}

#[test]
fn local_plain_host_mir_cache_hits_on_repeat_and_bypasses_lowering() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-hit");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);
    let helper_source = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed a
    let signed b
}

@ public
fn sum_pair(Pair p) → signed {
    return p.a + p.b
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    let helper.Pair p ← helper.Pair { a = 20, b = 22 }
    print helper.sum_pair(p)
}
"#;
    fs::write(pkg_root.join("src").join("helper.fab"), helper_source).expect("write helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_mir_section_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    // Cold run lowers once and populates the v1 IR cache store.
    let first = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);
    assert_eq!(first, fresh, "cold cached run must match uncached lowering");

    // Repeated run hits and completely bypasses MIR lowering without inflating section hits.
    let second = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "local host MIR hits must not increment precompiled Norma section cache hits"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        1,
        "eligible repeated local unit must hit host MIR cache"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_lowering_calls(),
        0,
        "cache hit must bypass MIR lowering completely"
    );
    assert_eq!(
        second, fresh,
        "reused local MIR must match fresh HIR → MIR lowering byte-for-byte"
    );
}

#[test]
fn local_plain_host_mir_cache_stamps_canonical_guarded_range_loop() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-guard");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);
    let helper_source = r#"+++
locale = "en"
+++

@ public
fn sum_range(signed limit) → signed {
    mut signed acc ← 0
    for range 0…limit let i {
        acc ← acc + i
    }
    return acc
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.sum_range(5)
}
"#;
    fs::write(pkg_root.join("src").join("helper.fab"), helper_source).expect("write helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let first = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);
    let decoded = decode_self_contained(&first).expect("decode cached MIR");
    assert!(
        radix_mir::dump::dump_program(decoded.program()).contains("9223372036854775807"),
        "cached canonical MIR must guard default i64 range edges"
    );

    let repeat = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 1);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 0);
    assert_eq!(repeat, first);
}

#[test]
fn local_plain_host_mir_cache_misses_on_imported_nominal_layout_mutations() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-layout");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let dep_path = pkg_root.join("src").join("dep.fab");
    let helper_path = pkg_root.join("src").join("helper.fab");
    let entry = pkg_root.join("src").join("main.fab");

    let dep_v1 = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed left
    let signed right
}
"#;
    let helper_source = r#"+++
locale = "en"
+++

import from "./dep" dep

@ public
fn take_left(dep.Pair p) → signed {
    return p.left
}
"#;
    let main_v1 = r#"+++
locale = "en"
+++

import from "./dep" dep
import from "./helper" helper

main {
    let dep.Pair p ← dep.Pair { left = 3, right = 4 }
    print helper.take_left(p)
}
"#;
    fs::write(&dep_path, dep_v1).expect("write dep.fab");
    fs::write(&helper_path, helper_source).expect("write helper.fab");
    fs::write(&entry, main_v1).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    // Cold run lowers both dep.fab and helper.fab; repeat hits both.
    let _ = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 2);

    let _ = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 2);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 0);

    // Mutation 1: add a field to imported struct dep.Pair (helper.fab source is unchanged).
    let dep_added = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed left
    let signed right
    let signed extra
}
"#;
    let main_added = r#"+++
locale = "en"
+++

import from "./dep" dep
import from "./helper" helper

main {
    let dep.Pair p ← dep.Pair { left = 3, right = 4, extra = 5 }
    print helper.take_left(p)
}
"#;
    fs::write(&dep_path, dep_added).expect("add field to dep.fab");
    fs::write(&entry, main_added).expect("update main.fab");
    let added_fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    let added_cached = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "adding a field to an imported struct must invalidate helper.fab"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 2);
    assert_eq!(added_cached, added_fresh);

    // Mutation 2: reorder fields of dep.Pair.
    let dep_reordered = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed right
    let signed left
    let signed extra
}
"#;
    fs::write(&dep_path, dep_reordered).expect("reorder fields in dep.fab");
    let reordered_fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    let reordered_cached = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "reordering fields of an imported struct must invalidate helper.fab"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 2);
    assert_eq!(reordered_cached, reordered_fresh);

    // Mutation 3: change a field type on dep.Pair.
    let dep_retyped = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed right
    let signed left
    let float extra
}
"#;
    let main_retyped = r#"+++
locale = "en"
+++

import from "./dep" dep
import from "./helper" helper

main {
    let dep.Pair p ← dep.Pair { left = 3, right = 4, extra = 5.0 }
    print helper.take_left(p)
}
"#;
    fs::write(&dep_path, dep_retyped).expect("change field type in dep.fab");
    fs::write(&entry, main_retyped).expect("update main.fab for float field");
    let retyped_fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    let retyped_cached = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "changing a field type on an imported struct must invalidate helper.fab"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 2);
    assert_eq!(retyped_cached, retyped_fresh);
}

#[test]
fn local_plain_host_mir_cache_misses_on_source_body_mutation_and_corrupt_blob() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-source-corrupt");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let helper_path = pkg_root.join("src").join("helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    let helper_v1 = r#"+++
locale = "en"
+++

@ public
fn bump(signed x) → signed {
    return x + 1
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.bump(41)
}
"#;
    fs::write(&helper_path, helper_v1).expect("write helper.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let fresh_v1 = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);

    // Corrupt every stored blob on disk with a truncated malformed schema-4 payload.
    let pinned = cache
        .managed_cache()
        .store()
        .open_pinned_generation()
        .expect("open pinned generation")
        .expect("expected pinned generation");
    assert_eq!(pinned.manifest().artifacts.len(), 1);
    let blob_path = cache
        .managed_cache()
        .store()
        .blobs()
        .blob_path(&pinned.manifest().artifacts[0].payload_digest.sha256)
        .expect("blob path");
    drop(pinned);
    fs::write(&blob_path, b"(mir (schema 4) (program (truncated").expect("corrupt cached blob");

    // Corrupt blob must be rejected before use and fall back cleanly to fresh lowering.
    let recovered = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "corrupt cached MIR blob must fail closed"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);
    assert_eq!(recovered, fresh_v1);

    // Subsequent run hits the healthy replacement blob.
    let hit_after_recover = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 1);
    assert_eq!(crate::mir::lower::take_mir_section_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 0);
    assert_eq!(hit_after_recover, fresh_v1);

    // Mutate source body of helper.fab -> must miss and recompute.
    fs::write(&helper_path, helper_v1.replace("x + 1", "x + 2")).expect("edit helper.fab");
    let fresh_v2 = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    let cached_v2 = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "source body mutation must invalidate local host MIR cache"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);
    assert_eq!(cached_v2, fresh_v2);
}

#[test]
fn local_plain_host_mir_cache_stays_cold_for_generics_and_device_units() {
    let _serial = serialized();

    let cases: [(&str, &str, &str, Config); 3] = [
        (
            "local-host-mir-cold-generic-fn",
            r#"+++
locale = "en"
+++

@ public
fn identity<T>(T value) → T {
    return value
}
"#,
            r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.identity(7)
}
"#,
            Config::default().with_host_kernels(),
        ),
        (
            "local-host-mir-cold-generic-method",
            r#"+++
locale = "en"
+++

@ public
class Holder {
    mut signed total

    fn pick<U>(U u) → U {
        return u
    }
}

@ public
fn seed() → Holder {
    return Holder { total = 0 }
}
"#,
            r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    let helper.Holder held ← helper.seed()
    print held.pick(7)
}
"#,
            Config::default().with_host_kernels(),
        ),
        (
            "local-host-mir-cold-nucleum-kernel",
            r#"+++
locale = "en"
+++

@ public
@ kernel
fn kernel_add(f32 a, f32 b) → f32 {
    return a + b
}
"#,
            r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.kernel_add(2.0, 3.0)
}
"#,
            Config::default().with_host_kernels(),
        ),
    ];

    for (label, helper_source, main_source, config) in cases {
        let fixture = crate::test_support::test_temp_dir(label);
        let pkg_root = fixture.join("pkg");
        let cache_root = fixture.join("cache");
        write_local_pkg_manifest(&pkg_root);
        fs::write(pkg_root.join("src").join("helper.fab"), helper_source)
            .expect("write helper.fab");
        let entry = pkg_root.join("src").join("main.fab");
        fs::write(&entry, main_source).expect("write main.fab");

        let fresh = merged_local_mir_document(&config, &entry, None);
        let _ = crate::mir::lower::take_mir_section_cache_hits();
        let _ = crate::mir::lower::take_local_host_mir_cache_hits();
        let _ = crate::mir::lower::take_local_host_mir_lowering_calls();

        let cache = open_host_mir_cache(&cache_root);
        let ctx = host_mir_cache_ctx(&cache, &pkg_root);

        let first = merged_local_mir_document(&config, &entry, Some(&ctx));
        assert_eq!(
            crate::mir::lower::take_local_host_mir_cache_hits(),
            0,
            "{label}: first run must stay cold"
        );
        assert_eq!(
            crate::mir::lower::take_local_host_mir_lowering_calls(),
            1,
            "{label}: first run must lower from HIR"
        );
        assert_eq!(first, fresh, "{label}: first run must match fresh MIR");

        let second = merged_local_mir_document(&config, &entry, Some(&ctx));
        assert_eq!(
            crate::mir::lower::take_local_host_mir_cache_hits(),
            0,
            "{label}: repeat run must stay cold (ineligible unit)"
        );
        assert_eq!(
            crate::mir::lower::take_local_host_mir_lowering_calls(),
            1,
            "{label}: repeat run must still lower from HIR"
        );
        assert_eq!(second, fresh, "{label}: repeat run must match fresh MIR");
    }
}

#[test]
fn local_plain_host_mir_cache_reuses_entries_under_device_lowering() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-device-reuse");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);
    fs::write(
        pkg_root.join("src").join("helper.fab"),
        r#"+++
locale = "en"
+++

@ public
fn add_one(signed x) → signed {
    return x + 1
}
"#,
    )
    .expect("write helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.add_one(4)
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_mir_section_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let first = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);
    assert_eq!(first, fresh);

    let second = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        1,
        "plain-host unit must reuse cached MIR under default device lowering"
    );
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 0);
    assert_eq!(second, fresh);
}

#[test]
fn local_host_mir_diamond_colliding_ids_and_closures_match_fresh() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-diamond-closures");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let shared_path = pkg_root.join("src").join("shared.fab");
    let left_path = pkg_root.join("src").join("left.fab");
    let right_path = pkg_root.join("src").join("right.fab");
    let entry = pkg_root.join("src").join("main.fab");

    let shared_v1 = r#"+++
locale = "en"
+++

@ public
class Item {
    let signed base
}

@ public
fn score(Item item) → signed {
    return item.base * 2
}
"#;
    // Intentionally identical local struct, enum, function, and closure structure in both
    // siblings so their unit-local numeric IDs collide before relocation.
    let left_source = r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
class Box {
    let signed value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((signed) capture → signed f, signed x) → signed {
    return f(x)
}

@ public
fn compute(Box b) → signed {
    let signed bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (signed n) capture → signed ∴ n + bias, 3)
}

@ public
fn label(Tag t) → signed {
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
    let signed value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((signed) capture → signed f, signed x) → signed {
    return f(x)
}

@ public
fn compute(Box b) → signed {
    let signed bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (signed n) capture → signed ∴ n + bias + 100, 5)
}

@ public
fn label(Tag t) → signed {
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

main {
    let signed a ← left.compute(left.Box { value = 4 })
    let signed b ← right.compute(right.Box { value = 6 })
    print a + b + left.label(left.Tag.high) + right.label(right.Tag.low)
}
"#;

    fs::write(&shared_path, shared_v1).expect("write shared.fab");
    fs::write(&left_path, left_source).expect("write left.fab");
    fs::write(&right_path, right_source).expect("write right.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let fresh_v1 = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_mir_section_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();

    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    // Cold run lowers shared + left + right (3 sibling units).
    let cold = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 3);
    assert_eq!(cold, fresh_v1);

    // Edit only shared.fab's body -> shared lowers freshly while left + right hit cached MIR.
    let shared_v2 = shared_v1.replace("item.base * 2", "item.base * 3 + 1");
    fs::write(&shared_path, &shared_v2).expect("edit shared.fab body");
    let fresh_v2 = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_mir_section_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();

    let mixed = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_mir_section_cache_hits(),
        0,
        "local host MIR hits must stay separate from precompiled Norma section hits"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        2,
        "unchanged left and right siblings must reuse cached MIR"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_lowering_calls(),
        1,
        "only edited shared.fab must lower freshly"
    );
    assert_eq!(
        mixed, fresh_v2,
        "mixed cached+fresh diamond merge with closures must match fresh lowering"
    );
}

#[test]
fn local_host_mir_rejects_corrupted_callee_and_swapped_function_name_fail_closed() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-corrupt-coherence");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let helper_path = pkg_root.join("src").join("helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    let helper_source = r#"+++
locale = "en"
+++

@ public
fn alpha() → signed {
    return 11
}

@ public
fn beta() → signed {
    return 29
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.alpha() + helper.beta()
}
"#;
    fs::write(&helper_path, helper_source).expect("write helper.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let fresh = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);

    // Grab the published record + valid blob bytes, then tamper with the symbol table
    // (swapping alpha/beta names so the document still decodes as valid schema-4 MIR!) and
    // re-publish under the exact same manifest record digest.
    let pinned = cache
        .managed_cache()
        .store()
        .open_pinned_generation()
        .expect("open pinned")
        .expect("pinned generation");
    let record = pinned.manifest().artifacts[0].clone();
    let original_bytes = match pinned.read_artifact(&record).expect("read blob") {
        crate::ir_cache::BlobReadOutcome::Hit(bytes) => bytes,
        other => panic!("expected blob hit, got {other:?}"),
    };
    drop(pinned);

    let original_text = String::from_utf8(original_bytes).expect("utf8 mir");
    let swapped_text = original_text
        .replace("\"alpha\"", "\"__tmp_swap__\"")
        .replace("\"beta\"", "\"alpha\"")
        .replace("\"__tmp_swap__\"", "\"beta\"");
    assert_ne!(
        swapped_text, original_text,
        "symbol swap must mutate payload"
    );
    assert!(
        crate::ir_cache::validate_self_contained_mir_bytes(swapped_text.as_bytes()).is_ok(),
        "swapped document must still be valid standalone schema-4 MIR"
    );

    let new_digest = match cache
        .managed_cache()
        .publish_blob_bytes(
            swapped_text.as_bytes(),
            crate::ir_cache::PayloadEncoding::Text,
        )
        .expect("publish tampered blob")
    {
        crate::ir_cache::CacheOpOutcome::Completed((digest, _)) => digest,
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
    let tampered_manifest = crate::ir_cache::GenerationManifest::build(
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
            &tampered_manifest,
            crate::ir_cache::MergeConflictPolicy::PreferIncoming,
        )
        .expect("update generation with tampered blob");

    let recovered = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "swapped function name inside cached schema-4 MIR must fail closed"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_lowering_calls(),
        1,
        "corrupted cached MIR must fall back to fresh lowering"
    );
    assert_eq!(
        recovered, fresh,
        "fallback must match fresh lowering exactly"
    );
}

#[test]
fn local_host_mir_rejects_dangling_definition_callee_fail_closed() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-dangling-callee");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let helper_path = pkg_root.join("src").join("helper.fab");
    let entry = pkg_root.join("src").join("main.fab");
    let helper_source = r#"+++
locale = "en"
+++

fn inner(signed x) → signed {
    return x + 1
}

@ public
fn outer(signed x) → signed {
    return inner(x) * 2
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./helper" helper

main {
    print helper.outer(20)
}
"#;
    fs::write(&helper_path, helper_source).expect("write helper.fab");
    fs::write(&entry, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let fresh = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 1);

    // Replace `MirCallee::Function(0)` with a dangling `MirCallee::Definition { source: 999999 }`
    // inside the cached schema-4 blob and re-publish it under the matching digest.
    let pinned = cache
        .managed_cache()
        .store()
        .open_pinned_generation()
        .expect("open pinned")
        .expect("pinned generation");
    let record = pinned.manifest().artifacts[0].clone();
    let original_bytes = match pinned.read_artifact(&record).expect("read blob") {
        crate::ir_cache::BlobReadOutcome::Hit(bytes) => bytes,
        other => panic!("expected blob hit, got {other:?}"),
    };
    drop(pinned);

    // Mutate the lowered `MirCallee::Definition { source }` to a dangling DefId inside the
    // cached schema-4 blob and re-publish it under the matching SHA-256 digest.
    let original_text = String::from_utf8(original_bytes).expect("utf8 mir");
    let def_marker = "(Definition\n";
    let alt_marker = "Definition";
    let source_needle = if original_text.contains(def_marker) || original_text.contains(alt_marker)
    {
        original_text
            .find("Definition")
            .and_then(|start| {
                let tail = &original_text[start..];
                let src_pos = tail.find("(source ")?;
                let end = tail[src_pos..].find(')')?;
                Some(tail[src_pos..=src_pos + end].to_owned())
            })
            .expect("Definition callee must carry (source N)")
    } else {
        panic!("fixture must contain a Definition callee to corrupt");
    };
    let mutated_text = original_text.replacen(&source_needle, "(source 999999)", 1);
    assert_ne!(
        mutated_text, original_text,
        "fixture must contain a direct function call to corrupt"
    );
    let decoded_ok =
        crate::ir_cache::validate_self_contained_mir_bytes(mutated_text.as_bytes()).is_ok();
    assert!(
        decoded_ok,
        "dangling definition callee still decodes in standalone schema-4 validation"
    );

    let new_digest = match cache
        .managed_cache()
        .publish_blob_bytes(
            mutated_text.as_bytes(),
            crate::ir_cache::PayloadEncoding::Text,
        )
        .expect("publish dangling blob")
    {
        crate::ir_cache::CacheOpOutcome::Completed((digest, _)) => digest,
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
    let tampered_manifest = crate::ir_cache::GenerationManifest::build(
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
            &tampered_manifest,
            crate::ir_cache::MergeConflictPolicy::PreferIncoming,
        )
        .expect("update generation with dangling callee");

    let recovered = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(
        crate::mir::lower::take_local_host_mir_cache_hits(),
        0,
        "dangling cross-unit definition callee must fail closed"
    );
    assert_eq!(
        crate::mir::lower::take_local_host_mir_lowering_calls(),
        1,
        "dangling cached MIR must recover via fresh lowering"
    );
    assert_eq!(
        recovered, fresh,
        "fallback must match fresh lowering exactly"
    );
}

#[test]
fn append_shifted_parts_rejects_colliding_closure_environment_id() {
    let mut merged_program = radix_mir::MirProgram {
        functions: Vec::new(),
    };
    let mut merged_envs = vec![radix_mir::MirClosureEnvironment {
        id: radix_mir::MirClosureEnvironmentId(0),
        function: radix_mir::MirFunctionId(0),
        value_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
        environment_local: radix_mir::MirLocalId(0),
        captures: Vec::new(),
    }];
    let mut incoming_program = radix_mir::MirProgram {
        functions: Vec::new(),
    };
    let mut incoming_envs = vec![radix_mir::MirClosureEnvironment {
        id: radix_mir::MirClosureEnvironmentId(0),
        function: radix_mir::MirFunctionId(0),
        value_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
        environment_local: radix_mir::MirLocalId(0),
        captures: Vec::new(),
    }];

    let err = crate::mir::lower::append_shifted_parts(
        &mut merged_program,
        &mut merged_envs,
        &mut incoming_program,
        &mut incoming_envs,
        &[],
        &[],
        Path::new("fixture.fab"),
    )
    .expect_err("colliding closure environment ID must fail closed");
    assert_eq!(
        err[0].issue(),
        Some("package_mir_duplicate_closure_environment")
    );
}

#[test]
fn local_host_mir_key_inputs_hashes_all_selective_bindings_and_avoids_disk_reread() {
    let fixture = crate::test_support::test_temp_dir("local-host-mir-selective-toctou");
    let pkg_root = fixture.join("pkg");
    let cache_root = fixture.join("cache");
    write_local_pkg_manifest(&pkg_root);

    let lib_source = r#"+++
locale = "en"
+++

@ public
fn alpha(signed x) → signed {
    return x + 1
}

@ public
fn beta(signed x) → signed {
    return x + 2
}

@ public
fn gamma(signed x) → signed {
    return x + 3
}
"#;
    let unit_ab = r#"+++
locale = "en"
+++

import from "./lib" let { alpha, beta }

@ public
fn run(signed x) → signed {
    return alpha(x) + beta(x)
}
"#;
    let unit_ba = r#"+++
locale = "en"
+++

import from "./lib" let { beta, alpha }

@ public
fn run(signed x) → signed {
    return alpha(x) + beta(x)
}
"#;
    let unit_ag = r#"+++
locale = "en"
+++

import from "./lib" let { alpha, gamma }

@ public
fn run(signed x) → signed {
    return alpha(x) + gamma(x)
}
"#;
    let main_source = r#"+++
locale = "en"
+++

import from "./unit" unit

main {
    print unit.run(1)
}
"#;
    fs::write(pkg_root.join("src").join("lib.fab"), lib_source).expect("write lib.fab");
    let unit_path = pkg_root.join("src").join("unit.fab");
    let entry_path = pkg_root.join("src").join("main.fab");
    fs::write(&entry_path, main_source).expect("write main.fab");

    let config = Config::default().with_host_kernels();
    let cache = open_host_mir_cache(&cache_root);
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);

    let compute_unit_inputs = |unit_src: &str, overwrite_after_analyze: Option<&str>| {
        fs::write(&unit_path, unit_src).expect("write unit.fab");
        let analyzed = crate::analyze::analyze_package(
            &config,
            &entry_path,
            &crate::test_support::test_mir_seams().analysis,
        )
        .expect("analyze package");
        if let Some(modified) = overwrite_after_analyze {
            fs::write(&unit_path, modified).expect("overwrite unit.fab on disk");
        }
        let node = analyzed
            .nodes
            .values()
            .find(|node| node.path == unit_path)
            .expect("unit node");
        crate::mir::lower::build_local_unit_host_mir_key_inputs_for_test(
            &node.analysis,
            &unit_path,
            false,
            radix_types::KernelLowering::Host,
            false,
            &std::collections::HashMap::new(),
            &ctx,
        )
        .expect("key inputs")
    };

    let ab = compute_unit_inputs(unit_ab, None);
    // Overwriting the file on disk AFTER analysis must not change `source_digest` (no TOCTOU).
    let ab_after_disk_edit =
        compute_unit_inputs(unit_ab, Some("# modified on disk after analysis\n"));
    assert_eq!(
        ab.source_digest, ab_after_disk_edit.source_digest,
        "build_local_unit_host_mir_key_inputs must not re-read unit_path from disk"
    );

    let ba = compute_unit_inputs(unit_ba, None);
    assert_eq!(
        ab.imported_interface_digests, ba.imported_interface_digests,
        "reordering selective import bindings must produce the same canonical import digest"
    );

    let ag = compute_unit_inputs(unit_ag, None);
    assert_ne!(
        ab.imported_interface_digests, ag.imported_interface_digests,
        "changing the second selective import binding must change imported_interface_digests"
    );
    assert!(
        ab.imported_interface_digests
            .keys()
            .any(|key| key.contains("alpha") && key.contains("beta")),
        "key must include all selective bindings, got {:?}",
        ab.imported_interface_digests.keys().collect::<Vec<_>>()
    );
    assert!(
        ag.imported_interface_digests
            .keys()
            .any(|key| key.contains("alpha") && key.contains("gamma")),
        "key must include all selective bindings, got {:?}",
        ag.imported_interface_digests.keys().collect::<Vec<_>>()
    );
}

#[test]
fn local_host_mir_cache_reuses_imported_default_params() {
    let _serial = serialized();
    let fixture = crate::test_support::test_temp_dir("local-host-mir-params");
    let pkg_root = fixture.join("pkg");
    write_local_pkg_manifest(&pkg_root);
    let src = pkg_root.join("src");
    fs::write(src.join("dep.fab"), "+++\nlocale = \"en\"\n+++\n@ public\nfn value(signed x coalesce 42) → signed { return x }\n").unwrap();
    fs::write(src.join("helper.fab"), "+++\nlocale = \"en\"\n+++\nimport from \"./dep\" dep\n@ public\nfn run() → signed { return dep.value() }\n").unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\nimport from \"./helper\" helper\nmain { print helper.run() }\n",
    )
    .unwrap();
    let config = Config::default().with_host_kernels();
    let fresh = merged_local_mir_document(&config, &entry, None);
    let _ = crate::mir::lower::take_local_host_mir_cache_hits();
    let _ = crate::mir::lower::take_local_host_mir_lowering_calls();
    let cache = open_host_mir_cache(&fixture.join("cache"));
    let ctx = host_mir_cache_ctx(&cache, &pkg_root);
    let cold = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(cold, fresh);
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 0);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 2);
    let repeat = merged_local_mir_document(&config, &entry, Some(&ctx));
    assert_eq!(repeat, fresh);
    assert_eq!(crate::mir::lower::take_local_host_mir_cache_hits(), 2);
    assert_eq!(crate::mir::lower::take_local_host_mir_lowering_calls(), 0);
}
