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
