//! Tests for the `[device] device` manifest key (differentiable-GPU campaign
//! S1-5, N1.1): parsing, fail-closed validation, and the precedence fold; and
//! for the `[device] threads` CPU worker count (gpu-reset rule 16.9).

use super::*;
use crate::package::test_support::diagnostic_has_arg;
use radix::module::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId};
use std::ops::Deref;
use std::path::Path;

fn assert_package_issue(diag: &Diagnostic, issue: &str) {
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(
        diagnostic_has_arg(diag, "issue", issue),
        "expected issue `{issue}`, got {diag:?}"
    );
}

struct TestTempDir(tempfile::TempDir);

impl Deref for TestTempDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        self.0.path()
    }
}

#[test]
fn absent_device_key_is_none() {
    let result = manifest_device_choice(None, Path::new("faber.toml")).expect("absent key");
    assert_eq!(result, None);
}

#[test]
fn valid_device_spellings_parse() {
    for (spelling, expected) in [
        ("interpreter", DeviceChoice::Interpreter),
        ("cpu", DeviceChoice::Cpu),
        ("metal", DeviceChoice::Metal),
        ("cuda", DeviceChoice::Cuda),
        ("amd", DeviceChoice::Amd),
    ] {
        let result =
            manifest_device_choice(Some(spelling), Path::new("faber.toml")).expect("parses");
        assert_eq!(result, Some(expected), "spelling {spelling}");
    }
    let err = manifest_device_choice(Some("auto"), Path::new("faber.toml"))
        .expect_err("retired auto must fail closed");
    assert_package_issue(&err, "package_device_unsupported");
    assert!(err.args.contains(&DiagnosticArg::new("device", "auto")));
}

#[test]
fn whitespace_around_spelling_is_tolerated() {
    let result = manifest_device_choice(Some("  metal  "), Path::new("faber.toml"))
        .expect("trimmed spelling");
    assert_eq!(result, Some(DeviceChoice::Metal));
}

#[test]
fn unsupported_device_fails_closed_with_issue() {
    let err = manifest_device_choice(Some("rocm"), Path::new("faber.toml"))
        .expect_err("unsupported value must fail closed");
    assert_package_issue(&err, "package_device_unsupported");
    assert!(err.args.contains(&DiagnosticArg::new("device", "rocm")));
}

fn manifest_with_target_tables(tables: &str) -> FaberManifest {
    toml::from_str(&format!(
        "[package]\nname = \"demo\"\n\n[paths]\nentry = \"main.fab\"\n{tables}"
    ))
    .expect("manifest parses")
}

#[test]
fn routes_parse_and_validate_without_relaxing_other_fields() {
    let valid = manifest_with_target_tables("\n[routes]\nui = \"@owner/pkg\"\n");
    assert_eq!(
        valid.routes.get("ui").map(String::as_str),
        Some("@owner/pkg")
    );
    validate_manifest(&valid, Path::new("faber.toml")).expect("valid routes");
    let invalid = manifest_with_target_tables("\n[routes]\nui = \"not-a-route\"\n");
    assert!(validate_manifest(&invalid, Path::new("faber.toml")).is_err());
    assert!(toml::from_str::<FaberManifest>("[package]\nname = \"demo\"\nunknown = 1\n").is_err());
    assert!(
        toml::from_str::<FaberManifest>("[package]\nname = \"demo\"\n[routes]\nui = 1\n").is_err()
    );
    assert!(toml::from_str::<FaberManifest>("unknown = 1\n[package]\nname = \"demo\"\n").is_err());
}

#[test]
fn shipped_cli_mounted_route_manifest_parses_and_validates() {
    let source = include_str!("../../../../corpus/product/cli-mounted-call-route/faber.toml");
    let manifest: FaberManifest = toml::from_str(source).expect("shipped product manifest parses");
    assert_eq!(
        manifest.routes.get("math").map(String::as_str),
        Some("@demo/math")
    );
    validate_manifest(&manifest, Path::new("faber.toml"))
        .expect("shipped product manifest validates");
}

#[test]
fn validate_manifest_rejects_unknown_target_table() {
    let manifest = manifest_with_target_tables("\n[target.wgsl]\nbindings = \"b.toml\"\n");
    let err = validate_manifest(&manifest, Path::new("faber.toml"))
        .expect_err("an unknown [target.<key>] must fail check/build validation");
    assert_package_issue(&err, "package_target_table_unknown");
}

#[test]
fn validate_manifest_accepts_target_spelling_table() {
    let manifest = manifest_with_target_tables("\n[target.wgsl-text]\nbindings = \"b.toml\"\n");
    validate_manifest(&manifest, Path::new("faber.toml"))
        .expect("a target-spelling table passes validation");
}

// ── `[device] threads` worker count (gpu-reset rule 16.9) ────────────────

fn device_table(body: &str) -> ManifestDevice {
    toml::from_str(body).expect("[device] table parses")
}

#[test]
fn absent_threads_key_is_none() {
    let device = device_table("device = \"cpu\"\n");
    assert_eq!(
        manifest_device_threads(&device, Path::new("faber.toml")).expect("absent key"),
        None
    );
}

#[test]
fn positive_threads_parse_beside_cpu_or_absent_device() {
    for body in ["threads = 4\n", "device = \"cpu\"\nthreads = 4\n"] {
        let count = manifest_device_threads(&device_table(body), Path::new("faber.toml"))
            .expect("a positive count parses")
            .expect("count present");
        assert_eq!(count.get(), 4, "{body}");
    }
}

#[test]
fn invalid_threads_fail_closed_with_issue() {
    for (body, shown) in [
        ("threads = 0\n", "0"),
        ("threads = -2\n", "-2"),
        ("threads = 2.5\n", "2.5"),
        ("threads = \"two\"\n", "\"two\""),
        ("threads = 4294967296\n", "4294967296"),
    ] {
        let err = manifest_device_threads(&device_table(body), Path::new("faber.toml"))
            .expect_err("an invalid count must fail closed");
        assert_package_issue(&err, "package_device_threads_invalid");
        assert!(
            err.args
                .contains(&DiagnosticArg::new("key", "device.threads")),
            "{body}"
        );
        assert!(
            err.args.contains(&DiagnosticArg::new("threads", shown)),
            "{body}"
        );
    }
}

#[test]
fn threads_beside_a_non_cpu_device_fail_closed() {
    for device in ["interpreter", "metal", "cuda", "amd"] {
        let body = format!("device = \"{device}\"\nthreads = 2\n");
        let err = manifest_device_threads(&device_table(&body), Path::new("faber.toml"))
            .expect_err("threads with a non-cpu device must fail closed");
        assert_package_issue(&err, "package_device_threads_requires_cpu");
        assert!(err.args.contains(&DiagnosticArg::new("device", device)));
    }
}

#[cfg(feature = "run")]
#[test]
fn manifest_stream_chunk_bytes_requires_a_positive_u64() {
    let absent = device_table("");
    assert_eq!(
        manifest_device_stream_chunk_bytes(&absent, Path::new("faber.toml"))
            .expect("absent stream size"),
        None
    );
    let valid = device_table("stream_chunk_bytes = 4096\n");
    assert_eq!(
        manifest_device_stream_chunk_bytes(&valid, Path::new("faber.toml"))
            .expect("positive stream size")
            .map(std::num::NonZeroU64::get),
        Some(4096)
    );
    for value in ["0", "-1", "1.5", "\"large\""] {
        let device = device_table(&format!("stream_chunk_bytes = {value}\n"));
        let error = manifest_device_stream_chunk_bytes(&device, Path::new("faber.toml"))
            .expect_err("invalid stream size");
        assert_package_issue(&error, "package_device_stream_chunk_bytes_invalid");
        assert!(
            error
                .args
                .contains(&DiagnosticArg::new("key", "device.stream_chunk_bytes"))
        );
    }
}

#[cfg(feature = "run")]
#[test]
fn stream_chunk_bytes_resolution_cli_overrides_manifest_and_absence_is_off() {
    let configured = threads_package("stream-configured", "stream_chunk_bytes = 4096\n");
    assert_eq!(
        resolve_stream_chunk_bytes(None, &configured)
            .expect("manifest stream size")
            .map(std::num::NonZeroU64::get),
        Some(4096)
    );
    assert_eq!(
        resolve_stream_chunk_bytes(Some(1024), &configured)
            .expect("CLI override")
            .map(std::num::NonZeroU64::get),
        Some(1024)
    );
    let malformed = threads_package("stream-malformed", "stream_chunk_bytes = 0\n");
    assert_eq!(
        resolve_stream_chunk_bytes(Some(2048), &malformed)
            .expect("CLI override bypasses manifest value")
            .map(std::num::NonZeroU64::get),
        Some(2048)
    );
    assert_eq!(
        resolve_stream_chunk_bytes(None, &threads_package("stream-absent", ""))
            .expect("stream off"),
        None
    );
    let zero = resolve_stream_chunk_bytes(Some(0), &configured)
        .expect_err("CLI zero must be rejected before reading the manifest");
    assert_package_issue(&zero, "package_device_stream_chunk_bytes_invalid");
}

#[cfg(feature = "run")]
#[test]
fn validate_manifest_rejects_invalid_stream_chunk_bytes() {
    let manifest = manifest_with_target_tables("\n[device]\nstream_chunk_bytes = 0\n");
    let err = validate_manifest(&manifest, Path::new("faber.toml"))
        .expect_err("zero stream size must fail package validation");
    assert_package_issue(&err, "package_device_stream_chunk_bytes_invalid");
}

#[cfg(feature = "run")]
#[test]
fn validate_manifest_rejects_zero_threads() {
    let manifest = manifest_with_target_tables("\n[device]\nthreads = 0\n");
    let err = validate_manifest(&manifest, Path::new("faber.toml"))
        .expect_err("a zero worker count must fail package validation");
    assert_package_issue(&err, "package_device_threads_invalid");
}

/// A package directory whose manifest carries `device_lines` under `[device]`.
fn threads_package(label: &str, device_lines: &str) -> TestTempDir {
    let dir = TestTempDir(
        tempfile::Builder::new()
            .prefix(&format!("faber-manifest-threads-{label}-"))
            .tempdir()
            .expect("create temp dir"),
    );
    std::fs::write(dir.join("main.fab"), "main {\n}\n").expect("write entry");
    std::fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"threads-precedence\"\nversion = \"0.1.0\"\nedition = \"1\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[device]\n{device_lines}"
        ),
    )
    .expect("write manifest");
    dir
}

#[cfg(feature = "run")]
#[test]
fn cpu_threads_precedence_flag_then_manifest_then_default() {
    let with_key = threads_package("with-key", "threads = 4\n");
    let resolve = |cli, dir: &Path| {
        resolve_cpu_threads(cli, DeviceSelection::Cpu, dir)
            .expect("resolves")
            .map(std::num::NonZeroU32::get)
    };
    assert_eq!(resolve(Some(2), &with_key), Some(2), "the flag wins");
    assert_eq!(resolve(None, &with_key), Some(4), "the manifest applies");
    let without_key = threads_package("without-key", "");
    assert_eq!(resolve(None, &without_key), None, "the device default");
}

// ── `[device] cuda_libdevice` explicit libdevice path ────────────────────

#[test]
fn absent_cuda_libdevice_key_is_none() {
    let device = device_table("device = \"cuda\"\n");
    assert_eq!(
        manifest_device_cuda_libdevice(&device, Path::new("/pkg/faber.toml")).expect("absent key"),
        None
    );
}

#[test]
fn cuda_libdevice_resolves_against_the_manifest_directory() {
    let device = device_table("cuda_libdevice = \"vendor/libdevice.10.bc\"\n");
    assert_eq!(
        manifest_device_cuda_libdevice(&device, Path::new("/pkg/faber.toml"))
            .expect("relative path"),
        Some(std::path::PathBuf::from("/pkg/vendor/libdevice.10.bc"))
    );
    let device = device_table("cuda_libdevice = \"/opt/cuda/libdevice.10.bc\"\n");
    assert_eq!(
        manifest_device_cuda_libdevice(&device, Path::new("/pkg/faber.toml"))
            .expect("absolute path"),
        Some(std::path::PathBuf::from("/opt/cuda/libdevice.10.bc"))
    );
}

#[test]
fn empty_cuda_libdevice_key_fails_closed() {
    let device = device_table("cuda_libdevice = \" \"\n");
    let err = manifest_device_cuda_libdevice(&device, Path::new("/pkg/faber.toml"))
        .expect_err("an empty path is a contradiction");
    assert_package_issue(&err, "package_device_cuda_libdevice_empty");
}

#[test]
fn emitted_host_threads_resolve_flag_then_manifest_then_runtime_default() {
    let with_key = threads_package("emitted-with-key", "threads = 6\n");
    let resolve = |cli, dir: &Path| {
        resolve_emitted_host_threads(cli, dir)
            .expect("resolves")
            .map(std::num::NonZeroU32::get)
    };
    assert_eq!(resolve(Some(3), &with_key), Some(3), "the flag wins");
    assert_eq!(resolve(None, &with_key), Some(6), "the manifest applies");
    let without_key = threads_package("emitted-without-key", "");
    assert_eq!(
        resolve(None, &without_key),
        None,
        "the program default applies"
    );
}

#[cfg(feature = "run")]
#[test]
fn manifest_threads_apply_only_on_the_cpu_device() {
    let dir = threads_package("interpreter", "threads = 4\n");
    for selection in [DeviceSelection::Interpreter, DeviceSelection::Metal] {
        assert_eq!(
            resolve_cpu_threads(None, selection, &dir).expect("resolves"),
            None,
            "{selection:?}"
        );
    }
}

#[cfg(feature = "run")]
#[test]
fn threads_flag_requires_the_cpu_device() {
    let dir = threads_package("flag-reference", "");
    let err = resolve_cpu_threads(Some(2), DeviceSelection::Interpreter, &dir)
        .expect_err("--threads with reference must fail closed");
    assert_package_issue(&err, "E_THREADS_REQUIRES_CPU");
    assert!(
        err.args
            .contains(&DiagnosticArg::new("device", "interpreter"))
    );
}

#[cfg(feature = "run")]
#[test]
fn invalid_manifest_threads_fail_the_cpu_route() {
    let dir = threads_package("invalid", "threads = -1\n");
    let err = resolve_cpu_threads(None, DeviceSelection::Cpu, &dir)
        .expect_err("an invalid manifest count fails the cpu route");
    assert_package_issue(&err, "package_device_threads_invalid");
}

// Width setting for `faber format` in `[format] width`.

/// A package directory whose manifest carries `format_lines` under `[format]`
/// (no `[format]` table at all when `None`).
fn format_package(label: &str, format_lines: Option<&str>) -> TestTempDir {
    let dir = TestTempDir(
        tempfile::Builder::new()
            .prefix(&format!("faber-manifest-format-{label}-"))
            .tempdir()
            .expect("create temp dir"),
    );
    std::fs::write(dir.join("main.fab"), "main {\n}\n").expect("write entry");
    let section = format_lines.map_or_else(String::new, |lines| format!("\n[format]\n{lines}"));
    std::fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"format-width\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n{section}"
        ),
    )
    .expect("write manifest");
    dir
}

fn width(value: u32) -> Option<std::num::NonZeroU32> {
    std::num::NonZeroU32::new(value)
}

#[test]
fn format_width_absent_resolves_to_none() {
    let no_table = format_package("no-table", None);
    assert_eq!(
        resolve_format_width(None, &no_table).expect("resolves"),
        None
    );
    let no_key = format_package("no-key", Some(""));
    assert_eq!(resolve_format_width(None, &no_key).expect("resolves"), None);
    // No manifest at all (a loose file next to nothing) is also no width.
    let loose = TestTempDir(
        tempfile::Builder::new()
            .prefix("faber-format-loose-")
            .tempdir()
            .expect("create loose temp dir"),
    );
    assert_eq!(resolve_format_width(None, &loose).expect("resolves"), None);
}

#[test]
fn format_width_valid_manifest_value_resolves() {
    let dir = format_package("valid", Some("width = 80\n"));
    assert_eq!(
        resolve_format_width(None, &dir).expect("resolves"),
        width(80)
    );
    // A file inside the package finds the same manifest.
    assert_eq!(
        resolve_format_width(None, &dir.join("main.fab")).expect("resolves"),
        width(80)
    );
}

#[test]
fn format_width_flag_wins_over_manifest() {
    let dir = format_package("flag-wins", Some("width = 80\n"));
    assert_eq!(
        resolve_format_width(width(40), &dir).expect("resolves"),
        width(40)
    );
    let without = format_package("flag-only", None);
    assert_eq!(
        resolve_format_width(width(40), &without).expect("resolves"),
        width(40)
    );
}

#[test]
fn format_width_invalid_values_fail_closed() {
    for (label, line) in [
        ("zero", "width = 0\n"),
        ("negative", "width = -3\n"),
        ("float", "width = 80.5\n"),
        ("string", "width = \"wide\"\n"),
        ("huge", "width = 99999999999\n"),
    ] {
        let dir = format_package(label, Some(line));
        let err = resolve_format_width(None, &dir).expect_err(label);
        assert_package_issue(&err, "package_format_width_invalid");
        let manifest = read_manifest(&dir.join("faber.toml")).expect("manifest parses");
        let err = validate_manifest(&manifest, Path::new("faber.toml")).expect_err(label);
        assert_package_issue(&err, "package_format_width_invalid");
    }
}

#[test]
fn format_width_unknown_format_key_fails_closed() {
    let dir = format_package("unknown-key", Some("width = 80\nindent = 4\n"));
    let err = resolve_format_width(None, &dir).expect_err("unknown [format] key");
    assert_package_issue(&err, "invalid_package_manifest");
}

#[test]
fn format_style_resolves_and_flag_wins_over_manifest() {
    use radix::module::driver::FormatStyle;
    let none = format_package("style-none", None);
    assert_eq!(
        resolve_format_style(None, &none).expect("resolves"),
        FormatStyle::Preserve
    );
    let canonical = format_package("style-canonical", Some("style = \"canonical\"\n"));
    assert_eq!(
        resolve_format_style(None, &canonical).expect("resolves"),
        FormatStyle::Canonical
    );
    assert_eq!(
        resolve_format_style(Some(FormatStyle::Compact), &canonical).expect("resolves"),
        FormatStyle::Compact
    );
    let compact = format_package("style-compact", Some("style = \"compact\"\n"));
    assert_eq!(
        resolve_format_style(None, &compact).expect("resolves"),
        FormatStyle::Compact
    );
    let common = format_package("style-common", Some("style = \"common\"\n"));
    assert_eq!(
        resolve_format_style(None, &common).expect("resolves"),
        FormatStyle::Common
    );
    assert_eq!(
        resolve_format_style(Some(FormatStyle::Common), &canonical).expect("resolves"),
        FormatStyle::Common
    );
}

#[test]
fn format_style_invalid_values_fail_closed() {
    for (label, line) in [
        ("unknown", "style = \"pretty\"\n"),
        ("empty", "style = \"\"\n"),
        ("bool", "style = true\n"),
        ("int", "style = 2\n"),
    ] {
        let dir = format_package(&format!("style-bad-{label}"), Some(line));
        let err = resolve_format_style(None, &dir).expect_err(label);
        assert_package_issue(&err, "package_format_style_invalid");
        let manifest = read_manifest(&dir.join("faber.toml")).expect("manifest parses");
        let err = validate_manifest(&manifest, Path::new("faber.toml")).expect_err(label);
        assert_package_issue(&err, "package_format_style_invalid");
    }
}

// ── `--device amd` and `[device] amd_device_libs` ─────────────────────────

#[cfg(feature = "run")]
#[test]
fn amd_choice_converts_to_the_amd_route_selection() {
    use radix::program::mir::DeviceSelection;
    assert_eq!(DeviceChoice::Amd.selection(), DeviceSelection::Amd);
    assert_eq!(
        DeviceSelection::from_spelling("amd"),
        Some(DeviceSelection::Amd)
    );
    assert_eq!(DeviceSelection::Amd.spelling(), "amd");
}

#[test]
fn absent_amd_device_libs_key_is_none() {
    let device = device_table("device = \"amd\"\n");
    assert_eq!(
        manifest_device_amd_device_libs(&device, Path::new("/pkg/faber.toml")).expect("absent key"),
        None
    );
}

#[test]
fn amd_device_libs_resolves_against_the_manifest_directory() {
    let device = device_table("amd_device_libs = \"vendor/bitcode\"\n");
    assert_eq!(
        manifest_device_amd_device_libs(&device, Path::new("/pkg/faber.toml"))
            .expect("relative path"),
        Some(std::path::PathBuf::from("/pkg/vendor/bitcode"))
    );
    let device = device_table("amd_device_libs = \"/opt/rocm/amdgcn/bitcode\"\n");
    assert_eq!(
        manifest_device_amd_device_libs(&device, Path::new("/pkg/faber.toml"))
            .expect("absolute path"),
        Some(std::path::PathBuf::from("/opt/rocm/amdgcn/bitcode"))
    );
}

#[test]
fn empty_amd_device_libs_key_fails_closed() {
    let device = device_table("amd_device_libs = \" \"\n");
    let err = manifest_device_amd_device_libs(&device, Path::new("/pkg/faber.toml"))
        .expect_err("a blank directory must fail closed");
    assert_package_issue(&err, "package_device_amd_device_libs_empty");
    assert!(
        err.args
            .contains(&DiagnosticArg::new("key", "device.amd_device_libs"))
    );
    // Package validation rejects it too, so a bad key never reaches a build.
    let manifest = manifest_with_target_tables("\n[device]\namd_device_libs = \"\"\n");
    validate_manifest(&manifest, Path::new("faber.toml")).expect_err("validation rejects it");
}

#[test]
fn product_wasm_manifest_parses_and_validates_package_relative_source() {
    let dir = TestTempDir(tempfile::tempdir().expect("create wasm manifest temp dir"));
    let manifest_path = dir.join("faber.toml");
    let manifest_text = |source: &str| {
        format!(
            "[package]\nname = \"wasm-product\"\nversion = \"0.1.0\"\nedition = \"1\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\ntarget = \"ts\"\nkind = \"bin\"\n\n[product]\nkind = \"browser-app\"\nemit = \"typescript\"\n\n[product.wasm]\nsource = \"{source}\"\n"
        )
    };
    std::fs::write(&manifest_path, manifest_text("modules")).expect("write manifest");
    let manifest = read_manifest(&manifest_path).expect("read wasm product manifest");
    validate_manifest(&manifest, &manifest_path).expect("relative wasm source validates");
    assert_eq!(manifest.product.unwrap().wasm.unwrap().source, "modules");

    std::fs::write(&manifest_path, manifest_text("../x")).expect("write unsafe manifest");
    let manifest = read_manifest(&manifest_path).expect("read unsafe wasm product manifest");
    let err = validate_manifest(&manifest, &manifest_path)
        .expect_err("traversing wasm source fails validation");
    assert_package_issue(&err, "invalid_product_path");
    assert!(
        err.args
            .iter()
            .any(|arg| { arg.name == "field" && arg.value == "wasm.source" })
    );

    std::fs::write(
        &manifest_path,
        manifest_text("modules").replace(
            "source = \"modules\"",
            "source = \"modules\"\nwat2wasm = true",
        ),
    )
    .expect("write unknown wasm field manifest");
    let err = read_manifest(&manifest_path).expect_err("unknown wasm field fails deserialization");
    assert_package_issue(&err, "invalid_package_manifest");
}

#[test]
fn product_emit_wasm_manifest_parses_and_validates() {
    let dir = TestTempDir(tempfile::tempdir().expect("create emit wasm manifest temp dir"));
    let manifest_path = dir.join("faber.toml");
    for build_section in ["kind = \"bin\"", "target = \"wasm\"\nkind = \"bin\""] {
        let manifest_text = format!(
            "[package]\nname = \"wasm-browser-app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\n{build_section}\n\n[product]\nkind = \"browser-app\"\nemit = \"wasm\"\nout = \"dist\"\ntemplates = \"pages\"\nstyles = \"styles\"\n"
        );
        std::fs::write(&manifest_path, manifest_text).expect("write manifest");
        let manifest = read_manifest(&manifest_path).expect("read emit wasm manifest");
        validate_manifest(&manifest, &manifest_path).expect("emit wasm product validates");
        let product = manifest.product.expect("product table");
        assert_eq!(product.emit, ManifestProductEmit::Wasm);
    }
}

#[test]
fn native_provider_values_are_validated() {
    let path = Path::new("faber.toml");
    assert_eq!(manifest_device_providers(None, path).unwrap(), None);
    assert_eq!(
        manifest_device_providers(Some("auto"), path).unwrap(),
        Some(ProvidersChoice::Auto)
    );
    assert_eq!(
        manifest_device_providers(Some("none"), path).unwrap(),
        Some(ProvidersChoice::None)
    );
    let manifest = manifest_with_target_tables("\n[device]\nproviders = \"maybe\"\n");
    let error = validate_manifest(&manifest, path).unwrap_err();
    assert_eq!(
        error.diagnostic_id,
        Some(DiagnosticId::PackageDeviceProvidersInvalid)
    );
    assert!(
        error
            .args
            .contains(&DiagnosticArg::new("key", "device.providers"))
    );
}

#[test]
fn llvm_target_table_parses_and_validates_all_fields() {
    let path = Path::new("faber.toml");
    let manifest = manifest_with_target_tables(
        "\n[target.llvm]\nopt = \"O2\"\nllvm_dir = \"/opt/llvm/bin\"\nclang = \"/opt/llvm/bin/clang\"\nlinker = \"/opt/llvm/bin/ld.lld\"\ncgu_count = 4\nthinlto = true\n",
    );
    validate_manifest(&manifest, path).expect("[target.llvm] validates");
    let table = manifest.target.get("llvm").expect("llvm table");
    assert_eq!(table.opt.as_deref(), Some("O2"));
    assert_eq!(table.llvm_dir.as_deref(), Some("/opt/llvm/bin"));
    assert_eq!(table.clang.as_deref(), Some("/opt/llvm/bin/clang"));
    assert_eq!(table.linker.as_deref(), Some("/opt/llvm/bin/ld.lld"));
    assert_eq!(table.cgu_count, Some(4));
    assert_eq!(table.thinlto, Some(true));

    for opt in ["none", "basic", "O2", "O3"] {
        let m = manifest_with_target_tables(&format!("\n[target.llvm]\nopt = \"{opt}\"\n"));
        validate_manifest(&m, path).expect("valid opt tier");
    }

    assert!(
        toml::from_str::<FaberManifest>("[package]\nname = \"demo\"\n[target.llvm]\nbogus = 1\n")
            .is_err(),
        "unknown field under [target.llvm] must fail deny_unknown_fields"
    );
}

#[test]
fn llvm_target_table_rejects_invalid_values_and_other_targets() {
    let path = Path::new("faber.toml");
    let invalid_cases = [
        ("[target.llvm]\nopt = \"O9\"\n", "invalid_target_opt"),
        (
            "[target.llvm]\nllvm_dir = \"  \"\n",
            "invalid_target_llvm_dir",
        ),
        ("[target.llvm]\nclang = \"\"\n", "invalid_target_clang"),
        ("[target.llvm]\ncgu_count = 0\n", "invalid_target_cgu_count"),
        ("[target.rust]\nopt = \"O2\"\n", "invalid_target_opt"),
        (
            "[target.rust]\nllvm_dir = \"/opt/llvm/bin\"\n",
            "invalid_target_llvm_dir",
        ),
        (
            "[target.clif]\nclang = \"/opt/llvm/bin/clang\"\n",
            "invalid_target_clang",
        ),
        ("[target.clif]\ncgu_count = 2\n", "invalid_target_cgu_count"),
        ("[target.rust]\nthinlto = true\n", "invalid_target_thinlto"),
        (
            "[target.rust]\nlinker = \"/opt/ld.lld\"\n",
            "invalid_target_linker",
        ),
    ];
    for (snippet, expected_issue) in invalid_cases {
        let manifest = manifest_with_target_tables(&format!("\n{snippet}"));
        let err = validate_manifest(&manifest, path)
            .expect_err(&format!("expected failure for: {snippet}"));
        assert_package_issue(&err, expected_issue);
    }
}

#[test]
fn resolve_llvm_linker_enforces_cli_over_llvm_over_clif() {
    let dir = TestTempDir(tempfile::tempdir().expect("tempdir"));
    std::fs::create_dir_all(dir.join("src")).expect("src dir");
    std::fs::write(dir.join("src/main.fab"), "main {}\n").expect("main.fab");
    let manifest_path = dir.join("faber.toml");

    // Only [target.clif].linker set: llvm falls through to it.
    std::fs::write(
        &manifest_path,
        "[package]\nname = \"demo\"\n[paths]\nentry = \"main.fab\"\n[target.clif]\nlinker = \"/clif/ld\"\n",
    )
    .expect("write manifest");
    assert_eq!(
        resolve_llvm_linker(None, dir.0.path()),
        Some(std::path::PathBuf::from("/clif/ld"))
    );

    // Both [target.llvm].linker and [target.clif].linker set: llvm wins.
    std::fs::write(
        &manifest_path,
        "[package]\nname = \"demo\"\n[paths]\nentry = \"main.fab\"\n[target.clif]\nlinker = \"/clif/ld\"\n[target.llvm]\nlinker = \"/llvm/ld\"\n",
    )
    .expect("write manifest");
    assert_eq!(
        resolve_llvm_linker(None, dir.0.path()),
        Some(std::path::PathBuf::from("/llvm/ld"))
    );

    // CLI --linker wins over both.
    assert_eq!(
        resolve_llvm_linker(Some(Path::new("/cli/ld")), dir.0.path()),
        Some(std::path::PathBuf::from("/cli/ld"))
    );
}
