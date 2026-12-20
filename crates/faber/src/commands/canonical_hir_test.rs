//! Cross-emitter Canonical HIR `format 1` byte-equality and pre-dispatch admission tests.

use std::cell::Cell;
use std::path::Path;
use std::sync::Mutex;

use super::*;

static CANONICAL_ENV_LOCK: Mutex<()> = Mutex::new(());

#[cfg(unix)]
struct EnvGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

#[cfg(unix)]
impl EnvGuard {
    fn set(key: &'static str, value: &std::ffi::OsStr) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: guarded by `CANONICAL_ENV_LOCK` for process-global env mutation in tests.
        unsafe { std::env::set_var(key, value) };
        Self { key, prev }
    }
}

#[cfg(unix)]
impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: guarded by `CANONICAL_ENV_LOCK` for process-global env mutation in tests.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[cfg(unix)]
fn install_mock_plugin(dir: &Path, name: &str, descriptor: &str) {
    use std::os::unix::fs::PermissionsExt;
    let caps_path = dir.join(format!("{name}.caps.json"));
    std::fs::write(&caps_path, descriptor).expect("write mock caps");
    let script = "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    /bin/cat \"$MOCK_CAPS\"\n    ;;\n  emit)\n    /bin/cat > \"$MOCK_RECEIVED\"\n    printf 'ok\\n'\n    ;;\n  *)\n    exit 2\n    ;;\nesac\n";
    let plugin_path = dir.join(format!("faber-emit-{name}"));
    std::fs::write(&plugin_path, script).expect("write mock plugin");
    std::fs::set_permissions(&plugin_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod mock plugin");
}

#[cfg(unix)]
#[test]
fn canonical_format_1_bytes_are_identical_across_all_target_choices() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst int ANSWER = 2 + 3\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {\n    let int out ← ANSWER\n    assert out ≡ 5\n}\n";
    let base_config = faber_cli::package::product_locale_base();
    let targets = [
        ("rust", radix::module::codegen::Target::HirRust),
        ("ts", radix::module::codegen::Target::HirTypeScript),
        ("python", radix::module::codegen::Target::HirPython),
        ("wasm", radix::module::codegen::Target::MirWasm),
        ("go", radix::module::codegen::Target::HirGo),
        ("hir", radix::module::codegen::Target::HirFhir),
    ];

    let mut first_text: Option<String> = None;
    let mut first_bfab: Option<Vec<u8>> = None;

    for (label, target) in targets {
        let cfg = base_config.clone().with_target(target);
        let out = radix::services::emit_executable_canonical_hir_document(&cfg, "prog.fab", source)
            .unwrap_or_else(|diags| panic!("canonical emit failed for {label}: {diags:?}"));

        let split = radix::module::driver::split_frontmatter(&out.text).expect("split frontmatter");
        let hir_section = split.hir_section().expect("hir section present");
        let header = radix_hir_fhir::decode_canonical_header_sexp(hir_section.content)
            .expect("canonical header parses");
        assert_eq!(header.format, 1, "target {label}");
        assert!(
            header.requires.is_empty(),
            "plain program requires must be empty for {label}"
        );
        let shape_hash = radix_hir_fhir::wire_shape_hash().to_string();
        assert!(
            !hir_section.content.contains(&shape_hash),
            "wire_shape_hash must not appear in canonical HIR for {label}"
        );

        let decoded = radix_hir_fhir::decode_canonical_sexp(hir_section.content)
            .expect("canonical sexp decodes");
        let bfab = radix_hir_fhir::encode_canonical_bfab(&decoded.artifact)
            .expect("canonical bfab encodes");
        assert_eq!(
            radix_hir_fhir::decode_canonical_header_bfab(&bfab)
                .expect("bfab header")
                .format,
            1
        );

        match &first_text {
            None => first_text = Some(out.text.clone()),
            Some(expected) => assert_eq!(
                out.text, *expected,
                "Canonical HIR format 1 text diverged for target `{label}`"
            ),
        }
        match &first_bfab {
            None => first_bfab = Some(bfab),
            Some(expected) => assert_eq!(
                bfab, *expected,
                "Canonical HIR format 1 BFAB v1 bytes diverged for target `{label}`"
            ),
        }
    }
}

#[cfg(unix)]
#[test]
fn canonical_format_1_admission_gates_features_before_stdin_and_keeps_legacy_169() {
    let _lock = CANONICAL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().expect("tempdir");
    let plain_caps = r#"{"protocol_version":1,"target":"canonplain","output_extension":"out","input_tiers":[{"tier":"hir","formats":[1],"features":[]}]}"#;
    let rat_caps = r#"{"protocol_version":1,"target":"canonrat","output_extension":"out","supports_rational":false,"input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v1"]}]}"#;
    let legacy_caps = format!(
        r#"{{"protocol_version":1,"target":"legacy169","output_extension":"out","supports_rational":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
    );
    let dual_caps = format!(
        r#"{{"protocol_version":1,"target":"dualhir","output_extension":"out","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1],"features":[]}}]}}"#
    );
    install_mock_plugin(dir.path(), "canonplain", plain_caps);
    install_mock_plugin(dir.path(), "canonrat", rat_caps);
    install_mock_plugin(dir.path(), "legacy169", &legacy_caps);
    install_mock_plugin(dir.path(), "dualhir", &dual_caps);

    let _path_guard = EnvGuard::set("PATH", dir.path().as_os_str());
    let _home_guard = EnvGuard::set("HOME", dir.path().as_os_str());

    let plain_source =
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(hir (format 1) (requires ()))\n";
    let rational_source =
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(hir (format 1) (requires (rational-v1)))\n";
    let legacy_source =
        format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(artifact (header {HIR_SCHEMA} 0))\n");

    // 1. Canonical format-1 plugin with `features: []` succeeds on plain `(requires ())`.
    let rec_plain = dir.path().join("rec_plain.fab");
    let out_plain = dir.path().join("out_plain.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonplain.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_plain.as_os_str());
        let saw_canonical = Cell::new(false);
        let prepare = |tier: Tier, req: &TierInput<'_>| {
            assert_eq!(tier, Tier::Hir);
            saw_canonical.set(req.hir_canonical);
            Ok(plain_source.to_owned())
        };
        emit_with_options(
            EmitRequest {
                target: "canonplain",
                input: "plain.fab",
                stdin: None,
                output: Some(&out_plain),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                library_home: None,
                rational: None,
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
            },
            |_| true,
            &prepare,
        )
        .expect("plain program must succeed on features:[] canonical plugin");
        assert!(
            saw_canonical.get(),
            "canonical format 1 must set hir_canonical=true"
        );
        assert!(
            rec_plain.exists(),
            "plugin stdin must receive canonical document"
        );
        let sent = std::fs::read_to_string(&rec_plain).expect("read sent");
        assert!(sent.contains("(hir (format 1) (requires ()))"));
    }

    // 2. Canonical format-1 plugin with `features: []` fails with E1979 BEFORE opening plugin stdin
    //    when a program requires `rational-v1`.
    let rec_fail = dir.path().join("rec_fail.fab");
    let out_fail = dir.path().join("out_fail.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonplain.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_fail.as_os_str());
        let prepare = |_tier: Tier, _req: &TierInput<'_>| Ok(rational_source.to_owned());
        let err = emit_with_options(
            EmitRequest {
                target: "canonplain",
                input: "rat.fab",
                stdin: None,
                output: Some(&out_fail),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                library_home: None,
                rational: None,
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
            },
            |_| true,
            &prepare,
        )
        .expect_err("feature-bearing program must fail with E1979");
        assert_eq!(err.status, faber_cli::exit_status::DATA_ERROR);
        assert!(err.rendered);
        assert!(
            err.message.contains("rational-v1"),
            "diagnostic must name missing feature: {}",
            err.message
        );
        assert!(
            !rec_fail.exists(),
            "plugin stdin must NEVER be opened on E1979 refusal"
        );
        assert!(
            !out_fail.exists(),
            "output file must not be created on E1979 refusal"
        );
    }

    // 3. Canonical format-1 plugin with `features: ["rational-v1"]` (even with legacy
    //    `supports_rational: false`) accepts `rational-v1` programs cleanly.
    let rec_rat = dir.path().join("rec_rat.fab");
    let out_rat = dir.path().join("out_rat.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonrat.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_rat.as_os_str());
        let prepare = |_tier: Tier, _req: &TierInput<'_>| Ok(rational_source.to_owned());
        emit_with_options(
            EmitRequest {
                target: "canonrat",
                input: "rat.fab",
                stdin: None,
                output: Some(&out_rat),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                library_home: None,
                rational: Some(radix_codegen_shared::rational_target_unsupported(
                    "canonrat",
                )),
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
            },
            |_| true,
            &prepare,
        )
        .expect(
            "canonical plugin with rational-v1 feature must pass even with supports_rational=false",
        );
        assert!(rec_rat.exists());
    }

    // 4. Legacy schema-169 plugin continues negotiating Legacy 169 cleanly.
    let rec_legacy = dir.path().join("rec_legacy.fab");
    let out_legacy = dir.path().join("out_legacy.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("legacy169.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_legacy.as_os_str());
        let saw_canonical = Cell::new(true);
        let prepare = |_tier: Tier, req: &TierInput<'_>| {
            saw_canonical.set(req.hir_canonical);
            Ok(legacy_source.clone())
        };
        emit_with_options(
            EmitRequest {
                target: "legacy169",
                input: "legacy.fab",
                stdin: None,
                output: Some(&out_legacy),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                library_home: None,
                rational: None,
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
            },
            |_| true,
            &prepare,
        )
        .expect("legacy schema-169 plugin must negotiate cleanly");
        assert!(
            !saw_canonical.get(),
            "legacy plugin must negotiate hir_canonical=false"
        );
        assert!(rec_legacy.exists());
    }

    // 5. Dual-capable plugin (schema 169 + formats [1]) prefers Canonical format 1.
    let rec_dual = dir.path().join("rec_dual.fab");
    let out_dual = dir.path().join("out_dual.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("dualhir.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_dual.as_os_str());
        let saw_canonical = Cell::new(false);
        let prepare = |_tier: Tier, req: &TierInput<'_>| {
            saw_canonical.set(req.hir_canonical);
            Ok(plain_source.to_owned())
        };
        emit_with_options(
            EmitRequest {
                target: "dualhir",
                input: "plain.fab",
                stdin: None,
                output: Some(&out_dual),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                library_home: None,
                rational: None,
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
            },
            |_| true,
            &prepare,
        )
        .expect("dual-capable plugin must negotiate canonical format 1");
        assert!(
            saw_canonical.get(),
            "dual-capable plugin must prefer canonical format 1"
        );
        assert!(rec_dual.exists());
    }
}
