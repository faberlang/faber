use super::{EmitRequest, Failure, HIR_SCHEMA, Tier, TierInput, emit_with_options, spawn_prepare};

#[test]
fn library_preparation_rejects_tiers_without_standalone_air() {
    let request = TierInput {
        input: "unused.fab",
        stdin: None,
        kir_profile: None,
        standalone_air: false,
        emit_library: true,
        host_float_widen: false,
        hir_canonical: false,
        lir_canonical: false,
        mir_arena: false,
        locale: None,
    };
    for (tier, standalone_air) in [(Tier::Air, false), (Tier::Hir, false), (Tier::Hir, true)] {
        let result = spawn_prepare(
            tier,
            &TierInput {
                standalone_air,
                ..request
            },
            None,
        );
        let failure = result.expect_err("unsupported tier must not discard --library");
        assert_eq!(failure.status, faber_cli::exit_status::USAGE);
    }
}

#[cfg(unix)]
mod plugin_library_flag {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    fn with_path_dir<T>(dir: &Path, f: impl FnOnce() -> T) -> T {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_path = std::env::var_os("PATH");
        let prev_home = std::env::var_os("HOME");
        let joined = match &prev_path {
            Some(old) => {
                let mut paths = vec![dir.to_path_buf()];
                paths.extend(std::env::split_paths(old));
                std::env::join_paths(paths).unwrap()
            }
            None => dir.as_os_str().to_os_string(),
        };
        // SAFETY: serialized by ENV_LOCK across this module's tests.
        unsafe {
            std::env::set_var("PATH", &joined);
            std::env::set_var("HOME", dir);
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        // SAFETY: restoring previous values under ENV_LOCK.
        unsafe {
            match prev_path {
                Some(v) => std::env::set_var("PATH", v),
                None => std::env::remove_var("PATH"),
            }
            match prev_home {
                Some(v) => std::env::set_var("HOME", v),
                None => std::env::remove_var("HOME"),
            }
        }
        match result {
            Ok(value) => value,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn canned_hir(_tier: Tier, _input: &TierInput<'_>) -> Result<String, Failure> {
        Ok("+++ sexp hir\n(hir)\n".to_owned())
    }

    #[test]
    fn emit_library_forwards_flag_when_advertised_and_refuses_otherwise() {
        let dir = tempfile::tempdir().unwrap();
        let caps_file = dir.path().join("caps.json");
        let argv_file = dir.path().join("argv");
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat '{}'; exit 0; fi\nprintf '%s\\n' \"$@\" > '{}'\ncat > /dev/null\nprintf 'emitted'\n",
            caps_file.display(),
            argv_file.display()
        );
        write_executable(dir.path(), "faber-emit-libflag", &script);

        std::fs::write(
            &caps_file,
            format!(
                r#"{{"protocol_version":1,"target":"libflag","output_extension":"sw","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
            ),
        )
        .unwrap();
        let denied = with_path_dir(dir.path(), || {
            emit_with_options(
                EmitRequest {
                    target: "libflag",
                    input: "unused.fab",
                    stdin: None,
                    output: None,
                    build_dir: None,
                    cache: false,
                    package: false,
                    emit_library: true,
                    asm: false,
                    library_home: None,
                    rational: None,
                    preflight_package: None,
                    deferred_preflight: None,
                    cache_mode: None,
                    program_requires: &[],
                    with_tests: false,
                    locale: None,
                    release: false,
                    sealed_ir_eligible: false,
                    destination: super::super::OutputDestination::Stdout,
                },
                |_| true,
                &canned_hir,
            )
        });
        let failure =
            denied.expect_err("plugin without supports_emit_library must refuse --library");
        assert_eq!(failure.status, faber_cli::exit_status::USAGE);
        assert!(!argv_file.exists());

        std::fs::write(
            &caps_file,
            format!(
                r#"{{"protocol_version":1,"target":"libflag","output_extension":"sw","supports_rational":true,"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
            ),
        )
        .unwrap();
        let allowed = with_path_dir(dir.path(), || {
            emit_with_options(
                EmitRequest {
                    target: "libflag",
                    input: "unused.fab",
                    stdin: None,
                    output: None,
                    build_dir: None,
                    cache: false,
                    package: false,
                    emit_library: true,
                    asm: false,
                    library_home: None,
                    rational: None,
                    preflight_package: None,
                    deferred_preflight: None,
                    cache_mode: None,
                    program_requires: &[],
                    with_tests: false,
                    locale: None,
                    release: false,
                    sealed_ir_eligible: false,
                    destination: super::super::OutputDestination::Stdout,
                },
                |_| true,
                &canned_hir,
            )
        });
        assert!(allowed.is_ok(), "{allowed:?}");
        assert_eq!(
            std::fs::read_to_string(&argv_file).unwrap(),
            "emit\n--library\n"
        );
    }

    #[cfg(feature = "hir-fhir")]
    #[test]
    fn emit_library_forwards_flag_for_package_transport() {
        let dir = tempfile::tempdir().unwrap();
        let package = dir.path().join("app");
        std::fs::create_dir_all(package.join("src")).unwrap();
        std::fs::write(
            package.join("faber.toml"),
            "[package]\nname = \"app\"\n[paths]\nentry = \"main.fab\"\n",
        )
        .unwrap();
        std::fs::write(
            package.join("src/main.fab"),
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
        )
        .unwrap();
        let caps_file = dir.path().join("caps.json");
        let argv_file = dir.path().join("argv");
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat '{}'; exit 0; fi\nprintf '%s\\n' \"$@\" > '{}'\nprintf 'emitted'\n",
            caps_file.display(),
            argv_file.display()
        );
        write_executable(dir.path(), "faber-emit-pkglib", &script);
        std::fs::write(
            &caps_file,
            format!(
                r#"{{"protocol_version":1,"target":"pkglib","output_extension":"sw","supports_package":true,"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
            ),
        )
        .unwrap();
        let result = with_path_dir(dir.path(), || {
            emit_with_options(
                EmitRequest {
                    target: "pkglib",
                    input: package.to_str().unwrap(),
                    stdin: None,
                    output: None,
                    build_dir: None,
                    cache: false,
                    package: true,
                    emit_library: true,
                    asm: false,
                    library_home: None,
                    rational: None,
                    preflight_package: None,
                    deferred_preflight: None,
                    cache_mode: None,
                    program_requires: &[],
                    with_tests: false,
                    locale: None,
                    release: false,
                    sealed_ir_eligible: false,
                    destination: super::super::OutputDestination::Stdout,
                },
                Tier::preparation_available,
                &canned_hir,
            )
        });
        assert!(result.is_ok(), "{result:?}");
        let args: Vec<String> = std::fs::read_to_string(&argv_file)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(args.len(), 3, "{args:?}");
        assert_eq!(args[0], "emit");
        assert_eq!(args[1], "--library");
    }

    #[test]
    fn isa_release_and_locale_flags_forward_opt_and_tier_locale() {
        let dir = tempfile::tempdir().unwrap();
        let caps_file = dir.path().join("caps.json");
        let argv_file = dir.path().join("argv");
        let out_dir = dir.path().join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat '{}'; exit 0; fi\nprintf '%s\\n' \"$@\" > '{}'\ncat > /dev/null\nexit 2\n",
            caps_file.display(),
            argv_file.display()
        );
        write_executable(dir.path(), "faber-emit-isa", &script);
        std::fs::write(
            &caps_file,
            r#"{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":true,"supports_rational":true,"supports_build":false,"supports_run":false,"input_tiers":[{"tier":"lir","schema_version":1}]}"#,
        )
        .unwrap();

        let saw_locale = std::cell::RefCell::new(None::<String>);
        let canned_lir = |tier: Tier, req: &TierInput<'_>| {
            assert_eq!(tier, Tier::Lir);
            *saw_locale.borrow_mut() = req.locale.map(str::to_owned);
            Ok("+++ sexp lir\n(lir (schema 1) (name \"t\") (functions))\n".to_owned())
        };

        for (release, expected_opt, locale) in [(false, "none", Some("la")), (true, "basic", None)]
        {
            *saw_locale.borrow_mut() = None;
            let _ = with_path_dir(dir.path(), || {
                emit_with_options(
                    EmitRequest {
                        target: "isa",
                        input: "sample.fab",
                        stdin: None,
                        output: None,
                        build_dir: Some(&out_dir),
                        cache: false,
                        package: false,
                        emit_library: false,
                        asm: false,
                        library_home: None,
                        rational: None,
                        preflight_package: None,
                        deferred_preflight: None,
                        cache_mode: None,
                        program_requires: &[],
                        with_tests: false,
                        locale,
                        release,
                        sealed_ir_eligible: false,
                        destination: super::super::OutputDestination::BundleDir,
                    },
                    |_| true,
                    &canned_lir,
                )
            });
            assert_eq!(saw_locale.borrow().as_deref(), locale);
            let args: Vec<String> = std::fs::read_to_string(&argv_file)
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect();
            assert!(
                args.windows(2)
                    .any(|pair| pair[0] == "--opt" && pair[1] == expected_opt),
                "expected --opt {expected_opt} in {args:?}"
            );
        }
    }
}
