use radix_module::codegen::{Target, generate_from_analyzed};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::locale::{KeywordSurface, latin_locale_pack};

#[test]
fn haskell_pipeline_nested_field_range_bound() {
    let source = r#"
genus Mensura {
    varia numerus finis
}
functio limen(Mensura m) → Mensura {
    nota 9
    redde m
}
functio tempta(Mensura m, numerus gradus) {
    itera ante limen(m).finis sit i {
        nota i
    }
    nota reducta via summa ante limen(m).finis per gradus
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "field.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output");
    };
    let module = output.code.replacen(
        "module Faber.Romanus.Module (limen, tempta)",
        "module Main (main, limen, tempta)",
        1,
    );
    for (end, step, expected, traps) in [
        (2, 1, "9\n0\n1\n9\n1\n", false),
        (-3, 1, "9\n9\n0\n", false),
        (-3, -2, "9\n9\n", true),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let hs = dir.path().join("Main.hs");
        let exe = dir.path().join("main");
        let code = format!("{module}\nmain = tempta (Mensura ({end})) ({step})\n");
        std::fs::write(&hs, &code).expect("write Haskell");
        let ghc = std::env::var("FABER_HS5_GHC").unwrap_or_else(|_| "ghc".into());
        let built = std::process::Command::new(ghc)
            .arg("-o")
            .arg(&exe)
            .arg(&hs)
            .output()
            .expect("run GHC");
        assert!(
            built.status.success(),
            "GHC: {}\n{code}",
            String::from_utf8_lossy(&built.stderr)
        );
        let result = std::process::Command::new(exe)
            .output()
            .expect("run program");
        assert_eq!(result.status.success(), !traps, "{}", String::from_utf8_lossy(&result.stderr));
        assert_eq!(result.stdout, expected.as_bytes());
        if traps {
            assert!(String::from_utf8_lossy(&result.stderr).contains("range step must be positive"));
        }
    }
}

#[test]
fn haskell_pipeline_nested_method_bound_remains_refused() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem(numerus n) → numerus { redde n }
}
functio accipe(Mensura m) → Mensura { nota 10 redde m }
functio tempta(Mensura m) {
    nota reducta via summa ante accipe(m).limitem(2)
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let error = generate_from_analyzed(Target::HirHaskell, &analysis, &surface)
        .err()
        .expect("method bound must be refused");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "effectful_range_bound"),
        "{error:?}"
    );
}
