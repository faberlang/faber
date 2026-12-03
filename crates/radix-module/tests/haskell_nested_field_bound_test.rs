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
        let result = std::process::Command::new(&exe)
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
fn haskell_pipeline_nested_method_bound_sequences() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem(numerus n) → numerus { nota 30 redde n }
    functio purum(numerus n) → numerus { redde n }
}
functio accipe(Mensura m) → Mensura { nota 10 redde m }
functio argumentum(numerus n) → numerus { nota 20 redde n }
functio tempta(Mensura m, numerus n, numerus gradus) {
    nota reducta via summa ante accipe(m).limitem(argumentum(n)) per gradus
}
functio purum_bound(Mensura m, numerus n) {
    nota reducta via summa ante accipe(m).purum(argumentum(n))
}
functio iterum(Mensura m, numerus n) {
    itera ante accipe(m).limitem(argumentum(n)) sit i { nota i }
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output")
    };
    let module = output
        .code
        .replacen("module Faber.Romanus.Module (", "module Main (main, ", 1);
    for (end, step, expected, traps) in [
        (2, 1, "10\n20\n30\n1\n", false),
        (-3, 1, "10\n20\n30\n0\n", false),
        (-3, -2, "10\n20\n30\n", true),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let hs = dir.path().join("Main.hs");
        let exe = dir.path().join("main");
        let code = format!("{module}\nmain = tempta (Mensura 0) ({end}) ({step})\n");
        std::fs::write(&hs, &code).expect("write Haskell");
        let built = std::process::Command::new("ghc")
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
        let result = std::process::Command::new(&exe)
            .output()
            .expect("run program");
        assert_eq!(result.status.success(), !traps, "{}", String::from_utf8_lossy(&result.stderr));
        assert_eq!(result.stdout, expected.as_bytes());
        if traps {
            assert!(String::from_utf8_lossy(&result.stderr).contains("range step must be positive"));
        }
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = dir.path().join("Main.hs");
    let exe = dir.path().join("main");
    let code = format!("{module}\nmain = iterum (Mensura 0) 2\n");
    std::fs::write(&hs, &code).expect("write Haskell");
    let built = std::process::Command::new("ghc")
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
    let result = std::process::Command::new(&exe)
        .output()
        .expect("run program");
    assert!(result.status.success());
    assert_eq!(result.stdout, b"10\n20\n30\n0\n1\n");
    let code = format!("{module}\nmain = purum_bound (Mensura 0) 2\n");
    std::fs::write(&hs, &code).expect("write Haskell");
    let built = std::process::Command::new("ghc")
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
    let result = std::process::Command::new(&exe)
        .output()
        .expect("run program");
    assert!(result.status.success());
    assert_eq!(result.stdout, b"10\n20\n1\n");
}

#[test]
fn haskell_pipeline_nested_method_bound_reduction_in_effectful_body() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem(numerus n) → numerus { nota 30 redde n }
}
functio accipe(Mensura m) → Mensura { nota 10 redde m }
functio argumentum(numerus n) → numerus { nota 20 redde n }
functio gradum(numerus n) → numerus { nota 40 redde n }
functio tempta(Mensura m, numerus n, numerus gradus) {
    nota 1
    nota reducta via summa ante accipe(m).limitem(argumentum(n)) per gradus
    nota 2
}
functio iterum(Mensura m, numerus n) {
    itera ante 2 sit j {
        nota 5
        nota reducta via summa ante accipe(m).limitem(argumentum(n))
    }
}
functio gradus_effectus(Mensura m, numerus n, numerus gradus) {
    nota 1
    nota reducta via summa ante accipe(m).limitem(argumentum(n)) per gradum(gradus)
    nota 2
}
functio inclusum(Mensura m, numerus n) {
    nota 1
    nota reducta via summa usque accipe(m).limitem(argumentum(n))
    nota reducta via factum usque accipe(m).limitem(argumentum(n))
    nota 2
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output");
    };
    let module = output
        .code
        .replacen("module Faber.Romanus.Module (", "module Main (main, ", 1);
    for (action, expected, traps) in [
        ("tempta (Mensura 0) 2 1", "1\n10\n20\n30\n1\n2\n", false),
        ("tempta (Mensura 0) (-3) 1", "1\n10\n20\n30\n0\n2\n", false),
        ("tempta (Mensura 0) (-3) (-2)", "1\n10\n20\n30\n", true),
        ("iterum (Mensura 0) 2", "5\n10\n20\n30\n1\n5\n10\n20\n30\n1\n", false),
        ("gradus_effectus (Mensura 0) 3 2", "1\n10\n20\n30\n40\n2\n2\n", false),
        ("gradus_effectus (Mensura 0) (-3) 1", "1\n10\n20\n30\n40\n0\n2\n", false),
        ("gradus_effectus (Mensura 0) (-3) (-2)", "1\n10\n20\n30\n40\n", true),
        ("inclusum (Mensura 0) 2", "1\n10\n20\n30\n3\n10\n20\n30\n0\n2\n", false),
        ("inclusum (Mensura 0) (-1)", "1\n10\n20\n30\n0\n10\n20\n30\n1\n2\n", false),
        ("inclusum (Mensura 0) 0", "1\n10\n20\n30\n0\n10\n20\n30\n0\n2\n", false),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let hs = dir.path().join("Main.hs");
        let exe = dir.path().join("main");
        let code = format!("{module}\nmain = {action}\n");
        std::fs::write(&hs, &code).expect("write Haskell");
        let built = std::process::Command::new("ghc")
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
        let result = std::process::Command::new(&exe)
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
fn haskell_pipeline_method_receiver_and_duplicate_names() {
    let source = r#"
genus Prima {
    varia numerus finis
    functio limitem(numerus n) → numerus { redde ego.finis }
}
genus Secunda {
    varia numerus finis
    functio limitem(numerus n) → numerus { redde n }
}
functio tempta(Prima a, Secunda b) {
    nota a.limitem(2)
    nota b.limitem(2)
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output")
    };
    let module = output.code.replacen(
        "module Faber.Romanus.Module (tempta, limitem, limitem_2)",
        "module Main (main)",
        1,
    );
    let code = format!("{module}\nmain = tempta (Prima 7) (Secunda 7)\n");
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = dir.path().join("Main.hs");
    let exe = dir.path().join("main");
    std::fs::write(&hs, &code).expect("write Haskell");
    let built = std::process::Command::new("ghc")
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
    let result = std::process::Command::new(&exe)
        .output()
        .expect("run program");
    assert!(result.status.success());
    assert_eq!(result.stdout, b"7\n2\n");
}

#[test]
fn haskell_pipeline_failable_method_loop_bound_is_refused() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem() → numerus ⇥ textus { iace "bad" }
}
functio tempta(Mensura m) ⇥ textus {
    itera ante m.limitem() sit i { nota i }
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let error = generate_from_analyzed(Target::HirHaskell, &analysis, &surface)
        .err()
        .expect("failable method loop bounds remain unsupported");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "effectful_range_bound"),
        "{error:?}"
    );
}

#[test]
fn haskell_pipeline_failable_method_reduction_bound() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem(numerus n) → numerus ⇥ textus {
        nota 30
        redde n
    }
    functio purum(numerus n) → numerus ⇥ textus { redde n }
    functio malum() → numerus ⇥ textus {
        nota 40
        iace "bad"
    }
}
functio accipe(Mensura m) → Mensura { nota 10 redde m }
functio argumentum(numerus n) → numerus { nota 20 redde n }
functio accipe_fail(Mensura m) → Mensura ⇥ textus { nota 50 iace "receiver" }
functio tempta_receiver(Mensura m) ⇥ textus {
    nota reducta via summa ante accipe_fail(m).limitem(argumentum(2))
}
functio tempta(Mensura m, numerus n, numerus step) ⇥ textus {
    nota reducta via summa ante accipe(m).limitem(argumentum(n)) per step
}
functio tempta_purum(Mensura m) ⇥ textus {
    nota reducta via summa ante accipe(m).purum(argumentum(2))
}
functio tempta_fail(Mensura m) ⇥ textus {
    nota reducta via summa ante accipe(m).malum()
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "method.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output")
    };
    let module = output
        .code
        .replacen("module Faber.Romanus.Module (", "module Main (main, ", 1);
    for (action, expected, traps) in [
        ("tempta (Mensura 0) 2 1", "10\n20\n30\n1\nRight ()\n", false),
        ("tempta (Mensura 0) (-3) 1", "10\n20\n30\n0\nRight ()\n", false),
        ("tempta (Mensura 0) (-3) (-2)", "10\n20\n30\n", true),
        ("tempta_purum (Mensura 0)", "10\n20\n1\nRight ()\n", false),
        ("tempta_fail (Mensura 0)", "10\n40\nLeft \"bad\"\n", false),
        ("tempta_receiver (Mensura 0)", "50\nLeft \"receiver\"\n", false),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let hs = dir.path().join("Main.hs");
        let exe = dir.path().join("main");
        let code = format!("{module}\nmain = {action} >>= print\n");
        std::fs::write(&hs, &code).expect("write Haskell");
        let built = std::process::Command::new("ghc")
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
        let result = std::process::Command::new(&exe)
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
fn haskell_pipeline_method_bound_incompatible_channel_is_refused() {
    let source = r#"
genus Mensura {
    varia numerus finis
    functio limitem() → numerus ⇥ textus { iace "bad" }
}
functio tempta(Mensura m) ⇥ numerus {
    nota reducta via summa ante m.limitem()
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let errors = analyze_source(&session, "method.fab", source, AnalyzeRequest::default())
        .err()
        .expect("incompatible channel must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.code.as_deref() == Some("E1136")),
        "{errors:?}"
    );
}

#[test]
fn haskell_counted_worker_discarded_division_traps() {
    let source = r#"
functio tempta(numerus end, inf n) {
    varia numerus total ← 0
    itera ante end sit i {
        total ← i
        n / n
    }
    nota total
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "worker.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output")
    };
    let module = output
        .code
        .replacen("module Faber.Romanus.Module (", "module Main (main, ", 1);
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = dir.path().join("Main.hs");
    let exe = dir.path().join("main");
    for (end, divisor, expected, traps) in [(0, 0, "0\n", false), (2, 1, "1\n", false), (3, 0, "", true)] {
        std::fs::write(&hs, format!("{module}\nmain = tempta {end} {divisor}\n")).unwrap();
        let ghc = std::env::var("FABER_HS5_GHC").unwrap_or_else(|_| "ghc".into());
        let built = std::process::Command::new(ghc)
            .arg("-fforce-recomp")
            .arg("-o")
            .arg(&exe)
            .arg(&hs)
            .output()
            .expect("run GHC");
        assert!(built.status.success(), "{}\n{module}", String::from_utf8_lossy(&built.stderr));
        let result = std::process::Command::new(&exe)
            .output()
            .expect("run program");
        assert_eq!(result.status.success(), !traps);
        assert_eq!(result.stdout, expected.as_bytes());
        if traps {
            assert!(String::from_utf8_lossy(&result.stderr).contains("divide by zero"));
        }
    }
}

#[test]
fn haskell_counted_worker_tail_effect_per_iteration() {
    let source = r#"
functio effectus(numerus n) → numerus {
    nota n
    redde n
}
functio tempta(numerus end) {
    varia numerus total ← 0
    itera ante end sit i {
        total ← i
        effectus(total)
    }
    nota total
}
"#;
    let session = Session::new(Config::default().with_latin_locale());
    let analysis = analyze_source(&session, "worker.fab", source, AnalyzeRequest::default()).expect("analyze");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let radix_module::Output::Haskell(output) =
        generate_from_analyzed(Target::HirHaskell, &analysis, &surface).expect("Haskell emit")
    else {
        panic!("expected Haskell output")
    };
    let module = output
        .code
        .replacen("module Faber.Romanus.Module (", "module Main (main, ", 1);
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = dir.path().join("Main.hs");
    let exe = dir.path().join("main");
    for (end, expected) in [(0, "0\n"), (3, "0\n1\n2\n2\n")] {
        std::fs::write(&hs, format!("{module}\nmain = tempta {end}\n")).unwrap();
        let ghc = std::env::var("FABER_HS5_GHC").unwrap_or_else(|_| "ghc".into());
        let built = std::process::Command::new(ghc)
            .arg("-fforce-recomp")
            .arg("-o")
            .arg(&exe)
            .arg(&hs)
            .output()
            .expect("run GHC");
        assert!(built.status.success(), "{}\n{module}", String::from_utf8_lossy(&built.stderr));
        let result = std::process::Command::new(&exe)
            .output()
            .expect("run program");
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        assert_eq!(result.stdout, expected.as_bytes());
    }
}
