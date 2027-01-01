use crate::driver::{Config, Session, reemit_faber};
use crate::locale::LocalePack;
use std::fs;

#[test]
fn imported_kernel_roundtrip() {
    let tmp = crate::test_support::test_temp_dir("format-imported-device");
    let root = tmp.path().join("triga");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("exempla")).unwrap();
    fs::write(root.join("faber.toml"), "[package]\nname = \"triga\"\nversion = \"0.3.0\"\nedition = \"balbus\"\n[library]\nprovider = \"triga\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\", \"ts\"]\n[locale]\nlocale = \"en\"\n").unwrap();
    fs::write(root.join("src/demo.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nkernel fold(f32 x) → f32 {\n    mut f32 acc ← 0.0\n    for exclusive 4 { acc ← acc + x }\n    return acc\n}\n@ public\nkernel scale(mut tf32[4] output) → void {\n    for from output at [i] thread lane { output[[i]] ← fold(i ↦ f32) }\n}\n").unwrap();
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"triga:demo\"\nmain {\n    mut tf32[4] values ← tf32[4] {}\n    do device { demo.scale(mut values) } catch err { panic err }\n    assert values[[3]] ≡ (12.0 ∷ f32)\n}\n";
    let path = root.join("exempla/app.fab");
    fs::write(&path, source).unwrap();
    let pack = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let config = Config::default()
        .with_library_home(tmp.path().to_path_buf())
        .with_resolved_locale_pack(pack.clone());
    let name = path.to_str().unwrap();
    let first = reemit_faber(&Session::new(config.clone()), &pack, name, source);
    assert!(first.success(), "first: {:?}", first.diagnostics);
    let code = first.output.unwrap().code;
    let second = reemit_faber(&Session::new(config.clone()), &pack, name, &code);
    assert!(second.success(), "second: {:?}", second.diagnostics);
    assert_eq!(code, second.output.unwrap().code);

    // An ordinary exported host function must not acquire a device body attestation.
    fs::write(
        root.join("src/demo.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn scale(mut tf32[4] output) → void {}\n",
    )
    .unwrap();
    let host = reemit_faber(&Session::new(config), &pack, name, source);
    assert!(
        host.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("E0677")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "not_a_kernel")),
        "host: {:?}",
        host.diagnostics
    );
}

#[test]
fn imported_generic_kernel_runtime_size_for_in_do_device_roundtrip() {
    let tmp = crate::test_support::test_temp_dir("format-imported-generic-device");
    let root = tmp.path().join("triga");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("exempla")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"triga\"\nversion = \"0.3.0\"\nedition = \"balbus\"\n[library]\nprovider = \"triga\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\", \"ts\"]\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/demo.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel scale<size C>(tensor<f32, [C]> input, mut tensor<f32, [C]> output) → void {\n    for from output at [i] thread lane {\n        output[[i]] ← input[[i]] * (2.0 ∷ f32)\n    }\n}\n",
    )
    .unwrap();
    let body = "import from \"triga:demo\"\n\nfn run(signed n) → void {\n    do {\n        let size C ← n\n        let tf32[size C] input ← tf32[size C] {}\n        mut tf32[size C] output ← tf32[size C] {}\n        do device {\n            for exclusive 2 {\n                demo.scale<size C>(input, mut output)\n            }\n        }\n        catch err {\n            panic err\n        }\n    }\n    catch err {\n        panic err\n    }\n}\n\nmain {\n    run(4)\n}\n";
    let source = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{body}");
    let path = root.join("exempla/app.fab");
    fs::write(&path, &source).unwrap();
    let pack = LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap();
    let name = path.to_str().unwrap();
    for style in [
        crate::driver::FormatStyle::Preserve,
        crate::driver::FormatStyle::Common,
    ] {
        let config = Config::default()
            .with_library_home(tmp.path().to_path_buf())
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(style);
        let session = Session::new(config);
        let first = reemit_faber(&session, &pack, name, &source);
        assert!(
            first.success(),
            "{} first: {:?}",
            style.as_str(),
            first.diagnostics
        );
        let once = first.output.unwrap().code;
        if style.is_preserve() {
            assert_eq!(once, body, "preserve must leave formatted body unchanged");
        }
        let second = reemit_faber(&session, &pack, name, &once);
        assert!(
            second.success(),
            "{} second: {:?}",
            style.as_str(),
            second.diagnostics
        );
        assert_eq!(
            once,
            second.output.unwrap().code,
            "{} idempotence",
            style.as_str()
        );
    }
}
