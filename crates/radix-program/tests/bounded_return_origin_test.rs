#![cfg(feature = "hir-rust")]

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_program::analyze::AnalysisSeams;
use radix_program::emit::{EmissionSeams, compile_package};
use radix_program::library::LibraryResolver;
use std::path::{Path, PathBuf};

fn locale(
    _: &Path,
    name: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    let path = radix_module::locale::workspace_locale_pack_path(name.unwrap_or("en"));
    radix_module::locale::LocalePack::from_toml_path(path)
        .map(Some)
        .map_err(|err| Box::new(Diagnostic::error(err.to_string())))
}

fn validate(_: &radix_program::discovery::PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}

fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(
        config.library_home.clone(),
    ))
}

fn run(label: &str, entry: &str) {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "bounded-return-{label}-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(dir.join("faber.toml"), format!("[package]\nname = \"{label}\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n")).unwrap();
    let source = format!(
        "+++\nlocale = \"en\"\n+++\nfn first(ref list<int, size 4> a, ref list<int, size 4> b) → ref list<int, size 4> {{ return a }}\n{entry}\n"
    );
    std::fs::write(dir.join("src/main.fab"), source).unwrap();
    let seams = EmissionSeams::with_analysis(AnalysisSeams {
        locale_loader: locale,
        manifest_validator: validate,
        resolver_for_package: resolver,
    });
    let result = compile_package(
        &Config::default().with_target(radix_module::codegen::Target::HirRust),
        &dir,
        &seams,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(radix_module::Output::Rust(output)) = result.output else {
        panic!("Rust output")
    };
    let code = output.code;
    assert!(code.contains("fn first<'__faber_view>"), "{label}: {code}");
    assert!(code.contains("p_a: &'__faber_view "), "{label}: {code}");
    assert!(code.contains("p_b: &faber::ListaN"), "{label}: {code}");
    assert!(code.contains("-> &'__faber_view "), "{label}: {code}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bounded_return_origin_reaches_module_and_cli_rust_emission() {
    run("bounded-return-module", "main {}");
    run(
        "bounded-return-cli",
        "@ cli \"bounded-return\"\nmain args args {}",
    );
}
