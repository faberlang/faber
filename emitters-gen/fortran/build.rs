#[path = "../stage1_build.rs"]
mod stage1_build;
#[path = "../validate_generated.rs"]
mod validate_generated;

use std::env;
use std::path::PathBuf;

const TARGET: &str = "fortran";
const PACKAGE: &str = "emitters/fortran";

fn main() {
    println!("cargo:rustc-check-cfg=cfg(faber_generated_fortran)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../stage1_build.rs");
    println!("cargo:rerun-if-changed=../validate_generated.rs");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../..");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let pkg_dir = root.join(PACKAGE);
    let raw = match stage1_build::find_thin(&root) {
        Some(thin) => {
            stage1_build::rerun_for_package(&pkg_dir, &thin);
            let raw = stage1_build::emit_library(&thin, &root, &pkg_dir, true);
            stage1_build::write_cached(&root, TARGET, &raw);
            raw
        }
        None => stage1_build::read_cached(&root, TARGET)
            .unwrap_or_else(|| panic!("{}", stage1_build::missing_thin_message())),
    };
    assert!(
        validate_generated::uses_external_norma(&raw),
        "generated emitter fortran does not reference faber_gen_norma; rebuild faber-thin with external Norma support"
    );
    println!("cargo:rustc-cfg=faber_generated_fortran");
    let prepared = stage1_build::prepare_library(&raw, &pkg_dir);
    stage1_build::write_generated(&out_dir, &prepared);
}
