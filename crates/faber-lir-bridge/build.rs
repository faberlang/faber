#[path = "../../emitters-gen/stage1_build.rs"]
mod stage1_build;

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(faber_generated_norma)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/stage1_build.rs");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../..");
    // The generated Norma types this bridge projects onto are
    // available iff faber-gen-norma can generate them: a Stage-1
    // thin binary exists, or a pre-generated cache entry does.
    // (faber-gen-norma's own build script fails loudly otherwise.)
    let generated = stage1_build::find_thin(&root).is_some()
        || stage1_build::read_cached(&root, "norma").is_some();
    if generated {
        println!("cargo:rustc-cfg=faber_generated_norma");
    }
}
