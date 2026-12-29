#[path = "../../emitters-gen/norma_fingerprint.rs"]
mod norma_fingerprint;
#[path = "../../emitters-gen/stage1_build.rs"]
mod stage1_build;
#[path = "../../emitters-gen/validate_generated.rs"]
mod validate_generated;

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/stage1_build.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/validate_generated.rs");
    println!("cargo:rerun-if-changed=../../emitters-gen/norma_fingerprint.rs");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../..");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let pkg_dir = root.join("native/norma");
    let digest = norma_fingerprint::inputs(&root, true);
    let stamped = match stage1_build::find_thin(&root) {
        Some(thin) => {
            stage1_build::rerun_for_package(&pkg_dir, &thin);
            let raw = stage1_build::emit_library(&thin, &root, &pkg_dir, false);
            assert!(
                validate_generated::valid_norma_library(&raw),
                "invalid generated Norma source; expected an exported module, no entry main and no external Norma reexports; regenerate with the current faber-thin"
            );
            let stamped = format!(
                "// faber-norma-v1 {digest} {}\n{raw}",
                handroll::sha256_hex(raw.as_bytes())
            );
            stage1_build::write_cached(&root, "norma", &stamped);
            stamped
        }
        None => stage1_build::read_cached(&root, "norma")
            .unwrap_or_else(|| panic!("{}", stage1_build::missing_thin_message())),
    };
    let verified = norma_fingerprint::verify(&stamped, &digest).unwrap_or_else(|reason| {
        panic!("stale Norma artifact ({reason}). Rebuild faber-thin and regenerate via scripta/generate-fab-emitters")
    });
    let prepared = stage1_build::prepare_library(verified, &pkg_dir);
    stage1_build::write_generated(&out_dir, &prepared);
}
