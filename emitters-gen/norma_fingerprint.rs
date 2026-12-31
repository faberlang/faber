//! Stage 1 and both consumers must agree on the inputs and the precise Rust payload.
//! Hash checkout-relative names and contents, never paths to tools, mtimes or Git state.

use std::fs;
use std::path::{Path, PathBuf};

const INPUTS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "bootstrap.toml",
    "scripta/generate-fab-emitters",
    "emitters-gen/norma_fingerprint.rs",
    "emitters-gen/stage1_build.rs",
    "emitters-gen/validate_generated.rs",
    "crates/faber-gen-norma/build.rs",
    "crates/faber-lir-bridge/build.rs",
    "emitters-gen/basic/build.rs",
    "emitters-gen/fortran/build.rs",
    "emitters-gen/haskell/build.rs",
    "emitters-gen/pascal/build.rs",
    "emitters-gen/isa/build.rs",
    "emitters-gen/wasm/build.rs",
    "emitters-gen/wgsl/build.rs",
    "emitters-rs/rust/build.rs",
    "emitters-rs/rust/Cargo.toml",
    "emitters-rs/rust/src",
    "crates/faber-bundle/Cargo.toml",
    "crates/faber-bundle/src/stage1.rs",
    "crates/faber/build.rs",
    "crates/faber-cli-core/build.rs",
    "crates/faber-package/build.rs",
    "crates/faber-explain/build.rs",
    "crates/faber-explain/build_support",
    "crates/faber-stdlib-bundle/build.rs",
    "crates/radix-locale/build.rs",
    "crates/radix-target-fab/build.rs",
    "scripta/generate-native",
    "native/norma/faber.toml",
    "native/norma/cista.toml",
    "native/norma/src",
    "native/norma/locale",
    "native/radix-target/src",
    "native/radix-target/faber.toml",
    "grammar/sources",
    "locale",
];

// Include the Stage-1 frontend, package loader and HIR transport. Keep unrelated
// backends, build products and generated Stage-2 output out of the digest.
const COMPILER_CRATES: &[&str] = &[
    "faber",
    "faber-cli-core",
    "faber-corpus",
    "faber-explain",
    "faber-ir-driver",
    "faber-package",
    "faber-emitter-api",
    "faber-emitter-protocol",
    "faber-stdlib-bundle",
    "handroll",
    "radix",
    "radix-codegen-shared",
    "radix-diagnostics",
    "radix-format",
    "radix-hir",
    "radix-hir-fhir",
    "radix-intrinsics",
    "radix-ir-cache",
    "radix-lexer",
    "radix-locale",
    "radix-module",
    "radix-parser",
    "radix-program",
    "radix-program-cache",
    "radix-program-core",
    "radix-program-mir",
    "radix-runtime-contract",
    "radix-semantic",
    "radix-semantic-borrow",
    "radix-semantic-core",
    "radix-semantic-kernel",
    "radix-semantic-lower",
    "radix-semantic-passes",
    "radix-semantic-typecheck",
    "radix-services",
    "radix-syntax",
    "radix-target",
    "radix-types",
];

pub(super) fn input_paths() -> impl Iterator<Item = PathBuf> {
    INPUTS
        .iter()
        .map(PathBuf::from)
        .chain(COMPILER_CRATES.iter().flat_map(|name| {
            let dir = Path::new("crates").join(name);
            [dir.join("Cargo.toml"), dir.join("src")]
        }))
}

pub fn inputs(root: &Path, cargo: bool) -> String {
    let mut hash = handroll::Sha256::new();
    hash.update(b"faber-norma-v1\0");
    for path in input_paths() {
        if cargo {
            println!("cargo:rerun-if-changed={}", root.join(&path).display());
        }
        feed(root, &path, &mut hash);
    }
    hash.finalize_hex()
}

fn feed(root: &Path, path: &Path, hash: &mut handroll::Sha256) {
    let full = root.join(path);
    if full.is_dir() {
        let mut names: Vec<_> = fs::read_dir(&full)
            .unwrap_or_else(|err| panic!("read {}: {err}", full.display()))
            .map(|entry| entry.expect("read input entry").file_name())
            .collect();
        names.sort();
        for name in names {
            feed(root, &path.join(name), hash);
        }
        return;
    }
    let relative = path.to_str().expect("UTF-8 input path").replace('\\', "/");
    let bytes = fs::read(&full).unwrap_or_else(|err| panic!("read {}: {err}", full.display()));
    for data in [relative.as_bytes(), bytes.as_slice()] {
        hash.update((data.len() as u64).to_le_bytes());
        hash.update(data);
    }
}

#[allow(dead_code)]
pub fn verify<'a>(source: &'a str, expected: &str) -> Result<&'a str, &'static str> {
    let (header, payload) = source.split_once('\n').ok_or("missing fingerprint")?;
    let (inputs, output) = header
        .strip_prefix("// faber-norma-v1 ")
        .and_then(|stamp| stamp.split_once(' '))
        .ok_or("missing or unsupported fingerprint")?;
    if inputs != expected {
        return Err("generation inputs changed");
    }
    if output != handroll::sha256_hex(payload.as_bytes()) {
        return Err("generated Rust content changed");
    }
    Ok(payload)
}
