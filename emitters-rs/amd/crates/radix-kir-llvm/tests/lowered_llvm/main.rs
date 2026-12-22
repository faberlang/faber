//! LLVM IR codegen assertions migrated from `radix-kir-lower` and
//! `mir-emit-harness` tests.
//!
//! Each test builds KIR (directly via `radix_kir::build` or through
//! `radix_kir_lower` recipes and lane lowering), validates it, prints it with
//! `LlvmPrinter::nvptx()` and/or `LlvmPrinter::amdgcn_gfx942()`, and verifies
//! the exact LLVM IR syntax, intrinsics, bindings, and refusals.

mod lane;
mod llc;
mod packed_ops;
mod recipes;

use radix_kir::printer::{Printed, Printer};
use radix_kir::{Program, Target, validate};
use radix_kir_llvm::LlvmPrinter;

pub fn llvm_targets() -> [(LlvmPrinter, Target, &'static [&'static str]); 2] {
    [
        (
            LlvmPrinter::nvptx(),
            Target::nvptx_sm80(),
            &["-mtriple=nvptx64-nvidia-cuda", "-mcpu=sm_80"],
        ),
        (
            LlvmPrinter::amdgcn_gfx942(),
            Target::amdgcn_gfx942(),
            &["-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx942"],
        ),
    ]
}

pub fn print_llvm(printer: &LlvmPrinter, program: &Program, target: &Target) -> Printed {
    validate(program, target)
        .unwrap_or_else(|e| panic!("{} validates {}: {e:?}", program.name, target.id));
    printer
        .print(program, target)
        .unwrap_or_else(|e| panic!("{} prints {}: {e}", program.name, target.id))
}

pub fn llc_path() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("LLC") {
        return path.into();
    }
    let homebrew = std::path::Path::new("/opt/homebrew/opt/llvm/bin/llc");
    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_ok()
    {
        "llc".into()
    } else {
        homebrew.into()
    }
}
