//! Standalone direct-ISA native emitter plugin for Faber over `+++ sexp lir`.

pub mod document;
pub mod protocol;

use document::{TargetArch, compile_for_target, compile_program_for_target};
use isa_aarch64::OptLevel;
use radix_lir::{EntryKind, Ty};
use std::fs;
use std::process::Command;

/// Compile a `+++ sexp lir` document for the current host target (`aarch64-apple-darwin` or
/// `x86_64-unknown-linux-gnu`), link it via `cc` with a minimal `faber-rt-v1` trap + `main` shim,
/// and return the standalone native executable bytes.
pub fn build_executable_bytes(lir_document: &str) -> Result<Vec<u8>, String> {
    build_executable_bytes_for_target(lir_document, TargetArch::host_default(), OptLevel::Basic)
}

/// Compile and link a standalone native executable for the given [`TargetArch`].
pub fn build_executable_bytes_for_target(
    lir_document: &str,
    arch: TargetArch,
    opt: OptLevel,
) -> Result<Vec<u8>, String> {
    let (program, compiled) =
        compile_for_target(lir_document, arch, opt).map_err(|e| e.to_string())?;
    link_compiled_executable(&program, &compiled, arch)
}

/// Compile and link a standalone native executable from an already-decoded [`radix_lir::Program`].
pub fn build_executable_bytes_from_program(
    program: &radix_lir::Program,
    arch: TargetArch,
    opt: OptLevel,
) -> Result<Vec<u8>, String> {
    let compiled = compile_program_for_target(program, arch, opt).map_err(|e| e.to_string())?;
    link_compiled_executable(program, &compiled, arch)
}

fn link_compiled_executable(
    program: &radix_lir::Program,
    compiled: &document::CompiledOutput,
    arch: TargetArch,
) -> Result<Vec<u8>, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let obj_path = dir.path().join("program.o");
    let shim_path = dir.path().join("shim.c");
    let exe_path = dir.path().join("program");

    fs::write(&obj_path, &compiled.obj_bytes).map_err(|e| format!("write object: {e}"))?;

    // Build a minimal C shim supplying `__faber_rt_v1_trap_kind_site`, display-token hook, and `main`.
    let shim_c = generate_entry_shim(&program, &compiled.func_symbols, arch);
    fs::write(&shim_path, &shim_c).map_err(|e| format!("write shim: {e}"))?;

    let mut cmd = Command::new("cc");
    if arch == TargetArch::AArch64Darwin {
        cmd.arg("-arch").arg("arm64");
    }
    let status = cmd
        .arg(&obj_path)
        .arg(&shim_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .map_err(|e| format!("spawn cc: {e}"))?;

    if !status.status.success() {
        return Err(format!(
            "cc link failed ({}):\n{}",
            status.status,
            String::from_utf8_lossy(&status.stderr)
        ));
    }

    fs::read(&exe_path).map_err(|e| format!("read linked executable: {e}"))
}

fn generate_entry_shim(
    program: &radix_lir::Program,
    func_symbols: &std::collections::BTreeMap<radix_lir::FuncId, String>,
    arch: TargetArch,
) -> String {
    let mut decls = String::new();
    let mut calls = String::new();

    // 1. If there is an explicit `Main` entry, call the C-compatible `__faber_program_entry_v1` adapter.
    if program.entries.iter().any(|e| e.kind == EntryKind::Main) {
        decls.push_str("extern int32_t __faber_program_entry_v1(void *arena);\n");
        calls.push_str("    return __faber_program_entry_v1(NULL);\n");
    } else {
        // 2. Otherwise call any zero-arg value-returning function (e.g. `answer() -> i32`) and
        //    any zero-arg void entry function (e.g. Faber's lowered `main` block `fn_N`).
        for func in &program.functions {
            if func.sig.params.is_empty() && func.sig.rets.len() <= 1 {
                let c_name = c_sym_name(&func_symbols[&func.id], arch);
                emit_shim_call(
                    &mut decls,
                    &mut calls,
                    &c_name,
                    &func.name,
                    &func.sig.params,
                    &func.sig.rets,
                );
            }
        }
        calls.push_str("    return 0;\n");
    }

    let banner = match arch {
        TargetArch::AArch64Darwin => "Hello from direct AArch64 ISA (LIR)!",
        TargetArch::X86_64Linux => "Hello from direct x86-64 ISA (LIR)!",
    };

    format!(
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void __faber_rt_v1_trap_kind_site(void *arena, int32_t kind, uint32_t site) {{
    (void)arena;
    fprintf(stderr, "faber trap: kind=%d site=%u\n", kind, site);
    exit(kind == 1 ? 65 : 70);
}}

void __faber_clif_v1_set_display_tokens(
    void *arena,
    const uint8_t *t_ptr, int64_t t_len,
    const uint8_t *f_ptr, int64_t f_len,
    const uint8_t *n_ptr, int64_t n_len,
    const uint8_t *u_ptr, int64_t u_len
) {{
    (void)arena; (void)t_ptr; (void)t_len; (void)f_ptr; (void)f_len;
    (void)n_ptr; (void)n_len; (void)u_ptr; (void)u_len;
}}

void __faber_clif_v1_trap(void *arena, const uint8_t *msg, int64_t len) {{
    (void)arena;
    if (msg && len > 0) {{
        fprintf(stderr, "error: %.*s\n", (int)len, (const char *)msg);
    }}
    exit(70);
}}

{decls}
int main(void) {{
    puts("{banner}");
{calls}}}
"#
    )
}

fn emit_shim_call(
    decls: &mut String,
    calls: &mut String,
    c_name: &str,
    display_name: &str,
    params: &[Ty],
    rets: &[Ty],
) {
    if !params.is_empty() {
        return;
    }
    match rets {
        [] => {
            decls.push_str(&format!("extern void {c_name}(void);\n"));
            calls.push_str(&format!("    {c_name}();\n"));
        }
        [Ty::I32] => {
            decls.push_str(&format!("extern int32_t {c_name}(void);\n"));
            calls.push_str(&format!(
                "    int32_t res_{c_name} = {c_name}();\n    printf(\"{display_name}() = %d\\n\", res_{c_name});\n"
            ));
        }
        [Ty::I64] => {
            decls.push_str(&format!("extern int64_t {c_name}(void);\n"));
            calls.push_str(&format!(
                "    int64_t res_{c_name} = {c_name}();\n    printf(\"{display_name}() = %lld\\n\", (long long)res_{c_name});\n"
            ));
        }
        _ => {}
    }
}

fn c_sym_name(obj_sym: &str, arch: TargetArch) -> String {
    match arch {
        TargetArch::AArch64Darwin => obj_sym.strip_prefix('_').unwrap_or(obj_sym).to_owned(),
        TargetArch::X86_64Linux => obj_sym.to_owned(),
    }
}

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;
