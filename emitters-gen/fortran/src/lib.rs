//! In-process Stage-2 library wrapper for the pure-Faber `fortran` emitter.

#![allow(
    non_camel_case_types,
    non_snake_case,
    dead_code,
    unused_variables,
    unused_mut,
    unused_imports,
    unused_parens,
    unused_braces,
    unused_must_use,
    unreachable_code,
    unreachable_patterns,
    clippy::all,
    clippy::pedantic
)]

include!(concat!(env!("OUT_DIR"), "/generated.rs"));

/// In-process emitter adapter for the Stage-1-generated `fortran` emitter.
pub struct Emitter;

/// Global static plugin instance registered by `faber-bundle`.
pub static PLUGIN: Emitter = Emitter;

impl faber_emitter_api::InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "fortran"
    }

    fn invoke(
        &self,
        args: &[String],
        stdin: &mut dyn std::io::Read,
    ) -> faber_emitter_api::PluginOutput {
        let out = faber::in_process::run_reader(args, stdin, generated_main);
        faber_emitter_api::PluginOutput {
            status: out.status,
            stdout: out.stdout,
            stderr: out.stderr,
        }
    }
}
