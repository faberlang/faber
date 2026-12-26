//! Thin process entry point for the default `faber` binary.
//!
//! All CLI argument definitions, command handlers, and startup wiring live in the `faber_cli`
//! library so composable binaries (`faber-bundle`) can link `faber_cli` alongside arbitrary sets
//! of in-process emitter libraries without recompiling the compiler or CLI.

fn main() {
    faber_emitter_protocol::restrict_first_party_targets(&[]);
    faber_cli::run_cli();
}
