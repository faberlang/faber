//! CLI entrypoint for the standalone `faber-emit-ts` emitter plugin.

fn main() -> std::process::ExitCode {
    faber_emitter_api::run_standalone(&faber_emit_ts::PLUGIN)
}
