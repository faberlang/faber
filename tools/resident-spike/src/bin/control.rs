// Same-revision CLI for isolated differential probes.
fn main() {
    #[cfg(feature = "isa")]
    faber_emitter_api::register(&faber_gen_isa::PLUGIN);
    faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    faber_cli::run_cli();
}
