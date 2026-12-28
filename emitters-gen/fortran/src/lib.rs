//! In-process Stage-2 library wrapper for the pure-Faber `fortran` emitter.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unused_variables,
    unused_mut,
    unused_imports,
    unused_assignments,
    unused_parens,
    unused_braces,
    unused_must_use,
    unreachable_code,
    unreachable_patterns,
    path_statements,
    dropping_copy_types,
    clippy::all,
    clippy::pedantic
)]

include!(concat!(env!("OUT_DIR"), "/generated.rs"));

const TARGET: &str = "fortran";

/// In-process emitter adapter for the Stage-1-generated `fortran` emitter.
pub struct Emitter;

/// Global static plugin instance registered by `faber-bundle`.
pub static PLUGIN: Emitter = Emitter;

/// Whether this build includes the generated emitter rather than a stub.
pub const fn is_available() -> bool {
    cfg!(faber_generated_fortran)
}

impl faber_emitter_api::InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        TARGET
    }

    fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
        let json = capabilities_json();
        if json.is_empty() {
            let res = emit_document(String::new());
            return Err(faber_emitter_api::EmitterError::RawRefusalJson {
                status: u8::try_from(res.status).unwrap_or(69),
                json_line: res.refusal_json,
            });
        }
        Ok(json)
    }

    fn execute(
        &self,
        request: faber_emitter_api::EmitterRequest<'_>,
    ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
        faber_emitter_api::execute_fab_document_emitter(TARGET, request, emit_document, |res| {
            (res.ok, res.status, res.output, res.refusal_json)
        })
    }
}
