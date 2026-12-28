//! In-process Stage-2 library wrapper for the pure-Faber `wasm` emitter.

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

use std::sync::atomic::{AtomicU64, Ordering};

use faber_emitter_api::{EmitterOptions, EmitterVerb, FabPackageInput};

include!(concat!(env!("OUT_DIR"), "/generated.rs"));

mod shake;

const TARGET: &str = "wasm";
const ALLOWED_VERBS: &[EmitterVerb] = &[EmitterVerb::Emit, EmitterVerb::Build];

static FRAGMENT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Embedded JS host runtime modules paired with emitted WebAssembly binaries.
pub const RUNTIME_FILES: &[(&str, &str)] = &[
    (
        "browser.mjs",
        include_str!("../../../emitters/wasm/runtime/browser.mjs"),
    ),
    (
        "core.mjs",
        include_str!("../../../emitters/wasm/runtime/core.mjs"),
    ),
    (
        "host.mjs",
        include_str!("../../../emitters/wasm/runtime/host.mjs"),
    ),
    (
        "tensor.mjs",
        include_str!("../../../emitters/wasm/runtime/tensor.mjs"),
    ),
    (
        "vector.mjs",
        include_str!("../../../emitters/wasm/runtime/vector.mjs"),
    ),
];

/// In-process emitter adapter for the Stage-1-generated `wasm` emitter.
pub struct Emitter;

/// Global static plugin instance registered by `faber-bundle`.
pub static PLUGIN: Emitter = Emitter;

/// Whether this build includes the generated emitter rather than a stub.
pub const fn is_available() -> bool {
    cfg!(faber_generated_wasm)
}

fn unpack_fragment_options(options: &EmitterOptions) -> (String, String, i64, String, String) {
    let Some(cfg) = &options.wasm_fragments else {
        return (
            String::new(),
            String::new(),
            0,
            String::new(),
            String::new(),
        );
    };
    let cache_dir = cfg
        .cache_dir
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stage_dir = cfg
        .stage_dir
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let max_stage_bytes = i64::try_from(cfg.max_stage_bytes).unwrap_or(i64::MAX);
    let stats_file = cfg
        .stats_file
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let seq = FRAGMENT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp_suffix = format!("{}-{seq}", std::process::id());
    (
        cache_dir,
        stage_dir,
        max_stage_bytes,
        stats_file,
        temp_suffix,
    )
}

impl faber_emitter_api::InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        TARGET
    }

    fn runtime_assets(&self) -> &'static [(&'static str, &'static str)] {
        RUNTIME_FILES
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
        let mut payload = faber_emitter_api::execute_fab_binary_package_emitter(
            TARGET,
            request,
            ALLOWED_VERBS,
            |_verb, input, options| {
                let (cache_dir, stage_dir, max_stage_bytes, stats_file, temp_suffix) =
                    unpack_fragment_options(options);
                match input {
                    FabPackageInput::Document(document) => emit_document_with_cache(
                        document.to_owned(),
                        cache_dir,
                        stage_dir,
                        max_stage_bytes,
                        stats_file,
                        temp_suffix,
                    ),
                    FabPackageInput::PackageDir(dir) => emit_package_dir_with_cache(
                        dir.to_string_lossy().into_owned(),
                        cache_dir,
                        stage_dir,
                        max_stage_bytes,
                        stats_file,
                        temp_suffix,
                    ),
                }
            },
            |res| (res.ok, res.status, res.output, res.refusal_json),
        )?;
        payload.bytes = shake::shake(&payload.bytes).map_err(|error| {
            faber_emitter_api::EmitterError::Message {
                status: 70,
                message: format!("wasm final link failed: {error}"),
            }
        })?;
        Ok(payload)
    }
}

#[cfg(all(test, faber_generated_wasm))]
#[path = "borrowed_inputs_test.rs"]
mod borrowed_inputs_test;
