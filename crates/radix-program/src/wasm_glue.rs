//! Post-emission validation and browser-app glue for a single Wasm module.
//!
//! The actual published binary is authoritative. The embedded host remains the single
//! implementation of the runtime ABI; this module refuses imports it cannot provide.

use crate::browser_compute::BROWSER_HOST;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use wasmparser::{ExternalKind, Parser, Payload, TypeRef, ValType, Validator};

fn unresolved(module: &str, field: &str) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        DiagnosticId::WasmBrowserGlueUnresolvedImport,
        format!("unresolved browser import {module}::{field}"),
    )
    .with_arg("module", module)
    .with_arg("field", field)
}

fn invalid(detail: impl std::fmt::Display) -> Diagnostic {
    crate::package_diagnostic_error(format!("invalid WebAssembly binary: {detail}"))
        .with_arg("issue", "product_wasm_invalid_binary")
}

// Read exact method declarations from the embedded runtime object, not arbitrary
// occurrences of the name in comments or code. This makes host additions available
// without maintaining a second, independently drifting list of runtime rows.
fn runtime_row(name: &str) -> bool {
    let Some((_, host)) = BROWSER_HOST.split_once("  const rtV1 = {") else {
        return false;
    };
    let Some((host, _)) = host.split_once("  // --- Aggregate") else {
        return false;
    };
    host.lines().any(|line| {
        line.strip_prefix("    ")
            .and_then(|line| line.split_once('('))
            .is_some_and(|(method, _)| method == name)
    })
}

fn aggregate_row(name: &str) -> bool {
    let singleton = BROWSER_HOST
        .split_once("  function resolveAggregateImport(name) {")
        .and_then(|(_, host)| host.split_once("if (name === \""))
        .and_then(|(_, rest)| rest.split_once('"'))
        .is_some_and(|(row, _)| name == row);
    let carrier = |word: &str| matches!(word, "i32" | "i64" | "f32" | "f64");
    singleton
        || name.strip_prefix("struct_").is_some_and(|suffix| {
            !suffix.is_empty()
                && suffix.split('_').all(|part| {
                    carrier(part) || (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
                })
        })
        || name.strip_prefix("field_i32_to_").is_some_and(carrier)
        || name.strip_prefix("set_field_i32_").is_some_and(carrier)
}

// Read the allowed browser seam module names from the host declaration so the ABI
// spelling has a single owner alongside the host, rather than a second list.
fn browser_module(module: &str) -> bool {
    let Some(line) = BROWSER_HOST
        .lines()
        .find(|line| line.trim_start().starts_with("if (modName !== \""))
    else {
        return false;
    };
    line.split('"')
        .skip(1)
        .step_by(2)
        .any(|allowed| allowed == module)
}

fn seam_signature(name: &str) -> Option<(&'static [ValType], &'static [ValType])> {
    use ValType::{F64, I32};
    Some(match name {
        "dom.scope" | "canvas2d.context" => (&[I32], &[I32]),
        "dom.text_set" | "audio.on_ended" => (&[I32, I32], &[]),
        "canvas2d.fill_rect" => (&[I32, F64, F64, F64, F64], &[]),
        "audio.context" => (&[], &[I32]),
        "audio.play" => (&[I32, I32, I32], &[]),
        _ => return None,
    })
}

/// Validate and resolve a binary's imports, then generate its self-contained ESM loader.
///
/// No external aliases are admitted: the browser product has no alias registry. Invalid
/// binaries are distinguished from valid binaries with unresolved imports.
///
/// # Errors
/// Returns a binary-validation diagnostic or `WasmBrowserGlueUnresolvedImport`.
pub fn generate_browser_glue(wasm: &[u8], module_file_name: &str) -> Result<String, Diagnostic> {
    Validator::new().validate_all(wasm).map_err(invalid)?;
    if module_file_name.is_empty()
        || matches!(module_file_name, "." | "..")
        || module_file_name.contains(['/', '\\'])
    {
        return Err(invalid("module file name must be a single basename"));
    }
    let mut types = Vec::new();
    let mut imports = Vec::new();
    let mut memories = Vec::new();
    let mut tables = Vec::new();
    let mut memory_export = None;
    let mut callables_export = None;
    for payload in Parser::new(0).parse_all(wasm) {
        match payload.map_err(invalid)? {
            Payload::Version {
                encoding: wasmparser::Encoding::Component,
                ..
            } => {
                return Err(invalid("expected a core module"));
            }
            Payload::TypeSection(reader) => {
                for ty in reader.into_iter_err_on_gc_types() {
                    types.push(ty.map_err(invalid)?);
                }
            }
            Payload::ImportSection(reader) => {
                for import in reader.into_imports() {
                    imports.push(import.map_err(invalid)?);
                }
            }
            Payload::MemorySection(reader) => {
                for item in reader {
                    memories.push(item.map_err(invalid)?);
                }
            }
            Payload::TableSection(reader) => {
                for item in reader {
                    tables.push(item.map_err(invalid)?.ty);
                }
            }
            Payload::ExportSection(reader) => {
                for export in reader {
                    let export = export.map_err(invalid)?;
                    if export.name == "memory" && export.kind == ExternalKind::Memory {
                        memory_export = Some(export.index);
                    }
                    if export.name == "faber_callables" && export.kind == ExternalKind::Table {
                        callables_export = Some(export.index);
                    }
                }
            }
            _ => {}
        }
    }
    // Imported memories and tables are refused below; preserving their indices here
    // would otherwise make a defined export appear to have the wrong type.
    let imported_memories = imports
        .iter()
        .filter(|i| matches!(i.ty, TypeRef::Memory(_)))
        .count();
    let imported_tables = imports
        .iter()
        .filter(|i| matches!(i.ty, TypeRef::Table(_)))
        .count();
    let memory = memory_export
        .and_then(|i| (i as usize).checked_sub(imported_memories))
        .and_then(|i| memories.get(i))
        .is_some_and(|m| !m.memory64);
    let callables = callables_export
        .and_then(|i| (i as usize).checked_sub(imported_tables))
        .and_then(|i| tables.get(i))
        .is_some_and(|t| !t.table64 && t.element_type == wasmparser::RefType::FUNCREF);
    for import in imports {
        let TypeRef::Func(index) = import.ty else {
            return Err(unresolved(import.module, import.name));
        };
        let allowed = match import.module {
            "faber_rt_v1" => {
                runtime_row(import.name)
                    && (memory
                        || !matches!(
                            import.name,
                            "__faber_rt_v1_text_from_mem" | "__faber_rt_v1_f64_slice_write"
                        ))
            }
            "faber_aggregate" => aggregate_row(import.name),
            module if browser_module(module) => {
                seam_signature(import.name).is_some_and(|(params, results)| {
                    types
                        .get(index as usize)
                        .is_some_and(|ty| ty.params() == params && ty.results() == results)
                        && (import.name != "audio.play" || memory)
                        && (import.name != "audio.on_ended" || callables)
                })
            }
            _ => false,
        };
        if !allowed {
            return Err(unresolved(import.module, import.name));
        }
    }
    // URL paths are data: encode a single basename as a URL segment, then as JS JSON.
    let file = serde_json::to_string(module_file_name).map_err(invalid)?;
    Ok(format!(
        "{BROWSER_HOST}\n{PROVIDERS}\nexport const WASM_MODULE_URL = new URL(encodeURIComponent({file}), import.meta.url);\n\
export async function loadFaber(options = {{}}) {{\n\
  const response = await fetch(WASM_MODULE_URL);\n\
  if (!response.ok) throw new Error(`wasm fetch failed: ${{response.status}}`);\n\
  return instantiateFaber(await response.arrayBuffer(), {{ ...options, seams: options.seams ?? browserSeams(options.browser ?? globalThis) }});\n\
}}\n"
    ))
}

const PROVIDERS: &str = r#"
// Providers receive decoded text, opaque host-resolved objects, and borrowed slices.
export function browserSeams(browser = globalThis) {
  const playback = new WeakMap();
  return {
    dom: {
      scope: selector => browser.document.querySelector(selector),
      text_set: (node, text) => { node.textContent = text; },
    },
    canvas2d: {
      context: canvas => canvas.getContext('2d'),
      fill_rect: (ctx, x, y, w, h) => ctx.fillRect(x, y, w, h),
    },
    audio: {
      context: () => { const AudioContext = browser.AudioContext ?? browser.webkitAudioContext; return new AudioContext(); },
      play: (ctx, samples) => {
        const buffer = ctx.createBuffer(1, samples.length, ctx.sampleRate);
        buffer.getChannelData(0).set(samples);
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        const state = playback.get(ctx) ?? {};
        state.source = source;
        if (state.callback) source.onended = state.callback;
        playback.set(ctx, state);
        source.start();
      },
      on_ended: (ctx, callback) => {
        const state = playback.get(ctx) ?? {};
        state.callback = callback;
        if (state.source) state.source.onended = callback;
        playback.set(ctx, state);
      },
    },
  };
}
"#;

#[cfg(test)]
#[path = "wasm_glue_test.rs"]
mod tests;
