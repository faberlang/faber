//! In-process Stage-2 library wrapper for the pure-Faber `haskell` emitter.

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

const TARGET: &str = "haskell";

/// In-process emitter adapter for the Stage-1-generated `haskell` emitter.
pub struct Emitter;

/// Global static plugin instance registered by `faber-bundle`.
pub static PLUGIN: Emitter = Emitter;

impl faber_emitter_api::InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        TARGET
    }

    fn invoke(
        &self,
        args: &[String],
        stdin: &mut dyn std::io::Read,
    ) -> faber_emitter_api::PluginOutput {
        let Some(cmd) = args.first().map(String::as_str) else {
            return faber_emitter_api::PluginOutput::err(
                64,
                format!("usage: faber-emit-{TARGET} <capabilities | emit [path|-]>\n").into_bytes(),
            );
        };

        if cmd == "capabilities" || cmd == "--capabilities" {
            let json = capabilities_json();
            if json.is_empty() {
                let res = emit_document(String::new());
                let status = i32::try_from(res.status).unwrap_or(69);
                return faber_emitter_api::PluginOutput::err(
                    status,
                    format!("{}\n", res.refusal_json).into_bytes(),
                );
            }
            return faber_emitter_api::PluginOutput::ok(format!("{json}\n").into_bytes());
        }

        if cmd != "emit" {
            return faber_emitter_api::PluginOutput::err(
                64,
                format!("usage: faber-emit-{TARGET} <capabilities | emit [path|-]>\n").into_bytes(),
            );
        }

        let document = match args.get(1).map(String::as_str) {
            Some(path) if path != "-" => match std::fs::read_to_string(path) {
                Ok(text) => text,
                Err(err) => {
                    return faber_emitter_api::PluginOutput::err(
                        66,
                        io_refusal_line(&format!("failed to read {path}: {err}")).into_bytes(),
                    );
                }
            },
            _ => {
                let mut text = String::new();
                if let Err(err) = stdin.read_to_string(&mut text) {
                    return faber_emitter_api::PluginOutput::err(
                        66,
                        io_refusal_line(&format!("failed to read stdin: {err}")).into_bytes(),
                    );
                }
                text
            }
        };

        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emit_document(document))) {
            Ok(result) if result.ok => {
                faber_emitter_api::PluginOutput::ok(result.output.into_bytes())
            }
            Ok(result) => {
                let status = i32::try_from(result.status).unwrap_or(1);
                faber_emitter_api::PluginOutput::err(
                    status,
                    format!("{}\n", result.refusal_json).into_bytes(),
                )
            }
            Err(payload) => {
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "runtime trap".to_owned());
                faber_emitter_api::PluginOutput::err(
                    1,
                    format!("internal {TARGET} emitter trap: {message}\n").into_bytes(),
                )
            }
        }
    }
}

fn io_refusal_line(message: &str) -> String {
    let mut escaped = String::with_capacity(message.len());
    for ch in message.chars() {
        match ch {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if c.is_control() => escaped.push(' '),
            c => escaped.push(c),
        }
    }
    format!(
        "{{\"kind\":\"refusal\",\"category\":\"io\",\"issue\":\"{TARGET}_io_error\",\"target\":\"{TARGET}\",\"shape\":\"io\",\"message\":\"{escaped}\"}}\n"
    )
}
