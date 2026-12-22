//! Self-contained Node ESM artifact builder with embedded `@faber/runtime`
//! sources and virtual multi-module resolution via `node:module`'s `registerHooks`.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

/// Build a single-module TypeScript program into a standalone Node ESM script.
///
/// # Errors
///
/// Returns an error string when the program uses unsupported imports/features or
/// when Node TypeScript stripping fails.
pub fn build(code: &str) -> Result<String, String> {
    let mut modules = BTreeMap::new();
    modules.insert("faber:///entry.ts".to_owned(), code.to_owned());
    build_modules("faber:///entry.ts", &modules)
}

/// Build one or more virtual TypeScript modules (`faber:///...`) into a single
/// self-contained executable Node ESM script.
///
/// # Errors
///
/// Returns an error string when any module uses unsupported external imports or
/// runtime features, or when Node's `stripTypeScriptTypes` transform fails.
pub fn build_modules(
    entry_url: &str,
    modules: &BTreeMap<String, String>,
) -> Result<String, String> {
    if !modules.contains_key(entry_url) {
        return Err(format!("missing entry module `{entry_url}`"));
    }
    for (url, code) in modules {
        validate_module_source(url, code)?;
    }

    let mut files: BTreeMap<String, &str> = BTreeMap::new();
    for &(url, src) in embedded_runtime_files() {
        files.insert(url.to_owned(), src);
    }
    for (url, code) in modules {
        files.insert(url.clone(), code.as_str());
    }

    let transform = r#"const fs = require('node:fs');
const {stripTypeScriptTypes} = require('node:module');
if (!stripTypeScriptTypes) throw Error('Node does not provide stripTypeScriptTypes');
const input = JSON.parse(fs.readFileSync(0,'utf8'));
const result = {};
for (const [key, value] of Object.entries(input)) result[key] = stripTypeScriptTypes(value, {mode:'transform'});
process.stdout.write(JSON.stringify(result));"#;
    let mut child = Command::new("node")
        .arg("-e")
        .arg(transform)
        .env("NODE_NO_WARNINGS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start Node: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("missing Node stdin")?
        .write_all(
            serde_json::to_string(&files)
                .map_err(|e| e.to_string())?
                .as_bytes(),
        )
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "Node TypeScript transform failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let transformed: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let entry_json = serde_json::to_string(entry_url).map_err(|e| e.to_string())?;
    Ok(format!(
        r##"#!/usr/bin/env node
import {{registerHooks}} from 'node:module';
const files={transformed};
registerHooks({{resolve(s,c,next){{let u;if(s==='@faber/runtime')u='faber:///runtime/node.ts';else if(s.startsWith('@faber/runtime/'))u='faber:///runtime/'+s.slice(15)+'.ts';else if(s.startsWith('.')&&c.parentURL?.startsWith('faber:')){{u=new URL(s,c.parentURL).href;if(files[u]===undefined&&u.endsWith('.js'))u=u.slice(0,-3)+'.ts';if(files[u]===undefined&&!u.endsWith('.ts'))u=u+'.ts';if(files[u]===undefined&&s.startsWith('./')){{const flat='faber:///pkg/'+(s.slice(2).endsWith('.js')?s.slice(2,-3)+'.ts':s.slice(2));if(files[flat]!==undefined)u=flat;}}}}if(u&&files[u]!==undefined)return {{url:u,shortCircuit:true}};return next(s,c)}},load(u,c,next){{if(files[u]!==undefined)return {{format:'module',source:files[u],shortCircuit:true}};return next(u,c)}}}});
await import({entry_json});
"##
    ))
}

fn validate_module_source(url: &str, code: &str) -> Result<(), String> {
    if code.contains("lane_launch") || code.contains("leaf.") {
        return Err(
            "worker and leaf runtimes are not yet supported in standalone artifacts".into(),
        );
    }
    if code.contains("import(") {
        return Err("dynamic imports are not supported in standalone artifacts".into());
    }
    for line in code
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("import "))
    {
        let Some(spec) = extract_import_specifier(line) else {
            continue;
        };
        let allowed = spec == "@faber/runtime"
            || spec.starts_with("@faber/runtime/")
            || spec.starts_with("./")
            || spec.starts_with("../")
            || spec.starts_with("node:");
        if !allowed {
            return Err(format!(
                "unsupported external import in standalone artifact `{url}`: {line}"
            ));
        }
    }
    Ok(())
}

fn extract_import_specifier(line: &str) -> Option<&str> {
    let rest = match line.rfind(" from ") {
        Some(at) => &line[at + " from ".len()..],
        None => line.strip_prefix("import ")?,
    };
    let rest = rest.trim().trim_end_matches(';').trim();
    let quote = rest.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let inner = &rest[1..];
    let close = inner.find(quote)?;
    Some(&inner[..close])
}

fn embedded_runtime_files() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "faber:///runtime/atomic.ts",
            include_str!("../runtime/atomic.ts"),
        ),
        (
            "faber:///runtime/console.ts",
            include_str!("../runtime/console.ts"),
        ),
        ("faber:///runtime/dec.ts", include_str!("../runtime/dec.ts")),
        (
            "faber:///runtime/display.ts",
            include_str!("../runtime/display.ts"),
        ),
        ("faber:///runtime/dup.ts", include_str!("../runtime/dup.ts")),
        (
            "faber:///runtime/exact.ts",
            include_str!("../runtime/exact.ts"),
        ),
        (
            "faber:///runtime/float.ts",
            include_str!("../runtime/float.ts"),
        ),
        (
            "faber:///runtime/format.ts",
            include_str!("../runtime/format.ts"),
        ),
        (
            "faber:///runtime/index.ts",
            include_str!("../runtime/index.ts"),
        ),
        ("faber:///runtime/inf.ts", include_str!("../runtime/inf.ts")),
        (
            "faber:///runtime/instans.ts",
            include_str!("../runtime/instans.ts"),
        ),
        (
            "faber:///runtime/intervallum.ts",
            include_str!("../runtime/intervallum.ts"),
        ),
        (
            "faber:///runtime/json.ts",
            include_str!("../runtime/json.ts"),
        ),
        (
            "faber:///runtime/lane_launch.ts",
            include_str!("../runtime/lane_launch.ts"),
        ),
        (
            "faber:///runtime/leaf/browser.ts",
            include_str!("../runtime/leaf/browser.ts"),
        ),
        (
            "faber:///runtime/leaf/clock.ts",
            include_str!("../runtime/leaf/clock.ts"),
        ),
        (
            "faber:///runtime/leaf/entropy.ts",
            include_str!("../runtime/leaf/entropy.ts"),
        ),
        (
            "faber:///runtime/leaf/fs.ts",
            include_str!("../runtime/leaf/fs.ts"),
        ),
        (
            "faber:///runtime/leaf/http.ts",
            include_str!("../runtime/leaf/http.ts"),
        ),
        (
            "faber:///runtime/leaf/http_wire.ts",
            include_str!("../runtime/leaf/http_wire.ts"),
        ),
        (
            "faber:///runtime/leaf/index.ts",
            include_str!("../runtime/leaf/index.ts"),
        ),
        (
            "faber:///runtime/leaf/process.ts",
            include_str!("../runtime/leaf/process.ts"),
        ),
        (
            "faber:///runtime/leaf/process_worker.ts",
            include_str!("../runtime/leaf/process_worker.ts"),
        ),
        (
            "faber:///runtime/leaf/tcp.ts",
            include_str!("../runtime/leaf/tcp.ts"),
        ),
        (
            "faber:///runtime/leaf/tcp_worker.ts",
            include_str!("../runtime/leaf/tcp_worker.ts"),
        ),
        (
            "faber:///runtime/leaf/websocket.ts",
            include_str!("../runtime/leaf/websocket.ts"),
        ),
        (
            "faber:///runtime/leaf/websocket_worker.ts",
            include_str!("../runtime/leaf/websocket_worker.ts"),
        ),
        (
            "faber:///runtime/leaf/wire.ts",
            include_str!("../runtime/leaf/wire.ts"),
        ),
        (
            "faber:///runtime/matrix.ts",
            include_str!("../runtime/matrix.ts"),
        ),
        (
            "faber:///runtime/modulus.ts",
            include_str!("../runtime/modulus.ts"),
        ),
        (
            "faber:///runtime/node.ts",
            include_str!("../runtime/node.ts"),
        ),
        (
            "faber:///runtime/order.ts",
            include_str!("../runtime/order.ts"),
        ),
        (
            "faber:///runtime/regex.ts",
            include_str!("../runtime/regex.ts"),
        ),
        (
            "faber:///runtime/result.ts",
            include_str!("../runtime/result.ts"),
        ),
        (
            "faber:///runtime/routes.ts",
            include_str!("../runtime/routes.ts"),
        ),
        (
            "faber:///runtime/sermo.ts",
            include_str!("../runtime/sermo.ts"),
        ),
        (
            "faber:///runtime/sparsa.ts",
            include_str!("../runtime/sparsa.ts"),
        ),
        (
            "faber:///runtime/stdin.ts",
            include_str!("../runtime/stdin.ts"),
        ),
        (
            "faber:///runtime/tensor.ts",
            include_str!("../runtime/tensor.ts"),
        ),
        (
            "faber:///runtime/trap.ts",
            include_str!("../runtime/trap.ts"),
        ),
        (
            "faber:///runtime/tuple.ts",
            include_str!("../runtime/tuple.ts"),
        ),
        (
            "faber:///runtime/valor.ts",
            include_str!("../runtime/valor.ts"),
        ),
        (
            "faber:///runtime/variant.ts",
            include_str!("../runtime/variant.ts"),
        ),
        (
            "faber:///runtime/vector.ts",
            include_str!("../runtime/vector.ts"),
        ),
    ]
}
