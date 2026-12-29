//! Device-aware execution via the same Faber CLI that the host selected.
//! Only a memory snapshot receives a temporary source path. A workspace
//! target retains ordinary package discovery and relative import resolution.

use crate::workspace_tools::resolve_existing_path;
use crate::{AgentTool, CliDispatch, CliToolConfig, ToolCtx, memory};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::process::Command;
use std::sync::Arc;

/// Register execution separately so an embedding host can omit this capability.
pub fn register_run_tool(dispatch: &CliDispatch, config: CliToolConfig) {
    dispatch.register_tool(Arc::new(RunTool(config)));
}

#[cfg(test)]
#[path = "run_tool_test.rs"]
mod run_tool_test;

struct RunTool(CliToolConfig);

impl AgentTool for RunTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "faber_run".to_owned(),
            description: "Execute Faber code via faber run. Choose exactly one workspace path or a key saved with memory_put in an earlier batch. Returns exit status, stdout and stderr including device diagnostics. Programs have host process permissions.".into(),
            input_schema: json!({
                "type":"object",
                "properties":{
                    "key":{"type":"string","description":"Session key holding a standalone Faber program. A private temporary .fab snapshot is used only for this run."},
                    "path":{"type":"string","description":"Workspace source file or package directory."},
                    "device":{"type":"string","enum":["cpu","metal","cuda","amd"],"description":"Explicit kernel backend. Omit to use the CLI default or package settings."},
                    "threads":{"type":"integer","minimum":1,"description":"CPU workers."},
                    "partitions":{"type":"integer","minimum":1,"description":"Device partitions."},
                    "args":{"type":"array","items":{"type":"string"},"description":"Program arguments after --."}
                },
                "required":[]
            }),
            annotations: ToolAnnotations {
                title: Some("Run Faber".to_owned()),
                read_only_hint: Some(false),
                destructive_hint: Some(true),
                idempotent_hint: Some(false),
                open_world_hint: Some(true),
            },
        }
    }

    fn call(&self, ctx: &ToolCtx, args: &Value) -> Result<String, String> {
        let mut cmd = self.0.command("run")?;
        if let Some(home) = &self.0.library_home {
            cmd.arg("--library-home").arg(home);
        }
        if let Some(locale) = &self.0.diagnostics_locale {
            cmd.arg("--diagnostics-locale").arg(locale);
        }
        device_options(&mut cmd, args)?;

        // Keep the guard in the parent. Compilation failure, a program exit or
        // a killed CLI cannot bypass cleanup by exiting the child process.
        let scratch;
        let target = match (args.get("key"), args.get("path")) {
            (Some(_), None) => {
                let key = memory::key(args)?;
                let source = ctx.memory.get(key)?;
                let mut builder = tempfile::Builder::new();
                builder.prefix("faber-agent-");
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    builder.permissions(std::fs::Permissions::from_mode(0o700));
                }
                scratch = builder
                    .tempdir()
                    .map_err(|e| format!("cannot create private run directory: {e}"))?;
                let path = scratch.path().join("main.fab");
                std::fs::write(&path, source.as_bytes())
                    .map_err(|e| format!("cannot stage draft: {e}"))?;
                cmd.arg("--no-ir-cache").arg(path);
                json!({"key":key})
            }
            (None, Some(Value::String(raw))) => {
                let path = resolve_existing_path(&self.0.roots, raw)?;
                if !path.is_file() && !path.is_dir() {
                    return Err("path must be a regular file or directory".into());
                }
                cmd.arg(&path);
                json!({"path":self.0.roots.display_relative(&path)})
            }
            _ => return Err("provide exactly one of 'key' or 'path' as a string".into()),
        };
        if let Some(values) = args.get("args") {
            let values = values
                .as_array()
                .ok_or("args must be an array of strings")?;
            cmd.arg("--");
            for value in values {
                cmd.arg(value.as_str().ok_or("args must be an array of strings")?);
            }
        }
        let result = self.0.execute(cmd)?;
        let report = json!({
            "target":target,
            "requested_device":args.get("device"),
            "success":result.status.is_some_and(|s|s.success()),
            "exit_code":result.status.and_then(|s|s.code()),
            "timed_out":result.status.is_none(),
            "stdout":result.stdout.text,
            "stderr":result.stderr.text,
            "stdout_truncated":result.stdout.truncated,
            "stderr_truncated":result.stderr.truncated
        });
        Ok(report.to_string())
    }
}

fn device_options(cmd: &mut Command, args: &Value) -> Result<(), String> {
    if let Some(device) = args.get("device") {
        match device.as_str() {
            Some(name @ ("cpu" | "metal" | "cuda" | "amd")) => {
                cmd.arg("--device").arg(name);
            }
            _ => return Err("device must be cpu, metal, cuda or amd".into()),
        }
    }
    for key in ["threads", "partitions"] {
        if let Some(value) = args.get(key) {
            let count = value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{key} must be a positive 32-bit integer"))?;
            cmd.arg(format!("--{key}")).arg(count.to_string());
        }
    }
    Ok(())
}
