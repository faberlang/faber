//! Device-aware execution via the same Faber CLI that the host selected.

use crate::workspace_tools::resolve_existing_path;
use crate::{AgentTool, CliDispatch, CliToolConfig, ToolCtx};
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
            description: "Run a workspace file or package with host permissions and return status, stdout and stderr.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "minLength": 1 },
                    "device": { "type": "string", "enum": ["cpu", "metal", "cuda", "amd"] },
                    "cpu_threads": { "type": "integer", "minimum": 1, "maximum": u32::MAX },
                    "device_partitions": { "type": "integer", "minimum": 1, "maximum": u32::MAX },
                    "program_args": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["path"],
                "additionalProperties": false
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
        self.call_controlled(ctx, args, &crate::ToolInvocation::default())
    }

    fn call_controlled(
        &self,
        _ctx: &ToolCtx,
        args: &Value,
        invocation: &crate::ToolInvocation,
    ) -> Result<String, String> {
        if let Some(fields) = args.as_object() {
            for name in fields.keys() {
                if !matches!(
                    name.as_str(),
                    "path" | "device" | "cpu_threads" | "device_partitions" | "program_args"
                ) {
                    return Err(format!("unknown run argument: {name}"));
                }
            }
        }
        let mut cmd = self.0.command("run")?;
        if let Some(home) = &self.0.library_home {
            cmd.arg("--library-home").arg(home);
        }
        if let Some(locale) = &self.0.diagnostics_locale {
            cmd.arg("--diagnostics-locale").arg(locale);
        }
        device_options(&mut cmd, args)?;

        let raw = args
            .get("path")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("path must be a non-empty workspace path")?;
        let path = resolve_existing_path(&self.0.roots, raw)?;
        if !path.is_file() && !path.is_dir() {
            return Err("path must be a regular file or directory".into());
        }
        cmd.arg(&path);
        let target = json!({"path":self.0.roots.display_relative(&path)});
        if let Some(values) = args.get("program_args") {
            let values = values
                .as_array()
                .ok_or("program_args must be an array of strings")?;
            cmd.arg("--");
            for value in values {
                cmd.arg(
                    value
                        .as_str()
                        .ok_or("program_args must be an array of strings")?,
                );
            }
        }
        let result = self
            .0
            .execute(cmd, invocation.control.as_ref(), &invocation.processes)
            .map_err(|error| error.to_string())?;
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
    for (key, flag) in [
        ("cpu_threads", "--threads"),
        ("device_partitions", "--partitions"),
    ] {
        if let Some(value) = args.get(key) {
            let count = value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{key} must be a positive 32-bit integer"))?;
            cmd.arg(flag).arg(count.to_string());
        }
    }
    Ok(())
}
