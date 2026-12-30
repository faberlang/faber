//! In-process partitioned sub-agent plugin (`spawn_agent`).
//!
//! Spawns the compiled Faber agent loop on a detached thread inside the same
//! process with a thread-local scoped [`CliDispatch`]: shared resident compiler
//! worker, partitioned [`ToolRegistry`] subset, captured console output, and
//! cooperative pause/resume/cancel via [`TaskControl`].

use crate::hosted::children::{ChildSpec, HostedChildQueue};
use crate::tasks::{TaskControl, TaskOutcome, TaskSupervisor, register_task_tools_filtered};
use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

/// Default recursion depth ceiling for nested `spawn_agent` calls.
pub const DEFAULT_MAX_DEPTH: usize = 2;

/// Default max ReAct steps granted to a spawned sub-agent.
const DEFAULT_CHILD_MAX_STEPS: i64 = 20;

/// Callback invoking the compiled agent entrypoint (`faber_gen_agent::run_from_argv`).
pub type AgentRunner = Arc<dyn Fn(Vec<String>) -> i64 + Send + Sync>;

/// Host configuration shared with [`register_subagent_tool`].
#[derive(Clone)]
pub struct SubagentConfig {
    /// Entrypoint driving the compiled Faber agent loop from argv.
    pub runner: AgentRunner,
    /// Upstream gateway URL inherited by sub-agents (optional).
    pub gateway: Option<String>,
    /// Default model name inherited by sub-agents (optional).
    pub model: Option<String>,
    /// Bearer API key inherited by sub-agents (optional).
    pub api_key: Option<String>,
    /// Current nesting depth (`0` for root agent).
    pub depth: usize,
    /// Maximum allowed nesting depth (`spawn_agent` is omitted when `depth >= max_depth`).
    pub max_depth: usize,
}

impl SubagentConfig {
    /// Create a root sub-agent configuration for `runner`.
    #[must_use]
    pub fn new(runner: AgentRunner) -> Self {
        Self {
            runner,
            gateway: None,
            model: None,
            api_key: None,
            depth: 0,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }

    pub(crate) fn next_depth(&self) -> Self {
        Self {
            runner: Arc::clone(&self.runner),
            gateway: self.gateway.clone(),
            model: self.model.clone(),
            api_key: self.api_key.clone(),
            depth: self.depth + 1,
            max_depth: self.max_depth,
        }
    }
}

/// Register the `spawn_agent` plugin on `dispatch` when `config.depth < config.max_depth`.
pub fn register_subagent_tool(dispatch: &CliDispatch, config: SubagentConfig) {
    if config.depth >= config.max_depth {
        return;
    }
    dispatch.register_tool(Arc::new(SpawnAgentTool {
        parent: Arc::downgrade(&dispatch.inner),
        config,
        hosted: None,
    }));
}

/// Register the same spawn tool with bounded hosted child admission.
pub fn register_hosted_subagent_tool(
    dispatch: &CliDispatch,
    config: SubagentConfig,
    queue: HostedChildQueue,
) {
    if config.depth >= config.max_depth {
        return;
    }
    dispatch.register_tool(Arc::new(SpawnAgentTool {
        parent: Arc::downgrade(&dispatch.inner),
        config,
        hosted: Some(queue),
    }));
}

struct SpawnAgentTool {
    parent: std::sync::Weak<crate::Inner>,
    config: SubagentConfig,
    hosted: Option<HostedChildQueue>,
}

impl AgentTool for SpawnAgentTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "spawn_agent".to_owned(),
            description: "Start a detached sub-agent and return its task ID. A read-only parent cannot grant writes.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_instructions": { "type": "string", "minLength": 1 },
                    "allowed_tools": { "type": "array", "items": { "type": "string" } },
                    "read_only": { "type": "boolean", "default": true },
                    "notify_on_completion": { "type": "boolean", "default": true },
                    "max_agent_turns": { "type": "integer", "minimum": 1, "default": DEFAULT_CHILD_MAX_STEPS }
                },
                "required": ["task_instructions"]
            }),
            annotations: ToolAnnotations::read_only("Spawn Sub-Agent"),
        }
    }

    fn manages_own_task(&self) -> bool {
        true
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let Some(prompt) = arguments
            .get("task_instructions")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(ToOwned::to_owned)
        else {
            return Err("missing required argument: task_instructions".to_owned());
        };
        let requested_read_only = arguments
            .get("read_only")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let child_read_only = ctx.read_only || requested_read_only;
        let notify = arguments
            .get("notify_on_completion")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let max_steps = arguments
            .get("max_agent_turns")
            .and_then(Value::as_i64)
            .filter(|steps| *steps > 0)
            .unwrap_or(DEFAULT_CHILD_MAX_STEPS);
        let allowed_tools: Option<Vec<String>> = match arguments.get("allowed_tools") {
            None | Some(Value::Null) => None,
            Some(Value::Array(items)) => {
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let Some(name) = item.as_str() else {
                        return Err(
                            "argument 'allowed_tools' must be an array of strings".to_owned()
                        );
                    };
                    names.push(name.to_owned());
                }
                Some(names)
            }
            Some(_) => {
                return Err("argument 'allowed_tools' must be an array of strings".to_owned());
            }
        };

        let parent = CliDispatch {
            inner: self.parent.upgrade().ok_or("parent session closed")?,
        };
        let mut config = self.config.clone();
        let child_tasks = TaskSupervisor::new();
        let child_id = child_tasks.agent_id()?;
        let owner_id = ctx.tasks.agent_id()?;
        let task_id = if let Some(queue) = &self.hosted {
            // The hosted provider owns credentials; they never enter a queued spec.
            config.api_key = None;
            let (task_id, control, done) =
                ctx.tasks
                    .reserve_tracked("spawn_agent", notify, false, false)?;
            let spec = ChildSpec {
                parent,
                child_tasks,
                config,
                control,
                child_read_only,
                allowed_tools,
                max_steps,
                prompt,
                owner: ctx.tasks.clone(),
                task_id,
                done,
                queue: queue.clone(),
            };
            if let Err(error) = queue.submit(spec) {
                ctx.tasks.discard_reserved(task_id);
                return Err(error);
            }
            task_id
        } else {
            ctx.tasks
                .spawn_detached("spawn_agent", notify, move |control: TaskControl| {
                    run_child_agent(
                        &parent,
                        child_tasks,
                        &config,
                        control,
                        child_read_only,
                        allowed_tools.as_deref(),
                        max_steps,
                        prompt,
                    )
                })?
        };

        Ok(json!({
            "task_id": task_id.to_string(),
            "owner_id": owner_id.to_string(),
            "agent_id": child_id.to_string(),
            "status": "running",
            "notify": notify,
            "read_only": child_read_only,
        })
        .to_string())
    }
}

pub(crate) fn build_child_argv(
    config: &SubagentConfig,
    child_read_only: bool,
    max_steps: i64,
    prompt: String,
) -> Vec<String> {
    let mut argv = Vec::new();
    if let Some(gateway) = &config.gateway {
        argv.push("--gateway".to_owned());
        argv.push(gateway.clone());
    }
    if let Some(model) = &config.model {
        argv.push("--model".to_owned());
        argv.push(model.clone());
    }
    if let Some(api_key) = &config.api_key {
        argv.push("--api-key".to_owned());
        argv.push(api_key.clone());
    }
    argv.push("--max-steps".to_owned());
    argv.push(max_steps.to_string());
    if child_read_only {
        argv.push("--read-only".to_owned());
    }
    argv.push(prompt);
    argv
}

fn run_child_agent(
    parent: &CliDispatch,
    child_tasks: TaskSupervisor,
    config: &SubagentConfig,
    control: TaskControl,
    child_read_only: bool,
    allowed_tools: Option<&[String]>,
    max_steps: i64,
    prompt: String,
) -> TaskOutcome {
    if control.is_cancelled() {
        return TaskOutcome::Cancelled;
    }
    let stdout_buf = Arc::new(Mutex::new(String::new()));
    let stderr_buf = Arc::new(Mutex::new(String::new()));
    let child = parent.fork_with_tasks(
        child_read_only,
        allowed_tools,
        control.clone(),
        Arc::clone(&stdout_buf),
        Arc::clone(&stderr_buf),
        child_tasks,
    );
    register_task_tools_filtered(&child, allowed_tools);
    let next_config = config.next_depth();
    let allow_nested_spawn =
        allowed_tools.is_none_or(|names| names.iter().any(|name| name == "spawn_agent"));
    if allow_nested_spawn {
        register_subagent_tool(&child, next_config);
    }

    let argv = build_child_argv(config, child_read_only, max_steps, prompt);
    let runner = Arc::clone(&config.runner);
    let exit_code = faber::stdout::with_thread_capture(
        Arc::clone(&stdout_buf),
        Arc::clone(&stderr_buf),
        || faber::with_thread_host_dispatch(Arc::new(child.clone()), || runner(argv)),
    );
    if !child.tasks().shutdown(std::time::Duration::from_secs(5)) {
        return TaskOutcome::ShutdownUnconfirmed("sub-agent shutdown unconfirmed".to_owned());
    }

    if control.cancellation_observed() && exit_code == 0 {
        return TaskOutcome::Cancelled;
    }
    let stdout = match stdout_buf.lock() {
        Ok(guard) => guard.trim().to_owned(),
        Err(poisoned) => poisoned.into_inner().trim().to_owned(),
    };
    let stderr = match stderr_buf.lock() {
        Ok(guard) => guard.trim().to_owned(),
        Err(poisoned) => poisoned.into_inner().trim().to_owned(),
    };
    if exit_code == 0 {
        TaskOutcome::Completed(stdout)
    } else if !stderr.is_empty() {
        TaskOutcome::Failed(format!(
            "sub-agent exited with status {exit_code}: {stderr}"
        ))
    } else {
        TaskOutcome::Failed(format!("sub-agent exited with status {exit_code}"))
    }
}
