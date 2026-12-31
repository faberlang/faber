//! Process-wide dispatch hook registering the `faber-device-cli` command entry points.
//!
//! `faber-cli-core` owns CLI argument parsing and shared host runtime plumbing without linking
//! `faber-device-runtime`, `faber-cluster-runtime`, `radix-kir`, or `radix-kir-lower`. The outer
//! `faber` product facade installs these callbacks from `faber-device-cli` when `run` and
//! `device-runtime` are enabled.

use std::ffi::OsString;
use std::sync::OnceLock;

use crate::cli_surface::{
    BuildArgs, CheckArgs, ControllerArgs, DeviceKernelsArgs, EmitArgs, RunArgs, TestArgs,
    WorkerArgs,
};

/// In-tree device, GPU, and cluster CLI command callbacks supplied by `faber-device-cli`.
#[derive(Clone, Copy)]
pub struct DeviceCliHooks {
    pub cmd_run: fn(&RunArgs),
    pub cmd_test: fn(&TestArgs),
    pub cmd_shell_raw: fn(&[OsString]),
    pub cmd_debug_device_kernels: fn(&DeviceKernelsArgs),
    pub cmd_build_metal_text: fn(&BuildArgs),
    pub cmd_worker: fn(&WorkerArgs),
    pub cmd_controller: fn(&ControllerArgs),
    pub cmd_emit_ptx: fn(&EmitArgs, &radix::module::driver::DiagnosticPolicy),
    pub cmd_emit_metal_text: fn(&EmitArgs, &radix::module::driver::DiagnosticPolicy),
    pub cmd_check_device: fn(CheckArgs),
}

static DEVICE_CLI_HOOKS: OnceLock<DeviceCliHooks> = OnceLock::new();

/// Install the process-wide `faber-device-cli` callbacks (idempotent).
pub fn install(hooks: DeviceCliHooks) {
    DEVICE_CLI_HOOKS.get_or_init(|| hooks);
}

/// Whether in-tree device CLI callbacks are installed in this process.
pub fn is_installed() -> bool {
    DEVICE_CLI_HOOKS.get().is_some()
}

fn require_hooks_from<'a>(
    slot: &'a OnceLock<DeviceCliHooks>,
    command: &str,
) -> Result<&'a DeviceCliHooks, String> {
    slot.get().ok_or_else(|| {
        format!("`{command}` requires the device runtime, which is not linked into this binary")
    })
}

fn require_hooks(command: &str) -> &'static DeviceCliHooks {
    match require_hooks_from(&DEVICE_CLI_HOOKS, command) {
        Ok(hooks) => hooks,
        Err(message) => {
            eprintln!("error: {message}");
            crate::exit_status::exit_software();
        }
    }
}

pub(crate) fn run_cmd_run(args: &RunArgs) {
    (require_hooks("faber run").cmd_run)(args);
}

pub(crate) fn run_cmd_test(args: &TestArgs) {
    (require_hooks("faber test").cmd_test)(args);
}

pub(crate) fn run_cmd_shell_raw(raw: &[OsString]) {
    (require_hooks("faber shell").cmd_shell_raw)(raw);
}

pub(crate) fn run_cmd_debug_device_kernels(args: &DeviceKernelsArgs) {
    (require_hooks("faber debug device-kernels").cmd_debug_device_kernels)(args);
}

pub(crate) fn run_cmd_build_metal_text(args: &BuildArgs) {
    (require_hooks("faber build --target metal-text").cmd_build_metal_text)(args);
}

pub(crate) fn run_cmd_worker(args: &WorkerArgs) {
    (require_hooks("faber worker").cmd_worker)(args);
}

pub(crate) fn run_cmd_controller(args: &ControllerArgs) {
    (require_hooks("faber controller").cmd_controller)(args);
}

pub(crate) fn run_cmd_emit_ptx(
    args: &EmitArgs,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) {
    (require_hooks("faber emit --target ptx-text").cmd_emit_ptx)(args, diagnostic_policy);
}

pub(crate) fn run_cmd_emit_metal_text(
    args: &EmitArgs,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) {
    (require_hooks("faber emit --target metal-text").cmd_emit_metal_text)(args, diagnostic_policy);
}

pub(crate) fn run_cmd_check_device(args: CheckArgs) {
    (require_hooks("faber check --device").cmd_check_device)(args);
}

#[cfg(test)]
#[path = "device_hook_test.rs"]
mod device_hook_test;
