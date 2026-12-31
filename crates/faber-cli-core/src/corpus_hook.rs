//! Process-wide dispatch hook registering the `faber-corpus` command and worker entry points.
//!
//! `faber-cli-core` owns CLI argument parsing and shared runtime plumbing without compiling
//! the 37k-LOC corpus runner and mesh worker suite. The outer `faber` product facade installs
//! these callbacks from `faber-corpus` before launching `run_cli`.

use std::ffi::OsString;
use std::sync::OnceLock;

/// Corpus command and internal worker callbacks supplied by `faber-corpus`.
#[derive(Clone, Copy)]
pub struct CorpusHooks {
    pub cmd_corpus: fn(&crate::cli::CorpusArgs),
    pub metal_worker_run: fn() -> Result<(), String>,
    pub unified_worker_run: fn() -> Result<(), String>,
    pub compile_worker_run_from_args: fn(&[OsString]) -> Result<(), String>,
}

static CORPUS_HOOKS: OnceLock<CorpusHooks> = OnceLock::new();

/// Install the process-wide `faber-corpus` callbacks (idempotent).
pub fn install(hooks: CorpusHooks) {
    CORPUS_HOOKS.get_or_init(|| hooks);
}

/// Dispatch `faber corpus ...` through the installed corpus hook.
pub(crate) fn run_cmd_corpus(args: &crate::cli::CorpusArgs) {
    match CORPUS_HOOKS.get() {
        Some(hooks) => (hooks.cmd_corpus)(args),
        None => {
            eprintln!("error: `faber corpus` is not linked into this binary");
            crate::exit_status::exit_software();
        }
    }
}

/// Dispatch `--internal-metal-worker` through the installed corpus hook.
pub(crate) fn run_metal_worker() -> Result<(), String> {
    run_metal_worker_from(&CORPUS_HOOKS)
}

fn run_metal_worker_from(slot: &OnceLock<CorpusHooks>) -> Result<(), String> {
    match slot.get() {
        Some(hooks) => (hooks.metal_worker_run)(),
        None => Err("metal worker is not linked into this binary".to_owned()),
    }
}

/// Dispatch `--internal-corpus-worker` through the installed corpus hook.
pub(crate) fn run_unified_worker() -> Result<(), String> {
    run_unified_worker_from(&CORPUS_HOOKS)
}

fn run_unified_worker_from(slot: &OnceLock<CorpusHooks>) -> Result<(), String> {
    match slot.get() {
        Some(hooks) => (hooks.unified_worker_run)(),
        None => Err("corpus worker is not linked into this binary".to_owned()),
    }
}

/// Dispatch `--internal-corpus-compile-worker` through the installed corpus hook.
pub(crate) fn run_compile_worker(args: &[OsString]) -> Result<(), String> {
    run_compile_worker_from(&CORPUS_HOOKS, args)
}

fn run_compile_worker_from(slot: &OnceLock<CorpusHooks>, args: &[OsString]) -> Result<(), String> {
    match slot.get() {
        Some(hooks) => (hooks.compile_worker_run_from_args)(args),
        None => Err("corpus compile worker is not linked into this binary".to_owned()),
    }
}

#[cfg(test)]
#[path = "corpus_hook_test.rs"]
mod corpus_hook_test;
