//! Rendering of target-neutral worker policy in generated Python source.

use radix_codegen_shared::HostWorkerCount;

/// Add a fixed or runtime-default worker budget to the emitted Python program.
#[must_use]
pub fn with_host_worker_count(code: String, count: HostWorkerCount) -> String {
    let expression = match count {
        HostWorkerCount::RuntimeDefault => {
            "max(1, (__import__('os').cpu_count() or 1) // 2)".to_owned()
        }
        HostWorkerCount::Fixed(workers) => workers.get().to_string(),
    };
    let prefix = format!(
        "# Worker budget selected by faber; no environment override.\n_FABER_WORKER_COUNT = {expression}\n\n"
    );
    let mut code = code;
    code.insert_str(0, &prefix);
    code
}

#[cfg(test)]
#[path = "host_worker_count_test.rs"]
mod tests;
