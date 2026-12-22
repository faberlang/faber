//! Rendering of target-neutral worker policy in generated Go source.

use radix_codegen_shared::HostWorkerCount;

/// Add a fixed or runtime-default worker budget to the emitted Go program.
#[must_use]
pub fn with_host_worker_count(mut code: String, count: HostWorkerCount) -> String {
    let expression = match count {
        HostWorkerCount::RuntimeDefault => {
            if !code.lines().any(|line| {
                let line = line.trim();
                line == "\"runtime\""
                    || line.starts_with("import \"runtime\"")
                    || line.starts_with("runtime \"runtime\"")
            }) && let Some(package_start) = code.find("package ")
                && let Some(package_end) = code[package_start..]
                    .find('\n')
                    .map(|offset| package_start + offset)
            {
                code.insert_str(package_end + 1, "\nimport \"runtime\"\n");
            }
            "func() int { cores := runtime.NumCPU(); if cores < 2 { return 1 }; return cores / 2 }()".to_owned()
        }
        HostWorkerCount::Fixed(workers) => workers.get().to_string(),
    };
    format!(
        "{code}\n// Worker budget selected by faber; no environment override.\nvar faberGeneratedWorkerCount = {expression}\n"
    )
}

#[cfg(test)]
#[path = "host_worker_count_test.rs"]
mod tests;
