//! Rendering of target-neutral worker policy in generated TypeScript source.

use radix_codegen_shared::{HostEnvironment, HostWorkerCount};

/// Add a fixed or runtime-default worker budget to the emitted TypeScript program.
#[must_use]
pub fn with_host_worker_count(code: String, count: HostWorkerCount) -> String {
    with_host_worker_count_for(code, count, HostEnvironment::Process)
}

/// Add a worker budget with the spelling selected by the host environment.
///
/// The process host keeps the `node:os` prelude. The browser host has neither
/// `node:` imports nor `process`, so it reads `navigator.hardwareConcurrency`.
#[must_use]
pub fn with_host_worker_count_for(
    mut code: String,
    count: HostWorkerCount,
    environment: HostEnvironment,
) -> String {
    if environment == HostEnvironment::Process {
        let expression = match count {
            HostWorkerCount::RuntimeDefault => {
                "Math.max(1, Math.floor((faberAvailableParallelism?.() ?? faberCpus().length) / 2))"
                    .to_owned()
            }
            HostWorkerCount::Fixed(workers) => workers.get().to_string(),
        };
        let prefix = format!(
            "// @ts-ignore TS2307: the corpus build does not install Node's type declarations.\nimport {{ availableParallelism as faberAvailableParallelism, cpus as faberCpus }} from \"node:os\";\n// Worker budget selected by faber; no environment override.\nconst faberGeneratedWorkerCount: number = {expression};\n\n"
        );
        code.insert_str(0, &prefix);
        return code;
    }

    let expression = match count {
        HostWorkerCount::RuntimeDefault => {
            "Math.max(1, Math.floor((((globalThis as any).navigator?.hardwareConcurrency ?? 2)) / 2))"
                .to_owned()
        }
        HostWorkerCount::Fixed(workers) => workers.get().to_string(),
    };
    let prefix = format!(
        "// Worker budget selected by faber; no environment override.\nconst faberGeneratedWorkerCount: number = {expression};\n\n"
    );
    code.insert_str(0, &prefix);
    code
}

#[cfg(test)]
#[path = "host_worker_count_test.rs"]
mod tests;
