//! Rendering of target-neutral worker policy in generated Swift source.

use radix_codegen_shared::HostWorkerCount;

/// Add a fixed or runtime-default worker budget to the emitted Swift program.
#[must_use]
pub fn with_host_worker_count(mut code: String, count: HostWorkerCount) -> String {
    let expression = match count {
        HostWorkerCount::RuntimeDefault => {
            "max(1, ProcessInfo.processInfo.activeProcessorCount / 2)".to_owned()
        }
        HostWorkerCount::Fixed(workers) => workers.get().to_string(),
    };
    code.insert_str(0, "import Foundation\n");
    code.push_str(
        "\n// Worker budget selected by faber; no environment override.\nprivate enum FaberGeneratedWorkerBudget {\n    static var count: Int { ",
    );
    code.push_str(&expression);
    code.push_str(" }\n}\n");
    if let Some(position) = code.find("static func main() {\n") {
        code.insert_str(
            position + "static func main() {\n".len(),
            "        _ = FaberGeneratedWorkerBudget.count\n",
        );
    }
    code
}

#[cfg(test)]
#[path = "host_worker_count_test.rs"]
mod tests;
