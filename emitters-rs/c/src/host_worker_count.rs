//! Rendering of target-neutral worker policy in generated C source.

use radix_codegen_shared::HostWorkerCount;

/// Add a fixed or runtime-default worker budget to the emitted C program.
#[must_use]
pub fn with_host_worker_count(code: String, count: HostWorkerCount) -> String {
    let declaration = match count {
        HostWorkerCount::RuntimeDefault => "#if defined(_WIN32)\n#include <windows.h>\n#else\n#include <unistd.h>\n#endif\nstatic unsigned int faber_generated_worker_count(void) {\n\
             #if defined(_WIN32)\n\
                 SYSTEM_INFO info;\n\
                 GetSystemInfo(&info);\n\
                 return info.dwNumberOfProcessors > 1 ? info.dwNumberOfProcessors / 2 : 1U;\n\
             #else\n\
                 long cores = sysconf(_SC_NPROCESSORS_ONLN);\n\
                 return cores > 1 ? (unsigned int)(cores / 2) : 1U;\n\
             #endif\n\
         }\n".to_owned(),
        HostWorkerCount::Fixed(workers) => format!(
            "static unsigned int faber_generated_worker_count(void) {{ return {}U; }}\n",
            workers.get()
        ),
    };
    let start = "/* faber worker policy begin */\n";
    let end = "/* faber worker policy end */\n";
    let mut code = code;
    if let Some(begin) = code.find(start)
        && let Some(finish) = code[begin..].find(end)
    {
        code.replace_range(begin..begin + finish + end.len(), "");
    }
    let code = format!("{start}{declaration}{end}{code}");
    let Some(main) = code.find("int main(") else {
        return code;
    };
    let Some(open) = code[main..].find('{').map(|offset| main + offset) else {
        return code;
    };
    let initializer = "\n    unsigned int faberGeneratedWorkerCount = faber_generated_worker_count();\n    (void)faberGeneratedWorkerCount;";
    if code.contains(initializer) {
        code
    } else {
        code[..=open].to_owned() + initializer + &code[open + 1..]
    }
}

#[cfg(all(test, feature = "private-tests"))]
#[path = "host_worker_count_test.rs"]
mod tests;
