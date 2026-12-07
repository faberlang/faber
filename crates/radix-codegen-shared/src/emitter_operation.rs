//! Backward-compatible operation selection for external emitter subprocesses.
//!
//! This selects a protocol verb only; the host owns discovery, subprocess I/O,
//! refusal handling and artifact publication.

/// Select the verb for a request after the plugin's build capability is checked.
pub fn verb(build: bool, distinct_build_verb: bool) -> &'static str {
    if build && distinct_build_verb {
        "build"
    } else {
        "emit"
    }
}

#[cfg(test)]
#[path = "emitter_operation_test.rs"]
mod tests;
