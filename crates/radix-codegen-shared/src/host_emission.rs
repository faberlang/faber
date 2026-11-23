//! Target-neutral host-emission policy for generated programs.
//!
//! The worker count selects how many parallel workers the generated program
//! should use. The host environment selects whether that program is written for
//! a Node-style process host or for a browser host with no `process` global and
//! no `node:` imports. A leaf emitter owns the spelling of each policy.

use crate::HostWorkerCount;

/// The host runtime a generated program targets.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum HostEnvironment {
    /// A Node-style host that provides `process` and `node:` modules.
    #[default]
    Process,
    /// A browser host with neither `process` nor `node:` module resolution.
    Browser,
}

/// Host-emission policy threaded from dispatch into a leaf emitter.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct HostEmissionOptions {
    /// Half-core policy for generated worker programs, or `None` for no prelude.
    pub worker_count: Option<HostWorkerCount>,
    /// The host runtime the emitted program targets.
    pub environment: HostEnvironment,
}

impl HostEmissionOptions {
    /// Policy for a Node-style process host with the given worker selection.
    #[must_use]
    pub fn process(worker_count: Option<HostWorkerCount>) -> Self {
        Self {
            worker_count,
            environment: HostEnvironment::Process,
        }
    }

    /// Policy for a browser host with no generated worker prelude.
    #[must_use]
    pub fn browser() -> Self {
        Self {
            worker_count: None,
            environment: HostEnvironment::Browser,
        }
    }
}
