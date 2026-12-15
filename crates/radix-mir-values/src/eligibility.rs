//! Frame-local permission to consider ordinary calls for device dispatch.
//!
//! MIR eligibility-scope markers update a nesting count on the active frame. `lib.rs` snapshots
//! the caller's effective permission when constructing a synchronous callee; async and generator
//! frames start without inheritance. Closures carry no permission: invocation uses the active
//! caller. A parked generator retains its own scopes, not those of whoever resumes it.
//!
//! Permission is the inherited bit OR a nonzero local depth, not proof of device lowerability or
//! a request to launch work. `Runner::dispatches_kernel` separately checks dispatch policy and the
//! dispatcher's guarded claim over evaluated arguments. Explicit compute-stage calls use their
//! own route. This module does not inspect types, call the dispatcher, or perform host I/O.
//!
//! Markers must balance within a frame, except when frame teardown or handled-fault routing skips
//! exits. `device_block.rs` saves and restores the local depth for that routing. An unmatched exit
//! or missing active frame returns `RunnerError`; restoration trusts a saved depth without checking
//! it. Errors are returned to the interpreter, not rendered here.

/// Effective permission inherited at frame creation plus scopes entered by this frame.
///
/// `Default` denies permission with no open scopes. Returning or dropping the frame discards its
/// state; changing a callee's local depth never changes its caller's permission.
#[derive(Default)]
pub struct EligibilityPermission {
    /// Snapshot of the synchronous caller's permission; local exits cannot revoke this bit.
    pub inherited: bool,
    /// Unclosed local entries, excluding any scopes represented by `inherited`.
    pub depth: usize,
}

impl EligibilityPermission {
    /// Start with the caller-selected inherited bit and no local entries.
    ///
    /// Frame construction, not this constructor, decides whether inheritance is permitted.
    pub fn new(inherited: bool) -> Self {
        Self {
            inherited,
            depth: 0,
        }
    }

    /// Whether either inheritance or an open local scope permits a dispatch claim probe.
    /// This does not establish that any particular call can run on a device.
    #[must_use]
    pub fn active(&self) -> bool {
        self.inherited || self.depth > 0
    }

    /// Local scope depth to save at handled-block entry; zero does not imply inactive permission.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Restore a depth saved from this frame before control skips nested scope exits.
    ///
    /// Leaves inheritance unchanged. The caller must supply the appropriate snapshot: arbitrary
    /// depths are accepted without checking nesting or whether they exceed the current depth.
    pub fn restore(&mut self, depth: usize) {
        self.depth = depth;
    }
}
