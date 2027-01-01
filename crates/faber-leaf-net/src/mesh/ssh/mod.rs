//! Explicit noninteractive OpenSSH dial profile and fixed launch plan for `faber:mesh`.
//!
//! Validates operator-supplied SSH dial endpoints, logins, and trust/identity
//! paths without spawning subprocesses, and constructs an isolated
//! `/usr/bin/ssh` invocation targeting the `faber-mesh` subsystem over
//! bidirectional stdin/stdout.

mod policy;
mod profile;

pub use policy::{
    SshConfigureOutcome, SshLinkRole, SshPeerPolicy, SshPeerTarget, SshPolicyError, SshPolicyTable,
};
pub use profile::{
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_SSH_PORT, MAX_CONNECT_TIMEOUT_SECS, MESH_SSH_SUBSYSTEM,
    MIN_CONNECT_TIMEOUT_SECS, OPENSSH_BIN, SshDialProfile, SshEndpoint, SshLaunchPlan,
    SshProfileError,
};
