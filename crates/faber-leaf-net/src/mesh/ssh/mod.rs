//! Explicit noninteractive OpenSSH dial profile and fixed launch plan for `faber:mesh`.
//!
//! Validates operator-supplied SSH dial endpoints, logins, and trust/identity
//! paths without spawning subprocesses, and constructs an isolated
//! `/usr/bin/ssh` invocation targeting the `faber-mesh` subsystem over
//! bidirectional stdin/stdout.

pub mod client;
mod ingress;
pub mod lifecycle;
mod policy;
mod profile;

pub use client::{
    CMD_CHANNEL_CAPACITY, EVENT_CHANNEL_CAPACITY, LazySshSupervisor, MAX_STDERR_CAPTURE,
    SshClientFailure, SshSupervisor, SshSupervisorError, SshSupervisorEvent, SshWakeCallback,
};
pub use ingress::{
    MAX_PENDING_SSH_INGRESS_PER_PEER, MAX_SSH_INGRESS_ACCEPTS_PER_TURN, SshIngressBinding,
    SshIngressError, SshIngressTable,
};
pub use lifecycle::{
    ExpiredSshActions, PendingIngressHandshake, SSH_HANDSHAKE_GRACE_SECS,
    SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS, SSH_RETRY_BASE_MS, SSH_RETRY_JITTER_PCT, SSH_RETRY_MAX_MS,
    SSH_STABLE_LIVE_SECS, SshDialLifecycleState, SshDialPeerEntry, SshLifecycleConfig,
    SshLifecycleTable,
};
pub use policy::{
    SshConfigureOutcome, SshLinkRole, SshPeerPolicy, SshPeerTarget, SshPolicyError, SshPolicyTable,
};
pub use profile::{
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_SSH_PORT, MAX_CONNECT_TIMEOUT_SECS, MESH_SSH_SUBSYSTEM,
    MIN_CONNECT_TIMEOUT_SECS, OPENSSH_BIN, SshDialProfile, SshEndpoint, SshLaunchPlan,
    SshProfileError,
};

#[cfg(test)]
#[path = "dial_test.rs"]
mod dial_tests;
#[cfg(test)]
#[path = "dispatch_test.rs"]
mod dispatch_tests;
