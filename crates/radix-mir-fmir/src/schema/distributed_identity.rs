//! Logical distributed-plan identity, separate from program and artifact identity.
//!
//! Hashes the field-ordered encoding from `radix_kir_lower::distributed::encode_logical_plan` and
//! returns the shared `sha256:<64 lowercase hex digits>` spelling. The plan supplies its own
//! version and ordered lists; this module neither sorts nor validates them. Admission in
//! `schema/admit.rs` validates the delivered plan, compares it with a fresh derivation, and
//! checks this digest independently.
//!
//! `schema/hash.rs` owns device-program and artifact-packet hashes. Neither distributed-plan
//! bytes nor machine-specific device bindings are added to the device-program hash here.
//! For an FMIR section, hash the wire-reconstructed plan: its synthetic element-type IDs
//! need not equal the producer's arena-local IDs. No files, devices, or processes are used.

#[cfg(feature = "kir")]
use radix_kir_lower::distributed::{DistributedExecutionPlan, encode_logical_plan};

/// Prefix for SHA-256 identities, followed by 64 lowercase hexadecimal digits.
///
/// This spelling identifies the digest algorithm, not the input domain. Callers must still
/// distinguish a program identity from a logical-plan or artifact-packet identity.
pub const SHA256_IDENTITY_PREFIX: &str = "sha256:";

/// Hash a logical plan's canonical encoding without validating or normalizing the plan.
///
/// The digest covers exactly the bytes returned by [`encode_logical_plan`], including the
/// encoding revision, plan version, and list order. Equal encodings produce equal hashes;
/// this is an integrity digest, not a proof of plan validity or collision impossibility.
///
/// When filling an FMIR distributed section, use the wire-reconstructed plan rather than
/// one containing producer-local type IDs. This function has no type table with which to
/// translate those IDs. It allocates the encoding and the returned identity string only.
#[must_use]
#[cfg(feature = "kir")]
pub fn logical_distributed_plan_hash(plan: &DistributedExecutionPlan) -> String {
    format!(
        "{SHA256_IDENTITY_PREFIX}{}",
        handroll::sha256_hex(encode_logical_plan(plan))
    )
}
