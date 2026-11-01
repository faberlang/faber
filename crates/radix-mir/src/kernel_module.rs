//! MIR-facing re-export of the shared kernel-provider module identity.
//!
//! `radix-types::vocabulary` owns the enum, manifest names, and serialized identity. Keeping the
//! same type here avoids a second MIR-specific identity to translate. This module does not
//! resolve manifests, load providers, or establish that any host implementation is available.

/// Shared kernel-provider identity; see `radix_types::KernelModule` for variants and names.
///
/// Used by MIR provider descriptors. Re-exporting the type does not create a provider registry or
/// a runtime capability guarantee, and introduces no new serialization representation.
pub use radix_types::KernelModule;
