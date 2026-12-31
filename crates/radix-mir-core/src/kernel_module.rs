//! MIR-facing re-export of the shared kernel-provider module identity.
//!
//! `radix-types::vocabulary` owns the enum, manifest short names, and serde representation.
//! `MirProviderKind::Kernel` carries this exact type, so MIR provider descriptors need no
//! translation table or second module-identity namespace. No arenas or companion facts are
//! needed to carry a variant; resolving its provider function remains a separate operation.
//!
//! This module has no validation, diagnostics, I/O, or runtime registration. An identity does not
//! prove a manifest row or host implementation is available. Follow `MirProvider` in `nodes` for
//! resolved provider symbols and `radix_types::KernelModule::name` for manifest-name spelling.

/// Shared kernel-provider identity carried by [`crate::MirProviderKind::Kernel`].
///
/// This is the type defined by [`radix_types::KernelModule`], including its variants, `name`
/// method, and serialization representation; it is not a wrapper or MIR-local alias with a
/// separate wire encoding. Schema compatibility belongs to that owner when variants change.
/// Re-exporting the type neither resolves a manifest nor guarantees runtime provider support.
pub use radix_types::KernelModule;
