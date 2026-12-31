//! Pin the MIR ABI independently of the parameters emitted by a body builder.
//!
//! MIR owns resource identity and binding order. The caller translates each
//! resource's payload to a KIR parameter (including logical extent remaps).
//! Builtins are invocation registers, not bound parameters. KIR sees only the
//! resulting snapshot and has no dependency on MIR.
use crate::LowerError;
use radix_kir::{Kernel, Param};
use radix_mir_abi::{MirKernelResource, MirKernelSignature};
use std::collections::HashSet;

/// Project a source MIR signature in binding order. Refuse duplicate bindings
/// rather than allowing ambiguous ABI slots. The projection must refuse any
/// resource kind it cannot represent; it may not skip resources.
///
/// # Errors
///
/// The named projection refusal, or an ambiguous binding/group.
pub fn project(
    signature: &MirKernelSignature,
    mut param: impl FnMut(&MirKernelResource) -> Result<Param, LowerError>,
) -> Result<Vec<Param>, LowerError> {
    project_some(signature, |resource| {
        param(resource).map(|param| vec![param])
    })
}

/// As [`project`], where a resource projects to any number of parameters: none
/// for one the KIR program does not bind (for example the element count the
/// old emitter used for its own bounds checks), several for one it binds in
/// parts.
///
/// # Errors
///
/// As [`project`].
pub fn project_some(
    signature: &MirKernelSignature,
    mut param: impl FnMut(&MirKernelResource) -> Result<Vec<Param>, LowerError>,
) -> Result<Vec<Param>, LowerError> {
    let mut bindings = HashSet::new();
    let mut projected = Vec::new();
    for resource in signature.resources_by_binding() {
        if resource.group != 0 || !bindings.insert(resource.binding) {
            return Err(LowerError::Signature {
                reason: "nonzero group or duplicate MIR binding",
            });
        }
        projected.extend(param(resource)?);
    }
    Ok(projected)
}

/// Attach a separately projected MIR signature. Never construct the projection
/// from `kernel.params`: that would compare the emitted ABI with itself.
///
/// # Errors
///
/// As [`project`]. On failure the kernel is unchanged.
pub fn pin(
    kernel: &mut Kernel,
    signature: &MirKernelSignature,
    param: impl FnMut(&MirKernelResource) -> Result<Param, LowerError>,
) -> Result<(), LowerError> {
    kernel.signature = project(signature, param)?;
    Ok(())
}
