//! Host-only case execution when device runtime support is not compiled in.

use std::convert::Infallible;

/// No device session is available in this build.
pub enum CaseDeviceSession<'a, 'mir> {
    /// Execute a host-only case.
    Absent,
    #[doc(hidden)]
    Unavailable(std::marker::PhantomData<(&'a (), &'mir ())>),
}

/// Build and run a case, refusing unsupported device operations.
pub fn run_test_case(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    function: radix_mir::MirFunctionId,
    _session: &CaseDeviceSession<'_, '_>,
) -> Infallible {
    super::clif_cases::run_image_or_refuse(|| {
        let reachable =
            radix_mir_clif::capability::reachable_from(validated.program(), Some(function));
        if validated.program().functions.iter().any(|candidate| {
            reachable.contains(&candidate.id)
                && candidate.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
        }) {
            return Err("device kernels require device-runtime".to_owned());
        }
        let routes = radix_mir_clif::capability::sermo_opened_routes_in(
            validated,
            interner,
            Some(&reachable),
        );
        radix_codegen_shared::reject_unsupported_leaf(
            &routes,
            radix::module::codegen::Target::MirClif,
        )
        .map_err(|error| error.message)?;
        let mut symbols = faber_rt_clif::runtime_symbols();
        if !super::clif_device::has_host_tensors_in(validated, Some(&reachable)) {
            return radix_mir_clif::emit_jit_function(
                validated, interner, &symbols, None, function,
            )
            .map_err(|error| error.message);
        }
        symbols.extend(super::clif_device::bridge_symbols());
        super::clif_device::install_public_host_tensors(validated, interner);
        radix_mir_clif::emit_jit_function(
            validated,
            interner,
            &symbols,
            Some(&radix_mir_clif::capability::DeviceRoute::default()),
            function,
        )
        .map_err(|error| error.message)
    })
}

#[cfg(test)]
#[path = "clif_cases_public_test.rs"]
mod tests;
