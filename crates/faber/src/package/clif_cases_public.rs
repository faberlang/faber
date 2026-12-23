//! Host-only case execution when device runtime support is not compiled in.

use std::convert::Infallible;

/// No device session is available in this build.
pub enum CaseDeviceSession<'a, 'mir> {
    /// Execute a host-only case.
    Absent,
    #[doc(hidden)]
    Unavailable(std::marker::PhantomData<(&'a (), &'mir ())>),
}

/// Pre-fork shared JIT compilation plan for host-only builds (`not(feature = "test-device")`).
pub struct UnitJitPlan {
    plain_host: Option<radix_mir_clif::JitBundle>,
    host_tensors: Option<radix_mir_clif::JitBundle>,
}

impl UnitJitPlan {
    /// Prepare shared pre-fork JIT bundles for eligible host cases with at least two planned
    /// attempts. Any decline or panic falls back cleanly to per-child [`run_test_case`].
    #[must_use]
    pub fn prepare(
        validated: &radix_mir::ValidatedMir<'_>,
        interner: &radix::module::lexer::Interner,
        _session: &CaseDeviceSession<'_, '_>,
        cases_with_attempts: &[(radix_mir::MirFunctionId, usize)],
    ) -> Self {
        let mut plan = Self {
            plain_host: None,
            host_tensors: None,
        };
        if cases_with_attempts.is_empty() {
            return plan;
        }
        let program = validated.program();
        let mut plain_cases = Vec::new();
        let mut tensor_cases = Vec::new();
        for &(function, attempts) in cases_with_attempts {
            // WHY: the classification runs on the single-threaded parent before fork; when the
            // forked child ran the same analysis a panic was a per-case refusal, so a panic here
            // must exclude the case (per-child fallback) instead of aborting the whole run.
            let bucket = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let reachable = radix_mir_clif::capability::reachable_from(program, Some(function));
                if program.functions.iter().any(|candidate| {
                    reachable.contains(&candidate.id)
                        && candidate.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                }) {
                    return None;
                }
                let routes = radix_mir_clif::capability::sermo_opened_routes_in(
                    validated,
                    interner,
                    Some(&reachable),
                );
                if radix_codegen_shared::reject_unsupported_leaf(
                    &routes,
                    radix::module::codegen::Target::MirClif,
                )
                .is_err()
                {
                    return None;
                }
                Some(super::clif_device::has_host_tensors_in(
                    validated,
                    Some(&reachable),
                ))
            }))
            .ok()
            .flatten();
            match bucket {
                Some(true) => tensor_cases.push((function, attempts)),
                Some(false) => plain_cases.push((function, attempts)),
                None => {}
            }
        }
        let base_symbols = crate::package::clif_std::runtime_symbols();
        if plain_cases.iter().map(|(_, n)| *n).sum::<usize>() >= 2 {
            plan.plain_host =
                try_emit_public_bundle(validated, interner, &base_symbols, None, &plain_cases);
        }
        if tensor_cases.iter().map(|(_, n)| *n).sum::<usize>() >= 2 {
            let mut symbols = base_symbols;
            symbols.extend(super::clif_device::bridge_symbols());
            let default_route = radix_mir_clif::capability::DeviceRoute::default();
            plan.host_tensors = try_emit_public_bundle(
                validated,
                interner,
                &symbols,
                Some(&default_route),
                &tensor_cases,
            );
        }
        plan
    }

    /// Execute `function` inside the forked child using a pre-compiled entrypoint when available,
    /// falling back to [`run_test_case`] otherwise. Never returns.
    pub fn run_test_case(
        &self,
        validated: &radix_mir::ValidatedMir<'_>,
        interner: &radix::module::lexer::Interner,
        function: radix_mir::MirFunctionId,
        session: &CaseDeviceSession<'_, '_>,
    ) -> Infallible {
        if let Some(bundle) = &self.plain_host
            && let Some(entry) = bundle.entry_for(function)
        {
            // SAFETY: `bundle` stays alive for the life of this forked child process.
            unsafe {
                super::clif_cases::run_precompiled_or_refuse(entry, || Ok(()));
            }
        }
        if let Some(bundle) = &self.host_tensors
            && let Some(entry) = bundle.entry_for(function)
        {
            // SAFETY: `bundle` stays alive for the life of this forked child process.
            unsafe {
                super::clif_cases::run_precompiled_or_refuse(entry, || {
                    super::clif_device::install_public_host_tensors(validated, interner);
                    Ok(())
                });
            }
        }
        run_test_case(validated, interner, function, session)
    }

    /// Release all executable JIT memory mappings owned by this unit plan.
    ///
    /// # Safety
    ///
    /// Call only after every forked child using this plan has exited and been reaped.
    pub unsafe fn free_memory(self) {
        if let Some(bundle) = self.plain_host {
            // SAFETY: caller guarantees all children and callers have finished.
            unsafe { bundle.free_memory() };
        }
        if let Some(bundle) = self.host_tensors {
            // SAFETY: caller guarantees all children and callers have finished.
            unsafe { bundle.free_memory() };
        }
    }
}

fn try_emit_public_bundle(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    symbols: &[(&str, *const u8)],
    device: Option<&radix_mir_clif::capability::DeviceRoute>,
    cases: &[(radix_mir::MirFunctionId, usize)],
) -> Option<radix_mir_clif::JitBundle> {
    let ids: Vec<radix_mir::MirFunctionId> = cases.iter().map(|(id, _)| *id).collect();
    if let Ok(Ok(bundle)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        radix_mir_clif::emit_jit_functions(validated, interner, symbols, device, &ids)
    })) {
        return Some(bundle);
    }
    let capable_cases: Vec<(radix_mir::MirFunctionId, usize)> = cases
        .iter()
        .copied()
        .filter(|(id, _)| {
            matches!(
                radix_mir_clif::capability::classify_clif_reachable(
                    validated,
                    Some(*id),
                    interner,
                    device,
                ),
                radix_types::vocabulary::Lowerability::Capable
            )
        })
        .collect();
    if capable_cases.len() == cases.len()
        || capable_cases.iter().map(|(_, n)| *n).sum::<usize>() < 2
    {
        return None;
    }
    let filtered_ids: Vec<radix_mir::MirFunctionId> =
        capable_cases.iter().map(|(id, _)| *id).collect();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        radix_mir_clif::emit_jit_functions(validated, interner, symbols, device, &filtered_ids)
    }))
    .ok()
    .and_then(Result::ok)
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
        let mut symbols = crate::package::clif_std::runtime_symbols();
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
