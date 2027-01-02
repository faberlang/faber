//! Reusable compiled CPU KIR executor, pre-dispatch resource guards,
//! fault cleanup, and exact telemetry receipts.

pub use super::clif_stage::SpaceOptInvokeInputs;
use super::clif_stage::{
    CompiledStageRun, alloc_program_scratches, compile_program_stages, decode_u64_le,
    run_clif_stage, tile_scalar_map,
};
use super::plan::SpaceOptBoundedTilePlan;
use super::program::{
    BUF_TILE_SCORED, BUF_TOTAL_ACTIVE, BUF_TOTAL_SCORED, SCRATCH_TMP_OUT, SCRATCH_TMP_PRESENT,
    SpaceOptStagedBundle,
};
use super::{
    SpaceOptDispatchError, SpaceOptDispatchReceipt, SpaceOptDispatchSpec, SpaceOptExecutedRouteKind,
};
use radix_kir::{ScalarType, Target, TargetKind};
use radix_kir_lower::grid_reduce::{ArgCoords, TermCapture};
use radix_kir_lower::space_opt_prep::{SpaceOptCaptureBinding, SpaceOptPrepLayout};
use std::collections::BTreeMap;
use std::time::Instant;

/// Stage-level nanosecond timings recorded only when [`CompiledCpuKirSpaceOpt::invoke_timed`]
/// is called; ordinary [`CompiledCpuKirSpaceOpt::invoke`] incurs zero timing overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpaceOptInvokeTimings {
    pub prep_ns: u64,
    pub synchronized_search_ns: u64,
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

enum CompiledExecMode {
    Bounded {
        plan: SpaceOptBoundedTilePlan,
        prep_layout: SpaceOptPrepLayout,
        prep_stages: Vec<CompiledStageRun>,
        seed_stages: Vec<CompiledStageRun>,
        bounded_stages: Option<Vec<CompiledStageRun>>,
        final_stages: Option<Vec<CompiledStageRun>>,
        enable_work_counters: bool,
        count_scalar: ScalarType,
        index_scalar: ScalarType,
        acc_scalar: ScalarType,
        tile_scored_buf: Vec<u8>,
        total_active_buf: Vec<u8>,
        total_scored_buf: Vec<u8>,
        survivor_flags_buf: Vec<u8>,
        survivor_ids_buf: Vec<u8>,
        active_count_buf: Vec<u8>,
        tmp_out_buf: Vec<u8>,
        tmp_present_buf: Vec<u8>,
        inc_a_valid: Vec<u8>,
        inc_a_score: Vec<u8>,
        inc_a_ordinal: Vec<u8>,
        inc_b_valid: Vec<u8>,
        inc_b_score: Vec<u8>,
        inc_b_ordinal: Vec<u8>,
    },
    Dense {
        prep_layout: SpaceOptPrepLayout,
        stages: Vec<CompiledStageRun>,
        peak_scratch_bytes: u64,
        budget_bytes: u64,
    },
}

/// Reusable compiled Cranelift CPU KIR executor for staged device space-opt plans.
pub struct CompiledCpuKirSpaceOpt {
    target_id: String,
    spec: SpaceOptDispatchSpec,
    scratches: BTreeMap<String, Vec<u8>>,
    mode: CompiledExecMode,
}

impl CompiledCpuKirSpaceOpt {
    /// Compile all KIR stages once and allocate bounded reusable device buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptDispatchError`] if `target` is not Cranelift, the route
    /// is `OrdinaryDevice`, or any stage fails compilation.
    pub fn compile(
        bundle: SpaceOptStagedBundle,
        target: &Target,
    ) -> Result<Self, SpaceOptDispatchError> {
        if target.kind != TargetKind::Cranelift {
            return Err(SpaceOptDispatchError::UnsupportedTarget(
                "CompiledCpuKirSpaceOpt requires TargetKind::Cranelift",
            ));
        }

        let mut scratches = BTreeMap::new();
        match bundle {
            SpaceOptStagedBundle::OrdinaryDevice { reason, .. } => {
                Err(SpaceOptDispatchError::OrdinaryRouteSelected { reason })
            }
            SpaceOptStagedBundle::DenseFactored {
                spec,
                summary,
                program,
                budget_bytes,
            } => {
                alloc_program_scratches(&program, &mut scratches)?;
                let stages = compile_program_stages(&program, target)?;
                Ok(Self {
                    target_id: target.id.0.clone(),
                    spec,
                    scratches,
                    mode: CompiledExecMode::Dense {
                        prep_layout: summary.prep_layout,
                        stages,
                        peak_scratch_bytes: summary.total_scratch_bytes,
                        budget_bytes,
                    },
                })
            }
            SpaceOptStagedBundle::BoundedTiled {
                plan,
                spec,
                prep_layout,
                bounds_layout,
                compact_layout,
                suffix_layout: _,
                prep_program,
                seed_tile_program,
                bounded_tile_program,
                final_tile_program,
                enable_work_counters,
            } => {
                alloc_program_scratches(&prep_program, &mut scratches)?;
                alloc_program_scratches(&seed_tile_program, &mut scratches)?;
                if let Some(bp) = &bounded_tile_program {
                    alloc_program_scratches(bp, &mut scratches)?;
                }
                if let Some(fp) = &final_tile_program {
                    alloc_program_scratches(fp, &mut scratches)?;
                }

                let prep_stages = compile_program_stages(&prep_program, target)?;
                let seed_stages = compile_program_stages(&seed_tile_program, target)?;
                let bounded_stages = bounded_tile_program
                    .as_ref()
                    .map(|p| compile_program_stages(p, target))
                    .transpose()?;
                let final_stages = final_tile_program
                    .as_ref()
                    .map(|p| compile_program_stages(p, target))
                    .transpose()?;

                let flags_len = usize::try_from(plan.flags_bytes)
                    .map_err(|_| SpaceOptDispatchError::InvalidPlan("flags_bytes exceeds usize"))?;
                let ids_len = usize::try_from(plan.survivor_ids_bytes)
                    .map_err(|_| SpaceOptDispatchError::InvalidPlan("ids_bytes exceeds usize"))?;
                let active_len =
                    usize::try_from(compact_layout.active_count_bytes).map_err(|_| {
                        SpaceOptDispatchError::InvalidPlan("active_count_bytes exceeds usize")
                    })?;
                let acc_bytes = usize::try_from(prep_layout.acc_scalar.size_bytes())
                    .map_err(|_| SpaceOptDispatchError::InvalidPlan("acc_bytes exceeds usize"))?;
                let tmp_out_len = if plan.num_bounded_tiles > 0 {
                    usize::try_from(plan.tmp_out_bytes).map_err(|_| {
                        SpaceOptDispatchError::InvalidPlan("tmp_out_bytes exceeds usize")
                    })?
                } else {
                    0
                };
                let tmp_present_len = if plan.num_bounded_tiles > 0 {
                    usize::try_from(plan.tmp_present_bytes).map_err(|_| {
                        SpaceOptDispatchError::InvalidPlan("tmp_present_bytes exceeds usize")
                    })?
                } else {
                    0
                };
                let counter_len = if enable_work_counters { 8 } else { 0 };

                Ok(Self {
                    target_id: target.id.0.clone(),
                    spec,
                    scratches,
                    mode: CompiledExecMode::Bounded {
                        plan,
                        prep_layout,
                        prep_stages,
                        seed_stages,
                        bounded_stages,
                        final_stages,
                        enable_work_counters,
                        count_scalar: compact_layout.count_scalar,
                        index_scalar: bounds_layout.index_scalar,
                        acc_scalar: bounds_layout.acc_scalar,
                        tile_scored_buf: vec![0u8; counter_len],
                        total_active_buf: vec![0u8; counter_len],
                        total_scored_buf: vec![0u8; counter_len],
                        survivor_flags_buf: vec![0u8; flags_len],
                        survivor_ids_buf: vec![0u8; ids_len],
                        active_count_buf: vec![0u8; active_len],
                        tmp_out_buf: vec![0u8; tmp_out_len],
                        tmp_present_buf: vec![0u8; tmp_present_len],
                        inc_a_valid: vec![0u8; 4],
                        inc_a_score: vec![0u8; acc_bytes],
                        inc_a_ordinal: vec![0u8; 8],
                        inc_b_valid: vec![0u8; 4],
                        inc_b_score: vec![0u8; acc_bytes],
                        inc_b_ordinal: vec![0u8; 8],
                    },
                })
            }
        }
    }

    /// Total device scratch + persistent buffer bytes allocated by this executor.
    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        let scratch_bytes: u64 = self.scratches.values().map(|b| b.len() as u64).sum();
        match &self.mode {
            CompiledExecMode::Dense { .. } => scratch_bytes,
            CompiledExecMode::Bounded {
                tile_scored_buf,
                total_active_buf,
                total_scored_buf,
                survivor_flags_buf,
                survivor_ids_buf,
                active_count_buf,
                tmp_out_buf,
                tmp_present_buf,
                inc_a_valid,
                inc_a_score,
                inc_a_ordinal,
                inc_b_valid,
                inc_b_score,
                inc_b_ordinal,
                ..
            } => {
                let extra: usize = [
                    tile_scored_buf,
                    total_active_buf,
                    total_scored_buf,
                    survivor_flags_buf,
                    survivor_ids_buf,
                    active_count_buf,
                    tmp_out_buf,
                    tmp_present_buf,
                    inc_a_valid,
                    inc_a_score,
                    inc_a_ordinal,
                    inc_b_valid,
                    inc_b_score,
                    inc_b_ordinal,
                ]
                .into_iter()
                .map(Vec::len)
                .sum();
                scratch_bytes + (extra as u64)
            }
        }
    }

    fn zero_receipt(&self, route: SpaceOptExecutedRouteKind) -> SpaceOptDispatchReceipt {
        match &self.mode {
            CompiledExecMode::Bounded { plan, .. } => SpaceOptDispatchReceipt {
                target_id: self.target_id.clone(),
                route,
                split_depth: Some(plan.split_depth),
                tile_len: Some(plan.tile_len),
                num_tiles: 1 + plan.num_bounded_tiles,
                peak_scratch_bytes: plan.peak_scratch_bytes,
                budget_bytes: plan.budget_bytes,
                dispatch_count: 0,
                stage_launch_count: 0,
                sync_count: 0,
                readback_count: 0,
                seed_prefixes: plan.seed_tile_len,
                active_prefixes: None,
                skipped_prefixes: None,
                scored_members: None,
                succeeded: false,
            },
            CompiledExecMode::Dense {
                peak_scratch_bytes,
                budget_bytes,
                ..
            } => SpaceOptDispatchReceipt {
                target_id: self.target_id.clone(),
                route,
                split_depth: None,
                tile_len: None,
                num_tiles: 1,
                peak_scratch_bytes: *peak_scratch_bytes,
                budget_bytes: *budget_bytes,
                dispatch_count: 0,
                stage_launch_count: 0,
                sync_count: 0,
                readback_count: 0,
                seed_prefixes: 0,
                active_prefixes: None,
                skipped_prefixes: None,
                scored_members: None,
                succeeded: false,
            },
        }
    }

    fn validate_resources(
        &self,
        inputs: &SpaceOptInvokeInputs<'_>,
        output_buf: &[u8],
        presence_buf: &[u8],
        route: SpaceOptExecutedRouteKind,
    ) -> Result<(), SpaceOptDispatchError> {
        let guard_err = |detail: String| SpaceOptDispatchError::ResourceGuard {
            detail,
            receipt: Box::new(self.zero_receipt(route)),
        };

        let out_cells = match self.spec.arg_coords {
            ArgCoords::Flat => 1usize,
            ArgCoords::RowMajor { rank } => usize::from(rank),
        };
        let out_elem_bytes = usize::try_from(self.spec.output_elem.size_bytes())
            .map_err(|_| guard_err("output elem bytes overflow".to_owned()))?;
        let expected_out_bytes = out_cells
            .checked_mul(out_elem_bytes)
            .ok_or_else(|| guard_err("output byte count overflow".to_owned()))?;
        if output_buf.len() < expected_out_bytes {
            return Err(guard_err(format!(
                "output buffer requires {expected_out_bytes} bytes, got {}",
                output_buf.len()
            )));
        }
        if self.spec.result_presence_name.is_some() && presence_buf.len() < 4 {
            return Err(guard_err(format!(
                "result presence buffer requires 4 bytes, got {}",
                presence_buf.len()
            )));
        }

        let prep_layout = match &self.mode {
            CompiledExecMode::Bounded { prep_layout, .. }
            | CompiledExecMode::Dense { prep_layout, .. } => prep_layout,
        };
        for cap in &prep_layout.captures {
            match cap {
                SpaceOptCaptureBinding::Scalar { name, width } => {
                    let expected = usize::try_from(width.bytes()).unwrap_or(usize::MAX);
                    let got = inputs.scalar_widths.get(name).copied();
                    if got != Some(expected) || !inputs.scalars.contains_key(name) {
                        return Err(guard_err(format!(
                            "capture scalar `{name}` missing or width mismatch (expected {expected} bytes)"
                        )));
                    }
                }
                SpaceOptCaptureBinding::ReadOnlyTensor {
                    name,
                    elem_width,
                    shape,
                } => {
                    let elem_count = shape
                        .iter()
                        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                        .ok_or_else(|| guard_err("capture tensor shape overflow".to_owned()))?;
                    let expected_bytes = elem_count
                        .checked_mul(elem_width.bytes())
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| guard_err("capture tensor byte size overflow".to_owned()))?;
                    let Some(buf) = inputs.buffers.get(name) else {
                        return Err(guard_err(format!(
                            "capture tensor `{name}` missing from inputs"
                        )));
                    };
                    if buf.len() < expected_bytes {
                        return Err(guard_err(format!(
                            "capture tensor `{name}` requires {expected_bytes} bytes, got {}",
                            buf.len()
                        )));
                    }
                }
            }
        }

        if let Some(membership) = &self.spec.membership {
            for cap in &membership.captures {
                match cap {
                    TermCapture::Scalar { name, ty } => {
                        let expected = usize::try_from(ty.size_bytes())
                            .map_err(|_| guard_err("scalar size overflow".to_owned()))?;
                        let got = inputs.scalar_widths.get(name).copied();
                        if got != Some(expected) || !inputs.scalars.contains_key(name) {
                            return Err(guard_err(format!(
                                "membership scalar `{name}` missing or width mismatch"
                            )));
                        }
                    }
                    TermCapture::Tensor {
                        name,
                        elem,
                        static_count,
                        axes,
                        static_extents: _,
                    } => {
                        let Some(buf) = inputs.buffers.get(name) else {
                            return Err(guard_err(format!(
                                "membership tensor `{name}` missing from inputs"
                            )));
                        };
                        let expected_elems = if let Some(count) = static_count {
                            Some(*count)
                        } else if !axes.is_empty() {
                            let mut prod = 1u64;
                            for &axis in axes {
                                let Some(&ext) = inputs.extents.get(&(name.clone(), axis)) else {
                                    return Err(guard_err(format!(
                                        "membership tensor `{name}` axis {axis} extent missing from inputs"
                                    )));
                                };
                                prod = prod.checked_mul(ext).ok_or_else(|| {
                                    guard_err(
                                        "membership tensor extent product overflow".to_owned(),
                                    )
                                })?;
                            }
                            Some(prod)
                        } else {
                            None
                        };
                        if let Some(count) = expected_elems {
                            let expected = count
                                .checked_mul(u64::from(elem.size_bytes()))
                                .and_then(|v| usize::try_from(v).ok())
                                .ok_or_else(|| {
                                    guard_err("membership tensor size overflow".to_owned())
                                })?;
                            if buf.len() < expected {
                                return Err(guard_err(format!(
                                    "membership tensor `{name}` requires {expected} bytes, got {}",
                                    buf.len()
                                )));
                            }
                        }
                    }
                    TermCapture::Record { name, .. } => {
                        return Err(guard_err(format!(
                            "unsupported record capture `{name}` in membership"
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    fn reset_internal_state(&mut self) {
        for buf in self.scratches.values_mut() {
            buf.fill(0xAA);
        }
        if let CompiledExecMode::Bounded {
            tile_scored_buf,
            total_active_buf,
            total_scored_buf,
            survivor_flags_buf,
            survivor_ids_buf,
            active_count_buf,
            tmp_out_buf,
            tmp_present_buf,
            inc_a_valid,
            inc_a_score,
            inc_a_ordinal,
            inc_b_valid,
            inc_b_score,
            inc_b_ordinal,
            ..
        } = &mut self.mode
        {
            tile_scored_buf.fill(0);
            total_active_buf.fill(0);
            total_scored_buf.fill(0);
            survivor_flags_buf.fill(0);
            survivor_ids_buf.fill(0);
            active_count_buf.fill(0);
            tmp_out_buf.fill(0);
            tmp_present_buf.fill(0);
            inc_a_valid.fill(0);
            inc_a_score.fill(0);
            inc_a_ordinal.fill(0);
            inc_b_valid.fill(0);
            inc_b_score.fill(0);
            inc_b_ordinal.fill(0);
        }
    }

    /// Invoke the compiled device program on `inputs`, writing outputs into
    /// `output_buf` and `presence_buf`.
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptDispatchError::ResourceGuard`] or [`SpaceOptDispatchError::KernelFault`].
    pub fn invoke(
        &mut self,
        inputs: &SpaceOptInvokeInputs<'_>,
        output_buf: &mut [u8],
        presence_buf: &mut [u8],
    ) -> Result<SpaceOptDispatchReceipt, SpaceOptDispatchError> {
        self.invoke_inner(inputs, output_buf, presence_buf, false)
            .map(|(receipt, _)| receipt)
    }

    /// Invoke the compiled device program on `inputs` while separately timing
    /// preparation (`prep_ns`) and synchronized search (`synchronized_search_ns`).
    ///
    /// # Errors
    ///
    /// Returns [`SpaceOptDispatchError::ResourceGuard`] or [`SpaceOptDispatchError::KernelFault`].
    pub fn invoke_timed(
        &mut self,
        inputs: &SpaceOptInvokeInputs<'_>,
        output_buf: &mut [u8],
        presence_buf: &mut [u8],
    ) -> Result<(SpaceOptDispatchReceipt, SpaceOptInvokeTimings), SpaceOptDispatchError> {
        self.invoke_inner(inputs, output_buf, presence_buf, true)
    }

    fn invoke_inner(
        &mut self,
        inputs: &SpaceOptInvokeInputs<'_>,
        output_buf: &mut [u8],
        presence_buf: &mut [u8],
        measure_timings: bool,
    ) -> Result<(SpaceOptDispatchReceipt, SpaceOptInvokeTimings), SpaceOptDispatchError> {
        let route = match &self.mode {
            CompiledExecMode::Bounded { .. } => SpaceOptExecutedRouteKind::BoundedTiled,
            CompiledExecMode::Dense { .. } => SpaceOptExecutedRouteKind::DenseFactored,
        };
        self.validate_resources(inputs, output_buf, presence_buf, route)?;
        self.reset_internal_state();

        if presence_buf.len() >= 4 {
            presence_buf[..4].fill(0);
        }

        match &mut self.mode {
            CompiledExecMode::Dense {
                stages,
                peak_scratch_bytes,
                budget_bytes,
                ..
            } => {
                let mut launched = 0u64;
                let mut prep_ns = 0u64;
                let mut search_start = measure_timings.then(Instant::now);
                for (idx, stage_run) in stages.iter().enumerate() {
                    let stage_start = (measure_timings && idx == 0).then(Instant::now);
                    launched += 1;
                    if let Err((fault_kind, detail)) = run_clif_stage(
                        stage_run,
                        &self.spec,
                        inputs,
                        output_buf,
                        presence_buf,
                        &mut self.scratches,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                    ) {
                        output_buf.fill(0);
                        if presence_buf.len() >= 4 {
                            presence_buf[..4].fill(0);
                        }
                        let receipt = SpaceOptDispatchReceipt {
                            target_id: self.target_id.clone(),
                            route,
                            split_depth: None,
                            tile_len: None,
                            num_tiles: 1,
                            peak_scratch_bytes: *peak_scratch_bytes,
                            budget_bytes: *budget_bytes,
                            dispatch_count: 1,
                            stage_launch_count: launched,
                            sync_count: 1,
                            readback_count: 0,
                            seed_prefixes: 0,
                            active_prefixes: None,
                            skipped_prefixes: None,
                            scored_members: None,
                            succeeded: false,
                        };
                        let stage_name = stage_run.name.clone();
                        self.reset_internal_state();
                        return Err(SpaceOptDispatchError::KernelFault {
                            stage: stage_name,
                            fault_kind,
                            detail,
                            receipt: Box::new(receipt),
                        });
                    }
                    if let Some(st) = stage_start {
                        prep_ns = elapsed_ns(st);
                        search_start = Some(Instant::now());
                    }
                }
                let synchronized_search_ns = search_start.map_or(0, elapsed_ns);
                Ok((
                    SpaceOptDispatchReceipt {
                        target_id: self.target_id.clone(),
                        route,
                        split_depth: None,
                        tile_len: None,
                        num_tiles: 1,
                        peak_scratch_bytes: *peak_scratch_bytes,
                        budget_bytes: *budget_bytes,
                        dispatch_count: 1,
                        stage_launch_count: launched,
                        sync_count: 1,
                        readback_count: 1,
                        seed_prefixes: 0,
                        active_prefixes: None,
                        skipped_prefixes: None,
                        scored_members: None,
                        succeeded: true,
                    },
                    SpaceOptInvokeTimings {
                        prep_ns,
                        synchronized_search_ns,
                    },
                ))
            }
            CompiledExecMode::Bounded {
                plan,
                prep_stages,
                seed_stages,
                bounded_stages,
                final_stages,
                enable_work_counters,
                count_scalar,
                index_scalar,
                acc_scalar,
                tile_scored_buf,
                total_active_buf,
                total_scored_buf,
                survivor_flags_buf,
                survivor_ids_buf,
                active_count_buf,
                tmp_out_buf,
                tmp_present_buf,
                inc_a_valid,
                inc_a_score,
                inc_a_ordinal,
                inc_b_valid,
                inc_b_score,
                inc_b_ordinal,
                ..
            } => {
                let mut dispatches = 0u64;
                let mut stage_launches = 0u64;
                let target_id = self.target_id.clone();
                let plan_snapshot = plan.clone();

                let make_fault = |stage_name: String,
                                  fault_kind: u32,
                                  detail: u32,
                                  dispatches: u64,
                                  stage_launches: u64| {
                    SpaceOptDispatchError::KernelFault {
                        stage: stage_name,
                        fault_kind,
                        detail,
                        receipt: Box::new(SpaceOptDispatchReceipt {
                            target_id: target_id.clone(),
                            route,
                            split_depth: Some(plan_snapshot.split_depth),
                            tile_len: Some(plan_snapshot.tile_len),
                            num_tiles: 1 + plan_snapshot.num_bounded_tiles,
                            peak_scratch_bytes: plan_snapshot.peak_scratch_bytes,
                            budget_bytes: plan_snapshot.budget_bytes,
                            dispatch_count: dispatches,
                            stage_launch_count: stage_launches,
                            sync_count: 1,
                            readback_count: 0,
                            seed_prefixes: plan_snapshot.seed_tile_len,
                            active_prefixes: None,
                            skipped_prefixes: None,
                            scored_members: None,
                            succeeded: false,
                        }),
                    }
                };

                let prep_start = measure_timings.then(Instant::now);
                dispatches += 1;
                for stage_run in prep_stages.iter() {
                    stage_launches += 1;
                    if let Err((fault_kind, detail)) = run_clif_stage(
                        stage_run,
                        &self.spec,
                        inputs,
                        output_buf,
                        presence_buf,
                        &mut self.scratches,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                    ) {
                        output_buf.fill(0);
                        if presence_buf.len() >= 4 {
                            presence_buf[..4].fill(0);
                        }
                        let err = make_fault(
                            stage_run.name.clone(),
                            fault_kind,
                            detail,
                            dispatches,
                            stage_launches,
                        );
                        self.reset_internal_state();
                        return Err(err);
                    }
                }
                let prep_ns = prep_start.map_or(0, elapsed_ns);
                let search_start = measure_timings.then(Instant::now);

                dispatches += 1;
                let seed_scalars = tile_scalar_map(
                    *index_scalar,
                    *count_scalar,
                    *acc_scalar,
                    0,
                    plan_snapshot.seed_tile_len,
                );
                let mut seed_bufs: BTreeMap<&str, &mut [u8]> = BTreeMap::from([
                    ("survivor_flags", survivor_flags_buf.as_mut_slice()),
                    ("survivor_ids", survivor_ids_buf.as_mut_slice()),
                    ("active_count", active_count_buf.as_mut_slice()),
                ]);
                if plan_snapshot.num_bounded_tiles > 0 {
                    seed_bufs.insert("inc_out_valid", inc_a_valid.as_mut_slice());
                    seed_bufs.insert("inc_out_score", inc_a_score.as_mut_slice());
                    seed_bufs.insert("inc_out_ordinal", inc_a_ordinal.as_mut_slice());
                    if !tmp_out_buf.is_empty() {
                        seed_bufs.insert(SCRATCH_TMP_OUT, tmp_out_buf.as_mut_slice());
                    }
                    if !tmp_present_buf.is_empty() {
                        seed_bufs.insert(SCRATCH_TMP_PRESENT, tmp_present_buf.as_mut_slice());
                    }
                }
                if *enable_work_counters {
                    seed_bufs.insert(BUF_TILE_SCORED, tile_scored_buf.as_mut_slice());
                    seed_bufs.insert(BUF_TOTAL_ACTIVE, total_active_buf.as_mut_slice());
                    seed_bufs.insert(BUF_TOTAL_SCORED, total_scored_buf.as_mut_slice());
                }
                for stage_run in seed_stages.iter() {
                    stage_launches += 1;
                    if let Err((fault_kind, detail)) = run_clif_stage(
                        stage_run,
                        &self.spec,
                        inputs,
                        output_buf,
                        presence_buf,
                        &mut self.scratches,
                        &seed_scalars,
                        &mut seed_bufs,
                    ) {
                        output_buf.fill(0);
                        if presence_buf.len() >= 4 {
                            presence_buf[..4].fill(0);
                        }
                        let err = make_fault(
                            stage_run.name.clone(),
                            fault_kind,
                            detail,
                            dispatches,
                            stage_launches,
                        );
                        self.reset_internal_state();
                        return Err(err);
                    }
                }

                for t in 0..plan_snapshot.num_bounded_tiles {
                    dispatches += 1;
                    let is_final = t + 1 == plan_snapshot.num_bounded_tiles;
                    let Some(stages) = (if is_final {
                        final_stages.as_deref()
                    } else {
                        bounded_stages.as_deref()
                    }) else {
                        return Err(SpaceOptDispatchError::InvalidPlan(
                            "missing compiled tile stages",
                        ));
                    };
                    let offset = plan_snapshot.seed_tile_len + t * plan_snapshot.tile_len;
                    let actual_len = plan_snapshot
                        .tile_len
                        .min(plan_snapshot.total_prefixes - offset);
                    let tile_scalars = tile_scalar_map(
                        *index_scalar,
                        *count_scalar,
                        *acc_scalar,
                        offset,
                        actual_len,
                    );
                    let (in_v, in_s, in_o, out_v, out_s, out_o) = if t % 2 == 0 {
                        (
                            inc_a_valid.as_mut_slice(),
                            inc_a_score.as_mut_slice(),
                            inc_a_ordinal.as_mut_slice(),
                            inc_b_valid.as_mut_slice(),
                            inc_b_score.as_mut_slice(),
                            inc_b_ordinal.as_mut_slice(),
                        )
                    } else {
                        (
                            inc_b_valid.as_mut_slice(),
                            inc_b_score.as_mut_slice(),
                            inc_b_ordinal.as_mut_slice(),
                            inc_a_valid.as_mut_slice(),
                            inc_a_score.as_mut_slice(),
                            inc_a_ordinal.as_mut_slice(),
                        )
                    };
                    let mut tile_bufs: BTreeMap<&str, &mut [u8]> = BTreeMap::from([
                        ("survivor_flags", survivor_flags_buf.as_mut_slice()),
                        ("survivor_ids", survivor_ids_buf.as_mut_slice()),
                        ("active_count", active_count_buf.as_mut_slice()),
                        ("inc_in_valid", in_v),
                        ("inc_in_score", in_s),
                        ("inc_in_ordinal", in_o),
                    ]);
                    if !is_final {
                        tile_bufs.insert("inc_out_valid", out_v);
                        tile_bufs.insert("inc_out_score", out_s);
                        tile_bufs.insert("inc_out_ordinal", out_o);
                        if !tmp_out_buf.is_empty() {
                            tile_bufs.insert(SCRATCH_TMP_OUT, tmp_out_buf.as_mut_slice());
                        }
                        if !tmp_present_buf.is_empty() {
                            tile_bufs.insert(SCRATCH_TMP_PRESENT, tmp_present_buf.as_mut_slice());
                        }
                    }
                    if *enable_work_counters {
                        tile_bufs.insert(BUF_TILE_SCORED, tile_scored_buf.as_mut_slice());
                        tile_bufs.insert(BUF_TOTAL_ACTIVE, total_active_buf.as_mut_slice());
                        tile_bufs.insert(BUF_TOTAL_SCORED, total_scored_buf.as_mut_slice());
                    }
                    for stage_run in stages.iter() {
                        stage_launches += 1;
                        if let Err((fault_kind, detail)) = run_clif_stage(
                            stage_run,
                            &self.spec,
                            inputs,
                            output_buf,
                            presence_buf,
                            &mut self.scratches,
                            &tile_scalars,
                            &mut tile_bufs,
                        ) {
                            output_buf.fill(0);
                            if presence_buf.len() >= 4 {
                                presence_buf[..4].fill(0);
                            }
                            let err = make_fault(
                                stage_run.name.clone(),
                                fault_kind,
                                detail,
                                dispatches,
                                stage_launches,
                            );
                            self.reset_internal_state();
                            return Err(err);
                        }
                    }
                }

                let (active_prefixes, skipped_prefixes, scored_members, readback_count) =
                    if *enable_work_counters {
                        let active = decode_u64_le(total_active_buf);
                        let scored = decode_u64_le(total_scored_buf);
                        let remaining = plan_snapshot
                            .total_prefixes
                            .saturating_sub(plan_snapshot.seed_tile_len);
                        (
                            Some(active),
                            Some(remaining.saturating_sub(active)),
                            Some(scored),
                            2u64,
                        )
                    } else {
                        (None, None, None, 1u64)
                    };

                let synchronized_search_ns = search_start.map_or(0, elapsed_ns);

                Ok((
                    SpaceOptDispatchReceipt {
                        target_id,
                        route,
                        split_depth: Some(plan_snapshot.split_depth),
                        tile_len: Some(plan_snapshot.tile_len),
                        num_tiles: 1 + plan_snapshot.num_bounded_tiles,
                        peak_scratch_bytes: plan_snapshot.peak_scratch_bytes,
                        budget_bytes: plan_snapshot.budget_bytes,
                        dispatch_count: dispatches,
                        stage_launch_count: stage_launches,
                        sync_count: 1,
                        readback_count,
                        seed_prefixes: plan_snapshot.seed_tile_len,
                        active_prefixes,
                        skipped_prefixes,
                        scored_members,
                        succeeded: true,
                    },
                    SpaceOptInvokeTimings {
                        prep_ns,
                        synchronized_search_ns,
                    },
                ))
            }
        }
    }
}
