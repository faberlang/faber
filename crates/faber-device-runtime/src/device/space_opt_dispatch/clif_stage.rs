//! Low-level Cranelift stage runner and capture input container.

use super::{SpaceOptDispatchError, SpaceOptDispatchSpec};
use radix_kir::param::BoundParam;
use radix_kir::printer::BindingSource;
use radix_kir::{ConstantValue, NamedExtents, Program, ScalarType, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::{KirLaneStage, compile_lane_stage};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

/// Runtime capture inputs passed to [`super::CompiledCpuKirSpaceOpt::invoke`].
#[derive(Debug, Clone, Default)]
pub struct SpaceOptInvokeInputs<'a> {
    pub buffers: BTreeMap<String, &'a [u8]>,
    pub scalars: BTreeMap<String, [u8; 8]>,
    pub scalar_widths: BTreeMap<String, usize>,
    pub extents: BTreeMap<(String, u8), u64>,
}

impl<'a> SpaceOptInvokeInputs<'a> {
    /// Attach a read-only capture buffer slice.
    #[must_use]
    pub fn with_buffer(mut self, name: impl Into<String>, bytes: &'a [u8]) -> Self {
        self.buffers.insert(name.into(), bytes);
        self
    }

    /// Attach a read-only `i64` scalar capture.
    #[must_use]
    pub fn with_scalar_i64(mut self, name: impl Into<String>, value: i64) -> Self {
        let name = name.into();
        self.scalars.insert(name.clone(), value.to_le_bytes());
        self.scalar_widths.insert(name, 8);
        self
    }

    /// Attach a read-only `i32` scalar capture.
    #[must_use]
    pub fn with_scalar_i32(mut self, name: impl Into<String>, value: i32) -> Self {
        let name = name.into();
        let mut raw = [0u8; 8];
        raw[..4].copy_from_slice(&value.to_le_bytes());
        self.scalars.insert(name.clone(), raw);
        self.scalar_widths.insert(name, 4);
        self
    }

    /// Attach a read-only `u64` scalar capture.
    #[must_use]
    pub fn with_scalar_u64(mut self, name: impl Into<String>, value: u64) -> Self {
        let name = name.into();
        self.scalars.insert(name.clone(), value.to_le_bytes());
        self.scalar_widths.insert(name, 8);
        self
    }
}

pub(super) struct CompiledStageRun {
    pub name: String,
    pub lane_end: u64,
    pub compiled: KirLaneStage,
}

pub(super) fn compile_program_stages(
    program: &Program,
    target: &Target,
) -> Result<Vec<CompiledStageRun>, SpaceOptDispatchError> {
    let mut out = Vec::with_capacity(program.stages.len());
    for (idx, stage) in program.stages.iter().enumerate() {
        let (wg, grid) = stage.launch.eval(&NamedExtents::new()).map_err(|err| {
            SpaceOptDispatchError::KirValidation(format!(
                "stage {idx} `{}` launch eval failed: {err}",
                stage.name()
            ))
        })?;
        let wg_total = wg
            .iter()
            .try_fold(1u64, |acc, &v| acc.checked_mul(v))
            .ok_or(SpaceOptDispatchError::InvalidPlan(
                "workgroup size overflow",
            ))?;
        let grid_total = grid
            .iter()
            .try_fold(1u64, |acc, &v| acc.checked_mul(v))
            .ok_or(SpaceOptDispatchError::InvalidPlan("grid size overflow"))?;
        let lane_end = wg_total
            .checked_mul(grid_total)
            .ok_or(SpaceOptDispatchError::InvalidPlan("lane_end overflow"))?;
        let compiled = compile_lane_stage(program, target, idx).map_err(|err| {
            SpaceOptDispatchError::KirValidation(format!("clif compile stage {idx}: {err}"))
        })?;
        out.push(CompiledStageRun {
            name: stage.name().to_owned(),
            lane_end,
            compiled,
        });
    }
    Ok(out)
}

pub(crate) fn alloc_program_scratches(
    program: &Program,
    scratches: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), SpaceOptDispatchError> {
    for scratch in &program.scratch {
        let len = scratch
            .len
            .literal()
            .map_err(|err| {
                SpaceOptDispatchError::KirValidation(format!("scratch len eval: {err}"))
            })?
            .ok_or_else(|| {
                SpaceOptDispatchError::KirValidation(format!(
                    "scratch `{}` lacks literal length",
                    scratch.name
                ))
            })?;
        let elem_bytes = u64::from(scratch.elem.size_bytes());
        let bytes_u64 = len
            .checked_mul(elem_bytes)
            .ok_or(SpaceOptDispatchError::InvalidPlan("scratch size overflow"))?;
        let bytes = usize::try_from(bytes_u64)
            .map_err(|_| SpaceOptDispatchError::InvalidPlan("scratch size exceeds usize"))?;
        match scratches.entry(scratch.name.clone()) {
            Entry::Occupied(entry) => {
                if entry.get().len() != bytes {
                    return Err(SpaceOptDispatchError::InvalidPlan(
                        "conflicting scratch buffer lengths for shared scratch name",
                    ));
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(vec![0xAAu8; bytes]);
            }
        }
    }
    Ok(())
}

pub(super) fn decode_u64_le(bytes: &[u8]) -> u64 {
    if bytes.len() < 8 {
        return 0;
    }
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

pub(super) fn tile_scalar_map(
    index_scalar: ScalarType,
    count_scalar: ScalarType,
    acc_scalar: ScalarType,
    prefix_offset: u64,
    tile_len: u64,
) -> BTreeMap<&'static str, Vec<u8>> {
    let encode_idx = |v: u64| {
        if index_scalar == ScalarType::U32 {
            (v as u32).to_le_bytes().to_vec()
        } else {
            v.to_le_bytes().to_vec()
        }
    };
    let encode_cnt = |v: u64| {
        if count_scalar == ScalarType::U32 {
            (v as u32).to_le_bytes().to_vec()
        } else {
            v.to_le_bytes().to_vec()
        }
    };
    let acc_bytes = usize::try_from(acc_scalar.size_bytes()).unwrap_or(8);
    let zero_acc = vec![0u8; acc_bytes];
    BTreeMap::from([
        ("prefix_offset", encode_idx(prefix_offset)),
        ("tile_len", encode_cnt(tile_len)),
        ("incumbent_valid", 0u32.to_le_bytes().to_vec()),
        ("incumbent_score", zero_acc),
    ])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_clif_stage(
    stage_run: &CompiledStageRun,
    spec: &SpaceOptDispatchSpec,
    inputs: &SpaceOptInvokeInputs<'_>,
    output_buf: &mut [u8],
    presence_buf: &mut [u8],
    scratches: &mut BTreeMap<String, Vec<u8>>,
    tile_scalars: &BTreeMap<&str, Vec<u8>>,
    extra_bufs: &mut BTreeMap<&str, &mut [u8]>,
) -> Result<(), (u32, u32)> {
    let mut constants_storage = Vec::new();
    for binding in &stage_run.compiled.stage.bindings {
        if let BindingSource::Constants(block) = &binding.source {
            let mut bytes = Vec::new();
            block
                .pack_into(&mut bytes, |value, slot| match value {
                    ConstantValue::Scalar { name, ty } => {
                        if usize::try_from(ty.size_bytes()) != Ok(slot.len()) {
                            return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                        }
                        if let Some(val) = tile_scalars.get(name.as_str()) {
                            if val.len() != slot.len() {
                                return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                            }
                            slot.copy_from_slice(val);
                            Ok(())
                        } else if let (Some(raw), Some(&w)) = (
                            inputs.scalars.get(name.as_str()),
                            inputs.scalar_widths.get(name.as_str()),
                        ) {
                            if w != slot.len() {
                                return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                            }
                            slot.copy_from_slice(&raw[..w]);
                            Ok(())
                        } else {
                            Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS))
                        }
                    }
                    ConstantValue::Extent { buffer, axis } => {
                        if slot.len() != 4 {
                            return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                        }
                        let Some(&ext) = inputs.extents.get(&(buffer.clone(), *axis)) else {
                            return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                        };
                        let Ok(ext_u32) = u32::try_from(ext) else {
                            return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                        };
                        slot.copy_from_slice(&ext_u32.to_le_bytes());
                        Ok(())
                    }
                    _ => Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS)),
                })
                .map_err(|err| match err {
                    radix_kir::constants_block::PackError::Resolve(e) => e,
                    _ => (abi::STATUS_FATAL, abi::FATAL_BOUNDS),
                })?;
            constants_storage.push(bytes);
        }
    }

    let mut const_idx = 0usize;
    let mut rows = Vec::with_capacity(stage_run.compiled.stage.bindings.len());
    for binding in &stage_run.compiled.stage.bindings {
        match &binding.source {
            BindingSource::Param(BoundParam::Buffer { name, .. }) => {
                if name == &spec.output_name {
                    rows.push(PackedArgRepr {
                        read: output_buf.as_ptr(),
                        scratch: output_buf.as_mut_ptr(),
                        len: output_buf.len(),
                        element: 0,
                    });
                } else if spec.result_presence_name.as_deref() == Some(name.as_str()) {
                    rows.push(PackedArgRepr {
                        read: presence_buf.as_ptr(),
                        scratch: presence_buf.as_mut_ptr(),
                        len: presence_buf.len(),
                        element: 0,
                    });
                } else if let Some(buf) = extra_bufs.get_mut(name.as_str()) {
                    rows.push(PackedArgRepr {
                        read: buf.as_ptr(),
                        scratch: buf.as_mut_ptr(),
                        len: buf.len(),
                        element: 0,
                    });
                } else if let Some(ro_buf) = inputs.buffers.get(name.as_str()) {
                    rows.push(PackedArgRepr {
                        read: ro_buf.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: ro_buf.len(),
                        element: 0,
                    });
                } else {
                    return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                }
            }
            BindingSource::Scratch(name) => {
                let Some(buf) = scratches.get_mut(name.as_str()) else {
                    return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
                };
                rows.push(PackedArgRepr {
                    read: buf.as_ptr(),
                    scratch: buf.as_mut_ptr(),
                    len: buf.len(),
                    element: 1,
                });
            }
            BindingSource::Constants(_) => {
                let bytes = &constants_storage[const_idx];
                const_idx += 1;
                rows.push(PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 0,
                });
            }
            BindingSource::Param(BoundParam::Scalar { .. }) | BindingSource::FaultRecord => {
                return Err((abi::STATUS_FATAL, abi::FATAL_BOUNDS));
            }
        }
    }

    let mut status = [u32::MAX; 4];
    unsafe {
        (stage_run.compiled.entry())(
            0,
            stage_run.lane_end,
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        );
    }
    if status[abi::STATUS_KIND] != abi::STATUS_OK {
        return Err((status[abi::STATUS_KIND], status[abi::STATUS_DETAIL]));
    }
    Ok(())
}
