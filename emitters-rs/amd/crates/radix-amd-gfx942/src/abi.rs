//! gfx942 entry state and code object descriptor planning.
//!
//! Register ordering and packed work-item IDs follow the AMDHSA initial kernel
//! state ABI; the MI300 ISA register table defines 102 addressable SGPRs and
//! 256 each of architectural and accumulator VGPRs. gfx942 uses architected
//! flat scratch, which reserves six special SGPRs even without scratch code.

use radix_amd_hsaco::{HsacoKernel, KernargField, KernelDescriptor, descriptor::properties};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkitemIds {
    #[default]
    X,
    XY,
    XYZ,
}

/// FP32 rounding mode encoded by the hardware.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum RoundingMode {
    #[default]
    NearestEven = 0,
    TowardPositive = 1,
    TowardNegative = 2,
    TowardZero = 3,
}

/// FP32 source/destination denormal treatment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum DenormalMode {
    FlushBoth = 0,
    FlushDestination = 1,
    FlushSource = 2,
    #[default]
    Ieee = 3,
}

/// An argument and its ABI alignment. Hidden fields must lie in the hidden tail.
#[derive(Clone, Debug)]
pub struct ArgLayout {
    pub field: KernargField,
    pub align: u32,
    pub hidden: bool,
}

/// Physical counts are high-water marks (highest register used plus one), not
/// allocation block counts. They include any registers used by the entry state.
#[derive(Clone, Debug)]
pub struct EntryInputs {
    pub private_segment_buffer: bool,
    pub dispatch_ptr: bool,
    pub kernarg_segment_ptr: bool,
    pub workgroup_ids: [bool; 3],
    pub workitem_ids: WorkitemIds,
    pub fp32_rounding: RoundingMode,
    pub fp32_denormals: DenormalMode,
    pub args: Vec<ArgLayout>,
    pub hidden_size: u32,
    pub hidden_align: u32,
    pub lds_bytes: u32,
    pub private_bytes: u32,
    pub sgprs: u32,
    pub vgprs: u32,
    pub agprs: u32,
    pub max_flat_workgroup_size: u32,
}

impl Default for EntryInputs {
    fn default() -> Self {
        Self {
            private_segment_buffer: false,
            dispatch_ptr: false,
            kernarg_segment_ptr: false,
            workgroup_ids: [false; 3],
            workitem_ids: WorkitemIds::X,
            fp32_rounding: RoundingMode::NearestEven,
            fp32_denormals: DenormalMode::Ieee,
            args: Vec::new(),
            hidden_size: 0,
            hidden_align: 1,
            lds_bytes: 0,
            private_bytes: 0,
            sgprs: 0,
            vgprs: 1,
            agprs: 0,
            max_flat_workgroup_size: 1024,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryError {
    InvalidKernargLayout,
    KernargOverflow,
    InvalidWorkgroupSize,
    LdsLimit,
    SgprLimit,
    VgprLimit,
    EntryRegisterCount,
    MetadataMismatch,
    InvalidKernel,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryRegisters {
    /// First of four consecutive SGPRs.
    pub private_segment_buffer: Option<u32>,
    /// First of two consecutive SGPRs.
    pub dispatch_ptr: Option<u32>,
    /// First of two consecutive SGPRs.
    pub kernarg_segment_ptr: Option<u32>,
    pub workgroup_ids: [Option<u32>; 3],
    /// Work-item IDs are packed into v0: X bits 0..9, Y 10..19, Z 20..29.
    pub workitem_id_bits: [Option<(u8, u8)>; 3],
}

/// All outputs are private to prevent descriptor/metadata drift after validation.
#[derive(Clone, Debug)]
pub struct EntryPlan {
    registers: EntryRegisters,
    descriptor: KernelDescriptor,
    args: Vec<ArgLayout>,
    kernarg_align: u32,
    total_sgprs: u32,
    vgprs: u32,
    agprs: u32,
    max_flat_workgroup_size: u32,
}

// AMDHSA argument kinds use the target address-space widths and AQL field
// widths. by_value and hidden_none describe variable-sized storage.
fn valid_kind_layout(kind: &str, size: u32, align: u32) -> bool {
    let width = match kind {
        "by_value" | "hidden_none" => return true,
        "global_buffer"
        | "sampler"
        | "image"
        | "pipe"
        | "queue"
        | "hidden_global_offset_x"
        | "hidden_global_offset_y"
        | "hidden_global_offset_z"
        | "hidden_printf_buffer"
        | "hidden_hostcall_buffer"
        | "hidden_default_queue"
        | "hidden_completion_action"
        | "hidden_multigrid_sync_arg"
        | "hidden_heap_v1"
        | "hidden_queue_ptr" => 8,
        "dynamic_shared_pointer"
        | "hidden_block_count_x"
        | "hidden_block_count_y"
        | "hidden_block_count_z"
        | "hidden_dynamic_lds_size"
        | "hidden_private_base"
        | "hidden_shared_base" => 4,
        "hidden_group_size_x"
        | "hidden_group_size_y"
        | "hidden_group_size_z"
        | "hidden_remainder_x"
        | "hidden_remainder_y"
        | "hidden_remainder_z"
        | "hidden_grid_dims" => 2,
        _ => return false,
    };
    size == width && align >= width
}

fn align_up(value: u32, align: u32) -> Result<u32, EntryError> {
    if !align.is_power_of_two() {
        return Err(EntryError::InvalidKernargLayout);
    }
    let padding = value.wrapping_neg() & (align - 1);
    value
        .checked_add(padding)
        .ok_or(EntryError::KernargOverflow)
}

impl EntryPlan {
    /// Plan the complete entry ABI, rejecting layouts or resource counts that
    /// cannot be represented on gfx942.
    ///
    /// # Errors
    /// Returns a named error for invalid argument layouts or resource limits.
    pub fn new(input: EntryInputs) -> Result<Self, EntryError> {
        if input.max_flat_workgroup_size == 0 || input.max_flat_workgroup_size > 1024 {
            return Err(EntryError::InvalidWorkgroupSize);
        }
        if input.lds_bytes > 65536 {
            return Err(EntryError::LdsLimit);
        }
        let mut explicit_end = 0;
        let mut alignment = input.hidden_align;
        if !alignment.is_power_of_two() {
            return Err(EntryError::InvalidKernargLayout);
        }
        for (i, arg) in input.args.iter().enumerate() {
            if !arg.align.is_power_of_two()
                || arg.field.offset % arg.align != 0
                || arg.field.size == 0
                || !valid_kind_layout(&arg.field.value_kind, arg.field.size, arg.align)
                || arg.hidden != arg.field.value_kind.starts_with("hidden_")
                || arg.field.value_kind.contains('\0')
                || arg.field.name.contains('\0')
                || arg.field.address_space.as_ref().is_some_and(|s| {
                    !matches!(
                        arg.field.value_kind.as_str(),
                        "global_buffer" | "dynamic_shared_pointer"
                    ) || !matches!(
                        s.as_str(),
                        "private" | "global" | "constant" | "local" | "generic" | "region"
                    )
                })
            {
                return Err(EntryError::InvalidKernargLayout);
            }
            let end = arg
                .field
                .offset
                .checked_add(arg.field.size)
                .ok_or(EntryError::KernargOverflow)?;
            for other in &input.args[..i] {
                let other_end = other
                    .field
                    .offset
                    .checked_add(other.field.size)
                    .ok_or(EntryError::KernargOverflow)?;
                if arg.field.offset < other_end && other.field.offset < end {
                    return Err(EntryError::InvalidKernargLayout);
                }
            }
            if !arg.hidden {
                explicit_end = explicit_end.max(end);
            }
            alignment = alignment.max(arg.align);
        }
        let hidden_start = align_up(explicit_end, input.hidden_align)?;
        let hidden_end = hidden_start
            .checked_add(input.hidden_size)
            .ok_or(EntryError::KernargOverflow)?;
        for arg in input.args.iter().filter(|a| a.hidden) {
            let end = arg
                .field
                .offset
                .checked_add(arg.field.size)
                .ok_or(EntryError::KernargOverflow)?;
            if arg.field.offset < hidden_start || end > hidden_end {
                return Err(EntryError::InvalidKernargLayout);
            }
        }
        let kernarg_size = align_up(hidden_end, alignment)?;
        let mut next = 0;
        let mut take = |enabled: bool, count: u32| {
            if enabled {
                let start = next;
                next += count;
                Some(start)
            } else {
                None
            }
        };
        let private_segment_buffer = take(input.private_segment_buffer, 4);
        let dispatch_ptr = take(input.dispatch_ptr, 2);
        let kernarg_segment_ptr = take(input.kernarg_segment_ptr, 2);
        let user_sgprs = next;
        let workgroup_ids = input.workgroup_ids.map(|enabled| {
            if enabled {
                let start = next;
                next += 1;
                Some(start)
            } else {
                None
            }
        });
        if input.sgprs < next || input.vgprs == 0 {
            return Err(EntryError::EntryRegisterCount);
        }
        // Architected flat scratch reserves VCC, XNACK_MASK and FLAT_SCRATCH:
        // the pairs occupy the top six positions regardless of feature use.
        if input.sgprs > 102 {
            return Err(EntryError::SgprLimit);
        }
        let total_sgprs = input.sgprs + 6;
        if input.vgprs > 256 || input.agprs > 256 {
            return Err(EntryError::VgprLimit);
        }
        let accum_start = ((input.vgprs + 3) & !3).max(4);
        let total_vgprs = if input.agprs == 0 {
            input.vgprs
        } else {
            accum_start + input.agprs
        };
        if accum_start > 256 || total_vgprs > 512 {
            return Err(EntryError::VgprLimit);
        }
        let workitem_count = match input.workitem_ids {
            WorkitemIds::X => 1,
            WorkitemIds::XY => 2,
            WorkitemIds::XYZ => 3,
        };
        let workitem_id_bits = [(0, 10), (10, 10), (20, 10)].map(Some);
        let mut workitem_id_bits = workitem_id_bits;
        for entry in workitem_id_bits.iter_mut().skip(workitem_count) {
            *entry = None;
        }
        let mut props = 0;
        if input.private_segment_buffer {
            props |= properties::ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER;
        }
        if input.dispatch_ptr {
            props |= properties::ENABLE_SGPR_DISPATCH_PTR;
        }
        if input.kernarg_segment_ptr {
            props |= properties::ENABLE_SGPR_KERNARG_SEGMENT_PTR;
        }
        let rsrc2 = u32::from(input.private_bytes != 0)
            | (user_sgprs << 1)
            | (u32::from(input.workgroup_ids[0]) << 7)
            | (u32::from(input.workgroup_ids[1]) << 8)
            | (u32::from(input.workgroup_ids[2]) << 9)
            | (((workitem_count as u32) - 1) << 11);
        // Selectable f32 rounding and denormals; default f16/f64 mode,
        // DX10 clamp and IEEE mode match the AMDHSA assembler defaults.
        let rsrc1 = (total_vgprs.div_ceil(8).saturating_sub(1))
            | (total_sgprs.div_ceil(8).saturating_sub(1) << 6)
            | ((input.fp32_rounding as u32) << 12)
            | ((input.fp32_denormals as u32) << 16)
            | (3 << 18)
            | (1 << 21)
            | (1 << 23);
        let descriptor = KernelDescriptor {
            group_segment_fixed_size: input.lds_bytes,
            private_segment_fixed_size: input.private_bytes,
            kernarg_size,
            compute_pgm_rsrc1: rsrc1,
            compute_pgm_rsrc2: rsrc2,
            compute_pgm_rsrc3: accum_start / 4 - 1,
            kernel_code_properties: props,
            kernarg_preload: 0,
        };
        Ok(Self {
            registers: EntryRegisters {
                private_segment_buffer,
                dispatch_ptr,
                kernarg_segment_ptr,
                workgroup_ids,
                workitem_id_bits,
            },
            descriptor,
            args: input.args,
            kernarg_align: alignment,
            total_sgprs,
            vgprs: input.vgprs,
            agprs: input.agprs,
            max_flat_workgroup_size: input.max_flat_workgroup_size,
        })
    }

    #[must_use]
    pub fn registers(&self) -> &EntryRegisters {
        &self.registers
    }
    #[must_use]
    pub fn descriptor(&self) -> &KernelDescriptor {
        &self.descriptor
    }
    #[must_use]
    pub fn total_sgprs(&self) -> u32 {
        self.total_sgprs
    }

    /// Construct kernel metadata only if it exactly matches the validated layout.
    ///
    /// # Errors
    /// Returns an error if the metadata or kernel name/code is invalid.
    pub fn kernel(
        &self,
        name: String,
        code: Vec<u8>,
        args: Vec<KernargField>,
    ) -> Result<HsacoKernel, EntryError> {
        if name.is_empty() || name.contains('\0') || code.is_empty() || code.len() % 4 != 0 {
            return Err(EntryError::InvalidKernel);
        }
        if args.len() != self.args.len()
            || args.iter().zip(&self.args).any(|(a, b)| {
                a.name != b.field.name
                    || a.offset != b.field.offset
                    || a.size != b.field.size
                    || a.value_kind != b.field.value_kind
                    || a.address_space != b.field.address_space
            })
        {
            return Err(EntryError::MetadataMismatch);
        }
        Ok(HsacoKernel {
            name,
            code,
            descriptor: self.descriptor.clone(),
            kernarg_segment_align: self.kernarg_align,
            wavefront_size: 64,
            sgpr_count: self.total_sgprs,
            vgpr_count: self.vgprs,
            agpr_count: self.agprs,
            max_flat_workgroup_size: self.max_flat_workgroup_size,
            uses_dynamic_stack: false,
            args,
        })
    }
}

#[cfg(test)]
#[path = "abi_test.rs"]
mod tests;
