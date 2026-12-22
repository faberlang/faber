//! Emit final AMDHSA code objects without a linker.

pub mod descriptor;
mod elf;
mod msgpack;
pub use descriptor::KernelDescriptor;

/// A code object and its target processor.
#[derive(Clone, Debug)]
pub struct HsacoModule {
    pub ef_amdgpu_mach: u32,
    pub target_triple: String,
    pub kernels: Vec<HsacoKernel>,
}

/// Machine code and launch metadata for one kernel.
#[derive(Clone, Debug)]
pub struct HsacoKernel {
    pub name: String,
    pub code: Vec<u8>,
    pub descriptor: KernelDescriptor,
    pub kernarg_segment_align: u32,
    pub wavefront_size: u32,
    pub sgpr_count: u32,
    pub vgpr_count: u32,
    pub agpr_count: u32,
    pub max_flat_workgroup_size: u32,
    pub uses_dynamic_stack: bool,
    pub args: Vec<KernargField>,
}

/// An explicit or ABI hidden argument. `value_kind` uses AMDHSA metadata names.
#[derive(Clone, Debug)]
pub struct KernargField {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub value_kind: String,
    pub address_space: Option<String>,
}

impl HsacoModule {
    /// Construct an ELF image. Invalid or ambiguous manifests are rejected.
    ///
    /// # Errors
    /// Returns an error if a name, argument range, or alignment is invalid.
    pub fn emit(&self) -> Result<Vec<u8>, String> {
        use std::collections::HashSet;
        if self.ef_amdgpu_mach == 0
            || self.ef_amdgpu_mach > 255
            || self.target_triple.is_empty()
            || self.target_triple.contains('\0')
        {
            return Err("invalid target".into());
        }
        // The ELF feature fields are emitted as ANY, so a feature-qualified
        // metadata target would make a stronger, contradictory declaration.
        let processor = match self.ef_amdgpu_mach {
            0x2c => "gfx900",
            0x2f => "gfx906",
            0x30 => "gfx908",
            0x33 => "gfx1010",
            0x36 => "gfx1030",
            0x37 => "gfx1031",
            0x3f => "gfx90a",
            0x41 => "gfx1100",
            0x43 => "gfx1150",
            0x44 => "gfx1103",
            0x46 => "gfx1101",
            0x47 => "gfx1102",
            0x48 => "gfx1200",
            0x4a => "gfx1151",
            0x4c => "gfx942",
            0x4e => "gfx1201",
            0x4f => "gfx950",
            _ => return Err("unknown target machine".into()),
        };
        if self.target_triple != format!("amdgcn-amd-amdhsa--{processor}")
            && self.target_triple != format!("amdgcn-amd-amdhsa-unknown-{processor}")
        {
            return Err("ELF and metadata targets disagree".into());
        }
        if self.kernels.is_empty() {
            return Err("module has no kernels".into());
        }
        if u32::try_from(self.target_triple.len()).is_err()
            || u32::try_from(self.kernels.len()).is_err()
        {
            return Err("metadata too large".into());
        }
        let mut string_table_len = 1usize;
        let mut names = HashSet::new();
        for k in &self.kernels {
            if k.name.is_empty()
                || k.name.contains('\0')
                || !names.insert(k.name.clone())
                || !names.insert(format!("{}.kd", k.name))
                || k.code.is_empty()
            {
                return Err("invalid or duplicate kernel name or empty code".into());
            }
            string_table_len = string_table_len
                .checked_add(
                    k.name
                        .len()
                        .checked_mul(2)
                        .ok_or("symbol table too large")?,
                )
                .and_then(|n| n.checked_add(5))
                .ok_or("symbol table too large")?;
            if u32::try_from(string_table_len).is_err() || u32::try_from(k.args.len()).is_err() {
                return Err("metadata too large".into());
            }
            if !k.kernarg_segment_align.is_power_of_two() || !matches!(k.wavefront_size, 32 | 64) {
                return Err("invalid kernel alignment or wavefront size".into());
            }
            if (k.descriptor.kernel_code_properties
                & descriptor::properties::ENABLE_WAVEFRONT_SIZE32
                != 0)
                != (k.wavefront_size == 32)
                || (k.descriptor.kernel_code_properties
                    & descriptor::properties::USES_DYNAMIC_STACK
                    != 0)
                    != k.uses_dynamic_stack
            {
                return Err("descriptor properties disagree with metadata".into());
            }
            let mut ranges = Vec::new();
            for arg in &k.args {
                if [&arg.name, &arg.value_kind]
                    .into_iter()
                    .chain(arg.address_space.iter())
                    .any(|s| u32::try_from(s.len()).is_err())
                {
                    return Err("metadata too large".into());
                }
                let end = arg
                    .offset
                    .checked_add(arg.size)
                    .ok_or("argument range overflow")?;
                if arg.size == 0
                    || end > k.descriptor.kernarg_size
                    || arg.value_kind.is_empty()
                    || ranges
                        .iter()
                        .any(|&(start, stop)| arg.offset < stop && start < end)
                {
                    return Err("invalid or overlapping argument".into());
                }
                ranges.push((arg.offset, end));
            }
        }
        elf::emit(self)
    }
}
