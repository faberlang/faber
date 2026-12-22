//! Code object v5 kernel descriptor encoding.

/// Descriptor property bits as defined by the AMDHSA ABI.
pub mod properties {
    pub const ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER: u16 = 1 << 0;
    pub const ENABLE_SGPR_DISPATCH_PTR: u16 = 1 << 1;
    pub const ENABLE_SGPR_QUEUE_PTR: u16 = 1 << 2;
    pub const ENABLE_SGPR_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
    pub const ENABLE_SGPR_DISPATCH_ID: u16 = 1 << 4;
    pub const ENABLE_SGPR_FLAT_SCRATCH_INIT: u16 = 1 << 5;
    pub const ENABLE_SGPR_PRIVATE_SEGMENT_SIZE: u16 = 1 << 6;
    pub const ENABLE_WAVEFRONT_SIZE32: u16 = 1 << 10;
    pub const USES_DYNAMIC_STACK: u16 = 1 << 11;
}

/// Mask for the gfx90a/gfx942 `compute_pgm_rsrc3` ACCUM_OFFSET field.
pub const RSRC3_ACCUM_OFFSET_MASK: u32 = 0x3f;

/// The non-reserved fields of `amdhsa_kernel_descriptor_t`.
/// Resource registers and properties are supplied as ABI-defined bitfields.
/// The producer must select values consistent with the target, register counts,
/// code, and ABI; this writer cannot derive them from opaque machine code.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
}

impl KernelDescriptor {
    /// Encode the descriptor, with an entry offset relative to its own address.
    #[must_use]
    pub fn encode(&self, entry_offset: i64) -> [u8; 64] {
        let mut bytes = [0; 64];
        bytes[0..4].copy_from_slice(&self.group_segment_fixed_size.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.private_segment_fixed_size.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.kernarg_size.to_le_bytes());
        bytes[16..24].copy_from_slice(&entry_offset.to_le_bytes());
        bytes[44..48].copy_from_slice(&self.compute_pgm_rsrc3.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.compute_pgm_rsrc1.to_le_bytes());
        bytes[52..56].copy_from_slice(&self.compute_pgm_rsrc2.to_le_bytes());
        bytes[56..58].copy_from_slice(&self.kernel_code_properties.to_le_bytes());
        bytes[58..60].copy_from_slice(&self.kernarg_preload.to_le_bytes());
        bytes
    }
}
