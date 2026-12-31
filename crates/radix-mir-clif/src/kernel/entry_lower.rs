//! Kernel entry emission and the launch-argument ABI readers.
//!
//! Both entry shapes are emitted here: the chunk executor decodes its scalar
//! and genus parameters once per chunk and seeds the lane and fault words,
//! and the internal scalar helper receives its parameters as block
//! parameters of the carrier signature. The frozen machine ABI is read only
//! through the accessors below — the descriptor base, one row per launch
//! binding (read pointer, scratch pointer, byte length) — so every submodule
//! sees the same launch snapshot and a missing descriptor argument is
//! recorded once and declined after emission.

use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{InstBuilder, Value};
use radix_mir_core::MirLocalId;

use super::abi::PackedArgRepr;
use super::{BindingFact, KernelLowerer, ParamSeed, SlotKey, cell_carrier, descriptor_flags};

impl KernelLowerer<'_, '_> {
    /// Entry block: read parameters, decode scalar bindings once per chunk.
    pub(super) fn emit_entry(&mut self) -> Result<(), String> {
        let entry = self.entry;
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);
        let params: Vec<_> = self.builder.block_params(entry).to_vec();
        // Scalar parameters are launch-invariant: decode once per chunk.
        let scalar_seeds: Vec<(MirLocalId, usize)> = self
            .params
            .iter()
            .filter_map(|seed| match *seed {
                ParamSeed::Scalar { local, binding } => Some((local, binding)),
                _ => None,
            })
            .collect();
        for (local, binding) in scalar_seeds {
            let value = self.load_scalar_binding(binding)?;
            let Some((variable, slot_carrier)) = self.slots.binding(SlotKey::Local(local)) else {
                continue;
            };
            let carrier = match &self.bindings[binding] {
                BindingFact::Scalar { codec } => cell_carrier(*codec),
                _ => continue,
            };
            let value = self.coerce(value, carrier, slot_carrier)?;
            self.builder.def_var(variable, value);
        }
        let genus_seeds: Vec<(MirLocalId, usize)> = self
            .params
            .iter()
            .filter_map(|seed| match *seed {
                ParamSeed::Class { local, binding } => Some((local, binding)),
                _ => None,
            })
            .collect();
        for (local, binding) in genus_seeds {
            let BindingFact::Class { fields } = &self.bindings[binding] else {
                return Err("genus parameter binding is not a genus".to_owned());
            };
            let fields = fields.clone();
            let base = self.binding_read_ptr(binding);
            let mut values = Vec::with_capacity(fields.len());
            for field in fields {
                let address = self.builder.ins().iadd_imm_u(base, i64::from(field.offset));
                let value = self.load_cell(field.codec, address);
                values.push((field.name, (value, cell_carrier(field.codec))));
            }
            self.genus_params.insert(local, values);
        }
        let lane_start = params[0];
        let lane = self.builder.ins().uextend(types::I64, lane_start);
        self.builder.def_var(self.lane, lane);
        // The exits read the fault-detail word on every path, including
        // bodies that never throw; define it once here.
        let no_fault = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.fault_detail, no_fault);
        let no_state = self.builder.ins().iconst(self.pointer, 0);
        self.builder.def_var(self.grouped_state, no_state);
        self.builder.ins().jump(self.loop_head, &[]);
        Ok(())
    }

    /// Internal entry: parameters become block parameters of the carrier
    /// signature, followed by the fault-status out-parameter.
    pub(super) fn emit_internal_entry(&mut self) -> Result<(), String> {
        let entry = self.entry;
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);
        let params: Vec<_> = self.builder.block_params(entry).to_vec();
        let mut next = 0usize;
        for param in &self.function.params {
            let Some((variable, _)) = self.slots.binding(SlotKey::Local(param.local)) else {
                continue;
            };
            let value = params[next];
            next += 1;
            self.builder.def_var(variable, value);
        }
        let no_fault = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.fault_detail, no_fault);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.lane, zero);
        let body_entry = self.create_body_blocks()?;
        self.builder.ins().jump(body_entry, &[]);
        Ok(())
    }

    /// Base of the packed launch-argument descriptor rows; a kernel without
    /// a descriptor argument records the fact and reads a null pointer, and
    /// emission declines after the body.
    pub(super) fn args_ptr(&mut self) -> Value {
        match self.entry_abi.args() {
            Some(args) => args,
            None => {
                self.missing_descriptor = true;
                self.builder.ins().iconst(self.pointer, 0)
            }
        }
    }

    /// The status-record out-pointer.
    pub(super) fn status_ptr(&self) -> Value {
        self.entry_abi.status()
    }

    /// Byte offset of binding `index`'s descriptor row.
    pub(super) fn descriptor_offset(&mut self, index: usize) -> Value {
        let stride = std::mem::size_of::<PackedArgRepr>() as i64;
        let offset = i64::try_from(index).unwrap_or(i64::MAX) * stride;
        self.builder.ins().iconst(self.pointer, offset)
    }

    /// Load the read pointer of binding `index`.
    pub(super) fn binding_read_ptr(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(self.pointer, descriptor_flags(), address, 0)
    }

    /// Load the scratch pointer of binding `index` (write targets only).
    pub(super) fn binding_scratch_ptr(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(self.pointer, descriptor_flags(), address, 8)
    }

    /// Load the byte length of binding `index`.
    pub(super) fn binding_len(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(types::I64, descriptor_flags(), address, 16)
    }

    /// Decode one inline scalar binding into its carrier value.
    pub(super) fn load_scalar_binding(&mut self, index: usize) -> Result<Value, String> {
        let codec = match self.bindings.get(index) {
            Some(BindingFact::Scalar { codec }) => *codec,
            _ => return Err("scalar parameter binding is not a scalar".to_owned()),
        };
        let read_ptr = self.binding_read_ptr(index);
        Ok(self.load_cell(codec, read_ptr))
    }

    /// Load a binding's little-endian u32 payload (scalar/extent bindings).
    pub(super) fn load_u32_binding(&mut self, index: usize) -> Value {
        let read_ptr = self.binding_read_ptr(index);
        self.builder
            .ins()
            .load(types::I32, descriptor_flags(), read_ptr, 0)
    }
}
