//! Native product attachment. Dense f32 and mixed BF16/f32 rank-2 x rank-1/2
//! products use Accelerate; unsupported layouts decline rather than interpreting
//! inside a purportedly native kernel. Bulk forwarding shares the reduction sink proof.

#[cfg(target_os = "macos")]
use super::{
    AbiParam, CellCodec, InstBuilder, IntCC, MirCollectionOp, MirIntrinsic, MirPlaceBase,
    MirStatementKind, SemanticType, Value, owned_binding, types,
};
use super::{KernelLowerer, MirOperand, MirPlace};

impl KernelLowerer<'_, '_> {
    #[cfg(not(target_os = "macos"))]
    pub(super) fn lower_matmul(
        &mut self,
        _destination: Option<&MirPlace>,
        _args: &[MirOperand],
    ) -> Result<(), String> {
        Err("native CPU matmul requires an Accelerate backend on this platform".to_owned())
    }

    #[cfg(target_os = "macos")]
    pub(super) fn lower_matmul(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), String> {
        // The CPU chunk reads launch snapshots, not prior scratch writes.
        // Admit bare products and their tensor forwards only; a fused tail
        // reading the copied output needs a separate scratch-read proof. Several
        // products are independent when none reads a binding another writes.
        let mut products: Vec<(&MirOperand, &MirOperand, Option<&MirPlace>)> = Vec::new();
        for statement in self
            .function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
        {
            match &statement.kind {
                MirStatementKind::RuntimeCall {
                    destination,
                    call:
                        radix_mir_core::MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                            args,
                            ..
                        },
                } => {
                    let [left, right] = args.as_slice() else {
                        return Err("native CPU matmul operands must be dense bindings".to_owned());
                    };
                    products.push((left, right, destination.as_ref()));
                }
                MirStatementKind::Assign { place, value }
                    if place.projections.is_empty()
                        && matches!(
                            self.types.get(value.ty.semantic_id()),
                            SemanticType::Tensor(..)
                        ) => {}
                _ => return Err("native CPU matmul requires a bare product body".to_owned()),
            }
        }
        if products.is_empty() {
            return Err("native CPU matmul requires a bare product body".to_owned());
        }
        if products.len() > 1 {
            let mut written = Vec::with_capacity(products.len());
            for (_, _, destination) in &products {
                let target = destination
                    .filter(|place| place.projections.is_empty())
                    .and_then(|place| match place.base {
                        MirPlaceBase::Temp(temp) => self.tensor_bindings.bulk_target(temp),
                        MirPlaceBase::Local(_) => None,
                    })
                    .ok_or("native CPU matmul result must be returned or copied into a binding")?;
                written.push(target.binding);
            }
            for (left, right, _) in &products {
                for operand in [left, right] {
                    let MirOperand::Place(place) = operand else {
                        return Err("native CPU matmul operands must be dense bindings".to_owned());
                    };
                    let binding = self
                        .tensor_binding_of(place)
                        .ok_or("native CPU matmul operand binding")?;
                    if written.contains(&binding.binding) {
                        return Err("native CPU matmul reads a product result".to_owned());
                    }
                }
            }
        }
        let [MirOperand::Place(left), MirOperand::Place(right)] = args else {
            return Err("native CPU matmul operands must be dense bindings".to_owned());
        };
        if !left.projections.is_empty() || !right.projections.is_empty() {
            return Err("native CPU matmul operands must be whole dense bindings".to_owned());
        }
        let left = self
            .tensor_binding_of(left)
            .map(owned_binding)
            .ok_or("native CPU matmul left binding")?;
        let right = self
            .tensor_binding_of(right)
            .map(owned_binding)
            .ok_or("native CPU matmul right binding")?;
        let target = destination
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                MirPlaceBase::Temp(temp) => {
                    self.tensor_bindings.bulk_target(temp).map(owned_binding)
                }
                MirPlaceBase::Local(_) => None,
            })
            .ok_or("native CPU matmul result must be returned or copied into a binding")?;
        if !matches!(left.codec, CellCodec::F32 | CellCodec::Bf16)
            || right.codec != CellCodec::F32
            || target.codec != CellCodec::F32
        {
            return Err("native CPU matmul requires f32 or BF16-left/f32-right storage".to_owned());
        }
        if left.extent_args.len() != 2 || !(1..=2).contains(&right.extent_args.len()) {
            return Err("native CPU matmul requires rank-2 left and rank-1/2 right".to_owned());
        }
        if !target.extent_args.is_empty() && target.extent_args.len() != right.extent_args.len() {
            return Err("native CPU matmul output rank".to_owned());
        }
        let rows = self.matmul_extent(left.extent_args[0]);
        let inner = self.matmul_extent(left.extent_args[1]);
        let kb = self.matmul_extent(right.extent_args[0]);
        let cols = if right.extent_args.len() == 1 {
            self.builder.ins().iconst(types::I64, 1)
        } else {
            self.matmul_extent(right.extent_args[1])
        };
        self.matmul_equal(inner, kb);
        for extent in [rows, inner, cols] {
            let too_large = self.builder.ins().icmp_imm_u(
                IntCC::UnsignedGreaterThan,
                extent,
                i64::from(i32::MAX),
            );
            self.branch_if(too_large, self.fatal_bounds);
        }
        if let Some(binding) = target.extent_args.first() {
            let output_rows = self.matmul_extent(*binding);
            self.matmul_equal(output_rows, rows);
        }
        if target.extent_args.len() == 2 {
            let output_cols = self.matmul_extent(target.extent_args[1]);
            self.matmul_equal(output_cols, cols);
        }
        for (tensor, rows, cols) in [
            (&left, rows, inner),
            (&right, inner, cols),
            (&target, rows, cols),
        ] {
            // Each extent is at most i32::MAX; the product times cell width fits u64.
            let cells = self.builder.ins().imul(rows, cols);
            let bytes = self
                .builder
                .ins()
                .imul_imm_s(cells, i64::from(tensor.codec.width()));
            let len = self.binding_len(tensor.binding);
            self.matmul_equal(bytes, len);
        }
        let a_ptr = self.binding_read_ptr(left.binding);
        let b_ptr = self.binding_read_ptr(right.binding);
        let out_ptr = self.binding_scratch_ptr(target.binding);
        let null = self.builder.ins().icmp_imm_u(IntCC::Equal, out_ptr, 0);
        self.branch_if(null, self.fatal_bounds);
        let mut signature =
            cranelift_codegen::ir::Signature::new(self.builder.func.signature.call_conv);
        for ty in [
            self.pointer,
            self.pointer,
            self.pointer,
            types::I32,
            types::I32,
            types::I32,
        ] {
            signature.params.push(AbiParam::new(ty));
        }
        let signature = self.builder.import_signature(signature);
        let address = if left.codec == CellCodec::Bf16 {
            super::super::matmul::product_bf16 as *const () as usize
        } else {
            super::super::matmul::product as *const () as usize
        };
        let address = i64::from_ne_bytes(address.to_ne_bytes());
        let callee = self.builder.ins().iconst(self.pointer, address);
        let rows = self.builder.ins().ireduce(types::I32, rows);
        let inner = self.builder.ins().ireduce(types::I32, inner);
        let cols = self.builder.ins().ireduce(types::I32, cols);
        self.builder.ins().call_indirect(
            signature,
            callee,
            &[a_ptr, b_ptr, out_ptr, rows, inner, cols],
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn matmul_extent(&mut self, binding: usize) -> Value {
        let extent = self.load_u32_binding(binding);
        self.builder.ins().uextend(types::I64, extent)
    }

    #[cfg(target_os = "macos")]
    fn matmul_equal(&mut self, left: Value, right: Value) {
        let mismatch = self.builder.ins().icmp(IntCC::NotEqual, left, right);
        self.branch_if(mismatch, self.fatal_bounds);
    }
}
