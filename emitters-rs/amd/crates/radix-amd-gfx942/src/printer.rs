//! Direct KIR-to-HSACO printer for the admitted gfx942 lane-indexed subset.
use crate::abi::{ArgLayout, EntryInputs, EntryPlan};
use radix_amd_hsaco::{HsacoModule, KernargField};
use radix_kir::param::BoundParam;
use radix_kir::printer::{Artifact, BindingSource, PrintError, Printed, Printer};
use radix_kir::target::{AmdgcnArch, TargetKind};
use radix_kir::{Program, Target};

const NAME: &str = "radix-amd-gfx942";

/// The direct, toolchain-free AMDGPU printer.
pub struct AmdDirectPrinter;
impl AmdDirectPrinter {
    pub const fn gfx942() -> Self {
        Self
    }
}
impl Printer for AmdDirectPrinter {
    fn kind(&self) -> TargetKind {
        TargetKind::Amdgcn(AmdgcnArch::Gfx942)
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        if target.kind == self.kind() {
            for stage in &program.stages {
                if let Some(kernel) = stage.kernel() {
                    for param in &kernel.params {
                        if let radix_kir::Param::Scalar {
                            name,
                            ty: radix_kir::Type::Scalar(radix_kir::ScalarType::Bool),
                        } = param
                        {
                            return Err(PrintError::not_yet(
                                format!("scalar bool parameter `{name}` on target `{}`", target.id),
                                NAME,
                            ));
                        }
                    }
                }
            }
        }
        let (plans, lowered) = radix_amd_lower::lower::lower(program, target)?;
        let selected = crate::select::select_single_group(&lowered)
            .map_err(|e| PrintError::not_yet(e, NAME))?;
        let allocated = radix_amd::regalloc::allocate(&selected)
            .map_err(|e| PrintError::internal(e.to_string(), NAME))?;
        radix_amd::verify_phys::verify(&allocated.legalized, &allocated.physical, &allocated.usage)
            .map_err(|e| PrintError::internal(e.to_string(), NAME))?;
        let mut kernels = Vec::new();
        for ((plan, kernel), usage) in plans
            .iter()
            .zip(&allocated.physical.kernels)
            .zip(&allocated.usage)
        {
            let fields = plan
                .kernargs
                .iter()
                .map(|arg| {
                    let BindingSource::Param(BoundParam::Buffer { name, .. }) = &arg.binding.source
                    else {
                        return Err(PrintError::not_yet("non-buffer kernarg", NAME));
                    };
                    Ok(KernargField {
                        name: name.clone(),
                        offset: arg.offset,
                        size: 8,
                        value_kind: "global_buffer".into(),
                        address_space: Some("global".into()),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let args = fields
                .iter()
                .cloned()
                .map(|field| ArgLayout {
                    field,
                    align: 8,
                    hidden: false,
                })
                .collect();
            let entry = EntryPlan::new(EntryInputs {
                kernarg_segment_ptr: true,
                args,
                sgprs: u32::from(usage.sgprs),
                vgprs: u32::from(usage.vgprs),
                agprs: u32::from(usage.agprs),
                max_flat_workgroup_size: 64,
                ..Default::default()
            })
            .map_err(|e| PrintError::internal(format!("entry ABI: {e:?}"), NAME))?;
            let registers = entry.registers();
            if registers.kernarg_segment_ptr != Some(0)
                || registers.workitem_id_bits != [Some((0, 10)), None, None]
            {
                return Err(PrintError::internal(
                    "selector and entry ABI disagree",
                    NAME,
                ));
            }
            let code =
                crate::select::encode_kernel(kernel).map_err(|e| PrintError::internal(e, NAME))?;
            kernels.push(
                entry
                    .kernel(plan.entry.clone(), code, fields)
                    .map_err(|e| PrintError::internal(format!("kernel: {e:?}"), NAME))?,
            );
        }
        let image = HsacoModule {
            ef_amdgpu_mach: 0x4c,
            target_triple: "amdgcn-amd-amdhsa--gfx942".into(),
            kernels,
        }
        .emit()
        .map_err(|e| PrintError::internal(e, NAME))?;
        Ok(Printed {
            artifact: Artifact::Bytes(image),
            stages: plans.iter().map(|p| p.printed_stage()).collect(),
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}
