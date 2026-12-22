//! The stage ABI, shared by metadata and kernarg lowering.
use radix_kir::param::{BoundParam, Param};
use radix_kir::printer::{
    Binding, BindingSource, PrintError, PrintedStage, admit, kernel_stages_only,
};
use radix_kir::target::{AmdgcnArch, TargetKind};
use radix_kir::types::Type;
use radix_kir::uniformity::{KernelUniformity, analyze_stage};
use radix_kir::{ConstantsBlock, Program, Target};
use std::collections::BTreeSet;

const PRINTER: &str = "radix-amd-lower";

/// One pointer-sized kernarg and the dispatch binding that supplies it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernarg {
    pub offset: u32,
    pub binding: Binding,
}

/// Pointer kind carried by a kernarg slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernargKind {
    Buffer,
    Record,
    Constants,
    Scratch,
    FaultRecord,
}

impl Kernarg {
    pub fn kind(&self) -> KernargKind {
        match &self.binding.source {
            BindingSource::Param(BoundParam::Buffer { .. }) => KernargKind::Buffer,
            BindingSource::Param(BoundParam::Scalar { .. }) => KernargKind::Record,
            BindingSource::Constants(_) => KernargKind::Constants,
            BindingSource::Scratch(_) => KernargKind::Scratch,
            BindingSource::FaultRecord => KernargKind::FaultRecord,
        }
    }
}

/// All ABI decisions for a stage, in kernarg order.
#[derive(Debug, Clone, PartialEq)]
pub struct StageBindingPlan {
    pub entry: String,
    pub launch: radix_kir::Launch,
    pub kernargs: Vec<Kernarg>,
}

impl StageBindingPlan {
    pub fn printed_stage(&self) -> PrintedStage {
        PrintedStage {
            entry: self.entry.clone(),
            launch: self.launch.clone(),
            bindings: self
                .kernargs
                .iter()
                .map(|arg| arg.binding.clone())
                .collect(),
        }
    }
}

/// Admit a program before deriving its ABI and wave-uniformity information.
pub fn plan(
    program: &Program,
    target: &Target,
) -> Result<Vec<(StageBindingPlan, KernelUniformity)>, PrintError> {
    admit(
        program,
        target,
        TargetKind::Amdgcn(AmdgcnArch::Gfx942),
        PRINTER,
    )?;
    kernel_stages_only(program, PRINTER)?;
    let mut entries = BTreeSet::new();
    let mut result = Vec::new();
    for (index, stage) in program.stages.iter().enumerate() {
        let kernel = stage
            .kernel()
            .ok_or_else(|| PrintError::internal("kernel stage body", PRINTER))?;
        let base = format!(
            "kir_{}",
            stage
                .name()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                })
                .collect::<String>()
        );
        let mut entry = base.clone();
        let mut suffix = 1u32;
        while !entries.insert(entry.clone()) {
            suffix = suffix
                .checked_add(1)
                .ok_or_else(|| PrintError::impossible("too many stage names", PRINTER))?;
            entry = format!("{base}_{suffix}");
        }
        let folded = |p: &Param| {
            matches!(
                p,
                Param::Range { .. }
                    | Param::SlabOrigin { .. }
                    | Param::Constants { .. }
                    | Param::Extent { .. }
                    | Param::Scalar {
                        ty: Type::Scalar(_),
                        ..
                    }
            )
        };
        let block_name = kernel
            .params
            .iter()
            .find_map(|p| match p {
                Param::Constants { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .unwrap_or("stage");
        let block_params: Vec<_> = kernel
            .params
            .iter()
            .filter(|p| folded(p))
            .cloned()
            .collect();
        let block = ConstantsBlock::layout(block_name, &block_params)
            .map_err(|e| PrintError::not_yet(e.to_string(), PRINTER))?;
        let mut sources = Vec::new();
        let mut block_bound = false;
        for param in &kernel.params {
            if folded(param) {
                if !block_bound {
                    sources.push(BindingSource::Constants(block.clone()));
                    block_bound = true;
                }
            } else {
                sources.push(BindingSource::Param(BoundParam::of(param).ok_or_else(
                    || PrintError::not_yet("unsupported parameter type", PRINTER),
                )?));
            }
        }
        sources.extend(
            kernel
                .scratch_names()
                .into_iter()
                .map(BindingSource::Scratch),
        );
        if contains_fault(&kernel.body) {
            sources.push(BindingSource::FaultRecord);
        }
        let mut kernargs = Vec::new();
        for source in sources {
            let slot = u32::try_from(kernargs.len())
                .map_err(|_| PrintError::impossible("more than 2^32 parameters", PRINTER))?;
            let offset = slot
                .checked_mul(8)
                .ok_or_else(|| PrintError::impossible("kernarg offset overflow", PRINTER))?;
            kernargs.push(Kernarg {
                offset,
                binding: Binding { slot, source },
            });
        }
        result.push((
            StageBindingPlan {
                entry,
                launch: stage.launch.clone(),
                kernargs,
            },
            analyze_stage(program, index),
        ));
    }
    Ok(result)
}

fn contains_fault(body: &[radix_kir::ir::Stmt]) -> bool {
    use radix_kir::ir::Stmt;
    body.iter().any(|stmt| match stmt {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => contains_fault(then_block) || contains_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => contains_fault(body),
        _ => false,
    })
}
