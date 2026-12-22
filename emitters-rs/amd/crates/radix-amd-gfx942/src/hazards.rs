//! Completion drains for physically assigned straight-line instructions.
//!
//! Wait immediately after each memory operation, including stores, so that
//! subsequent physical register reuse cannot race an outstanding transaction.
use crate::inst::{Inst, WaitCnt};

/// Insert conservative completion waits. Non-counter pipeline hazards must be
/// handled separately; this function makes no claim about those hazards.
pub fn insert_waits(instructions: &[Inst]) -> Vec<Inst> {
    let mut result = Vec::with_capacity(instructions.len());
    for &inst in instructions {
        result.push(inst);
        let wait = match inst {
            Inst::ScalarLoad { .. } => Some(WaitCnt {
                vmcnt: 63,
                lgkmcnt: 0,
                expcnt: 7,
            }),
            Inst::GlobalLoad { .. } | Inst::GlobalStore { .. } => Some(WaitCnt {
                vmcnt: 0,
                lgkmcnt: 15,
                expcnt: 7,
            }),
            Inst::VectorMov { .. }
            | Inst::VectorAlu32 { .. }
            | Inst::VectorAlu64 { .. }
            | Inst::EndPgm
            | Inst::Nop(_)
            | Inst::WaitCnt(_)
            | Inst::MovB32 { .. }
            | Inst::AddU32 { .. }
            | Inst::AddcU32 { .. }
            | Inst::LshlB32 { .. }
            | Inst::MovB64 { .. }
            | Inst::AndSaveExecB64 { .. }
            | Inst::Andn2B64 { .. }
            | Inst::OrB64 { .. }
            | Inst::VCmp32 { .. }
            | Inst::Branch { .. }
            | Inst::CBranchScc0 { .. }
            | Inst::CBranchScc1 { .. }
            | Inst::CBranchExecz { .. } => None,
        };
        if let Some(wait) = wait {
            result.push(Inst::WaitCnt(wait));
        }
    }
    result
}

/// Validate the post-allocation subset and insert established non-counter
/// delays. Other sequences are rejected, not guessed.
///
/// Admitted dependencies without a counter: a SALU SGPR write is read by the
/// next VALU `v_mov_b32`, and a VMEM vector address may read VGPRs the VALU
/// just wrote. SMEM results reach SALU and VALU only through the lgkmcnt drain
/// that [`insert_waits`] places directly after the load.
///
/// # Errors
/// Returns an error for an unestablished instruction or malformed termination.
pub fn insert_physical_hazards(instructions: &[Inst]) -> Result<Vec<Inst>, &'static str> {
    use crate::inst::{Carry, GlobalAddress, ScalarSource, VectorOp, VectorOp64, VectorSource};
    if !matches!(instructions.last(), Some(Inst::EndPgm)) {
        return Err("missing endpgm");
    }
    let vcc_producer = |inst: &Inst| {
        matches!(
            inst,
            Inst::VectorAlu32 {
                op: VectorOp::AddCoU32,
                src0: VectorSource::Vgpr(_),
                ..
            } | Inst::VectorAlu64 {
                op: VectorOp64::AddCoU32 {
                    carry_out: Carry::Vcc
                },
                src0: VectorSource::Vgpr(_),
                ..
            }
        )
    };
    for (i, inst) in instructions.iter().enumerate() {
        match inst {
            Inst::ScalarLoad { .. }
            | Inst::MovB32 {
                src: ScalarSource::Sgpr(_),
                ..
            }
            | Inst::AddU32 {
                src0: ScalarSource::Sgpr(_),
                src1: ScalarSource::Literal(_),
                ..
            }
            | Inst::GlobalLoad { .. }
            | Inst::GlobalStore { .. }
            | Inst::VectorMov {
                src:
                    VectorSource::Vgpr(_)
                    | VectorSource::Scalar(ScalarSource::Literal(_) | ScalarSource::Sgpr(_)),
                ..
            }
            | Inst::VectorAlu32 {
                op: VectorOp::LshlRevB32 | VectorOp::LshrRevB32,
                src0: VectorSource::Scalar(ScalarSource::Inline(1..=31)),
                ..
            }
            | Inst::VectorAlu32 {
                op: VectorOp::AddF32,
                src0: VectorSource::Vgpr(_),
                ..
            } => (),
            // Only adjacent VCC producer/consumer pairs are admitted. A
            // producer with dead carry is also safe after the same delay.
            inst if vcc_producer(inst) => (),
            Inst::VectorAlu32 {
                op: VectorOp::AddcCoU32,
                src0: VectorSource::Vgpr(_),
                ..
            }
            | Inst::VectorAlu64 {
                op:
                    VectorOp64::AddcCoU32 {
                        carry_out: Carry::Vcc,
                        carry_in: Carry::Vcc,
                    },
                src0: VectorSource::Vgpr(_),
                ..
            } if i > 0 && vcc_producer(&instructions[i - 1]) => (),
            // Also admit a scalar carry pair consumed immediately by VMEM.
            // Other VALU-to-scalar sequences remain refused.
            Inst::VectorAlu64 {
                op:
                    VectorOp64::AddCoU32 {
                        carry_out: Carry::Pair(pair),
                    },
                src0: VectorSource::Vgpr(_),
                ..
            } if matches!(instructions.get(i + 1),
                Some(Inst::GlobalLoad { address: GlobalAddress::ScalarBase { base, .. }, .. }
                    | Inst::GlobalStore { address: GlobalAddress::ScalarBase { base, .. }, .. }) if base == pair) =>
            {
                ()
            }
            Inst::EndPgm if i + 1 == instructions.len() => (),
            _ => return Err("unestablished physical hazard sequence"),
        }
    }
    let mut result = Vec::new();
    for &inst in instructions {
        result.push(inst);
        if vcc_producer(&inst) {
            // gfx940's VDEC co-execution hazard requires two wait states
            // from a VALU VCC write to a following VALU VCC read.
            result.push(Inst::Nop(1));
        }
        if matches!(
            inst,
            Inst::VectorAlu64 {
                op: VectorOp64::AddCoU32 {
                    carry_out: Carry::Pair(_)
                },
                ..
            }
        ) {
            // gfx9+: VMEM reading an SGPR produced by VALU needs five wait
            // states (LLVM GCNHazardRecognizer::checkVMEMHazards; the
            // hasVMEMReadSGPRVALUDefHazard predicate includes gfx942).
            // S_NOP's immediate encodes wait states minus one.
            result.push(Inst::Nop(4));
        }
    }
    Ok(result)
}

/// Apply physical hazard delays and drain each asynchronous memory operation.
///
/// # Errors
/// Returns an error for an unestablished instruction or malformed termination.
pub fn prepare(instructions: &[Inst]) -> Result<Vec<Inst>, &'static str> {
    Ok(insert_waits(&insert_physical_hazards(instructions)?))
}
