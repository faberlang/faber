//! Materialize VALU constant-bus sources before assigning physical registers.
use crate::ir::{Inst, Module, Op, Stage};
use crate::reg::{Access, Bank, Operand, PReg, Register, Special, Type, VReg};
use crate::target::{PortUse, TargetProfile};
use crate::verify::{Error, err};
use std::collections::HashSet;

/// Legalize a virtual module without changing fixed or tied slots. If a
/// constrained source or the required copy cannot be encoded, refuse it.
pub fn legalize(module: &Module) -> Result<Module, Error> {
    if module.stage != Stage::Virtual {
        return err("allocation-stage", module.stage);
    }
    crate::verify::verify(module)?;
    let mut module = module.clone();
    for kernel in &mut module.kernels {
        let mut used = kernel
            .blocks
            .iter()
            .flat_map(|block| {
                block.params.iter().map(|p| p.reg).chain(
                    block
                        .instructions
                        .iter()
                        .flat_map(|i| i.operands.iter().map(|o| o.reg)),
                )
            })
            .filter_map(|r| match r {
                Register::Virtual(v) => Some(v),
                _ => None,
            })
            .collect();
        let mut next = 0;
        for block in &mut kernel.blocks {
            for mut inst in std::mem::take(&mut block.instructions) {
                if inst.is_valu() {
                    copies(
                        &module.profile,
                        &mut inst,
                        &mut used,
                        &mut next,
                        &mut block.instructions,
                    )?;
                }
                block.instructions.push(inst);
            }
        }
    }
    Ok(module)
}

fn copies(
    profile: &TargetProfile,
    inst: &mut Inst,
    used: &mut HashSet<VReg>,
    next: &mut u32,
    out: &mut Vec<Inst>,
) -> Result<(), Error> {
    let mut constrained = vec![false; inst.operands.len()];
    for (i, operand) in inst.operands.iter().enumerate() {
        constrained[i] |= operand.fixed.is_some() || operand.access == Access::UseDef;
        if let Some(t) = operand.tied {
            constrained[i] = true;
            constrained[t] = true;
        }
    }
    let mut ports = PortUse::default();
    // Reserve ports for nonmovable operands even if they appear after movable ones.
    for (operand, fixed) in inst.operands.iter().zip(&constrained) {
        if *fixed {
            ports.add(operand);
        }
    }
    if !ports.fits(profile) {
        return err("valu-ports", inst);
    }
    for (source, fixed) in inst.operands.iter_mut().zip(constrained) {
        if fixed {
            continue;
        }
        let mut with_source = ports;
        with_source.add(source);
        if with_source.fits(profile) {
            ports = with_source;
            continue;
        }
        let mut move_ports = PortUse::default();
        move_ports.add(source);
        let (_, width) = source.ty.tuple();
        if inst.op == Op::VMov
            || !move_ports.fits(profile)
            || !profile.special.exec
            || !profile.tuple_widths.contains(&width)
        {
            return err("valu-ports", source);
        }
        while !used.insert(VReg(*next)) {
            let Some(n) = next.checked_add(1) else {
                return err("vreg-exhausted", next);
            };
            *next = n;
        }
        let ty = Type::Reg {
            bank: Bank::Vector,
            width,
        };
        let src = std::mem::replace(source, Operand::virtual_reg(*next, ty, Access::Use));
        out.push(Inst {
            op: Op::VMov,
            operands: vec![
                Operand::virtual_reg(*next, ty, Access::Def),
                src,
                Operand {
                    reg: Register::Physical(PReg::Special(Special::Exec)),
                    ty: Type::LaneMask {
                        words: profile.wave.mask_words(),
                    },
                    access: Access::Use,
                    fixed: None,
                    tied: None,
                    implicit: true,
                },
            ],
        });
    }
    Ok(())
}
