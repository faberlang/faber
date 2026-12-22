//! Structural and register-constraint verification.
use crate::ir::*;
use crate::reg::*;
use crate::target::TargetProfile;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: &'static str,
    pub detail: String,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.detail)
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;
pub(crate) fn err<T>(kind: &'static str, detail: impl std::fmt::Debug) -> Result<T> {
    Err(Error {
        kind,
        detail: format!("{detail:?}"),
    })
}

pub fn verify(module: &Module) -> Result<()> {
    let p = &module.profile;
    let bank_valid = |b: crate::target::Bank| b.count > 0 && b.granule > 0 && b.granule <= b.count;
    if !bank_valid(p.sgpr)
        || !bank_valid(p.vgpr)
        || p.accum.is_some_and(|a| !bank_valid(a.bank))
        || p.tuple_widths.is_empty()
        || p.tuple_widths.iter().any(|w| ![1, 2, 4, 8, 16].contains(w))
        || !p.tuple_widths.contains(&p.wave.mask_words())
    {
        return err("target-profile", p.name);
    }
    if let Some(a) = p.accum {
        if let crate::target::AccumAlias::SharedPool {
            offset_alignment,
            minimum_offset,
            ceiling,
        } = a.alias
        {
            if offset_alignment == 0
                || minimum_offset == 0
                || minimum_offset % offset_alignment != 0
            {
                return err("target-profile", p.name);
            }
            let align = u32::from(offset_alignment);
            let offset = u32::from(p.vgpr.count).div_ceil(align) * align;
            let offset = offset.max(u32::from(minimum_offset));
            if offset + u32::from(a.bank.count) > u32::from(ceiling) {
                return err("target-profile", p.name);
            }
        }
    }
    for kernel in &module.kernels {
        verify_kernel(&module.profile, module.stage, kernel)?;
    }
    Ok(())
}
fn check_type(p: &TargetProfile, ty: Type) -> Result<()> {
    match ty {
        Type::LaneMask { words } if words != p.wave.mask_words() => return err("mask-width", ty),
        Type::Reg { bank, width } => {
            if bank == Bank::Accum && p.accum.is_none() {
                return err("bank-unavailable", ty);
            }
            if !p.tuple_widths.contains(&width) {
                return err("tuple-width", ty);
            }
        }
        _ => {}
    }
    Ok(())
}
fn check_preg(p: &TargetProfile, r: PReg, ty: Type) -> Result<()> {
    check_type(p, ty)?;
    match r {
        PReg::General { bank, index, width } => {
            if ty.tuple() != (bank, width) {
                return err("register-type", (r, ty));
            }
            let count = match bank {
                Bank::Scalar => p.sgpr.count,
                Bank::Vector => p.vgpr.count,
                Bank::Accum => {
                    p.accum
                        .ok_or_else(|| Error {
                            kind: "bank-unavailable",
                            detail: format!("{r:?}"),
                        })?
                        .bank
                        .count
                }
            };
            if width == 0 || !p.tuple_widths.contains(&width) {
                return err("tuple-width", r);
            }
            if index % u16::from(width) != 0 {
                return err("tuple-alignment", r);
            }
            if u32::from(index) + u32::from(width) > u32::from(count) {
                return err("register-range", r);
            }
        }
        PReg::Special(s) => {
            let available = match s {
                Special::Exec => p.special.exec,
                Special::Vcc => p.special.vcc,
                Special::Scc => p.special.scc,
                Special::M0 => p.special.m0,
            };
            let valid = match s {
                Special::Exec | Special::Vcc => {
                    ty == (Type::LaneMask {
                        words: p.wave.mask_words(),
                    })
                }
                Special::Scc => ty == Type::ScalarBool,
                Special::M0 => {
                    ty == (Type::Reg {
                        bank: Bank::Scalar,
                        width: 1,
                    })
                }
            };
            if !available || !valid {
                return err("special-register", (r, ty));
            }
        }
    }
    Ok(())
}
fn check_operand(p: &TargetProfile, o: &Operand) -> Result<()> {
    check_type(p, o.ty)?;
    if let Register::Literal(_) = o.reg {
        if o.access != Access::Use
            || o.ty
                != (Type::Reg {
                    bank: Bank::Scalar,
                    width: 1,
                })
            || o.fixed.is_some()
            || o.tied.is_some()
            || o.implicit
        {
            return err("literal-operand", o);
        }
    }
    if let Register::Physical(r) = o.reg {
        check_preg(p, r, o.ty)?;
        if let Some(fixed) = o.fixed {
            if r != fixed {
                return err("fixed-register", o);
            }
        }
    }
    if let Some(r) = o.fixed {
        check_preg(p, r, o.ty)?;
    }
    if o.implicit && !matches!(o.reg, Register::Physical(PReg::Special(_))) {
        return err("implicit-register", o);
    }
    Ok(())
}
fn verify_kernel(p: &TargetProfile, stage: Stage, k: &Kernel) -> Result<()> {
    if k.blocks.is_empty() {
        return err("empty-kernel", &k.name);
    }
    let mut blocks = BTreeMap::new();
    for (i, b) in k.blocks.iter().enumerate() {
        if blocks.insert(b.id, i).is_some() {
            return err("duplicate-block", b.id);
        }
        if b.terminator.is_none() {
            return err("missing-terminator", b.id);
        }
    }
    resolve_constraints(p, stage, k)?;
    let n = k.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (i, b) in k.blocks.iter().enumerate() {
        for edge in b.terminator.as_ref().unwrap().edges() {
            let Some(&to) = blocks.get(&edge.target) else {
                return err("unknown-block", edge.target);
            };
            preds[to].push(i);
            let params = &k.blocks[to].params;
            if params.len() != edge.args.len() {
                return err("edge-arity", edge.target);
            }
            for (arg, param) in edge.args.iter().zip(params) {
                if arg.ty != param.ty {
                    return err("edge-type", edge.target);
                }
                if arg.access != Access::Use
                    || arg.tied.is_some()
                    || arg.implicit
                    || matches!(arg.reg, Register::Literal(_))
                {
                    return err("edge-access", arg);
                }
            }
        }
    }
    // Reject unreachable blocks, rather than granting them vacuous dominance.
    let mut reachable = BTreeSet::from([0]);
    loop {
        let old = reachable.len();
        for (i, ps) in preds.iter().enumerate() {
            if ps.iter().any(|x| reachable.contains(x)) {
                reachable.insert(i);
            }
        }
        if old == reachable.len() {
            break;
        }
    }
    if reachable.len() != n {
        return err("unreachable-block", &k.name);
    }
    let all: BTreeSet<usize> = (0..n).collect();
    let mut dom = vec![all.clone(); n];
    dom[0] = BTreeSet::from([0]);
    loop {
        let mut changed = false;
        for i in 1..n {
            let mut d = all.clone();
            for &pred in &preds[i] {
                d = d.intersection(&dom[pred]).copied().collect();
            }
            d.insert(i);
            if d != dom[i] {
                dom[i] = d;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Definitions are collected first so that backedges and forward block order work.
    let mut defs = BTreeMap::new();
    for (bi, b) in k.blocks.iter().enumerate() {
        for param in &b.params {
            check_type(p, param.ty)?;
            if stage == Stage::Physical && matches!(param.reg, Register::Virtual(_)) {
                return err("physical-vreg", param.reg);
            }
            match param.reg {
                Register::Virtual(v) => {
                    if defs.insert(v, (bi, 0, param.ty)).is_some() {
                        return err("duplicate-definition", v);
                    }
                }
                Register::Physical(r) => {
                    check_preg(p, r, param.ty)?;
                    if matches!(r, PReg::Special(_)) {
                        return err("special-register-role", r);
                    }
                }
                Register::Literal(_) => return err("literal-parameter", param),
            }
        }
        for (ii, inst) in b.instructions.iter().enumerate() {
            for o in &inst.operands {
                if matches!(o.access, Access::Def | Access::UseDef) {
                    if let Register::Virtual(v) = o.reg {
                        if defs.insert(v, (bi, ii + 1, o.ty)).is_some() {
                            return err("duplicate-definition", v);
                        }
                    }
                }
            }
        }
    }
    let use_operand = |o: &Operand, bi: usize, pos: usize| -> Result<()> {
        check_operand(p, o)?;
        if stage == Stage::Physical && matches!(o.reg, Register::Virtual(_)) {
            return err("physical-vreg", o.reg);
        }
        if matches!(o.access, Access::Use | Access::UseDef) {
            if let Register::Virtual(v) = o.reg {
                let Some(&(db, dp, ty)) = defs.get(&v) else {
                    return err("undefined-vreg", v);
                };
                if ty != o.ty {
                    return err("vreg-type", v);
                }
                if !dom[bi].contains(&db) || (db == bi && dp >= pos) {
                    return err("dominance", v);
                }
            }
        }
        Ok(())
    };
    for (bi, b) in k.blocks.iter().enumerate() {
        for (ii, inst) in b.instructions.iter().enumerate() {
            for (oi, o) in inst.operands.iter().enumerate() {
                use_operand(o, bi, ii + 1)?;
                if let Some(t) = o.tied {
                    let Some(other) = inst.operands.get(t) else {
                        return err("tied-operand", oi);
                    };
                    if t == oi
                        || matches!(other.reg, Register::Literal(_))
                        || o.ty != other.ty
                        || !matches!(
                            (o.access, other.access),
                            (Access::Use, Access::Def) | (Access::Def, Access::Use)
                        )
                        || matches!((o.reg, other.reg), (Register::Physical(a), Register::Physical(b)) if a != b)
                        || matches!((o.fixed, other.fixed), (Some(a), Some(b)) if a != b)
                        || matches!((o.fixed, other.reg), (Some(a), Register::Physical(b)) if a != b)
                        || matches!((o.reg, other.fixed), (Register::Physical(a), Some(b)) if a != b)
                    {
                        return err("tied-operand", oi);
                    }
                }
            }
            if inst.op == Op::VMov {
                let [dst, src, exec] = inst.operands.as_slice() else {
                    return err("v-mov-operands", inst);
                };
                let (_, width) = src.ty.tuple();
                if dst.ty
                    != (Type::Reg {
                        bank: Bank::Vector,
                        width,
                    })
                    || dst.access != Access::Def
                    || dst.implicit
                    || src.access != Access::Use
                    || src.implicit
                    || src.ty.tuple().0 == Bank::Accum
                    || dst.tied.is_some()
                    || src.tied.is_some()
                    || exec.reg != Register::Physical(PReg::Special(Special::Exec))
                    || exec.access != Access::Use
                    || !exec.implicit
                {
                    return err("v-mov-operands", inst);
                }
            }
            if matches!(
                inst.op,
                Op::SaveExec | Op::MaskAnd | Op::MaskAndNot | Op::RestoreExec
            ) {
                if inst
                    .operands
                    .iter()
                    .any(|o| !matches!(o.ty, Type::LaneMask { .. }))
                {
                    return err("mask-type", &inst.op);
                }
                let count = |access, implicit| {
                    inst.operands
                        .iter()
                        .filter(|o| o.access == access && o.implicit == implicit)
                        .count()
                };
                let exec = |access| {
                    inst.operands.iter().any(|o| {
                        o.implicit
                            && o.reg == Register::Physical(PReg::Special(Special::Exec))
                            && o.access == access
                    })
                };
                let valid = match inst.op {
                    Op::SaveExec => {
                        inst.operands.len() == 2
                            && count(Access::Def, false) == 1
                            && exec(Access::Use)
                    }
                    Op::RestoreExec => {
                        inst.operands.len() == 2
                            && count(Access::Use, false) == 1
                            && exec(Access::Def)
                    }
                    Op::MaskAnd | Op::MaskAndNot => {
                        inst.operands.len() == 3
                            && count(Access::Def, false) == 1
                            && count(Access::Use, false) == 2
                    }
                    _ => unreachable!(),
                };
                if !valid {
                    return err("mask-operands", &inst.op);
                }
            }
        }
        let term = b.terminator.as_ref().unwrap();
        if matches!(term, Terminator::BranchExecZero { .. }) && !p.special.exec {
            return err("special-register", Special::Exec);
        }
        if let Terminator::BranchIf { condition, .. } = term {
            if condition.ty != Type::ScalarBool
                || condition.access != Access::Use
                || condition.tied.is_some()
            {
                return err("branch-condition", condition);
            }
            use_operand(condition, bi, b.instructions.len() + 1)?;
            if (matches!(condition.reg, Register::Physical(PReg::Special(_)))
                || matches!(condition.fixed, Some(PReg::Special(_))))
                && !(condition.implicit
                    && condition.reg == Register::Physical(PReg::Special(Special::Scc)))
            {
                return err("special-register-role", condition);
            }
        }
        for edge in term.edges() {
            for arg in &edge.args {
                use_operand(arg, bi, b.instructions.len() + 1)?;
                if matches!(arg.reg, Register::Physical(PReg::Special(_)))
                    || matches!(arg.fixed, Some(PReg::Special(_)))
                {
                    return err("special-register-role", arg);
                }
            }
        }
    }
    Ok(())
}

// Equality comes from SSA identity and instruction-local ties, never CFG transfers.
fn resolve_constraints(p: &TargetProfile, stage: Stage, k: &Kernel) -> Result<()> {
    let mut operands = Vec::new();
    let mut ties = Vec::new();
    let mut vregs = BTreeMap::new();
    let mut parents = Vec::new();
    let mut sizes = Vec::new();
    fn root(parents: &[usize], mut i: usize) -> usize {
        while parents[i] != i {
            i = parents[i];
        }
        i
    }
    fn union(parents: &mut [usize], sizes: &mut [usize], a: usize, b: usize) {
        let mut a = root(parents, a);
        let mut b = root(parents, b);
        if a == b {
            return;
        }
        if sizes[a] < sizes[b] {
            std::mem::swap(&mut a, &mut b);
        }
        parents[b] = a;
        sizes[a] += sizes[b];
    }
    for block in &k.blocks {
        for inst in &block.instructions {
            for o in &inst.operands {
                check_operand(p, o)?;
            }
            // Semantic operations have a fixed ABI, unlike opaque selected operations.
            let s64 = Type::Reg {
                bank: Bank::Scalar,
                width: 2,
            };
            let v32 = Type::Reg {
                bank: Bank::Vector,
                width: 1,
            };
            let v64 = Type::Reg {
                bank: Bank::Vector,
                width: 2,
            };
            let signature: Option<Vec<(Access, Type)>> = match inst.op {
                Op::KernargPointer { offset } => {
                    if offset % 8 != 0 {
                        return err("kernarg-alignment", offset);
                    }
                    Some(vec![(Access::Def, s64)])
                }
                Op::ThreadIdX | Op::GroupIdX => Some(vec![(Access::Def, v32)]),
                Op::ZeroExtend32 => Some(vec![(Access::Def, v64), (Access::Use, v32)]),
                Op::GlobalAddress => Some(vec![
                    (Access::Def, v64),
                    (Access::Use, s64),
                    (Access::Use, v64),
                ]),
                Op::FloatAdd { .. } => Some(vec![
                    (Access::Def, v32),
                    (Access::Use, v32),
                    (Access::Use, v32),
                ]),
                _ => None,
            };
            if let Some(signature) = signature {
                if inst.operands.len() != signature.len()
                    || inst
                        .operands
                        .iter()
                        .zip(signature)
                        .any(|(o, (access, ty))| {
                            o.access != access || o.ty != ty || o.implicit || o.tied.is_some()
                        })
                {
                    return err("semantic-operands", &inst.op);
                }
            }
            if matches!(
                inst.op,
                Op::SaveExec | Op::RestoreExec | Op::MaskAnd | Op::MaskAndNot
            ) && inst
                .operands
                .iter()
                .any(|o| !matches!(o.ty, Type::LaneMask { .. }))
            {
                return err("mask-type", &inst.op);
            }
            let base = operands.len();
            for (i, o) in inst.operands.iter().enumerate() {
                if stage == Stage::Physical && matches!(o.reg, Register::Virtual(_)) {
                    return err("physical-vreg", o.reg);
                }
                if stage == Stage::Virtual
                    && o.access == Access::UseDef
                    && matches!(o.reg, Register::Virtual(_))
                {
                    return err("virtual-usedef", o.reg);
                }
                let index = operands.len();
                parents.push(index);
                sizes.push(1);
                operands.push((o, Some(&inst.op), false));
                if matches!(o.reg, Register::Literal(_))
                    && !matches!(inst.op, Op::Arithmetic(_) | Op::Selected(_) | Op::VMov)
                {
                    return err("literal-operand", o);
                }
                if let Register::Virtual(v) = o.reg {
                    if let Some(&old) = vregs.get(&v) {
                        union(&mut parents, &mut sizes, old, index);
                    } else {
                        vregs.insert(v, index);
                    }
                }
                if let Some(t) = o.tied {
                    let Some(other) = inst.operands.get(t) else {
                        return err("tied-operand", i);
                    };
                    if t == i
                        || o.ty != other.ty
                        || !matches!(
                            (o.access, other.access),
                            (Access::Use, Access::Def) | (Access::Def, Access::Use)
                        )
                    {
                        return err("tied-operand", i);
                    }
                    ties.push((base + i, base + t));
                }
            }
        }
        let Some(term) = &block.terminator else {
            return err("missing-terminator", block.id);
        };
        let mut outgoing: Vec<(&Operand, bool)> = term
            .edges()
            .into_iter()
            .flat_map(|edge| edge.args.iter().map(|arg| (arg, false)))
            .collect();
        if let Terminator::BranchIf { condition, .. } = term {
            outgoing.push((condition, true));
        }
        for (o, is_condition) in outgoing {
            check_operand(p, o)?;
            if stage == Stage::Physical && matches!(o.reg, Register::Virtual(_)) {
                return err("physical-vreg", o.reg);
            }
            let index = operands.len();
            parents.push(index);
            sizes.push(1);
            operands.push((o, None, is_condition));
            if let Register::Virtual(v) = o.reg {
                if let Some(&old) = vregs.get(&v) {
                    union(&mut parents, &mut sizes, old, index);
                } else {
                    vregs.insert(v, index);
                }
            }
        }
    }
    for (a, b) in ties {
        union(&mut parents, &mut sizes, a, b);
    }
    let mut locations = BTreeMap::new();
    for (i, (o, _, _)) in operands.iter().enumerate() {
        for loc in [
            o.fixed,
            match o.reg {
                Register::Physical(r) => Some(r),
                _ => None,
            },
        ]
        .into_iter()
        .flatten()
        {
            let r = root(&parents, i);
            if locations.insert(r, loc).is_some_and(|old| old != loc) {
                return err("tied-operand", o);
            }
        }
    }
    for (i, (o, op, is_condition)) in operands.iter().enumerate() {
        if let Some(&loc) = locations.get(&root(&parents, i)) {
            check_preg(p, loc, o.ty)?;
            if let PReg::Special(s) = loc {
                // Selected operations explicitly declare their implicit effects; semantic
                // mask operations own only the Exec effect in the appropriate direction.
                let allowed = o.implicit
                    && match op {
                        Some(Op::Selected(_)) => true,
                        Some(Op::SaveExec | Op::VMov) => {
                            s == Special::Exec && o.access == Access::Use
                        }
                        Some(Op::RestoreExec) => s == Special::Exec && o.access == Access::Def,
                        None => *is_condition && s == Special::Scc && o.access == Access::Use,
                        _ => false,
                    };
                if !allowed {
                    return err("special-register-role", (op, o));
                }
            }
        }
    }
    Ok(())
}
