//! Fixed-point block liveness and global instruction positions for one kernel.
use crate::ir::{Block, Terminator};
use crate::reg::VReg;
use crate::reg::{Operand, Register};
use std::collections::BTreeSet;

static RETURN: Terminator = Terminator::Return;
/// The block's terminator; structural verification rejects a missing one.
pub(crate) fn terminator(block: &Block) -> &Terminator {
    block.terminator.as_ref().unwrap_or(&RETURN)
}
/// Per-block live sets, in block order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Liveness {
    pub live_in: Vec<BTreeSet<VReg>>,
    pub live_out: Vec<BTreeSet<VReg>>,
}

/// The first position of each block. Within a block, a parameter is defined at
/// its base, instruction `i` reads at `base + 2i + 1` and writes at
/// `base + 2i + 2`, the terminator reads at `base + 2 * len + 1`, and the block
/// ends at `base + 2 * len + 2`.
pub(crate) fn bases(blocks: &[Block]) -> Vec<usize> {
    let mut bases = Vec::with_capacity(blocks.len());
    let mut base = 0;
    for b in blocks {
        bases.push(base);
        base += 2 * b.instructions.len() + 2;
    }
    bases
}

/// The operands the terminator reads (edge arguments and the branch
/// condition), which it reads simultaneously.
pub(crate) fn terminator_reads(term: &Terminator) -> impl Iterator<Item = &Operand> {
    let (condition, edges): (Option<&Operand>, Vec<&crate::ir::Edge>) = match term {
        Terminator::Branch(e) => (None, vec![e]),
        Terminator::BranchIf {
            condition,
            then_edge,
            else_edge,
        } => (Some(condition), vec![then_edge, else_edge]),
        Terminator::BranchExecZero { zero, nonzero } => (None, vec![zero, nonzero]),
        Terminator::Return => (None, vec![]),
    };
    condition
        .into_iter()
        .chain(edges.into_iter().flat_map(|e| e.args.iter()))
}

/// Every operand the terminator reads, mutably; structural verification
/// has already rejected a block without one.
pub(crate) fn terminator_operands_mut(block: &mut Block) -> Vec<&mut Operand> {
    let Some(term) = block.terminator.as_mut() else {
        return Vec::new();
    };
    match term {
        Terminator::Branch(e) => e.args.iter_mut().collect(),
        Terminator::BranchIf {
            condition,
            then_edge,
            else_edge,
        } => {
            let mut out = vec![condition];
            out.extend(then_edge.args.iter_mut());
            out.extend(else_edge.args.iter_mut());
            out
        }
        Terminator::BranchExecZero { zero, nonzero } => zero
            .args
            .iter_mut()
            .chain(nonzero.args.iter_mut())
            .collect(),
        Terminator::Return => vec![],
    }
}

fn virtual_of(reg: Register) -> Option<VReg> {
    match reg {
        Register::Virtual(v) => Some(v),
        _ => None,
    }
}

/// Backward fixed point: `live_in = upward-exposed uses ∪ (live_out − defs)`.
pub(crate) fn liveness(blocks: &[Block]) -> Liveness {
    let n = blocks.len();
    let mut uses = vec![BTreeSet::new(); n];
    let mut defs = vec![BTreeSet::new(); n];
    let mut order = std::collections::BTreeMap::new();
    for (i, b) in blocks.iter().enumerate() {
        order.insert(b.id, i);
    }
    for (i, b) in blocks.iter().enumerate() {
        for p in &b.params {
            if let Some(v) = virtual_of(p.reg) {
                defs[i].insert(v);
            }
        }
        for inst in &b.instructions {
            for o in inst.operands.iter().filter(|o| o.access.reads()) {
                if let Some(v) = virtual_of(o.reg) {
                    if !defs[i].contains(&v) {
                        uses[i].insert(v);
                    }
                }
            }
            for o in inst.operands.iter().filter(|o| o.access.writes()) {
                if let Some(v) = virtual_of(o.reg) {
                    defs[i].insert(v);
                }
            }
        }
        for o in terminator_reads(terminator(b)) {
            if let Some(v) = virtual_of(o.reg) {
                if !defs[i].contains(&v) {
                    uses[i].insert(v);
                }
            }
        }
    }
    let mut live_in = uses.clone();
    let mut live_out = vec![BTreeSet::new(); n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let mut out = BTreeSet::new();
            for edge in terminator(&blocks[i]).edges() {
                let to = order[&edge.target];
                out.extend(live_in[to].iter().copied());
            }
            let mut inp = out.difference(&defs[i]).copied().collect::<BTreeSet<_>>();
            inp.extend(uses[i].iter().copied());
            if out != live_out[i] || inp != live_in[i] {
                live_out[i] = out;
                live_in[i] = inp;
                changed = true;
            }
        }
        if !changed {
            return Liveness { live_in, live_out };
        }
    }
}
