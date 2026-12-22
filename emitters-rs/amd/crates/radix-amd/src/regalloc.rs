//! Deterministic whole-tuple first fit over the kernel's control-flow graph.
use crate::ir::{Block, Inst, Module, Stage};
use crate::legalize::legalize;
use crate::liveness::{
    Liveness as BlockLiveness, bases, liveness, terminator, terminator_operands_mut,
    terminator_reads,
};
use crate::reg::{Bank, PReg, Register, Type, VReg};
use crate::target::TargetProfile;
use crate::units::{Layout, Unit};
use crate::verify::{Error, err};
use crate::verify_phys;
use std::collections::{BTreeMap, HashMap};
use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Exact high-water marks, including holes below the last used register. These
/// are bank-local counts, before resource granule rounding or the AGPR offset.
pub struct RegisterUsage {
    pub sgprs: u16,
    pub vgprs: u16,
    pub agprs: u16,
}
impl RegisterUsage {
    fn record(&mut self, reg: PReg) {
        if let PReg::General { bank, index, width } = reg {
            let count = match bank {
                Bank::Scalar => &mut self.sgprs,
                Bank::Vector => &mut self.vgprs,
                Bank::Accum => &mut self.agprs,
            };
            *count = (*count).max(index + u16::from(width));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// The legalized source retains value identities for independent verification.
    pub legalized: Module,
    pub physical: Module,
    /// One register usage report per kernel, in module order.
    pub usage: Vec<RegisterUsage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AllocError {
    InvalidIr(Error),
    OutOfRegisters { bank: Bank, width: u8 },
    Verification(Error),
}
impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIr(error) => write!(f, "invalid allocation input: {error}"),
            Self::OutOfRegisters { bank, width } => {
                write!(f, "out of {bank:?} registers for a {width}-word tuple")
            }
            Self::Verification(error) => write!(f, "invalid physical allocation: {error}"),
        }
    }
}
impl std::error::Error for AllocError {}
impl From<Error> for AllocError {
    fn from(error: Error) -> Self {
        Self::InvalidIr(error)
    }
}

/// Legalize, allocate, and verify without spilling or accepting a partial result.
/// Every virtual value keeps one location over the whole kernel; a block
/// parameter therefore shares its location with the values transferred to it,
/// so each edge's parallel copy is the identity.
pub fn allocate(module: &Module) -> Result<Allocation, AllocError> {
    let legalized = legalize(module)?;
    let mut physical = legalized.clone();
    physical.stage = Stage::Physical;
    let usage = physical
        .kernels
        .iter_mut()
        .map(|k| allocate_kernel(&legalized.profile, &mut k.blocks))
        .collect::<Result<Vec<_>, _>>()?;
    verify_phys::verify(&legalized, &physical, &usage).map_err(AllocError::Verification)?;
    Ok(Allocation {
        legalized,
        physical,
        usage,
    })
}

// Inclusive endpoints. Instructions read before they write, so a last read
// can share a location with a definition on that instruction (tied or not).
#[derive(Clone, Copy)]
struct Interval {
    start: usize,
    end: usize,
    ty: Type,
    fixed: Option<PReg>,
}
impl Interval {
    fn constrain(&mut self, loc: Option<PReg>) -> Result<(), Error> {
        if let Some(reg) = loc {
            if self.fixed.is_some_and(|old| old != reg) {
                return err("fixed-register", (self.fixed, reg));
            }
            self.fixed = Some(reg);
        }
        Ok(())
    }
}

struct Liveness {
    intervals: Vec<Interval>,
    vregs: HashMap<VReg, usize>,
    ties: Vec<(usize, usize)>,
    reserved: Reservations,
    usage: RegisterUsage,
}
impl Liveness {
    fn define(
        &mut self,
        reg: Register,
        ty: Type,
        fixed: Option<PReg>,
        pos: usize,
    ) -> Result<Option<usize>, Error> {
        let id = self.intervals.len();
        match reg {
            Register::Virtual(v) => {
                self.vregs.insert(v, id);
            }
            Register::Physical(r) => {
                self.reserved.define_physical(r, pos)?;
                self.usage.record(r);
                return Ok(None);
            }
            Register::Literal(_) => return err("literal-definition", reg),
        }
        self.intervals.push(Interval {
            start: pos,
            end: pos,
            ty,
            fixed,
        });
        Ok(Some(id))
    }

    fn read(
        &mut self,
        reg: Register,
        fixed: Option<PReg>,
        pos: usize,
    ) -> Result<Option<usize>, Error> {
        let id = match reg {
            Register::Literal(_) => return Ok(None),
            Register::Virtual(v) => match self.vregs.get(&v) {
                Some(&id) => id,
                None => return err("undefined-vreg", v),
            },
            Register::Physical(r) => {
                self.reserved.read_physical(r, pos)?;
                return Ok(None);
            }
        };
        let interval = &mut self.intervals[id];
        interval.end = pos;
        interval.constrain(fixed)?;
        Ok(Some(id))
    }

    fn compute(
        profile: &TargetProfile,
        blocks: &[Block],
        cfg: &BlockLiveness,
    ) -> Result<Self, Error> {
        let mut live = Self {
            intervals: Vec::new(),
            vregs: HashMap::new(),
            ties: Vec::new(),
            reserved: Reservations {
                layout: Layout::new(profile, profile.vgpr.count),
                units: HashMap::new(),
            },
            usage: RegisterUsage::default(),
        };
        let bases = bases(blocks);
        let base = |b: usize| bases[b];
        // Definitions come first, so a value defined later in block order than
        // a backedge that reads it still has an interval when the read arrives.
        for (b, block) in blocks.iter().enumerate() {
            for p in &block.params {
                live.define(p.reg, p.ty, None, base(b))?;
            }
            for (i, inst) in block.instructions.iter().enumerate() {
                let write = base(b) + 2 * i + 2;
                for o in inst.operands.iter().filter(|o| o.access.writes()) {
                    if let Register::Virtual(_) = o.reg {
                        live.define(o.reg, o.ty, o.fixed, write)?;
                    }
                }
            }
        }
        for (b, block) in blocks.iter().enumerate() {
            let base = base(b);
            for (i, inst) in block.instructions.iter().enumerate() {
                let read = base + 2 * i + 1;
                let mut values = vec![None; inst.operands.len()];
                for (o, value) in inst.operands.iter().zip(&mut values) {
                    if o.access.reads() {
                        *value = live.read(o.reg, o.fixed, read)?;
                    }
                }
                for (o, value) in inst.operands.iter().zip(&mut values) {
                    if o.access.writes() {
                        // Virtual intervals were created by the first pass in
                        // position order; only physical reservations remain.
                        *value = match o.reg {
                            Register::Virtual(v) => Some(live.vregs[&v]),
                            _ => live.define(o.reg, o.ty, o.fixed, read + 1)?,
                        };
                    }
                }
                live.ties(inst, values)?;
            }
            let end = base + 2 * block.instructions.len() + 1;
            for o in terminator_reads(terminator(block)) {
                live.read(o.reg, o.fixed, end)?;
            }
        }
        // A parameter and every value an edge transfers into it form one tie.
        for block in blocks {
            for edge in terminator(block).edges() {
                let Some(target) = blocks.iter().position(|b| b.id == edge.target) else {
                    return err("unknown-block", edge.target);
                };
                for (arg, param) in edge.args.iter().zip(&blocks[target].params) {
                    match (arg.reg, param.reg) {
                        (Register::Virtual(a), Register::Virtual(p)) => {
                            let (a, p) = (live.vregs[&a], live.vregs[&p]);
                            live.ties.push((a, p));
                        }
                        (Register::Physical(r), Register::Virtual(p)) => {
                            live.intervals[live.vregs[&p]].constrain(Some(r))?;
                        }
                        (Register::Virtual(a), Register::Physical(r)) => {
                            live.intervals[live.vregs[&a]].constrain(Some(r))?;
                        }
                        (Register::Physical(a), Register::Physical(p)) if a == p => {}
                        (a, p) => return err("edge-copy", (a, p)),
                    }
                }
            }
        }
        // A value live across a block, in or out, holds its location there too.
        let ends = bases
            .iter()
            .enumerate()
            .map(|(b, &base)| base + 2 * blocks[b].instructions.len() + 2)
            .collect::<Vec<_>>();
        for b in 0..blocks.len() {
            for &v in &cfg.live_in[b] {
                let interval = &mut live.intervals[live.vregs[&v]];
                interval.start = interval.start.min(bases[b]);
            }
            for &v in &cfg.live_out[b] {
                let interval = &mut live.intervals[live.vregs[&v]];
                interval.end = interval.end.max(ends[b]);
            }
        }
        Ok(live)
    }

    fn ties(&mut self, inst: &Inst, values: Vec<Option<usize>>) -> Result<(), Error> {
        for (i, o) in inst.operands.iter().enumerate() {
            if let Some(t) = o.tied {
                let Some((other, &value)) = inst.operands.get(t).zip(values.get(t)) else {
                    return err("tied-operand", o);
                };
                // Explicit operands already have unit-level reservations.
                // A mixed tie constrains the virtual's whole tuple, even if
                // the physical read combines units from several definitions.
                match (values[i], value, o.reg, other.reg) {
                    (Some(a), Some(b), _, _) => self.ties.push((a, b)),
                    (Some(id), None, _, Register::Physical(r))
                    | (None, Some(id), Register::Physical(r), _) => {
                        self.intervals[id].constrain(Some(r))?;
                    }
                    (None, None, Register::Physical(_), Register::Physical(_)) => {}
                    _ => return err("tied-operand", o),
                }
            }
        }
        Ok(())
    }

    fn groups(&self) -> Result<Vec<Group>, Error> {
        let mut edges = vec![Vec::new(); self.intervals.len()];
        for &(a, b) in &self.ties {
            edges[a].push(b);
            edges[b].push(a);
        }
        let mut seen = vec![false; self.intervals.len()];
        let mut groups = Vec::new();
        for id in 0..self.intervals.len() {
            if seen[id] {
                continue;
            }
            let mut members = vec![id];
            seen[id] = true;
            let mut i = 0;
            while i < members.len() {
                for &next in &edges[members[i]] {
                    if !std::mem::replace(&mut seen[next], true) {
                        members.push(next);
                    }
                }
                i += 1;
            }
            members.sort_unstable_by_key(|&id| (self.intervals[id].start, id));
            let mut span = self.intervals[members[0]];
            for &id in &members[1..] {
                let interval = self.intervals[id];
                if interval.start <= span.end {
                    return err("overlapping-tie", (interval.ty, interval.start));
                }
                // A tied def starts immediately after the input read. With no
                // live overlap the connected component is one contiguous span.
                span.end = interval.end;
                span.constrain(interval.fixed)?;
            }
            groups.push(Group { span, members });
        }
        groups.sort_by_key(|g| g.span.start);
        Ok(groups)
    }
}
struct Group {
    span: Interval,
    members: Vec<usize>,
}

// All reservations for one unit are disjoint. A predecessor query therefore
// checks whether any reservation intersects the proposed span, even precolors
// that start after it. Reserve fixed spans before considering any virtuals.
struct Reservations {
    layout: Layout,
    units: HashMap<Unit, BTreeMap<usize, usize>>,
}
impl Reservations {
    // During the forward walk, the latest span of each unit is its reaching
    // definition. A partial write starts new spans only for the units it touches.
    fn define_physical(&mut self, reg: PReg, pos: usize) -> Result<(), Error> {
        for unit in self.layout.units(reg) {
            if self
                .units
                .entry(unit)
                .or_default()
                .insert(pos, pos)
                .is_some()
            {
                return err("fixed-overlap", (reg, pos));
            }
        }
        Ok(())
    }

    fn read_physical(&mut self, reg: PReg, pos: usize) -> Result<(), Error> {
        for unit in self.layout.units(reg) {
            let spans = self.units.entry(unit).or_default();
            if let Some(mut latest) = spans.last_entry() {
                latest.insert(pos);
            } else if matches!(reg, PReg::Special(_)) {
                // Architectural state can be read before its first explicit write.
                spans.insert(0, pos);
            } else {
                return err("undefined-physical", reg);
            }
        }
        Ok(())
    }

    fn available(&self, reg: PReg, span: Interval) -> bool {
        self.layout.units(reg).all(|unit| {
            self.units
                .get(&unit)
                .and_then(|spans| spans.range(..=span.end).next_back())
                .is_none_or(|(_, &end)| end < span.start)
        })
    }
    fn reserve(&mut self, reg: PReg, span: Interval) {
        for unit in self.layout.units(reg) {
            self.units
                .entry(unit)
                .or_default()
                .insert(span.start, span.end);
        }
    }
}

fn allocate_kernel(
    profile: &TargetProfile,
    blocks: &mut [Block],
) -> Result<RegisterUsage, AllocError> {
    let mut live = Liveness::compute(profile, blocks, &liveness(blocks))?;
    let groups = live.groups()?;
    let reserved = &mut live.reserved;
    let mut assigned = vec![None; live.intervals.len()];
    for g in groups
        .iter()
        .filter(|g| g.span.fixed.is_some())
        .chain(groups.iter().filter(|g| g.span.fixed.is_none()))
    {
        let (bank, width) = g.span.ty.tuple();
        let reg = if let Some(reg) = g.span.fixed {
            if !reserved.available(reg, g.span) {
                return Err(AllocError::InvalidIr(Error {
                    kind: "fixed-overlap",
                    detail: format!("{reg:?} at {}..={}", g.span.start, g.span.end),
                }));
            }
            reg
        } else {
            let count = match bank {
                Bank::Scalar => profile.sgpr.count,
                Bank::Vector => profile.vgpr.count,
                Bank::Accum => profile.accum.map_or(0, |a| a.bank.count),
            };
            let fit = count
                .checked_sub(u16::from(width))
                .filter(|_| profile.tuple_widths.contains(&width));
            fit.and_then(|last| {
                (0..=last)
                    .step_by(usize::from(width))
                    .map(|index| PReg::General { bank, index, width })
                    .find(|&reg| reserved.available(reg, g.span))
            })
            .ok_or(AllocError::OutOfRegisters { bank, width })?
        };
        reserved.reserve(reg, g.span);
        live.usage.record(reg);
        for &id in &g.members {
            assigned[id] = Some(reg);
        }
    }
    let apply = |reg: &mut Register| {
        if let Register::Virtual(v) = *reg {
            let Some(loc) = live.vregs.get(&v).and_then(|&id| assigned[id]) else {
                return err("unallocated-vreg", v);
            };
            *reg = Register::Physical(loc);
        }
        Ok(())
    };
    for block in blocks {
        for p in &mut block.params {
            apply(&mut p.reg)?;
        }
        for o in block.instructions.iter_mut().flat_map(|i| &mut i.operands) {
            apply(&mut o.reg)?;
        }
        for o in terminator_operands_mut(block) {
            apply(&mut o.reg)?;
        }
    }
    Ok(live.usage)
}
