//! Independent allocation verification by symbolic register replay over the CFG.
use crate::ir::{Block, Edge, Module, Param, Stage, Terminator};
use crate::liveness::{liveness, terminator};
use crate::reg::{Bank, PReg, Register, VReg};
use crate::regalloc::RegisterUsage;
use crate::target::{PortUse, TargetProfile};
use crate::units::{Layout, Unit};
use crate::verify::{Error, err};
use std::collections::HashMap;

/// Verify the physical kernels against their legalized source and per-kernel
/// usage reports. The source is needed: after replacing SSA names with
/// registers, an overwritten live value is indistinguishable from an intended
/// reuse. This pass uses neither the allocator's intervals nor its assignments.
///
/// Each block is replayed from the merged exit states of its predecessors.
/// A unit on which two predecessors disagree, or that an arm overwrote while
/// another arm kept it live, no longer holds the value a later block reads.
pub fn verify(source: &Module, physical: &Module, usage: &[RegisterUsage]) -> Result<(), Error> {
    if source.stage != Stage::Virtual || physical.stage != Stage::Physical {
        return err("allocation-stage", (source.stage, physical.stage));
    }
    crate::verify::verify(source)?;
    crate::verify::verify(physical)?;
    if source.profile != physical.profile
        || source.kernels.len() != physical.kernels.len()
        || usage.len() != physical.kernels.len()
    {
        return err("allocation-shape", "profile, kernel or report mismatch");
    }
    for ((src, dst), &reported) in source.kernels.iter().zip(&physical.kernels).zip(usage) {
        if src.name != dst.name || src.blocks.len() != dst.blocks.len() {
            return err("allocation-shape", (&src.name, &dst.name));
        }
        verify_kernel(&physical.profile, &src.blocks, &dst.blocks, reported)?;
    }
    Ok(())
}

/// Last writer of each hardware unit, the value each virtual register holds,
/// and the expected writers of explicit physical units in the source's view.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct State {
    units: HashMap<Unit, usize>,
    virtuals: HashMap<VReg, (PReg, usize)>,
    physical: HashMap<Unit, usize>,
}
impl State {
    /// Keep only what the other predecessor agrees on; returns whether
    /// anything was erased.
    fn merge(&mut self, other: &State) -> bool {
        let before = self.units.len() + self.virtuals.len() + self.physical.len();
        self.units.retain(|k, v| other.units.get(k) == Some(v));
        self.virtuals
            .retain(|k, v| other.virtuals.get(k) == Some(v));
        self.physical
            .retain(|k, v| other.physical.get(k) == Some(v));
        self.units.len() + self.virtuals.len() + self.physical.len() != before
    }
}

fn position(blocks: &[Block], target: crate::ir::BlockId) -> Result<usize, Error> {
    blocks
        .iter()
        .position(|b| b.id == target)
        .ok_or_else(|| Error {
            kind: "unknown-block",
            detail: format!("{target:?}"),
        })
}

/// Stable value identities for every definition site, independent of the
/// order in which blocks are replayed.
struct Sites {
    params: Vec<Vec<usize>>,
    instructions: Vec<Vec<Vec<usize>>>,
    values: HashMap<VReg, usize>,
}
fn sites(blocks: &[Block]) -> Sites {
    let mut sites = Sites {
        params: Vec::new(),
        instructions: Vec::new(),
        values: HashMap::new(),
    };
    let mut next = 0;
    for b in blocks {
        let mut params = Vec::new();
        for p in &b.params {
            params.push(next);
            if let Register::Virtual(v) = p.reg {
                sites.values.insert(v, next);
            }
            next += 1;
        }
        sites.params.push(params);
        let mut instructions = Vec::new();
        for inst in &b.instructions {
            let mut operands = Vec::new();
            for o in &inst.operands {
                let id = next;
                next += 1;
                if let (true, Register::Virtual(v)) = (o.access.writes(), o.reg) {
                    sites.values.insert(v, id);
                }
                operands.push(id);
            }
            instructions.push(operands);
        }
        sites.instructions.push(instructions);
    }
    sites
}

fn verify_kernel(
    profile: &TargetProfile,
    src: &[Block],
    dst: &[Block],
    usage: RegisterUsage,
) -> Result<(), Error> {
    if usage.sgprs > profile.sgpr.count
        || usage.vgprs > profile.vgpr.count
        || usage.agprs > profile.accum.map_or(0, |a| a.bank.count)
    {
        return err("register-budget", usage);
    }
    let live = liveness(src);
    let mut machine = Machine {
        layout: Layout::new(profile, usage.vgprs),
        profile: profile.clone(),
        sites: sites(src),
        architectural: HashMap::new(),
        clock: 0,
        usage,
        uncovered: None,
        state: State::default(),
        batches: HashMap::new(),
        lenient: false,
    };
    let n = src.len();
    let mut entry: Vec<Option<State>> = vec![None; n];
    // Reach a fixed point first: a state only ever loses units, so a read that
    // fails against a partial state is not yet evidence of an interference.
    loop {
        let mut changed = false;
        for b in 0..n {
            if b > 0 && entry[b].is_none() {
                continue;
            }
            let state = if b == 0 {
                State::default()
            } else {
                entry[b].clone().unwrap_or_default()
            };
            let Some(exit) = machine.flow(b, &src[b], &dst[b], state) else {
                continue;
            };
            let edges = terminator(&src[b])
                .edges()
                .into_iter()
                .zip(terminator(&dst[b]).edges());
            for (edge, allocated) in edges {
                let Ok(to) = position(src, edge.target) else {
                    continue;
                };
                let Ok(next) =
                    machine.transfer(&exit, edge, allocated, &src[to].params, &dst[to].params)
                else {
                    continue;
                };
                changed |= match &mut entry[to] {
                    None => {
                        entry[to] = Some(next);
                        true
                    }
                    Some(current) => current.merge(&next),
                };
            }
        }
        if !changed {
            break;
        }
    }
    machine.lenient = false;
    for b in 0..n {
        let state = match &entry[b] {
            Some(state) => state.clone(),
            None if b == 0 => State::default(),
            None => return err("unreachable-block", src[b].id),
        };
        for &v in &live.live_in[b] {
            machine.live_in(&state, v)?;
        }
        let exit = machine.replay(b, &src[b], &dst[b], state)?;
        if std::mem::discriminant(terminator(&src[b]))
            != std::mem::discriminant(terminator(&dst[b]))
        {
            return err("allocation-shape", (src[b].id, dst[b].id));
        }
        let targets = |t: &Terminator| t.edges().iter().map(|e| e.target).collect::<Vec<_>>();
        if targets(terminator(&src[b])) != targets(terminator(&dst[b])) {
            return err("allocation-shape", (src[b].id, dst[b].id));
        }
        if let Terminator::BranchIf { condition, .. } = terminator(&src[b]) {
            if let Terminator::BranchIf {
                condition: actual, ..
            } = terminator(&dst[b])
            {
                if let Some(loc) = location(condition.reg, actual.reg)? {
                    machine.state = exit.clone();
                    machine.held(condition.reg, loc)?;
                }
            }
        }
        let edges = terminator(&src[b])
            .edges()
            .into_iter()
            .zip(terminator(&dst[b]).edges());
        for (edge, allocated) in edges {
            let to = position(src, edge.target)?;
            machine.transfer(&exit, edge, allocated, &src[to].params, &dst[to].params)?;
        }
    }
    if let Some(loc) = machine.uncovered {
        return err("register-high-water", (usage, loc));
    }
    Ok(())
}

fn location(source: Register, allocated: Register) -> Result<Option<PReg>, Error> {
    match (source, allocated) {
        (Register::Literal(a), Register::Literal(b)) if a == b => Ok(None),
        (Register::Virtual(_), Register::Physical(reg)) => Ok(Some(reg)),
        (Register::Physical(a), Register::Physical(b)) if a == b => Ok(Some(b)),
        (Register::Physical(_), _) => err("fixed-register", (source, allocated)),
        _ => err("allocation-shape", (source, allocated)),
    }
}

struct Machine {
    layout: Layout,
    profile: TargetProfile,
    sites: Sites,
    /// Identity of architectural state read before any explicit write.
    architectural: HashMap<Unit, usize>,
    /// Distinguishes the writes of one instruction from the next.
    clock: usize,
    usage: RegisterUsage,
    uncovered: Option<PReg>,
    state: State,
    batches: HashMap<Unit, usize>,
    lenient: bool,
}
impl Machine {
    /// One lenient replay, or `None` when the block's shape does not match.
    fn flow(&mut self, b: usize, src: &Block, dst: &Block, state: State) -> Option<State> {
        self.lenient = true;
        let exit = self.replay(b, src, dst, state);
        self.lenient = false;
        exit.ok()
    }

    fn soft(&self, kind: &'static str, detail: impl std::fmt::Debug) -> Result<(), Error> {
        if self.lenient {
            Ok(())
        } else {
            err(kind, detail)
        }
    }

    fn live_in(&mut self, state: &State, v: VReg) -> Result<(), Error> {
        match state.virtuals.get(&v) {
            Some(&(loc, value))
                if self
                    .layout
                    .units(loc)
                    .all(|unit| state.units.get(&unit) == Some(&value)) =>
            {
                self.touch(loc);
                Ok(())
            }
            Some((loc, _)) => self.soft("live-overlap", (v, loc)),
            None => self.soft("live-overlap", (v, "no definition reaches")),
        }
    }

    /// Apply one edge's parallel transfers to a copy of the exit state. Every
    /// source is read before any destination unit is written, and a transfer
    /// must be the identity: no copy exists in the physical code.
    fn transfer(
        &mut self,
        exit: &State,
        edge: &Edge,
        allocated: &Edge,
        params: &[Param],
        allocated_params: &[Param],
    ) -> Result<State, Error> {
        let next = exit.clone();
        let mut moves = Vec::new();
        for (i, ((arg, allocated), param)) in edge
            .args
            .iter()
            .zip(&allocated.args)
            .zip(params)
            .enumerate()
        {
            self.state = exit.clone();
            self.batches.clear();
            let from = location(arg.reg, allocated.reg)?;
            let Register::Physical(to) = allocated_params[i].reg else {
                return err("allocation-shape", allocated_params[i].reg);
            };
            if from != Some(to) {
                return err("edge-copy", (from, to));
            }
            // The source must still hold the transferred value.
            self.held(arg.reg, to)?;
            // The parameter is a new value: whatever the path delivered now
            // has the parameter's identity, so every predecessor agrees.
            moves.push((
                param.reg,
                to,
                self.sites.values[&match param.reg {
                    Register::Virtual(v) => v,
                    other => return err("allocation-shape", other),
                }],
            ));
        }
        self.state = next;
        self.batches.clear();
        self.clock += 1;
        let batch = self.clock;
        for (source, loc, value) in moves {
            self.write(source, loc, value, batch)?;
        }
        Ok(std::mem::take(&mut self.state))
    }

    fn replay(
        &mut self,
        bi: usize,
        src: &Block,
        dst: &Block,
        state: State,
    ) -> Result<State, Error> {
        if src.id != dst.id
            || src.params.len() != dst.params.len()
            || src.instructions.len() != dst.instructions.len()
        {
            return err("allocation-shape", (src.id, dst.id));
        }
        self.state = state;
        self.batches.clear();
        for (i, (a, b)) in src.params.iter().zip(&dst.params).enumerate() {
            if a.ty != b.ty {
                return err("allocation-shape", (a, b));
            }
            let Some(loc) = location(a.reg, b.reg)? else {
                return err("literal-parameter", b);
            };
            self.clock += 1;
            // Entry parameters are ABI live-ins. A join's parameters arrive on
            // its edges, which already named their values and locations.
            if bi == 0 {
                self.write(a.reg, loc, self.sites.params[bi][i], self.clock)?;
            } else {
                self.touch(loc);
            }
        }
        for (ii, (before, after)) in src.instructions.iter().zip(&dst.instructions).enumerate() {
            if before.op != after.op || before.operands.len() != after.operands.len() {
                return err("allocation-shape", (&before.op, &after.op));
            }
            let mut ports = PortUse::default();
            // Consume all inputs before performing any writes. A valid dying use
            // and a new def can share a tuple, but two writes cannot share a unit.
            for (a, b) in before.operands.iter().zip(&after.operands) {
                if a.ty != b.ty
                    || a.access != b.access
                    || a.implicit != b.implicit
                    || a.fixed != b.fixed
                    || a.tied != b.tied
                {
                    return err("allocation-shape", (a, b));
                }
                let loc = location(a.reg, b.reg)?;
                if b.access.reads() {
                    if let Some(loc) = loc {
                        self.held(a.reg, loc)?;
                    }
                }
                ports.add(b);
            }
            if after.is_valu() && !ports.fits(&self.profile) {
                return err("valu-ports", after);
            }
            self.clock += 1;
            let batch = self.clock;
            for (i, (a, b)) in before.operands.iter().zip(&after.operands).enumerate() {
                if b.access.writes() {
                    let Register::Physical(loc) = b.reg else {
                        return err("allocation-shape", (a, b));
                    };
                    let value = self.sites.instructions[bi][ii][i];
                    self.write(a.reg, loc, value, batch)?;
                }
            }
        }
        Ok(std::mem::take(&mut self.state))
    }

    fn touch(&mut self, loc: PReg) {
        if let PReg::General { bank, index, width } = loc {
            let count = match bank {
                Bank::Scalar => self.usage.sgprs,
                Bank::Vector => self.usage.vgprs,
                Bank::Accum => self.usage.agprs,
            };
            if u32::from(index) + u32::from(width) > u32::from(count) {
                self.uncovered = Some(loc);
            }
        }
    }

    /// The value `source` holds at `loc`, checking that nothing has replaced
    /// it since its definition.
    fn held(&mut self, source: Register, loc: PReg) -> Result<usize, Error> {
        self.touch(loc);
        match source {
            Register::Virtual(v) => {
                let Some(&(assigned, value)) = self.state.virtuals.get(&v) else {
                    return self.soft("live-overlap", (source, loc)).map(|()| 0);
                };
                if assigned != loc {
                    return self
                        .soft("value-location", (v, assigned, loc))
                        .map(|()| value);
                }
                if self
                    .layout
                    .units(loc)
                    .any(|unit| self.state.units.get(&unit) != Some(&value))
                {
                    return self.soft("live-overlap", (source, loc)).map(|()| value);
                }
                Ok(value)
            }
            Register::Physical(reg) => {
                for (bank_unit, hw_unit) in Layout::bank_units(reg).zip(self.layout.units(loc)) {
                    let Some(&expected) = self.state.physical.get(&bank_unit) else {
                        if matches!(reg, PReg::Special(_)) {
                            // Architectural state read before its first
                            // explicit write on this path.
                            let next = self.architectural.len();
                            let value = *self.architectural.entry(hw_unit).or_insert(next);
                            let clock = self.clock;
                            return self
                                .write(source, loc, value, clock)
                                .map(|()| value)
                                .or_else(|e| self.soft(&e.kind, e.detail).map(|()| value));
                        }
                        return self.soft("undefined-physical", reg).map(|()| 0);
                    };
                    if self.state.units.get(&hw_unit) != Some(&expected) {
                        return self.soft("live-overlap", (source, loc)).map(|()| expected);
                    }
                }
                Ok(self
                    .layout
                    .units(loc)
                    .next()
                    .and_then(|unit| self.state.units.get(&unit).copied())
                    .unwrap_or(0))
            }
            Register::Literal(_) => self.soft("literal-register", source).map(|()| 0),
        }
    }

    fn write(
        &mut self,
        source: Register,
        loc: PReg,
        value: usize,
        batch: usize,
    ) -> Result<(), Error> {
        self.touch(loc);
        let mut overlap = Ok(());
        for unit in self.layout.units(loc) {
            if self.batches.insert(unit, batch) == Some(batch) {
                overlap = self.soft("live-overlap", (source, loc));
            }
            self.state.units.insert(unit, value);
        }
        match source {
            Register::Virtual(v) => {
                self.state.virtuals.insert(v, (loc, value));
            }
            Register::Physical(r) => {
                for unit in Layout::bank_units(r) {
                    self.state.physical.insert(unit, value);
                }
            }
            Register::Literal(_) => {
                overlap = Err(Error {
                    kind: "literal-definition",
                    detail: format!("{source:?}"),
                })
            }
        }
        overlap
    }
}
