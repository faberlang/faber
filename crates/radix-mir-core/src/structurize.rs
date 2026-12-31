//! Target-neutral conversion of a MIR control-flow graph into an owned `Region` tree.
//!
//! Device admission uses these entry points to decide whether control flow has a structured
//! form. The tree keeps block IDs and cloned condition/return operands, not statements or
//! type metadata: consumers still need the original function and its validation context.
//! This is structural analysis, not MIR type validation or target capability selection.
//!
//! The first block is the entry. Block IDs must be unique but need not equal vector positions;
//! uniqueness is a caller obligation, not checked here. Only reachable blocks are inspected;
//! unreachable blocks are omitted. Reachable `Goto`, `Branch`, `Return`, `ReturnError`, and
//! `Unreachable` terminators are supported. Other terminators, missing edge targets, irreducible loops,
//! and jumps that require labelled outer-loop exits are emitted as `BreakOuter` /
//! `ContinueOuter` relative to the innermost enclosing loop. Neither the input function nor
//! shared state is mutated; no diagnostics, files, or processes are produced.
//!
//! A depth-first traversal separates back edges from a forward DAG. Reverse-topological
//! reachability selects branch joins and loop continuations. Natural loops are built by
//! walking predecessors from back-edge sources, then checked for a single entry. In a loop,
//! an edge to its header becomes `Continue` and an edge to its chosen continuation becomes
//! `Break`; an edge to an enclosing outer loop's header or exit becomes `ContinueOuter(depth)`
//! or `BreakOuter(depth)` where `depth >= 1` counts outer active loops (`1` is the parent of
//! the innermost loop). Multiple exits use a common reachable continuation when available,
//! otherwise a longest-continuation heuristic; the walker still refuses unplaceable/shared paths.
//!
//! The default mode selects the earliest common reachable branch join; this is not a general
//! post-dominator computation. The tail-duplicating mode additionally computes must-pass
//! sets on the forward DAG, preferring joins every arm must pass and allowing shared tails
//! in exclusive arms under a bounded emission budget. Neither mode accepts every possible CFG.
//!
//! Successful trees have a top-level `Seq`; each `If` arm and loop body is also a `Seq`.
//! `Block` means statements only: its terminator is represented by subsequent tree nodes.
//! Empty sequences are legitimate, for example for an arm going directly to a join. Default
//! mode emits each reachable block once; duplication mode may repeat it on exclusive paths.
//! `ReturnError` becomes a `Fault` ordinal in function block order, including unreachable
//! error blocks in the numbering. Constant-text eligibility is checked separately by
//! `crate::throw_sites`; the ABI adds index-fault counts to form the final fault slot.

use crate::{MirBlockId, MirFunction, MirOperand, MirTerminatorKind};

/// Structured control flow referring back to blocks and operands of one MIR function.
///
/// Only trees returned by the structurizer carry its shape guarantees. A consumer executes
/// the referenced block's statements once per visit, not its original terminator as well.
/// All IDs and operands retain their original function-local meaning; the tree does not
/// renumber blocks or carry declarations. Keep the function snapshot coherent with the tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Region {
    /// Ordered regions executed one after another; an empty sequence does nothing.
    /// A terminating child prevents execution of the remaining children.
    Seq(Vec<Region>),
    /// The straight-line statements of one MIR block (not its terminator).
    /// Even an otherwise empty return/branch block has a `Block` node before its control node.
    Block(MirBlockId),
    /// Two-way conditional; only the selected arm executes. Following regions are reached
    /// only if that arm completes without a return, fault, break, or continue.
    If {
        /// Original branch condition, interpreted in the function's operand namespace.
        /// It is read after the preceding `Block` has executed its statements.
        cond: MirOperand,
        /// Taken arm when `cond` is true; a possibly empty `Seq` in generated trees.
        then_region: Box<Region>,
        /// Taken arm when `cond` is false; a possibly empty `Seq` in generated trees.
        else_region: Box<Region>,
    },
    /// Normal function exit; `None` is a return without a result operand.
    Return(Option<MirOperand>),
    /// Alternate function exit (`ReturnError`), without retaining its operand.
    /// The payload is the zero-based ordinal among all `ReturnError` blocks in vector order,
    /// saturated to `u32::MAX` on conversion overflow. This does not prove a constant-text
    /// throw; device admission must establish that separately before using the ABI slot.
    Fault(u32),
    /// A block that ends in `Unreachable`: its statements end the function (a panic call), so
    /// control never continues. A device emitter reports the panic through its fault site.
    Unreachable,
    /// A natural loop, exited by `Break`, `BreakOuter`, a return, or a fault.
    /// The `body` field is a boxed `Seq` starting with the loop header in generated trees;
    /// `Continue` restarts it. `Break` and `Continue` refer to the innermost loop;
    /// `BreakOuter(depth)` and `ContinueOuter(depth)` target enclosing outer loops.
    Loop { body: Box<Region> },
    /// Leave the innermost enclosing `Loop`; control resumes after it.
    Break,
    /// Restart the innermost enclosing `Loop` at its header.
    Continue,
    /// Leave an enclosing `Loop` outside the innermost loop; `depth >= 1` counts outer
    /// active loops (`1` = parent of innermost, `2` = grandparent, etc.).
    BreakOuter(usize),
    /// Restart an enclosing `Loop` outside the innermost loop at its header; `depth >= 1`
    /// counts outer active loops (`1` = parent of innermost, `2` = grandparent, etc.).
    ContinueOuter(usize),
}

/// Structural refusal, with function-local block IDs for a caller's diagnostic context.
///
/// No source span or diagnostic is attached here. Unsupported shapes are returned as errors
/// rather than represented with unstructured jumps; callers decide how to report them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructurizeError {
    /// The function has no blocks.
    EmptyFunction,
    /// A terminator names a block the function does not contain.
    UnknownBlock {
        /// Reachable block whose terminator contains the missing edge.
        from: MirBlockId,
        /// Referenced block ID absent from the function.
        target: MirBlockId,
    },
    /// A loop with more than one entry: `block` inside the natural loop of
    /// `header` is reachable without passing `header`.
    IrreducibleLoop {
        /// DFS back-edge target whose natural loop failed the single-entry check.
        header: MirBlockId,
        /// Non-header member reachable from outside that natural loop.
        block: MirBlockId,
    },
    /// Retained for compatibility; active outer-loop exits are now structured
    /// as [`Region::BreakOuter`] / [`Region::ContinueOuter`].
    MultiLevelExit { target: MirBlockId },
    /// A terminator with no structured form here.
    UnsupportedTerminator {
        /// Reachable block containing the unsupported terminator.
        block: MirBlockId,
        /// Fixed lowercase terminator name, not localized diagnostic text.
        kind: &'static str,
    },
    /// Emission would reuse a block on an already-emitted path, or exceed the duplication
    /// budget. The `block` field names the block at which the refusal was detected.
    SharedTail { block: MirBlockId },
}

impl StructurizeError {
    /// A valid terminator the structurizer has not implemented a structured form for yet.
    fn not_yet_terminator(block: MirBlockId, kind: &'static str) -> Self {
        Self::UnsupportedTerminator { block, kind }
    }
}

// Internal missing-position sentinel; checked before using an edge target as a vector index.
const NOT_FOUND: usize = usize::MAX;

/// Build a structured tree without duplicating any reachable MIR block.
///
/// `function.blocks[0]` is the entry and block IDs must be unique; duplicates are not checked.
/// Unreachable blocks are ignored. Success returns an owned `Seq` tree referring to this
/// function's IDs and cloned operands; it does not validate statement types or prove device
/// execution support. The borrowed function is left unchanged.
///
/// # Errors
/// Returns [`StructurizeError`] for an empty function, a missing reachable edge target,
/// unsupported reachable terminators, irreducible loops, or a shared
/// tail that cannot be placed once. Reducibility alone is not sufficient for acceptance.
pub fn structurize(function: &MirFunction) -> Result<Region, StructurizeError> {
    structurize_with(function, false)
}

/// Build a structured tree allowing shared tails to be duplicated in exclusive arms.
///
/// Entry, identity, and validation requirements are the same as [`structurize`]. Joins prefer
/// forward-DAG must-pass blocks. An arm start is a fallback join only if the other arm must
/// pass through it; conditional entry into another arm can instead duplicate its tail.
/// Emission restores path marks before the second arm, then merges both arms' marks so a
/// following region cannot emit those blocks again on the same path.
///
/// # Errors
/// Returns the structural errors of [`structurize`], except that exclusive shared tails may
/// be accepted. Same-path reuse or more than `24 * block_count + 64` block emissions still
/// returns [`StructurizeError::SharedTail`], even for an otherwise representable graph.
pub fn structurize_duplicating_tails(function: &MirFunction) -> Result<Region, StructurizeError> {
    structurize_with(function, true)
}

/// Share graph analysis between modes; must-pass sets are needed only for tail duplication.
fn structurize_with(
    function: &MirFunction,
    duplicate_tails: bool,
) -> Result<Region, StructurizeError> {
    let entry = function
        .blocks
        .first()
        .ok_or(StructurizeError::EmptyFunction)?;
    let graph = Graph::build(function, entry.id)?;
    let start = graph.position(entry.id);
    let loops = graph.natural_loops(start)?;
    let mut walker = Walker {
        function,
        reach: graph.reachability(),
        must: if duplicate_tails {
            graph.must_pass()
        } else {
            Vec::new()
        },
        graph: &graph,
        emitted: vec![false; function.blocks.len()],
        loops,
        active: Vec::new(),
        entering: None,
        duplicate_tails,
        emitted_total: 0,
    };
    Ok(Region::Seq(walker.emit(start, None)?))
}

/// Reachable subgraph over block positions, keeping full and forward-only edges separate.
///
/// Block IDs can be sparse, so only `ids` contains IDs; all other tables use vector positions.
/// Forward-only reachability and must-pass matrices take quadratic space in the function's
/// block count, including empty rows for unreachable blocks. DFS postorder permits computing
/// each row after its successors without a fixed-point iteration.
struct Graph {
    /// Forward edges without back edges (a DAG), for reachability.
    successors: Vec<Vec<usize>>,
    /// Every edge in terminator order, back edges included, for emission.
    targets: Vec<Vec<usize>>,
    /// `(source, header)` for every back edge.
    back_edges: Vec<(usize, usize)>,
    /// Reachable positions, successors before predecessors.
    postorder: Vec<usize>,
    /// Position-to-ID map; all other graph tables use vector positions.
    ids: Vec<MirBlockId>,
}

/// A natural loop: the union of predecessor walks for all back edges to one header.
/// The header is marked before walking so its incoming non-loop edges are not absorbed.
struct NaturalLoop {
    /// Membership by block position, including the header.
    body: Vec<bool>,
}

impl Graph {
    /// Translate sparse IDs; `NOT_FOUND` is never a usable position.
    fn position(&self, id: MirBlockId) -> usize {
        self.ids
            .iter()
            .position(|candidate| *candidate == id)
            .unwrap_or(NOT_FOUND)
    }

    /// Visit only the entry-reachable subgraph, leaving unreachable table rows empty.
    fn build(function: &MirFunction, entry: MirBlockId) -> Result<Self, StructurizeError> {
        let count = function.blocks.len();
        let mut graph = Self {
            successors: vec![Vec::new(); count],
            targets: vec![Vec::new(); count],
            back_edges: Vec::new(),
            postorder: Vec::new(),
            ids: function.blocks.iter().map(|block| block.id).collect(),
        };
        let mut state = vec![0u8; count]; // 0 new, 1 on stack, 2 done
        let start = graph.position(entry);
        graph.visit(function, start, &mut state)?;
        Ok(graph)
    }

    /// Detect back edges using the active DFS stack, retaining them in `targets` for emission
    /// while excluding them from the DAG used for join and continuation analysis.
    fn visit(
        &mut self,
        function: &MirFunction,
        at: usize,
        state: &mut [u8],
    ) -> Result<(), StructurizeError> {
        state[at] = 1;
        let block = &function.blocks[at];
        let targets: Vec<MirBlockId> = match &block.terminator.kind {
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Unreachable => Vec::new(),
            MirTerminatorKind::Goto(target) => vec![*target],
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => vec![*then_block, *else_block],
            other => {
                return Err(StructurizeError::not_yet_terminator(
                    block.id,
                    terminator_name(other),
                ));
            }
        };
        for target in targets {
            let next = self.position(target);
            if next == NOT_FOUND {
                return Err(StructurizeError::UnknownBlock {
                    from: block.id,
                    target,
                });
            }
            self.targets[at].push(next);
            match state[next] {
                1 => {
                    self.back_edges.push((at, next));
                    continue;
                }
                0 => self.visit(function, next, state)?,
                _ => {}
            }
            self.successors[at].push(next);
        }
        state[at] = 2;
        self.postorder.push(at);
        Ok(())
    }

    /// The natural loop of every header, indexed by header position. Rejects a
    /// loop that can be entered other than through its header.
    fn natural_loops(&self, entry: usize) -> Result<Vec<Option<NaturalLoop>>, StructurizeError> {
        let count = self.ids.len();
        let mut preds = vec![Vec::new(); count];
        for &block in &self.postorder {
            for &target in &self.targets[block] {
                preds[target].push(block);
            }
        }
        let mut loops: Vec<Option<NaturalLoop>> = (0..count).map(|_| None).collect();
        for &(_, header) in &self.back_edges {
            if loops[header].is_some() {
                continue;
            }
            let mut body = vec![false; count];
            body[header] = true;
            let mut work: Vec<usize> = self
                .back_edges
                .iter()
                .filter(|(_, to)| *to == header)
                .map(|(from, _)| *from)
                .collect();
            while let Some(block) = work.pop() {
                if std::mem::replace(&mut body[block], true) {
                    continue;
                }
                work.extend(preds[block].iter().copied());
            }
            let entered_elsewhere = (0..count)
                .filter(|&member| body[member] && member != header)
                .find(|&member| member == entry || preds[member].iter().any(|&pred| !body[pred]));
            if let Some(member) = entered_elsewhere {
                return Err(StructurizeError::IrreducibleLoop {
                    header: self.ids[header],
                    block: self.ids[member],
                });
            }
            loops[header] = Some(NaturalLoop { body });
        }
        Ok(loops)
    }

    /// `must[b][x]`: every forward-DAG path from `b` to a DAG sink passes through `x`,
    /// including `b` itself. Removing back edges can create sinks other than function exits;
    /// these sets are not full cyclic-CFG post-dominators.
    fn must_pass(&self) -> Vec<Vec<bool>> {
        let count = self.ids.len();
        let mut must = vec![vec![false; count]; count];
        for &block in &self.postorder {
            let mut meet: Option<Vec<bool>> = None;
            for &succ in &self.successors[block] {
                meet = Some(match meet {
                    None => must[succ].clone(),
                    Some(acc) => acc.iter().zip(&must[succ]).map(|(a, b)| *a && *b).collect(),
                });
            }
            let mut row = meet.unwrap_or_else(|| vec![false; count]);
            row[block] = true;
            must[block] = row;
        }
        must
    }

    /// `reach[b][x]`: `x` is reachable from `b` using forward edges, including `b` itself.
    fn reachability(&self) -> Vec<Vec<bool>> {
        let count = self.ids.len();
        let mut reach = vec![vec![false; count]; count];
        for &block in &self.postorder {
            reach[block][block] = true;
            for &succ in &self.successors[block] {
                let from_succ = reach[succ].clone();
                for (reachable, &via_succ) in reach[block].iter_mut().zip(&from_succ) {
                    *reachable |= via_succ;
                }
            }
        }
        reach
    }
}

/// Diagnostic vocabulary is kept independent of Rust debug formatting.
fn terminator_name(kind: &MirTerminatorKind) -> &'static str {
    match kind {
        MirTerminatorKind::Return(_) => "return",

        MirTerminatorKind::ReturnError(_) => "return_error",
        MirTerminatorKind::TryCall { .. } => "try_call",
        MirTerminatorKind::Goto(_) => "goto",
        MirTerminatorKind::Branch { .. } => "branch",
        MirTerminatorKind::Switch { .. } => "switch",
        MirTerminatorKind::Unreachable => "unreachable",
    }
}

/// A loop being emitted: where `Continue` and `Break` go.
struct ActiveLoop {
    /// Block position re-entered by an unlabelled continue.
    header: usize,
    /// Chosen continuation position, or `None` for a loop with no outgoing CFG edges.
    exit: Option<usize>,
}

/// Stateful emission over graph positions. `emitted` prevents same-path duplication and
/// `active` interprets edges relative to nested loops; neither table changes the input CFG.
struct Walker<'a> {
    /// Original statement and terminator snapshot addressed by graph positions.
    function: &'a MirFunction,
    /// Edge classification and position-to-ID translation for that snapshot.
    graph: &'a Graph,
    /// Forward-DAG reachability, including each reachable block itself.
    reach: Vec<Vec<bool>>,
    /// Must-pass table (tail-duplication mode only).
    must: Vec<Vec<bool>>,
    /// Emission marks; global in default mode, saved/restored across exclusive arms otherwise.
    emitted: Vec<bool>,
    /// Natural-loop membership indexed by header position; non-headers contain `None`.
    loops: Vec<Option<NaturalLoop>>,
    /// Innermost loop last, so unlabelled jumps cannot accidentally target an outer loop.
    active: Vec<ActiveLoop>,
    /// The header whose first emission is the loop body itself, not a new loop.
    entering: Option<usize>,
    /// Tail-duplication mode (see [`structurize_duplicating_tails`]).
    duplicate_tails: bool,
    /// Blocks emitted so far, duplicates included (the duplication budget).
    emitted_total: usize,
}

/// Duplicated emission may grow the tree to this multiple of the block count.
const DUPLICATION_FACTOR: usize = 24;

impl Walker<'_> {
    /// Whether an edge to `at` is a `Break` / `Continue` of any active enclosing loop.
    fn is_jump(&self, at: usize) -> bool {
        self.active
            .iter()
            .any(|ctx| ctx.header == at || ctx.exit == Some(at))
    }

    /// Earliest block reachable from both arms, if any. An arm that is itself a
    /// jump out of (or back into) the loop reaches nothing; a join that is a
    /// jump target is no join (each arm emits its own jump).
    fn join(&self, then_at: usize, else_at: usize) -> Option<usize> {
        if self.is_jump(then_at) || self.is_jump(else_at) {
            return None;
        }
        // Postorder lists successors first, so the latest entry is the earliest block.
        let earliest = |accept: &dyn Fn(usize) -> bool| {
            self.graph
                .postorder
                .iter()
                .rev()
                .copied()
                .find(|&x| self.reach[then_at][x] && self.reach[else_at][x] && accept(x))
                .filter(|&x| !self.is_jump(x))
        };
        if self.duplicate_tails {
            // Prefer a must-pass join in the forward DAG, not a post-dominator of the full
            // cyclic CFG. If neither this nor the whole-arm fallback works, emit the arms
            // separately and duplicate their shared tails. Loop jumps remain explicit.
            return earliest(&|x| self.must[then_at][x] && self.must[else_at][x])
                .or_else(|| earliest(&|x| self.joins_a_whole_arm(then_at, else_at, x)));
        }
        earliest(&|_| true)
    }

    /// Tail-duplication mode: `x` is a sound join only when one whole arm
    /// cannot bypass it. An arm start is a join only when the other arm must
    /// pass through it; any other block must be passed by at least one arm.
    /// Otherwise `x` lies inside a tail that both arms enter at different
    /// points, which is duplicated into each arm instead.
    fn joins_a_whole_arm(&self, then_at: usize, else_at: usize, x: usize) -> bool {
        if x == then_at {
            return self.must[else_at][x];
        }
        if x == else_at {
            return self.must[then_at][x];
        }
        self.must[then_at][x] || self.must[else_at][x]
    }

    /// The `Break` / `Continue` (innermost or outer) an edge to `at` becomes, if it is one.
    fn jump(&self, at: usize) -> Option<Region> {
        for (depth, ctx) in self.active.iter().rev().enumerate() {
            if ctx.header == at {
                return Some(if depth == 0 {
                    Region::Continue
                } else {
                    Region::ContinueOuter(depth)
                });
            }
            if ctx.exit == Some(at) {
                return Some(if depth == 0 {
                    Region::Break
                } else {
                    Region::BreakOuter(depth)
                });
            }
        }
        None
    }

    /// Choose a continuation outside the loop: its sole exit target, the earliest common
    /// reachable block of all exit targets, or a longest-continuation fallback. Targets
    /// belonging to any enclosing active loop's header or exit are excluded so multi-level
    /// jumps are not confused with this loop's own continuation. No local exits yields `None`,
    /// leaving the loop as the final region of this sequence.
    fn loop_exit(&self, header: usize) -> Option<usize> {
        let body = &self.loops[header].as_ref()?.body;
        let is_enclosing_jump = |target: usize| {
            self.active
                .iter()
                .any(|ctx| ctx.header == target || ctx.exit == Some(target))
        };
        let mut exits: Vec<usize> = Vec::new();
        for (block, _) in body.iter().enumerate().filter(|(_, member)| **member) {
            for &target in &self.graph.targets[block] {
                if !body[target] && !is_enclosing_jump(target) && !exits.contains(&target) {
                    exits.push(target);
                }
            }
        }
        match exits[..] {
            [] => None,
            [only] => Some(only),
            _ => self
                .graph
                .postorder
                .iter()
                .rev()
                .copied()
                .find(|&x| exits.iter().all(|&exit| self.reach[exit][x]))
                .or_else(|| self.main_exit(header, &exits)),
        }
    }

    /// Prefer an exit reachable from the most exit targets, then the longest continuation.
    /// This places a normal continuation after break trampolines even when a fault exits
    /// elsewhere. Emission still checks whether all other paths can be placed.
    fn main_exit(&self, header: usize, exits: &[usize]) -> Option<usize> {
        let size = |exit: usize| self.reach[exit].iter().filter(|r| **r).count();
        let score = |exit: usize| {
            (
                exits
                    .iter()
                    .filter(|&&other| self.reach[other][exit])
                    .count(),
                size(exit),
            )
        };
        let longest = exits.iter().map(|&exit| score(exit)).max()?;
        let ties: Vec<usize> = exits
            .iter()
            .copied()
            .filter(|&exit| score(exit) == longest)
            .collect();
        ties.iter()
            .copied()
            .find(|exit| self.graph.targets[header].contains(exit))
            .or_else(|| ties.first().copied())
    }

    /// Emit a boxed sequence for the natural loop and return its optional continuation.
    /// `entering` lets the first header visit emit statements instead of another nested loop.
    fn emit_loop(
        &mut self,
        header: usize,
        out: &mut Vec<Region>,
    ) -> Result<Option<usize>, StructurizeError> {
        let exit = self.loop_exit(header);
        self.active.push(ActiveLoop { header, exit });
        self.entering = Some(header);
        let body = self.emit(header, None);
        self.active.pop();
        out.push(Region::Loop {
            body: Box::new(Region::Seq(body?)),
        });
        Ok(exit)
    }

    /// Emit from `start` up to, but excluding, `stop`, or until a terminating region.
    /// `None` means no join boundary. Loop jumps are recognized before block reuse checks so
    /// a back edge restarts a loop rather than being mistaken for duplicated statements.
    fn emit(&mut self, start: usize, stop: Option<usize>) -> Result<Vec<Region>, StructurizeError> {
        let mut out = Vec::new();
        let mut at = start;
        loop {
            if Some(at) == stop {
                break;
            }
            if self.entering == Some(at) {
                self.entering = None;
            } else {
                if let Some(jump) = self.jump(at) {
                    out.push(jump);
                    break;
                }
                if self.loops[at].is_some() {
                    match self.emit_loop(at, &mut out)? {
                        Some(next) => {
                            at = next;
                            continue;
                        }
                        None => break,
                    }
                }
            }
            if std::mem::replace(&mut self.emitted[at], true) {
                return Err(StructurizeError::SharedTail {
                    block: self.graph.ids[at],
                });
            }
            self.emitted_total += 1;
            if self.duplicate_tails
                && self.emitted_total > DUPLICATION_FACTOR * self.emitted.len() + 64
            {
                return Err(StructurizeError::SharedTail {
                    block: self.graph.ids[at],
                });
            }
            let block = &self.function.blocks[at];
            out.push(Region::Block(block.id));
            match &block.terminator.kind {
                MirTerminatorKind::Return(value) => {
                    out.push(Region::Return(value.clone()));
                    break;
                }
                MirTerminatorKind::ReturnError(_) => {
                    let ordinal = self.function.blocks[..at]
                        .iter()
                        .filter(|earlier| {
                            matches!(earlier.terminator.kind, MirTerminatorKind::ReturnError(_))
                        })
                        .count();
                    out.push(Region::Fault(u32::try_from(ordinal).unwrap_or(u32::MAX)));
                    break;
                }
                MirTerminatorKind::Unreachable => {
                    out.push(Region::Unreachable);
                    break;
                }
                MirTerminatorKind::Goto(_) => at = self.graph.targets[at][0],
                MirTerminatorKind::Branch { condition, .. } => {
                    let [then_at, else_at] = self.graph.targets[at][..] else {
                        return Err(StructurizeError::not_yet_terminator(
                            block.id,
                            terminator_name(&block.terminator.kind),
                        ));
                    };
                    let join = self.join(then_at, else_at);
                    let arm_stop = join.or(stop);
                    // Exclusive arms may each emit a shared tail once; the
                    // path after the `If` has emitted the union of both.
                    let before = self.duplicate_tails.then(|| self.emitted.clone());
                    let then_region = Region::Seq(self.emit(then_at, arm_stop)?);
                    let after_then = before
                        .as_ref()
                        .map(|before| std::mem::replace(&mut self.emitted, before.clone()));
                    let else_region = Region::Seq(self.emit(else_at, arm_stop)?);
                    if let Some(after_then) = after_then {
                        for (mark, then_mark) in self.emitted.iter_mut().zip(after_then) {
                            *mark |= then_mark;
                        }
                    }
                    out.push(Region::If {
                        cond: condition.clone(),
                        then_region: Box::new(then_region),
                        else_region: Box::new(else_region),
                    });
                    match join {
                        Some(join) => at = join,
                        None => break,
                    }
                }
                other => {
                    return Err(StructurizeError::not_yet_terminator(
                        block.id,
                        terminator_name(other),
                    ));
                }
            }
        }
        Ok(out)
    }
}
