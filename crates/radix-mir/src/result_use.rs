//! Syntactic result-use checks for tensor fill posture and row-wise kernel mappings.
//!
//! A recipe that lets one thread write a whole row cannot have an ordinary same-kernel consumer
//! read its per-element result: other threads may read before the row owner writes. These
//! queries borrow a `MirFunction` and a destination in that function's local/temp namespace,
//! then return a boolean or the terminal place in a short chain of whole-slot copies.
//!
//! All stored blocks contribute reads and writes, including unreachable ones. This is not CFG,
//! dominance, alias, or interprocedural analysis; callers must already establish well-formed
//! kernel data flow and handle memory aliases separately. Projected destinations, competing
//! reads, repeated writes, and chains exceeding four inspected bases are refused. Write weights
//! use additive `usize` sentinels for projected stores; their sum must remain representable.
//! Unread results are distinguished from returned ones so void output-parameter kernels qualify.
//!
//! No MIR or side tables are changed and no diagnostics or I/O occur; `false`/`None` simply
//! withholds the optimization. `kernel_plan/build.rs` uses the predicate for row-op planning;
//! emitters must separately suppress per-element return stores and choose a profitable mapping.

use crate::visit::{MirVisitor, walk_operand, walk_stmt, walk_terminator};
use crate::{
    MirFunction, MirOperand, MirPlace, MirPlaceBase, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirValueKind,
};

/// Whether nothing but plain forwards and the kernel's `Return` reads a
/// recipe's result.
///
/// A mapping that writes a whole row from one thread means a same-kernel
/// consumer that reads `output[index]` (the per-element binding) could read an
/// element its owner has not written yet. Following plain forwards
/// (`temp → local → return`), the result may be read by nothing else. The
/// result need not be returned at all: a recipe that writes the kernel's output
/// parameter in a `void` kernel has no `Return` of it.
///
/// Every place on the chain must also be written at most once; see
/// [`result_returned_as`]. A true result may mean the destination is never read, even when a
/// different value is returned. It does not mean the kernel is void; use
/// [`result_unread_in_a_void_kernel`] when that distinction matters. No definition is required
/// by this query itself; the caller supplies the recipe's actual destination.
///
/// # Panics
/// May panic with overflow checks enabled when the sum of projected-write sentinel weights
/// overflows `usize`. This query does not use checked or saturating write-count arithmetic.
#[must_use]
pub fn result_only_returned(function: &MirFunction, destination: &MirPlace) -> bool {
    follow_result(function, destination).is_some()
}

/// The place the kernel finally returns a recipe's result as, when nothing
/// else reads it: the destination itself for `return x.softmax()`, the local
/// at the end of a plain forward chain for `let y ← x.softmax(); return y`.
///
/// A backend that lets one thread write a whole row of the output must also
/// stop the return from re-storing the result element by element, which would
/// race the thread that owns the row. A backend whose return recognizes the
/// recipe's own destination can record the place returned here instead, so the
/// forwarded forms stay on the fast path and stay correct.
///
/// `None` unless every step is provably the same value:
///
/// - the result is read by nothing but plain forwards and the return;
/// - every place along the chain is written **at most once**, so a forward
///   target reassigned before the return (`mut y ← x.softmax(); y ← other;
///   return y`) is refused: it would return `other` while the caller believed
///   it was returning the recipe's result;
/// - the chain ends in a `Return` of the last place (unlike
///   [`result_only_returned`], a result nobody returns is not enough).
///
/// The returned place is owned and unprojected; its IDs still belong to `function`. At most
/// four bases are inspected, so more than three forwarding assignments returns `None` even
/// for an otherwise acceptable chain. Counts are whole-function syntactic counts, not the
/// number of writes along one execution path, and no dominance or alias proof is performed.
///
/// # Panics
/// May panic with overflow checks enabled when the sum of projected-write sentinel weights
/// overflows `usize`. This query does not use checked or saturating write-count arithmetic.
#[must_use]
pub fn result_returned_as(function: &MirFunction, destination: &MirPlace) -> Option<MirPlace> {
    let (base, returned) = follow_result(function, destination)?;
    returned.then(|| MirPlace {
        base,
        projections: Vec::new(),
    })
}

/// Whether a kernel that returns nothing leaves a recipe's result unread: the
/// `output ⇇ x.recipe()` shape, where the recipe writes a temp, a plain forward
/// copies it into the output parameter, and the kernel ends in `Return(None)`.
///
/// Unlike [`result_returned_as`] there is no return to teach to skip a
/// re-store, so no returned place is needed; the requirement is that nothing
/// reads the result (same-kernel consumers would see elements their owner has
/// not written yet) and that the kernel returns nothing. A kernel that
/// returns a *different* value does not qualify: its return writes
/// `output[index]` from every thread, which would race a row's owner.
///
/// The implemented void test is the absence of every `Return(Some(_))` in the stored blocks,
/// not inspection of `function.return_ty` or proof that `Return(None)` is reachable. There may
/// be no return at all. The same plain-place and bounded-chain restrictions as
/// [`result_only_returned`] apply.
///
/// # Panics
/// May panic with overflow checks enabled when the sum of projected-write sentinel weights
/// overflows `usize`. This query does not use checked or saturating write-count arithmetic.
#[must_use]
pub fn result_unread_in_a_void_kernel(function: &MirFunction, destination: &MirPlace) -> bool {
    let returns_a_value = function
        .blocks
        .iter()
        .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))));
    !returns_a_value && result_only_returned(function, destination)
}

/// Whether a recipe's result, followed along plain forwards, ends as the kernel's output: the
/// kernel returns it ([`result_returned_as`]), or it ends in `output` (the kernel's output
/// local, for example the `mut` parameter of `output ⇇ x.recipe()`) in a kernel that returns
/// nothing ([`result_unread_in_a_void_kernel`]). Either way nothing else reads it, so a backend
/// may let one lane or one SIMD group write a whole row of it, provided it also carries its
/// "already written" mark along the forwards.
///
/// # Panics
/// May panic with overflow checks enabled when the sum of projected-write sentinel weights
/// overflows `usize`. This query does not use checked or saturating write-count arithmetic.
#[must_use]
pub fn result_ends_as_output(
    function: &MirFunction,
    destination: &MirPlace,
    output: Option<crate::MirLocalId>,
) -> bool {
    match follow_result(function, destination) {
        Some((_, true)) => true,
        Some((end, false)) => {
            output.is_some_and(|output| end == MirPlaceBase::Local(output))
                && result_unread_in_a_void_kernel(function, destination)
        }
        None => false,
    }
}

/// Whether `place` is unprojected and has zero or one syntactic destination write.
///
/// Counts writes in all blocks, including call results and both `TryCall` destinations.
/// Writes through projections disqualify the base; parameter initialization and writes through
/// other aliases are not counted. A true result does not prove the place was ever defined.
///
/// A backend that moves a "this result was already written to the output" mark
/// along a forward (`s ← temp`) needs this much of [`result_returned_as`]'s proof
/// when the chain ends somewhere other than a return (a write into the output
/// parameter): a target written again (`s ← s / n`, `s ← 1.0`) holds another
/// value, and marking it would skip the store of that value.
///
/// # Panics
/// May panic with overflow checks enabled when the sum of projected-write sentinel weights
/// overflows `usize`. This query does not use checked or saturating write-count arithmetic.
#[must_use]
pub fn written_at_most_once(function: &MirFunction, place: &MirPlace) -> bool {
    place.projections.is_empty() && write_count(function, &place.base) <= 1
}

/// Follow a recipe result along plain forwards. `Some((end, returned))` means the syntactic
/// read/write checks succeeded; `returned` distinguishes a plain return from an unused end.
/// A return and a forward at the same base are competing consumers and therefore refused.
fn follow_result(function: &MirFunction, destination: &MirPlace) -> Option<(MirPlaceBase, bool)> {
    if !destination.projections.is_empty() {
        return None;
    }
    let mut base = destination.base.clone();
    // A forward chain is short (`temp → local → return`); a longer one is
    // not the shape this is meant to prove.
    for _ in 0..4 {
        if write_count(function, &base) > 1 {
            return None;
        }
        let mut forwards = Vec::new();
        let mut returned = false;
        let mut other_read = false;
        // A forward is exempt from the read visitor only when it copies the entire tracked
        // value. Projected sources remain ordinary reads, which cannot be moved across threads.
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Assign { place, value } = &statement.kind
                    && place.projections.is_empty()
                    && let MirValueKind::Operand(operand) = &value.kind
                    && operand_is_plain(operand, &base)
                {
                    forwards.push(place.base.clone());
                    continue;
                }
                other_read |= stmt_reads(&base, statement);
            }
            match &block.terminator.kind {
                MirTerminatorKind::Return(Some(operand)) if operand_is_plain(operand, &base) => {
                    returned = true;
                }
                _ => other_read |= terminator_reads(&base, &block.terminator),
            }
        }
        if other_read {
            return None;
        }
        match (forwards.as_slice(), returned) {
            ([], returned) => return Some((base, returned)),
            ([next], false) => base = next.clone(),
            _ => return None,
        }
    }
    None
}

/// Whether any read inside `statement` touches `base`.
fn stmt_reads(base: &MirPlaceBase, statement: &MirStatement) -> bool {
    let mut reads = BaseReads { base, found: false };
    walk_stmt(&mut reads, statement);
    reads.found
}

/// Whether any read inside `terminator` touches `base`.
fn terminator_reads(base: &MirPlaceBase, terminator: &MirTerminator) -> bool {
    let mut reads = BaseReads { base, found: false };
    walk_terminator(&mut reads, terminator);
    reads.found
}

/// Syntactic write weight for `base`; only the distinction zero/one/multiple is meaningful.
/// Projected destinations contribute a large sentinel so even one is disqualifying, rather
/// than being mistaken for a whole-value definition. This is not a precise dynamic write count;
/// sentinel addition is unchecked and can overflow when several projected stores target a base.
fn write_count(function: &MirFunction, base: &MirPlaceBase) -> usize {
    let mut count = 0;
    let mut note = |place: &MirPlace| {
        if place.base == *base {
            count += if place.projections.is_empty() {
                1
            } else {
                usize::MAX / 2
            };
        }
    };
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Assign { place, .. } => note(place),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => {
                    if let Some(place) = destination {
                        note(place);
                    }
                }
                MirStatementKind::Construct { destination, .. } => note(destination),
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            if let Some(place) = destination {
                note(place);
            }
            note(error_place);
        }
    }
    count
}

/// Whether `operand` reads exactly `base`, with no projection.
fn operand_is_plain(operand: &MirOperand, base: &MirPlaceBase) -> bool {
    match operand {
        MirOperand::Temp(temp) => matches!(base, MirPlaceBase::Temp(id) if id == temp),
        MirOperand::Place(place) => place.projections.is_empty() && place.base == *base,
        MirOperand::Value(_) | MirOperand::Constant(_) => false,
    }
}

/// Read visitor that matches storage bases, not disjoint projected regions.
///
/// Destination places reach `visit_place`, not `visit_operand`, so only their index operands
/// count as reads. Operand places recurse to catch nested index reads, and the shared walker
/// covers callee environments, optional-chain operands, and conversion recovery/default values.
struct BaseReads<'a> {
    base: &'a MirPlaceBase,
    found: bool,
}

impl MirVisitor for BaseReads<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        let reads = match operand {
            MirOperand::Temp(temp) => matches!(self.base, MirPlaceBase::Temp(id) if id == temp),
            MirOperand::Place(place) => place.base == *self.base,
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        };
        self.found |= reads;
        walk_operand(self, operand);
    }
}

/// Whether the tensor-fill result is dropped: the statement posture of
/// `t.fill(v);`. The MIR lowering gives every value-returning call a temp
/// destination, so the posture is read off that temp's uses. A destination temp
/// that no statement or terminator in the function reads is the discarded fill,
/// and the documented mutation statement applies; any function-wide read keeps
/// the bound fresh-result posture. This is a conservative syntactic scan, not
/// CFG reachability or liveness analysis: reads in any other block count.
#[must_use]
pub fn tensor_fill_result_is_dropped(
    statement: &crate::MirStatement,
    function: &MirFunction,
    block_id: crate::MirBlockId,
    index: usize,
) -> bool {
    let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
        return false;
    };
    if !matches!(
        &call.intrinsic,
        crate::MirIntrinsic::Collection(crate::MirCollectionOp::TensorFill)
    ) {
        return false;
    }
    let Some(place) = destination else {
        return true;
    };
    // A named local or projected destination is a real binding.
    let MirPlaceBase::Temp(dest) = place.base else {
        return false;
    };
    if !place.projections.is_empty() {
        return false;
    }
    let Some(current_block) = function.blocks.iter().find(|block| block.id == block_id) else {
        return false;
    };
    let mut reads = TempReads {
        temp: dest,
        found: false,
    };
    for later in current_block
        .statements
        .iter()
        .skip(index.saturating_add(1))
    {
        crate::visit::walk_stmt(&mut reads, later);
        if reads.found {
            return false;
        }
    }
    crate::visit::walk_terminator(&mut reads, &current_block.terminator);
    if reads.found {
        return false;
    }
    for candidate in function
        .blocks
        .iter()
        .filter(|candidate| candidate.id != block_id)
    {
        for statement in &candidate.statements {
            crate::visit::walk_stmt(&mut reads, statement);
            if reads.found {
                return false;
            }
        }
        crate::visit::walk_terminator(&mut reads, &candidate.terminator);
        if reads.found {
            return false;
        }
    }
    true
}

/// Finds any read of one temp. It rides the exhaustive MIR visitor rather than
/// re-listing every operand-bearing node: the hand-rolled predecessor skipped
/// `Option`/`Closure` values, so a bound fill stored into a nullable binding
/// (`Some(temp)`) was misread as a dropped statement and mutated its source.
struct TempReads {
    temp: crate::MirTempId,
    found: bool,
}

impl crate::visit::MirVisitor for TempReads {
    fn visit_operand(&mut self, operand: &MirOperand) {
        let reads_temp = match operand {
            MirOperand::Temp(id) => *id == self.temp,
            MirOperand::Place(place) => {
                matches!(place.base, MirPlaceBase::Temp(id) if id == self.temp)
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        };
        self.found |= reads_temp;
        crate::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        // A plain destination write is not a read, but a projected write
        // (`temp[i] ← x`) mutates the temp's own storage.
        let writes_through = !place.projections.is_empty()
            && matches!(place.base, MirPlaceBase::Temp(id) if id == self.temp);
        self.found |= writes_through;
        crate::visit::walk_place(self, place);
    }
}

#[cfg(test)]
#[path = "result_use_test.rs"]
mod tests;
