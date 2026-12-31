//! Conservative write-scope facts for prefix thread groups.

use radix_mir_abi::abi::ParameterAliases;
use radix_mir_abi::{MirKernelResourceAccess, MirKernelResourceKind, MirKernelSignature};
use radix_mir_core::structurize::Region;
use radix_mir_core::{
    MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirStatementKind,
    MirTerminatorKind,
};
use std::collections::BTreeSet;

/// Bindings that may be written by an inner loop, or whose write scope is unknown.
///
/// The supplied signature must describe this function. A group body executes once per prefix;
/// any nested loop may write multiple cells and therefore requires full source coverage. This is
/// conservative for sequential loops, calls and unrecognized aliases, not a proof of initialization.
#[must_use]
pub fn full_domain_writes(function: &MirFunction, signature: &MirKernelSignature) -> BTreeSet<u32> {
    let writable: Vec<_> = signature
        .resources()
        .filter(|r| {
            r.kind == MirKernelResourceKind::StorageBuffer
                && r.access != MirKernelResourceAccess::Read
        })
        .collect();
    let all = || writable.iter().map(|r| r.binding).collect();
    let Ok(region) = radix_mir_core::structurize::structurize(function) else {
        return all();
    };
    let aliases = ParameterAliases::new(function);
    let mut full = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut unknown = false;
    fn visit(
        region: &Region,
        inside: bool,
        function: &MirFunction,
        aliases: &ParameterAliases<'_>,
        seen: &mut BTreeSet<MirLocalId>,
        full: &mut BTreeSet<MirLocalId>,
        unknown: &mut bool,
    ) {
        match region {
            Region::Seq(items) => {
                for item in items {
                    visit(item, inside, function, aliases, seen, full, unknown);
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                visit(then_region, inside, function, aliases, seen, full, unknown);
                visit(else_region, inside, function, aliases, seen, full, unknown);
            }
            Region::Loop { body } => visit(body, true, function, aliases, seen, full, unknown),
            Region::Block(id) => {
                let Some(block) = function.block_by_id(*id) else {
                    *unknown = true;
                    return;
                };
                for statement in &block.statements {
                    if let MirStatementKind::Assign { place, .. } = &statement.kind {
                        if !place.projections.is_empty() {
                            match place.base {
                                MirPlaceBase::Local(local) => {
                                    let local = aliases.resolve(local);
                                    if function.params.iter().any(|p| p.local == local) {
                                        seen.insert(local);
                                        if inside {
                                            full.insert(local);
                                        }
                                    } else {
                                        *unknown = true;
                                    }
                                }
                                MirPlaceBase::Temp(_) => *unknown = true,
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    visit(
        &region,
        false,
        function,
        &aliases,
        &mut seen,
        &mut full,
        &mut unknown,
    );
    if unknown {
        return all();
    }
    let touches = |place: &MirPlace, local: MirLocalId| matches!(place.base, MirPlaceBase::Local(base) if aliases.resolve(base) == local);
    let argument = |arg: &MirOperand, local| matches!(arg, MirOperand::Place(place) if place.projections.is_empty() && touches(place, local));
    writable.iter().filter(|r| {
        let Some(local) = r.source_local else { return true; };
        if r.source_field().is_some() || !seen.contains(&local) || full.contains(&local) { return true; }
        function.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| match &statement.kind {
                MirStatementKind::Assign { .. } => false,
                MirStatementKind::Call { destination, args, .. } => destination.as_ref().is_some_and(|p| touches(p, local)) || args.iter().any(|arg| argument(arg, local)),
                MirStatementKind::RuntimeCall { destination, call } => destination.as_ref().is_some_and(|p| touches(p, local)) || call.args.iter().any(|arg| argument(arg, local)),
                MirStatementKind::Construct { destination, .. } => touches(destination, local),
            }) || matches!(&block.terminator.kind, MirTerminatorKind::TryCall { destination, args, error_place, .. } if destination.as_ref().is_some_and(|p| touches(p, local)) || args.iter().any(|arg| argument(arg, local)) || touches(error_place, local))
        })
    }).map(|r| r.binding).collect()
}
