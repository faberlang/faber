//! Conservative ownership proof for a local nested inbound conversation.
use super::{Decline, Lowered, Slot, place_slot};
use crate::lower::conversation::one_shot_sermo_handles;
use handroll::FxHashSet;
use radix_mir_core::visit::{MirVisitor, walk_operand, walk_place};
use radix_mir_core::{
    MirBlockId, MirFunction, MirIntrinsic, MirOperand, MirPlace, MirSermoOp, MirStatementKind,
    MirValueKind,
};

pub(in crate::lower) struct Ownership {
    pub opens: Vec<Slot>,
    pub aliases: FxHashSet<Slot>,
}

fn whole(operand: &MirOperand) -> Option<Slot> {
    match operand {
        MirOperand::Temp(id) => Some(Slot::Temp(*id)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(place_slot(place)),
        _ => None,
    }
}

struct AliasUses<'a> {
    aliases: &'a FxHashSet<Slot>,
    count: usize,
}
impl MirVisitor for AliasUses<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(id) = operand
            && self.aliases.contains(&Slot::Temp(*id))
        {
            self.count += 1;
        }
        walk_operand(self, operand);
    }
    fn visit_place(&mut self, place: &MirPlace) {
        if self.aliases.contains(&place_slot(place)) {
            self.count += 1;
        }
        walk_place(self, place);
    }
}

pub(in crate::lower) fn analyze(function: &MirFunction) -> Lowered<Ownership> {
    let one_shot = one_shot_sermo_handles(function);
    let mut opens = Vec::new();
    for block in &function.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall {
                destination: Some(place),
                call,
            } = &stmt.kind
                && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                && !one_shot.contains(&place_slot(place))
            {
                if block.id != MirBlockId(0) || !place.projections.is_empty() {
                    return Err(Decline::new("continuation unsupported dynamic scope"));
                }
                opens.push(place_slot(place));
            }
        }
    }
    if opens.len() > 1
        || (!opens.is_empty()
            && function.blocks.iter().any(|b| {
                radix_mir_core::visit::terminator_successors(&b.terminator.kind)
                    .contains(&MirBlockId(0))
            }))
    {
        return Err(Decline::new("continuation unsupported dynamic scope"));
    }
    let mut aliases = FxHashSet::default();
    let mut definitions = FxHashSet::default();
    let mut definition_sites = FxHashSet::default();
    for (index, stmt) in function.blocks[0].statements.iter().enumerate() {
        let definition = match &stmt.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } if matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                && opens.contains(&place_slot(dest)) =>
            {
                Some(dest)
            }
            MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } if matches!(
                call.intrinsic,
                MirIntrinsic::Channel(MirSermoOp::ReceiveView)
            ) && call.args.len() == 1
                && whole(&call.args[0]).is_some_and(|s| aliases.contains(&s)) =>
            {
                Some(dest)
            }
            MirStatementKind::Assign { place, value } if matches!(&value.kind, MirValueKind::Operand(op) if whole(op).is_some_and(|s| aliases.contains(&s))) => {
                Some(place)
            }
            _ => None,
        };
        if let Some(dest) = definition {
            let slot = place_slot(dest);
            if !dest.projections.is_empty()
                || !definitions.insert(slot)
                || matches!(slot, Slot::Local(id) if function.params.iter().any(|p| p.local == id))
            {
                return Err(Decline::new("continuation child alias"));
            }
            aliases.insert(slot);
            definition_sites.insert(index);
        }
    }
    if opens.iter().any(|s| !aliases.contains(s)) {
        return Err(Decline::new("continuation child alias"));
    }
    for open in &opens {
        let mut opened = false;
        let mut set = false;
        for stmt in &function.blocks[0].statements {
            if let MirStatementKind::RuntimeCall { destination, call } = &stmt.kind {
                if matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                    && destination.as_ref().is_some_and(|p| place_slot(p) == *open)
                {
                    opened = true;
                }
                if matches!(call.intrinsic, MirIntrinsic::ChannelSetOpener)
                    && call.args.first().and_then(whole) == Some(*open)
                {
                    if !opened || set {
                        return Err(Decline::new("continuation child opener"));
                    }
                    set = true;
                }
                if matches!(call.intrinsic, MirIntrinsic::Suspend) && opened && !set {
                    return Err(Decline::new("continuation child opener"));
                }
            }
        }
        if !set {
            return Err(Decline::new("continuation child opener"));
        }
    }
    for block in &function.blocks {
        let mut active_one_shot = FxHashSet::default();
        for (index, stmt) in block.statements.iter().enumerate() {
            let mut uses = AliasUses {
                aliases: &aliases,
                count: 0,
            };
            uses.visit_stmt(stmt);
            let mut allowed = 0;
            match &stmt.kind {
                MirStatementKind::Assign { place, value }
                    if block.id == MirBlockId(0)
                        && definition_sites.contains(&index)
                        && place.projections.is_empty()
                        && aliases.contains(&place_slot(place))
                        && matches!(&value.kind, MirValueKind::Operand(op) if whole(op).is_some_and(|s| aliases.contains(&s))) =>
                {
                    allowed = 2
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    let first = call.args.first().and_then(whole);
                    let child = first.is_some_and(|s| aliases.contains(&s));
                    let one = first.is_some_and(|s| one_shot.contains(&s));
                    match &call.intrinsic {
                        MirIntrinsic::ChannelOpen => {
                            let dest = destination
                                .as_ref()
                                .filter(|p| p.projections.is_empty())
                                .map(place_slot);
                            if dest.is_some_and(|s| opens.contains(&s)) && block.id == MirBlockId(0)
                            {
                                allowed = 1;
                            } else if let Some(slot) = dest.filter(|s| one_shot.contains(s)) {
                                if !active_one_shot.insert(slot) {
                                    return Err(Decline::new("continuation one-shot scope"));
                                }
                            } else {
                                return Err(Decline::new("continuation unsupported dynamic scope"));
                            }
                        }
                        MirIntrinsic::ChannelSetOpener
                            if ((child
                                && block.id == MirBlockId(0)
                                && first == opens.first().copied())
                                || (one
                                    && first.is_some_and(|s| active_one_shot.contains(&s))))
                                && call.args.len() == 2
                                && destination.is_none() =>
                        {
                            allowed = usize::from(child)
                        }
                        MirIntrinsic::Channel(MirSermoOp::ReceiveView)
                            if child
                                && block.id == MirBlockId(0)
                                && definition_sites.contains(&index)
                                && call.args.len() == 1
                                && destination.as_ref().is_some_and(|p| {
                                    p.projections.is_empty() && aliases.contains(&place_slot(p))
                                }) =>
                        {
                            allowed = 2
                        }
                        MirIntrinsic::Channel(
                            MirSermoOp::Receive { .. }
                            | MirSermoOp::Finish
                            | MirSermoOp::ReleaseStorage,
                        ) if child && call.args.len() == 1 => allowed = 1,
                        MirIntrinsic::Channel(MirSermoOp::ReleaseStorage)
                            if one && destination.is_none() && call.args.len() == 1 => {}
                        MirIntrinsic::Channel(_) | MirIntrinsic::ChannelSetOpener => {
                            return Err(Decline::new("continuation unsupported dynamic scope"));
                        }
                        MirIntrinsic::Convert(_) if one => {
                            if !first.is_some_and(|s| active_one_shot.remove(&s)) {
                                return Err(Decline::new("continuation one-shot scope"));
                            }
                        }
                        MirIntrinsic::Suspend if !active_one_shot.is_empty() => {
                            return Err(Decline::new("continuation one-shot scope"));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            if uses.count != allowed {
                return Err(Decline::new("continuation child escapes"));
            }
        }
        if !active_one_shot.is_empty() {
            return Err(Decline::new("continuation one-shot scope"));
        }
        let mut uses = AliasUses {
            aliases: &aliases,
            count: 0,
        };
        uses.visit_terminator(&block.terminator);
        if uses.count != 0 {
            return Err(Decline::new("continuation child escapes"));
        }
    }
    Ok(Ownership { opens, aliases })
}
