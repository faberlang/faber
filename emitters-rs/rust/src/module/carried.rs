//! Carried-state reduction (`reduce … carry …`) frame tracking on [`RustCodegen`].

use super::RustCodegen;
use radix_diagnostics::Span;
use radix_hir::{DefId, HirId};
use radix_types::TypeId;

/// Active carried-state reduction frame (`reduce … carry …`).
#[derive(Clone)]
pub(crate) struct CarriedStep {
    pub(crate) carry: DefId,
    pub(crate) ty: TypeId,
    pub(crate) bodies: Vec<(HirId, Span)>,
    pub(crate) active_loop: Option<HirId>,
    pub(crate) in_body: bool,
    pub(crate) next_label: Option<String>,
    pub(crate) stop_label: Option<String>,
    pub(crate) uses_next: bool,
}

/// Active carried-body entry token returned by [`RustCodegen::enter_carried_body`].
pub(crate) struct CarriedBodyGuard {
    pub(crate) active: bool,
    pub(crate) next_label: Option<String>,
}

impl RustCodegen<'_> {
    pub(crate) fn next_carried_id(&self) -> u32 {
        let next = self.carried_counter.get();
        self.carried_counter.set(next.wrapping_add(1));
        next
    }

    pub(crate) fn replace_carried_step(&self, step: Option<CarriedStep>) -> Option<CarriedStep> {
        self.carried_step.replace(step)
    }

    pub(crate) fn carried_step_snapshot(&self) -> Option<CarriedStep> {
        self.carried_step.borrow().clone()
    }

    pub(crate) fn enter_carried_loop(&self, loop_id: HirId) -> Option<Option<HirId>> {
        let mut guard = self.carried_step.borrow_mut();
        let context = guard.as_mut()?;
        if context.bodies.iter().any(|(id, _)| *id == loop_id) {
            Some(context.active_loop.replace(loop_id))
        } else {
            None
        }
    }

    pub(crate) fn leave_carried_loop(&self, previous: Option<Option<HirId>>) {
        if let Some(previous) = previous
            && let Some(context) = self.carried_step.borrow_mut().as_mut()
        {
            context.active_loop = previous;
        }
    }

    pub(crate) fn is_carried_step_target(&self, span: Span) -> bool {
        self.carried_step.borrow().as_ref().is_some_and(|context| {
            !context.in_body
                && context
                    .active_loop
                    .is_some_and(|id| context.bodies.contains(&(id, span)))
        })
    }

    pub(crate) fn enter_carried_body(&self, span: Span) -> CarriedBodyGuard {
        let mut guard = self.carried_step.borrow_mut();
        let Some(context) = guard.as_mut() else {
            return CarriedBodyGuard {
                active: false,
                next_label: None,
            };
        };
        if !context.in_body
            && context
                .active_loop
                .is_some_and(|id| context.bodies.contains(&(id, span)))
        {
            context.in_body = true;
            let next_label = context
                .uses_next
                .then(|| format!("__carry_next_{}", self.next_carried_id()));
            context.next_label = next_label.clone();
            CarriedBodyGuard {
                active: true,
                next_label,
            }
        } else {
            CarriedBodyGuard {
                active: false,
                next_label: None,
            }
        }
    }

    pub(crate) fn leave_carried_body(&self, entered: CarriedBodyGuard) {
        if entered.active
            && let Some(context) = self.carried_step.borrow_mut().as_mut()
        {
            context.in_body = false;
            context.next_label = None;
        }
    }
}
