//! C emission for carried-state reductions (`reduce <head> carry <init> as <carry> { … }`).
//!
//! The fold is one GNU statement expression: the carried state is a mutable C cell
//! initialized once, the lowered loop nest walks the sources as ordinary statements,
//! and the body's step boundary writes that cell. `return v` stores the next state and
//! continues the innermost carried loop; `stop` leaves the whole nest with the last
//! accepted state. A nested carried reduction owns its own cell and exit label.

use super::*;
use crate::Local;

/// The carried fold being written: its state cell, its exit label, and the loop
/// depth at which the innermost carried body runs.
pub(crate) struct CarriedFrame {
    pub(crate) acc: String,
    pub(crate) stopped: String,
    pub(crate) end: String,
    pub(crate) loops: usize,
    pub(crate) class: Ty,
}

impl Emitter<'_> {
    /// Emit a carried-state reduction as a value of its state type.
    pub(crate) fn carried_reduce(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::CarriedReduce {
            init,
            carry,
            state_ty,
            levels,
            nest,
        } = &expression.kind
        else {
            return Err(not_yet("carried-state reduction outside the C fold subset"));
        };
        let Some(state_ty) = *state_ty else {
            return Err(not_yet(
                "carried-state reduction without a resolved state type",
            ));
        };
        let class = classify(self.type_view(), state_ty)?;
        // Only a statement-walking list or tensor head is a plain loop here: the
        // nest classifies to no value class.
        if !matches!(
            nest.kind,
            HirExpressionKind::For { .. } | HirExpressionKind::ForLockstep { .. }
        ) || nest
            .ty
            .is_some_and(|ty| classify(self.type_view(), ty).is_ok())
        {
            return Err(not_yet(
                "carried-state reduction head outside the C fold subset",
            ));
        }
        // A text walk advances its cursor after the body, so a `continue` from
        // the step boundary would never advance: refuse the head by name.
        let text_head = match &nest.kind {
            HirExpressionKind::For { iter, .. } => Some(&**iter),
            HirExpressionKind::ForLockstep { sources, .. } => sources.first(),
            _ => None,
        }
        .is_some_and(|source| {
            source
                .ty
                .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Text)))
        });
        if text_head {
            return Err(not_yet("carried-state reduction over a text source"));
        }
        let value = self.store_source(init, class)?;
        let value = self.store_value(value, class)?;
        let init = value.text;
        self.need_class(class);
        let c_type = self.c_type(class)?;
        let n = self.temps;
        self.temps += 1;
        let acc = format!("faber_cr{n}_state");
        let frame = CarriedFrame {
            acc: acc.clone(),
            stopped: format!("faber_cr{n}_stopped"),
            end: format!("faber_cr{n}_end"),
            loops: self.loops + *levels,
            class,
        };
        let previous = self.locals.insert(
            carry.0,
            Local {
                name: acc.clone(),
                ty: class,
                constant: None,
            },
        );
        let base = self.loops;
        self.carried.push(frame);
        let mut body = String::new();
        let nested = self.expr_statement(&mut body, nest);
        let Some(frame) = self.carried.pop() else {
            return Err(not_yet("carried-state reduction without its frame"));
        };
        self.loops = base;
        match previous {
            Some(previous) => {
                self.locals.insert(carry.0, previous);
            }
            None => {
                self.locals.remove(&carry.0);
            }
        }
        nested?;
        let text = format!(
            "(__extension__ ({{ {c_type} {acc} = {init}; bool {stopped} = false;\n{body}\n{end}: ; (void){stopped}; {acc}; }}))",
            stopped = frame.stopped,
            end = frame.end,
        );
        Ok(Operand::new(text, Value::from(class)).with_effect(true))
    }

    /// `return v` inside a carried body: store the next state and continue the fold.
    pub(crate) fn carried_next(
        &mut self,
        out: &mut String,
        next: &HirExpression,
    ) -> Result<(), CodegenError> {
        let Some(frame) = self.carried.last() else {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("HirC"));
        };
        if self.frame.is_some() || self.loops != frame.loops {
            return Err(not_yet(
                "carried-state return inside a nested loop or closure",
            ));
        }
        let (acc, class) = (frame.acc.clone(), frame.class);
        let value = self.store_source(next, class)?;
        let value = self.store_value(value, class)?;
        self.line(out, &format!("{acc} = {};", value.text));
        self.line(out, "continue;");
        Ok(())
    }

    /// `stop` inside a carried body: leave the nest with the last accepted state.
    pub(crate) fn carried_stop(&mut self, out: &mut String) -> Result<(), CodegenError> {
        let Some(frame) = self.carried.last() else {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("HirC"));
        };
        if self.frame.is_some() {
            return Err(not_yet("carried-state stop inside a closure"));
        }
        let (stopped, end) = (frame.stopped.clone(), frame.end.clone());
        self.line(out, &format!("{stopped} = true;"));
        self.line(out, &format!("goto {end};"));
        Ok(())
    }
}
