//! Generator frame storage and yield suspension emission.
//!
//! A frame is scoped to one generator definition. Locals and resumable range temporaries use the
//! same field path whether they are source bindings or emitter-owned values, so re-entering a
//! resume function preserves control-flow state across yields. A generator that consumes another
//! embeds the consumed frame as a field, and the frame typedef section is ordered over that
//! embedding graph so each embedded typedef is declared before its holder.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::{Helper, ListOp};
use crate::items::Returns;
use crate::ty::{Elem, Inner, Ty};
use handroll::FxHashMap;
use radix_codegen_shared::CodegenError;
use radix_hir::HirExpression;

/// Collected C frame members and resume labels for one generator.
pub(crate) struct GeneratorFrame {
    /// C typedef name, derived from the function symbol.
    pub(crate) struct_name: String,
    /// Mutable C field declarations (source mutability is enforced by HIR checks).
    pub(crate) fields: Vec<String>,
    /// Next continuation label; zero is the initial entry state.
    pub(crate) next_state: u32,
    /// Parameter stores performed by the initializer after zeroing the frame.
    pub(crate) initializers: Vec<String>,
    /// Frame typedef names this frame embeds as a field (consumed generators).
    pub(crate) embeds: Vec<String>,
}

/// Map a generator's yielded storage class to its collection element family.
///
/// This is the inverse of [`Elem::ty`] for the classes a C list carrier admits;
/// an optional genus shares the genus pointer cell family, as an ordinary list
/// does. Other classes have no list carrier and keep a named refusal.
fn generator_elem(class: Ty) -> Result<Elem, CodegenError> {
    match class {
        Ty::Int => Ok(Elem::Int),
        Ty::Text => Ok(Elem::Text),
        Ty::Bool => Ok(Elem::Bool),
        Ty::Float => Ok(Elem::Float),
        Ty::Float32 => Ok(Elem::Float32),
        Ty::Decimal => Ok(Elem::Decimal),
        Ty::BigInt => Ok(Elem::BigInt),
        Ty::Match => Ok(Elem::Match),
        Ty::Sized(width) => Ok(Elem::Sized(width)),
        Ty::Modular(width) => Ok(Elem::Modular(width)),
        Ty::Saturating(width) => Ok(Elem::Saturating(width)),
        Ty::Bits(width) => Ok(Elem::Bits(width)),
        Ty::Opt(Inner::Int) => Ok(Elem::OptionalInt),
        Ty::Class(def_id) | Ty::Opt(Inner::Class(def_id)) => Ok(Elem::Class(def_id)),
        Ty::Tensor(element) => Ok(Elem::Tensor(element)),
        Ty::List(inner) => Elem::nested(inner),
        _ => Err(not_yet("generator element outside the C list carrier")),
    }
}

/// One completed frame typedef and the frame typedefs its fields embed.
pub(crate) struct FrameTypedef {
    /// C typedef name, matching [`GeneratorFrame::struct_name`].
    pub(crate) struct_name: String,
    /// Embedded frame typedef names; each must be declared before this one.
    pub(crate) embeds: Vec<String>,
    /// Rendered `typedef struct { … } name;` text.
    pub(crate) text: String,
}

/// Order frame typedefs so an embedded frame's typedef precedes the frame that embeds it.
///
/// The walk is a depth-first topological sort over the frame-embedding graph. A frame that
/// reaches itself through embedded frames cannot be declared in C, so a cycle is refused as the
/// named `recursive generator` gap. A missing dependency is an internal inconsistency: an
/// embedded frame is always declared by the same pass that wrote the embedding frame.
pub(crate) fn order_frames(frames: Vec<FrameTypedef>) -> Result<String, CodegenError> {
    let index: FxHashMap<&str, usize> = frames
        .iter()
        .enumerate()
        .map(|(position, frame)| (frame.struct_name.as_str(), position))
        .collect();
    let mut done = vec![false; frames.len()];
    let mut active = vec![false; frames.len()];
    let mut order = Vec::with_capacity(frames.len());
    for position in 0..frames.len() {
        visit_frame(
            position,
            &frames,
            &index,
            &mut done,
            &mut active,
            &mut order,
        )?;
    }
    Ok(order
        .iter()
        .map(|&position| frames[position].text.as_str())
        .collect())
}

fn visit_frame(
    position: usize,
    frames: &[FrameTypedef],
    index: &FxHashMap<&str, usize>,
    done: &mut [bool],
    active: &mut [bool],
    order: &mut Vec<usize>,
) -> Result<(), CodegenError> {
    if done[position] {
        return Ok(());
    }
    if active[position] {
        return Err(not_yet("recursive generator"));
    }
    active[position] = true;
    for embedded in &frames[position].embeds {
        let dependency = index
            .get(embedded.as_str())
            .copied()
            .ok_or_else(|| unsupported("embedded generator frame without a declaration"))?;
        visit_frame(dependency, frames, index, done, active, order)?;
    }
    active[position] = false;
    done[position] = true;
    order.push(position);
    Ok(())
}

impl Emitter<'_> {
    /// Drain a direct local generator call into a fresh list of its element class.
    ///
    /// Returns `None` for any other expression, so the caller keeps its ordinary
    /// cursor refusal. The frame, output cell, and list are scoped to one GNU
    /// statement expression and the frame is advanced until resume reports the end.
    /// The collected list is marked effectful because draining calls user code.
    ///
    /// # Errors
    /// Rejects a missing generator signature or element class, a list helper spelling
    /// failure, and initializer-argument emission errors.
    pub(crate) fn collect_generator_call(
        &mut self,
        expr: &HirExpression,
    ) -> Result<Option<Operand>, CodegenError> {
        let Some((def_id, args)) = self.local_generator_call(expr) else {
            return Ok(None);
        };
        self.called.insert(def_id);
        let function = self
            .functions
            .get(&def_id)
            .ok_or_else(|| unsupported("generator without a collected signature"))?;
        let frame_type = format!("{}_frame", function.name);
        let resume = format!("{}_resume", function.name);
        let element = function
            .ret
            .ok_or_else(|| unsupported("generator without an element class"))?;
        let element_type = self.c_type(element)?;
        let elem = generator_elem(element)?;
        let suffix = self.elem_suffix(elem)?;
        let list_type = self.elem_list_c_pointer(elem)?;
        self.support.need(Helper::List(elem, ListOp::New));
        self.support.need(Helper::List(elem, ListOp::Push));
        let serial = self.temps;
        self.temps += 1;
        let frame = format!("faber_k{serial}");
        let output = format!("faber_o{serial}");
        let list = format!("faber_l{serial}");
        let init = self.generator_init_call(def_id, &args, &frame)?;
        let callee_takes_arena = self
            .functions
            .get(&def_id)
            .is_some_and(|function| function.takes_arena);
        let arena = if callee_takes_arena { "faber_a, " } else { "" };
        let text = format!(
            "(__extension__ ({{ {frame_type} {frame} = {{0}}; {element_type} {output}; \
             {list_type} {list} = faber_list_{suffix}_new(faber_a, 0); \
             {init}; while ({resume}({arena}&{frame}, &{output})) {{ \
             faber_list_{suffix}_push(faber_a, {list}, {output}); }} {list}; }}))",
            init = init.text,
        );
        Ok(Some(
            Operand::new(text, Value::List(elem)).with_effect(true),
        ))
    }

    /// Declare a local or resumable temporary, recording a struct member in frame mode.
    ///
    /// Outside a generator this preserves ordinary block-local declarations. In a generator the
    /// returned expression addresses persistent frame storage; callers must assign it rather than
    /// place it in a declaration.
    pub(crate) fn hold(
        &mut self,
        ty: Ty,
        name: &str,
        mutable: bool,
    ) -> Result<String, CodegenError> {
        let declaration = self.declare(ty, name, true)?;
        if let Some(frame) = &mut self.frame {
            frame.fields.push(format!("    {declaration};\n"));
            Ok(format!("faber_g->{name}"))
        } else {
            self.declare(ty, name, mutable)
        }
    }

    /// Hold an emitter temporary whose C carrier is not a source `Ty`.
    ///
    /// This covers a wider numeric carrier and an embedded generator frame; the latter's typedef
    /// is ordered before the frame that stores it.
    pub(crate) fn hold_c_type(&mut self, c_type: &str, name: &str) -> String {
        if let Some(frame) = &mut self.frame {
            frame.fields.push(format!("    {c_type} {name};\n"));
            format!("faber_g->{name}")
        } else {
            format!("{c_type} {name}")
        }
    }

    /// Emit a generator yield as a settled output store and a numbered resume case.
    pub(crate) fn yield_statement(
        &mut self,
        out: &mut String,
        value: &HirExpression,
    ) -> Result<(), CodegenError> {
        let Returns::Generator(class) = self.returns else {
            return Err(not_yet("yield outside a generator frame"));
        };
        let value = self.expr(value)?;
        let settled = self.settle(value, class)?;
        if settled.value != crate::expr::Value::from(class) {
            return Err(unsupported("yield value stored without a store check"));
        }
        let frame = self
            .frame
            .as_mut()
            .ok_or_else(|| unsupported("generator yield without an active frame"))?;
        let state = frame.next_state;
        frame.next_state += 1;
        self.line(out, &format!("faber_g->state = {state};"));
        self.line(out, &format!("*faber_out = {};", settled.text));
        self.line(out, "return 1;");
        self.depth -= 1;
        self.line(out, &format!("case {state}:;"));
        self.depth += 1;
        Ok(())
    }
}
