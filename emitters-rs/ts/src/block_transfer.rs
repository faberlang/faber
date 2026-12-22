//! Nonlocal completions across synthetic TypeScript value-block IIFEs.
//!
//! A jump stays native when its destination is in the same JS function.
//! Otherwise the destination owns a private, per-activation token. Throwing
//! that token aborts the expression at its original evaluation point (including
//! lazy operands), without moving any side effects ahead of it. Only the
//! destination catches it; all unrelated exceptions keep propagating.

use crate::module::TsCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_types::TypeId;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(Clone, Copy)]
pub(crate) enum Destination {
    Function,
    /// A statement handler already relays its success return to the caller.
    ProtectedReturn,
    /// A trap or handler has its own failure channel, independent of `return`.
    FailureRegion,
    Loop,
    Breakable(Option<u32>),
    /// A synthetic body whose escaped transfers are not supported.
    Barrier,
}

#[derive(Clone, Copy)]
pub(crate) enum Jump {
    Return = 0,
    Break = 1,
    Continue = 2,
    Failure = 3,
}

pub(crate) struct ReturnChannel {
    pub(crate) err_ty: Option<TypeId>,
    pub(crate) crosses_handler: bool,
}

struct Target {
    kind: Destination,
    iife: u32,
    err_ty: Option<TypeId>,
    tokens: RefCell<[Option<String>; 4]>,
    payload: RefCell<Option<String>>,
}

#[derive(Default)]
pub(crate) struct Transfers {
    targets: RefCell<Vec<Rc<Target>>>,
    iife: Cell<u32>,
    next: Cell<u32>,
}

impl Transfers {
    pub(crate) fn in_iife<T>(&self, emit: impl FnOnce() -> T) -> T {
        let before = self.iife.get();
        self.iife.set(before + 1);
        let result = emit();
        self.iife.set(before);
        result
    }

    fn fresh(&self, codegen: &TsCodegen<'_>) -> String {
        let key = self.next.get();
        self.next.set(key + 1);
        codegen.temp_name('y', key)
    }

    fn push(&self, kind: Destination, err_ty: Option<TypeId>) -> Rc<Target> {
        let target = Rc::new(Target {
            kind,
            iife: self.iife.get(),
            err_ty,
            tokens: RefCell::default(),
            payload: RefCell::default(),
        });
        self.targets.borrow_mut().push(Rc::clone(&target));
        target
    }

    pub(crate) fn behind_barrier<T>(&self, emit: impl FnOnce() -> T) -> T {
        self.push(Destination::Barrier, None);
        let result = self.in_iife(emit);
        self.targets.borrow_mut().pop();
        result
    }

    /// Emit a destination's body, adding a catch only if an enclosed value
    /// block actually emitted a jump to it. The original source is copied
    /// verbatim so buffered literal contents never acquire indentation.
    pub(crate) fn region(
        &self,
        codegen: &TsCodegen<'_>,
        kind: Destination,
        writer: &mut CodeWriter,
        emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        self.emit_region(codegen, kind, writer, false, emit)
    }

    /// Preserve an expression-bodied arrow unless it needs a return destination.
    pub(crate) fn expression_function(
        &self,
        codegen: &TsCodegen<'_>,
        writer: &mut CodeWriter,
        emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        self.emit_region(codegen, Destination::Function, writer, true, emit)
    }

    fn emit_region(
        &self,
        codegen: &TsCodegen<'_>,
        kind: Destination,
        writer: &mut CodeWriter,
        expression: bool,
        emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        let target = self.push(kind, codegen.current_err_ty());
        let mark = writer.mark();
        let start = writer.as_str().len();
        let result = emit(writer);
        self.targets.borrow_mut().pop();
        result?;
        let tokens = target.tokens.borrow();
        if tokens.iter().all(Option::is_none) {
            return Ok(());
        }
        let body = writer.as_str()[start..].to_owned();
        writer.rewind(mark);
        writer.write("{ ");
        for token in tokens.iter().flatten() {
            // A fresh, prototype-free identity cannot be mistaken for either
            // a thrown Error or the failable-call sentinel.
            writer.writef(format_args!("const {token} = {{ __proto__: null }}; "));
        }
        let payload = target.payload.borrow();
        if let Some(payload) = &*payload {
            writer.writef(format_args!("let {payload}: any; "));
        }
        writer.write("try { ");
        if expression {
            writer.write("return (");
        }
        writer.write_raw(body.trim_start_matches(' '));
        if expression {
            writer.write(");");
        }
        let caught = self.fresh(codegen);
        writer.writef(format_args!(" }} catch ({caught}) {{ "));
        for (token, action) in tokens.iter().zip(["return", "break", "continue", "return"]) {
            if let Some(token) = token {
                writer.writef(format_args!("if ({caught} === {token}) {action}"));
                if action == "return"
                    && let Some(payload) = &*payload
                {
                    writer.writef(format_args!(" {payload}"));
                }
                writer.write("; ");
            }
        }
        writer.writef(format_args!("throw {caught}; }} }}"));
        Ok(())
    }

    /// A native routed `continue` breaks its labeled `do` wrapper, not the
    /// loop. It works only within the JS function that contains that label.
    pub(crate) fn local_route(&self, route: u32) -> bool {
        for target in self.targets.borrow().iter().rev() {
            match target.kind {
                Destination::Breakable(Some(label)) if label == route => {
                    return target.iife == self.iife.get();
                }
                Destination::Function | Destination::Barrier => break,
                _ => {}
            }
        }
        false
    }

    /// Write a completion only when a native jump cannot reach its target.
    /// A return's payload is evaluated before throwing the token.
    pub(crate) fn write_jump(
        &self,
        codegen: &TsCodegen<'_>,
        jump: Jump,
        writer: &mut CodeWriter,
        value: impl FnOnce(ReturnChannel, &mut CodeWriter) -> Result<(), CodegenError>,
    ) -> Result<bool, CodegenError> {
        let here = self.iife.get();
        let mut crosses_breakable = false;
        let mut crosses_handler = false;
        let mut target = None;
        for scope in self.targets.borrow().iter().rev() {
            match (scope.kind, jump) {
                (Destination::Barrier, _) => {
                    return Err(crate::stmt::block_value_control_flow_refusal());
                }
                (Destination::Function | Destination::ProtectedReturn, Jump::Return)
                | (
                    Destination::Function
                    | Destination::ProtectedReturn
                    | Destination::FailureRegion,
                    Jump::Failure,
                )
                | (Destination::Loop, Jump::Break | Jump::Continue)
                | (Destination::Breakable(_), Jump::Break) => {
                    target = Some(Rc::clone(scope));
                    break;
                }
                (Destination::Function, _) => break,
                (Destination::Breakable(_), Jump::Continue) => crosses_breakable = true,
                (Destination::FailureRegion, Jump::Return) => crosses_handler = true,
                _ => {}
            }
        }
        let Some(target) = target else {
            return if here == 0 {
                Ok(false)
            } else {
                Err(crate::stmt::block_value_control_flow_refusal())
            };
        };
        if here == target.iife && !crosses_breakable {
            return Ok(false);
        }
        let token = target.tokens.borrow_mut()[jump as usize]
            .get_or_insert_with(|| self.fresh(codegen))
            .clone();
        if matches!(jump, Jump::Return | Jump::Failure) {
            let payload = target
                .payload
                .borrow_mut()
                .get_or_insert_with(|| self.fresh(codegen))
                .clone();
            writer.writef(format_args!("{payload} = "));
            value(
                ReturnChannel {
                    err_ty: target.err_ty,
                    crosses_handler,
                },
                writer,
            )?;
            writer.writeln(";");
        }
        writer.writeln(&format!("throw {token};"));
        Ok(true)
    }
}
