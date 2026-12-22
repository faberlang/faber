//! HIR set construction and receiver-intrinsic emission for C output.
//!
//! `expr.rs` dispatches analyzed set receivers here with their matching type table and name
//! catalog; `ty.rs` determines admitted element classes. These routines return C operands,
//! allocate temporary names through shared sequencing, and record runtime requirements.
//! List/set conversions live in `conversio.rs` and display reuses `list.rs`. Direct set iteration
//! is not implemented by the list/map statement walkers in `stmt.rs`.
//!
//! Sets use arena-allocated `faber_list_<elem>` objects, so ordinary binding aliases them, but
//! mutation must use the runtime set helpers to maintain uniqueness and the membership index.
//! `runtime/c/faber.h` owns equality, hashing, the optional open-addressing index, and storage
//! compaction. Floating membership uses scalar equality (NaN is not found; signed zeros compare
//! equal). No traversal order is promised. Algebra allocates new sets; add/delete mutate the
//! receiver, and containment predicates do not mutate it.
//!
//! Missing types, invalid argument forms/classes, and unsupported methods return `CodegenError`.
//! Errors do not roll back names or support requests: the enclosing emission pass is discarded.
//! Emission only mutates emitter state and constructs text, with no file/process I/O. Generated
//! allocation/capacity failures trap in the runtime. `lib.rs` assembles output and uses recorded
//! allocating helpers to decide whether function signatures need the hidden arena parameter.
//! Admission by type classification alone does not check that a runtime helper family exists.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpression};
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::MirCollectionOp;

impl Emitter<'_> {
    /// Emit a fresh empty set object, initially with no item buffer or membership index.
    /// `elem` must be a class admitted by set classification; this does not revalidate that
    /// subset. Records allocation support and returns a set operand. Runtime allocation
    /// failures trap; an empty set is not a null pointer.
    ///
    /// # Errors
    /// Propagates element-family spelling errors.
    pub(crate) fn empty_set(&mut self, elem: Elem) -> Result<Operand, CodegenError> {
        self.need_class(Ty::Set(elem));
        self.support.need(Helper::List(elem, ListOp::New));
        Ok(Operand::new(
            format!("faber_list_{}_new(faber_a, 0)", self.elem_suffix(elem)?),
            Value::Set(elem),
        ))
    }

    /// Emit direct element membership on a set, including `∉` as the complement of one
    /// contains result. The analyzed operand types select one set and one matching element;
    /// callers retain the original source order and determine the polarity. Sequencing occurs
    /// before operands are rearranged, so effectful set and member expressions run once in order.
    pub(crate) fn set_membership(
        &mut self,
        negated: bool,
        elem: Elem,
        left_is_set: bool,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let (set, member) = if left_is_set { (l, r) } else { (r, l) };
        if set.value != Value::Set(elem) || member.value != Value::from(elem.ty()) {
            return Err(unsupported(
                "membership of a value of another element class",
            ));
        }
        self.need_class(Ty::Set(elem));
        let contains = format!(
            "(faber_set_{}_has({}, {}))",
            self.elem_suffix(elem)?,
            set.text,
            member.text
        );
        let text = if negated {
            format!("(!{contains})")
        } else {
            contains
        };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Dispatch supported set intrinsics by the receiver type, method symbol, and arity.
    /// Requires a resolved set receiver and positional, unspread, unmarked arguments.
    /// Length/emptiness carry receiver effects; helper paths sequence arguments and mark the
    /// result effectful, including pure membership/containment calls. Add returns void even
    /// though its runtime helper reports insertion; an already-present element is left alone
    /// according to the runtime equality rule. Has/delete return truth, and algebra returns
    /// a fresh set. Deleting an absent element is false, not a trap. Empty argument slices are
    /// valid only for the catalogued length/emptiness operations.
    ///
    /// # Errors
    /// Rejects missing types, catalog misses, non-set receivers, unsupported operations,
    /// argument modifiers, wrong arity, and element-class mismatches. Lowering/spelling errors
    /// from the selected path propagate.
    pub(crate) fn set_method(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "method call on a value without a resolved type",
            ));
        };
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, &name, args.len())
        else {
            return Err(not_yet("method call"));
        };
        let set = self.expr(receiver)?;
        let Value::Set(elem) = set.value else {
            return Err(unsupported("method call on a value that is not a set"));
        };
        // Arity selects a catalog entry, but is not permission to discard argument names,
        // spreads, or access markers: these helper signatures accept only positional values.
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked argument"));
        }
        match entry.mir_kind {
            // `longitudo` / `vacua` read the list storage's count directly, so
            // the result is not a call: only the receiver's own effect carries.
            IntrinsicMirKind::Collection(MirCollectionOp::Length) => {
                let text = format!("({})->len", set.text);
                let narrow = (!set.effect).then(|| crate::expr::Narrow::leaf(&text));
                let mut operand = Operand::new(text, Value::Int).with_effect(set.effect);
                operand.narrow = narrow;
                Ok(operand)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::IsEmpty) => Ok(Operand::new(
                format!("(({})->len == 0)", set.text),
                Value::Truth,
            )
            .with_effect(set.effect)),
            IntrinsicMirKind::Collection(MirCollectionOp::Append) => {
                let item = self.element(one_arg(args, "set add")?, elem)?;
                let call = self.set_call("add", elem, set, item)?;
                Ok(Operand::new(call, Value::Void).with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Contains) => {
                let item = self.element(one_arg(args, "set has")?, elem)?;
                let call = self.set_call("contains", elem, set, item)?;
                Ok(Operand::new(call, Value::Truth).with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Delete) => {
                let item = self.element(one_arg(args, "set delete")?, elem)?;
                let call = self.set_call("delete", elem, set, item)?;
                Ok(Operand::new(call, Value::Truth).with_effect(true))
            }
            IntrinsicMirKind::Collection(op)
                if matches!(
                    op,
                    MirCollectionOp::Union
                        | MirCollectionOp::Intersection
                        | MirCollectionOp::Difference
                        | MirCollectionOp::SymmetricDifference
                ) =>
            {
                self.set_algebra(op, elem, set, args)
            }
            IntrinsicMirKind::Collection(
                op @ (MirCollectionOp::IsSubset
                | MirCollectionOp::IsSuperset
                | MirCollectionOp::IsStrictSubset
                | MirCollectionOp::IsStrictSuperset),
            ) => self.set_containment(op, elem, set, args),
            _ => Err(not_yet("set method outside the subset")),
        }
    }

    /// Form an add, contains, or delete call from a receiver and an already-checked element.
    /// `set` must be a set of `elem`, and `item` must have its read form. Callers use `add` or
    /// `contains`; any other `name` selects delete, so this is not a general helper-name API.
    /// Sequences the operands and records the list allocation facility conservatively even for
    /// reads/deletes; only the add call actually receives an arena argument. Returns wrapped C
    /// text, leaving the result class/effect flag to `set_method`. Spelling errors propagate.
    fn set_call(
        &mut self,
        name: &str,
        elem: Elem,
        set: Operand,
        item: Operand,
    ) -> Result<String, CodegenError> {
        // There is no separate set-helper support row. Request the list allocation facility
        // even for has/delete so the shared runtime and arena-capable ABI are selected.
        self.support.need(Helper::List(elem, ListOp::New));
        let mut operands = [set, item];
        let prelude = self.sequence(&mut operands)?;
        let [set, item] = operands;
        // `contains` is the set family's indexed read; `add` allocates and
        // takes the arena; `delete` fixes its index in place. A truth result
        // is already parenthesized.
        let call = match name {
            "contains" => format!(
                "(faber_set_{}_has({}, {}))",
                self.elem_suffix(elem)?,
                set.text,
                item.text
            ),
            "add" => format!(
                "(faber_set_{}_add(faber_a, {}, {}))",
                self.elem_suffix(elem)?,
                set.text,
                item.text
            ),
            _ => format!(
                "(faber_set_{}_delete({}, {}))",
                self.elem_suffix(elem)?,
                set.text,
                item.text
            ),
        };
        Ok(wrap(&prelude, &call))
    }

    /// Emit union, intersection, difference, or symmetric difference as a fresh set.
    /// The receiver must be a set of `elem`; requires exactly one other set of the same class.
    /// Operands are sequenced before the allocating helper call and the result is effectful.
    /// This path records the set storage class, not an allocating helper requirement; allocation
    /// discovery must therefore obtain that requirement elsewhere in the enclosing pass.
    /// Wrong arity/classes, unsupported algebra operations, and spelling errors reject.
    fn set_algebra(
        &mut self,
        op: MirCollectionOp,
        elem: Elem,
        set: Operand,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let (other, other_elem) = self.set_operand(args, "set algebra")?;
        if other_elem != elem {
            return Err(unsupported(
                "set algebra with a set of another element class",
            ));
        }
        let mut operands = [set, other];
        let prelude = self.sequence(&mut operands)?;
        let [set, other] = operands;
        self.need_class(Ty::Set(elem));
        let name = set_algebra_name(op).ok_or_else(|| not_yet("set method outside the subset"))?;
        let call = format!(
            "faber_set_{}_{name}(faber_a, {}, {})",
            self.elem_suffix(elem)?,
            set.text,
            other.text
        );
        Ok(Operand::new(wrap(&prelude, &call), Value::Set(elem)).with_effect(true))
    }

    /// Emit a set-containment predicate with one other set of the receiver's element class.
    /// The caller supplies `IsSubset`, `IsSuperset`, `IsStrictSubset`, or `IsStrictSuperset`.
    /// Receiver and argument are sequenced before any helper-argument reversal. Returns effectful
    /// truth or an arity/class/spelling error; neither input is changed by the runtime predicate.
    fn set_containment(
        &mut self,
        op: MirCollectionOp,
        elem: Elem,
        set: Operand,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let (other, other_elem) = self.set_operand(args, "set containment")?;
        if other_elem != elem {
            return Err(unsupported(
                "set containment with a set of another element class",
            ));
        }
        let mut operands = [set, other];
        let prelude = self.sequence(&mut operands)?;
        let [set, other] = operands;
        // Reuse subset / strict-subset with reversed arguments, but only after source-order
        // sequencing: reversing the original expressions would also reverse effects in the
        // receiver and argument.
        let (left, right) = if matches!(
            op,
            MirCollectionOp::IsSubset | MirCollectionOp::IsStrictSubset
        ) {
            (set.text, other.text)
        } else {
            (other.text, set.text)
        };
        let helper = if matches!(
            op,
            MirCollectionOp::IsStrictSubset | MirCollectionOp::IsStrictSuperset
        ) {
            "is_strict_subset"
        } else {
            "is_subset"
        };
        let call = format!(
            "(faber_set_{}_{helper}({left}, {right}))",
            self.elem_suffix(elem)?
        );
        Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(true))
    }

    /// Lower exactly one set argument and return its operand with its element class.
    /// `what` identifies the arity rejection; a non-set result has a separate named rejection.
    /// Argument modifiers must already have been checked by `set_method`. This does not enforce
    /// equality with the receiver's element class; algebra/containment callers do that.
    fn set_operand(
        &mut self,
        args: &[HirCallArg],
        what: &'static str,
    ) -> Result<(Operand, Elem), CodegenError> {
        let arg = one_arg(args, what)?;
        let other = self.expr(arg)?;
        match other.value {
            Value::Set(elem) => Ok((other, elem)),
            _ => Err(unsupported("set operation with a value that is not a set")),
        }
    }
}

/// Borrow the sole argument expression, or reject with `what` as the construct name.
/// Does not lower the expression or inspect named/spread/marker flags; the dispatcher owns those
/// checks. The returned reference borrows the argument slice and has no emitter side effects.
fn one_arg<'a>(
    args: &'a [HirCallArg],
    what: &'static str,
) -> Result<&'a HirExpression, CodegenError> {
    match args {
        [arg] => Ok(&arg.expr),
        _ => Err(unsupported(what)),
    }
}

/// Map an allocating set-algebra operation to its runtime helper suffix.
/// `None` means an operation outside union, intersection, difference, and symmetric difference;
/// it is not a missing runtime lookup or a deferred computation.
fn set_algebra_name(op: MirCollectionOp) -> Option<&'static str> {
    match op {
        MirCollectionOp::Union => Some("union"),
        MirCollectionOp::Intersection => Some("intersection"),
        MirCollectionOp::Difference => Some("difference"),
        MirCollectionOp::SymmetricDifference => Some("difference_symmetric"),
        _ => None,
    }
}
