//! HIR list construction, access, receiver intrinsics, sorting, and display for C output.
//!
//! Receives analyzed expressions and element classes from `ty.rs`, using the emitter's matching
//! type table and name catalog. Returns `Operand` values or statement text and records runtime
//! requirements in `Support`; temporary names come from the emitter's counter. `expr.rs` owns
//! general expression dispatch, stores, and operand sequencing; `stmt.rs` owns iteration. The
//! runtime implementations and storage layout live in `runtime/c/faber.h`, except for generated
//! genus-list families in `genus.rs`.
//!
//! A list operand is an arena-object pointer: ordinary binding aliases it. Empty lists still have
//! an object, even when their item buffer is null; a null list pointer denotes optional absence,
//! not an empty list. Non-spread bounded-array literals carry the runtime `fixed` flag unless an
//! unbounded ascription is active; bounded byte lists use the same growable carrier as `list<b8>`
//! and keep capacity as a type-level fact. Spread construction always uses growable storage.
//! Element stores must preserve their class's checked or modular conversion rule; the element
//! carrier alone does not encode that rule. A fresh copy is shallow for pointer elements unless a
//! separate copy path explicitly provides deeper semantics.
//!
//! Unsupported types, argument forms, or operations return `CodegenError`; malformed byte-buffer
//! payloads have a separate validation error. Emission only constructs text and emitter state, with
//! no file or process I/O. Helper requests and temporary counters are not rolled back on errors:
//! the enclosing failed pass must be discarded. Bounds, capacity, allocation, and arithmetic
//! failures in generated calls are runtime traps, not compiler diagnostics. `lib.rs` assembles the
//! output and uses recorded allocation requirements to decide whether to emit again with the
//! hidden arena parameter.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{AT_OUT_OF_RANGE, Narrow, Operand, Value, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, IntWidth, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{
    HirArrayElement, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirParam,
    HirParamMode, HirRangeKind, HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_intrinsics::{IntrinsicMirKind, IntrinsicReturnKind};
use radix_lexer::Symbol;
use radix_lexer::byte_literal::decode_hex_bytes;
use radix_types::{BitsWidth, MirCollectionOp, Type, TypeId};
use std::fmt::Write as _;

/// Extract the item type from the list/set shapes admitted by a keyed-sort expression.
/// Aliases and access markers are transparent; other collections are refused by the C emitter.
fn sort_element_type(types: &radix_types::TypeTable, ty: TypeId) -> Option<TypeId> {
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        Type::Alias(_, inner) => sort_element_type(types, *inner),
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Set(element) => Some(*element),
        _ => None,
    }
}

/// Find a typed explicit return in the selector, ignoring nested closure bodies.
fn sort_body_return_type(body: &HirBlock) -> Option<TypeId> {
    struct ReturnType(Option<TypeId>);

    impl radix_hir::visit::HirVisitor for ReturnType {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if !matches!(expr.kind, HirExpressionKind::Closure(..)) {
                radix_hir::visit::walk_expr(self, expr);
            }
        }

        fn visit_stmt(&mut self, statement: &HirStatement) {
            if self.0.is_none()
                && let HirStatementKind::Return(Some(value)) = &statement.kind
            {
                self.0 = value.ty;
            }
            radix_hir::visit::walk_stmt(self, statement);
        }
    }

    use radix_hir::visit::HirVisitor as _;
    let mut found = ReturnType(None);
    for statement in &body.statements {
        found.visit_stmt(statement);
    }
    found.0
}

pub(crate) const DISPLAY_OPTIONAL_LIST: &str = "display of a list of optionals";
pub(crate) const DISPLAY_CLASS_LIST: &str = "display of a list of genus";

impl Emitter<'_> {
    /// Classify the expression's resolved type as a supported list and return its element class.
    /// Missing types, unsupported types, and non-list classes return a named rejection.
    fn list_elem(&self, expr: &HirExpression) -> Result<Elem, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("list without a resolved type"));
        };
        match classify(self.type_view(), ty)? {
            Ty::List(elem) => Ok(elem),
            _ => Err(not_yet("collection that is not a list")),
        }
    }

    /// Read a literal capacity from a bounded list type, recursively peeling aliases.
    /// `None` means either no bounded-list type or an index expression other than a literal;
    /// this does not evaluate symbolic capacities. The ID must belong to `self.types`.
    pub(crate) fn fixed_list_capacity(&self, ty: radix_types::TypeId) -> Option<u64> {
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            radix_types::Type::Alias(_, inner) => self.fixed_list_capacity(*inner),
            radix_types::Type::BoundedArray { capacity, .. } => {
                match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(value) => Some(*value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn list_capacity(&self, ty: radix_types::TypeId) -> Option<u64> {
        self.fixed_list_capacity(ty)
    }

    /// Return the semantic capacity of a bounded byte list, or `None` for another type.
    /// Byte lists use the ordinary growable `list<b8>` carrier: callers enforce this
    /// type-level fact at conversion and append sites. A bounded byte-list capacity must be
    /// a literal that fits the C list length carrier; unresolved or oversized bounds decline.
    pub(crate) fn bounded_byte_capacity(&self, ty: TypeId) -> Result<Option<i64>, CodegenError> {
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.bounded_byte_capacity(*inner),
            Type::BoundedBytes { capacity } => {
                let radix_types::IndexExpr::Literal(capacity) = self.types.get_index(*capacity)
                else {
                    return Err(not_yet("bounded byte list with a capacity not known here"));
                };
                let capacity = i64::try_from(*capacity).map_err(|_| {
                    // target: C list capacities are i64
                    impossible("bounded byte list capacity outside the C list range")
                })?;
                Ok(Some(capacity))
            }
            _ => Ok(None),
        }
    }

    /// Test for a bounded array type after peeling aliases, without requiring a known capacity.
    /// These array values use fixed runtime storage; bounded byte list uses the ordinary growable
    /// byte-list carrier and is deliberately not classified as fixed here.
    pub(crate) fn is_fixed_list_type(&self, ty: radix_types::TypeId) -> bool {
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            radix_types::Type::Alias(_, inner) => self.is_fixed_list_type(*inner),
            radix_types::Type::BoundedArray { .. } => true,
            _ => false,
        }
    }

    /// Decide whether literal construction must preserve fixed bounded-array storage.
    /// An active unbounded ascription overrides the expression's bounded-array type. A missing
    /// expression type yields false here; construction separately requires a resolved list type.
    fn is_fixed(&self, expr: &HirExpression) -> bool {
        !self.unbounded_literals && expr.ty.is_some_and(|ty| self.is_fixed_list_type(ty))
    }

    /// Attach the list class to generated text and register its storage declarations.
    /// This does not mark effects; callers preserve their operands' effects or mark a loop.
    fn list_operand(&mut self, text: String, elem: Elem) -> Operand {
        self.need_class(Ty::List(elem));
        Operand::new(text, Value::List(elem))
    }

    /// Emit a fresh empty list object of the expression's resolved list type.
    /// Growable lists start without an item buffer; fixed bounded arrays reserve and zero their
    /// literal capacity. Bounded octeti remains a growable byte-list carrier with a type-level
    /// append check. Allocation failures trap at runtime.
    ///
    /// # Errors
    /// Rejects missing/non-list or unsupported types, unavailable element spellings, and bounded
    /// capacities that are not known here.
    pub(crate) fn empty_list(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let elem = self.list_elem(expr)?;
        let static_body = self.current_is_static_body();
        self.support.need(Helper::List(
            elem,
            if static_body {
                ListOp::Struct
            } else {
                ListOp::New
            },
        ));
        let suffix = self.elem_suffix(elem)?;
        let text = if self.is_fixed(expr) {
            let capacity = expr.ty.and_then(|ty| self.list_capacity(ty));
            let Some(capacity) = capacity else {
                return Err(not_yet("bounded list with a capacity not known here"));
            };
            if static_body {
                let (slot, storage) = self.alloc_static_stack_list(
                    elem,
                    capacity,
                    "escaping bounded list construction in an arena-elided static function",
                )?;
                format!(
                    "faber_list_{suffix}_init_fixed(&{slot}, {storage}, INT64_C({capacity}), 0, NULL)"
                )
            } else {
                format!("faber_list_{suffix}_new_fixed(faber_a, {capacity})")
            }
        } else if static_body {
            return Err(not_yet(
                "unbounded empty list construction in an arena-elided static function",
            ));
        } else {
            format!("faber_list_{suffix}_new(faber_a, 0)")
        };
        Ok(self.list_operand(text, elem))
    }

    /// Decode an interned hex byte-buffer payload into a fresh growable `b8` list expression.
    /// The symbol must resolve in this emitter's name catalog. Semantic analysis should already
    /// have validated the payload. Empty payloads allocate only the list object. Nonempty
    /// payloads copy the decoded bytes through a C compound array; both record allocation support.
    ///
    /// # Errors
    /// Decode failure returns a `CodegenError` with the validation detail rather than panicking;
    /// this error does not use the unsupported-issue form.
    pub(crate) fn bytes_literal(&mut self, symbol: Symbol) -> Result<Operand, CodegenError> {
        let elem = Elem::Bits(BitsWidth::B8);
        let raw = self.names.resolve_symbol(symbol);
        let bytes = decode_hex_bytes(raw).map_err(|err| CodegenError {
            message: format!("byte-buffer literal failed codegen validation: {err:?}"),
            args: Vec::new(),
        })?;
        let static_body = self.current_is_static_body();
        if bytes.is_empty() {
            if static_body {
                let (slot, storage) = self.alloc_static_stack_list(
                    elem,
                    0,
                    "escaping byte-buffer literal in an arena-elided static function",
                )?;
                self.support.need(Helper::List(elem, ListOp::Struct));
                return Ok(self.list_operand(
                    format!("faber_list_b8_init_fixed(&{slot}, {storage}, 0, 0, NULL)"),
                    elem,
                ));
            }
            self.support.need(Helper::List(elem, ListOp::New));
            return Ok(self.list_operand("faber_list_b8_new(faber_a, 0)".to_owned(), elem));
        }
        let mut items = String::new();
        for (index, byte) in bytes.iter().enumerate() {
            if index > 0 {
                items.push_str(", ");
            }
            write!(items, "0x{byte:02x}").ok();
        }
        if static_body {
            let count = u64::try_from(bytes.len())
                .map_err(|_| impossible("byte literal length exceeds u64"))?;
            let (slot, storage) = self.alloc_static_stack_list(
                elem,
                count,
                "escaping byte-buffer literal in an arena-elided static function",
            )?;
            self.support.need(Helper::List(elem, ListOp::Struct));
            return Ok(self.list_operand(
                format!(
                    "faber_list_b8_init_fixed(&{slot}, {storage}, INT64_C({count}), INT64_C({count}), (uint8_t[]){{{items}}})"
                ),
                elem,
            ));
        }
        self.support.need(Helper::List(elem, ListOp::Of));
        let call = format!(
            "faber_list_b8_of(faber_a, {count}, (uint8_t[]){{{items}}})",
            count = bytes.len(),
        );
        Ok(self.list_operand(call, elem))
    }

    /// Emit a list literal, settling each element to the resolved list element class.
    /// Non-spread elements are sequenced before a single runtime copy when their effects require
    /// it. Empty literals use `empty_list`; any spread selects growable push-based construction.
    /// Otherwise a bounded array selects fixed storage, using its literal capacity when known
    /// and the element count when not. Bounded octeti keeps the ordinary growable byte-list
    /// carrier; the semantic checker validates literal lengths and append checks use its type.
    /// Analysis must ensure fixed-capacity literals do not exceed their declared size: the runtime
    /// constructor copies without checking that relation. Allocation alone does not set effects.
    ///
    /// # Errors
    /// Rejects missing/unsupported list types, inferred elements, incompatible element or spread
    /// classes, and element-emission/spelling failures.
    pub(crate) fn list_literal(
        &mut self,
        expr: &HirExpression,
        elements: &[HirArrayElement],
    ) -> Result<Operand, CodegenError> {
        let elem = self.list_elem(expr)?;
        self.list_literal_with_elem(expr, elements, elem, false)
    }

    /// Build a literal with the destination element representation supplied by an ascription.
    /// The literal node can carry its inferred `int` element type even when the enclosing
    /// ascription requires sized element stores.
    pub(crate) fn list_literal_with_elem(
        &mut self,
        expr: &HirExpression,
        elements: &[HirArrayElement],
        elem: Elem,
        force_growable: bool,
    ) -> Result<Operand, CodegenError> {
        let static_body = self.current_is_static_body();
        if elements.is_empty() {
            self.support.need(Helper::List(
                elem,
                if static_body {
                    ListOp::Struct
                } else {
                    ListOp::New
                },
            ));
            let suffix = self.elem_suffix(elem)?;
            let text = if !force_growable && self.is_fixed(expr) {
                let capacity = expr.ty.and_then(|ty| self.list_capacity(ty));
                let Some(capacity) = capacity else {
                    return Err(not_yet("bounded list with a capacity not known here"));
                };
                if static_body {
                    let (slot, storage) = self.alloc_static_stack_list(
                        elem,
                        capacity,
                        "escaping bounded list construction in an arena-elided static function",
                    )?;
                    format!(
                        "faber_list_{suffix}_init_fixed(&{slot}, {storage}, INT64_C({capacity}), 0, NULL)"
                    )
                } else {
                    format!("faber_list_{suffix}_new_fixed(faber_a, {capacity})")
                }
            } else if static_body {
                return Err(not_yet(
                    "unbounded empty list construction in an arena-elided static function",
                ));
            } else {
                format!("faber_list_{suffix}_new(faber_a, 0)")
            };
            return Ok(self.list_operand(text, elem));
        }
        if elements
            .iter()
            .any(|element| matches!(element, HirArrayElement::Spread(_)))
        {
            return self.list_spread_literal(elements, elem);
        }
        let mut operands = Vec::with_capacity(elements.len());
        for element in elements {
            let HirArrayElement::Expr(value) = element else {
                return Err(not_yet("spread or inferred list element"));
            };
            let operand = self.element(value, elem)?;
            operands.push(operand);
        }
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let items = operands
            .iter()
            .map(|operand| operand.text.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        self.support.need(Helper::List(
            elem,
            if static_body {
                ListOp::Struct
            } else {
                ListOp::Of
            },
        ));
        // A bounded literal reserves its declared capacity, not its
        // length: the spare cells hold typed zero and a later push may grow to
        // `N`. An inferred literal's capacity is its own length, and a list
        // with no capacity is the growable carrier.
        let capacity = if !force_growable && self.is_fixed(expr) {
            expr.ty.and_then(|ty| self.list_capacity(ty))
        } else {
            None
        };
        let suffix = self.elem_suffix(elem)?;
        let count = operands.len();
        let elem_ty = self.elem_c_type(elem)?;
        let call = if static_body {
            let stack_cap = match capacity {
                Some(cap) => cap,
                None if !force_growable && self.is_fixed(expr) => u64::try_from(count)
                    .map_err(|_| impossible("list literal length exceeds u64"))?,
                None => {
                    return Err(not_yet(
                        "unbounded list literal in an arena-elided static function",
                    ));
                }
            };
            let (slot, storage) = self.alloc_static_stack_list(
                elem,
                stack_cap,
                "escaping bounded list construction in an arena-elided static function",
            )?;
            format!(
                "faber_list_{suffix}_init_fixed(&{slot}, {storage}, INT64_C({stack_cap}), INT64_C({count}), ({elem_ty}[]){{{items}}})"
            )
        } else {
            match capacity {
                Some(capacity) => format!(
                    "faber_list_{suffix}_of_fixed_capacity(faber_a, {count}, ({elem_ty}[]){{{items}}}, {capacity})"
                ),
                None if !force_growable && self.is_fixed(expr) => format!(
                    "faber_list_{suffix}_of_fixed(faber_a, {count}, ({elem_ty}[]){{{items}}})"
                ),
                None => {
                    format!("faber_list_{suffix}_of(faber_a, {count}, ({elem_ty}[]){{{items}}})")
                }
            }
        };
        let operand = self.list_operand(wrap(&prelude, &call), elem);
        Ok(operand.with_effect(effect))
    }

    /// Build a growable list in a GNU statement expression when a spread makes its length dynamic.
    /// Push statements preserve source order and the result is marked effectful. A spread must
    /// have exactly the destination list's element class; inferred elements and non-list or
    /// differently typed spreads return a named rejection. No bounded capacity is preserved.
    fn list_spread_literal(
        &mut self,
        elements: &[HirArrayElement],
        elem: Elem,
    ) -> Result<Operand, CodegenError> {
        if matches!(elem, Elem::Tensor(_)) {
            return Err(not_yet("spread construction of a list of tensors"));
        }
        let suffix = self.elem_suffix(elem)?;
        self.support.need(Helper::List(elem, ListOp::New));
        self.support.need(Helper::List(elem, ListOp::Push));
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body =
            format!("faber_list_{suffix} *{target} = faber_list_{suffix}_new(faber_a, 0); ");
        for element in elements {
            match element {
                HirArrayElement::Expr(value) => {
                    let item = self.element(value, elem)?;
                    write!(
                        body,
                        "faber_list_{suffix}_push(faber_a, {target}, {}); ",
                        item.text
                    )
                    .ok();
                }
                HirArrayElement::Spread(value) => {
                    let list = self.expr(value)?;
                    let Value::List(inner) = list.value else {
                        return Err(not_yet("spread of a value that is not a list"));
                    };
                    if inner != elem {
                        return Err(unsupported("spread of a list of another element class"));
                    }
                    write!(
                        body,
                        "faber_list_{suffix}_push_all(faber_a, {target}, {}); ",
                        list.text
                    )
                    .ok();
                }
                HirArrayElement::Infer(_) => {
                    return Err(not_yet("spread or inferred list element"));
                }
            }
        }
        let text = format!("(__extension__ ({{ {body}{target}; }}))");
        Ok(self.list_operand(text, elem).with_effect(true))
    }

    /// Emit one collection element, key, or value with the required storage conversion.
    /// Exact integers pass through `fit`; sized, modular, and raw-bits classes use `settle`
    /// so a missing explicit store cannot silently truncate a checked value. Returns the
    /// matching read-form `Operand`, which may be wider than the physical cell (`u64` reads as
    /// exact, for example). Read-form equality is not a complete store proof: width-specific
    /// validation comes from `fit`/`settle` and any explicit store already present in HIR. Runtime
    /// range failures remain in generated checks; this routine does not execute them.
    ///
    /// # Errors
    /// Propagates expression/store-conversion failures and rejects a remaining read-form mismatch.
    pub(crate) fn element(
        &mut self,
        value: &HirExpression,
        elem: Elem,
    ) -> Result<Operand, CodegenError> {
        let operand = self.expr(value)?;
        let operand = match elem {
            Elem::Int => self.store_value(operand, Ty::Int)?,
            Elem::BigInt => self.store_value(operand, Ty::BigInt)?,
            // A sized element keeps the sized store rule: the typechecker's
            // element store (an `Element` site) already checked the range, and
            // an exact value that arrives with no store node narrows through
            // the fit check, never a truncation.
            Elem::Sized(width) => self.store_value(operand, Ty::Sized(width))?,
            // A modular word reduces modulo 2^W at the element store, exactly
            // as a scalar store does; a value that already carries the class
            // is left alone.
            Elem::Modular(width) => self.store_value(operand, Ty::Modular(width))?,
            Elem::Saturating(width) => self.settle(operand, Ty::Saturating(width))?,
            // Optional integer elements store the optional struct, wrapping plain
            // payloads and preserving already-optional values.
            Elem::OptionalInt => self.store_value(operand, Ty::Opt(Inner::Int))?,
            // Optional genus cells use the same nullable pointer representation as
            // ordinary genus cells; retain NULL for none and the pointer for presence.
            Elem::Class(def_id) => match operand.value {
                Value::None => {
                    let none = self.none_of(Ty::Opt(Inner::Class(def_id)))?;
                    Operand::new(none.text, Value::Class(def_id)).with_effect(operand.effect)
                }
                Value::Class(actual) | Value::Opt(Inner::Class(actual)) if actual == def_id => {
                    Operand::new(operand.text, Value::Class(def_id)).with_effect(operand.effect)
                }
                _ => operand,
            },
            // Decimal cells are rounded to their stored scale-eight representation
            // at the element boundary, just like scalar `d64` stores.
            Elem::Decimal => self.store(
                operand,
                Ty::Decimal,
                &HirStoreSite {
                    kind: HirStoreKind::Element,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                },
            )?,
            // A raw-bits literal may still be exact; settle it into the
            // unsigned carrier at its declared width before the list store.
            Elem::Bits(width) => self.store_value(operand, Ty::Bits(width))?,
            // The list cell is a by-value handle that shares the source
            // tensor's storage, so the store takes its own reference. A read
            // returns a handle without retaining.
            Elem::Tensor(element) => {
                let retain = format!(
                    "faber_tensor_{}_retain({})",
                    element.family().marker(),
                    operand.text
                );
                Operand::new(retain, operand.value).with_effect(operand.effect)
            }
            _ => operand,
        };
        if operand.value != Value::from(elem.ty()) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(operand)
    }

    /// Emit bracket access for a list, delegating text access to `text_index`.
    /// Lists require an integer read-form index. The generated list helper traps for a negative
    /// or out-of-bounds index rather than returning an optional. Receiver and index effects are
    /// sequenced by `list_at_operands`.
    ///
    /// # Errors
    /// Rejects unsupported base/index classes; operand, text-index, and spelling errors propagate.
    pub(crate) fn list_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let list = self.expr(base)?;
        if list.value == Value::Text {
            if matches!(index.kind, HirExpressionKind::Range { .. }) {
                return self.text_window(list, index);
            }
            return self.text_index(list, index);
        }
        let Value::List(elem) = list.value else {
            return Err(not_yet("index access on a value that is not a list"));
        };
        if matches!(index.kind, HirExpressionKind::Range { .. }) {
            if matches!(elem, Elem::Tensor(_)) {
                return Err(not_yet("list window on a list of tensors"));
            }
            return self.list_window(list, elem, index);
        }
        let position = self.expr(index)?;
        if !matches!(position.value, Value::Int | Value::Exact) {
            return Err(unsupported("list index that is not an integer"));
        }
        self.list_at_operands(list, position, elem)
    }

    /// Emit a trapping element read from already-lowered list and position operands.
    /// The caller must provide a list of `elem` and an integer index; this function does not
    /// recheck those classes. Their text is not yet evaluated: `sequence` binds it when needed
    /// to preserve order. Returns the element's read form with both input effect flags carried.
    /// Pure ordinary-integer reads may join narrow arithmetic; effectful inputs never do because
    /// an arithmetic overflow fallback re-evaluates the expression.
    ///
    /// # Errors
    /// Propagates temporary-binding or element-family spelling errors.
    pub(crate) fn list_at_operands(
        &mut self,
        list: Operand,
        position: Operand,
        elem: Elem,
    ) -> Result<Operand, CodegenError> {
        let effect = list.effect || position.effect;
        let mut operands = [list, position];
        let prelude = self.sequence(&mut operands)?;
        let [list, position] = operands;
        self.support.need(Helper::List(elem, ListOp::At));
        let call = format!(
            "faber_list_{}_at({}, {})",
            self.elem_suffix(elem)?,
            list.text,
            position.text
        );
        let call = if matches!(elem, Elem::Sized(width) | Elem::Modular(width) | Elem::Saturating(width) if width != IntWidth::U64)
        {
            format!("((int64_t){call})")
        } else {
            call
        };
        let text = wrap(&prelude, &call);
        // A boolean element is a truth operand and carries its parentheses.
        let text = if elem == Elem::Bool {
            format!("({text})")
        } else {
            text
        };
        let mut operand = Operand::new(text.clone(), Value::from(elem.ty())).with_effect(effect);
        // Constant-index integer reads can join exact arithmetic without putting
        // dynamic list lookup into the checked native hot path. The lookup itself
        // remains checked regardless of this arithmetic hint.
        if elem == Elem::Int && !effect && position.constant.is_some() {
            operand.narrow = Some(Narrow::leaf(&text));
        }
        Ok(operand)
    }

    /// Emit the list window `xs[start ‥ end]` / `xs[start … end]` with an
    /// optional step as a fresh growable list. Without a step the header's
    /// slicing helper carries the bounds policy itself: negative bounds trap
    /// and the upper bound clamps to the length. A stepped window copies
    /// admitted positions in a loop, one element at a time; a step that cannot
    /// advance yields an empty list rather than a hang. The window is a copy:
    /// the source list is read, never aliased.
    ///
    /// # Errors
    /// Rejects a step or bound that is not an integer; propagates sequencing
    /// and element errors.
    pub(crate) fn list_window(
        &mut self,
        list: Operand,
        elem: Elem,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
        else {
            return Err(not_yet("list window with a non-interval index"));
        };
        let from = self.expr(start)?;
        let to = self.expr(end)?;
        if !matches!(from.value, Value::Int | Value::Exact)
            || !matches!(to.value, Value::Int | Value::Exact)
        {
            return Err(unsupported("list window bound that is not an integer"));
        }
        let stride = match step {
            Some(expr) => {
                let operand = self.expr(expr)?;
                if !matches!(operand.value, Value::Int | Value::Exact) {
                    return Err(unsupported("list window step that is not an integer"));
                }
                Some(operand)
            }
            None => None,
        };
        self.support.need(Helper::List(elem, ListOp::New));
        let suffix = self.elem_suffix(elem)?;
        let c_type = self.elem_list_c_pointer(elem)?;
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        let mut operands = match stride {
            Some(operand) => vec![list, from, to, operand],
            None => vec![list, from, to],
        };
        let prelude = self.sequence(&mut operands)?;
        let [list, from, to] = [
            operands[0].text.clone(),
            operands[1].text.clone(),
            operands[2].text.clone(),
        ];
        let stride = operands.get(3).map(|operand| operand.text.clone());
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        // The runner checks the window where the index is evaluated: negative
        // bounds are the non-negative-index failure, and a window not fully
        // inside `0‥len` traps with the runner's outside-window words. No
        // clamp: `to` past the length ends the run instead of shrinking.
        let bound_guard = |from_cell: &str, end_cell: &str, len_cell: &str| {
            let guard_end = if inclusive {
                format!("({end_cell}) + 1")
            } else {
                end_cell.to_owned()
            };
            let overflow_guard = if inclusive {
                format!(
                    "if ({end_cell} == INT64_MAX) {{ faber_trap(\"list range outside bounds\"); }} "
                )
            } else {
                String::new()
            };
            let guard = format!(
                "if ({from_cell} < 0 || {end_cell} < 0) {{ \
                faber_trap(\"expected non-negative integer index\"); }} \
                if (!({from_cell} <= {guard_end} && {guard_end} <= {len_cell})) {{ \
                char faber_reason[128]; (void)snprintf(faber_reason, sizeof faber_reason, \
                \"list range %\" PRId64 \"‥%\" PRId64 \" outside 0‥%\" PRId64, \
                {from_cell}, {guard_end}, {len_cell}); faber_trap(faber_reason); }} "
            );
            format!("{overflow_guard}{guard}")
        };
        let text = match stride {
            None => {
                // The inclusive end address is one past the included index;
                // the guard admits only the windows the runner admits.
                let start_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let end_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let len_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let guard = bound_guard(&start_cell, &end_cell, &len_cell);
                let comparison = if inclusive { "<=" } else { "<" };
                format!(
                    "(__extension__ ({{ {prelude}\
                    int64_t {start_cell} = (int64_t)({from}); \
                    int64_t {end_cell} = (int64_t)({to}); int64_t {len_cell} = ({list})->len; \
                    {guard}\
                    {c_type} {slot} = faber_list_{suffix}_new(faber_a, 0); \
                    for (int64_t faber_i = {start_cell}; faber_i {comparison} {end_cell}; faber_i++) {{ \
                        faber_list_{suffix}_push(faber_a, {slot}, faber_list_{suffix}_at({list}, faber_i)); \
                    }} {slot}; }}))"
                )
            }
            Some(stride) => {
                // The r-temp number stays reserved so the names after it do not shift.
                self.temps += 1;
                let cursor = format!("faber_w{}", self.temps);
                self.temps += 1;
                let step_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let from_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let to_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let len_cell = format!("faber_w{}", self.temps);
                self.temps += 1;
                let comparison = if inclusive { "<=" } else { "<" };
                let guard = bound_guard(&from_cell, &to_cell, &len_cell);
                format!(
                    "(__extension__ ({{ {prelude}\
                    int64_t {from_cell} = (int64_t)({from}); int64_t {to_cell} = (int64_t)({to}); \
                    int64_t {step_cell} = (int64_t)({stride}); int64_t {len_cell} = ({list})->len; \
                    {guard}\
                    faber_list_{suffix} *{slot} = faber_list_{suffix}_new(faber_a, 0); \
                    if ({step_cell} > 0) {{ \
                        for (int64_t {cursor} = {from_cell}; {cursor} {comparison} {to_cell}; {cursor} += {step_cell}) {{ \
                            faber_list_{suffix}_push(faber_a, {slot}, faber_list_{suffix}_at({list}, {cursor})); \
                        }} \
                    }} \
                    {slot}; }}))"
                )
            }
        };
        Ok(Operand::new(text, Value::List(elem)).with_effect(true))
    }

    /// Emit the failable element read `apud(i)`: a guarded read that faults the
    /// channel with the MIR lowering's report text instead of trapping. The guard
    /// mirrors the trapping helper's own bounds, so the read helper never sees an
    /// index the runner would have reported; the route decides handler,
    /// propagation, or trap with the exact payload.
    ///
    /// # Errors
    /// Rejects a noninteger position; propagates sequencing and element errors.
    pub(crate) fn list_at_read(
        &mut self,
        list: Operand,
        elem: Elem,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let position = self.expr(index)?;
        if !matches!(position.value, Value::Int | Value::Exact) {
            return Err(unsupported("list position that is not an integer"));
        }
        let mut operands = [list, position];
        let prelude = self.sequence(&mut operands)?;
        let [list, position] = operands;
        let effect = list.effect || position.effect;
        let (list, position) = (list.text, position.text);
        self.support.need(Helper::List(elem, ListOp::At));
        let payload = self.text_literal(AT_OUT_OF_RANGE)?;
        let route = self.fault_route(&payload);
        let suffix = self.elem_suffix(elem)?;
        let c_type = self.elem_c_type(elem)?;
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        let call = format!("faber_list_{suffix}_at({list}, {position})");
        let text = format!(
            "(__extension__ ({{ {prelude}{c_type} {slot} = 0; \
            if (({position}) < 0 || ({position}) >= ({list})->len) {{ {route} }} \
            else {{ {slot} = {call}; }} {slot}; }}))"
        );
        // A statement body is only an expression through the extension wrapper,
        // even when the sequencing prelude is empty.
        Ok(Operand::new(text, Value::from(elem.ty())).with_effect(effect))
    }

    /// Emit the failable window reads: `sectio(lo, hi)` and `prima(n)` (as
    /// `0..n`). The guard admits only `0 <= lo <= hi <= len` and reports
    /// `slice_out_of_range lo hi len` / `take_out_of_range n len` — the bounds
    /// as data, the payload the MIR lowering builds — through the channel
    /// route, so the admitted window alone reaches the slicing helper.
    ///
    /// # Errors
    /// Rejects a noninteger bound; propagates sequencing and element errors.
    pub(crate) fn checked_list_window(
        &mut self,
        list: Operand,
        elem: Elem,
        first: &HirExpression,
        second: Option<&HirExpression>,
        op: MirCollectionOp,
    ) -> Result<Operand, CodegenError> {
        let lo = self.expr(first)?;
        if !matches!(lo.value, Value::Int | Value::Exact) {
            return Err(unsupported("list position that is not an integer"));
        }
        let hi = match second {
            Some(expr) => {
                let operand = self.expr(expr)?;
                if !matches!(operand.value, Value::Int | Value::Exact) {
                    return Err(unsupported("list position that is not an integer"));
                }
                Some(operand)
            }
            None => None,
        };
        self.support.need(Helper::List(elem, ListOp::New));
        self.support.need(Helper::Join);
        self.support.need(Helper::IntText);
        let suffix = self.elem_suffix(elem)?;
        let c_type = self.elem_list_c_pointer(elem)?;
        let mut operands = match hi {
            Some(operand) => vec![list, lo, operand],
            None => vec![list, lo],
        };
        let prelude = self.sequence(&mut operands)?;
        let [list, lo] = [operands[0].text.clone(), operands[1].text.clone()];
        let hi = operands.get(2).map(|operand| operand.text.clone());
        // The bounds are single cells: the guard and the payload read the same
        // values, and the payload prints them exactly as the runner reports.
        let start = format!("faber_w{}", self.temps);
        self.temps += 1;
        let len = format!("faber_w{}", self.temps);
        self.temps += 1;
        let end_decl = match &hi {
            Some(bound) => {
                let end = format!("faber_w{}", self.temps);
                self.temps += 1;
                format!("int64_t {end} = (int64_t)({bound}); ")
            }
            None => String::new(),
        };
        let end = match &hi {
            Some(_) => format!("faber_w{}", self.temps - 1),
            None => String::new(),
        };
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        let guard = match &hi {
            Some(_) => format!("!({start} >= 0 && {start} <= {end} && {end} <= {len})"),
            None => format!("!({start} >= 0 && {start} <= {len})"),
        };
        let opening = self.text_literal(if op == MirCollectionOp::Slice {
            "slice_out_of_range "
        } else if op == MirCollectionOp::Take {
            "take_out_of_range "
        } else if op == MirCollectionOp::TakeLast {
            "take_last_out_of_range "
        } else {
            "drop_out_of_range "
        })?;
        let space = self.text_literal(" ")?;
        let mut pieces = vec![opening, format!("faber_int_text(faber_a, {start})")];
        if hi.is_some() {
            pieces.push(space.clone());
            pieces.push(format!("faber_int_text(faber_a, {end})"));
        }
        pieces.push(space);
        pieces.push(format!("faber_int_text(faber_a, {len})"));
        let payload = format!(
            "faber_join(faber_a, {}, {})",
            pieces.len(),
            pieces.join(", ")
        );
        let route = self.fault_route(&payload);
        let read = if op == MirCollectionOp::Slice {
            format!("faber_list_{suffix}_slice(faber_a, {list}, {start}, {end})")
        } else if op == MirCollectionOp::Take {
            format!("faber_list_{suffix}_slice(faber_a, {list}, 0, {start})")
        } else if op == MirCollectionOp::TakeLast {
            format!("faber_list_{suffix}_slice(faber_a, {list}, {len} - {start}, {len})")
        } else {
            format!("faber_list_{suffix}_slice(faber_a, {list}, {start}, {len})")
        };
        let text = format!(
            "(__extension__ ({{ {prelude}int64_t {start} = (int64_t)({}); \
            int64_t {len} = ({list})->len; {end_decl}{c_type} {slot} = 0; \
            if ({guard}) {{ {route} }} else {{ {slot} = {read}; }} {slot}; }}))",
            lo
        );
        Ok(Operand::new(text, Value::List(elem)).with_effect(true))
    }

    /// Emit an indexed list assignment as one semicolon-terminated statement.
    /// Requires a list, an integer index, and a value accepted by `element`. Generated bounds
    /// checks trap at runtime; the element store follows its class's rule.
    ///
    /// # Errors
    /// Rejects non-list bases, noninteger indices, and more than one effectful operand because
    /// this path does not sequence C call arguments. Operand/store/spelling errors propagate.
    pub(crate) fn list_write(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        value: &HirExpression,
    ) -> Result<String, CodegenError> {
        let list = self.expr(base)?;
        let Value::List(elem) = list.value else {
            return Err(not_yet("indexed assignment on a value that is not a list"));
        };
        let position = self.expr(index)?;
        if !matches!(position.value, Value::Int | Value::Exact) {
            return Err(unsupported("list index that is not an integer"));
        }
        let item = self.element(value, elem)?;
        // Which of the place and the value Faber evaluates first is not
        // pinned for this target yet; two sides with calls are rejected
        // rather than guessed.
        if [&list, &position, &item]
            .iter()
            .filter(|operand| operand.effect)
            .count()
            > 1
        {
            return Err(not_yet(
                "indexed assignment with calls on more than one side",
            ));
        }
        self.support.need(Helper::List(elem, ListOp::Set));
        Ok(format!(
            "faber_list_{}_set({}, {}, {});",
            self.elem_suffix(elem)?,
            list.text,
            position.text,
            item.text
        ))
    }

    /// Dispatch a list receiver method through the shared intrinsic catalog and C subset.
    /// The receiver needs a resolved list type and arguments must be positional, unspread, and
    /// unmarked. Genus lists permit only length, emptiness, and append. `result_ty` is the
    /// analyzed call-result type: higher-order mapping and reduction use it to choose output
    /// storage. Length and emptiness preserve receiver effects; append currently carries only
    /// receiver/argument effects, while in-place sort always marks mutation. No uniform mutation
    /// guarantee follows from the method's result being void. Helper requirements are recorded by
    /// the selected emission path.
    ///
    /// # Errors
    /// Rejects missing/unsupported receiver types, catalog misses, unsupported operations,
    /// argument forms/classes, and missing result facts required by higher-order operations.
    /// Errors from operand lowering, storage conversion, and helper spelling propagate.
    pub(crate) fn list_method(
        &mut self,
        result_ty: Option<radix_types::TypeId>,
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
        let list = self.expr(receiver)?;
        let Value::List(elem) = list.value else {
            return Err(not_yet("method call on a value that is not a list"));
        };
        if elem == Elem::Match
            && !matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(MirCollectionOp::Length | MirCollectionOp::IsEmpty)
            )
        {
            return Err(not_yet(
                "regex match list method outside length and emptiness",
            ));
        }
        if matches!(elem, Elem::Tensor(_))
            && !matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(MirCollectionOp::Length | MirCollectionOp::IsEmpty)
            )
        {
            return Err(not_yet("list method outside tensor-element storage"));
        }
        if matches!(elem, Elem::Class(_))
            && !matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(
                    MirCollectionOp::Length | MirCollectionOp::IsEmpty | MirCollectionOp::Append
                ) | IntrinsicMirKind::HigherOrderSortBy
                    | IntrinsicMirKind::HigherOrderReduce
            )
            && !(matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(MirCollectionOp::Index)
            ) && entry.return_kind == IntrinsicReturnKind::OptionInner)
        {
            return Err(not_yet("list method outside genus-list storage"));
        }
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked argument"));
        }
        // The failable reads (`apud`, `sectio`, `prima`) fault the channel with
        // the MIR lowering's payload instead of trapping, so a handler or a
        // `⊥` default takes the failure exactly as the runner reports it.
        if entry.failable && entry.faber_name == "apud" && args.len() == 1 {
            return self.list_at_read(list, elem, &args[0].expr);
        }
        if entry.failable && entry.faber_name == "sectio" && args.len() == 2 {
            return self.checked_list_window(
                list,
                elem,
                &args[0].expr,
                Some(&args[1].expr),
                MirCollectionOp::Slice,
            );
        }
        if entry.failable
            && matches!(entry.faber_name, "prima" | "ultima" | "omissa")
            && args.len() == 1
        {
            let op = if entry.faber_name == "prima" {
                MirCollectionOp::Take
            } else if entry.faber_name == "ultima" {
                MirCollectionOp::TakeLast
            } else {
                MirCollectionOp::DropFirst
            };
            return self.checked_list_window(list, elem, &args[0].expr, None, op);
        }
        match entry.mir_kind {
            IntrinsicMirKind::HigherOrderSortBy if entry.faber_name == "ordina" => {
                let [arg] = args else {
                    return Err(unsupported("keyed in-place sort without one key function"));
                };
                self.list_sort_by(list, elem, &arg.expr)
            }
            IntrinsicMirKind::HigherOrderAll
            | IntrinsicMirKind::HigherOrderAny
            | IntrinsicMirKind::HigherOrderFind
            | IntrinsicMirKind::HigherOrderPosition
            | IntrinsicMirKind::HigherOrderFilter
            | IntrinsicMirKind::HigherOrderMap
            | IntrinsicMirKind::HigherOrderReduce
            | IntrinsicMirKind::HigherOrderScan => {
                self.list_higher_order(list, elem, entry.mir_kind, result_ty, args)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Length) => {
                let text = format!("({})->len", list.text);
                // A pure length read can participate in the checked 64-bit arithmetic fast path;
                // an effectful receiver must not be evaluated again by an overflow fallback.
                let narrow = (!list.effect).then(|| crate::expr::Narrow::leaf(&text));
                let mut operand = Operand::new(text, Value::Int).with_effect(list.effect);
                operand.narrow = narrow;
                Ok(operand)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::IsEmpty) => Ok(Operand::new(
                format!("(({})->len == 0)", list.text),
                Value::Truth,
            )
            .with_effect(list.effect)),
            IntrinsicMirKind::ListExtend => {
                let [arg] = args else {
                    return Err(unsupported("list extend without one list"));
                };
                let source = self.expr(&arg.expr)?;
                let Value::List(source_elem) = source.value else {
                    return Err(unsupported("list extend source that is not a list"));
                };
                if source_elem != elem {
                    return Err(unsupported("list extend with mismatched element classes"));
                }
                let mut operands = [list, source];
                let prelude = self.sequence(&mut operands)?;
                let [list, source] = operands;
                let suffix = self.elem_suffix(elem)?;
                let fixed_receiver = self.is_fixed(receiver);
                let call = if fixed_receiver {
                    self.support.need(Helper::List(elem, ListOp::Set));
                    format!(
                        "faber_list_{suffix}_push_all_fixed({}, {})",
                        list.text, source.text
                    )
                } else {
                    self.support.need(Helper::List(elem, ListOp::Push));
                    format!(
                        "faber_list_{suffix}_push_all(faber_a, {}, {})",
                        list.text, source.text
                    )
                };
                Ok(Operand::new(wrap(&prelude, &call), Value::Void).with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Append) => {
                let [arg] = args else {
                    return Err(unsupported("list append without one value"));
                };
                let item = self.element(&arg.expr, elem)?;
                let effect = list.effect || item.effect;
                let mut operands = [list, item];
                let mut prelude = self.sequence(&mut operands)?;
                let [mut list, item] = operands;
                let suffix = self.elem_suffix(elem)?;
                let fixed_receiver = self.is_fixed(receiver);
                let call = if let Some(capacity) = self.bounded_byte_capacity(receiver_ty)? {
                    prelude.push_str(&self.bind(&mut list)?);
                    let push = if self.current_takes_arena() {
                        self.support.need(Helper::List(elem, ListOp::Push));
                        format!(
                            "faber_list_{suffix}_push(faber_a, {}, {})",
                            list.text, item.text
                        )
                    } else {
                        self.support.need(Helper::List(elem, ListOp::Set));
                        format!(
                            "faber_list_{suffix}_push_fixed({}, {})",
                            list.text, item.text
                        )
                    };
                    format!(
                        "(__extension__ ({{ if (({})->len >= {capacity}) \
                         faber_trap(\"bounded collection push at capacity\"); {push}; }}))",
                        list.text
                    )
                } else if fixed_receiver {
                    self.support.need(Helper::List(elem, ListOp::Set));
                    format!(
                        "faber_list_{suffix}_push_fixed({}, {})",
                        list.text, item.text
                    )
                } else {
                    self.support.need(Helper::List(elem, ListOp::Push));
                    format!(
                        "faber_list_{suffix}_push(faber_a, {}, {})",
                        list.text, item.text
                    )
                };
                Ok(Operand::new(wrap(&prelude, &call), Value::Void).with_effect(effect))
            }
            IntrinsicMirKind::Collection(op) => self.list_query(list, elem, op, entry, args),
            // `ordina`: the in-place counterpart of `ordinata` (`Sort`), which
            // the catalog marks codegen-only (it has no MIR kind).
            _ if name == "ordina" && args.is_empty() => {
                if elem == Elem::OptionalInt {
                    return Err(not_yet("sorting a list of optionals"));
                }
                self.support.need(Helper::List(elem, ListOp::At));
                Ok(Operand::new(
                    format!("faber_list_{}_sort({})", self.elem_suffix(elem)?, list.text),
                    Value::Void,
                )
                .with_effect(true))
            }
            _ => Err(not_yet("list method outside the subset")),
        }
    }

    /// Emit a stable in-place keyed sort for a one-argument integer or text selector.
    /// The selector is evaluated once per source element; cached keys move with their elements.
    /// Strict comparison keeps equal keys in source order in ascending order.
    ///
    /// # Errors
    /// Rejects a non-function selector, unsupported key type, or a selector with the wrong arity.
    fn list_sort_by(
        &mut self,
        list: Operand,
        elem: Elem,
        selector: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let function = self.expr(selector)?;
        let Value::Func(function_type) = function.value else {
            return Err(unsupported(
                "keyed in-place sort selector that is not a function",
            ));
        };
        let radix_types::Type::Func(signature) = self.types.get(TypeId(function_type)) else {
            return Err(unsupported(
                "keyed in-place sort selector without a signature",
            ));
        };
        if signature.params.len() != 1 {
            return Err(unsupported(
                "keyed in-place sort selector with the wrong arity",
            ));
        }
        let key_class = classify(self.type_view(), signature.ret)?;
        let key_elem = match key_class {
            Ty::Int => Elem::Int,
            Ty::Text => Elem::Text,
            _ => {
                return Err(not_yet(
                    "keyed sort key outside the integer and text subset",
                ));
            }
        };
        self.support.need(Helper::Arena);
        self.support.need(Helper::List(elem, ListOp::At));
        self.support.need(Helper::List(key_elem, ListOp::New));

        let list_text = list.text;
        let list_ptr = self.elem_list_c_pointer(elem)?;
        let item_type = self.elem_c_type(elem)?;
        let key_ptr = self.elem_list_c_pointer(key_elem)?;
        let key_type = self.elem_c_type(key_elem)?;
        let mut temp = || {
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            name
        };
        let source_name = temp();
        let keys_name = temp();
        let index_name = temp();
        let item_name = temp();
        let key_value_name = temp();
        let insertion_name = temp();
        let function_name = temp();
        let before = if key_elem == Elem::Text {
            format!("strcmp({key_value_name}, {keys_name}->items[{insertion_name} - 1]) < 0")
        } else {
            format!("{key_value_name} < {keys_name}->items[{insertion_name} - 1]")
        };
        let call = self.indirect_call(
            function_type,
            &function_name,
            std::slice::from_ref(&item_name),
        )?;
        let text = format!(
            "(__extension__ ({{ {list_ptr} {source_name} = ({list_text}); faber_fn {function_name} = {}; \\
             {key_ptr} {keys_name} = faber_list_{}_new(faber_a, {source_name}->len); \\
             for (int64_t {index_name} = 0; {index_name} < {source_name}->len; {index_name}++) {{ \\
             {item_type} {item_name} = {source_name}->items[{index_name}]; \\
             {key_type} {key_value_name} = {call}; \\
             int64_t {insertion_name} = {index_name}; \\
             while ({insertion_name} > 0 && {before}) {{ \\
             {source_name}->items[{insertion_name}] = {source_name}->items[{insertion_name} - 1]; \\
             {keys_name}->items[{insertion_name}] = {keys_name}->items[{insertion_name} - 1]; \\
             {insertion_name}--; }} \\
             {source_name}->items[{insertion_name}] = {item_name}; \\
             {keys_name}->items[{insertion_name}] = {key_value_name}; }} \\
             {keys_name}->len = {source_name}->len; (void){keys_name}; }}))",
            function.text,
            self.elem_suffix(key_elem)?,
        );
        Ok(Operand::new(text, Value::Void).with_effect(true))
    }

    /// Emit a higher-order list intrinsic as a GNU statement-expression loop.
    /// Requires a function-value operand with a `Type::Func` signature in this emitter's table;
    /// closure capture restrictions are enforced by function-value emission elsewhere. Predicate
    /// and mapper signatures need one parameter; reducers need two and an initial accumulator.
    /// Semantic analysis must supply compatible parameter/result types: this checks counts and
    /// output classes, not full callback assignability. Missing required result classes reject.
    ///
    /// The source list is held once. `all`/`any`/`find` short-circuit (empty results are
    /// true/false/none); `find` preserves optional list elements instead of wrapping them again.
    /// Filter/map return fresh growable lists. Reduce starts with the supplied accumulator even on
    /// an empty list; cumulate returns each updated accumulator, excluding the initial value.
    /// Reducer initialization is settled to the accumulator class before the loop. Callback results
    /// are assigned directly to C cells; this routine does not insert a per-call `element` store.
    /// Calls include the hidden arena when active, and every result is marked effectful.
    fn list_higher_order(
        &mut self,
        list: Operand,
        elem: Elem,
        op: IntrinsicMirKind,
        result_ty: Option<radix_types::TypeId>,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let list_text = list.text;
        let suffix = self.elem_suffix(elem)?;
        let list_ptr = self.elem_list_c_pointer(elem)?;
        let source = self.elem_c_type(elem)?;
        if args.is_empty() || args.len() > 2 {
            return Err(unsupported("higher-order list method with the wrong arity"));
        }
        for arg in args {
            if arg.name.is_some() || arg.spread || arg.marker.is_some() {
                return Err(not_yet("named, spread, or marked argument"));
            }
        }
        let function = self.expr(&args[0].expr)?;
        let Value::Func(id) = function.value else {
            return Err(unsupported(
                "higher-order argument that is not a function value",
            ));
        };
        let params = match self.types.get(radix_types::TypeId(id)) {
            radix_types::Type::Func(sig) => sig.params.len(),
            _ => return Err(unsupported("higher-order argument without a signature")),
        };
        let call_result = result_ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?;
        self.support.need_ints();
        let (result_class, text) = match op {
            IntrinsicMirKind::HigherOrderPosition => {
                return Err(not_yet("list position on the C target"));
            }
            IntrinsicMirKind::HigherOrderAll | IntrinsicMirKind::HigherOrderAny => {
                if params != 1 {
                    return Err(unsupported("predicate that does not take one argument"));
                }
                let (init, set, negate) = if op == IntrinsicMirKind::HigherOrderAll {
                    ("true", "false", "!")
                } else {
                    ("false", "true", "")
                };
                let call = self.indirect_call(id, "faber_ho_f", &["faber_ho_e".to_owned()])?;
                let text = format!(
                    "(__extension__ ({{ bool faber_ho_r = {init}; {list_ptr} faber_ho_src = faber_ho_receiver; \
                     for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \
                     {source} faber_ho_e = (faber_ho_src)->items[faber_ho_i]; \
                     if ({negate}{call}) {{ faber_ho_r = {set}; break; }} }} faber_ho_r; }}))"
                );
                (Ty::Bool, text)
            }
            IntrinsicMirKind::HigherOrderFind => {
                if params != 1 || args.len() != 1 {
                    return Err(unsupported("predicate that does not take one argument"));
                }
                let result_inner = match call_result {
                    Some(Ty::Opt(inner)) if elem == Elem::OptionalInt && inner == Inner::Int => {
                        inner
                    }
                    Some(Ty::Opt(inner)) if Inner::from_ty(elem.ty()) == Some(inner) => inner,
                    _ => {
                        return Err(unsupported(
                            "find result without the element's optional class",
                        ));
                    }
                };
                let result_class = Ty::Opt(result_inner);
                let result_c_type = self.c_type(result_class)?;
                self.need_class(result_class);
                let initial = if elem == Elem::OptionalInt || result_inner.scalar_struct().is_some()
                {
                    format!("{result_c_type} faber_ho_result = {{0}};")
                } else {
                    format!("{result_c_type} faber_ho_result = NULL;")
                };
                let found = if elem == Elem::OptionalInt {
                    "faber_ho_e".to_owned()
                } else if let Some(optional_type) = result_inner.scalar_struct() {
                    format!("(({optional_type}){{true, faber_ho_e}})")
                } else {
                    "faber_ho_e".to_owned()
                };
                let call = self.indirect_call(id, "faber_ho_f", &["faber_ho_e".to_owned()])?;
                let text = format!(
                    "(__extension__ ({{ {list_ptr} faber_ho_src = faber_ho_receiver; {initial} \\\n                     for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \\\n                     {source} faber_ho_e = (faber_ho_src)->items[faber_ho_i]; \\\n                     if ({call}) {{ faber_ho_result = {found}; break; }} }} faber_ho_result; }}))"
                );
                (result_class, text)
            }
            IntrinsicMirKind::HigherOrderFilter => {
                if params != 1 {
                    return Err(unsupported("predicate that does not take one argument"));
                }
                let call = self.indirect_call(id, "faber_ho_f", &["faber_ho_e".to_owned()])?;
                self.support.need(Helper::List(elem, ListOp::New));
                self.support.need(Helper::List(elem, ListOp::Push));
                let text = format!(
                    "(__extension__ ({{ {list_ptr} faber_ho_src = faber_ho_receiver; {list_ptr} faber_ho_out = faber_list_{suffix}_new(faber_a, 0); \
                     for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \
                     {source} faber_ho_e = (faber_ho_src)->items[faber_ho_i]; \
                     if ({call}) {{ faber_list_{suffix}_push(faber_a, faber_ho_out, faber_ho_e); }} }} faber_ho_out; }}))"
                );
                (Ty::List(elem), text)
            }
            IntrinsicMirKind::HigherOrderMap => {
                if params != 1 {
                    return Err(unsupported("mapper that does not take one argument"));
                }
                let Some(Ty::List(mapped)) = call_result else {
                    return Err(unsupported("mapper result that is not a list"));
                };
                let mapped_suffix = self.elem_suffix(mapped)?;
                let mapped_ptr = self.elem_list_c_pointer(mapped)?;
                let mapped_source = self.elem_c_type(mapped)?;
                let call = self.indirect_call(
                    id,
                    "faber_ho_f",
                    &["(faber_ho_src)->items[faber_ho_i]".to_owned()],
                )?;
                self.support.need(Helper::List(mapped, ListOp::New));
                self.support.need(Helper::List(mapped, ListOp::Push));
                let text = format!(
                    "(__extension__ ({{ {list_ptr} faber_ho_src = faber_ho_receiver; {mapped_ptr} faber_ho_out = faber_list_{mapped_suffix}_new(faber_a, 0); \
                     for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \
                     {mapped_source} faber_ho_e = {call}; \
                     faber_list_{mapped_suffix}_push(faber_a, faber_ho_out, faber_ho_e); }} faber_ho_out; }}))"
                );
                (Ty::List(mapped), text)
            }
            IntrinsicMirKind::HigherOrderReduce | IntrinsicMirKind::HigherOrderScan => {
                if params != 2 || args.len() != 2 {
                    return Err(unsupported("reducer that does not take two arguments"));
                }
                let cumulate = op == IntrinsicMirKind::HigherOrderScan;
                // `reduce` yields the accumulator itself; `cumulate` yields a
                // new list of the running accumulator, so its result type is
                // `list<A>` and its accumulator element class is `A`.
                let (a_class, result_class) = match call_result {
                    Some(Ty::List(element)) if cumulate => (element.ty(), Ty::List(element)),
                    Some(class) if !cumulate => (class, class),
                    _ => return Err(unsupported("reduction result without a class")),
                };
                let a_source = self.c_type(a_class)?;
                let initial = self.expr(&args[1].expr)?;
                let accum = self.settle(initial, a_class)?;
                let call = self.indirect_call(
                    id,
                    "faber_ho_f",
                    &[
                        "faber_ho_acc".to_owned(),
                        "(faber_ho_src)->items[faber_ho_i]".to_owned(),
                    ],
                )?;
                let text = if cumulate {
                    let Ty::List(element) = result_class else {
                        return Err(unsupported("cumulate result that is not a list"));
                    };
                    let element_suffix = self.elem_suffix(element)?;
                    let element_ptr = self.elem_list_c_pointer(element)?;
                    self.support.need(Helper::List(element, ListOp::New));
                    self.support.need(Helper::List(element, ListOp::Push));
                    format!(
                        "(__extension__ ({{ {list_ptr} faber_ho_src = faber_ho_receiver; {a_source} faber_ho_acc = {}; {element_ptr} faber_ho_out = faber_list_{element_suffix}_new(faber_a, 0); \
                         for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \
                         faber_ho_acc = {call}; faber_list_{element_suffix}_push(faber_a, faber_ho_out, faber_ho_acc); }} faber_ho_out; }}))",
                        accum.text
                    )
                } else {
                    format!(
                        "(__extension__ ({{ {list_ptr} faber_ho_src = faber_ho_receiver; {a_source} faber_ho_acc = {}; \
                         for (int64_t faber_ho_i = 0; faber_ho_i < (faber_ho_src)->len; faber_ho_i++) {{ \
                         faber_ho_acc = {call}; }} faber_ho_acc; }}))",
                        accum.text
                    )
                };
                (result_class, text)
            }
            _ => return Err(not_yet("list method outside the subset")),
        };
        // Bind the receiver before its callback argument, then reuse both values in the loop.
        let text = format!(
            "(__extension__ ({{ {list_ptr} faber_ho_receiver = ({list_text}); faber_fn faber_ho_f = {}; {text}; }}))",
            function.text
        );
        self.need_class(result_class);
        Ok(Operand::new(text, Value::from(result_class)).with_effect(true))
    }

    /// Emit a stable keyed sort for an admitted scalar-key list body.
    ///
    /// The selector is queued as a regular non-capturing C helper, so its authored block is
    /// evaluated once per element. A stable merge orders cached keys with source indices;
    /// strict comparison leaves equal keys in their original order in either direction. This
    /// implementation admits signed integer, boolean and text keys with list/set sources,
    /// while rejecting unsupported source or key storage explicitly.
    ///
    /// # Errors
    /// Rejects missing selector facts, non-list sources, unsupported element/key classes, and
    /// selector bodies that the ordinary closure emitter cannot lower.
    pub(crate) fn sort_by_body(
        &mut self,
        direction: radix_hir::HirSortDirection,
        source: &HirExpression,
        binding: radix_hir::DefId,
        name: Symbol,
        body: &HirBlock,
    ) -> Result<Operand, CodegenError> {
        let source_type = source
            .ty
            .ok_or_else(|| unsupported("keyed sort source without a resolved type"))?;
        let element_type = sort_element_type(self.types, source_type)
            .ok_or_else(|| unsupported("keyed sort of a value that is not a list or set"))?;
        let (Ty::List(elem) | Ty::Set(elem)) = classify(self.type_view(), source_type)? else {
            return Err(unsupported(
                "keyed sort of a value that is not a list or set",
            ));
        };
        let key_type = sort_body_return_type(body)
            .ok_or_else(|| unsupported("keyed sort body without a resolved return"))?;
        let key_class = classify(self.type_view(), key_type)?;
        // Integer keys of any width compare by exact value in a signed 64-bit cell. Analysis can
        // narrow a key such as `x % 20011` to `u16`, so a sized key is as admissible as `int`.
        // `u64` does not fit that cell and stays refused.
        let key_is_text = match key_class {
            Ty::Int | Ty::Bool => false,
            Ty::Sized(width) | Ty::Modular(width) | Ty::Saturating(width)
                if width != crate::ty::IntWidth::U64 =>
            {
                false
            }
            Ty::Text => true,
            _ => {
                return Err(not_yet(
                    "keyed sort body key outside the integer, boolean and text subset",
                ));
            }
        };
        if matches!(elem, Elem::Nested(_)) {
            return Err(not_yet("keyed sort of a nested list"));
        }

        let param_type = classify(self.type_view(), element_type)?;
        let param = HirParam {
            def_id: binding,
            name,
            ty: element_type,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: body.span,
        };
        let callback_body = HirExpression {
            id: radix_hir::HirId(0),
            kind: HirExpressionKind::Block(body.clone()),
            ty: Some(key_type),
            span: body.span,
        };
        if self.has_closure_capture(std::slice::from_ref(&param), &callback_body) {
            return Err(not_yet("capturing closure"));
        }
        let ret = crate::ty::returns(self.type_view(), key_type)?
            .ok_or_else(|| unsupported("keyed sort key without a return class"))?;

        self.need_class(param_type);
        self.support.need(Helper::List(elem, ListOp::New));
        let selector_name = self
            .items_scope
            .claim(&format!("f_sort_key_{}", self.closure_seq));
        self.closure_seq += 1;
        self.closures.push(crate::closure::PendingClosure {
            name: selector_name.clone(),
            params: vec![param],
            param_types: vec![param_type],
            pointee: vec![false],
            ret: Some(ret),
            ret_ty: Some(key_type),
            body: callback_body,
            captures: Vec::new(),
            value_abi: false,
            is_static: false,
        });

        let list = self.expr(source)?;
        let list_text = list.text;
        let list_ptr = self.elem_list_c_pointer(elem)?;
        let arena = if self.arena { "faber_a, " } else { "" };
        let (key_c_type, key_family) = if key_is_text {
            ("faber_text", "text")
        } else {
            ("int64_t", "i64")
        };
        let mut temp = || {
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            name
        };
        let source_name = temp();
        let sorted_name = temp();
        let keys_name = temp();
        let order_name = temp();
        let index_name = temp();
        let descending = match direction {
            radix_hir::HirSortDirection::Ascending => "false",
            radix_hir::HirSortDirection::Descending => "true",
            radix_hir::HirSortDirection::Param(_) => {
                return Err(not_yet("parameterized sort direction"));
            }
        };
        // Each key is computed once, in source order. A stable merge over the cached keys then
        // yields the permutation, so the sort is O(n log n) and ties keep source order in either
        // direction. The key and permutation buffers are freed before the result is returned.
        let text = format!(
            "(__extension__ ({{ {list_ptr} {source_name} = ({list_text}); \
             {list_ptr} {sorted_name} = faber_list_{}_new(faber_a, {source_name}->len); \
             {key_c_type} *{keys_name} = faber_sort_keys({source_name}->len, sizeof *{keys_name}); \
             for (int64_t {index_name} = 0; {index_name} < {source_name}->len; {index_name}++) {{ \
             {keys_name}[{index_name}] = {selector_name}({arena}{source_name}->items[{index_name}]); }} \
             int64_t *{order_name} = faber_sort_order_{key_family}({keys_name}, {source_name}->len, {descending}); \
             for (int64_t {index_name} = 0; {index_name} < {source_name}->len; {index_name}++) {{ \
             {sorted_name}->items[{index_name}] = {source_name}->items[{order_name}[{index_name}]]; }} \
             {sorted_name}->len = {source_name}->len; \
             free({order_name}); free({keys_name}); {sorted_name}; }}))",
            self.elem_suffix(elem)?,
        );
        Ok(self.list_operand(text, elem).with_effect(true))
    }

    /// Emit a fresh sorted list from a list, set, or map projection.
    /// For maps, `keys` chooses keys rather than values; it has no effect on lists or sets.
    /// Descending order reverses an ascending copy. Runtime helpers order floats by total-order
    /// keys and text by UTF-8 byte order, which preserves code-point order for valid UTF-8.
    /// Records allocation support and carries the source's effect flag; neither sorting nor
    /// allocation happens during emission.
    ///
    /// # Errors
    /// Rejects genus elements or sources other than lists, sets, or maps; propagates source and
    /// helper-family spelling errors.
    pub(crate) fn sort_values(
        &mut self,
        direction: radix_hir::HirSortDirection,
        source: &HirExpression,
        keys: bool,
    ) -> Result<Operand, CodegenError> {
        let list = self.expr(source)?;
        // `sort … ex m` orders the map's values and `de m` its keys, as the
        // runner does; the side's list is materialized first.
        let (list_text, elem) = match list.value {
            Value::List(elem) | Value::Set(elem) => (list.text.clone(), elem),
            Value::Map(k, v) => {
                let (side, elem) = if keys { ("keys", k) } else { ("values", v) };
                self.support.need(Helper::List(elem, ListOp::New));
                (
                    format!(
                        "faber_map_{}_{side}(faber_a, {})",
                        self.map_suffix(k, v)?,
                        list.text
                    ),
                    elem,
                )
            }
            _ => return Err(unsupported("sort of a value that is not a list")),
        };
        if matches!(elem, Elem::Class(_)) {
            return Err(not_yet("sorting a list of genus"));
        }
        if matches!(elem, Elem::Nested(_)) {
            return Err(not_yet("sorting a nested list"));
        }
        if elem == Elem::OptionalInt {
            return Err(not_yet("sorting a list of optionals"));
        }
        self.support.need(Helper::List(elem, ListOp::New));
        let sorted = format!(
            "faber_list_{}_sorted(faber_a, {list_text})",
            self.elem_suffix(elem)?
        );
        let text = match direction {
            radix_hir::HirSortDirection::Param(_) => {
                return Err(not_yet("parameterized sort direction"));
            }
            radix_hir::HirSortDirection::Ascending => sorted,
            radix_hir::HirSortDirection::Descending => {
                format!(
                    "faber_list_{}_inverted(faber_a, {sorted})",
                    self.elem_suffix(elem)?
                )
            }
        };
        Ok(self.list_operand(text, elem).with_effect(list.effect))
    }

    /// Prepare supported list queries and select optional-read or transform emission.
    /// The intrinsic entry determines whether an index returns an optional. Only optional reads
    /// require an `Inner` representation; lack of one does not by itself reject sums or copies.
    /// Genus queries, unsupported argument shapes/classes, and unsupported operations reject.
    /// Arguments are sequenced after the receiver; removing an end or reversing in place is
    /// marked effectful even with pure inputs so sibling reads observe the mutation in order.
    fn list_query(
        &mut self,
        list: Operand,
        elem: Elem,
        op: MirCollectionOp,
        entry: &radix_intrinsics::MethodIntrinsic,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if matches!(elem, Elem::Class(_))
            && !(op == MirCollectionOp::Index
                && entry.return_kind == IntrinsicReturnKind::OptionInner)
        {
            return Err(not_yet("optional query on a list of genus"));
        }
        // A nested list carries only the family-template queries: an indexed
        // read. The order- and membership-based queries would call the
        // comparator helpers, which no nested family instantiates.
        if matches!(elem, Elem::Nested(_))
            && !(op == MirCollectionOp::Index
                && entry.return_kind != IntrinsicReturnKind::OptionInner)
        {
            return Err(not_yet("nested list method outside the subset"));
        }
        if elem == Elem::OptionalInt
            && !(op == MirCollectionOp::Index
                && entry.return_kind == IntrinsicReturnKind::OptionInner)
        {
            return Err(not_yet("list method outside the subset"));
        }
        // Only the optional reads (an end, an indexed element, a removed
        // end) need the element's optional form; a query that returns the
        // element class itself (a membership, a transform, a sum) never
        // forms one. Sized list reads remain outside the supported list subset.
        let optional_read = matches!(
            op,
            MirCollectionOp::First
                | MirCollectionOp::Last
                | MirCollectionOp::RemoveFirst
                | MirCollectionOp::RemoveLast
        ) || (op == MirCollectionOp::Index
            && entry.return_kind == IntrinsicReturnKind::OptionInner);
        let inner = optional_read
            .then(|| {
                if elem == Elem::OptionalInt {
                    Ok(Inner::Int)
                } else if matches!(elem.ty(), Ty::Sized(_)) {
                    Err(not_yet("list element without an optional form"))
                } else {
                    Inner::from_ty(elem.ty())
                        .ok_or_else(|| unsupported("list element without an optional form"))
                }
            })
            .transpose()?;
        // An element argument or an index argument, evaluated after the list.
        let mut operands = vec![list];
        match (op, args) {
            (MirCollectionOp::Contains | MirCollectionOp::AppendImmutable, [arg]) => {
                operands.push(self.element(&arg.expr, elem)?);
            }
            (
                MirCollectionOp::Index
                | MirCollectionOp::Take
                | MirCollectionOp::TakeLast
                | MirCollectionOp::DropFirst,
                [arg],
            ) => {
                let index = self.expr(&arg.expr)?;
                if !matches!(index.value, Value::Int | Value::Exact) {
                    return Err(unsupported("list position that is not an integer"));
                }
                operands.push(index);
            }
            (MirCollectionOp::Slice, [from, to]) => {
                for arg in [from, to] {
                    let index = self.expr(&arg.expr)?;
                    if !matches!(index.value, Value::Int | Value::Exact) {
                        return Err(unsupported("list position that is not an integer"));
                    }
                    operands.push(index);
                }
            }
            (_, []) => {}
            _ => return Err(not_yet("list method outside the subset")),
        }
        // A method that changes the list is an effect: where it runs
        // relative to its siblings shows in what they read.
        let effect = operands.iter().any(|operand| operand.effect)
            || matches!(
                op,
                MirCollectionOp::RemoveFirst
                    | MirCollectionOp::RemoveLast
                    | MirCollectionOp::ReverseInPlace
            );
        let mut prelude = self.sequence(&mut operands)?;
        if matches!(op, MirCollectionOp::ArgMax | MirCollectionOp::ArgMin) {
            prelude.push_str(&self.bind(&mut operands[0])?);
        }
        self.support.need(Helper::List(elem, ListOp::At));
        if let Some(inner) = inner {
            self.need_class(Ty::Opt(inner));
        }
        let operand = match inner {
            Some(inner) => self.list_query_optional_read(elem, inner, op, &operands)?,
            None => self.list_query_read(elem, op, &operands)?,
        };
        let text = wrap(&prelude, &operand.text);
        let value = operand.value;
        let text = if value == Value::Truth && !prelude.is_empty() {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(effect))
    }

    /// Emit an optional end/index/removal read from operands prepared by `list_query`.
    /// The slice must contain the receiver and, for indexing, its integer position; indexing the
    /// slice otherwise panics. `inner` must represent `elem`. Missing elements, including either
    /// out-of-range index direction or an empty list, become none through `optional_call`.
    /// Returns an error for operations outside this family; outer emission attaches effects.
    fn list_query_optional_read(
        &mut self,
        elem: Elem,
        inner: Inner,
        op: MirCollectionOp,
        operands: &[Operand],
    ) -> Result<Operand, CodegenError> {
        let suffix = self.elem_suffix(elem)?;
        let o = |at: usize| operands[at].text.clone();
        Ok(match op {
            MirCollectionOp::First => {
                let slot = format!("faber_o{}", self.temps);
                let call = format!("faber_list_{suffix}_get({}, 0, &{slot})", o(0));
                self.optional_call(elem, inner, &slot, &call)?
            }
            MirCollectionOp::Last => {
                let slot = format!("faber_o{}", self.temps);
                let call = format!(
                    "faber_list_{suffix}_get({0}, ({0})->len - 1, &{slot})",
                    o(0)
                );
                self.optional_call(elem, inner, &slot, &call)?
            }
            MirCollectionOp::Index => {
                let slot = format!("faber_o{}", self.temps);
                let call = format!("faber_list_{suffix}_get({}, {}, &{slot})", o(0), o(1));
                self.optional_call(elem, inner, &slot, &call)?
            }
            MirCollectionOp::RemoveFirst => {
                let slot = format!("faber_o{}", self.temps);
                let call = format!("faber_list_{suffix}_remove_first({}, &{slot})", o(0));
                self.optional_call(elem, inner, &slot, &call)?
            }
            MirCollectionOp::RemoveLast => {
                let slot = format!("faber_o{}", self.temps);
                let call = format!("faber_list_{suffix}_remove_last({}, &{slot})", o(0));
                self.optional_call(elem, inner, &slot, &call)?
            }
            _ => return Err(not_yet("optional read outside the optional reads")),
        })
    }

    /// Emit integer argmin/argmax as an optional index, or delegate other queries.
    /// Requires the prepared receiver at `operands[0]`. Runtime extrema helpers return the first
    /// extremum index, or none on empty lists; only `Elem::Int` has this path. Effects and
    /// sequencing are supplied by `list_query`, not this returned operand.
    fn list_query_read(
        &mut self,
        elem: Elem,
        op: MirCollectionOp,
        operands: &[Operand],
    ) -> Result<Operand, CodegenError> {
        let o = |at: usize| operands[at].text.clone();
        Ok(match op {
            MirCollectionOp::ArgMax | MirCollectionOp::ArgMin
                if matches!(
                    elem,
                    Elem::Int
                        | Elem::Float
                        | Elem::Float32
                        | Elem::Sized(_)
                        | Elem::Modular(_)
                        | Elem::Saturating(_)
                ) =>
            {
                self.support.need_ints();
                self.need_class(Ty::Opt(Inner::Int));
                let cell = self.c_type(elem.ty())?;
                let n = self.temps;
                self.temps += 1;
                let found = format!("faber_found{n}");
                let winner = format!("faber_winner{n}");
                let index = format!("faber_index{n}");
                let candidate = format!("faber_candidate{n}");
                let best = format!("faber_best{n}");
                let comparison = if matches!(elem, Elem::Float | Elem::Float32) {
                    let operator = if op == MirCollectionOp::ArgMax {
                        ">"
                    } else {
                        "<"
                    };
                    format!(
                        "(isnan({best}) ? !isnan({candidate}) : (!isnan({candidate}) && {candidate} {operator} {best}))"
                    )
                } else {
                    let operator = if op == MirCollectionOp::ArgMax {
                        ">"
                    } else {
                        "<"
                    };
                    format!("{candidate} {operator} {best}")
                };
                let text = format!(
                    "(__extension__ ({{ bool {found} = false; int64_t {winner} = 0; {cell} {best} = 0; for (int64_t {index} = 0; {index} < {list}->len; ++{index}) {{ {cell} {candidate} = {list}->items[{index}]; if (!{found} || {comparison}) {{ {found} = true; {winner} = {index}; {best} = {candidate}; }} }} ((faber_opt_i64){{{found}, {winner}}}); }}))",
                    list = o(0)
                );
                Operand::new(text, Value::Opt(Inner::Int))
            }
            _ => return self.list_query_transform(elem, op, operands),
        })
    }

    /// Emit supported non-optional queries from a class-checked, prepared operand slice.
    /// Operand positions follow `list_query` (receiver first); missing positions panic. Copying
    /// transforms allocate growable lists, while reverse-in-place returns void. Slice bounds are
    /// half-open: negative bounds trap, the upper bound clamps to length, and an empty/reversed
    /// range yields an empty list. Integer sums use the runtime's capped exact intermediates,
    /// checking each addition against `[-2^63, 2^64 - 1]`; destination-width narrowing is later.
    /// Unsupported operation/element combinations return a named rejection; the caller supplies
    /// sequencing and effects.
    fn list_query_transform(
        &mut self,
        elem: Elem,
        op: MirCollectionOp,
        operands: &[Operand],
    ) -> Result<Operand, CodegenError> {
        let suffix = self.elem_suffix(elem)?;
        let o = |at: usize| operands[at].text.clone();
        Ok(match op {
            MirCollectionOp::Contains => Operand::new(
                format!("(faber_list_{suffix}_contains({}, {}))", o(0), o(1)),
                Value::Truth,
            ),
            MirCollectionOp::ReverseInPlace => Operand::new(
                format!("faber_list_{suffix}_reverse({})", o(0)),
                Value::Void,
            ),
            MirCollectionOp::Reverse => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!("faber_list_{suffix}_inverted(faber_a, {})", o(0)),
                    elem,
                )
            }
            MirCollectionOp::Sort => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!("faber_list_{suffix}_sorted(faber_a, {})", o(0)),
                    elem,
                )
            }
            MirCollectionOp::AppendImmutable => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!("faber_list_{suffix}_added(faber_a, {}, {})", o(0), o(1)),
                    elem,
                )
            }
            MirCollectionOp::Slice => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!(
                        "faber_list_{suffix}_slice(faber_a, {}, {}, {})",
                        o(0),
                        o(1),
                        o(2)
                    ),
                    elem,
                )
            }
            MirCollectionOp::Take => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!("faber_list_{suffix}_slice(faber_a, {}, 0, {})", o(0), o(1)),
                    elem,
                )
            }
            MirCollectionOp::DropFirst => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!(
                        "faber_list_{suffix}_slice(faber_a, {}, {}, ({})->len)",
                        o(0),
                        o(1),
                        o(0)
                    ),
                    elem,
                )
            }
            MirCollectionOp::TakeLast => {
                self.support.need(Helper::List(elem, ListOp::New));
                self.list_operand(
                    format!("faber_list_{suffix}_take_last(faber_a, {}, {})", o(0), o(1)),
                    elem,
                )
            }
            // The exact dyadic accumulator agrees with the runner and keeps an empty sum in the
            // floating-point result class. Binary32 elements widen exactly before accumulation.
            MirCollectionOp::Sum if matches!(elem, Elem::Float | Elem::Float32) => {
                self.support.need(Helper::Float);
                Operand::new(
                    format!("faber_list_{}_sum({})", self.elem_suffix(elem)?, o(0)),
                    Value::Float,
                )
            }
            MirCollectionOp::Sum if elem == Elem::Int => {
                self.support.need(Helper::Types);
                self.support.need(Helper::Add);
                Operand::new(format!("faber_list_i64_sum({})", o(0)), Value::Exact)
            }
            // Sized and policy-word elements do not constrain the total to their own width.
            // Each addition still enforces the runtime's exact window; a later store applies
            // the destination's trapping, wrapping, or saturating policy.
            MirCollectionOp::Sum
                if matches!(
                    elem,
                    Elem::Sized(_) | Elem::Modular(_) | Elem::Saturating(_)
                ) =>
            {
                self.support.need(Helper::Types);
                self.support.need(Helper::Add);
                Operand::new(
                    format!("faber_list_{}_sum({})", self.elem_suffix(elem)?, o(0)),
                    Value::Exact,
                )
            }
            _ => return Err(not_yet("list method outside the subset")),
        })
    }

    /// Wrap an out-parameter helper call as an optional element expression.
    /// `slot` must be a fresh C identifier already referenced by `call`; this consumes the next
    /// temporary counter value but does not choose the name. The helper must leave the slot
    /// unchanged on failure and return presence. `inner` must be the optional form of `elem`.
    /// Scalar slots start at zero and carry the helper's flag; pointer slots start at null and
    /// use null as absence, discarding the flag. A successful pointer payload must therefore be
    /// nonnull (empty text uses its nonnull runtime empty string). No effect or support metadata is
    /// added here: callers register the helper/classes and attach effects to the wrapped result.
    ///
    /// # Errors
    /// Propagates element C-type spelling errors.
    pub(crate) fn optional_call(
        &mut self,
        elem: Elem,
        inner: Inner,
        slot: &str,
        call: &str,
    ) -> Result<Operand, CodegenError> {
        self.temps += 1;
        let c_type = self.elem_c_type(elem)?;
        let text = if elem == Elem::OptionalInt {
            format!(
                "(__extension__ ({{ faber_opt_i64 {slot} = {{0}}; bool {slot}h = {call}; {slot}h ? {slot} : ((faber_opt_i64){{0}}); }}))"
            )
        } else {
            match inner.scalar_struct() {
                Some(name) => format!(
                    "(__extension__ ({{ {c_type} {slot} = 0; bool {slot}h = {call}; (({name}){{{slot}h, {slot}}}); }}))"
                ),
                None => {
                    format!("(__extension__ ({{ {c_type} {slot} = NULL; (void){call}; {slot}; }}))")
                }
            }
        };
        Ok(Operand::new(text, Value::Opt(inner)))
    }

    /// Build a list-display call for printing or interpolation and register allocation support.
    /// `text` must evaluate to a list of `elem`. Boolean lists receive the configured true/false
    /// display tokens; other classes use their runtime family. Returns C text that allocates its
    /// display string at runtime; it does not print itself.
    ///
    /// # Errors
    /// Rejects genus, nested, or optional-element lists and propagates element-spelling or display-token literal errors.
    pub(crate) fn show_list(&mut self, text: &str, elem: Elem) -> Result<String, CodegenError> {
        if elem == Elem::Match {
            return Err(not_yet("display of a list of regex matches"));
        }
        if matches!(elem, Elem::Class(_)) {
            return Err(not_yet(DISPLAY_CLASS_LIST));
        }
        if matches!(elem, Elem::Nested(_)) {
            return Err(not_yet("display of a nested list"));
        }
        if elem == Elem::OptionalInt {
            return Err(not_yet(DISPLAY_OPTIONAL_LIST));
        }
        if matches!(elem, Elem::Tensor(_)) {
            return Err(not_yet("display of a list of tensors"));
        }
        if elem == Elem::BigInt {
            self.support.need(Helper::BigInt);
            self.support.need(Helper::List(elem, ListOp::Show));
            let name = format!("faber_magnus_list_{}", self.temps);
            self.temps += 1;
            return Ok(format!(
                "(__extension__ ({{ faber_list_magnus *{name} = {{}}; size_t faber_cap = 3; int64_t faber_i; size_t faber_at = 0; \
                 char *faber_out; for (faber_i = 0; faber_i < {name}->len; faber_i++) \
                 faber_cap = faber_collection_size_add(faber_cap, \
                 (size_t)faber_magnus_bits({name}->items[faber_i]) + 2); \
                 faber_out = (char *)faber_alloc(faber_a, sizeof(faber_text_header) + faber_cap) \
                 + sizeof(faber_text_header); faber_out[faber_at++] = '['; \
                 for (faber_i = 0; faber_i < {name}->len; faber_i++) {{ char *faber_v = \
                 faber_magnus_decimal(faber_a, {name}->items[faber_i]); size_t faber_n = strlen(faber_v); \
                 if (faber_i > 0) {{ faber_out[faber_at++] = ','; faber_out[faber_at++] = ' '; }} \
                 memcpy(faber_out + faber_at, faber_v, faber_n); faber_at += faber_n; }} \
                 faber_out[faber_at++] = ']'; faber_out[faber_at] = '\\0'; \
                 faber_text_seal(faber_out - sizeof(faber_text_header), faber_at, (int64_t)faber_at); }}))"
            ));
        }
        self.support.need(Helper::List(elem, ListOp::Show));
        if elem != Elem::Bool {
            return Ok(format!(
                "faber_list_{}_show(faber_a, {text})",
                self.elem_suffix(elem)?
            ));
        }
        let tokens = self.names.display_tokens();
        let (yes, no) = (
            self.text_literal(&tokens.true_)?,
            self.text_literal(&tokens.false_)?,
        );
        Ok(format!(
            "faber_list_bool_show(faber_a, {text}, {yes}, {no})"
        ))
    }
}
