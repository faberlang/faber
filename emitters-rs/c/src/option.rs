//! Optional-value construction, presence tests, chaining, and payload reads for C emission.
//!
//! `expr.rs` dispatches analyzed HIR here and consumes the returned `Operand` text and metadata.
//! Expression types, field definitions, and symbols must agree with the emitter's type table,
//! genus metadata, and name catalog. `ty.rs` selects the supported payload representations;
//! this module does not infer missing types or establish the presence proofs used by narrowing.
//!
//! Text, list, genus, and map optionals use a nullable pointer: wrapping is an identity and
//! null means absence, not an empty collection or empty text. Scalar optionals use runtime
//! structs with `has` and `value` fields. Checked reads test presence before using the payload;
//! `narrow_read` deliberately omits that check and requires an upstream presence proof. A bare
//! none has a separate dummy-zero carrier, not an optional payload representation.
//!
//! Unsupported chains, payload classes, or incompatible fallbacks return `CodegenError` rather
//! than placeholder C. Emission advances temporary/literal state and runtime requirements without
//! rollback, so callers must discard a failed pass. There is no file or process I/O here.
//! Generated unwrap assertions abort on absence; coalescing evaluates its fallback only in the
//! absent branch. List/map optional lookup uses `optional_call` in `list.rs` and out-parameter
//! helpers in `runtime/c/faber.h`. `lib.rs` assembles output and supplies the arena when recorded
//! display or other runtime requirements allocate.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, Inner, IntWidth, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral};

impl Emitter<'_> {
    /// Compare optional carriers by presence and, when present, by payload value.
    pub(crate) fn optional_comparison(
        &mut self,
        op: HirBinOp,
        inner: Inner,
        left: Operand,
        right: Operand,
    ) -> Result<Operand, CodegenError> {
        let n = self.temps;
        self.temps += 1;
        let a = format!("faber_opt_a{n}");
        let b = format!("faber_opt_b{n}");
        let ty = self.c_type(Ty::Opt(inner))?;
        let equal = self.optional_equal_text(inner, &a, &b, &mut Vec::new())?;
        let equal = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
            format!("!({equal})")
        } else {
            equal
        };
        Ok(Operand::new(
            format!(
                "(__extension__ ({{ {ty} {a} = {}; {ty} {b} = {}; {equal}; }}))",
                left.text, right.text
            ),
            Value::Truth,
        )
        .with_effect(left.effect || right.effect))
    }

    fn optional_equal_text(
        &mut self,
        inner: Inner,
        a: &str,
        b: &str,
        active: &mut Vec<radix_hir::DefId>,
    ) -> Result<String, CodegenError> {
        let (pa, pb, va, vb) = if inner.value_opt_struct().is_some() {
            (
                format!("({a}).has"),
                format!("({b}).has"),
                format!("({a}).value"),
                format!("({b}).value"),
            )
        } else {
            (
                format!("({a} != NULL)"),
                format!("({b} != NULL)"),
                a.to_owned(),
                b.to_owned(),
            )
        };
        let value = self.optional_payload_equal(inner.ty(), &va, &vb, active)?;
        Ok(format!("(({pa}) == ({pb}) && (!({pa}) || ({value})))"))
    }

    fn optional_payload_equal(
        &mut self,
        ty: Ty,
        a: &str,
        b: &str,
        active: &mut Vec<radix_hir::DefId>,
    ) -> Result<String, CodegenError> {
        match ty {
            Ty::Opt(inner) => self.optional_equal_text(inner, a, b, active),
            Ty::Class(id) => {
                let genus = self
                    .genera
                    .get(&id)
                    .ok_or_else(|| unsupported("class outside the program"))?;
                if matches!(genus.shape, crate::genus::Shape::Enum { .. }) {
                    return self.enum_equal(id, a, b);
                }
                if active.contains(&id) {
                    return Err(not_yet("equality of recursive class values"));
                }
                let fields = genus.fields.clone();
                active.push(id);
                let mut parts = Vec::new();
                for field in fields {
                    parts.push(self.optional_payload_equal(
                        field.ty,
                        &format!("({a})->{}", field.c_name),
                        &format!("({b})->{}", field.c_name),
                        active,
                    )?);
                }
                active.pop();
                Ok(if parts.is_empty() {
                    "true".to_owned()
                } else {
                    format!("({})", parts.join(" && "))
                })
            }
            Ty::Text => {
                self.support.need_stdio();
                Ok(format!("(strcmp({a}, {b}) == 0)"))
            }
            Ty::Int
            | Ty::Char
            | Ty::Sized(_)
            | Ty::Bool
            | Ty::Float
            | Ty::Float32
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_) => Ok(format!("({a} == {b})")),
            _ => Err(not_yet("equality of optional payload values")),
        }
    }

    /// Emit optional member access, or dispatch an optional index to collection lookup.
    /// A bare-none receiver passes through without resolving a member. Otherwise member access
    /// requires a genus/optional-genus receiver and an optional result type on `expr`; field
    /// lookup must succeed in the emitter's genus metadata. A held receiver is tested once and
    /// the field read runs only when present. Already-optional fields are not wrapped again.
    /// Analysis must make the field's payload class agree with `expr.ty`: wrapping does not
    /// independently compare them. Carries the receiver's effect flag; index restrictions are
    /// those of `optional_index`.
    ///
    /// # Errors
    /// Rejects call chains, unsupported bases, missing/nonoptional result types, and unsupported
    /// indices. Subject/field lowering and representation-spelling errors propagate.
    pub(crate) fn optional_member(
        &mut self,
        expr: &HirExpression,
        subject: &HirExpression,
        kind: &radix_hir::HirOptionalChainKind,
    ) -> Result<Operand, CodegenError> {
        let name = match kind {
            radix_hir::HirOptionalChainKind::Member(name) => name,
            radix_hir::HirOptionalChainKind::Index(index) => {
                return self.optional_index(subject, index);
            }
            radix_hir::HirOptionalChainKind::Call(_) => {
                return Err(not_yet("optional call chaining"));
            }
        };
        let base = self.expr(subject)?;
        // A bare-none chain must not try to resolve a field on a nonexistent object.
        if base.value == Value::None {
            return Ok(base);
        }
        // A nonoptional genus can use the same nullable-pointer path: its object is present,
        // but the result still needs the chain's optional representation.
        let (Value::Opt(Inner::Class(def_id)) | Value::Class(def_id)) = base.value else {
            return Err(unsupported(
                "optional chaining over a value that is not an optional genus",
            ));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("optional chaining without a resolved type"));
        };
        let Ty::Opt(inner) = classify(self.type_view(), ty)? else {
            return Err(unsupported("optional chaining that is not an optional"));
        };
        let n = self.temps;
        self.temps += 1;
        let held = format!("faber_c{n}");
        let object = Operand::new(held.clone(), Value::Class(def_id));
        let field = self.field_from(&object, *name)?;
        let present = match field.value {
            Value::Opt(_) => field,
            _ => self.some_value(&field, inner),
        };
        let none = self.none_of(Ty::Opt(inner))?;
        let c_type = self.c_type(Ty::Class(def_id))?;
        let text = format!(
            "(__extension__ ({{ {c_type}{held} = {}; {held} == NULL ? {} : {}; }}))",
            base.text, none.text, present.text
        );
        Ok(Operand::new(text, Value::Opt(inner)).with_effect(base.effect))
    }

    /// Emit `subject?.method(args)` as a guarded genus method call.
    ///
    /// Absence short-circuits: the held receiver is tested once and the call, with its argument
    /// evaluation, runs only when the object is present. The result is the chain's optional
    /// payload class, so a present call wraps its result and an absent or bare-none receiver
    /// yields none without evaluating the arguments. Only a class (or optional class) receiver is
    /// supported; other optional receivers keep the named refusal.
    ///
    /// # Errors
    /// Rejects a missing/nonoptional chain type, a receiver outside the genus subset, and
    /// method resolution or argument-emission failures reported by the ordinary genus call.
    pub(crate) fn optional_method_call(
        &mut self,
        expr: &HirExpression,
        subject: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("optional call without a resolved type"));
        };
        let Ty::Opt(inner) = classify(self.type_view(), ty)? else {
            return Err(unsupported("optional call that is not an optional"));
        };
        let base = self.optional_subject(subject)?;
        if base.value == Value::None {
            return self
                .none_of(Ty::Opt(inner))
                .map(|none| none.with_effect(base.effect));
        }
        let (Value::Opt(Inner::Class(def_id)) | Value::Class(def_id)) = base.value else {
            return Err(not_yet("optional call on a receiver that is not a class"));
        };
        let n = self.temps;
        self.temps += 1;
        let held = format!("faber_c{n}");
        let c_type = self.c_type(Ty::Class(def_id))?;
        let object = Operand::new(held.clone(), Value::Class(def_id));
        let call = self.genus_method(object, method, args)?;
        let present = match call.value {
            Value::Opt(_) => call,
            _ => self.some_value(&call, inner),
        };
        let none = self.none_of(Ty::Opt(inner))?;
        let text = format!(
            "(__extension__ ({{ {c_type}{held} = {}; {held} == NULL ? {} : {}; }}))",
            base.text, none.text, present.text
        );
        Ok(Operand::new(text, Value::Opt(inner)).with_effect(base.effect || present.effect))
    }

    /// Emit nontrapping list/map indexing as an optional element or map value.
    /// Lists must be nonoptional with an integer index and a non-genus element having an
    /// optional form; either out-of-range direction yields none. Plain and optional maps
    /// delegate to `optional_map_index`. Optional-list receivers and other bases reject.
    /// Registers lookup/optional support, sequences lowered operands, and carries their effects.
    /// The helper's success flag distinguishes a present zero/false from an absent scalar;
    /// pointer payloads instead use a null-initialized out slot as their absence sentinel.
    fn optional_index(
        &mut self,
        subject: &HirExpression,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let list = self.expr(subject)?;
        match list.value {
            Value::Map(k, v) => return self.optional_map_index(list, index, k, v, false),
            Value::Opt(Inner::Map(k, v)) => {
                return self.optional_map_index(list, index, k, v, true);
            }
            _ => {}
        }
        let Value::List(elem) = list.value else {
            return Err(not_yet(
                "optional index over a value that is not a list or map",
            ));
        };
        let at = self.expr(index)?;
        if !matches!(at.value, Value::Int | Value::Exact) {
            return Err(unsupported("list position that is not an integer"));
        }
        if matches!(elem, Elem::Class(_)) {
            return Err(not_yet("optional index on a list of genus"));
        }
        let Some(inner) = Inner::from_ty(elem.ty()) else {
            return Err(not_yet("optional index over a list of this element class"));
        };
        let effect = list.effect || at.effect;
        let mut operands = [list, at];
        let prelude = self.sequence(&mut operands)?;
        let [list, at] = operands;
        self.support
            .need(Helper::List(elem, crate::helpers::ListOp::At));
        self.need_class(Ty::Opt(inner));
        let slot = format!("faber_o{}", self.temps);
        let call = format!(
            "faber_list_{}_get({}, {}, &{slot})",
            self.elem_suffix(elem)?,
            list.text,
            at.text
        );
        let operand = self.optional_call(elem, inner, &slot, &call)?;
        Ok(Operand::new(wrap(&prelude, &operand.text), operand.value).with_effect(effect))
    }

    /// Emit an optional map lookup for an already-lowered receiver and a class-checked key.
    /// `k`/`v` must describe the map, and `optional_map` must say whether its pointer can be null.
    /// Missing keys produce none; a null optional map skips the lookup. A key is lowered and
    /// sequenced with the receiver before the null conditional, so this does not promise lazy
    /// evaluation of an effectful key. Rejects keys or value classes without a supported form;
    /// records runtime support and carries both operand effect flags.
    fn optional_map_index(
        &mut self,
        base: Operand,
        index: &HirExpression,
        k: Elem,
        v: Elem,
        optional_map: bool,
    ) -> Result<Operand, CodegenError> {
        let key = self.element(index, k)?;
        let effect = base.effect || key.effect;
        let mut operands = [base, key];
        let prelude = self.sequence(&mut operands)?;
        let [map, key] = operands;
        self.need_class(Ty::Map(k, v));
        let Some(inner) = Inner::from_ty(v.ty()) else {
            return Err(not_yet("optional map index of this value class"));
        };
        self.need_class(Ty::Opt(inner));
        let suffix = self.map_suffix(k, v)?;
        let slot = format!("faber_v{}", self.temps);
        let call = format!(
            "faber_map_{suffix}_get({}, {}, &{slot})",
            map.text, key.text
        );
        let operand = self.optional_call(v, inner, &slot, &call)?;
        if !optional_map {
            return Ok(
                Operand::new(wrap(&prelude, &operand.text), operand.value).with_effect(effect)
            );
        }
        let none = self.none_of(Ty::Opt(inner))?;
        let c_type = self.c_type(Ty::Map(k, v))?;
        let held = format!("faber_m{}", self.temps);
        self.temps += 1;
        // An absent map must bypass the helper that dereferences it. Keep the null test outside
        // the out-slot expression; sequence has already held operands when effects require it.
        let text = format!(
            "(__extension__ ({{ {c_type} {held} = {}; {held} == NULL ? {} : {}; }}))",
            map.text, none.text, operand.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Opt(inner)).with_effect(effect))
    }

    /// Emit trapping text/list indexing after `unwrap` has lowered any presence assertion.
    /// `base` must be the unwrapped operand, not an optional; text delegates to `text_index`,
    /// lists require an integer index and use the checked list helper. Runtime absence/bounds
    /// failures are not executed by this emission routine.
    ///
    /// # Errors
    /// Rejects maps, other base classes, and noninteger list indices; text/list errors propagate.
    pub(crate) fn asserted_index(
        &mut self,
        base: Operand,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if base.value == Value::Text {
            return self.text_index(base, index);
        }
        if let Value::List(elem) = base.value {
            let position = self.expr(index)?;
            if !matches!(position.value, Value::Int | Value::Exact) {
                return Err(unsupported("list index that is not an integer"));
            }
            return self.list_at_operands(base, position, elem);
        }
        Err(not_yet(
            "non-null assertion followed by an index on this class",
        ))
    }

    /// Emit a null literal using its analyzed expression type from the emitter's type table.
    /// The result is a pure operand; optional storage requirements are registered by `none_of`.
    ///
    /// # Errors
    /// Rejects missing types and classes other than bare none or supported optionals; type
    /// classification errors propagate.
    pub(crate) fn none_value(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("null without a resolved optional type"));
        };
        let class = classify(self.type_view(), ty)?;
        self.none_of(class)
    }

    /// Construct the absent value of `class`, registering any optional payload requirements.
    /// Bare `Ty::None` uses dummy integer zero; scalar optionals use a zero-initialized struct
    /// and pointer optionals use `NULL`. This creates expression text, not a runtime allocation.
    ///
    /// # Errors
    /// Rejects any nonoptional, non-none class.
    pub(crate) fn none_of(&mut self, class: Ty) -> Result<Operand, CodegenError> {
        // Bare none has no payload or presence flag; consumers recognize its Value tag rather
        // than treating this dummy zero as one of the optional representations.
        if class == Ty::None {
            return Ok(Operand::new("(0)".to_owned(), Value::None));
        }
        let Ty::Opt(inner) = class else {
            return Err(unsupported("null where no optional is expected"));
        };
        self.need_class(Ty::Opt(inner));
        let text = match inner.value_opt_struct() {
            Some(name) => format!("(({name}){{0}})"),
            None => "NULL".to_owned(),
        };
        Ok(Operand::new(text, Value::Opt(inner)))
    }

    /// Wrap a present payload as the optional form described by `inner`.
    /// The caller must provide a payload of `inner.ty()`; no compatibility check is made here.
    /// Scalar payloads gain a true presence flag, pointers keep their text unchanged. Registers
    /// optional requirements, carries effects, and records `stored` as the optional class so
    /// subsequent stores know this operand already has that representation.
    pub(crate) fn some_value(&mut self, value: &Operand, inner: Inner) -> Operand {
        self.need_class(Ty::Opt(inner));
        let text = match inner.value_opt_struct() {
            Some(name) => format!("(({name}){{1, {}}})", value.text),
            None => value.text.clone(),
        };
        let mut operand = Operand::new(text, Value::Opt(inner)).with_effect(value.effect);
        operand.stored = Some(Ty::Opt(inner));
        operand
    }

    /// Read the optional carrier itself rather than a path's guard-narrowed payload.
    /// Direct paths bypass `path_expression`'s narrowing but retain `path`'s reference-parameter
    /// dereference. All other expressions use ordinary emission, including normal narrowing of
    /// paths nested inside a field/base expression. Missing bindings and other expression-emission
    /// failures propagate to the caller.
    fn optional_subject(&mut self, subject: &HirExpression) -> Result<Operand, CodegenError> {
        match &subject.kind {
            HirExpressionKind::Path(def_id) => self.path(*def_id),
            _ => self.expr(subject),
        }
    }

    /// Emit a payload type test (`subject is T`, or its negation) for any target
    /// other than `none`, which `none_test` handles separately. C uses static
    /// storage classes: when an optional carries exactly the requested payload,
    /// the test is presence. Scalar optionals use their `has` flag and pointer
    /// optionals compare with `NULL`.
    ///
    /// The optional carrier is read directly so guard narrowing cannot erase its
    /// presence bit. Member access on an expression such as a call evaluates the
    /// subject once. Plain subjects and targets outside the payload class reject
    /// rather than emitting a constant result for a possibly effectful subject.
    ///
    /// # Errors
    /// Rejects nonoptional subjects and targets that differ from the payload class;
    /// classification and expression-emission errors propagate.
    pub(crate) fn payload_type_test(
        &mut self,
        positive: bool,
        subject: &HirExpression,
        ty: radix_types::TypeId,
    ) -> Result<Operand, CodegenError> {
        let target = classify(self.type_view(), ty)?;
        let value = self.optional_subject(subject)?;
        let Value::Opt(inner) = value.value else {
            return Err(not_yet("type test"));
        };
        if target != inner.ty() {
            return Err(not_yet("type test"));
        }
        let text = match (inner.is_pointer(), positive) {
            (true, true) => format!("({} != NULL)", value.text),
            (true, false) => format!("({} == NULL)", value.text),
            (false, true) => format!("(({}).has)", value.text),
            (false, false) => format!("(!({}).has)", value.text),
        };
        Ok(Operand::new(text, Value::Truth).with_effect(value.effect))
    }

    /// Emit a presence test, yielding true for absence when `is_none` is true.
    /// Reads the original carrier through `optional_subject` so guard narrowing cannot remove
    /// the flag being tested. Requires an optional operand (bare none also rejects). Pointer
    /// carriers compare with null; scalar carriers test `has`. Carries the subject's effects.
    ///
    /// # Errors
    /// Rejects nonoptional subjects, including bare none; propagates subject-emission failures.
    pub(crate) fn none_test(
        &mut self,
        is_none: bool,
        subject: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let value = self.optional_subject(subject)?;
        let Value::Opt(inner) = value.value else {
            return Err(unsupported("none test of a value that is not optional"));
        };
        let text = match (inner.is_pointer(), is_none) {
            (true, true) => format!("({} == NULL)", value.text),
            (true, false) => format!("({} != NULL)", value.text),
            (false, true) => format!("(!({}).has)", value.text),
            (false, false) => format!("(({}).has)", value.text),
        };
        Ok(Operand::new(text, Value::Truth).with_effect(value.effect))
    }

    /// Emit coalescing with a single evaluation of an optional left operand.
    /// If the lowered left is not optional, it passes through and the right is not lowered.
    /// Otherwise the right must have the same payload or optional class; integer payloads first
    /// pass through `fit`. An optional fallback keeps the result optional; a payload fallback
    /// produces the payload class. Both operands are lowered at compile time, but the C
    /// conditional evaluates the fallback only when absent. Effects conservatively include
    /// both operands, even when the left will be present at runtime.
    ///
    /// # Errors
    /// Rejects incompatible fallback classes; operand lowering, integer fit, and C-type errors
    /// propagate even for a fallback branch that would not be selected at runtime.
    pub(crate) fn coalesce(
        &mut self,
        left: &HirExpression,
        right: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        // The left side wants the optional value itself, not a guard-narrowed
        // payload: `x coalesce y` tests the optional.
        let l = self.optional_subject(left)?;
        let Value::Opt(inner) = l.value else {
            // A left side that cannot be none is its own value: the fallback
            // never runs, so it is not evaluated.
            return Ok(l);
        };
        let r = self.expr(right)?;
        let class = inner.ty();
        let r = if matches!(class, Ty::Int | Ty::Char | Ty::Sized(_))
            && !matches!(r.value, Value::Opt(_))
        {
            self.settle(r, class)?
        } else {
            r
        };
        let n = self.temps;
        self.temps += 1;
        let t = format!("faber_c{n}");
        let effect = l.effect || r.effect;
        let (prelude, present, result) = if r.value == Value::Opt(inner) {
            // `a coalesce b` with `b` optional too: still optional.
            match inner.value_opt_struct() {
                Some(name) => (
                    format!("{name} {t} = {}; ", l.text),
                    format!("{t}.has"),
                    (t.clone(), r.text, Value::Opt(inner)),
                ),
                None => (
                    format!("{} {t} = {}; ", self.c_type(class)?, l.text),
                    format!("{t} != NULL"),
                    (t.clone(), r.text, Value::Opt(inner)),
                ),
            }
        } else if r.value == Value::from(class) {
            match inner.value_opt_struct() {
                Some(name) => (
                    format!("{name} {t} = {}; ", l.text),
                    format!("{t}.has"),
                    (format!("{t}.value"), r.text, Value::from(class)),
                ),
                None => (
                    format!("{} {t} = {}; ", self.c_type(class)?, l.text),
                    format!("{t} != NULL"),
                    (t.clone(), r.text, Value::from(class)),
                ),
            }
        } else {
            return Err(unsupported("coalesce fallback of a different class"));
        };
        let (taken, fallback, value) = result;
        let body = format!("{present} ? {taken} : {fallback}");
        let text = wrap(&prelude, &body);
        let text = if value == Value::Truth {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(effect))
    }

    /// Emit a presence assertion, yielding the payload or aborting with `unwrap of none`.
    /// Nonoptional operands pass through unchanged. An optional is held in a fresh temporary
    /// before testing its pointer or flag, so its expression runs once. Registers trap support
    /// and returns the payload read form with the input's effect flag. The abort is in generated
    /// code and does not panic or stop the Rust emitter.
    ///
    /// # Errors
    /// Propagates subject-emission and payload C-type errors; absence is a runtime abort.
    pub(crate) fn unwrap(&mut self, subject: &HirExpression) -> Result<Operand, CodegenError> {
        let value = self.expr(subject)?;
        let Value::Opt(inner) = value.value else {
            return Ok(value);
        };
        let n = self.temps;
        self.temps += 1;
        let t = format!("faber_c{n}");
        let class = inner.ty();
        self.support.need(crate::helpers::Helper::Trap);
        let abort = format!(
            "{};",
            crate::trap::c_abort_lit(
                "unwrap of none",
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            )
        );
        let (text, form) = match inner.value_opt_struct() {
            Some(name) => (
                format!(
                    "{name} {t} = {}; if (!{t}.has) {{ {abort} }} {t}.value;",
                    value.text
                ),
                Value::from(class),
            ),
            None => (
                format!(
                    "{} {t} = {}; if ({t} == NULL) {{ {abort} }} {t};",
                    self.c_type(class)?,
                    value.text
                ),
                Value::from(class),
            ),
        };
        let text = format!("(__extension__ ({{ {text} }}))");
        let text = if form == Value::Truth {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, form).with_effect(value.effect))
    }

    /// Read an optional payload without a runtime presence check after an analysis proof.
    /// The caller must supply an optional of `inner` known present: `path_expression` requires
    /// its narrowed expression type to match the payload class. Pointer payloads reuse the text;
    /// scalar payloads read `value`, widening exact read forms as needed. Carries effects and
    /// gives plain integer payloads a narrow arithmetic leaf. Does not register helper support
    /// or independently validate the presence proof.
    pub(crate) fn narrow_read(value: &Operand, inner: Inner) -> Operand {
        let form = Value::from(inner.ty());
        let text = if inner.is_pointer() {
            value.text.clone()
        } else if inner == Inner::Bool {
            format!("(({}).value)", value.text)
        } else if form == Value::Exact {
            // A `u64` slot holds a `uint64_t`; the exact form is `faber_i128`.
            format!("((faber_i128)({}).value)", value.text)
        } else {
            format!("({}).value", value.text)
        };
        let mut operand = Operand::new(text, form).with_effect(value.effect);
        if inner == Inner::Int {
            operand.narrow = Some(crate::expr::Narrow::leaf(&operand.text));
        }
        operand
    }

    /// Emit optional display as the payload's display string or the configured none token.
    /// `text` must evaluate to the optional representation of `inner`; it is held once before
    /// presence is tested, and only the selected branch runs. Delegates payload formatting to
    /// `show`, which may add runtime/allocation requirements. This returns text-producing C,
    /// not a print call.
    ///
    /// # Errors
    /// Rejects raw-bits payloads because generic numeric display loses width-specific hexadecimal
    /// form. Other payload-display, C-type, and literal-encoding errors propagate.
    pub(crate) fn show_option(&mut self, text: &str, inner: Inner) -> Result<String, CodegenError> {
        // Generic integer payload display would lose raw bits' width and hexadecimal spelling;
        // refuse it rather than emit a misleading decimal value.
        if matches!(inner, Inner::Bits(_)) {
            return Err(not_yet("display of an optional raw-bits value"));
        }
        let none = self.text_literal(&self.names.display_tokens().none.clone())?;
        let n = self.temps;
        self.temps += 1;
        let t = format!("faber_c{n}");
        let class = inner.ty();
        let (declaration, present, payload) = match inner.value_opt_struct() {
            Some(name) => {
                let read = format!("{t}.value");
                let payload = if class == Ty::Bool {
                    Operand::new(format!("({read})"), Value::Truth)
                } else if matches!(class, Ty::Modular(IntWidth::U64) | Ty::Sized(IntWidth::U64)) {
                    Operand::new(format!("((faber_i128){read})"), Value::Exact)
                } else {
                    Operand::new(read, Value::from(class))
                };
                (format!("{name} {t} = {text};"), format!("{t}.has"), payload)
            }
            None => (
                format!("{} {t} = {text};", self.c_type(class)?),
                format!("{t} != NULL"),
                Operand::new(t.clone(), Value::from(class)),
            ),
        };
        // A character payload is a code point in the integer slot, but displays as
        // the Unicode scalar itself rather than its number.
        let shown = if class == Ty::Char {
            // WHY: `faber_char_text_into` writes into a block-scoped stack buffer with no
            // `faber_text_header`. Allocate via `faber_char_text` so both arms of the conditional
            // carry valid text metadata and arena/static lifetime into `faber_join` or `faber_text_hdr`.
            self.support.need(Helper::TextAlloc);
            format!("faber_char_text(faber_a, (uint32_t)({}))", payload.text)
        } else {
            self.show(&payload)?
        };
        Ok(format!(
            "(__extension__ ({{ {declaration} {present} ? {shown} : {none}; }}))"
        ))
    }

    /// Test for the literal HIR nil form without inspecting its type or evaluating it.
    /// Used to dispatch equality-with-null to presence testing; a path holding none is false.
    pub(crate) fn is_none_literal(expr: &HirExpression) -> bool {
        matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
    }
}

#[cfg(test)]
#[path = "option_test.rs"]
mod option_test;
