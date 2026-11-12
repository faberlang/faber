//! Analyzed HIR expressions to C operands, including integer stores and sequencing.
//!
//! This module dispatches expression kinds, emits scalar integer and decimal operations,
//! list operators, calls, and text literals, and reconciles values with their destination
//! cells. Float operations, conversions, optionals, collections, and genus operations have
//! dedicated sibling modules. `stmt.rs` consumes operands in statement contexts;
//! `items.rs` registers declarations and `lib.rs` assembles the translation unit. This is
//! source emission directly from HIR, not HIR-to-MIR lowering.
//!
//! Input must come from successful analysis with a matching type table and name catalog
//! (including its interner). Definition and type IDs belong to that analyzed input.
//! `items.rs` collects function signatures and genus/variant declarations before emitting
//! constants and bodies; `stmt.rs` registers locals before their uses. Installed import
//! facts describe calls across translation units, not names to resolve here. Output is an
//! `Operand`: C source plus representation, folding, sequencing, and store metadata. Its
//! carrier can differ from the semantic cell type, so enclosing consumers must apply stores
//! or `settle` and check the resulting tag. Expression construction does not execute the C.
//!
//! Ordinary integer operations use runtime helpers rather than overflowing signed C
//! arithmetic: the usual path computes in `faber_i128` within `[-2^63, 2^64 - 1]`, and
//! constant folds enforce the same cap. Provably safe floor operations can stay `int64_t`.
//! Stores apply the destination width. Modular arithmetic uses separate wide helpers
//! before reduction at a store. The helpers live in `runtime/c/faber.h`.
//! A pure expression may also carry a speculative `int64_t` form; only a consumer with an
//! overflow flag and an exact fallback may use it. Sequencing temporaries compensate for
//! C's unspecified operand order when the operand effect metadata requires it.
//!
//! Unsupported forms, missing required facts, and invalid constant folds return structured
//! `CodegenError` rejections; diagnostic rendering belongs to the caller. This is not a HIR
//! validator: some type probes discard classification errors, and invalid arena IDs can panic
//! during lookup. Runtime-dependent failures become helper calls that may trap in the generated
//! program. Emission updates support requirements, temporary names, literal pools, and requested
//! declarations without mutating the source HIR. Errors do not roll those changes back, so callers
//! discard the failed emission. No files are read or written and no tools are launched.

use crate::Emitter;
use crate::Local;
use crate::error::unsupported;
use crate::genus::Shape;
use crate::helpers::Helper;
use crate::items::Omission;
use crate::leaf_routes;
use crate::ty::{Elem, Inner, IntWidth, TensorElem, Ty, classify, int_width_of_bits, returns};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::{
    DefId, HirBinOp, HirConversioTarget, HirExpression, HirExpressionKind, HirLiteral,
    HirStoreKind, HirStoreSite, HirUnOp,
};
use radix_types::BitsWidth;
use std::fmt::Write as _;

/// Inclusive lower bound for ordinary exact integer folds, matching the C runtime cap.
const CAP_MIN: i128 = -(1_i128 << 63);
/// Inclusive upper bound: unsigned 64-bit values remain exact before a signed store.
const CAP_MAX: i128 = (1_i128 << 64) - 1;

/// Emit-time integer operation; `None` for an invalid divisor or `i128` overflow.
/// The caller separately enforces the narrower representation cap on a successful fold.
type Fold = fn(i128, i128) -> Option<i128>;

/// Whether a wrapping expression may carry a wider intermediate toward its store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModularMode {
    /// A later wrapping store may reduce the exact wide result.
    PreserveWide,
    /// An unstored value must obey the bounded exact-integer carrier.
    CheckBounds,
}

/// Runtime representation of an emitted value, distinct from its destination cell type.
///
/// Several semantic integer types share a carrier; `From<Ty>` maps storage classes to
/// their read representation. These tags do not themselves prove that a store has checked
/// a range: that evidence belongs to `Operand::stored` or a folded constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Value {
    /// An integer consumed as an `int64_t` carrier, including narrower C integer expressions.
    Int,
    /// An integer consumed as a `faber_i128` carrier: a capped exact intermediate or
    /// a full-width unsigned read. Modular operations also use it before store reduction.
    Exact,
    /// Counted runtime text, represented by `const char *` pointing after its text header.
    Text,
    /// A dynamically tagged value tree allocated from the current arena.
    Valor,
    /// An arena-owned regex carrier pointer.
    Regex,
    /// A match borrowed from a regex replacement callback.
    Match,
    /// A C truth value: a comparison, logical operator, literal, or boolean call.
    /// Statement conditions splice this text verbatim after `if`/`while`, requiring
    /// producer-supplied parentheses; the tag does not add or validate them.
    Truth,
    /// No usable expression value. Also used internally for call-argument addresses,
    /// which must not be bound as ordinary temporaries.
    Void,
    /// A pointer to an arena-allocated list.
    List(Elem),
    /// A flat tensor handle whose backing buffer and shape live on the C heap.
    Tensor(TensorElem),
    /// An inline, lane-count-specific vector value copied by C struct assignment.
    Vector(TensorElem, u8),
    /// A pointer to an arena-allocated set (the same list storage).
    Set(Elem),
    /// A pointer to an arena-allocated map (`faber_map_<k>_<v>`).
    Map(Elem, Elem),
    /// A pointer to a genus or enumeration object, keyed by its module-local `DefId`.
    /// Instances usually use the arena; unit variants can reference static objects.
    Genus(DefId),
    /// A binary64 value (`double`).
    Float,
    /// A binary32 value (`float`), rounded per operation and displayed at the
    /// binary32 width.
    Float32,
    /// A decimal pair (`faber_dec`: an `i128` carrier and scale), not yet necessarily
    /// rounded to the scale-eight `d64` storage representation.
    Decimal,
    /// An optional: a pointer that may be `NULL`, or a presence-flag struct.
    Opt(Inner),
    /// A structural record stored by value, identified by its table-local type ID.
    Record(u32),
    /// A bare `none` placeholder, initially `(0)`, printed as the locale's none word.
    /// This is not an absent payload inside `Opt`; binding can replace its dummy text.
    None,
    /// A C function pointer carrying the numeric `TypeId` of its `Type::Func`
    /// signature in the emitter's type table, not a function definition ID.
    Func(u32),
}

impl From<Ty> for Value {
    /// Select the read carrier, not the C declaration type or a store conversion.
    fn from(ty: Ty) -> Self {
        match ty {
            // `u64` does not fit an `int64_t`, and `b64` fills a `uint64_t`, so
            // both read as an exact value.
            Ty::Sized(IntWidth::U64)
            | Ty::Modular(IntWidth::U64)
            | Ty::Saturating(IntWidth::U64)
            | Ty::Bits(BitsWidth::B64) => Value::Exact,
            // A narrower raw-bits cell widens to an `int64_t` like `u8`…`u32`.
            Ty::Int
            | Ty::Char
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_) => Value::Int,
            Ty::Text => Value::Text,
            Ty::Valor => Value::Valor,
            Ty::Regex => Value::Regex,
            Ty::Match => Value::Match,
            Ty::Bool => Value::Truth,
            Ty::List(elem) => Value::List(elem),
            Ty::Tensor(elem) => Value::Tensor(elem),
            Ty::Vector(elem, width) => Value::Vector(elem, width),
            Ty::Set(elem) => Value::Set(elem),
            Ty::Map(k, v) => Value::Map(k, v),
            Ty::Genus(def_id) => Value::Genus(def_id),
            Ty::Record(id) => Value::Record(id),
            Ty::Float => Value::Float,
            Ty::Float32 => Value::Float32,
            Ty::Decimal => Value::Decimal,
            Ty::Opt(inner) => Value::Opt(inner),
            Ty::None => Value::None,
            Ty::Func(id) => Value::Func(id),
        }
    }
}

/// One C expression with the facts its enclosing expression or store must preserve.
///
/// Construction does not validate the text against the tag. Producers must keep the
/// metadata coherent when rewriting it; in particular, a speculative form must remain
/// safe to re-evaluate, and `constant` must describe the whole integer value.
pub(crate) struct Operand {
    /// C expression source, possibly a GNU statement expression with local temporaries.
    pub(crate) text: String,
    /// Carrier used by `text`, not necessarily the eventual cell's storage class.
    pub(crate) value: Value,
    /// Known whole integer value for folding and range checks; `None` means no such
    /// fact, including for constants of non-integer classes. `Some` must not hide
    /// observable effects: folding and sequencing can omit evaluation of its text.
    pub(crate) constant: Option<i128>,
    /// Whether evaluation is marked as order-observable, for example by a user call,
    /// input read, or assignment. Runtime arithmetic helpers alone do not set this.
    /// `Emitter::sequence` uses it; it is not a complete language effect analysis.
    pub(crate) effect: bool,
    /// Optional speculative `int64_t` form. `None` forces exact evaluation; `Some`
    /// requires an overflow flag and fallback, and must not duplicate visible effects.
    pub(crate) narrow: Option<Narrow>,
    /// Destination class already checked or normalized by a store-like operation.
    /// `None` supplies no proof; `Some` lets consumers avoid repeating that class's
    /// range check. Not every already-fitting value carries this annotation.
    pub(crate) stored: Option<Ty>,
}

/// An integer expression in `int64_t` that sets `faber_o` when exact re-evaluation
/// is required, and the helpers its text calls. Only a consumer that declares `faber_o`
/// and can fall back to the exact form may use it (see `Emitter::store_exact`).
#[derive(Debug, Clone)]
pub(crate) struct Narrow {
    /// Speculative expression referencing the consumer's local `faber_o` flag.
    text: String,
    /// Required runtime facilities, in construction order; duplicates are permitted.
    helpers: Vec<Helper>,
}

impl Narrow {
    /// Start a fast form from a pure `int64_t` expression that cannot itself overflow.
    /// The caller must arrange any support needed by the leaf's text.
    pub(crate) fn leaf(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            helpers: Vec::new(),
        }
    }

    /// `name(left, right, &faber_o)` for checked operations, or `name(left, right)`
    /// for floor operations with a provably safe divisor. A checked remainder also uses
    /// the flag to request exact handling of a zero divisor or `INT64_MIN % -1`.
    fn join(helper: Helper, left: &Narrow, right: &Narrow) -> Self {
        let (name, flag) = match helper {
            Helper::AddO => ("faber_add_o", true),
            Helper::SubO => ("faber_sub_o", true),
            Helper::MulO => ("faber_mul_o", true),
            Helper::FdivI64 => ("faber_fdiv_i64", false),
            Helper::FmodI64 => ("faber_fmod_i64", false),
            _ => ("faber_fmod_o", true),
        };
        let tail = if flag { ", &faber_o" } else { "" };
        let mut helpers = left.helpers.clone();
        helpers.extend(right.helpers.iter().copied());
        helpers.push(helper);
        Self {
            text: format!("{name}({}, {}{tail})", left.text, right.text),
            helpers,
        }
    }
}

impl Operand {
    /// Pair source with its carrier, initially without fold, fast-form, or store facts
    /// and without an ordering effect. The caller must add facts the source requires.
    pub(crate) fn new(text: String, value: Value) -> Self {
        Self {
            text,
            value,
            constant: None,
            effect: false,
            narrow: None,
            stored: None,
        }
    }

    /// Replace the sequencing flag without altering source or other metadata.
    /// Enclosing expressions normally pass the disjunction of their children's flags.
    /// Setting it does not clear `constant` or `narrow`; callers must separately remove
    /// those facts if the text is no longer safe to fold or speculatively re-evaluate.
    pub(crate) fn with_effect(mut self, effect: bool) -> Self {
        self.effect = effect;
        self
    }

    /// Whether this is an integer arithmetic carrier, not a float, decimal, or optional.
    /// The answer does not distinguish signed, unsigned, raw-bits, or word origins.
    pub(crate) fn is_integer(&self) -> bool {
        matches!(self.value, Value::Int | Value::Exact)
    }
}

/// An `int64_t` constant expression for `value`. `INT64_C` takes an unsuffixed
/// integer constant, so a negative value is a negation of one; the minimum has
/// no positive counterpart and is spelled `INT64_MIN`.
pub(crate) fn c_int64(value: i64) -> String {
    if value == i64::MIN {
        "INT64_MIN".to_owned()
    } else if value < 0 {
        format!("-INT64_C({})", value.unsigned_abs())
    } else {
        format!("INT64_C({value})")
    }
}

/// The report text of a failed `at` read (`apud`): the same payload the MIR
/// lowering reports (`diagnostic_at_out_of_range` in `radix-module`), so a
/// handler or `⊥` default sees the runner's failure on this route.
pub(crate) const AT_OUT_OF_RANGE: &str = "at: index out of range or key missing";

impl Emitter<'_> {
    /// Emit one expression using this emitter's analyzed IDs, types, and binding tables.
    ///
    /// Emit a child expression under the ordinary exact-integer bounds. Wrapping stores
    /// deliberately leave their source in modular-wide mode, but a comparison or display
    /// consumes an un-stored value and must preserve the runtime's carrier-overflow traps.
    /// Restore the enclosing mode even if recursive emission rejects the expression.
    pub(crate) fn checked_expr(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let previous = self.modular_mode;
        self.modular_mode = ModularMode::CheckBounds;
        let result = self.expr(expr);
        self.modular_mode = previous;
        result
    }

    /// Returns source and metadata for the enclosing consumer, not a C statement or
    /// translation unit. Store nodes include their own narrowing in that source; ordinary
    /// arithmetic can still yield an exact intermediate needing a store or fit check.
    /// Required runtime support and synthesized declarations are recorded on the emitter.
    /// Recursive emission does not imply eager runtime evaluation: the logical, optional,
    /// and conditional routes keep branch-dependent work inside the generated C branches.
    ///
    /// # Errors
    /// Returns a named rejection for unsupported HIR, missing required semantic facts,
    /// incompatible carriers, or an invalid constant operation. Recursive errors propagate;
    /// partial emitter state must not be reused as successful output.
    ///
    /// # Panics
    /// Type and symbol lookups can panic if IDs do not belong to the supplied arenas.
    pub(crate) fn expr(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.path_expression(expr, *def_id),
            HirExpressionKind::OptionalChain(subject, kind) => {
                self.optional_member(expr, subject, kind)
            }
            HirExpressionKind::NonNull(subject, kind) => {
                let unwrapped = self.unwrap(subject)?;
                match kind {
                    radix_hir::HirNonNullKind::Value => Ok(unwrapped),
                    radix_hir::HirNonNullKind::Member(name) => self.field_from(&unwrapped, *name),
                    radix_hir::HirNonNullKind::Index(index) => {
                        self.asserted_index(unwrapped, index)
                    }
                    radix_hir::HirNonNullKind::Call(_) => {
                        Err(unsupported("non-null assertion followed by a call"))
                    }
                }
            }
            HirExpressionKind::Literal(literal) => self.typed_literal(expr, literal),
            HirExpressionKind::Binary(op, left, right) => self.binary(*op, left, right, expr.ty),
            HirExpressionKind::Unary(op, operand) => self.unary(*op, operand),
            HirExpressionKind::Conversio {
                source,
                target: HirConversioTarget::Type(slot),
                implicit: Some(site),
                route: None,
                recovery: None,
                ..
            } => self.implicit_store(source, *slot, site),
            HirExpressionKind::Conversio {
                source,
                target: HirConversioTarget::Type(target),
                params,
                recovery,
                route: None,
                implicit: None,
            } => {
                // A bounded `ascii<_>` whose conversion target is still an
                // inference hole carries its solved capacity on the whole
                // expression's type.
                let target =
                    if self.is_bounded_ascii(*target) && self.ascii_capacity(*target).is_none() {
                        expr.ty.unwrap_or(*target)
                    } else {
                        *target
                    };
                self.conversion(source, target, params, recovery.as_deref())
            }
            HirExpressionKind::Conversio {
                source,
                target: HirConversioTarget::Type(target),
                route: Some(radix_hir::HirConversioRoute::Function { failable, .. }),
                recovery,
                ..
            } => {
                if classify(self.types, *target)? == Ty::Regex && *failable {
                    self.regex_conversion(source, recovery.as_deref())
                } else {
                    Err(unsupported("registered conversion function"))
                }
            }
            HirExpressionKind::Conversio {
                source,
                target: HirConversioTarget::Type(_),
                recovery,
                route: Some(radix_hir::HirConversioRoute::Ordo { row, members }),
                implicit: None,
                ..
            } => self.ordo_conversion(source, *row, members, recovery.as_deref()),
            // `place ↤ source`: the value is `source` converted to the node's
            // resolved target type. A declaration (the common form) then binds
            // that value; a statement form assigns it, handled in `stmt`. When
            // the place is an already-declared local (a nested `a ↤ (b ↤ x)`),
            // the store happens here and the expression yields the stored value.
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                params,
            } => {
                let Some(ty) = expr.ty else {
                    return Err(unsupported("conversion assignment without a target type"));
                };
                let value = self.conversion(source, ty, params, recovery.as_deref())?;
                let HirExpressionKind::Path(def_id) = &target.kind else {
                    return Ok(value);
                };
                let Some(local) = self.locals.get(def_id) else {
                    // The enclosing declaration binds it; no store here.
                    return Ok(value);
                };
                let (name, class) = (local.name.clone(), local.ty);
                let value = self.settle(value, class)?;
                if value.value != Value::from(class) {
                    return Err(unsupported("value stored without a store check"));
                }
                let text = format!("(__extension__ ({{ {name} = {}; {name}; }}))", value.text);
                Ok(Operand::new(text, Value::from(class)).with_effect(true))
            }
            _ => self.compound_expression(expr),
        }
    }

    /// Read a path as a named function pointer, registered cell, or unit variant.
    ///
    /// Named functions require an analyzed function type on `expr`; other paths use the
    /// registered storage class. An optional cell read whose analyzed type is its payload
    /// is unwrapped without a runtime presence check, relying on the upstream guard proof.
    /// Missing definitions and missing or unsupported function-value types reject.
    fn path_expression(
        &mut self,
        expr: &HirExpression,
        def_id: DefId,
    ) -> Result<Operand, CodegenError> {
        // A named function used as a value is a `faber_fn` over a thunk of the function.
        if self.functions.contains_key(&def_id) {
            let Some(ty) = expr.ty else {
                return Err(unsupported("function value without a resolved type"));
            };
            let Ty::Func(id) = classify(self.types, ty)? else {
                return Err(unsupported("function value of another class"));
            };
            self.called.insert(def_id);
            let text = self.function_thunk(def_id)?;
            return Ok(Operand::new(text, Value::Func(id)));
        }
        let operand = self.path(def_id)?;
        // Typecheck narrows the type of a read the guard proved
        // present; the cell is still the optional.
        if let (Value::Opt(inner), Some(ty)) = (operand.value, expr.ty)
            && crate::ty::read_class(self.types, ty) == Some(inner.ty())
        {
            return Ok(Self::narrow_read(&operand, inner));
        }
        Ok(operand)
    }

    /// Interpret literals using their analyzed numeric or collection type where available.
    /// Decimal text is parsed as a fixed-point carrier rather than through binary64;
    /// absent or unclassifiable numeric types otherwise leave ordinary literal dispatch.
    /// A JSON-object-to-map probe propagates classification errors instead of discarding
    /// them. Nil uses its contextual optional type when present. All symbols must resolve
    /// in the name catalog's interner; literal payloads are not re-read from source files.
    fn typed_literal(
        &mut self,
        expr: &HirExpression,
        literal: &HirLiteral,
    ) -> Result<Operand, CodegenError> {
        if let HirLiteral::JsonValor(value) = literal
            && let Some(Ty::Valor) = expr.ty.map(|ty| classify(self.types, ty)).transpose()?
        {
            return self.valor_json_literal(value);
        }
        if expr
            .ty
            .is_some_and(|ty| classify(self.types, ty).is_ok_and(|class| class == Ty::Valor))
        {
            return self.valor_typed_literal(literal);
        }
        // `{ "k": v }` ascribed to a map is a JSON object: build the
        // map, not a dynamic value.
        if let HirLiteral::JsonValor(value) = literal
            && let Some(Ty::Map(k, v)) = expr.ty.map(|ty| classify(self.types, ty)).transpose()?
        {
            return self.map_json_literal(k, v, value);
        }
        // An integer literal typed as a float is that float (`1` in a
        // `float` slot is `1.0`); typecheck admits no other crossing.
        let float_class = expr.ty.and_then(|ty| classify(self.types, ty).ok());
        let as_float = matches!(float_class, Some(Ty::Float | Ty::Float32));
        let as_float32 = matches!(float_class, Some(Ty::Float32));
        let as_decimal = expr
            .ty
            .is_some_and(|ty| classify(self.types, ty).is_ok_and(|class| class == Ty::Decimal));
        match literal {
            HirLiteral::Ascii(symbol)
                if expr
                    .ty
                    .is_some_and(|ty| classify(self.types, ty).ok() == Some(Ty::Char)) =>
            {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                let mut characters = decoded.chars();
                let Some(character) = characters.next() else {
                    return Err(unsupported("character literal without one scalar"));
                };
                if characters.next().is_some() {
                    return Err(unsupported("character literal without one scalar"));
                }
                Ok(Operand::new(
                    format!("UINT32_C({})", u32::from(character)),
                    Value::Int,
                ))
            }
            HirLiteral::Nil => self.none_value(expr),
            HirLiteral::Int(value) if as_decimal => Ok(self.decimal_int_literal(*value)),
            HirLiteral::FloatText { text, .. } if as_decimal => self.decimal_text_literal(*text),
            // An `f32` literal is the front end's folded binary32
            // value; carry it as a `float` cell.
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } if as_float32 =>
            {
                #[expect(clippy::cast_possible_truncation)]
                Ok(self.float_literal32(*value as f32))
            }
            HirLiteral::Int(value) if as_float => {
                if as_float32 {
                    #[expect(clippy::cast_precision_loss)]
                    Ok(self.float_literal32(*value as f32))
                } else {
                    #[expect(clippy::cast_precision_loss)]
                    Ok(self.float_literal(*value as f64))
                }
            }
            _ => self.literal(literal),
        }
    }

    /// Dispatch compound forms to their owning emitter, rejecting unhandled HIR by name.
    /// Conditional values require tail-only arms; generic and propagating calls reject.
    /// Statement control flow and error handling belong to `stmt.rs`.
    fn compound_expression(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        match &expr.kind {
            HirExpressionKind::Scriptum(template, args) => self.template(*template, args),
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch: None,
                else_block: Some(else_block),
            } => self.conditional(expr, cond, then_block, else_block),
            HirExpressionKind::Vacua => {
                match expr.ty.map(|ty| classify(self.types, ty)).transpose()? {
                    Some(Ty::Set(elem)) => self.empty_set(elem),
                    Some(Ty::Map(k, v)) => self.empty_map(k, v),
                    Some(Ty::Tensor(elem)) => self.empty_tensor(expr, elem),
                    _ => self.empty_list(expr),
                }
            }
            HirExpressionKind::Reduction { filum: Some(_), .. } => self.grid_float_reduction(expr),
            HirExpressionKind::Reduction { .. } => self.range_sum_reduction(expr),
            HirExpressionKind::Array(elements) => {
                match expr.ty.map(|ty| classify(self.types, ty)).transpose()? {
                    Some(Ty::Vector(element, width)) => {
                        self.vector_literal(elements, element, width)
                    }
                    Some(Ty::Valor) => self.valor_array_literal(elements),
                    _ => self.list_literal(expr, elements),
                }
            }
            HirExpressionKind::ReadLine(line) => self.read_line(expr, *line),
            HirExpressionKind::Index(base, index) => {
                if base.ty.is_some_and(|ty| {
                    classify(self.types, ty).is_ok_and(|class| class == Ty::Valor)
                }) {
                    return Err(unsupported("indexing a valor value"));
                }
                if let Some(Ty::Tensor(elem)) =
                    base.ty.map(|ty| classify(self.types, ty)).transpose()?
                {
                    return self.tensor_index_read(base, index, elem);
                }
                if let Some(Ty::Vector(element, width)) =
                    base.ty.map(|ty| classify(self.types, ty)).transpose()?
                {
                    return self.vector_read(base, index, element, width);
                }
                match crate::map::map_class(self.types, base.ty) {
                    Some((k, v)) => self.map_read(base, index, k, v),
                    None => self.list_read(base, index),
                }
            }
            // `copy x` on a value (a bind or a return), `own x` a transfer.
            HirExpressionKind::Marked { marker, expr } => match marker {
                radix_hir::HirArgMarker::Copy => {
                    let value = self.expr(expr)?;
                    self.copy_value(value)
                }
                radix_hir::HirArgMarker::Own => self.expr(expr),
                _ => Err(unsupported("value-side copy or own marker")),
            },
            HirExpressionKind::Format { value, .. } => {
                let value_class = value.ty.map(|ty| classify(self.types, ty)).transpose()?;
                if matches!(value_class, Some(Ty::Decimal)) {
                    Err(unsupported("decimal format operator"))
                } else {
                    Err(unsupported("format operator"))
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, arm) => {
                if !type_args.is_empty() || arm.is_some() {
                    return Err(unsupported("generic or propagating method call"));
                }
                self.method_expression(expr, receiver, *method, args)
            }
            HirExpressionKind::Sort {
                direction,
                source_mode,
                source,
                binding: None,
                body: None,
                ..
            } => self.sort_values(
                *direction,
                source,
                *source_mode == radix_hir::HirSortSource::Keys,
            ),
            HirExpressionKind::Sort {
                direction,
                source,
                binding: Some((binding, name)),
                body: Some(body),
                ..
            } => self.sort_by_body(*direction, source, *binding, *name, body),
            HirExpressionKind::Struct(def_id, fields) => {
                let given = fields
                    .iter()
                    .map(|(symbol, value)| (*symbol, value))
                    .collect::<Vec<_>>();
                if self.variant(*def_id).is_some() {
                    return self.construct_variant(*def_id, &given);
                }
                self.construct(*def_id, &given, None)
            }
            HirExpressionKind::Verte {
                target,
                entries: Some(entries),
                ..
            } => match classify(self.types, *target)? {
                Ty::Genus(def_id) => self.construct_entries(def_id, entries),
                Ty::Record(id) => self.construct_record(id, entries),
                Ty::Map(k, v) => self.map_entries(k, v, entries),
                _ => Err(unsupported("object literal that is not a genus")),
            },
            // `value ∷ T`: the value, checked against the type it is given.
            HirExpressionKind::Verte {
                source,
                target,
                entries: None,
            } => self.ascribed_expression(source, *target),
            // `x is none` / `x not is none`.
            HirExpressionKind::TypeCheck {
                positive,
                expr: subject,
                ty,
            } if matches!(
                self.types.get(*ty),
                radix_types::Type::Primitive(radix_types::Primitive::Nihil)
            ) =>
            {
                self.none_test(*positive, subject)
            }
            // For an optional statically stored payload, a type test asks whether
            // the optional contains that payload. `none_test` owns the none case.
            HirExpressionKind::TypeCheck {
                positive,
                expr: subject,
                ty,
            } => self.payload_type_test(*positive, subject, *ty),
            HirExpressionKind::Field(base, name) => self.field_read(base, *name),
            HirExpressionKind::Call(callee, type_args, args, arm) => {
                if arm.is_some() {
                    return Err(unsupported("generic or propagating call"));
                }
                if type_args.is_empty() {
                    self.call(callee, args)
                } else {
                    self.generic_call(callee, type_args, args)
                }
            }
            HirExpressionKind::Clausura(params, ret, _err, body) => {
                self.closure(expr, params, *ret, body)
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.call_default(body, default, expr)
            }
            HirExpressionKind::Ad { route, opener } => self.ad_route(*route, opener.as_deref()),
            other => Err(unsupported(construct_name(other))),
        }
    }

    /// Emit a type-ascribed value, settling it to the classified target representation.
    /// An unbounded list ascription temporarily makes a literal growable; the previous
    /// literal policy is restored even when recursive emission returns an error. A none
    /// literal instead gets the target's absent representation. Classification, operand,
    /// and settling errors propagate; like `settle`, this is not a final carrier check.
    fn ascribed_expression(
        &mut self,
        source: &HirExpression,
        target: radix_types::TypeId,
    ) -> Result<Operand, CodegenError> {
        let class = classify(self.types, target)?;
        if let HirExpressionKind::Array(elements) = &source.kind {
            if let Ty::Vector(element, width) = class {
                return self.vector_literal(elements, element, width);
            }
            if let Ty::List(elem) = class {
                let value = self.list_literal_with_elem(
                    source,
                    elements,
                    elem,
                    !self.is_bounded_type(target),
                );
                return value;
            }
        }
        if Self::is_none_literal(source) {
            return self.none_of(class);
        }
        // `[1, 2, 3] ∷ list<int>`: the literal's own type is bounded
        // by its length; the ascription makes it growable.
        let literal = matches!(
            source.kind,
            HirExpressionKind::Array(_) | HirExpressionKind::Vacua
        );
        let widen = literal && matches!(class, Ty::List(_)) && !self.is_bounded_type(target);
        let before = self.unbounded_literals;
        self.unbounded_literals = before || widen;
        let value = self.expr(source);
        self.unbounded_literals = before;
        self.settle(value?, class)
    }

    /// Select a namespace call or a receiver-class method implementation.
    ///
    /// `method` belongs to this module's interner. Namespace paths are checked against
    /// installed import facts before any receiver evaluation. Value receivers dispatch
    /// on their analyzed storage class, with a list-method fallback for other or missing
    /// classes. Decimal methods reject here; individual method emitters own arity, access,
    /// and result checks. This helper does not resolve names or load an imported module.
    fn method_expression(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        // A namespace member call uses an import binding, not a runtime receiver.
        // Resolve its carried package facts before classifying a receiver type:
        // module bindings do not have a value representation to emit.
        if let HirExpressionKind::Path(binding) = receiver.kind {
            if let Some(import) = self.imported_functions.get(&(binding, method)) {
                return self.invoke_imported(import.clone(), args);
            }
            if self.module_bindings.contains(&binding) {
                return Err(unsupported(
                    "member of an imported module that is not a plain function",
                ));
            }
        }
        let class = receiver.ty.map(|ty| classify(self.types, ty)).transpose()?;
        if matches!(class, Some(Ty::Valor)) {
            return Err(unsupported("valor method outside the conversion subset"));
        }
        if matches!(class, Some(Ty::Decimal)) {
            return Err(unsupported("decimal numeric method"));
        }
        if let Some(Ty::Genus(_)) = class {
            let receiver = self.expr(receiver)?;
            return self.genus_method(receiver, method, args);
        }
        if let (Some(Ty::Float | Ty::Float32), Some(receiver_ty)) = (class, receiver.ty) {
            let receiver = self.expr(receiver)?;
            return self.float_method(receiver, receiver_ty, method, args);
        }
        if let (Some(Ty::Int | Ty::Sized(_)), Some(receiver_ty)) = (class, receiver.ty) {
            let receiver = self.expr(receiver)?;
            return self.int_method(receiver, receiver_ty, method, args);
        }
        if let (Some(Ty::Text), Some(receiver_ty)) = (class, receiver.ty) {
            let receiver = self.expr(receiver)?;
            return self.text_method(receiver, receiver_ty, method, args);
        }
        if let Some(Ty::Tensor(elem)) = class {
            return self.tensor_method(receiver, method, args, elem);
        }
        if let Some(Ty::Set(_)) = class {
            return self.set_method(receiver, method, args);
        }
        if let Some(Ty::Map(..)) = class {
            return self.map_method(receiver, method, args);
        }
        if let Some(Ty::Regex) = class {
            let Some(receiver_ty) = receiver.ty else {
                return Err(unsupported("regex method without a resolved receiver"));
            };
            let emitted = self.expr(receiver)?;
            return self.regex_method(emitted, receiver_ty, method, args);
        }
        if let Some(Ty::Match) = class {
            let Some(receiver_ty) = receiver.ty else {
                return Err(unsupported(
                    "regex match method without a resolved receiver",
                ));
            };
            let emitted = self.expr(receiver)?;
            return self.match_method(emitted, receiver_ty, method, args);
        }
        self.list_method(expr.ty, receiver, method, args)
    }

    /// Emit a conditional value using C's lazy `?:` expression.
    ///
    /// Both arms must have no statements and exactly one tail expression. `expr.ty` must
    /// be resolved and classifiable, the condition must emit a truth carrier, and both
    /// arms must settle to the result carrier. Violations and recursive emission errors
    /// reject even for an arm that would not run. Both arms contribute support requests
    /// and effect flags at emission time, but only the selected arm evaluates at runtime.
    fn conditional(
        &mut self,
        expr: &HirExpression,
        cond: &HirExpression,
        then_block: &radix_hir::HirBlock,
        else_block: &radix_hir::HirBlock,
    ) -> Result<Operand, CodegenError> {
        // C's conditional expression cannot host an arbitrary statement block here.
        fn arm(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
            if block.statements.is_empty() {
                block.expr.as_deref()
            } else {
                None
            }
        }
        let (Some(then_expr), Some(else_expr)) = (arm(then_block), arm(else_block)) else {
            return Err(unsupported("conditional with statements in a branch"));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("conditional without a resolved type"));
        };
        let class = classify(self.types, ty)?;
        let test = self.expr(cond)?;
        if test.value != Value::Truth {
            return Err(unsupported("condition that is not a boolean"));
        }
        let mut then_value = self.expr(then_expr)?;
        let mut else_value = self.expr(else_expr)?;
        then_value = self.settle(then_value, class)?;
        else_value = self.settle(else_value, class)?;
        if then_value.value != Value::from(class) || else_value.value != Value::from(class) {
            return Err(unsupported("conditional arms of different value classes"));
        }
        // Leave arm expressions inside `?:`: sequencing them together would evaluate
        // both branches and move effects or traps out of their conditional context.
        let effect = test.effect || then_value.effect || else_value.effect;
        Ok(Operand::new(
            format!(
                "({} ? {} : {})",
                test.text, then_value.text, else_value.text
            ),
            Value::from(class),
        )
        .with_effect(effect))
    }

    /// Emit `call ⊥ default` as one statement expression: the call runs under a fresh
    /// local `faber_chan`, so every fault it emits routes to this expression's handler
    /// instead of the enclosing context, and a set channel evaluates the default into
    /// the bound result. The default is emitted inside the failure branch — lazily
    /// evaluated at run time — and its own failures take the enclosing route unchanged,
    /// matching the analysis contract that `⊥` contains the call, not the fallback.
    /// Works over any single-expression call body: a direct call, a method read such as
    /// `xs.apud(i)`, or a checked window.
    ///
    /// # Errors
    /// Rejects a body with statements or no tail expression, a missing result type, or
    /// a default of another value class; propagates emission failures from the call and
    /// the default.
    fn call_default(
        &mut self,
        body: &radix_hir::HirBlock,
        default: &HirExpression,
        expr: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if !body.statements.is_empty() {
            return Err(unsupported("call default body with statements"));
        }
        let Some(call_expr) = body.expr.as_deref() else {
            return Err(unsupported("call default without a call"));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("call default without a resolved type"));
        };
        let class = classify(self.types, ty)?;
        self.support.need(Helper::Trap);
        let channel = format!("faber_c{}", self.temps);
        self.temps += 1;
        self.channels.push(channel.clone());
        let value = self.expr(call_expr);
        let popped = self.channels.pop();
        debug_assert_eq!(popped.as_deref(), Some(channel.as_str()));
        let value = value?;
        if value.value == Value::Void {
            // A void call keeps statement shape: success falls through the same
            // `if` the failure path reaches by its handler label.
            let default_value = self.expr(default)?;
            let default_value = self.settle(default_value, class)?;
            if default_value.value != Value::from(class) {
                return Err(unsupported("call default of another value class"));
            }
            let handler = if self.channel_handlers.remove(&channel) {
                format!("{channel}_handler:; ")
            } else {
                String::new()
            };
            let text = wrap(
                &format!("faber_chan {channel} = {{false, NULL}}; "),
                &format!(
                    "{}; {handler}if ({channel}.set) {{ {}; }}",
                    value.text, default_value.text
                ),
            );
            return Ok(Operand::new(text, Value::Void).with_effect(true));
        }
        // Bind the call's value first, so the handler label follows one complete
        // declaration statement and the default overwrites only on failure.
        let mut result = Operand::new(value.text, value.value);
        let declaration = self.bind(&mut result)?;
        let default_value = self.expr(default)?;
        let default_value = self.settle(default_value, class)?;
        if default_value.value != Value::from(class) {
            return Err(unsupported("call default of another value class"));
        }
        let handler = if self.channel_handlers.remove(&channel) {
            format!("{channel}_handler:; ")
        } else {
            String::new()
        };
        let text = wrap(
            &format!("faber_chan {channel} = {{false, NULL}}; {declaration}"),
            &format!(
                "{handler}if ({channel}.set) {{ {} = {}; }} {}",
                result.text, default_value.text, result.text
            ),
        );
        Ok(Operand::new(text, value.value).with_effect(true))
    }

    /// Specialize the C backend's direct identity-generic subset at a concrete type argument.
    /// Other generic function shapes fail closed by name; ordinary generic declarations remain
    /// dormant until a call reaches them, like other source functions.
    fn generic_call(
        &mut self,
        callee: &HirExpression,
        type_args: &[radix_types::TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return Err(unsupported("generic call through a value"));
        };
        let def_id = *def_id;
        let Some(function) = self.generic_functions.get(&def_id).cloned() else {
            if self.generics.contains(&def_id) {
                return Err(unsupported("generic function"));
            }
            return Err(unsupported("call to a function outside the program"));
        };
        if !Self::is_identity_generic(&function, self.types) {
            return Err(unsupported("generic or propagating call"));
        }
        if type_args.len() != 1 {
            return Err(unsupported("generic or propagating call"));
        }
        let class = classify(self.types, type_args[0])?;
        if returns(self.types, type_args[0])? != Some(class) {
            return Err(unsupported("generic identity with a void-like type"));
        }
        let key = (def_id, type_args[0]);
        let name = if let Some(name) = self.generic_instance_names.get(&key) {
            name.clone()
        } else {
            let raw = self.names.resolve_symbol(function.name);
            let name = self
                .items_scope
                .claim(&format!("f_{raw}_generic_{}_{}", def_id.0, type_args[0].0));
            let c_type = self.c_type(class)?;
            let parameter = &function.params[0];
            let Some(kind) = self.names.binding_kind(parameter.def_id) else {
                return Err(unsupported(
                    "generic parameter the name catalog does not classify",
                ));
            };
            let parameter_name = radix_codegen_shared::names::prefixed_binding_name(
                kind,
                self.names.resolve_symbol(parameter.name),
            );
            let return_space = if c_type.ends_with('*') { "" } else { " " };
            let mut prototype_params = Vec::new();
            let mut definition_params = Vec::new();
            if self.arena {
                prototype_params.push("faber_arena *".to_owned());
                definition_params.push("faber_arena *faber_a".to_owned());
            }
            prototype_params.push(c_type.clone());
            definition_params.push(format!("{c_type} {parameter_name}"));
            let params = if prototype_params.is_empty() {
                "void".to_owned()
            } else {
                prototype_params.join(", ")
            };
            let named_params = definition_params.join(", ");
            let prototype = format!("static {c_type}{return_space}{name}({params});\n");
            let arena_mark = if self.arena {
                "    (void)faber_a;\n"
            } else {
                ""
            };
            let definition = format!(
                "static {c_type}{return_space}{name}({named_params}) {{\n{arena_mark}    return {parameter_name};\n}}\n"
            );
            self.need_class(class);
            self.generic_instance_names.insert(key, name.clone());
            self.generic_instances.push(crate::GenericInstance {
                prototype,
                definition,
            });
            name
        };
        self.emit_call(
            &name,
            &[class],
            &[false],
            &[Omission::Required],
            Some(class),
            None,
            None,
            args,
        )
    }

    /// Route a path callee to a function-pointer local, variant constructor, or direct call.
    /// Computed callees are refused; argument stores are handled by the selected route.
    fn call(
        &mut self,
        callee: &HirExpression,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return Err(unsupported("call through a value"));
        };
        // A call through a function-value local is an indirect call.
        if let Some(local) = self.locals.get(def_id)
            && let Ty::Func(id) = local.ty
        {
            let name = local.name.clone();
            return self.call_function_value(&name, id, args);
        }
        if self.variant(*def_id).is_some() {
            return self.construct_variant_call(*def_id, args);
        }
        self.invoke(*def_id, None, args)
    }

    /// Emit a call through a local function pointer with a signature in this type table.
    /// `name` is a valid C callee expression; `id` must name the classified `Type::Func`.
    /// The arena argument is present only when the emitter's arena mode is enabled.
    /// Given positional arguments are settled to parameter classes; extra, named, spread,
    /// and unsupported access-marker arguments are rejected. Too few arguments are not
    /// diagnosed here: analysis must establish full arity. Defaults, omitted slots, scalar
    /// caller-cell borrowing, and error channels are not synthesized on this route.
    /// Calls are marked effectful even when the signature has no result.
    ///
    /// # Panics
    /// Panics on an out-of-range signature or recursively visited type ID.
    fn call_function_value(
        &mut self,
        name: &str,
        id: u32,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let (params, ret_ty) = {
            let radix_types::Type::Func(sig) = self.types.get(radix_types::TypeId(id)) else {
                return Err(unsupported("function value without a signature"));
            };
            (sig.params.clone(), sig.ret)
        };
        if args.len() > params.len() {
            return Err(unsupported("call with omitted or extra arguments"));
        }
        let mut operands = Vec::with_capacity(params.len() + 1);
        for (arg, param) in args.iter().zip(&params) {
            if arg.name.is_some() || arg.spread {
                return Err(unsupported("named or spread argument"));
            }
            let class = classify(self.types, param.ty)?;
            let shared = matches!(class, Ty::List(_) | Ty::Genus(_));
            match arg.marker {
                Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut) if !shared => {
                    return Err(unsupported(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                Some(radix_hir::HirArgMarker::Axis) => {
                    return Err(unsupported(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                _ => {}
            }
            let mut operand = self.expr(&arg.expr)?;
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                operand = self.copy_value(operand)?;
            }
            operand = self.settle(operand, class)?;
            if operand.value != Value::from(class) {
                return Err(unsupported("value stored without a store check"));
            }
            operands.push(operand);
        }
        let prelude = self.sequence(&mut operands)?;
        let arguments: Vec<String> = operands
            .iter()
            .map(|operand| operand.text.clone())
            .collect();
        let call = self.indirect_call(id, name, &arguments)?;
        let ret = returns(self.types, ret_ty)?;
        let value = ret.map_or(Value::Void, Value::from);
        let text = wrap(&prelude, &call);
        // A boolean result carries its own parentheses like every truth operand.
        let text = if value == Value::Truth && prelude.is_empty() {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Recognize the single type-parameter identity shape that can be specialized without
    /// rewriting HIR types; every other generic body remains an explicit C-target refusal.
    fn is_identity_generic(
        function: &radix_hir::HirFunction,
        types: &radix_types::TypeTable,
    ) -> bool {
        if function.type_params.len() != 1
            || function.type_params[0].kind != radix_syntax::GenericParamKind::Typus
            || function.params.len() != 1
            || function.err_ty.is_some()
            || function.cli_args.is_some()
            || function.is_async
            || function.is_generator
            || function.is_kernel
            || function.nucleum_fragment
            || function.is_vertex
            || function.is_fragment
            || function.test.is_some()
        {
            return false;
        }
        let generic = &function.type_params[0];
        let parameter = &function.params[0];
        if generic.default.is_some()
        || parameter.mode != radix_hir::HirParamMode::Owned
        || parameter.optional
        || parameter.default.is_some()
        || !matches!(types.get(parameter.ty), radix_types::Type::Param(name) if *name == generic.name)
        || !function.ret_ty.is_some_and(|ty| {
            matches!(types.get(ty), radix_types::Type::Param(name) if *name == generic.name)
        })
    {
        return false;
    }
        let Some(body) = &function.body else {
            return false;
        };
        if body.expr.is_some() || body.statements.len() != 1 {
            return false;
        }
        matches!(
            &body.statements[0].kind,
            radix_hir::HirStatementKind::Redde(Some(value))
                if matches!(
                    &value.kind,
                    HirExpressionKind::Path(returned_def_id) if *returned_def_id == parameter.def_id
                )
        )
    }

    /// An `ad '<route>' [opener]` stream value: the leaf wrapper for its
    /// route. The leaf gate admits the route's leaf on the target before the
    /// emitter runs; this table is the second admission, so a route whose
    /// prefix has no `runtime/c/<prefix>.h` keeps the emitter's refusal. A
    /// builtin route is never a leaf wrapper. `None` supplies no opener argument;
    /// the emitted wrapper call is effectful and has no expression result. This only
    /// constructs source: the wrapper's I/O happens when the generated program runs.
    fn ad_route(
        &mut self,
        route: radix_lexer::Symbol,
        opener: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let route = self.names.resolve_symbol(route).to_owned();
        let Some((prefix, _name)) = route.split_once(':') else {
            return Err(unsupported("stream route"));
        };
        let Some(symbol) = leaf_routes::route_symbol(&route) else {
            return Err(unsupported("stream route"));
        };
        if !leaf_routes::declared(prefix) {
            return Err(unsupported("stream route"));
        }
        let Some(header) = leaf_routes::declared_prefix(prefix) else {
            return Err(unsupported("stream route"));
        };
        self.support.need(Helper::LeafHeader(header));
        // The wrapper's first argument is the arena every `faber_route_*`
        // takes, so the leaf header can allocate its reply.
        self.support.need(Helper::Arena);
        let mut slots = vec!["faber_a".to_owned()];
        if let Some(opener) = opener {
            let operand = self.expr(opener)?;
            slots.push(operand.text);
        }
        Ok(Operand::new(format!("{symbol}({})", slots.join(", ")), Value::Void).with_effect(true))
    }

    /// `read line` / `read`: one stdin line without its terminator, or all of
    /// stdin to EOF. EOF is the runner's Nil, so the slot must be nullable;
    /// the helper returns NULL (none) when no input was consumed. `line = true`
    /// selects the line helper; false reads to EOF. A non-optional-text result type
    /// is refused. Emission requests an arena and marks the operand effectful;
    /// stdin access and allocation occur only in the generated program.
    fn read_line(&mut self, expr: &HirExpression, line: bool) -> Result<Operand, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("input read without a resolved type"));
        };
        if classify(self.types, ty)? != Ty::Opt(Inner::Text) {
            return Err(unsupported(
                "input read into a slot that is not string ∪ none",
            ));
        }
        self.support.need(Helper::Arena);
        let call = if line {
            "faber_read_line"
        } else {
            "faber_read_all"
        };
        Ok(Operand::new(format!("{call}(faber_a)"), Value::Opt(Inner::Text)).with_effect(true))
    }

    /// Form a scalar borrow's address from a registered local or a genus field.
    /// A borrowing parameter already holds the address and is forwarded unchanged;
    /// another local uses `&`, while a field uses the emitted genus pointer. Unsupported
    /// places, unknown locals, and field lookup failures reject. The result is C source
    /// only: it carries neither a type tag nor an effect flag for evaluating a field base.
    fn caller_address(&mut self, expr: &HirExpression) -> Result<String, CodegenError> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let Some(local) = self.locals.get(def_id) else {
                    return Err(unsupported("ref or mut argument that is not a local"));
                };
                if self.ref_params.contains(def_id) {
                    return Ok(local.name.clone());
                }
                Ok(format!("(&{})", local.name))
            }
            HirExpressionKind::Field(base, name) => {
                let base = self.expr(base)?;
                let field = self.field_of(&base, *name)?;
                Ok(format!("(&({}->{}))", base.text, field.c_name))
            }
            _ => Err(unsupported("ref or mut argument that is not a plain local")),
        }
    }

    /// A call to a function or method the program defines. Arguments are
    /// checked and narrowed to their parameters; the receiver, when there is
    /// one, heads the sequenced operand list and is passed after the optional arena.
    /// Receiver presence is checked against the signature; the caller must supply the
    /// correct receiver carrier. `None` is valid only for functions without a receiver.
    /// Records non-self calls for declaration reachability; errors do not undo that record.
    ///
    /// # Errors
    /// Rejects unknown or generic callees, a receiver-presence mismatch, unsupported
    /// arguments, and any recursive emission or signature conversion failure.
    ///
    /// # Panics
    /// Panics if recorded omission metadata has fewer entries than parameters, or type
    /// and symbol IDs reached during argument emission are outside their arenas.
    pub(crate) fn invoke(
        &mut self,
        def_id: DefId,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let Some(function) = self.functions.get(&def_id) else {
            if self.generics.contains(&def_id) {
                return Err(unsupported("generic function"));
            }
            return Err(unsupported("call to a function outside the program"));
        };
        let (name, params, pointees, omissions, ret, err) = (
            function.name.clone(),
            function.params.clone(),
            function.pointee.clone(),
            function.omissions.clone(),
            function.ret,
            function.err,
        );
        // A call from a function to itself is no use: a function only it
        // calls is as unused as one nothing calls.
        if self.current != Some(def_id) {
            self.called.insert(def_id);
        }
        if receiver.is_some() != function.receiver.is_some() {
            return Err(unsupported("method called without a receiver"));
        }
        self.emit_call(
            &name, &params, &pointees, &omissions, ret, err, receiver, args,
        )
    }

    /// A call to a namespace function another unit defines. The fact carries
    /// the C symbol both sides agreed on and the signature in this unit's
    /// type space; anything this subset cannot call across units refuses by
    /// name. Error channels, optional parameters, and genus-typed signatures are refused.
    /// The first use records an external prototype; subsequent uses of the C symbol
    /// reuse it, so package facts must give that symbol a consistent signature.
    fn invoke_imported(
        &mut self,
        import: crate::CImportedFunction,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if let Some(reason) = import.unsupported_reason {
            return Err(unsupported(reason));
        }
        if import.err.is_some() {
            return Err(unsupported("imported function with an error channel"));
        }
        let mut params = Vec::with_capacity(import.params.len());
        let pointees = import
            .params
            .iter()
            .map(|param| {
                if param.optional {
                    return Err(unsupported("imported function with an optional parameter"));
                }
                let class = match param.mode {
                    radix_types::SemanticParamMode::Ref
                    | radix_types::SemanticParamMode::MutRef => {
                        crate::ty::classify_ref(self.types, param.ty)?.ok_or_else(|| {
                            unsupported("borrowed parameter without a scalar class")
                        })?
                    }
                    _ => classify(self.types, param.ty)?,
                };
                if crate::ty::mentions_genus(class) {
                    return Err(unsupported(
                        "imported function with a genus-typed parameter",
                    ));
                }
                self.need_class(class);
                params.push(class);
                Ok(matches!(
                    param.mode,
                    radix_types::SemanticParamMode::Ref | radix_types::SemanticParamMode::MutRef
                ))
            })
            .collect::<Result<Vec<bool>, CodegenError>>()?;
        let ret = import
            .ret
            .map(|ty| crate::ty::returns(self.types, ty))
            .transpose()?
            .flatten();
        if let Some(class) = ret {
            if crate::ty::mentions_genus(class) {
                return Err(unsupported("imported function with a genus-typed return"));
            }
            self.need_class(class);
        }
        let omissions = vec![Omission::Required; params.len()];
        let used = crate::UsedImport {
            c_name: import.c_name.clone(),
            params: params
                .iter()
                .copied()
                .zip(pointees.iter().copied())
                .collect(),
            ret,
        };
        // The prototype travels with the first use; a second call reuses it.
        let c_name = import.c_name.clone();
        if self.used_import_names.insert(c_name.clone()) {
            self.used_imports.push(used);
        }
        self.emit_call(
            &c_name, &params, &pointees, &omissions, ret, None, None, args,
        )
    }

    /// Emit the shared direct-call ABI for local functions, methods, and imports.
    ///
    /// Arguments are checked against parameter carriers, with the arena first when
    /// enabled and an error channel last when declared. `params` excludes the receiver.
    /// `ret = None` means no normal value; `err = None` means no error channel. The error
    /// payload class is not inspected here: the generated ABI uses `faber_chan`.
    /// `omissions` must have one entry per parameter (indexed directly); a missing
    /// `pointees` entry means by-value. Defaults are emitted in the caller, and the
    /// receiver, when present, precedes explicit arguments in the sequencing list.
    /// All calls are marked effectful, including void calls. Excess or unfillable
    /// arguments reject; recursive argument and channel-binding errors propagate.
    #[allow(clippy::too_many_arguments)]
    fn emit_call(
        &mut self,
        name: &str,
        params: &[Ty],
        pointees: &[bool],
        omissions: &[Omission],
        ret: Option<Ty>,
        err: Option<Ty>,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if args.len() > params.len() {
            return Err(unsupported("call with omitted or extra arguments"));
        }
        let mut operands = Vec::with_capacity(params.len() + 1);
        operands.extend(receiver);
        for (index, param) in params.iter().enumerate() {
            // What fills this argument slot: a given argument, the
            // parameter's default, or none. The runner fills a default at
            // the call site (`lower_direct_call_args`), so the same
            // evaluation happens here, in the caller.
            let (expr, marker) = match args.get(index) {
                Some(arg) => {
                    if arg.name.is_some() || arg.spread {
                        return Err(unsupported("named or spread argument"));
                    }
                    (Some(&arg.expr), arg.marker)
                }
                None => match &omissions[index] {
                    Omission::Required => {
                        return Err(unsupported("call with omitted or extra arguments"));
                    }
                    Omission::Default(default) => (Some(default), None),
                    Omission::Omitted => (None, None),
                },
            };
            let pointer = pointees.get(index).copied().unwrap_or(false);
            operands.push(self.invoke_argument(*param, pointer, expr, marker)?);
        }
        let prelude = self.sequence(&mut operands)?;
        let channel = err.map(|_| {
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            name
        });
        let mut slots = Vec::with_capacity(operands.len() + 2);
        if self.arena {
            slots.push("faber_a".to_owned());
        }
        slots.extend(operands.iter().map(|operand| operand.text.clone()));
        if let Some(channel) = &channel {
            slots.push(format!("&{channel}"));
        }
        let list = slots.join(", ");
        let value = ret.map_or(Value::Void, Value::from);
        let mut call = format!("{name}({list})");
        // A sized result is a C `intN_t`; it widens to the value form the
        // arithmetic and `print` take.
        match ret {
            Some(
                Ty::Sized(IntWidth::U64)
                | Ty::Modular(IntWidth::U64)
                | Ty::Saturating(IntWidth::U64),
            ) => call = format!("((faber_i128){call})"),
            Some(Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_)) => {
                call = format!("((int64_t){call})");
            }
            _ => {}
        }
        // An unhandled text-payload fault aborts with the payload itself, the
        // runner's unhandled form; other payload classes keep the generic trap.
        let unhandled = match err {
            Some(Ty::Text) => {
                let channel_name = channel.as_deref().unwrap_or_default();
                self.support.need(Helper::Trap);
                Some(format!(
                    "faber_abort_dynamic((const char *)({channel_name}).value);"
                ))
            }
            _ => None,
        };
        let has_channel = channel.is_some();
        let text = self.invoke_channel(
            &prelude,
            call,
            value,
            channel.as_deref(),
            unhandled.as_deref(),
        )?;
        // A boolean result carries its own parentheses like every truth operand.
        let text = if value == Value::Truth && prelude.is_empty() && !has_channel {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Lower one argument to a parameter's carrier or address representation.
    /// `expr = None` is an omitted optional slot, filled with none; `pointer` selects
    /// scalar borrowing. A borrowed value without a caller cell uses a compound literal
    /// whose lifetime covers the call. Unsupported places and class mismatches reject.
    /// By-value sized integers get an `argument` store label; optional values settle to
    /// their payload representation before wrapping. Other by-value carriers must already
    /// match, rather than relying on implicit C conversions.
    ///
    /// Address operands use `Value::Void` and start without an effect flag; `sequence`
    /// leaves them inline. This path therefore supplies no ordering guarantee for effects
    /// in an address or compound-literal initializer.
    fn invoke_argument(
        &mut self,
        param: Ty,
        pointer: bool,
        expr: Option<&HirExpression>,
        marker: Option<radix_hir::HirArgMarker>,
    ) -> Result<Operand, CodegenError> {
        let shared = matches!(param, Ty::List(_) | Ty::Genus(_));
        match marker {
            // Lists and genera already alias through their pointer representation; scalars
            // require a pointer parameter to expose the caller's cell. `copy_value` only
            // duplicates its supported list/genus forms; `own` adds no copy.
            Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut)
                if !shared && !pointer =>
            {
                return Err(unsupported(
                    "access marker on an argument that is not a list or genus",
                ));
            }
            Some(radix_hir::HirArgMarker::Axis) => {
                return Err(unsupported(
                    "access marker on an argument that is not a list or genus",
                ));
            }
            _ => {}
        }
        let Some(expr) = expr else {
            if pointer {
                // An omitted `optional` slot: the callee reads a none cell.
                // A compound literal's address lives for the call.
                let none = self.none_of(param)?;
                return Ok(Operand::new(format!("(&{})", none.text), Value::Void));
            }
            return self.none_of(param);
        };
        // A `ref`/`mut` scalar parameter takes the address of the caller's
        // cell (or the pointer a borrowing parameter already holds).
        if pointer {
            if matches!(
                marker,
                Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut)
            ) {
                return Ok(Operand::new(self.caller_address(expr)?, Value::Void));
            }
            // A `ref` parameter called with a value has no caller cell:
            // the runner has nothing to write back, so a compound literal
            // at block scope — which lives for the whole block — is the
            // exact view.
            let class = param;
            let value = self.expr(expr)?;
            let operand = self.settle(value, class)?;
            if operand.value != Value::from(class) {
                return Err(unsupported("value stored without a store check"));
            }
            let c_type = self.c_type(class)?;
            let address = match class {
                Ty::Opt(_) => format!("(&{})", operand.text),
                _ => format!("(&(({c_type}){{ {} }}))", operand.text),
            };
            return Ok(Operand::new(address, Value::Void));
        }
        let mut operand = self.expr(expr)?;
        // Supported mutable aggregates must be duplicated before the callee can alias them.
        if marker == Some(radix_hir::HirArgMarker::Copy) {
            operand = self.copy_value(operand)?;
        }
        // An argument carries no store node in HIR, but the runner checks
        // it as a store and names it `argument`; the C target does the same.
        if let Ty::Sized(width) = param {
            if matches!(operand.value, Value::Int | Value::Exact) && operand.stored != Some(param) {
                operand = self.store_sized(&operand, width, "\"argument\"");
            }
        } else if matches!(param, Ty::Modular(_) | Ty::Saturating(_))
            && matches!(operand.value, Value::Int | Value::Exact)
            && operand.stored != Some(param)
        {
            // Policy words apply their reduction/clamp at the parameter store too.
            // A call argument has no dedicated HIR store node, so normalize it here.
            operand = self.settle(operand, param)?;
        } else if operand.value == Value::Exact && param == Ty::Int {
            if operand.constant.is_some() {
                return Err(unsupported("integer constant beyond i64"));
            }
            operand.text = self.store_exact(&operand, "\"argument\"");
            operand.value = Value::Int;
            operand.narrow = None;
        }
        // A present value passed to an optional parameter is wrapped.
        if matches!(param, Ty::Opt(_)) {
            operand = self.settle(operand, param)?;
        }
        if operand.value != Value::from(param) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(operand)
    }

    /// The failure route for one raised channel fault whose payload is text: the
    /// active handler's channel and its label, else the caller's `faber_e` and
    /// `faber_fail`, else a trap with the payload. Callers place the returned
    /// statements behind their own guard and never assume the route returns. A
    /// handled route names the handler label, so registration in
    /// `channel_handlers` is what makes the enclosing block emit that label.
    pub(crate) fn fault_route(&mut self, payload: &str) -> String {
        if let Some(active_channel) = self.channels.last().cloned() {
            self.channel_handlers.insert(active_channel.clone());
            return format!(
                "{active_channel} = (faber_chan){{true, (const void *)({payload})}}; goto {active_channel}_handler;"
            );
        }
        let caller_has_channel = self
            .current
            .and_then(|current| self.functions.get(&current))
            .is_some_and(|current| current.err.is_some());
        if caller_has_channel {
            return format!(
                "*faber_e = (faber_chan){{true, (const void *)({payload})}}; goto faber_fail;"
            );
        }
        self.support.need(Helper::Trap);
        format!("faber_abort_dynamic({payload});")
    }

    /// Wrap a call with its optional `faber_chan` and preserve the normal result.
    /// `channel = None` only wraps the sequencing prelude. Otherwise a set error first
    /// jumps to the active handler, or propagates to the caller's channel, or traps when
    /// neither exists. A value-returning call is bound before testing the channel so
    /// it runs once; handler labels and trap support are recorded as needed.
    fn invoke_channel(
        &mut self,
        prelude: &str,
        call: String,
        value: Value,
        channel: Option<&str>,
        unhandled: Option<&str>,
    ) -> Result<String, CodegenError> {
        if let Some(channel) = channel {
            let caller_has_channel = self
                .current
                .and_then(|current| self.functions.get(&current))
                .is_some_and(|current| current.err.is_some());
            let failure = if let Some(active_channel) = self.channels.last().cloned() {
                self.channel_handlers.insert(active_channel.clone());
                format!(
                    "if ({channel}.set) {{ {active_channel} = {channel}; goto {active_channel}_handler; }}"
                )
            } else if caller_has_channel {
                format!("if ({channel}.set) {{ *faber_e = {channel}; goto faber_fail; }}")
            } else if let Some(with_payload) = unhandled {
                format!("if ({channel}.set) {with_payload}")
            } else {
                self.support.need(Helper::Trap);
                format!(
                    "if ({channel}.set) {{ {} }}",
                    crate::trap::c_trap_lit(
                        "unhandled error",
                        radix_runtime_contract::trap::TrapKind::ProgramLogic,
                    )
                )
            };
            let channel_init = format!("faber_chan {channel} = {{false, NULL}}; ");
            if value == Value::Void {
                Ok(wrap(
                    &format!("{channel_init}{prelude}"),
                    &format!("{call}; {failure}"),
                ))
            } else {
                let mut result = Operand::new(call, value);
                let declaration = self.bind(&mut result)?;
                Ok(wrap(
                    &format!("{channel_init}{prelude}{declaration}"),
                    &format!("{failure} {}", result.text),
                ))
            }
        } else {
            Ok(wrap(prelude, &call))
        }
    }

    /// Build a left-to-right declaration prelude when sibling effects require ordering.
    ///
    /// C does not order helper or function arguments. With at least two operands and
    /// any `effect` flag, each non-constant bindable operand is rewritten to a temporary
    /// in slice order. The caller must supply source order and emit the returned prelude
    /// with those rewritten texts, normally through `wrap`. An empty string means no
    /// declarations were needed; this is not a claim that the operands cannot trap.
    /// Void and function carriers are left untouched by `bind`. The prelude must stay
    /// in the same lazy branch as its operands: hoisting it would make that work eager.
    ///
    /// # Errors
    /// Propagates C type lookup failures from binding; earlier operands may already have
    /// been rewritten when a later binding fails.
    pub(crate) fn sequence(&mut self, operands: &mut [Operand]) -> Result<String, CodegenError> {
        if operands.len() < 2 || !operands.iter().any(|operand| operand.effect) {
            return Ok(String::new());
        }
        let mut prelude = String::new();
        for operand in operands.iter_mut() {
            if operand.constant.is_none() {
                prelude.push_str(&self.bind(operand)?);
            }
        }
        Ok(prelude)
    }

    /// Return a fresh temporary declaration and rewrite `operand` to read that cell.
    ///
    /// Clears the speculative form because its leaves no longer describe the rewritten
    /// expression. The constant, effect, and store facts are retained; an effect flag can
    /// therefore conservatively trigger another enclosing sequencing step. Void values have
    /// no bindable carrier and return an empty declaration. Function values are bound through
    /// their `faber_fn` struct carrier. Temporary names and runtime type support are recorded
    /// in this emitter. A truth temporary remains parenthesized so statement conditions can
    /// consume it without another syntax wrapper.
    ///
    /// # Errors
    /// Returns a rejection if a collection, optional, or genus C type cannot be spelled.
    pub(crate) fn bind(&mut self, operand: &mut Operand) -> Result<String, CodegenError> {
        let c_type = match operand.value {
            Value::None => "int ".to_owned(),
            Value::Int => "int64_t ".to_owned(),
            Value::Exact => "faber_i128 ".to_owned(),
            Value::Text => "const char *".to_owned(),
            Value::Valor => "faber_valor *".to_owned(),
            Value::Regex => "faber_regex *".to_owned(),
            Value::Match => "faber_match *".to_owned(),
            Value::Truth => {
                self.support.need_bool();
                "bool ".to_owned()
            }
            Value::List(elem) | Value::Set(elem) => self.elem_list_c_pointer(elem)?,
            Value::Tensor(elem) => {
                self.need_class(Ty::Tensor(elem));
                self.c_type(Ty::Tensor(elem))?
            }
            Value::Vector(elem, width) => {
                self.need_class(Ty::Vector(elem, width));
                format!("{} ", self.c_type(Ty::Vector(elem, width))?)
            }
            Value::Map(k, v) => self.map_c_type(k, v)?,
            Value::Float => "double ".to_owned(),
            Value::Float32 => "float ".to_owned(),
            Value::Decimal => {
                self.support.need(Helper::Decimal);
                "faber_dec ".to_owned()
            }
            Value::Opt(inner) => match self.c_type(Ty::Opt(inner)) {
                Ok(c_type) if c_type.ends_with('*') => c_type,
                Ok(c_type) => format!("{c_type} "),
                Err(error) => return Err(error),
            },
            Value::Genus(def_id) => self.c_type(Ty::Genus(def_id))?,
            Value::Record(id) => format!("{} ", self.c_type(Ty::Record(id))?),
            // `Void` also represents call-argument addresses, not a C value to declare.
            Value::Func(_) => "faber_fn ".to_owned(),
            Value::Void => return Ok(String::new()),
        };
        let name = format!("faber_t{}", self.temps);
        self.temps += 1;
        let declaration = format!("{c_type}{name} = {}; ", operand.text);
        operand.text = if operand.value == Value::Truth {
            format!("({name})")
        } else {
            name
        };
        operand.narrow = None;
        Ok(declaration)
    }

    /// Emit an integer constant within the ordinary exact representation cap.
    /// Values in signed 64-bit range use an `int64_t` literal; larger values stay exact
    /// for subsequent arithmetic, comparison, display, or a suitable unsigned store.
    /// This records required runtime types and a fold fact, with a pure fast-form leaf
    /// only for the signed-width case. It performs no destination-specific store check.
    ///
    /// # Errors
    /// Rejects values outside the inclusive representation cap.
    pub(crate) fn int(&mut self, value: i128) -> Result<Operand, CodegenError> {
        if !(CAP_MIN..=CAP_MAX).contains(&value) {
            return Err(unsupported(
                "integer constant beyond the 64-bit representation cap",
            ));
        }
        // The literal spells `INT64_C` / `INT64_MIN` wherever it lands, so it
        // needs `<inttypes.h>` itself, not only when stored or printed.
        let (text, class) = if let Ok(narrow) = i64::try_from(value) {
            self.support.need_ints();
            (c_int64(narrow), Value::Int)
        } else {
            self.support.need(Helper::Types);
            (format!("((faber_i128)UINT64_C({value}))"), Value::Exact)
        };
        let narrow = (class == Value::Int).then(|| Narrow::leaf(&text));
        Ok(Operand {
            text,
            value: class,
            constant: Some(value),
            effect: false,
            narrow,
            stored: None,
        })
    }

    /// A `d64` integer literal: an exact carrier at scale 0, not yet a checked store.
    /// All `u64` payloads fit the decimal's `i128` intermediate; scale-eight storage
    /// range checks happen at a later decimal store rather than during this construction.
    fn decimal_int_literal(&mut self, value: u64) -> Operand {
        self.support.need(Helper::Decimal);
        let text = if let Ok(narrow) = i64::try_from(value) {
            self.support.need_ints();
            c_int64(narrow)
        } else {
            self.support.need(Helper::Types);
            format!("(faber_i128)UINT64_C({value})")
        };
        Operand::new(format!("faber_dec_int({text})"), Value::Decimal)
    }

    /// Parse a `d64` literal's interned digit text directly into its scale-eight carrier.
    /// Rejects text the fixed-point parser cannot represent at `d64` width, without
    /// converting through the potentially rounded binary64 payload of the HIR literal.
    fn decimal_text_literal(
        &mut self,
        symbol: radix_lexer::Symbol,
    ) -> Result<Operand, CodegenError> {
        let raw = self.names.resolve_symbol(symbol);
        let decoded = radix_codegen_shared::unescape_faber_text(raw);
        let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(
            &decoded,
            radix_types::NumericWidth::D64,
        ) else {
            return Err(unsupported("decimal literal outside the d64 range"));
        };
        self.support.need(Helper::Decimal);
        self.support.need_ints();
        Ok(Operand::new(
            format!("faber_dec_of({})", c_int64(carrier)),
            Value::Decimal,
        ))
    }

    /// Negate an exact decimal carrier and preserve its effect flag.
    /// The caller must provide `Value::Decimal`; the runtime helper traps on `i128`
    /// negation overflow rather than overflowing signed C arithmetic.
    fn decimal_negate(&mut self, value: &Operand) -> Operand {
        self.support.need(Helper::Decimal);
        Operand::new(format!("faber_dec_neg({})", value.text), Value::Decimal)
            .with_effect(value.effect)
    }

    /// Lift an integer arithmetic carrier to an exact decimal at scale zero.
    /// Decimal operands pass through unchanged. Integer fold, fast-form, and store facts
    /// are discarded, while effects are preserved; other carriers reject. This does not
    /// round or range-check a `d64` store.
    fn as_decimal(&mut self, value: Operand) -> Result<Operand, CodegenError> {
        match value.value {
            Value::Decimal => Ok(value),
            Value::Int | Value::Exact => {
                self.support.need(Helper::Decimal);
                Ok(Operand::new(
                    format!("faber_dec_int((faber_i128){})", value.text),
                    Value::Decimal,
                )
                .with_effect(value.effect))
            }
            _ => Err(unsupported("decimal operation on a non-numeric value")),
        }
    }

    /// Emit decimal arithmetic and comparisons after lifting integer operands to scale zero.
    /// Helpers operate on integer carriers: division rounds half-even at the larger input
    /// scale, and a later decimal store rounds to scale eight. Comparison uses the runtime's
    /// three-way `faber_dec_cmp`, including its fallback when scale alignment exceeds `i128`.
    /// Non-numeric carriers and unsupported operators reject; carrier overflow traps at runtime.
    fn decimal_binary(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let l = self.as_decimal(l)?;
        let r = self.as_decimal(r)?;
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        self.support.need(Helper::Decimal);
        let name = match op {
            HirBinOp::Add => "faber_dec_add",
            HirBinOp::Sub => "faber_dec_sub",
            HirBinOp::Mul => "faber_dec_mul",
            // Both division spellings use decimal division, not integer-to-float division.
            HirBinOp::Div | HirBinOp::TrueDiv => "faber_dec_div",
            HirBinOp::Mod => "faber_dec_rem",
            HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq => {
                let glyph = match op {
                    HirBinOp::Lt => "<",
                    HirBinOp::Gt => ">",
                    HirBinOp::LtEq => "<=",
                    HirBinOp::GtEq => ">=",
                    HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
                    _ => "!=",
                };
                let call = format!("(faber_dec_cmp({}, {}) {glyph} 0)", l.text, r.text);
                return Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(effect));
            }
            other => return Err(unsupported(binary_name(other))),
        };
        let call = format!("{name}({}, {})", l.text, r.text);
        Ok(Operand::new(wrap(&prelude, &call), Value::Decimal).with_effect(effect))
    }

    /// Emit list membership with operands still in their original source order.
    /// `left_is_list` identifies which already-emitted operand has the supplied element
    /// family. Sequencing happens before the operands are rearranged to the runtime's
    /// `(list, member)` call order. The member must match the element read carrier; classes,
    /// nested lists, and unsupported element suffixes reject. Enum elements compare with the
    /// enum's equality rule, rather than pointer identity for payload-bearing variants.
    /// `negated` complements the single truth result, not the element equality rule.
    fn list_membership(
        &mut self,
        negated: bool,
        list_elem: Elem,
        left_is_list: bool,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let mut prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let (mut list, mut member) = if left_is_list { (l, r) } else { (r, l) };
        if member.value != Value::from(list_elem.ty()) {
            return Err(unsupported(
                "membership of a value of another element class",
            ));
        }
        if let Elem::Genus(def_id) = list_elem {
            let is_enum = self
                .genera
                .get(&def_id)
                .is_some_and(|genus| matches!(&genus.shape, Shape::Enum { .. }));
            if !is_enum {
                return Err(unsupported("membership on a list of genus"));
            }
            self.need_class(Ty::List(list_elem));
            // The loop reads both operands repeatedly. Stabilize them even when their HIR
            // expressions are marked pure: constructing a list or enum payload may allocate.
            prelude.push_str(&self.bind(&mut list)?);
            prelude.push_str(&self.bind(&mut member)?);
            let index = self.temps;
            self.temps += 1;
            let position = format!("faber_i{index}");
            let found = format!("faber_v{index}");
            let item = format!("({})->items[{position}]", list.text);
            let equal = self.enum_equal(def_id, &item, &member.text)?;
            let condition = if equal.starts_with('(') {
                equal
            } else {
                format!("({equal})")
            };
            let call = format!(
                "(__extension__ ({{ bool {found} = false; int64_t {position}; for ({position} = 0; {position} < ({})->len; {position}++) {{ if {condition} {{ {found} = true; break; }} }} {found}; }}))",
                list.text
            );
            let text = if negated { format!("(!{call})") } else { call };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        if matches!(list_elem, Elem::Nested(_)) {
            return Err(unsupported("membership on a nested list"));
        }
        if list_elem == Elem::OptionalInt {
            return Err(unsupported("membership on a list of optionals"));
        }
        self.need_class(Ty::List(list_elem));
        let call = format!(
            "(faber_list_{}_contains({}, {}))",
            self.elem_suffix(list_elem)?,
            list.text,
            member.text
        );
        let text = if negated { format!("(!{call})") } else { call };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Return the list element class; `None` covers a missing type, failed
    /// classification, or a supported non-list type. No diagnostic is emitted here.
    fn list_element(&self, ty: Option<radix_types::TypeId>) -> Option<Elem> {
        match classify(self.types, ty?).ok()? {
            Ty::List(elem) => Some(elem),
            _ => None,
        }
    }

    /// Return the set element class. No diagnostic is emitted for failed classification or
    /// for a supported non-set type.
    fn set_element(&self, ty: Option<radix_types::TypeId>) -> Option<Elem> {
        match classify(self.types, ty?).ok()? {
            Ty::Set(elem) => Some(elem),
            _ => None,
        }
    }

    /// The lifted list operators: `xs + ys`, `2 * xs`, `xs / 10`, the
    /// per-element comparisons `xs ≺ ys` / `xs ≤ 3`, and whole-list `≡`.
    /// Called only when at least one operand is a list; the source HIR types identify
    /// which side supplies the element family. `ty` distinguishes a scalar whole-list
    /// equality result from a lifted list of booleans; absent/unclassifiable result types
    /// are treated as non-list here. Except for membership, only integer and float lists
    /// are admitted. Analysis must already establish compatible element and scalar types;
    /// this path chooses helper families without rechecking every operand combination.
    fn list_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        ty: Option<radix_types::TypeId>,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let left_elem = self.list_element(left.ty);
        let right_elem = self.list_element(right.ty);
        // `x ∈ xs` / `x ∉ xs`: membership is the list family's `contains`, with
        // the member on the value side. The list element class picks the
        // family, so this runs before the numeric-only lift restriction.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            let (list_elem, left_is_list) = match (left_elem, right_elem) {
                (Some(elem), None) => (elem, true),
                (None, Some(elem)) => (elem, false),
                _ => return Err(unsupported("membership without one list operand")),
            };
            return self.list_membership(op == HirBinOp::NotBetween, list_elem, left_is_list, l, r);
        }
        let Some(elem) = left_elem.or(right_elem) else {
            return Err(unsupported("elementwise operator without a list operand"));
        };
        let suffix = match elem {
            Elem::Int => "i64",
            Elem::Float => "f64",
            Elem::Float32 => "f32",
            _ => return Err(unsupported("elementwise operator on a non-numeric list")),
        };
        let result_is_list = ty.is_some_and(|ty| {
            classify(self.types, ty).is_ok_and(|class| matches!(class, Ty::List(_)))
        });
        // Whole-list equality is one `bool` over the element equality; the
        // lifted comparison is a list of `bool`.
        let whole_equality = matches!(
            op,
            HirBinOp::Eq
                | HirBinOp::StrictEq
                | HirBinOp::NotEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) && !result_is_list
            && left_elem.is_some()
            && right_elem.is_some();
        if whole_equality {
            self.support.need(Helper::ListLift);
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let call = format!("faber_list_{suffix}_equal({}, {})", l.text, r.text);
            let negate = matches!(
                op,
                HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq
            );
            let text = if negate { format!("(!{call})") } else { call };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        let op_name = match op {
            HirBinOp::Add => "add",
            HirBinOp::Sub => "sub",
            HirBinOp::Mul => "mul",
            HirBinOp::Div => "div",
            HirBinOp::Lt => "lt",
            HirBinOp::Gt => "gt",
            HirBinOp::LtEq => "le",
            HirBinOp::GtEq => "ge",
            HirBinOp::ApproxEq => "eq",
            HirBinOp::ApproxNotEq => "ne",
            _ => return Err(unsupported(binary_name(op))),
        };
        let side = match (left_elem.is_some(), right_elem.is_some()) {
            (true, true) => "pair",
            (true, false) => "left",
            _ => "right",
        };
        self.support.need(Helper::ListLift);
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let call = format!(
            "faber_list_{suffix}_{op_name}_lift_{side}(faber_a, {}, {})",
            l.text, r.text
        );
        let value = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            Value::List(Elem::Bool)
        } else {
            Value::List(elem)
        };
        Ok(Operand::new(wrap(&prelude, &call), value).with_effect(effect))
    }

    /// Read a registered local, parameter, module constant, or unit enumeration variant.
    /// Scalar borrowing parameters are dereferenced; known immutable integer constants
    /// retain their fold fact. Function paths are handled separately by `path_expression`.
    /// An optional read here keeps the optional cell representation; only `path_expression`
    /// applies guard-based payload narrowing. Reading records no support requirements.
    ///
    /// # Errors
    /// Rejects definitions absent from both local and unit-variant tables.
    pub(crate) fn path(&self, def_id: radix_hir::DefId) -> Result<Operand, CodegenError> {
        match self.locals.get(&def_id) {
            Some(local) => {
                // A `ref`/`mut` scalar parameter is a pointer to the caller's
                // cell; a read goes through it.
                let cell = if self.ref_params.contains(&def_id) {
                    format!("(*{})", local.name)
                } else {
                    local.name.clone()
                };
                let mut operand = Self::cell_read(&cell, local.ty);
                operand.constant = local.constant;
                Ok(operand)
            }
            None => self
                .unit_variant(def_id)
                .ok_or_else(|| unsupported("reference to a name that is not a local")),
        }
    }

    /// A read of a cell of class `ty`, written `cell` in C. A sized integer
    /// widens to the value form the arithmetic takes: `int64_t`, or an exact
    /// value for `u64`. `cell` must already be valid C source with any required
    /// dereference. This records no support requirements or store proof; callers arrange
    /// declarations. Ordinary signed and small sized cells get a speculative leaf;
    /// callers must clear it if evaluating `cell` is effectful. Modular and saturating
    /// cells do not get one because their operations must precede normalization.
    pub(crate) fn cell_read(cell: &str, ty: Ty) -> Operand {
        match ty {
            // A truth operand carries its own parentheses.
            Ty::Bool => Operand::new(format!("({cell})"), Value::Truth),
            Ty::Sized(IntWidth::U64) => Operand::new(format!("((faber_i128){cell})"), Value::Exact),
            Ty::Sized(_) => {
                let text = format!("((int64_t){cell})");
                let mut operand = Operand::new(text.clone(), Value::Int);
                operand.narrow = Some(Narrow::leaf(&text));
                operand
            }
            Ty::Int => {
                let mut operand = Operand::new(cell.to_owned(), Value::Int);
                operand.narrow = Some(Narrow::leaf(cell));
                operand
            }
            // A stored decimal is a `faber_dec` pair at scale 8; a read is the
            // pair itself.
            Ty::Decimal => Operand::new(cell.to_owned(), Value::Decimal),
            // A modular or saturating word reads widened like a sized integer,
            // but with no `int64_t` fast path: its arithmetic must stay exact
            // until the store reduces or clamps.
            Ty::Modular(IntWidth::U64) | Ty::Saturating(IntWidth::U64) => {
                Operand::new(format!("((faber_i128){cell})"), Value::Exact)
            }
            Ty::Modular(_) | Ty::Saturating(_) => {
                Operand::new(format!("((int64_t){cell})"), Value::Int)
            }
            other => Operand::new(cell.to_owned(), other.into()),
        }
    }

    /// Emit a regex literal as an arena-owned carrier. The literal retains its
    /// source pattern and trailing flags; scanning records translated text or a
    /// deferred diagnostic without rejecting malformed check-only literals.
    fn regex_literal(
        &mut self,
        pattern: radix_lexer::Symbol,
        flags: Option<radix_lexer::Symbol>,
    ) -> Result<Operand, CodegenError> {
        let pattern = self.names.resolve_symbol(pattern);
        let flags = flags.map_or_else(String::new, |symbol| {
            self.names.resolve_symbol(symbol).to_owned()
        });
        let pattern = c_string(pattern)?;
        let flags = c_string(&flags)?;
        self.support.need(Helper::Regex);
        Ok(Operand::new(
            format!("faber_regex_literal(faber_a, {pattern}, {flags})"),
            Value::Regex,
        )
        .with_effect(true))
    }

    /// Emit an ordinary literal after type-specific cases have been handled.
    /// Text symbols use the matching name catalog's interner; decoded text goes through
    /// the static literal pool. Big integers and JSON values reject; regexes are
    /// handled by `regex_literal`, and embedded NULs reject.
    fn literal(&mut self, literal: &HirLiteral) -> Result<Operand, CodegenError> {
        match literal {
            HirLiteral::Int(value) => self.int(i128::from(*value)),
            // `ascii` is an ASCII-only text; the bytes are the same counted
            // UTF-8 value a `string` literal is.
            HirLiteral::String(symbol) | HirLiteral::Ascii(symbol) => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                Ok(Operand::new(self.text_literal(&decoded)?, Value::Text))
            }
            // Every truth operand carries its own parentheses, so `if` and
            // `while` write it bare: `while (1)`, `if (a < b)`. Adding a second
            // pair would trip clang's `-Wparentheses-equality` on `((a == b))`.
            HirLiteral::Bool(value) => Ok(Operand::new(
                if *value { "(1)" } else { "(0)" }.to_owned(),
                Value::Truth,
            )),
            HirLiteral::BigInt(_) => Err(unsupported("integer literal beyond u64")),
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                Ok(self.float_literal(*value))
            }
            // `|de ad be ef|`: a byte-buffer literal. The front end already
            // validated the hex payload, so the bytes decode here and are
            // stored faithfully as a fresh byte list.
            HirLiteral::Octeti(symbol) => self.bytes_literal(*symbol),
            HirLiteral::JsonValor(_) => Err(unsupported("json literal")),
            HirLiteral::Regex(pattern, flags) => self.regex_literal(*pattern, *flags),
            // `null` against the `none` type: the only value, carried as a
            // dummy 0 that prints as the locale's none word.
            HirLiteral::Nil => Ok(Operand::new("(0)".to_owned(), Value::None)),
        }
    }

    /// Emit unary operations with carrier-specific overflow and width behavior.
    /// Raw-bits complement is width-preserving and handled before integer promotion;
    /// other raw-bits unary operations reject. Integer negation and complement fold when
    /// known, otherwise use capped or modular-wide helpers rather than signed C overflow.
    /// Decimal and float negation delegate to their carrier helpers. Logical negation
    /// requires a truth carrier. All successful runtime forms preserve the operand effect;
    /// bad carriers, unsupported bits operations, and out-of-cap integer folds reject.
    fn unary(&mut self, op: HirUnOp, operand: &HirExpression) -> Result<Operand, CodegenError> {
        let bits_width = operand
            .ty
            .and_then(|ty| match classify(self.types, ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        if let Some(width) = bits_width
            && op == HirUnOp::BitNot
        {
            let inner = self.expr(operand)?;
            let cell = int_width_of_bits(width).c_type();
            let text = format!("(({cell})(~({cell}){}))", inner.text);
            return Ok(Operand::new(text, Value::from(Ty::Bits(width))).with_effect(inner.effect));
        }
        // Negation remains refused: raw bits have no arithmetic, and the
        // existing construct name is retained for every unsupported unary op.
        crate::ty::refuse_bits_operand(self.types, operand.ty, "bitwise operator on raw bits")?;
        let wide = operand.ty.is_some_and(|ty| {
            self.modular_mode == ModularMode::PreserveWide
                && matches!(classify(self.types, ty), Ok(Ty::Modular(_)))
        });
        let inner = self.expr(operand)?;
        if matches!(inner.value, Value::Vector(..)) {
            return Err(unsupported("vector lane lift outside the C carrier subset"));
        }
        match op {
            HirUnOp::Neg if matches!(inner.value, Value::Float | Value::Float32) => {
                Ok(Self::float_negate(&inner))
            }
            HirUnOp::Neg if inner.value == Value::Decimal => Ok(self.decimal_negate(&inner)),
            HirUnOp::Neg if !inner.is_integer() => Err(unsupported("negation of a non-integer")),
            HirUnOp::Neg => {
                if let Some(value) = inner.constant {
                    return self.int(-value);
                }
                if wide {
                    self.support.need(Helper::Wide);
                    return Ok(Operand::new(
                        format!("faber_sub_wide(0, {})", inner.text),
                        Value::Exact,
                    )
                    .with_effect(inner.effect));
                }
                self.support.need(Helper::Sub);
                let narrow = inner
                    .narrow
                    .as_ref()
                    .map(|n| Narrow::join(Helper::SubO, &Narrow::leaf("INT64_C(0)"), n));
                let mut operand =
                    Operand::new(format!("faber_sub(0, {})", inner.text), Value::Exact)
                        .with_effect(inner.effect);
                operand.narrow = narrow;
                Ok(operand)
            }
            HirUnOp::Not if inner.value == Value::Truth => {
                Ok(Operand::new(format!("(!{})", inner.text), Value::Truth)
                    .with_effect(inner.effect))
            }
            HirUnOp::Not => Err(unsupported("logical not of a non-boolean")),
            HirUnOp::BitNot => {
                if !inner.is_integer() {
                    return Err(unsupported("bitwise not of a non-integer"));
                }
                if wide {
                    self.support.need(Helper::Wide);
                    return Ok(Operand::new(
                        format!("faber_bit_not_wide({})", inner.text),
                        Value::Exact,
                    )
                    .with_effect(inner.effect));
                }
                if let Some(value) = inner.constant {
                    return self.int(!value);
                }
                self.support.need(Helper::Bitwise);
                Ok(
                    Operand::new(format!("faber_bit_not({})", inner.text), Value::Exact)
                        .with_effect(inner.effect),
                )
            }
        }
    }

    /// Route a binary operator without losing lazy evaluation or operand-family facts.
    /// None tests, coalescing, ranges, and raw bits precede general operand emission;
    /// list, map, decimal, and float routes precede ordinary scalar integer handling.
    /// `ty` is the optional analyzed result type, used for list results and modular mode.
    fn binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        ty: Option<radix_types::TypeId>,
    ) -> Result<Operand, CodegenError> {
        // `x ≡ null` and `null ≡ x` test for none like `x is none`.
        let equality = match op {
            HirBinOp::Is | HirBinOp::Eq | HirBinOp::StrictEq => Some(true),
            HirBinOp::IsNot | HirBinOp::NotEq | HirBinOp::StrictNotEq => Some(false),
            _ => None,
        };
        if let Some(is_none) = equality {
            if Self::is_none_literal(right) {
                return self.none_test(is_none, left);
            }
            if Self::is_none_literal(left) {
                return self.none_test(is_none, right);
            }
        }
        if op == HirBinOp::Coalesce {
            return self.coalesce(left, right);
        }
        let left_instans = left
            .ty
            .and_then(|ty| crate::ty::instans_precision(self.types, ty));
        let right_instans = right
            .ty
            .and_then(|ty| crate::ty::instans_precision(self.types, ty));
        if left_instans.is_some() || right_instans.is_some() {
            let (Some(left_precision), Some(right_precision)) = (left_instans, right_instans)
            else {
                return Err(unsupported("comparison of an instant with a non-instant"));
            };
            return self.instans_binary(op, left, right, left_precision, right_precision);
        }
        // `x ∈ a‥b` / `x ∈ a…b`: range membership, before the range value is
        // evaluated as an expression.
        if matches!(op, HirBinOp::InRange | HirBinOp::NotInRange) {
            return self.range_membership(op == HirBinOp::NotInRange, left, right);
        }
        let left_bits = left.ty.and_then(|ty| match classify(self.types, ty).ok()? {
            Ty::Bits(width) => Some(width),
            _ => None,
        });
        let right_bits = right
            .ty
            .and_then(|ty| match classify(self.types, ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        if left_bits.is_some() || right_bits.is_some() {
            return self.bits_binary(op, left, right, left_bits, right_bits);
        }
        let checked_operands = matches!(
            op,
            HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
        );
        let l = if checked_operands {
            self.checked_expr(left)?
        } else {
            self.expr(left)?
        };
        let r = if checked_operands {
            self.checked_expr(right)?
        } else {
            self.expr(right)?
        };
        if matches!(l.value, Value::Tensor(_)) || matches!(r.value, Value::Tensor(_)) {
            return self.tensor_binary(op, left, right, l, r);
        }
        if matches!(l.value, Value::Vector(..)) || matches!(r.value, Value::Vector(..)) {
            return Err(unsupported("vector lane lift outside the C carrier subset"));
        }
        // `≈` / `≉` is tolerance equality over either family, never the C `==`
        // a float operand would make it.
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
            return self.fuzzy(op, l, r);
        }
        if self.list_element(left.ty).is_some() || self.list_element(right.ty).is_some() {
            return self.list_binary(op, left, right, ty, l, r);
        }
        // Sets use a list carrier too, but their runtime membership helper preserves the set's
        // indexed equality contract. Route them separately from list containment.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            match (self.set_element(left.ty), self.set_element(right.ty)) {
                (Some(elem), None) => {
                    return self.set_membership(op == HirBinOp::NotBetween, elem, true, l, r);
                }
                (None, Some(elem)) => {
                    return self.set_membership(op == HirBinOp::NotBetween, elem, false, l, r);
                }
                _ => {}
            }
        }
        // `k ∈ m` / `k ∉ m`: key membership. A map operand is not a list, so
        // this runs before the scalar paths reject the op.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween)
            && let Some((k, v)) = crate::map::map_class(self.types, left.ty)
                .or_else(|| crate::map::map_class(self.types, right.ty))
        {
            let map_is_left = crate::map::map_class(self.types, left.ty).is_some();
            return self.map_membership(op == HirBinOp::NotBetween, k, v, map_is_left, l, r);
        }
        if l.value == Value::Decimal || r.value == Value::Decimal {
            return self.decimal_binary(op, l, r);
        }
        let float_operand = matches!(l.value, Value::Float | Value::Float32)
            || matches!(r.value, Value::Float | Value::Float32);
        if float_operand || op == HirBinOp::TrueDiv {
            // Narrow integer true division requires a binary32 result. This route
            // still uses the binary64 integer helper, so reject those inputs even
            // though ordinary binary32 float operations are supported elsewhere.
            if op == HirBinOp::TrueDiv
                && (Self::narrow_width(self.types, left.ty)
                    || Self::narrow_width(self.types, right.ty))
            {
                return Err(unsupported("true division of 8- or 16-bit operands (f32)"));
            }
            return self.float_binary(op, l, r);
        }
        // A word operand runs in the modular ring, whose reduction is the
        // identity inside the exact window, so the helpers agree with the
        // ether there. Division and remainder must keep the modular helper even
        // when an unstored expression checks its result bounds: its zero divisor
        // must trap as the modular failure the runner reports.
        let modular = |t: Option<radix_types::TypeId>| {
            t.is_some_and(|t| matches!(classify(self.types, t), Ok(Ty::Modular(_))))
        };
        let modular_origin = modular(ty) || modular(left.ty) || modular(right.ty);
        let wide = self.modular_mode == ModularMode::PreserveWide && modular_origin;
        match op {
            HirBinOp::Add if l.value == Value::Text && r.value == Value::Text => self.concat(l, r),
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul => self.arithmetic(op, l, r, wide),
            HirBinOp::Div | HirBinOp::Mod => self.arithmetic(op, l, r, wide || modular_origin),
            HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => self.bitwise(op, l, r, wide),
            // `≅` / `≇` is exact value equality, including across families.
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq => self.comparison(op, l, r),
            HirBinOp::And | HirBinOp::Or => Self::logical(op, &l, &r),
            other => Err(unsupported(binary_name(other))),
        }
    }

    /// Compare instant epoch-nanosecond carriers at the coarser declared precision.
    ///
    /// The runtime comparison uses floor buckets, so pre-epoch instants follow the same
    /// Euclidean truncation rule as the shared instant contract. Both operands are sequenced
    /// before the helper call, preserving ordinary expression effects.
    fn instans_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        left_precision: u8,
        right_precision: u8,
    ) -> Result<Operand, CodegenError> {
        let glyph = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
            other => return Err(unsupported(binary_name(other))),
        };
        let mut operands = [self.expr(left)?, self.expr(right)?];
        if operands.iter().any(|operand| operand.value != Value::Int) {
            return Err(unsupported("comparison of non-instant carriers"));
        }
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        self.support.need_ints();
        let text = format!(
            "(faber_instans_compare({}, {left_precision}, {}, {right_precision}) {glyph} 0)",
            l.text, r.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Emit width-preserving raw-bits logic, shifts, and unsigned comparisons.
    /// Non-shift operands must have the same bits width; shifts require a bits left
    /// operand and an integer count. Runtime shift helpers trap on negative counts and
    /// return zero for counts at least the bits width, avoiding undefined C shifts.
    /// Missing widths are represented by `None`; the caller enters this route only when
    /// at least one operand has a bits width. Arithmetic and other operators reject
    /// before entering ordinary integer handling. Results keep the bits read carrier,
    /// or a truth carrier for the supported unsigned comparisons.
    fn bits_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        left_width: Option<BitsWidth>,
        right_width: Option<BitsWidth>,
    ) -> Result<Operand, CodegenError> {
        if matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod
        ) {
            crate::ty::refuse_bits_operand(self.types, left.ty, "arithmetic on raw bits")?;
            crate::ty::refuse_bits_operand(self.types, right.ty, "arithmetic on raw bits")?;
            return Err(unsupported("arithmetic on raw bits"));
        }

        let shift = matches!(op, HirBinOp::Shl | HirBinOp::Shr);
        let width = if shift {
            match (left_width, right_width) {
                (Some(width), None) => {
                    let count_is_integer = right.ty.is_some_and(|ty| {
                        matches!(
                            classify(self.types, ty),
                            Ok(Ty::Int | Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_))
                        )
                    });
                    if !count_is_integer {
                        return Err(unsupported("bitwise operator on raw bits"));
                    }
                    width
                }
                _ => return Err(unsupported("bitwise operator on raw bits")),
            }
        } else {
            match (left_width, right_width) {
                (Some(left), Some(right)) if left == right => left,
                _ => return Err(unsupported("bitwise operator on raw bits")),
            }
        };

        let bitwise = matches!(op, HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor);
        let comparison = matches!(
            op,
            HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
        );
        if !shift && !bitwise && !comparison {
            return Err(unsupported("bitwise operator on raw bits"));
        }

        let mut operands = [self.expr(left)?, self.expr(right)?];
        let prelude = self.sequence(&mut operands)?;
        let effect = operands.iter().any(|operand| operand.effect);
        let [l, r] = operands;
        let cell = int_width_of_bits(width).c_type();
        let body = match op {
            HirBinOp::BitAnd => format!("(({cell})({} & {}))", l.text, r.text),
            HirBinOp::BitOr => format!("(({cell})({} | {}))", l.text, r.text),
            HirBinOp::BitXor => format!("(({cell})({} ^ {}))", l.text, r.text),
            HirBinOp::Shl | HirBinOp::Shr => {
                let width_name = match width {
                    BitsWidth::B8 => "b8",
                    BitsWidth::B16 => "b16",
                    BitsWidth::B32 => "b32",
                    BitsWidth::B64 => "b64",
                };
                let direction = if op == HirBinOp::Shl { "shl" } else { "shr" };
                format!(
                    "faber_bits_{direction}_{width_name}({}, {})",
                    l.text, r.text
                )
            }
            HirBinOp::Eq | HirBinOp::StrictEq => format!("({} == {})", l.text, r.text),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => format!("({} != {})", l.text, r.text),
            HirBinOp::Lt => format!("({} < {})", l.text, r.text),
            HirBinOp::Gt => format!("({} > {})", l.text, r.text),
            HirBinOp::LtEq => format!("({} <= {})", l.text, r.text),
            HirBinOp::GtEq => format!("({} >= {})", l.text, r.text),
            _ => return Err(unsupported("bitwise operator on raw bits")),
        };
        let value = if comparison {
            Value::Truth
        } else {
            Value::from(Ty::Bits(width))
        };
        Ok(Operand::new(wrap(&prelude, &body), value).with_effect(effect))
    }

    /// Probe the 8- and 16-bit sized integer classes refused by true-division dispatch.
    /// Missing types and classification errors give `false`, not a diagnostic; this
    /// probe is not a general validation of either operand's numeric class.
    fn narrow_width(types: &radix_types::TypeTable, ty: Option<radix_types::TypeId>) -> bool {
        matches!(
            ty.and_then(|ty| classify(types, ty).ok()),
            Some(Ty::Sized(
                IntWidth::I8 | IntWidth::I16 | IntWidth::U8 | IntWidth::U16
            ))
        )
    }

    /// Fold integer arithmetic when both values are known, otherwise select runtime helpers.
    /// `wide` selects modular intermediate helpers only on the runtime path; folded results
    /// still pass through `int` and its cap. With two constants, an `i128` overflow and a
    /// result outside the cap reject, while a constant zero divisor reaches the runtime
    /// helper and faults as the runner does. Both operands must be integer carriers;
    /// earlier dispatch owns text concatenation, decimal operations, and float arithmetic.
    fn arithmetic(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            return Err(unsupported("arithmetic on text or a boolean"));
        }
        let (fold, helper, name): (Fold, Helper, &str) = match op {
            HirBinOp::Add => (i128::checked_add, Helper::Add, "faber_add"),
            HirBinOp::Sub => (i128::checked_sub, Helper::Sub, "faber_sub"),
            HirBinOp::Mul => (i128::checked_mul, Helper::Mul, "faber_mul"),
            HirBinOp::Div => (floor_div, Helper::Div, "faber_div"),
            HirBinOp::Mod => (floor_mod, Helper::Rem, "faber_rem"),
            other => return Err(unsupported(binary_name(other))),
        };
        let (helper, name) = if wide {
            let name = match op {
                HirBinOp::Add => "faber_add_wide",
                HirBinOp::Sub => "faber_sub_wide",
                HirBinOp::Mul => "faber_mul_wide",
                HirBinOp::Div => "faber_div_wide",
                _ => "faber_rem_wide",
            };
            (Helper::Wide, name)
        } else {
            (helper, name)
        };
        let (Some(a), Some(b)) = (l.constant, r.constant) else {
            return self.runtime_arithmetic(op, helper, name, l, r, wide);
        };
        // A constant zero divisor still faults at run time: the runner runs
        // the division and reports it, so folding must not turn it into an
        // emission refusal. Send the pair through the runtime helper.
        if b == 0 && matches!(op, HirBinOp::Div | HirBinOp::Mod) {
            return self.runtime_arithmetic(op, helper, name, l, r, wide);
        }
        match fold(a, b) {
            Some(value) => self.int(value),
            None => Err(unsupported(
                "integer constant beyond the 64-bit representation cap",
            )),
        }
    }

    /// `x ∈ a‥b` (end excluded) / `x ∈ a…b` (end included): an integer is in
    /// an integer range when `a <= x` and, per the range's kind, `x` is below
    /// or at most `b`. `∉` negates the whole test. Requires an `Intervallum` HIR node
    /// without a step and integer value/endpoints; other forms reject. The sequencing
    /// list places the tested value before the start and end expressions. The value text
    /// occurs in both comparisons unless sequencing binds it; this helper does not force
    /// a temporary when all operands lack effect flags.
    fn range_membership(
        &mut self,
        negate: bool,
        value: &HirExpression,
        range: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Intervallum {
            start,
            end,
            step,
            kind,
        } = &range.kind
        else {
            return Err(unsupported("membership over a value that is not a range"));
        };
        if step.is_some() {
            return Err(unsupported("range membership with a step"));
        }
        let mut operands = [self.expr(value)?, self.expr(start)?, self.expr(end)?];
        if operands
            .iter()
            .any(|operand| !matches!(operand.value, Value::Int | Value::Exact))
        {
            return Err(unsupported("range membership over a non-integer"));
        }
        let prelude = self.sequence(&mut operands)?;
        let effect = operands.iter().any(|operand| operand.effect);
        let [x, low, high] = operands;
        // Comparing endpoints directly avoids an overflowing range-length subtraction.
        let lower = format!("({} <= {})", low.text, x.text);
        let upper = match kind {
            radix_hir::HirRangeKind::Exclusive => format!("({} < {})", x.text, high.text),
            radix_hir::HirRangeKind::Inclusive => format!("({} <= {})", x.text, high.text),
        };
        let text = format!("({lower} && {upper})");
        let text = if negate { format!("(!{text})") } else { text };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Emit relative-tolerance equality (`≈` / `≉`), not exact value equality (`≅`).
    /// Integer pairs use the exact integer tolerance helper; float pairs use the left
    /// carrier's width, not a general promotion rule. Mixed integer/float pairs cast the
    /// integer to the float width. Analysis must already establish numeric operands:
    /// the mixed branch tests for an integer, not the other operand's float class.
    /// Helpers implement the relative `1e-9` rule; only `FuzzyNotEq` negates the result.
    fn fuzzy(
        &mut self,
        op: HirBinOp,
        mut l: Operand,
        mut r: Operand,
    ) -> Result<Operand, CodegenError> {
        let is_float = |value: Value| matches!(value, Value::Float | Value::Float32);
        let name = if l.is_integer() && r.is_integer() {
            "faber_approx_int"
        } else if is_float(l.value) && is_float(r.value) {
            if l.value == Value::Float32 {
                "faber_approx_f32"
            } else {
                "faber_approx_f64"
            }
        } else if l.is_integer() || r.is_integer() {
            // An integer against a float joins the float's width: the runner
            // converts the integer to the joined width before the rule.
            let is32 = (is_float(l.value) && l.value == Value::Float32)
                || (is_float(r.value) && r.value == Value::Float32);
            let cast = if is32 { "float" } else { "double" };
            if l.is_integer() {
                l.text = format!("(({cast}){})", l.text);
            }
            if r.is_integer() {
                r.text = format!("(({cast}){})", r.text);
            }
            if is32 {
                "faber_approx_f32"
            } else {
                "faber_approx_f64"
            }
        } else {
            return Err(unsupported(
                "approximate equality between different classes",
            ));
        };
        self.support.need(Helper::Approx);
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let call = format!("{name}({}, {})", l.text, r.text);
        let text = if op == HirBinOp::FuzzyNotEq {
            format!("(!{call})")
        } else {
            call
        };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Bitwise `∧ ∨ ⊻` and the shifts `⇐ ⇒`. All of them are exact and
    /// range-checked on the ordinary integer path, so there is no `int64_t` fast path:
    /// two's complement on the exact window can leave the cap. `wide` selects modular
    /// runtime helpers; a constant pair still folds through the capped backstop. Failed
    /// folds reject at emission time; dynamic bad counts and out-of-cap ordinary results
    /// trap in runtime helpers. Non-integer carriers and unrelated operators reject.
    fn bitwise(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            return Err(unsupported(binary_name(op)));
        }
        let name = match op {
            HirBinOp::BitAnd if wide => "faber_bit_and_wide",
            HirBinOp::BitOr if wide => "faber_bit_or_wide",
            HirBinOp::BitXor if wide => "faber_bit_xor_wide",
            HirBinOp::BitAnd => "faber_bit_and",
            HirBinOp::BitOr => "faber_bit_or",
            HirBinOp::BitXor => "faber_bit_xor",
            HirBinOp::Shl if wide => "faber_shl_wide",
            HirBinOp::Shr if wide => "faber_shr_wide",
            HirBinOp::Shl => "faber_shl",
            HirBinOp::Shr => "faber_shr",
            other => return Err(unsupported(binary_name(other))),
        };
        let (Some(a), Some(b)) = (l.constant, r.constant) else {
            self.support.need(Helper::Bitwise);
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
            return Ok(Operand::new(text, Value::Exact).with_effect(effect));
        };
        match fold_bitwise(op, a, b) {
            Some(value) => self.int(value),
            // A pair the folder cannot hold (a shift past the exact window, a
            // negative count) still runs: the runner evaluates it and faults,
            // so the pair reaches the same runtime helper a dynamic operand
            // pair takes.
            None => {
                self.support.need(Helper::Bitwise);
                let effect = l.effect || r.effect;
                let mut operands = [l, r];
                let prelude = self.sequence(&mut operands)?;
                let [l, r] = operands;
                let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
                Ok(Operand::new(text, Value::Exact).with_effect(effect))
            }
        }
    }

    /// Arithmetic with at least one runtime operand. Division and remainder
    /// of an `int64_t` by a constant other than 0 and -1 stay in `int64_t`
    /// because neither a zero divisor nor `INT64_MIN / -1` can occur. Other exact
    /// operations carry a 64-bit fast form when both operands are pure narrow expressions.
    /// A variable remainder retries exactly for a zero divisor or `INT64_MIN % -1`;
    /// modular `wide` operations bypass both fast forms.
    fn runtime_arithmetic(
        &mut self,
        op: HirBinOp,
        helper: Helper,
        name: &str,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        if wide {
            self.support.need(helper);
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
            return Ok(Operand::new(text, Value::Exact).with_effect(effect));
        }
        let floor = match op {
            HirBinOp::Div => Some(Helper::FdivI64),
            HirBinOp::Mod => Some(Helper::FmodI64),
            _ => None,
        };
        let safe_divisor = r
            .constant
            .is_some_and(|c| c != 0 && c != -1 && i64::try_from(c).is_ok());
        if let Some(floor) = floor
            && safe_divisor
            && l.value == Value::Int
        {
            self.support.need(floor);
            let text = Narrow::join(floor, &Narrow::leaf(&l.text), &Narrow::leaf(&r.text)).text;
            let narrow = match (&l.narrow, &r.narrow) {
                (Some(ln), Some(rn)) => Some(Narrow::join(floor, ln, rn)),
                _ => None,
            };
            let mut operand = Operand::new(text, Value::Int).with_effect(effect);
            operand.narrow = narrow;
            return Ok(operand);
        }
        self.support.need(helper);
        let fast = match op {
            HirBinOp::Add => Some(Helper::AddO),
            HirBinOp::Sub => Some(Helper::SubO),
            HirBinOp::Mul => Some(Helper::MulO),
            _ if safe_divisor => floor,
            HirBinOp::Mod => Some(Helper::FmodO),
            _ => None,
        };
        let narrow = match (fast, &l.narrow, &r.narrow) {
            (Some(fast), Some(ln), Some(rn)) if !effect => Some(Narrow::join(fast, ln, rn)),
            _ => None,
        };
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
        let mut operand = Operand::new(text, Value::Exact).with_effect(effect);
        operand.narrow = narrow;
        Ok(operand)
    }

    /// Narrow an exact runtime value into an `int64_t` cell. With a fast form
    /// the value is computed in `int64_t` first, and a flagged retry re-evaluates
    /// it exactly through `faber_store_i64`; the expression is required to be pure
    /// whenever it carries `narrow`, so evaluating it twice cannot show.
    /// `value` must be an integer carrier; `at` is a C string expression naming the
    /// store in a runtime range failure. Requests store and fast-form helpers.
    pub(crate) fn store_exact(&mut self, value: &Operand, at: &str) -> String {
        self.support.need(Helper::StoreI64);
        let exact = format!("faber_store_i64({}, {at})", value.text);
        self.fast_or(value, exact)
    }

    /// An exact value that reached an `int` cell with no store node: narrow it
    /// to signed 64-bit range with `faber_fit_i64`. The caller must already know an
    /// `int` is required; this function does not inspect the expression's semantic type.
    /// Non-exact carriers pass through unchanged for the caller to validate.
    ///
    /// # Errors
    /// Rejects any exact constant rather than emitting a fit check for it; this path
    /// expects dynamic exact intermediates. Dynamic overflow is a generated runtime trap.
    pub(crate) fn fit(&mut self, value: Operand) -> Result<Operand, CodegenError> {
        if value.value != Value::Exact {
            return Ok(value);
        }
        if value.constant.is_some() {
            return Err(unsupported("integer constant beyond i64"));
        }
        self.support.need(Helper::FitI64);
        let exact = format!("faber_fit_i64({})", value.text);
        let text = self.fast_or(&value, exact);
        Ok(Operand::new(text, Value::Int).with_effect(value.effect))
    }

    /// Evaluate a speculative `int64_t` form, using `exact` when a helper flags a retry.
    /// `exact` is already-emitted C source including the consumer's store or fit check.
    /// The local `faber_o` flag accumulates retries across the fast-form tree; the C
    /// conditional prevents eager evaluation of the fallback. This is safe only under
    /// the operand's no-visible-effects invariant, since flagged work is re-evaluated.
    /// Without a fast form, returns `exact` unchanged and requests no extra helpers.
    fn fast_or(&mut self, value: &Operand, exact: String) -> String {
        let Some(narrow) = &value.narrow else {
            return exact;
        };
        for helper in &narrow.helpers {
            self.support.need(*helper);
        }
        format!(
            "(__extension__ ({{ int faber_o = 0; int64_t faber_r = {}; faber_o ? {exact} : faber_r; }}))",
            narrow.text
        )
    }

    /// Emit the supported aggregate duplication for a value-side `copy` marker.
    ///
    /// Lists of non-genus elements and enums use the list family's shallow copy helper; class lists
    /// generate a per-element deep copy through each class's helper. Standalone classes request a
    /// generated field-copy helper. Other carriers pass through unchanged, including optionals,
    /// sets, and maps: this is not a recursive clone of every pointer representation. The source
    /// occurs once in generated calls, and its effect flag is preserved; allocation alone does not
    /// add a sequencing flag.
    ///
    /// # Errors
    /// Rejects unregistered genera and unsupported list family suffixes.
    pub(crate) fn copy_value(&mut self, value: Operand) -> Result<Operand, CodegenError> {
        let effect = value.effect;
        match value.value {
            Value::List(elem) => {
                self.support.need(Helper::Arena);
                if let Elem::Genus(def_id) = elem {
                    let Some(genus) = self.genera.get(&def_id) else {
                        return Err(unsupported("copy of a genus outside the program"));
                    };
                    if matches!(&genus.shape, Shape::Class) {
                        let c_name = genus.c_name.clone();
                        self.copies.push(def_id);
                        self.support
                            .need(Helper::List(elem, crate::helpers::ListOp::New));
                        let list_ptr = self.elem_list_c_pointer(elem)?;
                        let suffix = self.elem_suffix(elem)?;
                        let source = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let duplicate = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let index = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let text = format!(
                            "(__extension__ ({{ {list_ptr} {source} = ({}); \\
                         {list_ptr} {duplicate} = faber_list_{suffix}_new(faber_a, {source}->len); \\
                         for (int64_t {index} = 0; {index} < {source}->len; {index}++) {{ \\
                         {duplicate}->items[{index}] = {c_name}_copy(faber_a, {source}->items[{index}]); }} \\
                         {duplicate}->len = {source}->len; {duplicate}; }}))",
                            value.text
                        );
                        return Ok(Operand::new(text, Value::List(elem)).with_effect(effect));
                    }
                }
                self.support
                    .need(Helper::List(elem, crate::helpers::ListOp::Of));
                let text = format!(
                    "faber_list_{}_copy(faber_a, {})",
                    self.elem_suffix(elem)?,
                    value.text
                );
                Ok(Operand::new(text, Value::List(elem)).with_effect(effect))
            }
            Value::Genus(def_id) => {
                self.support.need(Helper::Arena);
                let Some(genus) = self.genera.get(&def_id) else {
                    return Err(unsupported("copy of a genus outside the program"));
                };
                let c_name = genus.c_name.clone();
                self.copies.push(def_id);
                let text = format!("{c_name}_copy(faber_a, {})", value.text);
                Ok(Operand::new(text, Value::Genus(def_id)).with_effect(effect))
            }
            _ => Ok(value),
        }
    }

    /// Compare integer carriers, text, booleans, or a supported enumeration pair.
    /// C widens integer operands to `faber_i128` when needed; text uses `strcmp` and
    /// booleans admit only equality. Enumeration equality delegates to its own module.
    /// Unsupported class pairs and operators reject rather than compare pointer identities.
    fn comparison(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        if let (Value::Genus(left), Value::Genus(right)) = (l.value, r.value)
            && left == right
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            )
        {
            return self.enum_comparison(op, left, l, r);
        }
        let text_pair = l.value == Value::Text && r.value == Value::Text;
        let truth_pair = l.value == Value::Truth && r.value == Value::Truth;
        if !text_pair && !truth_pair && (!l.is_integer() || !r.is_integer()) {
            return Err(unsupported("comparison of values of different classes"));
        }
        let glyph = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
            other => return Err(unsupported(binary_name(other))),
        };
        if truth_pair && !matches!(glyph, "==" | "!=") {
            return Err(unsupported("ordering of booleans"));
        }
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        // Text orders by code point, which is the order of its UTF-8 bytes
        // read as unsigned: exactly what `strcmp` compares.
        let body = if text_pair {
            format!("(strcmp({}, {}) {glyph} 0)", l.text, r.text)
        } else if truth_pair
            || (l.constant.is_some() && r.constant.is_some())
            || !Self::negative_constant(&l, &r)
        {
            format!("({} {glyph} {})", l.text, r.text)
        } else {
            // A helper hides the call-site width from `-Wtype-limits` while comparing
            // both values in the signed exact carrier, including a full-width `u64`.
            let helper = match op {
                HirBinOp::Lt => "faber_int_lt",
                HirBinOp::Gt => "faber_int_gt",
                HirBinOp::LtEq => "faber_int_le",
                HirBinOp::GtEq => "faber_int_ge",
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "faber_int_eq",
                _ => "faber_int_ne",
            };
            self.support.need(Helper::IntCmp);
            format!("({helper}({}, {}))", l.text, r.text)
        };
        let text = wrap(&prelude, &body);
        Ok(Operand::new(text, Value::Truth).with_effect(effect))
    }

    /// Whether one operand is a negative constant and the other is not a
    /// constant: the comparison could be provably constant for an unsigned
    /// read and trip `-Wtype-limits`, so it takes the helper form.
    fn negative_constant(l: &Operand, r: &Operand) -> bool {
        match (l.constant, r.constant) {
            (Some(value), None) | (None, Some(value)) => value < 0,
            _ => false,
        }
    }

    /// Emit `And` or `Or` using C's lazy `&&` or `||` operator.
    /// The caller supplies one of those operators; any other tag would select `||`.
    /// Non-truth operands reject. C sequences the left before the conditional right,
    /// so eager sequencing temporaries would be incorrect. Effects include both sides.
    fn logical(op: HirBinOp, l: &Operand, r: &Operand) -> Result<Operand, CodegenError> {
        if l.value != Value::Truth || r.value != Value::Truth {
            return Err(unsupported("logical operator on a non-boolean"));
        }
        let glyph = if op == HirBinOp::And { "&&" } else { "||" };
        Ok(
            Operand::new(format!("({} {glyph} {})", l.text, r.text), Value::Truth)
                .with_effect(l.effect || r.effect),
        )
    }

    /// Consume an analyzed implicit-store node using its destination type and site label.
    /// Store metadata supplies range-failure context; explicit calls and other consumers
    /// without such a node also normalize through `settle` or argument-store handling.
    fn implicit_store(
        &mut self,
        source: &HirExpression,
        slot: radix_types::TypeId,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        let class = classify(self.types, slot)?;
        let value = self.expr(source)?;
        self.store(value, class, site)
    }

    /// Apply a store's destination representation and checks, preserving source effects.
    ///
    /// Returns an expression yielding the stored read carrier; this does not assign a C
    /// cell. The enclosing declaration, assignment, or call owns that write. `site` supplies
    /// the user-facing runtime failure label. Sized integers use range helpers or a known
    /// in-range constant; exact-to-`int` uses `store_exact`. Words
    /// reduce or clamp, bits cast after rejecting known out-of-range constants, decimals
    /// round to scale eight, and present optionals wrap their payload. Float widths use
    /// C casts. Some already-matching carriers pass through without adding store metadata.
    ///
    /// # Errors
    /// Rejects incompatible classes, out-of-range bits constants, or text labels that
    /// cannot be emitted. Dynamic integer and decimal range failures trap at runtime.
    ///
    /// # Panics
    /// Panics if a named store label contains a symbol outside the name catalog's interner.
    pub(crate) fn store(
        &mut self,
        value: Operand,
        class: Ty,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        match (class, value.value) {
            (Ty::Regex, Value::Regex)
            | (Ty::Match, Value::Match)
            | (Ty::Int, Value::Int)
            | (Ty::Char, Value::Int)
            | (Ty::Text, Value::Text)
            | (Ty::Bool, Value::Truth)
            | (Ty::Float, Value::Float)
            | (Ty::Float32, Value::Float32) => Ok(value),
            // A store across the two float widths is the C cast: `f32`
            // narrows, `float` widens.
            (Ty::Float32, Value::Float) => Ok(Operand::new(
                format!("((float){})", value.text),
                Value::Float32,
            )
            .with_effect(value.effect)),
            (Ty::Float, Value::Float32) => Ok(Operand::new(
                format!("((double){})", value.text),
                Value::Float,
            )
            .with_effect(value.effect)),
            (Ty::Tensor(slot), Value::Tensor(elem)) if slot == elem => Ok(value),
            (Ty::Vector(slot, width), Value::Vector(elem, source_width))
                if slot == elem && width == source_width =>
            {
                Ok(value)
            }
            (Ty::List(slot), Value::List(elem)) if slot == elem => Ok(value),
            (Ty::Genus(slot), Value::Genus(genus)) if slot == genus => Ok(value),
            (Ty::Int, Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                let text = self.store_exact(&value, &at);
                Ok(Operand::new(text, Value::Int).with_effect(value.effect))
            }
            (Ty::Sized(width), Value::Int | Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                Ok(self.store_sized(&value, width, &at))
            }
            (Ty::Bits(width), Value::Int | Value::Exact) => Self::store_bits(&value, width),
            // A modular word reduces modulo 2^W at the store; a saturating
            // word clamps. Both are total (they never trap).
            (Ty::Modular(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Modular(width), "wrapping", width))
            }
            (Ty::Saturating(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Saturating(width), "saturating", width))
            }
            (Ty::Opt(slot), Value::Opt(inner)) if slot == inner => Ok(value),
            (Ty::Opt(inner), form) if form == Value::from(inner.ty()) => {
                Ok(self.some_value(&value, inner))
            }
            // An exact value stored into `int ∪ none` narrows to `int` first.
            (Ty::Opt(inner), Value::Exact) if inner == Inner::Int => {
                let narrowed = self.store(value, Ty::Int, site)?;
                Ok(self.some_value(&narrowed, inner))
            }
            // A decimal rounds half-even to scale 8 at the store and checks
            // the `i64` carrier. Nothing else in this subset stores one.
            (Ty::Decimal, Value::Decimal) => {
                let at = self.text_literal(&self.store_position(site))?;
                self.support.need(Helper::Decimal);
                let text = format!("faber_dec_of(faber_dec_store({}, {at}, \"\"))", value.text);
                let mut operand = Operand::new(text, Value::Decimal).with_effect(value.effect);
                operand.stored = Some(Ty::Decimal);
                Ok(operand)
            }
            _ => Err(unsupported("conversion between value classes")),
        }
    }

    /// Emit the supported floating grid reduction using the device contract's canonical
    /// 1,024-element blocks. Each block folds row-major terms from left to right, then
    /// the block partials fold left to right. This is deliberately separate from the
    /// exact host-list/range sum path.
    fn grid_float_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            mutable: _,
        } = &expression.kind
        else {
            return Err(unsupported("grid reduction outside the C floating subset"));
        };
        if !matches!(
            op,
            radix_hir::HirReductionOp::Sum | radix_hir::HirReductionOp::Product
        ) || group.is_some()
            || filum.is_none()
            || identity.is_some()
        {
            return Err(unsupported("grid reduction outside the C floating subset"));
        }
        let (Some(binding), Some(body)) = (*binding, body.as_ref()) else {
            return Err(unsupported("grid reduction without an element body"));
        };
        let term = match (body.statements.as_slice(), body.expr.as_deref()) {
            ([], Some(term)) => term,
            ([statement], None) => match &statement.kind {
                radix_hir::HirStatementKind::Redde(Some(term)) => term,
                _ => return Err(unsupported("grid reduction term outside a single return")),
            },
            _ => return Err(unsupported("grid reduction term outside a single return")),
        };
        let source_value = self.expr(source)?;
        let Value::Tensor(elem @ (TensorElem::Float | TensorElem::Float32)) = source_value.value
        else {
            return Err(unsupported("grid reduction source outside f32/f64"));
        };
        let Some(result_ty) = expression
            .ty
            .map(|ty| classify(self.types, ty))
            .transpose()?
        else {
            return Err(unsupported("grid reduction without a result type"));
        };
        let result_elem = match result_ty {
            Ty::Float => TensorElem::Float,
            Ty::Float32 => TensorElem::Float32,
            _ => return Err(unsupported("grid reduction result outside f32/f64")),
        };
        if elem != result_elem || coordinates.is_empty() {
            return Err(unsupported(
                "grid reduction source and result type mismatch",
            ));
        }
        self.support.need(Helper::GridReduce);
        self.support.need(Helper::Trap);

        let sequence = self.temps;
        self.temps += 1;
        let tensor = format!("faber_grid_tensor_{sequence}");
        let length = format!("faber_grid_length_{sequence}");
        let terms = format!("faber_grid_terms_{sequence}");
        let output = format!("faber_grid_result_{sequence}");
        let scalar = elem.c_type();
        let marker = elem.marker();
        let helper_id = self.grid_reduction_seq;
        self.grid_reduction_seq += 1;
        let helper_name = format!("faber_grid_term_{helper_id}");
        let context_name = format!("faber_grid_context_{helper_id}");
        let source_field = format!("faber_grid_source_{helper_id}");
        let terms_field = format!("faber_grid_terms_{helper_id}");
        let context = format!("faber_grid_ctx_{helper_id}");
        let mut helper = format!(
            "typedef struct {context_name} {{ faber_tensor_{marker} {source_field}; {scalar} *{terms_field};"
        );
        if self.arena {
            helper.push_str(" faber_arena *arena;");
        }
        helper.push_str(&format!(
            " }} {context_name};\nstatic void {helper_name}(void *opaque, size_t linear) {{\n    {context_name} *{context} = opaque;\n"
        ));

        let outer_locals = std::mem::take(&mut self.locals);
        for (def_id, local) in &outer_locals {
            if local.name.starts_with("k_") {
                self.locals.insert(
                    *def_id,
                    Local {
                        name: local.name.clone(),
                        ty: local.ty,
                        constant: local.constant,
                    },
                );
            }
        }
        for (axis, (def_id, name)) in coordinates.iter().enumerate() {
            let Some(kind) = self.names.binding_kind(*def_id) else {
                self.locals = outer_locals;
                return Err(unsupported(
                    "grid coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(*name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            let trailing = (axis + 1..coordinates.len()).fold("INT64_C(1)".to_owned(), |stride, trailing_axis| {
                format!("({stride} * faber_tensor_{marker}_shape({context}->{source_field})[{trailing_axis}])")
            });
            let coordinate = if axis + 1 == coordinates.len() {
                format!(
                    "(int64_t)linear % faber_tensor_{marker}_shape({context}->{source_field})[{axis}]"
                )
            } else {
                format!(
                    "((int64_t)linear / {trailing}) % faber_tensor_{marker}_shape({context}->{source_field})[{axis}]"
                )
            };
            helper.push_str(&format!(
                "    int32_t {c_name} = (int32_t)({coordinate});\n"
            ));
            self.locals.insert(
                *def_id,
                Local {
                    name: c_name,
                    ty: Ty::Sized(IntWidth::I32),
                    constant: None,
                },
            );
        }
        let Some(kind) = self.names.binding_kind(binding.0) else {
            self.locals = outer_locals;
            return Err(unsupported(
                "grid element binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(binding.1);
        let value_name = self.scope.claim(&prefixed_binding_name(kind, raw));
        helper.push_str(&format!(
            "    {scalar} {value_name} = faber_tensor_{marker}_flat_at({context}->{source_field}, (int64_t)linear);\n"
        ));
        self.locals.insert(
            binding.0,
            Local {
                name: value_name,
                ty: elem.ty(),
                constant: None,
            },
        );
        if self.arena {
            helper.push_str(&format!("    faber_arena *faber_a = {context}->arena;\n"));
        }
        let term_value = self.expr(term)?;
        if term_value.value != Value::from(result_ty) || term_value.effect {
            self.locals = outer_locals;
            return Err(unsupported(
                "capturing, effectful or mismatched floating grid term",
            ));
        }
        helper.push_str(&format!(
            "    {context}->{terms_field}[linear] = ({scalar})({});\n}}\n",
            term_value.text
        ));
        self.locals = outer_locals;
        self.grid_reduction_helpers.push(helper);
        let arena_field = if self.arena { ", faber_a" } else { "" };
        let text = format!(
            "(__extension__ ({{ faber_tensor_{marker} {tensor} = {}; \\\n             int64_t {length} = faber_tensor_{marker}_length({tensor}); \\\n             /* Canonical grid fold: fixed 1,024-lane blocks, then ordered partials. */ \\\n             if ((uint64_t){length} > SIZE_MAX / sizeof({scalar})) faber_trap(\"out of memory\"); \\\n             {scalar} *{terms} = {length} == 0 ? NULL : malloc((size_t){length} * sizeof({scalar})); \\\n             if ({length} != 0 && {terms} == NULL) faber_trap(\"out of memory\"); \\\n             {context_name} {context} = {{ {tensor}, {terms}{arena_field} }}; \\\n             faber_grid_parallel((size_t){length}, faber_generated_worker_count(), {helper_name}, &{context}); \\\n             {scalar} {output} = faber_grid_reduce_{marker}({terms}, {length}, {}, faber_generated_worker_count()); \\\n             free({terms}); {output}; }}))",
            source_value.text,
            if *op == radix_hir::HirReductionOp::Product {
                "true"
            } else {
                "false"
            },
        );
        Ok(Operand::new(text, Value::from(result_ty)).with_effect(true))
    }

    /// Emit the C-supported scalar range-sum reduction. Its term is evaluated once per
    /// range element and folded through the checked exact-integer helper, so the reduction
    /// remains exact until an enclosing store applies its policy. Other reduction shapes
    /// keep a named refusal rather than falling through to a generic expression diagnostic.
    fn range_sum_reduction(&mut self, expression: &HirExpression) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            mutable,
        } = &expression.kind
        else {
            return Err(unsupported("reduction outside the C range-sum subset"));
        };
        if *op != radix_hir::HirReductionOp::Sum
            || !coordinates.is_empty()
            || group.is_some()
            || filum.is_some()
            || identity.is_some()
        {
            return Err(unsupported("reduction outside the C range-sum subset"));
        }
        let (Some(binding), Some(body)) = (*binding, body.as_ref()) else {
            return Err(unsupported("range sum without an element body"));
        };
        let term = match (body.statements.as_slice(), body.expr.as_deref()) {
            ([], Some(term)) => term,
            ([statement], None) => match &statement.kind {
                radix_hir::HirStatementKind::Redde(Some(term)) => term,
                _ => return Err(unsupported("range-sum term outside a single return")),
            },
            _ => return Err(unsupported("range-sum term outside a single return")),
        };

        let accumulator = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut text = format!("(__extension__ ({{ faber_i128 {accumulator} = INT64_C(0); ");
        self.range_loop_with_body(&mut text, binding, source, *mutable, |emitter, out| {
            let value = emitter.expr(term)?;
            if !value.is_integer() {
                return Err(unsupported("range-sum term that is not an integer"));
            }
            emitter.line(
                out,
                &format!(
                    "{accumulator} = faber_add({accumulator}, (faber_i128)({}));",
                    value.text
                ),
            );
            Ok(())
        })?;
        text.push_str(&accumulator);
        text.push_str("; }))");
        Ok(Operand::new(text, Value::Exact).with_effect(true))
    }

    /// Check an integer store at `width` and return that cell's widened read carrier.
    /// `value` must be an integer; `at` is a C string expression for the store label.
    /// An in-range constant needs no helper, while all other values (even known bad
    /// constants) use `faber_store_<w>` and may trap at runtime. Sets `stored` so a
    /// subsequent settling step can reuse the check; only the constant path keeps folds.
    pub(crate) fn store_sized(&mut self, value: &Operand, width: IntWidth, at: &str) -> Operand {
        let class = Ty::Sized(width);
        let (low, high) = width.range();
        let mut operand = if value.constant.is_some_and(|c| (low..=high).contains(&c)) {
            let mut operand = Self::cell_read(&value.text, class);
            // A constant keeps its own literal text; only the cell's value
            // form matters here.
            operand.text.clone_from(&value.text);
            operand.value = Value::from(class);
            operand.constant = value.constant;
            operand.narrow.clone_from(&value.narrow);
            operand
        } else {
            self.support.need(Helper::SizedStore);
            let call = format!("faber_store_{}({}, {at})", width.marker(), value.text);
            if width == IntWidth::U64 {
                Operand::new(format!("((faber_i128){call})"), Value::Exact)
            } else {
                Operand::new(format!("((int64_t){call})"), Value::Int)
            }
        };
        operand.effect = value.effect;
        operand.stored = Some(class);
        operand
    }

    /// Store an integer value in a raw-bits cell. C's unsigned conversion is
    /// modulo 2^N, but a folded out-of-range value is rejected at emission time rather
    /// than silently masked. Dynamic values cast without an additional range check.
    /// `value` must have an integer carrier. Records the bits class in `stored`, retains
    /// its constant and effects, and drops the speculative form; requests no support.
    fn store_bits(value: &Operand, width: BitsWidth) -> Result<Operand, CodegenError> {
        let class = Ty::Bits(width);
        let (low, high) = int_width_of_bits(width).range();
        if value
            .constant
            .is_some_and(|constant| !(low..=high).contains(&constant))
        {
            return Err(unsupported("bits value outside its width"));
        }
        let cell = int_width_of_bits(width).c_type();
        let mut operand = Operand::new(format!("(({cell})({}))", value.text), Value::from(class));
        operand.constant = value.constant;
        operand.effect = value.effect;
        operand.stored = Some(class);
        Ok(operand)
    }

    /// A store into a modular or saturating word: the helper reduces modulo
    /// 2^W or clamps, then the value widens to the class's read form.
    /// The caller must supply an integer carrier, a matching modular/saturating `class`
    /// and `width`, and `kind` equal to `wrapping` or `saturating` for the helper name.
    /// Records the class in `stored` but drops folding and speculative metadata. The
    /// reduction itself is total; evaluating the input may still trap.
    pub(crate) fn store_word(
        &mut self,
        value: &Operand,
        class: Ty,
        kind: &str,
        width: IntWidth,
    ) -> Operand {
        self.support.need_ints();
        let call = format!("faber_store_{kind}_{}({})", width.marker(), value.text);
        let mut operand = if width == IntWidth::U64 {
            Operand::new(format!("((faber_i128){call})"), Value::Exact)
        } else {
            Operand::new(format!("((int64_t){call})"), Value::Int)
        };
        operand.effect = value.effect;
        operand.stored = Some(class);
        operand
    }

    /// Apply the destination's store policy and verify the resulting read carrier.
    /// Binding and aggregate writes share this gate so no place skips narrowing.
    pub(crate) fn store_value(
        &mut self,
        value: Operand,
        class: Ty,
    ) -> Result<Operand, CodegenError> {
        let value = self.settle(value, class)?;
        if value.value != Value::from(class) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(value)
    }

    /// Reconcile a value with a destination class when no explicit store node did so.
    ///
    /// Integer fit checks use the inferred-overflow helpers rather than a named store;
    /// words normalize, bits cast, optional payloads recursively settle, and float widths
    /// cast. Already-stored classes can skip repeated checks. The decimal fallback assumes
    /// an integer source and builds a scale-zero pair before storing it at scale eight.
    ///
    /// This is not a general type validator: unmatched carriers may pass through, so the
    /// caller must still compare the returned `value` tag with `Value::from(class)`.
    ///
    /// # Errors
    /// Rejects any exact constant on the `int` fit path and out-of-range bits constants;
    /// recursive optional settling can propagate the same errors. Dynamic fit failures
    /// become runtime traps rather than emission errors.
    pub(crate) fn settle(&mut self, value: Operand, class: Ty) -> Result<Operand, CodegenError> {
        match class {
            Ty::Int => self.fit(value),
            Ty::Sized(width) => {
                let integer = matches!(value.value, Value::Int | Value::Exact);
                let (low, high) = width.range();
                let proved = value.stored == Some(class)
                    || value.constant.is_some_and(|c| (low..=high).contains(&c));
                if !integer {
                    return Ok(value);
                }
                if proved {
                    // A `u64` cell reads as an exact value (`Value::Exact`); a
                    // proved in-range constant that never went through a store
                    // arrives as an `int64_t` value, so it is wrapped here.
                    if width == IntWidth::U64 && value.value == Value::Int {
                        let mut operand =
                            Operand::new(format!("((faber_i128){})", value.text), Value::Exact);
                        operand.constant = value.constant;
                        operand.effect = value.effect;
                        operand.stored = Some(class);
                        return Ok(operand);
                    }
                    return Ok(value);
                }
                self.support.need(Helper::SizedStore);
                let call = format!("faber_fit_{}({})", width.marker(), value.text);
                let mut operand = if width == IntWidth::U64 {
                    Operand::new(format!("((faber_i128){call})"), Value::Exact)
                } else {
                    Operand::new(format!("((int64_t){call})"), Value::Int)
                };
                operand.effect = value.effect;
                operand.stored = Some(class);
                Ok(operand)
            }
            Ty::Opt(inner) if value.value != Value::Opt(inner) => {
                let value = self.settle(value, inner.ty())?;
                if value.value == Value::from(inner.ty()) {
                    Ok(self.some_value(&value, inner))
                } else {
                    Ok(value)
                }
            }
            // A raw integer reaching a decimal cell (typecheck inserted no
            // store): wrap it at scale 0 and round it like the store would.
            Ty::Decimal if value.value != Value::Decimal => {
                self.support.need(Helper::Decimal);
                let pair = Operand::new(
                    format!("faber_dec_int((faber_i128){})", value.text),
                    Value::Decimal,
                )
                .with_effect(value.effect);
                let stored = format!("faber_dec_of(faber_dec_store({}, \"\", \"\"))", pair.text);
                let mut operand = Operand::new(stored, Value::Decimal).with_effect(value.effect);
                operand.stored = Some(Ty::Decimal);
                Ok(operand)
            }
            Ty::Bits(width) => {
                if !matches!(value.value, Value::Int | Value::Exact) || value.stored == Some(class)
                {
                    return Ok(value);
                }
                Self::store_bits(&value, width)
            }
            Ty::Modular(width) => {
                if value.stored == Some(class) || !matches!(value.value, Value::Int | Value::Exact)
                {
                    return Ok(value);
                }
                Ok(self.store_word(&value, class, "wrapping", width))
            }
            Ty::Saturating(width) => {
                if value.stored == Some(class) || !matches!(value.value, Value::Int | Value::Exact)
                {
                    return Ok(value);
                }
                Ok(self.store_word(&value, class, "saturating", width))
            }
            // A store across the two float widths is the C cast.
            Ty::Float32 => match value.value {
                Value::Float => Ok(Operand::new(
                    format!("((float){})", value.text),
                    Value::Float32,
                )
                .with_effect(value.effect)),
                _ => Ok(value),
            },
            Ty::Float => match value.value {
                Value::Float32 => Ok(Operand::new(
                    format!("((double){})", value.text),
                    Value::Float,
                )
                .with_effect(value.effect)),
                _ => Ok(value),
            },
            Ty::Vector(element, width) if value.value == Value::Vector(element, width) => Ok(value),
            _ => Ok(value),
        }
    }

    /// Construct the runtime store label using source names from the matching interner.
    /// A missing slot name, or a kind without a named form, uses `store_kind_phrase`.
    fn store_position(&self, site: &HirStoreSite) -> String {
        let slot = site.slot.map(|slot| self.names.resolve_symbol(slot));
        match (site.kind, slot) {
            (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
            (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
            (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
            (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
            (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
            (kind, _) => store_kind_phrase(kind).to_owned(),
        }
    }
}

/// Returns `expr` unchanged for an empty prelude, otherwise a GNU statement expression.
/// `__extension__` suppresses pedantic warnings for this extension; outer parentheses
/// also supply the grouping required by truth operands. Both arguments must already be
/// valid C fragments: `prelude` must end with its own statement separators, and the final
/// fragment `expr` determines the result (possibly void). This function does not sequence,
/// validate, record runtime support, or claim temporary names on its own.
pub(crate) fn wrap(prelude: &str, expr: &str) -> String {
    if prelude.is_empty() {
        expr.to_owned()
    } else {
        format!("(__extension__ ({{ {prelude}{expr}; }}))")
    }
}

/// Unnamed runtime label for a store kind, including sites with no source slot symbol.
fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

/// Divide toward negative infinity; `None` for zero or an overflowing signed quotient.
/// Callers use capped operands, so the sign correction cannot overflow `i128`.
fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        Some(quotient - 1)
    } else {
        Some(quotient)
    }
}

/// Return `a - floor_div(a, b) * b`, with the divisor's sign for nonzero results.
/// `None` propagates a zero divisor or overflowing quotient. Inputs must stay within
/// the representation cap so the unchecked product and subtraction fit `i128`.
fn floor_mod(a: i128, b: i128) -> Option<i128> {
    let quotient = floor_div(a, b)?;
    Some(a - quotient * b)
}

/// The emit-time fold of a bitwise or shift operator, under the runner's exact
/// rules: a result outside the cap is `None`, as is a negative count, a nonzero
/// left operand shifted by more than 64, or an unrelated operator. Zero left-shifts
/// remain zero for any nonnegative count; large right-shifts sign-extend to -1 or 0.
/// This is the backstop when analyzed HIR still contains an unfolded constant pair.
/// `a` and `b` must stay within the ordinary representation cap. These are integer
/// shifts, not the width-limited unsigned operations emitted by `bits_binary`.
fn fold_bitwise(op: HirBinOp, a: i128, b: i128) -> Option<i128> {
    let value = match op {
        HirBinOp::BitAnd => a & b,
        HirBinOp::BitOr => a | b,
        HirBinOp::BitXor => a ^ b,
        HirBinOp::Shl => {
            if b < 0 {
                return None;
            }
            // The runtime returns zero before checking the upper shift bound.
            if a == 0 {
                return Some(0);
            }
            if b > 64 {
                return None;
            }
            a.checked_mul(1_i128 << b)?
        }
        HirBinOp::Shr => {
            if b < 0 {
                return None;
            }
            if b >= 127 {
                if a < 0 { -1 } else { 0 }
            } else {
                a >> b
            }
        }
        _ => return None,
    };
    (CAP_MIN..=CAP_MAX).contains(&value).then_some(value)
}

impl Emitter<'_> {
    /// A text literal as a value: interned into a static that carries the
    /// text header (`FABER_TEXT_LITERAL`), so the operand is a `.s`
    /// reference whose counts are already in place and `length` never walks.
    /// One static per distinct content: a repeated literal reuses the index.
    /// The caller supplies decoded UTF-8, not Faber source escapes. Byte and Unicode
    /// scalar counts are recorded for `lib.rs` to emit the static later; no file is written.
    /// The empty string is a normal pooled literal with both counts zero. This function
    /// returns a counted-text reference, unlike `c_string`'s bare C literal, and does not
    /// itself request runtime support; the enclosing text consumer must do that.
    ///
    /// # Errors
    /// Rejects embedded NUL through `c_string` before updating the literal pool.
    pub(crate) fn text_literal(&mut self, decoded: &str) -> Result<String, CodegenError> {
        let source = crate::expr::c_string(decoded)?;
        if let Some(&index) = self.text_literal_index.get(&source) {
            return Ok(format!("faber_L{index}.s"));
        }
        // The runtime text header stores signed counts; use the same bit representation
        // for the byte and scalar counts rather than a fallible integer conversion.
        let bytes = (decoded.len() as u64).cast_signed();
        let cps = (decoded.chars().count() as u64).cast_signed();
        let index = self.text_literals.len();
        self.text_literals.push((source.clone(), bytes, cps));
        self.text_literal_index.insert(source, index);
        Ok(format!("faber_L{index}.s"))
    }
}

/// A C string literal holding the UTF-8 bytes of `text`.
///
/// Printable ASCII is verbatim and the common escapes go by name. `?` is
/// escaped so no `??x` trigraph forms under `-std=c11`. Every other byte is a
/// three-digit octal escape: a `\x` escape would swallow a following hex
/// digit (`"\xe9" "abc"` is not `"\xe9abc"`), an octal escape stops at three.
/// A NUL is rejected because the string is NUL-terminated and printed with
/// `%s`, which would stop there. The returned source includes both double quotes;
/// UTF-8 is preserved byte-for-byte rather than re-encoded as C character escapes.
/// Empty input produces two double quotes. Unlike `text_literal`, this is a bare
/// NUL-terminated C literal with no counted-text header; it must not be used where runtime
/// text operations expect that header. This function updates no emitter state.
///
/// # Errors
/// Returns a named rejection for an embedded NUL, without returning partial source.
pub(crate) fn c_string(text: &str) -> Result<String, CodegenError> {
    let mut out = String::from("\"");
    for byte in text.bytes() {
        match byte {
            0 => return Err(unsupported("text containing a NUL character")),
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'?' => out.push_str("\\?"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b' '..=b'~' => out.push(char::from(byte)),
            other => {
                write!(out, "\\{other:03o}").ok();
            }
        }
    }
    out.push('"');
    Ok(out)
}

/// Stable construct label for an operator rejected by a more specific emission path.
/// Similar operators share labels; this is diagnostic identity, not source spelling.
fn binary_name(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "addition",
        HirBinOp::Sub => "subtraction",
        HirBinOp::Mul => "multiplication",
        HirBinOp::Div => "division",
        HirBinOp::Mod => "remainder",
        HirBinOp::TrueDiv => "true division",
        HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv => "tensor product operator",
        HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => "equality",
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq => {
            "approximate equality"
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => "comparison",
        HirBinOp::And | HirBinOp::Or => "logical operator",
        HirBinOp::Coalesce => "null coalescing",
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => "bitwise operator",
        HirBinOp::Shl | HirBinOp::Shr => "shift operator",
        HirBinOp::Is | HirBinOp::IsNot => "type test",
        HirBinOp::InRange | HirBinOp::NotInRange | HirBinOp::Between | HirBinOp::NotBetween => {
            "range membership"
        }
    }
}

/// Diagnostic construct label for an expression kind rejected in the current context.
/// A label does not imply that every instance of that kind is unsupported: dispatch
/// can admit a restricted shape before falling back to this exhaustive naming table.
pub(crate) fn construct_name(kind: &HirExpressionKind) -> &'static str {
    match kind {
        HirExpressionKind::Path(_) => "path",
        HirExpressionKind::Literal(_) => "literal",
        HirExpressionKind::Vacua => "empty collection (vacua)",
        HirExpressionKind::Binary(..) => "binary expression",
        HirExpressionKind::Unary(..) => "unary expression",
        HirExpressionKind::Call(..) => "call",
        HirExpressionKind::Gradient { .. } => "gradient selection",
        HirExpressionKind::MethodCall(..) => "method call",
        HirExpressionKind::Field(..) => "field access",
        HirExpressionKind::Index(..) => "index access",
        HirExpressionKind::OptionalChain(..) => "optional chaining",
        HirExpressionKind::NonNull(..) => "non-null assertion",
        HirExpressionKind::Block(_) => "block expression",
        HirExpressionKind::Si { .. } => "conditional",
        HirExpressionKind::Discerne { .. } => "discerne or switch",
        HirExpressionKind::Loop(_) => "loop",
        HirExpressionKind::Dum(..) => "while loop",
        HirExpressionKind::Itera { .. } => "iteration loop",
        HirExpressionKind::IteraLockstep { .. } => "lockstep iteration loop",
        HirExpressionKind::IteraRange { .. } => "range-product iteration loop",
        HirExpressionKind::Reduction { .. } => "reduction",
        HirExpressionKind::Scan { .. } => "scan",
        HirExpressionKind::Sort { .. } => "sort expression",
        HirExpressionKind::Intervallum { .. } => "range value",
        HirExpressionKind::Assign(..) => "assignment",
        HirExpressionKind::ConversioAssign { .. } => "conversion assignment",
        HirExpressionKind::Array(_) => "list literal",
        HirExpressionKind::Struct(..) => "genus literal",
        HirExpressionKind::Tuple(..) => "tuple",
        HirExpressionKind::Scribe(..) => "print as a value",
        HirExpressionKind::Scriptum(..) => "formatted text",
        HirExpressionKind::ReadLine(_) => "input read",
        HirExpressionKind::Praefixum(_) => "compile-time evaluation",
        HirExpressionKind::Insere(_) => "file embed",
        HirExpressionKind::Adfirma(..) => "assertion",
        HirExpressionKind::Panic(_) => "panic",
        HirExpressionKind::Throw(_) => "error channel throw",
        HirExpressionKind::Handled { .. } => "error channel handler",
        HirExpressionKind::Trap(_) => "error channel capture",
        HirExpressionKind::CallDefault { .. } => "error channel call default",
        HirExpressionKind::Clausura(..) => "closure",
        HirExpressionKind::Cede(_)
        | HirExpressionKind::Reddet(_)
        | HirExpressionKind::Tacebit(_) => "await",
        HirExpressionKind::Yield(_) => "yield",
        HirExpressionKind::Verte { .. } => "type ascription",
        HirExpressionKind::Conversio { .. } => "value conversion",
        HirExpressionKind::Widen { .. } => "integer widening",
        HirExpressionKind::Ad { .. } => "stream route",
        HirExpressionKind::Ref(..) | HirExpressionKind::Deref(_) => "reference",
        HirExpressionKind::TypeCheck { .. } => "type test",
        HirExpressionKind::CopyInto { .. } => "copy-into statement",
        HirExpressionKind::SinkInto { .. } => "sink-into statement",
        HirExpressionKind::Format { .. } => "format operator",
        HirExpressionKind::Marked { .. } => "value-side copy or own marker",
        HirExpressionKind::Error => "error placeholder",
    }
}

#[cfg(test)]
#[path = "expr_test.rs"]
mod tests;
