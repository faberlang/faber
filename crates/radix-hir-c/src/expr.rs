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
//! constant folds enforce the same cap. A value with a wrapping-word origin is the
//! exception the runner makes: its plain result and its `+ - ×` store tree stay exact
//! past the cap, and only a destination store applies a width. Provably safe floor
//! operations can stay `int64_t`. Stores apply the destination width. Modular arithmetic
//! uses separate wide helpers before reduction at a store. The helpers live in
//! `runtime/c/faber.h`.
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

mod fold;
mod reduction;

use fold::{floor_div, floor_mod, fold_bitwise};

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::genus::Shape;
use crate::helpers::Helper;
use crate::items::Omission;
use crate::leaf_routes;
use crate::ty::{Elem, Inner, IntWidth, TensorElem, Ty, classify, int_width_of_bits, returns};
use radix_codegen_shared::CodegenError;
use radix_hir::{
    DefId, HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral,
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
    /// A later wrapping store reduces this `+ - ×` tree itself, so every node keeps the
    /// ring and no intermediate is cap-checked.
    PreserveWide,
    /// A proven i128 exact subtree consumed by a remainder or wide fold.
    ExactWide,
    /// An ordinary result value. A wrapping-word origin keeps its exact wide value past
    /// the 64-bit cap; only the consumer's store applies a width.
    Plain,
    /// A wrapping store the store cannot reduce itself (`⊻`, a shift, `/`, `%`, a call
    /// boundary): every node is read for its exact value and obeys the cap.
    CapCheck,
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
    /// An arena-backed `faber_magnus` value for unbounded integers.
    BigInt,
    /// Counted runtime text, represented by `const char *` pointing after its text header.
    Text,
    /// A dynamically tagged value tree allocated from the current arena.
    Dynamic,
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
    /// An inline, fixed-shape matrix value copied by C struct assignment.
    Matrix(TensorElem, u8, u8),
    /// A pointer to an arena-allocated set (the same list storage).
    Set(Elem),
    /// A pointer to an arena-allocated map (`faber_map_<k>_<v>`).
    Map(Elem, Elem),
    /// A pointer to a genus or enumeration object, keyed by its module-local `DefId`.
    /// Instances usually use the arena; unit variants can reference static objects.
    Class(DefId),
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
    /// A by-value stored interval (`faber_range` struct), copied by C struct
    /// assignment.
    Range,
}

impl From<Ty> for Value {
    /// Select the read carrier, not the C declaration type or a store conversion.
    fn from(ty: Ty) -> Self {
        match ty {
            // `u64` does not fit an `int64_t`, and `b64` fills a `uint64_t`, so
            // both read as an exact value.
            Ty::WideInt
            | Ty::Sized(IntWidth::U64)
            | Ty::Modular(IntWidth::U64)
            | Ty::Saturating(IntWidth::U64)
            | Ty::Bits(BitsWidth::B64) => Value::Exact,
            Ty::BigInt => Value::BigInt,
            // A narrower raw-bits cell widens to an `int64_t` like `u8`…`u32`.
            Ty::Int
            | Ty::Char
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_) => Value::Int,
            Ty::Text => Value::Text,
            Ty::Value => Value::Dynamic,
            Ty::Regex => Value::Regex,
            Ty::Match => Value::Match,
            Ty::Bool => Value::Truth,
            Ty::List(elem) => Value::List(elem),
            Ty::Tensor(elem) => Value::Tensor(elem),
            Ty::Vector(elem, width) => Value::Vector(elem, width),
            Ty::Matrix(elem, rows, columns) => Value::Matrix(elem, rows, columns),
            Ty::Set(elem) => Value::Set(elem),
            Ty::Map(k, v) => Value::Map(k, v),
            Ty::Class(def_id) => Value::Class(def_id),
            Ty::Record(id) => Value::Record(id),
            Ty::Float => Value::Float,
            Ty::Float32 => Value::Float32,
            Ty::Decimal => Value::Decimal,
            Ty::Opt(inner) => Value::Opt(inner),
            Ty::None => Value::None,
            Ty::Func(id) => Value::Func(id),
            Ty::Range => Value::Range,
        }
    }
}

/// One C expression with the facts its enclosing expression or store must preserve.
///
/// Construction does not validate the text against the tag. Producers must keep the
/// metadata coherent when rewriting it; in particular, a speculative form must remain
/// safe to re-evaluate, and `constant` must describe the whole integer value.
#[derive(Debug, Clone)]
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
        matches!(self.value, Value::Int | Value::Exact | Value::BigInt)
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
    /// Emit one expression under the ordinary exact-integer bounds. A wrapping-word origin
    /// keeps its exact wide value here (a comparison, display or divisor reads it, and only
    /// a store applies a width). Restore the enclosing mode even if recursive emission
    /// rejects the expression.
    pub(crate) fn checked_expr(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let previous = self.modular_mode;
        if previous != ModularMode::CapCheck && previous != ModularMode::ExactWide {
            self.modular_mode = ModularMode::Plain;
        }
        let result = self.expr(expr);
        self.modular_mode = previous;
        result
    }

    /// Emit a store source in the arithmetic mode appropriate for its destination.
    /// A wrapping destination keeps the ring through a tree the store reduces itself
    /// (`+ - ×`); a tree it cannot reduce is read exactly and obeys the cap. A wide
    /// inferred cell evaluates its source in the signed exact carrier. Other destinations
    /// inherit the ordinary mode. Restore the enclosing mode even on failure.
    pub(crate) fn store_source(
        &mut self,
        expr: &HirExpression,
        destination: Ty,
    ) -> Result<Operand, CodegenError> {
        let modular_destination = matches!(
            destination,
            Ty::Modular(_) | Ty::Tensor(crate::ty::TensorElem::Modular(_))
        );
        if destination == Ty::WideInt {
            let previous = self.modular_mode;
            self.modular_mode = ModularMode::ExactWide;
            let result = self.expr(expr);
            self.modular_mode = previous;
            return result;
        }
        if !modular_destination {
            return self.checked_expr(expr);
        }
        let previous = self.modular_mode;
        self.modular_mode = if Self::reducing_tree(expr) {
            ModularMode::PreserveWide
        } else {
            ModularMode::CapCheck
        };
        let result = self.expr(expr);
        self.modular_mode = previous;
        result
    }

    /// Whether a wrapping store can apply its own width reduction to the whole value.
    /// Reduction is a ring homomorphism for `+ - ×` (and negation), so a tree built only
    /// from them keeps the ring and lets the store reduce once. Any other operator
    /// (`⊻`, a shift, `/`, `%`) is not a ring homomorphism at the store width, so the
    /// store must read that tree's exact value, which ruling 17a caps at
    /// `[-2^63, 2^64 - 1]`. Leaves are read for their value, whichever form they take.
    pub(crate) fn reducing_tree(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Binary(op, left, right) => {
                matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul)
                    && Self::reducing_tree(left)
                    && Self::reducing_tree(right)
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => Self::reducing_tree(operand),
            HirExpressionKind::Unary(..) => false,
            _ => true,
        }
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
                        Err(not_yet("non-null assertion followed by a call"))
                    }
                }
            }
            HirExpressionKind::Literal(literal) => self.typed_literal(expr, literal),
            HirExpressionKind::Binary(op, left, right) => {
                self.binary(expr.id, *op, left, right, expr.ty)
            }
            HirExpressionKind::Unary(op, operand) => self.unary(*op, operand, expr.ty),
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(slot),
                implicit: Some(site),
                route: None,
                recovery: None,
                ..
            } => self.implicit_store(source, *slot, site),
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target),
                params,
                recovery,
                route: None,
                implicit: None,
            } => {
                // A bounded `ascii<size _>` whose conversion target is still an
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
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target),
                route: Some(radix_hir::HirConversionRoute::Function { failable, .. }),
                recovery,
                ..
            } => {
                if classify(self.type_view(), *target)? == Ty::Regex && *failable {
                    self.regex_conversion(source, recovery.as_deref())
                } else {
                    Err(not_yet("registered conversion function"))
                }
            }
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(_),
                recovery,
                route: Some(radix_hir::HirConversionRoute::Enum { row, members }),
                implicit: None,
                ..
            } => self.ordo_conversion(source, *row, members, recovery.as_deref()),
            // `place ↤ source`: the value is `source` converted to the node's
            // resolved target type. A declaration (the common form) then binds
            // that value; a statement form assigns it, handled in `stmt`. When
            // the place is an already-declared local (a nested `a ↤ (b ↤ x)`),
            // the store happens here and the expression yields the stored value.
            HirExpressionKind::ConversionAssign {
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
                let Some((name, class)) = self.local_place(*def_id) else {
                    // The enclosing declaration binds it; no store here.
                    return Ok(value);
                };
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
            if self.creator_sizes.contains_key(&def_id) {
                return Err(not_yet("size creator used as a function value"));
            }
            let Some(ty) = expr.ty else {
                return Err(unsupported("function value without a resolved type"));
            };
            let Ty::Func(id) = classify(self.type_view(), ty)? else {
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
        if let HirLiteral::JsonValue(value) = literal
            && let Some(Ty::Value) = expr
                .ty
                .map(|ty| classify(self.type_view(), ty))
                .transpose()?
        {
            return self.valor_json_literal(value);
        }
        if expr
            .ty
            .is_some_and(|ty| classify(self.type_view(), ty).is_ok_and(|class| class == Ty::Value))
        {
            return self.valor_typed_literal(literal);
        }
        // `{ "k": v }` ascribed to a map is a JSON object: build the
        // map, not a dynamic value.
        if let HirLiteral::JsonValue(value) = literal
            && let Some(Ty::Map(k, v)) = expr
                .ty
                .map(|ty| classify(self.type_view(), ty))
                .transpose()?
        {
            return self.map_json_literal(k, v, value);
        }
        // An integer literal typed as a float is that float (`1` in a
        // `float` slot is `1.0`); typecheck admits no other crossing.
        let float_class = expr.ty.and_then(|ty| classify(self.type_view(), ty).ok());
        let as_inf = matches!(float_class, Some(Ty::BigInt));
        let as_float = matches!(float_class, Some(Ty::Float | Ty::Float32));
        let as_float32 = matches!(float_class, Some(Ty::Float32));
        let as_decimal = expr.ty.is_some_and(|ty| {
            classify(self.type_view(), ty).is_ok_and(|class| class == Ty::Decimal)
        });
        match literal {
            HirLiteral::Ascii(symbol)
                if expr
                    .ty
                    .is_some_and(|ty| classify(self.type_view(), ty).ok() == Some(Ty::Char)) =>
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
            HirLiteral::Int(value) if as_inf => Ok(self.inf_u64(*value)),
            HirLiteral::BigInt(digits) if as_inf => Ok(self.inf_decimal_literal(digits)),
            HirLiteral::Int(value) if as_decimal => Ok(self.decimal_int_literal(*value)),
            HirLiteral::FloatText { text, .. } if as_decimal => self.decimal_text_literal(*text),
            HirLiteral::Infinity if as_float32 => Ok(self.float_literal32(f32::INFINITY)),
            HirLiteral::NaN if as_float32 => Ok(self.float_literal32(f32::NAN)),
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

    /// Lower the one-local, grouped-sum/count block used by a run-time tensor mean as a C
    /// statement expression. Other blocks keep the compound-expression refusal.
    fn block_expression(&mut self, block: &radix_hir::HirBlock) -> Result<Operand, CodegenError> {
        let Some(tail) = block.expr.as_ref() else {
            return Err(not_yet("valueless block expression"));
        };
        if !matches!(
            block.statements.as_slice(),
            [radix_hir::HirStatement {
                kind: radix_hir::HirStatementKind::Local(_),
                ..
            }]
        ) || !matches!(
            tail.kind,
            HirExpressionKind::Binary(
                HirBinOp::HadamardDiv,
                ref numerator,
                ref denominator,
            ) if matches!(numerator.kind, HirExpressionKind::Reduction { group: Some(_), filum: false, .. })
                && matches!(denominator.kind, HirExpressionKind::Reduction { group: Some(_), filum: false, .. })
        ) {
            return Err(not_yet("block expression outside the run-time tensor mean"));
        }
        let mut out = String::new();
        for statement in &block.statements {
            self.statement(&mut out, statement)?;
        }
        let value = self.expr(tail)?;
        Ok(Operand::new(
            format!("(__extension__ ({{ {out}{}; }}))", value.text),
            value.value,
        )
        .with_effect(true))
    }

    /// Dispatch compound forms to their owning emitter, rejecting unhandled HIR by name.
    /// Conditional values require tail-only arms; generic and propagating calls reject.
    /// Statement control flow and error handling belong to `stmt.rs`.
    fn compound_expression(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        match &expr.kind {
            HirExpressionKind::FormatCall(template, args) => self.template(*template, args),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch: None,
                else_block: Some(else_block),
            } => self.conditional(expr, cond, then_block, else_block),
            HirExpressionKind::Empty => {
                match expr
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    Some(Ty::Set(elem)) => self.empty_set(elem),
                    Some(Ty::Map(k, v)) => self.empty_map(k, v),
                    Some(Ty::Tensor(elem)) => self.empty_tensor(expr, elem),
                    _ => self.empty_list(expr),
                }
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                prelude,
                raw_binding,
                filter,
                op,
                group,
                filum,
                ..
            } if (!prelude.is_empty()
                || raw_binding.is_some()
                || lockstep.iter().any(|extra| extra.raw_binding.is_some())
                || filter.is_some())
                && matches!(
                    op,
                    radix_hir::HirReductionOp::Sum
                        | radix_hir::HirReductionOp::Product
                        | radix_hir::HirReductionOp::Max
                        | radix_hir::HirReductionOp::Min
                        | radix_hir::HirReductionOp::Count
                        | radix_hir::HirReductionOp::All
                        | radix_hir::HirReductionOp::Any
                        | radix_hir::HirReductionOp::First
                )
                && group.is_none()
                && !filum
                && (matches!(source.kind, HirExpressionKind::Range { .. })
                    || (prelude.is_empty() && raw_binding.is_none()
                        && lockstep.is_empty()
                        && source.ty.is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Tensor(elem)) if elem.ty() == Ty::Int || (matches!(op, radix_hir::HirReductionOp::Sum | radix_hir::HirReductionOp::Product | radix_hir::HirReductionOp::Count | radix_hir::HirReductionOp::All | radix_hir::HirReductionOp::Any) && matches!(elem.ty(), Ty::Float | Ty::Float32)))))
                    || lockstep.iter().any(|extra| {
                        matches!(extra.source.kind, HirExpressionKind::Range { .. })
                    })) =>
            {
                self.range_sum_reduction(expr)
            }
            HirExpressionKind::Reduction {
                lockstep,
                prelude,
                raw_binding,
                ..
            } if !prelude.is_empty()
                || raw_binding.is_some()
                || lockstep.iter().any(|extra| extra.raw_binding.is_some()) =>
            {
                Err(crate::error::reduction_binder_conversion_refusal())
            }
            HirExpressionKind::Reduction {
                op:
                    radix_hir::HirReductionOp::Product
                    | radix_hir::HirReductionOp::Max
                    | radix_hir::HirReductionOp::Min
                    | radix_hir::HirReductionOp::First,
                source,
                filter: Some(_),
                ..
            } if matches!(source.kind, HirExpressionKind::Range { .. }) => {
                self.range_sum_reduction(expr)
            }
            HirExpressionKind::Reduction {
                filter: Some(_), ..
            } => Err(not_yet("filtered reduction")),
            HirExpressionKind::Reduction {
                op: radix_hir::HirReductionOp::ArgMax | radix_hir::HirReductionOp::ArgMin,
                filum: false,
                ..
            } => self.tensor_arg_extremum_reduction(expr),
            HirExpressionKind::Reduction {
                op: radix_hir::HirReductionOp::Max | radix_hir::HirReductionOp::Min,
                filum: false,
                group: None,
                binding: None,
                body: None,
                identity: None,
                lockstep,
                walk_coordinates,
                source,
                ..
            } if lockstep.is_empty()
                && walk_coordinates.is_empty()
                && source.ty.is_some_and(|ty| {
                    classify(self.type_view(), ty).is_ok_and(|class| matches!(class, Ty::Tensor(_)))
                }) =>
            {
                self.tensor_extremum_reduction(expr)
            }
            HirExpressionKind::Reduction { filum: true, .. } => self.grid_float_reduction(expr),
            HirExpressionKind::Reduction {
                group: Some(_),
                filum: false,
                source,
                ..
            } if source.ty.is_some_and(|ty| {
                classify(self.type_view(), ty).is_ok_and(|class| matches!(class, Ty::Tensor(_)))
            }) =>
            {
                self.tensor_axis_reduction(expr)
            }
            HirExpressionKind::Reduction { .. } => self.range_sum_reduction(expr),
            HirExpressionKind::Block(block) => self.block_expression(block),
            HirExpressionKind::Array(elements) => {
                match expr
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    Some(Ty::Vector(element, width)) => {
                        self.vector_literal(elements, element, width)
                    }
                    Some(Ty::Matrix(element, rows, columns)) => {
                        self.matrix_literal(elements, element, rows, columns)
                    }
                    Some(Ty::Value) => self.valor_array_literal(elements),
                    _ => self.list_literal(expr, elements),
                }
            }
            HirExpressionKind::ReadLine(line) => self.read_line(expr, *line),
            HirExpressionKind::Index(base, index) => {
                if base.ty.is_some_and(|ty| {
                    classify(self.type_view(), ty).is_ok_and(|class| class == Ty::Value)
                }) {
                    return Err(not_yet("indexing a valor value"));
                }
                if let Some(Ty::Tensor(elem)) = base
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    return self.tensor_index_read(base, index, elem);
                }
                if let Some(Ty::Vector(element, width)) = base
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    if matches!(&index.kind, HirExpressionKind::Range { .. }) {
                        let Some(Ty::Vector(result_element, result_width)) = expr
                            .ty
                            .map(|ty| classify(self.type_view(), ty))
                            .transpose()?
                        else {
                            return Err(unsupported("vector range slice without a vector result"));
                        };
                        if result_element != element {
                            return Err(unsupported("vector range slice element mismatch"));
                        }
                        return self.vector_range_slice(base, index, result_element, result_width);
                    }
                    return self.vector_read(base, index, element, width);
                }
                if let Some(Ty::Matrix(element, rows, columns)) = base
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    return self.matrix_index_read(base, index, element, rows, columns);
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
                    self.copy_value(value, expr.ty)
                }
                radix_hir::HirArgMarker::Own => self.expr(expr),
                _ => Err(not_yet("value-side copy or own marker")),
            },
            HirExpressionKind::Format { value, .. } => {
                let value_class = value
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?;
                if matches!(value_class, Some(Ty::Decimal)) {
                    Err(not_yet("decimal format operator"))
                } else {
                    Err(not_yet("format operator"))
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, arm) => {
                if !type_args.is_empty() || arm.is_some() {
                    // The type-directed tensor reshape carries its target shape as
                    // a complete type argument and has no value arguments; its
                    // extents come from the resolved result type.
                    let formata = type_args.len() == 1
                        && arm.is_none()
                        && args.is_empty()
                        && receiver.ty.is_some_and(|receiver_ty| {
                            matches!(classify(self.type_view(), receiver_ty), Ok(Ty::Tensor(_)))
                                && radix_intrinsics::lookup_method_for_type_id(
                                    receiver_ty,
                                    self.types,
                                    self.names.resolve_symbol(*method),
                                    0,
                                )
                                .is_some_and(|entry| {
                                    matches!(
                                        entry.mir_kind,
                                        radix_intrinsics::IntrinsicMirKind::Collection(
                                            radix_types::MirCollectionOp::TensorReshape
                                        )
                                    )
                                })
                        });
                    if !formata {
                        return Err(not_yet("generic or propagating method call"));
                    }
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
                if self.instances.is_generic(*def_id) {
                    let ty = expr.ty.ok_or_else(|| {
                        unsupported("generic genus construction without an analyzed type")
                    })?;
                    let Ty::Class(instance) = classify(self.type_view(), ty)? else {
                        return Err(unsupported(
                            "generic genus construction without an analyzed instance",
                        ));
                    };
                    return self.construct(instance, &given, None);
                }
                if self.variant(*def_id).is_some() {
                    return self.construct_variant(*def_id, &given);
                }
                self.construct(*def_id, &given, None)
            }
            HirExpressionKind::Ascribe {
                target,
                entries: Some(entries),
                ..
            } => match classify(self.type_view(), *target)? {
                Ty::Class(def_id) => self.construct_entries(def_id, entries),
                Ty::Record(id) => self.construct_record(id, entries),
                Ty::Map(k, v) => self.map_entries(k, v, entries),
                _ => Err(not_yet("object literal that is not a genus")),
            },
            // `value ∷ T`: the value, checked against the type it is given.
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } => self.ascribed_expression(source, *target),
            // `x is none` / `x not is none`.
            HirExpressionKind::TypeCheck {
                positive,
                expr: subject,
                ty,
                ..
            } if matches!(
                self.types.get(*ty),
                radix_types::Type::Primitive(radix_types::Primitive::None)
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
                ..
            } => self.payload_type_test(*positive, subject, *ty),
            HirExpressionKind::Field(base, name) => self.field_read(base, *name),
            HirExpressionKind::Call(callee, type_args, args, arm) => {
                if arm.is_some() {
                    return Err(not_yet("generic or propagating call"));
                }
                if type_args.is_empty() {
                    let resolved = if let HirExpressionKind::Path(def) = callee.kind {
                        radix_types::find_resolved_generic_call(
                            &self.types.resolved_generic_calls,
                            Some(def),
                            expr.id,
                        )
                        .and_then(|row| {
                            row.bindings
                                .iter()
                                .map(|binding| match binding.witness {
                                    radix_types::GenericWitness::Type(ty) => {
                                        let ty = match self.types.get(ty) {
                                            radix_types::Type::Param(name) => self
                                                .subst
                                                .as_ref()
                                                .and_then(|subst| {
                                                    subst.iter().find(|(key, _)| key == name)
                                                })
                                                .map_or(ty, |(_, concrete)| *concrete),
                                            _ => ty,
                                        };
                                        Some(ty)
                                    }
                                    _ => None,
                                })
                                .collect::<Option<Vec<_>>>()
                        })
                    } else {
                        None
                    };
                    if let Some(types) = resolved.filter(|types| !types.is_empty()) {
                        self.generic_call(callee, &types, args)
                    } else {
                        self.call(expr, callee, args)
                    }
                } else {
                    self.generic_call(callee, type_args, args)
                }
            }
            HirExpressionKind::Closure(params, ret, _err, body) => {
                self.closure(expr, params, *ret, body)
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.call_default(body, default, expr)
            }
            HirExpressionKind::Route { route, opener } => self.ad_route(*route, opener.as_deref()),
            // A stored range value (`0 ‥ 6` as a value, not a loop header).
            // An implied head carries its ascending origin into the stored
            // carrier so a later stored walk never descends.
            HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                implied_start,
                ..
            } => {
                self.intervallum_value(start, end, step.as_deref(), *kind, *implied_start, expr.ty)
            }
            other => Err(not_yet(construct_name(other))),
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
        let class = classify(self.type_view(), target)?;
        if let Ty::Matrix(element, rows, columns) = class
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.matrix_literal(elements, element, rows, columns);
        }
        if let HirExpressionKind::Array(elements) = &source.kind {
            if let Ty::Vector(element, width) = class {
                return self.vector_literal(elements, element, width);
            }
            if let Ty::List(elem) = class {
                let value = self.list_literal_with_elem(
                    source,
                    elements,
                    elem,
                    !self.is_fixed_list_type(target),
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
            HirExpressionKind::Array(_) | HirExpressionKind::Empty
        );
        let widen = literal && matches!(class, Ty::List(_)) && !self.is_fixed_list_type(target);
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
                return Err(not_yet(
                    "member of an imported module that is not a plain function",
                ));
            }
        }
        let class = receiver
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?;
        if matches!(class, Some(Ty::Value)) {
            return Err(not_yet("valor method outside the conversion subset"));
        }
        if matches!(class, Some(Ty::Decimal)) {
            return Err(not_yet("decimal numeric method"));
        }
        if let Some(Ty::Class(_)) = class {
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
        if matches!(class, Some(Ty::Matrix(..))) {
            return self.matrix_method(expr, receiver, method, args);
        }
        if let Some(Ty::Tensor(elem)) = class {
            // Elementwise extrema lowers through its own element loop; every other
            // tensor method keeps the carrier-method dispatch. Named, spread or
            // marked arguments fall through so their refusal stays the canonical one.
            if args.len() == 1
                && matches!(self.names.resolve_symbol(method), "maximus" | "minimus")
                && !args
                    .iter()
                    .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
            {
                return self.tensor_extremum(expr, receiver, method, args, elem);
            }
            return self.tensor_method(receiver, method, args, elem, false, expr.ty);
        }
        if let Some(Ty::Vector(elem, width)) = class {
            return self.vector_method(expr, receiver, method, args, elem, width);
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
        if let Some(Ty::Range) = class {
            let Some(receiver_ty) = receiver.ty else {
                return Err(unsupported("range method without a resolved receiver"));
            };
            return self.interval_method(receiver_ty, receiver, method, args);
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
            return Err(not_yet("conditional with statements in a branch"));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("conditional without a resolved type"));
        };
        let class = classify(self.type_view(), ty)?;
        let test = self.expr(cond)?;
        if test.value != Value::Truth {
            if matches!(test.value, Value::Tensor(TensorElem::Bool)) {
                return self.tensor_conditional(expr, cond, then_block, else_block, test);
            }
            if matches!(test.value, Value::Vector(..)) {
                return self.vector_conditional(expr, cond, then_block, else_block, test);
            }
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

    /// Select a lane from a stable vector operand and expose its scalar C read carrier.
    fn vector_lane(value: &Operand, lane: u8) -> Result<Operand, CodegenError> {
        let Value::Vector(element, width) = value.value else {
            return Err(not_yet("vector lane projection from a scalar"));
        };
        if lane >= width {
            return Err(not_yet("vector lane projection outside the fixed carrier"));
        }
        let text = format!("({}).lanes[{lane}]", value.text);
        let (text, carrier) = match element {
            TensorElem::Bool => (text, Value::Truth),
            TensorElem::Sized(IntWidth::U64)
            | TensorElem::Modular(IntWidth::U64)
            | TensorElem::Bits(BitsWidth::B64) => (format!("((faber_i128){text})"), Value::Exact),
            TensorElem::Int
            | TensorElem::Sized(_)
            | TensorElem::Modular(_)
            | TensorElem::Bits(_) => (format!("((int64_t){text})"), Value::Int),
            TensorElem::Float => (text, Value::Float),
            TensorElem::Float32 => (text, Value::Float32),
            TensorElem::Opt | TensorElem::Class(_) => return Err(not_yet("genus vector lane")),
        };
        Ok(Operand::new(text, carrier).with_effect(value.effect))
    }

    /// Require a concrete vector result carrier, retaining its element store policy.
    fn vector_result_type(
        &self,
        ty: Option<radix_types::TypeId>,
    ) -> Result<(TensorElem, u8), CodegenError> {
        match classify(
            self.types,
            ty.ok_or_else(|| unsupported("vector result without a type"))?,
        )? {
            Ty::Vector(element, width) => Ok((element, width)),
            _ => Err(unsupported("vector lift with a non-vector result")),
        }
    }

    /// Assemble a lane sequence into its fixed-width by-value carrier.
    fn vector_result(
        &mut self,
        element: TensorElem,
        width: u8,
        lanes: &[String],
        prelude: &str,
        effect: bool,
    ) -> Operand {
        self.need_class(Ty::Vector(element, width));
        let name = crate::vector::carrier_name(element, width);
        let values = lanes.join(", ");
        Operand::new(
            wrap(prelude, &format!("({name}){{ .lanes = {{{values}}} }}")),
            Value::Vector(element, width),
        )
        .with_effect(effect)
    }

    /// Apply the element-store contract used by register-lane operations.
    fn vector_lane_store(
        &mut self,
        value: Operand,
        element: TensorElem,
    ) -> Result<Operand, CodegenError> {
        self.store(
            value,
            element.ty(),
            &HirStoreSite {
                kind: HirStoreKind::Element,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            },
        )
    }

    /// Emit one scalar operation from the already-analyzed lane types.
    fn vector_lane_binary(
        &mut self,
        op: HirBinOp,
        left: Operand,
        right: Operand,
        modular_origin: bool,
    ) -> Result<Operand, CodegenError> {
        let op = match op {
            HirBinOp::Hadamard => HirBinOp::Mul,
            HirBinOp::HadamardDiv => HirBinOp::Div,
            other => other,
        };
        if matches!(left.value, Value::Float | Value::Float32)
            || matches!(right.value, Value::Float | Value::Float32)
            || op == HirBinOp::TrueDiv
        {
            return self.float_binary(op, left, right);
        }
        match op {
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod => {
                let wide = self.modular_mode == ModularMode::PreserveWide && modular_origin;
                self.arithmetic(op, left, right, wide)
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq => self.comparison(op, left, right),
            HirBinOp::And | HirBinOp::Or => Self::logical(op, &left, &right),
            _ => Err(not_yet("vector lane operator outside the C carrier subset")),
        }
    }

    /// Apply an elementwise operator to vector lanes, broadcasting a scalar where needed.
    fn vector_binary(
        &mut self,
        op: HirBinOp,
        left_expr: &HirExpression,
        right_expr: &HirExpression,
        result_ty: Option<radix_types::TypeId>,
        mut left: Operand,
        mut right: Operand,
    ) -> Result<Operand, CodegenError> {
        let left_vector = matches!(left.value, Value::Vector(..));
        let right_vector = matches!(right.value, Value::Vector(..));
        let (left_element, left_width) = match left.value {
            Value::Vector(element, width) => (Some(element), Some(width)),
            _ => (None, None),
        };
        let (right_element, right_width) = match right.value {
            Value::Vector(element, width) => (Some(element), Some(width)),
            _ => (None, None),
        };
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
        ) {
            let (Some(width), Some(right_width)) = (left_width, right_width) else {
                return Err(not_yet("whole-vector equality with a scalar"));
            };
            if width != right_width {
                return Err(unsupported("whole-vector equality with mismatched widths"));
            }
            let mut prelude = self.bind(&mut left)?;
            prelude.push_str(&self.bind(&mut right)?);
            let equal_op = HirBinOp::Eq;
            let mut lanes = Vec::with_capacity(usize::from(width));
            for lane in 0..width {
                let left_lane = Self::vector_lane(&left, lane)?;
                let right_lane = Self::vector_lane(&right, lane)?;
                let equal = if matches!(
                    (left_lane.value, right_lane.value),
                    (Value::Float | Value::Float32, _) | (_, Value::Float | Value::Float32)
                ) {
                    self.float_binary(equal_op, left_lane, right_lane)?
                } else {
                    self.comparison(equal_op, left_lane, right_lane)?
                };
                lanes.push(equal.text);
            }
            let joined = lanes
                .into_iter()
                .map(|lane| format!("({lane})"))
                .collect::<Vec<_>>()
                .join(" && ");
            let text = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
                format!("(!({joined}))")
            } else {
                format!("({joined})")
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth)
                .with_effect(left.effect || right.effect));
        }

        if !matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::And
                | HirBinOp::Or
        ) {
            return Err(not_yet(binary_name(op)));
        }
        if matches!(left.value, Value::Tensor(_)) || matches!(right.value, Value::Tensor(_)) {
            return Err(not_yet("mixed tensor and vector lane lift"));
        }
        let (element, result_width) = self.vector_result_type(result_ty)?;
        let width = left_width.or(right_width).unwrap_or(result_width);
        if result_width != width
            || left_width.is_some_and(|source| source != width)
            || right_width.is_some_and(|source| source != width)
        {
            return Err(unsupported("vector lane lift with mismatched widths"));
        }
        let effect = left.effect || right.effect;
        let mut prelude = self.bind(&mut left)?;
        prelude.push_str(&self.bind(&mut right)?);
        let left_modular =
            left_element.is_some_and(|element| matches!(element, TensorElem::Modular(_)));
        let right_modular =
            right_element.is_some_and(|element| matches!(element, TensorElem::Modular(_)));
        let scalar_modular = |ty: Option<radix_types::TypeId>| {
            ty.is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
        };
        let modular_origin = left_modular
            || right_modular
            || scalar_modular(left_expr.ty)
            || scalar_modular(right_expr.ty);
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let left_lane = if left_vector {
                Self::vector_lane(&left, lane)?
            } else {
                left.clone()
            };
            let right_lane = if right_vector {
                Self::vector_lane(&right, lane)?
            } else {
                right.clone()
            };
            let value = self.vector_lane_binary(op, left_lane, right_lane, modular_origin)?;
            let value = self.vector_lane_store(value, element)?;
            if value.value != Value::from(element.ty()) {
                return Err(unsupported(
                    "vector lane result without an element store check",
                ));
            }
            lanes.push(value.text);
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Lift unary negation and boolean `not` over every register lane.
    fn vector_unary(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        mut value: Operand,
    ) -> Result<Operand, CodegenError> {
        let Value::Vector(source_element, width) = value.value else {
            return Err(unsupported("unary vector lift on a non-vector"));
        };
        let (element, result_width) = self.vector_result_type(operand.ty)?;
        if width != result_width {
            return Err(unsupported("unary vector lift with mismatched widths"));
        }
        if !matches!(op, HirUnOp::Neg | HirUnOp::Not) {
            return Err(not_yet(
                "unary vector operator outside the C carrier subset",
            ));
        }
        let effect = value.effect;
        let prelude = self.bind(&mut value)?;
        let modular_origin = matches!(source_element, TensorElem::Modular(_))
            || matches!(element, TensorElem::Modular(_));
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let lane = Self::vector_lane(&value, lane)?;
            let result = match op {
                HirUnOp::Neg if matches!(lane.value, Value::Float | Value::Float32) => {
                    Self::float_negate(&lane)
                }
                HirUnOp::Neg => {
                    let zero = self.int(0)?;
                    let wide = self.modular_mode == ModularMode::PreserveWide && modular_origin;
                    self.arithmetic(HirBinOp::Sub, zero, lane, wide)?
                }
                HirUnOp::Not if lane.value == Value::Truth => {
                    Operand::new(format!("(!{})", lane.text), Value::Truth).with_effect(lane.effect)
                }
                HirUnOp::Not => return Err(unsupported("logical not of a non-boolean vector")),
                HirUnOp::BitNot => {
                    return Err(not_yet(
                        "unary vector operator outside the C carrier subset",
                    ));
                }
            };
            let result = self.vector_lane_store(result, element)?;
            if result.value != Value::from(element.ty()) {
                return Err(unsupported(
                    "unary vector lane without an element store check",
                ));
            }
            lanes.push(result.text);
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Emit a per-lane selection from a boolean vector mask and scalar/vector branches.
    fn vector_conditional(
        &mut self,
        expr: &HirExpression,
        _cond: &HirExpression,
        then_block: &radix_hir::HirBlock,
        else_block: &radix_hir::HirBlock,
        mut condition: Operand,
    ) -> Result<Operand, CodegenError> {
        fn arm(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
            if block.statements.is_empty() {
                block.expr.as_deref()
            } else {
                None
            }
        }
        let (Some(then_expr), Some(else_expr)) = (arm(then_block), arm(else_block)) else {
            return Err(not_yet("vector conditional with statements in a branch"));
        };
        let Value::Vector(mask_element, width) = condition.value else {
            return Err(unsupported("vector selection with a scalar condition"));
        };
        if mask_element != TensorElem::Bool {
            return Err(unsupported(
                "vector selection condition is not a boolean vector",
            ));
        }
        let (element, result_width) = self.vector_result_type(expr.ty)?;
        if width != result_width {
            return Err(unsupported("vector selection with mismatched widths"));
        }
        let mut then_value = self.expr(then_expr)?;
        let mut else_value = self.expr(else_expr)?;
        for value in [&mut then_value, &mut else_value] {
            if !matches!(value.value, Value::Vector(..)) {
                let scalar = std::mem::replace(value, Operand::new(String::new(), Value::Void));
                *value = self.vector_lane_store(scalar, element)?;
            }
            match value.value {
                Value::Vector(_, source_width) if source_width == width => {}
                Value::Vector(..) => {
                    return Err(unsupported("vector selection branch carrier mismatch"));
                }
                carrier if carrier == Value::from(element.ty()) => {}
                _ => {
                    return Err(unsupported(
                        "vector selection scalar branch carrier mismatch",
                    ));
                }
            }
        }
        let effect = condition.effect || then_value.effect || else_value.effect;
        let mut prelude = self.bind(&mut condition)?;
        prelude.push_str(&self.bind(&mut then_value)?);
        prelude.push_str(&self.bind(&mut else_value)?);
        self.need_class(Ty::Vector(element, width));
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let test = Self::vector_lane(&condition, lane)?;
            let then_lane = if matches!(then_value.value, Value::Vector(..)) {
                Self::vector_lane(&then_value, lane)?
            } else {
                then_value.clone()
            };
            let else_lane = if matches!(else_value.value, Value::Vector(..)) {
                Self::vector_lane(&else_value, lane)?
            } else {
                else_value.clone()
            };
            let then_lane = self.vector_lane_store(then_lane, element)?;
            let else_lane = self.vector_lane_store(else_lane, element)?;
            lanes.push(format!(
                "({} ? {} : {})",
                test.text, then_lane.text, else_lane.text
            ));
        }
        Ok(self.vector_result(element, width, &lanes, &prelude, effect))
    }

    /// Lower vector `maximum`/`minimum` methods from their canonical method identities.
    fn vector_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[radix_hir::HirCallArg],
        element: TensorElem,
        width: u8,
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method);
        // Whole-vector reductions: `norm` squares the lanes into binary64 and takes
        // one square root in the element carrier, and `longitudo` is the fixed lane
        // count. Other zero-argument vector methods remain named refusals.
        if matches!(name, "norm" | "longitudo") {
            if !args.is_empty() {
                return Err(unsupported("vector norm or length method arity"));
            }
            let mut receiver_value = self.expr(receiver)?;
            if receiver_value.value != Value::Vector(element, width) {
                return Err(unsupported("vector norm receiver carrier mismatch"));
            }
            let effect = receiver_value.effect;
            let prelude = self.bind(&mut receiver_value)?;
            if name == "longitudo" {
                // The lane count is an `int64_t` value like every other
                // `Value::Int` operand, so `%" PRId64` consumers never see a
                // narrower argument.
                return Ok(
                    Operand::new(wrap(&prelude, &format!("(int64_t){width}")), Value::Int)
                        .with_effect(effect),
                );
            }
            self.support.need(Helper::Float);
            // Raw lane reads widen each element exactly; every numeric lane is a
            // scalar C type, so one cast reaches binary64 without a carrier detour.
            let mut terms = Vec::with_capacity(usize::from(width));
            for lane in 0..width {
                let term = format!("({}).lanes[{lane}]", receiver_value.text);
                terms.push(format!("((double){term}) * ((double){term})"));
            }
            let (text, class) =
                crate::tensor::reduction_carrier(element, format!("sqrt({})", terms.join(" + ")))?;
            return Ok(Operand::new(wrap(&prelude, &text), class).with_effect(effect));
        }
        let maximum = match name {
            "maximus" => true,
            "minimus" => false,
            _ => return Err(not_yet("vector method outside the C carrier subset")),
        };
        let [arg] = args else {
            return Err(unsupported("vector extremum method arity"));
        };
        let mut receiver_value = self.expr(receiver)?;
        let mut arg_value = self.expr(&arg.expr)?;
        if receiver_value.value != Value::Vector(element, width) {
            return Err(unsupported("vector extremum receiver carrier mismatch"));
        }
        let (result_element, result_width) = self.vector_result_type(expr.ty)?;
        if result_width != width {
            return Err(unsupported("vector extremum width mismatch"));
        }
        let effect = receiver_value.effect || arg_value.effect;
        let mut prelude = self.bind(&mut receiver_value)?;
        prelude.push_str(&self.bind(&mut arg_value)?);
        let mut lanes = Vec::with_capacity(usize::from(width));
        for lane in 0..width {
            let left = Self::vector_lane(&receiver_value, lane)?;
            let right = if matches!(arg_value.value, Value::Vector(..)) {
                Self::vector_lane(&arg_value, lane)?
            } else {
                arg_value.clone()
            };
            let result = if matches!(left.value, Value::Float | Value::Float32) {
                self.support.need(Helper::Float);
                let suffix = if left.value == Value::Float32 {
                    "f32"
                } else {
                    "f64"
                };
                let helper = if maximum {
                    "faber_maximum"
                } else {
                    "faber_minimum"
                };
                let effect = left.effect || right.effect;
                let mut operands = [left, right];
                let prelude = self.sequence(&mut operands)?;
                let [left, right] = operands;
                Operand::new(
                    wrap(
                        &prelude,
                        &format!("{helper}_{suffix}({}, {})", left.text, right.text),
                    ),
                    left.value,
                )
                .with_effect(effect)
            } else {
                let comparison = self.comparison(
                    if maximum { HirBinOp::Gt } else { HirBinOp::Lt },
                    left.clone(),
                    right.clone(),
                )?;
                Operand::new(
                    format!("({} ? {} : {})", comparison.text, left.text, right.text),
                    left.value,
                )
                .with_effect(left.effect || right.effect)
            };
            let result = self.vector_lane_store(result, result_element)?;
            if result.value != Value::from(result_element.ty()) {
                return Err(unsupported(
                    "vector extremum lane without an element store check",
                ));
            }
            lanes.push(result.text);
        }
        Ok(self.vector_result(result_element, width, &lanes, &prelude, effect))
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
            return Err(not_yet("call default body with statements"));
        }
        let Some(call_expr) = body.expr.as_deref() else {
            return Err(unsupported("call default without a call"));
        };
        let Some(ty) = expr.ty else {
            return Err(unsupported("call default without a resolved type"));
        };
        let class = classify(self.type_view(), ty)?;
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
            return Err(not_yet("generic call through a value"));
        };
        let def_id = *def_id;
        if let Some(sizes) = self.creator_sizes.get(&def_id) {
            if sizes.len() != type_args.len() {
                return Err(not_yet("creator size arguments without C values"));
            }
            let values: Result<Vec<_>, _> = type_args
                .iter()
                .map(|ty| {
                    let radix_types::Type::Param(name) = self.types.get(*ty) else {
                        return Err(not_yet("creator size arguments without C values"));
                    };
                    match radix_types::parse_explicit_size(self.names.resolve_symbol(*name)) {
                        Some(radix_types::ExplicitSize::Natural(value))
                            if i64::try_from(value).is_ok() =>
                        {
                            Ok(format!("INT64_C({value})"))
                        }
                        _ => Err(not_yet("creator size arguments without C values")),
                    }
                })
                .collect();
            return self.invoke_with_sizes(def_id, None, args, &values?);
        }
        let Some(function) = self.generic_functions.get(&def_id).cloned() else {
            if self.generics.contains(&def_id) {
                return Err(not_yet("generic function"));
            }
            return Err(not_yet("call to a function outside the program"));
        };
        if !Self::is_identity_generic(&function, self.types) {
            return self.generic_function_instance(&function, def_id, type_args, args);
        }
        if type_args.len() != 1 {
            return Err(not_yet("generic or propagating call"));
        }
        let class = classify(self.type_view(), type_args[0])?;
        if returns(self.type_view(), type_args[0])? != Some(class) {
            return Err(not_yet("generic identity with a void-like type"));
        }
        let takes_arena =
            self.arena && !(function.is_static || self.static_functions.contains(&def_id));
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
            if takes_arena {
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
            let arena_mark = if takes_arena {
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
            None,
            &[],
            takes_arena,
            None,
        )
    }

    /// Specialize a generic function at a concrete call: one C copy per declaration and
    /// concrete type-argument list, its signature and body classified under the substitution.
    /// A plain synchronous declaration whose arguments are fully concrete `Typus` parameters
    /// is admitted; a generator, kernel, async, failable, test, or command shape, a defaulted
    /// or inferred argument, and any signature the substitution cannot classify stay named
    /// refusals. Repeated calls over one argument list reuse the copy.
    fn generic_function_instance(
        &mut self,
        function: &radix_hir::HirFunction,
        def_id: DefId,
        type_args: &[radix_types::TypeId],
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if function.is_generator
            || function.is_async
            || function.is_kernel
            || function.test.is_some()
            || function.cli_args.is_some()
            || function.err_ty.is_some()
            || function.type_params.len() != type_args.len()
            || function.type_params.iter().any(|param| {
                param.kind != radix_syntax::GenericParamKind::Type || param.default.is_some()
            })
            || type_args.iter().any(|arg| {
                matches!(
                    self.types.get(*arg),
                    radix_types::Type::Param(_) | radix_types::Type::Infer(_)
                )
            })
        {
            return Err(not_yet("generic or propagating call"));
        }
        let key = (def_id, type_args.to_vec());
        let synthetic = match self.function_instances.get(&key) {
            Some(synthetic) => *synthetic,
            None => {
                if self.next_function_instance <= self.function_instance_floor {
                    return Err(not_yet("generic function instance id space"));
                }
                let synthetic = DefId(self.next_function_instance);
                self.next_function_instance -= 1;
                self.function_instances.insert(key, synthetic);
                self.function_substs.insert(
                    synthetic,
                    function
                        .type_params
                        .iter()
                        .map(|param| param.name)
                        .zip(type_args.iter().copied())
                        .collect(),
                );
                // The copy's signature is classified under its substitution; the body is
                // written after the current one, in `flush_function_instances`.
                let saved = self.subst.take();
                let signature = self.signature(
                    synthetic,
                    def_id,
                    function,
                    None,
                    Some(synthetic),
                    false,
                    true,
                );
                self.subst = saved;
                signature?;
                self.pending_function_instances.push((synthetic, def_id));
                synthetic
            }
        };
        self.invoke(synthetic, None, args)
    }

    /// Route a path callee to a function-pointer local, variant constructor, or direct call.
    /// An optional-chain method reference is a guarded receiver call; computed callees are
    /// refused. Argument stores are handled by the selected route.
    fn call(
        &mut self,
        expr: &HirExpression,
        callee: &HirExpression,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        if let HirExpressionKind::OptionalChain(subject, kind) = &callee.kind {
            let radix_hir::HirOptionalChainKind::Member(method) = kind else {
                return Err(not_yet("optional call chaining"));
            };
            return self.optional_method_call(expr, subject, *method, args);
        }
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return Err(not_yet("call through a value"));
        };
        // A call through a function-value local is an indirect call.
        if let Some((name, Ty::Func(id))) = self.local_place(*def_id) {
            return self.call_function_value(&name, id, args);
        }
        if self.variant(*def_id).is_some() {
            return self.construct_variant_call(*def_id, args);
        }
        // An analyzed identity argument can supply its concrete type as the witness.
        // Unresolved arguments still take the ordinary refusal path.
        if let Some(function) = self.generic_functions.get(def_id)
            && Self::is_identity_generic(function, self.types)
            && args.len() == 1
            && let Some(ty) = args[0].expr.ty
            && !matches!(
                self.types.get(ty),
                radix_types::Type::Param(_) | radix_types::Type::Infer(_)
            )
        {
            return self.generic_call(callee, &[ty], args);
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
                return Err(not_yet("named or spread argument"));
            }
            let class = classify(self.type_view(), param.ty)?;
            let shared = matches!(class, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
            match arg.marker {
                Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut) if !shared => {
                    return Err(not_yet(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                Some(radix_hir::HirArgMarker::Axis) => {
                    return Err(not_yet(
                        "access marker on an argument that is not a list or genus",
                    ));
                }
                _ => {}
            }
            let mut operand = self.store_source(&arg.expr, class)?;
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                operand = self.copy_value(operand, arg.expr.ty)?;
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
        let ret = returns(self.type_view(), ret_ty)?;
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
            || function.type_params[0].kind != radix_syntax::GenericParamKind::Type
            || function.params.len() != 1
            || function.err_ty.is_some()
            || function.cli_args.is_some()
            || function.is_async
            || function.is_generator
            || function.is_kernel
            || function.test.is_some()
        {
            return false;
        }
        let generic = &function.type_params[0];
        let parameter = &function.params[0];
        if parameter.mode != radix_hir::HirParamMode::Owned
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
            radix_hir::HirStatementKind::Return(Some(value))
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
            return Err(not_yet("stream route"));
        };
        let Some(symbol) = leaf_routes::route_symbol(&route) else {
            return Err(not_yet("stream route"));
        };
        if !leaf_routes::declared(prefix) {
            return Err(not_yet("stream route"));
        }
        let Some(header) = leaf_routes::declared_prefix(prefix) else {
            return Err(not_yet("stream route"));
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
        if classify(self.type_view(), ty)? != Ty::Opt(Inner::Text) {
            return Err(not_yet("input read into a slot that is not string ∪ none"));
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
                    return Err(not_yet("ref or mut argument that is not a local"));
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
            _ => Err(not_yet("ref or mut argument that is not a plain local")),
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
        self.invoke_with_sizes(def_id, receiver, args, &[])
    }

    fn invoke_with_sizes(
        &mut self,
        def_id: DefId,
        receiver: Option<Operand>,
        args: &[radix_hir::HirCallArg],
        sizes: &[String],
    ) -> Result<Operand, CodegenError> {
        if self.creator_sizes.get(&def_id).map_or(0, Vec::len) != sizes.len() {
            return Err(not_yet("creator size arguments without C values"));
        }
        let Some(function) = self.functions.get(&def_id) else {
            if self.generics.contains(&def_id) {
                return Err(not_yet("generic function"));
            }
            return Err(not_yet("call to a function outside the program"));
        };
        let (name, takes_arena) = {
            let (name, takes_arena) = function.direct_call_target();
            (name.to_owned(), takes_arena)
        };
        let (params, pointees, omissions, ret, err, is_async, generator, sret) = (
            function.params.clone(),
            function.pointee.clone(),
            function.omissions.clone(),
            function.ret,
            function.err,
            function.is_async,
            function.generator,
            function.sret.clone(),
        );
        if generator {
            return Err(not_yet("generator call outside for from"));
        }
        if is_async && self.awaiting_async_function != Some(def_id) {
            return Err(not_yet("async call without await-binding"));
        }
        // A call from a function to itself is no use: a function only it
        // calls is as unused as one nothing calls.
        if self.current != Some(def_id) {
            self.called.insert(def_id);
        }
        if receiver.is_some() != function.receiver.is_some() {
            return Err(unsupported("method called without a receiver"));
        }
        let size_axes = self.size_param_axes.get(&def_id).cloned();
        self.emit_call(
            &name,
            &params,
            &pointees,
            &omissions,
            ret,
            err,
            receiver,
            args,
            size_axes.as_deref(),
            sizes,
            takes_arena,
            sret.as_ref(),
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
            return Err(not_yet(reason));
        }
        if import.err.is_some() {
            return Err(not_yet("imported function with an error channel"));
        }
        let mut params = Vec::with_capacity(import.params.len());
        let pointees = import
            .params
            .iter()
            .map(|param| {
                if param.optional {
                    return Err(not_yet("imported function with an optional parameter"));
                }
                let borrowed = matches!(
                    param.mode,
                    radix_types::SemanticParamMode::Ref | radix_types::SemanticParamMode::MutRef
                );
                let pointee = if borrowed {
                    crate::ty::classify_ref(self.type_view(), param.ty)?
                } else {
                    None
                };
                let class = match pointee {
                    Some(class) => class,
                    None => classify(self.type_view(), param.ty)?,
                };
                if borrowed
                    && pointee.is_none()
                    && !matches!(
                        class,
                        Ty::List(_)
                            | Ty::Tensor(_)
                            | Ty::Text
                            | Ty::Regex
                            | Ty::Match
                            | Ty::Class(_)
                            | Ty::Opt(Inner::Class(_))
                    )
                {
                    return Err(not_yet("borrowed parameter without a scalar class"));
                }
                if crate::ty::mentions_genus(class) {
                    return Err(not_yet("imported function with a genus-typed parameter"));
                }
                self.need_class(class);
                params.push(class);
                Ok(pointee.is_some())
            })
            .collect::<Result<Vec<bool>, CodegenError>>()?;
        let ret = import
            .ret
            .map(|ty| crate::ty::returns(self.type_view(), ty))
            .transpose()?
            .flatten();
        if let Some(class) = ret {
            if crate::ty::mentions_genus(class) {
                return Err(not_yet("imported function with a genus-typed return"));
            }
            self.need_class(class);
        }
        let omissions = vec![Omission::Required; params.len()];
        let takes_arena = self.arena && !import.is_static;
        let sret = if import.is_static {
            self.static_sret_for_return(import.ret, ret)?
        } else {
            None
        };
        let used = crate::UsedImport {
            c_name: import.c_name.clone(),
            params: params
                .iter()
                .copied()
                .zip(pointees.iter().copied())
                .collect(),
            ret,
            takes_arena,
            sret: sret.clone(),
        };
        // The prototype travels with the first use; a second call reuses it.
        let c_name = import.c_name.clone();
        if self.used_import_names.insert(c_name.clone()) {
            self.used_imports.push(used);
        }
        self.emit_call(
            &c_name,
            &params,
            &pointees,
            &omissions,
            ret,
            None,
            None,
            args,
            None,
            &[],
            takes_arena,
            sret.as_ref(),
        )
    }

    /// Emit the initializer call for a direct local generator invocation.
    pub(crate) fn generator_init_call(
        &mut self,
        def_id: DefId,
        args: &[radix_hir::HirCallArg],
        frame: &str,
    ) -> Result<Operand, CodegenError> {
        let function = self
            .functions
            .get(&def_id)
            .ok_or_else(|| unsupported("generator without a collected signature"))?;
        if !function.generator {
            return Err(unsupported("non-generator passed to generator initializer"));
        }
        let name = format!("{}_init", function.name);
        let params = function.params.clone();
        let pointees = function.pointee.clone();
        let omissions = function.omissions.clone();
        let takes_arena = function.takes_arena;
        self.emit_call(
            &name,
            &params,
            &pointees,
            &omissions,
            None,
            None,
            Some(Operand::new(format!("&{frame}"), Value::Void)),
            args,
            None,
            &[],
            takes_arena,
            None,
        )
    }

    /// Emit the shared direct-call ABI for local functions, methods, and imports.
    ///
    /// Arguments are checked against parameter carriers, with the arena first when
    /// `takes_arena` is true and an error channel last when declared. `params` excludes the receiver.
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
        size_axes: Option<&[Vec<(usize, usize)>]>,
        sizes: &[String],
        takes_arena: bool,
        sret: Option<&crate::static_stack::StaticSret>,
    ) -> Result<Operand, CodegenError> {
        if args.len() > params.len() {
            return Err(unsupported("call with omitted or extra arguments"));
        }
        let mut operands = Vec::with_capacity(params.len() + 1);
        let size_offset = usize::from(receiver.is_some());
        operands.extend(receiver);
        for (index, param) in params.iter().enumerate() {
            // What fills this argument slot: a given argument, the
            // parameter's default, or none. The runner fills a default at
            // the call site (`lower_direct_call_args`), so the same
            // evaluation happens here, in the caller.
            let (expr, marker) = match args.get(index) {
                Some(arg) => {
                    if arg.name.is_some() || arg.spread {
                        return Err(not_yet("named or spread argument"));
                    }
                    (Some(&arg.expr), arg.marker)
                }
                None => match &omissions[index] {
                    Omission::Required => {
                        return Err(unsupported("call with omitted or extra arguments"));
                    }
                    Omission::Default(default) => (Some(default.as_ref()), None),
                    Omission::Omitted => (None, None),
                },
            };
            let pointer = pointees.get(index).copied().unwrap_or(false);
            operands.push(self.invoke_argument(*param, pointer, expr, marker)?);
        }
        let (bindings, guard) =
            self.size_guard(size_axes, params, pointees, &mut operands, size_offset)?;
        let prelude = format!("{bindings}{}", self.sequence(&mut operands)?);
        let prelude = format!("{prelude}{guard}");
        let channel = err.map(|_| {
            let name = format!("faber_t{}", self.temps);
            self.temps += 1;
            name
        });
        let mut slots = Vec::with_capacity(operands.len() + 2);
        if takes_arena {
            slots.push("faber_a".to_owned());
        } else if let Some(sret) = sret {
            slots.push(self.alloc_static_sret_arg(sret)?);
        }
        slots.extend(sizes.iter().cloned());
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
        // An unhandled text-payload fault traps with the payload itself, the
        // runner's unhandled form; other payload classes keep the generic trap.
        let unhandled = match err {
            Some(Ty::Text) => {
                let channel_name = channel.as_deref().unwrap_or_default();
                self.support.need(Helper::Trap);
                Some(format!(
                    "faber_trap_dynamic((const char *)({channel_name}).value);"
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

    /// Emit the run-time extent comparison a size-generic call makes before it runs.
    ///
    /// Each size parameter's `(argument, axis)` places come from the callee declaration;
    /// every place is bound to a temporary first, so an argument expression is evaluated
    /// once. Extents then read the argument tensor's carrier shape, through the pointer
    /// when the parameter takes the caller's handle (`pointees`). A disagreeing call
    /// traps with the runner's shape-mismatch words. The returned binding text precedes
    /// ordinary call sequencing, and the guard text follows it.
    fn size_guard(
        &mut self,
        size_axes: Option<&[Vec<(usize, usize)>]>,
        params: &[Ty],
        pointees: &[bool],
        operands: &mut [Operand],
        offset: usize,
    ) -> Result<(String, String), CodegenError> {
        let Some(groups) = size_axes else {
            return Ok((String::new(), String::new()));
        };
        let mut indices: Vec<usize> = groups
            .iter()
            .flat_map(|group| group.iter().map(|(index, _)| *index))
            .collect();
        indices.sort_unstable();
        indices.dedup();
        let mut bindings = String::new();
        for index in indices {
            let Some(operand) = operands.get_mut(offset + index) else {
                return Err(unsupported("size parameter bound by an omitted argument"));
            };
            if operand.constant.is_none() && operand.value != Value::Void {
                bindings.push_str(&self.bind(operand)?);
            }
        }
        // An installed handler or the enclosing function's error channel receives
        // the mismatch, so its text must outlive this statement: the arena owns a
        // copy of the formatted reason. Without a destination the run traps with
        // the same words from the stack buffer.
        let catchable = self.channels.last().is_some()
            || self
                .current
                .and_then(|current| self.functions.get(&current))
                .is_some_and(|current| current.err.is_some());
        if catchable {
            self.support.need(Helper::Arena);
        }
        let mut guard = String::new();
        for group in groups {
            if group.len() < 2 {
                continue;
            }
            let mut extents = Vec::with_capacity(group.len());
            for (index, axis) in group {
                let Some(operand) = operands.get(offset + *index) else {
                    return Err(unsupported("size parameter bound by an omitted argument"));
                };
                let Some(Ty::Tensor(elem)) = params.get(*index) else {
                    return Err(not_yet("size parameter bound by a non-tensor argument"));
                };
                self.support.need(Helper::Tensor(elem.family()));
                let place = if pointees.get(*index).copied().unwrap_or(false) {
                    format!("(*{})", operand.text)
                } else {
                    operand.text.clone()
                };
                extents.push(format!(
                    "faber_tensor_{}_shape({})[{}]",
                    elem.marker(),
                    place,
                    axis
                ));
            }
            let cell = format!("faber_g{}", self.temps);
            self.temps += 1;
            guard.push_str(&format!("int64_t {cell} = {}; ", extents[0]));
            for other in &extents[1..] {
                if catchable && self.current_is_static_body() {
                    self.support.need(Helper::Text);
                    let route = self.fault_route("faber_reason.s");
                    guard.push_str(&format!(
                        "if ({cell} != {other}) {{ \
                         static _Thread_local struct {{ int64_t bytes; int64_t cps; char s[128]; }} faber_reason; \
                         int faber_rn = snprintf(faber_reason.s, sizeof faber_reason.s, \
                         \"tensor runtime shape mismatch: %\" PRId64 \" != %\" PRId64, {cell}, {other}); \
                         size_t faber_rl = faber_rn > 0 ? ((size_t)faber_rn < sizeof faber_reason.s ? (size_t)faber_rn : sizeof faber_reason.s - 1) : 0; \
                         faber_reason.bytes = (int64_t)faber_rl; \
                         faber_reason.cps = (int64_t)faber_rl; \
                         {route} }} "
                    ));
                } else {
                    let reason = format!(
                        "char faber_reason[128]; (void)snprintf(faber_reason, \
                         sizeof faber_reason, \"tensor runtime shape mismatch: %\" \
                         PRId64 \" != %\" PRId64, {cell}, {other}); "
                    );
                    let route = if catchable {
                        self.support.need(Helper::Arena);
                        self.fault_route(
                            "faber_text_copy(faber_a, faber_reason, strlen(faber_reason))",
                        )
                    } else {
                        self.support.need(Helper::Trap);
                        "faber_trap(faber_reason);".to_owned()
                    };
                    guard.push_str(&format!("if ({cell} != {other}) {{ {reason}{route} }} "));
                }
            }
        }
        Ok((bindings, guard))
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
        let shared = matches!(param, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
        match marker {
            // Lists and genera already alias through their pointer representation; scalars
            // require a pointer parameter to expose the caller's cell. `copy_value` only
            // duplicates its supported list/genus forms; `own` adds no copy.
            Some(radix_hir::HirArgMarker::Ref | radix_hir::HirArgMarker::Mut)
                if !shared && !pointer =>
            {
                return Err(not_yet(
                    "access marker on an argument that is not a list or genus",
                ));
            }
            Some(radix_hir::HirArgMarker::Axis) => {
                return Err(not_yet(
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
            let value = self.store_source(expr, param)?;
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
        let mut operand = self.store_source(expr, param)?;
        // Supported mutable aggregates must be duplicated before the callee can alias them.
        if marker == Some(radix_hir::HirArgMarker::Copy) {
            operand = self.copy_value(operand, expr.ty)?;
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
                // ruling: integers are capped at 64 bits (ruling 17)
                return Err(impossible("integer constant beyond i64"));
            }
            operand.text = self.store_exact(&operand, "\"argument\"");
            operand.value = Value::Int;
            operand.narrow = None;
        }
        // A present value passed to an optional parameter is wrapped, and a static
        // function value widens cleanly into a non-static parameter with the same C ABI.
        if matches!(param, Ty::Opt(_) | Ty::Func(_) | Ty::Record(_)) {
            operand = self.settle(operand, param)?;
        }
        if operand.value != Value::from(param) {
            return Err(unsupported("value stored without a store check"));
        }
        Ok(operand)
    }

    /// The failure route for one raised channel fault whose payload is text: the
    /// active handler's channel and its label, else the caller's `faber_e` and
    /// `faber_fail`, else a program-logic abort with the payload. Callers place the
    /// returned statements behind their own guard and never assume the route returns.
    /// A handled route names the handler label, so registration in
    /// `channel_handlers` is what makes the enclosing block emit that label.
    pub(crate) fn fault_route(&mut self, payload: &str) -> String {
        self.fault_route_kind(
            payload,
            radix_runtime_contract::trap::TrapKind::ProgramLogic,
        )
    }

    /// [`Self::fault_route`] with the uncaught failure kind chosen by the caller.
    ///
    /// Handled and propagating routes carry only the payload, so the kind matters
    /// only when neither exists. A conversion failure reaches the same handler as
    /// any other channel fault but ends an uncaught run with the runner's
    /// conversion class instead of the program-logic default.
    pub(crate) fn fault_route_kind(
        &mut self,
        payload: &str,
        kind: radix_runtime_contract::trap::TrapKind,
    ) -> String {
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
        if kind == radix_runtime_contract::trap::TrapKind::ProgramLogic {
            format!("faber_trap_dynamic({payload});")
        } else {
            format!("{};", crate::trap::c_trap(payload, kind))
        }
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
            let failure = if self.lane_store_log.is_some() {
                format!(
                    "if ({channel}.set) {{ *fault_lane = linear; *fault_error = (void *)({channel}).value; return 1; }}"
                )
            } else {
                let caller_has_channel = self
                    .current
                    .and_then(|current| self.functions.get(&current))
                    .is_some_and(|current| current.err.is_some());
                if let Some(active_channel) = self.channels.last().cloned() {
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
                }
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
            Value::BigInt => {
                self.support.need(Helper::BigInt);
                "faber_magnus ".to_owned()
            }
            Value::Text => "const char *".to_owned(),
            Value::Dynamic => "faber_valor *".to_owned(),
            Value::Regex => "faber_regex *".to_owned(),
            Value::Match => "faber_match *".to_owned(),
            Value::Truth => {
                self.support.need_bool();
                "bool ".to_owned()
            }
            Value::List(elem) | Value::Set(elem) => self.elem_list_c_pointer(elem)?,
            Value::Tensor(elem) => {
                self.need_class(Ty::Tensor(elem));
                format!("{} ", self.c_type(Ty::Tensor(elem))?)
            }
            Value::Vector(elem, width) => {
                self.need_class(Ty::Vector(elem, width));
                format!("{} ", self.c_type(Ty::Vector(elem, width))?)
            }
            Value::Matrix(elem, rows, columns) => {
                self.need_class(Ty::Matrix(elem, rows, columns));
                format!("{} ", self.c_type(Ty::Matrix(elem, rows, columns))?)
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
            Value::Class(def_id) => self.c_type(Ty::Class(def_id))?,
            Value::Record(id) => format!("{} ", self.c_type(Ty::Record(id))?),
            Value::Range => "faber_range ".to_owned(),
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
            // ruling: integers are capped at 64 bits (ruling 17)
            return Err(impossible(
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

    /// Build an arena-backed inf value from a source literal with unsigned-u64 magnitude.
    /// The literal's analyzed type must be `inf`; the runtime constructor copies it into the
    /// current program arena, which is guaranteed by the Magnus helper request.
    fn inf_u64(&mut self, value: u64) -> Operand {
        self.support.need(Helper::BigInt);
        Operand::new(
            format!("faber_magnus_from_u64(faber_a, UINT64_C({value}))"),
            Value::BigInt,
        )
    }

    /// Parse the HIR's canonical decimal spelling of a literal larger than u64.
    /// The source parser has already validated the decimal digits, but the generated runtime
    /// status check keeps the C helper's success contract explicit.
    fn inf_decimal_literal(&mut self, digits: &str) -> Operand {
        self.support.need(Helper::BigInt);
        self.support.need(Helper::Trap);
        let n = self.temps;
        self.temps += 1;
        Operand::new(
            format!(
                "(__extension__ ({{ bool faber_ok{n} = false; faber_magnus faber_v{n} = faber_magnus_parse(faber_a, \"{digits}\", 10, &faber_ok{n}); if (!faber_ok{n}) {{ faber_trap(\"invalid inf literal\"); }} faber_v{n}; }}))"
            ),
            Value::BigInt,
        )
    }

    /// Convert a bounded integer expression to the arena-backed carrier, or retain an existing
    /// inf value unchanged. `value` must be integer-like; callers establish that before use.
    pub(crate) fn magnus_value(&mut self, value: &Operand) -> String {
        self.support.need(Helper::BigInt);
        if value.value == Value::BigInt {
            value.text.clone()
        } else {
            format!(
                "faber_magnus_from_i128(faber_a, (faber_i128)({}))",
                value.text
            )
        }
    }

    /// Narrow an inf value to the emitter's i128 intermediate for a bounded store.
    /// Values outside that intermediate fail explicitly rather than wrapping before the
    /// destination's own width check runs.
    pub(crate) fn magnus_exact(&mut self, value: &Operand) -> Operand {
        self.support.need(Helper::BigInt);
        Operand::new(
            format!("faber_magnus_i128_or_trap({})", value.text),
            Value::Exact,
        )
        .with_effect(value.effect)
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
            // language: d64 is a 64-bit decimal with a fixed range
            return Err(impossible("decimal literal outside the d64 range"));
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
            _ => Err(not_yet("decimal operation on a non-numeric value")),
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
            other => return Err(not_yet(binary_name(other))),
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
        if let Elem::Class(def_id) = list_elem {
            let is_enum = self
                .genera
                .get(&def_id)
                .is_some_and(|genus| matches!(&genus.shape, Shape::Enum { .. }));
            if !is_enum {
                return Err(not_yet("membership on a list of genus"));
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
            return Err(not_yet("membership on a nested list"));
        }
        if matches!(list_elem, Elem::Tensor(_)) {
            return Err(not_yet("membership on a list of tensors"));
        }
        if list_elem == Elem::OptionalInt {
            return Err(not_yet("membership on a list of optionals"));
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
        match classify(self.type_view(), ty?).ok()? {
            Ty::List(elem) => Some(elem),
            _ => None,
        }
    }

    /// Return the set element class. No diagnostic is emitted for failed classification or
    /// for a supported non-set type.
    fn set_element(&self, ty: Option<radix_types::TypeId>) -> Option<Elem> {
        match classify(self.type_view(), ty?).ok()? {
            Ty::Set(elem) => Some(elem),
            _ => None,
        }
    }

    /// The lifted list operators: `xs + ys`, `2 * xs`, `xs / 10`, the
    /// per-element comparisons `xs ≺ ys` / `xs ≼ 3`, and whole-list `≡`.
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
                _ => return Err(not_yet("membership without one list operand")),
            };
            return self.list_membership(op == HirBinOp::NotBetween, list_elem, left_is_list, l, r);
        }
        let Some(elem) = left_elem.or(right_elem) else {
            return Err(not_yet("elementwise operator without a list operand"));
        };
        // Raw-bits lists are not numbers: they take no lifted arithmetic, only whole-list
        // equality, which compares their patterns.
        let bits_equality = matches!(elem, Elem::Bits(_))
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            );
        let suffix = match elem {
            Elem::Int => "i64".to_owned(),
            Elem::Float => "f64".to_owned(),
            Elem::Float32 => "f32".to_owned(),
            Elem::Bits(_) if bits_equality => self.elem_suffix(elem)?,
            _ => return Err(not_yet("elementwise operator on a non-numeric list")),
        };
        let suffix = suffix.as_str();
        let result_is_list = ty.is_some_and(|ty| {
            classify(self.type_view(), ty).is_ok_and(|class| matches!(class, Ty::List(_)))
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
            let text = if negate {
                format!("(!{call})")
            } else {
                format!("({call})")
            };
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
            _ => return Err(not_yet(binary_name(op))),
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
    /// Scalar borrowing parameters and arena-boxed captured bindings are dereferenced;
    /// known immutable integer constants retain their fold fact. Function paths are handled
    /// separately by `path_expression`. An optional read here keeps the optional cell
    /// representation; only `path_expression` applies guard-based payload narrowing. Reading
    /// records no support requirements.
    ///
    /// # Errors
    /// Rejects definitions absent from both local and unit-variant tables.
    pub(crate) fn path(&self, def_id: radix_hir::DefId) -> Result<Operand, CodegenError> {
        if let Some((cell, ty)) = self.local_place(def_id) {
            let mut operand = Self::cell_read(&cell, ty);
            operand.constant = self.locals.get(&def_id).and_then(|local| local.constant);
            return Ok(operand);
        }
        self.unit_variant(def_id)
            .ok_or_else(|| not_yet("reference to a name that is not a local"))
    }

    /// The C place for a registered local: `(*name)` when its storage is a pointer to the
    /// cell (a scalar `ref`/`mut` parameter or an arena-boxed captured binding), else the
    /// name itself. Returns `None` for a definition that is not a registered local.
    pub(crate) fn local_place(&self, def_id: radix_hir::DefId) -> Option<(String, Ty)> {
        let local = self.locals.get(&def_id)?;
        let place = if self.ref_params.contains(&def_id) {
            format!("(*{})", local.name)
        } else {
            local.name.clone()
        };
        Some((place, local.ty))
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
            Ty::BigInt => Operand::new(cell.to_owned(), Value::BigInt),
            // A modular or saturating word reads widened like a sized integer,
            // but with no `int64_t` fast path: its arithmetic must stay exact
            // until the store reduces or clamps.
            Ty::Modular(IntWidth::U64) | Ty::Saturating(IntWidth::U64) => {
                Operand::new(format!("((faber_i128){cell})"), Value::Exact)
            }
            Ty::Modular(_) | Ty::Saturating(_) => {
                Operand::new(format!("((int64_t){cell})"), Value::Int)
            }
            Ty::Bits(BitsWidth::B64) => Operand::new(format!("((faber_i128){cell})"), Value::Exact),
            Ty::Bits(_) => Operand::new(format!("((int64_t){cell})"), Value::Int),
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
            // ruling: integers are capped at 64 bits (ruling 17)
            HirLiteral::BigInt(_) => Err(impossible("integer literal beyond u64")),
            HirLiteral::Infinity => Ok(self.float_literal(f64::INFINITY)),
            HirLiteral::NaN => Ok(self.float_literal(f64::NAN)),
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                Ok(self.float_literal(*value))
            }
            // `|de ad be ef|`: a byte-buffer literal. The front end already
            // validated the hex payload, so the bytes decode here and are
            // stored faithfully as a fresh byte list.
            HirLiteral::Bytes(symbol) => self.bytes_literal(*symbol),
            HirLiteral::JsonValue(_) => Err(not_yet("json literal")),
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
    /// An out-of-cap constant complement reaches the helper too, so the runner's run-time
    /// `integer overflow` is not converted into an emission refusal. Decimal and float negation
    /// delegate to their carrier helpers. Logical negation requires a truth carrier. All
    /// successful runtime forms preserve the operand effect; bad carriers and unsupported bits
    /// operations reject.
    fn unary(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        result_ty: Option<radix_types::TypeId>,
    ) -> Result<Operand, CodegenError> {
        let bits_width = operand
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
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
        let wide = self.modular_mode == ModularMode::ExactWide
            || (self.modular_mode != ModularMode::CapCheck && self.has_modular_origin(operand))
            || self.has_wide_inferred_origin(operand);
        let inner = self.expr(operand)?;
        if matches!(inner.value, Value::Tensor(_)) {
            return self.tensor_unary(op, operand, inner, result_ty);
        }
        if matches!(inner.value, Value::Vector(..)) {
            return self.vector_unary(op, operand, inner);
        }
        match op {
            HirUnOp::Neg if matches!(inner.value, Value::Float | Value::Float32) => {
                Ok(Self::float_negate(&inner))
            }
            HirUnOp::Neg if inner.value == Value::Decimal => Ok(self.decimal_negate(&inner)),
            HirUnOp::Neg if inner.value == Value::BigInt => {
                self.support.need(Helper::BigInt);
                Ok(
                    Operand::new(format!("faber_magnus_neg({})", inner.text), Value::BigInt)
                        .with_effect(inner.effect),
                )
            }
            HirUnOp::Neg if !inner.is_integer() => Err(unsupported("negation of a non-integer")),
            HirUnOp::Neg => {
                if let Some(value) = inner.constant
                    && (self.modular_mode != ModularMode::ExactWide
                        || (CAP_MIN..=CAP_MAX).contains(&-value))
                {
                    return self.int(-value);
                }
                if wide {
                    self.support.need(Helper::Wide);
                    return Ok(Operand::new(
                        format!(
                            "{}(0, {})",
                            if matches!(
                                self.modular_mode,
                                ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                            ) {
                                "faber_sub_exact_wide"
                            } else {
                                "faber_sub_wide"
                            },
                            inner.text
                        ),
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
                    let folded = !value;
                    if (CAP_MIN..=CAP_MAX).contains(&folded) {
                        return self.int(folded);
                    }
                    // The runner faults with `integer overflow` while evaluating
                    // an out-of-cap complement; preserve that run-time failure.
                }
                self.support.need(Helper::Bitwise);
                Ok(
                    Operand::new(format!("faber_bit_not({})", inner.text), Value::Exact)
                        .with_effect(inner.effect),
                )
            }
        }
    }

    // Comparisons read literal values without storing them in the contextual f32 cell.
    fn exact_comparison_float_literal(&mut self, expr: &HirExpression) -> Option<Operand> {
        if !expr
            .ty
            .is_some_and(|ty| classify(self.type_view(), ty).ok() == Some(Ty::Float32))
        {
            return None;
        }
        let (literal, negative) = match &expr.kind {
            HirExpressionKind::Literal(literal) => (literal, false),
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(literal) => (literal, true),
                _ => return None,
            },
            _ => return None,
        };
        let value = match literal {
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => *value,
            _ => return None,
        };
        Some(self.float_literal(if negative { -value } else { value }))
    }

    /// Route a binary operator without losing lazy evaluation or operand-family facts.
    /// None tests, coalescing, ranges, and raw bits precede general operand emission;
    /// list, map, decimal, and float routes precede ordinary scalar integer handling.
    /// `ty` is the optional analyzed result type, used for list results and modular mode.
    fn binary(
        &mut self,
        expression_id: radix_hir::HirId,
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
            // A nullable-element tensor fills its none cells through the tensor
            // carrier; the scalar optional path never sees a tensor operand.
            if left.ty.is_some_and(|ty| {
                matches!(
                    crate::ty::classify(self.types, ty),
                    Ok(Ty::Tensor(TensorElem::Opt))
                )
            }) {
                return self.tensor_coalesce(left, right, ty);
            }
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
        let left_bits = left
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        let right_bits = right
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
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
        let l = if op == HirBinOp::Mod
            && self.modular_mode == ModularMode::Plain
            && self.exact_i128_interval(left).is_some()
        {
            let previous = self.modular_mode;
            self.modular_mode = ModularMode::ExactWide;
            let result = self.expr(left);
            self.modular_mode = previous;
            result?
        } else if checked_operands {
            self.checked_expr(left)?
        } else {
            self.expr(left)?
        };
        let r = if checked_operands {
            self.checked_expr(right)?
        } else {
            self.expr(right)?
        };
        let (l, r) = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            (
                self.exact_comparison_float_literal(left).unwrap_or(l),
                self.exact_comparison_float_literal(right).unwrap_or(r),
            )
        } else {
            (l, r)
        };
        if matches!(l.value, Value::Matrix(..))
            || matches!(r.value, Value::Matrix(..))
            || (op == HirBinOp::TensorProduct
                && matches!(l.value, Value::Vector(..))
                && matches!(r.value, Value::Vector(..)))
        {
            return self.matrix_binary(op, ty, l, r);
        }
        if matches!(l.value, Value::Tensor(_)) || matches!(r.value, Value::Tensor(_)) {
            return self.tensor_binary(op, left, right, l, r, ty);
        }
        if matches!(l.value, Value::Vector(..)) || matches!(r.value, Value::Vector(..)) {
            return self.vector_binary(op, left, right, ty, l, r);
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
            if op == HirBinOp::TrueDiv
                && matches!(
                    ty.and_then(|id| classify(self.type_view(), id).ok()),
                    Some(Ty::Float32)
                )
                && l.is_integer()
                && r.is_integer()
            {
                let result = self.float_binary(op, l, r)?;
                return Ok(
                    Operand::new(format!("((float)({}))", result.text), Value::Float32)
                        .with_effect(result.effect),
                );
            }
            return self.float_binary(op, l, r);
        }
        // A word operand runs in the modular ring, whose reduction is the
        // identity inside the exact window, so the helpers agree with the
        // ether there. Division and remainder must keep the modular helper even
        // when an unstored expression checks its result bounds: its zero divisor
        // must trap as the modular failure the runner reports.
        let modular = |t: Option<radix_types::TypeId>| {
            t.is_some_and(|t| matches!(classify(self.type_view(), t), Ok(Ty::Modular(_))))
        };
        let word_route = self.word_routes.get(&expression_id).copied();
        let modular_result = modular(ty);
        let modular_origin = modular_result
            || match op {
                HirBinOp::Div | HirBinOp::Mod => {
                    word_route.is_some_and(|route| {
                        matches!(route.policy, radix_hir::WordDivisionPolicy::Modular)
                    }) || self.has_nested_modular_origin(left)
                        || self.has_nested_modular_origin(right)
                }
                _ => {
                    modular(left.ty)
                        || modular(right.ty)
                        || self.has_modular_origin(left)
                        || self.has_modular_origin(right)
                }
            };
        // A wrapping-word origin keeps its exact wide value in an ordinary result and in a
        // reduce-admitted store tree; only a wrapping store the store cannot reduce asks
        // the exact helpers and their cap.
        let inferred_wide =
            self.has_wide_inferred_origin(left) || self.has_wide_inferred_origin(right);
        let wide = self.modular_mode == ModularMode::ExactWide
            || (self.modular_mode != ModularMode::CapCheck && modular_origin)
            || inferred_wide;
        if inferred_wide && !modular_origin && matches!(op, HirBinOp::Div | HirBinOp::Mod) {
            self.support.need(Helper::Wide);
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let name = if op == HirBinOp::Div {
                "faber_div_exact_wide"
            } else {
                "faber_rem"
            };
            return Ok(Operand::new(
                wrap(&prelude, &format!("{name}({}, {})", l.text, r.text)),
                Value::Exact,
            )
            .with_effect(effect));
        }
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
            other => Err(not_yet(binary_name(other))),
        }
    }

    /// Preserve a wide inferred cell through ordinary arithmetic, without treating
    /// unrelated exact operands as wrapping-word arithmetic.
    pub(crate) fn has_wide_inferred_origin(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(id) => self
                .locals
                .get(id)
                .is_some_and(|local| local.ty == Ty::WideInt),
            HirExpressionKind::Binary(_, left, right) => {
                self.has_wide_inferred_origin(left) || self.has_wide_inferred_origin(right)
            }
            HirExpressionKind::Unary(_, inner) => self.has_wide_inferred_origin(inner),
            _ => false,
        }
    }

    /// Whether an expression's arithmetic tree contains a modular-typed value.
    /// An enclosing operator can have a widened ordinary type even though a nested
    /// operand still originates from a wrapping word; stores must retain the wide path
    /// through those parent operators as well. Calls, conversions, and unrelated compound
    /// forms are boundaries unless their own result type is modular.
    pub(crate) fn has_modular_origin(&self, expr: &HirExpression) -> bool {
        if expr
            .ty
            .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
        {
            return true;
        }
        self.has_nested_modular_origin(expr)
    }

    /// Search below an operand's root type for modular origins in its arithmetic tree.
    /// A direct `/` or `%` operand is classified by its semantic `WordRouteFact`; this walk
    /// preserves the older propagation for a modular value nested inside that operand.
    fn has_nested_modular_origin(&self, expr: &HirExpression) -> bool {
        let nested = |expr: &HirExpression| {
            expr.ty
                .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
                || self.has_nested_modular_origin(expr)
        };
        match &expr.kind {
            HirExpressionKind::Binary(_, left, right) => nested(left) || nested(right),
            HirExpressionKind::Unary(_, operand) => nested(operand),
            _ => false,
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
            other => return Err(not_yet(binary_name(other))),
        };
        let mut operands = [self.expr(left)?, self.expr(right)?];
        if operands.iter().any(|operand| operand.value != Value::Int) {
            return Err(not_yet("comparison of non-instant carriers"));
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
            // language: bN has no arithmetic, and its operators take one width with no mixing
            return Err(impossible("arithmetic on raw bits"));
        }

        let shift = matches!(op, HirBinOp::Shl | HirBinOp::Shr);
        let width = if shift {
            match (left_width, right_width) {
                (Some(width), None) => {
                    let count_is_integer = right.ty.is_some_and(|ty| {
                        matches!(
                            classify(self.type_view(), ty),
                            Ok(Ty::Int | Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_))
                        )
                    });
                    if !count_is_integer {
                        // language: bN has no arithmetic, and its operators take one width with no mixing
                        return Err(impossible("bitwise operator on raw bits"));
                    }
                    width
                }
                // language: bN has no arithmetic, and its operators take one width with no mixing
                _ => return Err(impossible("bitwise operator on raw bits")),
            }
        } else {
            match (left_width, right_width) {
                (Some(left), Some(right)) if left == right => left,
                // language: bN has no arithmetic, and its operators take one width with no mixing
                _ => return Err(impossible("bitwise operator on raw bits")),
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
            // language: bN has no arithmetic, and its operators take one width with no mixing
            return Err(impossible("bitwise operator on raw bits"));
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
                    BitsWidth::B64 | BitsWidth::Width(_) => "b64",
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
            _ => return Err(not_yet("bitwise operator on raw bits")),
        };
        let value = if comparison {
            Value::Truth
        } else {
            Value::from(Ty::Bits(width))
        };
        Ok(Operand::new(wrap(&prelude, &body), value).with_effect(effect))
    }

    /// Prove every node of a simple integer tree fits the signed i128 carrier.
    /// Calls and stores deliberately do not inherit this wider evaluation mode.
    pub(crate) fn exact_i128_interval(&self, expr: &HirExpression) -> Option<(i128, i128)> {
        self.exact_i128_interval_bounded(expr, &mut 128)
    }

    fn exact_i128_interval_bounded(
        &self,
        expr: &HirExpression,
        budget: &mut usize,
    ) -> Option<(i128, i128)> {
        *budget = budget.checked_sub(1)?;
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => {
                Some((i128::from(*n), i128::from(*n)))
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(n)) => n.parse().ok().map(|n| (n, n)),
            HirExpressionKind::Path(id) => {
                if let Some(bounds) = self.range_bounds.get(id) {
                    return Some(*bounds);
                }
                let local = self.locals.get(id)?;
                if let Some(n) = local.constant {
                    return Some((n, n));
                }
                match local.ty {
                    Ty::Int => Some((i64::MIN as i128, i64::MAX as i128)),
                    // A `wrapping<u64>` read is its unsigned ring value.
                    Ty::Modular(IntWidth::U64) => Some((0, u64::MAX as i128)),
                    Ty::Sized(width) => Some(width.range()),
                    _ => None,
                }
            }
            HirExpressionKind::Binary(op, l, r) => {
                let (a, b) = self.exact_i128_interval_bounded(l, budget)?;
                let (c, d) = self.exact_i128_interval_bounded(r, budget)?;
                match op {
                    HirBinOp::Add => Some((a.checked_add(c)?, b.checked_add(d)?)),
                    HirBinOp::Sub => Some((a.checked_sub(d)?, b.checked_sub(c)?)),
                    HirBinOp::Mul => {
                        let products = [
                            a.checked_mul(c)?,
                            a.checked_mul(d)?,
                            b.checked_mul(c)?,
                            b.checked_mul(d)?,
                        ];
                        Some((*products.iter().min()?, *products.iter().max()?))
                    }
                    // A nonzero constant divisor: floor division is monotone in the
                    // dividend, so the endpoints bound the quotient.
                    HirBinOp::Div if c == d && c != 0 => {
                        let quotients = [floor_div(a, c)?, floor_div(b, c)?];
                        Some((*quotients.iter().min()?, *quotients.iter().max()?))
                    }
                    _ => None,
                }
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                let (lo, hi) = self.exact_i128_interval_bounded(inner, budget)?;
                Some((hi.checked_neg()?, lo.checked_neg()?))
            }
            _ => None,
        }
    }

    /// Fold integer arithmetic when both values are known, otherwise select runtime helpers.
    /// `wide` selects modular intermediate helpers on the runtime path; folded results
    /// still pass through `int` and its cap. With two constants, an `i128` overflow or
    /// result outside the cap goes through the runtime helper (and faults there for plain
    /// numerus); a zero divisor also reaches its runner-matching helper. Both operands must
    /// be integer carriers; earlier dispatch owns text concatenation, decimal operations,
    /// and float arithmetic.
    pub(crate) fn arithmetic(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            // language: text and truth have no arithmetic
            return Err(impossible("arithmetic on text or a boolean"));
        }
        if l.value == Value::BigInt || r.value == Value::BigInt {
            let name = match op {
                HirBinOp::Add => "faber_magnus_add",
                HirBinOp::Sub => "faber_magnus_sub",
                HirBinOp::Mul => "faber_magnus_mul",
                HirBinOp::Div => "faber_magnus_div",
                HirBinOp::Mod => "faber_magnus_rem",
                other => return Err(not_yet(binary_name(other))),
            };
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [left, right] = operands;
            let left = self.magnus_value(&left);
            let right = self.magnus_value(&right);
            self.support.need(Helper::BigInt);
            return Ok(Operand::new(
                wrap(&prelude, &format!("{name}(faber_a, {left}, {right})")),
                Value::BigInt,
            )
            .with_effect(effect));
        }
        let (fold, helper, name): (Fold, Helper, &str) = match op {
            HirBinOp::Add => (i128::checked_add, Helper::Add, "faber_add"),
            HirBinOp::Sub => (i128::checked_sub, Helper::Sub, "faber_sub"),
            HirBinOp::Mul => (i128::checked_mul, Helper::Mul, "faber_mul"),
            HirBinOp::Div => (floor_div, Helper::Div, "faber_div"),
            HirBinOp::Mod => (floor_mod, Helper::Rem, "faber_rem"),
            other => return Err(not_yet(binary_name(other))),
        };
        let (helper, name) = if wide {
            let name = match op {
                HirBinOp::Add
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_add_exact_wide"
                }
                HirBinOp::Sub
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_sub_exact_wide"
                }
                HirBinOp::Mul
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_mul_exact_wide"
                }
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
            Some(value) if (CAP_MIN..=CAP_MAX).contains(&value) => self.int(value),
            // The runner evaluates an exact overflow and faults with
            // `integer overflow`; folding must not turn that run-time behavior
            // into an emission refusal. This also preserves the modular-wide
            // path, where a later wrapping store may still produce a value.
            _ => self.runtime_arithmetic(op, helper, name, l, r, wide),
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
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &range.kind
        else {
            return Err(not_yet("membership over a value that is not a range"));
        };
        if step.is_some() {
            return Err(not_yet("range membership with a step"));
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
        if l.value == Value::BigInt || r.value == Value::BigInt {
            if !l.is_integer() || !r.is_integer() {
                return Err(not_yet("approximate equality between inf and float"));
            }
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let left = self.magnus_value(&l);
            let right = self.magnus_value(&r);
            self.support.need(Helper::BigInt);
            self.support.need(Helper::Approx);
            let call = format!("faber_magnus_approx(faber_a, {left}, {right})");
            let text = if op == HirBinOp::FuzzyNotEq {
                format!("(!{call})")
            } else {
                call
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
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
            return Err(not_yet("approximate equality between different classes"));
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
    /// runtime helpers; a constant pair still folds through the capped backstop. A shift
    /// pair the folder cannot represent reaches the helper and keeps the runner's run-time
    /// fault; dynamic bad counts and out-of-cap ordinary results trap there too. Non-integer
    /// carriers and unrelated operators reject.
    fn bitwise(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            return Err(not_yet(binary_name(op)));
        }
        let name = match op {
            HirBinOp::BitAnd if wide => "faber_bit_and_wide",
            HirBinOp::BitOr if wide => "faber_bit_or_wide",
            HirBinOp::BitXor if wide => "faber_bit_xor_wide",
            HirBinOp::BitAnd => "faber_bit_and",
            HirBinOp::BitOr => "faber_bit_or",
            HirBinOp::BitXor => "faber_bit_xor",
            HirBinOp::Shl
                if wide
                    && matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
            {
                "faber_shl_exact_wide"
            }
            HirBinOp::Shl if wide => "faber_shl_wide",
            HirBinOp::Shr if wide => "faber_shr_wide",
            HirBinOp::Shl => "faber_shl",
            HirBinOp::Shr => "faber_shr",
            other => return Err(not_yet(binary_name(other))),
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
        if value.value == Value::BigInt {
            let exact = self.magnus_exact(&value);
            return self.fit(exact);
        }
        if value.value != Value::Exact {
            return Ok(value);
        }
        if value.constant.is_some() {
            // ruling: integers are capped at 64 bits (ruling 17)
            return Err(impossible("integer constant beyond i64"));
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

    /// Compare integer carriers, text, booleans, or a supported enumeration pair.
    /// C widens integer operands to `faber_i128` when needed; text uses `strcmp` and
    /// booleans admit only equality. Enumeration equality delegates to its own module.
    /// Unsupported class pairs and operators reject rather than compare pointer identities.
    pub(crate) fn comparison(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        if let (Value::Opt(a), Value::Opt(b)) = (l.value, r.value)
            && a == b
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            )
        {
            return self.optional_comparison(op, a, l, r);
        }
        if let (Value::Class(left), Value::Class(right)) = (l.value, r.value)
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
            return Err(not_yet("comparison of values of different classes"));
        }
        let glyph = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
            other => return Err(not_yet(binary_name(other))),
        };
        if truth_pair && !matches!(glyph, "==" | "!=") {
            return Err(not_yet("ordering of booleans"));
        }
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        // Text orders by code point, which is the order of its UTF-8 bytes
        // read as unsigned: exactly what `strcmp` compares.
        let body = if text_pair {
            format!("(strcmp({}, {}) {glyph} 0)", l.text, r.text)
        } else if l.value == Value::BigInt || r.value == Value::BigInt {
            self.support.need(Helper::BigInt);
            let left = self.magnus_value(&l);
            let right = self.magnus_value(&r);
            format!("(faber_magnus_cmp({left}, {right}) {glyph} 0)")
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
        let class = classify(self.type_view(), slot)?;
        let value = self.store_source(source, class)?;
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
            | (Ty::Int | Ty::Char, Value::Int)
            | (Ty::Text, Value::Text)
            | (Ty::Bool, Value::Truth)
            | (Ty::Float, Value::Float)
            | (Ty::Float32, Value::Float32)
            | (Ty::BigInt, Value::BigInt) => Ok(value),
            (Ty::BigInt, Value::Int | Value::Exact) => {
                let effect = value.effect;
                let text = self.magnus_value(&value);
                Ok(Operand::new(text, Value::BigInt).with_effect(effect))
            }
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
            (Ty::Matrix(slot, rows, columns), Value::Matrix(elem, source_rows, source_columns))
                if slot == elem && rows == source_rows && columns == source_columns =>
            {
                Ok(value)
            }
            (Ty::List(slot), Value::List(elem)) if slot == elem => Ok(value),
            (Ty::Class(slot), Value::Class(genus)) if slot == genus => Ok(value),
            (Ty::Int, Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                let text = self.store_exact(&value, &at);
                Ok(Operand::new(text, Value::Int).with_effect(value.effect))
            }
            (Ty::Int, Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let at = self.text_literal(&self.store_position(site))?;
                let low = i128::from(i64::MIN);
                let high = i128::from(i64::MAX);
                Ok(Operand::new(
                    format!(
                        "((int64_t)faber_magnus_store(faber_a, {}, {}, {}, \"i64\", {at}))",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high),
                    ),
                    Value::Int,
                )
                .with_effect(value.effect))
            }
            (Ty::Sized(width), Value::Int | Value::Exact) => {
                let at = self.text_literal(&self.store_position(site))?;
                Ok(self.store_sized(&value, width, &at))
            }
            (Ty::Sized(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let at = self.text_literal(&self.store_position(site))?;
                let (low, high) = width.range();
                let c_type = width.c_type();
                Ok(Operand::new(
                    format!(
                        "(({c_type})faber_magnus_store(faber_a, {}, {}, {}, \"{}\", {at}))",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high),
                        width.marker(),
                    ),
                    Value::from(Ty::Sized(width)),
                )
                .with_effect(value.effect))
            }
            (Ty::Bits(width), Value::Int | Value::Exact) => Self::store_bits(&value, width),
            // A modular word reduces modulo 2^W at the store; a saturating
            // word clamps. Both are total (they never trap).
            (Ty::Modular(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Modular(width), "wrapping", width))
            }
            (Ty::Modular(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let reduced = Operand::new(
                    format!("faber_magnus_mod({}, {})", value.text, width.bits()),
                    Value::Exact,
                )
                .with_effect(value.effect);
                Ok(self.store_word(&reduced, Ty::Modular(width), "wrapping", width))
            }
            (Ty::Saturating(width), Value::Int | Value::Exact) => {
                Ok(self.store_word(&value, Ty::Saturating(width), "saturating", width))
            }
            (Ty::Saturating(width), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                let (low, high) = width.range();
                let clamped = Operand::new(
                    format!(
                        "faber_magnus_clamp({}, {}, {})",
                        value.text,
                        crate::conversio::bound_text(low),
                        crate::conversio::bound_text(high)
                    ),
                    Value::Exact,
                )
                .with_effect(value.effect);
                Ok(self.store_word(&clamped, Ty::Saturating(width), "saturating", width))
            }
            (Ty::Opt(slot), Value::Opt(inner)) if slot == inner => Ok(value),
            (Ty::Opt(Inner::Sized(dst)), Value::Opt(Inner::Saturating(src))) if dst == src => {
                let mut value = value;
                value.value = Value::Opt(Inner::Sized(dst));
                value.stored = Some(Ty::Opt(Inner::Sized(dst)));
                Ok(value)
            }
            (
                Ty::Opt(inner @ (Inner::Sized(_) | Inner::Saturating(_))),
                Value::Int | Value::Exact,
            ) => {
                let narrowed = self.store(value, inner.ty(), site)?;
                Ok(self.some_value(&narrowed, inner))
            }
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
            _ => Err(not_yet("conversion between value classes")),
        }
    }

    /// Emit a flat tensor arg-extremum scan for the scalar C route. NaNs lose to
    /// every number, all-NaN input keeps index zero, and strict comparisons preserve
    /// the first index on ties. The optional result carrier handles a possibly empty
    /// source; rank-one nonempty source types use a plain integer result.
    pub(crate) fn tensor_arg_extremum_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        let HirExpressionKind::Reduction {
            op,
            source,
            coordinates,
            group,
            filum,
            binding,
            body,
            identity,
            ..
        } = &expression.kind
        else {
            return Err(not_yet("tensor arg-extremum outside its reduction"));
        };
        if !matches!(
            op,
            radix_hir::HirReductionOp::ArgMax | radix_hir::HirReductionOp::ArgMin
        ) || !coordinates.is_empty()
            || group.is_some()
            || *filum
            || binding.is_some()
            || body.is_some()
            || identity.is_some()
        {
            return Err(not_yet("tensor arg-extremum outside the flat C subset"));
        }
        let mut tensor = self.expr(source)?;
        let Value::Tensor(elem @ (TensorElem::Float | TensorElem::Float32)) = tensor.value else {
            return Err(not_yet("tensor arg-extremum outside f32/f64"));
        };
        let result = expression
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
            .ok_or_else(|| unsupported("tensor arg-extremum without a result type"))?;
        let optional = match result {
            Ty::Int => false,
            Ty::Opt(Inner::Int) => true,
            _ => {
                return Err(not_yet("tensor arg-extremum result outside integer index"));
            }
        };

        self.support.need(Helper::Tensor(elem.family()));
        self.support.need_ints();
        self.need_class(Ty::Tensor(elem));
        if optional {
            self.need_class(Ty::Opt(Inner::Int));
        }
        let prelude = self.bind(&mut tensor)?;
        let n = self.temps;
        self.temps += 1;
        let found = format!("faber_found{n}");
        let winner = format!("faber_winner{n}");
        let index = format!("faber_index{n}");
        let candidate = format!("faber_candidate{n}");
        let best = format!("faber_best{n}");
        let operator = if *op == radix_hir::HirReductionOp::ArgMax {
            ">"
        } else {
            "<"
        };
        let text = format!(
            "(__extension__ ({{ bool {found} = false; int64_t {winner} = 0; {cell} {best} = 0; for (size_t {index} = 0; {index} < {tensor}.storage->length; ++{index}) {{ {cell} {candidate} = faber_tensor_{marker}_flat_at({tensor}, {index}); if (!{found} || (isnan({best}) ? !isnan({candidate}) : (!isnan({candidate}) && {candidate} {operator} {best}))) {{ {found} = true; {winner} = (int64_t){index}; {best} = {candidate}; }} }} {result}; }}))",
            cell = elem.c_type(),
            marker = elem.marker(),
            tensor = tensor.text,
            result = if optional {
                format!("((faber_opt_i64){{{found}, {winner}}})")
            } else {
                winner.clone()
            }
        );
        let text = crate::expr::wrap(&prelude, &text);
        let value = if optional {
            Value::Opt(Inner::Int)
        } else {
            Value::Int
        };
        Ok(Operand::new(text, value).with_effect(true))
    }

    /// Emit a whole-tensor `max`/`min` reduction over a float-family tensor source.
    ///
    /// The fold runs in binary64 with the runner's NaN-skipping extrema. The
    /// result follows the checker's class: a plain scalar when the source is
    /// statically non-empty, and an optional carrier whose none is the runner's
    /// nil for an empty source otherwise, so a following `coalesce` reads it
    /// through the ordinary optional paths. Binderless `apud` coordinates are
    /// inert and accepted. Integer elements keep a named refusal: the fold's
    /// binary64 scalar cannot be reinterpreted as element bits, matching the
    /// other whole-tensor extrema lowerings.
    ///
    /// # Errors
    /// Rejects by name: non-float element families, result classes outside the
    /// float scalars and their optionals, and receiver class mismatches.
    pub(crate) fn tensor_extremum_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        if let Some(error) =
            crate::error::reduction_binder_conversion_refusal_if_carried(expression)
        {
            return Err(error);
        }
        let HirExpressionKind::Reduction {
            op, source, filter, ..
        } = &expression.kind
        else {
            return Err(not_yet("tensor extremum outside its reduction"));
        };
        if filter.is_some() {
            return Err(not_yet("filtered tensor extremum reduction"));
        }
        let direction = if *op == radix_hir::HirReductionOp::Max {
            "max"
        } else {
            "min"
        };
        let elem = match source
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
        {
            Some(Ty::Tensor(elem @ (TensorElem::Float | TensorElem::Float32))) => elem,
            _ => {
                return Err(not_yet(
                    "whole-tensor extrema outside the float element families",
                ));
            }
        };
        let result = expression
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?
            .ok_or_else(|| unsupported("tensor extremum without a result type"))?;
        let inner = match result {
            Ty::Opt(inner @ (Inner::Float | Inner::Float32)) => Some(inner),
            Ty::Float | Ty::Float32 => None,
            _ => {
                return Err(not_yet(
                    "tensor extremum result outside the float scalar classes",
                ));
            }
        };
        self.support.need(Helper::Tensor(elem.family()));
        self.support
            .need(Helper::TensorExtremum(elem.family(), direction));
        self.need_class(Ty::Tensor(elem));
        if let Some(inner) = inner {
            self.need_class(Ty::Opt(inner));
        }
        let tensor = self.expr(source)?;
        if tensor.value != Value::Tensor(elem) {
            return Err(unsupported("tensor receiver element family mismatch"));
        }
        let release = u8::from(crate::tensor::is_fresh_tensor(
            source, self.names, self.types,
        ));
        let call = format!(
            "faber_tensor_{}_{direction}_opt({}, {release}u)",
            elem.marker(),
            tensor.text
        );
        let (text, class) = match result {
            Ty::Opt(Inner::Float) => (call, Value::Opt(Inner::Float)),
            Ty::Opt(Inner::Float32) => {
                // A binary32 payload shares the binary64 optional slot; the
                // fold of binary32 cells is exactly a binary32 value, so the
                // cast keeps the carrier honest without changing the fold.
                let slot = format!("faber_o{}", self.temps);
                self.temps += 1;
                (
                    format!(
                        "(__extension__ ({{ faber_opt_f64 {slot} = {call}; \
                         (faber_opt_f64){{{slot}.has, (double)(float){slot}.value}}; }}))"
                    ),
                    Value::Opt(Inner::Float32),
                )
            }
            // A plain scalar result means the source is statically non-empty,
            // so the non-empty scalar contract's trap cannot fire.
            Ty::Float32 => (
                format!(
                    "(float)faber_tensor_{}_{direction}({}, {release}u)",
                    elem.marker(),
                    tensor.text
                ),
                Value::Float32,
            ),
            _ => (
                format!(
                    "faber_tensor_{}_{direction}({}, {release}u)",
                    elem.marker(),
                    tensor.text
                ),
                Value::Float,
            ),
        };
        Ok(Operand::new(text, class).with_effect(tensor.effect))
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
        if value.value == Value::BigInt {
            match class {
                Ty::Modular(width) => {
                    self.support.need(Helper::BigInt);
                    let reduced = Operand::new(
                        format!("faber_magnus_mod({}, {})", value.text, width.bits()),
                        Value::Exact,
                    )
                    .with_effect(value.effect);
                    return self.settle(reduced, class);
                }
                Ty::Saturating(width) => {
                    self.support.need(Helper::BigInt);
                    let (low, high) = width.range();
                    let clamped = Operand::new(
                        format!(
                            "faber_magnus_clamp({}, {}, {})",
                            value.text,
                            crate::conversio::bound_text(low),
                            crate::conversio::bound_text(high)
                        ),
                        Value::Exact,
                    )
                    .with_effect(value.effect);
                    return self.settle(clamped, class);
                }
                Ty::Int | Ty::Sized(_) | Ty::Bits(_) => {
                    let exact = self.magnus_exact(&value);
                    return self.settle(exact, class);
                }
                _ => {}
            }
        }
        match class {
            Ty::WideInt if value.value == Value::Int => {
                let mut exact = Operand::new(format!("((faber_i128){})", value.text), Value::Exact)
                    .with_effect(value.effect);
                exact.constant = value.constant;
                Ok(exact)
            }
            Ty::WideInt if value.value == Value::Exact => Ok(value),
            Ty::Int => self.fit(value),
            // An `ascii<1>` operand (including a bare `'x'` literal typed that way)
            // is one scalar text; the `char` cell holds its code point.
            Ty::Char if value.value == Value::Text => {
                self.support.need(Helper::TextRead);
                Ok(
                    Operand::new(format!("faber_text_char({}, 0)", value.text), Value::Int)
                        .with_effect(value.effect),
                )
            }
            Ty::BigInt if value.value == Value::BigInt => Ok(value),
            Ty::BigInt if matches!(value.value, Value::Int | Value::Exact) => {
                let text = self.magnus_value(&value);
                Ok(Operand::new(text, Value::BigInt).with_effect(value.effect))
            }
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
            Ty::Opt(Inner::Sized(dst)) if value.value == Value::Opt(Inner::Saturating(dst)) => {
                let mut value = value;
                value.value = Value::Opt(Inner::Sized(dst));
                value.stored = Some(class);
                Ok(value)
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
            Ty::Record(target_id) => self.settle_record(value, target_id),
            Ty::Func(target_id) => {
                if let Value::Func(source_id) = value.value
                    && source_id != target_id
                    && self.func_code_type(source_id)? == self.func_code_type(target_id)?
                {
                    return Ok(
                        Operand::new(value.text, Value::Func(target_id)).with_effect(value.effect)
                    );
                }
                Ok(value)
            }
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
            0 => return Err(not_yet("text containing a NUL character")),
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
        HirExpressionKind::Empty => "empty collection (vacua)",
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
        HirExpressionKind::If { .. } => "conditional",
        HirExpressionKind::Match { .. } => "discerne or switch",
        HirExpressionKind::PolicyDispatch { .. } => "compile-time policy dispatch",
        HirExpressionKind::PolicyTest { .. } => "compile-time policy predicate",
        HirExpressionKind::Loop(_) => "loop",
        HirExpressionKind::While(..) => "while loop",
        HirExpressionKind::For { .. } => "iteration loop",
        HirExpressionKind::ForLockstep {
            thread: Some(_), ..
        } => "thread lane on a lockstep walk",
        HirExpressionKind::ForLockstep { .. } => "lockstep iteration loop",
        HirExpressionKind::ForFields { .. } => "concrete field walk iteration loop",
        HirExpressionKind::MapFields { .. } => "concrete field map expression",
        HirExpressionKind::ForRange { .. } => "range-product iteration loop",
        HirExpressionKind::Reduction { .. } => "reduction",
        HirExpressionKind::CarriedReduction { .. } => "carried_reduce",
        HirExpressionKind::CarriedReduce { .. } => "carried_reduce",
        HirExpressionKind::Scan { .. } => "scan",
        HirExpressionKind::Sort { .. } => "sort expression",
        HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_) => {
            "shaped_conversion_target_unsupported"
        }
        HirExpressionKind::ShapedCompare(_) => "shaped_compare_target_unsupported",
        HirExpressionKind::Range { .. } => "range value",
        HirExpressionKind::Assign(..) => "assignment",
        HirExpressionKind::ConversionAssign { .. } => "conversion assignment",
        HirExpressionKind::Array(_) => "list literal",
        HirExpressionKind::Struct(..) => "genus literal",
        HirExpressionKind::Tuple(..) => "tuple",
        HirExpressionKind::Output(..) => "print as a value",
        HirExpressionKind::FormatCall(..) => "formatted text",
        HirExpressionKind::ReadLine(_) => "input read",
        HirExpressionKind::Comptime(_) => "compile-time evaluation",
        HirExpressionKind::Embed(_) => "file embed",
        HirExpressionKind::Assert(..) => "assertion",
        HirExpressionKind::Panic(_) => "panic",
        HirExpressionKind::Throw(_) => "error channel throw",
        HirExpressionKind::Handled { .. } => "error channel handler",
        HirExpressionKind::Trap(_) => "error channel capture",
        HirExpressionKind::CallDefault { .. } => "error channel call default",
        HirExpressionKind::Closure(..) => "closure",
        HirExpressionKind::LegacySuspend(_)
        | HirExpressionKind::ReturnAwait(_)
        | HirExpressionKind::Await(_) => "await",
        HirExpressionKind::Yield(_) => "yield",
        HirExpressionKind::Ascribe { .. } => "type ascription",
        HirExpressionKind::Conversion { .. } => "value conversion",
        HirExpressionKind::Widen { .. } => "integer widening",
        HirExpressionKind::Route { .. } => "stream route",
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
