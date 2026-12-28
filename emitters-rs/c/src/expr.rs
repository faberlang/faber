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

mod calls;
pub(crate) mod carried;
mod fold;
mod labels;
mod operators;
mod ranged;
mod reduction;
mod stores;
mod values;
mod vector;
mod wide_exact;

use fold::{floor_div, floor_mod, fold_bitwise};
use labels::{binary_name, store_kind_phrase};
pub(crate) use labels::{c_string, construct_name};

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
        if let Some(name) = self.async_arg_overrides.get(&expr.id) {
            let value = self.async_captured_value(expr)?;
            return Ok(Operand::new(name.clone(), value));
        }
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
            HirExpressionKind::ShapedConversion(conversion) => {
                self.shaped_vector_conversion(conversion, expr.ty)
            }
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

    /// Lower a value block as a C statement expression when it has no control-flow exit.
    fn block_expression(&mut self, block: &radix_hir::HirBlock) -> Result<Operand, CodegenError> {
        let Some(tail) = block.expr.as_ref() else {
            return Err(not_yet("valueless block expression"));
        };
        let mean = matches!(
            tail.kind,
            HirExpressionKind::Binary(HirBinOp::HadamardDiv, ref numerator, ref denominator)
                if matches!(numerator.kind, HirExpressionKind::Reduction { group: Some(_), filum: None, .. })
                    && matches!(denominator.kind, HirExpressionKind::Reduction { group: Some(_), filum: None, .. })
        );
        if !mean && !matches!(tail.kind, HirExpressionKind::Reduction { .. }) {
            return Err(not_yet("block expression outside reduction"));
        }
        // A lowered lockstep tensor body indexes its companion sources by the
        // primary coordinate. Require statically equal extents before emitting it.
        if let HirExpressionKind::Reduction {
            source,
            coordinates,
            body: Some(body),
            ..
        } = &tail.kind
            && (1..=2).contains(&coordinates.len())
            && source.ty.is_some_and(|ty| {
                crate::tensor::tensor_shape_rank(self.types, ty) == Some(coordinates.len())
            })
        {
            let prefix = if body.expr.is_some() {
                body.statements.as_slice()
            } else if let Some((_, prefix)) = body.statements.split_last() {
                prefix
            } else {
                &[]
            };
            let shape = |ty| {
                let shape = crate::tensor::tensor_shape_id(self.types, ty)?;
                let radix_types::IndexExpr::Tuple(axes) = self.types.get_index(shape) else {
                    return None;
                };
                axes.iter()
                    .map(|axis| match self.types.get_index(*axis) {
                        radix_types::IndexExpr::Literal(value) => Some(*value),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
            };
            let primary = source.ty.and_then(shape);
            let aligned = primary.is_some() && prefix.iter().all(|stmt| {
                let radix_hir::HirStatementKind::Local(local) = &stmt.kind else { return false };
                let Some(HirExpression { kind: HirExpressionKind::Index(base, index), .. }) = &local.init else { return false };
                let HirExpressionKind::Array(indices) = &index.kind else { return false };
                indices.len() == coordinates.len()
                    && indices.iter().zip(coordinates).all(|(index, coordinate)| {
                        matches!(index, radix_hir::HirArrayElement::Expr(HirExpression { kind: HirExpressionKind::Path(id), .. }) if *id == coordinate.0)
                    })
                    && matches!(base.kind, HirExpressionKind::Path(_))
                    && base.ty.and_then(shape) == primary
            });
            if !prefix.is_empty() && !aligned {
                return Err(not_yet(
                    "tensor lockstep reduction without known equal extents",
                ));
            }
        }
        // Control-flow exits in a statement expression would target the enclosing
        // C function or loop, not the source expression's scope.
        use radix_hir::visit::HirVisitor;
        struct Exits(bool);
        impl HirVisitor for Exits {
            fn visit_expr(&mut self, expr: &HirExpression) {
                // Reduction returns are terms consumed by the reduction emitter.
                if !matches!(expr.kind, HirExpressionKind::Reduction { .. }) {
                    radix_hir::visit::walk_expr(self, expr);
                }
            }
            fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
                if matches!(
                    stmt.kind,
                    radix_hir::HirStatementKind::Return(_)
                        | radix_hir::HirStatementKind::ReturnThread(_)
                        | radix_hir::HirStatementKind::Break(_)
                        | radix_hir::HirStatementKind::Continue(_)
                        | radix_hir::HirStatementKind::ReduceNext(_)
                        | radix_hir::HirStatementKind::ReduceStop
                        | radix_hir::HirStatementKind::UnsupportedReduceStop
                ) {
                    self.0 = true;
                }
                radix_hir::visit::walk_stmt(self, stmt);
            }
        }
        if !block
            .statements
            .iter()
            .all(|statement| matches!(statement.kind, radix_hir::HirStatementKind::Local(_)))
        {
            return Err(not_yet("block expression outside local bindings"));
        }
        let mut exits = Exits(false);
        exits.visit_expr(tail);
        for statement in &block.statements {
            exits.visit_stmt(statement);
        }
        if exits.0 {
            return Err(not_yet("block expression with control-flow exit"));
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
            HirExpressionKind::Reduction { filum: Some(radix_hir::HirFilumDirective::Ordered), .. } => {
                Err(crate::error::ordered_reduction())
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
                && filum.is_none()
                && (matches!(source.kind, HirExpressionKind::Range { .. })
                    || (prelude.is_empty() && raw_binding.is_none()
                        && lockstep.is_empty()
                        && source.ty.is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Tensor(elem)) if elem.ty() == Ty::Int || (matches!(op, radix_hir::HirReductionOp::Sum | radix_hir::HirReductionOp::Product | radix_hir::HirReductionOp::Count | radix_hir::HirReductionOp::All | radix_hir::HirReductionOp::Any | radix_hir::HirReductionOp::First) && matches!(elem.ty(), Ty::Float | Ty::Float32)))))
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
                filum: None,
                ..
            } => self.tensor_arg_extremum_reduction(expr),
            HirExpressionKind::Reduction {
                op: radix_hir::HirReductionOp::Max | radix_hir::HirReductionOp::Min,
                filum: None,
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
            HirExpressionKind::Reduction { filum: Some(radix_hir::HirFilumDirective::Lane), .. } => self.grid_float_reduction(expr),
            HirExpressionKind::Reduction {
                group: Some(_),
                filum: None,
                source,
                ..
            } if source.ty.is_some_and(|ty| {
                classify(self.type_view(), ty).is_ok_and(|class| matches!(class, Ty::Tensor(_)))
            }) =>
            {
                self.tensor_axis_reduction(expr)
            }
            HirExpressionKind::Reduction { .. } => self.range_sum_reduction(expr),
            HirExpressionKind::CarriedReduce { .. } => self.carried_reduce(expr),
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
            HirExpressionKind::ReadLine => self.read_all(expr),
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
            // A bounded integer lifts into `inf` losslessly: the operand keeps
            // its own read carrier and the magnus constructor owns the lift.
            HirExpressionKind::Widen { operand, .. } => {
                let value = self.expr(operand)?;
                match value.value {
                    Value::BigInt => Ok(value),
                    Value::Int | Value::Exact => {
                        let text = self.magnus_value(&value);
                        Ok(Operand::new(text, Value::BigInt).with_effect(value.effect))
                    }
                    _ => Err(unsupported("integer widening from a non-integer carrier")),
                }
            }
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

#[cfg(test)]
#[path = "expr_test.rs"]
mod tests;
