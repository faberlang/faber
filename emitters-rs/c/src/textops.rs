//! C call selection for analyzed text receiver methods and indexing.
//!
//! `expr.rs` supplies a text operand, its semantic receiver type, and positional
//! HIR arguments; indexing callers in `list.rs` and `option.rs` also dispatch here
//! after identifying a text base. Type IDs and symbols must use the emitter's
//! matching type table and interner. Accepted operations return an `Operand` with
//! sequenced C source, a result class, and the union of source-call effects.
//!
//! Text is a pointer to NUL-terminated UTF-8 bytes with a preceding runtime header
//! containing byte and code-point counts; a nullable optional must be unwrapped
//! before it reaches this boundary. Length, indices, and slice endpoints use code
//! points, not bytes or grapheme clusters. `runtime/c/faber.h` owns bounds
//! traps, allocation, and transformations; case mapping supports one-to-one
//! ASCII and Latin-1 mappings and refuses unsupported expanding/out-of-range cases. This module records read/allocation requirements for
//! `helpers.rs` but performs no file I/O or tool execution. Unsupported signatures,
//! argument forms, or index classes return named `CodegenError` rejections rather
//! than an approximate byte-wise operation. A rejection may leave helper requests
//! and temporary names changed; the enclosing pass must be abandoned. Display and
//! concatenation belong to `text.rs`, not to this receiver-operation dispatcher.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, Inner, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirRangeKind};
use radix_intrinsics::{IntrinsicMirKind, IntrinsicReturnKind};
use radix_lexer::Symbol;
use radix_types::{MirCollectionOp, TypeId};

/// An accepted text operation, after method identity and operand shape checks.
///
/// `text` assumes the arity and classes established by `text_method` or `text_index`;
/// this enum carries no HIR or arena identities of its own.
#[derive(Clone, Copy)]
enum Call {
    /// Read the code-point count from the runtime text header.
    Length,
    /// Test the first byte for the NUL terminator without allocating.
    IsEmpty,
    /// Two-text predicate with a fixed suffix: `contains`, `starts_with`, or `ends_with`.
    Test(&'static str),
    /// ASCII and one-to-one Latin-1 case conversion; `true` requests uppercase,
    /// `false` lowercase.
    Case(bool),
    /// Remove runtime-defined Unicode whitespace from both ends.
    Trim,
    /// Split on a text delimiter, producing a list of text. The runtime keeps empty
    /// pieces; an empty delimiter yields code points with empty pieces at both ends.
    Split,
    /// Replace nonoverlapping occurrences of one text with another. An empty search
    /// text matches at every code-point boundary, including both ends.
    Replace,
    /// Read one code point as text; invalid positions trap in the runtime.
    At,
}

impl Call {
    /// Pair the result class with the support facility the emitter must request.
    ///
    /// `TextRead` requires no arena; `TextAlloc` marks the program as allocating
    /// even when a particular runtime input takes a nonallocating fast path. This
    /// classification is independent of `Operand::effect`, which tracks the supplied
    /// source expressions rather than runtime allocation or bounds traps.
    fn result(self) -> (Value, Helper) {
        match self {
            Call::Length => (Value::Int, Helper::TextRead),
            Call::IsEmpty | Call::Test(_) => (Value::Truth, Helper::TextRead),
            Call::Case(_) | Call::Trim | Call::Replace => (Value::Text, Helper::TextAlloc),
            Call::At => (Value::Int, Helper::TextRead),
            Call::Split => (Value::List(Elem::Text), Helper::TextAlloc),
        }
    }

    /// Format already-sequenced operands, with the receiver at index zero.
    ///
    /// # Panics
    /// Panics if the slice lacks the operation's required operands. Call selection
    /// must check arity before entering here; this formatter does not validate types.
    fn text(self, o: &[Operand]) -> String {
        match self {
            Call::Length => format!("faber_text_length({})", o[0].text),
            Call::IsEmpty => format!("(({})[0] == '\\0')", o[0].text),
            Call::Test(name) => format!("(faber_text_{name}({}, {}))", o[0].text, o[1].text),
            Call::Case(upper) => format!(
                "faber_text_case(faber_a, {}, {})",
                o[0].text,
                u8::from(upper)
            ),
            Call::Trim => format!("faber_text_trim(faber_a, {})", o[0].text),
            Call::Split => format!("faber_text_split(faber_a, {}, {})", o[0].text, o[1].text),
            Call::Replace => format!(
                "faber_text_replace(faber_a, {}, {}, {})",
                o[0].text, o[1].text, o[2].text
            ),
            Call::At => format!("faber_text_char({}, {})", o[0].text, o[1].text),
        }
    }
}

impl Emitter<'_> {
    /// Emit a supported text method selected through the receiver-intrinsic catalog.
    ///
    /// The caller must provide a text `receiver` and its analyzed `receiver_ty` in
    /// `self.types`. Catalog lookup uses the interned method spelling and argument
    /// count, rather than a separate table of locale spellings. The receiver and
    /// arguments are sequenced together when source calls require ordering.
    /// A `char` optional uses the scalar presence struct, while `Call::At` returns
    /// the code point or traps. Queries and character reads request `TextRead`;
    /// text reads, transformations and splitting request `TextAlloc` and therefore
    /// the hidden arena parameter.
    /// Integer positions retain either their signed or exact carrier: runtime index
    /// helpers accept `faber_i128`, so this path does not narrow them through an
    /// `int64_t` store. Truth results retain the parentheses required by statement
    /// conditions, including when sequencing introduces a statement expression.
    ///
    /// # Errors
    /// Rejects missing catalog entries, noncollection intrinsics, named/spread/marked
    /// arguments, and operations outside the supported arity/class combinations.
    /// Propagates argument-emission and sequencing errors. Runtime bounds and input
    /// restrictions are checked by the selected helper, not by this Rust method.
    ///
    /// # Panics
    /// Type or symbol lookups can panic for foreign/out-of-range IDs. Receiver
    /// wrapper chains used by intrinsic lookup must terminate.
    pub(crate) fn text_method(
        &mut self,
        receiver: Operand,
        receiver_ty: TypeId,
        method: Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, &name, args.len())
        else {
            return Err(not_yet("text method"));
        };
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked argument"));
        }
        let IntrinsicMirKind::Collection(op) = entry.mir_kind else {
            return Err(not_yet("text method outside the subset"));
        };
        // C may evaluate call arguments in either order; sequencing must include
        // the receiver, not just the explicit source arguments.
        let mut operands = vec![receiver];
        for arg in args {
            operands.push(self.expr(&arg.expr)?);
        }
        let texts = |from: usize, operands: &[Operand]| {
            operands[from..]
                .iter()
                .all(|operand| operand.value == Value::Text)
        };
        let index = |operand: &Operand| matches!(operand.value, Value::Int | Value::Exact);
        let count = operands.len();
        let call = match op {
            MirCollectionOp::Length if count == 1 => Call::Length,
            MirCollectionOp::IsEmpty if count == 1 => Call::IsEmpty,
            MirCollectionOp::Contains if count == 2 && texts(0, &operands) => {
                Call::Test("contains")
            }
            MirCollectionOp::StartsWith if count == 2 && texts(0, &operands) => {
                Call::Test("starts_with")
            }
            MirCollectionOp::EndsWith if count == 2 && texts(0, &operands) => {
                Call::Test("ends_with")
            }
            MirCollectionOp::Uppercase if count == 1 => Call::Case(true),
            MirCollectionOp::Lowercase if count == 1 => Call::Case(false),
            MirCollectionOp::Trim if count == 1 => Call::Trim,
            MirCollectionOp::Split if count == 2 && texts(0, &operands) => Call::Split,
            MirCollectionOp::Replace if count == 3 && texts(0, &operands) => Call::Replace,
            MirCollectionOp::Slice
                if count == 3
                    && texts(0, &operands[..1])
                    && index(&operands[1])
                    && index(&operands[2]) =>
            {
                let mut operands = operands;
                let prelude = self.sequence(&mut operands)?;
                return self.checked_text_slice(
                    &prelude,
                    &operands[0].text,
                    &operands[1].text,
                    &operands[2].text,
                );
            }
            // The optional read needs a presence-bearing result representation;
            // reusing the trapping `At` helper would erase that distinction.
            MirCollectionOp::Index
                if count == 2 && texts(0, &operands[..1]) && index(&operands[1]) =>
            {
                if matches!(
                    entry.return_kind,
                    IntrinsicReturnKind::OptionStringOne | IntrinsicReturnKind::OptionAsciiOne
                ) {
                    let effect = operands.iter().any(|operand| operand.effect);
                    let mut operands = operands;
                    let prelude = self.sequence(&mut operands)?;
                    let [base, position] = [operands[0].text.clone(), operands[1].text.clone()];
                    return Ok(self.text_char_get_read(&prelude, &base, &position, effect));
                }
                // The failable read faults the channel with the at-report
                // payload instead of trapping, exactly as the runner reports.
                if entry.failable && entry.faber_name == "apud" {
                    let effect = operands.iter().any(|operand| operand.effect);
                    let mut operands = operands;
                    let prelude = self.sequence(&mut operands)?;
                    let [base, position] = [operands[0].text.clone(), operands[1].text.clone()];
                    return self.text_at_read(prelude, base, position, effect);
                }
                Call::At
            }
            _ => return Err(not_yet("text method outside the subset")),
        };
        let (value, helper) = call.result();
        self.support.need(helper);
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let text = wrap(&prelude, &call.text(&operands));
        // A truth operand carries its own parentheses.
        let text = if value == Value::Truth && !prelude.is_empty() {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(text, value).with_effect(effect))
    }

    /// Emit a checked failable text slice `s.slice(lo, hi)`: routes out-of-range
    /// bounds through `fault_route` with `slice_out_of_range lo hi len`.
    fn checked_text_slice(
        &mut self,
        prelude: &str,
        base: &str,
        lo: &str,
        hi: &str,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::TextAlloc);
        let start = format!("faber_w{}", self.temps);
        self.temps += 1;
        let end = format!("faber_w{}", self.temps);
        self.temps += 1;
        let len = format!("faber_w{}", self.temps);
        self.temps += 1;
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        let opening = self.text_literal("slice_out_of_range ")?;
        let space = self.text_literal(" ")?;
        let payload = format!(
            "faber_join(faber_a, 6, {opening}, faber_int_text(faber_a, {start}), {space}, faber_int_text(faber_a, {end}), {space}, faber_int_text(faber_a, {len}))"
        );
        let route = self.fault_route(&payload);
        let body = format!(
            "int64_t {start} = (int64_t)({lo}); int64_t {end} = (int64_t)({hi}); \
            int64_t {len} = faber_text_length({base}); const char *{slot} = 0; \
            if (!({start} >= 0 && {start} <= {end} && {end} <= {len})) {{ {route} }} \
            else {{ {slot} = faber_text_slice(faber_a, {base}, {start}, {end}); }} {slot};"
        );
        Ok(Operand::new(
            format!("(__extension__ ({{ {prelude}{body} }}))"),
            Value::Text,
        )
        .with_effect(true))
    }

    /// Emit a nontrapping text `get`/`accipe` returning `char ∪ none`.
    ///
    /// The invalid code-point guard mirrors the failable read, but absence is
    /// the scalar optional's clear `has` flag instead of a channel fault. The
    /// admitted path decodes the one-scalar value in the `char` carrier.
    ///
    /// # Errors
    /// Propagates optional-type support errors.
    fn text_char_get_read(
        &mut self,
        prelude: &str,
        base: &str,
        position: &str,
        effect: bool,
    ) -> Operand {
        self.support.need(Helper::TextRead);
        self.need_class(Ty::Opt(Inner::Char));
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        let body = format!(
            "faber_opt_i64 {slot} = {{0}}; \\
            if (({position}) >= 0 && (faber_i128)({position}) < (faber_i128)faber_text_hdr({base})->cps) {{ \\
                {slot} = (faber_opt_i64){{1, faber_text_char({base}, {position})}}; \\
            }} {slot};"
        );
        Operand::new(
            format!("(__extension__ ({{ {prelude}{body} }}))"),
            Value::Opt(Inner::Char),
        )
        .with_effect(effect)
    }

    /// Emit the failable text read `apud(i)`: a code-point bounds guard that
    /// faults the channel with the at-report text, then the nonallocating
    /// character helper on the admitted path. The length is the text header's
    /// code-point count, so the guard and the helper agree on what the index may
    /// address.
    ///
    /// # Errors
    /// Propagates literal-pooling errors.
    pub(crate) fn text_at_read(
        &mut self,
        prelude: String,
        base: String,
        position: String,
        effect: bool,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::TextRead);
        let payload = self.text_literal(crate::expr::AT_OUT_OF_RANGE)?;
        let route = self.fault_route(&payload);
        let slot = format!("faber_r{}", self.temps);
        self.temps += 1;
        let body = format!(
            "uint32_t {slot} = 0; \
            if (({position}) < 0 || (faber_i128)({position}) >= (faber_i128)faber_text_hdr({base})->cps) {{ {route} }} \
            else {{ {slot} = faber_text_char({base}, {position}); }} {slot};"
        );
        // A statement body is only an expression through the extension wrapper,
        // even when the sequencing prelude is empty.
        Ok(Operand::new(
            format!("(__extension__ ({{ {prelude}{body} }}))"),
            Value::Int,
        )
        .with_effect(effect))
    }

    /// Emit a Unicode code-point window, sequencing the receiver and bounds.
    pub(crate) fn text_window(
        &mut self,
        base: Operand,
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
            return Err(not_yet("text window with a non-interval index"));
        };
        let from = self.expr(start)?;
        let to = self.expr(end)?;
        if !matches!(from.value, Value::Int | Value::Exact)
            || !matches!(to.value, Value::Int | Value::Exact)
        {
            return Err(unsupported("text window bound that is not an integer"));
        }
        let mut operands = vec![base, from, to];
        if let Some(step) = step {
            let stride = self.expr(step)?;
            if !matches!(stride.value, Value::Int | Value::Exact) {
                return Err(unsupported("text window step that is not an integer"));
            }
            operands.push(stride);
        }
        let prelude = self.sequence(&mut operands)?;
        self.support.need(Helper::TextAlloc);
        let stride = operands.get(3).map_or("1", |op| op.text.as_str());
        let inclusive = i32::from(matches!(kind, HirRangeKind::Inclusive));
        let call = format!(
            "faber_text_window(faber_a, {}, {}, {}, {}, {})",
            operands[0].text, operands[1].text, operands[2].text, stride, inclusive
        );
        Ok(Operand::new(wrap(&prelude, &call), Value::Text).with_effect(true))
    }

    /// Emit a trapping text index read as one Unicode scalar in the `char`
    /// carrier.
    ///
    /// `base` must already be a text operand. Integer and exact-integer index
    /// carriers are accepted; the runtime rejects negative or out-of-bounds values.
    /// Records the nonallocating text read and sequences the base before the index
    /// when needed. This path does not manufacture an optional result or check the
    /// base class; `list_read` and `asserted_index` select it only after finding
    /// `Value::Text`. The result propagates both input effect flags, not a new flag
    /// for the trap performed by `faber_text_char`.
    ///
    /// # Errors
    /// Rejects a noninteger index and propagates expression/sequencing errors.
    pub(crate) fn text_index(
        &mut self,
        base: Operand,
        index: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let position = self.expr(index)?;
        if !matches!(position.value, Value::Int | Value::Exact) {
            return Err(unsupported("text index that is not an integer"));
        }
        self.support.need(Helper::TextRead);
        let effect = base.effect || position.effect;
        let mut operands = [base, position];
        let prelude = self.sequence(&mut operands)?;
        let call = Call::At.text(&operands);
        Ok(Operand::new(wrap(&prelude, &call), Value::Int).with_effect(effect))
    }
}
