//! Runtime text construction and display-expression emission.
//!
//! `expr.rs` delegates text concatenation and formatted-text HIR here. Operands,
//! template symbols, and argument expressions must belong to the emitter's analyzed
//! module, type table, and interner. Text operands supplied to runtime builders must
//! be immutable, NUL-terminated UTF-8 with the count header described in `ty.rs`,
//! not arbitrary C string pointers. Results are C expression operands with source
//! call effects propagated; helper requests, literal pooling, temporary names, and
//! requested aggregate display functions accumulate in the emitter. Allocation alone
//! does not set the operand effect flag; that flag is not a complete trap/effect analysis.
//!
//! Concatenation and multi-piece templates use the arena parameter `faber_a`.
//! Scalar-to-text and aggregate rendering may also allocate; `helpers.rs` records
//! this for the whole-program arena decision in `lib.rs`. Literal escaping lives in
//! `expr.rs`, text methods/indexing in `textops.rs`, and byte storage in
//! `runtime/c/faber.h`. This module emits source only, with no file or process I/O.
//! Unsupported displays, missing hole arguments, and delegated emission failures
//! return `CodegenError`; callers discard failed output and pass state. The empty
//! template case is an exception to the counted-text output convention: see `template`.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use crate::ty::{IntWidth, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_lexer::Symbol;
use radix_types::{BitsWidth, Primitive, Type};

/// A decoded literal fragment or argument reference in template order.
///
/// Hole indices address the original argument list, not the list of text fragments.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    /// Owned, unescaped literal text; empty fragments are omitted by `template_pieces`.
    Text(String),
    /// Zero-based argument index, not yet checked against an argument count.
    Hole(usize),
}

/// Split raw template payload into literal fragments and hole references.
///
/// `§` selects the next bare-hole argument; `§N` selects zero-based argument `N`
/// without advancing that counter. Thus `"§, §, §0"` selects arguments 0, 1, 0.
/// Only ASCII digits following an actual `§` are consumed. If the digit string
/// cannot parse as `usize` (including overflow), it uses the bare-hole counter.
/// Indices are checked against the arguments later, by `template`.
///
/// Splitting precedes `unescape_faber_text`, so a source escape such as `\u{a7}`
/// becomes literal `§`, never a hole. No empty literal pieces are added, and an
/// empty payload returns an empty vector.
///
/// Escape decoding uses the shared text utility; this routine neither validates
/// source syntax nor emits diagnostics. It has no emitter, interner, or runtime
/// support effects. In particular, decoded NUL is still allowed at this boundary;
/// `text_literal` rejects it when a literal fragment is emitted as C text.
pub(crate) fn template_pieces(raw: &str) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut literal = String::new();
    let mut next = 0;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '§' {
            literal.push(ch);
            continue;
        }
        let mut digits = String::new();
        while let Some(digit) = chars.next_if(char::is_ascii_digit) {
            digits.push(digit);
        }
        let index = if let Ok(index) = digits.parse::<usize>() {
            index
        } else {
            next += 1;
            next - 1
        };
        if !literal.is_empty() {
            let decoded = radix_codegen_shared::unescape_faber_text(&literal);
            pieces.push(Piece::Text(decoded));
            literal.clear();
        }
        pieces.push(Piece::Hole(index));
    }
    if !literal.is_empty() {
        pieces.push(Piece::Text(radix_codegen_shared::unescape_faber_text(
            &literal,
        )));
    }
    pieces
}

/// Recognize a bare C identifier, optionally enclosed in one pair of parentheses.
///
/// Template emission leaves such reads inline rather than binding a temporary.
/// This is a spelling test, not an effect or alias analysis: it recognizes ASCII
/// identifiers only and does not snapshot a name's value before later arguments'
/// preludes run. Parenthesized expressions other than a lone name return `false`.
fn is_name(text: &str) -> bool {
    let bare = text
        .strip_prefix('(')
        .and_then(|inner| inner.strip_suffix(')'))
        .unwrap_or(text);
    let mut chars = bare.chars();
    chars
        .next()
        .is_some_and(|first| first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn peel_marked(mut expr: &HirExpression) -> &HirExpression {
    while let HirExpressionKind::Marked { expr: inner, .. } = &expr.kind {
        expr = inner.as_ref();
    }
    expr
}

impl Emitter<'_> {
    /// Emit an arena-backed concatenation of two operands already known to be text.
    ///
    /// Requests `Helper::Concat` and uses `sequence` to preserve source-call ordering
    /// before the runtime call. This method does not check the operand classes.
    /// The returned carrier is text with neither a fold nor a stored-cell fact;
    /// its effect flag is the disjunction of the supplied operand flags.
    ///
    /// # Errors
    /// Returns errors from sequencing operands whose C temporary type cannot be emitted.
    pub(crate) fn concat(&mut self, l: Operand, r: Operand) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Concat);
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let call = format!("faber_concat(faber_a, {}, {})", l.text, r.text);
        Ok(Operand::new(crate::expr::wrap(&prelude, &call), Value::Text).with_effect(effect))
    }

    /// Emit formatted text using a raw template symbol and ordered HIR arguments.
    ///
    /// Nonconstant bindable operands other than plain names are held in argument
    /// order before rendering, so repeated or unused holes do not repeat those
    /// source expressions. Names remain inline reads, not snapshots. Each argument is
    /// rendered before selecting holes, including unused arguments, so an unshowable
    /// unused argument can still reject the template. The analyzed type is retained for
    /// character rendering even though chars use an integer-like C carrier. Display
    /// expressions are not cached: repeated holes can render a held value more than once.
    ///
    /// Multi-piece output joins in the arena; a single piece reuses its text and
    /// includes the argument prelude. An empty piece list returns a pooled empty
    /// text with its runtime header and preserves the argument prelude. The
    /// returned text operand has no fold or stored-cell fact and carries the union
    /// of the argument effect flags. A failure does not undo names, display
    /// requests, literal pooling, or support requirements.
    ///
    /// # Errors
    /// Returns a named rejection for an out-of-range hole or unsupported display,
    /// or propagates argument, temporary-binding, and literal-emission errors.
    ///
    /// # Panics
    /// Symbol and type lookups can panic for IDs outside the emitter's matching arenas.
    pub(crate) fn template(
        &mut self,
        template: Symbol,
        args: &[HirExpression],
    ) -> Result<Operand, CodegenError> {
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            operands.push(self.expr(arg)?);
        }
        let effect = operands.iter().any(|operand| operand.effect);
        let mut prelude = String::new();
        for operand in &mut operands {
            if operand.constant.is_none() && !is_name(&operand.text) {
                prelude.push_str(&self.bind(operand)?);
            }
        }
        // Construct display source for every argument before selecting holes:
        // subset acceptance must not depend on whether an argument is used. Characters
        // and raw bits share integer C carriers, but their semantic types select Unicode
        // text or width-padded hex display. Single-scalar string literals also classify
        // as `Ty::Char`, yet remain counted `Value::Text` pointers; let `show` pass
        // them through instead of casting a pointer to `uint32_t`. Direct indexing of
        // `list<b8, [N]>` / `bytes` types as `u8` in HIR while displaying as `b8` hex
        // on the reference runner.
        let shown = args
            .iter()
            .zip(&operands)
            .map(|(arg, operand)| {
                let class = arg
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?;
                if class == Some(Ty::Char) && operand.value != Value::Text {
                    self.support.need(Helper::TextAlloc);
                    Ok(format!(
                        "faber_char_text(faber_a, (uint32_t)({}))",
                        operand.text
                    ))
                } else if let Some(Ty::Bits(width)) = class {
                    self.bits_show(width, &operand.text)
                } else if self.is_byte_buffer_element(arg) {
                    self.bits_show(BitsWidth::B8, &operand.text)
                } else {
                    self.show(operand)
                }
            })
            .collect::<Result<Vec<_>, CodegenError>>()?;
        let raw = self.names.resolve_symbol(template).to_owned();
        let mut parts = Vec::new();
        for piece in template_pieces(&raw) {
            match piece {
                Piece::Text(text) => parts.push(self.text_literal(&text)?),
                Piece::Hole(index) => match shown.get(index) {
                    Some(text) => parts.push(text.clone()),
                    None => return Err(unsupported("template hole without an argument")),
                },
            }
        }
        let text = match parts.as_slice() {
            [] => {
                let empty = self.text_literal("")?;
                crate::expr::wrap(&prelude, &empty)
            }
            // One piece is already the text: a join would allocate and copy
            // the same immutable bytes a second time.
            [only] => crate::expr::wrap(&prelude, only),
            many => {
                self.support.need(Helper::Join);
                let call = format!("faber_join(faber_a, {}, {})", many.len(), many.join(", "));
                crate::expr::wrap(&prelude, &call)
            }
        };
        Ok(Operand::new(text, Value::Text).with_effect(effect))
    }

    /// Build a C expression rendering a raw-bits value as width-padded lowercase hex.
    pub(crate) fn bits_show(
        &mut self,
        width: BitsWidth,
        text: &str,
    ) -> Result<String, CodegenError> {
        let digits = match width {
            BitsWidth::B8 => 2,
            BitsWidth::B16 => 4,
            BitsWidth::B32 => 8,
            BitsWidth::B64 => 16,
            BitsWidth::Width(_) => return Err(not_yet("showing wide raw bits value")),
        };
        self.support.need(Helper::IntText);
        Ok(format!(
            "faber_bits_text(faber_a, (uint64_t)({text}), {digits})"
        ))
    }

    /// Whether `expr` directly indexes a single byte from `list<b8, [N]>` or `bytes`.
    ///
    /// Type checking assigns `u8` to `BoundedBytes[i]` / `Bytes[i]`, whereas the
    /// reference runner displays direct indexed byte elements as two-digit lowercase
    /// hex inside `§` templates. Range slices return a byte buffer rather than `u8`,
    /// and ordinary `u8` locals or `list<u8>` elements keep decimal formatting.
    fn is_byte_buffer_element(&self, expr: &HirExpression) -> bool {
        let inner = peel_marked(expr);
        let HirExpressionKind::Index(object, _) = &inner.kind else {
            return false;
        };
        let Some(elem_ty) = inner.ty.or(expr.ty) else {
            return false;
        };
        if !matches!(
            classify(self.type_view(), elem_ty),
            Ok(Ty::Sized(IntWidth::U8))
        ) {
            return false;
        }
        let object = peel_marked(object);
        object.ty.is_some_and(|mut ty| {
            loop {
                match self.types.get(ty) {
                    Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
                    Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => return true,
                    _ => return false,
                }
            }
        })
    }

    /// Build a C expression rendering one operand as text, without evaluating it here.
    ///
    /// Text is reused; truth and bare none use the module's display tokens. Numeric
    /// values and supported aggregates request their runtime/generated renderers,
    /// which may allocate. This does not sequence or bind the supplied expression;
    /// callers arrange single evaluation where needed. Sets use the same renderer
    /// as their list storage. Bare none selects its display token without inserting
    /// `operand.text`, so a caller must separately preserve any evaluation it needs.
    /// The result is C source, not the rendered UTF-8 string; helper execution and
    /// any runtime traps occur only in the generated program.
    ///
    /// # Errors
    /// Rejects maps, function values, and void results. Propagates errors from
    /// aggregate/optional renderers and from escaping display-token literals.
    pub(crate) fn show(&mut self, operand: &Operand) -> Result<String, CodegenError> {
        match operand.value {
            Value::Text => Ok(operand.text.clone()),
            Value::Int => {
                self.support.need(Helper::IntText);
                Ok(format!("faber_int_text(faber_a, {})", operand.text))
            }
            Value::Exact => {
                self.support.need(Helper::ExactText);
                Ok(format!("faber_exact_text(faber_a, {})", operand.text))
            }
            Value::BigInt => {
                self.support.need(Helper::BigInt);
                Ok(format!("faber_magnus_decimal(faber_a, {})", operand.text))
            }
            Value::Truth => {
                let tokens = self.names.display_tokens();
                let (yes, no) = (
                    self.text_literal(&tokens.true_)?,
                    self.text_literal(&tokens.false_)?,
                );
                Ok(format!("({} ? {yes} : {no})", operand.text))
            }
            Value::Decimal => {
                self.support.need(Helper::DecimalText);
                Ok(format!("faber_dec_fmt(faber_a, {})", operand.text))
            }
            Value::List(elem) | Value::Set(elem) => self.show_list(&operand.text, elem),
            Value::Regex => {
                // WHY: `faber_regex_display` copies `value->pattern` into a headered `faber_text`
                // on `faber_a` so `faber_join` / `faber_text_hdr` see valid byte and code-point counts.
                self.support.need(Helper::TextAlloc);
                Ok(format!("faber_regex_display(faber_a, {})", operand.text))
            }
            Value::Match => Err(not_yet("showing a regex match value")),
            Value::Map(..) => Err(not_yet("showing a map")),
            Value::Tensor(_) => Err(not_yet("showing a tensor")),
            Value::Vector(element, width) => {
                // WHY: `vector_show` formats into a bare stack buffer with no `faber_text_header`.
                // Arena-copying seals the header before `faber_join` / `faber_text_hdr` or escapes.
                self.support.need(Helper::TextAlloc);
                let shown = self.vector_show(operand, element, width)?;
                Ok(format!("faber_text_from_cstr(faber_a, {shown})"))
            }
            Value::Matrix(element, rows, columns) => {
                // WHY: `matrix_show` formats into a bare stack buffer with no `faber_text_header`.
                // Arena-copying seals the header before `faber_join` / `faber_text_hdr` or escapes.
                self.support.need(Helper::TextAlloc);
                let shown = self.matrix_show(operand, element, rows, columns);
                Ok(format!("faber_text_from_cstr(faber_a, {shown})"))
            }
            Value::Class(def_id) => self.show_genus(&operand.text, def_id),
            Value::Record(_) => Err(not_yet("showing a structural record as text")),
            Value::Range => Err(not_yet("showing a range value as text")),
            Value::Float => {
                self.support.need(Helper::FloatText);
                Ok(format!("faber_float_text(faber_a, {})", operand.text))
            }
            Value::Float32 => {
                self.support.need(Helper::FloatText);
                Ok(format!("faber_float_text_f32(faber_a, {})", operand.text))
            }
            Value::Opt(inner) => self.show_option(&operand.text, inner),
            Value::None => Ok(self.text_literal(&self.names.display_tokens().none)?),
            Value::Void => Err(unsupported("showing a call with no result")),
            Value::Func(_) => Err(not_yet("showing a function value")),
            Value::Dynamic => Err(not_yet("showing valor as text")),
        }
    }
}

#[cfg(test)]
#[path = "bits_display_test.rs"]
mod bits_display_test;
#[cfg(test)]
#[path = "text_test.rs"]
mod text_test;
