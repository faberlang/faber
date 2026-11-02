//! Runtime text construction and display-expression emission.
//!
//! `expr.rs` delegates text concatenation and formatted-text HIR here. Operands,
//! template symbols, and argument expressions must belong to the emitter's analyzed
//! module, type table, and interner. Results are C expression operands with source
//! call effects propagated; helper requests, literal pooling, temporary names, and
//! requested aggregate display functions accumulate in the emitter.
//!
//! Concatenation and multi-piece templates use the arena parameter `faber_a`.
//! Scalar-to-text and aggregate rendering may also allocate; `helpers.rs` records
//! this for the whole-program arena decision in `lib.rs`. Literal escaping lives in
//! `expr.rs`, text methods/indexing in `textops.rs`, and byte storage in
//! `runtime/c/faber.h`. This module emits source only, with no file or process I/O.
//! Unsupported displays, missing hole arguments, and delegated emission failures
//! return `CodegenError`; callers discard failed output rather than execute it.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use radix_codegen_shared::CodegenError;
use radix_hir::HirExpression;
use radix_lexer::Symbol;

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
/// empty payload returns an empty vector. Escape decoding uses the shared text
/// utility; this routine neither validates source syntax nor emits diagnostics.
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
/// Template emission may reuse or omit such reads without binding a temporary.
/// This is a spelling test, not an effect analysis; it relies on the emitter's
/// operands using plain names only for already-evaluated values.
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

impl Emitter<'_> {
    /// Emit an arena-backed concatenation of two operands already known to be text.
    ///
    /// Requests `Helper::Concat` and uses `sequence` to preserve source-call ordering
    /// before the runtime call. This method does not check the operand classes.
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
    /// Nonconstant operands other than plain names are bound before rendering, so
    /// repeated or unused holes do not duplicate their source expressions. All
    /// arguments are passed through `show`, including those not selected by holes.
    /// Multi-piece output joins in the arena; a single piece reuses its text and
    /// includes the argument prelude. An empty piece list currently emits a bare
    /// `""` directly, without the prelude or a pooled runtime text header. The
    /// returned effect flag is the union of the argument effects.
    ///
    /// # Errors
    /// Returns a named rejection for an out-of-range hole or unsupported display,
    /// or propagates argument, temporary-binding, and literal-emission errors.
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
        let shown = operands
            .iter()
            .map(|operand| self.show(operand))
            .collect::<Result<Vec<_>, _>>()?;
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
            [] => "\"\"".to_owned(),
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

    /// Build a C expression rendering one operand as text, without evaluating it here.
    ///
    /// Text is reused; truth and bare none use the module's display tokens. Numeric
    /// values and supported aggregates request their runtime/generated renderers,
    /// which may allocate. This does not sequence or bind the supplied expression;
    /// callers arrange single evaluation where needed.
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
            Value::Map(..) => Err(unsupported("showing a map")),
            Value::Genus(def_id) => self.show_genus(&operand.text, def_id),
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
            Value::Func(_) => Err(unsupported("showing a function value")),
        }
    }
}
