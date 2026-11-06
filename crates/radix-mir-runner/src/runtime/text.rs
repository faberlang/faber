//! Text and regex intrinsics: find, bulk match, replace, match accessors, cord cursors,
//! and string-argument helpers.

use super::{
    MirCollectionOp, MirOperand, Rc, RefCell, Runner, RunnerError, Span, Value, as_text_str,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Return the leftmost-first match or `Nil`; require regex/text carriers.
    pub(super) fn eval_regex_find(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text] = args else {
            return Err(RunnerError::internal(span, "regex inventa arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "inventa receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(
                span,
                "inventa argument is not textus",
            ));
        };
        Ok(program
            .find(text.as_str())
            .map_or(Value::Nil, |found| Value::Match(Rc::new(found))))
    }

    /// Return regex matches or split segments in an array.
    pub(super) fn eval_regex_bulk(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text] = args else {
            return Err(RunnerError::internal(span, "regex bulk operation arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "bulk receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(span, "bulk argument is not textus"));
        };
        let items = if matches!(op, MirCollectionOp::RegexFindAll) {
            program
                .find_all(text.as_str())
                .into_iter()
                .map(|found| Value::Match(Rc::new(found)))
                .collect()
        } else {
            program
                .split(text.as_str())
                .into_iter()
                .map(|part| Value::Str(part.into()))
                .collect()
        };
        Ok(Value::Array(Rc::new(RefCell::new(items))))
    }

    /// Replace non-overlapping matches literally, without replacement syntax.
    pub(super) fn eval_regex_replace(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text, replacement] = args else {
            return Err(RunnerError::internal(span, "regex replace arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "replace receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(span, "replace text is not textus"));
        };
        let Some(replacement) = as_text_str(self.eval_operand(replacement, span)?) else {
            return Err(RunnerError::internal(
                span,
                "replace replacement is not textus",
            ));
        };
        Ok(Value::Str(
            program
                .replace_all_literal(text.as_str(), replacement.as_str())
                .into(),
        ))
    }

    /// Reassemble lowered-loop replacements literally; counts must match.
    pub(super) fn eval_regex_replace_each(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text, replacements] = args else {
            return Err(RunnerError::internal(span, "regex replace-each arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "replace-each receiver is not regex",
            ));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(
                span,
                "replace-each text is not textus",
            ));
        };
        let Value::Array(items) = self.eval_operand(replacements, span)? else {
            return Err(RunnerError::internal(
                span,
                "replace-each replacements are not a lista",
            ));
        };
        let mut pieces = Vec::new();
        for item in items.borrow().iter() {
            let Value::Str(piece) = item else {
                return Err(RunnerError::internal(
                    span,
                    "replace-each replacement is not textus",
                ));
            };
            pieces.push(piece.to_string());
        }
        program
            .replace_each(text.as_str(), &pieces)
            .map(|text| Value::Str(text.into()))
            .ok_or_else(|| RunnerError::internal(span, "replace-each count mismatch"))
    }

    /// Read match text/code-point offsets; absent or invalid-index groups yield `Nil`.
    pub(super) fn eval_match_accessor(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(span, "match accessor arity"));
        };
        let Value::Match(found) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "accessor receiver is not match",
            ));
        };
        let position = |value: usize| {
            i64::try_from(value)
                .map(Value::Int)
                .map_err(|_| RunnerError::internal(span, "match offset exceeds numerus"))
        };
        let optional_text =
            |text: Option<&str>| text.map_or(Value::Nil, |text| Value::Str(text.to_owned().into()));
        match (op, args) {
            (MirCollectionOp::MatchText, [_]) => Ok(Value::Str(found.text.clone().into())),
            (MirCollectionOp::MatchStart, [_]) => position(found.start),
            (MirCollectionOp::MatchEnd, [_]) => position(found.end),
            (MirCollectionOp::MatchGroup, [_, index]) => {
                let index = match self.eval_operand(index, span)? {
                    Value::Int(index) => usize::try_from(index).ok(),
                    Value::UInt(index) => usize::try_from(index).ok(),
                    _ => {
                        return Err(RunnerError::internal(span, "group index is not numerus"));
                    }
                };
                Ok(optional_text(index.and_then(|index| found.group(index))))
            }
            (MirCollectionOp::MatchNamed, [_, name]) => {
                let Some(name) = as_text_str(self.eval_operand(name, span)?) else {
                    return Err(RunnerError::internal(span, "group name is not textus"));
                };
                Ok(optional_text(found.named(name.as_str())))
            }
            _ => Err(RunnerError::internal(span, "match accessor arity")),
        }
    }

    /// Materialize one Char per Unicode scalar in an array, not a lazy cursor.
    pub(super) fn eval_cord_cursor(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "cord cursor arity"));
        };
        let value = self.eval_operand(receiver, span)?;
        let elems = match value {
            Value::Str(text) => text.chars().map(Value::Char).collect(),
            Value::Ascii(byte) => vec![Value::Char(char::from(byte))],
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "cord cursor receiver type mismatch",
                ));
            }
        };
        Ok(Value::Array(Rc::new(RefCell::new(elems))))
    }

    /// Transform Ascii/Str text into Str.
    pub(super) fn map_str_arg(
        &mut self,
        args: &[MirOperand],
        span: Span,
        f: impl FnOnce(&str) -> String,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "text collection arity"));
        };
        let Some(text) = as_text_str(self.eval_operand(receiver, span)?) else {
            return Err(RunnerError::internal(span, "text receiver is not textus"));
        };
        Ok(Value::Str(f(text.as_str()).into()))
    }

    /// Validate two text carriers and apply a Bool predicate.
    pub(super) fn str_pair_bool(
        &mut self,
        args: &[MirOperand],
        span: Span,
        f: impl FnOnce(&str, &str) -> bool,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "text pair arity"));
        };
        let Some(left) = as_text_str(self.eval_operand(left, span)?) else {
            return Err(RunnerError::internal(span, "text pair left is not textus"));
        };
        let Some(right) = as_text_str(self.eval_operand(right, span)?) else {
            return Err(RunnerError::internal(span, "text pair right is not textus"));
        };
        Ok(Value::Bool(f(left.as_str(), right.as_str())))
    }
}
