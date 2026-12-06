//! Constants and interned text values.

use super::{
    Host, MirConstant, Rc, RegexProgram, Runner, RunnerError, Span, Symbol, Value,
    decode_ascii_payload, inf, magnus_digits_exhausted, regex_pattern,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Materialize a MIR constant using this run's interner/type context. Text is decoded once
    /// per symbol, regexes compiled once per pattern/flag pair, and exact integer constants are
    /// parsed without narrowing. Malformed constants and unresolved runtime shapes return
    /// errors; an `inf` constant's digits are measured against the parse ceiling first, so an
    /// over-ceiling token returns the parse resource fault before any parse work.
    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn eval_constant(
        &self,
        constant: &MirConstant,
        span: Span,
    ) -> Result<Value, RunnerError> {
        Ok(match constant {
            MirConstant::Int(value) => Value::Int(*value),
            MirConstant::UInt(value) => Value::UInt(*value),
            MirConstant::Decimal { carrier, scale, .. } => {
                Value::Dec(i128::from(*carrier), u32::from(*scale))
            }
            MirConstant::Float(value) => Value::Float(*value),
            MirConstant::Bool(value) => Value::Bool(*value),
            MirConstant::String(symbol) => Value::Str(self.interned_textus(*symbol).into()),
            MirConstant::Ascii(symbol) => {
                let text = self.interned_ascii(*symbol);
                match text.as_bytes() {
                    [b] => Value::Ascii(*b),
                    _ => Value::Str(text.into()),
                }
            }
            MirConstant::Nil => Value::Nil,
            MirConstant::Unit => Value::Unit,
            MirConstant::Bytes(bytes) => Value::Bytes(bytes.clone().into()),
            MirConstant::Function(id) => Value::Function(*id),
            // An exact `inf` literal (canonical decimal digits); read back
            // through the canonical carrier. The digits carry no bound of
            // their own, so they are measured against the parse ceiling
            // before parsing, exactly like the text conversion path.
            MirConstant::Magnus(digits) => {
                if let Some(error) = magnus_digits_exhausted(digits, span) {
                    return Err(error);
                }
                match handroll::Magnus::parse_decimal(digits) {
                    Ok(value) => inf::from_magnus(value),
                    Err(_) => {
                        return Err(RunnerError::internal(span, "malformed bignum constant"));
                    }
                }
            }
            MirConstant::ShapeSize { shape, axis } => {
                #[allow(clippy::cast_precision_loss)] // shape sizes are far below 2^53
                {
                    Value::Float(self.runtime_shape_size(*shape, *axis, span)? as f64)
                }
            }
            MirConstant::Regex { pattern, flags } => {
                // WHY: the pattern symbol is the raw regex body; slash bodies
                // receive no Faber backslash processing. A `textus ↦ regex`
                // conversion decodes the text constant through
                // `MirConstant::String` on its own path.
                let key = (*pattern, *flags);
                let cached = self.regex_literals.borrow().get(&key).cloned();
                let program = if let Some(program) = cached {
                    program
                } else {
                    let pattern_text = regex_pattern(
                        self.interner.resolve(*pattern),
                        flags.map(|flags| self.interner.resolve(flags)),
                    );
                    let program = RegexProgram::compile(&pattern_text).map_err(|payload| {
                        let mut error = RunnerError::conversion_with_issue(
                            span,
                            format!(
                                "{}{payload}",
                                radix_runtime_contract::trap::text::INVALID_REGEX_LITERAL_PREFIX
                            ),
                            "runner_invalid_regex_literal",
                        );
                        error
                            .args
                            .push(("construct".to_owned(), "regex literal".to_owned()));
                        error.args.push(("detail".to_owned(), payload));
                        error
                    })?;
                    let program = Rc::new(program);
                    self.regex_literals
                        .borrow_mut()
                        .insert(key, Rc::clone(&program));
                    program
                };
                Value::Regex(program)
            }
        })
    }

    /// Cache decoded text by source symbol; each read returns an owned string, not a cache borrow.
    pub(crate) fn interned_textus(&self, symbol: Symbol) -> String {
        let mut cache = self.textus_literals.borrow_mut();
        if let Some(cached) = cache.get(&symbol) {
            return cached.clone();
        }
        let decoded =
            radix_lexer::string_literal::decode_textus_literal(self.interner.resolve(symbol));
        cache.insert(symbol, decoded.clone());
        decoded
    }

    /// Cache ASCII escape decoding separately from text decoding; malformed payloads retain text.
    pub(crate) fn interned_ascii(&self, symbol: Symbol) -> String {
        let mut cache = self.ascii_literals.borrow_mut();
        if let Some(cached) = cache.get(&symbol) {
            return cached.clone();
        }
        let owned = decode_ascii_payload(self.interner.resolve(symbol));
        cache.insert(symbol, owned.clone());
        owned
    }
}
