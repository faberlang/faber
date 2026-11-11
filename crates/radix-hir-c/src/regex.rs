//! C lowering for regex replacement and callback match accessors.
//!
//! The C runtime compiles the scanner's POSIX-compatible spelling and exposes
//! replacement as one synchronous walk. A closure receives a borrowed match
//! pointer that remains valid only during that invocation.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use crate::ty::{Elem, Inner, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpressionKind};
use radix_intrinsics::{IntrinsicMirKind, IntrinsicReturnKind};
use radix_lexer::Symbol;
use radix_types::{MirCollectionOp, TypeId};

const REGEX_MATCH_UNSUPPORTED: &str =
    "regex operation requiring a matcher (C backend does not implement a regex matcher)";

impl Emitter<'_> {
    /// Emit the regex `replace(text, text-or-closure)` overload.
    pub(crate) fn regex_method(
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
            return Err(unsupported(REGEX_MATCH_UNSUPPORTED));
        };
        let IntrinsicMirKind::Collection(op) = entry.mir_kind else {
            return Err(unsupported(REGEX_MATCH_UNSUPPORTED));
        };
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(unsupported("named, spread, or marked argument"));
        }
        if matches!(
            op,
            MirCollectionOp::RegexFindAll | MirCollectionOp::RegexSplit
        ) {
            let [text_arg] = args else {
                return Err(unsupported("regex search arity"));
            };
            let text = self.expr(&text_arg.expr)?;
            if receiver.value != Value::Regex || text.value != Value::Text {
                return Err(unsupported("regex search operand class"));
            }
            let mut operands = vec![receiver, text];
            let effect = operands.iter().any(|operand| operand.effect);
            let prelude = self.sequence(&mut operands)?;
            self.support.need(Helper::Regex);
            let (result, value) = if op == MirCollectionOp::RegexFindAll {
                self.need_class(Ty::List(Elem::Match));
                (
                    format!(
                        "faber_regex_find_all(faber_a, {}, {})",
                        operands[0].text, operands[1].text
                    ),
                    Value::List(Elem::Match),
                )
            } else {
                self.need_class(Ty::List(Elem::Text));
                (
                    format!(
                        "faber_regex_split(faber_a, {}, {})",
                        operands[0].text, operands[1].text
                    ),
                    Value::List(Elem::Text),
                )
            };
            return Ok(Operand::new(wrap(&prelude, &result), value).with_effect(effect));
        }
        if op != MirCollectionOp::RegexReplace {
            return Err(unsupported(REGEX_MATCH_UNSUPPORTED));
        }
        let [text_arg, replacement_arg] = args else {
            return Err(unsupported("regex replace arity"));
        };
        let closure = matches!(replacement_arg.expr.kind, HirExpressionKind::Clausura(..));
        let mut operands = vec![
            receiver,
            self.expr(&text_arg.expr)?,
            self.expr(&replacement_arg.expr)?,
        ];
        if operands[0].value != Value::Regex || operands[1].value != Value::Text {
            return Err(unsupported("regex replace operand class"));
        }
        if closure {
            if !matches!(operands[2].value, Value::Func(_)) {
                return Err(unsupported("regex replace closure signature"));
            }
        } else if operands[2].value != Value::Text {
            return Err(unsupported("regex replace replacement class"));
        }
        self.support.need(Helper::Regex);
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let call = if closure {
            format!(
                "faber_regex_replace_each(faber_a, {}, {}, {})",
                operands[0].text, operands[1].text, operands[2].text
            )
        } else {
            format!(
                "faber_regex_replace(faber_a, {}, {}, {})",
                operands[0].text, operands[1].text, operands[2].text
            )
        };
        Ok(Operand::new(wrap(&prelude, &call), Value::Text).with_effect(effect))
    }

    /// Emit one of the five accessors available on an inferred regex match.
    pub(crate) fn match_method(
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
            return Err(unsupported("regex match accessor outside the C subset"));
        };
        let IntrinsicMirKind::Collection(op) = entry.mir_kind else {
            return Err(unsupported("regex match accessor outside the C subset"));
        };
        if !matches!(
            op,
            MirCollectionOp::MatchText
                | MirCollectionOp::MatchStart
                | MirCollectionOp::MatchEnd
                | MirCollectionOp::MatchGroup
                | MirCollectionOp::MatchNamed
        ) {
            return Err(unsupported("regex match accessor outside the C subset"));
        }
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(unsupported("named, spread, or marked argument"));
        }
        let mut operands = vec![receiver];
        for arg in args {
            operands.push(self.expr(&arg.expr)?);
        }
        if operands[0].value != Value::Match {
            return Err(unsupported("regex match accessor receiver"));
        }
        let args_valid = match op {
            MirCollectionOp::MatchGroup => operands.len() == 2 && integer(operands[1].value),
            MirCollectionOp::MatchNamed => operands.len() == 2 && operands[1].value == Value::Text,
            MirCollectionOp::MatchText
            | MirCollectionOp::MatchStart
            | MirCollectionOp::MatchEnd => operands.len() == 1,
            _ => false,
        };
        if !args_valid {
            return Err(unsupported("regex match accessor signature"));
        }
        self.support.need(Helper::Regex);
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let result = match op {
            MirCollectionOp::MatchText => {
                format!("faber_match_text(faber_a, {})", operands[0].text)
            }
            MirCollectionOp::MatchStart => format!("faber_match_start({})", operands[0].text),
            MirCollectionOp::MatchEnd => format!("faber_match_end({})", operands[0].text),
            MirCollectionOp::MatchGroup => format!(
                "faber_match_group(faber_a, {}, (int64_t){})",
                operands[0].text, operands[1].text
            ),
            MirCollectionOp::MatchNamed => format!(
                "faber_match_named(faber_a, {}->regex, {}, {})",
                operands[0].text, operands[0].text, operands[1].text
            ),
            _ => return Err(unsupported("regex match accessor signature")),
        };
        let value = if matches!(entry.return_kind, IntrinsicReturnKind::OptionTextus) {
            Value::Opt(Inner::Text)
        } else if matches!(op, MirCollectionOp::MatchStart | MirCollectionOp::MatchEnd) {
            Value::Int
        } else {
            Value::Text
        };
        Ok(Operand::new(wrap(&prelude, &result), value).with_effect(effect))
    }
}

fn integer(value: Value) -> bool {
    matches!(value, Value::Int | Value::Exact)
}
