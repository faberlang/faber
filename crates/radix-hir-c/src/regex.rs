//! C lowering for regex matching, splitting, replacement, and match accessors.
//!
//! The C runtime compiles the scanner's POSIX-compatible spelling. Replacement
//! callbacks receive a borrowed match pointer; matches returned by `find` retain
//! their spans in the arena.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpressionKind};
use radix_intrinsics::{IntrinsicMirKind, IntrinsicReturnKind, mir_collection_op};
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
        let operation =
            mir_collection_op(entry).ok_or_else(|| unsupported(REGEX_MATCH_UNSUPPORTED))?;
        if !matches!(
            operation,
            MirCollectionOp::RegexMatches
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit
                | MirCollectionOp::RegexReplace
        ) {
            return Err(unsupported(REGEX_MATCH_UNSUPPORTED));
        }
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(unsupported("named, spread, or marked argument"));
        }
        let expected_args = if operation == MirCollectionOp::RegexReplace {
            2
        } else {
            1
        };
        if args.len() != expected_args {
            return Err(unsupported("regex method arity"));
        }
        let mut operands = vec![receiver];
        for arg in args {
            operands.push(self.expr(&arg.expr)?);
        }
        if operands[0].value != Value::Regex || operands[1].value != Value::Text {
            return Err(unsupported("regex method operand class"));
        }
        let closure = operation == MirCollectionOp::RegexReplace
            && matches!(args[1].expr.kind, HirExpressionKind::Clausura(..));
        if operation == MirCollectionOp::RegexReplace {
            if closure {
                if !matches!(operands[2].value, Value::Func(_)) {
                    return Err(unsupported("regex replace closure signature"));
                }
            } else if operands[2].value != Value::Text {
                return Err(unsupported("regex replace replacement class"));
            }
        }
        match operation {
            MirCollectionOp::RegexMatches if entry.return_kind == IntrinsicReturnKind::Bool => {}
            MirCollectionOp::RegexFind if entry.return_kind == IntrinsicReturnKind::OptionMatch => {
            }
            MirCollectionOp::RegexFindAll
                if entry.return_kind == IntrinsicReturnKind::MatchArray =>
            {
                self.need_class(Ty::List(Elem::Match));
            }
            MirCollectionOp::RegexSplit
                if entry.return_kind == IntrinsicReturnKind::TextusArray =>
            {
                self.need_class(Ty::List(Elem::Text));
            }
            MirCollectionOp::RegexReplace if entry.return_kind == IntrinsicReturnKind::Textus => {}
            _ => return Err(unsupported("regex method return type")),
        }
        self.support.need(Helper::Regex);
        match operation {
            MirCollectionOp::RegexFindAll => {
                self.support.need(Helper::List(Elem::Match, ListOp::New));
                self.support.need(Helper::List(Elem::Match, ListOp::Push));
            }
            MirCollectionOp::RegexSplit => {
                self.support.need(Helper::List(Elem::Text, ListOp::New));
                self.support.need(Helper::List(Elem::Text, ListOp::Push));
            }
            _ => {}
        }
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let call = match operation {
            MirCollectionOp::RegexMatches => format!(
                "faber_regex_matches({}, {})",
                operands[0].text, operands[1].text
            ),
            MirCollectionOp::RegexFind => format!(
                "faber_regex_find(faber_a, {}, {})",
                operands[0].text, operands[1].text
            ),
            MirCollectionOp::RegexFindAll => format!(
                "faber_regex_find_all(faber_a, {}, {})",
                operands[0].text, operands[1].text
            ),
            MirCollectionOp::RegexSplit => format!(
                "faber_regex_split(faber_a, {}, {})",
                operands[0].text, operands[1].text
            ),
            MirCollectionOp::RegexReplace if closure => format!(
                "faber_regex_replace_each(faber_a, {}, {}, {})",
                operands[0].text, operands[1].text, operands[2].text
            ),
            MirCollectionOp::RegexReplace => format!(
                "faber_regex_replace(faber_a, {}, {}, {})",
                operands[0].text, operands[1].text, operands[2].text
            ),
            _ => return Err(unsupported(REGEX_MATCH_UNSUPPORTED)),
        };
        let mut value = match operation {
            MirCollectionOp::RegexMatches => Operand::new(wrap(&prelude, &call), Value::Truth),
            MirCollectionOp::RegexFind => {
                let mut operand = Operand::new(wrap(&prelude, &call), Value::Opt(Inner::Match));
                operand.stored = Some(Ty::Opt(Inner::Match));
                operand
            }
            MirCollectionOp::RegexFindAll => {
                Operand::new(wrap(&prelude, &call), Value::List(Elem::Match))
            }
            MirCollectionOp::RegexSplit => {
                Operand::new(wrap(&prelude, &call), Value::List(Elem::Text))
            }
            MirCollectionOp::RegexReplace => Operand::new(wrap(&prelude, &call), Value::Text),
            _ => return Err(unsupported(REGEX_MATCH_UNSUPPORTED)),
        };
        value.effect |= effect;
        Ok(value)
    }

    /// Emit one of the five accessors available on a regex match.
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
