//! Text, regex, match-accessor, and cord-cursor collection-op validation for MIR.
//!
//! Validates `StartsWith`, `EndsWith`, `Uppercase`, `Lowercase`, `Trim`, `Split`,
//! `Replace`, `CordCursor`, and all regex/match collection operations.

use super::super::{FunctionScope, Validator};
use crate::{MirCollectionOp, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

impl Validator<'_, '_> {
    fn is_text_like_receiver(&self, ty: MirType) -> bool {
        matches!(
            self.type_kind(ty),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    }

    pub(super) fn validate_text_byte_len(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text byte length receiver is not text or ascii");
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Int),
            span,
            "text byte length result is not integer",
        );
    }

    pub(super) fn validate_text_slice_from(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text slice_from receiver is not text or ascii");
        }
        if let Some(arg) = call.args.get(1)
            && let Some(arg_ty) = self.validate_operand(scope, arg, span)
        {
            self.require_exact(
                arg_ty,
                self.primitive(Primitive::Int),
                span,
                "text slice_from index is not integer",
            );
        }
        let is_ascii_receiver = first_arg_ty.is_some_and(|receiver_ty| {
            matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
        });
        let expected_family = self.primitive(if is_ascii_receiver {
            Primitive::Ascii
        } else {
            Primitive::String
        });
        self.require_assignable(
            call.return_ty,
            expected_family,
            span,
            "text slice_from result does not match receiver text family",
        );
    }

    pub(super) fn validate_text_slice_bytes(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text slice_bytes receiver is not text or ascii");
        }
        for arg in call.args.iter().skip(1).take(2) {
            if let Some(arg_ty) = self.validate_operand(scope, arg, span) {
                self.require_exact(
                    arg_ty,
                    self.primitive(Primitive::Int),
                    span,
                    "text slice_bytes index is not integer",
                );
            }
        }
        let is_ascii_receiver = first_arg_ty.is_some_and(|receiver_ty| {
            matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
        });
        let expected_family = self.primitive(if is_ascii_receiver {
            Primitive::Ascii
        } else {
            Primitive::String
        });
        self.require_assignable(
            call.return_ty,
            expected_family,
            span,
            "text slice_bytes result does not match receiver text family",
        );
    }

    pub(super) fn validate_text_bytes_view(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 1, span, "text byte view");
        if let Some(arg) = call.args.first()
            && let Some(ty) = self.validate_operand(scope, arg, span)
            && !self.is_text_like_receiver(ty)
        {
            self.error(span, "text byte view requires a text receiver");
        }
        let valid_result = matches!(
            self.type_kind(call.return_ty),
            Type::Ref(radix_types::SemanticMutability::Immutable, inner)
                if matches!(
                    self.type_kind(MirType::semantic(*inner)),
                    Type::Array(element)
                        if matches!(
                            self.type_kind(MirType::semantic(*element)),
                            Type::Bits(radix_types::BitsWidth::B8)
                        )
                )
        );
        if !valid_result {
            self.error(
                span,
                "text byte view must return an immutable byte-list reference",
            );
        }
    }

    pub(super) fn validate_text_find(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text find receiver is not a string");
        }
        for (index, primitive, message) in [
            (1, Primitive::String, "text find needle is not a string"),
            (2, Primitive::Int, "text find offset is not an integer"),
        ] {
            if let Some(arg) = call.args.get(index)
                && let Some(ty) = self.validate_operand(scope, arg, span)
            {
                if index == 2 {
                    self.require_assignable(ty, self.primitive(primitive), span, message);
                } else {
                    self.require_exact(ty, self.primitive(primitive), span, message);
                }
            }
        }
        match self.type_kind(call.return_ty) {
            Type::Option(inner)
                if self
                    .context
                    .types
                    .equals(*inner, self.context.types.primitive(Primitive::Int)) => {}
            _ => self.error(span, "text find result is not an optional integer"),
        }
    }

    pub(super) fn validate_text_predicate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "text predicate result is not bivalens",
        );
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text predicate receiver is not textus");
        }
        if let Some(arg) = call.args.get(1)
            && let Some(arg_ty) = self.validate_operand(scope, arg, span)
        {
            self.require_exact(
                arg_ty,
                self.primitive(Primitive::String),
                span,
                "text predicate argument is not textus",
            );
        }
    }

    pub(super) fn validate_regex_matches(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "regex consentit result is not bivalens",
        );
        if let Some(receiver_ty) = first_arg_ty {
            self.require_exact(
                receiver_ty,
                self.primitive(Primitive::Regex),
                span,
                "regex consentit receiver is not regex",
            );
        }
        if let Some(arg) = call.args.get(1)
            && let Some(arg_ty) = self.validate_operand(scope, arg, span)
        {
            self.require_exact(
                arg_ty,
                self.primitive(Primitive::String),
                span,
                "regex consentit argument is not textus",
            );
        }
    }

    pub(super) fn validate_text_transform(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "text transform result is not textus",
        );
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text transform receiver is not textus");
        }
    }

    pub(super) fn validate_text_split(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text split receiver is not textus");
        }
        if let Some(separator) = call.args.get(1)
            && let Some(separator_ty) = self.validate_operand(scope, separator, span)
        {
            self.require_exact(
                separator_ty,
                self.primitive(Primitive::String),
                span,
                "text split separator is not textus",
            );
        }
        match self.type_kind(call.return_ty) {
            Type::Array(inner) if *inner == self.primitive(Primitive::String).semantic_id() => {}
            _ => self.error(span, "text split result is not lista<textus>"),
        }
    }

    /// Linear `lista<textus>` join (`conglutina`): operands `[receiver, separator]` build
    /// one text. The receiver is a list of text, never a text receiver, and the
    /// separator is one text; the result is text.
    pub(super) fn validate_list_join(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty
            && !matches!(
                self.type_kind(receiver_ty),
                Type::Array(inner) if *inner == self.primitive(Primitive::String).semantic_id()
            )
        {
            self.error(span, "list join receiver is not a list of text");
        }
        if let Some(separator) = call.args.get(1)
            && let Some(separator_ty) = self.validate_operand(scope, separator, span)
        {
            self.require_exact(
                separator_ty,
                self.primitive(Primitive::String),
                span,
                "list join separator is not text",
            );
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "list join result is not text",
        );
    }

    pub(super) fn validate_text_replace(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "text replace result is not textus",
        );
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_text_like_receiver(receiver_ty)
        {
            self.error(span, "text replace receiver is not textus");
        }
        for arg in call.args.iter().skip(1).take(2) {
            if let Some(arg_ty) = self.validate_operand(scope, arg, span) {
                self.require_exact(
                    arg_ty,
                    self.primitive(Primitive::String),
                    span,
                    "text replace argument is not textus",
                );
            }
        }
    }

    pub(super) fn validate_cord_cursor(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let expect_ascii = first_arg_ty.is_some_and(|receiver_ty| {
            matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
        });
        if let Some(receiver_ty) = first_arg_ty
            && !matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Ascii | Primitive::String)
                    | Type::BoundedAscii { .. }
                    | Type::BoundedString { .. }
            )
        {
            self.error(span, "cord cursor receiver is not ascii or textus");
        }
        match self.type_kind(call.return_ty) {
            Type::Cursor(elem) => {
                let elem_ok = if expect_ascii {
                    matches!(
                        self.context.types.get(*elem),
                        Type::BoundedAscii { capacity }
                            if matches!(
                                self.context.types.get_index(*capacity),
                                radix_types::IndexExpr::Literal(1)
                            )
                    )
                } else if first_arg_ty.is_some() {
                    matches!(
                        self.context.types.get(*elem),
                        Type::BoundedString { capacity }
                            if matches!(
                                self.context.types.get_index(*capacity),
                                radix_types::IndexExpr::Literal(1)
                            )
                    )
                } else {
                    true
                };
                if !elem_ok {
                    self.error(span, "cord cursor element does not match receiver family");
                }
            }
            _ => self.error(span, "cord cursor result is not a cursor"),
        }
    }

    /// Check regex searches, regex splitting, and match accessors after collection arity checks.
    ///
    /// `op` must be one of the regex-find/split or match-accessor variants dispatched here.
    /// `first_arg_ty == None` means receiver type resolution failed or the receiver was absent;
    /// result and available argument checks still run. Find requires an optional match, bulk
    /// operations arrays of match/text, offsets `number`, and capture lookups optional text.
    /// This checks the optional representation, not whether a match or capture exists.
    /// `MatchGroup` accepts `is_numeric_type`, not only integral types; other second arguments
    /// must be text. No regex is compiled and no index or capture name is resolved.
    pub(super) fn validate_regex_match_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let receiver = if matches!(
            op,
            MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit
        ) {
            Primitive::Regex
        } else {
            Primitive::Match
        };
        if let Some(receiver_ty) = first_arg_ty {
            self.require_exact(
                receiver_ty,
                self.primitive(receiver),
                span,
                "regex/match operation receiver type mismatch",
            );
        }
        if matches!(
            op,
            MirCollectionOp::RegexFindAll | MirCollectionOp::RegexSplit
        ) {
            self.validate_regex_bulk_result(op, call.return_ty, span);
        } else {
            self.validate_regex_scalar_result(op, call.return_ty, span);
        }
        self.validate_regex_match_arg(scope, op, call, span);
    }

    fn validate_regex_bulk_result(&mut self, op: MirCollectionOp, return_ty: MirType, span: Span) {
        let element = if matches!(op, MirCollectionOp::RegexFindAll) {
            Primitive::Match
        } else {
            Primitive::String
        };
        let expected = self.primitive(element).semantic_id();
        let ok = matches!(
            self.type_kind(return_ty),
            Type::Array(inner) if *inner == expected
        );
        if !ok {
            self.error(
                span,
                "regex bulk operation result is not the expected lista",
            );
        }
    }

    fn validate_regex_scalar_result(
        &mut self,
        op: MirCollectionOp,
        return_ty: MirType,
        span: Span,
    ) {
        let (result_inner, optional) = match op {
            MirCollectionOp::RegexFind => (Primitive::Match, true),
            MirCollectionOp::MatchText => (Primitive::String, false),
            MirCollectionOp::MatchStart | MirCollectionOp::MatchEnd => (Primitive::Int, false),
            _ => (Primitive::String, true),
        };
        let expected = self.primitive(result_inner);
        if !optional {
            self.require_exact(
                return_ty,
                expected,
                span,
                "regex/match operation result type mismatch",
            );
            return;
        }
        let ok = matches!(
            self.type_kind(return_ty),
            Type::Option(inner) if self.context.types.equals(*inner, expected.semantic_id())
        );
        if !ok {
            self.error(
                span,
                "regex/match operation result is not the expected option",
            );
        }
    }

    fn validate_regex_match_arg(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(arg) = call.args.get(1) else {
            return;
        };
        let Some(arg_ty) = self.validate_operand(scope, arg, span) else {
            return;
        };
        if matches!(op, MirCollectionOp::MatchGroup) {
            if !self.is_numeric_type(arg_ty) {
                self.error(span, "match group index is not numerus");
            }
        } else {
            self.require_exact(
                arg_ty,
                self.primitive(Primitive::String),
                span,
                "regex/match operation argument is not textus",
            );
        }
    }

    /// Check text replacement or regex escaping with a `text` result.
    ///
    /// The dispatcher supplies `RegexReplace` or `TextEscape` and checks arity. Replacement
    /// requires a regex receiver; escaping requires text. Every remaining operand must be text.
    /// `first_arg_ty == None` skips only the receiver check; no pattern or replacement is executed.
    pub(super) fn validate_regex_text_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty {
            if matches!(op, MirCollectionOp::RegexReplace) {
                self.require_exact(
                    receiver_ty,
                    self.primitive(Primitive::Regex),
                    span,
                    "regex text operation receiver type mismatch",
                );
            } else if !self.is_text_like_receiver(receiver_ty) {
                self.error(span, "regex text operation receiver type mismatch");
            }
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "regex text operation result is not textus",
        );
        for arg in call.args.iter().skip(1) {
            if let Some(arg_ty) = self.validate_operand(scope, arg, span) {
                self.require_exact(
                    arg_ty,
                    self.primitive(Primitive::String),
                    span,
                    "regex text operation argument is not textus",
                );
            }
        }
    }

    /// Check replace-each's lowered `[regex, text, list<text>]` call returning text.
    ///
    /// Replacement strings are already operands, not a closure to invoke here. The dispatcher
    /// checks arity; an absent/unresolved `first_arg_ty` skips only the regex receiver check.
    /// Requires an unbounded array of text but does not compare its length with any match count.
    pub(super) fn validate_regex_replace_each_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty {
            self.require_exact(
                receiver_ty,
                self.primitive(Primitive::Regex),
                span,
                "regex replace-each receiver type mismatch",
            );
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "regex replace-each result is not textus",
        );
        if let Some(text) = call.args.get(1)
            && let Some(text_ty) = self.validate_operand(scope, text, span)
        {
            self.require_exact(
                text_ty,
                self.primitive(Primitive::String),
                span,
                "regex replace-each text is not textus",
            );
        }
        if let Some(replacements) = call.args.get(2)
            && let Some(replacements_ty) = self.validate_operand(scope, replacements, span)
        {
            let text = self.primitive(Primitive::String);
            let ok = matches!(
                self.type_kind(replacements_ty),
                Type::Array(inner) if self.context.types.equals(*inner, text.semantic_id())
            );
            if !ok {
                self.error(
                    span,
                    "regex replace-each replacements are not lista<textus>",
                );
            }
        }
    }
}
