//! Type, applied-argument, range, and shape syntax over the shared parser cursor.
//!
//! `decl.rs`, `expr.rs`, and `pattern.rs` enter here in known type or extent positions.
//! This module constructs `radix_syntax::TypeExpr` and related syntax values, not semantic
//! `TypeId`s or layouts. Name resolution, general generic-kind/arity checks, range validity,
//! and shape arithmetic belong to `radix-semantic` before and during HIR analysis. Local
//! syntactic restrictions, such as one `atomic` element and the named `iuncta` arity limit,
//! are enforced here. Declaration-level optional slots remain in `decl.rs`.
//!
//! Input tokens must share the enclosing parser's interner and EOF-terminated stream.
//! Entry points consume one construct, leaving its enclosing separator to the caller unless
//! the helper explicitly finishes a list. Errors do not roll back consumption or interning;
//! callers doing lookahead must supply their own checkpoint. Symbols and source byte spans
//! in the result belong to that parse. Type syntax has no allocated node IDs or side tables:
//! authored form levels and element labels are carried directly on `TypeExpr`.
//!
//! New nodes set `nullable = false`; nullable value types use a union with the ordinary
//! null type name `nihil`, not the null value keyword. `mode = None` means no prefix was
//! written, and `iuncta_label = None` means no element label. Intersection binds tighter
//! than union; flattening preserves order and refuses to erase a mode or nullable wrapper.
//! An opening parenthesis in type position starts a function type, not grouped type syntax.
//!
//! Failures return structured `ParseError`s for the enclosing statement recovery loop.
//! Wrong-locale type words and retired numeric wrappers can instead record diagnostics and
//! return recovered syntax, so `Ok` alone is not acceptance. `parse_type` and nested shape
//! entries charge the shared depth budget; intersection-tail recursion does not charge it.
//! Effects are limited to cursor/parser state, allocation, interning, and diagnostics; no
//! files or processes are accessed. See `lib.rs` for whole-phase recovery and `radix-syntax`
//! for the syntax carriers consumed by semantic collection, resolution, and lowering.

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordOwner, Span, Symbol, TokenKind};
use radix_syntax::{
    FuncTypeExpr, GenericArgExpr, Ident, LiftExtent, RangeArgExpr, RangeBoundExpr, RangeKind,
    ShapeExpr, TypeExpr, TypeExprKind, TypeFormLevel, TypeMode,
};
use radix_types::{BuiltinTypeHead, CollectionKind, IntPolicy, Primitive, TensorFamilyKind};
use std::collections::HashSet;

/// Heads whose arguments are capacities spelled in the type surface itself.
///
/// `list`, `queue`, `stack`, `text`, and `ascii` carry their bound in the
/// type, so their applied arguments keep the explicit `Type` shape. Generic heads
/// (`Box<T>`, user genera) use the kinded split instead: their parameter kinds
/// are only known from declaration metadata.
fn is_bounded_capacity_head(head: Option<BuiltinTypeHead>) -> bool {
    head.is_some_and(BuiltinTypeHead::is_bounded_capacity_head)
}

// TYPE PARSING

impl Parser {
    /// Parse a required type expression.
    ///
    /// The precedence skeleton is union of intersections of mode-prefixed atoms.
    /// Atoms include names/paths and applications, `_`, a standalone union hole `∪`,
    /// and function types beginning with `(`. A prefix applies to its atom, not to the
    /// entire following union. Element labels are added only by the enclosing list parser.
    ///
    /// Nullable value types use `T ∪ nihil`, with `nullable` left false. The null type
    /// word is an ordinary name after locale canonicalization; the null value keyword
    /// is rejected. Declaration-level `sponte` after a binding name is parsed elsewhere.
    ///
    /// Nested type entries share the parser depth budget. Returned syntax preserves
    /// authored form metadata but proves neither name resolution nor semantic validity.
    ///
    /// # Errors
    ///
    /// Parse a conversion target, recognizing the size keyword as an unsigned target.
    pub(super) fn parse_conversion_target_type(&mut self) -> Result<TypeExpr, ParseError> {
        let size_target = self.check_keyword_ident(TokenKind::Magnitudo);
        let mut ty = self.parse_type()?;
        if size_target {
            ty.builtin_head = Some(radix_syntax::SyntaxBuiltinTypeHead::Unsigned);
        }
        Ok(ty)
    }

    /// Parse a coordinate or result type inside a `spatium` declaration,
    /// admitting `magnitudo` (`size`) alongside ordinary types.
    pub(super) fn parse_space_type(&mut self) -> Result<TypeExpr, ParseError> {
        let size_type = self.check_keyword_ident(TokenKind::Magnitudo);
        let mut ty = self.parse_type()?;
        if size_type && matches!(&ty.kind, TypeExprKind::Named(_, args) if args.is_empty()) {
            ty.builtin_head = Some(radix_syntax::SyntaxBuiltinTypeHead::Unsigned);
        }
        Ok(ty)
    }

    /// Returns structured errors for missing type components, malformed lists/shapes,
    /// invalid local forms, or exhausted depth. Recoverable locale and numeric-wrapper
    /// diagnostics may also be appended while returning a type; callers must retain them.
    pub(super) fn parse_type(&mut self) -> Result<TypeExpr, ParseError> {
        self.parse_type_with_name_hole(false)
    }

    /// Parse a type immediately before a positional name slot.
    ///
    /// In these grammar contexts only, a separated `?` may be the non-binding name
    /// placeholder rather than a type suffix. An adjacent question mark remains the
    /// retired nullable-type spelling and is diagnosed by the shared parser below.
    ///
    /// # Errors
    ///
    /// Returns the same type errors as [`Self::parse_type`], except for a separated
    /// question mark that belongs to the following name slot.
    pub(super) fn parse_type_before_name(&mut self) -> Result<TypeExpr, ParseError> {
        self.parse_type_with_name_hole(true)
    }

    fn parse_type_with_name_hole(&mut self, allow_name_hole: bool) -> Result<TypeExpr, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::TypeInvalid, start, |parser| {
            let ty = parser.parse_type_body(start)?;
            if parser.check(&TokenKind::Question) {
                let question = parser.current_span();
                let separated_name_hole = allow_name_hole && question.start > ty.span.end;
                if !separated_name_hole {
                    let replacement = format!("T ∪ {}", parser.null_type_surface());
                    return Err(ParseError::from_id(
                        DiagnosticId::NullableTypeSuffixRetired,
                        ParseErrorKind::TypeInvalid,
                        question,
                    )
                    .with_arg("replacement", replacement));
                }
            }
            Ok(ty)
        })
    }

    /// Parse the type-position right-hand side of `est` / `non est`.
    ///
    /// Boolean literal keywords are retained as canonical `verum`/`falsum` named types
    /// so semantic analysis can diagnose value equality rather than an unknown authored
    /// spelling. That recovery carrier has no arguments, mode, label, or nullable flag.
    /// Other inputs use ordinary type parsing after the literal misuse check.
    ///
    /// # Errors
    ///
    /// Null-value, numeric, and ordinary string literals receive the targeted equality
    /// diagnostic without consumption. Other malformed type syntax propagates errors.
    pub(super) fn parse_is_type_rhs(&mut self) -> Result<TypeExpr, ParseError> {
        if let Some(error) = self.est_value_literal_error() {
            return Err(error);
        }
        let literal = if self.check_keyword_ident(TokenKind::Verum) {
            Some(radix_lexer::KeywordId::Verum)
        } else if self.check_keyword_ident(TokenKind::Falsum) {
            Some(radix_lexer::KeywordId::Falsum)
        } else {
            None
        };
        let Some(latin) = literal else {
            return self.parse_type();
        };
        let span = self.current_span();
        self.advance();
        let name = self.keyword_ident_id(latin, span);
        Ok(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name, Vec::new()),
            builtin_head: None,
            span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        })
    }

    /// Detect null-value, numeric, or ordinary string literals without consuming input.
    ///
    /// The diagnostic carries the value and active null-type spelling so rendering can
    /// suggest equality. `None` means no supported literal misuse was recognized here,
    /// not that the token is a valid type. A leading minus extends the value text but
    /// the diagnostic span remains the current token's span.
    fn est_value_literal_error(&self) -> Option<ParseError> {
        let (value, span) = if self.check_keyword_ident(TokenKind::Nulla) {
            (self.current_ident_source(), self.current_span())
        } else {
            let sign = matches!(self.peek().kind, TokenKind::Minus);
            let literal = if sign { self.peek_at(1) } else { self.peek() };
            let text = match &literal.kind {
                TokenKind::Integer(n) => n.to_string(),
                TokenKind::Infinity => "∞".to_owned(),
                TokenKind::FloatText { text, .. } | TokenKind::BigInteger(text) => {
                    self.interner.resolve(*text).to_owned()
                }
                TokenKind::String(sym) => format!("\"{}\"", self.interner.resolve(*sym)),
                _ => return None,
            };
            let value = if sign { format!("-{text}") } else { text };
            (value, self.current_span())
        };
        Some(
            ParseError::from_id(
                DiagnosticId::IsValueLiteralNamesEquality,
                ParseErrorKind::TypeInvalid,
                span,
            )
            .with_arg("value", value)
            .with_arg("type", self.null_type_surface()),
        )
    }

    /// Apply intersection then union precedence beneath the `parse_type` depth guard.
    fn parse_type_body(&mut self, start: Span) -> Result<TypeExpr, ParseError> {
        let core = self.parse_type_atom(start)?;
        let core = self.parse_intersection_tail(core, start)?;
        self.parse_union_tail(core, start)
    }

    /// Parse a union-member type: core plus any `∩` chain, but no `∪` tail.
    ///
    /// `∩` binds tighter than `∪`, so a cup member is itself an
    /// intersection-level expression (`A ∩ B ∪ C` is `(A ∩ B) ∪ C`). This entry does
    /// not add a depth charge, even when called recursively by the intersection tail.
    fn parse_union_member(&mut self) -> Result<TypeExpr, ParseError> {
        let start = self.current_span();
        let core = self.parse_type_atom(start)?;
        self.parse_intersection_tail(core, start)
    }

    /// Parse one mode-prefixed atom and attach its complete source span.
    ///
    /// Locale keyword identity selects the mode (`Varia` maps to `TypeMode::In`). A
    /// missing prefix leaves `mode = None`. Policy spelling metadata is adjusted here
    /// after the kind parser, where both the canonical head and first argument exist.
    fn parse_type_atom(&mut self, start: Span) -> Result<TypeExpr, ParseError> {
        // Access marker: de/in/own/copy (prefix). Nullable is no longer a prefix; use T ∪ nihil.
        let mode = if self.eat_keyword_ident(TokenKind::De) {
            Some(TypeMode::Ref)
        } else if self.eat_keyword_ident(TokenKind::Varia) {
            Some(TypeMode::Mut)
        } else if self.eat_keyword_ident(TokenKind::Own) {
            Some(TypeMode::Own)
        } else if self.eat_keyword_ident(TokenKind::Copy) {
            Some(TypeMode::Copy)
        } else {
            None
        };

        if self.check(&TokenKind::LParen) {
            let func = self.parse_func_type()?;
            let span = start.merge(self.previous_span());
            let core = TypeExpr {
                nullable: false,
                mode,
                kind: TypeExprKind::Func(func),
                builtin_head: None,
                span,
                form: TypeFormLevel::LONG,
                iuncta_label: None,
            };
            return Ok(core);
        }

        // Standalone `∪` is a union hole. A second cup is a parse error; the
        // hole consumes the whole type expression.
        let (kind, mut form, head_kind) = self.parse_type_atom_kind()?;

        // Carry the parser-classified built-in head alongside the authored
        // identifier so downstream semantic resolution can consult user/imported
        // bindings first without re-matching canonical Latin strings.
        let mut builtin_head = None;
        if let TypeExprKind::Named(_, args) = &kind {
            builtin_head = head_kind.map(BuiltinTypeHead::to_syntax);
            // `exactus<W>` (en `trapping<W>`) is the policy word spelled out; keep
            // that authored spelling apart from the bare marker for the formatter.
            if !args.is_empty()
                && head_kind == Some(BuiltinTypeHead::IntPolicy(IntPolicy::Trapping))
            {
                form = TypeFormLevel::POLICY;
            }
            // These policy spellings share the bare `inf` width meaning downstream,
            // but form metadata must retain which policy word the author wrote.
            if args
                .first()
                .is_some_and(|arg| self.generic_arg_is_inf_marker(arg))
            {
                match head_kind {
                    Some(BuiltinTypeHead::IntPolicy(IntPolicy::Wrapping)) => {
                        form = TypeFormLevel::WRAPPING_INF;
                    }
                    Some(BuiltinTypeHead::IntPolicy(IntPolicy::Saturating)) => {
                        form = TypeFormLevel::SATURATING_INF;
                    }
                    _ => {}
                }
            }
            if matches!(head_kind, Some(BuiltinTypeHead::IntPolicy(_)))
                && args
                    .iter()
                    .any(|arg| matches!(arg, GenericArgExpr::Range(_)))
                && args
                    .first()
                    .is_some_and(|arg| self.generic_arg_is_int_marker(arg))
            {
                form = TypeFormLevel::RANGED_INT_WIDTH;
            }
        }

        let span = start.merge(self.previous_span());
        let core = TypeExpr {
            nullable: false,
            mode,
            kind,
            builtin_head,
            span,
            form,
            iuncta_label: None,
        };
        Ok(core)
    }

    /// Parse the kind of one tail-free, mode-stripped type core.
    ///
    /// Authored compression capture: sugar roots and bare width markers carry
    /// SHORT; other spellings start as LONG before policy adjustments in the caller.
    /// Child levels come from each branch's own parse (width children are bare widths).
    /// The head word's authored spelling is kept for the retired-wrapper diagnostic.
    fn parse_type_atom_kind(
        &mut self,
    ) -> Result<(TypeExprKind, TypeFormLevel, Option<BuiltinTypeHead>), ParseError> {
        let mut form = TypeFormLevel::LONG;
        let mut head_out = None;
        let kind = if matches!(self.peek().kind, TokenKind::Underscore(_)) {
            self.advance();
            TypeExprKind::Infer
        } else if self.check(&TokenKind::Cup) {
            let cup_span = self.peek().span;
            self.advance();
            if self.check(&TokenKind::Cup) {
                return Err(ParseError::from_id(
                    DiagnosticId::UnexpectedCupAfterUnionHole,
                    ParseErrorKind::TypeInvalid,
                    cup_span,
                ));
            }
            TypeExprKind::UnionHole
        } else if matches!(self.peek().kind, TokenKind::Ident(sym)
            if self.expected_keyword_surface_for_hint("ager").as_deref() == Some(self.interner.resolve(sym)))
            && self.peek_at(1).kind == TokenKind::LtAscii
        {
            self.advance();
            self.advance();
            let domain = Box::new(self.parse_space_expr()?);
            self.expect_issue(&TokenKind::Comma, DiagnosticId::TypeArgumentsEnd)?;
            let element = Box::new(self.parse_type()?);
            let explicit_layout = self.eat(&TokenKind::Comma);
            let layout = if explicit_layout {
                if !self.check_keyword_ident(TokenKind::Via) {
                    return Err(ParseError::from_id(
                        DiagnosticId::FieldLayoutInvalid,
                        ParseErrorKind::TypeInvalid,
                        self.current_span(),
                    ));
                }
                self.advance();
                if !matches!(self.peek().kind, TokenKind::Ident(_)) {
                    return Err(ParseError::from_id(
                        DiagnosticId::FieldLayoutInvalid,
                        ParseErrorKind::TypeInvalid,
                        self.current_span(),
                    ));
                }
                let name = self.parse_ident()?;
                match self.interner.resolve(name.name) {
                    "compact" => radix_syntax::FieldLayout::Compact,
                    "masked" => radix_syntax::FieldLayout::Masked,
                    _ => {
                        return Err(ParseError::from_id(
                            DiagnosticId::FieldLayoutInvalid,
                            ParseErrorKind::TypeInvalid,
                            name.span,
                        ));
                    }
                }
            } else {
                radix_syntax::FieldLayout::Compact
            };
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
            TypeExprKind::Field {
                domain,
                element,
                layout,
                explicit_layout,
            }
        } else if self.is_keyword_key(radix_lexer::KeywordId::Punctum)
            && self.peek_at(1).kind == TokenKind::LtAscii
        {
            self.advance();
            self.advance();
            let space = self.parse_space_expr()?;
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
            TypeExprKind::Point(Box::new(space))
        } else {
            let is_stream = self.check_keyword_ident(TokenKind::Flumen);
            let (name, path, name_str, authored_word, head_kind) = self.parse_type_head()?;
            if is_stream && path.len() == 1 {
                self.expect_issue(&TokenKind::LtAscii, DiagnosticId::TypeArgumentsEnd)?;
                let item = Box::new(self.parse_type()?);
                let alternate = if self.eat(&TokenKind::ExitArrow) {
                    Some(Box::new(self.parse_type()?))
                } else {
                    None
                };
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                TypeExprKind::AsyncCursor(item, alternate)
            } else if let Some(width) =
                radix_types::numeric_width::lista_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                head_out = Some(BuiltinTypeHead::Collection(CollectionKind::List));
                self.parse_list_width_sugar(&name, width)?
            } else if let Some(width) =
                radix_types::numeric_width::tensor_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                self.parse_tensor_width_sugar(&name, width)?
            } else if let Some(width) =
                radix_types::numeric_width::vector_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                self.parse_vector_width_sugar(&name, width)?
            } else if let Some(width) =
                radix_types::numeric_width::matrix_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                self.parse_matrix_width_sugar(&name, width)?
            } else if let Some(width) =
                radix_types::numeric_width::sparsa_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                self.parse_sparse_width_sugar(&name, width)?
            } else if let Some(width) =
                radix_types::numeric_width::complex_sugar_width_marker(&name_str)
            {
                form = TypeFormLevel::SHORT;
                head_out = Some(BuiltinTypeHead::Complex);
                self.parse_complex_width_sugar(&name, width)?
            } else if path.len() == 1
                && matches!(
                    head_kind,
                    Some(BuiltinTypeHead::Signed | BuiltinTypeHead::Unsigned)
                )
                && self.check(&TokenKind::LBracket)
            {
                let signed = head_kind == Some(BuiltinTypeHead::Signed);
                form = TypeFormLevel::PARAM_INT;
                self.parse_param_int(name.span, signed)?
            } else if path.len() == 1
                && head_kind == Some(BuiltinTypeHead::Primitive(Primitive::Float))
                && self.check(&TokenKind::LBracket)
            {
                self.parse_param_float(name.span)?
            } else if path.len() == 1
                && head_kind == Some(BuiltinTypeHead::Bits)
                && self.check(&TokenKind::LBracket)
            {
                self.parse_param_bits(name.span)?
            } else if path.len() == 1
                && head_kind == Some(BuiltinTypeHead::Decimal)
                && self.check(&TokenKind::LBracket)
            {
                self.parse_param_decimal(name.span)?
            } else if path.len() == 1
                && head_kind == Some(BuiltinTypeHead::Words)
                && self.check(&TokenKind::LBracket)
            {
                form = TypeFormLevel::WORDS_LONG;
                head_out = head_kind;
                self.parse_param_words(name.span)?
            } else if path.len() == 1
                && head_kind == Some(BuiltinTypeHead::Pages)
                && self.check(&TokenKind::LBracket)
            {
                head_out = head_kind;
                self.parse_param_pages(name.span)?
            } else if path.len() == 1
                && matches!(
                    head_kind,
                    Some(BuiltinTypeHead::Words | BuiltinTypeHead::Pages)
                )
                && self.check(&TokenKind::LtAscii)
            {
                let (kind, level, recovered_head) =
                    self.parse_retired_words_or_pages_angle(name, &authored_word, head_kind)?;
                form = level;
                head_out = recovered_head;
                kind
            } else if path.len() == 1
                && matches!(
                    head_kind,
                    Some(BuiltinTypeHead::Primitive(
                        Primitive::String | Primitive::Ascii
                    ))
                )
                && self.check(&TokenKind::LBracket)
            {
                head_out = head_kind;
                self.warn_unindented_postfix();
                let previous = self.bracketed_shape_context;
                self.bracketed_shape_context = true;
                let result = self.parse_shape_dimensions();
                self.bracketed_shape_context = previous;
                let dims = result?;
                TypeExprKind::Named(name, vec![GenericArgExpr::Size(ShapeExpr::Tuple(dims))])
            } else if path.len() == 1
                && matches!(
                    head_kind,
                    Some(
                        BuiltinTypeHead::Primitive(Primitive::Int | Primitive::Float)
                            | BuiltinTypeHead::Signed
                            | BuiltinTypeHead::Unsigned
                    )
                )
                && self.check(&TokenKind::LtAscii)
            {
                let (kind, level, recovered_head) =
                    self.parse_retired_numeric_wrapper(name, &authored_word, head_kind)?;
                form = level;
                head_out = recovered_head;
                kind
            } else if self.eat(&TokenKind::LtAscii) {
                head_out = head_kind;
                self.parse_angle_type_args(name, path, &name_str, head_kind)?
            } else if path.len() == 1 {
                if radix_types::numeric_width::is_standalone_width_name(&name_str) {
                    form = TypeFormLevel::SHORT;
                }
                head_out = head_kind;
                TypeExprKind::Named(name, Vec::new())
            } else {
                TypeExprKind::Qualified(path, Vec::new())
            }
        };
        Ok((kind, form, head_out))
    }

    /// Parse a type head word and its dotted path.
    ///
    /// Returns the final segment as an `Ident`, a nonempty full path, the final segment's
    /// interned spelling, the initially parsed word's authored spelling, and any classified
    /// built-in type head for an unqualified head. Only an unqualified ordinary head is
    /// classified against the reader pack; built-in heads retain their authored identifier.
    /// A qualified namespace prefix retains its binding spelling even when it resembles a
    /// built-in type.
    fn parse_type_head(
        &mut self,
    ) -> Result<(Ident, Vec<Ident>, String, String, Option<BuiltinTypeHead>), ParseError> {
        let mut authored_word = String::new();
        let (name, mut head_kind) = if self.check_keyword_ident(TokenKind::Nulla) {
            // The null type is an ordinary type word. `Nihil` keyword identity
            // instead denotes the null value, so accepting it here would erase
            // the distinction and hide the targeted type-position diagnostic.
            let span = self.peek().span;
            let source = self.current_ident_source();
            self.advance_non_keyword();
            let type_surface = self.null_type_surface();
            return Err(ParseError::from_id(
                DiagnosticId::NullValueInTypePosition,
                ParseErrorKind::TypeInvalid,
                span,
            )
            .with_arg("value", source)
            .with_arg("type", type_surface));
        } else if self.check_keyword_ident(TokenKind::Fiet)
            || self.check_keyword_ident(TokenKind::Fiunt)
        {
            let is_async = self.check_keyword_ident(TokenKind::Fiet);
            let span = self.peek().span;
            self.advance_keyword();
            let kind = if is_async {
                CollectionKind::Promise
            } else {
                CollectionKind::Cursor
            };
            (
                self.keyword_ident(kind.canonical_name(), span),
                Some(BuiltinTypeHead::Collection(kind)),
            )
        } else if self.check_keyword_ident(TokenKind::Flumen) {
            let span = self.peek().span;
            self.advance_keyword();
            (
                self.keyword_ident_id(radix_lexer::KeywordId::Flumen, span),
                None,
            )
        } else if self.check_keyword_ident(TokenKind::Modulus) {
            let span = self.peek().span;
            let source = self.current_ident_source();
            self.advance_keyword();
            if source == radix_lexer::KeywordId::Modulus.canonical_key() {
                self.reject_foreign_type_word(
                    radix_lexer::KeywordId::Modulus.canonical_key(),
                    span,
                );
            }
            (
                self.keyword_ident(&source, span),
                Some(BuiltinTypeHead::IntPolicy(IntPolicy::Wrapping)),
            )
        } else if self.check_keyword_ident(TokenKind::Iuncta) {
            let span = self.peek().span;
            let source = self.current_ident_source();
            self.advance_keyword();
            if source == radix_lexer::KeywordId::Iuncta.canonical_key() {
                self.reject_foreign_type_word(radix_lexer::KeywordId::Iuncta.canonical_key(), span);
            }
            (
                self.keyword_ident(&source, span),
                Some(BuiltinTypeHead::Tuple),
            )
        } else {
            // A token that cannot start a type name is a type-name error, not a
            // missing identifier: a construct retired from type position
            // (`↦ 0 ‥ 10`) names the type slot it left empty.
            if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
                return Err(self.invalid_type_error(DiagnosticId::ExpectedTypeName));
            }
            let ident = self.parse_ident()?;
            self.interner
                .resolve(ident.name)
                .clone_into(&mut authored_word);
            // Retired carrier words remain available in non-type positions and in
            // qualified paths, but no longer introduce generic carrier types.
            if self.check(&TokenKind::LtAscii) {
                if let Some(replacement) = radix_lexer::retired_carrier_type_keyword(&authored_word)
                {
                    return Err(ParseError::from_id(
                        DiagnosticId::CarrierTypeSpellingRetired,
                        ParseErrorKind::TypeInvalid,
                        ident.span,
                    )
                    .with_arg("spelling", &authored_word)
                    .with_arg("replacement", self.keyword_surface(replacement)));
                }
            }
            // Classify a type spelling only for a single-part type. A qualified
            // prefix is an import binding (namespace) and must keep its authored
            // spelling — a binding may coincide with a localized type spelling
            // (e.g. `object`).
            if self.check(&TokenKind::Dot) {
                (ident, None)
            } else {
                self.classify_unqualified_type_head(ident)
            }
        };

        let mut path = vec![name];
        while self.eat(&TokenKind::Dot) {
            head_kind = None;
            path.push(self.parse_ident()?);
        }

        let Some(last) = path.last() else {
            return Err(self.invalid_type_error(DiagnosticId::ExpectedTypeName));
        };
        let name = Ident {
            name: last.name,
            span: last.span,
        };
        let name_str = self.interner.resolve(name.name).to_owned();
        Ok((name, path, name_str, authored_word, head_kind))
    }

    /// Finish an application after its head and opening `<` have been consumed.
    ///
    /// `name_str` is the final head spelling. Special heads build dedicated atomic,
    /// failable-promise, or shaped-container nodes; other heads retain named/qualified
    /// applications. The special-head dispatch uses the final spelling even for paths.
    /// Consumes the closing `>` and returns errors for extra atomic elements, comma-style
    /// promise alternates, missing shapes, or malformed arguments/delimiters.
    fn parse_angle_type_args(
        &mut self,
        name: Ident,
        path: Vec<Ident>,
        name_str: &str,
        head_kind: Option<BuiltinTypeHead>,
    ) -> Result<TypeExprKind, ParseError> {
        let head = if path.len() == 1 {
            head_kind
        } else {
            BuiltinTypeHead::from_canonical_name(name_str)
        };
        match head {
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Atomic)) => {
                let elem = Box::new(self.parse_type()?);
                if self.eat(&TokenKind::Comma) {
                    return Err(ParseError::from_id(
                        DiagnosticId::AtomicSingleElement,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                Ok(TypeExprKind::Atomic(elem))
            }
            Some(BuiltinTypeHead::Collection(CollectionKind::Promise)) => {
                let success = Box::new(self.parse_type()?);
                if self.eat(&TokenKind::ExitArrow) {
                    let alternate = Box::new(self.parse_type()?);
                    self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                    Ok(TypeExprKind::PromiseFailable(success, alternate))
                } else {
                    if self.eat(&TokenKind::Comma) {
                        return Err(ParseError::from_id(
                            DiagnosticId::PromiseAlternateUsesExitArrow,
                            ParseErrorKind::TypeInvalid,
                            self.current_span(),
                        ));
                    }
                    self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                    Ok(TypeExprKind::Named(
                        name,
                        vec![GenericArgExpr::Type(*success)],
                    ))
                }
            }
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Tensor)) => {
                let elem = Box::new(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    return Err(ParseError::from_id(
                        DiagnosticId::TensorShapeAfterElement,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                let shape = self.parse_tensor_shape()?;
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                Ok(TypeExprKind::Tensor(elem, shape))
            }
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Sparse)) => {
                let elem = Box::new(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    return Err(ParseError::from_id(
                        DiagnosticId::SparsaShapeAfterElement,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                let shape = self.parse_shape_expr()?;
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                Ok(TypeExprKind::Sparse(elem, shape))
            }
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Matrix)) => {
                let elem = Box::new(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    return Err(ParseError::from_id(
                        DiagnosticId::MatrixShapeAfterElement,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                let shape = self.parse_shape_expr()?;
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                Ok(TypeExprKind::Matrix(elem, shape))
            }
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Vector)) => {
                let elem = Box::new(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    return Err(ParseError::from_id(
                        DiagnosticId::VectorWidthAfterElement,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                let shape = self.parse_shape_expr()?;
                self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
                Ok(TypeExprKind::Vector(elem, shape))
            }
            _ => self.parse_named_type_params(name, path, head),
        }
    }

    /// Finish a named/qualified application after `<`, consuming the closing `>`.
    ///
    /// A first argument is required except for the separately recognized `ratio<*>`
    /// field-list hole. Per-list label uniqueness is checked for `iuncta` and `ratio`.
    /// The named `iuncta` path also rejects more than 16 arguments; other general arity
    /// and kind constraints remain for analysis. Range recognition precedes ordinary
    /// argument parsing so its endpoints cannot be mistaken for separate type arguments.
    fn parse_named_type_params(
        &mut self,
        name: Ident,
        path: Vec<Ident>,
        head: Option<BuiltinTypeHead>,
    ) -> Result<TypeExprKind, ParseError> {
        // `record<*>` (la `ratio<*>`) is the whole-field-list hole. The `*`
        // is legal only as the sole argument, so anything other than `>`
        // after it is a targeted error rather than a generic one.
        if path.len() == 1 && head == Some(BuiltinTypeHead::Record) && self.check(&TokenKind::Star)
        {
            self.advance();
            if !self.check(&TokenKind::GtAscii) {
                return Err(ParseError::from_id(
                    DiagnosticId::RatioFieldListHoleNotSole,
                    ParseErrorKind::Expected,
                    self.current_span(),
                ));
            }
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
            return Ok(TypeExprKind::FieldListHole);
        }
        if head == Some(BuiltinTypeHead::Collection(CollectionKind::Heap))
            && self.check(&TokenKind::GtAscii)
        {
            return Err(ParseError::from_id(
                DiagnosticId::HeapArity,
                ParseErrorKind::TypeInvalid,
                self.current_span(),
            ));
        }
        let mut params = Vec::new();
        let mut labels = HashSet::new();
        loop {
            let param = if path.len() == 1
                && head == Some(BuiltinTypeHead::Collection(CollectionKind::List))
                && self.looks_like_sized_range_arg()
            {
                // A count range after the `size` marker: `list<T, magnitudo 1…8>`.
                self.advance();
                let mut range = self.parse_range_arg()?;
                range.sized = true;
                GenericArgExpr::Range(range)
            } else if path.len() == 1
                && head == Some(BuiltinTypeHead::Collection(CollectionKind::List))
                && !params.is_empty()
                && self.check(&TokenKind::LBracket)
            {
                // Bracketed list capacity or length range: `list<T, [N]>`,
                // `list<T, [_]>`, `list<T, [lo … hi]>`, `list<T, [lo ‥ hi]>`.
                self.parse_bracketed_list_capacity_arg()?
            } else if path.len() == 1
                && !matches!(head, Some(BuiltinTypeHead::Tuple | BuiltinTypeHead::Record))
                && self.looks_like_range_arg()
            {
                // A range is its own argument slot (`saturating<u32, 0‥W>`):
                // it never reads as a type or a size, so it is unambiguous
                // beside both. Which heads take one is decided at lowering.
                GenericArgExpr::Range(self.parse_range_arg()?)
            } else if head == Some(BuiltinTypeHead::Tuple) {
                GenericArgExpr::Type(self.parse_tuple_type_argument(&mut labels)?)
            } else if path.len() == 1 && head == Some(BuiltinTypeHead::Record) {
                GenericArgExpr::Type(self.parse_record_type_argument(&mut labels)?)
            } else if path.len() == 1
                && head == Some(BuiltinTypeHead::Collection(CollectionKind::Heap))
            {
                self.parse_heap_type_argument()?
            } else if path.len() == 1 && is_bounded_capacity_head(head) {
                // list/queue/stack/text/ascii spell their capacity in
                // the type surface itself, so their arguments keep
                // the explicit `Type` shape (NATURAL interns as a
                // named type) rather than the kinded split.
                self.parse_explicit_type_argument()?
            } else {
                self.parse_type_argument()?
            };
            params.push(param);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_parameters")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        if head == Some(BuiltinTypeHead::Tuple) && params.len() > 16 {
            return Err(ParseError::from_id(
                DiagnosticId::TupleArityExceeded,
                ParseErrorKind::TypeInvalid,
                name.span,
            )
            .with_arg("arity", params.len().to_string()));
        }
        if path.len() == 1 {
            Ok(TypeExprKind::Named(name, params))
        } else {
            Ok(TypeExprKind::Qualified(path, params))
        }
    }

    /// Consume a trailing intersection chain after a core type.
    ///
    /// Leaves `first` unchanged when there is no `∩`. Same-kind nested members are
    /// flattened unless their mode or nullable wrapper must be preserved. The right
    /// member parser includes its own intersection tail, so a chain uses recursive
    /// descent before flattening rather than only this function's loop. Parentheses
    /// are not a grouping production for types. A leading union hole is rejected.
    fn parse_intersection_tail(
        &mut self,
        first: TypeExpr,
        start: Span,
    ) -> Result<TypeExpr, ParseError> {
        if !self.eat(&TokenKind::Cap) {
            return Ok(first);
        }
        if matches!(first.kind, TypeExprKind::UnionHole) {
            return Err(ParseError::from_id(
                DiagnosticId::UnexpectedCapAfterUnionHole,
                ParseErrorKind::TypeInvalid,
                start,
            ));
        }
        let mut members = Vec::new();
        flatten_intersection_member(first, &mut members);
        loop {
            let member = self.parse_union_member()?;
            flatten_intersection_member(member, &mut members);
            if !self.eat(&TokenKind::Cap) {
                break;
            }
        }
        let span = start.merge(self.previous_span());
        Ok(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Intersection(members),
            builtin_head: None,
            span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        })
    }

    /// Whether an argument names `inf` with no nested arguments.
    ///
    /// Accepts either a `Name` carrier or a named `Type`; other type metadata is not
    /// tested. This is a spelling/presentation check, not semantic width resolution.
    fn generic_arg_is_inf_marker(&self, arg: &GenericArgExpr) -> bool {
        let ident = match arg {
            GenericArgExpr::Name(ident) => ident,
            GenericArgExpr::Type(TypeExpr {
                kind: TypeExprKind::Named(ident, nested),
                ..
            }) if nested.is_empty() => ident,
            _ => return false,
        };
        self.interner.resolve(ident.name) == radix_types::NumericWidth::Inf.faber_marker()
    }

    /// Whether an argument names the signed integer marker with no nested arguments.
    fn generic_arg_is_int_marker(&self, arg: &GenericArgExpr) -> bool {
        match arg {
            GenericArgExpr::Type(TypeExpr {
                kind: TypeExprKind::Named(_, nested),
                builtin_head,
                ..
            }) if nested.is_empty() => matches!(
                builtin_head,
                Some(
                    radix_syntax::SyntaxBuiltinTypeHead::Integer
                        | radix_syntax::SyntaxBuiltinTypeHead::Signed
                )
            ),
            GenericArgExpr::Name(ident) => {
                let text = self.interner.resolve(ident.name);
                BuiltinTypeHead::from_canonical_name(text) == Some(BuiltinTypeHead::Signed)
                    || text == "signatus"
                    || text == "signed"
            }
            _ => false,
        }
    }

    /// Consume a trailing union chain after a core type.
    ///
    /// Leaves `first` unchanged without `∪`; otherwise collects members in source
    /// order, flattening same-kind nested AST members that carry no mode or nullable
    /// wrapper. This is AST normalization, not support for parenthesized type grouping.
    /// A standalone union hole cannot be the first or a direct subsequent union member.
    fn parse_union_tail(&mut self, first: TypeExpr, start: Span) -> Result<TypeExpr, ParseError> {
        if !self.eat(&TokenKind::Cup) {
            return Ok(first);
        }
        // A union hole consumes the whole type expression and can never be a
        // binary-cup member. The hole arm rejects a directly-following cup;
        // this guards the `first` slot defensively against future callers.
        if matches!(first.kind, TypeExprKind::UnionHole) {
            return Err(ParseError::from_id(
                DiagnosticId::UnexpectedCupAfterUnionHole,
                ParseErrorKind::TypeInvalid,
                start,
            ));
        }
        let mut members = Vec::new();
        flatten_union_member(first, &mut members);
        loop {
            let member = self.parse_union_member()?;
            if matches!(member.kind, TypeExprKind::UnionHole) {
                return Err(ParseError::from_id(
                    DiagnosticId::UnexpectedCupAfterUnionHole,
                    ParseErrorKind::TypeInvalid,
                    member.span,
                ));
            }
            flatten_union_member(member, &mut members);
            if !self.eat(&TokenKind::Cup) {
                break;
            }
        }
        let span = start.merge(self.previous_span());
        Ok(TypeExpr {
            nullable: false,
            mode: None, // modes belong on members or parenthesized forms (future)
            kind: TypeExprKind::Union(members),
            builtin_head: None,
            span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        })
    }

    /// Parse a function type: `(A, B) → C ⇥ E`.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// func-type := `(` [type (',' type)*] `)` '→' type ['⇥' type]
    /// ```
    ///
    /// Function type syntax is only recognized after an opening parenthesis in a
    /// known type position, avoiding ambiguity with parenthesized expressions. Empty
    /// parameters are allowed, the return type is mandatory, and `err = None` means no
    /// authored alternate exit. Missing arrows, types, or delimiters return errors.
    fn parse_func_type(&mut self) -> Result<FuncTypeExpr, ParseError> {
        self.expect_issue(&TokenKind::LParen, DiagnosticId::FunctionTypeStart)?;

        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            params.push(self.parse_type()?);
            if !self.consume_item_separator(&TokenKind::RParen, "function_type_parameters")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RParen, DiagnosticId::FunctionTypeParametersEnd)?;
        let (is_capturing, is_pure, is_readonly, is_static) =
            self.parse_callable_purity_modifiers(DiagnosticId::ArenaOnFunctionType)?;
        self.expect_issue(&TokenKind::Arrow, DiagnosticId::FunctionTypeReturnArrow)?;

        let ret = Box::new(self.parse_type()?);
        let err = if self.eat(&TokenKind::ExitArrow) {
            Some(Box::new(self.parse_type()?))
        } else {
            None
        };

        Ok(FuncTypeExpr {
            params,
            is_capturing,
            is_pure,
            is_readonly,
            is_static,
            ret,
            err,
        })
    }

    /// Parse a single multi-word extent `words[N]` (`verba[N]`); count bounds (`1..=2047`) are checked at lowering.
    fn parse_param_words(&mut self, head_span: Span) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        if count == 1
            && let Some(word_count) = dims.into_iter().next()
        {
            return Ok(TypeExprKind::ParamWords {
                count: Box::new(word_count),
            });
        }
        Err(ParseError::from_id(
            DiagnosticId::ParamWordsArity,
            ParseErrorKind::TypeInvalid,
            span,
        )
        .with_arg("count", count.to_string()))
    }

    /// Parse a single page-buffer extent `pages[N]` (`paginae[N]`); count bounds (`1..=65535`) are checked at lowering.
    fn parse_param_pages(&mut self, head_span: Span) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        if count == 1
            && let Some(page_count) = dims.into_iter().next()
        {
            return Ok(TypeExprKind::ParamPages {
                count: Box::new(page_count),
            });
        }
        Err(ParseError::from_id(
            DiagnosticId::ParamPagesArity,
            ParseErrorKind::TypeInvalid,
            span,
        )
        .with_arg("count", count.to_string()))
    }

    /// Reject the retired angle-bracket spelling `words<size N>` / `pages<size N>`.
    ///
    /// Consumes the angle-bracketed argument list cleanly, emits
    /// [`DiagnosticId::WordsPagesAngleSyntaxRetired`], and recovers as `ParamWords` /
    /// `ParamPages` when a single extent can be extracted so later phases do not cascade.
    fn parse_retired_words_or_pages_angle(
        &mut self,
        name: Ident,
        authored_word: &str,
        head_kind: Option<BuiltinTypeHead>,
    ) -> Result<(TypeExprKind, TypeFormLevel, Option<BuiltinTypeHead>), ParseError> {
        self.expect_issue(&TokenKind::LtAscii, DiagnosticId::NumericWrapperStart)?;
        let mut args = Vec::new();
        if !self.check(&TokenKind::GtAscii) {
            loop {
                args.push(self.parse_type_argument()?);
                if !self.consume_item_separator(&TokenKind::GtAscii, "type_parameters")? {
                    break;
                }
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        let span = name.span.merge(self.previous_span());

        let is_words = head_kind == Some(BuiltinTypeHead::Words);
        let recovered_shape = match args.as_slice() {
            [GenericArgExpr::Size(shape)] => Some(shape.clone()),
            [GenericArgExpr::Name(ident)] => Some(ShapeExpr::Var(ident.clone())),
            [
                GenericArgExpr::Type(TypeExpr {
                    kind: TypeExprKind::Named(ident, nested),
                    ..
                }),
            ] if nested.is_empty() => Some(ShapeExpr::Var(ident.clone())),
            _ => None,
        };
        let rendered_extent = match recovered_shape.as_ref() {
            Some(ShapeExpr::Literal(n)) => n.to_string(),
            Some(ShapeExpr::Var(ident)) => self.interner.resolve(ident.name).to_owned(),
            Some(ShapeExpr::Lift(extent)) => match &**extent {
                radix_syntax::LiftExtent::Name(ident) => {
                    self.interner.resolve(ident.name).to_owned()
                }
                _ => "N".to_owned(),
            },
            _ => "N".to_owned(),
        };
        let form = format!("{authored_word}<…>");
        let replacement = format!("{authored_word}[{rendered_extent}]");
        self.record_words_pages_retired(span, form, replacement);
        if let Some(shape) = recovered_shape {
            let kind = if is_words {
                TypeExprKind::ParamWords {
                    count: Box::new(shape),
                }
            } else {
                TypeExprKind::ParamPages {
                    count: Box::new(shape),
                }
            };
            let level = if is_words {
                TypeFormLevel::WORDS_LONG
            } else {
                TypeFormLevel::LONG
            };
            Ok((kind, level, head_kind))
        } else {
            Ok((
                TypeExprKind::Named(name, Vec::new()),
                TypeFormLevel::LONG,
                head_kind,
            ))
        }
    }

    /// Parse a single raw-bits width `bits[W]`; width bounds (`1..=64`) are checked at lowering.
    fn parse_param_bits(&mut self, head_span: Span) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        if count == 1
            && let Some(width) = dims.into_iter().next()
        {
            return Ok(TypeExprKind::ParamBits {
                width: Box::new(width),
            });
        }
        Err(ParseError::from_id(
            DiagnosticId::ParamBitsArity,
            ParseErrorKind::TypeInvalid,
            span,
        )
        .with_arg("count", count.to_string()))
    }

    /// Parse a single integer width; validation of its value belongs to lowering.
    fn parse_param_int(
        &mut self,
        head_span: Span,
        signed: bool,
    ) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        if count == 1
            && let Some(width) = dims.into_iter().next()
        {
            return Ok(TypeExprKind::ParamInt {
                signed,
                width: Box::new(width),
            });
        }
        Err(ParseError::from_id(
            DiagnosticId::ParamIntArity,
            ParseErrorKind::TypeInvalid,
            span,
        )
        .with_arg("count", count.to_string()))
    }

    /// Parse a parameterized binary float suffix `[E, M]` or `[S, E, M]` after `float`/`fractus`.
    fn parse_param_float(&mut self, head_span: Span) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        let mut iter = dims.into_iter();
        match (iter.next(), iter.next(), iter.next(), iter.next()) {
            (Some(exp), Some(mant), None, None) => Ok(TypeExprKind::ParamFloat {
                sign: None,
                exp: Box::new(exp),
                mant: Box::new(mant),
            }),
            (Some(sign), Some(exp), Some(mant), None) => Ok(TypeExprKind::ParamFloat {
                sign: Some(Box::new(sign)),
                exp: Box::new(exp),
                mant: Box::new(mant),
            }),
            _ => Err(ParseError::from_id(
                DiagnosticId::ParamFloatArity,
                ParseErrorKind::TypeInvalid,
                span,
            )
            .with_arg("count", count.to_string())),
        }
    }

    /// Parse a parameterized decimal suffix `[S]` or `[W, S]` after `decimal`/`decimalis`.
    fn parse_param_decimal(&mut self, head_span: Span) -> Result<TypeExprKind, ParseError> {
        self.warn_unindented_postfix();
        let dims = self.parse_shape_dimensions()?;
        let span = head_span.merge(self.previous_span());
        let count = dims.len();
        let mut iter = dims.into_iter();
        match (iter.next(), iter.next(), iter.next()) {
            (Some(scale), None, None) => Ok(TypeExprKind::ParamDecimal {
                width: None,
                scale: Box::new(scale),
            }),
            (Some(width), Some(scale), None) => Ok(TypeExprKind::ParamDecimal {
                width: Some(Box::new(width)),
                scale: Box::new(scale),
            }),
            _ => Err(ParseError::from_id(
                DiagnosticId::ParamDecimalArity,
                ParseErrorKind::TypeInvalid,
                span,
            )
            .with_arg("count", count.to_string())),
        }
    }

    /// Expand an already-consumed list-width head into `list` with one bare-width element.
    ///
    /// Reject both `<...>` and bracket suffixes rather than silently ignoring an authored
    /// capacity. Interned synthetic names and the element span use the original head's span.
    fn parse_list_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        let lista = BuiltinTypeHead::Collection(CollectionKind::List);
        self.reject_type_sugar_angle_bracket(lista)?;
        if self.check(&TokenKind::LBracket) {
            return Err(self.invalid_type_error(DiagnosticId::ListSugarBracketForm));
        }
        let elem = self.width_element_type_expr(width, name.span);
        Ok(TypeExprKind::Named(
            self.keyword_ident(lista.canonical_name(), name.span),
            vec![GenericArgExpr::Type(elem)],
        ))
    }

    /// Expand complex width sugar (`cf32`, `cf64`) into `complexus<f32>` / `complexus<f64>`.
    fn parse_complex_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        self.reject_type_sugar_angle_bracket(BuiltinTypeHead::Complex)?;
        if self.check(&TokenKind::LBracket) {
            return Err(self.invalid_type_error(DiagnosticId::ComplexSugarBracketForm));
        }
        let elem = self.width_element_type_expr(width, name.span);
        Ok(TypeExprKind::Named(
            self.keyword_ident(BuiltinTypeHead::Complex.canonical_name(), name.span),
            vec![GenericArgExpr::Type(elem)],
        ))
    }

    /// Expand a tensor-width head, reading a bracketed shape when present.
    ///
    /// Without brackets the shape is `ShapeExpr::Infer`, not an empty tuple. Angle arguments
    /// are rejected because the element width is already encoded in the consumed head.
    fn parse_tensor_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        self.reject_type_sugar_angle_bracket(BuiltinTypeHead::TensorFamily(
            TensorFamilyKind::Tensor,
        ))?;
        let elem = self.width_element_type_expr(width, name.span);
        let shape = if self.check(&TokenKind::LBracket) {
            self.warn_unindented_postfix();
            self.parse_tensor_shape()?
        } else {
            ShapeExpr::Infer
        };
        Ok(TypeExprKind::Tensor(Box::new(elem), shape))
    }

    /// Expand a vector-width head with an optional bracketed shape, otherwise an inferred one.
    ///
    /// Reject angle arguments; shape parsing failures propagate without undoing the head.
    fn parse_vector_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        self.reject_type_sugar_angle_bracket(BuiltinTypeHead::TensorFamily(
            TensorFamilyKind::Vector,
        ))?;
        let elem = self.width_element_type_expr(width, name.span);
        let shape = if self.check(&TokenKind::LBracket) {
            self.warn_unindented_postfix();
            self.parse_shape()?
        } else {
            ShapeExpr::Infer
        };
        Ok(TypeExprKind::Vector(Box::new(elem), shape))
    }

    /// Expand a matrix-width head only when an explicit bracketed shape follows.
    ///
    /// Unlike tensor/vector/sparse sugar, an omitted shape is a named parse error, not Infer.
    /// Rank and extent validity are not checked here; even the bracketed list may be empty.
    fn parse_matrix_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        self.reject_type_sugar_angle_bracket(BuiltinTypeHead::TensorFamily(
            TensorFamilyKind::Matrix,
        ))?;
        if !self.check(&TokenKind::LBracket) {
            return Err(self.invalid_type_error(DiagnosticId::MatrixSugarMissingShape));
        }
        let elem = self.width_element_type_expr(width, name.span);
        self.warn_unindented_postfix();
        let shape = self.parse_shape()?;
        Ok(TypeExprKind::Matrix(Box::new(elem), shape))
    }

    /// Expand a sparse-width head with a bracketed shape or `ShapeExpr::Infer` if omitted.
    ///
    /// Reject angle arguments; do not infer a sparse rank or storage representation here.
    fn parse_sparse_width_sugar(
        &mut self,
        name: &Ident,
        width: &str,
    ) -> Result<TypeExprKind, ParseError> {
        self.reject_type_sugar_angle_bracket(BuiltinTypeHead::TensorFamily(
            TensorFamilyKind::Sparse,
        ))?;
        let elem = self.width_element_type_expr(width, name.span);
        let shape = if self.check(&TokenKind::LBracket) {
            self.warn_unindented_postfix();
            self.parse_shape()?
        } else {
            ShapeExpr::Infer
        };
        Ok(TypeExprKind::Sparse(Box::new(elem), shape))
    }

    /// Reject the retired wrapped numeric spelling `number<W>` / `float<W>`.
    ///
    /// A width marker is its own type (`i32`, `f32`, `d64`, `inf`); the wrapped
    /// form, the marker holes (`number<_>`) and the wrong-family forms
    /// (`number<f32>`) are all retired. The policy words (`saturatus<W>`,
    /// `modulus<W>`, `exactus<W>`) keep their argument and never reach here.
    ///
    /// Once the complete wrapper parses, its migration diagnostic is accumulated rather
    /// than returned as an error. A single recognized standalone marker recovers as that
    /// SHORT named type; all other argument lists recover as the original LONG bare head.
    /// This keeps subsequent diagnostics useful without admitting the retired spelling.
    /// Deduplication compares the full wrapper span and existing argument values. Malformed
    /// arguments or delimiters still return an error before that recovery is constructed.
    fn parse_retired_numeric_wrapper(
        &mut self,
        name: Ident,
        authored_word: &str,
        head_kind: Option<BuiltinTypeHead>,
    ) -> Result<(TypeExprKind, TypeFormLevel, Option<BuiltinTypeHead>), ParseError> {
        self.expect_issue(&TokenKind::LtAscii, DiagnosticId::NumericWrapperStart)?;
        let mut args = Vec::new();
        loop {
            args.push(self.parse_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_parameters")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        let span = name.span.merge(self.previous_span());

        let rendered: Vec<String> = args
            .iter()
            .map(|arg| self.render_wrapper_arg(arg))
            .collect();
        let written = format!("{authored_word}<{}>", rendered.join(", "));
        let marker = match rendered.as_slice() {
            [only] if radix_types::numeric_width::standalone_width_type(only).is_some() => {
                Some(only.clone())
            }
            _ => None,
        };
        let bare = marker.clone().unwrap_or_else(|| authored_word.to_owned());
        let already_reported = self.has_error(span, DiagnosticId::NumericWrapperRetired);
        if !already_reported {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::NumericWrapperRetired,
                    ParseErrorKind::TypeInvalid,
                    span,
                )
                .with_arg("form", written)
                .with_arg("bare", bare),
            );
        }
        Ok(match marker {
            Some(marker) => (
                TypeExprKind::Named(self.keyword_ident(&marker, name.span), Vec::new()),
                TypeFormLevel::SHORT,
                None,
            ),
            None => (
                TypeExprKind::Named(name, Vec::new()),
                TypeFormLevel::LONG,
                head_kind,
            ),
        })
    }

    /// Render a simple wrapper argument from its interned name, or `_` for a type hole.
    ///
    /// Complex arguments become `…`; this is a diagnostic summary, not a source round-trip.
    /// A name may already have been locale-canonicalized by type parsing.
    fn render_wrapper_arg(&self, arg: &GenericArgExpr) -> String {
        match arg {
            GenericArgExpr::Name(ident) => self.interner.resolve(ident.name).to_owned(),
            GenericArgExpr::Type(TypeExpr {
                kind: TypeExprKind::Named(ident, nested),
                ..
            }) if nested.is_empty() => self.interner.resolve(ident.name).to_owned(),
            GenericArgExpr::Type(TypeExpr {
                kind: TypeExprKind::Infer,
                ..
            }) => "_".to_owned(),
            _ => "…".to_owned(),
        }
    }

    /// Reject `<` after a width-sugar head without consuming the bracket.
    ///
    /// List and vector sugar have distinct issue names; other families attach `sugar` to the
    /// shared issue. No following `<` returns success without changing parser state.
    fn reject_type_sugar_angle_bracket(
        &mut self,
        sugar: BuiltinTypeHead,
    ) -> Result<(), ParseError> {
        if self.check(&TokenKind::LtAscii) {
            let id = match sugar {
                BuiltinTypeHead::Collection(CollectionKind::List) => {
                    DiagnosticId::ListSugarAngleBracketForm
                }
                BuiltinTypeHead::TensorFamily(TensorFamilyKind::Vector) => {
                    DiagnosticId::VectorSugarAngleBracketForm
                }
                _ => DiagnosticId::TypeSugarAngleBracketForm,
            };
            let mut err = self.invalid_type_error(id);
            if id == DiagnosticId::TypeSugarAngleBracketForm {
                err = err.with_arg("sugar", sugar.canonical_name());
            }
            return Err(err);
        }
        Ok(())
    }

    /// Build a type-invalid diagnostic at the current token with no cursor or error-list change.
    fn invalid_type_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::TypeInvalid, self.current_span())
    }

    /// Intern a synthetic bare-width element for an already-recognized width-sugar head.
    ///
    /// The caller supplies the valid width marker and source head span. The result is SHORT,
    /// non-nullable, unlabeled, and mode-free, with no type arguments.
    pub(super) fn width_element_type_expr(&mut self, width: &str, span: Span) -> TypeExpr {
        TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(self.keyword_ident(width, span), Vec::new()),
            builtin_head: None,
            span,
            // The element of any width sugar is authored as a bare width.
            form: TypeFormLevel::SHORT,
            iuncta_label: None,
        }
    }

    /// Parse the type-argument list in an `iuncta` construction.
    ///
    /// Construction type arguments use the same labeled-element production as
    /// declaration type positions. Keeping the label set local to the list
    /// preserves the per-tuple uniqueness rule without changing erased type
    /// identity. The construction caller has already consumed `iuncta<`; this helper
    /// requires at least one element and consumes `>`, rejecting trailing commas.
    /// Unlike the named-type argument path, this helper applies no 16-element limit.
    /// Malformed types, missing delimiters, or duplicate labels return errors.
    pub(super) fn finish_tuple_type_args_list(&mut self) -> Result<Vec<TypeExpr>, ParseError> {
        let mut args = Vec::new();
        let mut labels = HashSet::new();
        loop {
            args.push(self.parse_tuple_type_argument(&mut labels)?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        Ok(args)
    }

    /// Parse one `iuncta` element, optionally preceded by its contextual label.
    ///
    /// The label rides `TypeExpr::iuncta_label` so later phases can build a
    /// checker-side table without changing `TypeExprKind` identity. `_` is
    /// deliberately excluded from the label lookahead: an unlabeled element is
    /// represented by absence. `labels` must be the set for this list and this interner;
    /// a new label is inserted before its colon/type are parsed, and is not rolled back
    /// if the element fails. Duplicate labels return a structured expectation error.
    fn parse_tuple_type_argument(
        &mut self,
        labels: &mut HashSet<Symbol>,
    ) -> Result<TypeExpr, ParseError> {
        let is_label = matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && matches!(self.peek_at(1).kind, TokenKind::Colon);
        let iuncta_label = if is_label {
            let label = self.parse_contextual_ident(KeywordOwner::DeclarationName)?;
            if !labels.insert(label.name) {
                return Err(ParseError::from_id(
                    DiagnosticId::DuplicateTupleElementLabel,
                    ParseErrorKind::Expected,
                    label.span,
                )
                .with_arg("label", self.interner.resolve(label.name).to_owned()));
            }
            self.expect_issue(&TokenKind::Colon, DiagnosticId::TupleTypeLabelSeparator)?;
            Some(label)
        } else {
            None
        };
        let mut ty = self.parse_type()?;
        ty.iuncta_label = iuncta_label;
        Ok(ty)
    }

    /// Parse one `ratio` element, which must have its contextual label.
    ///
    /// The label rides the same per-position syntax carrier as `iuncta`, while
    /// the ratio grammar rejects the unlabeled inverse form at parse time. The caller
    /// must share `labels` across this one list, using symbols from this parse's interner.
    /// Insertion precedes type parsing and is not undone on failure. Missing labels,
    /// duplicate labels, misplaced `*`, or invalid element types return errors.
    pub(super) fn parse_record_type_argument(
        &mut self,
        labels: &mut HashSet<Symbol>,
    ) -> Result<TypeExpr, ParseError> {
        // A `*` here followed a labeled argument (`record<g: f32, *>`); the
        // field-list hole is legal only as the sole argument.
        if self.check(&TokenKind::Star) {
            return Err(ParseError::from_id(
                DiagnosticId::RatioFieldListHoleNotSole,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let is_label = matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && matches!(self.peek_at(1).kind, TokenKind::Colon);
        if !is_label {
            return Err(ParseError::from_id(
                DiagnosticId::RatioTypeArgLabelRequired,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }

        let label = self.parse_contextual_ident(KeywordOwner::DeclarationName)?;
        if !labels.insert(label.name) {
            return Err(ParseError::from_id(
                DiagnosticId::DuplicateTupleElementLabel,
                ParseErrorKind::Expected,
                label.span,
            )
            .with_arg("label", self.interner.resolve(label.name).to_owned()));
        }
        self.expect_issue(&TokenKind::Colon, DiagnosticId::RatioTypeLabelSeparator)?;

        let mut ty = self.parse_type()?;
        ty.iuncta_label = Some(label);
        Ok(ty)
    }

    /// Number of tokens the range bound starting `offset` tokens ahead
    /// occupies, or `None` when no bound starts there.
    ///
    /// A bound is a natural literal, `∞`, either one negated, a name, or a name
    /// plus/minus a natural literal (optionally preceded by a `size` lift). Length
    /// counts non-trivia tokens. This read-only prefix check does not require or
    /// validate the range's upper endpoint.
    fn range_bound_len(&self, offset: usize) -> Option<usize> {
        let negative = matches!(self.peek_at(offset).kind, TokenKind::Minus);
        let at = offset + usize::from(negative);
        match &self.peek_at(at).kind {
            TokenKind::Integer(_) => Some(at + 1 - offset),
            TokenKind::FloatText { .. } => Some(at + 1 - offset),
            TokenKind::Infinity => Some(at + 1 - offset),
            TokenKind::Ident(_) if !negative => {
                let name_at = if self.keyword_ident_at(at) == Some(TokenKind::Magnitudo) {
                    if !matches!(self.peek_at(at + 1).kind, TokenKind::Ident(_)) {
                        return None;
                    }
                    at + 1
                } else {
                    at
                };
                let end = name_at + 1;
                if matches!(self.peek_at(end).kind, TokenKind::Plus | TokenKind::Minus)
                    && matches!(self.peek_at(end + 1).kind, TokenKind::Integer(_))
                {
                    Some(end + 2 - offset)
                } else {
                    Some(end - offset)
                }
            }
            _ => None,
        }
    }

    /// Whether the next tokens spell a range argument, `lo‥hi` or `lo…hi`.
    fn looks_like_range_arg(&self) -> bool {
        self.range_bound_len(0).is_some_and(|len| {
            matches!(
                self.peek_at(len).kind,
                TokenKind::DotDot | TokenKind::Ellipsis
            )
        })
    }

    /// Whether the next tokens spell a count range, `size lo‥hi` or
    /// `size lo…hi`: the `size` marker, then a whole range. The marker covers
    /// the range, so a bound after it is a plain bound (`size 1…8`), never a
    /// lifted name.
    fn looks_like_sized_range_arg(&self) -> bool {
        self.keyword_ident_at(0) == Some(TokenKind::Magnitudo)
            && self.range_bound_len(1).is_some_and(|len| {
                matches!(
                    self.peek_at(1 + len).kind,
                    TokenKind::DotDot | TokenKind::Ellipsis
                )
            })
    }

    /// Parse the range argument of a ranged store policy.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// range-argument := range-bound ('‥' | '…') range-bound
    /// range-bound    := optional-minus NATURAL | optional-minus `∞`
    ///                  | optional-size IDENTIFIER [ ('+' | '-') NATURAL ]
    /// ```
    ///
    /// Both ends are always written: `0…` alone is refused by name, and `∞` /
    /// `-∞` write an unbounded endpoint with its authored sign retained. The result is
    /// initially `sized = false`; only the surrounding count-range branch sets it true.
    /// Endpoint order, sign legality for each side, and policy compatibility are deferred.
    /// A missing endpoint or range operator returns a structured parse error.
    fn parse_range_arg(&mut self) -> Result<RangeArgExpr, ParseError> {
        let start = self.current_span();
        let lo = self.parse_range_type_bound()?;
        let kind = if self.eat(&TokenKind::Ellipsis) {
            RangeKind::Inclusive
        } else {
            self.expect_issue(&TokenKind::DotDot, DiagnosticId::RangeOperatorExpected)?;
            RangeKind::Exclusive
        };
        let hi = self.parse_range_type_bound()?;
        Ok(RangeArgExpr {
            lo,
            hi,
            kind,
            sized: false,
            span: start.merge(self.previous_span()),
        })
    }

    /// Consume one literal, infinity marker, name, or name adjusted by an integer literal.
    ///
    /// A minus is legal on literals and infinity, never before a name. Affine name bounds
    /// take one size name plus or minus one natural literal (for example, `A - 1`); this
    /// parser does not admit arbitrary expressions. Name resolution and size-witness checks
    /// are deferred. Missing bounds return `range_bound_required`, possibly after a minus
    /// was consumed.
    fn parse_range_type_bound(&mut self) -> Result<RangeBoundExpr, ParseError> {
        let start = self.current_span();
        let negative = self.eat(&TokenKind::Minus);
        match self.peek().kind.clone() {
            TokenKind::Integer(value) => {
                self.advance();
                let value = i128::from(value);
                Ok(RangeBoundExpr::Literal {
                    value: if negative { -value } else { value },
                    span: start.merge(self.previous_span()),
                })
            }
            TokenKind::Infinity => {
                self.advance();
                Ok(RangeBoundExpr::Unbounded {
                    negative,
                    span: start.merge(self.previous_span()),
                })
            }
            TokenKind::FloatText { value, text } => {
                self.advance();
                let text = if negative {
                    let signed = format!("-{}", self.interner.resolve(text));
                    self.interner.intern(&signed)
                } else {
                    text
                };
                Ok(RangeBoundExpr::Float {
                    value: if negative { -value } else { value },
                    text,
                    span: start.merge(self.previous_span()),
                })
            }
            TokenKind::Ident(_) if !negative => {
                let lifted = self.eat_keyword_ident(TokenKind::Magnitudo);
                let name = self.parse_ident()?;
                let adjustment = match self.peek().kind {
                    TokenKind::Plus => Some(1_i8),
                    TokenKind::Minus => Some(-1_i8),
                    _ => None,
                };
                if let Some(sign) = adjustment
                    && let TokenKind::Integer(value) = self.peek_at(1).kind
                {
                    self.advance();
                    self.advance();
                    let magnitude = i128::from(value);
                    let offset = if sign < 0 { -magnitude } else { magnitude };
                    return Ok(RangeBoundExpr::Affine {
                        name,
                        lifted,
                        offset,
                        span: start.merge(self.previous_span()),
                    });
                }
                Ok(RangeBoundExpr::Name {
                    name,
                    lifted,
                    span: start.merge(self.previous_span()),
                })
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::RangeBoundRequired,
                ParseErrorKind::TypeInvalid,
                self.current_span(),
            )),
        }
    }

    /// Parse one applied argument in generic-head position.
    ///
    /// Natural literals and shape tuples are compile-time size expressions.
    /// Explicit `_` remains a type hole here; a checked magnitudo slot
    /// reclassifies it as an index hole later. Bare names currently remain `Type`
    /// carriers; this entry does not emit `GenericArgExpr::Name`. Names/naturals followed
    /// by `+`, `-`, or `/`, bracket shapes, and explicit size lifts use the shape parser.
    /// Malformed type or size syntax returns an error; no declaration metadata is read.
    pub(super) fn parse_type_argument(&mut self) -> Result<GenericArgExpr, ParseError> {
        if let TokenKind::Integer(value) = self.peek().kind {
            if matches!(
                self.peek_at(1).kind,
                TokenKind::Plus | TokenKind::Minus | TokenKind::Slash
            ) {
                return Ok(GenericArgExpr::Size(self.parse_shape()?));
            }
            self.advance();
            return Ok(GenericArgExpr::Size(ShapeExpr::Literal(value)));
        }
        if self.check(&TokenKind::LBracket) {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Plus | TokenKind::Minus | TokenKind::Slash
            )
        {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if self.check_keyword_ident(TokenKind::Magnitudo) {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if self.starts_via_generic_arg() {
            return self.parse_policy_generic_arg();
        }
        Ok(GenericArgExpr::Type(self.parse_type()?))
    }

    /// Heap capacity uses a size marker, not the bracket form of other containers.
    fn parse_heap_type_argument(&mut self) -> Result<GenericArgExpr, ParseError> {
        if self.check_keyword_ident(TokenKind::Magnitudo) {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if !self.starts_via_generic_arg() {
            return Ok(GenericArgExpr::Type(self.parse_type()?));
        }
        let via = self.current_span();
        self.advance();
        let claim = match self.peek().kind {
            TokenKind::Ident(sym) => self.keyword_claim_id(sym),
            _ => None,
        };
        let direction = match claim {
            Some(radix_lexer::KeywordId::Ascendens) => radix_lexer::KeywordId::Ascendens,
            Some(radix_lexer::KeywordId::Descendens) => radix_lexer::KeywordId::Descendens,
            _ => {
                let span = self.current_span();
                let direction = match self.peek().kind {
                    TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
                    TokenKind::Sigma => "∑".to_owned(),
                    TokenKind::Underscore(_) => "_".to_owned(),
                    _ => format!("{:?}", self.peek().kind),
                };
                return Err(ParseError::from_id(
                    DiagnosticId::HeapDirection,
                    ParseErrorKind::TypeInvalid,
                    span,
                )
                .with_arg("direction", direction));
            }
        };
        let name = self.keyword_ident_id(direction, self.current_span());
        self.advance();
        Ok(GenericArgExpr::Policy {
            span: via.merge(name.span),
            name,
        })
    }

    /// Parse one explicit type argument at a call site or bounded-container
    /// application.
    ///
    /// These positions are unambiguously `typeArguments` in the grammar, so a
    /// bare name stays a `Type` and NATURAL interns as a named type — the
    /// kinded reclassification of generic heads must not swallow either. Arithmetic,
    /// bracket shapes, and explicit size lifts still produce `Size` carriers;
    /// explicit `via <ident>` produces a `Via` carrier. Returns
    /// errors from their grammar or ordinary type parsing; a bare natural's decimal name
    /// is interned into this parser's table rather than interpreted as a semantic type.
    pub(super) fn parse_explicit_type_argument(&mut self) -> Result<GenericArgExpr, ParseError> {
        if let TokenKind::Integer(value) = self.peek().kind {
            if matches!(
                self.peek_at(1).kind,
                TokenKind::Plus | TokenKind::Minus | TokenKind::Slash
            ) {
                return Ok(GenericArgExpr::Size(self.parse_shape()?));
            }
            let span = self.current_span();
            self.advance();
            return Ok(GenericArgExpr::Type(TypeExpr {
                nullable: false,
                mode: None,
                kind: TypeExprKind::Named(self.keyword_ident(&value.to_string(), span), Vec::new()),
                builtin_head: None,
                span,
                form: TypeFormLevel::LONG,
                iuncta_label: None,
            }));
        }
        if self.check(&TokenKind::LBracket) {
            let previous = self.bracketed_shape_context;
            self.bracketed_shape_context = true;
            let result = self.parse_shape();
            self.bracketed_shape_context = previous;
            return Ok(GenericArgExpr::Size(result?));
        }
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Plus | TokenKind::Minus | TokenKind::Slash
            )
        {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if self.check_keyword_ident(TokenKind::Magnitudo) {
            return Ok(GenericArgExpr::Size(self.parse_shape()?));
        }
        if self.starts_via_generic_arg() {
            return self.parse_policy_generic_arg();
        }
        Ok(GenericArgExpr::Type(self.parse_type()?))
    }

    /// Whether the current word opens an explicit `via <ident>` policy generic argument.
    ///
    /// A bare `via` before a delimiter or type operator (`<via>`, `<via, T>`, `<via ∪ A>`)
    /// remains an ordinary type name so contextual `via` stays unreserved.
    fn starts_via_generic_arg(&self) -> bool {
        self.check_keyword_ident(TokenKind::Via)
            && !matches!(
                self.peek_at(1).kind,
                TokenKind::Comma
                    | TokenKind::GtAscii
                    | TokenKind::LtAscii
                    | TokenKind::Dot
                    | TokenKind::Cup
                    | TokenKind::Cap
                    | TokenKind::Arrow
                    | TokenKind::ExitArrow
                    | TokenKind::Question
            )
    }

    /// Consume `via` and one policy identifier or inference hole, keeping the full span
    /// across both tokens.
    fn parse_policy_generic_arg(&mut self) -> Result<GenericArgExpr, ParseError> {
        let via_span = self.current_span();
        self.advance();
        if matches!(self.peek().kind, TokenKind::Underscore(_)) {
            let hole_span = self.current_span();
            self.advance();
            let span = via_span.merge(hole_span);
            return Ok(GenericArgExpr::PolicyInfer { span });
        }
        let name = self.parse_ident()?;
        let span = via_span.merge(name.span);
        Ok(GenericArgExpr::Policy { name, span })
    }

    /// Parse a figura shape with tensor-only length-range slots enabled for its outer tuple.
    fn parse_tensor_shape(&mut self) -> Result<ShapeExpr, ParseError> {
        let previous = self.tensor_shape_range_context;
        self.tensor_shape_range_context = true;
        let previous_bracket = self.bracketed_shape_context;
        self.bracketed_shape_context = true;
        let result = self.parse_shape_expr();
        self.bracketed_shape_context = previous_bracket;
        self.tensor_shape_range_context = previous;
        result
    }

    /// Parse a bracketed capacity or count range for `list<T, [...]>`.
    ///
    /// A single range inside `[...]` lowers as a sized `GenericArgExpr::Range`
    /// (`list<T, [lo … hi]>`, `list<T, [lo ‥ hi]>`); all other bracket payloads
    /// stay `GenericArgExpr::Size(ShapeExpr::Tuple(dims))` so semantic analysis
    /// admits single-dimension capacities (`[N]`, `[_]`, `[N + 1]`) and
    /// diagnoses empty or multi-dimension shapes.
    fn parse_bracketed_list_capacity_arg(&mut self) -> Result<GenericArgExpr, ParseError> {
        let previous = self.tensor_shape_range_context;
        self.tensor_shape_range_context = true;
        let previous_bracket = self.bracketed_shape_context;
        self.bracketed_shape_context = true;
        let result = self.parse_shape_dimensions();
        self.bracketed_shape_context = previous_bracket;
        self.tensor_shape_range_context = previous;
        let mut dims = result?;
        if dims.len() == 1
            && matches!(dims.first(), Some(ShapeExpr::Range(_)))
            && let Some(ShapeExpr::Range(mut range)) = dims.pop()
        {
            range.sized = true;
            return Ok(GenericArgExpr::Range(range));
        }
        Ok(GenericArgExpr::Size(ShapeExpr::Tuple(dims)))
    }

    /// Parse a shape/size expression without evaluating or resolving it.
    ///
    /// `_` is an inference hole; `[]` is an explicit empty dimension tuple, not Infer.
    /// Bracket lists recurse into shape expressions. Arithmetic permits natural/name/
    /// parenthesized left operands, division before addition/subtraction, and literal
    /// natural right operands. An explicit `magnitudo` lift wraps one primary payload;
    /// a bare negative literal is accepted only inside that lift payload.
    ///
    /// # Errors
    ///
    /// Returns structured errors for invalid atoms, nonliteral arithmetic operands,
    /// missing delimiters, or exhausted nested depth. Does not check positive extents,
    /// rank, arithmetic overflow, or division by zero; the syntax is not a checked shape.
    pub(super) fn parse_shape(&mut self) -> Result<ShapeExpr, ParseError> {
        self.parse_shape_expr()
    }

    pub(super) fn parse_shape_expr(&mut self) -> Result<ShapeExpr, ParseError> {
        if self.looks_like_range_arg() {
            return Err(self.invalid_type_error(DiagnosticId::ShapeRangeRequiresTensorShape));
        }
        if self.eat_keyword_ident(TokenKind::Magnitudo) {
            // Spelled lift: `size <primary>` (la `magnitudo <primary>`) in an
            // extent position; the value is checked at that store.
            let previous = self.bracketed_shape_context;
            self.bracketed_shape_context = false;
            let extent = self.parse_shape_lift_extent();
            self.bracketed_shape_context = previous;
            return Ok(ShapeExpr::Lift(Box::new(extent?)));
        }

        if matches!(self.peek().kind, TokenKind::Underscore(_)) {
            self.advance();
            return Ok(ShapeExpr::Infer);
        }

        if self.check(&TokenKind::LBracket) {
            return Ok(ShapeExpr::Tuple(self.parse_shape_dimensions()?));
        }

        self.parse_shape_additive()
    }

    /// Parse the bracketed dimension list `[ figura (, figura)* ]` (empty
    /// allowed); the caller has checked the opening `[`.
    fn parse_shape_dimensions(&mut self) -> Result<Vec<ShapeExpr>, ParseError> {
        self.advance();
        let mut dims = Vec::new();
        if !self.check(&TokenKind::RBracket) {
            loop {
                if self.looks_like_range_arg() {
                    if !self.tensor_shape_range_context {
                        return Err(
                            self.invalid_type_error(DiagnosticId::ShapeRangeRequiresTensorShape)
                        );
                    }
                    let mut range = self.parse_range_arg()?;
                    range.sized = false;
                    dims.push(ShapeExpr::Range(range));
                } else {
                    let span = self.current_span();
                    let previous = self.tensor_shape_range_context;
                    self.tensor_shape_range_context = false;
                    let parsed = self.nested(ParseErrorKind::TypeInvalid, span, |parser| {
                        parser.parse_shape_expr()
                    });
                    self.tensor_shape_range_context = previous;
                    dims.push(parsed?);
                }
                if !self.consume_item_separator(&TokenKind::RBracket, "figura_dimensions")? {
                    break;
                }
            }
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ShapeDimensionsEnd)?;
        Ok(dims)
    }

    /// Fold additions/subtractions left-to-right after parsing the higher-precedence division.
    ///
    /// Literal natural right operands retain `ShapeExpr::Add` / `ShapeExpr::Subtract`;
    /// symbolic right operands (`S + E + M`, `W - S`) produce `AddExpr` / `SubtractExpr`.
    fn parse_shape_additive(&mut self) -> Result<ShapeExpr, ParseError> {
        let mut value = self.parse_shape_product()?;
        loop {
            let add = if self.eat(&TokenKind::Plus) {
                Some(true)
            } else if self.eat(&TokenKind::Minus) {
                Some(false)
            } else {
                None
            };
            let Some(add) = add else {
                break;
            };
            let rhs = self.parse_shape_product()?;
            value = match (add, rhs) {
                (true, ShapeExpr::Literal(amount)) => ShapeExpr::Add(Box::new(value), amount),
                (false, ShapeExpr::Literal(amount)) => ShapeExpr::Subtract(Box::new(value), amount),
                (true, rhs) => ShapeExpr::AddExpr(Box::new(value), Box::new(rhs)),
                (false, rhs) => ShapeExpr::SubtractExpr(Box::new(value), Box::new(rhs)),
            };
        }
        Ok(value)
    }

    /// Fold division chains left-to-right without evaluating them.
    ///
    /// Only literal natural divisors are accepted. Zero is retained for later validation,
    /// not diagnosed or divided by during parsing.
    fn parse_shape_product(&mut self) -> Result<ShapeExpr, ParseError> {
        let mut value = self.parse_shape_atom()?;
        while self.eat(&TokenKind::Slash) {
            let divisor = self.parse_shape_natural_operand()?;
            value = ShapeExpr::Divide(Box::new(value), divisor);
        }
        Ok(value)
    }

    /// Parse the primary payload of a spelled lift: an inference hole, integer
    /// literal (optionally negated), a name, a parenthesized figura term, or a
    /// bracketed shape. A negative payload retains its magnitude and the integer
    /// token's span for later diagnostics rather than computing a negative size here.
    fn parse_shape_lift_extent(&mut self) -> Result<LiftExtent, ParseError> {
        if matches!(self.peek().kind, TokenKind::Underscore(_)) {
            self.advance();
            return Ok(LiftExtent::Infer);
        }
        if self.check(&TokenKind::LBracket) {
            return Ok(LiftExtent::Shape(self.parse_shape_dimensions()?));
        }
        if self.eat(&TokenKind::Minus) {
            let TokenKind::Integer(value) = self.peek().kind else {
                return Err(
                    self.invalid_type_error(DiagnosticId::ShapeArithmeticRequiresNaturalConstant)
                );
            };
            let span = self.current_span();
            self.advance();
            return Ok(LiftExtent::Negative { value, span });
        }
        if let TokenKind::Integer(value) = self.peek().kind {
            self.advance();
            return Ok(LiftExtent::Literal(value));
        }
        if self.eat(&TokenKind::LParen) {
            let span = self.current_span();
            let term = self.nested(ParseErrorKind::TypeInvalid, span, |parser| {
                parser.parse_shape()
            })?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::ShapeParenthesisEnd)?;
            return Ok(LiftExtent::Paren(Box::new(term)));
        }
        let base = self.parse_ident()?;
        if self.eat(&TokenKind::Dot) {
            let member = self.parse_ident()?;
            let span = base.span.merge(member.span);
            let spelling = radix_types::spell_assoc_size(
                self.interner.resolve(base.name),
                self.interner.resolve(member.name),
            );
            let symbol = self.interner.intern_raw(&spelling);
            Ok(LiftExtent::Proj {
                base,
                member,
                span,
                symbol,
            })
        } else {
            Ok(LiftExtent::Name(base))
        }
    }

    /// Parse a natural, a name, or a parenthesized shape term beneath arithmetic.
    ///
    /// Parentheses re-enter `parse_shape` under the shared depth guard. Bare `_` and bracket
    /// shapes are handled by that outer entry; they are not arithmetic atoms here.
    fn parse_shape_atom(&mut self) -> Result<ShapeExpr, ParseError> {
        if self.eat(&TokenKind::LParen) {
            let span = self.current_span();
            let value = self.nested(ParseErrorKind::TypeInvalid, span, |parser| {
                parser.parse_shape()
            })?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::ShapeParenthesisEnd)?;
            return Ok(value);
        }

        if let TokenKind::Integer(value) = self.peek().kind {
            self.advance();
            return Ok(ShapeExpr::Literal(value));
        }

        let base = self.parse_ident()?;
        if self.bracketed_shape_context
            && !self.tensor_shape_range_context
            && self.eat(&TokenKind::Dot)
        {
            if self.check(&TokenKind::Comma) || self.check(&TokenKind::RBracket) {
                self.errors.push(Self::expected_issue_error(
                    DiagnosticId::ExpectedIdentifier,
                    self.current_span(),
                ));
                return Ok(ShapeExpr::Var(base));
            }
            let member = self.parse_ident()?;
            let span = base.span.merge(member.span);
            let spelling = radix_types::spell_assoc_size(
                self.interner.resolve(base.name),
                self.interner.resolve(member.name),
            );
            let symbol = self.interner.intern_raw(&spelling);
            Ok(ShapeExpr::Proj {
                base,
                member,
                span,
                symbol,
            })
        } else {
            Ok(ShapeExpr::Var(base))
        }
    }

    /// Require an integer-token payload for a shape arithmetic right operand.
    ///
    /// Zero is syntactically valid. A non-integer returns the natural-constant issue without
    /// consumption, keeping evaluation and divisor validity separate from grammar.
    fn parse_shape_natural_operand(&mut self) -> Result<u64, ParseError> {
        if let TokenKind::Integer(value) = self.peek().kind {
            self.advance();
            return Ok(value);
        }
        Err(self.invalid_type_error(DiagnosticId::ShapeArithmeticRequiresNaturalConstant))
    }
}

/// Append one union member, recursively splicing only unwrapped same-kind AST children.
fn flatten_union_member(member: TypeExpr, members: &mut Vec<TypeExpr>) {
    flatten_members(member, members, true);
}

/// Append one intersection member without flattening through a union or wrapped node.
fn flatten_intersection_member(member: TypeExpr, members: &mut Vec<TypeExpr>) {
    flatten_members(member, members, false);
}

/// Flatten one nested union or intersection member in place.
///
/// `is_union` selects which associative kind is spliced; the other kind stays
/// an ordinary member because `∪` and `∩` do not flatten through each other. Members
/// retain source order without sorting or deduplication. A nullable flag or mode keeps
/// the entire node intact; otherwise a spliced parent's span/form/label are discarded,
/// while its descendants retain their own metadata. Mutation affects only `members`.
fn flatten_members(member: TypeExpr, members: &mut Vec<TypeExpr>, is_union: bool) {
    if member.nullable || member.mode.is_some() {
        members.push(member);
        return;
    }

    let TypeExpr {
        nullable,
        mode,
        kind,
        builtin_head,
        span,
        form,
        iuncta_label,
    } = member;
    let nested = match kind {
        TypeExprKind::Union(nested) if is_union => nested,
        TypeExprKind::Intersection(nested) if !is_union => nested,
        kind => {
            members.push(TypeExpr {
                nullable,
                mode,
                kind,
                builtin_head,
                span,
                form,
                iuncta_label,
            });
            return;
        }
    };
    for nested_member in nested {
        flatten_members(nested_member, members, is_union);
    }
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;

#[cfg(test)]
#[path = "types_diagnostic_test.rs"]
mod diagnostic_tests;
