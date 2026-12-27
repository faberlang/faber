//! Statement dispatch, declaration syntax, and declaration-adjacent block parsing.
//!
//! These methods extend the shared `Parser`: `lib.rs` calls `parse_stmt` for each file-level
//! statement, and block parsing calls it for nested statements. This module constructs untyped
//! `radix_syntax` declarations, bindings, annotations, and blocks. Control-flow bodies live in
//! `stmt.rs`, expressions in `expr.rs`, binding-independent match patterns in `pattern.rs`, and
//! type syntax in `types.rs`. Collection, name resolution, AST-to-HIR lowering, and typechecking
//! belong to `radix-semantic`; recognizing a type or import here does not resolve it.
//!
//! Input is the parser's EOF-terminated lexer token stream, its matching interner, reader-locale
//! keyword tables, and parse options. Ordinary navigation skips trivia; physical-line decisions
//! inspect raw tokens instead. Methods generally enter at a construct's introducer and consume
//! through its last token, unless a helper explicitly starts after the introducer. Returned
//! symbols require the same interner. Node IDs belong to this parse, spans are source byte ranges,
//! and trivia remains on the syntax carriers that support it; no semantic side tables are built.
//! Statement/member wrappers own annotations and leading trivia, while eligible block/declaration
//! carriers retain trivia before their closing brace.
//!
//! Parsing mutates the cursor, interner, node-ID allocator, contextual flags, and diagnostic list.
//! A returned `ParseError` normally reaches the enclosing recovery loop; some invalid but complete
//! constructs instead append diagnostics and return syntax so following declarations can be read.
//! Thus `Ok` does not certify error-free source. `lib.rs` assembles the final `ParseResult` and
//! checks comment ownership. Ordinary blocks recover without consuming the enclosing `}`. When an
//! inner parse spends a budget, enclosing blocks return partial syntax without requiring `}`. Other
//! member parsers generally propagate errors rather than recovering locally. This module performs
//! no file I/O, import loading, process execution, or diagnostic rendering.
//!
//! Keep statement dispatch aligned with the recovery boundaries in `lib.rs`. Shared separator
//! helpers there enforce delimited item-list rules; declaration bodies and selective imports use
//! their own boundaries where noted below.

#[path = "decl_annotation.rs"]
mod annotation;
mod annotations;
mod bindings;
mod blocks;
mod functions;
#[path = "decl_generic_errors.rs"]
mod generic_errors;
mod imports;
#[path = "decl_space_sum.rs"]
mod space_sum;
#[path = "decl_testsuite.rs"]
mod testsuite;
mod types;

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{
    KeywordOwner, KeywordScope, KeywordSurfaceMode, Span, TokenKind, keyword_allowed_as_ident,
    keyword_spelling_for_token, lookup_foreign_annotation_family_surface,
    lookup_foreign_annotation_field_surface, lookup_foreign_annotation_surface,
    lookup_foreign_annotation_value_surface, lookup_keyword_spec,
};
#[allow(clippy::wildcard_imports)]
use radix_syntax::*;

/// Canonical spelling recognized only to diagnose a removed abstract-class header.
///
/// Kept available to sibling subparsers for the same targeted diagnostic, not as a live keyword.
pub(super) const RETIRED_ABSTRACTUS: &str = "abstractus";
/// Canonical spelling recognized only to diagnose a removed superclass clause.
const RETIRED_SUB: &str = "sub";

/// Recognized braced-import field identities: source, visibility, name, alias, and wildcard alias.
/// This list restricts field identity; it does not impose an order on authored records.
const IMPORT_FIELD_KEYS: &[radix_lexer::KeywordId] = &[
    radix_lexer::KeywordId::Ex,
    radix_lexer::KeywordId::Visibilitas,
    radix_lexer::KeywordId::Nomen,
    radix_lexer::KeywordId::Ut,
    radix_lexer::KeywordId::Omnia,
];

/// Whether an otherwise parsed function or type declaration must be dropped from a block.
///
/// This is not a general placement check for every statement kind. Methods remain legal because
/// `genus` bodies use their own member parser rather than the ordinary block loop.
fn is_top_level_only_declaration(kind: &StmtKind) -> bool {
    matches!(
        kind,
        StmtKind::Func(_)
            | StmtKind::Class(_)
            | StmtKind::Interface(_)
            | StmtKind::TypeAlias(_)
            | StmtKind::Schema(_)
            | StmtKind::Space(_)
            | StmtKind::Enum(_)
            | StmtKind::Union(_)
    )
}

/// Parsed member produced by [`Parser::parse_space_member`].
enum SpaceMemberKind {
    Axis(SpaceAxis),
    Constraint(SpaceConstraint),
    Method(SpaceMethod),
}

// STATEMENT DISPATCH

/// Signature-slot mode used to synthesize a kernel head's structured annotation.
///
/// The default represents an unwritten mode, not a missing semantic analysis result.
#[derive(Default)]
struct ParsedKernelMode {
    /// Selected tier, or `Default` when no tier word was written.
    tier: KernelTier,
    /// Source mode words only; `None` means the entire mode slot was omitted.
    mode_span: Option<Span>,
}

/// Former spellings of the writable-local word, now ordinary identifiers: en
/// `var` and the six translated packs' old `varia` rows.
pub const RETIRED_VAR_WORDS: &[&str] = &["var", "متغير", "चर", "แปร", "biến", "变量", "變值"];

impl Parser {
    /// Dispatch a top-level or nested statement by its leading token.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// statement := declaration | control-flow | transfer | block | expr-stmt
    /// ```
    ///
    /// Enter at a statement boundary, possibly before leading trivia. The returned wrapper owns
    /// its annotations, leading trivia, fresh parse-local ID, and span through the last consumed
    /// token. This dispatcher does not enforce top-level-only placement: the block loop does so.
    /// Keyword claims use the active reader surface, and ambiguous words stay expressions unless
    /// their declaration lookahead succeeds.
    ///
    /// Keep new statement starts aligned with `Parser::is_recovery_boundary` so recovery can resume
    /// there instead of skipping the construct. Annotated statements re-enter this dispatcher after
    /// the annotation stack, with temporary context for bodyless functions and kernel-head trivia.
    ///
    /// # Errors
    ///
    /// Returns a structured syntax error from the selected subparser. It does not synchronize on
    /// failure; the program/block caller owns that boundary. A successful return can still append
    /// diagnostics for retired syntax, invalid annotations, or recovered inner statements.
    pub(super) fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        let saved = self.statement_start;
        self.statement_start = Some(self.current_span());
        let result = self.parse_stmt_inner();
        self.statement_start = saved;
        result
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, ParseError> {
        let mut leading_trivia = self.parse_leading_trivia();
        let start = self.current_span();
        let id = self.next_id();
        // The kernel declaration head synthesizes its nucleum annotation
        // during the dispatch below; the statement carries it where the
        // annotation form's marker rides.
        let mut head_annotation: Option<Annotation> = None;

        let head_assignment = matches!(self.peek().kind, TokenKind::Ident(_))
            && self.peek_at(1).kind == TokenKind::Assign;

        if !head_assignment && let Some(error) = self.retired_async_statement_issue_at_head() {
            return Err(error);
        }

        if !head_assignment
            && matches!(self.peek().kind, TokenKind::Ident(_))
            && let Some(error) = self.wrong_locale_statement_keyword_error()
        {
            // Keep the ordinary identifier syntax for recovery and syntax-only tools.
            // The diagnostic still prevents successful compilation; it never claims
            // the foreign spelling as a keyword on this reader surface.
            self.errors.push(error);
        }

        if let Some(error) = self.foreign_function_declaration_error() {
            return Err(error);
        }

        if let Some(error) = self.record_type_declaration_error() {
            return Err(error);
        }

        let kind = match self.peek().kind {
            TokenKind::LBrace => StmtKind::Block(self.parse_block()?),
            TokenKind::Therefore => return Err(self.therefore_wrong_context_error()),

            // Keyword identity is locale-independent and claimed only in
            // statement-initial position.
            TokenKind::Ident(_) if head_assignment => {
                let ident = self.parse_ident()?;
                let span = ident.span;
                let target = Expr {
                    id: self.next_id(),
                    kind: ExprKind::Ident(ident),
                    span,
                };
                let expr = self.parse_head_identifier_assignment(target, span)?;
                StmtKind::Expr(ExprStmt {
                    expr: Box::new(expr),
                })
            }
            TokenKind::Ident(_) => {
                match self.current_keyword_ident() {
                    None if self.carried_body_depth > 0
                        && matches!(self.peek().kind, TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Siste))
                        && self.carried_stop_ends_statement() =>
                    {
                        self.advance();
                        StmtKind::Stop
                    }
                    // The answer declaration head:
                    // `responsum '<route>' (params) [modifiers] [externa] [posture] [→ T] [⇥ E] [{ … }]`.
                    // Claimed only when a single-quoted ASCII route literal follows on the same
                    // line, so ordinary `answer` bindings and `answer(…)` calls stay expressions.
                    None if self.at_answer_decl_head() => {
                        let bare = !std::mem::take(&mut self.head_under_authored_annotations);
                        let (func, head, head_newline) = self.parse_answer_decl(bare)?;
                        if let Some(newline) = head_newline {
                            leading_trivia.push(newline);
                        }
                        head_annotation = Some(head);
                        StmtKind::Func(func)
                    }
                    Some(TokenKind::Discretio) => self.parse_union_decl()?,
                    Some(TokenKind::Fixum | TokenKind::Varia) => self.parse_var_decl()?,
                    // The retired spelling of the writable local (en `var`, and each
                    // translated pack's former `varia` word): diagnosed, then parsed
                    // as the `mut` declaration it was.
                    None if self.at_retired_var_decl() => self.parse_retired_var_decl()?,
                    // `ref T name ← place`: a read-only-through, re-pointable
                    // local. Claimed only when a type word follows; a lone `ref`
                    // stays an ordinary identifier.
                    Some(TokenKind::De) if self.at_ref_local_decl() => self.parse_ref_decl()?,
                    Some(TokenKind::Magnitudo) => {
                        let suggestion = match self.peek_at(1).kind {
                            TokenKind::Ident(symbol) => {
                                format!("const size {}", self.interner.resolve(symbol))
                            }
                            _ => "const size".to_owned(),
                        };
                        return Err(ParseError::from_id(
                            DiagnosticId::SizeRequiresConst,
                            ParseErrorKind::DeclarationInvalid,
                            start,
                        )
                        .with_arg("suggestion", suggestion));
                    }
                    // `generis` is a genus-member modifier. At statement start the
                    // retired module-level static shape (modifier + type + name)
                    // is diagnosed; any other use stays an ordinary identifier.
                    Some(TokenKind::Generis) if self.at_retired_static_decl() => {
                        self.parse_retired_static_decl()?
                    }
                    Some(TokenKind::Functio) if self.peek_at(1).kind == TokenKind::LParen => {
                        self.parse_expr_stmt()?
                    }
                    Some(TokenKind::Functio) => self.parse_func_decl()?,
                    // The kernel declaration head:
                    // `nucleum name<T>(params) [mode] …`. Claimed only when a
                    // declaration name follows, so an ordinary `kernel(…)` call
                    // or identifier use stays expression material.
                    Some(TokenKind::Nucleum) if self.at_kernel_decl_head() => {
                        // A bare claim (no authored annotations above) folds the
                        // synthetic boundary newline; under a stack the authored
                        // annotation line's own terminator already rides the run.
                        let bare = !std::mem::take(&mut self.head_under_authored_annotations);
                        let (func, head, head_newline) = self.parse_kernel_decl(bare)?;
                        if let Some(newline) = head_newline {
                            leading_trivia.push(newline);
                        }
                        head_annotation = Some(head);
                        StmtKind::Func(func)
                    }
                    Some(TokenKind::Genus) => self.parse_class_decl()?,
                    Some(TokenKind::Implendum) => self.parse_interface_decl()?,
                    Some(TokenKind::Ordo) => self.parse_enum_decl()?,
                    Some(TokenKind::Sit) => self.parse_let_decl()?,
                    Some(TokenKind::Typus) => self.parse_type_alias_decl()?,
                    Some(TokenKind::Schema) => self.parse_schema_decl()?,
                    None if self.at_space_decl_head() => self.parse_space_decl()?,
                    Some(TokenKind::Importa) => self.parse_import_decl()?,
                    Some(TokenKind::Proba) => StmtKind::Test(self.parse_test_case()?),
                    Some(TokenKind::Probandum) => self.parse_describe_decl()?,
                    Some(TokenKind::Custodi) => self.parse_guard_stmt()?,
                    Some(TokenKind::Itera) => self.parse_for_stmt()?,
                    Some(TokenKind::Iace) => self.parse_throw_stmt()?,
                    Some(TokenKind::Mori) => self.parse_panic_stmt()?,
                    Some(TokenKind::Cede) => self.parse_yield_stmt()?,
                    Some(TokenKind::Adfirma) => self.parse_assert_stmt()?,
                    Some(TokenKind::Requirit) => self.parse_require_stmt()?,
                    Some(TokenKind::Reice) => self.parse_reject_stmt()?,
                    // Scribe-family keywords claim statement-initial position only
                    // in `balbus` (1.x) when not immediately followed by `(`.
                    // Hard-removed in `hyginus` (2.0) per ruling prior work (`print(x)`
                    // resolves directly to `norma:console`).
                    Some(
                        TokenKind::Scribe | TokenKind::Nota | TokenKind::Mone | TokenKind::Vide,
                    ) if self.options.edition < radix_diagnostics::Edition::Hyginus
                        && self.peek_at(1).kind != TokenKind::LParen =>
                    {
                        self.parse_output_stmt()?
                    }
                    Some(TokenKind::Incipit) => self.parse_entry_stmt()?,
                    Some(TokenKind::Ex) => self.parse_extract_stmt()?,
                    Some(TokenKind::Discerne) => self.parse_match_stmt()?,
                    Some(TokenKind::Elige) => self.parse_switch_stmt()?,
                    Some(TokenKind::Fac) => self.parse_do_stmt()?,
                    Some(TokenKind::Si) => self.parse_if_stmt()?,
                    Some(TokenKind::Perge) => self.parse_continue_stmt()?,
                    Some(TokenKind::Redde) => self.parse_return_stmt()?,
                    Some(TokenKind::Rumpe) => self.parse_break_stmt()?,
                    Some(TokenKind::Tacet) => self.parse_pass_stmt()?,
                    Some(TokenKind::Ad) if self.at_retired_route_block_stmt() => {
                        self.parse_route_stmt()?
                    }
                    Some(TokenKind::Exspecta) => self.parse_await_discard_stmt(start)?,
                    None if self.at_retired_abstractus_decl() => {
                        return Err(self.inheritance_removed_error(RETIRED_ABSTRACTUS));
                    }
                    None if self.at_retired_cura_stmt() => {
                        return Err(self.allocator_surface_removed_error(super::stmt::RETIRED_CURA));
                    }
                    _ => self.parse_expr_stmt()?,
                }
            }

            TokenKind::At => return self.parse_annotated_stmt(leading_trivia),

            _ => self.parse_expr_stmt()?,
        };

        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(Stmt {
            id,
            kind,
            span,
            annotations: head_annotation.into_iter().collect(),
            leading_trivia,
            trailing_comment,
        })
    }

    /// Recognize a Python-style `def name(params)` statement head.
    ///
    /// `def`, `func`, and `function` are not Faber keywords, so the shape needs
    /// a following name and argument list before it is diagnosed; an ordinary
    /// identifier use stays an expression. The example lives in the pack row.
    fn foreign_function_declaration_error(&self) -> Option<ParseError> {
        let TokenKind::Ident(_) = self.peek().kind else {
            return None;
        };
        let word = self.current_word();
        if !matches!(word.as_str(), "def" | "func" | "function") {
            return None;
        }
        if !matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            || self.peek_at(2).kind != TokenKind::LParen
        {
            return None;
        }
        Some(ParseError::from_id(
            DiagnosticId::ForeignDeclarationHabit,
            ParseErrorKind::DeclarationInvalid,
            self.current_span(),
        ))
    }

    /// Recognize mainstream `record Name { ... }` / `struct Name { ... }` type declarations.
    fn record_type_declaration_error(&self) -> Option<ParseError> {
        let TokenKind::Ident(_) = self.peek().kind else {
            return None;
        };
        let word = self.current_word();
        if !matches!(word.as_str(), "record" | "struct") {
            return None;
        }
        if !matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            || self.peek_at(2).kind != TokenKind::LBrace
        {
            return None;
        }
        Some(ParseError::from_id(
            DiagnosticId::RecordDeclKeywordUseClass,
            ParseErrorKind::DeclarationInvalid,
            self.current_span(),
        ))
    }

    /// Return a PARSE010 diagnostic for an English glued async word at statement head.
    ///
    /// These words were contextual statement introducers, not globally reserved names.
    fn retired_async_statement_issue_at_head(&self) -> Option<ParseError> {
        if !self.english_retired_syntax_hints {
            return None;
        }
        // These words were contextual statement introducers, not globally reserved names.
        // A call such as `return_await()` is ordinary identifier use, not retired syntax.
        if self.peek_at(1).kind == TokenKind::LParen {
            return None;
        }
        let keyword = self.current_word();
        let id = match keyword.as_str() {
            "await_const" => DiagnosticId::AwaitConstRetired,
            "await_var" => DiagnosticId::AwaitVarRetired,
            "return_await" => DiagnosticId::ReturnAwaitRetired,
            "async_main" => DiagnosticId::AsyncMainRetired,
            _ => return None,
        };
        Some(
            ParseError::from_id(id, ParseErrorKind::DeclarationInvalid, self.current_span())
                .with_arg("keyword", keyword),
        )
    }

    /// Build a locale-sealing diagnostic when a foreign keyword occupies statement-head syntax.
    ///
    /// Keywords remain ordinary identifiers outside their grammar positions. This gate therefore
    /// runs only at a statement boundary and requires a following token shape that cannot be a
    /// normal expression using the identifier by itself (a call such as `functio()` remains valid).
    fn wrong_locale_statement_keyword_error(&self) -> Option<ParseError> {
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return None;
        };
        let source = self.interner.resolve(symbol);
        let candidates = self.foreign_keyword_candidates(source);
        if candidates.is_empty() {
            return None;
        }

        let mut matched_expected: Option<String> = None;
        for id in candidates {
            if id == radix_lexer::KeywordId::In {
                continue;
            }
            let spec = radix_lexer::lookup_keyword_spec_by_id(id);
            let Some(identity) = spec.token_kind.as_ref() else {
                continue;
            };
            let KeywordScope::Contextual(owners) = spec.scope else {
                continue;
            };
            let statement_keyword = owners.iter().any(|owner| {
                matches!(
                    owner,
                    KeywordOwner::DeclarationIntroducer
                        | KeywordOwner::ControlFlow
                        | KeywordOwner::StatementIntroducer
                        | KeywordOwner::ScribeStatement
                )
            });
            if !statement_keyword {
                continue;
            }

            let looks_like_statement = if identity == &TokenKind::Functio {
                self.same_line_through(2)
                    && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
                    && self.peek_at(2).kind == TokenKind::LParen
            } else if matches!(
                identity,
                TokenKind::Sit | TokenKind::Varia | TokenKind::Fixum
            ) {
                self.same_line_through(3)
                    && matches!(
                        self.peek_at(1).kind,
                        TokenKind::Ident(_) | TokenKind::Underscore(_)
                    )
                    && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
                    && matches!(
                        self.peek_at(3).kind,
                        TokenKind::Assign
                            | TokenKind::ConversioAssign
                            | TokenKind::ConversioShapedAssign
                            | TokenKind::AwaitAssign
                            | TokenKind::Eq
                    )
            } else {
                // `name { ... }` can be a construction expression, not a keyword head.
                // Leave that ambiguous shape to ordinary name/type resolution.
                // An active infix keyword continues an expression, not an operand.
                self.same_line_through(1)
                    && !self.active_infix_keyword_at(1)
                    && matches!(
                        self.peek_at(1).kind,
                        TokenKind::Ident(_)
                            | TokenKind::Integer(_)
                            | TokenKind::BigInteger(_)
                            | TokenKind::Infinity
                            | TokenKind::FloatText { .. }
                            | TokenKind::String(_)
                            | TokenKind::AsciiString(_)
                            | TokenKind::BacktickString(_)
                            | TokenKind::BytesString(_)
                            | TokenKind::RegexString(_)
                            | TokenKind::Underscore(_)
                    )
            };
            if !looks_like_statement {
                continue;
            }
            let Some(expected) = self.expected_keyword_surface_for_hint(id.canonical_key()) else {
                continue;
            };
            if expected == source {
                continue;
            }
            if let Some(existing) = &matched_expected {
                if existing != &expected {
                    // Ambiguous across multiple distinct active-locale spellings.
                    return None;
                }
            } else {
                matched_expected = Some(expected);
            }
        }

        let expected = matched_expected?;
        Some(
            ParseError::from_id(
                DiagnosticId::WrongLocaleKeyword,
                ParseErrorKind::ExpressionInvalid,
                self.current_span(),
            )
            .with_arg("recovery", "identifier")
            .with_arg("keyword", source)
            .with_arg("expected", expected),
        )
    }

    /// Whether a lookahead token is on the same physical line as the current token.
    fn same_line_through(&self, offset: usize) -> bool {
        let start = self
            .non_trivia_indices
            .partition_point(|&index| index < self.pos);
        let Some(&first) = self.non_trivia_indices.get(start) else {
            return false;
        };
        let Some(&last) = self.non_trivia_indices.get(start + offset) else {
            return false;
        };
        !self.tokens[first..last]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Attach an annotation stack to the following statement, preserving trivia on both sides.
    ///
    /// The caller has already collected trivia before `@`. Temporary flags apply only to the
    /// recursive statement parse and are cleared before propagating its error; otherwise a failed
    /// annotated declaration could make a later function body optional. A synthesized kernel marker
    /// is reconciled here because only this layer can see both the head and authored annotations.
    fn parse_annotated_stmt(&mut self, leading_trivia: Vec<Trivia>) -> Result<Stmt, ParseError> {
        let annotations = self.parse_annotations()?;
        self.nondum_function_pending = (self.check_keyword_ident(TokenKind::Functio)
            || self.at_kernel_decl_head())
            && annotations
                .iter()
                .any(|annotation| self.is_unimplemented_annotation(annotation));
        self.head_under_authored_annotations = true;
        let parsed = self.parse_stmt();
        self.head_under_authored_annotations = false;
        self.nondum_function_pending = false;
        let mut stmt = parsed?;
        if !matches!(stmt.kind, StmtKind::Func(_)) {
            self.check_kernel_tier_target(&annotations);
        }
        // A kernel head under a stack of authored annotations reconciles
        // with them here: both heads on one declaration is refused by name,
        // and the head synthesizes its marker at the front of the stack so
        // both spellings lower to the same annotation sequence.
        let head_annotation = std::mem::take(&mut stmt.annotations);
        stmt.annotations = match head_annotation.into_iter().next() {
            Some(head) => self.merge_head_annotation(annotations, head),
            None => {
                if let StmtKind::Func(func) = &stmt.kind
                    && let Some(kernel_ann) = annotations
                        .iter()
                        .find(|a| matches!(a.kind, AnnotationKind::Kernel(_)))
                {
                    if func.is_arena {
                        self.errors.push(ParseError::from_id(
                            DiagnosticId::ArenaOnKernelDecl,
                            ParseErrorKind::DeclarationInvalid,
                            kernel_ann.span,
                        ));
                    }
                    if self.options.edition >= radix_diagnostics::Edition::Hyginus {
                        self.errors.push(
                            ParseError::from_id(
                                DiagnosticId::KernelAnnotationHeadRetired,
                                ParseErrorKind::AnnotationInvalid,
                                kernel_ann.span,
                            )
                            .with_arg("edition", self.options.edition.name()),
                        );
                    }
                }
                annotations
            }
        };
        let mut combined = leading_trivia;
        combined.append(&mut stmt.leading_trivia);
        stmt.leading_trivia = combined;
        Ok(stmt)
    }
}
