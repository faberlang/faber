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
#[path = "decl_generic_errors.rs"]
mod generic_errors;
#[path = "decl_testsuite.rs"]
mod testsuite;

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

    // VARIABLE DECLARATIONS

    /// Parse `fixum` and `varia` binding declarations.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// var-decl := (`fixum` | `varia`) binding-head initializer?
    /// binding-head := type pattern | array-pattern | object-pattern
    /// initializer := '←' expr | '↤' expr | '↢' expr | '=' expr
    /// ```
    ///
    /// Enter on the declaration word and return a `Var` or `SizeDecl` kind; the caller supplies
    /// the statement wrapper. Simple bindings require a type slot, including `_` for inference.
    /// Destructuring can omit the type because its pattern owns the names and rest element.
    /// The `=` form records a compile-time initializer; semantic analysis evaluates it.
    /// A missing initializer remains `None`, not a synthesized default value.
    ///
    /// `↤` initializers (conversion-directed assignment) are accepted only when
    /// the written type is concrete: the destination type must name a
    /// conversion target before the right side is converted. Inferred-type bindings (`fixum _`,
    /// `sit _`) and untyped destructuring have no concrete destination and are
    /// rejected with a structured diagnostic.
    ///
    /// # Errors
    ///
    /// Returns errors for missing type/name slots, invalid initializers, malformed patterns, and
    /// invalid size declarations. Retired runtime `fixum` forms append diagnostics after consuming
    /// the declaration, as do retired binding-side value markers; `Ok` can therefore be diagnostic-
    /// bearing. The caller owns recovery after a returned error.
    pub(super) fn parse_var_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        let keyword_span = self.current_span();
        let mutability = if self.eat_keyword_ident(TokenKind::Fixum) {
            AstMutability::Immutable
        } else if self.eat_keyword_ident(TokenKind::Varia) {
            AstMutability::Mutable
        } else {
            return Err(self.expected_issue_with_keywords(
                DiagnosticId::ExpectedMutabilityKeyword,
                self.current_span(),
                &[radix_lexer::KeywordId::Fixum, radix_lexer::KeywordId::Varia],
            ));
        };

        if self.check_keyword_ident(TokenKind::Magnitudo) {
            return self.parse_size_decl(mutability, true, keyword);
        }

        let stmt = self.parse_var_decl_rest(mutability, keyword.clone(), true, false)?;
        // A run-time `fixum` of a simple binding is the retired spelling of
        // typed `sit` (`PARSE010 runtime_const_retired`): `fixum` states a
        // compile-time fact and goes with `=`. The declaration is parsed whole
        // so recovery resumes after it. Destructuring is diagnosed separately because its
        // replacement is a binder declaration, not a typed simple binding.
        if mutability == AstMutability::Immutable
            && let StmtKind::Var(decl) = &stmt
            && !decl.compile_time
            && decl.await_form.is_none_or(|form| {
                matches!(form, AwaitBindingForm::Assignment | AwaitBindingForm::Arrow)
            })
            && matches!(
                decl.binding,
                BindingPattern::Ident(_) | BindingPattern::Wildcard(_)
            )
        {
            let name = match &decl.binding {
                BindingPattern::Ident(ident) => self.interner.resolve(ident.name).to_owned(),
                _ => "_".to_owned(),
            };
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RuntimeConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    keyword_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", name),
            );
        } else if mutability == AstMutability::Immutable
            && let StmtKind::Var(decl) = &stmt
            && !decl.compile_time
            && matches!(
                decl.binding,
                BindingPattern::Array { .. } | BindingPattern::Object { .. }
            )
        {
            // A destructuring head is a binder: it takes `sit`/`varia`.
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::BinderConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    keyword_span,
                )
                .with_arg("keyword", keyword),
            );
        }
        Ok(stmt)
    }

    /// Parse the binding tail after the declaration word has already been consumed.
    ///
    /// `allow_compile_time` makes `=` enter the constant-initializer parser, which still rejects
    /// writable bindings. `recover_ascii_eq` consumes a single `=` as a run-time initializer
    /// instead, so a retired typed `var` keeps its binding and the next statement. A real `mut`
    /// binding leaves that flag clear and still reports E0325. `==` stays on the compile-time
    /// path. `sit` leaves that operator unconsumed. `ty == None` denotes untyped
    /// destructuring; `init == None` denotes an omitted initializer. Await arrows preserve their
    /// authored form separately from mutability, while value-side copy/own markers update the
    /// written type mode only when that mode was absent.
    pub(super) fn parse_var_decl_rest(
        &mut self,
        mutability: AstMutability,
        keyword: String,
        allow_compile_time: bool,
        recover_ascii_eq: bool,
    ) -> Result<StmtKind, ParseError> {
        let (mut ty, binding) = self.parse_typed_binding(keyword.clone())?;
        if (mutability == AstMutability::Mutable || allow_compile_time)
            && let BindingPattern::NameHole(span) = &binding
        {
            return Err(Self::name_hole_writable_error(*span, &keyword));
        }

        let mut compile_time = false;
        let (init, await_form) = if self.eat(&TokenKind::Assign) {
            // Reuse await-binding lowering for declarations and destructuring.
            // A spaced `await (promise)` is a prefix; an adjacent `await(...)`
            // remains a call to the identifier, and a newline ends the binding.
            if self.nested_await_refusal().is_some()
                || (self.check_keyword_ident(TokenKind::Exspecta)
                    && self.peek_at(1).kind == TokenKind::LParen
                    && self.peek_at(1).span.start > self.peek().span.end
                    && self.operand_starts_same_line())
            {
                self.advance();
                (
                    Some(Box::new(self.parse_await_promise()?)),
                    Some(AwaitBindingForm::Arrow),
                )
            } else {
                // Value-side marker (`mut T b ← copy a`, `mut T b ← own a`): the
                // marker names what happens to the initializer, and the binding
                // gets the exclusive-value type mode. The binding-side spelling
                // (`mut copy T b ← a`) is retired (PARSE010).
                if let Some(slot) = ty.as_mut().filter(|slot| slot.mode.is_none())
                    && let Some(mode) = self.parse_value_marker(None)
                {
                    slot.mode = Some(mode);
                }
                (Some(Box::new(self.parse_expression()?)), None)
            }
        } else if recover_ascii_eq && self.check(&TokenKind::Eq) && !self.eq_ascii_pair() {
            self.advance();
            (Some(Box::new(self.parse_expression()?)), None)
        } else if allow_compile_time && self.check(&TokenKind::Eq) {
            compile_time = true;
            self.parse_compile_time_initializer(mutability, &binding)?
        } else if !allow_compile_time && self.check(&TokenKind::Eq) && !self.eq_ascii_pair() {
            (Some(Box::new(self.parse_ascii_eq_initializer()?)), None)
        } else if self.check(&TokenKind::ConversioAssign)
            || ((!allow_compile_time || mutability == AstMutability::Mutable)
                && self.check(&TokenKind::ConversioShapedAssign))
        {
            (
                Some(Box::new(self.parse_conversion_assign_initializer(
                    ty.as_ref(),
                    &binding,
                )?)),
                None,
            )
        } else if self.eat(&TokenKind::AwaitAssign) {
            if !matches!(
                binding,
                BindingPattern::Ident(_) | BindingPattern::NameHole(_)
            ) {
                return Err(Self::expected_issue_error(
                    DiagnosticId::AwaitBindingRequiresName,
                    self.previous_span(),
                ));
            }
            (
                Some(Box::new(self.parse_expression()?)),
                Some(AwaitBindingForm::Assignment),
            )
        } else {
            (None, None)
        };

        Ok(StmtKind::Var(VarDecl {
            mutability,
            await_form,
            ty,
            binding,
            init,
            compile_time,
        }))
    }

    /// Whether the `ref` word at statement start opens a local declaration:
    /// a type word follows (`ref Node cur ← head`).
    fn at_ref_local_decl(&self) -> bool {
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_)
        )
    }

    /// Parse `ref T name ← place` as a writable-name binding with a read-only access type.
    ///
    /// Unlike other binding introducers, `ref` stays under the cursor for `parse_type` to consume
    /// as the access mode. A lone name and `←` initializer are required; missing arrows and
    /// non-name patterns return named errors immediately. A value-side copy/own marker appends
    /// `ref_local_value_marker` but the expression is still parsed for recovery. This routine
    /// records syntax only: whether the initializer is a legal place is a semantic check.
    fn parse_ref_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        let keyword_span = self.current_span();
        if self.keyword_ident_at(1) == Some(TokenKind::Magnitudo)
            && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
        {
            return Err(ParseError::from_id(
                DiagnosticId::SizeWitnessRequiresLet,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            ));
        }
        let (ty, binding) = self.parse_typed_binding(keyword.clone())?;
        if !matches!(binding, BindingPattern::Ident(_)) {
            return Err(ParseError::from_id(
                DiagnosticId::RefLocalRequiresName,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword));
        }
        if !self.eat(&TokenKind::Assign) {
            return Err(ParseError::from_id(
                DiagnosticId::RefLocalRequiresInitializer,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword));
        }
        let marker_span = self.current_span();
        let marker = self.current_word();
        if self.parse_value_marker(None).is_some() {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RefLocalValueMarker,
                    ParseErrorKind::DeclarationInvalid,
                    marker_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("marker", marker),
            );
        }
        let init = Box::new(self.parse_expression()?);
        Ok(StmtKind::Var(VarDecl {
            mutability: AstMutability::Mutable,
            await_form: None,
            ty,
            binding,
            init: Some(init),
            compile_time: false,
        }))
    }

    /// Spelling of the identifier word at the cursor (empty for any other
    /// token), as written in the source.
    pub(super) fn current_word(&self) -> String {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        }
    }

    /// Record the retired binding-side marker (`mut copy T b ← a`,
    /// `mut own T b ← a`): `PARSE010 binding_marker_moved_to_value`, args
    /// `keyword` (the declaration word as written), `marker` (the marker word
    /// as written) and `name`.
    ///
    /// The marker goes on the value (`mut T b ← copy a`). The declaration is still
    /// parsed whole so recovery resumes after it. Parameter markers
    /// (`fn f(copy T p)`) are not affected: only the binding position.
    fn record_binding_marker_retired(
        &mut self,
        span: Span,
        keyword: String,
        marker: String,
        binding: &BindingPattern,
    ) {
        let name = match binding {
            BindingPattern::Ident(ident) => self.interner.resolve(ident.name).to_owned(),
            _ => "name".to_owned(),
        };
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::BindingMarkerMovedToValue,
                ParseErrorKind::DeclarationInvalid,
                span,
            )
            .with_arg("keyword", keyword)
            .with_arg("marker", marker)
            .with_arg("name", name),
        );
    }

    /// Parse the optional written type and the binding pattern of a binding
    /// declaration. A retired binding-side `copy`/`own` marker leaves the
    /// declaration parsing whole but is recorded through
    /// `record_binding_marker_retired`. `None` is reserved for bracket/brace destructuring;
    /// `_` instead produces an explicit inferred type. Parsing a lone binding also records its
    /// name for the parser's legacy-null disambiguation, not for semantic name resolution.
    fn parse_typed_binding(
        &mut self,
        keyword: String,
    ) -> Result<(Option<TypeExpr>, BindingPattern), ParseError> {
        let marker_span = self.current_span();
        let marker = self.current_word();
        let ty = if self.check(&TokenKind::LBracket) || self.check(&TokenKind::LBrace) {
            None
        } else {
            let first = self.current_span();
            let ty = self.parse_type_before_name()?;
            // `let x: T` writes the name first. Point at the colon and name the
            // type-before-name form instead of the identifier the pattern wanted.
            if let TypeExprKind::Named(_, args) = &ty.kind
                && args.is_empty()
                && self.check(&TokenKind::Colon)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ForeignDeclarationHabit,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            // A lone word read as a type and followed by an initializer
            // operator was the name: the type slot is missing.
            if let TypeExprKind::Named(ident, args) = &ty.kind
                && args.is_empty()
                && matches!(
                    self.peek().kind,
                    TokenKind::Assign
                        | TokenKind::Eq
                        | TokenKind::ConversioAssign
                        | TokenKind::ConversioShapedAssign
                        | TokenKind::AwaitAssign
                )
            {
                let name = self.interner.resolve(ident.name).to_owned();
                return Err(ParseError::from_id(
                    DiagnosticId::BindingTypeSlotRequired,
                    ParseErrorKind::DeclarationInvalid,
                    first,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", name));
            }
            Some(ty)
        };

        let binding = self.parse_binding_pattern()?;
        if ty
            .as_ref()
            .is_some_and(|slot| matches!(slot.mode, Some(TypeMode::Copy | TypeMode::Own)))
        {
            if self.options.edition >= radix_diagnostics::Edition::Hyginus {
                // Hard-removed in hyginus (2.0) per ruling prior work: drop the 1.x
                // `binding_marker_moved_to_value` recognizer and fail as an ordinary
                // type syntax error.
                return Err(ParseError::from_id(
                    DiagnosticId::ExpectedTypeName,
                    ParseErrorKind::TypeInvalid,
                    marker_span,
                ));
            }
            self.record_binding_marker_retired(marker_span, keyword, marker, &binding);
        }

        Ok((ty, binding))
    }

    /// Parse the `= expr` initializer of a local compile-time constant, entering on `=`.
    ///
    /// `=` states a compile-time fact, so only an immutable named binding may
    /// use it: `varia` is a runtime store and destructuring has no single
    /// constant to name. Both return named errors at `=`; no expression is evaluated here.
    fn parse_compile_time_initializer(
        &mut self,
        mutability: AstMutability,
        binding: &BindingPattern,
    ) -> Result<(Option<Box<Expr>>, Option<AwaitBindingForm>), ParseError> {
        let span = self.current_span();
        if mutability == AstMutability::Mutable {
            return Err(ParseError::from_id(
                DiagnosticId::MutCompileTimeInitializer,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        if !matches!(binding, BindingPattern::Ident(_)) {
            return Err(ParseError::from_id(
                DiagnosticId::CompileTimeRequiresName,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        self.advance();
        Ok((Some(Box::new(self.parse_expression()?)), None))
    }

    /// Whether the current `generis` word opens the retired module-level
    /// static: the next token must begin a type (an identifier or a
    /// parenthesized type). Anything else leaves `generis` an identifier.
    fn at_retired_static_decl(&self) -> bool {
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::LParen
        )
    }

    /// Diagnose the retired module-level static: `PARSE010
    /// static_decl_retired`, args `keyword` (the spelling as written, i.e.
    /// the pack's `generis` row) and `name`.
    ///
    /// The old declaration (the genus static-field production) is parsed
    /// whole so recovery resumes after it, then answered as the constant it
    /// became (`fixum T NAME = e`). The returned tree remains diagnostic-bearing and is not
    /// evidence of successful analysis. An initializer marks the recovery binding as compile-time.
    fn parse_retired_static_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword_span = self.current_span();
        let keyword = match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        };
        // The keyword is consumed here, so the member-level retirement
        // diagnostic does not stack on the module-level one.
        self.advance();
        let mut field = self.parse_field_decl(false)?;
        // The old surface also took `←` here (a named error then); consume the
        // initializer so the whole declaration is skipped, not half of it.
        if field.init.is_none() && self.eat(&TokenKind::Assign) {
            field.init = Some(Box::new(self.parse_expression()?));
        }
        let name = self.interner.resolve(field.name.name).to_owned();
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::StaticDeclRetired,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword)
            .with_arg("name", name),
        );
        let compile_time = field.init.is_some();
        Ok(StmtKind::Var(VarDecl {
            mutability: AstMutability::Immutable,
            await_form: None,
            ty: Some(field.ty),
            binding: BindingPattern::Ident(field.name),
            init: field.init,
            compile_time,
        }))
    }

    /// Synthesize a concrete, identifier-only destination for `↤` or `↞`.
    /// The shared assignment tail preserves the operator and its clauses.
    fn parse_conversion_assign_initializer(
        &mut self,
        ty: Option<&TypeExpr>,
        binding: &BindingPattern,
    ) -> Result<Expr, ParseError> {
        let has_concrete_type = ty.is_some_and(|t| !matches!(t.kind, TypeExprKind::Infer));
        let BindingPattern::Ident(ident) = binding else {
            return Err(self.conversion_assign_requires_concrete_type_error());
        };
        if !has_concrete_type {
            return Err(self.conversion_assign_requires_concrete_type_error());
        }
        // `Ident` is not `Clone`; rebuild the binding name for the target
        // expression from its Copy fields.
        let ident_name = ident.name;
        let ident_span = ident.span;
        let id = self.next_id();
        let target = Expr {
            id,
            kind: ExprKind::Ident(Ident {
                name: ident_name,
                span: ident_span,
            }),
            span: ident_span,
        };
        // A declaration enters the assignment tail without `parse_expression`'s root reset.
        if self.expression_contexts == 0 && self.check(&TokenKind::ConversioShapedAssign) {
            self.folded_operators = 0;
        }
        self.parse_assignment_tail(target, ident_span)
    }

    /// The conversion-assignment destination error shared by declarations whose written type
    /// cannot name a conversion target (inferred types, untyped destructuring, or wildcards).
    fn conversion_assign_requires_concrete_type_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ConversionAssignRequiresConcreteType,
            ParseErrorKind::Unexpected,
            self.current_span(),
        )
    }

    /// Parse `exspecta future` — await-discard.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// exspecta-stmt := `exspecta` expr
    /// ```
    ///
    /// The dispatcher supplies the introducer span while the cursor still points to `exspecta`.
    /// The parser requires an expression, not proof that it is a promise or has a compatible
    /// alternate-exit type; those checks belong to semantic analysis.
    fn parse_await_discard_stmt(
        &mut self,
        start: radix_lexer::Span,
    ) -> Result<StmtKind, ParseError> {
        self.advance();
        let future = Box::new(self.parse_await_promise()?);
        let span = start.merge(self.previous_span());
        Ok(StmtKind::AwaitDiscard(AwaitDiscardStmt { future, span }))
    }

    /// Parse the size-binding tail after the immutable/writable declaration word.
    ///
    /// Requires `magnitudo`, a name, and an initializer. Writable size bindings fail before the
    /// name is read. `allow_static` keeps `=` exclusive to `const size`; the static path checks
    /// the initializer uses ordinary expression parsing and is checked semantically.
    /// A retired run-time `const size` is consumed whole and diagnosed, including its await form.
    fn parse_size_decl(
        &mut self,
        mutability: AstMutability,
        allow_static: bool,
        keyword: String,
    ) -> Result<StmtKind, ParseError> {
        let size_span = self.current_span();
        self.expect_keyword_ident(TokenKind::Magnitudo)?;
        if mutability == AstMutability::Mutable {
            return Err(ParseError::from_id(
                DiagnosticId::SizeIsWriteOnce,
                ParseErrorKind::DeclarationInvalid,
                size_span,
            ));
        }
        let name = if self.check(&TokenKind::Question) && !allow_static {
            let span = self.advance().span;
            Ident {
                name: self.interner.intern("?"),
                span,
            }
        } else {
            self.parse_ident()?
        };
        let is_static = if self.eat(&TokenKind::Eq) {
            if !allow_static {
                return Err(ParseError::from_id(
                    DiagnosticId::SizeStaticRequiresConst,
                    ParseErrorKind::DeclarationInvalid,
                    size_span,
                )
                .with_arg("name", self.interner.resolve(name.name)));
            }
            true
        } else if self.eat(&TokenKind::Assign)
            || (allow_static && self.eat(&TokenKind::AwaitAssign))
        {
            false
        } else if !allow_static {
            return Err(ParseError::from_id(
                DiagnosticId::SizeWitnessRequiresInitializer,
                ParseErrorKind::DeclarationInvalid,
                size_span,
            )
            .with_arg("name", self.interner.resolve(name.name)));
        } else {
            self.expect_issue(&TokenKind::Assign, DiagnosticId::SizeDeclarationAssignment)?;
            false
        };
        let init = Box::new(self.parse_expression()?);
        if allow_static && !is_static {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RuntimeConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    size_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", self.interner.resolve(name.name)),
            );
        }
        Ok(StmtKind::SizeDecl(radix_syntax::SizeDecl {
            name,
            init,
            is_static,
        }))
    }

    /// Whether the cursor (just after `sit`) starts a written type slot
    /// (`T`, or `_` to infer) before the name. A lone name followed by an
    /// initializer operator, a line break or a block end is the type-omitted
    /// form, which does not exist (`binding_type_slot_required`).
    fn at_typed_sit_decl(&self) -> bool {
        if !matches!(self.peek().kind, TokenKind::Ident(_)) {
            return !matches!(self.peek().kind, TokenKind::LBracket | TokenKind::LBrace);
        }
        // A mode word opens a type only when a type word follows it; a
        // binding may still be named like a mode word (`sit copy ← 1`).
        if (self.check_keyword_ident(TokenKind::De)
            || self.check_keyword_ident(TokenKind::Varia)
            || self.check_keyword_ident(TokenKind::Own)
            || self.check_keyword_ident(TokenKind::Copy))
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::LParen
            )
        {
            return true;
        }
        match self.peek_at(1).kind {
            TokenKind::Assign
            | TokenKind::ConversioAssign
            | TokenKind::ConversioShapedAssign
            | TokenKind::AwaitAssign
            | TokenKind::Eq
            | TokenKind::RBrace
            | TokenKind::Eof => false,
            _ => !self.raw_newline_between_words(0, 1),
        }
    }

    /// Whether a raw `Newline` token separates the non-trivia words at
    /// `first` and `second` (lookahead offsets from the cursor).
    pub(super) fn raw_newline_between_words(&self, first: usize, second: usize) -> bool {
        let base = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let (Some(&a), Some(&b)) = (
            self.non_trivia_indices.get(base + first),
            self.non_trivia_indices.get(base + second),
        ) else {
            return true;
        };
        self.tokens[a..b]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Parse `sit` (en `let`) run-time write-once declarations.
    ///
    /// Every declaration writes its type slot: `sit T name ← e`, or `sit _
    /// name ← e` to ask for inference. The type-omitted shorthand (`sit name ←
    /// e`) does not exist: it is `PARSE010 binding_type_slot_required`
    /// (args `keyword`, `name`).
    fn parse_let_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        self.expect_keyword_ident(TokenKind::Sit)?;

        // `let mut T name ← v` pairs two binding introducers. Name the pair at
        // the second word and keep the writable reading, so the rest of the
        // declaration still parses instead of the marker landing on the type.
        if self.check_keyword_ident(TokenKind::Varia) {
            let span = self.current_span();
            let pair = format!("{keyword} {}", self.current_word());
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::CombinedBindingIntroducers,
                    ParseErrorKind::DeclarationInvalid,
                    span,
                )
                .with_arg("keyword", pair)
                .with_arg("writable", self.current_word()),
            );
            self.advance();
            return self.parse_var_decl_rest(AstMutability::Mutable, keyword, false, false);
        }

        // Destructuring head: `sit [a, b] ← e` / `sit { a, b } ← e`.
        if self.check(&TokenKind::LBracket) || self.check(&TokenKind::LBrace) {
            return self.parse_var_decl_rest(AstMutability::Immutable, keyword, false, false);
        }

        // An initialized `let size N ← e` is the run-time size witness form.
        // Static `=` belongs only to `const size`; a deferred let receives a
        // named initializer diagnostic rather than falling through as a type.
        if self.check_keyword_ident(TokenKind::Magnitudo)
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Ident(_) | TokenKind::Question
            )
        {
            return self.parse_size_decl(AstMutability::Immutable, false, keyword);
        }

        if self.at_typed_sit_decl() {
            return self.parse_var_decl_rest(AstMutability::Immutable, keyword, false, false);
        }
        Err(self.type_slot_required_error(keyword))
    }

    /// `PARSE010 binding_type_slot_required`: a declaration word followed
    /// directly by a name and no type slot. The word at the cursor is the
    /// would-be name; `_` is the explicit request to infer.
    fn type_slot_required_error(&self, keyword: String) -> ParseError {
        ParseError::from_id(
            DiagnosticId::BindingTypeSlotRequired,
            ParseErrorKind::DeclarationInvalid,
            self.current_span(),
        )
        .with_arg("keyword", keyword)
        .with_arg("name", self.current_word())
    }

    /// Parse a declaration or loop binding target at the current token.
    ///
    /// Returns a lone contextual binding name, `?` name hole, array pattern, or object pattern;
    /// an empty array/object is preserved as an empty pattern. Array elements may nest arrays,
    /// while object fields retain optional aliases. A rest name, when present, is final and has
    /// no following comma. `_` is refused as a lone binding or an array-pattern element: it
    /// fills a type slot, never a name slot (operator ruling 2026-11-02); `?` takes its place.
    /// This is distinct from the match-pattern grammar in `pattern.rs`, where `case _` stays
    /// the catch-all. Only the lone-name path calls `note_value_binding`
    /// for legacy-null disambiguation.
    ///
    /// # Errors
    ///
    /// Returns identifier, delimiter, separator, rest-placement, or nesting-budget errors. The
    /// caller must recover; this helper neither synchronizes nor resolves the bound names.
    pub(super) fn parse_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        if let TokenKind::LBracket = self.peek().kind {
            return self.parse_array_binding_pattern();
        }

        if let TokenKind::LBrace = self.peek().kind {
            return self.parse_object_binding_pattern();
        }

        if matches!(self.peek().kind, TokenKind::Question) {
            let span = self.advance().span;
            return Ok(BindingPattern::NameHole(span));
        }

        if let TokenKind::Underscore(_) = self.peek().kind {
            let span = self.peek().span;
            self.advance();
            return Err(Self::underscore_name_slot_error(span));
        }

        let ident = self.parse_contextual_ident(KeywordOwner::BindingTarget)?;
        self.note_value_binding(&ident);
        Ok(BindingPattern::Ident(ident))
    }

    /// Parse an array binding, charging the nesting budget when an element is another array.
    ///
    /// The outer entry is uncharged here; recursive elements bypass the expression parser and
    /// therefore need their own guard. `is_rest == None` means no remainder binding was written.
    fn parse_array_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        let start = self.current_span();
        self.expect_issue(&TokenKind::LBracket, DiagnosticId::ArrayBindingPatternStart)?;

        let mut elements = Vec::new();
        let mut rest = None;

        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Ceteri) {
                rest = Some(self.parse_ident()?);
                if self.check(&TokenKind::Comma) {
                    return Err(self.rest_item_comma_error("array_binding_pattern"));
                }
                break;
            }

            let element = if matches!(self.peek().kind, TokenKind::Question) {
                BindingPattern::NameHole(self.advance().span)
            } else if let TokenKind::Underscore(_) = self.peek().kind {
                let span = self.peek().span;
                self.advance();
                return Err(Self::underscore_name_slot_error(span));
            } else if let TokenKind::LBracket = self.peek().kind {
                // A nested pattern nests one `array_binding_pattern` level and
                // never re-enters the expression grammar, so the depth budget is
                // charged at this recursion.
                let span = self.current_span();
                self.nested(ParseErrorKind::StatementInvalid, span, |parser| {
                    parser.parse_array_binding_pattern()
                })?
            } else {
                BindingPattern::Ident(self.parse_ident()?)
            };

            elements.push(element);

            if !self.consume_item_separator(&TokenKind::RBracket, "array_binding_pattern")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ArrayBindingPatternEnd)?;
        let span = start.merge(self.previous_span());
        Ok(BindingPattern::Array {
            elements,
            is_rest: rest,
            span,
        })
    }

    /// Parse flat named object fields with optional `ut` aliases and a final remainder binding.
    ///
    /// No recursive field patterns are parsed. An absent alias binds the field's own name; an
    /// absent rest name means remaining fields are not bound by this syntax node.
    fn parse_object_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        let start = self.current_span();
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::ObjectBindingPatternStart)?;

        let mut fields = Vec::new();
        let mut rest = None;

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Ceteri) {
                rest = Some(self.parse_ident()?);
                if self.check(&TokenKind::Comma) {
                    return Err(self.rest_item_comma_error("object_binding_pattern"));
                }
                break;
            }

            let name = self.parse_ident()?;
            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                Some(self.parse_ident()?)
            } else {
                None
            };
            fields.push(ExtractField { name, alias });

            if !self.consume_item_separator(&TokenKind::RBrace, "object_binding_pattern")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ObjectBindingPatternEnd)?;
        let span = start.merge(self.previous_span());
        Ok(BindingPattern::Object {
            fields,
            is_rest: rest,
            span,
        })
    }

    /// `PARSE010 name_hole_writable_refused`: `?` binds nothing, so a writable
    /// (`mut`) or compile-time (`const`) binding has nothing to write or fold.
    pub(super) fn name_hole_writable_error(span: Span, keyword: &str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::NameHoleWritableRefused,
            ParseErrorKind::DeclarationInvalid,
            span,
        )
        .with_arg("keyword", keyword)
    }

    /// `PARSE010 underscore_name_slot_retired`: `_` is the type hole and never
    /// stands in for a name (operator ruling 2026-11-02). A positional name
    /// slot that binds nothing takes `?` instead.
    fn underscore_name_slot_error(span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::UnderscoreNameSlotRetired,
            ParseErrorKind::DeclarationInvalid,
            span,
        )
    }

    /// Diagnose a comma after a rest element: the rest element is always last,
    /// so a following `ceteri` is a duplicate and anything else is a trailing
    /// comma. `position` names the enclosing list for the trailing-comma
    /// diagnostic.
    fn rest_item_comma_error(&mut self, position: &'static str) -> ParseError {
        let comma_span = self.current_span();
        self.advance();
        if self.check_keyword_ident(TokenKind::Ceteri) {
            return ParseError::from_id(
                DiagnosticId::DuplicateRestPattern,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("keyword", "ceteri");
        }
        ParseError::from_id(
            DiagnosticId::ItemListTrailingComma,
            ParseErrorKind::Expected,
            comma_span,
        )
        .with_arg("family", "item_list")
        .with_arg("position", position)
    }

    // FUNCTION DECLARATIONS

    /// Parse a `functio` head and its shared signature/body tail.
    ///
    /// Consumes the pending `@ nondum` flag before descending into the body, so it cannot make an
    /// inner function body optional. Generic parameters precede the value-parameter parentheses.
    ///
    /// A top-level function or a genus method annotated `@ nondum` may omit the
    /// block: it is present in the interface but unavailable, and any use is
    /// refused by semantic analysis. Library analysis
    /// (`allow_bodyless_functions`) keeps accepting signature-only binding
    /// declarations.
    fn parse_func_decl(&mut self) -> Result<StmtKind, ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        self.expect_keyword_ident(TokenKind::Functio)?;

        let (decl, _) = self.parse_func_decl_after_head(nondum_declared, false)?;
        Ok(StmtKind::Func(decl))
    }

    /// Parse a kernel head into a function, its semantic marker, and optional boundary trivia.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// kernel-decl := `nucleum` ident generic-params? `(` params `)`
    ///                func-modifier* kernel-mode? posture? return-clause?
    ///                alternate-exit-clause? block
    /// kernel-mode := `laxus` | `intutus`
    /// ```
    ///
    /// The head claims the reader pack's `nucleum` row (`kernel` in English). It produces the same
    /// function/annotation semantics as the `@ nucleum` form. `kernel_head` separately records the
    /// authored head for presentation; the caller attaches the synthesized annotation to the
    /// enclosing statement or class member, not to `FuncDecl::annotations`.
    ///
    /// A bare head (`bare_head`, no authored annotations above it) also
    /// returns the synthetic boundary newline the annotation path folds into
    /// its statement trivia (the annotation line's own terminator, attached
    /// ahead of the declaration). The Faber emitter strips one trailing boundary terminator when
    /// emitting annotations, so a head must supply the annotation-equivalent trivia shape rather
    /// than let that strip consume an authored newline. A head under an annotation stack or in a
    /// genus member returns `None`: the annotation form records no extra terminator there either.
    fn parse_kernel_decl(
        &mut self,
        bare_head: bool,
    ) -> Result<(FuncDecl, Annotation, Option<Trivia>), ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        let head_span = self.current_span();
        self.expect_keyword_ident(TokenKind::Nucleum)?;

        let (decl, mode) = self.parse_func_decl_after_head(nondum_declared, true)?;
        // The synthesized marker covers the head word and, when written, the
        // mode words — the same span shape `@ nucleum laxus` owns.
        let span = mode
            .mode_span
            .map_or(head_span, |mode_span| head_span.merge(mode_span));
        let annotation = Annotation {
            kind: AnnotationKind::Kernel(KernelAnnotation {
                tier: mode.tier,
                braced: false,
            }),
            span,
        };
        let head_newline = bare_head.then_some(Trivia::Newline(Newline { span: head_span }));
        Ok((decl, annotation, head_newline))
    }

    /// Parse the declaration body shared by both heads (`functio` and the
    /// kernel head): name, generic parameters, parameter list, modifiers,
    /// [kernel mode], posture, return clause, alternate exit, block.
    ///
    /// `kernel_head` selects the kernel mode slot between the modifier run and
    /// the posture; the parsed mode is returned so the head can synthesize the
    /// nucleum annotation. A `functio` head leaves the slot unparsed and gets
    /// the default (default tier, no written words) back, unused
    /// by its caller. Missing return/alternate annotations remain `None`; they are not synthesized
    /// `vacuum` types. `body == None` requires the bodyless option or `nondum_declared`.
    /// Function-owned annotations/trivia start empty because enclosing wrappers own them here.
    /// Signature syntax errors and a disallowed missing body propagate to the enclosing parser;
    /// a body can also return successfully with diagnostics from block recovery.
    fn parse_func_decl_after_head(
        &mut self,
        nondum_declared: bool,
        kernel_head: bool,
    ) -> Result<(FuncDecl, ParsedKernelMode), ParseError> {
        let mut added = Vec::new();
        let result = self.parse_func_decl_scoped(nondum_declared, kernel_head, &mut added);
        for name in added {
            self.declared_type_names.remove(&name);
        }
        result
    }

    fn parse_func_decl_scoped(
        &mut self,
        nondum_declared: bool,
        kernel_head: bool,
        added: &mut Vec<String>,
    ) -> Result<(FuncDecl, ParsedKernelMode), ParseError> {
        let name = self.parse_function_name()?;
        let type_params = self.parse_generic_params_scoped(added)?;
        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params = self.parse_param_list()?;
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;

        let arena_rejection = kernel_head.then_some(DiagnosticId::ArenaOnKernelDecl);
        let (modifiers, is_arena) = self.parse_func_modifiers(arena_rejection)?;

        let kernel_mode = if kernel_head {
            self.parse_kernel_mode()?
        } else {
            ParsedKernelMode::default()
        };

        let posture = self.parse_callable_posture()?;

        let ret = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let err = if self.eat(&TokenKind::ExitArrow) {
            Some(self.parse_type()?)
        } else {
            None
        };

        let body = if self.check(&TokenKind::LBrace) || self.check(&TokenKind::Therefore) {
            Some(self.parse_reduce_body()?)
        } else if self.check_keyword_ident(TokenKind::Ergo) {
            let start = self.current_span();
            self.advance();
            let stmt = self.parse_stmt()?;
            let span = start.merge(stmt.span);
            Some(BlockStmt {
                statements: vec![stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span,
            })
        } else if self.options.allow_bodyless_functions || nondum_declared {
            None
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::FunctionBodyAbsent,
                ParseErrorKind::FunctionBodyAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }"));
        };

        Ok((
            FuncDecl {
                name,
                type_params,
                params,
                modifiers,
                posture,
                ret,
                err,
                body,
                annotations: Vec::new(),
                leading_trivia: Vec::new(),
                kernel_head,
                is_arena,
            },
            kernel_mode,
        ))
    }

    /// Parse the optional mode in a kernel head, preserving whether any mode words were written.
    ///
    /// `fragment` remains a recognized keyword only to produce the migration diagnostic.
    /// A second tier word (`duplicate_nucleum_tier`) and a non-tier word
    /// (`unknown_nucleum_tier`) are refused by name.
    fn parse_kernel_mode(&mut self) -> Result<ParsedKernelMode, ParseError> {
        let start = self.current_span();
        if self.check_keyword_ident(TokenKind::Fragment) {
            return Err(self.retired_kernel_fragment_error(start));
        }
        let tier = self.parse_kernel_mode_tier()?;
        let mode_span = (tier != KernelTier::Default).then(|| start.merge(self.previous_span()));
        Ok(ParsedKernelMode { tier, mode_span })
    }

    /// Parse tier words in a kernel head; callable-posture words end the mode slot.
    fn parse_kernel_mode_tier(&mut self) -> Result<KernelTier, ParseError> {
        let mut tier = KernelTier::Default;
        let mut written = false;
        while let TokenKind::Ident(symbol) = self.peek().kind {
            let next = match self.current_keyword_ident() {
                Some(TokenKind::Laxus) => KernelTier::Relaxed,
                Some(TokenKind::Intutus) => KernelTier::Unsafe,
                Some(TokenKind::Fragment) => {
                    return Err(self.retired_kernel_fragment_error(self.current_span()));
                }
                Some(TokenKind::Fiet | TokenKind::Fiunt | TokenKind::Flumen) => break,
                _ => {
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnknownKernelTier)
                        .with_arg("name", self.interner.resolve(symbol).to_owned()));
                }
            };
            if written {
                return Err(self.invalid_annotation_error(DiagnosticId::DuplicateKernelTier));
            }
            self.advance();
            tier = next;
            written = true;
        }
        Ok(tier)
    }

    /// Whether the current `nucleum` word is claimed as a kernel declaration
    /// head: a declaration-name shape must follow, so an ordinary identifier
    /// use, a `kernel(…)` call, or a member access stays expression material.
    fn at_kernel_decl_head(&self) -> bool {
        if self.current_keyword_ident() != Some(TokenKind::Nucleum) {
            return false;
        }
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::Tag
        )
    }

    /// Parse a top-level `answer '<route>' (...)` declaration head into a function,
    /// its synthesized `Route` annotation, and optional boundary trivia.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// answer-decl := `responsum` asciiLiteral `(` params `)`
    ///                func-modifier* (`externa`? posture? return-clause?
    ///                alternate-exit-clause? | posture? return-clause?
    ///                alternate-exit-clause? block)
    /// ```
    ///
    /// A Faber-served `answer` declaration requires a body; a host-answered
    /// `answer ... external` declaration forbids a body (`E1958 AnswerExternalHasBody`).
    fn parse_answer_decl(
        &mut self,
        bare_head: bool,
    ) -> Result<(FuncDecl, Annotation, Option<Trivia>), ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        let head_span = self.current_span();
        self.advance(); // consume `responsum` / `answer`

        let TokenKind::AsciiString(route) = self.peek().kind else {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRoute));
        };
        let route_span = self.current_span();
        self.advance();

        let ordinal = self.next_answer_decl_ordinal;
        self.next_answer_decl_ordinal = ordinal.saturating_add(1);
        let synth_name = self.interner.intern(&format!("__answer_{ordinal}"));
        let name = Ident {
            name: synth_name,
            span: route_span,
        };

        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params = self.parse_param_list()?;
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;

        let (modifiers, _is_arena) =
            self.parse_func_modifiers(Some(DiagnosticId::ArenaOnAnswerDecl))?;
        let external_span = if self.eat_identifier_text(radix_lexer::KeywordId::Externa) {
            Some(self.previous_span())
        } else {
            None
        };
        let external = external_span.is_some();

        let posture = self.parse_callable_posture()?;

        let ret = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let err = if self.eat(&TokenKind::ExitArrow) {
            Some(self.parse_type()?)
        } else {
            None
        };

        let body = if self.check(&TokenKind::LBrace)
            || self.check(&TokenKind::Therefore)
            || self.check_keyword_ident(TokenKind::Ergo)
        {
            if external {
                return Err(ParseError::from_id(
                    DiagnosticId::AnswerExternalHasBody,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            if self.check(&TokenKind::LBrace) || self.check(&TokenKind::Therefore) {
                Some(self.parse_reduce_body()?)
            } else {
                let start = self.current_span();
                self.advance();
                let stmt = self.parse_stmt()?;
                let span = start.merge(stmt.span);
                Some(BlockStmt {
                    statements: vec![stmt],
                    end_trivia: Vec::new(),
                    opener_comment: None,
                    span,
                })
            }
        } else if external || self.options.allow_bodyless_functions || nondum_declared {
            None
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::FunctionBodyAbsent,
                ParseErrorKind::FunctionBodyAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }"));
        };

        let span =
            external_span.map_or_else(|| head_span.merge(route_span), |ext| head_span.merge(ext));
        let annotation = Annotation {
            kind: AnnotationKind::Route(RouteAnnotation {
                route,
                route_span,
                head_form: true,
                external,
            }),
            span,
        };
        let func = FuncDecl {
            name,
            type_params: Vec::new(),
            params,
            modifiers,
            posture,
            ret,
            err,
            body,
            annotations: Vec::new(),
            leading_trivia: Vec::new(),
            kernel_head: false,
            is_arena: false,
        };
        let head_newline = bare_head.then_some(Trivia::Newline(Newline { span: head_span }));
        Ok((func, annotation, head_newline))
    }

    /// Whether the current `responsum` word is claimed as an answer declaration
    /// head: a single-quoted ASCII route literal must immediately follow on the
    /// same physical line, so ordinary `answer` bindings and calls stay
    /// expression material.
    fn at_answer_decl_head(&self) -> bool {
        self.at_answer_decl_head_at(0)
    }

    fn at_answer_decl_head_at(&self, offset: usize) -> bool {
        let TokenKind::Ident(sym) = self.peek_at(offset).kind else {
            return false;
        };
        if self.keyword_claim_id(sym) != Some(radix_lexer::KeywordId::Responsum) {
            return false;
        }
        matches!(self.peek_at(offset + 1).kind, TokenKind::AsciiString(_))
            && !self.raw_newline_between_words(offset, offset + 1)
    }

    /// Fold a declaration head's synthesized marker (`kernel` or `answer`) into
    /// the same declaration's authored annotation stack.
    fn merge_head_annotation(
        &mut self,
        mut annotations: Vec<Annotation>,
        head: Annotation,
    ) -> Vec<Annotation> {
        if matches!(head.kind, AnnotationKind::Kernel(_))
            && annotations
                .iter()
                .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)))
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::KernelDoubleHead,
                ParseErrorKind::AnnotationInvalid,
                head.span,
            ));
        }
        annotations.insert(0, head);
        annotations
    }

    /// Fold a kernel head's synthesized marker into the same declaration's authored stack.
    ///
    /// Both heads on one declaration are refused by name — no silent merge.
    /// The synthesized marker
    /// takes the front of the stack, the canonical position the annotation
    /// form writes it in, so both spellings lower to one annotation sequence. Conflicts append
    /// diagnostics but still return the combined stack; callers must not treat that as validation.
    fn merge_kernel_head_annotation(
        &mut self,
        mut annotations: Vec<Annotation>,
        head: Annotation,
    ) -> Vec<Annotation> {
        if annotations
            .iter()
            .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)))
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::KernelDoubleHead,
                ParseErrorKind::AnnotationInvalid,
                head.span,
            ));
        }
        annotations.insert(0, head);
        annotations
    }

    /// Whether `annotation` is the `@ nondum` availability marker, in either
    /// its sugar (`@ nondum [target] ["reason"]`) or braced spelling.
    fn is_unimplemented_annotation(&self, annotation: &Annotation) -> bool {
        match &annotation.kind {
            AnnotationKind::Statement(stmt) => {
                radix_syntax::nondum_from_stmt(stmt, &self.interner).is_some()
            }
            AnnotationKind::Braced(braced) => {
                radix_syntax::braced_nondum_view(braced, &self.interner).is_some()
            }
            _ => false,
        }
    }

    /// Parse the optional callable-posture words after modifiers.
    ///
    /// Bare signatures remain synchronous finite. The morphology words are
    /// contextual identifiers, so they are consumed only in this signature slot.
    /// `flumen` denotes the asynchronous stream posture.
    fn parse_callable_posture(&mut self) -> Result<CallablePosture, ParseError> {
        if self.english_retired_syntax_hints && self.current_word() == "async_generator" {
            return Err(ParseError::from_id(
                DiagnosticId::AsyncGeneratorRetired,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            )
            .with_arg("keyword", "async_generator"));
        }
        let posture_word = self.current_ident_source();
        if self.eat_identifier_text(radix_lexer::KeywordId::Fiet) {
            if self.check_keyword_ident(TokenKind::Fiunt) {
                let keyword = format!("{} {}", posture_word, self.current_ident_source());
                return Err(ParseError::from_id(
                    DiagnosticId::AsyncGeneratorRetired,
                    ParseErrorKind::DeclarationInvalid,
                    self.previous_span().merge(self.current_span()),
                )
                .with_arg("keyword", keyword));
            }
            Ok(CallablePosture::AsyncFinite)
        } else if self.eat_identifier_text(radix_lexer::KeywordId::Fiunt) {
            if self.check_keyword_ident(TokenKind::Fiet) {
                return Err(ParseError::from_id(
                    DiagnosticId::CallablePostureOrderReversed,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            Ok(CallablePosture::SyncStream)
        } else if self.eat_identifier_text(radix_lexer::KeywordId::Flumen) {
            Ok(CallablePosture::AsyncStream)
        } else {
            Ok(CallablePosture::SyncFinite)
        }
    }

    /// Parse value parameters inside `(...)`.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// param-list := (regular-param (',' regular-param)*)?
    /// regular-param := `ceteri`? axis-marker? type ident (`ut` ident)? (`vel` expr)?
    /// ```
    ///
    /// Enter after `(` and leave `)` unconsumed. An empty vector denotes no value parameters;
    /// generic parameters belong to the earlier angle-bracket list. Alias/default `None` values
    /// mean those clauses were omitted. The axis marker selects `AstParamMode::Axis`; access
    /// modes such as `de` stay on the type rather than changing the default `Owned` parameter mode.
    /// Names and aliases feed legacy-null disambiguation. Commas are required between entries and
    /// forbidden before `)`; this loop does not check name uniqueness or rest/default ordering.
    fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        let mut params = Vec::new();

        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let start = self.current_span();

            let rest = self.eat_keyword_ident(TokenKind::Ceteri);
            let axis = self.parse_axis_marker();
            let parsed_ty = self.parse_type_before_name()?;

            let (ty, name) = if self.check(&TokenKind::Colon) {
                self.recover_colon_typed_binding(parsed_ty)?
            } else if self.check(&TokenKind::Question) {
                let span = self.advance().span;
                (
                    parsed_ty,
                    Ident {
                        name: self.interner.intern("?"),
                        span,
                    },
                )
            } else {
                (parsed_ty, self.parse_param_name()?)
            };
            self.note_value_binding(&name);

            // A post-name `sponte` on a parameter is the retired spelling of a
            // nullable type with a `vel` default (`E1889 optional_parameter_retired`).
            // The marker is consumed so recovery resumes at `ut` / `vel`, and the
            // parameter is parsed as if it were not marked.
            let sponte = if self.check_keyword_ident(TokenKind::Sponte) {
                let keyword = self.current_word();
                let marker_span = self.current_span();
                self.advance();
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::OptionalParameterRetired,
                        ParseErrorKind::DeclarationInvalid,
                        marker_span,
                    )
                    .with_arg("keyword", keyword),
                );
                false
            } else {
                false
            };

            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                let alias = self.parse_param_name()?;
                self.note_value_binding(&alias);
                Some(alias)
            } else {
                None
            };

            let default = if self.eat_keyword_ident(TokenKind::Vel) {
                Some(Box::new(self.parse_expression()?))
            } else {
                None
            };

            if self.interner.resolve(name.name) == "?" && (ty.mode.is_some() || alias.is_some()) {
                self.errors.push(Self::expected_issue_error(
                    DiagnosticId::ExpectedIdentifier,
                    name.span,
                ));
            }

            let span = start.merge(self.previous_span());
            params.push(Param {
                sponte,
                mode: if axis {
                    AstParamMode::Axis
                } else {
                    AstParamMode::Owned
                },
                is_rest: rest,
                ty,
                name,
                alias,
                default,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RParen, "function_parameters")? {
                break;
            }
        }

        Ok(params)
    }

    /// Diagnose a mainstream `name: Type` binding and recover `(Type, name)` so the
    /// enclosing parameter list or class body continues parsing without cascading errors.
    fn recover_colon_typed_binding(
        &mut self,
        parsed_ty: TypeExpr,
    ) -> Result<(TypeExpr, Ident), ParseError> {
        let colon_span = self.advance().span;
        self.errors.push(ParseError::from_id(
            DiagnosticId::ParameterNameColonType,
            ParseErrorKind::DeclarationInvalid,
            parsed_ty.span.merge(colon_span),
        ));
        let mut actual_ty = self.parse_type()?;
        if actual_ty.mode.is_none() {
            actual_ty.mode = parsed_ty.mode;
        }
        let name = match parsed_ty.kind {
            TypeExprKind::Named(ident, args) if args.is_empty() => ident,
            _ => Ident {
                name: self.interner.intern("_"),
                span: parsed_ty.span,
            },
        };
        Ok((actual_ty, name))
    }

    /// Collect recognized trailing function modifiers in source order, leaving the next token.
    ///
    /// Returns an empty vector when absent and preserves repeats for later validation. Numeric
    /// `exitus` values must fit `i64`; a nonnumeric value is parsed as a name. Removed allocator
    /// modifiers return their targeted diagnostic rather than becoming unrecognized signature text.
    /// When `arena_rejection` is `Some`, contextual `arena` fails immediately with that diagnostic;
    /// otherwise it sets the returned `is_arena` flag and rejects duplicates.
    fn parse_func_modifiers(
        &mut self,
        arena_rejection: Option<DiagnosticId>,
    ) -> Result<(Vec<FuncModifier>, bool), ParseError> {
        let mut modifiers = Vec::new();
        let mut is_arena = false;

        loop {
            if self.eat_keyword_ident(TokenKind::Argumenta) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Arguments(name));
            } else if self.at_retired_curata_modifier() {
                return Err(self.allocator_surface_removed_error(super::stmt::RETIRED_CURATA));
            } else if self.eat_keyword_ident(TokenKind::Errata) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Errors(name));
            } else if self.eat_keyword_ident(TokenKind::Exitus) {
                let value = if let TokenKind::Integer(n) = self.peek().kind {
                    self.advance();
                    match i64::try_from(n) {
                        Ok(n) => ExitValue::Number(n),
                        Err(_) => {
                            return Err(ParseError::from_id(
                                DiagnosticId::ExitValueOutOfRange,
                                ParseErrorKind::Unexpected,
                                self.previous_span(),
                            ));
                        }
                    }
                } else {
                    ExitValue::Name(self.parse_ident()?)
                };
                modifiers.push(FuncModifier::Exit(value));
            } else if self.eat_keyword_ident(TokenKind::Immutata) {
                modifiers.push(FuncModifier::Unchanged);
            } else if self.eat_keyword_ident(TokenKind::Iacit) {
                modifiers.push(FuncModifier::Throws);
            } else if self.eat_keyword_ident(TokenKind::Captura) {
                return Err(ParseError::from_id(
                    DiagnosticId::CaptureOnFunctionDecl,
                    ParseErrorKind::Expected,
                    self.previous_span(),
                ));
            } else if let Some((word, span)) = self.eat_retired_liber_modifier() {
                return Err(Self::retired_liber_modifier_error(word, span));
            } else if self.eat_keyword_ident(TokenKind::Optiones) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Options(name));
            } else if self.eat_keyword_ident(TokenKind::Purus) {
                modifiers.push(FuncModifier::Pure);
            } else if self.eat_keyword_ident(TokenKind::Generis) {
                if modifiers
                    .iter()
                    .any(|modifier| matches!(modifier, FuncModifier::Static))
                {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                modifiers.push(FuncModifier::Static);
            } else if self.eat_identifier_text(radix_lexer::KeywordId::Arena) {
                if let Some(rejection) = arena_rejection {
                    return Err(ParseError::from_id(
                        rejection,
                        ParseErrorKind::DeclarationInvalid,
                        self.previous_span(),
                    ));
                }
                if is_arena {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_arena = true;
            } else {
                break;
            }
        }

        Ok((modifiers, is_arena))
    }

    /// Parse the optional post-name `sponte` marker shared by parameters and fields.
    fn parse_post_name_marker(&mut self) -> bool {
        self.eat_keyword_ident(TokenKind::Sponte)
    }

    // CLASS DECLARATIONS

    /// Parse a class declaration.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// class-decl := genus ident [type-params] [implet contract-list] { member* }
    /// contract-list := contract-ref ((',' | '∩') contract-ref)*
    /// ```
    ///
    /// The optional `implet` clause is conjunctive: comma and `∩` separate named contract
    /// references, not alternatives or inference holes. Old inheritance shapes report
    /// `inheritance_removed`. Members retain source order and their own annotations/trivia;
    /// `implements` is empty when the clause is absent. Member errors propagate without a local
    /// recovery loop, while complete fields may append recoverable modifier diagnostics.
    fn parse_class_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Genus)?;

        let name = self.parse_class_name()?;
        let type_params = self.parse_generic_params()?;

        if self.at_retired_sub_clause() {
            return Err(self.inheritance_removed_error(RETIRED_SUB));
        }

        let mut implements = Vec::new();
        if self.eat_keyword_ident(TokenKind::Implet) {
            loop {
                // An implements slot is a named contract; holes are not
                // conformance declarations and fail closed here.
                if matches!(self.peek().kind, TokenKind::Underscore(_)) {
                    return Err(ParseError::from_id(
                        DiagnosticId::ImplementsSlotRequiresName,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                }
                implements.push(self.parse_contract_ref()?);
                // `∩` is the same separator as the comma: the implements
                // clause is a conjunctive (intersection) list. `∪` and holes
                // are not item separators, so they fail closed here.
                if self.eat(&TokenKind::Cap) {
                    continue;
                }
                if !self.consume_item_separator(&TokenKind::LBrace, "class_implements")? {
                    break;
                }
            }
        }

        if !self.check(&TokenKind::LBrace) {
            return Err(ParseError::from_id(
                DiagnosticId::ClassBodyAbsent,
                ParseErrorKind::ClassBodyAbsent,
                self.current_span(),
            ));
        }
        self.advance();
        let opener_comment = self.parse_inline_comment();

        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let member = self.parse_class_member()?;
            members.push(member);
        }

        // Trivia immediately before the consuming `}` has no following member
        // to attach to; retain it on the class-end boundary so the post-parse
        // completeness check can claim it (mirrors `parse_block`).
        let end_trivia = self.parse_block_end_trivia();

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ClassBodyEnd)?;

        Ok(StmtKind::Class(ClassDecl {
            name,
            type_params,
            implements,
            members,
            end_trivia,
            opener_comment,
        }))
    }

    /// Whether the current word opens a retired `abstractus genus` header.
    ///
    /// Only the removed shape `abstractus genus …` is diagnosed, so `abstractus` stays an ordinary
    /// identifier elsewhere. Matching the canonical Latin spelling is deliberate: the keyword no
    /// longer has pack rows. This non-consuming statement lookahead neither parses the header nor
    /// records a diagnostic.
    pub(super) fn at_retired_abstractus_decl(&self) -> bool {
        self.current_ident_is(RETIRED_ABSTRACTUS)
            && self.keyword_ident_at(1) == Some(TokenKind::Genus)
    }

    /// Whether the current word is the retired `sub Parent` genus clause.
    ///
    /// The old shape was `sub IDENT` directly after the genus name and type
    /// parameters, where no other identifier is legal.
    fn at_retired_sub_clause(&self) -> bool {
        self.current_ident_is(RETIRED_SUB) && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
    }

    /// Construct the removed-inheritance diagnostic at the current token without consuming it.
    ///
    /// `keyword` is the canonical removed word, not a locale lookup. Callers return the error to
    /// their enclosing recovery loop; constructing it does not append to the parser's error list.
    pub(super) fn inheritance_removed_error(&self, keyword: &'static str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::InheritanceRemoved,
            ParseErrorKind::Unexpected,
            self.current_span(),
        )
        .with_arg("keyword", keyword)
    }

    /// Parse the field portion shared by genus and union declaration members.
    ///
    /// `genus_member` is true for a `genus` field, where a leading `de` is the
    /// refused `ref` modifier. A shared union field need not have a modifier, so there a leading
    /// `de` is instead the access marker of its type.
    ///
    /// A `const` member is the type-level compile-time constant: it takes the
    /// `=` initializer, and only that. A missing initializer is `PARSE010
    /// const_member_requires_initializer`; the run-time arrow is `PARSE010
    /// const_member_assign_initializer`. Both append diagnostics while retaining the field.
    /// Other field initializers are optional (`None` when absent); `sponte` records a post-name
    /// voluntary slot independently of type nullability. Retired modifiers use their recovery
    /// meaning but do not trigger the live constant's required-initializer check.
    fn parse_field_decl(&mut self, genus_member: bool) -> Result<FieldDecl, ParseError> {
        let (modifier, retired) = match self.eat_field_modifier(genus_member) {
            Some((modifier, retired)) => (Some(modifier), retired),
            None => (None, false),
        };
        if modifier.is_some() && self.current_field_modifier().is_some() {
            return Err(ParseError::from_id(
                DiagnosticId::FieldModifierRepeated,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }
        if self.at_removed_link_modifier() {
            return Err(ParseError::from_id(
                DiagnosticId::NexumRemoved,
                ParseErrorKind::Unexpected,
                self.current_span(),
            ));
        }
        let parsed_ty = self.parse_type()?;
        let (ty, name) = if self.check(&TokenKind::Colon) {
            self.recover_colon_typed_binding(parsed_ty)?
        } else {
            (parsed_ty, self.parse_param_name()?)
        };
        let sponte = self.parse_post_name_marker();
        let is_const = modifier == Some(FieldModifier::Const) && !retired;
        let init = if self.eat(&TokenKind::Eq) {
            Some(Box::new(self.parse_expression()?))
        } else if is_const && self.check(&TokenKind::Assign) {
            // `const T X ← e`: a constant is a compile-time fact, so the
            // run-time arrow is named. The initializer is parsed whole so
            // recovery resumes after the member.
            self.errors.push(ParseError::from_id(
                DiagnosticId::ConstMemberAssignInitializer,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
            self.advance();
            Some(Box::new(self.parse_expression()?))
        } else if self.check(&TokenKind::Assign) {
            // `mut T x ← e` / `let T x ← e`: field defaults use `=`, not `←`.
            // Consume `← expr` so recovery resumes cleanly at the next member.
            self.errors.push(ParseError::from_id(
                DiagnosticId::FieldDefaultAssignInitializer,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
            self.advance();
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        if is_const && init.is_none() {
            self.errors.push(ParseError::from_id(
                DiagnosticId::ConstMemberRequiresInitializer,
                ParseErrorKind::DeclarationInvalid,
                name.span,
            ));
        }

        Ok(FieldDecl {
            modifier,
            sponte,
            ty,
            name,
            init,
        })
    }

    /// The live field modifier claimed by the current word, or `None` without consuming it.
    ///
    /// `sit` (en `let`) is the read-only instance field, `varia` (en `mut`) the
    /// writable one, `fixum` (en `const`) the type-level compile-time
    /// constant. The retired `generis` (en `static`) and the refused `de` (en
    /// `ref`) are not modifiers; they are recognised by
    /// `retired_field_modifier_issue` so the parser can name them.
    fn current_field_modifier(&self) -> Option<FieldModifier> {
        match self.current_keyword_ident()? {
            TokenKind::Sit => Some(FieldModifier::Let),
            TokenKind::Varia => Some(FieldModifier::Mut),
            TokenKind::Fixum => Some(FieldModifier::Const),
            _ => None,
        }
    }

    /// The named diagnostic for a leading `generis` (retired) or `de`
    /// (refused) field word, with the modifier it is read as. A `de` after a
    /// modifier is not a modifier at all: it is the access marker of the
    /// field's type (`varia de Node next`).
    fn retired_field_modifier_issue(
        &self,
        genus_member: bool,
    ) -> Option<(DiagnosticId, FieldModifier)> {
        match self.current_keyword_ident()? {
            TokenKind::Generis => Some((DiagnosticId::StaticMemberRetired, FieldModifier::Const)),
            TokenKind::De if genus_member => {
                Some((DiagnosticId::RefFieldRefused, FieldModifier::Let))
            }
            _ => None,
        }
    }

    /// Consume one leading field modifier, if present; the flag is true when
    /// the word was retired or refused rather than a live modifier.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// field-decl := ('sit' | 'varia' | 'fixum')? type ident 'sponte'? ('=' expr)?
    /// ```
    ///
    /// Exactly one modifier is required for a genus field: a second live modifier (`fixum sit`,
    /// `fixum varia`, `sit varia`) is rejected by `parse_field_decl`; a missing one is
    /// diagnosed by `parse_class_member`. Shared union fields do not require a modifier, so absence
    /// is permitted at this level; this helper consumes at most one modifier.
    ///
    /// A retired `generis` or refused `de` word is recorded as `PARSE010
    /// static_member_retired` / `ref_field_refused` and read as the modifier it
    /// became (the constant, the read-only field), so recovery resumes after
    /// the field.
    fn eat_field_modifier(&mut self, genus_member: bool) -> Option<(FieldModifier, bool)> {
        if let Some((id, read_as)) = self.retired_field_modifier_issue(genus_member) {
            let span = self.current_span();
            let keyword = self.current_word();
            self.advance();
            self.errors.push(
                ParseError::from_id(id, ParseErrorKind::DeclarationInvalid, span)
                    .with_arg("keyword", keyword),
            );
            return Some((read_as, true));
        }
        let modifier = self.current_field_modifier()?;
        self.advance();
        Some((modifier, false))
    }

    /// Whether the current word is the removed `nexum` field modifier.
    ///
    /// Recognizes `nexum <type> <name>` when the two following words share a line, or a generic
    /// type head follows `nexum`. A following `sponte` remains a post-name marker rather than a
    /// third declaration word. A field of a user type spelled `nexum` (`nexum name`) stays legal.
    /// Matching canonical Latin is deliberate: the removed keyword no longer has pack rows.
    fn at_removed_link_modifier(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if self.interner.resolve(sym) != "nexum"
            || !matches!(self.peek_at(1).kind, TokenKind::Ident(_))
        {
            return false;
        }
        match self.peek_at(2).kind {
            TokenKind::LtAscii => true,
            TokenKind::Ident(_) => {
                let slot = self.non_trivia_indices.partition_point(|&i| i < self.pos);
                let (Some(&ty_idx), Some(&name_idx)) = (
                    self.non_trivia_indices.get(slot + 1),
                    self.non_trivia_indices.get(slot + 2),
                ) else {
                    return false;
                };
                self.keyword_ident_at(2) != Some(TokenKind::Sponte)
                    && !self.tokens[ty_idx + 1..name_idx]
                        .iter()
                        .any(|token| token.kind == TokenKind::Newline)
            }
            _ => false,
        }
    }

    /// Parse a field or method, preserving annotations and leading trivia on the member wrapper.
    ///
    /// Both function heads reuse the ordinary signature parser, including `@ nondum` bodylessness.
    /// Fields require one live modifier; missing/retired modifiers and illegal tier annotations
    /// append diagnostics without discarding the field. Syntax failures propagate to the class
    /// parser, rather than synchronizing at an arbitrary member boundary.
    fn parse_class_member(&mut self) -> Result<ClassMember, ParseError> {
        let leading_trivia = self.parse_leading_trivia();
        let start = self.current_span();

        let mut annotations = self.parse_annotations()?;

        let kind = if self.check_keyword_ident(TokenKind::Functio) {
            // An `@ nondum` method may omit its block, like a free function.
            self.nondum_function_pending = annotations
                .iter()
                .any(|annotation| self.is_unimplemented_annotation(annotation));
            let parsed = self.parse_func_decl();
            let StmtKind::Func(func) = parsed? else {
                return Err(self.expected_issue_with_keywords(
                    DiagnosticId::ExpectedMethodDeclaration,
                    self.current_span(),
                    &[radix_lexer::KeywordId::Functio],
                ));
            };
            if !func.kernel_head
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
            ClassMemberKind::Method(func)
        } else if self.at_kernel_decl_head() {
            // A kernel method head: same rule as a `functio` method, with the
            // head's marker folded into the member's annotation stack. The
            // member boundary records no annotation-line terminator for the
            // annotation form either, so the head claims no synthetic one.
            self.nondum_function_pending = annotations
                .iter()
                .any(|annotation| self.is_unimplemented_annotation(annotation));
            let (func, head, _) = self.parse_kernel_decl(false)?;
            annotations = self.merge_kernel_head_annotation(annotations, head);
            ClassMemberKind::Method(func)
        } else if self.check_keyword_ident(TokenKind::Fixum)
            && self.keyword_ident_at(1) == Some(TokenKind::Magnitudo)
            && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
        {
            // An associated const size supply (`fixum magnitudo N = init`):
            // the value is a compile-time fact of type Int, supplied for a
            // contract's declared size or forwarded from the genus's own
            // `<magnitudo P>` parameter. The initializer rules mirror a const
            // field: missing is `PARSE010 const_member_requires_initializer`,
            // the run-time arrow is `PARSE010 const_member_assign_initializer`.
            self.check_kernel_tier_target(&annotations);
            self.advance(); // const
            self.advance(); // size
            let name = self.parse_decl_name()?;
            let init = if self.eat(&TokenKind::Eq) {
                Some(Box::new(self.parse_expression()?))
            } else if self.check(&TokenKind::Assign) {
                self.errors.push(ParseError::from_id(
                    DiagnosticId::ConstMemberAssignInitializer,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
                self.advance();
                Some(Box::new(self.parse_expression()?))
            } else {
                self.errors.push(ParseError::from_id(
                    DiagnosticId::ConstMemberRequiresInitializer,
                    ParseErrorKind::DeclarationInvalid,
                    name.span,
                ));
                None
            };
            ClassMemberKind::ConstSize { name, init }
        } else {
            self.check_kernel_tier_target(&annotations);
            let field_start = self.current_span();
            let field = self.parse_field_decl(true)?;
            if field.modifier.is_none() {
                // Every genus field declares exactly one modifier.
                // Recoverable, so one run reports every unmarked field.
                self.errors.push(ParseError::from_id(
                    DiagnosticId::FieldModifierMissing,
                    ParseErrorKind::DeclarationInvalid,
                    field_start.merge(self.previous_span()),
                ));
            }
            ClassMemberKind::Field(field)
        };

        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(ClassMember {
            leading_trivia,
            annotations,
            kind,
            span,
            trailing_comment,
        })
    }

    // INTERFACE DECLARATIONS

    /// Parse an interface declaration and its method signatures.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// interface-decl := implendum ident [type-params] { interface-member* }
    /// interface-member := assoc-size-sig | method-sig
    /// assoc-size-sig := annotation* fixum magnitudo ident
    /// method-sig := annotation* functio ident ( params ) modifiers [posture] [arrow type]
    /// size-decl := annotation* fixum magnitudo ident
    /// ```
    ///
    /// Interface methods deliberately reuse function parameter and modifier
    /// parsing, but they stop before bodies so the `AST` carries a contract rather
    /// than an implementation placeholder. An associated size row is bodyless
    /// like a method row; an initializer is refused with its own diagnostic while
    /// the row is still recorded, so recovery keeps the declaration. The two row
    /// kinds are stored in separate source-ordered vectors, so interleaving
    /// between them is not preserved. Empty bodies yield no rows; omitted
    /// normal/alternate return annotations remain `None`. Each row owns its
    /// leading trivia and annotations. No local recovery or closing-brace trivia
    /// carrier is provided by this loop, and it parses no method-level generic
    /// parameter list.
    fn parse_interface_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Implendum)?;

        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params()?;

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::InterfaceBodyStart)?;

        let mut methods = Vec::new();
        let mut sizes = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            let annotations = self.parse_annotations()?;
            // An interface signature declares a contract, not a kernel.
            self.check_kernel_tier_target(&annotations);
            let start = self.current_span();

            if self.check_keyword_ident(TokenKind::Fixum)
                && self.keyword_ident_at(1) == Some(TokenKind::Magnitudo)
                && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
            {
                self.advance(); // const
                self.advance(); // size
                let name = self.parse_decl_name()?;
                if matches!(self.peek().kind, TokenKind::Eq | TokenKind::Assign) {
                    // A contract row is bodyless: an initializer is refused
                    // while the row itself is kept for recovery.
                    let initializer_span = self.current_span();
                    self.advance(); // initializer operator
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::InterfaceAssocSizeInitializer,
                        ParseErrorKind::DeclarationInvalid,
                        initializer_span,
                    ));
                    self.parse_expression()?;
                }
                let span = start.merge(self.previous_span());
                sizes.push(InterfaceSize {
                    leading_trivia,
                    annotations,
                    name,
                    span,
                });
                continue;
            }
            self.expect_keyword_ident(TokenKind::Functio)?;
            let method_name = self.parse_member_ident()?;

            self.expect_issue(
                &TokenKind::LParen,
                DiagnosticId::InterfaceMethodParametersStart,
            )?;
            let params = self.parse_param_list()?;
            self.expect_issue(
                &TokenKind::RParen,
                DiagnosticId::InterfaceMethodParametersEnd,
            )?;

            let (modifiers, _is_arena) =
                self.parse_func_modifiers(Some(DiagnosticId::ArenaOnInterfaceMethod))?;
            let posture = self.parse_callable_posture()?;

            let ret = if self.eat(&TokenKind::Arrow) {
                Some(self.parse_type()?)
            } else {
                None
            };
            let err = if self.eat(&TokenKind::ExitArrow) {
                Some(self.parse_type()?)
            } else {
                None
            };

            let span = start.merge(self.previous_span());
            methods.push(InterfaceMethod {
                leading_trivia,
                annotations,
                name: method_name,
                params,
                modifiers,
                posture,
                ret,
                err,
                span,
            });
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::InterfaceBodyEnd)?;

        Ok(StmtKind::Interface(InterfaceDecl {
            name,
            type_params,
            methods,
            sizes,
        }))
    }

    /// Parse a named, optionally generic alias with required `=` and a type expression.
    ///
    /// The enclosing statement owns authored annotations; the alias's own annotation vector
    /// starts empty. Existence, recursion, and generic use of the aliased type are semantic checks.
    fn parse_type_alias_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Typus)?;
        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params()?;
        self.expect_issue(&TokenKind::Eq, DiagnosticId::TypeAliasValueSeparator)?;
        let ty = self.parse_type()?;
        if let TypeExprKind::Named(ref head, ref args) = ty.kind
            && args.is_empty()
            && matches!(self.interner.resolve(head.name), "record" | "struct")
            && self.check(&TokenKind::LBrace)
        {
            return Err(ParseError::from_id(
                DiagnosticId::RecordDeclKeywordUseClass,
                ParseErrorKind::DeclarationInvalid,
                ty.span,
            ));
        }

        Ok(StmtKind::TypeAlias(TypeAliasDecl {
            name,
            type_params,
            ty,
            annotations: Vec::new(),
        }))
    }

    // SCHEMA DECLARATIONS

    /// Parse a relational-view schema declaration.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// schema-decl := `schema` ident '{' schema-column* '}'
    /// schema-column := `columna` type ident [':' ident]
    /// ```
    ///
    /// Records column names and types without inspecting a relation or validating its heading.
    /// Column types reuse the ordinary type parser, including `T ∪ nihil` for nullable columns.
    /// The optional `publicName : sourceName` alias row maps a public column to a source
    /// column; an absent alias is the identity mapping.
    ///
    /// Grammar-level rejections use the same issue keys as later semantic
    /// checks: method-like members (`schema_method`), `sub`/`implet`
    /// inheritance (`schema_inheritance`), and nested column declarations
    /// (`schema_nested_column`) fail here at parse time.
    fn parse_schema_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Schema)?;
        let name = self.parse_decl_name()?;

        // Grammar-level rejection: `sub`/`implet` inheritance syntax on a
        // schema is not a header surface (schemas have no inheritance).
        if self.current_ident_is(RETIRED_SUB) || self.check_keyword_ident(TokenKind::Implet) {
            return Err(ParseError::from_id(
                DiagnosticId::SchemaInheritance,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::SchemaBodyStart)?;

        let mut columns = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            let start = self.current_span();

            // Grammar-level rejections, checked before the `columna` slot so a
            // malformed member fails with the pinned issue key instead of a
            // generic "expected 'columna'".
            if self.check_keyword_ident(TokenKind::Functio) {
                return Err(ParseError::from_id(
                    DiagnosticId::SchemaMethod,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            if self.current_ident_is(RETIRED_SUB) || self.check_keyword_ident(TokenKind::Implet) {
                return Err(ParseError::from_id(
                    DiagnosticId::SchemaInheritance,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }

            self.expect_keyword_ident(TokenKind::Columna)?;

            // Nested column declaration: a `columna` keyword in the type slot
            // (`columna columna …`) means a column nested inside a column.
            if self.check_keyword_ident(TokenKind::Columna) {
                return Err(ParseError::from_id(
                    DiagnosticId::ParseSchemaNestedColumn,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }

            let ty = self.parse_type()?;
            let column_name = self.parse_ident()?;

            // Nested column declaration: a second `columna` on the same logical
            // line where the alias row (or the next column) belongs — no column
            // carries a nested column list. A `columna` on a fresh line is the
            // next column, not a nested declaration (newlines are trivia, so
            // the raw-token scan distinguishes the two). The scan runs from
            // the raw position through any trailing `#` comment to the next
            // word, so a comment ending the column's row cannot masquerade as
            // a same-line `columna`.
            if self.check_keyword_ident(TokenKind::Columna) && !self.raw_newline_before_next_word()
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ParseSchemaNestedColumn,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }

            let source_alias = if self.eat(&TokenKind::Colon) {
                Some(self.parse_ident()?)
            } else {
                None
            };

            let span = start.merge(self.previous_span());
            columns.push(SchemaColumn {
                leading_trivia,
                ty,
                name: column_name,
                source_alias,
                span,
            });
        }

        // Trivia immediately before the consuming `}` has no following column
        // to attach to; retain it on the schema-end boundary so the post-parse
        // completeness check can claim it (mirrors `parse_class_decl`).
        let end_trivia = self.parse_block_end_trivia();

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SchemaBodyEnd)?;

        Ok(StmtKind::Schema(SchemaDecl {
            name,
            columns,
            end_trivia,
        }))
    }

    // SPACE DECLARATIONS

    /// Whether the current token opens a named `spatium` declaration (`spatium Name ...`).
    pub(super) fn at_space_decl_head(&self) -> bool {
        if !self.is_keyword_key(radix_lexer::KeywordId::Spatium)
            || self.raw_newline_between_words(0, 1)
        {
            return false;
        }
        if self.peek_at(1).kind == TokenKind::LBrace
            && !self.looks_like_typed_constructor_fields_at(1)
        {
            return true;
        }
        matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && !self.active_infix_keyword_at(1)
            && !matches!(
                self.keyword_ident_at(1),
                Some(TokenKind::Est | TokenKind::Ut)
            )
            && !self.is_keyword_key_at(1, radix_lexer::KeywordId::Inter)
            && !self.is_keyword_key_at(1, radix_lexer::KeywordId::Intra)
    }

    /// Whether the cursor sits at a `spatium` member introducer (`axis`,
    /// `cum`/`with`, `sine`/`without`, or `functio`/`fn` method).
    pub(super) fn at_space_member_head(&self) -> bool {
        self.check_keyword_ident(TokenKind::Axis)
            || self.is_keyword_key(radix_lexer::KeywordId::Cum)
            || self.is_keyword_key(radix_lexer::KeywordId::Sine)
            || (self.check_keyword_ident(TokenKind::Functio)
                && self.peek_at(1).kind != TokenKind::LParen)
    }

    /// Whether the cursor sits at a top-level-only declaration that cannot
    /// be a `spatium` member, used to break out when a closing `}` was omitted.
    fn at_space_closing_recovery_boundary(&self) -> bool {
        if self.at_space_decl_head() {
            return true;
        }
        matches!(
            self.current_keyword_ident(),
            Some(
                TokenKind::Genus
                    | TokenKind::Implendum
                    | TokenKind::Typus
                    | TokenKind::Schema
                    | TokenKind::Ordo
                    | TokenKind::Discretio
                    | TokenKind::Importa
                    | TokenKind::Incipit
                    | TokenKind::Probandum
                    | TokenKind::Proba
            )
        )
    }

    /// Whether the cursor sits at a top-level declaration keyword that cannot
    /// continue a `spatium` expression across a newline.
    pub(super) fn at_space_expr_decl_boundary(&self) -> bool {
        self.at_space_closing_recovery_boundary()
            || matches!(
                self.current_keyword_ident(),
                Some(TokenKind::Functio | TokenKind::Fixum | TokenKind::Varia | TokenKind::Sit)
            )
    }

    /// Whether a required space-expression operand is absent before a delimiter
    /// or the next top-level declaration on a new line.
    fn at_space_expr_operand_missing(&self) -> bool {
        self.is_at_end()
            || self.check(&TokenKind::GtAscii)
            || self.check(&TokenKind::RParen)
            || self.check(&TokenKind::RBrace)
            || self.check(&TokenKind::At)
            || (self.raw_newline_before_next_word() && self.at_space_expr_decl_boundary())
    }

    /// Whether a required space-member expression (`domain`, `predicate`, or
    /// `∴` method body) is absent before the next boundary.
    fn at_space_expr_missing(&self) -> bool {
        self.is_at_end()
            || self.check(&TokenKind::RBrace)
            || self.check(&TokenKind::At)
            || (self.raw_newline_before_next_word()
                && (self.at_space_member_head() || self.at_space_closing_recovery_boundary()))
    }

    /// Parse a named computational space declaration (`spatium Name<magnitudo Side> { ... }`
    /// or `spatium Name = space_expr`).
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// spatium-decl     := 'spatium' ident generic-params? ('{' space-member* '}' | '=' space-expr)
    /// space-member     := annotation* (space-axis | space-constraint | space-method)
    /// space-axis       := 'axis' ('magnitudo' | type) ident '∈' expr
    /// space-constraint := ('cum' | 'sine') expr
    /// space-method     := 'functio' ident '(' ')' '→' ('magnitudo' | type) '∴' expr
    /// ```
    fn parse_space_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.advance(); // consume `spatium` / `space`
        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params()?;

        if self.eat(&TokenKind::Eq) {
            let derived = self.parse_space_expr()?;
            return Ok(StmtKind::Space(SpaceDecl {
                name,
                type_params,
                derived: Some(derived),
                axes: Vec::new(),
                constraints: Vec::new(),
                methods: Vec::new(),
                end_trivia: Vec::new(),
                opener_comment: None,
            }));
        }

        if !self.check(&TokenKind::LBrace) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBodyStart,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        self.advance();
        let opener_comment = self.parse_inline_comment();

        let mut axes = Vec::new();
        let mut constraints = Vec::new();
        let mut methods = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            if self.at_space_closing_recovery_boundary() {
                break;
            }
            let member_start_pos = self.pos;
            match self.parse_space_member() {
                Ok(SpaceMemberKind::Axis(axis)) => axes.push(axis),
                Ok(SpaceMemberKind::Constraint(constraint)) => constraints.push(constraint),
                Ok(SpaceMemberKind::Method(method)) => methods.push(method),
                Err(err) => {
                    self.errors.push(err);
                    if self.pos == member_start_pos && !self.is_at_end() {
                        self.advance_non_keyword();
                    }
                    self.synchronize_space_member();
                }
            }
        }

        if self.budget_exhausted {
            return Ok(StmtKind::Space(SpaceDecl {
                name,
                type_params,
                derived: None,
                axes,
                constraints,
                methods,
                end_trivia: Vec::new(),
                opener_comment,
            }));
        }

        let end_trivia = self.parse_block_end_trivia();
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SpaceBodyEnd)?;

        Ok(StmtKind::Space(SpaceDecl {
            name,
            type_params,
            derived: None,
            axes,
            constraints,
            methods,
            end_trivia,
            opener_comment,
        }))
    }

    /// Parse a computational space domain algebra expression (`space_expr`).
    ///
    /// Precedence (tightest to loosest):
    /// 1. Postfix specialization / refinement (`S<...>`, `S { ... }`)
    /// 2. Product (`×`)
    /// 3. Intersection (`∩`)
    /// 4. Union (`∪`) and Difference (`∖`), same precedence, left-associative
    pub(super) fn parse_space_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        self.nested(
            ParseErrorKind::TypeInvalid,
            start,
            Self::parse_space_union_expr,
        )
    }

    fn parse_space_union_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_inter_expr()?;
        loop {
            let op = if self.eat(&TokenKind::Cup) {
                SpaceBinOp::Union
            } else if self.eat(&TokenKind::SetMinus) {
                SpaceBinOp::Difference
            } else {
                break;
            };
            self.charge_fold(start)?;
            let right = self.parse_space_inter_expr()?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    fn parse_space_inter_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_product_expr()?;
        while self.eat(&TokenKind::Cap) {
            self.charge_fold(start)?;
            let right = self.parse_space_product_expr()?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op: SpaceBinOp::Intersection,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    fn parse_space_product_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_postfix_expr()?;
        while self.eat(&TokenKind::Cross) {
            self.charge_fold(start)?;
            let right = self.parse_space_postfix_expr()?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op: SpaceBinOp::Product,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    fn parse_space_postfix_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        let mut expr = self.parse_space_primary()?;
        loop {
            if self.check(&TokenKind::LtAscii) {
                let args = self.parse_space_type_arguments()?;
                let span = expr.span.merge(self.previous_span());
                expr = SpaceExpr {
                    kind: SpaceExprKind::Specialize {
                        base: Box::new(expr),
                        args,
                    },
                    span,
                };
            } else if !self.raw_newline_before_next_word() && self.check(&TokenKind::LBrace) {
                let refinement = self.parse_space_refinement()?;
                let span = expr.span.merge(refinement.span);
                expr = SpaceExpr {
                    kind: SpaceExprKind::Refine {
                        base: Box::new(expr),
                        refinement,
                    },
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_space_primary(&mut self) -> Result<SpaceExpr, ParseError> {
        if self.at_space_expr_operand_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceExprExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let start = self.current_span();
        if self.eat(&TokenKind::LParen) {
            let inner = self.parse_space_expr()?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::SpaceExprParenthesisEnd)?;
            let span = start.merge(self.previous_span());
            return Ok(SpaceExpr {
                kind: SpaceExprKind::Paren(Box::new(inner)),
                span,
            });
        }
        if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceExprExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let mut path = vec![self.parse_ident()?];
        while self.eat(&TokenKind::Dot) {
            path.push(self.parse_ident()?);
        }
        let span = start.merge(self.previous_span());
        Ok(SpaceExpr {
            kind: SpaceExprKind::Named(path),
            span,
        })
    }

    fn parse_space_type_arguments(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        self.advance(); // consume `<`
        if self.check(&TokenKind::GtAscii) {
            return Err(ParseError::from_id(
                DiagnosticId::ExpectedTypeName,
                ParseErrorKind::TypeInvalid,
                self.current_span(),
            ));
        }
        let mut args = Vec::new();
        loop {
            args.push(self.parse_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        Ok(args)
    }

    fn parse_space_refinement(&mut self) -> Result<SpaceRefinement, ParseError> {
        let start = self.current_span();
        self.advance(); // consume `{`
        let opener_comment = self.parse_inline_comment();
        let mut constraints = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            if self.check(&TokenKind::GtAscii)
                || (self.raw_newline_before_next_word() && self.at_space_expr_decl_boundary())
            {
                break;
            }
            let leading_trivia = self.parse_leading_trivia();
            let item_start = self.current_span();
            let annotations = self.parse_annotations()?;
            if self.is_keyword_key(radix_lexer::KeywordId::Cum) {
                constraints.push(self.parse_space_constraint(
                    SpaceConstraintPolarity::With,
                    leading_trivia,
                    annotations,
                    item_start,
                )?);
            } else if self.is_keyword_key(radix_lexer::KeywordId::Sine) {
                constraints.push(self.parse_space_constraint(
                    SpaceConstraintPolarity::Without,
                    leading_trivia,
                    annotations,
                    item_start,
                )?);
            } else {
                return Err(ParseError::from_id(
                    DiagnosticId::SpaceRefinementConstraintExpected,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
        }

        let end_trivia = self.parse_block_end_trivia();
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SpaceRefinementEnd)?;
        let span = start.merge(self.previous_span());
        if constraints.is_empty() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceRefinementEmpty,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        Ok(SpaceRefinement::new(
            constraints,
            opener_comment,
            end_trivia,
            span,
        ))
    }

    /// Synchronize inside a `spatium` body after a malformed member.
    fn synchronize_space_member(&mut self) {
        let mut brace_depth: u32 = 0;
        while !self.is_at_end() {
            if brace_depth == 0
                && (self.check(&TokenKind::RBrace)
                    || self.at_space_member_head()
                    || self.at_space_closing_recovery_boundary())
            {
                return;
            }
            match self.peek().kind {
                TokenKind::LBrace => {
                    brace_depth = brace_depth.saturating_add(1);
                    self.advance_non_keyword();
                }
                TokenKind::RBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    self.advance_non_keyword();
                }
                _ => {
                    self.advance_non_keyword();
                }
            }
        }
    }

    /// Parse one annotated `spatium` member (`axis`, `cum`/`sine`, or `functio`).
    fn parse_space_member(&mut self) -> Result<SpaceMemberKind, ParseError> {
        let leading_trivia = self.parse_leading_trivia();
        let start = self.current_span();
        let annotations = self.parse_annotations()?;

        if self.check_keyword_ident(TokenKind::Axis) {
            self.parse_space_axis(leading_trivia, annotations, start)
                .map(SpaceMemberKind::Axis)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Cum) {
            self.parse_space_constraint(
                SpaceConstraintPolarity::With,
                leading_trivia,
                annotations,
                start,
            )
            .map(SpaceMemberKind::Constraint)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Sine) {
            self.parse_space_constraint(
                SpaceConstraintPolarity::Without,
                leading_trivia,
                annotations,
                start,
            )
            .map(SpaceMemberKind::Constraint)
        } else if self.check_keyword_ident(TokenKind::Functio) {
            self.parse_space_method(leading_trivia, annotations, start)
                .map(SpaceMemberKind::Method)
        } else {
            Err(ParseError::from_id(
                DiagnosticId::SpaceUnexpectedMember,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ))
        }
    }

    /// Parse `axis ('magnitudo' | type) IDENTIFIER '∈' expr`.
    fn parse_space_axis(
        &mut self,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceAxis, ParseError> {
        self.expect_keyword_ident(TokenKind::Axis)?;
        let ty = self.parse_space_type()?;
        let name = self.parse_param_name()?;
        if !self.eat(&TokenKind::ElementOf) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceAxisMembershipExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceAxisMissingDomain,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let domain = Box::new(self.parse_space_member_expr()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceAxis {
            leading_trivia,
            trailing_comment,
            annotations,
            ty,
            name,
            domain,
            span,
        })
    }

    /// Parse `('cum' | 'sine') expr`.
    fn parse_space_constraint(
        &mut self,
        polarity: SpaceConstraintPolarity,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceConstraint, ParseError> {
        let keyword_span = self.advance().span;
        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceConstraintMissingPredicate,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let predicate = Box::new(self.parse_space_member_expr()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceConstraint {
            leading_trivia,
            trailing_comment,
            annotations,
            polarity,
            keyword_span,
            predicate,
            span,
        })
    }

    /// Parse `functio IDENTIFIER '(' ')' '→' ('magnitudo' | type) '∴' expr`.
    fn parse_space_method(
        &mut self,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceMethod, ParseError> {
        self.expect_keyword_ident(TokenKind::Functio)?;
        let name = self.parse_member_ident()?;

        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params_start = self.current_span();
        let params = self.parse_param_list()?;
        let params_end = self.previous_span();
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;
        if !params.is_empty() {
            self.errors.push(ParseError::from_id(
                DiagnosticId::SpaceMethodParamsNotAllowed,
                ParseErrorKind::DeclarationInvalid,
                params_start.merge(params_end),
            ));
        }

        if !self.eat(&TokenKind::Arrow) {
            let err_span = self.current_span();
            if self.check(&TokenKind::LBrace) {
                let _ = self.parse_block();
            }
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodReturnTypeRequired,
                ParseErrorKind::DeclarationInvalid,
                err_span,
            ));
        }

        let ret = self.parse_space_type()?;

        if !self.eat(&TokenKind::Therefore) {
            let err_span = self.current_span();
            if self.check(&TokenKind::LBrace) {
                let _ = self.parse_block();
            }
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodThereforeBodyRequired,
                ParseErrorKind::DeclarationInvalid,
                err_span,
            ));
        }

        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodThereforeBodyRequired,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }

        let body = Box::new(self.parse_space_member_expr()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceMethod {
            leading_trivia,
            trailing_comment,
            annotations,
            name,
            ret,
            body,
            span,
        })
    }

    // ENUM AND UNION DECLARATIONS

    /// Parse a data-only enum with optional literal discriminants.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// enum-decl := `ordo` ident '{' (enum-member (',' enum-member)*)? '}'
    /// enum-member := ident ('=' (signed-integer | string))?
    /// ```
    ///
    /// Missing values remain `None`, not parser-assigned ordinals. Integers must fit `i64`,
    /// including its minimum negative value; only `String` tokens are accepted as string values.
    /// Members require commas with no trailing comma. A misplaced function is consumed and
    /// diagnosed separately, while other member syntax errors propagate out of the declaration.
    fn parse_enum_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Ordo)?;
        let name = self.parse_decl_name()?;
        self.reject_sum_type_implements()?;

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::EnumBodyStart)?;

        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            if self.skip_sum_type_function(None)? {
                continue;
            }
            let start = self.current_span();
            let annotations = if self.check(&TokenKind::At) {
                self.parse_annotations()?
            } else {
                Vec::new()
            };
            let member_name = self.parse_ident()?;

            let value = if self.eat(&TokenKind::Eq) {
                match self.peek().kind {
                    TokenKind::Integer(n) => {
                        self.advance();
                        // Enum payloads keep a checked signed contract: the u64
                        // magnitude must fit the i64 domain explicitly.
                        match i64::try_from(n) {
                            Ok(n) => Some(EnumValue::Integer(n)),
                            Err(_) => {
                                return Err(ParseError::from_id(
                                    DiagnosticId::EnumValueOutOfRange,
                                    ParseErrorKind::Unexpected,
                                    self.previous_span(),
                                ));
                            }
                        }
                    }
                    TokenKind::Minus => {
                        self.advance();
                        if let TokenKind::Integer(n) = self.peek().kind {
                            self.advance();
                            // The i64::MIN magnitude (2^63) is the only value
                            // whose negation cannot round-trip through i64.
                            let negated = if n == (i64::MAX as u64) + 1 {
                                Some(i64::MIN)
                            } else {
                                i64::try_from(n).ok().map(|n| -n)
                            };
                            match negated {
                                Some(n) => Some(EnumValue::Integer(n)),
                                None => {
                                    return Err(ParseError::from_id(
                                        DiagnosticId::EnumValueOutOfRange,
                                        ParseErrorKind::Unexpected,
                                        self.previous_span(),
                                    ));
                                }
                            }
                        } else {
                            return Err(ParseError::from_id(
                                DiagnosticId::EnumMemberValueNumber,
                                ParseErrorKind::Expected,
                                self.current_span(),
                            )
                            .with_arg("expected", "number"));
                        }
                    }
                    TokenKind::String(s) => {
                        self.advance();
                        Some(EnumValue::String(s))
                    }
                    _ => {
                        return Err(ParseError::from_id(
                            DiagnosticId::EnumMemberValue,
                            ParseErrorKind::Expected,
                            self.current_span(),
                        )
                        .with_arg("expected", "value"));
                    }
                }
            } else {
                None
            };

            let span = start.merge(self.previous_span());
            members.push(EnumMember {
                leading_trivia,
                annotations,
                name: member_name,
                value,
                span,
            });

            // A misplaced `functio` member reports its data-only diagnostic
            // rather than a missing separator before it.
            if !self.check_keyword_ident(TokenKind::Functio)
                && !self.consume_item_separator(&TokenKind::RBrace, "enum_members")?
            {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::EnumBodyEnd)?;

        Ok(StmtKind::Enum(EnumDecl { name, members }))
    }

    /// Parse a tagged union's shared-field prefix followed by its variants.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// union-decl := `discretio` ident generic-params? '{' shared-prefix? variant-list '}'
    /// shared-prefix := annotation+ field-decl (annotation* field-decl)*
    /// variant-list := variant (',' variant)*
    /// variant := ident ('{' field* '}')?
    /// field := type ident
    /// ```
    ///
    /// An annotation starts the shared-field region. Once that region has begun, an unannotated
    /// member is tried as a field; failed speculation restores cursor, node IDs, and diagnostics
    /// before trying a variant. Once any variant is read, the shared-field region never reopens.
    /// Variants use commas, but their payload fields form declaration blocks and reject commas.
    /// An empty payload vector means no payload fields; an empty shared-field list is retained.
    /// The grammar requires at least one variant, so a body with none is refused by name rather
    /// than retained as a variant-less union: `numquam` names the uninhabited type.
    /// Fields marked `@ commune` cannot be redeclared in a variant. Misplaced functions are
    /// consumed and diagnosed, not retained as union members; other failures propagate.
    fn parse_union_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Discretio)?;
        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params()?;
        self.reject_sum_type_implements()?;

        let body_start = self
            .expect_issue(&TokenKind::LBrace, DiagnosticId::UnionBodyStart)?
            .span;

        let mut shared_fields = Vec::new();
        let mut variants = Vec::new();
        let mut declaration_region_started = false;
        let mut parsing_variants = false;
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            if self.skip_sum_type_function(None)? {
                continue;
            }

            let mut variant_annotations = Vec::new();
            if !parsing_variants {
                let start = self.current_span();
                if self.check(&TokenKind::At) {
                    let annotations = self.parse_annotations()?;
                    if self.skip_sum_type_function(Some(start))? {
                        continue;
                    }
                    let has_shared = annotations.iter().any(|annotation| {
                        matches!(
                            &annotation.kind,
                            AnnotationKind::Statement(stmt)
                                if stmt.family == Some(AnnotationFamily::Shared)
                        )
                    });
                    if has_shared || declaration_region_started {
                        let after_annots = self.checkpoint();
                        if let Ok(field) = self.parse_field_decl(false) {
                            declaration_region_started = true;
                            self.check_kernel_tier_target(&annotations);
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        if has_shared {
                            self.restore(after_annots);
                            self.check_kernel_tier_target(&annotations);
                            let field = self.parse_field_decl(false)?;
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        self.restore(after_annots);
                        variant_annotations = annotations;
                    } else {
                        let after_annots = self.checkpoint();
                        if let Ok(field) = self.parse_field_decl(false) {
                            declaration_region_started = true;
                            self.check_kernel_tier_target(&annotations);
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        self.restore(after_annots);
                        variant_annotations = annotations;
                    }
                } else if declaration_region_started {
                    let checkpoint = self.checkpoint();
                    if let Ok(field) = self.parse_field_decl(false) {
                        shared_fields.push(UnionField {
                            leading_trivia,
                            annotations: Vec::new(),
                            field,
                            span: start.merge(self.previous_span()),
                        });
                        continue;
                    }
                    self.restore(checkpoint);
                }
            } else if self.check(&TokenKind::At) {
                variant_annotations = self.parse_annotations()?;
            }

            parsing_variants = true;
            let start = self.current_span();
            let variant_name = self.parse_ident()?;

            let fields = if self.eat(&TokenKind::LBrace) {
                let mut fields = Vec::new();
                while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
                    let field_start = self.current_span();
                    let ty = self.parse_type()?;
                    let field_name = self.parse_ident()?;
                    if self.variant_redeclares_shared_field(field_name.name, &shared_fields) {
                        return Err(ParseError::from_id(
                            DiagnosticId::ParseUnionVariantRedeclaresSharedField,
                            ParseErrorKind::Expected,
                            field_name.span,
                        ));
                    }
                    let field_span = field_start.merge(self.previous_span());
                    fields.push(VariantField {
                        ty,
                        name: field_name,
                        span: field_span,
                    });
                    self.reject_declaration_block_comma("discretio_payload")?;
                }
                self.expect_issue(&TokenKind::RBrace, DiagnosticId::UnionVariantFieldsEnd)?;
                fields
            } else {
                Vec::new()
            };

            let span = start.merge(self.previous_span());
            variants.push(Variant {
                leading_trivia,
                annotations: variant_annotations,
                name: variant_name,
                fields,
                span,
            });

            // A misplaced `functio` member reports its data-only diagnostic
            // rather than a missing separator before it.
            if !self.check_keyword_ident(TokenKind::Functio)
                && !self.consume_item_separator(&TokenKind::RBrace, "discretio_variants")?
            {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::UnionBodyEnd)?;

        // WHY: the grammar requires at least one variant, and `numquam` is the
        // canonical uninhabited type. A variant-less union would be a second,
        // accidental one that zero-initialization cannot construct.
        if variants.is_empty() {
            return Err(ParseError::from_id(
                DiagnosticId::UnionRequiresVariant,
                ParseErrorKind::DeclarationInvalid,
                body_start.merge(self.previous_span()),
            ));
        }

        Ok(StmtKind::Union(UnionDecl {
            name,
            type_params,
            shared_fields,
            variants,
        }))
    }

    /// `ordo` and `discretio` are data only, so an `implet` clause on
    /// the header is rejected with a pointed diagnostic before the body.
    fn reject_sum_type_implements(&self) -> Result<(), ParseError> {
        if self.check_keyword_ident(TokenKind::Implet) {
            return Err(ParseError::from_id(
                DiagnosticId::SumTypeImplements,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }
        Ok(())
    }

    /// A `functio` inside a sum-type body is parsed whole so recovery
    /// resumes at the next member, then dropped with a pointed diagnostic.
    /// Returns `true` when a function member was consumed.
    /// `annotated_from` is the span where preceding member annotations began.
    fn skip_sum_type_function(&mut self, annotated_from: Option<Span>) -> Result<bool, ParseError> {
        if !self.check_keyword_ident(TokenKind::Functio) {
            return Ok(false);
        }
        let start = annotated_from.unwrap_or_else(|| self.current_span());
        self.parse_func_decl()?;
        self.errors.push(ParseError::from_id(
            DiagnosticId::SumTypeFunction,
            ParseErrorKind::DeclarationInvalid,
            start.merge(self.previous_span()),
        ));
        self.eat(&TokenKind::Comma);
        Ok(true)
    }

    /// Whether a payload name collides with a shared field explicitly marked `@ commune`.
    ///
    /// Unmarked shared fields are not covered by this check; all symbols use this parse's interner.
    fn variant_redeclares_shared_field(
        &self,
        field_name: radix_lexer::Symbol,
        shared_fields: &[UnionField],
    ) -> bool {
        shared_fields.iter().any(|shared| {
            shared.field.name.name == field_name
                && shared
                    .annotations
                    .iter()
                    .any(|annotation| self.annotation_is_shared(annotation))
        })
    }

    /// Recognize only the normalized, argument-free statement marker `@ commune`.
    ///
    /// A braced annotation or a statement annotation with arguments does not count as this marker.
    fn annotation_is_shared(&self, annotation: &Annotation) -> bool {
        matches!(
            &annotation.kind,
            AnnotationKind::Statement(statement)
                if statement.args.is_empty()
                    && AnnotationFamily::from_symbol(statement.name.name, &self.interner)
                        == Some(AnnotationFamily::Shared)
        )
    }

    // IMPORT DECLARATIONS

    /// Parse a source import declaration.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// import-decl := `importa` (`ex` string `publica`? import-kind? | import-record)
    /// import-kind := `sit` ident | `sit` `{` import-value-binding (`,` ...)* `}`
    ///              | ident (`ut` ident)? | '*' `ut` ident
    ///              | `fixum` import-value-binding (`,` import-value-binding)* `,`?
    /// import-value-binding := ident (`ut` ident)?
    /// ```
    ///
    /// The parser only records the import specifier, visibility, binding
    /// shape, and authored clause, plus an optional validated target word.
    /// After `importa`, untargeted `{ ... }` uses the record form; all other
    /// forms use the source-string tail. Both produce one `ImportDecl`, with
    /// private visibility when omitted and source-order selective bindings. The
    /// `sit` shapes are canonical; the unmarked name, `* ut`, and `fixum` tails
    /// stay accepted for one migration window and are marked retired in
    /// `ImportClause` so lowering can warn. Target `None` denotes a normal
    /// Faber import, not a target awaiting inference. Package/library resolution
    /// later interprets the path; this routine does not load it or test target
    /// availability.
    fn parse_import_decl(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Importa)?;

        let target = self.parse_import_target()?;
        let (path, visibility, kind, clause) = if target.is_none() && self.check(&TokenKind::LBrace)
        {
            self.parse_import_record()?
        } else {
            self.parse_import_sugar(target.is_some())?
        };

        let span = start.merge(self.previous_span());
        Ok(StmtKind::Import(ImportDecl {
            path,
            visibility,
            kind,
            clause,
            target,
            span,
        }))
    }

    /// Whether lookahead `offset` starts a target-import slot: a plain word (not an active reader
    /// keyword) directly followed by the specifier string,
    /// where `from` / `{` would otherwise stand (`import python "math" m`).
    fn at_import_target_slot(&self, offset: usize) -> bool {
        matches!(self.peek_at(offset).kind, TokenKind::Ident(_))
            && self.keyword_ident_at(offset).is_none()
            && matches!(self.peek_at(offset + 1).kind, TokenKind::String(_))
    }

    /// Parse the optional target word of a target-native import.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// target-import := `importa` target string `publica`? import-kind
    /// ```
    ///
    /// The target word is a target CLI name, contextual in this slot only and
    /// never translated. A word that names no target is `PARSE050
    /// import_target_unknown` with a did-you-mean over the target names. `None` means the slot was
    /// not present and consumes nothing; `Some` retains the authored name and span. Recognizing a
    /// target does not establish that a backend is compiled in or supports this import.
    fn parse_import_target(&mut self) -> Result<Option<Ident>, ParseError> {
        if !self.at_import_target_slot(0) {
            return Ok(None);
        }
        let word = self.parse_ident()?;
        let spelled = self.interner.resolve(word.name).to_owned();
        if radix_target::Target::from_import_word(&spelled).is_none() {
            let mut error =
                Self::invalid_import_error_at(DiagnosticId::ImportTargetUnknown, word.span)
                    .with_arg("target", spelled.clone());
            if let Some(near) = radix_target::Target::nearest_import_word(&spelled) {
                error = error.with_arg("suggestion", near);
            }
            return Err(error);
        }
        Ok(Some(word))
    }

    /// Parse an import tail, retaining its authored binding clause. Untargeted
    /// tails start with `ex` and may infer the binding; targeted tails require one.
    /// `sit` marks a named or braced binding. Bare and `fixum` tails are legacy.
    /// A private same-line `sit fixum` at EOF is an incomplete legacy selector:
    /// leave `fixum` for the list parser to diagnose the missing member.
    fn parse_import_sugar(
        &mut self,
        targeted: bool,
    ) -> Result<(radix_lexer::Symbol, Visibility, ImportKind, ImportClause), ParseError> {
        if !targeted {
            self.expect_keyword_ident(TokenKind::Ex)?;
        }

        let path = self.parse_string()?;
        let path_span = self.previous_span();
        if self.interner.resolve(path).is_empty() {
            return Err(Self::invalid_import_error_at(
                DiagnosticId::ImportNameInferenceFailed,
                path_span,
            ));
        }

        if self.check_keyword_ident(TokenKind::Privata) {
            return Err(Self::removed_import_visibility_error(self.current_span()));
        }
        let explicit_visibility = self.check_keyword_ident(TokenKind::Publica);
        let visibility = if self.eat_keyword_ident(TokenKind::Publica) {
            Visibility::Public
        } else {
            Visibility::Private
        };

        if !targeted
            && !explicit_visibility
            && self.check_keyword_ident(TokenKind::Sit)
            && self.keyword_ident_at(1) == Some(TokenKind::Fixum)
            && self.peek_at(2).kind == TokenKind::Eof
            && !self.raw_newline_between_words(0, 1)
        {
            self.advance();
        }

        let (kind, clause) =
            if self.check_keyword_ident(TokenKind::Sit) && self.import_let_starts_binding() {
                self.eat_keyword_ident(TokenKind::Sit);
                if self.eat(&TokenKind::LBrace) {
                    (
                        ImportKind::Selective {
                            members: self.parse_braced_selective_import_members()?,
                        },
                        ImportClause::Bind,
                    )
                } else {
                    let name = self.parse_decl_name()?;
                    if self.check(&TokenKind::Comma) {
                        return Err(self.import_selective_braces_error());
                    }
                    (
                        ImportKind::Named {
                            name,
                            alias: None,
                            inferred: false,
                        },
                        ImportClause::Bind,
                    )
                }
            } else if !self.raw_newline_before_next_word() && self.check(&TokenKind::LBrace) {
                return Err(self.import_selective_braces_error());
            } else if self.eat(&TokenKind::Star) {
                self.expect_keyword_ident(TokenKind::Ut)?;
                let alias = self.parse_ident()?;
                (ImportKind::Wildcard { alias }, ImportClause::Wildcard)
            } else if self.check_keyword_ident(TokenKind::Fixum)
                && self.import_const_starts_selective_list()
            {
                self.eat_keyword_ident(TokenKind::Fixum);
                (
                    ImportKind::Selective {
                        members: self.parse_selective_import_members()?,
                    },
                    ImportClause::Const,
                )
            } else if Self::is_import_binding_name(&self.peek().kind)
                && !self.at_following_import_decl()
                // An entry keyword opens the following statement; `main async` and `main args x`
                // must not read `main` as the binding because a posture or clause word follows.
                && !matches!(self.keyword_ident_at(0), Some(TokenKind::Incipit))
                && !self.at_declaration_head()
                && (explicit_visibility || !self.import_binding_continues_expression())
                && (explicit_visibility || !matches!(self.peek().kind, TokenKind::Tag))
            {
                let name = self.parse_decl_name()?;
                let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                    Some(self.parse_ident()?)
                } else {
                    None
                };
                (
                    ImportKind::Named {
                        name,
                        alias,
                        inferred: false,
                    },
                    ImportClause::Bare,
                )
            } else if targeted {
                // A target specifier is the target's own module name; Faber never
                // infers a binding from it.
                return Err(Self::invalid_import_error_at(
                    DiagnosticId::ImportTargetBindingRequired,
                    self.current_span(),
                ));
            } else {
                let name = self.infer_import_name(path, path_span)?;
                (
                    ImportKind::Named {
                        name,
                        alias: None,
                        inferred: true,
                    },
                    ImportClause::Omitted,
                )
            };

        Ok((path, visibility, kind, clause))
    }

    /// Parse an untargeted braced import record into the same path/visibility/kind as sugar.
    ///
    /// A source field is required; omitted visibility is private and an omitted name is inferred
    /// from the source. A wildcard alias excludes named/alias fields. Field spellings are
    /// reader-surface identities; unknown/repeated fields and trailing commas fail rather than
    /// silently accepting a last-wins record. Selective imports have no record representation here.
    /// The authored clause is always the record form, never a retired sugar tail.
    fn parse_import_record(
        &mut self,
    ) -> Result<(radix_lexer::Symbol, Visibility, ImportKind, ImportClause), ParseError> {
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::ImportRecordStart)?;

        let mut path = None;
        let mut path_span = None;
        let mut visibility = Visibility::Private;
        let mut name = None;
        let mut alias = None;
        let mut wildcard_alias = None;
        let mut seen_fields = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field = self.parse_import_field_name()?;
            let field_name = self.interner.resolve(field.name).to_owned();
            self.expect_issue(&TokenKind::Eq, DiagnosticId::ImportFieldValueSeparator)?;

            // WHY: unknown names error below on first sight, so a repeat here
            // is always a known field; last-wins would silently drop the first.
            if seen_fields.contains(&field.name) {
                return Err(Self::invalid_import_error_at(
                    DiagnosticId::DuplicateImportField,
                    field.span,
                )
                .with_arg("field", field_name));
            }
            seen_fields.push(field.name);

            // Field names are keyword identities resolved through the reader
            // pack, so only the active locale's own words are accepted.
            match self.import_field_identity(&field_name) {
                Some(radix_lexer::KeywordId::Ex) => {
                    path = Some(self.parse_string()?);
                    path_span = Some(self.previous_span());
                }
                Some(radix_lexer::KeywordId::Visibilitas) => {
                    visibility = self.parse_import_visibility_value()?;
                }
                Some(radix_lexer::KeywordId::Nomen) => {
                    name = Some(self.parse_decl_name()?);
                }
                Some(radix_lexer::KeywordId::Ut) => {
                    alias = Some(self.parse_ident()?);
                }
                Some(radix_lexer::KeywordId::Omnia) => {
                    wildcard_alias = Some(self.parse_ident()?);
                }
                _ => return Err(self.unknown_import_field_error(&field_name, field.span)),
            }

            if !self.consume_item_separator(&TokenKind::RBrace, "import_fields")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ImportRecordEnd)?;

        let Some(path) = path else {
            return Err(self.invalid_import_error(DiagnosticId::MissingImportSource));
        };
        let path_span = path_span.unwrap_or_else(|| self.previous_span());

        let kind = if let Some(wildcard_alias) = wildcard_alias {
            if name.is_some() || alias.is_some() {
                return Err(self.invalid_import_error(DiagnosticId::MixedWildcardAndNamedImport));
            }
            ImportKind::Wildcard {
                alias: wildcard_alias,
            }
        } else {
            let inferred = name.is_none();
            let name = match name {
                Some(name) => name,
                None => self.infer_import_name(path, path_span)?,
            };
            ImportKind::Named {
                name,
                alias,
                inferred,
            }
        };

        Ok((path, visibility, kind, ImportClause::Record))
    }

    /// Read a record-field spelling without canonicalizing it before the locale check.
    ///
    /// Dedicated `Ex`/`Ut` tokens are projected to the active surface; other words retain their
    /// authored symbols so `unknown_import_field_error` can distinguish wrong-locale spellings.
    fn parse_import_field_name(&mut self) -> Result<Ident, ParseError> {
        let token = self.advance_non_keyword();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => Ok(Ident { name: sym, span }),
            TokenKind::Ex => {
                Ok(self.keyword_ident(&self.keyword_surface(radix_lexer::KeywordId::Ex), span))
            }
            TokenKind::Ut => {
                Ok(self.keyword_ident(&self.keyword_surface(radix_lexer::KeywordId::Ut), span))
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::ImportFieldName,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("expected", "identifier")),
        }
    }

    /// The keyword identity an import record field word claims on the active
    /// reader surface, if any.
    ///
    /// Resolves through the pack (`from` is `ex` in en), so a word the pack does
    /// not declare for one of the five field identities claims nothing.
    fn import_field_identity(&self, word: &str) -> Option<radix_lexer::KeywordId> {
        let key = self.keyword_claim_id_for_text(word)?;
        IMPORT_FIELD_KEYS
            .iter()
            .copied()
            .find(|field| *field == key)
    }

    /// `unknown_import_field`, or `wrong_locale_import_field` when the word is
    /// a foreign locale's import field spelling (canonical Latin or another installed pack).
    fn unknown_import_field_error(&self, word: &str, span: radix_lexer::Span) -> ParseError {
        let mut candidates = Vec::new();
        if self.keyword_surface == KeywordSurfaceMode::PackAuthoritative
            && let Some(latin) = IMPORT_FIELD_KEYS
                .iter()
                .copied()
                .find(|field| field.canonical_key() == word)
        {
            candidates.push(latin);
        }
        for id in radix_lexer::lookup_foreign_import_field_surfaces(word) {
            if !candidates.contains(&id) {
                candidates.push(id);
            }
        }
        let mut resolved = candidates.into_iter().filter_map(|id| {
            let expected = self.expected_keyword_surface_for_hint(id.canonical_key())?;
            (expected != word).then_some(expected)
        });
        if let Some(expected) = resolved.next()
            && resolved.next().is_none()
        {
            return Self::invalid_import_error_at(DiagnosticId::WrongLocaleImportField, span)
                .with_arg("field", word)
                .with_arg("expected", expected);
        }
        Self::invalid_import_error_at(DiagnosticId::UnknownImportField, span)
    }

    /// Read the sole explicit visibility value, `publica`; omission elsewhere means private.
    fn parse_import_visibility_value(&mut self) -> Result<Visibility, ParseError> {
        if self.eat_keyword_ident(TokenKind::Publica) {
            Ok(Visibility::Public)
        } else {
            Err(self.invalid_import_error(DiagnosticId::InvalidImportVisibility))
        }
    }

    /// Whether the token after a source starts the canonical `sit` import shape rather than a
    /// following local declaration. Braced patterns are distinct except when their closing brace
    /// is followed by a binding store. A normal typed `sit` declaration has two name-shaped slots
    /// after its keyword and is left for the statement parser.
    fn import_let_starts_binding(&self) -> bool {
        if self.peek_at(1).kind == TokenKind::LBrace {
            let mut offset = 2;
            let mut depth = 1_u32;
            while depth > 0 {
                match &self.peek_at(offset).kind {
                    TokenKind::LBrace => depth += 1,
                    TokenKind::RBrace => depth -= 1,
                    TokenKind::Eof => return false,
                    _ => {}
                }
                offset += 1;
            }
            return !matches!(
                &self.peek_at(offset).kind,
                TokenKind::Assign
                    | TokenKind::ConversioAssign
                    | TokenKind::ConversioShapedAssign
                    | TokenKind::AwaitAssign
            );
        }

        Self::is_import_binding_name(&self.peek_at(1).kind)
            && (self.raw_newline_between_words(1, 2)
                || !Self::is_import_binding_name(&self.peek_at(2).kind))
    }

    /// Parse the members inside a canonical braced selective-import pattern. This mirrors the
    /// existing flat object binding pattern: nonempty, comma-separated, no rest member, and no
    /// trailing comma. An alias names the local binding while the first identifier remains the
    /// exported member name.
    fn parse_braced_selective_import_members(
        &mut self,
    ) -> Result<Vec<ImportValueBinding>, ParseError> {
        let mut members = Vec::new();
        if self.check(&TokenKind::RBrace) {
            return Err(self.invalid_import_error(DiagnosticId::ParseSelectiveImportMissingMember));
        }
        loop {
            if self.check_keyword_ident(TokenKind::Ceteri) {
                return Err(self.invalid_import_error(DiagnosticId::SelectiveImportRestRefused));
            }
            members.push(self.parse_import_value_binding()?);
            if !self.eat(&TokenKind::Comma) {
                if self.check(&TokenKind::Star) {
                    return Err(
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    );
                }
                if Self::is_import_binding_name(&self.peek().kind) && !self.is_import_alias_marker()
                {
                    return Err(self.missing_import_separator_error());
                }
                break;
            }
            if self.check(&TokenKind::RBrace) {
                return Err(self.invalid_import_error(DiagnosticId::SelectiveImportTrailingComma));
            }
        }
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SelectiveImportPatternEnd)?;
        Ok(members)
    }

    /// Whether the word after an import source opens the next import
    /// (`importa ex …` / `importa {`) rather than naming this one's binding.
    ///
    /// Without this, a default-named import followed by another import
    /// could swallow the next line's `importa` as its binding. This non-consuming lookahead also
    /// recognizes a following target-native import, not just the two untargeted forms.
    fn at_following_import_decl(&self) -> bool {
        self.check_keyword_ident(TokenKind::Importa)
            && (self.keyword_ident_at(1) == Some(TokenKind::Ex)
                || self.peek_at(1).kind == TokenKind::LBrace
                || self.at_import_target_slot(1))
    }

    /// Whether the current word opens a declaration rather than naming a bare import binding.
    ///
    /// These heads are keyword identities spelled as identifiers, so the bare binding slot would
    /// otherwise accept one as its name. A following declaration name that claims a token-bearing
    /// keyword (`kernel at …`, `class at …`, `mut at ← …`) also makes the continuation lookahead
    /// read the pair as a following declaration, leaving the head word and destroying the
    /// declaration's remainder. Keyword-named sugar bindings remain expressible through the
    /// canonical `sit`-marked form. `importa` is excluded separately by
    /// [`Self::at_following_import_decl`].
    fn at_declaration_head(&self) -> bool {
        self.at_answer_decl_head()
            || matches!(
                self.current_keyword_ident(),
                Some(
                    TokenKind::Discretio
                        | TokenKind::Fixum
                        | TokenKind::Varia
                        | TokenKind::De
                        | TokenKind::Functio
                        | TokenKind::Nucleum
                        | TokenKind::Genus
                        | TokenKind::Implendum
                        | TokenKind::Ordo
                        | TokenKind::Sit
                        | TokenKind::Typus
                        | TokenKind::Schema
                        | TokenKind::Proba
                        | TokenKind::Probandum
                )
            )
    }

    /// Whether a token may occupy an import binding name slot.
    ///
    /// Word-shaped tokens are candidates; dedicated keywords follow declaration-name policy.
    /// The eventual `parse_decl_name` call still checks contextual ownership. `ut` is excluded
    /// separately in the selective member parser, where it is the alias marker.
    fn is_import_binding_name(kind: &TokenKind) -> bool {
        match kind {
            TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::Tag => true,
            kind => keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind).is_some(),
        }
    }

    /// Whether a `fixum` keyword after the import source opens a selective
    /// member list instead of starting a following `fixum` statement.
    ///
    /// The following-statement reading wins when the token after `fixum` is a
    /// name followed by an expression continuation (`sit count ← …`, typed
    /// declarations, postfix access). The selective reading wins when the list
    /// is closed or continued (`fixum` at EOF, `fixum dic,`), a wildcard or
    /// orphaned `ut` member is attempted, or the first member is followed by
    /// an alias or a declaration keyword.
    fn import_const_starts_selective_list(&self) -> bool {
        match &self.peek_at(1).kind {
            TokenKind::Eof | TokenKind::Comma | TokenKind::Star | TokenKind::Ut => true,
            // `ut` lexes as an identifier and claims the alias marker by
            // identity; a spelled `fixum … ut …` is a member with no name.
            TokenKind::Ident(_) if self.keyword_ident_at(1) == Some(TokenKind::Ut) => true,
            kind if Self::is_import_binding_name(kind) => match &self.peek_at(2).kind {
                TokenKind::Ut | TokenKind::Eof | TokenKind::Comma | TokenKind::Star => true,
                TokenKind::Ident(_) => self.keyword_ident_at(2).is_some(),
                _ => false,
            },
            _ => false,
        }
    }

    /// Parse a nonempty selective binding list after its `fixum` introducer.
    ///
    /// Unlike delimited item lists, this list permits a trailing comma before a following
    /// declaration or EOF. After a comma, keyword lookahead ends the list instead of consuming
    /// that declaration. Wildcard mixing, missing members, and missing commas have import-specific
    /// or shared item-list diagnostics; no names are resolved here.
    fn parse_selective_import_members(&mut self) -> Result<Vec<ImportValueBinding>, ParseError> {
        let mut members = Vec::new();
        loop {
            if members.is_empty() && !Self::is_import_binding_name(&self.peek().kind) {
                // The first member is mandatory; an empty list is malformed.
                return Err(match self.peek().kind {
                    TokenKind::Star => {
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    }
                    _ => self.invalid_import_error(DiagnosticId::ParseSelectiveImportMissingMember),
                });
            }
            members.push(self.parse_import_value_binding()?);
            if !self.eat(&TokenKind::Comma) {
                if matches!(self.peek().kind, TokenKind::Star) {
                    return Err(
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    );
                }
                if self.import_value_member_starts_here() {
                    return Err(self.missing_import_separator_error());
                }
                break;
            }
            if !self.import_value_member_starts_here() {
                break; // trailing comma
            }
        }
        Ok(members)
    }

    /// Whether the current token can start another selective member after a
    /// comma. Keywords are excluded so a following declaration is not consumed
    /// as a member after a trailing comma; `*` is admitted so a wildcard
    /// attempt inside the list reports the structured mixing diagnostic.
    fn import_value_member_starts_here(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Ident(sym) => self
                .keyword_claim_key(*sym)
                .and_then(lookup_keyword_spec)
                .is_none(),
            TokenKind::Underscore(_) | TokenKind::Star => true,
            _ => false,
        }
    }

    /// Parse one selective member and optional alias, retaining a span over both names.
    /// `alias == None` means the imported name is also the local binding name.
    fn parse_import_value_binding(&mut self) -> Result<ImportValueBinding, ParseError> {
        let start = self.current_span();
        let name = self.parse_import_value_binding_name()?;
        let alias = if self.eat_keyword_ident(TokenKind::Ut) {
            Some(self.parse_import_value_binding_name()?)
        } else {
            None
        };
        let span = start.merge(self.previous_span());
        Ok(ImportValueBinding { name, alias, span })
    }

    /// Read a declaration-name slot except `ut` (the alias marker) and wildcard mixing.
    /// Keyword-shaped names otherwise follow the shared declaration-name policy.
    fn parse_import_value_binding_name(&mut self) -> Result<Ident, ParseError> {
        let kind = &self.peek().kind;
        if matches!(kind, TokenKind::Star) {
            return Err(self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing));
        }
        if self.is_import_alias_marker() || !Self::is_import_binding_name(kind) {
            return Err(self.invalid_import_error(DiagnosticId::SelectiveImportBindingExpected));
        }
        self.parse_decl_name()
    }

    /// Whether the current token is the `ut` alias marker — as a dedicated
    /// token or by keyword identity — which is not a legal member name.
    fn is_import_alias_marker(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ut) || self.keyword_ident_at(0) == Some(TokenKind::Ut)
    }

    /// Whether the token after a candidate import binding continues an
    /// expression, making the identifier the start of a following statement.
    ///
    /// A named binding is followed by `ut` (alias), a keyword or `@` (next
    /// declaration), or EOF. A continuation token (member access, call, indexing, operators,
    /// assignment) or an ordinary identifier means the word belongs to a
    /// following statement, so the import binding is inferred from the path
    /// instead.
    fn import_binding_continues_expression(&self) -> bool {
        if self.at_answer_decl_head_at(1) {
            return false;
        }
        match &self.peek_at(1).kind {
            TokenKind::Ut | TokenKind::Eof | TokenKind::At | TokenKind::Tag => false,
            TokenKind::Ident(sym) => {
                let Some(latin) = self.keyword_claim_key(*sym) else {
                    return true;
                };
                lookup_keyword_spec(latin)
                    .and_then(|spec| spec.token_kind.as_ref())
                    .is_none()
            }
            _ => true,
        }
    }

    /// Infer and intern a normal import's binding from the last slash/colon-delimited segment.
    ///
    /// Removes trailing `.fab` suffixes, then applies the local character and canonical-keyword
    /// checks below. The inferred name uses the source string's span, since no name token exists.
    /// Invalid/empty names return `import_name_inference_failed`; no filesystem lookup occurs.
    fn infer_import_name(
        &mut self,
        path: radix_lexer::Symbol,
        span: radix_lexer::Span,
    ) -> Result<Ident, ParseError> {
        let path_text = self.interner.resolve(path).to_owned();
        let segment = path_text
            .rsplit('/')
            .next()
            .and_then(|segment| segment.rsplit(':').next())
            .unwrap_or(&path_text)
            .trim_end_matches(".fab")
            .to_owned();

        if !Self::valid_inferred_import_name(&segment)
            || Self::inferred_import_name_is_reserved(&segment)
        {
            return Err(Self::invalid_import_error_at(
                DiagnosticId::ImportNameInferenceFailed,
                span,
            )
            .with_arg("path", path_text.clone()));
        }

        Ok(Ident {
            name: self.interner.intern(&segment),
            span,
        })
    }

    /// Accept a nonempty Unicode alphabetic/underscore head and alphanumeric/underscore tail.
    /// This local inference predicate is not a fresh lexer pass over the candidate name.
    fn valid_inferred_import_name(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        (first == '_' || first.is_alphabetic()) && chars.all(|ch| ch == '_' || ch.is_alphanumeric())
    }

    /// Check canonical registry words against declaration-name policy, not active-pack spellings.
    fn inferred_import_name_is_reserved(name: &str) -> bool {
        lookup_keyword_spec(name)
            .and_then(|spec| spec.token_kind.as_ref())
            .is_some_and(|kind| {
                keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind).is_none()
            })
    }

    /// Construct an import error at the next non-trivia token without consuming or recording it.
    fn invalid_import_error(&self, id: DiagnosticId) -> ParseError {
        Self::invalid_import_error_at(id, self.current_span())
    }

    fn import_selective_braces_error(&self) -> ParseError {
        let mut error = self.invalid_import_error(DiagnosticId::ImportSelectiveBracesRequired);
        for keyword in [
            radix_lexer::KeywordId::Importa,
            radix_lexer::KeywordId::Ex,
            radix_lexer::KeywordId::Sit,
        ] {
            error = error.with_arg(keyword.canonical_key(), self.keyword_surface(keyword));
        }
        error
    }

    /// Use the common item-list failure shape while identifying the undelimited selective list.
    fn missing_import_separator_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ItemListMissingSeparator,
            ParseErrorKind::Expected,
            self.current_span(),
        )
        .with_arg("family", "item_list")
        .with_arg("position", "selective_import_members")
        .with_arg("expected", "comma between items")
    }

    /// Attach an import diagnostic identity to an explicit source span for caller-owned recovery.
    fn invalid_import_error_at(id: DiagnosticId, span: radix_lexer::Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::ImportInvalid, span)
    }

    /// Diagnose the removed explicit-private import marker; privacy is now the omitted default.
    fn removed_import_visibility_error(span: radix_lexer::Span) -> ParseError {
        Self::invalid_import_error_at(DiagnosticId::ImportPrivateRemoved, span)
    }

    // ANNOTATIONS

    /// Parse zero or more `@` annotations, preserving their order and source spans.
    ///
    /// Known CLI/package annotations are parsed into structured `AST` variants so
    /// `faber` can build command metadata without reparsing token payloads.
    /// Unknown sugar annotations remain token-backed statements, and unknown braced annotations
    /// remain parsed field records for later consumers. An empty vector means no annotation was
    /// present.
    /// Bare forms needing line termination are checked against raw newlines, not trivia-skipping
    /// peeks. Duplicate kernel markers return errors after the stack is read; other annotation-
    /// family compatibility checks are left to consumers.
    pub(super) fn parse_annotations(&mut self) -> Result<Vec<Annotation>, ParseError> {
        let mut annotations = Vec::new();

        while self.check(&TokenKind::At) {
            let start = self.current_span();
            self.advance();

            let kind = self.parse_annotation_kind()?;
            let span = start.merge(self.previous_span());

            self.require_newline_after_bare_annotation(&kind)?;
            annotations.push(Annotation { kind, span });
        }

        self.check_kernel_annotation_conflicts(&annotations)?;
        Ok(annotations)
    }

    /// Require a physical newline after forms classified as bare sugar, unless at EOF.
    ///
    /// Trivia-skipping keyword lookahead can already see the declaration on the same line; it
    /// cannot prove the annotation ended. Scan raw trivia so a declaration is not silently taken
    /// as an annotation terminator. Payload/braced forms use their own termination rules.
    fn require_newline_after_bare_annotation(
        &mut self,
        kind: &AnnotationKind,
    ) -> Result<(), ParseError> {
        if !self.annotation_is_bare_sugar(kind)
            || self.is_at_end()
            || self.raw_newline_before_next_word()
        {
            return Ok(());
        }
        Err(self
            .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
            .with_arg("context", self.bare_annotation_context(kind)))
    }

    /// Whether this form requires the additional raw-newline check after parsing its payload.
    ///
    /// Empty statement annotations and marker forms do; generic statement annotations with
    /// arguments, braced records, and the listed structured CLI/radix forms do not. This is a
    /// termination classification, not proof that the annotation has no payload: route and kernel
    /// forms also reach it. A structured kernel record is distinguished by its consumed `}`.
    fn annotation_is_bare_sugar(&self, kind: &AnnotationKind) -> bool {
        // Any annotation terminated by `}` (`@ publica {}`, `@ conversio {}`, `@ commune {}`,
        // `@ nucleum { … }`) is explicitly delimited and needs no physical newline after it.
        if matches!(
            self.tokens.get(self.pos.saturating_sub(1)).map(|t| &t.kind),
            Some(TokenKind::RBrace)
        ) {
            return false;
        }
        match kind {
            AnnotationKind::Statement(stmt) => stmt.args.is_empty(),
            AnnotationKind::Braced(_)
            | AnnotationKind::Cli(_)
            | AnnotationKind::Command(_)
            | AnnotationKind::Option(_)
            | AnnotationKind::Operand(_)
            | AnnotationKind::RadixTypeDomain(_)
            | AnnotationKind::RadixLane(_)
            | AnnotationKind::FaberDeprecated(_)
            | AnnotationKind::FaberDiagnostic(_) => false,
            AnnotationKind::Kernel(_) => true,
            // Markers (`@ publica`, `@ conversion`, …) carry no payload.
            _ => true,
        }
    }

    /// Canonical `@ name` context for the annotation-line diagnostic, using
    /// the same Latin family identity the AST keeps. Only bare-sugar kinds
    /// reach this helper.
    fn bare_annotation_context(&self, kind: &AnnotationKind) -> String {
        let name = match kind {
            AnnotationKind::Statement(stmt) => self.interner.resolve(stmt.name.name),
            AnnotationKind::Kernel(_) => AnnotationFamily::Kernel.canonical_name(),
            AnnotationKind::Public => AnnotationFamily::Public.canonical_name(),
            AnnotationKind::Protected => AnnotationFamily::Protected.canonical_name(),
            AnnotationKind::Private => AnnotationFamily::Private.canonical_name(),
            AnnotationKind::Internal => AnnotationFamily::Internal.canonical_name(),
            AnnotationKind::Conversion => AnnotationFamily::Conversion.canonical_name(),
            AnnotationKind::Route(_) => AnnotationFamily::Route.canonical_name(),
            _ => "annotation",
        };
        format!("@ {name}")
    }

    /// Parse the payload of `@ ad '<route>'` after the annotation name.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// adAnnotation := `@` `ad` asciiLiteral NEWLINE (annotation NEWLINE)* functioDecl
    /// ```
    ///
    /// Only exact `AsciiString` routes are accepted: `@ ad sed "…"` returns a named unsupported-
    /// pattern diagnostic. The next non-trivia token must start `functio` or another annotation;
    /// this helper does not follow a remaining stack to validate its eventual declaration.
    /// Top-level placement, handler shape, and reserved-route checks belong to semantic analysis.
    fn parse_route_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        if self.next_word_is("sed") {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerPatternRouteDeferred));
        }
        let TokenKind::AsciiString(route) = self.peek().kind else {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRoute));
        };
        let route_span = self.current_span();
        self.advance();
        self.expect_annotation_end("unexpected token after @ ad")?;
        if !self.check(&TokenKind::At) && self.current_keyword_ident() != Some(TokenKind::Functio) {
            return Err(
                self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRequiresFunction)
            );
        }
        Ok(AnnotationKind::Route(RouteAnnotation {
            route,
            route_span,
            head_form: false,
            external: false,
        }))
    }

    /// Parse a generic annotation record after its normalized family name, entering at `{`.
    ///
    /// Fields stay in source order; duplicates and unknown keys are retained for schema consumers.
    /// A small family/key table selects type syntax before the expression fallback, while
    /// `annotatio.target` has a dedicated representation. Empty records are valid syntax here;
    /// separators and delimiters still use the common strict item-list rules.
    fn parse_braced_annotation(&mut self, name: Ident) -> Result<AnnotationKind, ParseError> {
        let family = AnnotationFamily::from_symbol(name.name, &self.interner);
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::AnnotationFieldsStart)?;

        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field_start = self.current_span();
            let field_name = self.parse_annotation_field_name(family)?;
            let field_key = AnnotationFieldKey::from_symbol(field_name.name, &self.interner);
            self.expect_issue(&TokenKind::Eq, DiagnosticId::AnnotationFieldValueSeparator)?;

            let value = if family == Some(AnnotationFamily::Annotation)
                && field_key == Some(AnnotationFieldKey::Target)
            {
                self.parse_annotation_target_value()?
            } else if Self::braced_annotation_field_uses_type(family, field_key) {
                AnnotationFieldValue::Type(self.parse_type()?)
            } else {
                if matches!(
                    (family, field_key),
                    (
                        Some(AnnotationFamily::Option | AnnotationFamily::Operand),
                        Some(
                            AnnotationFieldKey::Default
                                | AnnotationFieldKey::Global
                                | AnnotationFieldKey::Rest
                                | AnnotationFieldKey::Description
                                | AnnotationFieldKey::Short
                                | AnnotationFieldKey::Long
                        ),
                    ) | (
                        Some(
                            AnnotationFamily::Cli
                                | AnnotationFamily::Command
                                | AnnotationFamily::Json
                        ),
                        Some(AnnotationFieldKey::Name),
                    ) | (
                        Some(AnnotationFamily::Contract),
                        Some(AnnotationFieldKey::Target),
                    ) | (
                        Some(AnnotationFamily::Unimplemented | AnnotationFamily::Translate),
                        Some(AnnotationFieldKey::Target),
                    ) | (
                        Some(AnnotationFamily::Unimplemented),
                        Some(AnnotationFieldKey::Reason),
                    ) | (
                        Some(AnnotationFamily::Translate),
                        Some(AnnotationFieldKey::Method | AnnotationFieldKey::Template),
                    ) | (
                        Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                        Some(AnnotationFieldKey::Lane),
                    )
                ) {
                    self.seal_annotation_value_word()?;
                }
                let mut expr = self.parse_expression()?;
                if matches!(
                    (family, field_key),
                    (
                        Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                        Some(AnnotationFieldKey::Lane)
                    )
                ) && let ExprKind::Literal(Literal::String(sym)) = &mut expr.kind
                {
                    let source = self.interner.resolve(*sym);
                    if let Some(id) = self.annotation_enum_identity_for_text(
                        source,
                        expr.span,
                        &[
                            radix_lexer::KeywordId::Air,
                            radix_lexer::KeywordId::Mir,
                            radix_lexer::KeywordId::HirDirect,
                        ],
                    )? {
                        *sym = self.interner.intern(id.canonical_key());
                    }
                }
                AnnotationFieldValue::Expr(Box::new(expr))
            };

            let span = field_start.merge(self.previous_span());
            fields.push(AnnotationField {
                name: field_name,
                key: field_key,
                value,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RBrace, "annotation_fields")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::AnnotationFieldsEnd)?;
        Ok(AnnotationKind::Braced(BracedAnnotation {
            name,
            family,
            fields,
        }))
    }

    /// Whether a normalized family/key pair must enter the type grammar instead of expressions.
    /// This table is syntactic routing only, not a complete annotation schema or validity check.
    fn braced_annotation_field_uses_type(
        family: Option<AnnotationFamily>,
        field_key: Option<AnnotationFieldKey>,
    ) -> bool {
        matches!(
            (family, field_key),
            (
                Some(AnnotationFamily::Option | AnnotationFamily::Operand),
                Some(AnnotationFieldKey::Type),
            ) | (
                Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                Some(AnnotationFieldKey::Allowed),
            )
        )
    }

    /// Parse `@ annotatio { target = … }` values.
    ///
    /// Bare targets, including keyword `functio`, become unparameterized named-type values;
    /// string-started values are rejected. This gives schema consumers an attachment
    /// target without treating a keyword as an ordinary expression. Unknown target names are
    /// not rejected here; only tokens outside these shapes return `annotatio_unknown_target`.
    ///
    /// The word is locale-sealed: a spelling that resolves to a keyword identity under any
    /// surface (pack claim, registry row, foreign attachment table) but differs from the active
    /// spelling reports `wrong_locale_annotation_field`, while the active `functio`/`field`
    /// spellings intern their canonical identity for the shared decoder.
    fn parse_annotation_target_value(&mut self) -> Result<AnnotationFieldValue, ParseError> {
        if self.check_keyword_ident(TokenKind::Functio) {
            let span = self.peek().span;
            self.advance();
            let name = self.keyword_ident_id(radix_lexer::KeywordId::Functio, span);
            return Ok(self.named_type_annotation_value(name));
        }
        if matches!(
            self.peek().kind,
            TokenKind::String(_) | TokenKind::AsciiString(_)
        ) {
            return Err(self.invalid_annotation_error(DiagnosticId::ParseAnnotatioUnknownTarget));
        }
        if matches!(
            self.peek().kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_)
        ) {
            let name = self.parse_ident()?;
            let name = self.sealed_annotation_target_ident(name)?;
            return Ok(self.named_type_annotation_value(name));
        }
        Err(self.invalid_annotation_error(DiagnosticId::ParseAnnotatioUnknownTarget))
    }

    /// Seal one authored `annotatio.target` word against the active reader surface.
    ///
    /// The resolution chain is the pack claim, then the registry spec (an undeclared
    /// Latin spelling under a translated pack), then the foreign attachment-surface table
    /// (an undeclared non-Latin spelling under `la`); a claim that yields no keyword id
    /// falls through to the later stages. A word no stage recognizes stays pass-through for
    /// the later `annotatio_unknown_target` refusal. Only the real attachment targets
    /// `functio`/`field` intern their canonical identity when the authored spelling matches;
    /// every other keyword stays authored so both locales refuse it identically.
    fn sealed_annotation_target_ident(&mut self, name: Ident) -> Result<Ident, ParseError> {
        let authored = self.interner.resolve(name.name).to_owned();
        let Some(id) = self
            .keyword_claim_id_for_text(&authored)
            .or_else(|| lookup_keyword_spec(&authored).map(|spec| spec.id))
            .or_else(|| lookup_foreign_annotation_surface(&authored))
        else {
            return Ok(name);
        };
        let expected = self.keyword_surface(id);
        if expected != authored {
            return Err(ParseError::from_id(
                DiagnosticId::WrongLocaleAnnotationField,
                ParseErrorKind::AnnotationInvalid,
                name.span,
            )
            .with_arg("field", authored)
            .with_arg("expected", expected));
        }
        if matches!(
            id,
            radix_lexer::KeywordId::Functio | radix_lexer::KeywordId::Field
        ) {
            return Ok(self.keyword_ident_id(id, name.span));
        }
        Ok(name)
    }

    /// Wrap a bare annotation value as a nonnullable named type with no mode or arguments.
    /// The original name span is also the entire type span; no type resolution is implied.
    fn named_type_annotation_value(&self, name: Ident) -> AnnotationFieldValue {
        let span = name.span;
        let builtin_head =
            radix_types::BuiltinTypeHead::from_canonical_name(self.interner.resolve(name.name))
                .map(radix_types::BuiltinTypeHead::to_syntax);
        AnnotationFieldValue::Type(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name, Vec::new()),
            builtin_head,
            span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        })
    }

    /// Read the CLI command name as one interned string, rejecting extra same-line arguments.
    fn parse_cli_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        let name = self.parse_string()?;
        self.expect_annotation_end("unexpected token after @ cli name")?;
        Ok(AnnotationKind::Cli(CliAnnotation { name }))
    }

    /// Read a subcommand name as one interned string, without constructing command metadata.
    fn parse_command_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        let name = self.parse_string()?;
        self.expect_annotation_end("unexpected token after @ imperium name")?;
        Ok(AnnotationKind::Command(CommandAnnotation { name }))
    }

    /// Parse an option binding and recognized modifiers into structured CLI annotation fields.
    ///
    /// Omitted type, names, description, and default remain `None`; `global` defaults to false.
    /// Repeated value modifiers overwrite earlier values here. `is_flag` is derived only from an
    /// explicit plain `bivalens` type, not inferred from a default. The loop admits `typus` even
    /// though that word normally terminates annotation arguments as a declaration introducer,
    /// but only while the word and its type stay on the annotation's own line.
    /// Unrecognized same-line modifiers return `invalid_modifier`; schema policy is deferred.
    fn parse_option_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        let binding = self.parse_ident()?;
        let mut ty = None;
        let mut short = None;
        let mut long = None;
        let mut description = None;
        let mut global = false;
        let mut default = None;

        while self.is_annotation_arg() || self.on_line_type_modifier() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Brevis,
                radix_lexer::KeywordId::Longum,
                radix_lexer::KeywordId::Typus,
                radix_lexer::KeywordId::Descriptio,
                radix_lexer::KeywordId::Ubique,
                radix_lexer::KeywordId::Vel,
            ])?;
            if self.eat_annotation_ident(TokenKind::Brevis) {
                self.seal_annotation_value_word()?;
                short = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Longum) {
                self.seal_annotation_value_word()?;
                long = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Typus) {
                // The payload keeps the annotation's line. A line break or EOF before
                // it leaves the modifier without its type name; a declaration or block
                // on the next line is never read as that payload.
                if self.raw_newline_before_next_word() || self.is_at_end() {
                    return Err(Self::expected_issue_error(
                        DiagnosticId::ExpectedIdentifier,
                        self.current_span(),
                    ));
                }
                ty = Some(self.parse_type()?);
            } else if self.eat_annotation_ident(TokenKind::Descriptio) {
                self.seal_annotation_value_word()?;
                description = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Ubique) {
                global = true;
            } else if self.eat_annotation_ident(TokenKind::Vel) {
                default = Some(Box::new(self.parse_annotation_default()?));
            } else {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::InvalidModifier)
                    .with_arg("annotation", AnnotationFamily::Option.canonical_name()));
            }
        }

        let flag = ty
            .as_ref()
            .is_some_and(|ty| self.is_annotation_bool_type(ty));

        Ok(AnnotationKind::Option(OptionAnnotation {
            binding,
            ty,
            short,
            long,
            is_flag: flag,
            description,
            global,
            default,
        }))
    }

    /// Parse an optional rest marker, required type/name, and positional-argument modifiers.
    ///
    /// Omitted description/default remain `None`, and the rest/global flags default to false.
    /// Repeated value modifiers overwrite earlier values; an unrecognized argument returns a
    /// named annotation error. CLI arity/default legality is not established by this syntax tree.
    fn parse_operand_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        // A foreign rest marker can also be a user-defined type name. Prefer the
        // ordinary parse, and diagnose the marker only when that parse fails but
        // removing the marker produces a valid operand declaration.
        let Some(foreign) = self
            .seal_annotation_enum_word(&[radix_lexer::KeywordId::Ceteri])
            .err()
        else {
            return self.parse_operand_annotation_body();
        };
        let checkpoint = self.checkpoint();
        let normal = self.parse_operand_annotation_body();
        if normal.is_ok() {
            return normal;
        }
        self.restore(checkpoint);
        self.advance_non_keyword();
        let alternative = self.parse_operand_annotation_body();
        self.restore(checkpoint);
        if alternative.is_ok() {
            return Err(foreign);
        }
        self.parse_operand_annotation_body()
    }

    fn parse_operand_annotation_body(&mut self) -> Result<AnnotationKind, ParseError> {
        let rest = self.eat_annotation_ident(TokenKind::Ceteri);
        let ty = self.parse_type()?;
        let binding = self.parse_ident()?;
        let mut description = None;
        let mut global = false;
        let mut default = None;

        while self.is_annotation_arg() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Descriptio,
                radix_lexer::KeywordId::Ubique,
                radix_lexer::KeywordId::Vel,
            ])?;
            if self.eat_annotation_ident(TokenKind::Descriptio) {
                self.seal_annotation_value_word()?;
                description = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Ubique) {
                global = true;
            } else if self.eat_annotation_ident(TokenKind::Vel) {
                default = Some(Box::new(self.parse_annotation_default()?));
            } else {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::InvalidModifier)
                    .with_arg("annotation", "operandus"));
            }
        }

        Ok(AnnotationKind::Operand(OperandAnnotation {
            is_rest: rest,
            ty,
            binding,
            description,
            global,
            default,
        }))
    }

    /// Parse a named generic type domain with at least one type, without checking those types.
    ///
    /// Types accumulate until the annotation type-start predicate stops; there is no comma-list
    /// loop here. Empty domains and leftover annotation arguments return named annotation errors.
    fn parse_radix_type_domain_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.expect_annotation_ident(&TokenKind::Typus, "expected 'typus' after @ faber")?;
        let param = self.parse_ident()?;
        if self.next_word_is(radix_lexer::KeywordId::In.canonical_key()) {
            self.advance_non_keyword();
        } else {
            self.expect_annotation_ident(&TokenKind::In, "expected 'in' in @ faber typus domain")?;
        }

        let mut allowed = Vec::new();
        while self.is_annotation_type_start() {
            allowed.push(self.parse_type()?);
        }

        if allowed.is_empty() {
            return Err(self.invalid_annotation_error(DiagnosticId::ParseEmptyRadixTypeDomain));
        }
        self.expect_annotation_end("unexpected token after @ faber typus domain")?;
        Ok(AnnotationKind::RadixTypeDomain(RadixTypeDomainAnnotation {
            param,
            allowed,
        }))
    }

    /// Parse the localized lane marker and its value, rejecting extra same-line arguments.
    /// The returned lane symbol is not validated against a supported-lane catalog here.
    fn parse_radix_lane_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.advance(); // The dispatch already matched the lane keyword identity.
        self.seal_annotation_value_word()?;
        let identity = self.annotation_enum_identity(&[
            radix_lexer::KeywordId::Air,
            radix_lexer::KeywordId::Mir,
            radix_lexer::KeywordId::HirDirect,
        ])?;
        let lane = self.parse_lane_value()?;
        let lane = identity.map_or(lane, |id| self.interner.intern(id.canonical_key()));
        self.expect_annotation_end("unexpected token after @ faber lane value")?;
        Ok(AnnotationKind::RadixLane(RadixLaneAnnotation { lane }))
    }

    /// Return whether the next token claims the given canonical [`radix_lexer::KeywordId`]
    /// through the active reader-surface gate (including tokenless annotation keywords).
    fn next_keyword_id_is(&self, expected: radix_lexer::KeywordId) -> bool {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.keyword_claim_id(sym) == Some(expected),
            ref kind => expected.token_kind().as_ref() == Some(kind),
        }
    }

    /// Parse `@ faber deprecated` (`la`: `@ faber obsoletum`) in bare, sugar, or braced form.
    ///
    /// Forms:
    /// - `@ faber deprecated`
    /// - `@ faber deprecated "note"`
    /// - `@ faber deprecated "since" "note"`
    /// - `@ faber deprecated { since = "2.1", note = "...", replace = "...", retired = "hyginus" }`
    ///   (`la`: `ex`, `ratio`, `pro`, `finis`)
    fn parse_faber_deprecated_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        // Consume `deprecated` / `obsoletum`.
        self.advance();

        let mut dep = FaberDeprecatedAnnotation {
            braced: false,
            since: None,
            note: None,
            replace: None,
            retired: None,
            since_span: None,
            note_span: None,
            replace_span: None,
            retired_span: None,
            malformed: None,
        };

        if self.check(&TokenKind::LBrace) {
            dep.braced = true;
            self.expect_issue(&TokenKind::LBrace, DiagnosticId::AnnotationFieldsStart)?;
            let is_latin = self.keyword_surface == KeywordSurfaceMode::RegistryDirect
                || self
                    .reader_keyword_surfaces
                    .get(radix_lexer::KeywordId::Obsoletum.canonical_key())
                    .map(String::as_str)
                    == Some(radix_lexer::KeywordId::Obsoletum.canonical_key());

            while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
                let field_start = self.current_span();
                let key_token = self.advance_non_keyword();
                let key_span = key_token.span;
                let raw_key = match key_token.kind {
                    TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                        self.interner.resolve(sym).to_owned()
                    }
                    TokenKind::Ex => radix_lexer::KeywordId::Ex.canonical_key().to_owned(),
                    _ => {
                        return Err(ParseError::from_id(
                            DiagnosticId::AnnotationFieldName,
                            ParseErrorKind::Expected,
                            key_span,
                        )
                        .with_arg("expected", "identifier"));
                    }
                };
                let foreign_expected = [
                    ("since", radix_lexer::KeywordId::Ex.canonical_key()),
                    ("note", AnnotationFieldKey::Reason.canonical_name()),
                    ("replace", radix_lexer::KeywordId::Pro.canonical_key()),
                    ("retired", radix_lexer::ANNOTATION_FIELD_FINIS),
                ]
                .into_iter()
                .find_map(|(english, latin)| {
                    let (foreign, expected) = if is_latin {
                        (english, latin)
                    } else {
                        (latin, english)
                    };
                    (raw_key == foreign).then_some(expected)
                });
                if let Some(expected) = foreign_expected {
                    return Err(ParseError::from_id(
                        DiagnosticId::WrongLocaleAnnotationField,
                        ParseErrorKind::AnnotationInvalid,
                        key_span,
                    )
                    .with_arg("field", raw_key.as_str())
                    .with_arg("expected", expected));
                }
                // The deprecation slots have family-specific Latin spellings, but
                // other registered record keys must still obey the shared seal.
                let is_local_slot = if is_latin {
                    [
                        radix_lexer::KeywordId::Ex.canonical_key(),
                        AnnotationFieldKey::Reason.canonical_name(),
                        radix_lexer::KeywordId::Pro.canonical_key(),
                        radix_lexer::ANNOTATION_FIELD_FINIS,
                    ]
                    .contains(&raw_key.as_str())
                } else {
                    ["since", "note", "replace", "retired"].contains(&raw_key.as_str())
                };
                if !is_local_slot {
                    let canonical = self
                        .reader_keyword_latin_keys
                        .get(&raw_key)
                        .map_or(raw_key.as_str(), String::as_str);
                    self.seal_annotation_field_word(&raw_key, canonical, key_span)?;
                }
                self.expect_issue(&TokenKind::Eq, DiagnosticId::AnnotationFieldValueSeparator)?;
                self.seal_annotation_value_word()?;
                let value_expr = self.parse_expression()?;
                let value_span = value_expr.span;
                let field_span = field_start.merge(value_span);

                let str_val = match &value_expr.kind {
                    ExprKind::Literal(Literal::String(sym)) => Some(*sym),
                    _ => None,
                };

                let slot = if is_latin {
                    if raw_key == radix_lexer::KeywordId::Ex.canonical_key() {
                        Some("since")
                    } else if raw_key == AnnotationFieldKey::Reason.canonical_name() {
                        Some("note")
                    } else if raw_key == radix_lexer::KeywordId::Pro.canonical_key() {
                        Some("replace")
                    } else if raw_key == radix_lexer::ANNOTATION_FIELD_FINIS {
                        Some("retired")
                    } else {
                        None
                    }
                } else {
                    match raw_key.as_str() {
                        "since" => Some("since"),
                        "note" => Some("note"),
                        "replace" => Some("replace"),
                        "retired" => Some("retired"),
                        _ => None,
                    }
                };

                match slot {
                    None => {
                        if dep.malformed.is_none() {
                            dep.malformed = Some((
                                format!("unknown deprecation field '{raw_key}'"),
                                field_span,
                            ));
                        }
                    }
                    Some(canonical) => match str_val {
                        None => {
                            if dep.malformed.is_none() {
                                dep.malformed = Some((
                                    format!(
                                        "deprecation field '{raw_key}' requires a string literal"
                                    ),
                                    value_span,
                                ));
                            }
                        }
                        Some(sym) => {
                            let (target_val, target_span) = match canonical {
                                "since" => (&mut dep.since, &mut dep.since_span),
                                "note" => (&mut dep.note, &mut dep.note_span),
                                "replace" => (&mut dep.replace, &mut dep.replace_span),
                                _ => (&mut dep.retired, &mut dep.retired_span),
                            };
                            if target_val.is_some() {
                                if dep.malformed.is_none() {
                                    dep.malformed = Some((
                                        format!("duplicate deprecation field '{raw_key}'"),
                                        field_span,
                                    ));
                                }
                            } else {
                                *target_val = Some(sym);
                                *target_span = Some(value_span);
                            }
                        }
                    },
                }

                if !self.consume_item_separator(&TokenKind::RBrace, "annotation_fields")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBrace, DiagnosticId::AnnotationFieldsEnd)?;
            return Ok(AnnotationKind::FaberDeprecated(dep));
        }

        // Bare or sugar form: optional 1 string (`note`) or 2 strings (`since`, `note`) on same line.
        let mut strings: Vec<(radix_lexer::Symbol, Span)> = Vec::new();
        while !self.is_at_end()
            && !self.raw_newline_before_next_word()
            && let TokenKind::String(sym) = self.peek().kind
        {
            let span = self.current_span();
            self.advance_non_keyword();
            strings.push((sym, span));
            if strings.len() >= 2 {
                break;
            }
        }
        match strings.as_slice() {
            [] => {}
            [(note, note_span)] => {
                dep.note = Some(*note);
                dep.note_span = Some(*note_span);
            }
            [(since, since_span), (note, note_span)] => {
                dep.since = Some(*since);
                dep.since_span = Some(*since_span);
                dep.note = Some(*note);
                dep.note_span = Some(*note_span);
            }
            _ => {}
        }
        if !self.raw_newline_before_next_word() {
            self.seal_annotation_value_word()?;
        }
        self.expect_annotation_end("unexpected token after @ faber deprecated")?;
        Ok(AnnotationKind::FaberDeprecated(dep))
    }

    /// Parse `@ faber allow(...)` / `warn(...)` / `deny(...)` (`la`: `permitte`/`mone`/`nega`).
    fn parse_faber_diagnostic_annotation(
        &mut self,
        level: DiagnosticDirectiveLevel,
    ) -> Result<AnnotationKind, ParseError> {
        let directive_span = self.advance().span;
        self.expect_issue(&TokenKind::LParen, DiagnosticId::AnnotationFieldsStart)?;
        let mut targets = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let target = match self.peek().kind {
                TokenKind::String(sym) => {
                    let span = self.advance_non_keyword().span;
                    DiagnosticDirectiveTarget {
                        name: self.interner.resolve(sym).to_owned(),
                        span,
                    }
                }
                TokenKind::Ident(sym) => {
                    let start = self.advance_non_keyword().span;
                    let mut name = self.interner.resolve(sym).to_owned();
                    let mut span = start;
                    while self.eat(&TokenKind::Minus) {
                        if let TokenKind::Ident(seg) = self.peek().kind {
                            let seg_span = self.advance_non_keyword().span;
                            name.push('-');
                            name.push_str(self.interner.resolve(seg));
                            span = span.merge(seg_span);
                        } else {
                            return Err(self
                                .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                                .with_arg("context", "@ faber"));
                        }
                    }
                    DiagnosticDirectiveTarget { name, span }
                }
                _ => {
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                        .with_arg("context", "@ faber"));
                }
            };
            targets.push(target);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_issue(&TokenKind::RParen, DiagnosticId::AnnotationFieldsEnd)?;
        self.expect_annotation_end("unexpected token after @ faber diagnostic directive")?;
        Ok(AnnotationKind::FaberDiagnostic(FaberDiagnosticAnnotation {
            level,
            targets,
            directive_span,
        }))
    }

    /// Parse kernel annotation sugar or its specialized record form into the same typed marker.
    /// Retired fragment spellings are rejected here; ordinary empty records and tiers remain.
    fn parse_kernel_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        if self.check(&TokenKind::LBrace) {
            return self.parse_braced_kernel_annotation();
        }

        if self.next_annotation_ident_is(TokenKind::Fragment) {
            return Err(self.retired_kernel_fragment_error(self.current_span()));
        }
        if self.eat_annotation_ident(TokenKind::Lane) {
            return Err(self.removed_kernel_lane_error());
        }
        let tier = self.parse_kernel_tier()?;
        self.expect_annotation_end("unexpected token after @ nucleum")?;
        Ok(AnnotationKind::Kernel(KernelAnnotation {
            tier,
            braced: false,
        }))
    }

    /// Parse the optional tier word after `@ nucleum` (`laxus` / `intutus`,
    /// en `relaxed` / `unsafe`). A second tier word and an unknown word refuse by name.
    fn parse_kernel_tier(&mut self) -> Result<KernelTier, ParseError> {
        let mut tier = KernelTier::Default;
        let mut written = false;
        while self.is_annotation_arg() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Laxus,
                radix_lexer::KeywordId::Intutus,
            ])?;
            let word = self.current_keyword_ident();
            let next = match word {
                Some(TokenKind::Laxus) => KernelTier::Relaxed,
                Some(TokenKind::Intutus) => KernelTier::Unsafe,
                Some(TokenKind::Fragment) => {
                    return Err(self.retired_kernel_fragment_error(self.current_span()));
                }
                _ => {
                    let TokenKind::Ident(symbol) = self.peek().kind else {
                        break;
                    };
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnknownKernelTier)
                        .with_arg("name", self.interner.resolve(symbol).to_owned()));
                }
            };
            if written {
                return Err(self.invalid_annotation_error(DiagnosticId::DuplicateKernelTier));
            }
            self.advance();
            tier = next;
            written = true;
        }
        Ok(tier)
    }

    /// Resolve a bare directive or quoted finite role only in its owning slot.
    fn annotation_enum_identity(
        &self,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<Option<radix_lexer::KeywordId>, ParseError> {
        let sym = match self.peek().kind {
            TokenKind::Ident(sym) | TokenKind::String(sym) => sym,
            _ => return Ok(None),
        };
        self.annotation_enum_identity_for_text(
            self.interner.resolve(sym),
            self.current_span(),
            allowed,
        )
    }

    fn annotation_enum_identity_for_text(
        &self,
        source: &str,
        span: Span,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<Option<radix_lexer::KeywordId>, ParseError> {
        let active = allowed
            .iter()
            .copied()
            .find(|id| self.keyword_surface(*id) == source);
        if active.is_some() {
            return Ok(active);
        }
        let foreign = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| allowed.contains(id))
            .or_else(|| {
                radix_lexer::FOREIGN_ANNOTATION_VALUE_SURFACES
                    .iter()
                    .find_map(|&(surface, id)| {
                        (surface == source && allowed.contains(&id)).then_some(id)
                    })
            });
        if let Some(id) = foreign {
            let expected = self.keyword_surface(id);
            if source != expected {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::AnnotationInvalid,
                    span,
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
            return Ok(Some(id));
        }
        Ok(None)
    }

    /// Refuse foreign enum words only in their owning annotation slot.
    fn seal_annotation_enum_word(
        &self,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<(), ParseError> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return Ok(());
        };
        let source = self.interner.resolve(sym);
        if allowed.iter().any(|id| self.keyword_surface(*id) == source) {
            return Ok(());
        }
        let id = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| allowed.contains(id))
            .or_else(|| {
                radix_lexer::FOREIGN_ANNOTATION_VALUE_SURFACES
                    .iter()
                    .find_map(|&(surface, id)| {
                        (surface == source && allowed.contains(&id)).then_some(id)
                    })
            });
        if let Some(id) = id {
            let expected = self.keyword_surface(id);
            if expected != source {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::AnnotationInvalid,
                    self.current_span(),
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Append a diagnostic for each nondefault kernel tier on a caller-identified nonkernel slot.
    ///
    /// Callers exclude ordinary function declarations before calling; this helper does not inspect
    /// the declaration itself or reject default-tier markers. Annotations remain in the tree.
    fn check_kernel_tier_target(&mut self, annotations: &[Annotation]) {
        for annotation in annotations {
            if let AnnotationKind::Kernel(nucleum) = &annotation.kind
                && nucleum.tier != KernelTier::Default
            {
                self.errors.push(ParseError::from_id(
                    DiagnosticId::KernelTierNotKernel,
                    ParseErrorKind::AnnotationInvalid,
                    annotation.span,
                ));
            }
        }
    }

    /// Parse a kernel record with the default tier. Empty records remain valid; fragment and
    /// removed-lane fields return their dedicated migration diagnostics.
    fn parse_braced_kernel_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.expect_issue(
            &TokenKind::LBrace,
            DiagnosticId::KernelAnnotationFieldsStart,
        )?;

        if !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field_name = self.parse_annotation_field_name(Some(AnnotationFamily::Kernel))?;
            let field_name_str = self.interner.resolve(field_name.name).to_owned();
            if field_name_str == "fragment" {
                return Err(self.retired_kernel_fragment_error(field_name.span));
            }
            self.expect_issue(
                &TokenKind::Eq,
                DiagnosticId::KernelAnnotationFieldValueSeparator,
            )?;
            if field_name_str == "lane" {
                return Err(self.removed_kernel_lane_error());
            }
            return Err(self
                .invalid_annotation_error(DiagnosticId::InvalidKernelField)
                .with_arg("field", field_name_str));
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::KernelAnnotationFieldsEnd)?;
        Ok(AnnotationKind::Kernel(KernelAnnotation {
            tier: KernelTier::Default,
            braced: true,
        }))
    }

    /// Construct the removed kernel-lane-binding diagnostic rather than interpreting the old form.
    ///
    /// Uses the current string token as the removed name when available, otherwise the `id`
    /// placeholder. Consuming the lane marker or field assignment is the caller's responsibility;
    /// this helper neither consumes the value nor records the error.
    fn removed_kernel_lane_error(&self) -> ParseError {
        let error = self.invalid_annotation_error(DiagnosticId::KernelLaneRemoved);
        match self.peek().kind {
            TokenKind::String(symbol) | TokenKind::AsciiString(symbol) => {
                error.with_arg("name", self.interner.resolve(symbol).to_owned())
            }
            _ => error.with_arg("name", "id"),
        }
    }

    /// Construct the structured migration diagnostic for every retired user-authored fragment
    /// form. The keyword argument uses the active reader surface and the span marks its token.
    fn retired_kernel_fragment_error(&self, span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::KernelFragmentModeRetired,
            ParseErrorKind::AnnotationInvalid,
            span,
        )
        .with_arg(
            "keyword",
            self.keyword_surface(radix_lexer::KeywordId::Fragment),
        )
    }

    /// Reject a second kernel marker in a completed annotation stack.
    ///
    /// Reads the stack without mutation; callers decide how to recover the error.
    fn check_kernel_annotation_conflicts(
        &self,
        annotations: &[Annotation],
    ) -> Result<(), ParseError> {
        let mut nucleum_span = None;
        for annotation in annotations {
            if let AnnotationKind::Kernel(_) = &annotation.kind {
                if nucleum_span.is_some() {
                    return Err(ParseError::from_id(
                        DiagnosticId::DuplicateKernel,
                        ParseErrorKind::AnnotationInvalid,
                        annotation.span,
                    ));
                }
                nucleum_span = Some(annotation.span);
            }
        }

        Ok(())
    }

    /// Consume a `String` or `Ident` lane value and return its existing interned symbol.
    ///
    /// No lane-catalog lookup or spelling normalization occurs. Other token kinds, including
    /// `AsciiString`, return `expected_lane_value` after consumption.
    fn parse_lane_value(&mut self) -> Result<radix_lexer::Symbol, ParseError> {
        let token = self.advance_non_keyword();
        match &token.kind {
            TokenKind::String(sym) | TokenKind::Ident(sym) => Ok(*sym),
            _ => Err(Self::expected_issue_error(
                DiagnosticId::ExpectedLaneValue,
                token.span,
            )),
        }
    }

    /// Read a record key, canonicalizing claimed pack spellings and preserving unknown names.
    /// Canonical symbols enable family/key routing; the span still identifies the authored key.
    ///
    /// Compiler-owned families (`family.is_some()`) seal their keys: an authored spelling
    /// that resolves to a registered field key but differs from the active surface word is a
    /// wrong-locale key, reported before any family-specific retired or removed-key
    /// diagnostic (wrong-locale wins by design). User-defined contract records keep the
    /// full identifier space, so their declared field names are never locale items.
    fn parse_annotation_field_name(
        &mut self,
        family: Option<AnnotationFamily>,
    ) -> Result<Ident, ParseError> {
        let token = self.advance();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                if family.is_none() {
                    return Ok(Ident { name: sym, span });
                }
                // Surface → Latin so braced field keys accept pack spellings
                // (`short` → `brevis`) while the syntax record keeps canonical field names.
                // Declared rows canonicalize; undeclared spellings (including
                // Latin under a non-`la` pack) stay as authored.
                let source = self.interner.resolve(sym);
                let latin = self.keyword_claim_key(sym).unwrap_or(source).to_owned();
                self.seal_annotation_field_word(source, &latin, span)?;
                Ok(self.keyword_ident(&latin, span))
            }
            TokenKind::Ceteri => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Ceteri, span)),
            TokenKind::In => Ok(self.keyword_ident_id(radix_lexer::KeywordId::In, span)),
            _ => Err(ParseError::from_id(
                DiagnosticId::AnnotationFieldName,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("expected", "identifier")),
        }
    }

    /// Refuse registered field spellings from another reader locale.
    fn seal_annotation_field_word(
        &self,
        source: &str,
        canonical: &str,
        span: Span,
    ) -> Result<(), ParseError> {
        if let Some(id) = AnnotationFieldKey::from_canonical_name(canonical)
            .and_then(|key| key.keyword_id())
            .or_else(|| lookup_foreign_annotation_field_surface(source))
        {
            let expected = self.keyword_surface(id);
            // Identifier symbols are NFKC-normalized by the lexer; pack spellings
            // retain their original bytes (notably Thai sara am).
            let mut interner = radix_lexer::Interner::new();
            let normalized = interner.intern(&expected);
            if interner.resolve(normalized) != source {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleAnnotationField,
                    ParseErrorKind::AnnotationInvalid,
                    span,
                )
                .with_arg("field", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Read and intern a canonical annotation family name while retaining its source span.
    ///
    /// Claimed reader words map to Latin identities, including the shared-field marker `commune`;
    /// unclaimed extension names stay as authored. Wrong-locale checks must happen before this
    /// conversion because the canonical name alone cannot establish which surface was written.
    fn parse_annotation_name(&mut self) -> Result<Ident, ParseError> {
        let token = self.advance();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                // Surface → Latin family identity (`kernel` → `nucleum`). The shared-field
                // family is tokenless in the registry, but still claims pack spellings here;
                // all recognized shared-field spellings must produce one `commune` AST marker.
                let source = self.interner.resolve(sym);
                let latin = match self.keyword_claim_key(sym) {
                    Some("shared") => radix_lexer::KeywordId::Commune.canonical_key().to_owned(),
                    Some(latin) => latin.to_owned(),
                    None => source.to_owned(),
                };
                Ok(self.keyword_ident(&latin, span))
            }
            TokenKind::Publica => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Publica, span)),
            TokenKind::Protecta => {
                Ok(self.keyword_ident_id(radix_lexer::KeywordId::Protecta, span))
            }
            TokenKind::Privata => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Privata, span)),
            TokenKind::Interna => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Interna, span)),
            TokenKind::Futura => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Futura, span)),
            TokenKind::Cursor => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Cursor, span)),
            TokenKind::Tag => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Tag, span)),
            TokenKind::Solum => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Solum, span)),
            TokenKind::Omitte => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Omitte, span)),
            TokenKind::Metior => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Metior, span)),
            TokenKind::Nucleum => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Nucleum, span)),
            TokenKind::Fragment => {
                Ok(self.keyword_ident_id(radix_lexer::KeywordId::Fragment, span))
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::AnnotationName,
                ParseErrorKind::Expected,
                span,
            )),
        }
    }

    /// Consume one matching annotation keyword identity; a mismatch leaves the cursor unchanged.
    fn eat_annotation_ident(&mut self, expected: TokenKind) -> bool {
        if self.next_annotation_ident_is(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Compare annotation keyword identities through the active reader-surface gate.
    /// The `In` expectation maps to writable-binding identity `Varia`, as in type access modes.
    fn next_annotation_ident_is(&self, expected: TokenKind) -> bool {
        // `expected` is a keyword identity; the current word resolves to its
        // identity through the registry in any reader locale.
        // The `in` word is the writable-binding cell's parameter spelling;
        // identity resolution canonicalizes it to `varia`.
        let expected = if expected == TokenKind::In {
            TokenKind::Varia
        } else {
            expected
        };
        self.current_keyword_ident() == Some(expected)
    }

    /// Check the current word against a literal grammar word (not a registry
    /// keyword). Matches the
    /// claimed Latin key when one exists, otherwise the source spelling. Unlike a keyword claim,
    /// a literal marker keeps the raw-source fallback so extension words need not have pack rows.
    fn next_word_is(&self, text: &str) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let source = self.interner.resolve(sym);
        self.keyword_claim_key(sym).unwrap_or(source) == text
    }

    /// Require and consume an annotation keyword, or return an error without advancing.
    /// `message` supplies diagnostic context rather than rendered prose; `expected` is canonical.
    fn expect_annotation_ident(
        &mut self,
        expected: &TokenKind,
        message: &str,
    ) -> Result<(), ParseError> {
        if self.next_annotation_ident_is(expected.clone()) {
            self.advance();
            Ok(())
        } else {
            let expected_spelling = keyword_spelling_for_token(expected).unwrap_or("");
            Err(self
                .invalid_annotation_error(DiagnosticId::ExpectedAnnotationIdent)
                .with_arg("expected", expected_spelling)
                .with_arg(
                    "context",
                    message.strip_prefix("expected ").unwrap_or(message),
                ))
        }
    }

    /// Reject an extra argument according to the annotation boundary predicate, without consuming.
    ///
    /// This does not itself require a newline or EOF: a declaration, block, or another annotation
    /// also ends the argument run. Bare-form physical-line enforcement happens separately.
    fn expect_annotation_end(&mut self, message: &str) -> Result<(), ParseError> {
        if self.is_annotation_arg() {
            Err(self
                .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                .with_arg(
                    "context",
                    message
                        .strip_prefix("unexpected token after ")
                        .unwrap_or(message),
                ))
        } else {
            Ok(())
        }
    }

    /// Construct an annotation issue at the next non-trivia token without appending or advancing.
    fn invalid_annotation_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::AnnotationInvalid, self.current_span())
    }

    /// Seal keyword values in compiler-owned payload slots, without reserving
    /// these spellings in ordinary expressions or extension annotation fields.
    fn seal_annotation_value_word(&self) -> Result<(), ParseError> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return Ok(());
        };
        if matches!(
            self.peek_at(1).kind,
            TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::Dot
                | TokenKind::Question
                | TokenKind::Bang
        ) {
            return Ok(());
        }
        let source = self.interner.resolve(sym);
        let claim = self.keyword_claim_key_for_text(source);
        if claim.is_some()
            && !(self.keyword_surface == KeywordSurfaceMode::RegistryDirect
                && claim == Some(source))
        {
            return Ok(());
        }
        let id = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| {
                matches!(
                    id,
                    radix_lexer::KeywordId::Verum
                        | radix_lexer::KeywordId::Falsum
                        | radix_lexer::KeywordId::Nulla
                )
            })
            .or_else(|| {
                lookup_foreign_annotation_value_surface(source).filter(|id| {
                    matches!(
                        id,
                        radix_lexer::KeywordId::Verum
                            | radix_lexer::KeywordId::Falsum
                            | radix_lexer::KeywordId::Nulla
                    )
                })
            });
        if let Some(id) = id {
            let expected = self.keyword_surface(id);
            if source != expected {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::ExpressionInvalid,
                    self.current_span(),
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Parse a CLI default using the same active-surface literal claims as expressions.
    fn parse_annotation_default(&mut self) -> Result<Expr, ParseError> {
        self.seal_annotation_value_word()?;
        if let TokenKind::Ident(sym) = self.peek().kind {
            let canonical = radix_lexer::KeywordId::from_canonical_key(self.interner.resolve(sym));
            let literal = match canonical.filter(|id| self.keyword_claim_id(sym) == Some(*id)) {
                Some(radix_lexer::KeywordId::Verum) => Some(Literal::Bool(true)),
                Some(radix_lexer::KeywordId::Falsum) => Some(Literal::Bool(false)),
                Some(radix_lexer::KeywordId::Nulla) => Some(Literal::Nil),
                _ => None,
            };
            if let Some(literal) = literal {
                let span = self.peek().span;
                self.advance();
                let id = self.next_id();
                return Ok(Expr {
                    id,
                    kind: ExprKind::Literal(literal),
                    span,
                });
            }
        }
        self.parse_expression()
    }

    /// Recognize only a nonnullable `bivalens` name with no access mode or generic arguments.
    /// Type aliases and inferred defaults are deliberately not resolved for CLI flag detection.
    fn is_annotation_bool_type(&self, ty: &TypeExpr) -> bool {
        matches!(
            &ty.kind,
            TypeExprKind::Named(_, params)
                if params.is_empty()
                    && !ty.nullable
                    && ty.mode.is_none()
                    && ty.builtin_head == Some(SyntaxBuiltinTypeHead::Boolean)
        )
    }

    /// Whether the next token terminates generic annotation arguments as a declaration/block.
    /// This is a boundary subset, not the complete statement dispatcher or recovery-start set.
    fn is_declaration_start_token(&self) -> bool {
        // `typus` ends an annotation and starts a declaration. The annotation
        // modifier key `typus` (`@optio … typus <type>`) is consumed inside
        // `parse_optio_annotation`'s own loop, which extends the generic
        // argument guard with the keyword.
        matches!(self.peek().kind, TokenKind::LBrace)
            || self.check_keyword_ident(TokenKind::Importa)
            || self.check_keyword_ident(TokenKind::Incipit)
            || self.check_keyword_ident(TokenKind::Proba)
            || self.check_keyword_ident(TokenKind::Probandum)
            || self.check_keyword_ident(TokenKind::Discretio)
            || self.check_keyword_ident(TokenKind::Fixum)
            || self.check_keyword_ident(TokenKind::Functio)
            || self.check_keyword_ident(TokenKind::Genus)
            || self.check_keyword_ident(TokenKind::Implendum)
            || self.check_keyword_ident(TokenKind::Ordo)
            || self.check_keyword_ident(TokenKind::Sit)
            || self.check_keyword_ident(TokenKind::Typus)
            || self.check_keyword_ident(TokenKind::Varia)
    }

    /// Whether the `typus` option modifier stands on the annotation's own line.
    ///
    /// The generic argument boundary stops at that word because it normally opens a
    /// declaration, so the option loop admits it only while no raw newline separates the
    /// word from the annotation already read.
    fn on_line_type_modifier(&self) -> bool {
        !self.raw_newline_before_next_word() && self.check_keyword_ident(TokenKind::Typus)
    }

    /// Whether the next token may extend an unbraced annotation's same-physical-line argument run.
    ///
    /// Another `@`, a recognized declaration/block start, or a raw newline takes precedence over
    /// the token allowlist. The predicate does not consume trivia or validate the argument payload.
    fn is_annotation_arg(&self) -> bool {
        if self.check(&TokenKind::At)
            || self.is_declaration_start_token()
            || self.raw_newline_before_next_word()
        {
            return false;
        }

        matches!(
            self.peek().kind,
            TokenKind::Ident(_)
                | TokenKind::Underscore(_)
                | TokenKind::String(_)
                | TokenKind::Integer(_)
                | TokenKind::BigInteger(_)
                | TokenKind::Infinity
                | TokenKind::FloatText { .. }
                | TokenKind::MathAtom(_)
                | TokenKind::Comma
                | TokenKind::Ceteri
                | TokenKind::De
                | TokenKind::Ex
                | TokenKind::Falsum
                | TokenKind::In
                | TokenKind::LParen
                | TokenKind::RParen
                | TokenKind::Arrow
                | TokenKind::ExitArrow
                | TokenKind::LtAscii
                | TokenKind::GtAscii
                | TokenKind::Colon
                | TokenKind::Dot
                | TokenKind::Eq
                | TokenKind::Assign
                | TokenKind::Nulla
                | TokenKind::Si
                | TokenKind::Vel
                | TokenKind::Verum
        )
    }

    /// Whether a radix domain can continue with a type instead of consuming a declaration keyword.
    ///
    /// Ordinary words, `_`, and `(` may start types; a claimed keyword must belong to a type-name
    /// or constructor context. This lookahead is narrower than the complete type grammar.
    fn is_annotation_type_start(&self) -> bool {
        match self.peek().kind {
            TokenKind::Ident(sym) => {
                match self.keyword_claim_key(sym).and_then(lookup_keyword_spec) {
                    // A keyword ends the annotation type list unless it is a
                    // type-position word (`modulus`, `iuncta`). A spelling not
                    // declared in the active surface is an ordinary identifier
                    // and stays a type start.
                    Some(spec) => matches!(
                        spec.scope,
                        KeywordScope::Contextual(owners)
                            if owners.iter().any(|o| matches!(
                                o,
                                KeywordOwner::TypeName | KeywordOwner::Constructor
                            ))
                    ),
                    _ => true,
                }
            }
            _ => matches!(
                self.peek().kind,
                TokenKind::Underscore(_) | TokenKind::LParen
            ),
        }
    }

    // BLOCKS AND GENERIC PARAMETERS

    /// Parse a statement block and recover within its brace boundary.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// block := '{' statement* '}'
    /// ```
    ///
    /// Block recovery passes `stop_at_rbrace = true` so a bad inner statement can
    /// be skipped without consuming the `}` that returns control to the caller.
    ///
    /// Nested blocks re-enter here through `parse_stmt`, so the depth budget is
    /// charged at this entry point. Enter on `{`; success normally consumes the matching `}` and
    /// returns statements plus trailing boundary trivia, including an empty block when applicable.
    /// A parsed function/type declaration is diagnosed and omitted from the block's statements.
    ///
    /// # Errors
    ///
    /// Returns missing-delimiter or nesting-budget errors. Inner statement errors instead append
    /// diagnostics and synchronize at the next statement or this block's `}`. If an inner parse
    /// spends a budget, the block returns its partial statements with empty end trivia and no
    /// further closing-brace requirement. `Ok` therefore does not prove the source block was valid.
    pub(super) fn parse_block(&mut self) -> Result<BlockStmt, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::StatementInvalid, start, |parser| {
            let saved_paren_depth = parser.paren_expr_depth;
            parser.paren_expr_depth = 0;
            let result = parser.parse_block_body(start);
            parser.paren_expr_depth = saved_paren_depth;
            result
        })
    }

    /// Parse a block beneath the entry guard, using `start` for normal or partial-block spans.
    fn parse_block_body(&mut self, start: Span) -> Result<BlockStmt, ParseError> {
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::BlockStart)?;
        let opener_comment = self.parse_inline_comment();

        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            match self.parse_stmt() {
                // Functions and type declarations are top-level. The declaration is parsed
                // whole so recovery resumes after it, then dropped with a
                // named diagnostic instead of reaching lowering.
                Ok(stmt) if is_top_level_only_declaration(&stmt.kind) => {
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::DeclarationNotTopLevel,
                        ParseErrorKind::DeclarationInvalid,
                        stmt.span,
                    ));
                }
                Ok(stmt) => stmts.push(stmt),
                Err(e) => {
                    self.errors.push(e);
                    self.synchronize(true);
                }
            }
        }

        // A spent budget leaves the rest of this block unparsed: close the block
        // positionally instead of adding one "expected '}'" per enclosing level
        // to the single budget diagnostic that already stops the parse.
        if self.budget_exhausted {
            let span = start.merge(self.previous_span());
            return Ok(BlockStmt {
                statements: stmts,
                end_trivia: Vec::new(),
                opener_comment,
                span,
            });
        }

        // Trivia immediately before the consuming `}` has no following
        // statement; retain it on the block-end boundary so the post-parse
        // completeness check can claim it.
        let end_trivia = self.parse_block_end_trivia();

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::BlockEnd)?;

        let span = start.merge(self.previous_span());
        Ok(BlockStmt {
            statements: stmts,
            end_trivia,
            opener_comment,
            span,
        })
    }

    /// Parse an optional angle-bracket generic parameter list.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// generic-params       := '<' generic-param (',' generic-param)* '>'
    /// generic-param        := ident generic-bound? generic-type-default?
    ///                        | `magnitudo` ident generic-size-default?
    ///                        | `via` ident generic-policy-default?
    /// generic-bound        := `implet` contract-ref ('∩' contract-ref)*
    /// contract-ref         := ident ('<' type (',' type)* '>')?
    /// generic-type-default := '=' type
    /// generic-size-default := '=' NATURAL
    /// generic-policy-default := '=' ident
    /// ```
    ///
    /// Type parameters (`T`) precede size parameters (`magnitudo N`). A
    /// default is a declaration-time fact spelled with `=`; once one parameter
    /// defaults, every later parameter must default so positional generic
    /// application stays unambiguous. The runtime optional-value spelling
    /// `vel` (localized `coalesce`) is rejected in this position. Absence of `<` returns an empty
    /// vector without consuming anything; a written list must have an entry. `default == None`
    /// means no authored default, and empty `bounds` means no authored constraints. Separator,
    /// ordering and default-class failures return errors without local recovery. Contract identity,
    /// arity, and satisfaction remain semantic checks. The current parameter span ends at its name
    /// or last bound; any default retains a separate span in its own payload.
    fn parse_generic_params(&mut self) -> Result<Vec<TypeParam>, ParseError> {
        let mut added = Vec::new();
        let result = self.parse_generic_params_scoped(&mut added);
        for name in added {
            self.declared_type_names.remove(&name);
        }
        result
    }

    fn parse_generic_params_scoped(
        &mut self,
        added: &mut Vec<String>,
    ) -> Result<Vec<TypeParam>, ParseError> {
        if !self.eat(&TokenKind::LtAscii) {
            return Ok(Vec::new());
        }

        let mut params = Vec::new();
        let mut seen_magnitudo = false;
        let mut seen_via = false;
        let mut seen_default = false;
        loop {
            let start = self.current_span();
            let (kind, name, numeric_marker) = if self.starts_policy_generic_param() {
                self.advance();
                seen_via = true;
                (GenericParamKind::Policy, self.parse_ident()?, None)
            } else if self.eat_keyword_ident(TokenKind::Magnitudo) {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                seen_magnitudo = true;
                (GenericParamKind::Size, self.parse_ident()?, None)
            } else if let Some(marker_kind) = self.starts_numeric_type_param() {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                if seen_magnitudo {
                    return Err(self.type_param_after_size_error());
                }
                let marker = NumericParamMarker {
                    kind: marker_kind,
                    span: self.current_span(),
                };
                self.advance();
                (GenericParamKind::Type, self.parse_ident()?, Some(marker))
            } else {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                if seen_magnitudo {
                    return Err(self.type_param_after_size_error());
                }
                (GenericParamKind::Type, self.parse_ident()?, None)
            };

            if kind == GenericParamKind::Type {
                let spelling = self.interner.resolve(name.name).to_owned();
                if self.declared_type_names.insert(spelling.clone()) {
                    added.push(spelling);
                }
            }

            // A type parameter may name contracts its witnesses must
            // declare. Inside `<…>` the comma separates parameters, so
            // several bounds join with `∩` only. Size parameters take no
            // bound; `implet` after one fails at the separator below.
            let mut bounds = Vec::new();
            if kind == GenericParamKind::Type
                && numeric_marker.is_none()
                && self.eat_keyword_ident(TokenKind::Implet)
            {
                loop {
                    bounds.push(self.parse_contract_ref()?);
                    if !self.eat(&TokenKind::Cap) {
                        break;
                    }
                }
            }

            // A `via` parameter may scope its policy words to an explicit
            // domain: a named enum (`via P ∈ MyEnum`) or an anonymous member
            // list (`via P ∈ [a, b]`). The domain precedes the optional
            // bare-member default, so `via P ∈ MyEnum = a` reads `<domain> = <default>`.
            let mut domain = None;
            let mut domain_end = name.span;
            if kind == GenericParamKind::Policy && self.eat(&TokenKind::ElementOf) {
                let parsed_domain = self.parse_type_param_domain()?;
                domain_end = match &parsed_domain {
                    TypeParamDomain::Named(ident) => ident.span,
                    TypeParamDomain::Members(members) => members
                        .last()
                        .map_or(self.previous_span(), |last| last.span),
                };
                domain = Some(parsed_domain);
            }

            if self.check_keyword_ident(TokenKind::Vel) {
                return Err(self.vel_generic_default_error());
            }

            let default = if self.eat(&TokenKind::Eq) {
                seen_default = true;
                Some(self.parse_generic_default(kind, &name)?)
            } else {
                if seen_default {
                    return Err(self.generic_default_not_trailing_error(&name));
                }
                None
            };
            let span = bounds
                .last()
                .map_or(start.merge(domain_end), |bound| start.merge(bound.span));
            params.push(TypeParam {
                kind,
                name,
                numeric_marker,
                default,
                bounds,
                domain,
                span,
            });

            if !self.consume_item_separator(&TokenKind::GtAscii, "generic_parameters")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::GenericParametersEnd)?;
        Ok(params)
    }

    /// Parse one contract reference in an `implet` clause or bound.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// contract-ref := ident ('<' type (',' type)* '>')?
    /// ```
    ///
    /// No angle list yields empty `args`; an explicit list must contain a type. The source span
    /// extends through any arguments. This records syntax only: contract identity, required arity,
    /// and whether missing arguments are legal are semantic checks.
    fn parse_contract_ref(&mut self) -> Result<ContractRefExpr, ParseError> {
        let name = self.parse_decl_name()?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::LtAscii) {
            loop {
                args.push(self.parse_type()?);
                if !self.consume_item_separator(&TokenKind::GtAscii, "type_parameters")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::ContractTypeArgumentsEnd)?;
        }
        let span = name.span.merge(self.previous_span());
        Ok(ContractRefExpr { name, args, span })
    }

    /// Parse the right side of `via P ∈ <domain>`.
    ///
    /// Written as a named enum or a bracketed member list:
    ///
    /// ```text
    /// domain := IDENTIFIER | '[' IDENTIFIER (',' IDENTIFIER)* ']'
    /// ```
    ///
    /// Braces are object/block syntax and are never a policy domain, so a
    /// `{` here is an expected-identifier error. A bracketed list must be
    /// non-empty and holds bare identifiers only; semantic analysis resolves
    /// the named enum's members and refuses unknown or duplicate members.
    fn parse_type_param_domain(&mut self) -> Result<TypeParamDomain, ParseError> {
        if self.eat(&TokenKind::LBracket) {
            let mut members = Vec::new();
            loop {
                members.push(self.parse_ident()?);
                if !self.consume_item_separator(&TokenKind::RBracket, "policy_domain_members")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBracket, DiagnosticId::PolicyDomainMembersEnd)?;
            return Ok(TypeParamDomain::Members(members));
        }
        Ok(TypeParamDomain::Named(self.parse_ident()?))
    }

    /// Parse the `=` default of one generic parameter, by declared sort.
    ///
    /// Enter after `=`. A type default goes through `parse_type` (with a named rejection for an
    /// integer token); a size default consumes exactly one unsigned lexer integer and its span.
    /// Comma/`>` immediately after `=` gets the missing-value issue. Other wrong-class size
    /// payloads fail before consumption. `name` supplies the parameter identity in diagnostics.
    fn parse_generic_default(
        &mut self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> Result<GenericParamDefault, ParseError> {
        let missing = matches!(self.peek().kind, TokenKind::Comma | TokenKind::GtAscii);
        if missing {
            return Err(self.generic_default_missing_value_error(kind, name));
        }
        match kind {
            GenericParamKind::Type => {
                if let TokenKind::Integer(_) = self.peek().kind {
                    return Err(self.generic_default_wrong_class_error(kind, name));
                }
                Ok(GenericParamDefault::Type(Box::new(self.parse_type()?)))
            }
            GenericParamKind::Size => {
                if let TokenKind::Integer(value) = self.peek().kind {
                    let span = self.current_span();
                    self.advance();
                    return Ok(GenericParamDefault::Size { value, span });
                }
                Err(self.generic_default_wrong_class_error(kind, name))
            }
            GenericParamKind::Policy => {
                if !matches!(self.peek().kind, TokenKind::Ident(_)) {
                    return Err(self.generic_default_wrong_class_error(kind, name));
                }
                let member = self.parse_ident()?;
                let span = member.span;
                Ok(GenericParamDefault::Policy(member, span))
            }
        }
    }

    /// Canonical sort key carried in wrong-class diagnostics, independent of reader locale.
    fn generic_default_sort(kind: GenericParamKind) -> &'static str {
        match kind {
            GenericParamKind::Type => radix_lexer::KeywordId::Typus.canonical_key(),
            GenericParamKind::Size => radix_lexer::KeywordId::Magnitudo.canonical_key(),
            GenericParamKind::Policy => radix_lexer::KeywordId::Via.canonical_key(),
        }
    }

    /// Diagnostic payload-class key for a missing type or natural-literal default.
    fn generic_default_expectation(kind: GenericParamKind) -> &'static str {
        match kind {
            GenericParamKind::Type => "type_annotation",
            GenericParamKind::Size => "natural_literal",
            GenericParamKind::Policy => "policy_member",
        }
    }

    /// Diagnose the removed runtime-coalescing default spelling at the current token.
    fn vel_generic_default_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::RemovedCoalesceGenericDefault,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("keyword", "vel")
        .with_arg("replacement", "=")
    }

    /// Point at a parameter lacking a default after an earlier parameter supplied one.
    fn generic_default_not_trailing_error(&self, name: &Ident) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultNotTrailing,
            ParseErrorKind::TypeParameterInvalid,
            name.span,
        )
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
    }

    /// Identify the parameter and required payload class at an empty `=` default position.
    fn generic_default_missing_value_error(
        &self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultMissingValue,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
        .with_arg("expected", Self::generic_default_expectation(kind))
    }

    /// Identify both declared sort and parameter at a wrong-class default payload.
    fn generic_default_wrong_class_error(
        &self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultWrongClass,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("sort", Self::generic_default_sort(kind))
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
        .with_arg("expected", Self::generic_default_expectation(kind))
    }

    /// The numeric-family marker the current word claims before a parameter name, if any.
    ///
    /// `fractus` is the active locale's float type spelling; `signatus` / `insignatus` / `bits`
    /// are contextual type-parameter keywords. Each is a marker only when an identifier follows,
    /// so a lone spelling remains an ordinary parameter name (`<float>`, `<signed>`).
    fn starts_numeric_type_param(&self) -> Option<NumericParamKind> {
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return None;
        };
        if !matches!(self.peek_at(1).kind, TokenKind::Ident(_)) {
            return None;
        }
        match self.current_keyword_ident() {
            Some(TokenKind::Signatus) => return Some(NumericParamKind::Signed),
            Some(TokenKind::Insignatus) => return Some(NumericParamKind::Unsigned),
            Some(TokenKind::Bits) => return Some(NumericParamKind::Bits),
            Some(TokenKind::Verbum) => return Some(NumericParamKind::Word),
            Some(TokenKind::Pagina) => return Some(NumericParamKind::Page),
            _ => {}
        }
        let spelling = self.interner.resolve(symbol);
        let key = self
            .reader_type_latin_keys
            .get(spelling)
            .map(String::as_str)
            .or_else(|| {
                (self.keyword_surface != KeywordSurfaceMode::PackAuthoritative
                    || self.has_latin_fallback)
                    .then_some(spelling)
            })?;
        match radix_types::BuiltinTypeHead::from_canonical_name(key) {
            Some(radix_types::BuiltinTypeHead::Primitive(radix_types::Primitive::Float)) => {
                Some(NumericParamKind::Float)
            }
            Some(radix_types::BuiltinTypeHead::Decimal) => Some(NumericParamKind::Decimal),
            _ => None,
        }
    }
}
