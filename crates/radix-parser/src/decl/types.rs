//! Declaration parsing: types.

use super::*;

impl Parser {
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
    pub(super) fn parse_class_decl(&mut self) -> Result<StmtKind, ParseError> {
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
    pub(crate) fn at_retired_abstractus_decl(&self) -> bool {
        self.current_ident_is(RETIRED_ABSTRACTUS)
            && self.keyword_ident_at(1) == Some(TokenKind::Genus)
    }

    /// Whether the current word is the retired `sub Parent` genus clause.
    ///
    /// The old shape was `sub IDENT` directly after the genus name and type
    /// parameters, where no other identifier is legal.
    pub(super) fn at_retired_sub_clause(&self) -> bool {
        self.current_ident_is(RETIRED_SUB) && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
    }

    /// Construct the removed-inheritance diagnostic at the current token without consuming it.
    ///
    /// `keyword` is the canonical removed word, not a locale lookup. Callers return the error to
    /// their enclosing recovery loop; constructing it does not append to the parser's error list.
    pub(crate) fn inheritance_removed_error(&self, keyword: &'static str) -> ParseError {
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
    pub(super) fn parse_field_decl(&mut self, genus_member: bool) -> Result<FieldDecl, ParseError> {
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
    pub(super) fn current_field_modifier(&self) -> Option<FieldModifier> {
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
    pub(super) fn retired_field_modifier_issue(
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
    pub(super) fn eat_field_modifier(
        &mut self,
        genus_member: bool,
    ) -> Option<(FieldModifier, bool)> {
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
    pub(super) fn at_removed_link_modifier(&self) -> bool {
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
    pub(super) fn parse_class_member(&mut self) -> Result<ClassMember, ParseError> {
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
    pub(super) fn parse_interface_decl(&mut self) -> Result<StmtKind, ParseError> {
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
    pub(super) fn parse_type_alias_decl(&mut self) -> Result<StmtKind, ParseError> {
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
    pub(super) fn parse_schema_decl(&mut self) -> Result<StmtKind, ParseError> {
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
    pub(crate) fn at_space_decl_head(&self) -> bool {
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
    pub(crate) fn at_space_member_head(&self) -> bool {
        self.check_keyword_ident(TokenKind::Axis)
            || self.is_keyword_key(radix_lexer::KeywordId::Cum)
            || self.is_keyword_key(radix_lexer::KeywordId::Sine)
            || (self.check_keyword_ident(TokenKind::Functio)
                && self.peek_at(1).kind != TokenKind::LParen)
    }

    /// `ordo` and `discretio` are data only, so an `implet` clause on
    /// the header is rejected with a pointed diagnostic before the body.
    pub(super) fn reject_sum_type_implements(&self) -> Result<(), ParseError> {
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
    pub(super) fn skip_sum_type_function(
        &mut self,
        annotated_from: Option<Span>,
    ) -> Result<bool, ParseError> {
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
    pub(super) fn variant_redeclares_shared_field(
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
    pub(super) fn annotation_is_shared(&self, annotation: &Annotation) -> bool {
        matches!(
            &annotation.kind,
            AnnotationKind::Statement(statement)
                if statement.args.is_empty()
                    && AnnotationFamily::from_symbol(statement.name.name, &self.interner)
                        == Some(AnnotationFamily::Shared)
        )
    }
}
