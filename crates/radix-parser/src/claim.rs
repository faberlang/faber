//! Post-parse accounting for retained `#` line comments.
//!
//! Compares lexer `LineComment` and `InlineLineComment` tokens with trivia carried by the
//! untyped `radix_syntax::Program`. The lexer marks inline comments; `lib.rs`, `decl.rs`, and
//! `stmt.rs` own attachment to syntax boundaries. Unclaimed inline comments become the named
//! LEX007 placement refusal, while unclaimed line-start comments keep the existing placement
//! diagnostic. This module neither attaches comments nor checks their contents or semantics.
//!
//! `Parser::parse_program` invokes `check` after parsing and recovery, before
//! moving the interner into `ParseResult`. It skips this check when the parse
//! budget is exhausted, since the remaining source was deliberately not parsed.
//! Tokens, tree spans, and the interner must belong to the same source: claims
//! use source byte offsets, not syntax node IDs or comment text.
//!
//! A temporary set records retained comment starts. Each raw comment token absent
//! from that set adds one structured diagnostic: inline comments get LEX007, while
//! unclaimed line-start comments get `CommentPlacementInvalid`. Existing errors
//! remain; the tree, cursor, tokens, and interner are unchanged. No diagnostics are rendered,
//! and no files or processes are accessed. The caller returns these errors in `ParseResult`
//! for the driver to retain at the boundary with semantic analysis.
//!
//! An explicit carrier walk handles declaration and branch trivia; a companion
//! syntax visitor reaches selected expression-owned blocks. Their coverage and
//! limitations are described on `claimed_comment_spans`; extending syntax trivia
//! requires reviewing both walks rather than relying on token navigation.

use crate::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::{DiagnosticId, PhaseErrorKind};
use radix_lexer::{LexErrorKind, Span, TokenKind};
use radix_syntax::{
    BlockStmt, CatchClause, ClassDecl, ClassMemberKind, DescribeDecl, ElseClause, FuncDecl, IfBody,
    Program, Stmt, StmtKind, Trivia,
};
use radix_syntax::{Visitor, walk_expr, walk_stmt};
use std::collections::HashSet;

/// Stable `issue` argument paired with `ParseErrorKind::CommentPlacementInvalid`.
///
/// The diagnostic catalog identifies this pair as `PARSE060.invalid_comment_placement`.
/// Tests compare the issue and comment facts rather than localized prose.
pub(crate) const INVALID_COMMENT_PLACEMENT_ISSUE: &str = "invalid_comment_placement";

/// Append one placement error per raw comment token missing from the retained-trivia set.
///
/// The caller must supply the final tree for this parser's tokens and interner,
/// and avoid calling this on a tree truncated by an exhausted parse budget.
/// Existing syntax errors do not suppress this check: comments lost to recovery
/// can also receive placement errors. New errors follow token-stream order and
/// carry the full token span, the stable `issue`, and the resolved `comment`
/// payload (without `#`, with trailing whitespace already trimmed by the lexer).
/// An empty payload is still a comment and is checked normally.
///
/// Only `parser.errors` is mutated. Repeated calls append the same findings
/// again; the routine does not deduplicate against existing diagnostics.
///
/// # Panics
///
/// Panics if an unclaimed comment's symbol is out of range for the parser's
/// interner; matching lexer output supplies valid symbols.
pub(super) fn check(parser: &mut Parser, program: &Program) {
    let claimed = claimed_comment_spans(program);
    // Own the payloads before appending errors so token/interner borrows do not
    // overlap diagnostic accumulation, and diagnostics need no later symbol lookup.
    let unclaimed: Vec<(Span, String, bool)> = parser
        .tokens
        .iter()
        .filter_map(|token| match token.kind {
            TokenKind::LineComment(text) if !claimed.contains(&token.span.start) => {
                Some((token.span, parser.interner.resolve(text).to_owned(), false))
            }
            TokenKind::InlineLineComment(text) if !claimed.contains(&token.span.start) => {
                Some((token.span, parser.interner.resolve(text).to_owned(), true))
            }
            _ => None,
        })
        .collect();
    for (span, text, inline) in unclaimed {
        if inline {
            let mut error = ParseError::from_id(
                DiagnosticId::InlineHashAfterCode,
                ParseErrorKind::LexError,
                span,
            )
            .with_arg("comment", text);
            error.error_kind = Some(PhaseErrorKind::Lex(LexErrorKind::InlineComment));
            // A rejected inline comment can make the parser lose later syntax
            // (for example, a closing brace after `#`). Report the lexical
            // cause before recovery errors so callers see the useful phase.
            let first_non_lex = parser
                .errors
                .iter()
                .take_while(|existing| matches!(existing.error_kind, Some(PhaseErrorKind::Lex(_))))
                .count();
            parser.errors.insert(first_non_lex, error);
        } else {
            parser.errors.push(
                ParseError::from_id(
                    DiagnosticId::CommentPlacementInvalid,
                    ParseErrorKind::CommentPlacementInvalid,
                    span,
                )
                .with_arg("issue", INVALID_COMMENT_PLACEMENT_ISSUE)
                .with_arg("comment", text),
            );
        }
    }
}

/// Collect source byte offsets of comments in the trivia carriers reached by both walks.
///
/// Each lexer `LineComment` has a unique start within one source. Membership
/// therefore needs neither the interner nor the comment text. The result is an
/// unordered, owned set; it is empty when no reached carrier contains a comment.
/// Duplicate visits or duplicate carriers collapse to one start, so membership
/// proves retention somewhere, not unique ownership. Span ends and payloads are
/// not validated against lexer tokens. Tests use this set to compare retention
/// with the raw token stream.
///
/// Expression coverage depends on `radix_syntax`'s selected visitor children:
/// computed object keys and spreads (copy sources) are traversed; bare object
/// field names and string keys are not. Nested-suite hooks and tests are
/// traversed subject to the walker depth limit.
/// The companion visitor collects statement-leading and block-end trivia, not
/// branch-link or declaration-member trivia reached only through expressions.
/// It also inherits the no-op depth-exceeded hook, so pruned subtrees are not
/// reported here. Completeness for arbitrary constructed trees is not verified;
/// this is accounting for parser-produced syntax, not a general AST validator.
pub(crate) fn claimed_comment_spans(program: &Program) -> HashSet<u32> {
    let mut claimed = HashSet::new();
    claim_program(program, &mut claimed);
    claimed
}

/// Combine file-boundary and explicit statement carriers with the companion syntax walk.
///
/// An absent region contributes no trivia; an empty statement list can still
/// contribute program-end comments, as in a comment-only file.
fn claim_program(program: &Program, claimed: &mut HashSet<u32>) {
    claim_trivia(&program.end_trivia, claimed);
    if let Some(region) = &program.region {
        claim_trivia(&region.leading_trivia, claimed);
    }
    for stmt in &program.statements {
        claim_stmt(stmt, claimed);
    }

    // The explicit walk handles carriers that the syntax visitor omits, but
    // does not descend into expressions. Reuse that visitor to reach blocks in
    // closures, compile-time expressions, traps, and other covered expressions.
    // The walks overlap on ordinary blocks; set insertion makes that harmless.
    let mut expression_blocks = ExpressionBlockTrivia { claimed };
    for stmt in &program.statements {
        expression_blocks.visit_stmt(stmt);
    }
}

/// Supplement the explicit carrier walk with trivia at visited statements and blocks.
///
/// Default expression/type callbacks provide structural descent, not trivia
/// inspection. Coverage remains limited to the syntax visitor's selected fields.
struct ExpressionBlockTrivia<'a> {
    /// Shared accumulator; claims made by the explicit walk must remain present.
    claimed: &'a mut HashSet<u32>,
}

impl Visitor for ExpressionBlockTrivia<'_> {
    /// Include statement-leading comments, then retain the default child traversal.
    fn visit_stmt(&mut self, stmt: &Stmt) {
        claim_trivia(&stmt.leading_trivia, self.claimed);
        claim_comment(stmt.trailing_comment.as_ref(), self.claimed);
        match &stmt.kind {
            StmtKind::If(si) => {
                claim_catch(si.catch.as_ref(), self.claimed);
                if let Some(else_) = &si.else_ {
                    claim_else(else_, self.claimed);
                }
            }
            StmtKind::For(itera) => claim_catch(itera.catch.as_ref(), self.claimed),
            StmtKind::Switch(elige) => claim_catch(elige.catch.as_ref(), self.claimed),
            StmtKind::Do(fac) => {
                claim_catch(fac.catch.as_ref(), self.claimed);
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    /// Expression-owned fac closures have continuation carriers outside a statement callback.
    fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
        if let radix_syntax::ExprKind::Read(read) = &expr.kind {
            claim_trivia(&read.line_leading_trivia, self.claimed);
        }
        if let radix_syntax::ExprKind::Closure(closure) = &expr.kind
            && let radix_syntax::ClosureBody::Do(fac) = &closure.body
        {
            claim_catch(fac.catch.as_ref(), self.claimed);
        }
        walk_expr(self, expr);
    }

    /// Include opening- and closing-boundary comments that the default block walker ignores.
    ///
    /// Re-enter through `visit_stmt` so statements inside expression-owned blocks
    /// contribute leading trivia as well as any further nested blocks.
    fn visit_block(&mut self, block: &BlockStmt) {
        claim_trivia(&block.end_trivia, self.claimed);
        claim_comment(block.opener_comment.as_ref(), self.claimed);
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
    }

    fn visit_space_expr(&mut self, space: &radix_syntax::SpaceExpr) {
        if let radix_syntax::SpaceExprKind::Refine { refinement, .. } = &space.kind {
            claim_trivia(&refinement.end_trivia, self.claimed);
            claim_comment(refinement.opener_comment.as_ref(), self.claimed);
            for constraint in &refinement.constraints {
                claim_trivia(&constraint.leading_trivia, self.claimed);
                claim_comment(constraint.trailing_comment.as_ref(), self.claimed);
            }
        }
        radix_syntax::walk_space_expr(self, space);
    }
}

/// Claim a statement's leading trivia and explicitly modeled declaration/body carriers.
///
/// Recurses through statement-owned bodies, but leaves expression children to
/// `ExpressionBlockTrivia`. The exhaustive match makes new statement forms a
/// review point for trivia ownership, including forms with no extra carriers.
fn claim_stmt(stmt: &Stmt, claimed: &mut HashSet<u32>) {
    claim_trivia(&stmt.leading_trivia, claimed);
    claim_comment(stmt.trailing_comment.as_ref(), claimed);
    match &stmt.kind {
        StmtKind::Func(func) => claim_func_decl(func, claimed),
        StmtKind::Class(class) => claim_class_members(class, claimed),
        StmtKind::Interface(interface) => {
            for size in &interface.sizes {
                claim_trivia(&size.leading_trivia, claimed);
            }
            for method in &interface.methods {
                claim_trivia(&method.leading_trivia, claimed);
            }
        }
        StmtKind::Enum(enum_decl) => {
            for member in &enum_decl.members {
                claim_trivia(&member.leading_trivia, claimed);
            }
        }
        StmtKind::Union(union_decl) => {
            for field in &union_decl.shared_fields {
                claim_trivia(&field.leading_trivia, claimed);
            }
            for variant in &union_decl.variants {
                claim_trivia(&variant.leading_trivia, claimed);
            }
        }
        StmtKind::Schema(schema) => {
            claim_trivia(&schema.end_trivia, claimed);
            for column in &schema.columns {
                claim_trivia(&column.leading_trivia, claimed);
            }
        }
        StmtKind::Space(space) => {
            claim_trivia(&space.end_trivia, claimed);
            claim_comment(space.opener_comment.as_ref(), claimed);
            for axis in &space.axes {
                claim_trivia(&axis.leading_trivia, claimed);
                claim_comment(axis.trailing_comment.as_ref(), claimed);
            }
            for constraint in &space.constraints {
                claim_trivia(&constraint.leading_trivia, claimed);
                claim_comment(constraint.trailing_comment.as_ref(), claimed);
            }
            for method in &space.methods {
                claim_trivia(&method.leading_trivia, claimed);
                claim_comment(method.trailing_comment.as_ref(), claimed);
            }
        }
        // These forms add no carriers to this explicit walk. Their expression
        // children are considered separately where the syntax visitor covers them.
        StmtKind::Var(_)
        | StmtKind::SizeDecl(_)
        | StmtKind::TypeAlias(_)
        | StmtKind::Import(_)
        | StmtKind::Extract(_)
        | StmtKind::Expr(_)
        | StmtKind::IncDec(_)
        | StmtKind::Return(_)
        | StmtKind::ReturnThread(_)
        | StmtKind::Break(_)
        | StmtKind::Continue(_)
        | StmtKind::Throw(_)
        | StmtKind::Panic(_)
        | StmtKind::Pass(_)
        | StmtKind::Assert(_)
        | StmtKind::Require(_)
        | StmtKind::Reject(_)
        | StmtKind::Output(_)
        | StmtKind::ReturnAwait(_)
        | StmtKind::AwaitDiscard(_)
        | StmtKind::YieldAwait(_)
        | StmtKind::Stop => {}
        StmtKind::Describe(probandum) => claim_describe(probandum, claimed),
        StmtKind::Test(proba) => claim_block(&proba.body, claimed),
        StmtKind::Block(block) => claim_block(block, claimed),
        StmtKind::If(si) => {
            claim_if_body(&si.then, claimed);
            claim_catch(si.catch.as_ref(), claimed);
            if let Some(else_) = &si.else_ {
                claim_else(else_, claimed);
            }
        }
        StmtKind::For(itera) => {
            claim_if_body(&itera.body, claimed);
            claim_catch(itera.catch.as_ref(), claimed);
        }
        StmtKind::Switch(elige) => {
            for case in &elige.cases {
                claim_if_body(&case.body, claimed);
            }
            if let Some(default) = &elige.default {
                claim_if_body(&default.body, claimed);
            }
            claim_catch(elige.catch.as_ref(), claimed);
        }
        StmtKind::Match(discerne) => {
            for arm in &discerne.arms {
                claim_if_body(&arm.body, claimed);
            }
            if let Some(default) = &discerne.default {
                claim_if_body(&default.body, claimed);
            }
        }
        StmtKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                claim_if_body(&clause.body, claimed);
            }
        }
        StmtKind::Do(fac) => {
            claim_block(&fac.body, claimed);
            claim_catch(fac.catch.as_ref(), claimed);
        }
        StmtKind::Entry(incipit) => claim_if_body(&incipit.body, claimed),
    }
}

/// Include class-end and member-leading trivia, plus bodies of methods only.
///
/// Field initializers are expressions and belong to the companion walk.
fn claim_class_members(class: &ClassDecl, claimed: &mut HashSet<u32>) {
    claim_trivia(&class.end_trivia, claimed);
    claim_comment(class.opener_comment.as_ref(), claimed);
    for member in &class.members {
        claim_trivia(&member.leading_trivia, claimed);
        claim_comment(member.trailing_comment.as_ref(), claimed);
        if let ClassMemberKind::Method(func) = &member.kind {
            claim_func_decl(func, claimed);
        }
    }
}

/// Include declaration-leading trivia and the body when a function has one.
///
/// `None` is a bodyless declaration, not a missing traversal result. Parameter
/// defaults and other expression children are left to the companion walk.
fn claim_func_decl(func: &FuncDecl, claimed: &mut HashSet<u32>) {
    claim_trivia(&func.leading_trivia, claimed);
    if let Some(body) = &func.body {
        claim_block(body, claimed);
    }
}

/// Include a block's closing-boundary trivia and recurse through its statements.
///
/// End trivia remains meaningful for an empty block: it has no following
/// statement to own those comments.
fn claim_block(block: &BlockStmt, claimed: &mut HashSet<u32>) {
    claim_trivia(&block.end_trivia, claimed);
    claim_comment(block.opener_comment.as_ref(), claimed);
    for stmt in &block.statements {
        claim_stmt(stmt, claimed);
    }
}

/// Preserve the carrier distinction between a braced body and an `ergo` statement.
///
/// A single-statement body has statement-leading trivia, not a synthetic block end.
fn claim_if_body(body: &IfBody, claimed: &mut HashSet<u32>) {
    match body {
        IfBody::Block(block) => claim_block(block, claimed),
        IfBody::Then(stmt) => claim_stmt(stmt, claimed),
    }
}

/// Include an attached catch continuation, its leading comment run, and handler body; `None` means
/// there is no catch to inspect.
fn claim_catch(catch: Option<&CatchClause>, claimed: &mut HashSet<u32>) {
    if let Some(catch) = catch {
        claim_trivia(&catch.leading_trivia, claimed);
        claim_block(&catch.body, claimed);
    }
}

/// Include branch-link trivia, each branch body/catch, and any further `sin` tail.
///
/// Inter-branch comments belong to the link itself rather than either body's
/// statements. The generic syntax visitor skips these link trivia fields.
fn claim_else(secus: &ElseClause, claimed: &mut HashSet<u32>) {
    match secus {
        ElseClause::ElseIf {
            stmt: si,
            leading_trivia,
        } => {
            claim_trivia(leading_trivia, claimed);
            claim_if_body(&si.then, claimed);
            claim_catch(si.catch.as_ref(), claimed);
            if let Some(else_) = &si.else_ {
                claim_else(else_, claimed);
            }
        }
        ElseClause::Block {
            body,
            catch,
            leading_trivia,
        } => {
            claim_trivia(leading_trivia, claimed);
            claim_block(body, claimed);
            claim_catch(catch.as_ref(), claimed);
        }
        ElseClause::Stmt {
            stmt,
            catch,
            leading_trivia,
        } => {
            claim_trivia(leading_trivia, claimed);
            claim_stmt(stmt, claimed);
            claim_catch(catch.as_ref(), claimed);
        }
    }
}

/// Recurse through hook/test blocks and nested suites at every stored suite level.
///
/// Suite wrappers have no trivia lists of their own. Role-partitioned vectors
/// need not be merged into source order because claims are set membership only.
/// Expression-owned blocks still depend on the companion visitor's coverage.
fn claim_describe(probandum: &DescribeDecl, claimed: &mut HashSet<u32>) {
    for setup in &probandum.body.setup {
        claim_block(&setup.body, claimed);
    }
    for test in &probandum.body.tests {
        claim_block(&test.body, claimed);
    }
    for nested in &probandum.body.nested {
        claim_describe(nested, claimed);
    }
}

fn claim_comment(comment: Option<&radix_syntax::CommentLine>, claimed: &mut HashSet<u32>) {
    if let Some(comment) = comment {
        claimed.insert(comment.span.start);
    }
}

/// Add comment starts without resolving text or changing existing claims.
///
/// Empty lists contribute nothing. Newlines preserve layout in the tree but
/// are not comment tokens, so they cannot satisfy a comment claim.
fn claim_trivia(trivia: &[Trivia], claimed: &mut HashSet<u32>) {
    for item in trivia {
        if let Trivia::CommentLine(comment) = item {
            claimed.insert(comment.span.start);
        }
    }
}
