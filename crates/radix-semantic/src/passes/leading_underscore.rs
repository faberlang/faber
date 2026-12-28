//! Declaration-spelling warnings on parsed syntax, independent of HIR rewrites.
//!
//! `check` reads the source AST and its interner, returning warning-kind
//! `leading_underscore` findings at declared identifiers, never at uses. The
//! semantic coordinator enables it under `PassConfig::lint` alongside HIR
//! linting. Warning promotion belongs to the caller's diagnostic policy.
//! Unmarked top-level declarations are already module-private; an underscore
//! grants no additional visibility protection or exemption from unused warnings.
//!
//! Function/method, type, field, binding, parameter, and constant declarations
//! are classified here; name resolution and visibility enforcement live
//! elsewhere. A bare `_` is a hole or wildcard and does not warn. Syntax walkers
//! provide nested-body traversal, while this module identifies binding sites
//! explicitly so labels and referenced names are not mistaken for declarations.
//! The default depth-limit hook silently prunes excessive walker descent; an
//! empty result is not a completeness proof for arbitrarily deep syntax. The
//! AST is unchanged, and the pass performs no I/O or process execution.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_lexer::Interner;

use radix_syntax::{
    Annotation, AnnotationKind, BindingPattern, ClassMemberKind, Expr, ExprKind, ExtractField,
    FieldDecl, FuncDecl, Ident, Param, Pattern, PatternBind, Program, RouteAnnotation, Stmt,
    StmtKind, Visitor, walk_expr, walk_stmt,
};

const ISSUE_LEADING_UNDERSCORE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::LeadingUnderscore;

/// Declaration category carried by the structured warning's `kind` argument.
///
/// Categories describe source binding sites rather than resolver symbol kinds;
/// methods share `Function`, union variants share `Type`, and enum members share
/// `Static`. Use `spelling` for stable diagnostic argument values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclarationKind {
    /// A named function, class method, or interface method.
    Function,
    /// A type declaration or named union variant.
    Type,
    /// A class field or shared/variant field in a union.
    Field,
    /// A local, destructuring, loop, pattern, or catch binding.
    Local,
    /// A function, method, or closure parameter.
    Parameter,
    /// A top-level compile-time constant or enum member.
    Static,
}

impl DeclarationKind {
    /// Return the canonical diagnostic argument, not localized display prose.
    ///
    /// Every category has a nonempty static spelling; `Static` renders as
    /// `constant`, and callers need no interner or locale pack.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Type => "type",
            Self::Field => "field",
            Self::Local => "local",
            Self::Parameter => "parameter",
            Self::Static => "constant",
        }
    }
}

/// Warn on visited declarations with a leading `_`, excluding the bare hole.
///
/// `interner` must own the AST's identifier symbols. Findings follow traversal
/// order and carry `issue`, `name`, and `kind` arguments at the identifier span.
/// Binding aliases are checked instead of the names they select. The AST and
/// interner are read-only. An empty vector means no visited binding warned;
/// unhandled declaration forms and depth-pruned descendants produce no finding.
///
/// # Panics
///
/// Panics if a checked identifier symbol is outside `interner`.
#[must_use]
pub fn check(program: &Program, interner: &Interner) -> Vec<SemanticError> {
    let mut checker = Checker {
        interner,
        warnings: Vec::new(),
        top_level_stmt: None,
    };
    for stmt in &program.statements {
        checker.top_level_stmt = Some(stmt.id);
        checker.visit_stmt(stmt);
    }
    checker.warnings
}

/// Whether `name` is a `_`-prefixed identifier other than the bare hole.
fn has_leading_underscore(name: &str) -> bool {
    name.len() > 1 && name.starts_with('_')
}

/// Whether a function declaration came from the anonymous `answer '<route>' (...)` head.
///
/// The parser gives those declarations a synthesized placeholder name (`__answer_N`)
/// because no identifier is written in source; only their parameters and body are
/// author-declared names.
fn is_anonymous_answer_head(stmt_annotations: &[Annotation], decl: &FuncDecl) -> bool {
    stmt_annotations
        .iter()
        .chain(&decl.annotations)
        .any(|annotation| {
            matches!(
                annotation.kind,
                AnnotationKind::Route(RouteAnnotation {
                    head_form: true,
                    ..
                })
            )
        })
}

/// Source-site classification state; ordinary identifier visits intentionally do nothing.
struct Checker<'a> {
    interner: &'a Interner,
    warnings: Vec<SemanticError>,
    /// The top-level statement being walked; a `=` constant is a module
    /// constant only when it is that statement, never a nested local.
    top_level_stmt: Option<radix_syntax::NodeId>,
}

impl Checker<'_> {
    /// Emit one warning at the declaration, retaining structured arguments for renderers.
    fn ident(&mut self, ident: &Ident, kind: DeclarationKind) {
        let name = self.interner.resolve(ident.name);
        if has_leading_underscore(name) {
            self.warnings.push(
                SemanticError::from_id(
                    ISSUE_LEADING_UNDERSCORE,
                    SemanticErrorKind::Warning(WarningKind::LeadingUnderscore),
                    ident.span,
                )
                .with_arg("name", name)
                .with_arg("kind", kind.spelling()),
            );
        }
    }

    /// Check the signature here; the statement walker owns defaults and the body.
    fn function(&mut self, decl: &FuncDecl) {
        self.ident(&decl.name, DeclarationKind::Function);
        self.params(&decl.params);
    }

    /// Parameter names are declarations even for signatures without bodies.
    fn params(&mut self, params: &[Param]) {
        for param in params {
            self.ident(&param.name, DeclarationKind::Parameter);
        }
    }

    /// Check only the field name; initializer names are uses or nested declarations.
    fn field(&mut self, field: &FieldDecl) {
        self.ident(&field.name, DeclarationKind::Field);
    }

    /// An `ex` / pattern field binds its alias when written, else its name.
    fn ex_field(&mut self, field: &ExtractField) {
        self.ident(
            field.alias.as_ref().unwrap_or(&field.name),
            DeclarationKind::Local,
        );
    }

    /// Follow introduced names through destructuring, excluding wildcard slots.
    fn binding(&mut self, pattern: &BindingPattern, kind: DeclarationKind) {
        match pattern {
            BindingPattern::Ident(ident) => self.ident(ident, kind),
            BindingPattern::Wildcard(_) | BindingPattern::NameHole(_) => {}
            BindingPattern::Array {
                elements, is_rest, ..
            } => {
                for element in elements {
                    self.binding(element, kind);
                }
                if let Some(rest) = is_rest {
                    self.ident(rest, kind);
                }
            }
            BindingPattern::Object {
                fields, is_rest, ..
            } => {
                for field in fields {
                    self.ident(field.alias.as_ref().unwrap_or(&field.name), kind);
                }
                if let Some(rest) = is_rest {
                    self.ident(rest, kind);
                }
            }
        }
    }

    /// Classify only the bindings attached to a matched constructor or path.
    fn pattern_bind(&mut self, bind: &PatternBind) {
        match bind {
            PatternBind::Alias(ident) => self.ident(ident, DeclarationKind::Local),
            PatternBind::Bindings { bindings, .. } => {
                for field in bindings {
                    self.ex_field(field);
                }
            }
        }
    }

    /// Pattern heads are references; only attached aliases and destructuring bind names.
    fn pattern(&mut self, pattern: &Pattern) {
        let bind = match pattern {
            Pattern::Ident(_, bind) | Pattern::Type(_, bind) => bind.as_ref(),
            Pattern::Path(path) => path.bind.as_ref(),
            Pattern::Or(alternatives) => {
                for alternative in alternatives {
                    self.pattern(alternative);
                }
                None
            }
            Pattern::Wildcard(_) | Pattern::Literal(..) | Pattern::NegatedLiteral(..) => None,
        };
        if let Some(bind) = bind {
            self.pattern_bind(bind);
        }
    }

    /// A missing catch clause introduces no binding to inspect.
    fn catch_binding(&mut self, catch: Option<&radix_syntax::CatchClause>) {
        if let Some(catch) = catch {
            self.ident(&catch.binding, DeclarationKind::Local);
        }
    }

    /// Declarations introduced directly by `stmt`; nested bodies are reached
    /// by the walker.
    fn declarations(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                let module_constant = decl.compile_time && self.top_level_stmt == Some(stmt.id);
                let kind = if module_constant {
                    DeclarationKind::Static
                } else {
                    DeclarationKind::Local
                };
                self.binding(&decl.binding, kind);
            }
            StmtKind::SizeDecl(decl) => {
                let module_constant = decl.is_static && self.top_level_stmt == Some(stmt.id);
                let kind = if module_constant {
                    DeclarationKind::Static
                } else {
                    DeclarationKind::Local
                };
                self.ident(&decl.name, kind);
            }
            StmtKind::Func(decl) => {
                if is_anonymous_answer_head(&stmt.annotations, decl) {
                    self.params(&decl.params);
                } else {
                    self.function(decl);
                }
            }
            StmtKind::Class(decl) => {
                self.ident(&decl.name, DeclarationKind::Type);
                for member in &decl.members {
                    match &member.kind {
                        ClassMemberKind::Field(field) => self.field(field),
                        ClassMemberKind::ConstSize { name, .. } => {
                            self.ident(name, DeclarationKind::Field);
                        }
                        ClassMemberKind::Method(method) => self.function(method),
                    }
                }
            }
            StmtKind::Interface(decl) => {
                self.ident(&decl.name, DeclarationKind::Type);
                for method in &decl.methods {
                    self.ident(&method.name, DeclarationKind::Function);
                    self.params(&method.params);
                }
            }
            StmtKind::TypeAlias(decl) => self.ident(&decl.name, DeclarationKind::Type),
            StmtKind::Schema(decl) => self.ident(&decl.name, DeclarationKind::Type),
            StmtKind::Space(decl) => {
                self.ident(&decl.name, DeclarationKind::Type);
                for axis in &decl.axes {
                    self.ident(&axis.name, DeclarationKind::Field);
                }
                for method in &decl.methods {
                    self.ident(&method.name, DeclarationKind::Function);
                }
            }
            StmtKind::Enum(decl) => {
                self.ident(&decl.name, DeclarationKind::Type);
                for member in &decl.members {
                    self.ident(&member.name, DeclarationKind::Static);
                }
            }
            StmtKind::Union(decl) => {
                self.ident(&decl.name, DeclarationKind::Type);
                for shared in &decl.shared_fields {
                    self.field(&shared.field);
                }
                for variant in &decl.variants {
                    self.ident(&variant.name, DeclarationKind::Type);
                    for field in &variant.fields {
                        self.ident(&field.name, DeclarationKind::Field);
                    }
                }
            }
            StmtKind::Extract(stmt) => {
                for field in &stmt.fields {
                    self.ex_field(field);
                }
                if let Some(rest) = &stmt.is_rest {
                    self.ident(rest, DeclarationKind::Local);
                }
            }
            StmtKind::For(stmt) => {
                for group in &stmt.bindings {
                    for binding in group {
                        self.binding(binding, DeclarationKind::Local);
                    }
                }
                self.catch_binding(stmt.catch.as_ref());
            }
            StmtKind::Match(stmt) => {
                for arm in &stmt.arms {
                    for pattern in &arm.patterns {
                        self.pattern(pattern);
                    }
                }
            }
            StmtKind::If(stmt) => self.catch_binding(stmt.catch.as_ref()),
            StmtKind::Switch(stmt) => self.catch_binding(stmt.catch.as_ref()),
            StmtKind::Do(stmt) => self.catch_binding(stmt.catch.as_ref()),
            _ => {}
        }
    }
}

impl Visitor for Checker<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        self.declarations(stmt);
        walk_stmt(self, stmt);
    }

    // Closure signatures have no statement declaration hook, so classify their
    // parameters and expression-form catch binding before walking the body.
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Closure(closure) = &expr.kind {
            for param in &closure.params {
                self.ident(&param.name, DeclarationKind::Parameter);
            }
            if let radix_syntax::ClosureBody::Do(fac) = &closure.body {
                self.catch_binding(fac.catch.as_ref());
            }
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "leading_underscore_test.rs"]
mod tests;
