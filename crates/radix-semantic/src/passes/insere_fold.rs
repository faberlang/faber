//! Build-time file embeds fold to literals right after typecheck.
//!
//! Typecheck types every `insere "path"` node from the slot it fills
//! (`textus` or `octeti`). This pass replaces each node with the file's
//! contents as a literal of that type, reading the bytes the driver resolved
//! into [`InsereFiles`]. After it no `Insere` node survives, so statica
//! folding, the praefixum runner, and every backend only ever see literals.
//! The expression id is kept: the authored path rides the presentation
//! sidecar under that id, which is how Faber re-emission prints the embed
//! instead of the bytes.
//!
//! Every rejection is SEM061 with a named issue; the failing node becomes an
//! `Error` expression so nothing downstream reads a half-folded embed. The
//! pass itself performs no file I/O — the driver resolved every path before
//! analysis, and this fold only reads that answer.

use crate::insere::{InsereFiles, InsereSource, octeti_literal_payload, textus_literal_payload};
use crate::{SemanticError, SemanticErrorKind};
use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral, HirModule};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

/// Issue of an embed whose slot is neither `textus` nor `octeti` (nor a
/// `lista<b8>` equivalent): no other type names file contents.
const ISSUE_TYPE_REQUIRED: &str = "insere_type_required";
/// Issue of an embed into a `textus` slot whose bytes are not valid UTF-8.
const ISSUE_INVALID_UTF8: &str = "insere_invalid_utf8";

/// Replace every embed in `hir` with its file's literal, returning the
/// rejections found on the way.
///
/// Runs only on the typechecker's success path: each `Insere` node's `ty`
/// names the slot that decides the literal kind. Mutates `interner` by
/// interning the synthesized literal payloads. Never fails as a whole;
/// rejected nodes become `Error` expressions and their issues are returned
/// as errors for the caller's diagnostic handling.
#[must_use]
pub fn fold(
    hir: &mut HirModule,
    files: &InsereFiles,
    types: &TypeTable,
    interner: &mut Interner,
) -> Vec<SemanticError> {
    let mut pass = Fold {
        files,
        types,
        interner,
        errors: Vec::new(),
    };
    pass.visit_program_mut(hir);
    pass.errors
}

/// The fold state: the driver's resolved files, the type table that names
/// each slot, the interner for new literal payloads, and the errors found.
struct Fold<'a> {
    /// The driver's answer per authored path spelling.
    files: &'a InsereFiles,
    /// Finished typechecker types; each embed's slot type selects its
    /// literal kind.
    types: &'a TypeTable,
    /// Interns the synthesized payload symbols.
    interner: &'a mut Interner,
    /// SEM061 rejections, one per failed embed.
    errors: Vec<SemanticError>,
}

impl Fold<'_> {
    /// The embed's literal kind, or the issue naming why it cannot be built.
    ///
    /// The slot's primitive decides the payload: `textus` re-encodes the
    /// bytes as UTF-8 text and rejects invalid sequences, `octeti` takes the
    /// raw bytes, and anything else is not a file-shaped slot. A driver
    /// rejection (missing file, escaping path, …) is reported with the
    /// driver's own issue unchanged.
    fn literal_for(
        &mut self,
        path: Symbol,
        ty: Option<TypeId>,
    ) -> Result<HirLiteral, &'static str> {
        let primitive = ty.and_then(|ty| self.slot_primitive(ty));
        let authored = self.interner.resolve(path).to_owned();
        let bytes = match self.files.get(&authored) {
            InsereSource::Bytes(bytes) => bytes,
            InsereSource::Rejected(rejection) => return Err(rejection.issue()),
        };
        match primitive {
            Some(Primitive::Textus) => {
                let text = std::str::from_utf8(bytes).map_err(|_| ISSUE_INVALID_UTF8)?;
                let payload = self.interner.intern(&textus_literal_payload(text));
                Ok(HirLiteral::String(payload))
            }
            Some(Primitive::Octeti) => {
                let payload = self.interner.intern(&octeti_literal_payload(bytes));
                Ok(HirLiteral::Octeti(payload))
            }
            _ => Err(ISSUE_TYPE_REQUIRED),
        }
    }

    /// The primitive a slot expects from an embed: `textus`, `octeti`, or a
    /// byte-list spelled `lista<b8>` (whose elements are raw bytes, so the
    /// octeti payload fits). Aliases are peeled. `None` for anything else.
    fn slot_primitive(&self, mut ty: TypeId) -> Option<Primitive> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(primitive) => return Some(*primitive),
                Type::Array(element)
                    if matches!(
                        self.types.get(*element),
                        Type::Bits(radix_types::BitsWidth::B8)
                    ) =>
                {
                    return Some(Primitive::Octeti);
                }
                _ => return None,
            }
        }
    }

    /// Record one SEM061 rejection for the embed at `path`.
    fn reject(&mut self, issue: &'static str, path: Symbol, span: radix_lexer::Span) {
        let path = self.interner.resolve(path).to_owned();
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::InsereInvalid, span)
                .with_arg("issue", issue)
                .with_arg("path", path),
        );
    }
}

impl HirVisitorMut for Fold<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Children first: an `Insere` node has none, so this order only
        // means an embed nested inside another expression is still reached.
        walk_expr_mut(self, expr);
        let HirExpressionKind::Insere(path) = expr.kind else {
            return;
        };
        match self.literal_for(path, expr.ty) {
            Ok(literal) => expr.kind = HirExpressionKind::Literal(literal),
            Err(issue) => {
                self.reject(issue, path, expr.span);
                // The `Error` kind stops every later phase from reading the
                // embed as though it had folded.
                expr.kind = HirExpressionKind::Error;
            }
        }
    }
}
