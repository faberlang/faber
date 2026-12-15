//! Materialize build-time file embeds as typed HIR literals after typechecking.
//!
//! The driver owns path resolution, containment policy, dependency tracking, and file reads.
//! It supplies `InsereFiles`, keyed by exact authored path spelling; typechecking supplies the
//! expected slot type of each `Insere`. This pass combines those inputs without reopening files
//! or validating the driver's path policy. Missing table entries fail closed through the
//! `NoSourceRoot` rejection returned by `InsereFiles::get`.
//!
//! Successful embeds become escaped string payloads for `textus`, or hexadecimal byte payloads
//! for `octeti` and the supported `lista<b8>` representation. Payloads are interned in the HIR's
//! own mutable interner. Each visited embed becomes either a literal or a recovery `Error`:
//! IDs, spans, and type annotations are retained, including on rejected nodes. Presentation is
//! not updated here; lowering's authored-path sidecar uses the retained ID for Faber re-emission.
//!
//! Every rejection is accumulated as SEM061 `InsereInvalid` with an issue and authored path.
//! Rejected nodes cannot be mistaken for unresolved embeds by subsequent constant folding,
//! compile-time evaluation, or backends. The semantic coordinator invokes this only after
//! successful typechecking, before decimal-integer respelling and float/static folding. Source
//! preservation does not disable embed materialization. Only HIR kinds, the supplied interner,
//! and the returned diagnostic vector change; no files or processes are accessed.

use crate::embed::{InsereFiles, InsereSource, octeti_literal_payload, textus_literal_payload};
use crate::{SemanticError, SemanticErrorKind};
use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral, HirModule};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

/// Diagnostic ID of an embed whose slot is neither `textus` nor `octeti` (nor a
/// `lista<b8>` equivalent): no other type names file contents.
const ISSUE_TYPE_REQUIRED: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::EmbedTypeRequired;
/// Diagnostic ID of an embed into a `textus` slot whose bytes are not valid UTF-8.
const ISSUE_INVALID_UTF8: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::EmbedInvalidUtf8;

/// Replace every embed in `hir` with its file's literal, returning the
/// rejections found on the way.
///
/// The caller must supply successfully typechecked HIR with its own type arena
/// and interner. Each embed's expected slot type selects text or bytes; an absent
/// type is rejected if file lookup succeeds. `files` must contain the driver's
/// answers under exact authored spellings, without normalization by this pass.
/// Repeated occurrences share bytes but are folded and diagnosed individually.
///
/// Rewrites every visited embed kind while retaining its ID, type, and span, and
/// interns successful payloads. Empty files are valid. Empty returned diagnostics
/// means no visited embed failed, including when there were none; nonempty output
/// leaves successful folds in place and replaces failed embeds with `Error`.
/// There is no rollback. Calling again on the rewritten HIR does not reproduce
/// prior errors because those nodes are no longer `Insere` expressions.
///
/// # Panics
///
/// May panic if an embed's path symbol or visited type ID is out of bounds in
/// its corresponding arena.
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
    /// The driver's answer per authored path spelling; a missing entry yields
    /// the `NoSourceRoot` sentinel, not an empty file or a filesystem fallback.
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
    /// bytes as escaped UTF-8 text and rejects invalid sequences; `octeti`
    /// hex-encodes raw bytes, including invalid UTF-8. Empty bytes succeed for
    /// either kind. A driver rejection is returned unchanged before slot-type
    /// refusal, so unavailable bytes do not also report a misleading type error.
    /// No literal is interned on failure and this helper emits no diagnostic;
    /// the caller attaches the occurrence's span and authored path.
    fn literal_for(
        &mut self,
        path: Symbol,
        ty: Option<TypeId>,
    ) -> Result<HirLiteral, radix_diagnostics::DiagnosticId> {
        let primitive = ty.and_then(|ty| self.slot_primitive(ty));
        let authored = self.interner.resolve(path).to_owned();
        let bytes = match self.files.get(&authored) {
            InsereSource::Bytes(bytes) => bytes,
            InsereSource::Rejected(rejection) => return Err(rejection.diagnostic_id()),
        };
        match primitive {
            Some(Primitive::String) => {
                let text = std::str::from_utf8(bytes).map_err(|_| ISSUE_INVALID_UTF8)?;
                let payload = self.interner.intern(&textus_literal_payload(text));
                Ok(HirLiteral::String(payload))
            }
            Some(Primitive::Bytes) => {
                let payload = self.interner.intern(&octeti_literal_payload(bytes));
                Ok(HirLiteral::Bytes(payload))
            }
            _ => Err(ISSUE_TYPE_REQUIRED),
        }
    }

    /// The primitive a slot expects from an embed: `textus`, `octeti`, or a
    /// byte-list spelled `lista<b8>` (whose elements are raw bytes, so the
    /// bytes payload fits). Outer aliases are peeled; array elements must be
    /// directly `b8`, not an alias of it. Any primitive is returned as-is for
    /// `literal_for` to accept or reject; `None` means no primitive or byte-array
    /// representation was recognized. Access markers are not peeled here.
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
                    return Some(Primitive::Bytes);
                }
                _ => return None,
            }
        }
    }

    /// Record one SEM061 rejection for the embed at `path`.
    fn reject(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        path: Symbol,
        span: radix_lexer::Span,
    ) {
        let path = self.interner.resolve(path).to_owned();
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::InsereInvalid, span)
                .with_arg("path", path),
        );
    }
}

impl HirVisitorMut for Fold<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Walk wrappers before inspecting their kind so embeds under conversions
        // and compile-time forms are materialized too. Replacement is safe here:
        // an `Insere` itself has no children whose effects could be discarded.
        walk_expr_mut(self, expr);
        let HirExpressionKind::Embed(path) = expr.kind else {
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
