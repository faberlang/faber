//! Shape recognition and Lean source generation for additive zero-filled suffix obligations.
//!
//! The report collector resolves method names with the analyzed module's interner and inspects
//! named combine functions; this file recognizes inline closure bodies and explicit zero seeds.
//! It returns classifications and source strings, never a checked proof token. The generated
//! source models a `List Nat` fold, including the scan's final-fold projection, not floating-point
//! arithmetic, all scan prefixes, tensor masks, or target execution.
//!
//! Recognition is syntactic: an outer addition with no `HirLiteral::Float` below it is accepted
//! without checking which parameters its operands use. `FloatText` is not detected by that scan.
//! The caller must not interpret a shape match as independent proof of numeric neutrality or
//! semantic AIR admission. Lean acceptance of the generated prelude is not verified here.
//!
//! `report` turns these facts into aspect records, and `lean_checker` assembles the corresponding
//! prelude and theorem before invoking Lean. These helpers allocate only returned strings, borrow
//! HIR read-only, perform no I/O, launch no processes, and emit no diagnostics.

use crate::hir::visit::HirVisitor;
use crate::hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral};

/// Select the additive suffix theorem used for a reduction-shaped aspect record.
///
/// Both families use the same final-fold equality; selecting `Scan` does not assert equality
/// of every prefix or establish that a source method was admitted by semantic analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskNeutralityFamily {
    /// Fold a caller-built zero-filled suffix to one value.
    Reduce,
    /// Prefix-combine family whose mask proof uses the same fold projection.
    Scan,
}

impl MaskNeutralityFamily {
    /// Return the fixed lowercase report label, `"reduce"` or `"scan"`, without allocation.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Reduce => "reduce",
            Self::Scan => "scan",
        }
    }
}

/// Return the proof family for an AIR higher-order reduction method.
///
/// Exact spellings `reducta` and `cumulata` select fold and scan families. Every other spelling
/// returns `None`. This is a case-sensitive name lookup only: it checks neither receiver type,
/// arguments, nor semantic AIR eligibility. The caller must resolve a method symbol with its
/// own module's interner before passing the spelling here.
#[must_use]
pub fn reduction_family(method: &str) -> Option<MaskNeutralityFamily> {
    match method {
        "reducta" => Some(MaskNeutralityFamily::Reduce),
        "cumulata" => Some(MaskNeutralityFamily::Scan),
        _ => None,
    }
}

/// Recognize an inline closure with an outer binary addition and no plain float literal below it.
///
/// This does not check closure arity, parameter usage, operand types, or a general mathematical
/// identity. Only `HirLiteral::Float` is excluded by the subtree scan, not `FloatText` or paths
/// to floating-point values. A path or block-bodied closure returns `false`; the report builder
/// separately resolves named functions against module items. `false` is a shape decline, not a
/// diagnostic or proof that the source combine is nonadditive.
#[must_use]
pub fn is_additive_combine(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Clausura(_, _, _, body) => is_additive_body(body),
        _ => false,
    }
}

/// Return whether the seed is exactly `HirLiteral::Int(0)`.
///
/// Paths, folded-looking expressions, negated zero, and float zero are not accepted. The
/// recognizer does not consult the expression's type, infer identities, or evaluate constants;
/// accepting the seed alone says nothing about the combine operation's numeric carrier.
#[must_use]
pub fn is_integer_zero_seed(expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(0)))
}

/// Accept an outer `Add` expression when `contains_float` finds no plain float literal below it.
/// Shared by inline closure recognition and the report builder's named-function inspection;
/// neither path establishes that the two operands are exactly the combine parameters.
pub(crate) fn is_additive_body(expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Binary(HirBinOp::Add, _, _)) && !contains_float(expr)
}

/// Search the whole expression subtree for the plain `Float` literal variant.
///
/// The visitor continues after a hit so it needs no special subtree-control machinery. This
/// syntactic filter is not a floating-point type/effect analysis and does not match `FloatText`.
fn contains_float(expr: &HirExpression) -> bool {
    struct FloatFinder(bool);

    impl crate::hir::visit::HirVisitor for FloatFinder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Float(_))) {
                self.0 = true;
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }

    let mut finder = FloatFinder(false);
    finder.visit_expr(expr);
    finder.0
}

/// Shared Lean declarations used by every generated mask-neutrality theorem.
///
/// `dead` is caller-provided. The generated proof never constructs a mask in
/// the AIR region; `zeroFilledSuffix` models only the already-materialized
/// boundary value supplied to the reduction. Both theorems state the same
/// suffix law; the scan form gives that final-fold projection a separate theorem name, not a
/// proof of a scan implementation. Include this source before any emitted per-record theorem.
///
/// The generic `foldNeutralSuffix` statement quantifies a neutral element separately from the
/// zero hardcoded by `zeroFilledSuffix`. The generalized statement's validity is not verified;
/// returning this string must not be confused with successful Lean checking.
pub const MASK_NEUTRALITY_PRELUDE: &str = r"-- Machine-checked structural evidence for the AIR maskless zero-fill route.
-- The caller supplies the dead-lane count; this module performs no mask construction.
def foldWith (combine : Nat → Nat → Nat) (seed : Nat) (values : List Nat) : Nat :=
  values.foldl combine seed

def zeroFilledSuffix (live : List Nat) (dead : Nat) : List Nat :=
  live ++ List.replicate dead 0

theorem foldNeutralSuffix
    (combine : Nat → Nat → Nat)
    (neutral : Nat)
    (hneutral : ∀ acc : Nat, combine acc neutral = acc)
    (live : List Nat)
    (dead : Nat) :
    foldWith combine neutral (zeroFilledSuffix live dead) =
      foldWith combine neutral live := by
  have replicateNeutral :
      ∀ (acc : Nat) (count : Nat),
        (List.replicate count neutral).foldl combine acc = acc := by
    intro acc count
    induction count generalizing acc with
    | zero => rfl
    | succ count ih =>
        simp [List.replicate_succ, ih, hneutral]
  simp [foldWith, zeroFilledSuffix, List.foldl_append, replicateNeutral]

theorem additiveReduceMaskNeutrality (live : List Nat) (dead : Nat) :
    foldWith (fun acc value => acc + value) 0 (zeroFilledSuffix live dead) =
      foldWith (fun acc value => acc + value) 0 live := by
  exact foldNeutralSuffix (fun acc value => acc + value) 0 (by intro acc; simp) live dead

-- The scan route consumes the same fold projection.  This theorem does not
-- claim a scan implementation or execution semantics; it records the
-- structural lemma that its additive combine must satisfy.
theorem additiveScanMaskNeutrality (live : List Nat) (dead : Nat) :
    foldWith (fun acc value => acc + value) 0 (zeroFilledSuffix live dead) =
      foldWith (fun acc value => acc + value) 0 live := by
  exact additiveReduceMaskNeutrality live dead
";

/// Emit a theorem instantiating the selected family's final-fold suffix law.
///
/// The caller must supply a valid, fresh Lean declaration name and include
/// `MASK_NEUTRALITY_PRELUDE` in the surrounding source. `name` is interpolated verbatim without
/// escaping or syntax checks. The returned source quantifies arbitrary `live`/`dead`; it does
/// not inspect a source callback or validate its arithmetic. There is no failure result and
/// no Lean invocation here; the checker must establish whether the assembled source is accepted.
#[must_use]
pub fn emit_mask_neutrality_theorem(name: &str, family: MaskNeutralityFamily) -> String {
    let theorem = match family {
        MaskNeutralityFamily::Reduce => "additiveReduceMaskNeutrality",
        MaskNeutralityFamily::Scan => "additiveScanMaskNeutrality",
    };
    format!(
        "theorem {name} (live : List Nat) (dead : Nat) :\n\
    foldWith (fun acc value => acc + value) 0 (zeroFilledSuffix live dead) =\n\
      foldWith (fun acc value => acc + value) 0 live := by\n\
  exact {theorem} live dead\n"
    )
}

#[cfg(test)]
#[path = "air_mask_proof_test.rs"]
mod tests;
