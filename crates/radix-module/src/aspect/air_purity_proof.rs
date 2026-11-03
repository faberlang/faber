//! A small structural purity model, its HIR recognizer, and Lean theorem source.
//!
//! This file maps a function body in the scalar/immutable-let/positional-call subset to a
//! `PurityTerm`, declines unsupported shapes, or reports a named mismatch for awaited locals
//! and recovery error nodes. The model forgets definition identities and types: paths become
//! scalar zero and calls combine subterms without inspecting the called function's body.
//! A successful match is not interprocedural purity analysis or semantic-preservation evidence.
//!
//! The recognizer borrows a checked-HIR function without lane, resolver, or type tables. It
//! excludes async/generator/CLI/defaulted-parameter and kernel/fragment declarations explicitly,
//! then applies a partial mirror of semantic AIR admission. Other expressions may be declined
//! without traversal; a finding therefore does not certify the live gate's decision on arbitrary
//! HIR. Semantic `air_purity` remains the admission authority and is never changed here.
//!
//! `report` records the classification. `lean_checker` includes the prelude and emitted theorem
//! for admitted terms, while named mismatch records receive no fabricated theorem. The Lean
//! model states pure-result inhabitation and absence of its own IO/monadic effect constructors;
//! it makes no numeric or execution claim. These helpers only construct data and strings: no
//! diagnostics, filesystem effects, process launches, or proof checking occur in this file.

use crate::hir::{HirExpression, HirExpressionKind, HirFunction, HirLiteral, HirLocal, HirStatementKind};

/// A declaration body's abstraction into the scalar/let/call proof language.
///
/// HIR integer leaves must fit `i64`; paths are represented as `Scalar(0)` without carrying
/// binding identity or type. Calls are curried left, and an empty argument vector renders as
/// its callee alone. The type intentionally cannot represent effects: the Lean prelude adds
/// effect constructors and states that terms with a gate-admission derivation exclude them.
/// Constructing this enum directly does not establish any relation to an analyzed function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PurityTerm {
    /// Integer payload retained by the model; zero also stands for every recognized HIR path,
    /// irrespective of that path's type or definition.
    Scalar(i64),
    /// Immutable binding represented by its initializer and continuation, without a binder ID.
    /// Source-order chains are right-nested so earlier initializers enclose later ones.
    Let(Box<PurityTerm>, Box<PurityTerm>),
    /// Callee abstraction and source-ordered positional arguments, rendered as curried calls.
    /// An empty vector renders only the callee; no callee body or effect summary is consulted.
    Call(Box<PurityTerm>, Vec<PurityTerm>),
}

impl PurityTerm {
    /// Render a term together with a structurally matching `GateAdmits` derivation.
    ///
    /// Building both strings in one recursion prevents their shapes from drifting. No HIR or
    /// external gate is consulted; this derivation follows only the constructors of `PurityTerm`.
    fn render(&self) -> (String, String) {
        match self {
            Self::Scalar(value) => (format!("Term.scalar {value}"), format!("GateAdmits.scalar {value}")),
            Self::Let(value, body) => {
                let (value_term, value_proof) = value.render();
                let (body_term, body_proof) = body.render();
                (
                    format!("Term.letIn ({value_term}) ({body_term})"),
                    format!("GateAdmits.letIn ({value_proof}) ({body_proof})"),
                )
            }
            Self::Call(callee, args) => {
                let (mut term, mut proof) = callee.render();
                for arg in args {
                    let (arg_term, arg_proof) = arg.render();
                    term = format!("Term.call ({term}) ({arg_term})");
                    proof = format!("GateAdmits.call ({proof}) ({arg_proof})");
                }
                (term, proof)
            }
        }
    }
}

/// Stable mismatch categories reported when inspected HIR has no pure model translation.
///
/// These flag omissions in the mirrored structural rules, not a fresh invocation of the live
/// semantic gate. Earlier compiler errors can already prevent such HIR from reaching execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateHoleIssue {
    /// A local bound with `is_await` — a monadic suspension the purity gate
    /// never inspects inside an otherwise-admissible `let`.
    AwaitingLocalInit,
    /// An `HirExpressionKind::Error` node the purity gate accepts silently
    /// inside an otherwise-admissible body.
    UntranslatableErrorNode,
}

impl GateHoleIssue {
    /// Return the fixed `gate_hole.*` label used in record details and checker evidence.
    /// The label is not localized and allocates no string.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AwaitingLocalInit => "gate_hole.awaiting_local_init",
            Self::UntranslatableErrorNode => "gate_hole.untranslatable_error_node",
        }
    }
}

/// Classification of one function declaration against the gate-purity
/// recognizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatePurityFinding {
    /// A complete scalar/let/call abstraction for a structural proof obligation.
    /// The payload carries the modeled body, not a live-gate result or checked Lean proof.
    Admitted(PurityTerm),
    /// No modeled obligation: declaration exclusions, a missing body/value, unsupported shapes,
    /// or explicit recognizer rejection. This is neither proof failure nor proof of impurity.
    NoObligation,
    /// An inspected awaited local or recovery node that cannot enter the pure model.
    /// `issue` names the reported mismatch; a recorded explicit rejection suppresses it, but
    /// it otherwise takes priority over an unsupported-shape decline. Uninspected forms mean
    /// this is not a guarantee that the full semantic gate admits the declaration.
    GateHole { issue: GateHoleIssue },
}

/// Classify one checked-HIR function declaration for the gate-purity subset.
///
/// The caller supplies one function from the analyzed HIR tree. No lane membership, type table,
/// resolver, or interprocedural facts are checked. Async/generator/CLI/kernel/fragment functions,
/// defaulted parameters, and absent bodies decline before traversal. Generic parameters alone
/// do not exclude a function from this recognizer.
///
/// A modeled body has initialized immutable, non-runtime-provided locals before a single value
/// form (`redde` with a value or a block tail). Integer leaves must fit `i64`; any path becomes
/// scalar zero. Calls require positional, non-spread arguments and inspect callee/arguments
/// recursively, but not the target declaration. Other expressions generally decline without
/// descent. Thus `Admitted` proves only that this abstraction can be constructed.
///
/// Explicit recorded rejections take priority, then named holes, then unsupported shapes or a
/// missing value. This is a partial mirror, not a replacement for live semantic admission;
/// unvisited subtrees can contain independent gate rejections or effects. The input is never
/// mutated and no diagnostics or Lean processes are produced by classification.
#[must_use]
pub fn gate_purity_finding(function: &HirFunction) -> GatePurityFinding {
    if function.is_async || function.is_generator || function.cli_args.is_some() {
        return GatePurityFinding::NoObligation;
    }
    if function.params.iter().any(|param| param.default.is_some()) {
        return GatePurityFinding::NoObligation;
    }
    // Device kernel/fragment admission depends on lane metadata the aspect
    // report cannot see; those shapes carry no v1 obligation either way.
    if function.is_kernel || function.nucleum_fragment {
        return GatePurityFinding::NoObligation;
    }
    let Some(body) = &function.body else {
        return GatePurityFinding::NoObligation;
    };

    let mut walk = Walk::default();
    walk_block(body, &mut walk);
    walk.finish()
}

/// Result of inspecting one initializer, callee, argument, or final value.
/// Kept separate from the declaration finding so body-level priority can suppress obligations.
enum ValueJudgment {
    /// A complete abstraction with no effect constructors.
    Pure(PurityTerm),
    /// An unmodeled expression; its children need not have been inspected.
    OutsideSubset,
    /// A locally explicit rejection, such as a named or spread call argument.
    GateRejects,
    /// An inspected recovery node or other modeled mismatch.
    Hole(GateHoleIssue),
}

/// Accumulated judgments for one body walk.
#[derive(Default)]
struct Walk {
    /// Initializer terms of the immutable `let` chain, in source order.
    lets: Vec<PurityTerm>,
    /// The single value form ending the chain (`redde` or tail expression).
    body: Option<PurityTerm>,
    /// A form outside the v1 scalar/let/call subset was seen.
    outside_subset: bool,
    /// An explicit recognizer rejection was seen; it suppresses both holes and obligations.
    gate_rejects: bool,
    /// Last recorded mismatch, if any. Later findings overwrite rather than accumulate issues.
    hole: Option<GateHoleIssue>,
}

impl Walk {
    /// Record a binding and its initializer; keep inspecting after a subset decline so an
    /// awaited initializer can still be reported. Missing/mutable/runtime slots reject early.
    fn record_local(&mut self, local: &HirLocal) {
        let Some(init) = local.init.as_ref() else {
            self.gate_rejects = true;
            return;
        };
        if local.mutable || local.runtime_provided {
            self.gate_rejects = true;
            return;
        }
        if self.body.is_some() {
            // A binding after the value form is not a v1 binding chain.
            self.outside_subset = true;
        }
        if local.is_await {
            // The gate walks only the initializer expression; the await flag
            // on the binding itself is never inspected.  An awaited local
            // inside an otherwise-admissible body is a real gate hole.
            self.hole = Some(GateHoleIssue::AwaitingLocalInit);
        }
        match walk_expr(init) {
            // The initializer extends the immutable `let` chain; the chain
            // wraps around the value term in `finish`.
            ValueJudgment::Pure(term) => self.lets.push(term),
            ValueJudgment::OutsideSubset => self.outside_subset = true,
            ValueJudgment::GateRejects => self.gate_rejects = true,
            ValueJudgment::Hole(issue) => self.hole = Some(issue),
        }
    }

    /// Retain the first value abstraction, declining multiple values instead of modeling
    /// reachability or choosing one arbitrarily. Mismatches still retain their own priority.
    fn record_value(&mut self, judgment: ValueJudgment) {
        match judgment {
            ValueJudgment::Pure(term) => {
                if self.body.is_some() {
                    self.outside_subset = true;
                } else {
                    self.body = Some(term);
                }
            }
            ValueJudgment::OutsideSubset => self.outside_subset = true,
            ValueJudgment::GateRejects => self.gate_rejects = true,
            ValueJudgment::Hole(issue) => self.hole = Some(issue),
        }
    }

    /// Apply classification priority, then wrap initializers around the single value.
    ///
    /// Reversing the fold preserves source nesting: the first initializer becomes the outer
    /// binding. A decline does not produce an empty or placeholder theorem term.
    fn finish(self) -> GatePurityFinding {
        if self.gate_rejects {
            // Explicit recognizer rejections carry no obligation, even if a hole was also seen.
            return GatePurityFinding::NoObligation;
        }
        if let Some(issue) = self.hole {
            return GatePurityFinding::GateHole { issue };
        }
        if self.outside_subset {
            return GatePurityFinding::NoObligation;
        }
        let Some(body) = self.body else {
            return GatePurityFinding::NoObligation;
        };
        let term = self
            .lets
            .into_iter()
            .rev()
            .fold(body, |body, init| PurityTerm::Let(Box::new(init), Box::new(body)));
        GatePurityFinding::Admitted(term)
    }
}

/// Scan direct statement positions and the optional tail without simulating early returns.
/// Expression statements mark a subset decline without recursive inspection; the live gate's
/// control/region policy is intentionally not reproduced by this small term recognizer.
fn walk_block(block: &crate::hir::HirBlock, walk: &mut Walk) {
    for statement in &block.statements {
        match &statement.kind {
            HirStatementKind::Local(local) => walk.record_local(local),
            HirStatementKind::Redde(Some(expr)) => walk.record_value(walk_expr(expr)),
            HirStatementKind::Redde(None)
            | HirStatementKind::ReddeFilum(_)
            | HirStatementKind::Rumpe
            | HirStatementKind::Perge
            | HirStatementKind::Tacet
            | HirStatementKind::IncDec(_)
            | HirStatementKind::Custodi(_) => walk.gate_rejects = true,
            HirStatementKind::Expr(_) => {
                // Statement-level control and handler policy is outside this small model.
                // Record a subset decline, not a full gate decision: this does not suppress
                // an independently recorded hole elsewhere in the body.
                walk.outside_subset = true;
            }
        }
    }
    if let Some(expr) = &block.expr {
        walk.record_value(walk_expr(expr));
    }
}

/// Translate only integers, paths, and calls, returning the first non-pure call child.
/// All other forms except recovery errors are opaque declines, so no claim about their nested
/// effects or gate eligibility can be derived from this result.
fn walk_expr(expr: &HirExpression) -> ValueJudgment {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => match i64::try_from(*value) {
            Ok(value) => ValueJudgment::Pure(PurityTerm::Scalar(value)),
            Err(_) => ValueJudgment::OutsideSubset,
        },
        HirExpressionKind::Literal(HirLiteral::Float(_)) => {
            // Numerics honesty: no float leaf enters the v1 subset.
            ValueJudgment::OutsideSubset
        }
        HirExpressionKind::Path(_) => ValueJudgment::Pure(PurityTerm::Scalar(0)),
        HirExpressionKind::Call(callee, _, args, _) => {
            if args.iter().any(|arg| arg.name.is_some() || arg.spread) {
                return ValueJudgment::GateRejects;
            }
            let callee_term = match walk_expr(callee) {
                ValueJudgment::Pure(term) => term,
                other => return other,
            };
            let mut arg_terms = Vec::new();
            for arg in args {
                match walk_expr(&arg.expr) {
                    ValueJudgment::Pure(term) => arg_terms.push(term),
                    other => return other,
                }
            }
            ValueJudgment::Pure(PurityTerm::Call(Box::new(callee_term), arg_terms))
        }
        HirExpressionKind::Error => {
            // The purity gate accepts Error nodes silently; the model has no
            // pure translation for them.  Gate hole inside an otherwise
            // admissible body.
            ValueJudgment::Hole(GateHoleIssue::UntranslatableErrorNode)
        }
        // Other forms are opaque here, whether the live gate would admit or reject them.
        // A subset decline alone does not suppress an independently recorded body-level hole.
        _ => ValueJudgment::OutsideSubset,
    }
}

/// Shared Lean declarations used by every generated gate-purity theorem.
///
/// `Term` deliberately includes the effect forms (`ioOp`, `monadicBind`)
/// that the gate must never admit: the correspondence theorem is therefore
/// non-vacuous — it excludes a nonempty class of terms. Translation lands
/// in `Except Effect PureValue`: `ok` is the pure type fragment, `error` is
/// an effect. The `GateAdmits` derivation is about this model, not a trace of the Rust gate.
/// Calls examine only their modeled callee and arguments; no called body is executed or proven
/// pure. Include the prelude once before emitted declaration theorems. These are Lean source
/// declarations, not evidence that a checker has accepted them in this process.
pub const GATE_PURITY_PRELUDE: &str = r"-- Machine-checked structural evidence for the AIR gate/purity
-- correspondence (Line 3, v1 scalar/let/call subset).  Structural only: no
-- semantic-preservation claim, no numeric claim, no execution claim.

/-- Effects the proof line excludes: IO and monadic suspension. -/
inductive Effect where
  | io : Effect
  | monadic : Effect

/-- Values of the pure type fragment. -/
inductive PureValue where
  | scalar : Int → PureValue
  | computed : PureValue

/-- Translated terms: the v1 pure forms plus the effect forms the gate must
never admit (calls translate their subterms only — a call target is a pure
function value; no interprocedural claim). -/
inductive Term where
  | scalar : Int → Term
  | letIn : Term → Term → Term
  | call : Term → Term → Term
  | ioOp : Term → Term
  | monadicBind : Term → Term → Term

def Term.translate : Term → Except Effect PureValue
  | .scalar n => .ok (.scalar n)
  | .letIn value body =>
      match value.translate with
      | .ok _ => body.translate
      | .error e => .error e
  | .call callee arg =>
      match callee.translate, arg.translate with
      | .ok _, .ok _ => .ok .computed
      | .error e, _ => .error e
      | _, .error e => .error e
  | .ioOp _ => .error .io
  | .monadicBind _ _ => .error .monadic

/-- Every IO/monadic effect form present in a term. -/
def Term.effects : Term → List Effect
  | .scalar _ => []
  | .letIn value body => value.effects ++ body.effects
  | .call callee arg => callee.effects ++ arg.effects
  | .ioOp inner => .io :: inner.effects
  | .monadicBind bound body => .monadic :: (bound.effects ++ body.effects)

/-- The gate's v1 admission policy, mirrored as an inductive predicate:
exactly the scalar/let/call shapes the purity gate admits inside the v1
subset.  Effect forms have no constructor and are therefore never admitted. -/
inductive GateAdmits : Term → Prop where
  | scalar (n : Int) : GateAdmits (.scalar n)
  | letIn : GateAdmits value → GateAdmits body → GateAdmits (.letIn value body)
  | call : GateAdmits callee → GateAdmits arg → GateAdmits (.call callee arg)

/-- Non-vacuity pins: the effect forms exist, are unadmissible, and
translate to effects — the correspondence below excludes a nonempty class. -/
theorem ioOpIsNeverAdmitted (inner : Term) : ¬ GateAdmits (Term.ioOp inner) := by
  intro h
  cases h

theorem monadicBindIsNeverAdmitted (bound body : Term) : ¬ GateAdmits (Term.monadicBind bound body) := by
  intro h
  cases h

theorem effectFormsTranslateToErrors :
    (Term.ioOp (Term.scalar 1)).translate = Except.error Effect.io ∧
    (Term.monadicBind (Term.scalar 1) (Term.scalar 2)).translate = Except.error Effect.monadic := by
  refine ⟨rfl, rfl⟩

/-- Inhabitation: every gate-admitted term translates to a value of the
pure type fragment. -/
theorem gateAdmittedInhabitsPureFragment (t : Term) (h : GateAdmits t) :
    ∃ v, t.translate = Except.ok v := by
  induction h with
  | scalar n => exact ⟨.scalar n, rfl⟩
  | letIn _ _ ihv ihb =>
      obtain ⟨v, hv'⟩ := ihv
      simp only [Term.translate, hv']
      exact ihb
  | call _ _ ihf iha =>
      obtain ⟨f, hf'⟩ := ihf
      obtain ⟨a, ha'⟩ := iha
      simp only [Term.translate, hf', ha']
      exact ⟨.computed, rfl⟩

/-- Effect exclusion: a gate-admitted term carries no IO and no monadic
effect anywhere in its structure. -/
theorem gateAdmittedCarriesNoEffects (t : Term) (h : GateAdmits t) :
    t.effects = [] := by
  induction h with
  | scalar _ => rfl
  | letIn _ _ ihv ihb => simp [Term.effects, ihv, ihb]
  | call _ _ ihf iha =>
      rw [Term.effects, ihf, iha]
      rfl

/-- Gate/purity correspondence (machine-checked-structural): every v1
gate-admitted term inhabits the pure type fragment and carries no IO or
monadic effect. -/
theorem gatePurityCorrespondence (t : Term) (h : GateAdmits t) :
    (∃ v, t.translate = Except.ok v) ∧ t.effects = [] :=
  ⟨gateAdmittedInhabitsPureFragment t h, gateAdmittedCarriesNoEffects t h⟩
";

/// Emit a structural inhabitation/effect-exclusion theorem for a supplied term.
///
/// The caller must include `GATE_PURITY_PRELUDE` and supply a valid, fresh Lean declaration
/// name. The name is interpolated verbatim without escaping or validation. Any `PurityTerm`
/// renders a matching admission derivation; the caller, not this emitter, must establish its
/// relationship to the HIR declaration. Returns source only, with no checker invocation or
/// fallible validation result.
#[must_use]
pub fn emit_gate_purity_theorem(name: &str, term: &PurityTerm) -> String {
    let (rendered, admission) = term.render();
    format!(
        "theorem {name} :\n\
    (∃ v, ({rendered}).translate = Except.ok v) ∧\n\
    ({rendered}).effects = [] :=\n\
  gatePurityCorrespondence ({rendered}) ({admission})\n"
    )
}

#[cfg(test)]
#[path = "air_purity_proof_test.rs"]
mod tests;
