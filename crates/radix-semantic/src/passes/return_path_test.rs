#![cfg(feature = "private-tests")]
//! Source-level tests for the return-path exhaustiveness pass (DEFER-011).
//!
//! These compile Faber source through the full driver pipeline and assert on
//! the `SEM033` (`MissingReturn`) diagnostic and its structured issue fact. The
//! driver is the most realistic seam: it exercises parse → collect → resolve →
//! lower → typecheck → exhaustive → `return_path`, so a passing test proves the
//! invariant end to end rather than against a hand-built HIR fixture.

use crate::SemanticError;
use crate::SemanticErrorKind;

fn is_return_path_error(diag: &SemanticError) -> bool {
    diag.kind == SemanticErrorKind::ReturnAbsent
        && diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ControlFlowFallthrough)
}

fn diagnostic_facts(
    diagnostics: &[SemanticError],
) -> Vec<(SemanticErrorKind, Option<radix_diagnostics::DiagnosticId>)> {
    diagnostics
        .iter()
        .map(|diag| (diag.kind, diag.diagnostic_id))
        .collect()
}

fn assert_rejects(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.is_err(), "expected semantic rejection");
    assert!(
        result.diagnostics.iter().any(is_return_path_error),
        "expected a return-path diagnostic, got {:?}",
        diagnostic_facts(&result.diagnostics)
    );
}

fn assert_accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected semantic acceptance, got {:?}",
        diagnostic_facts(&result.diagnostics)
    );
}

#[test]
fn rejects_missing_return_on_fallthrough() {
    // The canonical DEFER-011 program: passes `check` today, fails rustc.
    assert_rejects(
        "functio maybeReturn(bivalens b) → signatus {
            si b ergo redde 1
        }",
    );
}

#[test]
fn rejects_value_return_with_no_return() {
    // A trailing expression does not satisfy the normal return channel in a
    // named function; every path must `redde`.
    assert_rejects(
        "functio noReturn(signatus x) → signatus {
            nota x
        }",
    );
}

#[test]
fn rejects_when_only_one_branch_returns() {
    assert_rejects(
        "functio half(signatus x) → signatus {
            si x ≻ 0 {
                redde x
            } secus {
                nota x
            }
        }",
    );
}

#[test]
fn rejects_non_exhaustive_value_match_without_trailing_return() {
    // `elige` over a text is not provably exhaustive; the author must add a
    // trailing `redde` (as the `elige/in-functione` exemplum correctly does).
    assert_rejects(
        "functio saluta(textus lingua) → textus {
            elige lingua {
                casu \"latina\" ergo redde \"Salve\"
                casu \"graeca\" ergo redde \"Chaire\"
            }
        }",
    );
}

#[test]
fn rejects_loop_with_break_is_not_diverging() {
    // A guarded iteration is not a proof of divergence: it may run zero times, so the
    // function must still return after it.
    assert_rejects(
        "functio loopy(signatus n) → signatus {
            itera ∞ dum n ≻ 0 {
                n ← n - 1
            }
        }",
    );
}

#[test]
fn rejects_inferred_value_closure_fallthrough_in_callable_union() {
    assert_rejects(
        "typus A = (bivalens) → signatus
         typus B = (bivalens) → textus
         incipit {
             sit A ∪ B f ← functio (bivalens b) {
                 si b ergo redde 1
             }
         }",
    );
}

#[test]
fn accepts_inferred_value_closure_with_all_paths_returning_in_callable_union() {
    assert_accepts(
        "typus A = (bivalens) → signatus
         typus B = (bivalens) → textus
         incipit {
             sit A ∪ B f ← functio (bivalens b) {
                 si b ergo redde 1
                 redde 2
             }
         }",
    );
}

#[test]
fn accepts_effect_only_closure_without_value_return() {
    assert_accepts(
        "incipit {
             sit _ f ← functio () { nota 1 }
         }",
    );
}

#[test]
fn accepts_inferred_closure_with_own_error_channel() {
    assert_accepts(
        "incipit {
             sit _ f ← functio (bivalens b) ⇥ textus {
                 si b ergo redde 1
                 redde 2
             }
         }",
    );
}

#[test]
fn rejects_inferred_value_closure_without_context_when_it_falls_through() {
    assert_rejects(
        "incipit {
             sit _ f ← functio (bivalens b) {
                 si b ergo redde 1
             }
         }",
    );
}

#[test]
fn accepts_inferred_closure_returning_contextual_narrow_integer() {
    assert_accepts(
        "incipit {
             sit () → u8 f ← functio () { redde 1 }
         }",
    );
}

#[test]
fn accepts_inferred_void_return() {
    assert_accepts("incipit { sit _ f ← functio () { redde } }");
}

#[test]
fn nested_closure_return_does_not_give_outer_closure_a_value_result() {
    assert_accepts(
        "incipit {
             sit _ outer ← functio () {
                 sit _ inner ← functio () { redde 1 }
                 nota inner()
             }
         }",
    );
}

#[test]
fn rejects_inferred_contextual_value_closure_without_return() {
    assert_rejects(
        "incipit {
             sit () → signatus f ← functio () { nota 1 }
         }",
    );
}

#[test]
fn rejects_statement_bodied_closure_with_missing_return() {
    assert_rejects(
        "incipit {
            sit _ maybe ← functio (bivalens b) → signatus {
                si b ergo redde 1
            }
        }",
    );
}

#[test]
fn diagnostic_uses_missing_return_kind() {
    // The diagnostic reuses the `MissingReturn` kind / `SEM033` code rather
    // than introducing a new variant, so tooling that matches on the code
    // keeps working.
    let result = crate::test_support::analyze_source_la(
        "functio f(bivalens b) → signatus { si b ergo redde 1 }",
    );
    let diag = result
        .diagnostics
        .iter()
        .find(|d| crate::semantic_spec(d.kind).code == "SEM033")
        .expect("SEM033 diagnostic present");
    assert_eq!(crate::semantic_spec(diag.kind).code, "SEM033");
    assert!(diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ControlFlowFallthrough));
    // The kind is exercised transitively through the catalog; the code is the
    // stable contract. Keep a direct kind reference for documentation parity.
    let _ = SemanticErrorKind::ReturnAbsent;
}

// --- edge/sad path tests ----------------------------------------------------

#[test]
fn rejects_nested_if_both_branches_missing_return() {
    assert_rejects(
        "functio deep(bivalens a, bivalens b) → signatus {
            si a {
                si b {
                    nota 1
                }
            }
        }",
    );
}

#[test]
fn rejects_if_else_with_no_return_in_either_branch() {
    assert_rejects(
        "functio half(bivalens b) → signatus {
            si b {
                nota 1
            } secus {
                nota 0
            }
        }",
    );
}

#[test]
fn rejects_enum_match_with_missing_variant_not_covered() {
    // When a variant is left uncovered and there is no ceterum/catchall and no
    // trailing redde, the function must reject.
    assert_rejects(
        "discretio Color { Rubeus, Viridis, Caeruleus }
        functio label(Color c) → textus {
            discerne c {
                casu Rubeus ergo redde \"red\"
                casu Viridis ergo redde \"green\"
            }
        }",
    );
}

#[test]
fn rejects_early_throw_but_later_fallthrough() {
    assert_rejects(
        "functio example(signatus x) → signatus ⇥ textus {
            si x ≺ 0 ergo iace \"negative\"
        }",
    );
}

#[test]
fn rejects_while_true_with_break_in_if_catch() {
    // F-053: `contains_rumpe` must walk `then_catch` on the `Si` expression
    // arm. A `rumpe` inside the catch block of a `si` inside an unbounded
    // loop means the loop is not provably diverging.
    assert_rejects(
        "functio f() → signatus {
            itera ∞ {
                si verum {
                    nota 1
                } cape err {
                    rumpe
                }
            }
        }",
    );
}

#[test]
fn rejects_while_true_with_break_in_closure_body() {
    // F-078: `contains_rumpe_expr` must walk `Clausura` bodies. A `rumpe`
    // inside a closure nested in an unbounded loop means the loop is not
    // provably diverging, so the enclosing function must reject.
    assert_rejects(
        "functio f() → signatus {
            itera ∞ {
                sit _ g ← functio (signatus x) → vacuum { fac { rumpe } }
            }
        }",
    );
}

#[test]
fn rejects_record_method_with_value_return_and_no_return() {
    // A method owes the same normal-return contract as a free function. Before
    // the pass visited struct methods this passed `check` and only failed late
    // in MIR with "no-value return in value-returning function".
    assert_rejects(
        "genus Counter {
            functio get() → signatus {
                nota \"x\"
            }
        }",
    );
}

#[test]
fn rejects_record_method_when_only_one_branch_returns() {
    assert_rejects(
        "genus Counter {
            functio half(signatus x) → signatus {
                si x ≻ 0 {
                    redde x
                } secus {
                    nota x
                }
            }
        }",
    );
}

#[test]
fn rejects_try_while_conditional_tail_return() {
    // The guard can exit after the first trip before the body returns.
    assert_rejects(
        "functio f(signatus n) → signatus {
            varia bivalens first ← verum
            itera ∞ dum first aut n ≻ 0 {
                first ← falsum
                si n ≻ 0 ergo redde 1
            }
        }",
    );
}

#[test]
fn rejects_try_while_true_with_break_in_body() {
    // A user-written `rumpe` still escapes the loop, so the function can reach
    // its end without returning.
    assert_rejects(
        "functio f() → signatus {
            itera ∞ {
                rumpe
            }
        }",
    );
}

#[test]
fn accepts_unbounded_for_loop_without_break() {
    assert_accepts(
        "functio f() → signatus {
            itera ∞ sit i {
                si i ≡ 5 ergo redde i
            }
        }",
    );
    assert_accepts(
        "functio g() → signatus {
            itera ab 5 ‥ ∞ sit i {
                si i ≡ 9 ergo redde i
            }
        }",
    );
}

#[test]
fn rejects_unbounded_for_loop_with_break() {
    assert_rejects(
        "functio f() → signatus {
            itera ∞ sit i {
                si i ≡ 5 ergo rumpe
                redde i
            }
        }",
    );
}

#[test]
fn rejects_unbounded_for_loop_with_until_guard() {
    assert_rejects(
        "functio f(bivalens stop) → signatus {
            itera ∞ donec stop {
                redde 1
            }
        }",
    );
}

#[test]
fn rejects_unbounded_for_loop_with_while_guard() {
    assert_rejects(
        "functio f(bivalens keep_going) → signatus {
            itera ∞ dum keep_going {
                redde 1
            }
        }",
    );
}

#[test]
fn return_path_anonymous_fn_effect_only_error_ownership_fixture() -> Result<(), &'static str> {
    let fixture = include_str!("../../../../corpus/behavior/anonymous-fn/error-ownership/main.fab");
    let (_, source) = fixture
        .split_once("+++ faber\n")
        .ok_or("missing faber section")?;
    let (source, _) = source
        .split_once("+++ text stdout")
        .ok_or("missing stdout section")?;
    // The bare analysis harness resolves no `norma:console` interface, so the
    // fixture's grouped console writes are read as the builtin `nota`; the
    // closure bodies, error channels and returns under test are unchanged.
    let source = source.replace("console.out ⇇ ", "nota ");
    assert_accepts(&source);
    Ok(())
}

#[test]
fn never_call_satisfies_return_without_dummy_value() {
    assert_accepts(
        "functio stop() → numquam { mori \"hard stop\" }
         functio fail() → numquam ⇥ textus { iace \"soft stop\" }
         functio a() → signatus { stop() }
         functio b() → signatus ⇥ textus { fail() }
         functio c() → signatus { redde stop() }
         functio d() → signatus { sit _ unused ← stop() }
         functio e() → signatus { fac { fail() } cape err { redde 7 } }",
    );
}

#[test]
fn recovering_handlers_and_deferred_bottom_locals_do_not_satisfy_return() {
    assert_rejects(
        "functio fail() → numquam ⇥ textus { iace \"stop\" }
         functio f(bivalens b) → signatus {
             si b { fail() } cape err { nota err } secus { redde 1 }
         }",
    );
    assert_rejects("functio f() → signatus { sit numquam deferred }");
}

#[test]
fn unreachable_lint_warns_after_never_call_but_not_after_recovery() {
    let source = "functio fail() → numquam ⇥ textus { iace \"stop\" }
         functio nonrecovering() ⇥ textus {
             fail()
             nota \"dead\"
         }
         functio recovering() {
             fac { fail() } cape err { nota err }
             nota \"live\"
         }";
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = result
        .diagnostics
        .iter()
        .filter(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WarnUnreachableCode004)
        })
        .collect::<Vec<_>>();
    assert_eq!(warnings.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        warnings[0].span.start as usize,
        source.find("nota \"dead\"").unwrap()
    );
}
