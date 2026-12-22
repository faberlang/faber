//! The implied-zero range ruling on C through the Latin range heads, driven
//! through the real pipeline. `itera ante n` / `itera usque n` (single, `,`
//! nested, `cum` lockstep, with and without `per`), `reducta via …
//! ante/usque n` and the explicit `itera ab a ‥ b` heads are the same HIR as
//! their English spellings, so they must walk the same members on C. Every
//! case reports through `adfirma` or the process status, so it runs without a
//! console contract.

use crate::test_support::{program, run_c_output};

fn latin(body: &str) -> String {
    format!("+++ toml\nlocale = \"la\"\n+++ faber\n{body}\n")
}

fn runs_cleanly(body: &str) {
    let run = run_c_output(&program("implied-zero-latin.fab", &latin(body)));
    assert!(
        run.status.success(),
        "generated C program failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Latin implied heads on C: a negative `ante`/`usque` bound walks nothing,
/// an inclusive zero bound walks `0` once, a written `per` steps the ascending
/// members, `,` and `cum` clauses walk their ascending member sets, the
/// reductions settle on their identities (`nihil` for the extrema and
/// `prima`), and a written `ab 0 ‥ -3` / `ab 10 … 0 per 5` head keeps its
/// direction.
#[test]
fn latin_implied_heads_walk_the_ruling_on_c() {
    runs_cleanly(
        "incipit {\n\
         \x20   sit numerus negativus ← -3\n\
         \x20   sit numerus zero ← 0\n\
         \x20   varia numerus visum ← 0\n\
         \x20   itera ante negativus sit i { visum ← visum + 1 }\n\
         \x20   itera usque negativus per 2 sit i { visum ← visum + 1 }\n\
         \x20   itera ante zero sit i { visum ← visum + 1 }\n\
         \x20   itera ante zero per 2 sit i { visum ← visum + 1 }\n\
         \x20   adfirma visum ≡ 0\n\
         \x20   itera usque zero sit i { visum ← visum + 1 }\n\
         \x20   itera usque zero per 2 sit i { visum ← visum + 1 }\n\
         \x20   adfirma visum ≡ 2\n\
         \x20   itera ante 3 per 2 sit i { visum ← visum + i }\n\
         \x20   adfirma visum ≡ 4\n\
         \x20   itera ante 2, usque negativus sit i, j { visum ← visum + 1 }\n\
         \x20   itera ante -3 cum usque -1 sit i cum j { visum ← visum + 1 }\n\
         \x20   itera ante 2, usque zero sit i, j { visum ← visum + 1 }\n\
         \x20   adfirma visum ≡ 6\n\
         \x20   itera ante 2 cum usque 1 sit i cum j { visum ← visum + 10 * i + j }\n\
         \x20   adfirma visum ≡ 17\n\
         \x20   adfirma (reducta via summa ante negativus) ≡ 0\n\
         \x20   adfirma (reducta via summa usque negativus sit k { redde k + 1 }) ≡ 0\n\
         \x20   adfirma (reducta via factum usque -1) ≡ 1\n\
         \x20   adfirma (reducta via factum usque zero) ≡ 0\n\
         \x20   adfirma (reducta via numeratio ante -3) ≡ 0\n\
         \x20   adfirma (reducta via numeratio usque zero sit k { redde k ≡ 0 }) ≡ 1\n\
         \x20   adfirma (reducta via omnia usque -1 sit k { redde k ≺ 4 })\n\
         \x20   adfirma (reducta via quilibet ante negativus sit k { redde verum }) ≡ falsum\n\
         \x20   adfirma (reducta via maxima usque -1) ⊨ nihil\n\
         \x20   adfirma (reducta via minima ante negativus) ⊨ nihil\n\
         \x20   adfirma (reducta via prima usque negativus sit k { redde verum }) ⊨ nihil\n\
         \x20   adfirma (reducta via maxima usque zero) ⊭ nihil\n\
         \x20   varia numerus summa ← 0\n\
         \x20   itera ab 0 ‥ -3 sit i { summa ← summa + i }\n\
         \x20   adfirma summa ≡ -3\n\
         \x20   summa ← 0\n\
         \x20   itera ab 10 … 0 per 5 sit i { summa ← summa + i }\n\
         \x20   adfirma summa ≡ 15\n\
         \x20   adfirma (reducta via numeratio ex 10 … 0 per 5 sit k { redde verum }) ≡ 3\n\
         }",
    );
}

/// A written `per` step on an empty Latin implied head is validated once at
/// entry and traps with the program-logic status, in a loop head and in a
/// reduction head alike, even though no member is walked.
#[test]
fn latin_implied_invalid_step_traps_on_c() {
    for statement in [
        "itera usque -1 per -2 sit i { varia numerus x ← i }",
        "itera ante -3 per gradus() sit i { varia numerus x ← i }",
        "sit numerus x ← (reducta via summa ante -3 per -2)",
    ] {
        let source =
            format!("functio gradus() → numerus {{ redde 0 }}\nincipit {{\n    {statement}\n}}");
        let run = run_c_output(&program("implied-zero-latin-step.fab", &latin(&source)));
        assert_eq!(
            run.status.code(),
            Some(70),
            "{statement}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(
            String::from_utf8_lossy(&run.stderr).contains("range step must be positive"),
            "{statement}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
    // An explicit two-bound head beside them keeps a written descending step's
    // refusal: the same message, the same status.
    let run = run_c_output(&program(
        "implied-zero-latin-explicit-step.fab",
        &latin("incipit {\n    itera ab 0 ‥ 3 per -2 sit i { varia numerus x ← i }\n}"),
    ));
    assert_eq!(
        run.status.code(),
        Some(70),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("range step must be positive"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}
