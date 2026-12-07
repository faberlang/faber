//! Real bracket subscripts must check the raw end before an inclusive adjustment.

use radix_module::{Output, Target, program::compile_cli_source};

#[cfg(any(feature = "hir-python", feature = "hir-swift", feature = "hir-rust"))]
const TEXT: &str = include_str!("../../../corpus/behavior/text-range-trap/inclusive-negative-end-dies/main.fab");
#[cfg(any(feature = "hir-rust", feature = "hir-swift", feature = "hir-ts"))]
const LIST: &str =
    include_str!("../../../corpus/behavior/emit-gap-exec/negative-inclusive-list-window-end-fails/main.fab");
#[cfg(any(feature = "hir-swift", feature = "hir-rust"))]
const MAX_END: &str = include_str!("../../../corpus/behavior/text-range-trap/inclusive-max-end-dies/main.fab");
#[cfg(feature = "hir-swift")]
const TYPED_WINDOW: &str =
    include_str!("../../../corpus/behavior/text-range-trap/inclusive-i32-end-reads-the-window/main.fab");

fn emit(fixture: &str, target: Target) -> String {
    let result = compile_cli_source("window.fab", fixture, target);
    match result.output {
        #[cfg(feature = "hir-ts")]
        Some(Output::TypeScript(output)) => output.code,
        #[cfg(feature = "hir-python")]
        Some(Output::Python(output)) => output.code,
        #[cfg(feature = "hir-rust")]
        Some(Output::Rust(output)) => output.code,
        #[cfg(feature = "hir-swift")]
        Some(Output::Swift(output)) => output.code,
        #[cfg(feature = "mir-sexp")]
        Some(Output::Sexp(output)) => output.code,
        _ => panic!("{target:?}: {:?}", result.diagnostics),
    }
}

#[cfg(feature = "hir-python")]
#[test]
fn text_window_trap_python() {
    let code = emit(TEXT, Target::HirPython);
    assert!(
        code.lines()
            .any(|line| line.contains("_faber_window(") && line.contains(", True, 1, True)")),
        "{code}"
    );
    assert!(
        code.contains(concat!(
            "if lo < 0 or hi < 0:\n",
            "        raise FaberTrap(\"expected non-negative integer index\", 70)\n",
            "    end = hi + 1 if inclusive else hi"
        )),
        "{code}"
    );
}

#[cfg(feature = "hir-swift")]
#[test]
fn text_window_trap_swift() {
    // Bounds keep their own integer types (`Int` start, `i32` end): the
    // window must normalize through the shared helper instead of comparing a
    // fixed-width end against an `Int` count or advancing it in place.
    for (fixture, receiver, kind, inclusive) in [
        (TEXT, "_fabchars.count", "text", true),
        (MAX_END, "_fabchars.count", "text", true),
        (TYPED_WINDOW, "_fabchars.count", "text", true),
        (LIST, "_fabrecv.count", "list", true),
    ] {
        let code = emit(fixture, Target::HirSwift);
        let call = format!("faberWindowBounds(_fablo, _fabend, inclusive: {inclusive}, {receiver}, \"{kind}\")");
        assert!(code.contains(&call), "{code}");
        let guard = code
            .find("if lo < 0 || end < 0 { faberFail(\"expected non-negative integer index\", 70) }")
            .unwrap_or_else(|| panic!("{code}"));
        // Widen first, advance second: an inclusive `i8` end of 127 is a
        // legal half-open 128 when the collection holds 128 elements.
        let widened = code
            .find("let lo = Int(exactly: lo), let wideEnd = Int(exactly: end)")
            .unwrap_or_else(|| panic!("{code}"));
        let advance = code
            .find("wideEnd.addingReportingOverflow(1)")
            .unwrap_or_else(|| panic!("{code}"));
        assert!(guard < widened && widened < advance, "{code}");
        assert!(code.contains("faberWindowEndSuccessor(end)"), "{code}");
        assert!(
            !code.contains("_fabend + 1") && !code.contains("_fabhi"),
            "a raw inclusive advance overflows before the range trap: {code}"
        );
    }
    let stepped = emit(TYPED_WINDOW, Target::HirSwift);
    assert!(
        stepped.contains("stride(from: _fabrange.lowerBound, to: _fabrange.upperBound, by: faberWindowStep(_fabstep, _fabchars.count))"),
        "{stepped}"
    );
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_ordinary_list_windows_use_the_checked_window_helper() {
    // Unstepped list windows — a negative start, an end past the length, a
    // valid empty window and the copied windows of a numerus, textus and b8
    // list — are normalized through `faberWindowBounds` like a stepped or
    // text one: the raw Swift subscript they used to emit dies in a host
    // precondition where the runner raises the negative-index or
    // outside-window words.
    let negative = include_str!("../../../corpus/behavior/emit-gap-exec/negative-list-window-bound-fails/main.fab");
    let past_end = include_str!("../../../corpus/behavior/list-window/a-window-past-the-end-fails/main.fab");
    let empty = include_str!("../../../corpus/behavior/list-window/list-window-empty-range-is-an-empty-list/main.fab");
    let copies = include_str!(
        "../../../corpus/behavior/list-window/list-window-copies-the-range-for-numerus-textus-and-bits/main.fab"
    );
    for (fixture, exclusive, inclusive) in [(&negative, 1, 0), (&past_end, 1, 0), (&empty, 1, 0), (&copies, 3, 1)] {
        let code = emit(fixture, Target::HirSwift);
        let call = |inclusive: bool| {
            format!("faberWindowBounds(_fablo, _fabend, inclusive: {inclusive}, _fabrecv.count, \"list\")")
        };
        assert_eq!(code.matches(&call(false)).count(), exclusive, "{code}");
        assert_eq!(code.matches(&call(true)).count(), inclusive, "{code}");
        assert_eq!(
            code.matches("return Array(_fabrecv[_fabrange])").count(),
            exclusive + inclusive,
            "{code}"
        );
        assert!(
            !code.contains("..<Int(") && !code.contains("...Int("),
            "a raw Swift subscript bypasses the window checks: {code}"
        );
        assert_eq!(code.matches("func faberWindowBounds<").count(), 1, "{code}");
    }
}

#[cfg(feature = "mir-sexp")]
#[test]
fn text_window_trap_sexp() {
    // A sized bound avoids ordinary-int exact arithmetic, which this target declines.
    let code = emit(
        include_str!("../../../corpus/behavior/text-range-trap/inclusive-negative-i32-end-dies/main.fab"),
        Target::MirSexp,
    );
    assert!(code.matches("(faber-text-window ").count() > 1, "{code}");
    assert!(
        code.contains(concat!(
            "[start (faber-index (vector-ref range 0))]\n",
            "         [bound (faber-index (vector-ref range 1))]\n",
            "         [end (if (vector-ref range 2) (+ bound 1) bound)]"
        )),
        "{code}"
    );
    assert!(
        code.contains(r#"(format "text range ~a‥~a outside 0‥~a" start end len)"#),
        "{code}"
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn text_window_trap_typescript_list() {
    let code = emit(LIST, Target::HirTypeScript);
    assert!(
        code.contains(concat!(
            "if (__s < 0 || __hi < 0) throw __faberRaise(\"expected non-negative integer index\",70,false); ",
            "const __e = __hi + 1"
        )),
        "{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn text_window_trap_rust_list() {
    // The negative-index guard reads the signed `i128` bounds; the inclusive
    // end then advances in `u128`, and the window helper narrows only after
    // its own range check.
    let code = emit(LIST, Target::HirRust);
    let guarded = code.find("faber::Trap::NegativeIndex").expect(&code);
    let advanced = code.find(" as u128 + 1;").expect(&code);
    let window = code.find("faber::lista_window::window(&").expect(&code);
    assert!(guarded < advanced && advanced < window, "{code}");
    assert_rust_window_keeps_widened_bounds(&code, guarded, window);
}

/// A Rust window checks its negative bounds first, widens them to `u128`, and
/// narrows only after its range check: no `usize::MAX` saturation and no
/// `saturating_add` between the guard and the helper or slice, so an
/// inclusive `u64` maximum reports its exact exclusive end `2^64` in the
/// range trap.
#[cfg(feature = "hir-rust")]
fn assert_rust_window_keeps_widened_bounds(code: &str, guarded: usize, call: usize) {
    let widened = code[..call]
        .rfind(" as u128")
        .unwrap_or_else(|| panic!("{code}"));
    assert!(guarded < widened && widened < call, "{code}");
    assert!(!code.contains("usize::MAX"), "{code}");
    assert!(!code.contains(".saturating_add(1)"), "{code}");
    assert!(
        !code[guarded..call].contains(" as usize"),
        "a bound narrowed before the range check: {code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_text_windows_advance_widened_bounds() {
    // An original end of `-1`, an inclusive `i64` and `u64` maximum, and a
    // successful boundary window (`i32` end inside the value) all advance in
    // the widened `u128` bounds; only the helper narrows, after its check.
    let u64_max_end = "+++
locale = \"en\"
+++
main {
    let string s ← \"héllo\"
    mut u64 end ← 18446744073709551615
    print s[0 … end]
    print \"unreachable\"
}
";
    let boundary = include_str!("../../../corpus/behavior/text-range-trap/inclusive-i32-end-reads-the-window/main.fab");
    for fixture in [TEXT, MAX_END, u64_max_end, boundary] {
        let code = emit(fixture, Target::HirRust);
        let guarded = code.find("faber::Trap::NegativeIndex").expect(&code);
        let advanced = code.find(" as u128 + 1;").expect(&code);
        let call = code.find("faber::textus::char_window(").expect(&code);
        assert!(guarded < advanced && advanced < call, "{code}");
        assert_rust_window_keeps_widened_bounds(&code, guarded, call);
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_bytes_windows_compare_widened_bounds_before_slicing() {
    // Literal bounds (`o[0 ‥ 2]`) and a range value (`o[r]`) alike: the range
    // check compares `u128` bounds against the widened length, and the slice
    // indexes narrow only afterwards.
    let bounded =
        include_str!("../../../corpus/behavior/bounded-octeti/bounded-bytes-window-reads-back-through-le/main.fab");
    let value = emit(
        "+++
locale = \"en\"
+++
main {
    let u16 n ← 258
    let list<b8, [2]> o ← n ↦ list<b8, [2]> via le
    let range<int> r ← 0 … 1
    let u16 back ← o[r] ↦ u16 via le
    print back
}
",
        Target::HirRust,
    );
    for (code, bounds) in [(&emit(bounded, Target::HirRust), " as u128"), (&value, ") as u128")] {
        let guarded = code.find("faber::Trap::NegativeIndex").expect(&code);
        let widened = code.find(bounds).expect(&code);
        let checked = code
            .find(".len() as u128, faber::Trap::OctetiIndex)")
            .expect(&code);
        let slice = code.find(" as usize..").expect(&code);
        assert!(guarded < widened && widened < checked && checked < slice, "{code}");
        assert_rust_window_keeps_widened_bounds(code, guarded, slice);
    }
    assert!(value.contains(".initium; ") && value.contains(".finis; "), "{value}");
    assert!(value.contains(" as i128) as u128"), "{value}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_windows_bind_a_computed_step_before_the_bounds_checks() {
    // A computed step is evaluated once, after the receiver and both bounds
    // and before their checks, on the text, element-list and byte-window
    // paths: a negative bound must not suppress the step expression's
    // effects, as the runner evaluates the whole range value (receiver,
    // start, end, step) before checking its bounds. The step's positivity is
    // still decided after the bounds, by `range_step`.
    let stride = "fn stride() → int {\n    return 1\n}\n\n";
    for (body, window) in [
        (
            "main {\n    let string s ← \"abc\"\n    mut i32 end ← -1\n    print s[0 … end step stride()]\n}\n",
            "faber::textus::char_window(",
        ),
        (
            "main {\n    let list<int> xs ← [1, 2]\n    mut i32 end ← -1\n    print xs[0 … end step stride()]\n}\n",
            "faber::lista_window::window(&",
        ),
        (
            "main {\n    let u16 n ← 258\n    let list<b8, [2]> o ← n ↦ list<b8, [2]> via le\n    mut i32 end ← -1\n    print o[0 … end step stride()]\n}\n",
            ".iter().step_by(",
        ),
    ] {
        let code = emit(&format!("+++\nlocale = \"en\"\n+++\n{stride}{body}"), Target::HirRust);
        let bound = code
            .find(" = stride() as i128; ")
            .unwrap_or_else(|| panic!("{code}"));
        let mut before = code[..bound].rsplit("; let ");
        let step = before.next().unwrap();
        assert!(step.starts_with('d'), "{code}");
        // Both bounds are bound, widened to `i128`, between the receiver and
        // the step.
        let end = before.next().unwrap();
        let start = before.next().unwrap();
        assert!(
            start.starts_with('s') && start.ends_with(" as i128") && end.starts_with('e') && end.ends_with(" as i128"),
            "receiver, bounds, then step: {code}"
        );
        let negative = code
            .find("faber::Trap::NegativeIndex")
            .unwrap_or_else(|| panic!("{code}"));
        let positivity = code
            .find(&format!("faber::textus::range_step({step})"))
            .unwrap_or_else(|| panic!("{code}"));
        assert!(
            bound < negative && negative < positivity,
            "step bound, negative-index check, then range_step: {code}"
        );
        assert!(code.contains(window), "{code}");
        // The definition and the one binding: the step is never re-evaluated.
        assert_eq!(code.matches("stride()").count(), 2, "{code}");
        assert_eq!(code.matches("stride() as i128").count(), 1, "{code}");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_list_range_value_window_advances_widened_bounds() {
    // `xs[r]` reads the bounds off the range value: the raw bounds keep
    // their own type until the negative check, widen to `u128`, and an
    // inclusive end advances there, before the window helper.
    let code = emit(
        "+++
locale = \"en\"
+++
main {
    let list<int> xs ← [1, 2, 3, 4]
    let range<int> r ← 1 … 2
    print xs[r]
}
",
        Target::HirRust,
    );
    let guarded = code.find("faber::Trap::NegativeIndex").expect(&code);
    let widened = code.find(" as i128) as u128").expect(&code);
    let advanced = code
        .find("=> t1 + 1,")
        .or_else(|| code.find("+ 1,"))
        .expect(&code);
    let window = code.find("faber::lista_window::window(&").expect(&code);
    assert!(guarded < widened && widened < advanced && advanced < window, "{code}");
    assert_rust_window_keeps_widened_bounds(&code, guarded, window);
}
