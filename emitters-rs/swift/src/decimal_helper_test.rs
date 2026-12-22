//! Structural pins on the exact-decimal Swift helper source.
//!
//! The helper is Swift text, so these tests read it rather than run it: the
//! behavioral proof is the `swiftc` probe recorded with the A-88 fix.

use super::DECIMAL_EXACT_HELPER;

/// Calls that trap on overflow instead of reporting it through `faberFail`.
const TRAPPING_MARKERS: [&str; 3] = ["faberFail(", "faberDecPow10(", "faberDecMulChecked("];

/// The source of `func <name>(` up to its closing brace at column 0.
fn helper_function(name: &str) -> &'static str {
    let header = format!("func {name}(");
    let start = DECIMAL_EXACT_HELPER
        .find(&header)
        .unwrap_or_else(|| panic!("helper `{name}` is not in the decimal helper source"));
    let rest = &DECIMAL_EXACT_HELPER[start..];
    let end = rest.find("\n}\n").map_or(rest.len(), |at| at + 3);
    &rest[..end]
}

/// Names of the `faberDec*` helpers a function body calls.
fn helper_callees(body: &str) -> Vec<&str> {
    let after_header = body.split_once('\n').map_or("", |(_, rest)| rest);
    let mut callees = Vec::new();
    let mut rest = after_header;
    while let Some(at) = rest.find("faberDec") {
        let tail = &rest[at..];
        let len = tail
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(tail.len());
        if tail[len..].starts_with('(') && !callees.contains(&&tail[..len]) {
            callees.push(&tail[..len]);
        }
        rest = &tail[len..];
    }
    callees
}

#[test]
fn dec_cmp_reports_scale_overflow_instead_of_trapping() {
    // A-88: `faberDecPow10(s - a.s)` trapped through `faberDecMulChecked` once
    // the scale gap passed 38 digits, so the `multipliedReportingOverflow`
    // fallback never ran and a comparison died with `number overflow`.
    let body = helper_function("faberDecCmp");
    for marker in TRAPPING_MARKERS {
        assert!(
            !body.contains(marker),
            "faberDecCmp must not use `{marker}`:\n{body}"
        );
    }
    for callee in helper_callees(body) {
        let source = helper_function(callee);
        for marker in TRAPPING_MARKERS {
            assert!(
                !source.contains(marker),
                "faberDecCmp calls `{callee}`, which uses `{marker}`:\n{source}"
            );
        }
    }
}
