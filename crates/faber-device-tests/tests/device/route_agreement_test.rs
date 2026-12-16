//! Test-only gate policy: unordered f32 may follow hardware reduction order.
//! Everything not explicitly declared f32 stays byte-exact (including scans).
//! FABER_SPAN_BYTE_IDENTITY adds a separate N=1 identity check; it changes no launch.

pub(crate) type FloatLines = Vec<(usize, Vec<f64>)>;

pub(crate) fn case_float_lines(package: &str) -> FloatLines {
    match package {
        "c4-grid-reduce" => {
            let sum_abs = (0..600)
                .flat_map(|i| (0..500).map(move |j| f64::from((i * 7 + j * 3) % 13)))
                .sum();
            vec![(3, vec![sum_abs])]
        }
        "c4-grouped-reduce" => vec![(0, vec![3.0, 12.0, 5.0, 0.0])],
        // Copies, ordered scans, integer/bool results and coordinates are exact. So is
        // the A2 stencil: it prints the count of values outside its own error budget.
        _ => vec![],
    }
}

fn tokens(line: &str) -> Vec<&str> {
    line.split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | ','))
        .filter(|token| !token.is_empty())
        .collect()
}

pub(crate) fn route_agrees(actual: &[String], reference: &[String], floats: &FloatLines) -> bool {
    if actual.len() != reference.len() {
        return false;
    }
    actual
        .iter()
        .zip(reference)
        .enumerate()
        .all(|(line, (got, want))| {
            let Some((_, bounds)) = floats.iter().find(|(index, _)| *index == line) else {
                return got == want;
            };
            let structure = |s: &str| {
                s.chars()
                    .filter(|c| !c.is_ascii_digit() && !matches!(c, '.' | '+' | '-' | 'e' | 'E'))
                    .collect::<String>()
            };
            if structure(got) != structure(want) {
                return false;
            }
            let gs = tokens(got);
            let ws = tokens(want);
            if gs.len() != ws.len() || (!bounds.is_empty() && bounds.len() != ws.len()) {
                return false;
            }
            gs.iter().zip(ws).enumerate().all(|(index, (g, w))| {
                if !g.contains(['.', 'e', 'E']) || !w.contains(['.', 'e', 'E']) {
                    return g == &w;
                }
                let (Ok(g), Ok(w)) = (g.parse::<f64>(), w.parse::<f64>()) else {
                    return g == &w;
                };
                let scale = bounds.get(index).copied().unwrap_or(w.abs());
                let tolerance = if bounds.is_empty() {
                    radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * scale
                } else {
                    radix_kir::KERNEL_RTOL * scale
                };
                g.is_finite() && w.is_finite() && (g - w).abs() <= tolerance
            })
        })
}

pub(crate) fn assert_route(
    actual: &[String],
    reference: &[String],
    floats: &FloatLines,
    label: &str,
) {
    assert!(
        route_agrees(actual, reference, floats),
        "{label}: route-agreement (f32 kernel tolerance relative to sum|x| where supplied); got {actual:?}, reference {reference:?}"
    );
    eprintln!("{label}: check=route-agreement; undeclared/exact domains byte-exact");
}

pub(crate) fn assert_identity_opt_in(actual: &[String], n1: &[String], label: &str) {
    if std::env::var_os("FABER_SPAN_BYTE_IDENTITY").is_some() {
        assert_eq!(actual, n1, "{label}: check=byte-identity against N=1");
        eprintln!("{label}: check=byte-identity against N=1");
    } else {
        eprintln!("{label}: byte-identity not requested");
    }
}

#[test]
fn route_policy_accepts_roundoff_and_cancellation_but_rejects_wrong_or_exact_values() {
    let lines = |s: &str| vec![s.to_owned()];
    let float = vec![(0, vec![])];
    assert!(route_agrees(&lines("1.0000002"), &lines("1.0"), &float));
    assert!(!route_agrees(&lines("1.01"), &lines("1.0"), &float));
    assert!(route_agrees(
        &lines("0.5"),
        &lines("0.0"),
        &vec![(0, vec![2_000_000.0])]
    ));
    for exact in ["9007199254740993", "true", "1.0000002", "[4, 5]"] {
        assert!(!route_agrees(&lines(exact), &lines("1.0"), &vec![]));
    }
    for invalid in ["NaN", "inf", "-inf"] {
        assert!(!route_agrees(&lines(invalid), &lines("1.0"), &float));
    }
}
