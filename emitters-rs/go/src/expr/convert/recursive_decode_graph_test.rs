use super::has_mandatory_cycle;

// Independent path search: after following any edges to a reachable start,
// look for a nonempty mandatory-only path back to that start.
fn reference_has_mandatory_cycle(edges: &[Vec<(usize, bool)>], root: usize) -> bool {
    fn reachable(
        edges: &[Vec<(usize, bool)>],
        from: usize,
        to: usize,
        mandatory: bool,
        seen: &mut [bool],
    ) -> bool {
        for &(next, optional) in &edges[from] {
            if mandatory && optional {
                continue;
            }
            if next == to {
                return true;
            }
            if !seen[next] {
                seen[next] = true;
                if reachable(edges, next, to, mandatory, seen) {
                    return true;
                }
            }
        }
        false
    }

    (0..edges.len()).any(|start| {
        (start == root || reachable(edges, root, start, false, &mut vec![false; edges.len()]))
            && reachable(edges, start, start, true, &mut vec![false; edges.len()])
    })
}

#[test]
fn recursive_decode_cycle_classifier_matches_path_search() {
    // Each of the nine directed edges is absent, mandatory, or optional.
    for mut graph in 0..3usize.pow(9) {
        let mut edges = vec![Vec::new(); 3];
        for successors in &mut edges {
            for target in 0..3 {
                match graph % 3 {
                    1 => successors.push((target, false)),
                    2 => successors.push((target, true)),
                    _ => {}
                }
                graph /= 3;
            }
        }
        for root in 0..3 {
            assert_eq!(
                has_mandatory_cycle(&edges, root),
                reference_has_mandatory_cycle(&edges, root),
                "edges={edges:?}, root={root}"
            );
        }
    }
}

#[test]
fn recursive_decode_cycle_breaks_must_be_on_each_cycle() {
    assert!(!has_mandatory_cycle(&[vec![(0, true)]], 0));
    assert!(has_mandatory_cycle(&[vec![(0, false)]], 0));
    assert!(!has_mandatory_cycle(
        &[vec![(1, false)], vec![(0, true)]],
        0
    ));
    // An optional entrance is not a break in the self-cycle beyond it.
    assert!(has_mandatory_cycle(&[vec![(1, true)], vec![(1, false)]], 0));
    // One optional cycle does not excuse a second mandatory cycle.
    assert!(has_mandatory_cycle(
        &[
            vec![(1, true), (2, false)],
            vec![(0, false)],
            vec![(0, false)]
        ],
        0
    ));
    // Unreachable cycles do not affect the root decoder.
    assert!(!has_mandatory_cycle(&[vec![], vec![(1, false)]], 0));
}
