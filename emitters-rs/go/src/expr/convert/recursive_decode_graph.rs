//! Cycle classification for recursive dynamic genus decoders.
//!
//! A nullable edge breaks only cycles that actually contain it. In particular,
//! a nullable path to a mandatory cycle does not make that cycle terminable.

/// Indices of the genera that lie on a cycle reachable from `root`. Each one
/// needs a named decoder: expanding it inline would not terminate.
pub(super) fn nodes_on_cycles(edges: &[Vec<(usize, bool)>], root: usize) -> Vec<usize> {
    fn reaches(edges: &[Vec<(usize, bool)>], from: usize, to: usize) -> bool {
        let mut seen = vec![false; edges.len()];
        let mut pending = vec![from];
        while let Some(node) = pending.pop() {
            for &(next, _) in &edges[node] {
                if next == to {
                    return true;
                }
                if !seen[next] {
                    seen[next] = true;
                    pending.push(next);
                }
            }
        }
        false
    }

    let mut reachable = vec![false; edges.len()];
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if std::mem::replace(&mut reachable[node], true) {
            continue;
        }
        pending.extend(edges[node].iter().map(|&(target, _)| target));
    }

    (0..edges.len())
        .filter(|&node| reachable[node] && reaches(edges, node, node))
        .collect()
}

/// Returns whether any cycle reachable from `root` consists entirely of
/// mandatory edges. `edges[node]` contains `(target, admits_absence)` pairs.
/// Every target and `root` must be a valid index into `edges`.
pub(super) fn has_mandatory_cycle(edges: &[Vec<(usize, bool)>], root: usize) -> bool {
    // Reachability includes optional edges: an optional prefix may lead to a
    // mandatory cycle, which must still be refused if that prefix is present.
    let mut reachable = vec![false; edges.len()];
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if std::mem::replace(&mut reachable[node], true) {
            continue;
        }
        pending.extend(edges[node].iter().map(|&(target, _)| target));
    }

    // Topologically remove the mandatory-only graph. Nodes left over include
    // a cycle (and possibly nodes downstream of it).
    let mut incoming = vec![0usize; edges.len()];
    for (node, successors) in edges.iter().enumerate() {
        if reachable[node] {
            for &(target, optional) in successors {
                if !optional {
                    incoming[target] += 1;
                }
            }
        }
    }
    let mut ready: Vec<_> = (0..edges.len())
        .filter(|&node| reachable[node] && incoming[node] == 0)
        .collect();
    let mut removed = 0;
    while let Some(node) = ready.pop() {
        removed += 1;
        for &(target, optional) in &edges[node] {
            if !optional {
                incoming[target] -= 1;
                if incoming[target] == 0 {
                    ready.push(target);
                }
            }
        }
    }
    removed != reachable.into_iter().filter(|&r| r).count()
}

#[cfg(test)]
#[path = "recursive_decode_graph_test.rs"]
mod tests;
