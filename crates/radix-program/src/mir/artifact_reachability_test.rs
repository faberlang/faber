use super::*;
use radix_mir::reachability::{Reason, reachable};

#[test]
fn roots_and_reasons_follow_lowered_calls() {
    let dir = crate::test_support::test_temp_dir("artifact-reachability");
    let path = dir.join("main.fab");
    fs::write(&path, "fn alpha() → signed { return beta() }\nfn beta() → signed { return alpha() }\n@ public\nfn unused() → signed { return 1 }\nmain { print alpha() }\n").unwrap();
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &path,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let program = lowered.validated.program();
            let id = |name: &str| {
                program
                    .functions
                    .iter()
                    .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
                    .unwrap()
                    .id
            };
            let alpha = id("alpha");
            let beta = id("beta");
            let unused = id("unused");
            let result = reachable(program, &[alpha]);
            assert_eq!(result.get(&alpha), Some(&Reason::Root));
            assert_eq!(result.get(&beta), Some(&Reason::Reference(alpha)));
            assert!(!result.contains_key(&unused));
            #[cfg(feature = "mir-clif")]
            {
                let clif = radix_mir_clif::capability::reachable_from_entries_with_device(
                    program,
                    &[alpha],
                    None,
                );
                assert_eq!(
                    result
                        .keys()
                        .copied()
                        .collect::<std::collections::HashSet<_>>(),
                    clif.into_iter().collect()
                );
            }
            let roots = reachable(program, &[unused, alpha, unused]);
            assert_eq!(roots.get(&unused), Some(&Reason::Root));
            assert_eq!(roots, reachable(program, &[alpha, unused]));
        },
    )
    .expect("lower package");
}
