use super::*;
use radix_hir::DefId;
use radix_lexer::Symbol;

fn key(id: u32) -> CallableKey {
    CallableKey::Function(DefId(id))
}
fn fact(intrinsic: Discipline, callees: &[u32]) -> CallableFacts {
    CallableFacts {
        authored: Discipline {
            is_pure: false,
            is_static: false,
        },
        intrinsic,
        callees: callees.iter().copied().map(key).collect(),
    }
}

#[test]
fn fixed_point_propagates_independent_bits_through_cycles() {
    let pure_only = Discipline {
        is_pure: true,
        is_static: false,
    };
    let static_only = Discipline {
        is_pure: false,
        is_static: true,
    };
    let mut facts = FxHashMap::default();
    facts.insert(key(0), fact(Discipline::TOP, &[1]));
    facts.insert(key(1), fact(Discipline::TOP, &[0, 2]));
    facts.insert(key(2), fact(pure_only, &[]));
    facts.insert(key(3), fact(static_only, &[]));
    facts.insert(key(4), fact(Discipline::TOP, &[3]));
    facts.insert(key(5), fact(Discipline::TOP, &[6]));
    facts.insert(key(6), fact(Discipline::TOP, &[5]));
    let report = settle(&facts);
    assert_eq!(report[&key(0)].settled, pure_only);
    assert_eq!(report[&key(1)].settled, pure_only);
    assert_eq!(report[&key(4)].settled, static_only);
    assert_eq!(report[&key(5)].settled, Discipline::TOP);
    assert_eq!(report[&key(6)].settled, Discipline::TOP);
    assert_eq!(
        report[&key(5)].authored,
        Discipline {
            is_pure: false,
            is_static: false
        }
    );
}

#[test]
fn fixed_point_treats_missing_local_target_conservatively() {
    let mut facts = FxHashMap::default();
    facts.insert(key(0), fact(Discipline::TOP, &[1]));
    facts.insert(key(2), fact(Discipline::TOP, &[0]));
    let report = settle(&facts);
    let neither = Discipline {
        is_pure: false,
        is_static: false,
    };
    assert_eq!(report[&key(0)].settled, neither);
    assert_eq!(report[&key(2)].settled, neither);
}

#[test]
fn fixed_point_propagates_method_and_interface_contracts_without_losing_authored_marks() {
    let method = CallableKey::Method(DefId(10), Symbol(1));
    let interface = CallableKey::InterfaceMethod(DefId(11), Symbol(1));
    let mut facts = FxHashMap::default();
    let mut caller = fact(Discipline::TOP, &[]);
    caller.authored = Discipline::TOP;
    caller.callees.push(method);
    facts.insert(key(0), caller);
    let mut method_fact = fact(Discipline::TOP, &[]);
    method_fact.callees.push(interface);
    facts.insert(method, method_fact);
    facts.insert(
        interface,
        fact(
            Discipline {
                is_pure: true,
                is_static: false,
            },
            &[],
        ),
    );
    let report = settle(&facts);
    assert_eq!(report[&key(0)].authored, Discipline::TOP);
    assert_eq!(
        report[&key(0)].settled,
        Discipline {
            is_pure: true,
            is_static: false
        }
    );
}
