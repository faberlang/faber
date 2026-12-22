#[test]
fn settled_contracts_only_override_unlabeled_local_callables() {
    use super::super::fixed_point::{CallableDiscipline, CallableKey, Discipline};
    use super::{apply_settled, collect_contracts};
    use crate::test_support::analyze_source_la;
    use handroll::FxHashMap;
    use radix_hir::HirItemKind;

    let fixture = analyze_source_la(
        r"
functio ordinaria() → signatus { redde 1 }
functio signata() generis → signatus { redde 1 }
genus Faber {
    functio ordinaria() → signatus { redde 1 }
    functio signata() generis → signatus { redde 1 }
}
implendum Opus { functio ordinaria() → signatus }
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let mut contracts = collect_contracts(hir, &fixture.resolver);
    let yes = Discipline {
        is_pure: false,
        is_static: true,
    };
    let no = Discipline {
        is_pure: false,
        is_static: false,
    };
    let mut report = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(f) => {
                report.insert(
                    CallableKey::Function(item.def_id),
                    CallableDiscipline {
                        authored: no,
                        settled: if f.is_static { no } else { yes },
                    },
                );
            }
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    report.insert(
                        CallableKey::Method(item.def_id, method.func.name),
                        CallableDiscipline {
                            authored: no,
                            settled: if method.func.is_static { no } else { yes },
                        },
                    );
                }
            }
            HirItemKind::Interface(i) => {
                for method in &i.methods {
                    report.insert(
                        CallableKey::InterfaceMethod(item.def_id, method.name),
                        CallableDiscipline {
                            authored: no,
                            settled: yes,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    apply_settled(&mut contracts, hir, &report);
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(_) => assert!(contracts.functions[&item.def_id].is_static),
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    assert!(contracts.struct_methods[&(item.def_id, method.func.name)].is_static);
                }
            }
            HirItemKind::Interface(i) => {
                for method in &i.methods {
                    assert!(!contracts.interface_methods[&(item.def_id, method.name)].is_static);
                }
            }
            _ => {}
        }
    }
}
