use super::*;

#[test]
fn lowers_bracket_tuple_sort_keys_including_branch_returns() {
    let source = r#"
genus Persona {
    varia textus nomen
    varia signatus aetas
}
incipit {
    varia lista<Persona> ps ← [Persona { nomen = "b", aetas = 2 }, Persona { nomen = "a", aetas = 2 }]
    sit lista<Persona> asc ← ordinata via ascendens ex ps sit p { redde [p.nomen, [p.aetas, p.aetas]] }
    varia lista<signatus> xs ← [3, 1, 2]
    sit lista<signatus> desc ← ordinata via descendens ex xs sit p {
        si p ≻ 1 { redde [p, [0, p]] } secus { redde [p, [1, p]] }
        [p, p]
    }
    nota asc.longitudo(), desc.longitudo()
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR dump succeeds");
    let types = &lowered.validated.validation().types;
    for (id, first) in [(1, Primitive::String), (2, Primitive::Int)] {
        let selector = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == MirFunctionId(id))
            .expect("selector function");
        let Type::Tuple(outer) = types.get(selector.return_ty.semantic_id()) else {
            panic!("selector {id} must return a tuple");
        };
        assert_eq!(outer.len(), 2);
        assert_eq!(types.get(outer[0]), &Type::Primitive(first));
        let Type::Tuple(inner) = types.get(outer[1]) else {
            panic!("selector {id} must return a nested tuple");
        };
        assert_eq!(inner.len(), 2);
        for element in inner {
            assert_eq!(types.get(*element), &Type::Primitive(Primitive::Int));
        }
    }

    // Each sort must collect keys from its own selector, rather than merely
    // sharing a tuple construction somewhere else in the module.
    for (call, append, sort) in [
        ("%6 = call f1(_0[_2])", "append(%3, %6)", "sort_by_keys(_0, %3)"),
        ("%14 = call f2(%10[_5])", "append(%11, %14)", "sort_by_keys(%10, %11)"),
    ] {
        for expected in [call, append, sort] {
            assert!(dump.contains(expected), "missing {expected}:\n{dump}");
        }
    }

    let asc = dump
        .split("function f1 -> ")
        .nth(1)
        .expect("ascending selector");
    let (asc_ty, asc) = asc.split_once(" {\n").expect("ascending return type");
    let asc = asc.split("\nfunction f2 -> ").next().unwrap();
    assert!(asc.contains("%0 = construct tuple:"), "inner ascending tuple:\n{asc}");
    assert!(
        asc.contains(&format!("%1 = construct tuple: {asc_ty} [_0.sym#4, %0]")),
        "outer ascending tuple and key type:\n{asc}"
    );
    assert!(asc.contains("return %1"), "ascending key returned:\n{asc}");

    let desc = dump
        .split("function f2 -> ")
        .nth(1)
        .expect("descending selector");
    let (desc_ty, desc) = desc.split_once(" {\n").expect("descending return type");
    assert!(
        !desc.contains("construct array"),
        "discarded tail must not become a key:\n{desc}"
    );
    for (inner, outer, returned) in [
        ("%1 = construct tuple:", "%2 = construct tuple:", "return %2"),
        ("%3 = construct tuple:", "%4 = construct tuple:", "return %4"),
    ] {
        assert!(desc.contains(inner), "inner branch tuple:\n{desc}");
        let inner_temp = inner.split_once(' ').unwrap().0;
        assert!(
            desc.contains(&format!("{outer} {desc_ty} [_0, {inner_temp}]")),
            "outer branch tuple and key type:\n{desc}"
        );
        assert!(desc.contains(returned), "branch key returned:\n{desc}");
    }
}
