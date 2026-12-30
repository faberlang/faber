use crate::{generate, recognize};

const INPUTS: [(u32, u32, &str); 4] = [
    (32, 32, include_str!("fixtures/ones32.kir")),
    (64, 64, include_str!("fixtures/ones64.kir")),
    (128, 8, include_str!("fixtures/ones128.kir")),
    (256, 1, include_str!("fixtures/ones256.kir")),
];

fn decode(text: &str) -> radix_kir::Program {
    let start = text.find("(kir-programs").unwrap();
    let mut programs = radix_kir::program_codec::decode_programs(&text[start..]).unwrap();
    assert_eq!(programs.len(), 1);
    programs.remove(0).0
}

#[test]
fn recognizes_four_geometries_and_emits_native_popcount() {
    let plans: Vec<_> = INPUTS
        .iter()
        .map(|(width, rows, text)| recognize::recognize(&decode(text), *width, *rows).unwrap())
        .collect();
    let metal = generate::generate(&plans, 1).unwrap();
    assert!(metal.contains("ns[c] += popcount(mask)"));
    assert!(metal.contains("hs[c] += popcount(mask & event[k])"));
}

#[test]
fn rejects_geometry_and_mutated_semantics() {
    let source = INPUTS[0].2;
    assert!(recognize::recognize(&decode(source), 32, 31).is_err());
    for (old, new) in [
        ("(\"value\" (string \"-1\"))", "(\"value\" (string \"-2\"))"),
        (
            "(\"value\" (string \"1431655765\"))",
            "(\"value\" (string \"1431655764\"))",
        ),
        (
            "(\"value\" (string \"0\")))))))) (\"var\" (number 50))",
            "(\"value\" (string \"1\")))))))) (\"var\" (number 50))",
        ),
        (
            "(\"Store\" (object (\"align\" (string \"Element\")) (\"policy\" (string \"Plain\"))",
            "(\"Store\" (object (\"align\" (string \"Element\")) (\"policy\" (string \"Wrapping\"))",
        ),
    ] {
        assert!(source.contains(old), "missing mutation target: {old}");
        let mutated = source.replacen(old, new, 1);
        assert!(
            recognize::recognize(&decode(&mutated), 32, 32).is_err(),
            "accepted mutation: {old}"
        );
    }

    // An offset can be valid in isolation while disagreeing with the other
    // geometries. The generator must reject that cross-plan mismatch.
    let old = "(\"value\" (string \"256\"))";
    assert!(source.contains(old));
    let mutated = source.replacen(old, "(\"value\" (string \"257\"))", 1);
    let mut plans: Vec<_> = INPUTS
        .iter()
        .map(|(width, rows, text)| recognize::recognize(&decode(text), *width, *rows).unwrap())
        .collect();
    plans[0] = recognize::recognize(&decode(&mutated), 32, 32).unwrap();
    assert!(generate::generate(&plans, 1).is_err());
}
