use super::*;
use radix_hir::{HirDeprecation, HirDeprecationTable, HirDiagnosticDirective, HirDiagnosticLevel};

#[test]
fn sexp_metadata_roundtrip_preserves_policies_and_rows() {
    let mut source = Interner::new();
    let note = source.intern_raw("old \"name\"");
    let member = source.intern_raw("field");
    let target = source.intern_raw("E1234");
    let dep = HirDeprecation {
        since: None,
        note: Some(note),
        replace: Some(member),
        retired: None,
    };
    let table = HirDeprecationTable {
        module: Some(dep.clone()),
        module_policies: vec![
            HirDiagnosticDirective {
                level: HirDiagnosticLevel::Warn,
                targets: vec![target, member],
            },
            HirDiagnosticDirective {
                level: HirDiagnosticLevel::Deny,
                targets: vec![],
            },
            HirDiagnosticDirective {
                level: HirDiagnosticLevel::Allow,
                targets: vec![target],
            },
        ],
        defs: vec![
            (DefId(10002), dep.clone()),
            (DefId(10001), HirDeprecation::default()),
        ],
        members: vec![(DefId(10001), member, dep)],
    };
    let text = encode_deprecations(&table, &source)
        .unwrap()
        .to_string_compact();
    assert_eq!(
        text,
        encode_deprecations(&table, &source)
            .unwrap()
            .to_string_compact()
    );
    let mut dest = Interner::new();
    let decoded = decode_deprecations(&parse_text(&text).unwrap(), &mut dest).unwrap();
    assert_eq!(
        text,
        encode_deprecations(&decoded, &dest)
            .unwrap()
            .to_string_compact()
    );
    assert_eq!(
        decoded.defs.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![DefId(10002), DefId(10001)]
    );
    assert_eq!(
        decoded
            .module_policies
            .iter()
            .map(|p| p.level)
            .collect::<Vec<_>>(),
        vec![
            HirDiagnosticLevel::Warn,
            HirDiagnosticLevel::Deny,
            HirDiagnosticLevel::Allow
        ]
    );
    assert_eq!(dest.resolve(decoded.members[0].1), "field");
    let module = decoded.module.as_ref().unwrap();
    assert_eq!(module.since, None);
    assert_eq!(dest.resolve(module.note.unwrap()), "old \"name\"");
    assert_eq!(dest.resolve(module.replace.unwrap()), "field");
    assert_eq!(module.retired, None);
    assert_eq!(dest.resolve(decoded.module_policies[0].targets[0]), "E1234");
}

#[test]
fn sexp_metadata_empty_and_malformed() {
    let source = Interner::new();
    let empty = HirDeprecationTable::default();
    let encoded = encode_deprecations(&empty, &source).unwrap();
    assert_eq!(
        decode_deprecations(&encoded, &mut Interner::new()).unwrap(),
        empty
    );
    let malformed = parse_text("(deprecations (module nil) (policies (policy surprise (targets))) (definitions) (members))").unwrap();
    assert!(decode_deprecations(&malformed, &mut Interner::new()).is_err());
    let tokens = crate::DisplayTokensWire {
        true_: "verum".into(),
        false_: "falsum".into(),
        none: "nihil".into(),
        tuple: "par".into(),
    };
    let text = encode_display_tokens(&tokens).to_string_compact();
    assert_eq!(
        decode_display_tokens(&parse_text(&text).unwrap()).unwrap(),
        tokens
    );
    assert!(
        decode_display_tokens(
            &parse_text("(display-tokens \"true\" \"false\" nil \"tuple\")").unwrap()
        )
        .is_err()
    );
}

#[test]
fn sexp_gpu_builtins_roundtrip_all_variants() {
    use crate::GpuBuiltinWire as G;
    let variants = [
        G::GlobalInvocationX,
        G::GlobalInvocationY,
        G::GlobalInvocationZ,
        G::GlobalInvocationId,
        G::WorkgroupIdX,
        G::WorkgroupIdY,
        G::WorkgroupIdZ,
        G::WorkgroupId,
        G::LocalInvocationIdX,
        G::LocalInvocationIdY,
        G::LocalInvocationIdZ,
        G::LocalInvocationId,
        G::WorkgroupSizeX,
        G::WorkgroupSizeY,
        G::WorkgroupSizeZ,
    ];
    let rows = variants
        .into_iter()
        .enumerate()
        .map(|(i, b)| (DefId(10001 + i as u32), b))
        .collect::<Vec<_>>();
    let text = encode_gpu_builtins(&rows).unwrap().to_string_compact();
    assert_eq!(
        decode_gpu_builtins(&parse_text(&text).unwrap()).unwrap(),
        rows
    );
    assert!(
        decode_gpu_builtins(
            &parse_text("(gpu-builtins (builtin (def user 1) not-a-builtin))").unwrap()
        )
        .is_err()
    );
    assert_eq!(
        decode_gpu_builtins(&parse_text("(gpu-builtins)").unwrap()).unwrap(),
        vec![]
    );
}
