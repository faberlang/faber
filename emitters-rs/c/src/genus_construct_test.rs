use crate::{CCodegen, CImportedFunction};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind as E, HirField, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirObjectField, HirObjectKey, HirStatement, HirStatementKind, HirStruct,
};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn expr(kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty,
        span: radix_diagnostics::Span::new(0, 1),
    }
}

fn run(n: usize, base: bool, error: u8) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let class = types.intern(Type::Struct(DefId(1)));
    let fields: Vec<_> = (0..n).map(|i| names.intern(&format!("field{i}"))).collect();
    let method = names.intern("side_effect");
    let base_method = names.intern("make_base");
    let unknown = names.intern("unknown");
    let name = names.intern("Wide");
    let local = names.intern("result");
    let span = radix_diagnostics::Span::new(0, 1);
    let call = |method, ty| {
        expr(
            E::MethodCall(
                Box::new(expr(E::Path(DefId(500)), None)),
                method,
                vec![],
                vec![],
                None,
            ),
            Some(ty),
        )
    };
    let declarations = fields
        .iter()
        .enumerate()
        .map(|(i, &name)| HirField {
            def_id: DefId(10 + i as u32),
            name,
            ty: int,
            modifier: None,
            sponte: false,
            annotations: vec![],
            init: if error == 2 && i == 0 {
                None
            } else {
                Some(expr(E::Literal(HirLiteral::Int(i as u64)), Some(int)))
            },
            span,
        })
        .collect();
    let mut entries: Vec<_> = (n / 2..n)
        .rev()
        .map(|i| HirObjectField {
            key: HirObjectKey::Ident(fields[i]),
            value: Some(call(method, int)),
        })
        .collect();
    if error == 1 {
        entries.push(HirObjectField {
            key: HirObjectKey::Ident(unknown),
            value: Some(call(method, int)),
        });
    }
    if base {
        entries.push(HirObjectField {
            key: HirObjectKey::Spread(expr(
                E::Struct(DefId(1), vec![(fields[0], call(base_method, int))]),
                Some(class),
            )),
            value: None,
        });
    }
    let construction = expr(
        E::Ascribe {
            source: Box::new(expr(E::Literal(HirLiteral::Int(0)), Some(int))),
            target: class,
            entries: Some(entries),
        },
        Some(class),
    );
    let module = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name,
                type_params: vec![],
                fields: declarations,
                methods: vec![],
                implements: vec![],
            }),
            span,
        }],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(600),
                    name: local,
                    ty: Some(class),
                    init: Some(construction),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            }],
            None,
            span,
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = CCodegen::new(&module, &names);
    let fact = |c_name: &str, ret| CImportedFunction {
        c_name: c_name.into(),
        params: vec![],
        ret: Some(ret),
        err: None,
        is_static: false,
        unsupported_reason: None,
    };
    let mut facts = FxHashMap::default();
    facts.insert((DefId(500), method), fact("side_effect", int));
    facts.insert((DefId(500), base_method), fact("make_base", int));
    codegen.set_imported_functions(facts);
    codegen
        .generate_package_unit(&module, &types, true)
        .map(|unit| unit.code)
}

#[test]
fn wide_construction_order_and_errors() {
    for n in [8, 16] {
        for base in [false, true] {
            let code = run(n, base, 0).unwrap();
            let mut pos = 0;
            for i in (n / 2..n).rev() {
                let needle = format!("faber_t0->m_field{i} = side_effect(");
                let found = code[pos..]
                    .find(&needle)
                    .unwrap_or_else(|| panic!("missing {needle}: {code}"));
                pos += found + needle.len();
            }
            if base {
                pos += code[pos..]
                    .find("make_base(")
                    .expect("base after explicit fields")
                    + "make_base(".len();
            }
            for i in 0..n / 2 {
                let needle = if base {
                    format!("faber_t0->m_field{i} = faber_t")
                } else {
                    format!("faber_t0->m_field{i} = INT64_C({i})")
                };
                let found = code[pos..]
                    .find(&needle)
                    .unwrap_or_else(|| panic!("missing {needle}: {code}"));
                pos += found + needle.len();
            }
        }
        for (error, message) in [
            (1, "construction of a field the genus does not declare"),
            (2, "construction that omits a field without a default"),
        ] {
            let err = run(n, false, error).unwrap_err();
            assert!(err.args.iter().any(|arg| arg.value == message), "{err:?}");
        }
    }
}

#[test]
fn construct_record_wide_literal_and_spread_order() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let fields: Vec<_> = (0..12)
        .map(|i| names.intern(&format!("field{i:02}")))
        .collect();
    let record = types.intern(Type::Record(
        fields.iter().map(|&name| (name, int)).collect(),
    ));
    let literal = |i: usize| expr(E::Literal(HirLiteral::Int(i as u64)), Some(int));
    let make = |entries| {
        expr(
            E::Ascribe {
                source: Box::new(literal(0)),
                target: record,
                entries: Some(entries),
            },
            Some(record),
        )
    };
    let base = make(
        (0..12)
            .map(|i| HirObjectField {
                key: HirObjectKey::Ident(fields[i]),
                value: Some(literal(i)),
            })
            .collect(),
    );
    let mut entries: Vec<_> = (6..12)
        .rev()
        .map(|i| HirObjectField {
            key: HirObjectKey::Ident(fields[i]),
            value: Some(literal(i + 20)),
        })
        .collect();
    entries.push(HirObjectField {
        key: HirObjectKey::Spread(base),
        value: None,
    });
    let local = names.intern("result");
    let span = radix_diagnostics::Span::new(0, 1);
    let module = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(2),
                span,
                kind: HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(600),
                    name: local,
                    ty: Some(record),
                    init: Some(make(entries)),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
            }],
            None,
            span,
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .unwrap()
        .code;
    let mut pos = 0;
    for i in (6..12).rev() {
        let needle = format!("faber_t0.f_field{i:02} = INT64_C({}); ", i + 20);
        pos += code[pos..]
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {needle}: {code}"))
            + needle.len();
    }
    for i in 0..6 {
        let needle = format!("faber_t0.f_field{i:02} = faber_t");
        pos += code[pos..]
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {needle}: {code}"))
            + needle.len();
    }
}
