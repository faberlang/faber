use super::reject_unbounded_integer;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn exempt_targets_pass_and_non_exempt_refuse_shared_inf_gate() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::Inf);

    assert!(reject_unbounded_integer(&types, Target::HirPython).is_ok());
    assert!(reject_unbounded_integer(&types, Target::MirWasm).is_ok());
    assert!(reject_unbounded_integer(&types, Target::HirC).is_err());
}

#[test]
fn rational_route_matrix_refuses_named_targets() {
    use super::{reject_rational_route, reject_rational_type};
    let empty = TypeTable::new();
    for shape in ["signature", "nested", "expression"] {
        let mut types = TypeTable::new();
        let rational = types.rational();
        if shape == "nested" {
            let nested = types.option(rational);
            types.map(rational, nested);
        } else if shape == "signature" {
            types.function(radix_types::FuncSig {
                type_params: vec![],
                params: vec![],
                ret: rational,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            });
        }
        for &target in Target::ALL {
            assert!(reject_rational_type(&empty, target).is_ok());
            let result = reject_rational_type(&types, target);
            if matches!(target, Target::HirFhir | Target::HirFaber) {
                assert!(result.is_ok());
            } else {
                let error = result.unwrap_err();
                for (name, value) in [
                    ("issue", "rational_type_target_unsupported_not_yet"),
                    ("type", "rational"),
                    ("target", target.as_str()),
                ] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == name && arg.value == value),
                        "{target}: {name}"
                    );
                }
            }
        }
        for route in [
            "rust",
            "ts",
            "go",
            "python",
            "c",
            "swift",
            "haskell",
            "llvm",
            "wasm-text",
            "wasm",
            "sexp",
            "fortran",
            "odin",
            "pascal",
            "cobol",
        ] {
            assert!(reject_rational_route(&types, route, true).is_ok());
            let error = reject_rational_route(&types, route, false).unwrap_err();
            for (name, value) in [
                ("issue", "rational_type_target_unsupported_not_yet"),
                ("type", "rational"),
                ("target", route),
            ] {
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value)
                );
            }
            assert!(reject_rational_route(&empty, route, false).is_ok());
        }
    }
}

#[test]
fn plugin_inf_admission_is_limited_to_rust_wasm_isa_and_python_routes() {
    use super::reject_unbounded_integer_for_plugin;
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    assert!(reject_unbounded_integer_for_plugin(&types, "rust", "faber-emit-rust").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "wasm", "faber-emit-wasm").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "wasm-text", "faber-emit-wasm").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "isa", "faber-emit-isa").is_ok());
    assert!(reject_unbounded_integer_for_plugin(&types, "python", "faber-emit-python").is_ok());
    for (target, plugin) in [
        ("rust", "other"),
        ("wasm", "other"),
        ("wasm-text", "other"),
        ("isa", "other"),
        ("python", "other"),
        ("ts", "faber-emit-rust"),
        ("ts", "faber-emit-wasm"),
        ("ts", "faber-emit-isa"),
        ("ts", "faber-emit-python"),
        ("ts", "faber-emit-ts"),
        ("c", "faber-emit-c"),
        ("swift", "faber-emit-swift"),
    ] {
        assert!(
            reject_unbounded_integer_for_plugin(&types, target, plugin).is_err(),
            "{target} {plugin}"
        );
        assert!(reject_unbounded_integer_for_plugin(&TypeTable::new(), target, plugin).is_ok());
    }
}

#[test]
fn device_only_plugin_inf_admission_is_scoped_to_kernel_unit() {
    use super::reject_unbounded_integer_for_plugin_in_hir;
    use radix_hir::{
        DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirField, HirFunction,
        HirId, HirItem, HirItemKind, HirMethod, HirModule, HirParam, HirParamMode, HirReceiver,
        HirStatement, HirStatementKind, HirStruct,
    };
    use radix_lexer::{Interner, Span, Symbol};

    fn make_func(
        name: Symbol,
        is_kernel: bool,
        ret_ty: Option<radix_types::TypeId>,
        params: Vec<HirParam>,
        stmts: Vec<HirStatement>,
    ) -> HirFunction {
        HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty,
            err_ty: None,
            body: Some(HirBlock {
                statements: stmts,
                expr: None,
                span: Span::default(),
                discipline: Default::default(),
                breakable: None,
                end: None,
            }),
            posture: Default::default(),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        }
    }

    fn make_item(id: u32, kind: HirItemKind) -> HirItem {
        HirItem {
            id: HirId(id),
            def_id: DefId(id),
            annotations: Vec::new(),
            kind,
            span: Span::default(),
        }
    }

    fn path_expr(id: u32, def: u32, ty: Option<radix_types::TypeId>) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(DefId(def)),
            ty,
            span: Span::default(),
        }
    }

    fn call_stmt(id: u32, callee_def: u32) -> HirStatement {
        HirStatement {
            id: HirId(id),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Call(
                    Box::new(path_expr(id + 2, callee_def, None)),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        }
    }

    fn method_call_stmt(
        id: u32,
        receiver_def: u32,
        receiver_ty: radix_types::TypeId,
        method: Symbol,
    ) -> HirStatement {
        HirStatement {
            id: HirId(id),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::MethodCall(
                    Box::new(path_expr(id + 2, receiver_def, Some(receiver_ty))),
                    method,
                    Vec::new(),
                    Vec::<HirCallArg>::new(),
                    None,
                ),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        }
    }

    fn module(items: Vec<HirItem>) -> HirModule {
        HirModule {
            items,
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        }
    }

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let i32_ty = types.primitive(Primitive::Int);
    let struct_ty = types.intern(radix_types::Type::Struct(DefId(30)));
    let inf_struct_ty = types.intern(radix_types::Type::Struct(DefId(31)));
    let k_name = interner.intern("kern");
    let h_name = interner.intern("host");
    let helper_name = interner.intern("helper");
    let leaf_name = interner.intern("leaf");
    let s_name = interner.intern("DeviceData");
    let inf_s_name = interner.intern("BadData");
    let x_name = interner.intern("x");
    let dev_m = interner.intern("dev_m");
    let host_m = interner.intern("host_m");

    let device_routes = [
        ("cuda", "faber-emit-cuda"),
        ("wgsl", "faber-emit-wgsl"),
        ("wgsl-text", "faber-emit-wgsl"),
    ];
    let host_routes = [
        ("go", "faber-emit-go"),
        ("c", "faber-emit-c"),
        ("cuda", "other"),
    ];

    // 1. Kernel-free module with host `inf`: admitted by device-only routes, refused by host routes.
    let kernel_free = module(vec![make_item(
        1,
        HirItemKind::Function(Box::new(make_func(
            h_name,
            false,
            Some(inf_ty),
            Vec::new(),
            Vec::new(),
        ))),
    )]);
    for (target, plugin) in device_routes {
        assert!(
            reject_unbounded_integer_for_plugin_in_hir(&kernel_free, &types, target, plugin)
                .is_ok(),
            "kernel-free should pass {target} {plugin}"
        );
    }
    for (target, plugin) in host_routes {
        assert!(
            reject_unbounded_integer_for_plugin_in_hir(&kernel_free, &types, target, plugin)
                .is_err(),
            "kernel-free must refuse {target} {plugin}"
        );
    }

    // 2. Host-only `inf` alongside a clean kernel calling a clean helper and an uncalled `inf` method.
    let host_only = module(vec![
        make_item(
            1,
            HirItemKind::Function(Box::new(make_func(
                k_name,
                true,
                Some(i32_ty),
                vec![HirParam {
                    def_id: DefId(40),
                    name: x_name,
                    ty: struct_ty,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: Span::default(),
                }],
                vec![call_stmt(50, 2)],
            ))),
        ),
        make_item(
            2,
            HirItemKind::Function(Box::new(make_func(
                helper_name,
                false,
                Some(i32_ty),
                Vec::new(),
                Vec::new(),
            ))),
        ),
        make_item(
            3,
            HirItemKind::Function(Box::new(make_func(
                h_name,
                false,
                Some(inf_ty),
                Vec::new(),
                Vec::new(),
            ))),
        ),
        make_item(
            30,
            HirItemKind::Struct(HirStruct {
                name: s_name,
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(32),
                    name: x_name,
                    ty: i32_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: Span::default(),
                }],
                methods: vec![HirMethod {
                    def_id: DefId(33),
                    func: make_func(host_m, false, Some(inf_ty), Vec::new(), Vec::new()),
                    annotations: Vec::new(),
                    receiver: HirReceiver::Ref,
                    span: Span::default(),
                }],
                implements: Vec::new(),
            }),
        ),
    ]);
    for (target, plugin) in device_routes {
        assert!(
            reject_unbounded_integer_for_plugin_in_hir(&host_only, &types, target, plugin).is_ok(),
            "host-only inf should pass {target} {plugin}"
        );
    }
    for (target, plugin) in host_routes {
        assert!(
            reject_unbounded_integer_for_plugin_in_hir(&host_only, &types, target, plugin).is_err(),
            "host-only inf must refuse {target} {plugin}"
        );
    }

    // 3. Direct `inf` on kernel signature is refused.
    let direct_kernel = module(vec![make_item(
        1,
        HirItemKind::Function(Box::new(make_func(
            k_name,
            true,
            Some(inf_ty),
            Vec::new(),
            Vec::new(),
        ))),
    )]);
    for (target, plugin) in device_routes {
        let err =
            reject_unbounded_integer_for_plugin_in_hir(&direct_kernel, &types, target, plugin)
                .unwrap_err();
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == target)
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "plugin" && arg.value == plugin)
        );
    }

    // 4. Transitive callee `inf` (kernel -> helper -> leaf) is refused.
    let transitive = module(vec![
        make_item(
            1,
            HirItemKind::Function(Box::new(make_func(
                k_name,
                true,
                Some(i32_ty),
                Vec::new(),
                vec![call_stmt(50, 2)],
            ))),
        ),
        make_item(
            2,
            HirItemKind::Function(Box::new(make_func(
                helper_name,
                false,
                Some(i32_ty),
                Vec::new(),
                vec![call_stmt(60, 3)],
            ))),
        ),
        make_item(
            3,
            HirItemKind::Function(Box::new(make_func(
                leaf_name,
                false,
                Some(inf_ty),
                Vec::new(),
                Vec::new(),
            ))),
        ),
    ]);
    for (target, plugin) in device_routes {
        assert!(
            reject_unbounded_integer_for_plugin_in_hir(&transitive, &types, target, plugin)
                .is_err(),
            "transitive inf must refuse {target} {plugin}"
        );
    }

    // 5. Kernel reaching a struct with an `inf` field is refused.
    let field_inf = module(vec![
        make_item(
            1,
            HirItemKind::Function(Box::new(make_func(
                k_name,
                true,
                Some(i32_ty),
                vec![HirParam {
                    def_id: DefId(41),
                    name: x_name,
                    ty: inf_struct_ty,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: Span::default(),
                }],
                Vec::new(),
            ))),
        ),
        make_item(
            31,
            HirItemKind::Struct(HirStruct {
                name: inf_s_name,
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(34),
                    name: x_name,
                    ty: inf_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: Span::default(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
        ),
    ]);
    assert!(
        reject_unbounded_integer_for_plugin_in_hir(&field_inf, &types, "cuda", "faber-emit-cuda")
            .is_err()
    );

    // 6. Kernel calling a struct method that touches `inf` is refused.
    let method_inf = module(vec![
        make_item(
            1,
            HirItemKind::Function(Box::new(make_func(
                k_name,
                true,
                Some(i32_ty),
                vec![HirParam {
                    def_id: DefId(42),
                    name: x_name,
                    ty: struct_ty,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: Span::default(),
                }],
                vec![method_call_stmt(70, 42, struct_ty, dev_m)],
            ))),
        ),
        make_item(
            30,
            HirItemKind::Struct(HirStruct {
                name: s_name,
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(32),
                    name: x_name,
                    ty: i32_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: Span::default(),
                }],
                methods: vec![HirMethod {
                    def_id: DefId(35),
                    func: make_func(dev_m, false, Some(inf_ty), Vec::new(), Vec::new()),
                    annotations: Vec::new(),
                    receiver: HirReceiver::Ref,
                    span: Span::default(),
                }],
                implements: Vec::new(),
            }),
        ),
    ]);
    assert!(
        reject_unbounded_integer_for_plugin_in_hir(&method_inf, &types, "cuda", "faber-emit-cuda")
            .is_err()
    );
}

#[test]
fn scan_device_unit_reports_external_refs_without_visiting_unrelated_defs() {
    use super::{DeviceUnitScan, DeviceUnitVisited, scan_device_unit_for_inf};
    use radix_hir::{
        DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
        HirItemKind, HirModule, HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span, Symbol};

    fn make_func(
        name: Symbol,
        is_kernel: bool,
        ret_ty: Option<radix_types::TypeId>,
        stmts: Vec<HirStatement>,
    ) -> HirFunction {
        HirFunction {
            name,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty,
            err_ty: None,
            body: Some(HirBlock {
                statements: stmts,
                expr: None,
                span: Span::default(),
                discipline: Default::default(),
                breakable: None,
                end: None,
            }),
            posture: Default::default(),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        }
    }

    fn make_item(id: u32, kind: HirItemKind) -> HirItem {
        HirItem {
            id: HirId(id),
            def_id: DefId(id),
            annotations: Vec::new(),
            kind,
            span: Span::default(),
        }
    }

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i32_ty = types.primitive(Primitive::Int);
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let imported_struct_def = DefId(900);
    let imported_struct_ty = types.intern(radix_types::Type::Struct(imported_struct_def));
    let namespace_def = DefId(901);
    let selective_def = DefId(902);
    let imported_const_def = DefId(903);

    let kernel_name = interner.intern("dev_kernel");
    let host_name = interner.intern("host_only");
    let ns_fn = interner.intern("ns_helper");
    let imported_method = interner.intern("bad_method");
    let const_member = interner.intern("BIG_CONST");

    let call_ns = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Field(
                    Box::new(HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Path(namespace_def),
                        ty: None,
                        span: Span::default(),
                    }),
                    ns_fn,
                ),
                ty: None,
                span: Span::default(),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let call_selective = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Path(selective_def),
                ty: None,
                span: Span::default(),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let call_imported_method = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Path(DefId(904)),
                ty: Some(imported_struct_ty),
                span: Span::default(),
            }),
            imported_method,
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let read_imported_const = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(9),
                kind: HirExpressionKind::Path(imported_const_def),
                ty: None,
                span: Span::default(),
            }),
            const_member,
        ),
        ty: Some(i32_ty),
        span: Span::default(),
    };

    let module = HirModule {
        items: vec![
            make_item(
                1,
                HirItemKind::Function(Box::new(make_func(
                    host_name,
                    false,
                    Some(inf_ty),
                    Vec::new(),
                ))),
            ),
            make_item(
                2,
                HirItemKind::Function(Box::new(make_func(
                    kernel_name,
                    true,
                    Some(i32_ty),
                    vec![
                        HirStatement {
                            id: HirId(10),
                            kind: HirStatementKind::Expr(call_ns),
                            span: Span::default(),
                        },
                        HirStatement {
                            id: HirId(11),
                            kind: HirStatementKind::Expr(call_selective),
                            span: Span::default(),
                        },
                        HirStatement {
                            id: HirId(12),
                            kind: HirStatementKind::Expr(call_imported_method),
                            span: Span::default(),
                        },
                        HirStatement {
                            id: HirId(13),
                            kind: HirStatementKind::Expr(read_imported_const),
                            span: Span::default(),
                        },
                    ],
                ))),
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut visited = DeviceUnitVisited::default();
    let DeviceUnitScan::Clean(externals) =
        scan_device_unit_for_inf(&module, &types, None, &mut visited)
    else {
        panic!("expected clean local scan with external references");
    };
    assert!(externals.defs.contains(&selective_def));
    assert!(externals.defs.contains(&imported_struct_def));
    assert!(
        externals
            .method_calls
            .iter()
            .any(|(_, owner, name)| *owner == Some(namespace_def) && *name == ns_fn)
    );
    assert!(
        externals
            .method_calls
            .iter()
            .any(|(ty, _, name)| *ty == Some(imported_struct_ty) && *name == imported_method)
    );
    assert!(
        externals
            .member_refs
            .contains(&(imported_const_def, const_member))
    );

    // Re-running with the same visited state terminates cleanly without re-emitting defs.
    let DeviceUnitScan::Clean(repeat) =
        scan_device_unit_for_inf(&module, &types, None, &mut visited)
    else {
        panic!("expected clean repeat scan");
    };
    assert!(repeat.defs.is_empty());
    assert!(repeat.method_calls.is_empty());
    assert!(repeat.member_refs.is_empty());

    // Seeding the unrelated host function directly reports `FoundInf`.
    let mut host_visited = DeviceUnitVisited::default();
    assert!(matches!(
        scan_device_unit_for_inf(&module, &types, Some(&[DefId(1)]), &mut host_visited),
        DeviceUnitScan::FoundInf
    ));
}
