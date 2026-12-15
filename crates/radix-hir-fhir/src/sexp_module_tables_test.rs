//! Module decoding with the semantic side tables that name its nodes.
use super::*;
use crate::{
    CallSizeBindingsWire, FunctionProvenanceTableWire, FunctionProvenanceWire,
    KernelRequirementWire, KernelRequirementsWire, LastUseWire, OrdoOrderComparisonWire,
    ResolvedTensorEdgePolicyWire, ShapeCallObligationsWire, ShapeObligationTableWire,
    ShapeStoreObligationsWire, TensorEdgePolicyCallWire, TensorEdgePolicyTableWire,
    TensorShiftContextWire, WordRouteWire,
};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind, WordDivisionPolicy, WordRouteFact,
};
use radix_lexer::Span;
use radix_types::{BuiltinTensorEdgePolicy, IndexId, NumericWidth, ResolvedGenericCall, TypeTable};

/// A module whose entry block holds one literal expression per supplied ID, so every ID
/// in it is a node the decoder's registry must contain.
fn module_with_expressions(ids: &[u32]) -> HirModule {
    let span = Span { start: 0, end: 2 };
    let statements = ids
        .iter()
        .map(|id| HirStatement {
            id: HirId(id + 1000),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(*id),
                kind: HirExpressionKind::Literal(HirLiteral::Int(u64::from(*id))),
                ty: None,
                span,
            }),
            span,
        })
        .collect();
    HirModule {
        items: vec![],
        entry: Some(HirBlock {
            statements,
            expr: None,
            span,
            discipline: Default::default(),
            breakable: None,
            end: None,
        }),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn shift(expression: HirId) -> TensorShiftContextWire {
    TensorShiftContextWire {
        source_shape: IndexId(0),
        shift_expression: expression,
    }
}

fn route(site: HirId) -> WordRouteWire {
    WordRouteWire {
        site,
        route: WordRouteFact {
            policy: WordDivisionPolicy::Modular,
            width: NumericWidth::U16,
        },
    }
}

fn generic_call(call_id: HirId) -> ResolvedGenericCall {
    ResolvedGenericCall {
        call_span: Span { start: 0, end: 2 },
        call_id: Some(call_id),
        callee: None,
        bindings: vec![],
    }
}

/// The tables a consumed module normally carries, naming only supplied nodes.
fn valid_tables<'a>(
    nested: &'a [ResolvedGenericCall],
    shape: &'a ShapeObligationTableWire,
    provenance: &'a FunctionProvenanceTableWire,
    kernels: &'a KernelRequirementsWire,
    edge: &'a TensorEdgePolicyTableWire,
    discard: &'a [HirId],
) -> ModuleSideTables<'a> {
    ModuleSideTables {
        resolved_generic_calls: nested,
        tensor_edge_policies: Some(edge),
        shape_obligations: Some(shape),
        capability_provenance: Some(provenance),
        kernel_requirements: Some(kernels),
        discard_binding_exprs: discard,
    }
}

#[test]
fn sexp_module_roundtrip_accepts_collected_side_table_references() {
    // 10 is the entry statement's own expression, 11..=18 are table sites.
    let module = module_with_expressions(&[10, 11, 12, 13, 14, 15, 16, 17, 18]);
    let mut symbols = Interner::new();
    let types = TypeTable::new();
    let wire = encode_hir_module(&module, &symbols).unwrap();
    let nested = [generic_call(HirId(11))];
    let shape = ShapeObligationTableWire {
        calls: vec![ShapeCallObligationsWire {
            call: HirId(12),
            relations: vec![],
        }],
        call_size_bindings: vec![CallSizeBindingsWire {
            call: HirId(12),
            bindings: vec![],
        }],
        stores: vec![ShapeStoreObligationsWire {
            initializer: HirId(13),
            relations: vec![],
        }],
        proven_indexes: vec![HirId(14)],
        ..ShapeObligationTableWire::default()
    };
    let provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: DefId(USER_DEF_ID_BASE + 1),
            returned_borrow: crate::ReturnedBorrowWire::None,
            required_regions: vec![],
            last_uses: vec![LastUseWire {
                borrower: DefId(USER_DEF_ID_BASE + 2),
                site: HirId(15),
            }],
        }],
    };
    let kernels = KernelRequirementsWire {
        kernels: vec![KernelRequirementWire {
            def_id: DefId(USER_DEF_ID_BASE + 3),
            name: "kernel".to_owned(),
            target_reports: vec![],
            // The reserved block-range sentinel has no node and must be skipped.
            carried_intermediates: vec![HirId(16), HirId(u32::MAX - 2)],
        }],
    };
    let edge = TensorEdgePolicyTableWire {
        calls: vec![TensorEdgePolicyCallWire {
            call: HirId(17),
            policy: ResolvedTensorEdgePolicyWire::Builtin(BuiltinTensorEdgePolicy::Clamp),
        }],
        shifted_expressions: vec![],
        shifted_view_expressions: vec![(HirId(18), shift(HirId(10)))],
        shifted_view_bindings: vec![(DefId(USER_DEF_ID_BASE + 4), shift(HirId(16)))],
        limes_contexts: vec![(HirId(17), shift(HirId(11)))],
        ordo_order: vec![OrdoOrderComparisonWire {
            lhs: HirId(12),
            rows: vec![],
        }],
        word_routes: vec![route(HirId(13))],
        ..TensorEdgePolicyTableWire::default()
    };
    let tables = valid_tables(&nested, &shape, &provenance, &kernels, &edge, &[HirId(14)]);
    let decoded = decode_hir_module(&wire, &mut symbols, &types, &tables).unwrap();
    assert_eq!(decoded, module);
}

#[test]
fn sexp_module_rejects_dangling_side_table_references() {
    // Only the entry expressions exist; 999 is absent from every case below.
    let module = module_with_expressions(&[10]);
    let mut symbols = Interner::new();
    let types = TypeTable::new();
    let wire = encode_hir_module(&module, &symbols).unwrap();
    let dangling = HirId(999);
    let mut rejected = 0;
    let mut reject = |tables: &ModuleSideTables<'_>| {
        assert!(
            matches!(
                decode_hir_module(&wire, &mut symbols, &types, tables),
                Err(HirArtifactError::DanglingIndex {
                    kind: "HirId",
                    index: 999,
                    ..
                })
            ),
            "side table reference was accepted"
        );
        rejected += 1;
    };
    let empty = ModuleSideTables::default();

    reject(&ModuleSideTables {
        discard_binding_exprs: &[dangling],
        ..empty
    });
    let nested = [generic_call(dangling)];
    reject(&ModuleSideTables {
        resolved_generic_calls: &nested,
        ..empty
    });
    let provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: DefId(USER_DEF_ID_BASE + 1),
            returned_borrow: crate::ReturnedBorrowWire::None,
            required_regions: vec![],
            last_uses: vec![LastUseWire {
                borrower: DefId(USER_DEF_ID_BASE + 2),
                site: dangling,
            }],
        }],
    };
    reject(&ModuleSideTables {
        capability_provenance: Some(&provenance),
        ..empty
    });
    for shape in [
        ShapeObligationTableWire {
            calls: vec![ShapeCallObligationsWire {
                call: dangling,
                relations: vec![],
            }],
            ..ShapeObligationTableWire::default()
        },
        ShapeObligationTableWire {
            call_size_bindings: vec![CallSizeBindingsWire {
                call: dangling,
                bindings: vec![],
            }],
            ..ShapeObligationTableWire::default()
        },
        ShapeObligationTableWire {
            stores: vec![ShapeStoreObligationsWire {
                initializer: dangling,
                relations: vec![],
            }],
            ..ShapeObligationTableWire::default()
        },
        ShapeObligationTableWire {
            proven_indexes: vec![dangling],
            ..ShapeObligationTableWire::default()
        },
    ] {
        reject(&ModuleSideTables {
            shape_obligations: Some(&shape),
            ..empty
        });
    }
    let kernels = KernelRequirementsWire {
        kernels: vec![KernelRequirementWire {
            def_id: DefId(USER_DEF_ID_BASE + 3),
            name: "kernel".to_owned(),
            target_reports: vec![],
            carried_intermediates: vec![dangling],
        }],
    };
    reject(&ModuleSideTables {
        kernel_requirements: Some(&kernels),
        ..empty
    });
    // A reference nested inside a shifted-view context, not just its key, is checked.
    for edge in [
        TensorEdgePolicyTableWire {
            calls: vec![TensorEdgePolicyCallWire {
                call: dangling,
                policy: ResolvedTensorEdgePolicyWire::Builtin(BuiltinTensorEdgePolicy::Wrap),
            }],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            shifted_expressions: vec![dangling],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            shifted_view_expressions: vec![(HirId(10), shift(dangling))],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            shifted_view_bindings: vec![(DefId(USER_DEF_ID_BASE + 4), shift(dangling))],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            limes_contexts: vec![(HirId(10), shift(dangling))],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            ordo_order: vec![OrdoOrderComparisonWire {
                lhs: dangling,
                rows: vec![],
            }],
            ..TensorEdgePolicyTableWire::default()
        },
        TensorEdgePolicyTableWire {
            word_routes: vec![route(dangling)],
            ..TensorEdgePolicyTableWire::default()
        },
    ] {
        reject(&ModuleSideTables {
            tensor_edge_policies: Some(&edge),
            ..empty
        });
    }
    assert_eq!(rejected, 15);
}
