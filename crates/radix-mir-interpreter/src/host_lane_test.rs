mod tests {
    use crate::host_lane::for_each_host_lane;

    #[test]
    fn host_lane_signed_bounds_and_order() {
        for (extent, expected) in [
            (i64::MIN, vec![]),
            (-1, vec![]),
            (0, vec![]),
            (1, vec![0]),
            (4, vec![0, 1, 2, 3]),
        ] {
            let mut visited = Vec::new();
            for_each_host_lane(extent, |lane| {
                visited.push(lane);
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(visited, expected, "extent {extent}");
        }
    }

    #[test]
    fn host_lane_stops_at_body_failure() {
        let mut visited = Vec::new();
        let result = for_each_host_lane(i64::MAX, |lane| {
            visited.push(lane);
            if lane == 2 {
                Err("body failed")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("body failed"));
        assert_eq!(visited, [0, 1, 2]);
    }
}

mod call_tests {
    use crate::{CallOutcome, Runner, Value, host::BufferHost};
    use radix_lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocal,
        MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
        MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
        MirValidationContext, MirValue, MirValueId, MirValueKind,
    };
    use radix_types::{Primitive, TypeTable};

    #[test]
    fn host_lane_prepared_call_uses_values_and_preserves_mutable_alias() {
        let types = TypeTable::new();
        let int = MirType::semantic(types.primitive(Primitive::Int));
        let span = Span::default();
        let place = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![],
        };
        let local = MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: int,
            mutable: true,
            span,
        };
        let function = |id, params, statements, result| MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params,
            locals: vec![local.clone()],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(result)),
                    span,
                },
                span,
            }],
            return_ty: int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let param = |mode| MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int,
            mode,
            span,
        };
        let assign = MirStatement {
            kind: MirStatementKind::Assign {
                place: place.clone(),
                value: MirValue {
                    id: MirValueId(0),
                    ty: int,
                    span,
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                },
            },
            span,
        };
        let program = MirProgram {
            functions: vec![
                function(0, vec![], vec![], MirOperand::Constant(MirConstant::Int(0))),
                function(
                    1,
                    vec![param(MirParamMode::Owned)],
                    vec![],
                    MirOperand::Place(place.clone()),
                ),
                function(
                    2,
                    vec![param(MirParamMode::MutRef)],
                    vec![assign],
                    MirOperand::Place(place.clone()),
                ),
            ],
        };
        let context = MirValidationContext::new(&types);
        let interner = Interner::new();
        let mut host = BufferHost::default();
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        runner.write_place(&place, Value::Int(3), span).unwrap();
        let args = [MirOperand::Place(place.clone())];
        let ordinary = runner
            .invoke_call(&MirCallee::Function(MirFunctionId(1)), &args, span)
            .unwrap();
        assert!(matches!(ordinary, CallOutcome::Ok(Value::Int(3))));
        let outcome = runner
            .invoke_call_with_values(
                &MirCallee::Function(MirFunctionId(1)),
                &args,
                Some(vec![Value::Int(11)]),
                span,
            )
            .unwrap();
        assert!(matches!(outcome, CallOutcome::Ok(Value::Int(11))));
        let outcome = runner
            .invoke_call_with_values(
                &MirCallee::Function(MirFunctionId(2)),
                &args,
                Some(vec![Value::Int(3)]),
                span,
            )
            .unwrap();
        assert!(matches!(outcome, CallOutcome::Ok(Value::Int(7))));
        assert_eq!(runner.read_place(&place, span).unwrap(), Value::Int(7));
        let error = runner.invoke_call_with_values(
            &MirCallee::Function(MirFunctionId(1)),
            &args,
            Some(vec![]),
            span,
        );
        assert!(error.is_err());
    }
}
