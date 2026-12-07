//! A whole-tensor runtime `Convert` with distinct element types converts every
//! cell through the scalar `↦` row: an integer source is not shared as storage,
//! and a failing cell propagates the scalar failure.
mod integer_source {
    use crate::host::BufferHost;
    use crate::value::{TensorValue, Value};
    use crate::{MirBlockId, Runner};
    use radix_lexer::{Interner, Span};
    use radix_mir::{
        MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic,
        MirOperand, MirProgram, MirRuntimeCall, MirType, MirValidationContext, MirValueId,
    };
    use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};
    use std::cell::RefCell;
    use std::rc::Rc;

    fn function() -> MirFunction {
        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![],
            return_ty: MirType::semantic(TypeId(0)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }
    }

    /// `tensor<element, [dims]>` with literal dims.
    fn tensor_type(types: &mut TypeTable, element: Type, dims: &[u64]) -> MirType {
        let element = types.intern(element);
        let dims = dims
            .iter()
            .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.tensor_with_shape(element, shape))
    }

    /// Run one whole-tensor conversion over `values` at shape `[3]` and return
    /// the resulting cells, or the runner failure.
    fn convert_cells(
        source_element: Type,
        target_element: Type,
        values: Vec<Value>,
    ) -> Result<Vec<Value>, String> {
        convert_with_policy(source_element, target_element, values, None, None)
    }

    fn convert_with_policy(
        source_element: Type,
        target_element: Type,
        values: Vec<Value>,
        policy: Option<&str>,
        default: Option<i64>,
    ) -> Result<Vec<Value>, String> {
        let mut types = TypeTable::new();
        let source = tensor_type(&mut types, source_element, &[3]);
        let target = tensor_type(&mut types, target_element, &[3]);
        let mut host = BufferHost::default();
        let mut interner = Interner::new();
        let params = policy
            .map(|word| interner.intern(word))
            .into_iter()
            .collect();
        let context = MirValidationContext::new(&types);
        let mut program = MirProgram::new();
        program.functions.push(function());
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(program.functions[0].id, MirBlockId(0));
        runner.frames.last_mut().unwrap().values.insert(
            MirValueId(0),
            Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
                values,
                vec![3],
            )))),
        );
        let result = runner.eval_runtime_call(
            &MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Shaped,
                    source_ty: source,
                    target_ty: target,
                    params,
                    recovery: default.map(|n| MirOperand::Constant(MirConstant::Int(n))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Value(MirValueId(0))],
                return_ty: target,
            },
            Span::default(),
        );
        match result {
            Ok(Value::Tensor(tensor)) => {
                assert_eq!(tensor.borrow().shape.clone(), vec![3]);
                Ok(runner
                    .tensor_logical_values(&tensor, Span::default())
                    .expect("cells"))
            }
            Ok(other) => panic!("expected a tensor, got {other:?}"),
            Err(error) => Err(format!("{error:?}")),
        }
    }

    #[test]
    fn integer_cells_widen_to_float_instead_of_sharing_storage() {
        let cells = convert_cells(
            Type::Primitive(Primitive::Int),
            Type::Primitive(Primitive::Float),
            vec![Value::Int(1), Value::Int(-2), Value::Int(3)],
        )
        .expect("integer cells widen");
        assert_eq!(
            cells,
            vec![Value::Float(1.0), Value::Float(-2.0), Value::Float(3.0)]
        );
    }

    #[test]
    fn integer_cells_narrow_through_the_scalar_word_row() {
        let cells = convert_cells(
            Type::Primitive(Primitive::Int),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I8),
            vec![Value::Int(7), Value::Int(-1), Value::Int(3)],
        )
        .expect("small integer cells narrow");
        assert_eq!(cells, vec![Value::Int(7), Value::Int(-1), Value::Int(3)]);
    }

    #[test]
    fn float_cells_truncate_like_the_scalar_row() {
        let cells = convert_cells(
            Type::Primitive(Primitive::Float),
            Type::Primitive(Primitive::Int),
            vec![Value::Float(1.5), Value::Float(-2.5), Value::Float(3.5)],
        )
        .expect("float cells truncate toward zero");
        assert_eq!(cells, vec![Value::Int(1), Value::Int(-2), Value::Int(3)]);
    }

    #[test]
    fn per_cell_policy_and_default_keep_successful_neighbors() {
        let cells = convert_with_policy(
            Type::Primitive(Primitive::Float),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I8),
            vec![Value::Float(1.25), Value::Float(300.0), Value::Float(-2.5)],
            Some("ceil"),
            Some(7),
        )
        .expect("only the failing cell takes recovery");
        assert_eq!(cells, vec![Value::Int(2), Value::Int(7), Value::Int(-2)]);
    }

    #[test]
    fn out_of_range_narrowing_fails_like_the_scalar_row() {
        let result = convert_cells(
            Type::Primitive(Primitive::Int),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I8),
            vec![Value::Int(7), Value::Int(300), Value::Int(3)],
        );
        match result {
            Err(error) => assert!(!error.is_empty(), "{error}"),
            Ok(cells) => panic!("300 does not fit i8; got {cells:?}"),
        }
    }
}
