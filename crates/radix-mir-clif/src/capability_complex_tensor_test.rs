use super::*;

#[test]
fn host_complex_tensor_admission_requires_the_device_bridge() {
    for width in [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        let mut types = TypeTable::new();
        let component = types.sized_numeric(Primitive::Float, width);
        let element = types.complex(component);
        let extent = types.intern_index(radix_types::IndexExpr::Literal(3));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let route = crate::capability::DeviceRoute::default();
        let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(verdict.is_capable(), "{width:?}: {verdict:?}");
        assert_eq!(
            classify_with_types(&program, &types).gaps()[0].shape(),
            "device value (tensor): conversion requires the device bridge"
        );
    }
}
