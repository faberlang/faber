#![cfg(feature = "private-tests")]
//! Shaped conversions through the source-to-KIR and source-to-AD pipelines.

use crate::driver::{AnalyzeRequest, Config, DeviceMode, Session, analyze_source};
use radix_kir::{Determinism, Expr, Param, ScalarType, Target};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};

#[test]
fn shaped_conversion_fuses_with_lane_consumer_and_materializes_at_return() {
    let fixture = include_str!("../../../../corpus/behavior/shaped-conversio/lane-fusion/main.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(pack),
    );
    let mut analysis = analyze_source(&session, "lane_fusion.fab", source, AnalyzeRequest::default()).unwrap();
    let lowered = crate::driver::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("shaped kernel MIR: {}", error.message));
    let (program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    let mut seen = 0;
    for (unit, emission) in program.kernels.iter().zip(emissions) {
        let name = lowered
            .interner
            .resolve(emission.function.name.expect("authored kernel"));
        let expected_buffers = match name {
            "combine" => 3,
            "widen" => 2,
            _ => continue,
        };
        seen += 1;
        let target = Target::cranelift();
        let classes = radix_kir_lower::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            unit,
            &emission,
            &target,
            Determinism::Bounded,
        )
        .unwrap();
        let [class] = classes.as_slice() else {
            panic!("one static kernel class: {classes:?}")
        };
        let [stage] = class.stages.as_slice() else {
            panic!("cast must not launch separately: {class:?}")
        };
        assert!(class.scratch.is_empty(), "no widened intermediate buffer");
        radix_kir::validate::validate(class, &target).unwrap();
        let kernel = stage.kernel().unwrap();
        assert_eq!(
            kernel
                .params
                .iter()
                .filter(|p| matches!(p, Param::Buffer { .. }))
                .count(),
            expected_buffers
        );
        let mut cast = false;
        radix_kir::for_each_expr_in_block(&kernel.body, &mut |expr| {
            cast |= matches!(expr, Expr::Convert { to: ScalarType::F64, .. });
        });
        assert!(cast, "float widening must take place in the kernel: {kernel:?}");
    }
    assert_eq!(seen, 2);
}

#[test]
fn shaped_conversion_vjp_casts_the_upstream_to_the_source_element_and_axes() {
    use crate::air::{AirExpr, AirNameAllocator, AirTensorOp};
    use radix_mir::{MirConversionFlavor, MirIntrinsic, MirStatementKind};
    use radix_types::{NumericWidth, Primitive, Type};

    let source = r#"
@ radix lane "air"
functio widen(tensor<f32, [2, 3]> src) → tensor<f64, [2, 3]> {
    redde src ↠ f64
}
"#;
    let pack = crate::locale::latin_locale_pack();
    let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = crate::semantic::PassConfig::for_target(crate::codegen::Target::MirClif);
    config.locale_pack = Some(pack);
    let analyzed = crate::semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analyzed.success(), "{:?}", analyzed.diagnostics);
    let mut types = analyzed.types;
    let mut air =
        crate::air::lower_program(analyzed.hir.as_ref().unwrap(), &analyzed.radix_lanes, &parsed.interner, &types)
            .unwrap();
    let primal = &air.functions[0];
    let source_ty = primal.params[0].ty;
    let result_ty = primal.return_ty;
    types.tuple(vec![source_ty]);
    let name = parsed.interner.intern("widen_backward");
    let mut backward = crate::air::reverse_ad::transform_reverse_ad(
        primal,
        &mut AirNameAllocator::new(),
        &types,
        &Default::default(),
        radix_hir::DefId(u32::MAX - 1),
        name,
        &Default::default(),
    )
    .expect("cast has a VJP");
    let upstream = backward.params.last().unwrap();
    assert_eq!(upstream.ty, result_ty);
    let cast = backward.body.bindings.iter().find(|binding| {
        matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::Cast, args } if args == &[upstream.value])
    }).expect("VJP reads and casts the upstream cotangent");
    assert_eq!(cast.ty, source_ty);
    let Type::Tensor(elem, shape) = *types.get(cast.ty) else {
        panic!("gradient is a tensor");
    };
    assert_eq!(*types.get(elem), Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    assert_eq!(radix_types::i64s_from_literal_index(shape, &types), Some(vec![2, 3]));
    backward.id = crate::air::AirFunctionId(1);
    air.functions.push(backward);
    let mir = radix_air_bridge::to_mir_program(
        &air,
        &radix_air_bridge::AirToMirContext::with_interner_and_types(&parsed.interner, &types),
    )
    .unwrap();
    radix_mir::validate_program(&mir, &radix_mir::MirValidationContext::new(&types)).unwrap();
    assert!(mir.functions[1].blocks.iter().flat_map(|b| &b.statements).any(|stmt| {
        matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
            if matches!(&call.intrinsic, MirIntrinsic::Convert(c)
                if c.flavor == MirConversionFlavor::Shaped && c.target_ty.semantic_id() == source_ty && c.source_ty.semantic_id() == result_ty))
    }));
}
