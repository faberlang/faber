#![cfg(feature = "private-tests")]
//! Kernel throw sites (gpu-reset design note).

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::{
    MirFaultKind, MirKernelReflection, MirKernelResourceKind as Kind, MirKernelSignature, MirTerminatorKind,
};

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "kernel-throw.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

const KERNEL: &str = r#"
@ kernel
@ public
fn k<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void ⇥ string {
    for from src at [i, j] thread lane let x {
        if x ≺ 0.0 {
            throw "negative lane"
        }
        dst[[i, j]] ← x * 2.0
    }
}

@ cli "kernel-throw"
@ operand signed rows
@ operand signed cols
main args args {
    let size R ← args.rows
    let size C ← args.cols
    mut tensor<f32, [R, C]> src ← tf32[R, C] {}
    mut tensor<f32, [R, C]> dst ← tf32[R, C] {}
    do all {
        k(src, mut dst)
    }
    catch err {
        print err
    }
}
"#;

/// The device-form kernel function, its signature and reflection.
fn lowered_kernel(source: &str) -> (radix_mir::MirFunction, MirKernelSignature, MirKernelReflection) {
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
        .expect("the program has a compute kernel")
        .clone();
    let validation = lowered.validated.validation();
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        validation,
        &lowered.interner,
    )
    .expect("the throwing lane kernel has an ABI signature");
    let mut reflection = MirKernelReflection::from_signature("k", &signature, validation).expect("reflects");
    reflection.apply_fault_sites(&function, validation);
    (function, signature, reflection)
}

#[test]
fn a_constant_throw_lowers_without_a_try_call_and_reflects_a_recoverable_site() {
    let (function, signature, reflection) = lowered_kernel(KERNEL);
    assert!(function.error_ty.is_some(), "the kernel declares its error channel");
    let terminators: Vec<&MirTerminatorKind> = function
        .blocks
        .iter()
        .map(|block| &block.terminator.kind)
        .collect();
    assert!(
        !terminators
            .iter()
            .any(|kind| matches!(kind, MirTerminatorKind::TryCall { .. })),
        "a throw in a kernel is never a try-call"
    );
    assert_eq!(
        terminators
            .iter()
            .filter(|kind| matches!(kind, MirTerminatorKind::ReturnError(_)))
            .count(),
        1
    );
    let sites: Vec<_> = reflection
        .fault_sites
        .iter()
        .map(|site| (site.id, site.kind, site.text.as_str()))
        .collect();
    assert_eq!(sites, [(0, MirFaultKind::Recoverable, "negative lane")]);
    let kinds: Vec<Kind> = signature.resources_by_binding().map(|r| r.kind).collect();
    assert_eq!(kinds.last(), Some(&Kind::FaultRecord { sites: 1 }), "{kinds:?}");
    assert!(
        !kinds
            .iter()
            .any(|kind| matches!(kind, Kind::TensorElementCount { .. })),
        "a throw needs no element count: {kinds:?}"
    );
}

#[test]
fn throw_sites_follow_the_index_sites_in_block_order() {
    let source = KERNEL
        .replace(
            "tensor<f32, [H, W]> src, mut",
            "tensor<f32, [H, W]> src, tensor<f32, [H, W]> other, mut",
        )
        .replace(
            "dst[[i, j]] ← x * 2.0",
            "if x ≻ 100.0 {\n            throw \"too large\"\n        }\n        dst[[i, j]] ← x * other[[i, j + 1]]",
        )
        .replace("k(src, mut dst)", "k(src, other, mut dst)")
        .replace(
            "mut tensor<f32, [R, C]> dst ←",
            "mut tensor<f32, [R, C]> other ← tf32[R, C] {}\n    mut tensor<f32, [R, C]> dst ←",
        );
    let (_, signature, reflection) = lowered_kernel(&source);
    let sites: Vec<_> = reflection
        .fault_sites
        .iter()
        .map(|site| (site.id, site.kind, site.text.as_str()))
        .collect();
    assert_eq!(
        sites,
        [
            (0, MirFaultKind::Fatal, radix_mir::INDEX_FAULT_TEXT),
            (1, MirFaultKind::Recoverable, "negative lane"),
            (2, MirFaultKind::Recoverable, "too large"),
        ]
    );
    let record = signature.resources_by_binding().last().map(|r| r.kind);
    assert_eq!(record, Some(Kind::FaultRecord { sites: 3 }));
}

#[test]
fn a_text_channel_kernel_that_never_throws_carries_no_fault_record() {
    let source = KERNEL.replace("if x ≺ 0.0 {\n            throw \"negative lane\"\n        }\n", "");
    let (_, signature, reflection) = lowered_kernel(&source);
    assert!(reflection.fault_sites.is_empty());
    assert!(
        signature
            .resources_by_binding()
            .all(|resource| !matches!(resource.kind, Kind::FaultRecord { .. }))
    );
}

/// A one-lane kernel (`scale`) that calls a throwing kernel (`guard`).
const INLINED: &str = r#"
@ kernel
fn guard(f32 v) → f32 ⇥ string {
    if v + 2.5 ≺ 0.0 {
        throw "very negative lane"
    }
    if v ≺ 0.0 {
        throw "negative lane"
    }
    return v * 2.0
}

@ kernel
@ public
fn scale(tensor<f32, [8]> src, mut tensor<f32, [8]> dst) → void ⇥ string {
    for from src at [k] {
        dst[k] ← guard(src[k])
    }
}

@ cli "kernel-throw-inline"
main args args {
    mut tensor<f32, [8]> src ← tf32[8] {}
    mut tensor<f32, [8]> dst ← tf32[8] {}
    do all {
        scale(src, mut dst)
    }
    catch err {
        print err
    }
}
"#;

// Regression provenance, verified by running this module's kernel_throw_test at
// each revision: both original cases below started failing (empty callee sites;
// only the caller's own throw remained) at 2453f752df, which taught MIR lowering
// to strip prelaunch-checked expressions out of the device kernel body, and they
// pass again once lowering keeps those checks in the device body.
#[test]
fn an_inlined_throwing_kernel_adds_its_throws_as_caller_sites() {
    let (function, signature, reflection) = lowered_kernel(INLINED);
    assert!(
        !function
            .blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. })),
        "the failable call is composed away"
    );
    let sites: Vec<_> = reflection
        .fault_sites
        .iter()
        .map(|site| (site.id, site.kind, site.text.as_str()))
        .collect();
    assert_eq!(
        sites,
        [
            (0, MirFaultKind::Recoverable, "very negative lane"),
            (1, MirFaultKind::Recoverable, "negative lane"),
        ]
    );
    let record = signature.resources_by_binding().last().map(|r| r.kind);
    assert_eq!(record, Some(Kind::FaultRecord { sites: 2 }));
}

#[test]
fn the_callers_own_throw_precedes_the_appended_callee_blocks_in_block_order() {
    let source = INLINED.replace(
        "        dst[k] ← guard(src[k])\n",
        "        dst[k] ← guard(src[k])\n        if dst[k] ≻ 100.0 {\n            throw \"too large\"\n        }\n",
    );
    let (_, _, reflection) = lowered_kernel(&source);
    let texts: Vec<_> = reflection
        .fault_sites
        .iter()
        .map(|site| site.text.as_str())
        .collect();
    // The composed callee blocks are appended after the caller's own blocks.
    assert_eq!(texts, ["too large", "very negative lane", "negative lane"]);
}

#[test]
fn original_inline_fixtures_select_scale_and_reflect_its_sites() {
    let with_caller_throw = INLINED.replace(
        "        dst[k] ← guard(src[k])\n",
        "        dst[k] ← guard(src[k])\n        if dst[k] ≻ 100.0 {\n            throw \"too large\"\n        }\n",
    );
    for (source, expected) in [
        (INLINED, vec!["very negative lane", "negative lane"]),
        (
            with_caller_throw.as_str(),
            vec!["too large", "very negative lane", "negative lane"],
        ),
    ] {
        let unit = analyze(source);
        let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .expect("device lowering validates");
        let functions = &lowered.validated.program().functions;
        let first = functions
            .iter()
            .find(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
            .expect("compute kernel");
        let scale = functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "scale")
            })
            .expect("scale lowers");
        assert!(std::ptr::eq(first, scale), "first compute function must be scale");
        assert!(
            !scale
                .blocks
                .iter()
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. }))
        );
        let validation = lowered.validated.validation();
        let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            scale,
            validation,
            &lowered.interner,
        )
        .expect("scale has an ABI signature");
        let mut reflection = MirKernelReflection::from_signature("scale", &signature, validation).expect("reflects");
        reflection.apply_fault_sites(scale, validation);
        let sites: Vec<_> = reflection
            .fault_sites
            .iter()
            .map(|site| (site.id, site.kind, site.text.as_str()))
            .collect();
        let expected_sites: Vec<_> = expected
            .iter()
            .enumerate()
            .map(|(id, text)| (id as u32, MirFaultKind::Recoverable, *text))
            .collect();
        assert_eq!(sites, expected_sites);
        assert_eq!(
            signature
                .resources_by_binding()
                .last()
                .map(|resource| resource.kind),
            Some(Kind::FaultRecord { sites: expected.len() as u32 })
        );
    }
}

/// The corpus lane spelling: a failable helper called from inside a
/// `thread lane` body, so its throws compose into the caller's lane region.
const INLINED_LANE: &str = r#"
@ kernel
fn guard(f32 v) → f32 ⇥ string {
    if v + 2.5 ≺ 0.0 {
        throw "very negative lane"
    }
    if v ≺ 0.0 {
        throw "negative lane"
    }
    return v * 2.0
}

@ kernel
@ public
fn scale(tensor<f32, [8]> src, mut tensor<f32, [8]> dst) → void ⇥ string {
    for from src at [k] thread lane let v {
        dst[k] ← guard(v)
    }
}

@ cli "kernel-throw-inline-lane"
main args args {
    mut tensor<f32, [8]> src ← tf32[8] {}
    mut tensor<f32, [8]> dst ← tf32[8] {}
    do all {
        scale(src, mut dst)
    }
    catch err {
        print err
    }
}
"#;

#[test]
fn an_inlined_lane_helper_keeps_its_throw_sites_beside_its_prelaunch_companion() {
    let unit = analyze(INLINED_LANE);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let functions = &lowered.validated.program().functions;
    let error_sites = |function: &radix_mir::MirFunction| {
        function
            .blocks
            .iter()
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
            .count()
    };
    let caller = functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == "scale")
        })
        .expect("scale lowers");
    assert_eq!(
        error_sites(caller),
        2,
        "the caller's composed lane region keeps both inlined sites: {caller:#?}"
    );

    let companions: Vec<_> = functions
        .iter()
        .filter(|function| function.source.is_none() && function.error_ty.is_some())
        .collect();
    assert_eq!(companions.len(), 1, "one prelaunch companion survives: {companions:#?}");
    assert_eq!(
        error_sites(companions[0]),
        2,
        "the companion still evaluates both checks: {companions:#?}"
    );
}

/// The single-site corpus spelling: one data-dependent throw (`v ≻ 40.0`) in
/// the inlined helper, so the caller's lane region gains exactly one site.
const INLINED_LANE_SINGLE: &str = r#"
@ kernel
fn guard(f32 v) → f32 ⇥ string {
    if v ≻ 40.0 {
        throw "large lane"
    }

    return v * 2.0
}

@ kernel
@ public
fn scale(tensor<f32, [32]> src, mut tensor<f32, [32]> dst) → void ⇥ string {
    for from src at [k] thread lane let v {
        dst[[k]] ← guard(v)
    }
}

main {
    mut tensor<f32, [32]> src ← tf32[32] {}
    mut tensor<f32, [32]> dst ← tf32[32] {}
    do all {
        scale(src, mut dst)
    }
    catch err {
        print err
    }
}
"#;

/// The caller keeps the inlined single throw (not just its prelaunch companion),
/// so the lane launch reports `large lane` instead of exiting 0 with no fault.
#[test]
fn an_inlined_single_site_lane_helper_keeps_its_throw_and_prelaunch_companion() {
    let unit = analyze(INLINED_LANE_SINGLE);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let functions = &lowered.validated.program().functions;
    let error_sites = |function: &radix_mir::MirFunction| {
        function
            .blocks
            .iter()
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
            .count()
    };
    let caller = functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == "scale")
        })
        .expect("scale lowers");
    assert_eq!(
        error_sites(caller),
        1,
        "the caller's composed lane region keeps the single inlined site: {caller:#?}"
    );

    let companions: Vec<_> = functions
        .iter()
        .filter(|function| function.source.is_none() && function.error_ty.is_some())
        .collect();
    assert_eq!(companions.len(), 1, "one prelaunch companion survives: {companions:#?}");
    assert_eq!(
        error_sites(companions[0]),
        1,
        "the companion still evaluates the check: {companions:#?}"
    );

    let validation = lowered.validated.validation();
    let signature =
        MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(caller, validation, &lowered.interner)
            .expect("the throwing lane kernel has an ABI signature");
    let mut reflection = MirKernelReflection::from_signature("scale", &signature, validation).expect("reflects");
    reflection.apply_fault_sites(caller, validation);
    let sites: Vec<_> = reflection
        .fault_sites
        .iter()
        .map(|site| (site.kind, site.text.as_str()))
        .collect();
    assert_eq!(sites, [(MirFaultKind::Recoverable, "large lane")]);
}

#[test]
fn attention_ordinary_source_fused_and_refusals() {
    use radix_mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind};
    let source = |policy: &str, scale: &str, kshape: &str| {
        format!(
            r#"
@ public
kernel attend(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [{kshape}]> k, tensor<f32, [{kshape}]> v, f32 scale) → tensor<f32, [4, 32]> {{
    return q.attention{policy}(k, v, {scale})
}}
"#
        )
    };
    let analysis = analyze(&source("<via causal>", "0.5", "2, 4, 8"));
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("causal lowers");
    let call = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.statements)
        .find_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("fused call");
    let function = lowered.validated.program().functions.iter().find(|f| f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)))).unwrap();
    let validation = lowered.validated.validation();
    let contract = radix_mir::abi::collection_op_contract(function, validation)
        .expect("contract")
        .expect("attention contract");
    let signature = radix_kir_lower::device_program_plans::contract_shape_signature(function, &contract, validation)
        .expect("signature");
    let plan = radix_kir_lower::device_program_plans::kernel_plan_for_function(function, &signature, validation)
        .expect("plan")
        .expect("attention plan");
    assert!(matches!(plan, radix_kir_lower::CollectionKernelPlan::BatchedAttention(_)));
    let emission = radix_kir_lower::KernelEmission { function: function.clone(), signature, types: None };
    let operands = radix_kir_lower::attention_operands::attention_operands(&emission, &plan)
        .unwrap_or_else(|e| panic!("fused operands: {e:?}; {:#?}", emission.function));
    assert_eq!(operands.scale, radix_kir_lower::attention_operands::ScaleOperand::Literal(0.5));
    let mut wrong_return = emission.clone();
    wrong_return.function.blocks[0].terminator.kind =
        radix_mir::MirTerminatorKind::Return(Some(radix_mir::MirOperand::Constant(radix_mir::MirConstant::Unit)));
    assert!(radix_kir_lower::attention_operands::attention_operands(&wrong_return, &plan).is_err());
    assert_eq!(call.args.len(), 10);
    for (operand, n) in call.args[4..].iter().zip([5, 2, 2, 4, 8, 32]) {
        assert!(matches!(operand, MirOperand::Constant(MirConstant::Int(v)) if *v == n));
    }
    let runtime = analyze(&source("<via causal>", "scale", "2, 4, 8"));
    lower_analyzed_unit(runtime.application_view(), MirLoweringOptions::default()).expect("runtime scale lowers");
    for (policy, scale, shape, issue) in [
        ("", "0.5", "2, 4, 8", "attention_policy_full_unsupported"),
        ("<via full>", "0.5", "2, 4, 8", "attention_policy_full_unsupported"),
        ("<via causal>", "0.5", "2, 3, 8", "attention_shape_unsupported"),
    ] {
        let analysis = analyze(&source(policy, scale, shape));
        let errors = match lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()) {
            Ok(_) => panic!("expected {issue}"),
            Err(errors) => errors,
        };
        assert!(errors.iter().any(|e| e.issue == issue), "{errors:?}");
    }
}

#[test]
fn attention_ordinary_forwarded_policy_matches_direct() {
    for policy in ["causal", "full"] {
        let source = format!(
            r#"
fn attend<via Mask ∈ [full, causal]>(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {{
    return q.attention<via Mask>(k, v, 0.5)
}}
fn relay<via Outer ∈ [full, causal]>(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {{
    return attend<via Outer>(q, k, v)
}}
main {{
    let tensor<f32, [2, 2, 4, 8]> q ← tf32[2, 2, 4, 8] {{}}
    let tensor<f32, [2, 4, 8]> k ← tf32[2, 4, 8] {{}}
    let tensor<f32, [2, 4, 8]> v ← tf32[2, 4, 8] {{}}
    let tensor<f32, [4, 32]> result ← relay<via {policy}>(q, k, v)
}}
"#
        );
        let unit = analyze(&source);
        let result = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default());
        if policy == "full" {
            let errors = match result {
                Ok(_) => panic!("full must refuse"),
                Err(e) => e,
            };
            assert!(
                errors
                    .iter()
                    .any(|e| e.issue == "attention_policy_full_unsupported"),
                "{errors:?}"
            );
        } else {
            let lowered = result.unwrap_or_else(|e| panic!("causal must lower: {e:?}"));
            assert!(lowered.validated.program().functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorBatchedAttention))));
        }
    }
}

#[test]
fn attention_source_corpus_kir_matches_independent_causal_gqa() {
    use radix_kir::{Determinism, KernelTier, ScalarType, Target};
    use radix_kir_oracle::{Buffer, Memory, run};
    let file = include_str!("../../../../corpus/device/attention-source/src/main.fab");
    let source = file
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("source lowers");
    let f = lowered.validated.program().functions.iter().find(|f| f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorBatchedAttention)))).unwrap();
    let validation = lowered.validated.validation();
    let contract = radix_mir::abi::collection_op_contract(f, validation)
        .unwrap()
        .unwrap();
    let signature = radix_kir_lower::device_program_plans::contract_shape_signature(f, &contract, validation).unwrap();
    let plan = radix_kir_lower::device_program_plans::kernel_plan_for_function(f, &signature, validation)
        .unwrap()
        .unwrap();
    assert!(matches!(plan, radix_kir_lower::CollectionKernelPlan::BatchedAttention(_)));
    let emission = radix_kir_lower::KernelEmission { function: f.clone(), signature, types: None };
    let operands = radix_kir_lower::attention_operands::attention_operands(&emission, &plan).unwrap();
    let elems = emission
        .signature
        .resources()
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|r| (r.binding, ScalarType::F32))
        .collect();
    let kernels = radix_kir_lower::attention_operands::lower_attention_kernel(
        "attend",
        &plan,
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(kernels.len(), 1);
    let data = |n: usize, m: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * m % 19) as f32 - 9.0) * 0.0625)
            .collect()
    };
    let q = data(128, 7);
    let k = data(64, 11);
    let v = data(64, 13);
    let name = radix_kir_lower::recipes::buffer_name;
    let mut memory = Memory::new()
        .with_buffer(&name(operands.q), Buffer::from_f32(&q))
        .with_buffer(&name(operands.k), Buffer::from_f32(&k))
        .with_buffer(&name(operands.v), Buffer::from_f32(&v))
        .with_buffer(&name(operands.out), Buffer::zeroed(ScalarType::F32, 128));
    run(&kernels[0], &mut memory).expect("execute emitted KIR");
    let actual = memory.buffer(&name(operands.out)).unwrap().f32s();
    assert_eq!(actual.len(), 128);
    for row in 0..4 {
        for head in 0..4 {
            let group = head / 2;
            let scores: Vec<f64> = (0..=row)
                .map(|token| {
                    (0..8)
                        .map(|d| f64::from(q[(head * 4 + row) * 8 + d]) * f64::from(k[(group * 4 + token) * 8 + d]))
                        .sum::<f64>()
                        * 0.5
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..8 {
                let expected = (0..=row)
                    .map(|t| weights[t] * f64::from(v[(group * 4 + t) * 8 + d]))
                    .sum::<f64>()
                    / total;
                let got = f64::from(actual[row * 32 + head * 8 + d]);
                assert!(
                    got.is_finite() && (got - expected).abs() < 1e-5,
                    "row {row} head {head} d {d}: {got} != {expected}"
                );
            }
        }
    }
}
