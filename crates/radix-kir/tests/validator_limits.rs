//! Validator hardening: programs a printer or the oracle cannot handle are
//! refused by name instead of reaching them.

use crate::common::*;
use radix_kir::build::expr;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{AtomicOp, CompareOp, MemoryOrder, Scope, StorePolicy};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, admit};
use radix_kir::program::{KernelDomain, PrivateArray, SharedArray};
use radix_kir::types::Field;
use radix_kir::validate::{ValidationError, validate};
use radix_kir::{
    Expr, KernelTier, Launch, OwnedWrite, Param, Program, Record, ScalarType, ScratchInit, Size,
    StageSpan, Stmt, Target, TargetKind, Type, WriteTarget,
};

fn metal() -> Target {
    Target::metal()
}

fn errors_of(program: &Program, target: &Target) -> Vec<ValidationError> {
    validate(program, target).expect_err("expected a refusal")
}

fn accepts(program: &Program, target: &Target) {
    validate(program, target).unwrap_or_else(|errors| panic!("expected valid: {errors:#?}"));
}

fn type_error(errors: &[ValidationError], needle: &str) -> bool {
    errors.iter().any(|error| {
        matches!(error, ValidationError::TypeChecking { reason, context, .. }
            if reason.contains(needle) || context.contains(needle))
    })
}

fn window_first() -> Expr {
    Expr::Extract {
        vector: Box::new(Expr::RangeOf("window".into())),
        lane: 0,
    }
}

fn window_param() -> Param {
    Param::Range {
        name: "window".into(),
    }
}

// ---- stage span (checks on the split statement) -------------------------------

fn split_program(
    body: Vec<Stmt>,
    scratch: bool,
    owned: Vec<OwnedWrite>,
    domain: KernelDomain,
) -> Program {
    let mut params = io_params();
    params.push(window_param());
    let mut kernel = KernelBuilder::new("k");
    for param in params {
        kernel.param(param);
    }
    if domain == KernelDomain::Lane {
        kernel.lane_domain();
    }
    for stmt in body {
        kernel.push(stmt);
    }
    let mut builder = ProgramBuilder::new("t", &metal(), KernelTier::Default);
    if scratch {
        builder.scratch("acc", ScalarType::U32, Size::lit(1), ScratchInit::Zero);
    }
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(8)));
    builder.span(StageSpan::SplitWorkgroups {
        range: "window".into(),
        workgroups_per_unit: 1,
        owned,
        reads: Vec::new(),
    });
    builder.build()
}

fn owned_out() -> OwnedWrite {
    OwnedWrite {
        target: WriteTarget::Buffer("out".into()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(4),
        total_bytes: Size::lit(32),
    }
}

fn unit_store() -> Stmt {
    store_f32("out", add(window_first(), group_x()), Expr::f32(1.0))
}

fn span_error(errors: &[ValidationError], needle: &str) -> bool {
    errors.iter().any(
        |error| matches!(error, ValidationError::StageSpan { reason, .. } if reason.contains(needle)),
    )
}

#[test]
fn an_atomic_into_unowned_scratch_in_a_split_stage_is_refused() {
    let atomic = Stmt::Atomic {
        op: AtomicOp::Add,
        target: expr::scratch_at("acc", lit(0)),
        value: Expr::u32(1),
        expected: None,
        scope: Scope::Device,
        order: MemoryOrder::Relaxed,
        result: None,
    };
    let program = split_program(
        vec![unit_store(), atomic],
        true,
        vec![owned_out()],
        KernelDomain::Cooperative,
    );
    let errors = errors_of(&program, &metal());
    assert!(
        span_error(&errors, "is stored to but is not an owned write"),
        "{errors:#?}"
    );
}

#[test]
fn a_span_with_a_bad_size_tree_is_refused() {
    let broken = Size::lit(1).div_ceil(Size::lit(0));
    for owned in [
        OwnedWrite {
            bytes_per_unit: broken.clone(),
            ..owned_out()
        },
        OwnedWrite {
            total_bytes: broken.clone(),
            ..owned_out()
        },
        OwnedWrite {
            total_bytes: Size::extent("missing", 0),
            ..owned_out()
        },
    ] {
        let program = split_program(
            vec![unit_store()],
            false,
            vec![owned],
            KernelDomain::Cooperative,
        );
        let errors = errors_of(&program, &metal());
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::Size { .. } | ValidationError::UnknownName { .. }
            )),
            "{errors:#?}"
        );
    }
    let mut program = split_program(
        vec![unit_store()],
        false,
        vec![owned_out()],
        KernelDomain::Cooperative,
    );
    program.stages[0].span = StageSpan::SplitLanes {
        range: "window".into(),
        lanes: broken,
        owned: vec![owned_out()],
        reads: Vec::new(),
    };
    let errors = errors_of(&program, &metal());
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::Size { .. })),
        "{errors:#?}"
    );
}

#[test]
fn a_huge_lane_stripe_is_refused_without_overflowing() {
    // The stripe is 2^62 elements of four bytes: 2^64 bytes per lane.
    let stripe = Expr::Const(radix_kir::ir::Constant::Int {
        ty: ScalarType::U64,
        value: 1 << 62,
    });
    let index = expr::mul(add(window_first(), global()), stripe);
    let owned = OwnedWrite {
        target: WriteTarget::Buffer("out".into()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(4),
        total_bytes: Size::lit(32),
    };
    let mut program = split_program(
        vec![store_f32("out", index, Expr::f32(1.0))],
        false,
        vec![owned.clone()],
        KernelDomain::Lane,
    );
    program.stages[0].span = StageSpan::SplitLanes {
        range: "window".into(),
        lanes: Size::lit(8),
        owned: vec![owned],
        reads: Vec::new(),
    };
    let errors = errors_of(&program, &metal());
    assert!(span_error(&errors, "bytes per lane"), "{errors:#?}");
}

fn global() -> Expr {
    add(
        expr::mul(group_x(), expr::group_size(radix_kir::ir::Axis::X)),
        thread_x(),
    )
}

// ---- capability: a bitcast to f64 needs f64 ----------------------------------

#[test]
fn a_bitcast_to_f64_needs_float64() {
    let t = metal();
    let body = vec![Stmt::Let {
        var: v(0),
        value: expr::bitcast(expr::load(expr::buffer_at("bits", lit(0))), ScalarType::F64),
    }];
    let params = vec![
        Param::buffer("bits", ScalarType::U64, Access::Read),
        Param::buffer("out", ScalarType::F32, Access::Write),
    ];
    let program = program(&t, params, body);
    let errors = errors_of(&program, &t);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::Unsupported { .. })),
        "{errors:#?}"
    );
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .any(|need| need.feature == radix_kir::Feature::Float64)
    );
}

// ---- scoping: initialization, steps, duplicate names ---------------------------

fn var_body(statements: Vec<Stmt>) -> Vec<Stmt> {
    let mut body = vec![Stmt::Var {
        var: v(0),
        ty: Type::Scalar(ScalarType::F32),
    }];
    body.extend(statements);
    body.push(store_f32("out", lit(0), var(0)));
    body
}

fn assign(value: f64) -> Stmt {
    Stmt::Assign {
        var: v(0),
        value: Expr::f32(value),
    }
}

fn uninitialized(errors: &[ValidationError]) -> bool {
    errors
        .iter()
        .any(|e| matches!(e, ValidationError::UninitializedVariable { .. }))
}

#[test]
fn reading_a_local_before_every_path_assigns_it_is_refused() {
    let t = metal();
    let program_of = |body| program(&t, io_params(), body);
    assert!(uninitialized(&errors_of(&program_of(var_body(vec![])), &t)));
    // Assigned on one branch only.
    let one_branch = Stmt::If {
        cond: lt(thread_x(), lit(4)),
        then_block: vec![assign(1.0)],
        else_block: vec![],
    };
    assert!(uninitialized(&errors_of(
        &program_of(var_body(vec![one_branch])),
        &t
    )));
    // Assigned only inside a counted loop, which may run zero times.
    let in_loop = Stmt::For {
        var: v(1),
        from: lit(0),
        to: Expr::ScalarOf("n".into()),
        step: Size::lit(1),
        law: None,
        body: vec![assign(1.0)],
    };
    let mut params = io_params();
    params.push(Param::Scalar {
        name: "n".into(),
        ty: Type::Scalar(ScalarType::U32),
    });
    let loop_program = program(&t, params, var_body(vec![in_loop]));
    assert!(uninitialized(&errors_of(&loop_program, &t)));
}

#[test]
fn a_local_assigned_on_every_path_is_accepted() {
    let t = metal();
    let program_of = |body| program(&t, io_params(), body);
    accepts(&program_of(var_body(vec![assign(1.0)])), &t);
    let both = Stmt::If {
        cond: lt(thread_x(), lit(4)),
        then_block: vec![assign(1.0)],
        else_block: vec![assign(2.0)],
    };
    accepts(&program_of(var_body(vec![both])), &t);
    // An uncounted loop is left only by `Break`: what it assigns before the
    // break is assigned after it.
    let retry = Stmt::Loop {
        body: vec![assign(1.0), Stmt::Break],
    };
    accepts(&program_of(var_body(vec![retry])), &t);
    // A branch that returns does not need to assign.
    let early = Stmt::If {
        cond: lt(thread_x(), lit(4)),
        then_block: vec![Stmt::Return],
        else_block: vec![assign(2.0)],
    };
    accepts(&program_of(var_body(vec![early])), &t);
}

#[test]
fn a_counted_loop_with_a_zero_step_is_refused() {
    let t = metal();
    let zero = Stmt::For {
        var: v(0),
        from: lit(0),
        to: lit(8),
        step: Size::lit(0),
        law: None,
        body: vec![],
    };
    let errors = errors_of(&program(&t, io_params(), vec![zero]), &t);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::ZeroStep { .. })),
        "{errors:#?}"
    );
}

#[test]
fn a_scan_with_a_zero_block_is_refused() {
    use radix_kir::fold::Domain;
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    let t = metal();
    let scan = Stmt::Scan(Scan {
        op: ScanOp::Sum,
        total: ScanTotal::Inclusive,
        domain: Domain {
            count: Size::lit(8),
            index: v(0),
            elem: Box::new(Expr::f32(1.0)),
        },
        order: ScanOrder::Blocked {
            block: Size::lit(0),
            carry_order: radix_kir::fold::SlotOrder::Ascending,
        },
        output: expr::buffer_at("out", var(0)),
    });
    let errors = errors_of(&program(&t, io_params(), vec![scan]), &t);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::ZeroStep { .. })),
        "{errors:#?}"
    );
}

#[test]
fn a_two_level_scan_with_a_zero_block_or_group_is_refused() {
    use radix_kir::fold::Domain;
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    let t = metal();
    for (block, group) in [(Size::lit(0), Size::lit(4)), (Size::lit(4), Size::lit(0))] {
        let scan = Stmt::Scan(Scan {
            op: ScanOp::Sum,
            total: ScanTotal::Inclusive,
            domain: Domain {
                count: Size::lit(8),
                index: v(0),
                elem: Box::new(Expr::f32(1.0)),
            },
            order: ScanOrder::TwoLevel {
                block,
                group,
                carry_order: radix_kir::fold::SlotOrder::Ascending,
            },
            output: expr::buffer_at("out", var(0)),
        });
        let errors = errors_of(&program(&t, io_params(), vec![scan]), &t);
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, ValidationError::ZeroStep { .. })),
            "{errors:#?}"
        );
    }
}

#[test]
fn duplicate_array_and_scratch_names_are_refused() {
    let t = metal();
    let mut kernel = KernelBuilder::new("k");
    for param in io_params() {
        kernel.param(param);
    }
    kernel.shared_array(SharedArray {
        name: "tile".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(8),
        stride: None,
        max_len: None,
    });
    kernel.shared_array(SharedArray {
        name: "tile".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(8),
        stride: None,
        max_len: None,
    });
    for _ in 0..2 {
        kernel.private_array(PrivateArray {
            name: "row".into(),
            elem: ScalarType::F32.into(),
            len: Size::lit(4),
            max_len: None,
            init: None,
        });
    }
    let mut builder = ProgramBuilder::new("t", &t, KernelTier::Default);
    builder.scratch("acc", ScalarType::U32, Size::lit(1), ScratchInit::Zero);
    builder.scratch("acc", ScalarType::F32, Size::lit(1), ScratchInit::Zero);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let errors = errors_of(&builder.build(), &t);
    let named = |kind: &str| {
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::DuplicateName { kind: k, .. } if *k == kind))
    };
    assert!(named("shared array"), "{errors:#?}");
    assert!(named("private array"), "{errors:#?}");
    assert!(named("scratch"), "{errors:#?}");
}

// ---- records ------------------------------------------------------------------

fn scalar_field(name: &str, offset: u32, ty: ScalarType) -> Field {
    Field {
        name: name.into(),
        offset,
        ty: Type::Scalar(ty),
    }
}

#[test]
fn a_record_must_be_at_least_as_aligned_as_its_fields() {
    // An f64 in a record that claims byte alignment.
    let weak = Record {
        name: "weak".into(),
        size: 8,
        align: 1,
        fields: vec![scalar_field("x", 0, ScalarType::F64)],
    };
    assert!(!weak.is_consistent());
    // Nested at byte offset 1, the f64 would sit misaligned.
    let outer = Record {
        name: "outer".into(),
        size: 16,
        align: 8,
        fields: vec![
            scalar_field("tag", 0, ScalarType::U8),
            Field {
                name: "inner".into(),
                offset: 1,
                ty: Type::Record(weak),
            },
        ],
    };
    let t = metal();
    let params = vec![
        Param::Buffer {
            name: "in".into(),
            elem: radix_kir::ElemType::Value(Type::Record(outer)),
            access: Access::Read,
            align: radix_kir::AlignFact::Element,
        },
        Param::buffer("out", ScalarType::F32, Access::Write),
    ];
    let errors = errors_of(&program(&t, params, vec![]), &t);
    assert!(
        type_error(&errors, "inconsistent field layout"),
        "{errors:#?}"
    );
}

#[test]
fn field_names_in_a_record_are_unique() {
    let record = Record {
        name: "twins".into(),
        size: 8,
        align: 4,
        fields: vec![
            scalar_field("x", 0, ScalarType::F32),
            scalar_field("x", 4, ScalarType::F32),
        ],
    };
    assert!(!record.is_consistent());
}

// ---- type checking contract -----------------------------------------------------

fn bind(value: Expr) -> Stmt {
    Stmt::Let { var: v(0), value }
}

fn type_refused(body: Vec<Stmt>, needle: &str) {
    let t = metal();
    let errors = errors_of(&program(&t, io_params(), body), &t);
    assert!(type_error(&errors, needle), "{needle}: {errors:#?}");
}

#[test]
fn ordering_two_bools_is_refused() {
    let flag = || {
        expr::lt(
            Expr::Const(radix_kir::ir::Constant::Bool(true)),
            Expr::Const(radix_kir::ir::Constant::Bool(false)),
        )
    };
    type_refused(vec![bind(flag())], "compare");
    // Equality of bools stays valid.
    let t = metal();
    accepts(
        &program(
            &t,
            io_params(),
            vec![bind(Expr::compare(
                CompareOp::Eq,
                Expr::Const(radix_kir::ir::Constant::Bool(true)),
                Expr::Const(radix_kir::ir::Constant::Bool(false)),
            ))],
        ),
        &t,
    );
}

#[test]
fn an_integer_literal_must_fit_its_type() {
    let literal = |ty, value| bind(Expr::Const(radix_kir::ir::Constant::Int { ty, value }));
    type_refused(vec![literal(ScalarType::U8, 300)], "literal");
    type_refused(vec![literal(ScalarType::U32, -1)], "literal");
    type_refused(vec![literal(ScalarType::I32, 1 << 31)], "literal");
    let t = metal();
    accepts(
        &program(
            &t,
            io_params(),
            vec![
                literal(ScalarType::U8, 255),
                Stmt::Let {
                    var: v(1),
                    value: Expr::Const(radix_kir::ir::Constant::Int {
                        ty: ScalarType::I32,
                        value: i128::from(i32::MIN),
                    }),
                },
            ],
        ),
        &t,
    );
}

#[test]
fn an_atomic_on_a_private_array_is_refused() {
    let t = metal();
    let mut kernel = KernelBuilder::new("k");
    for param in io_params() {
        kernel.param(param);
    }
    kernel.private_array(PrivateArray {
        name: "row".into(),
        elem: ScalarType::U32.into(),
        len: Size::lit(4),
        max_len: None,
        init: None,
    });
    kernel.push(Stmt::Atomic {
        op: AtomicOp::Add,
        target: expr::private_at("row", lit(0)),
        value: Expr::u32(1),
        expected: None,
        scope: Scope::Workgroup,
        order: MemoryOrder::Relaxed,
        result: None,
    });
    let mut builder = ProgramBuilder::new("t", &t, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let errors = errors_of(&builder.build(), &t);
    assert!(type_error(&errors, "atomic"), "{errors:#?}");
}

#[test]
fn bf16_is_storage_only() {
    let to_bf16 = |value: Expr| {
        bind(Expr::Convert {
            value: Box::new(value),
            to: ScalarType::Bf16,
            policy: StorePolicy::Plain,
            rounding: radix_kir::ir::Rounding::NearestEven,
        })
    };
    let nv = Target::nvptx_sm80();
    let narrowing = program(
        &nv,
        io_params(),
        vec![to_bf16(Expr::Const(radix_kir::ir::Constant::Float {
            ty: ScalarType::F64,
            value: 1.0,
        }))],
    );
    assert!(type_error(&errors_of(&narrowing, &nv), "convert"));
    type_refused(vec![to_bf16(lit(1))], "convert");
    // A bf16 local is not storage.
    type_refused(
        vec![Stmt::Var {
            var: v(0),
            ty: Type::Scalar(ScalarType::Bf16),
        }],
        "bf16",
    );
    // f32 to bf16 stays valid.
    let t = metal();
    accepts(&program(&t, io_params(), vec![to_bf16(Expr::f32(1.0))]), &t);
}

// ---- printers: capability refusals are refusals -----------------------------------

#[test]
fn a_missing_fragment_is_refused_not_invalid() {
    use radix_kir::fragment::{FragId, FragShape, FragmentSpec};
    let nv = Target::nvptx_sm80();
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 16, n: 8, k: 8 },
    };
    let program = program(
        &nv,
        io_params(),
        vec![Stmt::FragFill {
            frag: FragId(0),
            spec,
            value: Expr::f32(0.0),
        }],
    );
    let refusal = admit(&program, &nv, TargetKind::Nvptx, "t").expect_err("refused");
    assert!(matches!(refusal, PrintError::Refused { .. }), "{refusal}");
}

// ---- the 32-bit index domain ---------------------------------------------------

#[test]
fn a_tensor_beyond_the_index_domain_is_refused_by_name() {
    use radix_kir::NamedExtents;
    use radix_kir::program::INDEX_LIMIT;
    let t = metal();
    let program = program(&t, io_params(), vec![]);
    let fits = |shape: &[u64]| {
        let mut extents = NamedExtents::new();
        for (axis, extent) in shape.iter().enumerate() {
            extents = extents.with("in", u8::try_from(axis).unwrap(), *extent);
        }
        program.check_index_domain(&extents)
    };
    assert_eq!(fits(&[65536, 65535]), Ok(()));
    assert_eq!(INDEX_LIMIT, 65536 * 65535);
    // Two 2^16 extents make 2^32 elements: a 32-bit count of them is zero.
    let error = fits(&[65536, 65536]).expect_err("2^32 elements");
    assert_eq!(error.buffer, "in");
    assert_eq!(error.elements, Some(1 << 32));
    // A one-axis count in the last 255 of the 32-bit range wraps a round-up.
    assert!(fits(&[(1 << 32) - 255]).is_err());
    assert!(fits(&[INDEX_LIMIT + 1]).is_err());
    // Past 2^64 the count is unnamed, never wrapped.
    let huge = fits(&[1 << 63, 4]).expect_err("overflow");
    assert_eq!(huge.elements, None);
    // A buffer the program does not name, or that has no bound extent, is not
    // this program's.
    assert_eq!(
        program.check_index_domain(&NamedExtents::new().with("other", 0, 1 << 40)),
        Ok(())
    );
}

#[test]
fn constant_private_array_rules_are_enforced() {
    let t = metal();
    let mut kernel = KernelBuilder::new("k");
    for param in io_params() {
        kernel.param(param);
    }
    let lut = kernel.const_array(
        "lut",
        ScalarType::F32,
        vec![
            radix_kir::ir::Constant::Float {
                ty: ScalarType::F32,
                value: 0.0,
            },
            radix_kir::ir::Constant::Float {
                ty: ScalarType::F32,
                value: 0.5,
            },
        ],
    );
    let loaded = kernel.fresh_var();
    kernel.push(Stmt::Let {
        var: loaded,
        value: Expr::Load {
            from: lut.at(lit(0)),
            width: radix_kir::types::AccessWidth::W1,
            align: radix_kir::AlignFact::Element,
        },
    });
    let mut builder = ProgramBuilder::new("t", &t, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let valid = builder.build();
    accepts(&valid, &t);

    // Mismatched length.
    let mut bad_len = valid.clone();
    kernel_mut(&mut bad_len.stages[0]).private[0].len = Size::lit(3);
    assert!(type_error(
        &errors_of(&bad_len, &t),
        "constant private array length"
    ));

    // Mismatched element type.
    let mut bad_elem = valid.clone();
    kernel_mut(&mut bad_elem.stages[0]).private[0]
        .init
        .as_mut()
        .expect("init")[0] = radix_kir::ir::Constant::Int {
        ty: ScalarType::I32,
        value: 1,
    };
    assert!(type_error(
        &errors_of(&bad_elem, &t),
        "constant private array element"
    ));

    // Store into constant private array is refused.
    let mut bad_store = valid;
    kernel_mut(&mut bad_store.stages[0]).body.push(Stmt::Store {
        target: expr::private_at("lut", lit(0)),
        value: Expr::f32(1.0),
        width: radix_kir::types::AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    });
    assert!(type_error(
        &errors_of(&bad_store, &t),
        "write to constant private array"
    ));
}

#[test]
fn split_store_diagnostics_keep_first_seen_order_at_scale() {
    for count in [16, 32] {
        let mut body = vec![unit_store()];
        for i in 0..count {
            let name = format!("extra{i}");
            body.push(store_f32(&name, lit(0), Expr::f32(1.0)));
            body.push(store_f32(&name, lit(0), Expr::f32(1.0)));
        }
        // Same spelling in different memory spaces must not collapse.
        body.push(Stmt::Atomic {
            op: AtomicOp::Add,
            target: expr::scratch_at("out", lit(0)),
            value: Expr::u32(1),
            expected: None,
            scope: Scope::Device,
            order: MemoryOrder::Relaxed,
            result: None,
        });
        let mut missing = owned_out();
        missing.target = WriteTarget::Buffer("missing".into());
        let mut never = owned_out();
        never.target = WriteTarget::Buffer("never".into());
        let mut program = split_program(
            body,
            false,
            vec![owned_out(), missing, never],
            KernelDomain::Cooperative,
        );
        let kernel = kernel_mut(&mut program.stages[0]);
        for name in (0..count)
            .map(|i| format!("extra{i}"))
            .chain(std::iter::once("never".into()))
        {
            kernel
                .params
                .push(Param::buffer(&name, ScalarType::F32, Access::Read));
        }
        kernel.signature = kernel.params.clone();
        let reasons: Vec<_> = errors_of(&program, &metal())
            .into_iter()
            .filter_map(|error| match error {
                ValidationError::StageSpan { reason, .. }
                    if reason.contains("not a buffer or scratch")
                        || reason.contains("never stored to")
                        || reason.contains("is stored to but is not an owned write") =>
                {
                    Some(reason)
                }
                _ => None,
            })
            .collect();
        let mut expected = vec![
            "owned write Buffer(\"missing\") is not a buffer or scratch of the program".to_string(),
            "owned write Buffer(\"never\") is never stored to".to_string(),
        ];
        expected.extend(
            (0..count)
                .map(|i| format!("Buffer(\"extra{i}\") is stored to but is not an owned write")),
        );
        expected.push("Scratch(\"out\") is stored to but is not an owned write".into());
        assert_eq!(reasons, expected);
    }
}
