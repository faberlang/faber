//! The program builder: fresh ids, scope-aware blocks, handles, and programs
//! that validate.

use radix_kir::build::expr::{self, add, buffer_at, fma, group_x, lit_f32, lit_u32, lt, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::dump::dump;
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::fragment::{FragId, FragShape, FragmentSpec};
use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};
use radix_kir::param::Access;
use radix_kir::validate::{ValidationError, validate};
use radix_kir::{Expr, Launch, ScalarType, ScratchInit, Size, Stmt, Target, VarId};
use radix_syntax::KernelTier;

fn metal() -> Target {
    Target::metal()
}

/// Every `VarId` a statement tree defines, in order.
fn defined_vars(block: &[Stmt], out: &mut Vec<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. }
            | Stmt::Var { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } => out.push(*var),
            Stmt::For { var, body, .. } => {
                out.push(*var);
                defined_vars(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                defined_vars(then_block, out);
                defined_vars(else_block, out);
            }
            Stmt::Loop { body } => defined_vars(body, out),
            Stmt::Fold(fold) => out.extend([fold.domain.index, fold.result]),
            _ => {}
        }
    }
}

#[test]
fn fresh_ids_are_unique_across_nested_blocks() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let a = k.bind(lit_u32(1));
    k.if_else(
        lt(thread_x(), lit_u32(4)),
        |k| {
            let b = k.bind(add(a.clone(), lit_u32(2)));
            k.for_range(lit_u32(0), lit_u32(8), Size::lit(1), |k, i| {
                let c = k.bind(add(b.clone(), i));
                k.store(out.at(thread_x()), c);
            });
        },
        |k| {
            k.bind(lit_u32(9));
        },
    );
    k.loop_(|k| {
        let old = k.atomic_fetch(
            AtomicOp::Add,
            out.at(lit_u32(0)),
            lit_u32(1),
            Scope::Device,
            MemoryOrder::Relaxed,
        );
        k.if_then(expr::ge(old, lit_u32(3)), KernelBuilder::break_);
    });
    let kernel = k.finish();
    let mut vars = Vec::new();
    defined_vars(&kernel.body, &mut vars);
    assert_eq!(vars.len(), 6, "{vars:?}");
    let mut sorted = vars.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), vars.len(), "ids are not unique: {vars:?}");
}

#[test]
fn nested_closures_build_nested_blocks_and_attach_them_in_order() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_f32(1.0));
    k.if_then(lt(thread_x(), lit_u32(2)), |k| {
        k.store(out.at(lit_u32(1)), lit_f32(2.0));
        k.if_then(lt(thread_x(), lit_u32(1)), |k| {
            k.store(out.at(lit_u32(2)), lit_f32(3.0));
        });
    });
    k.store(out.at(lit_u32(3)), lit_f32(4.0));
    let kernel = k.finish();
    assert_eq!(kernel.body.len(), 3);
    let Stmt::If {
        then_block,
        else_block,
        ..
    } = &kernel.body[1]
    else {
        panic!("an if: {:?}", kernel.body[1])
    };
    assert_eq!(else_block.len(), 0);
    assert_eq!(then_block.len(), 2);
    assert!(matches!(&then_block[1], Stmt::If { then_block, .. } if then_block.len() == 1));
    assert!(matches!(kernel.body[2], Stmt::Store { .. }));
}

#[test]
fn a_binding_made_in_a_nested_block_is_not_visible_after_it() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let mut leaked = None;
    k.if_then(lt(thread_x(), lit_u32(2)), |k| {
        leaked = Some(k.bind(lit_u32(7)));
    });
    k.store(out.at(lit_u32(0)), leaked.expect("bound inside"));
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let errors = validate(&p.build(), &metal()).expect_err("the binding is out of scope");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::UndefinedVariable { .. })),
        "{errors:?}"
    );
}

#[test]
fn extents_are_declared_once_and_stages_get_identity_map_entries() {
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let first = k.extent(&a, 0);
    let again = k.extent("a", 0);
    assert_eq!(first, again);
    let kernel = k.finish();
    assert_eq!(kernel.params.len(), 2);
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(32), Size::extent("a", 0)));
    let program = p.build();
    assert!(program.extent_map.binding("a", 0).is_some());
    validate(&program, &metal()).expect("valid");
}

#[test]
fn a_remapped_extent_declared_before_the_stage_is_kept() {
    let mut k = KernelBuilder::new("k");
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    k.extent(&b, 1);
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    p.extent_remapped(("b", 1), ("b", 0));
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = p.build();
    assert_eq!(program.extent_map.entries.len(), 1);
    assert_eq!(
        program
            .extent_map
            .binding("b", 1)
            .map(|e| e.physical.clone()),
        Some(("b".to_owned(), 0))
    );
}

#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "a, b, c, k, n, i and p are the operand names of the fma program"
)]
fn the_fma_tail_program_builds_validates_and_dumps() {
    let mut k = KernelBuilder::new("fma_tail");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    let c = k.buffer("c", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(expr::mul(group_x(), expr::group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        k.store(
            out.at(i.clone()),
            fma(a.load(i.clone()), b.load(i.clone()), c.load(i)),
        );
    });
    let mut p = ProgramBuilder::new("fma_tail", &metal(), KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(
            Size::lit(64),
            Size::extent("out", 0).div_ceil(Size::lit(64)),
        ),
    );
    let program = p.build();
    validate(&program, &metal()).expect("valid");
    let expected = "\
program fma_tail target=metal tier=default determinism=bounded
extent out.0 <- out.0
stage\x200
  launch workgroup=[64, 1, 1] grid=[ceil(out.0 / 64), 1, 1]
  kernel fma_tail
    param buffer a: f32 read align=element
    param buffer b: f32 read align=element
    param buffer c: f32 read align=element
    param buffer out: f32 write align=element
    param extent out.0
    body
      let v0 = ((group_id.x * group_size.x) + thread_id.x)
      if (v0 < extent(out.0)) {
        store global:out[v0] = fma(load(global:a[v0], width=1, align=element), load(global:b[v0], width=1, align=element), load(global:c[v0], width=1, align=element)) width=1 policy=plain align=element
      }
";
    assert_eq!(dump(&program), expected);
}

#[test]
fn a_fold_helper_returns_its_result_and_validates() {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.extent(&input, 0);
    let total = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::extent("in", 0),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), total);
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    validate(&p.build(), &metal()).expect("valid");
}

#[test]
fn fragments_are_numbered_fresh_and_filled_before_use() {
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let fa = k.frag_load(spec, a.at(lit_u32(0)), lit_u32(8), false);
    let fb = k.frag_load(spec, b.at(lit_u32(0)), lit_u32(8), true);
    let acc = k.frag_fill(spec, lit_f32(0.0));
    assert_eq!((fa, fb, acc), (FragId(0), FragId(1), FragId(2)));
    k.tile_mma(spec, fa, fb, acc);
    k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
    let mut p = ProgramBuilder::new("tile", &metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = p.build();
    validate(&program, &metal()).expect("valid on Metal");
    assert!(
        dump(&program).contains("frag_fill f2 f32 8x8x8 0.0f32"),
        "{}",
        dump(&program)
    );
}

#[test]
fn scratch_and_selection_reach_the_program() {
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Relaxed);
    let partials = p.scratch(
        "partials",
        ScalarType::F32,
        Size::lit(16),
        ScratchInit::Zero,
    );
    p.select(radix_kir::ClassPredicate::Always);
    let mut k = KernelBuilder::new("k");
    k.store(partials.at(thread_x()), lit_f32(1.0));
    p.stage(k.finish(), Launch::linear(Size::lit(16), Size::lit(1)));
    let program = p.build();
    assert_eq!(program.tier, KernelTier::Relaxed);
    assert_eq!(program.scratch[0].name, "partials");
    assert_eq!(program.selection, Some(radix_kir::ClassPredicate::Always));
    validate(&program, &metal()).expect("valid");
}

#[test]
fn mutable_locals_are_assigned_through_their_handle() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_range(lit_u32(0), lit_u32(4), Size::lit(1), |k, _| {
        k.assign(acc, fma(lit_f32(2.0), lit_f32(3.0), acc.get()));
    });
    k.store(out.at(lit_u32(0)), acc.get());
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    validate(&p.build(), &metal()).expect("valid");
    // `buffer_at` makes the same place as the handle.
    let handle = KernelBuilder::new("x").buffer("out", ScalarType::F32, Access::Write);
    assert_eq!(handle.at(lit_u32(0)), buffer_at("out", lit_u32(0)));
    let _: Expr = handle.load(lit_u32(0));
}

#[test]
fn a_barrier_under_a_uniform_load_condition_is_accepted() {
    // The load is from a Read buffer at a uniform index, so every thread of the
    // workgroup sees the same value and the barrier is reached by all of them.
    let build = |access| {
        let mut k = KernelBuilder::new("k");
        let cfg = k.buffer("cfg", ScalarType::U32, access);
        let flag = k.bind(expr::gt(cfg.load(lit_u32(0)), lit_u32(0)));
        k.if_then(flag, KernelBuilder::barrier);
        let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        p.build()
    };
    validate(&build(Access::Read), &metal()).expect("a uniform load makes the branch uniform");
    // The same shape over a buffer that may be written is refused.
    let errors = validate(&build(Access::ReadWrite), &metal())
        .expect_err("a written buffer is not a uniform source");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::BarrierNotUniform { .. })),
        "{errors:?}"
    );
}

/// A signed 64-bit fault on a scratch element is visible to the scan that
/// decides whether a GPU printer binds the fault record: the element's type
/// comes from the program's scratch declaration, not from the statement.
#[test]
fn a_scratch_operand_keeps_its_type_in_the_fault_scan() {
    let mut p = ProgramBuilder::new("p", &metal(), KernelTier::Default);
    let acc = p.scratch("acc", ScalarType::I64, Size::lit(1), ScratchInit::Zero);
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store(
        out.at(thread_x()),
        add(acc.load(lit_u32(0)), expr::lit_int(ScalarType::I64, 1)),
    );
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = p.build();
    let kernel = program.stages[0].kernel().expect("first stage is a kernel");
    assert!(
        !kernel.faults(),
        "a scratch element is invisible without its declaration"
    );
    assert!(kernel.faults_with_scratch(&program.scratch));
}
