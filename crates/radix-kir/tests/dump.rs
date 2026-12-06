//! Dump format: stable, deterministic, readable.

use crate::common;

use common::*;
use radix_kir::dump::dump;
use radix_kir::fold::{Domain, SlotOrder};
use radix_kir::ir::CompareOp;
use radix_kir::ir::{AtomicOp, FaultRecord, MemoryOrder, Scope};
use radix_kir::program::{ClassPredicate, SharedArray, StageWork};
use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
use radix_kir::{Expr, ExtentMap, Param, ScalarType, Scratch, ScratchInit, Size, Stmt, Target};

fn busy(target: &Target) -> radix_kir::Program {
    let body = vec![
        Stmt::Var {
            var: v(0),
            ty: ScalarType::F32.into(),
        },
        Stmt::Assign {
            var: v(0),
            value: Expr::f32(0.5),
        },
        Stmt::If {
            cond: lt(thread_x(), lit(4)),
            then_block: vec![store_f32("out", thread_x(), var(0))],
            else_block: vec![Stmt::Return],
        },
        Stmt::Loop {
            body: vec![
                Stmt::Atomic {
                    op: AtomicOp::CompareExchange,
                    target: buf("out", lit(0)),
                    value: lit(2),
                    expected: Some(lit(1)),
                    scope: Scope::Device,
                    order: MemoryOrder::AcquireRelease,
                    result: Some(v(1)),
                },
                Stmt::Break,
            ],
        },
        Stmt::Scan(Scan {
            op: ScanOp::Sum,
            total: ScanTotal::Exclusive,
            domain: Domain {
                count: Size::lit(1024),
                index: v(2),
                elem: Box::new(load_f32("in", var(2))),
            },
            order: ScanOrder::Blocked {
                block: Size::lit(256),
                carry_order: SlotOrder::Ascending,
            },
            output: buf("out", var(2)),
        }),
        Stmt::Fence {
            scope: Scope::Workgroup,
            order: MemoryOrder::Release,
        },
        Stmt::Barrier,
        Stmt::Fault(FaultRecord {
            code: 3,
            detail: Some(thread_x()),
        }),
    ];
    let mut program = program(target, io_params(), body);
    program.name = "busy".into();
    program.selection = Some(ClassPredicate::Compare {
        lhs: Size::extent("in", 0),
        op: CompareOp::Eq,
        rhs: Size::lit(1),
    });
    program.scratch = vec![Scratch {
        name: "partials".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(1024),
        init: ScratchInit::Zero,
    }];
    program.extent_map = ExtentMap::default().remapped(("in", 1), ("in", 0));
    let StageWork::Kernel(kernel) = &mut program.stages[0].work else {
        unreachable!("the dump fixture builds kernel stages")
    };
    kernel.shared = vec![SharedArray {
        name: "tile".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(1056),
        stride: Some(33),
        max_len: None,
    }];
    kernel.params.push(Param::Range {
        name: "lanes".into(),
    });
    program
}

#[test]
fn dump_of_a_busy_program_matches_the_documented_format() {
    let expected = "\
program busy target=metal tier=default determinism=bounded
select (in.0 == 1)
scratch partials: f32[1024] init=zero
extent in.1 <- in.0
stage\x200
  launch workgroup=[64, 1, 1] grid=[1, 1, 1]
  kernel k
    param buffer in: f32 read align=element
    param buffer out: f32 write align=element
    param range lanes
    shared tile: f32[1056] stride=33 max=none
    body
      var v0: f32
      v0 = 0.5f32
      if (thread_id.x < 4u32) {
        store global:out[thread_id.x] = v0 width=1 policy=plain align=element
      }
      else {
        return
      }
      loop {
        atomic compare_exchange global:out[0u32] <- 2u32 expected 1u32 scope=device order=acq_rel -> v1
        break
      }
      scan sum exclusive order=blocked(256, ascending) over v2 in 0..1024 of load(global:in[v2], width=1, align=element) -> global:out[v2]
      fence scope=workgroup order=release
      barrier
      fault code=3 detail thread_id.x
";
    assert_eq!(dump(&busy(&Target::metal())), expected);
}

#[test]
fn dump_prints_a_two_level_scan_order() {
    let body = vec![Stmt::Scan(Scan {
        op: ScanOp::Sum,
        total: ScanTotal::Inclusive,
        domain: Domain {
            count: Size::lit(1024),
            index: v(2),
            elem: Box::new(load_f32("in", var(2))),
        },
        order: ScanOrder::TwoLevel {
            block: Size::lit(256),
            group: Size::lit(8),
            carry_order: SlotOrder::Halving,
        },
        output: buf("out", var(2)),
    })];
    let text = dump(&program(&Target::metal(), io_params(), body));
    assert!(
        text.contains("scan sum inclusive order=two-level(256, 8, halving) over v2 in 0..1024"),
        "{text}"
    );
}

#[test]
fn dump_depends_only_on_program_data() {
    let a = busy(&Target::metal());
    let b = a.clone();
    assert_eq!(dump(&a), dump(&b));
    let mut c = a.clone();
    c.stages[0].launch.grid[0] = Size::lit(2);
    assert_ne!(dump(&a), dump(&c));
}
