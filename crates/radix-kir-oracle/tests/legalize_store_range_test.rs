use radix_kir::build::{KernelBuilder, ProgramBuilder, expr::lit_int};
use radix_kir::ir::{RangeStorePolicy, StorePolicy};
use radix_kir::param::Access;
use radix_kir::types::AccessWidth;
use radix_kir::{KernelTier, Launch, ScalarType as S, Size, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run, run_legalized};

#[test]
fn proven_store_ranges_preserve_boundary_values_and_faults() {
    for (policy, values) in [
        (
            StorePolicy::Trapping,
            vec![
                i64::from(i32::MIN) - 1,
                i64::from(i32::MIN),
                i64::from(i32::MAX),
                i64::from(i32::MAX) + 1,
            ],
        ),
        (
            StorePolicy::Ranged {
                policy: RangeStorePolicy::Trapping,
                lo: -3,
                hi: 7,
            },
            vec![-4, -3, 7, 8],
        ),
    ] {
        for value in values {
            let target = Target::metal();
            let mut k = KernelBuilder::new("range_boundary");
            let out = k.buffer("out", S::I32, Access::Write);
            k.store_with(
                out.at(lit_int(S::U32, 0)),
                lit_int(S::I64, value.into()),
                AccessWidth::W1,
                policy,
            );
            let mut p = ProgramBuilder::new("range_boundary", &target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
            let p = p.build();
            let mut raw = Memory::new().with_buffer("out", Buffer::zeroed(S::I32, 1));
            let mut lowered = raw.clone();
            let before = run(&p, &mut raw).expect("raw run");
            let after = run_legalized(&p, &target, &mut lowered).expect("legalized run");
            let in_range = match policy {
                StorePolicy::Trapping => {
                    (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&value)
                }
                _ => (-3..=7).contains(&value),
            };
            assert_eq!(before.fault.is_none(), in_range, "{value}");
            assert_eq!(after.fault.is_none(), in_range, "{value}");
            if in_range {
                assert_eq!(
                    lowered.buffer("out").unwrap().read(0).unwrap(),
                    Value::Int(value.into())
                );
                assert_eq!(
                    raw.buffer("out").unwrap().read(0).unwrap(),
                    Value::Int(value.into())
                );
            }
        }
    }
}
