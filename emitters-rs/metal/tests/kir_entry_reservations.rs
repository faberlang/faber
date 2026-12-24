//! Allocation growth when accumulating independently printed Metal programs.
use faber_emit_metal::kir::{MetalModule, MetalPrinter};
use radix_kir::build::expr::{lit_f32, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| {
            if let Some(n) = c.get() {
                c.set(Some(n + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn fixture(n: usize, target: &Target) -> Vec<Program> {
    (0..n)
        .map(|i| {
            let mut k = KernelBuilder::new(&format!("entry_{i}"));
            let out = k.buffer("out", ScalarType::F32, Access::Write);
            k.store(out.at(lit_u32(0)), lit_f32(1.0));
            let mut p = ProgramBuilder::new("test", target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
            p.build()
        })
        .collect()
}

fn measure(programs: &[Program], target: &Target) -> (usize, Vec<String>) {
    let mut module = MetalModule::default();
    COUNT.with(|c| c.set(Some(0)));
    for program in programs {
        MetalPrinter
            .print_into(&mut module, program, target)
            .unwrap();
    }
    let allocations = COUNT.with(|c| c.replace(None).unwrap());
    (allocations, module.entries().map(str::to_owned).collect())
}

#[test]
fn entry_reservations_scale_linearly() {
    let target = Target::metal();
    let programs = fixture(512, &target);
    let (small, small_names) = measure(&programs[..256], &target);
    let (large, large_names) = measure(&programs, &target);
    let mut expected: Vec<_> = (0..256).map(|i| format!("kir_entry_{i}")).collect();
    expected.sort();
    assert_eq!(small_names, expected);
    let mut expected: Vec<_> = (0..512).map(|i| format!("kir_entry_{i}")).collect();
    expected.sort();
    assert_eq!(large_names, expected);
    assert!(large < 3 * small, "256: {small}, 512: {large}");
}
