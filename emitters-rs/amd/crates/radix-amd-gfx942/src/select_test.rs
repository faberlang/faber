use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

/// Explicit argument types, in order, from an LLVM textual kernel definition
/// (`ptr addrspace(1) noundef %name`), dropping attributes and names.
fn pointer_arguments(signature: &str) -> Vec<String> {
    let start = signature.find("@kir_k(").unwrap() + "@kir_k(".len();
    let rest = &signature[start..];
    let end = rest.find(") #").or_else(|| rest.find(") {")).unwrap();
    rest[..end]
        .split(',')
        .map(|argument| {
            argument
                .trim()
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn selected_names(module: &radix_amd::ir::Module) -> Vec<String> {
    module.kernels[0].blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match &inst.op {
            radix_amd::ir::Op::Selected(name) => Some(name.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn select_lane_add_and_allocate() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let program = p.build();
    use radix_kir::printer::{Artifact, Printer};
    let printed = crate::AmdDirectPrinter::gfx942()
        .print(&program, &target)
        .unwrap();
    let llvm = radix_kir_llvm::LlvmPrinter::amdgcn_gfx942()
        .print(&program, &target)
        .unwrap();
    assert_eq!(
        radix_kir::record::DispatchRecord::new(&program, &printed).unwrap(),
        radix_kir::record::DispatchRecord::new(&program, &llvm).unwrap()
    );
    let signature = llvm
        .artifact
        .text()
        .unwrap()
        .lines()
        .find(|line| line.contains("define amdgpu_kernel void @kir_k("))
        .unwrap();
    // The LLVM text entry signature and the emitted HSACO argument layout
    // must describe the same explicit pointer arguments, in the same order.
    let llvm_args = pointer_arguments(signature);
    assert_eq!(llvm_args.len(), 3, "{signature}");
    let Artifact::Bytes(image) = &printed.artifact else {
        panic!("not binary")
    };
    assert!(image.starts_with(b"\x7fELF"));
    assert!(llvm_args.iter().all(|kind| *kind == "ptr addrspace(1)"));
    let (_, ir) = radix_amd_lower::lower::lower(&program, &target).unwrap();
    // The selector must not drop upstream allocation constraints.
    let mut constrained = ir.clone();
    constrained.kernels[0].blocks[0].instructions[0].operands[0].fixed =
        Some(radix_amd::reg::PReg::General {
            bank: radix_amd::reg::Bank::Scalar,
            index: 20,
            width: 2,
        });
    assert!(
        crate::select::select(&constrained)
            .unwrap_err()
            .contains("constraint")
    );
    // An arbitrary loaded 32-bit index is not a bounded hardware lane id:
    // scaling it must keep an explicit high word and a 64-bit vector address.
    let mut unbounded = ir.clone();
    let insts = &mut unbounded.kernels[0].blocks[0].instructions;
    let load = insts
        .iter()
        .position(|i| {
            matches!(
                i.op,
                radix_amd::ir::Op::Memory {
                    effect: radix_amd::ir::MemoryEffect::Read,
                    ..
                }
            )
        })
        .unwrap();
    let loaded = insts[load].operands[0].reg;
    let extend = insts
        .iter_mut()
        .skip(load + 1)
        .find(|i| i.op == radix_amd::ir::Op::ZeroExtend32)
        .unwrap();
    extend.operands[1].reg = loaded;
    let selected = crate::select::select(&unbounded).unwrap();
    let names = selected_names(&selected);
    for expected in [
        "v_lshlrev_b32:2",
        "v_lshrrev_b32:30",
        "v_add_co_u32",
        "v_addc_co_u32",
        "v_pair",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}: {names:?}"
        );
    }
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let selected = crate::select::select(&ir).unwrap();
    assert!(
        selected.kernels[0].blocks[0]
            .instructions
            .iter()
            .any(|inst| matches!(
                &inst.op, radix_amd::ir::Op::Selected(name) if name == "s_load_dwordx4:0"
            ))
    );
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    assert!(code.len() > 4);
    assert_eq!(&code[code.len() - 4..], &[0, 0, 0x81, 0xbf]);
}

#[test]
fn printer_refuses_unselected_index_and_wrong_target() {
    use radix_kir::printer::{PrintError, Printer, RefusalClass};
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(radix_kir::ir::Expr::GroupId(radix_kir::ir::Axis::Y)),
        x.load(radix_kir::ir::Expr::GroupId(radix_kir::ir::Axis::Y)),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let program = p.build();
    let printer = crate::AmdDirectPrinter::gfx942();
    assert!(matches!(
        printer.print(&program, &target),
        Err(PrintError::NotImplemented {
            class: RefusalClass::NotYet,
            ..
        })
    ));
    assert!(printer.print(&program, &Target::nvptx_sm80()).is_err());
}

#[test]
fn multiple_entries_keep_dispatch_and_metadata_distinct() {
    use radix_kir::printer::{Artifact, Printer};
    let target = Target::amdgcn_gfx942();
    let kernel = || {
        let mut k = KernelBuilder::new("same");
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let y = k.buffer("y", ScalarType::F32, Access::Write);
        k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
        k.finish()
    };
    let mut p = ProgramBuilder::new("multi", &target, KernelTier::Default);
    p.stage(kernel(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.stage(kernel(), Launch::linear(Size::lit(64), Size::lit(1)));
    let p = p.build();
    let direct = crate::AmdDirectPrinter::gfx942()
        .print(&p, &target)
        .unwrap();
    let llvm = radix_kir_llvm::LlvmPrinter::amdgcn_gfx942()
        .print(&p, &target)
        .unwrap();
    assert_eq!(
        radix_kir::record::DispatchRecord::new(&p, &direct).unwrap(),
        radix_kir::record::DispatchRecord::new(&p, &llvm).unwrap()
    );
    let Artifact::Bytes(image) = direct.artifact else {
        panic!("not binary")
    };
    assert!(image.starts_with(b"\x7fELF"));
    assert_eq!(direct.stages.len(), 2);
    assert_eq!(direct.stages[0].entry, "kir_same");
    assert_eq!(direct.stages[1].entry, "kir_same_2");
}

#[test]
fn constant_indices_preserve_wide_offsets() {
    use radix_kir::printer::Printer;
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::lit_u32(0x4000_0000)));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    crate::AmdDirectPrinter::gfx942()
        .print(&p.build(), &target)
        .unwrap();
}

#[test]
fn four_pointer_arguments_select_two_quads() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let w = k.buffer("w", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(
            x.load(expr::thread_x()),
            expr::add(z.load(expr::thread_x()), w.load(expr::thread_x())),
        ),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, module) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    let selected = crate::select::select(&module).unwrap();
    let names: Vec<_> = selected.kernels[0].blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match &inst.op {
            radix_amd::ir::Op::Selected(name) if name.starts_with("s_load_") => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["s_load_dwordx4:0", "s_load_dwordx4:16"]);
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
}

#[test]
fn group_id_folding_requires_single_group_dispatch() {
    use radix_kir::printer::Printer;
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::group_x()), expr::lit_f32(1.0));
    let kernel = k.finish();
    let mut one = ProgramBuilder::new("one", &target, KernelTier::Default);
    one.stage(kernel.clone(), Launch::linear(Size::lit(64), Size::lit(1)));
    let one = one.build();
    let (_, ir) = radix_amd_lower::lower::lower(&one, &target).unwrap();
    assert!(crate::select::select(&ir).is_err());
    assert!(
        crate::AmdDirectPrinter::gfx942()
            .print(&one, &target)
            .is_ok()
    );
    let mut two = ProgramBuilder::new("two", &target, KernelTier::Default);
    two.stage(kernel, Launch::linear(Size::lit(64), Size::lit(2)));
    assert!(
        crate::AmdDirectPrinter::gfx942()
            .print(&two.build(), &target)
            .is_err()
    );
}

#[test]
fn bounded_wide_offsets_select_through_allocation_and_encoding() {
    use radix_amd::ir::Op;
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("scaled");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    for factor in [0, 1, 3, 5, 7, 8, 1 << 22] {
        let mut scaled = ir.clone();
        for inst in &mut scaled.kernels[0].blocks[0].instructions {
            if inst.op == Op::Constant(4) {
                inst.op = Op::Constant(factor);
            }
        }
        let selected = crate::select::select(&scaled).unwrap();
        let allocated = radix_amd::regalloc::allocate(&selected).unwrap();
        radix_amd::verify_phys::verify(&allocated.legalized, &allocated.physical, &allocated.usage)
            .unwrap();
        crate::select::encode_kernel(&allocated.physical.kernels[0]).unwrap();
        if factor == 8 {
            assert!(
                selected.kernels[0].blocks[0].instructions.iter().any(
                    |inst| matches!(&inst.op, Op::Selected(name) if name == "v_lshlrev_b32:3")
                )
            );
        }
    }
    // A zero extension is already a legal unsigned byte offset.
    let mut unscaled = ir.clone();
    let instructions = &mut unscaled.kernels[0].blocks[0].instructions;
    let mul = instructions
        .iter()
        .position(|inst| matches!(inst.op, Op::Arithmetic(radix_amd::ir::Arithmetic::Mul)))
        .unwrap();
    let wide = instructions[mul].operands[1].reg;
    let address = instructions
        .iter_mut()
        .skip(mul + 1)
        .find(|inst| inst.op == Op::GlobalAddress)
        .unwrap();
    address.operands[2].reg = wide;
    let selected = crate::select::select(&unscaled).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();

    // A loaded value may also be used as an unscaled unsigned byte offset.
    let mut loaded_offset = ir.clone();
    let instructions = &mut loaded_offset.kernels[0].blocks[0].instructions;
    let load = instructions
        .iter()
        .position(|inst| {
            matches!(
                inst.op,
                Op::Memory {
                    effect: radix_amd::ir::MemoryEffect::Read,
                    ..
                }
            )
        })
        .unwrap();
    let loaded = instructions[load].operands[0].reg;
    let mut extend = instructions
        .iter()
        .find(|inst| inst.op == Op::ZeroExtend32)
        .unwrap()
        .clone();
    extend.operands[0].reg = radix_amd::reg::Register::Virtual(radix_amd::reg::VReg(10000));
    extend.operands[1].reg = loaded;
    let mut address = instructions
        .iter()
        .find(|inst| inst.op == Op::GlobalAddress)
        .unwrap()
        .clone();
    address.operands[0].reg = radix_amd::reg::Register::Virtual(radix_amd::reg::VReg(10001));
    address.operands[2].reg = extend.operands[0].reg;
    let store = instructions
        .iter_mut()
        .find(|inst| {
            matches!(
                inst.op,
                Op::Memory {
                    effect: radix_amd::ir::MemoryEffect::Write,
                    ..
                }
            )
        })
        .unwrap();
    store.operands[0].reg = address.operands[0].reg;
    instructions.insert(load + 1, extend);
    instructions.insert(load + 2, address);
    let selected = crate::select::select(&loaded_offset).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();

    // Propagate bounds through multiple multiplications, not just the first.
    let mut chained = ir.clone();
    let instructions = &mut chained.kernels[0].blocks[0].instructions;
    let mul = instructions
        .iter()
        .position(|inst| matches!(inst.op, Op::Arithmetic(radix_amd::ir::Arithmetic::Mul)))
        .unwrap();
    let mut extra = instructions[mul].clone();
    let first = extra.operands[0].reg;
    extra.operands[0].reg = radix_amd::reg::Register::Virtual(radix_amd::reg::VReg(10000));
    extra.operands[1].reg = first;
    let second = extra.operands[0].reg;
    instructions.insert(mul + 1, extra);
    let address = instructions
        .iter_mut()
        .skip(mul + 2)
        .find(|inst| inst.op == Op::GlobalAddress)
        .unwrap();
    address.operands[2].reg = second;
    let selected = crate::select::select(&chained).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    // The 10-bit hardware lane bound makes this product overflow 32 bits;
    // the high word is kept and the address becomes a 64-bit VGPR pair.
    let mut overflow = ir;
    for inst in &mut overflow.kernels[0].blocks[0].instructions {
        if inst.op == Op::Constant(4) {
            inst.op = Op::Constant(1 << 23);
        }
    }
    let selected = crate::select::select(&overflow).unwrap();
    let names = selected_names(&selected);
    assert!(names.contains(&"v_lshrrev_b32:9".to_string()));
    assert!(names.contains(&"v_pair".to_string()));
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    // Scaling a product that already needs a high word stays refused.
    let instructions = &mut overflow.kernels[0].blocks[0].instructions;
    let mul = instructions
        .iter()
        .position(|inst| matches!(inst.op, Op::Arithmetic(radix_amd::ir::Arithmetic::Mul)))
        .unwrap();
    let mut extra = instructions[mul].clone();
    let first = extra.operands[0].reg;
    extra.operands[0].reg = radix_amd::reg::Register::Virtual(radix_amd::reg::VReg(10000));
    extra.operands[1].reg = first;
    let second = extra.operands[0].reg;
    instructions.insert(mul + 1, extra);
    let address = instructions
        .iter_mut()
        .skip(mul + 2)
        .find(|inst| inst.op == Op::GlobalAddress)
        .unwrap();
    address.operands[2].reg = second;
    assert!(
        crate::select::select(&overflow)
            .unwrap_err()
            .contains("multiplication")
    );
}

#[test]
fn products_above_64_bits_are_refused() {
    use radix_amd::ir::Op;
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("scaled");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    // 1023 lane-bound times 2^63 does not fit a 64-bit byte offset.
    for inst in &mut ir.kernels[0].blocks[0].instructions {
        if inst.op == Op::Constant(4) {
            inst.op = Op::Constant(1 << 63);
        }
    }
    assert!(
        crate::select::select(&ir)
            .unwrap_err()
            .contains("multiplication")
    );
}
