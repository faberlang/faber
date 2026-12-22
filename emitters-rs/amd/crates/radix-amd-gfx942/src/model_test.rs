//! Execute bytes from the emitted ELF, not the selector's instruction objects.
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::{Artifact, Printer};
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use std::collections::BTreeMap;

fn u16le(b: &[u8], n: usize) -> u16 {
    u16::from_le_bytes(b[n..n + 2].try_into().unwrap())
}
fn u32le(b: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(b[n..n + 4].try_into().unwrap())
}
fn u64le(b: &[u8], n: usize) -> u64 {
    u64::from_le_bytes(b[n..n + 8].try_into().unwrap())
}
fn cstr(b: &[u8], n: usize) -> &str {
    let end = b[n..].iter().position(|&c| c == 0).unwrap() + n;
    std::str::from_utf8(&b[n..end]).unwrap()
}

// Independently locate .kd through the ELF dynamic symbol table and use its
// signed entry displacement, not a guessed .text offset.
fn entry(image: &[u8]) -> usize {
    assert_eq!(&image[..7], b"\x7fELF\x02\x01\x01");
    assert_eq!(&image[7..9], &[64, 3]); // AMDHSA, code object v5
    assert_eq!(u16le(image, 16), 3); // ET_DYN
    assert_eq!(u16le(image, 18), 224); // EM_AMDGPU
    assert_eq!(u32le(image, 48) & 255, 0x4c);
    let shoff = u64le(image, 40) as usize;
    let count = u16le(image, 60) as usize;
    let names = shoff + u16le(image, 62) as usize * 64;
    let strbase = u64le(image, names + 24) as usize;
    let section = |name: &str| -> (usize, usize, u64) {
        for i in 0..count {
            let h = shoff + i * 64;
            if cstr(image, strbase + u32le(image, h) as usize) == name {
                return (
                    u64le(image, h + 24) as usize,
                    u64le(image, h + 32) as usize,
                    u64le(image, h + 16),
                );
            }
        }
        panic!("missing section {name}")
    };
    let (sym, size, _) = section(".dynsym");
    let (strings, _, _) = section(".dynstr");
    let (rodata, rosize, roaddr) = section(".rodata");
    let (text, textsize, textaddr) = section(".text");
    let symbol = (0..size / 24)
        .map(|i| sym + i * 24)
        .find(|&s| cstr(image, strings + u32le(image, s) as usize) == "kir_k.kd")
        .unwrap();
    assert_eq!(image[symbol + 4] & 15, 1); // STT_OBJECT
    let kdaddr = u64le(image, symbol + 8);
    assert_eq!(u64le(image, symbol + 16), 64);
    let kd = rodata + (kdaddr - roaddr) as usize;
    assert!(kd + 64 <= rodata + rosize);
    assert_eq!(u32le(image, kd), 0); // no group memory
    assert_eq!(u32le(image, kd + 4), 0); // no private memory
    assert_eq!(u32le(image, kd + 8), 24); // three pointer arguments
    assert_eq!(u16le(image, kd + 56), 8); // kernarg SGPR pair, wave64
    assert_eq!(u32le(image, kd + 52) & 0x1fe, 4); // two user SGPRs, no group IDs
    assert_eq!((u32le(image, kd + 48) >> 16) & 3, 3); // IEEE f32 denormals
    assert_eq!((u32le(image, kd + 48) >> 12) & 3, 0); // nearest-even
    let delta = u64le(image, kd + 16) as i64;
    let codeaddr = kdaddr.checked_add_signed(delta).unwrap();
    assert!(codeaddr >= textaddr && codeaddr < textaddr + textsize as u64);
    let function = (0..size / 24)
        .map(|i| sym + i * 24)
        .find(|&s| cstr(image, strings + u32le(image, s) as usize) == "kir_k")
        .unwrap();
    assert_eq!(image[function + 4] & 15, 2); // STT_FUNC
    assert_eq!(u64le(image, function + 8), codeaddr);
    assert!(u64le(image, function + 16) > 4);
    let phoff = u64le(image, 32) as usize;
    let phentsize = u16le(image, 54) as usize;
    let phnum = u16le(image, 56) as usize;
    assert_eq!(phentsize, 56);
    let mut code_mapped = false;
    let mut descriptor_mapped = false;
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        if u32le(image, ph) != 1 {
            continue;
        } // PT_LOAD
        let flags = u32le(image, ph + 4);
        let file = u64le(image, ph + 8);
        let addr = u64le(image, ph + 16);
        let filesz = u64le(image, ph + 32);
        let memsz = u64le(image, ph + 40);
        let align = u64le(image, ph + 48);
        assert!(align.is_power_of_two());
        assert_eq!(file % align, addr % align);
        assert!(filesz <= memsz && file + filesz <= image.len() as u64);
        if addr <= kdaddr && kdaddr + 64 <= addr + filesz {
            descriptor_mapped = flags & 4 != 0 && flags & 2 == 0;
        }
        if addr <= codeaddr && codeaddr + u64le(image, function + 16) <= addr + filesz {
            code_mapped = flags & 5 == 5 && flags & 2 == 0;
        }
    }
    assert!(descriptor_mapped && code_mapped);
    text + (codeaddr - textaddr) as usize
}

#[derive(Debug)]
enum Pending {
    Scalar(usize, Vec<u32>),
    Load(usize, [u32; 64]),
    Store(Vec<(u64, u32)>),
}
fn pair(s: &[u32; 102], n: usize) -> u64 {
    u64::from(s[n]) | (u64::from(s[n + 1]) << 32)
}
fn execute(image: &[u8], start: usize, kernarg: u64, mem: &mut BTreeMap<u64, u32>) {
    let mut s = [0u32; 102];
    s[0] = kernarg as u32;
    s[1] = (kernarg >> 32) as u32;
    let mut v = vec![[0u32; 64]; 256];
    for lane in 0..64 {
        v[0][lane] = lane as u32;
    }
    let mut pending: Option<Pending> = None;
    // VCC written by VALU is readable again only after the documented delay.
    let mut vcc = [0u32; 64];
    let mut vcc_written = false;
    let mut vcc_ready = true;
    let mut pc = start;
    loop {
        let w = u32le(image, pc);
        pc += 4;
        if w & 0xffff0000 == 0xbf8c0000 {
            let p = pending.take().expect("unexpected wait");
            match p {
                Pending::Scalar(dst, data) => {
                    assert_eq!((w >> 8) & 15, 0);
                    s[dst..dst + data.len()].copy_from_slice(&data);
                }
                Pending::Load(dst, data) => {
                    assert_eq!(w & 15, 0);
                    assert_eq!((w >> 14) & 3, 0);
                    v[dst] = data;
                }
                Pending::Store(data) => {
                    assert_eq!(w & 15, 0);
                    assert_eq!((w >> 14) & 3, 0);
                    for (addr, value) in data {
                        mem.insert(addr, value);
                    }
                }
            }
            continue;
        }
        assert!(
            pending.is_none(),
            "memory operation was not drained before {w:08x}"
        );
        if w == 0xbf810000 {
            break;
        }
        if w & 0xffff0000 == 0xbf800000 {
            vcc_ready |= vcc_written; // s_nop wait states
            continue;
        }
        if w & 0xfffe0000 == 0xc0060000 || w & 0xfffe0000 == 0xc00a0000 {
            let count = if w & 0xfffe0000 == 0xc0060000 { 2 } else { 4 };
            let dst = ((w >> 6) & 0x7f) as usize;
            let base = ((w & 0x3f) * 2) as usize;
            let off = u32le(image, pc);
            pc += 4;
            let addr = pair(&s, base) + u64::from(off);
            pending = Some(Pending::Scalar(
                dst,
                (0..count).map(|i| mem[&(addr + i * 4)]).collect(),
            ));
        } else if w & 0xff80ff00 == 0xbe800000 {
            let dst = ((w >> 16) & 0x7f) as usize;
            let src = (w & 255) as usize;
            s[dst] = s[src];
        } else if w & 0xff800000 == 0x80000000 {
            let dst = ((w >> 16) & 0x7f) as usize;
            let src = (w & 255) as usize;
            assert_eq!((w >> 8) & 255, 255);
            let literal = u32le(image, pc);
            pc += 4;
            s[dst] = s[src].wrapping_add(literal);
        } else if w == 0xdc508000 || w == 0xdc708000 {
            let w2 = u32le(image, pc);
            pc += 4;
            let addr = (w2 & 255) as usize;
            let base = ((w2 >> 16) & 0x7f) as usize;
            let data = if w == 0xdc508000 {
                (w2 >> 24) as usize
            } else {
                ((w2 >> 8) & 255) as usize
            };
            // A 127 scalar base selects the 64-bit VGPR pair address form.
            let addresses: Vec<_> = (0..64)
                .map(|lane| {
                    if base == 127 {
                        u64::from(v[addr][lane]) | (u64::from(v[addr + 1][lane]) << 32)
                    } else {
                        pair(&s, base) + u64::from(v[addr][lane])
                    }
                })
                .collect();
            if w == 0xdc508000 {
                let mut values = [0; 64];
                for lane in 0..64 {
                    values[lane] = *mem.get(&addresses[lane]).unwrap_or_else(|| {
                        panic!(
                            "load miss lane {lane} addr {:#x} w2 {w2:08x}",
                            addresses[lane]
                        )
                    });
                }
                pending = Some(Pending::Load(data, values));
            } else {
                pending = Some(Pending::Store(
                    addresses
                        .into_iter()
                        .enumerate()
                        .map(|(lane, a)| (a, v[data][lane]))
                        .collect(),
                ));
            }
        } else if w & 0xfe01fe00 == 0x7e000200 {
            let dst = ((w >> 17) & 255) as usize;
            let src = (w & 511) as usize;
            if src == 255 {
                let literal = u32le(image, pc);
                pc += 4;
                v[dst] = [literal; 64];
            } else if src >= 256 {
                v[dst] = v[src - 256];
            } else {
                assert!(src < 102, "unexpected scalar source {src}");
                v[dst] = [s[src]; 64]; // SGPR broadcast
            }
        } else if w & 0xfe000000 == 0x24000000 || w & 0xfe000000 == 0x20000000 {
            let dst = ((w >> 17) & 255) as usize;
            let src = ((w >> 9) & 255) as usize;
            let shift = (w & 511).checked_sub(128).expect("inline shift");
            assert!((1..=31).contains(&shift));
            let input = v[src];
            for lane in 0..64 {
                v[dst][lane] = if w & 0xfe000000 == 0x24000000 {
                    input[lane] << shift
                } else {
                    input[lane] >> shift
                };
            }
        } else if w & 0xfe000000 == 0x38000000 {
            // v_addc_co_u32 reads VCC: the producer's delay must have elapsed.
            assert!(vcc_ready, "VCC read before the documented delay");
            let dst = ((w >> 17) & 255) as usize;
            let b = ((w >> 9) & 255) as usize;
            let a = (w & 511) as usize;
            assert!(a >= 256);
            let a = v[a - 256];
            let b = v[b];
            for lane in 0..64 {
                let sum = u64::from(a[lane]) + u64::from(b[lane]) + u64::from(vcc[lane]);
                vcc[lane] = (sum >> 32) as u32;
                v[dst][lane] = sum as u32;
            }
            vcc_written = true;
            vcc_ready = false;
        } else if w & 0xfe000000 == 0x32000000 {
            let dst = ((w >> 17) & 255) as usize;
            let b = ((w >> 9) & 255) as usize;
            let a = (w & 511) as usize;
            assert!(a >= 256);
            let a = v[a - 256];
            let b = v[b];
            for lane in 0..64 {
                let sum = u64::from(a[lane]) + u64::from(b[lane]);
                vcc[lane] = (sum >> 32) as u32;
                v[dst][lane] = sum as u32;
            }
            vcc_written = true;
            vcc_ready = false;
        } else if w & 0xfe000000 == 0x02000000 {
            let dst = ((w >> 17) & 255) as usize;
            let b = ((w >> 9) & 255) as usize;
            let a = (w & 511) as usize;
            assert!(a >= 256);
            let a = v[a - 256];
            let b = v[b];
            for lane in 0..64 {
                v[dst][lane] = (f32::from_bits(a[lane]) + f32::from_bits(b[lane])).to_bits();
            }
        } else {
            panic!("unknown instruction {w:08x} at {pc:x}");
        }
    }
}

#[derive(Clone, Copy)]
enum IndexMode {
    Lane,
    Fixed(u32),
    Group,
    GroupSize,
}

fn exercise(weighted: bool, literal: bool, index: IndexMode) {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    let right = if weighted {
        expr::add(z.load(expr::thread_x()), z.load(expr::thread_x()))
    } else {
        z.load(expr::thread_x())
    };
    let sum = expr::add(
        x.load(match index {
            IndexMode::Lane => expr::thread_x(),
            IndexMode::Fixed(n) => expr::lit_u32(n),
            IndexMode::Group => expr::group_x(),
            IndexMode::GroupSize => expr::group_size_x(),
        }),
        right,
    );
    k.store(
        y.at(expr::thread_x()),
        if literal {
            expr::add(sum, expr::lit_f32(3.25))
        } else {
            sum
        },
    );
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = crate::AmdDirectPrinter::gfx942()
        .print(&p.build(), &target)
        .unwrap();
    let Artifact::Bytes(image) = printed.artifact else {
        panic!("not binary")
    };
    assert!(image.starts_with(b"\x7fELF"));
    let pc = entry(&image);
    let ka = 0x1000u64;
    let bases = [0x11_ffff_ff80u64, 0x22_ffff_ff40, 0x33_ffff_ffc0];
    assert!(
        bases
            .iter()
            .all(|base| (base & 0xffff_ffff) + 63 * 4 > 0xffff_ffff)
    );
    let mut mem = BTreeMap::new();
    for (i, base) in bases.into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    let mut expected = [0f32; 64];
    for lane in 0..64 {
        let a = match lane {
            0 => -0.0,
            1 => f32::NAN,
            2 => 0.0,
            3 => f32::from_bits(1),
            4 => f32::INFINITY,
            _ => lane as f32 * 1.25 + 0.5,
        };
        let b = match lane {
            0 => -0.0,
            1 => 1.0,
            2 => -0.0,
            3 => 0.0,
            4 => f32::NEG_INFINITY,
            _ => 100.0 - lane as f32 * 0.75,
        };
        let input = match index {
            IndexMode::Lane => a,
            IndexMode::Group => -0.0,
            IndexMode::Fixed(7) => 7.0 * 1.25 + 0.5,
            IndexMode::Fixed(_) | IndexMode::GroupSize => 9.25,
        };
        expected[lane] = input + if weighted { b + b } else { b };
        if literal {
            expected[lane] += 3.25;
        }
        mem.insert(bases[0] + lane as u64 * 4, a.to_bits());
        mem.insert(bases[1] + lane as u64 * 4, b.to_bits());
        mem.insert(bases[2] + lane as u64 * 4, 0xdeadbeef);
    }
    let extra = match index {
        IndexMode::Fixed(n) if n != 7 => Some(n),
        IndexMode::GroupSize => Some(64),
        _ => None,
    };
    if let Some(index) = extra {
        mem.insert(bases[0] + u64::from(index) * 4, 9.25f32.to_bits());
    }
    execute(&image, pc, ka, &mut mem);
    for lane in 0..64 {
        let actual = f32::from_bits(mem[&(bases[2] + lane as u64 * 4)]);
        if expected[lane].is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected[lane].to_bits(), "lane {lane}");
        }
    }
}

#[test]
fn lane_add_hsaco_executes_with_waits_and_address_carry() {
    exercise(false, false, IndexMode::Lane);
}

#[test]
fn unequal_pointer_roles_are_not_swapped() {
    // Unlike x + z, x + (z + z) is sensitive to swapped input pointers.
    exercise(true, false, IndexMode::Lane);
}

#[test]
fn lane_add_with_literal_executes() {
    exercise(false, true, IndexMode::Lane);
}

#[test]
fn constant_index_executes() {
    exercise(false, false, IndexMode::Fixed(7));
}

#[test]
fn largest_bounded_constant_index_preserves_address_carry() {
    exercise(false, false, IndexMode::Fixed(0x3fff_ffff));
}

#[test]
fn wide_constant_index_executes_with_low_word_carry() {
    exercise(false, false, IndexMode::Fixed(0x7fff_ffff));
    exercise(false, false, IndexMode::Fixed(u32::MAX));
}

#[test]
fn single_group_id_is_zero() {
    exercise(false, false, IndexMode::Group);
}

#[test]
fn workgroup_size_is_a_bounded_index() {
    exercise(false, false, IndexMode::GroupSize);
}

#[test]
fn scaled_offsets_execute_after_selection_and_allocation() {
    for factor in [8, 12, 20, 28] {
        exercise_scaled_offset(factor);
    }
}

#[test]
fn lane_scaled_offsets_cross_the_32_bit_boundary() {
    // 1023 * factor exceeds 32 bits, so selection keeps a high word and the
    // lanes at or above 32 reach a different high word than lane 0.
    for factor in [1 << 27, 3 << 27, 3 << 29, 0x6000_0003] {
        assert!(1023 * factor > u64::from(u32::MAX));
        exercise_scaled_offset(factor);
    }
}

fn exercise_scaled_offset(factor: u64) -> Vec<String> {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("scaled");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    for inst in &mut ir.kernels[0].blocks[0].instructions {
        if inst.op == radix_amd::ir::Op::Constant(4) {
            inst.op = radix_amd::ir::Op::Constant(factor);
        }
    }
    let selected = crate::select::select(&ir).unwrap();
    let names: Vec<String> = selected.kernels[0].blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match &inst.op {
            radix_amd::ir::Op::Selected(name) => Some(name.clone()),
            _ => None,
        })
        .collect();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let ka = 0x1000u64;
    let x = 0x11_ffff_ff80u64;
    let y = 0x22_ffff_ff80u64;
    let mut mem = BTreeMap::new();
    for (i, base) in [x, y].into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    for lane in 0..64u64 {
        mem.insert(x + lane * factor, (lane as f32 + 0.5).to_bits());
        mem.insert(y + lane * factor, 0xdeadbeef);
    }
    execute(&code, 0, ka, &mut mem);
    for lane in 0..64u64 {
        assert_eq!(mem[&(y + lane * factor)], (lane as f32 + 0.5).to_bits());
    }
    names
}

#[test]
fn lane_scaled_offsets_select_factors_above_32_bits() {
    // A scale with a nonzero high word is a 64-bit factor: lane 0 stays at
    // the base while lane 1 already needs the next high word, so the address
    // is a per-lane VGPR pair. The last factor also carries between the words.
    for factor in [
        1 << 32,
        (1 << 32) + 4,
        3 << 32,
        1 << 40,
        (1 << 32) | (3 << 30),
    ] {
        assert_ne!(factor >> 32, 0);
        assert!(
            exercise_scaled_offset(factor).contains(&"v_pair".to_string()),
            "{factor:#x}"
        );
    }
}

#[test]
fn wide_constant_address_executes_after_selection() {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("constant");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    // Replace only the load's widened index with a wide constant; the store
    // remains lane-indexed. This exercises constant folding and materialization.
    let block = &mut ir.kernels[0].blocks[0];
    let load = block
        .instructions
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
    let extend = block.instructions[..load]
        .iter_mut()
        .rev()
        .find(|i| i.op == radix_amd::ir::Op::ZeroExtend32)
        .unwrap();
    extend.op = radix_amd::ir::Op::Constant(12);
    extend.operands.truncate(1);
    let selected = crate::select::select(&ir).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let ka = 0x1000u64;
    let x = 0x11_ffff_ffe0u64;
    let y = 0x22_ffff_ff80u64;
    let mut mem = BTreeMap::new();
    for (i, base) in [x, y].into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    mem.insert(x + 48, 7.5f32.to_bits());
    execute(&code, 0, ka, &mut mem);
    for lane in 0..64u64 {
        assert_eq!(mem[&(y + lane * 4)], 7.5f32.to_bits());
    }
}

#[test]
fn loaded_unsigned_byte_offsets_execute_with_carry() {
    use radix_amd::ir::{MemoryEffect, Op};
    use radix_amd::reg::{Register, VReg};
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("offset");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    let instructions = &mut ir.kernels[0].blocks[0].instructions;
    let load = instructions
        .iter()
        .position(|i| {
            matches!(
                i.op,
                Op::Memory {
                    effect: MemoryEffect::Read,
                    ..
                }
            )
        })
        .unwrap();
    let loaded = instructions[load].operands[0].reg;
    let store = instructions
        .iter()
        .position(|i| {
            matches!(
                i.op,
                Op::Memory {
                    effect: MemoryEffect::Write,
                    ..
                }
            )
        })
        .unwrap();
    let old_address = instructions[store].operands[0].reg;
    let mut address = instructions
        .iter()
        .find(|i| i.op == Op::GlobalAddress && i.operands[0].reg == old_address)
        .unwrap()
        .clone();
    let mut extend = instructions
        .iter()
        .find(|i| i.op == Op::ZeroExtend32)
        .unwrap()
        .clone();
    extend.operands[0].reg = Register::Virtual(VReg(10000));
    extend.operands[1].reg = loaded;
    address.operands[0].reg = Register::Virtual(VReg(10001));
    address.operands[2].reg = extend.operands[0].reg;
    instructions[store].operands[0].reg = address.operands[0].reg;
    instructions.insert(load + 1, extend);
    instructions.insert(load + 2, address);
    let selected = crate::select::select(&ir).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let ka = 0x1000u64;
    let x = 0x11_ffff_ff80u64;
    let y = 0x22_ffff_ff80u64;
    let mut mem = BTreeMap::new();
    for (i, base) in [x, y].into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    for lane in 0..64u64 {
        let offset = 0xffff_ff00u32 + lane as u32 * 4;
        mem.insert(x + lane * 4, offset);
        mem.insert(y + u64::from(offset), 0xdeadbeef);
    }
    execute(&code, 0, ka, &mut mem);
    for lane in 0..64u64 {
        let offset = 0xffff_ff00u32 + lane as u32 * 4;
        assert_eq!(mem[&(y + u64::from(offset))], offset);
    }
}

#[test]
fn loaded_index_scaling_crosses_the_32_bit_boundary() {
    // A loaded 32-bit index is unbounded: scaling it by four needs a high word
    // and a per-lane 64-bit address. The second input is indexed by the first
    // input's value, so swapped pointers or a dropped high word both fail.
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("loaded");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    let instructions = &mut ir.kernels[0].blocks[0].instructions;
    let load = instructions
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
    let loaded = instructions[load].operands[0].reg;
    let extend = instructions
        .iter_mut()
        .skip(load + 1)
        .find(|i| i.op == radix_amd::ir::Op::ZeroExtend32)
        .unwrap();
    extend.operands[1].reg = loaded;
    let selected = crate::select::select(&ir).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    radix_amd::verify_phys::verify(
        &allocation.legalized,
        &allocation.physical,
        &allocation.usage,
    )
    .unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let ka = 0x1000u64;
    let bases = [0x11_ffff_ff00u64, 0x22_ffff_ff40, 0x33_ffff_ffc0];
    let mut mem = BTreeMap::new();
    for (i, base) in bases.into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    // Lane 0 stays below 2^32 after scaling, lane 1 reaches it exactly and
    // the rest carry odd high words; lane 2 is a NaN index.
    let indices: Vec<u64> = (0..64u64)
        .map(|lane| match lane {
            0 => u64::from(0x3fff_fffcu32),
            1 => u64::from(0x4000_0000u32),
            2 => u64::from(u32::MAX),
            lane => 0xbfff_ff00 + 7 * lane,
        })
        .collect();
    let mut expected = [0f32; 64];
    for lane in 0..64u64 {
        let index = indices[lane as usize];
        let a = f32::from_bits(index as u32);
        let b = 100.0 - lane as f32 * 0.75;
        mem.insert(bases[0] + lane * 4, index as u32);
        mem.insert(bases[1] + index * 4, b.to_bits());
        mem.insert(bases[2] + lane * 4, 0xdeadbeef);
        expected[lane as usize] = a + b;
    }
    execute(&code, 0, ka, &mut mem);
    for lane in 0..64 {
        let actual = f32::from_bits(mem[&(bases[2] + lane as u64 * 4)]);
        if expected[lane].is_nan() {
            assert!(actual.is_nan(), "lane {lane}");
        } else {
            assert_eq!(actual.to_bits(), expected[lane].to_bits(), "lane {lane}");
        }
    }
}

#[test]
fn zero_bound_index_scales_by_a_factor_above_32_bits() {
    use radix_amd::ir::{Arithmetic, Op};
    use radix_amd::reg::{Register, VReg};
    // A product already proven zero stays zero under a 64-bit scale: every
    // lane reads the base element instead of a lane-scaled one.
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("zero");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let (_, mut ir) = radix_amd_lower::lower::lower(&p.build(), &target).unwrap();
    let instructions = &mut ir.kernels[0].blocks[0].instructions;
    let mul = instructions
        .iter()
        .position(|inst| inst.op == Op::Arithmetic(Arithmetic::Mul))
        .unwrap();
    for inst in instructions.iter_mut() {
        if inst.op == Op::Constant(4) {
            inst.op = Op::Constant(0);
        }
    }
    let mut constant = instructions
        .iter()
        .find(|i| i.op == Op::Constant(0))
        .unwrap()
        .clone();
    constant.operands[0].reg = Register::Virtual(VReg(10000));
    constant.op = Op::Constant(1 << 32);
    let mut extra = instructions[mul].clone();
    let first = extra.operands[0].reg;
    extra.operands[0].reg = Register::Virtual(VReg(10001));
    extra.operands[1].reg = first;
    extra.operands[2].reg = constant.operands[0].reg;
    let address = instructions
        .iter_mut()
        .skip(mul + 1)
        .find(|inst| inst.op == Op::GlobalAddress)
        .unwrap();
    address.operands[2].reg = extra.operands[0].reg;
    instructions.insert(mul + 1, constant);
    instructions.insert(mul + 2, extra);
    let selected = crate::select::select(&ir).unwrap();
    let allocation = radix_amd::regalloc::allocate(&selected).unwrap();
    let code = crate::select::encode_kernel(&allocation.physical.kernels[0]).unwrap();
    let ka = 0x1000u64;
    let x = 0x11_ffff_ff80u64;
    let y = 0x22_ffff_ff80u64;
    let mut mem = BTreeMap::new();
    for (i, base) in [x, y].into_iter().enumerate() {
        mem.insert(ka + i as u64 * 8, base as u32);
        mem.insert(ka + i as u64 * 8 + 4, (base >> 32) as u32);
    }
    mem.insert(x, 7.5f32.to_bits());
    for lane in 0..64u64 {
        mem.insert(y + lane * 4, 0xdeadbeef);
    }
    execute(&code, 0, ka, &mut mem);
    // Both addresses scale the zero product, so every lane reads and writes
    // the first element; a lane-scaled load would have missed instead.
    assert_eq!(mem[&y], 7.5f32.to_bits());
    for lane in 1..64u64 {
        assert_eq!(mem[&(y + lane * 4)], 0xdeadbeef);
    }
}
